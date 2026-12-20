import math

import torch
import triton
import triton.language as tl


def flash_attn_forward_3d(Q, K, V, is_causal = False):
    bs, Nq, D = Q.shape
    Nk = K.shape[1]
    _check_head_dim(D)
    Q_TILE_SIZE = min(64, max(16, triton.next_power_of_2(Nq)))
    K_TILE_SIZE = min(64, max(16, triton.next_power_of_2(Nk)))

    O = torch.empty_like(Q)
    L = torch.empty((bs, Nq), dtype = torch.float32, device = Q.device)

    grid = (triton.cdiv(Nq, Q_TILE_SIZE), bs)
    flash_fwd_kernel[grid](
        Q, K, V,
        O, L,
        Q.stride(0), Q.stride(1), Q.stride(2),
        K.stride(0), K.stride(1), K.stride(2),
        V.stride(0), V.stride(1), V.stride(2),
        O.stride(0), O.stride(1), O.stride(2),
        L.stride(0), L.stride(1),
        Nq, Nk,
        1.0 / math.sqrt(D),
        D = D,
        Q_TILE_SIZE = Q_TILE_SIZE,
        K_TILE_SIZE = K_TILE_SIZE,
        is_causal = is_causal,
    )
    return O, L

def _check_head_dim(d):
    assert d >= 16 and (d & (d - 1)) == 0, "head dim must be a power of 2 >= 16 for tl.dot"


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    
    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides= (stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    Q = tl.load(Q_block_ptr, boundary_check=(0,1), padding_option="zero")
    O_acc = tl.zeros((Q_TILE_SIZE, D), dtype= tl.float32)
    L = tl.zeros((Q_TILE_SIZE,), dtype = tl.float32)
    M = tl.full((Q_TILE_SIZE,), float("-inf"), dtype = tl.float32)

    q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
    # if is_causal and j * K_TILE_SIZE > (query_tile_index+1) * Q_TILE_SIZE - 1: break
    if is_causal:
        n_k_tiles = tl.cdiv(tl.minimum(N_KEYS, (query_tile_index+1) * Q_TILE_SIZE), K_TILE_SIZE)
    else:
        n_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
    for j in range(n_k_tiles):
        K = tl.load(K_block_ptr, boundary_check=(0,1), padding_option="zero")
        V = tl.load(V_block_ptr, boundary_check=(0,1), padding_option="zero")
        S = tl.dot(Q, tl.trans(K, 1, 0)) * scale

        k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        S = tl.where(k_idx[None, :] < N_KEYS, S, -1e6)
        if is_causal:
            S = tl.where(q_idx[:, None] >= k_idx[None, :], S, -1e6)

        M_new = tl.maximum(M, tl.max(S, axis = -1)) # fp32
        P = tl.exp(S - M_new[:, None]) # fp32
        alpha = tl.exp(M - M_new) # fp32
        O_acc = O_acc * alpha[:, None] # fp32
        O_acc = tl.dot(P.to(V.dtype), V, acc = O_acc) # fp32
        L = L * alpha + tl.sum(P, axis = 1) # fp32
        M = M_new # fp32
        
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
    O_acc = O_acc / L[:, None]
    L = M + tl.log(L)
    tl.store(O_block_ptr, O_acc.to(O_block_ptr.type.element_ty), boundary_check=(0,1))
    tl.store(L_block_ptr, L, boundary_check=(0,))


def flash_attn_backward_3d(Q, K, V, O, dO, L, is_causal = False):
    B, Nq, D = Q.shape
    Nk = K.shape[-2]
    _check_head_dim(D)

    Q_TILE_SIZE = min(64, max(16, triton.next_power_of_2(Nq)))
    K_TILE_SIZE = min(64, max(16, triton.next_power_of_2(Nk)))

    Dvec = torch.sum(O.float() * dO.float(), dim = -1)
    dQ = torch.zeros_like(Q, dtype = torch.float32)
    dK = torch.empty_like(K)
    dV = torch.empty_like(V)
    grid = (triton.cdiv(Nk, K_TILE_SIZE), B)
    flash_bwd_kernel[grid](
        Q, K, V, dO, L, Dvec,
        dQ, dK, dV,
        Q.stride(0), Q.stride(1), Q.stride(2),
        K.stride(0), K.stride(1), K.stride(2),
        V.stride(0), V.stride(1), V.stride(2),
        dO.stride(0), dO.stride(1), dO.stride(2),
        L.stride(0), L.stride(1),
        Dvec.stride(0), Dvec.stride(1),
        dQ.stride(0), dQ.stride(1), dQ.stride(2),
        dK.stride(0), dK.stride(1), dK.stride(2),
        dV.stride(0), dV.stride(1), dV.stride(2),
        Nq, Nk,
        1.0 / math.sqrt(D),
        D,
        Q_TILE_SIZE, K_TILE_SIZE,
        is_causal
    )
    return dQ.to(Q.dtype), dK, dV

@triton.jit
def flash_bwd_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, Dvec_ptr,
    dQ_ptr, dK_ptr, dV_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_dob, stride_doq, stride_dod,
    stride_lb, stride_lq,
    stride_db, stride_dq,
    stride_dqb, stride_dqq, stride_dqd,
    stride_dkb, stride_dkk, stride_dkd,
    stride_dvb, stride_dvk, stride_dvd,
    Nq, Nk,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr
):
    key_tile_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    q_start_idx = 0
    if is_causal:
        q_start_idx = key_tile_idx * K_TILE_SIZE // Q_TILE_SIZE

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_idx * stride_kb,
        shape=(Nk, D), strides=(stride_kk, stride_kd),
        offsets=(key_tile_idx * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_idx * stride_vb,
        shape=(Nk, D), strides=(stride_vk, stride_vd),
        offsets=(key_tile_idx * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    dK_block_ptr = tl.make_block_ptr(
        dK_ptr + batch_idx * stride_dkb,
        shape=(Nk, D), strides=(stride_dkk, stride_dkd),
        offsets=(key_tile_idx * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    dV_block_ptr = tl.make_block_ptr(
        dV_ptr + batch_idx * stride_dvb,
        shape=(Nk, D), strides=(stride_dvk, stride_dvd),
        offsets=(key_tile_idx * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    # Q_i, dO_i, L_i, D_i: start at the first needed query tile, advance every iteration
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_idx * stride_qb,
        shape=(Nq, D), strides=(stride_qq, stride_qd),
        offsets=(q_start_idx * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D), order=(1, 0),
    )
    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_idx * stride_dob,
        shape=(Nq, D), strides=(stride_doq, stride_dod),
        offsets=(q_start_idx * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D), order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_idx * stride_lb,
        shape=(Nq,), strides=(stride_lq,),
        offsets=(q_start_idx * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,), order=(0,),
    )
    Dvec_block_ptr = tl.make_block_ptr(
        Dvec_ptr + batch_idx * stride_db,
        shape=(Nq,), strides=(stride_dq,),
        offsets=(q_start_idx * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,), order=(0,),
    )

    K = tl.load(K_block_ptr, boundary_check = (0, 1), padding_option = "zero")
    V = tl.load(V_block_ptr, boundary_check = (0, 1), padding_option = "zero")
    dK = tl.zeros((K_TILE_SIZE, D), dtype = tl.float32)
    dV = tl.zeros((K_TILE_SIZE, D), dtype = tl.float32)
    offset_k = key_tile_idx * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
    mask_k = offset_k < Nk
    offset_d = tl.arange(0, D)

    for i in range(q_start_idx, tl.cdiv(Nq, Q_TILE_SIZE)):
        Q = tl.load(Q_block_ptr, boundary_check = (0, 1), padding_option = "zero")
        dO = tl.load(dO_block_ptr, boundary_check = (0, 1), padding_option = "zero")
        L = tl.load(L_block_ptr, boundary_check = (0,), padding_option = "zero")
        Dvec = tl.load(Dvec_block_ptr, boundary_check = (0,), padding_option = "zero")
        offset_q = i * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
        mask_q = offset_q < Nq

        S = tl.dot(Q, tl.trans(K)) * scale
        valid = mask_q[:, None] & mask_k[None, :]
        if is_causal:
            valid = valid & (offset_q[:, None] >= offset_k[None, :])
        S = tl.where(valid, S, float("-inf"))

        P = tl.exp(S - L[:, None])
        dV += tl.dot(tl.trans(P.to(dO.dtype)), dO)
        dP = tl.dot(dO, tl.trans(V))
        dS = P * (dP - Dvec[:, None])
        dK += tl.dot(tl.trans(dS.to(Q.dtype)), Q)

        dQ_part = tl.dot(dS.to(K.dtype), K) * scale
        tl.atomic_add(
            dQ_ptr + batch_idx * stride_dqb + offset_q[:, None] * stride_dqq + offset_d[None, :] * stride_dqd,
            dQ_part,
            mask = mask_q[:, None]
        )
        Q_block_ptr = tl.advance(Q_block_ptr, (Q_TILE_SIZE, 0))
        dO_block_ptr = tl.advance(dO_block_ptr, (Q_TILE_SIZE, 0))
        L_block_ptr = tl.advance(L_block_ptr, (Q_TILE_SIZE,))
        Dvec_block_ptr = tl.advance(Dvec_block_ptr, (Q_TILE_SIZE,))

    dK = dK * scale
    tl.store(dK_block_ptr, dK.to(dK_ptr.dtype.element_ty), boundary_check = (0, 1))
    tl.store(dV_block_ptr, dV.to(dV_ptr.dtype.element_ty), boundary_check = (0, 1))


class FlashAttention2Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal = False):
        batch_shape, Nq, D = Q.shape[:-2], Q.shape[-2], Q.shape[-1]
        Nk = K.shape[-2]
        Q3 = Q.reshape(-1, Nq, D).contiguous()
        K3 = K.reshape(-1, Nk, D).contiguous()
        V3 = V.reshape(-1, Nk, D).contiguous()

        O3, L3 = flash_attn_forward_3d(Q3, K3, V3, is_causal)
        O = O3.view(*batch_shape, Nq, D)
        L = L3.view(*batch_shape, Nq)
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        batch_shape = Q.shape[:-2]
        Nq, D = Q.shape[-2:]
        Nk = K.shape[-2]

        Q3 = Q.reshape(-1, Nq, D).contiguous()
        K3 = K.reshape(-1, Nk, D).contiguous()
        V3 = V.reshape(-1, Nk, D).contiguous()
        O3 = O.reshape(-1, Nq, D).contiguous()
        dO3 = dO.reshape(-1, Nq, D).contiguous()
        L3 = L.reshape(-1, Nq).contiguous()

        dQ3, dK3, dV3 = flash_attn_backward_3d(Q3, K3, V3, O3, dO3, L3, ctx.is_causal)
        dQ = dQ3.view(*batch_shape, Nq, D)
        dK = dK3.view(*batch_shape, Nk, D)
        dV = dV3.view(*batch_shape, Nk, D)
        return dQ, dK, dV, None

def _reference(Q, K, V, is_causal):
    d = Q.shape[-1]
    S = Q @ K.transpose(-1, -2) / math.sqrt(d)
    if is_causal:
        Nq, Nk = S.shape[-2:]
        mask = torch.arange(Nq, device=Q.device)[:, None] >= torch.arange(Nk, device=Q.device)[None, :]
        S = S.masked_fill(~mask, float("-inf"))
    return torch.softmax(S, dim=-1) @ V

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    shapes = [
        (2, 128, 64),        # 3D, multiple of tile size
        (3, 100, 32),        # 3D, N not a multiple of tile size
        (2, 4, 96, 32),      # 4D (B, H, N, d)
    ]
    for is_causal in (False, True):
        for shape in shapes:
            Q, K, V = (torch.randn(*shape, device=device, requires_grad=True) for _ in range(3))
            dO = torch.randn(*shape, device=device)

            O_ref = _reference(Q, K, V, is_causal)
            O_ref.backward(dO)
            ref_grads = [t.grad.clone() for t in (Q, K, V)]
            for t in (Q, K, V):
                t.grad = None

            flash_attention = FlashAttention2Triton.apply
            O = flash_attention(Q, K, V, is_causal)
            O.backward(dO)

            assert torch.allclose(O, O_ref, atol=1e-2, rtol=1e-2), f"O mismatch: {(O - O_ref).abs().max()}"
            for name, t, ref in zip(("dQ", "dK", "dV"), (Q, K, V), ref_grads):
                err = (t.grad - ref).abs().max().item()
                assert torch.allclose(t.grad, ref, atol=1e-2, rtol=1e-2), f"{name} mismatch: {err}"
            print(f"causal={is_causal!s:5} shape={str(shape):16}: O/dQ/dK/dV match PyTorch")
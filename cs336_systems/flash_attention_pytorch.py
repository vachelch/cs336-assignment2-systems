import torch
import math


def _flash_backward(Q, K, V, O, dO, L, is_causal: bool):
    dt = Q.dtype
    d = Q.shape[-1]
    scale = 1.0 / math.sqrt(d)

    S = (Q.float()@K.float().transpose(-1, -2)) * scale # fp32
    if is_causal:
        Nq, Nk = Q.shape[-2], K.shape[-2]
        q_idx = torch.arange(Nq, device = Q.device)[:, None]
        k_idx = torch.arange(Nk, device = Q.device)[None, :]
        S = S.masked_fill(k_idx > q_idx, -1e6)

    P = torch.exp(S - L[..., None]) # fp32
    dP = dO.float() @ V.float().transpose(-1, -2) # fp32
    D = (O.float() * dO.float()).sum(dim = -1) # fp32
    dS = (P * (dP - D[..., None])).to(dt) # fp16

    dV = P.to(dt).transpose(-2, -1) @ dO # fp16
    dQ = dS @ K * scale # fp16
    dK = dS.transpose(-1, -2) @ Q * scale # fp16
    return dQ, dK, dV

compiled_flash_backward = torch.compile(_flash_backward)

class FlashAttention2Pytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal = False):
        batch_shape, Nq, D = Q.shape[:-2], Q.shape[-2], Q.shape[-1]
        Nk = K.shape[-2]

        tile_q = min(64, Nq)
        tile_k = min(64, Nk)
        scale = 1.0 / math.sqrt(D)

        O = torch.empty_like(Q)
        L = torch.empty((*batch_shape, Nq), dtype = torch.float32, device = Q.device)

        for i in range(0, Nq, tile_q):
            Qi = Q[..., i: i + tile_q, :]
            bq = Qi.shape[-2]

            Oi = torch.zeros_like(Qi, dtype = torch.float32)
            Li = torch.zeros((*batch_shape, bq), dtype = torch.float32, device = Q.device)
            Mi = torch.full((*batch_shape, bq), float("-inf"), dtype = torch.float32, device = Q.device)
            
            for j in range(0, Nk, tile_k):
                if is_causal and j > i + bq - 1: break

                Kj = K[..., j: j + tile_k, :]
                Vj = V[..., j: j + tile_k, :]
                bk = Kj.shape[-2]

                Sij = (Qi.float() @ Kj.float().transpose(-1, -2)) * scale

                if is_causal:
                    q_idx = torch.arange(i, i + bq, device = Q.device)
                    k_idx = torch.arange(j, j + bk, device = Q.device)
                    mask = q_idx[:, None] < k_idx[None, :]
                    Sij = Sij.masked_fill(mask, -1e6)

                Mi_new = torch.maximum(Mi, Sij.max(dim = -1).values)
                Pij = torch.exp(Sij - Mi_new[..., None])
                alpha = torch.exp(Mi - Mi_new)

                Oi = Oi * alpha[..., None] + (Pij.to(Vj.dtype) @ Vj).float()
                Li = Li * alpha + Pij.sum(dim = -1)
                Mi = Mi_new
            O[..., i:i+tile_q, :] = (Oi / Li[..., None]).to(O.dtype)
            L[..., i:i+tile_q] = Mi + torch.log(Li)
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O


    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = compiled_flash_backward(Q, K, V, O, dO, L, ctx.is_causal)
        return dQ, dK, dV, None
        
        
        
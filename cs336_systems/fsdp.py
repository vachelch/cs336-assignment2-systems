import math
import torch
import torch.nn as nn
import torch.distributed as dist


"""
Minimal version limitation:
- Communication/computation overlap: None
- Gradient accumulation: None
- No weight sharing
"""
class MinimalFSDPDemo(nn.Module):
    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self.ws, self.rank = dist.get_world_size(), dist.get_rank()
        sharded = set()
        for name, m in module.named_modules():
            if type(m).__name__ not in ("Embedding", "Linear"):
                continue
            if m.weight in sharded:
                raise NotImplementedError("FSDP: tied (shared) weights are not supported")
            sharded.add(m.weight)
            self.shard(m)
            m.register_forward_pre_hook(lambda m, i: self._use_full(m))
            m.register_forward_hook(lambda m, i, o: self._use_shard(m))
            m.register_full_backward_pre_hook(lambda m, g: self._use_full(m))
            if m.weight.requires_grad:
                m.weight.register_post_accumulate_grad_hook(self._reduce_scatter_grad(m))
            else:
                m.register_full_backward_hook(lambda m, gi, go: self._use_shard(m))
        for p in module.parameters():
            if p not in sharded and p.requires_grad:
                p.register_post_accumulate_grad_hook(self._allreduce_grad)

    def shard(self, m: nn.Module):
        w = m.weight
        m.shape = w.shape
        m.numel = w.numel()
        m.chunk = math.ceil(m.numel / self.ws)

        flat = torch.zeros(m.chunk * self.ws, dtype = w.dtype, device = w.device)
        flat[: m.numel] = w.data.reshape(-1)
        m.shard = flat[self.rank * m.chunk: (self.rank+1) * m.chunk].clone()
        m.weight.data = m.shard
        dtype = self.compute_dtype or w.dtype
        m.full_buf = torch.empty(m.chunk * self.ws, dtype = dtype, device = w.device)
        m.full_buf.untyped_storage().resize_(0)
    
    def _use_full(self, m: nn.Module):
        m.full_buf.untyped_storage().resize_(m.chunk * self.ws * m.full_buf.element_size())
        dist.all_gather_into_tensor(m.full_buf, m.shard.to(m.full_buf.dtype))
        m.weight.data = m.full_buf[: m.numel].view(m.shape)

    def _use_shard(self, m: nn.Module):
        m.weight.data = m.shard
        m.full_buf.untyped_storage().resize_(0)

    def _reduce_scatter_grad(self, m: nn.Module):
        @torch.no_grad()
        def hook(p: nn.Parameter):
            full_g = torch.zeros(self.ws * m.chunk, dtype = torch.float32, device = p.device)
            full_g[: m.numel] = p.grad.data.reshape(-1)
            p.grad = None
            p.data = m.shard
            m.full_buf.untyped_storage().resize_(0)
            out = torch.empty(m.chunk, dtype = torch.float32, device = p.device)
            dist.reduce_scatter_tensor(out, full_g)
            p.grad = (out / self.ws).to(p.dtype)
        return hook

    @torch.no_grad()
    def _allreduce_grad(self, p: nn.Parameter):
        dist.all_reduce(p.grad)
        p.grad.data /= self.ws

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self):
        pass

    @torch.no_grad()
    def get_full_params(self):
        out = {}
        for name, p in self.module.named_parameters():
            if '.' not in name: 
                m = self.module
            else: 
                m = self.module.get_submodule(name.rsplit(".", 1)[0])
            if hasattr(m, "shard"):
                full = torch.empty(m.chunk * self.ws, dtype = p.dtype, device = p.device)
                dist.all_gather_into_tensor(full, m.shard)
                out[name] = full[: m.numel].view(m.shape)
            else:
                out[name] = p.data.clone()
        return out


class _ShardInfo:
    def __init__(self, param: nn.Parameter, comm_dtype: torch.dtype, rank: int, world_size: int):
        self.param = param
        self.shape = param.shape
        self.numel = param.numel()
        self.shard_size = math.ceil(self.numel / world_size)
        self.full_size = world_size * self.shard_size

        flat = torch.zeros(self.full_size, dtype = param.dtype, device = param.device)
        flat[: self.numel] = param.data.reshape(-1)
        self.shard = flat[rank * self.shard_size: (rank + 1) * self.shard_size].clone()
        self.param.data = self.shard

        self.full = torch.empty(self.full_size, dtype = comm_dtype, device = param.device)
        self.full.untyped_storage().resize_(0)
        self.send = None
        self.handler = None

    def full_view(self):
        return self.full[: self.numel].reshape(self.shape)

    def allocate(self):
        self.full.untyped_storage().resize_(self.full_size * self.full.element_size())

    def use_full(self):
        self.param.data = self.full_view()

    def use_shard(self):
        self.param.data = self.shard
        self.full.untyped_storage().resize_(0)



"""
- Communication/computation overlap & prefetch
- Gradient accumulation: None
- No weight sharing
"""
class FSDP(nn.Module):
    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None, max_inflight_reduce: int = 2):
        super().__init__()
        self.module = module
        self.ws, self.rank = dist.get_world_size(), dist.get_rank()
        self.max_inflight_reduce = max_inflight_reduce
        self._allreduce_handles = [] # for syncing replicated params' grad
        self._rs_handles = [] # for syncing sharded params' grad

        # same starting weights on every rank
        with torch.no_grad():
            for p in module.parameters():
                dist.broadcast(p.data, src = 0)
            for b in module.buffers():
                dist.broadcast(b.data, src = 0)

        self._infos: list[_ShardInfo] = []
        sharded = set()
        for m in module.modules():
            if not (type(m).__name__ in ("Linear", "Embedding") and isinstance(getattr(m, "weight", None), nn.Parameter)):
                continue
            if m.weight in sharded:
                raise NotImplementedError("FSDP: tied (shared) weights are not supported")
            comm_dtype = compute_dtype or m.weight.dtype
            info = _ShardInfo(m.weight, comm_dtype, self.rank, self.ws)
            m._fsdp_info = info
            self._infos.append(info)
            sharded.add(m.weight)

            m.register_forward_pre_hook(lambda m, i: self._pre_forward(m))
            m.register_forward_hook(lambda m, i, o: self._post_forward(m))
            m.register_full_backward_pre_hook(lambda m, gi: self._pre_backward(m))
            if m.weight.requires_grad:
                m.weight.register_post_accumulate_grad_hook(self._make_sharded_grad_hook(info))
            else:
                m.register_full_backward_hook(lambda m, gi, go: m._fsdp_info.use_shard())

        for p in module.parameters():
            if p.requires_grad and p not in sharded:
                p.register_post_accumulate_grad_hook(self._all_reduce_grad_hook)

        self._bwd_started = False
        self._pos = {}
        self._order = []
        self._exec = []

    def _start_gather(self, info: _ShardInfo):
        if info.full.untyped_storage().size() > 0:
            return
        info.allocate()
        info.send = info.shard.to(info.full.dtype)
        info.handler = dist.all_gather_into_tensor(info.full, info.send, async_op = True)

    def _wait_gather(self, info: _ShardInfo):
        self._start_gather(info)
        if info.handler is not None:
            info.handler.wait()
            info.handler, info.send = None, None

    def _prefetch(self, info: _ShardInfo, offset: int):
        i = self._pos.get(info)
        if i is not None and 0 <= i + offset < len(self._order):
            self._start_gather(self._order[i + offset])

    def _pre_forward(self, m: nn.Module):
        info = m._fsdp_info
        self._wait_gather(info)
        info.use_full()

        if not self._order:
            self._exec.append(info)

    def _post_forward(self, m: nn.Module):
        info = m._fsdp_info
        info.use_shard()
        self._prefetch(info, 2)

    def _pre_backward(self, m: nn.Module):
        info = m._fsdp_info
        assert info.param.grad is None, "call optimizer.zero_grad(set_to_none=True) before every backward"
        self._wait_gather(info)
        info.use_full()

        if not self._bwd_started:
            self._bwd_started = True
            self._prefetch(info, -1)

    def forward(self, *args, **kwargs):
        self._bwd_started = False
        for info in self._order[:2]:
            self._start_gather(info)
        out = self.module(*args, **kwargs)

        if not self._order:
            self._order = list(dict.fromkeys(self._exec))
            self._pos = {info: i for i, info in enumerate(self._order)}
            self._exec.clear()
        return out

    def _make_sharded_grad_hook(self, info: _ShardInfo):
        @torch.no_grad()
        def hook(p: nn.Parameter):
            full_grad = p.grad.data
            p.grad = None
            info.use_shard()

            g = torch.zeros(info.full_size, dtype = torch.float32, device = full_grad.device)
            g[: full_grad.numel()] = full_grad.reshape(-1)
            g.div_(self.ws)
            shard_grad = torch.empty(info.shard_size, dtype = g.dtype, device = g.device)
            handler = dist.reduce_scatter_tensor(shard_grad, g, op = dist.ReduceOp.SUM, async_op = True)
            self._rs_handles.append((handler, g, lambda: setattr(p, "grad", shard_grad.to(p.dtype))))

            while len(self._rs_handles) > self.max_inflight_reduce:
                old_handler, old_g, done = self._rs_handles.pop(0)
                old_handler.wait()
                del old_g
                done()

            self._prefetch(info, -2)

        return hook

    @torch.no_grad()
    def _all_reduce_grad_hook(self, p: nn.Parameter):
        p.grad.div_(self.ws)
        handler = dist.all_reduce(p.grad.data, op = dist.ReduceOp.SUM, async_op = True)
        self._allreduce_handles.append(handler)

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        self._free_unused_gathers()
        for h in self._allreduce_handles:
            h.wait()
        self._allreduce_handles.clear()
        for h, _, done in self._rs_handles:
            h.wait(); done()
        self._rs_handles.clear()

    @torch.no_grad()
    def _free_unused_gathers(self):
        """Free weights that were prefetched but never used (e.g. a layer that did not run).
        Otherwise the next forward would skip the gather and compute with stale weights."""
        for info in self._infos:
            if info.handler is not None:                        # prefetched but never waited
                info.handler.wait()                             # compute stream must wait before reuse
                info.handler, info.send = None, None
            info.use_shard()

    @torch.no_grad()
    def get_full_params(self) -> dict[str, torch.Tensor]:
        by_param = {info.param: info for info in self._infos}
        result = {}
        for name, p in self.module.named_parameters():
            info = by_param.get(p)
            if info is None:
                result[name] = p.data.clone()
                continue
            full = torch.empty(info.full_size, dtype=info.shard.dtype, device=info.shard.device)
            dist.all_gather_into_tensor(full, info.shard)
            result[name] = full[: info.numel].view(info.shape).clone()
        return result

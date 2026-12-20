from typing import Type, Any

import torch
import torch.nn as nn
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

class NaiveDDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

        if self.world_size == 1: 
            return
        with torch.no_grad():
            for p in module.parameters():
                dist.broadcast(p.data, src = 0)
            for b in module.buffers():
                dist.broadcast(b.data, src = 0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        """Call after loss.backward(), before optimizer.step()."""
        if self.world_size == 1: 
            return

        # Sync grads only; buffers (e.g. running_mean) aren't re-synced and may drift.
        for p in self.module.parameters():
            if not p.requires_grad or p.grad is None:
                continue
            dist.all_reduce(p.grad, op = dist.ReduceOp.SUM, async_op=False)
            p.grad.div_(self.world_size)

    @torch.no_grad()
    def sync_flat(self):
        """Call after loss.backward(), before optimizer.step()."""
        if self.world_size == 1: 
            return

        grads = [p.grad for p in self.module.parameters() if p.requires_grad and p.grad is not None]
        if not grads:
            return
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=False)
        flat.div_(self.world_size)
        for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)

class DDPIndividualParameters(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self._handles = []

        if self.world_size == 1: 
            return
        with torch.no_grad():
            for p in module.parameters():
                dist.broadcast(p.data, src = 0)
            for b in module.buffers():
                dist.broadcast(b.data, src = 0)
        # Sync grads only; buffers (e.g. running_mean) aren't re-synced and may drift.
        for p in module.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(self._sync_grad_hook)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def _sync_grad_hook(self, param: torch.Tensor) -> None:
        # no need @torch.no_grad here:
        ## 1. param.grad is requires_grad = False
        ## 2. create_graph = False during backward
        if param.grad is None:
            return
        param.grad.div_(self.world_size)
        handle = dist.all_reduce(param.grad, op = dist.ReduceOp.SUM, async_op = True)
        self._handles.append(handle)

    def finish_gradient_synchronization(self):
        """Call after loss.backward(), before optimizer.step()."""
        for handle in self._handles:
            handle.wait()
        self._handles.clear()

# DDPZeRO1, shard optimizer states only
class ShardedOptimizer(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls: Type[torch.optim.Optimizer], **kwargs: Any):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.optim_cls = optimizer_cls
        self.optim_kwargs = kwargs
        self.load = [0] * self.world_size
        self.inner: torch.optim.Optimizer | None = None
        self.owner: dict[torch.Tensor, int] = {}
        super().__init__(params, kwargs)

    def step(self, closure = None, **kwargs: Any):
        for group, inner_group in zip(self.param_groups, self.inner.param_groups):
            inner_group.update({k: v for k, v in group.items() if k != "params"})
        loss = self.inner.step(closure, **kwargs)
        if self.world_size == 1:
            return loss
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    dist.broadcast(p.data, src = self.owner[p])
        return loss

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        local_params = []
        for p in sorted(param_group["params"], key = lambda p: p.numel(), reverse = True):
            assigned = min((self.load[rk], rk) for rk in range(self.world_size))[1]
            self.load[assigned] += p.numel()
            self.owner[p] = assigned
            if assigned == self.rank:
                local_params.append(p)
        local = {**param_group, "params": local_params}
        if self.inner is None:
            self.inner = self.optim_cls([local], **self.optim_kwargs)
        else:
            self.inner.add_param_group(local)

"""
DDPZeRO2, shard gradients and optimizer states
Usage:
    ddp_model = DDPZeRO2(model)
    optimizer = torch.optim.AdamW(ddp_model.own_parameters(), lr=...)

    loss = loss_fn(ddp_model(x), y)
    loss.backward()
    ddp_model.finish_gradient_synchronization()
    optimizer.step()
    ddp_model.sync_params_after_step()
"""
class DDPZeRO2(nn.Module):
    def __init__(self, module: nn.Module, max_non_own: int = 4):
        super().__init__()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.module = module
        self._params = [p for p in module.parameters() if p.requires_grad]
        self.owner = self._assign_param(self._params)
        self.max_non_own = max_non_own
        self._own_handlers = []
        self._non_own_handlers = []

        with torch.no_grad():
            for p in module.parameters():
                dist.broadcast(p.data, src = 0)
            for b in module.buffers():
                dist.broadcast(b.data, src = 0)

        for p in self._params:
            p.register_post_accumulate_grad_hook(self._hook)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def own_parameters(self) -> list[nn.Parameter]:
        return [p for p in self._params if self.owner[p] == self.rank]

    @torch.no_grad()
    def _hook(self, p: nn.Parameter):
        p.grad.div_(self.world_size)
        handler = dist.reduce(p.grad, dst = self.owner[p], op = dist.ReduceOp.SUM, async_op = True)

        if self.owner[p] == self.rank:
            self._own_handlers.append(handler)
            return

        self._non_own_handlers.append((handler, p))
        while len(self._non_own_handlers) >= self.max_non_own:
            old_h, old_p = self._non_own_handlers.pop(0)
            old_h.wait()
            old_p.grad = None

    def finish_gradient_synchronization(self):
        for h in self._own_handlers:
            h.wait()
        for h, p in self._non_own_handlers:
            h.wait()
            p.grad = None
        self._own_handlers.clear()
        self._non_own_handlers.clear()

    @torch.no_grad()
    def sync_params_after_step(self):
        for p in self._params:
            dist.broadcast(p.data, src = self.owner[p])

    def _assign_param(self, params: list[nn.Parameter]):
        return {p: i % self.world_size for i, p in enumerate(params)}


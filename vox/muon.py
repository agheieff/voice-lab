"""Muon (Keller Jordan and others, https://github.com/KellerJordan/Muon) for the matrices inside the blocks, with the
scaling of Moonlight (Liu and others, arXiv 2502.16982); AdamW for everything else."""

from __future__ import annotations

import torch
from torch import Tensor, nn


@torch.no_grad()
def orthogonal(g: Tensor, steps: int = 5) -> Tensor:
    """(N, rows, cols): each matrix replaced by the nearest orthogonal one."""
    x = g.bfloat16()
    tall = x.shape[1] > x.shape[2]
    x = x.mT if tall else x
    x = x / (x.float().square().sum((1, 2), keepdim=True).sqrt() + 1e-7).bfloat16()
    for _ in range(steps):  # Newton-Schulz
        y = x @ x.mT
        z = y @ x
        x = 3.4445 * x - 4.7750 * z + 2.0315 * (y @ z)
    return (x.mT if tall else x).float()


class Muon:
    def __init__(self, net: nn.Module, lr: float, decay: float = 0.05) -> None:
        inner = {id(p) for n, m in net.named_modules() if type(m).__name__ == "Block"
                 for k, p in m.named_parameters() if p.ndim == 2 and not k.startswith("mod")}
        ps = [p for p in net.parameters() if p.requires_grad]
        self.mat = [p for p in ps if id(p) in inner]
        rest = [p for p in ps if id(p) not in inner]
        self.adam = torch.optim.AdamW(
            [dict(params=[p for p in rest if p.ndim > 1]),
             dict(params=[p for p in rest if p.ndim < 2], weight_decay=0.0)],
            lr, betas=(0.9, 0.98), weight_decay=decay, fused=True)
        self.buf = [torch.zeros_like(p) for p in self.mat]
        shapes: dict = {}
        for i, p in enumerate(self.mat):
            shapes.setdefault(p.shape, []).append(i)
        self.groups = list(shapes.values())
        self.lr, self.decay = lr, decay

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        for g in self.adam.param_groups:
            g["lr"] = lr

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        for idx in self.groups:
            ps, ms = [self.mat[i] for i in idx], [self.buf[i] for i in idx]
            gs = [p.grad for p in ps]
            torch._foreach_mul_(ms, 0.95)
            torch._foreach_add_(ms, gs)
            u = orthogonal(torch.stack(torch._foreach_add(gs, ms, alpha=0.95)))
            torch._foreach_mul_(ps, 1 - self.lr * self.decay)
            torch._foreach_add_(ps, list(u.unbind()), alpha=-self.lr * 0.2 * max(ps[0].shape) ** .5)

    def zero(self) -> None:
        self.adam.zero_grad(set_to_none=True)
        for p in self.mat:
            p.grad = None

    def state(self) -> dict:
        return dict(adam=self.adam.state_dict(), buf=self.buf)

    def restore(self, s: dict) -> None:
        self.adam.load_state_dict(s["adam"])
        for a, b in zip(self.buf, s["buf"]):
            a.copy_(b)

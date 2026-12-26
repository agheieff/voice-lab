"""Transformer blocks shared by the aligner, the performer and the voice."""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import phones

warnings.filterwarnings("ignore", message="Mismatch dtype between input and weight")  # slower, not wrong


def mixed(device: torch.device | str) -> torch.autocast:
    """Half precision where it helps: on a processor without instructions for it, it takes twice the time."""
    kind = torch.device(device).type
    fast = kind != "cpu" or getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
    return torch.autocast(kind, torch.bfloat16, enabled=fast)


def rope(q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    d, t = q.shape[-1], q.shape[-2]
    f = 10000 ** (-torch.arange(0, d, 2, device=q.device, dtype=torch.float32) / d)
    a = torch.arange(t, device=q.device, dtype=torch.float32)[:, None] * f
    c, s = a.cos().to(q.dtype), a.sin().to(q.dtype)

    def turn(x: Tensor) -> Tensor:
        u, v = x[..., : d // 2], x[..., d // 2:]
        return torch.cat((u * c - v * s, u * s + v * c), -1)

    return turn(q), turn(k)


class Block(nn.Module):
    """Self-attention and a gated feed-forward layer; optionally modulated by a time embedding."""

    def __init__(self, dim: int, heads: int, cond: int = 0, drop: float = 0.0) -> None:
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n1, self.n2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.qn, self.kn = nn.RMSNorm(dim // heads), nn.RMSNorm(dim // heads)
        h = int(dim * 8 / 3) // 64 * 64
        self.up, self.down = nn.Linear(dim, 2 * h, bias=False), nn.Linear(h, dim, bias=False)
        self.mod = nn.Linear(cond, 6 * dim) if cond else None
        if self.mod:
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)
        else:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.down.weight)

    def attend(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rope(self.qn(q).to(v.dtype), self.kn(k).to(v.dtype))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, d))

    def feed(self, x: Tensor) -> Tensor:
        a, g = self.up(x).chunk(2, -1)
        return self.down(F.dropout(a * F.silu(g), self.drop, self.training))

    def forward(self, x: Tensor, c: Tensor | None = None) -> Tensor:
        if self.mod is None:
            x = x + self.attend(self.n1(x))
            return x + self.feed(self.n2(x))
        s1, k1, g1, s2, k2, g2 = self.mod(F.silu(c)).chunk(6, -1)
        x = x + g1 * self.attend(self.n1(x) * (1 + k1) + s1)
        return x + g2 * self.feed(self.n2(x) * (1 + k2) + s2)


def sinusoid(t: Tensor, dim: int, scale: float = 1000.0) -> Tensor:
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t.float()[..., None] * scale * f
    return torch.cat((a.cos(), a.sin()), -1)


class PhoneEmbedding(nn.Module):
    """A sound as its own symbol plus what it is made of (place, manner, height, ...)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.own = nn.Embedding(len(phones.SYMBOLS), dim)
        nn.init.normal_(self.own.weight, std=0.02)
        self.made = nn.Linear(len(phones.FEATURES), dim, bias=False)
        self.register_buffer("vectors", torch.tensor(phones.VECTORS), persistent=False)

    def forward(self, ids: Tensor) -> Tensor:
        # now and then the symbol is hidden, so that the features alone must do
        own = self.own.weight
        if self.training:
            own = own * (torch.rand(len(own), 1, device=own.device) > 0.05)
        return F.embedding(ids, own + self.made(self.vectors))

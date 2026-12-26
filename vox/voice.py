"""The voice: what a singer's sound looks like, given what is sung and how.

Frame by frame it is told the sound being made and its neighbours, the pitch, how loud and how
breathy, the technique, and who sings. It answers with a mel picture, by flow matching: it starts
from noise and moves towards sound, so two takes with different seeds differ as two takes do.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from .audio import MELS
from .nets import Block, PhoneEmbedding, mixed, sinusoid
from .paths import need

N_TECH, N_LANG = 6, 10


@dataclass
class Shape:
    singers: int
    dim: int = 512
    heads: int = 8
    enc: int = 4
    dec: int = 10
    fold: int = 2  # frames per token


class Context(nn.Module):
    """Everything known about each frame, as one vector per frame."""

    def __init__(self, dim: int, singers: int) -> None:
        super().__init__()
        self.phone = PhoneEmbedding(dim)
        self.roles = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.place = nn.Sequential(nn.Linear(7, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.singer = nn.Embedding(singers + 1, dim)  # the last one is "somebody"
        self.lang = nn.Embedding(N_LANG + 1, dim)
        self.tech = nn.Linear(N_TECH + 3, dim, bias=False)
        for e in (self.singer, self.lang):
            nn.init.normal_(e.weight, std=0.02)

    @staticmethod
    def position(since: Tensor, until: Tensor) -> Tensor:
        a, b = since.float(), until.float()
        return torch.stack((torch.log1p(a) / 4, torch.log1p(b) / 4, a / (a + b),
                            torch.exp(-a / 3), torch.exp(-b / 3), torch.exp(-a / 12),
                            torch.exp(-b / 12)), -1)

    @staticmethod
    def bits(tech: Tensor, bel: Tensor, known: Tensor) -> Tensor:
        t = tech.long()
        b = torch.stack([(t >> i) & 1 for i in range(N_TECH)], -1).float()
        k = known[:, None, None].float().expand(-1, t.shape[1], 1)
        yes, no = (bel == 1)[..., None].float(), (bel == 0)[..., None].float()
        return torch.cat((b * k, yes * k, no * k, k), -1)

    def frames(self, b: dict[str, Tensor]) -> Tensor:
        x = sum(r(self.phone(b[k].long()))
                for r, k in zip(self.roles, ("ph", "ph_prev", "ph_next")))
        return x + self.place(self.position(b["since"], b["until"]))


class Voice(nn.Module):
    def __init__(self, shape: Shape) -> None:
        super().__init__()
        d = shape.dim
        self.shape = shape
        self.ctx = Context(d, shape.singers)
        self.pitch = nn.Linear(64, d)
        self.dyn = nn.Linear(4, d)
        self.shift = nn.Linear(1, d, bias=False)
        self.blank = nn.Parameter(torch.zeros(d))  # stands in when nobody says what is sung
        k = shape.fold
        self.fold = nn.Linear(k * d, d, bias=False)
        self.enc = nn.ModuleList(Block(d, shape.heads, drop=0.05) for _ in range(shape.enc))
        self.enc_norm = nn.RMSNorm(d)
        self.rough = nn.Linear(d, k * MELS)
        self.inp = nn.Linear(k * MELS, d)
        self.time = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.dec = nn.ModuleList(Block(d, shape.heads, cond=d, drop=0.05) for _ in range(shape.dec))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, k * MELS)
        nn.init.zeros_(self.head.weight)
        self.register_buffer("mean", torch.zeros(MELS))
        self.register_buffer("std", torch.ones(MELS))

    def listen(self, b: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Context per frame, and a vector for who sings. Optional facts carry a known-flag."""
        n = len(b["ph"])
        yes = torch.ones(n, device=b["f0"].device)
        told = b.get("told", yes)[:, None, None]
        who = b["who"] if "who" in b else self.ctx.singer(b["singer"].long())
        who = who * told + self.ctx.singer.weight[-1] * (1 - told)
        x = self.ctx.frames(b) + self.ctx.lang(b["lang"].long())
        x = x + self.ctx.tech(self.ctx.bits(b["tech"], b["bel"], b.get("know_tech", yes)))
        x = x * told + self.blank * (1 - told) + who
        x = x + self.pitch(sinusoid(torch.log2(b["f0"] / 220), 64, 24.0))
        kl, kn = b.get("know_loud", yes)[:, None], b.get("know_noise", yes)[:, None]
        x = x + self.dyn(torch.stack(((b["loud"] + 25) / 12 * kl, kl.expand_as(b["loud"]),
                                      (b["noise"] - b["loud"] + 18) / 8 * kn,
                                      kn.expand_as(b["loud"])), -1))
        x = x + self.shift(b["shift"][:, None, None] / 4)
        x = self.fold(x.reshape(n, -1, self.shape.fold * x.shape[-1]))
        for blk in self.enc:
            x = blk(x)
        return self.enc_norm(x), who

    def velocity(self, xt: Tensor, t: Tensor, h: Tensor, who: Tensor) -> Tensor:
        c = self.time(sinusoid(t, 256))[:, None] + who.mean(1, keepdim=True)
        n, t_, m = xt.shape
        x = self.inp(xt.reshape(n, -1, self.shape.fold * m)) + h
        for blk in self.dec:
            x = blk(x, c)
        return self.head(self.norm(x)).view(n, t_, m)

    def guess(self, h: Tensor) -> Tensor:
        """The encoder's own blurred idea of the picture."""
        return self.rough(h).view(len(h), -1, MELS).float()

    def loss(self, b: dict[str, Tensor], mel: Tensor, use: Tensor) -> tuple[Tensor, Tensor]:
        x1 = (mel - self.mean) / self.std
        h, who = self.listen(b)
        t = torch.sigmoid(torch.randn(len(x1), device=x1.device))
        flat = torch.rand(len(t), device=t.device)
        t = torch.where(flat < 0.15, flat / 0.15, t)
        x0 = torch.randn_like(x1)
        s = t[:, None, None]
        v = self.velocity(s * x1 + (1 - s) * x0, t, h, who)
        k = use[..., None].float() / (use.sum() * MELS)
        return (((v.float() - (x1 - x0)).square() * k).sum(),
                ((self.guess(h) - x1).abs() * k).sum())

    @torch.inference_mode()
    def paint(self, b: dict[str, Tensor], steps: int = 24, seed: int = 0, start: float = 0.0,
              heat: float = 1.0, push: float = 1.0, size: int = 768, lap: int = 256) -> Tensor:
        """Mel (1, T, 128) for one performance of any length.

        push > 1 exaggerates what the sounds and the singer add over a voice that was told neither,
        which sharpens the articulation. start > 0 begins from the rough guess instead of noise.
        Long pieces are painted in overlapping windows that agree on every step.
        """
        n = b["ph"].shape[1]
        k = self.shape.fold
        full = max(size, -(-n // k) * k)
        b = {q: _stretch(v, full) if v.ndim >= 2 else v for q, v in b.items()}
        at = sorted({*range(0, full - size, size - lap), full - size})
        rows = {q: torch.cat([v[:, a:a + size] for a in at]) if v.ndim >= 2 else v.expand(len(at))
                for q, v in b.items()}
        g = torch.Generator(b["f0"].device).manual_seed(seed)
        x = torch.randn((1, full, MELS), device=b["f0"].device, generator=g) * heat
        ramp = torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).clamp(max=lap)
        w = (ramp / lap).to(x)[None, :, None]
        with mixed(x.device):
            hs = [self.listen(rows)]
            if "timbre" in rows:  # one singer says the words, another lends the throat
                hs = [(hs[0][0], rows["timbre"])]
            if push != 1:
                hs.append(self.listen(rows | dict(told=torch.zeros(len(at), device=x.device))))

        def join(parts: Tensor) -> Tensor:
            y, z = torch.zeros_like(x), torch.zeros_like(x)
            for a, part in zip(at, parts):
                y[:, a:a + size] += part[None].float() * w
                z[:, a:a + size] += w
            return y / z

        def velocity(x: Tensor, t: Tensor) -> Tensor:
            xs = torch.cat([x[:, a:a + size] for a in at])
            with mixed(x.device):
                v = [self.velocity(xs, t.expand(len(at)), h, who).float() for h, who in hs]
            return join(v[0] if push == 1 else v[1] + push * (v[0] - v[1]))

        if start:
            x = start * join(self.guess(hs[0][0])) + (1 - start) * x
        ts = start + (1 - start) * torch.linspace(0, 1, steps + 1, device=x.device)
        for a, c in zip(ts[:-1], ts[1:]):  # midpoint rule
            m = (a + c) / 2
            x = x + (c - a) * velocity(x + (m - a) * velocity(x, a), m)
        return (x * self.std + self.mean)[:, :n]


def _stretch(v: Tensor, n: int) -> Tensor:
    """Hold the last frame until there are n of them (one frame may stand for all)."""
    return torch.cat((v, v[:, -1:].expand(-1, n - v.shape[1], *v.shape[2:])), 1) if v.shape[1] > 1 \
        else v.expand(-1, n, *v.shape[2:])


def save(path, net: Voice, ema: dict, extra: dict) -> None:
    torch.save(dict(shape=asdict(net.shape), net=ema, **extra), path)


def load(path, device: str = "cuda") -> tuple[Voice, dict]:
    d = torch.load(need(path), map_location="cpu", weights_only=True)
    v = Voice(Shape(**d.pop("shape")))
    v.load_state_dict(d.pop("net"))
    return v.to(device).eval(), d

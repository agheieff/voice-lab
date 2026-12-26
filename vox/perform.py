"""The performer: how a singer sings the notes.

From notes, words and style it makes the pitch line around the written notes, the loudness and the
breathiness, frame by frame. Scoops, slides, vibrato that starts late, dips on consonants and
swells are not rules here; they are what the recorded singers do. Like the voice it works by flow
matching, so each seed is another take.

    python -m vox.perform NAME --sets it de ... [--steps 40000]
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn

from . import polite
from .data import LANGS, Timeline
from .mmconv import ROWS
from .muon import Muon
from .nets import Block, sinusoid
from .paths import MODELS, need
from .voice import Context, _stretch

BEND = 0.5  # semitones; below this the pitch axis is linear, above it logarithmic
KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "f0", "voiced", "loud", "noise", "note",
        "note_prev", "note_next", "n_since", "n_until", "tech", "singer", "lang", "bel", "ok",
        "n_loud", "n_vib", "n_ok")


@dataclass
class Shape:
    singers: int
    dim: int = 384
    heads: int = 6
    enc: int = 3
    dec: int = 7
    fold: int = 4


def summarise(tl: Timeline) -> None:
    """Per note: mean loudness, vibrato size in semitones (-1 unknown), and whether to trust it."""
    f = tl.f
    first = np.flatnonzero((f["n_since"] == 0) | (np.arange(tl.n) == 0))
    n = np.diff(np.append(first, tl.n))
    on = (f["voiced"] > 0) & (f["note"] > 0)
    semis = 69 + 12 * np.log2(f["f0"] / 440)
    off = np.where(on, semis - f["note"], 0.0)

    def mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x * w, first) / np.maximum(np.add.reduceat(w.astype(float), first), 1)

    k = 9  # a 0.21 s window averages a vibrato cycle away
    c = np.cumsum(np.concatenate([np.zeros(k + 1), semis, np.zeros(k)]))
    slow = (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
    steady = on & (f["n_since"] > 25) & (f["n_until"] > 10)
    wave = np.sqrt(2 * mean((semis - slow[: tl.n]) ** 2, steady))
    wave[np.add.reduceat(steady.astype(int), first) < 35] = -1
    held = np.add.reduceat(on.astype(int), first)
    bias = mean(off, on & (f["n_since"] > 8))
    f["n_loud"] = np.repeat(mean(f["loud"].astype(float), on), n).astype("f4")
    f["n_vib"] = np.repeat(wave.clip(-1, 2), n).astype("f4")
    f["n_ok"] = np.repeat((held > 4) & (np.abs(bias) < 0.8), n).astype("u1")


class Performer(nn.Module):
    def __init__(self, shape: Shape) -> None:
        super().__init__()
        d, k = shape.dim, shape.fold
        self.shape = shape
        self.ctx = Context(d, shape.singers)
        self.pitch = nn.Linear(32, d)
        self.notes = nn.Sequential(nn.Linear(13, d), nn.SiLU(), nn.Linear(d, d))
        self.plan = nn.Linear(4, d, bias=False)
        self.fold = nn.Linear(k * d, d, bias=False)
        self.enc = nn.ModuleList(Block(d, shape.heads, drop=0.1) for _ in range(shape.enc))
        self.inp = nn.Linear(k * 3, d)
        self.time = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.dec = nn.ModuleList(Block(d, shape.heads, cond=d, drop=0.1) for _ in range(shape.dec))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, k * 3)
        nn.init.zeros_(self.head.weight)

    def listen(self, b: dict[str, Tensor]) -> Tensor:
        n = len(b["ph"])
        yes = torch.ones(n, device=b["ph"].device)
        note, before, after = (b[k].float() for k in ("note", "note_prev", "note_next"))
        on, on0, on1 = note > 0, before > 0, after > 0
        step = torch.stack((
            torch.where(on & on0, before - note, 0) / 6, torch.where(on & on1, after - note, 0) / 6,
            torch.where(on & on0, (before - note).clamp(-2, 2), 0) / 2,
            torch.where(on & on1, (after - note).clamp(-2, 2), 0) / 2,
            on.float(), on0.float(), on1.float()), -1)
        place = Context.position(b["n_since"], b["n_until"])[..., [0, 1, 2, 3, 4, 5]]
        x = self.ctx.frames(b) + self.ctx.lang(b["lang"].long())
        x = x + self.ctx.tech(self.ctx.bits(b["tech"], b["bel"], b.get("know_tech", yes)))
        x = x + (b["who"] if "who" in b else self.ctx.singer(b["singer"].long()))
        x = x + self.pitch(sinusoid((note - 57) / 12, 32, 24.0) * on[..., None])
        x = x + self.notes(torch.cat((step, place), -1))
        kl = b.get("know_level", yes)[:, None] * on
        kv = b.get("know_vib", yes)[:, None] * (b["n_vib"] >= 0) * on
        x = x + self.plan(torch.stack(((b["n_loud"] + 20) / 8 * kl, kl,
                                       (b["n_vib"] - 0.3) / 0.3 * kv, kv), -1))
        x = self.fold(x.reshape(n, -1, self.shape.fold * x.shape[-1]))
        for blk in self.enc:
            x = blk(x)
        return x

    def velocity(self, xt: Tensor, t: Tensor, h: Tensor) -> Tensor:
        c = self.time(sinusoid(t, 256))[:, None]
        x = self.inp(xt.reshape(len(xt), -1, self.shape.fold * 3)) + h
        for blk in self.dec:
            x = blk(x, c)
        return self.head(self.norm(x)).view(xt.shape)

    @staticmethod
    def pack(b: dict[str, Tensor]) -> Tensor:
        note = b["note"].float()
        off = torch.where(note > 0, 69 + 12 * torch.log2(b["f0"] / 440) - note, 0).clamp(-14, 14)
        loud, noise = b["loud"].float(), b["noise"].float()
        return torch.stack((torch.asinh(off / BEND), (loud + 25) / 12, (noise - loud + 18) / 8), -1)

    def loss(self, b: dict[str, Tensor]) -> Tensor:
        x1 = self.pack(b)
        t = torch.sigmoid(torch.randn(len(x1), device=x1.device))
        flat = torch.rand(len(t), device=t.device)
        t = torch.where(flat < 0.2, flat / 0.2, t)
        x0 = torch.randn_like(x1)
        s = t[:, None, None]
        v = self.velocity(s * x1 + (1 - s) * x0, t, self.listen(b))
        good = (b["ok"] > 0) & b["use"]
        tune = good & (b["note"] > 0) & (b["n_ok"] > 0)
        w = torch.stack((tune * (0.1 + 1.9 * b["voiced"].float()), good.float(), good * 0.5), -1)
        return ((v.float() - (x1 - x0)).square() * w).sum() / w.sum()

    @torch.inference_mode()
    def sing(self, b: dict[str, Tensor], steps: int = 32, seed: int = 0, heat: float = 1.0, takes: int = 1,
             size: int = 768, lap: int = 256) -> tuple[Tensor, Tensor, Tensor]:
        """Pitch offset in semitones, loudness and noise level in dB, (takes, T) each, for a (1, T) score.

        Long pieces are sung in overlapping windows, of the length used in training, that agree on
        every step.
        """
        n, k = b["ph"].shape[1], self.shape.fold
        full = max(size, -(-n // k) * k)
        b = {q: _stretch(v, full) if v.ndim >= 2 else v for q, v in b.items()}
        at = sorted({*range(0, full - size, size - lap), full - size})
        h = self.listen({q: torch.cat([v[:, a:a + size] for a in at]) if v.ndim >= 2 else v.expand(len(at))
                         for q, v in b.items()}).repeat_interleave(takes, 0)
        g = torch.Generator(b["note"].device).manual_seed(seed)
        x = torch.randn((takes, full, 3), device=b["note"].device, generator=g) * heat
        w = (torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).clamp(max=lap) / lap).to(x)[:, None]

        def velocity(x: Tensor, t: Tensor) -> Tensor:
            xs = torch.cat([x[:, a:a + size] for a in at])
            most = ROWS // size  # windows at once, see mmconv
            v = torch.cat([self.velocity(p, t[None], q) for p, q in zip(xs.split(most), h.split(most))])
            v = v.float().chunk(len(at))
            y, z = torch.zeros_like(x), torch.zeros_like(x)
            for a, part in zip(at, v):
                y[:, a:a + size] += part * w
                z[:, a:a + size] += w
            return y / z

        ts = torch.linspace(0, 1, steps + 1, device=x.device)
        for a, c in zip(ts[:-1], ts[1:]):  # midpoint rule
            m = (a + c) / 2
            x = x + (c - a) * velocity(x + (m - a) * velocity(x, a), m)
        off, loud, noise = x[:, :n].unbind(-1)
        loud = loud * 12 - 25
        return torch.sinh(off) * BEND, loud, torch.minimum(noise * 8 - 18 + loud, loud)


def load(name: str, device: str = "cuda") -> tuple[Performer, dict]:
    d = torch.load(need(MODELS / f"{name}.pt"), map_location="cpu", weights_only=True)
    m = Performer(Shape(**d.pop("shape")))
    m.load_state_dict(d.pop("net"))
    return m.to(device).eval(), d


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--steps", type=int, default=40000)
    a.add_argument("--batch", type=int, default=48)
    a.add_argument("--lr", type=float, default=5e-4)
    o = a.parse_args()
    polite.claim()
    tl = Timeline(o.sets)
    summarise(tl)
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 60 == 7}
    net = Performer(Shape(len(tl.singers))).cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    for blk in (*net.enc, *net.dec):
        blk.compile()
    opt = Muon(net, o.lr)
    from .train_voice import CLASSICAL
    size = 768
    feed = tl.batches(size, o.batch, 1, KEYS, sound=False, weight=CLASSICAL, held=held)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M, {tl.n / 86.13 / 3600:.1f} h, trusted"
          f" notes {tl.f['n_ok'][tl.f['note'] > 0].mean():.3f}", flush=True)
    run, t0 = 0.0, time.time()
    for i in range(o.steps):
        opt.set_lr(o.lr * min(1, (i + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / o.steps))))
        b = next(feed)
        n = len(b["ph"])
        know = {k: (torch.rand(n, device="cuda") < p).float() for k, p in
                (("know_tech", 0.8), ("know_level", 0.5), ("know_vib", 0.5))}
        move = torch.randint(-3, 4, (n, 1), device="cuda")  # the same line in another key
        for k in ("note", "note_prev", "note_next"):
            v = b[k].long()
            b[k] = torch.where(v > 0, v + move, 0)
        b["f0"] = b["f0"] * 2 ** (move / 12)
        b["lang"] = torch.where(torch.rand(n, 1, device="cuda") < 0.3, len(LANGS), b["lang"].long())
        with torch.autocast("cuda", torch.bfloat16):
            loss = net.loss(b | know)
        opt.zero()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            k = min(0.9995, (i + 1) / (i + 20))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - k)
        if i % 100 == 0:
            polite.wait()
        if i % 10 == 0:
            run = loss.item() if i == 0 else 0.98 * run + 0.02 * loss.item()
        if i % 1000 == 0:
            print(i, round(run, 4), f"{time.time() - t0:.0f}s", flush=True)
        if i % 5000 == 4999 or i == o.steps - 1:
            torch.save(dict(shape=asdict(net.shape), net=ema.state_dict(), singers=tl.singers,
                            step=i, held=sorted(held)), MODELS / f"{o.name}.pt")
    print("done")


if __name__ == "__main__":
    main()

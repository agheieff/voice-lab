"""The performer: how a singer sings the notes.

From notes, words and style it makes the pitch line around the written notes, the loudness and the
breathiness, frame by frame. Scoops, slides, vibrato that starts late, dips on consonants and
swells are not rules here; they are what the recorded singers do. Like the voice it works by flow
matching, so each seed is another take. And like the voice it can go on from what is there already: it takes up
the manner of an example, or bridges a gap.

    python -m vox.perform NAME --sets it de ... [--steps 40000]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from . import phones, polite
from .audio import FPS
from .data import LANGS, Timeline
from .mmconv import ROWS
from .muon import Muon
from .nets import Block, sinusoid
from .paths import MODELS, need
from .voice import Context, _flat, _stretch

BEND = 0.5  # semitones; below this the pitch axis is linear, above it logarithmic
LATE, EARLY, ENOUGH = 25, 10, 35  # frames of a note before and after what counts as held, and how many it takes
STEADY = LATE + EARLY + ENOUGH + 1  # frames of the shortest note of which it is known how wide its vibrato is
# the lowest and the highest note where a singer is at home, and how wide the vibrato of such notes gets in the warmer
# quarter of the recordings, in semitones either side
SINGERS: dict[str, list[float]] = json.loads((Path(__file__).parent / "singers.json").read_text("utf-8"))
KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "f0", "voiced", "loud", "noise", "note",
        "note_prev", "note_next", "n_since", "n_until", "tech", "singer", "lang", "bel", "ok",
        "n_loud", "n_vib", "n_ok", "tech_said")


@dataclass
class Shape:
    singers: int
    dim: int = 384
    heads: int = 6
    enc: int = 3
    dec: int = 7
    fold: int = 4


def swings(semis: np.ndarray, held: np.ndarray, note: np.ndarray, since: np.ndarray, least: int = 45
           ) -> list[tuple[int, float]]:
    """Of every note of so many frames its length and how wide its vibrato is, in semitones either side.

    held: where a vowel is sung; since: frames since the note began."""
    rows = []
    edge = np.flatnonzero(np.r_[True, (np.diff(note) != 0) | (since[1:] == 0) | (np.diff(held.astype(int)) != 0), True])
    for a, b in zip(edge, edge[1:]):
        if held[a] and b - a >= least:  # the strongest line from 3.5 to 8.5 turns a second, slides left out
            w, t = np.hanning(b - a - 12), np.linspace(-1, 1, b - a - 12)
            x = semis[a + 8:b - 4]
            line = np.abs(np.fft.rfft((x - np.polyval(np.polyfit(t, x, 3), t)) * w, 1024)) * 2 / w.sum()
            rows.append((b - a, float(line[round(3.5 * 1024 / FPS):round(8.5 * 1024 / FPS)].max())))
    return rows


def swing(semis: np.ndarray, held: np.ndarray, note: np.ndarray, since: np.ndarray, least: int = 45) -> float | None:
    """The width that half of the time sung on longer notes has. None if there are none."""
    rows = swings(semis, held, note, since, least)
    if not rows:
        return None
    n, size = np.array(sorted(rows, key=lambda r: r[1])).T
    n = n - 12
    return float(size[np.searchsorted(np.cumsum(n), n.sum() / 2)])


def habit(tl: Timeline, singer: str) -> list[float | None]:
    """Of a singer in the recordings what SINGERS says of the ones the performer comes with."""
    vowel = [phones.ID[p] for p in phones.SYLLABIC]
    notes, width = [], []
    for c in tl.clips:
        if c["singer"] == singer:
            ph, voiced, note, since, f0 = (np.asarray(tl.f[k][c["at"]:c["at"] + c["n"]])
                                           for k in ("ph", "voiced", "note", "n_since", "f0"))
            notes.append(note[note > 0].astype(int))
            width.append(swing(69 + 12 * np.log2(f0 / 440), np.isin(ph, vowel) & (voiced > 0), note.astype(int),
                               since.astype(int), STEADY))
    width = [w for w in width if w is not None]
    low, high = np.percentile(np.concatenate(notes), [1, 99])
    return [int(low), int(high), round(float(np.percentile(width, 75)), 2) if width else None]


def summarise(tl: Timeline) -> None:
    """Per note: mean loudness, vibrato size in semitones (-1 unknown), and whether to trust it."""
    f = tl.f
    for c in tl.clips:
        if c.get("tuning"):  # recorded above or below 440 Hz: that is not the singer's doing
            f["f0"][c["at"]:c["at"] + c["n"]] *= 2 ** (-c["tuning"] / 12)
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
    steady = on & (f["n_since"] > LATE) & (f["n_until"] > EARLY)
    wave = np.sqrt(2 * mean((semis - slow[: tl.n]) ** 2, steady))
    wave[np.add.reduceat(steady.astype(int), first) < ENOUGH] = -1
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
        self.given = nn.Linear(4, d, bias=False)  # curves that are there already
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
        if "known" in b:
            k = b["known"][..., None].float()
            x = x + self.given(torch.cat((b["given"] * k, k), -1))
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
        v = self.velocity(s * x1 + (1 - s) * x0, t, self.listen(b | dict(given=x1)))
        good = (b["ok"] > 0) & b["use"]
        tune = good & (b["note"] > 0) & (b["n_ok"] > 0)
        w = torch.stack((tune * (0.1 + 1.9 * b["voiced"].float()), good.float(), good * 0.5), -1)
        if "known" in b:  # what is given need not be sung
            w = w * (1 - b["known"][..., None])
        return ((v.float() - (x1 - x0)).square() * w).sum() / w.sum()

    @torch.inference_mode()
    def sing(self, b: dict[str, Tensor], steps: int = 32, seed: int = 0, heat: float = 1.0, takes: int = 1,
             size: int = 768, lap: int = 256, example: dict[str, Tensor] | None = None
             ) -> tuple[Tensor, Tensor, Tensor]:
        """Pitch offset in semitones, loudness and noise level in dB, (takes, T) each, for a (1, T) score.

        Long pieces are sung in overlapping windows that agree on every step. Where b["known"] is 1 the curves
        (f0, loud, noise) are taken as they are. example: the frames of another performance with its curves; the
        singing goes on in its manner.
        """
        n, k = b["ph"].shape[1], self.shape.fold
        full = max(size, -(-n // k) * k)
        dev = b["note"].device
        p = 0
        if "known" in b or example is not None:
            b = b | dict(given=self.pack(b) if "known" in b else torch.zeros((1, n, 3), device=dev),
                         known=b.get("known", torch.zeros(1, n, device=dev)))
        b = {q: _stretch(v, full) if v.ndim >= 2 else v for q, v in b.items()}
        if "known" in b:
            b["known"] = b["known"].clone()
            b["known"][:, n:] = 0
        old: dict[str, Tensor] = {}
        if example is not None:
            p = example["ph"].shape[1] // k * k
            old = {q: _flat(example, q, v, p) for q, v in b.items()}
            old |= dict(given=self.pack(example)[:, :p].to(dev), known=torch.ones(1, p, device=dev))
        at = sorted({*range(0, full - size, size - lap), full - size})
        rows = {q: torch.cat([torch.cat((old[q], v[:, a:a + size]), 1) if p else v[:, a:a + size] for a in at])
                if v.ndim >= 2 else v.expand(len(at)) for q, v in b.items()}
        h = self.listen(rows).repeat_interleave(takes, 0)
        g = torch.Generator(dev).manual_seed(seed)
        x0 = torch.randn((takes, full, 3), device=dev, generator=g) * heat
        x = x0
        w = (torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).clamp(max=lap) / lap).to(x)[:, None]
        known = None
        if "known" in rows:
            known, given = (rows[q].repeat_interleave(takes, 0) for q in ("known", "given"))
            known = known[..., None] > 0
            first = torch.randn((takes, p, 3), device=dev, generator=g)
            noise = torch.cat([torch.cat((first, x0[:, a:a + size]), 1) for a in at])

        def velocity(x: Tensor, t: Tensor) -> Tensor:
            xs = torch.cat([x[:, a:a + size] for a in at])
            if known is not None:
                xs = torch.where(known, t * given + (1 - t) * noise, torch.nn.functional.pad(xs, (0, 0, p, 0)))
            most = ROWS // (size + p)  # windows at once, see mmconv
            v = torch.cat([self.velocity(q, t[None], u) for q, u in zip(xs.split(most), h.split(most))])
            v = v.float()[:, p:].chunk(len(at))
            y, z = torch.zeros_like(x), torch.zeros_like(x)
            for a, part in zip(at, v):
                y[:, a:a + size] += part * w
                z[:, a:a + size] += w
            return y / z

        ts = torch.linspace(0, 1, steps + 1, device=x.device)
        for a, c in zip(ts[:-1], ts[1:]):  # midpoint rule
            m = (a + c) / 2
            x = x + (c - a) * velocity(x + (m - a) * velocity(x, a), m)
        if "known" in b:
            x = torch.where(b["known"][..., None] > 0, b["given"], x)
        off, loud, noise = x[:, :n].unbind(-1)
        loud = loud * 12 - 25
        return torch.sinh(off) * BEND, loud, torch.minimum(noise * 8 - 18 + loud, loud)


def load(name: str, device: str = "cuda") -> tuple[Performer, dict]:
    d = torch.load(need(MODELS / f"{name}.pt"), map_location="cpu", weights_only=True)
    m = Performer(Shape(**d.pop("shape")))
    m.load_state_dict(d.pop("net"))
    return m.to(device).eval(), d


def exam(tl: Timeline, held: set[str], size: int, rows: int = 72) -> list[dict[str, Tensor]]:
    """Fixed windows of clips the performer never learns from, sung by the named singer without further wishes."""
    c = [c for c in tl.clips if c["id"] in held and c["n"] > size // 2 and c["at"] + size <= tl.end(c)]
    c = [c[i] for i in np.linspace(0, len(c) - 1, min(rows, len(c))).astype(int)]
    out = []
    for i in range(0, len(c) // 24 * 24, 24):
        part = c[i:i + 24]
        b = {k: v.cuda() for k, v in tl.window([x["at"] for x in part], size, KEYS, sound=False).items()}
        end = torch.tensor([x["n"] for x in part], device="cuda")[:, None]
        none = torch.zeros(len(part), device="cuda")
        out.append(b | dict(use=torch.arange(size, device="cuda")[None] < end, know_level=none, know_vib=none,
                            know_tech=b["tech_said"][:, 0].float()))
    return out


@torch.no_grad()
def mark(net: Performer, papers: list[dict[str, Tensor]]) -> float:
    """Loss on the exam with the same noise every time."""
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(0)
    with torch.autocast("cuda", torch.bfloat16):
        total = sum(net.loss(b).item() for b in papers for _ in range(4))
    torch.set_rng_state(state[0]), torch.cuda.set_rng_state(state[1])
    return total / max(1, len(papers)) / 4


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--steps", type=int, default=40000)
    a.add_argument("--batch", type=int, default=36)
    a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--start", default="", help="begin with this performer")
    a.add_argument("--new", nargs="*", default=[], help="singers who get half of the time")
    o = a.parse_args()
    polite.claim()
    tl = Timeline(o.sets)
    summarise(tl)
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 60 == 7}
    net = Performer(Shape(len(tl.singers))).cuda()
    if o.start:
        d = torch.load(need(MODELS / f"{o.start}.pt"), weights_only=True)
        w, had = d["net"], d["singers"]
        who = w["ctx.singer.weight"]
        w["ctx.singer.weight"] = torch.stack([who[had.index(s)] if s in had else who[-1] for s in tl.singers]
                                             + [who[-1]])
        net.load_state_dict(w)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    for blk in (*net.enc, *net.dec):
        blk.compile()
    opt = Muon(net, o.lr)
    from .train_voice import CLASSICAL, gaps
    size, pairs, gap = 1024, o.batch // 4, o.batch // 5  # rows that go on from something else, and with a gap
    rng = np.random.default_rng(1)
    weight = tl.half(o.new, CLASSICAL | tl.weight) if o.new else CLASSICAL | tl.weight
    feed = tl.batches(size, o.batch, 1, KEYS, sound=False, weight=weight, held=held, pairs=pairs)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M, {tl.n / 86.13 / 3600:.1f} h, trusted"
          f" notes {tl.f['n_ok'][tl.f['note'] > 0].mean():.3f}", flush=True)
    papers, best = exam(tl, held, size), math.inf
    habits = {s: habit(tl, s) for s in o.new}

    def save(path) -> None:
        torch.save(dict(shape=asdict(net.shape), net=ema.state_dict(), singers=tl.singers, step=i, held=sorted(held),
                        habits=habits), path)

    run, t0 = 0.0, time.time()
    for i in range(o.steps):
        rise = min(1, (i + 1) / min(500, max(1, o.steps // 8)))
        opt.set_lr(o.lr * rise * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / o.steps))))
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
        know["know_tech"] *= b["tech_said"][:, -1]
        there = torch.zeros((n, size), device="cuda")
        there[:pairs] = (torch.arange(size, device="cuda")[None] < b["cut"][:pairs, None]).float()
        there[pairs:pairs + gap] = gaps(rng, gap, size).cuda()
        b["known"] = there
        hide = torch.full((n, 1), 0.08, device="cuda")  # whose manner it is: mostly hidden where it can be seen
        hide[:pairs + gap] = 0.6
        b["singer"] = torch.where(torch.rand(n, 1, device="cuda") < hide, len(tl.singers), b["singer"].long())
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
        if i % 2000 == 1999 or i == o.steps - 1:
            m = mark(ema, papers)
            print(i, f"held-out {m:.4f}", flush=True)
            save(MODELS / f"{o.name}.pt")
            if m < best:
                best = m
                save(MODELS / f"{o.name}.best.pt")
    print("done")


if __name__ == "__main__":
    main()

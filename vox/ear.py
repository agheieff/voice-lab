"""The ear: which sound is being sung, every 5.8 milliseconds, and when exactly it begins.

The labels of the recordings are 25 ms off on average, and up to 300 ms where a phrase begins. A voice that learns
from them learns that a [k] may be anything. So the ear listens again, in three steps that are repeated:

  1. guess   where a stop lets go and where a singer breathes, from the energy in six bands
  2. learn   a network finds out what each sound looks like, closures and releases apart
  3. lay     dynamic programming lays the known sounds over the recording, and every sharp edge is then moved to
             the millisecond where the spectrum changes most

    python -m vox.ear guess it de ...     first labels from those that the sets were packed with
    python -m vox.ear learn it de ... [--steps 4000 --more]
    python -m vox.ear lay it de ...
    python -m vox.ear write it de ...     the labels as frames, for the voice, the performer and the timing
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import phones, polite, words
from .audio import FPS, HOP, SR, slaney
from .nets import Block
from .pack import write_labels
from .paths import MODELS, SETS, need
from .wear import draw, wear

STEP = 256
RATE = SR / STEP
FINE = 64  # samples between the band energies that place the edges, 1.45 ms
EDGES = (60, 400, 1200, 2800, 5500, 11000, 16000)
LONG, SHORT = 80, 48  # mel bands of the two pictures
SP, AP = phones.ID[phones.SIL], phones.ID[phones.BREATH]


# ---- pictures ------------------------------------------------------------------------------------------------------

_banks: dict[tuple, Tensor] = {}


def _logmel(x: Tensor, window: int, hop: int, bands: int, low: float) -> Tensor:
    n = 1024
    key = (window, bands, str(x.device))
    if key not in _banks:
        _banks[key] = torch.from_numpy(slaney(SR, n, bands, low, 16000.0)).to(x.device)
    y = F.pad(x[:, None], ((n - hop) // 2, (n - hop + 1) // 2), mode="reflect")[:, 0]
    s = torch.stft(y, n, hop, window, torch.hann_window(window, device=x.device), center=False, return_complex=True)
    return torch.log(torch.clamp(_banks[key] @ s.abs(), min=1e-5) * (2048 / window)).transpose(1, 2)


def look(x: Tensor) -> Tensor:
    """(B, samples) -> (B, T, 176), natural log: a long window says what sounds, a short one when it changes."""
    a = _logmel(x, 1024, STEP, LONG, 50.0)
    b = _logmel(x, 256, STEP // 2, SHORT, 150.0)
    return torch.cat((a, b.reshape(len(b), a.shape[1], -1)), -1)


def spoil(m: Tensor, g: torch.Generator | None = None) -> Tensor:
    """Other rooms, microphones and noises, so that the ear also understands an old or a distant recording."""
    n, t, k = m.shape
    dev = m.device

    def rnd(*s: int) -> Tensor:
        return torch.rand(s, device=dev, generator=g)

    p = torch.exp(2 * m)
    wet = (rnd(n) < 0.4).float()[:, None, None]
    decay = torch.exp(-6.9 / (RATE * (0.2 + 1.8 * rnd(n))))[:, None]
    lag = (torch.arange(t, device=dev)[:, None] - torch.arange(t, device=dev)[None]).float()
    room = torch.where(lag > 0, decay[..., None] ** lag.clamp(min=0), 0) * (10 ** (-2.2 + 1.4 * rnd(n)))[:, None, None]
    p = p + wet * (room.to(p.dtype) @ p)
    band = torch.cat([torch.linspace(0, 1, LONG, device=dev)] + [torch.linspace(0, 1, SHORT, device=dev)] * 2)
    curve = sum(torch.cos(torch.pi * (j * band[None] + 2 * rnd(n)[:, None])) * (rnd(n)[:, None] * 2 - 1) * a
                for j, a in ((1, 1.2), (2, .8), (3, .6)))
    dull = (rnd(n) < 0.15).float()[:, None] * F.relu(band[None] - 0.35 - 0.6 * rnd(n)[:, None]) * 30
    y = 0.5 * torch.log(p) + (curve - dull)[:, None]
    floor = y.amax((1, 2), keepdim=True) - (3.5 + 6 * rnd(n))[:, None, None] - 1.5 * band[None, None]
    hiss = floor + 0.55 * torch.log(-torch.log(rnd(n, t, k).clamp(1e-6, 1 - 1e-6)))
    loud = (rnd(n) < 0.35)[:, None, None]
    return torch.where(loud, torch.logaddexp(2 * y, 2 * hiss) / 2, y)


class Ear(nn.Module):
    def __init__(self, dim: int = 384, layers: int = 6) -> None:
        super().__init__()
        self.inp = nn.Linear(LONG + 2 * SHORT + 1, dim)
        self.blocks = nn.ModuleList(Block(dim, 6, drop=0.1) for _ in range(layers))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, len(phones.SYMBOLS))

    def forward(self, m: Tensor, voiced: Tensor) -> Tensor:
        """m from look(); voiced (B, T) 0 or 1. Loudness as such is hidden."""
        m = m - m.amax((1, 2), keepdim=True)
        x = self.inp(torch.cat(((m + 5) / 2.5, voiced[..., None].float()), -1))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


@torch.inference_mode()
def bands(x: Tensor) -> Tensor:
    """(n,) samples -> (T, 6) dB in six bands every 1.45 ms, window 5.8 ms; row i is centred on (i + 0.5) * FINE."""
    n = 512
    y = F.pad(x[None, None], ((n - FINE) // 2, (n - FINE + 1) // 2), mode="reflect")[0, 0]
    out = []
    for a in range(0, len(x) // FINE, 40000):
        s = torch.stft(y[a * FINE:(a + 40000) * FINE + n - FINE], n, FINE, 256, torch.hann_window(256, device=x.device),
                       center=False, return_complex=True).abs().square()
        f = torch.arange(n // 2 + 1, device=x.device) * SR / n
        out.append(torch.stack([s[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(EDGES, EDGES[1:])], 1))
    return 10 * torch.log10(torch.cat(out)[: len(x) // FINE] + 1e-8)


# ---- 1. guess ------------------------------------------------------------------------------------------------------

def _db(e: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return 10 * np.log10((10 ** (e[:, lo:hi] / 10)).sum(1) + 1e-9)


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(x)]


def rise(e: np.ndarray, k: int = 3) -> np.ndarray:
    """dB gained around every point within 2 k steps, over the bands above 400 Hz; what is inaudible does not count."""
    q = np.maximum(e[:, 1:], e.max() - 62)
    c = np.cumsum(np.pad(q, ((k + 1, k), (0, 0)), mode="edge"), 0)
    after, before = (c[2 * k + 1:] - c[k + 1:-k]) / k, (c[k:-k - 1] - c[:-2 * k - 1]) / k
    d = after[: len(e)] - before[: len(e)]
    return (d * (0.6, 1, 1, 1, 0.6)).sum(1) / 4.2


def release(e: np.ndarray, a: float, b: float, lo: float, hi: float) -> float:
    """When the stop labelled from a to b seconds lets go; it is looked for between lo and hi."""
    i, j = max(0, int(lo * SR / FINE)), min(len(e), int(hi * SR / FINE))
    if j - i < 12:
        return (a + b) / 2
    level = _smooth(_db(e[i:j], 2, 6), 5)
    shut = int(level[: max(4, int((b - lo) * SR / FINE))].argmin())
    d = rise(e[i:j])
    d[: shut] = 0
    big = d.max()
    if big < 0.5:  # nothing is let go here
        return (a + b) / 2
    k = int(np.flatnonzero(d >= 0.55 * big)[0])
    while k + 1 < len(d) and d[k + 1] > d[k]:
        k += 1
    return (i + k + 0.5) * FINE / SR


def breaths(e: np.ndarray, voiced: np.ndarray, a: float, b: float, floor: float) -> tuple[float, float] | None:
    """The longest stretch of breath noise between a and b seconds."""
    i, j = int(a * SR / FINE), int(b * SR / FINE)
    if j - i < 60:
        return None
    x = _smooth(_db(e[i:j], 2, 5), 21)
    v = voiced[np.minimum(np.arange(i, j) * FINE // HOP, len(voiced) - 1)] > 0
    on = (x > floor + 9) & ~v
    cut = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    runs = []
    for p, q in zip(cut[::2], cut[1::2]):
        if runs and p - runs[-1][1] < 20:
            runs[-1][1] = q
        else:
            runs.append([p, q])
    p, q = max(runs, key=lambda r: r[1] - r[0], default=(0, 0))
    return ((i + p) * FINE / SR, (i + q) * FINE / SR) if q - p > 60 else None


def single(c: dict) -> dict:
    """A double consonant is one long sound, not two: addio has one closure. long marks it."""
    keep, long = [], []
    for i, p in enumerate(c["ph"]):
        if i and p == c["ph"][i - 1] and p not in phones.SYLLABIC and p not in (phones.SIL, phones.BREATH):
            long[-1] = 1
        else:
            keep.append(i), long.append(0)
    keys = ("ph", "t0", "word", "pitch", "kind", "notedur", "tech", "guess", "bad")
    return c | {k: [c[k][i] for i in keep] for k in keys if k in c} | dict(long=long)


def expand(c: dict, e: np.ndarray, voiced: np.ndarray) -> dict:
    """The clip with stops in two halves and rests split into silence and breath."""
    c = single(c)
    t = [*c["t0"], c["n"] / FPS]
    ph, word, pitch = c["ph"], c["word"], c["pitch"]
    out: list[tuple[str, float, int, int, int]] = []  # sound, start, word, pitch, index in the source
    rest = [p in (phones.SIL, phones.BREATH) for p in ph]
    quiet = [_db(e[int(t[i] * SR / FINE):int(t[i + 1] * SR / FINE)], 2, 5) for i in range(len(ph)) if rest[i]
             and t[i + 1] - t[i] > 0.03]
    floor = float(np.percentile(np.concatenate(quiet), 15)) if quiet else -70.0
    floor = max(floor, float(_db(e, 2, 5).max()) - 75)
    i = 0
    while i < len(ph):
        if rest[i]:
            j = i
            while j < len(ph) and rest[j]:
                j += 1
            air = breaths(e, voiced, t[i], t[j], floor)
            if air is None:
                out.append((phones.SIL, t[i], word[i], 0, i))
            else:
                if air[0] - t[i] > 0.01:
                    out.append((phones.SIL, t[i], word[i], 0, i))
                out.append((phones.BREATH, max(t[i], air[0]), word[i], 0, i))
                if t[j] - air[1] > 0.01:
                    out.append((phones.SIL, air[1], word[i], 0, i))
            i = j
            continue
        p = ph[i]
        if p in phones.SHUT:
            lo = max(t[i] - 0.05, out[-1][1] + 0.02 if out else 0.0)
            hi = min(t[i + 1] + 0.05, t[min(i + 2, len(ph))] - 0.02)
            r = release(e, t[i], t[i + 1], lo, hi)
            start = min(t[i], r - 0.012)
            if out and out[-1][0] in (phones.SIL, phones.BREATH):
                start = max(r - 0.06, out[-1][1] + 0.01)
            out.append((phones.SHUT[p], start, word[i], pitch[i], i))
            out.append((p, r, word[i], pitch[i], i))
        else:
            out.append((p, max(t[i], out[-1][1] + 0.006) if out else t[i], word[i], pitch[i], i))
        i += 1
    return _as_clip(c, out)


def _as_clip(c: dict, rows: list[tuple]) -> dict:
    at = [r[4] for r in rows]
    t0, last = [], -1.0
    for r in rows:
        last = max(float(r[1]), last + 0.003) if t0 else 0.0
        t0.append(round(last, 4))
    return {k: v for k, v in c.items() if k not in ("t0_source", "t0_model", "guess_source", "t1", "set")} | dict(
        ph=[r[0] for r in rows], t0=t0, word=[int(r[2]) for r in rows], pitch=[int(r[3]) for r in rows],
        **{k: [c[k][i] for i in at] for k in ("kind", "notedur", "tech", "guess", "long")},
        bad=[c["bad"][i] for i in at] if "bad" in c else [0] * len(at))


def respell(c: dict) -> dict:
    """What the labels lump together and the singers do not: un and vin."""
    if c["lang"] != "fr" or "txt" not in c:
        return c
    names = sorted(set(c["word"]))
    if len(names) != len(c["txt"]):
        return c
    ph = list(c["ph"])
    for w, x in zip(names, c["txt"]):
        at = [i for i, v in enumerate(c["word"]) if v == w]
        for i, q in zip(at, words.brun(x, [ph[i] for i in at])):
            ph[i] = q
    return c | dict(ph=ph)


# ---- sets ----------------------------------------------------------------------------------------------------------

class Set:
    """One packed set: sound and pitch as they are, labels as given."""

    def __init__(self, name: str, clips: list[dict] | None = None) -> None:
        d = SETS / name
        self.name, self.dir = name, d
        self.wave = np.memmap(d / "wave.i16", "<i2", "r")
        self.f0, self.voiced = np.fromfile(d / "f0.bin", "f4"), np.fromfile(d / "voiced.bin", "u1")
        self.clips = clips or json.loads((d / "clips.json").read_text("utf-8"))

    def sound(self, c: dict) -> np.ndarray:
        return np.asarray(self.wave[c["at"] * HOP:(c["at"] + c["n"]) * HOP])

    def cut(self, c: dict) -> slice:
        return slice(c["at"], c["at"] + c["n"])

    def _windows(self, size: int, lap: int, batch: int) -> Iterator[tuple[list[int], Tensor]]:
        """The whole set in windows of one length: this card compiles its programs anew for every other one."""
        n = len(self.voiced)
        at = [min(a, n - size) for a in range(0, max(1, n - lap), size - lap)]
        for i in range(0, len(at), batch):
            part = at[i:i + batch]
            full = part + part[-1:] * (batch - len(part))
            x = torch.from_numpy(np.stack([self.wave[a * HOP:(a + size) * HOP] for a in full]))
            yield part, x.cuda().float() / 32768

    def bands(self, size: int = 1024, lap: int = 8) -> np.ndarray:
        """Band energies of the whole set, eight rows a frame."""
        n, k = len(self.voiced), HOP // FINE
        out = np.empty((n * k, len(EDGES) - 1), np.float16)
        for at, x in self._windows(size, lap, 1):
            a, skip = at[0], lap // 2 if at[0] else 0
            out[(a + skip) * k:(a + size) * k] = bands(x[0]).half().cpu().numpy()[skip * k:]
        return out

    def heard(self, net: Ear, size: int = 1024, lap: int = 128, batch: int = 16) -> np.ndarray:
        """Log probabilities of every sound in the whole set, two rows a frame."""
        n = len(self.voiced)
        out = np.empty((2 * n, len(phones.SYMBOLS)), np.float16)
        for at, x in self._windows(size, lap, batch):
            v = torch.from_numpy(np.stack([self.voiced[a:a + size] for a in at + at[-1:] * (batch - len(at))])).cuda()
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                z = F.log_softmax(net(look(x), v.repeat_interleave(2, 1)).float(), -1).half().cpu().numpy()
            for a, y in zip(at, z):
                skip = lap if a else 0  # rows, half of the lap in frames
                out[2 * a + skip:2 * (a + size)] = y[skip:]
        return out

    def tracks(self) -> Iterator[tuple[dict, np.ndarray, np.ndarray]]:
        """Every clip with its band energies and voicing."""
        e, k = self.bands(), HOP // FINE
        for c in self.clips:
            yield c, e[c["at"] * k:(c["at"] + c["n"]) * k], self.voiced[self.cut(c)]

    def save(self, clips: list[dict]) -> None:
        (self.dir / "clips.json").write_text(json.dumps(clips, ensure_ascii=False), "utf-8")


def _expand(job: tuple) -> dict:
    c, e, v = job
    return expand(respell(c), e.astype(np.float32), v)


def guess(names: list[str], old: Path | None) -> None:
    """old: where the labels to begin with are, NAME/clips.json. Without it they are those of the set, of which a copy
    is kept (packed.json), because from here on clips.json changes."""
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        for name in names:
            t = time.time()
            first = (old or SETS) / name / ("clips.json" if old else "packed.json")
            if not old and not first.exists():
                shutil.copy(first.with_name("clips.json"), first)
            s = Set(name, json.loads(first.read_text("utf-8")))
            if any(p in phones.SHUT.values() for c in s.clips for p in c["ph"]):
                raise SystemExit(f"{first} tells closures from releases already: not the labels to begin with")
            out: list[dict] = []
            todo = s.tracks()
            while batch := list(islice(todo, 600)):
                out += pool.map(_expand, batch, chunksize=12)
            s.save(out)
            print(name, len(out), "clips", sum(len(c["ph"]) for c in out), "sounds", f"{time.time() - t:.0f} s",
                  flush=True)


# ---- 2. learn ------------------------------------------------------------------------------------------------------

def fine_labels(c: dict) -> np.ndarray:
    """The sound in every 5.8 ms step; 255 where nobody should learn from it."""
    n = 2 * c["n"]
    s = np.clip(np.round(np.array(c["t0"]) * RATE).astype(int), 0, n)
    ids = np.array([phones.ID[p] for p in c["ph"]])
    skip = np.maximum(c["guess"], c.get("bad", 0))
    out = np.repeat(np.where(skip, 255, ids), np.diff(np.append(s, n))).astype("u1")
    for a, b in c.get("holes", ()):
        out[int(a * RATE):int(b * RATE)] = 255
    return out


@torch.inference_mode()
def exam(net: Ear, sets: list[Set], labels: list[np.ndarray], same: Tensor, size: int) -> dict[str, float]:
    """The share of the time it is right, on clips it never learns from: as they are, and as old recordings."""
    rows = [(s, y, c["at"]) for s, y in zip(sets, labels) for c in s.clips[::50]
            if c["n"] >= size and c["at"] + size <= len(s.voiced)]
    rows = rows[:: max(1, len(rows) // 200)][:200]
    hit, use, dice = torch.zeros(2), 0, torch.Generator("cuda").manual_seed(0)
    net.eval()
    for i in range(0, len(rows) // 20 * 20, 20):
        part = rows[i:i + 20]
        w = torch.from_numpy(np.stack([s.wave[a * HOP:(a + size) * HOP] for s, _, a in part])).cuda().float() / 32768
        v = torch.from_numpy(np.stack([s.voiced[a:a + size] for s, _, a in part])).cuda().repeat_interleave(2, 1)
        y = torch.from_numpy(np.stack([y[2 * a:2 * (a + size)] for _, y, a in part]).astype(np.int64)).cuda()
        ok = y != 255
        for k, x in enumerate((w, wear(w, dice, draw(dice, len(w), later="apart")))):
            with torch.autocast("cuda", torch.bfloat16):
                z = net(look(x), v).argmax(-1)
            hit[k] += (same[torch.where(ok, y, 0), z] & ok).sum().item()
        use += ok.sum().item()
    net.train()
    return dict(zip(("clean", "old"), (hit / use).tolist()))


def learn(names: list[str], steps: int, more: bool, lr: float) -> None:
    sets = [Set(n) for n in names]
    size = 512  # frames of 11.6 ms, twice as many steps
    rows, p = [], []
    heavy = {"it": 2.5, "de": 1.3, "fr": 1.3, "vs": 0.5, "zh": 0.7, "m4": 0.25}
    labels = [np.concatenate([fine_labels(c) for c in s.clips]) for s in sets]
    for k, s in enumerate(sets):
        end = len(s.voiced)
        assert len(labels[k]) == 2 * end, (s.name, len(labels[k]), end)
        for i, c in enumerate(s.clips):
            if i % 50 and c["at"] + size < end:
                rows.append((k, c["at"], min(c["n"], end - size - c["at"])))
                p.append(c["n"] * heavy.get(s.name, 1.0))
    p = np.array(p) / np.sum(p)
    net = Ear().cuda()
    if more:
        net.load_state_dict(torch.load(need(MODELS / "ear.pt"), weights_only=True)["net"])
    for b in net.blocks:
        b.compile()
    opt = torch.optim.AdamW(net.parameters(), lr, betas=(0.9, 0.98), weight_decay=0.05, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.05)
    rng = np.random.default_rng(3 + more)
    same = torch.eye(len(phones.SYMBOLS), dtype=torch.bool)
    for a, b in (("e", "ɛ"), ("o", "ɔ"), ("s", "z"), ("ts", "dz"), ("ts|", "dz|")):  # Italian labels mix these up
        same[phones.ID[a], phones.ID[b]] = same[phones.ID[b], phones.ID[a]] = True
    same = same.cuda()
    weight = torch.full((len(phones.SYMBOLS),), 2.0, device="cuda")
    weight[torch.from_numpy(np.r_[VOWELS, SP, AP])] = 1.0
    t0, run, right = time.time(), 0.0, 0.0
    dice = torch.Generator("cuda").manual_seed(3 + more)
    for i in range(steps):
        if i % 1000 == 0 or i == steps - 1:
            print(i, "held-out", " ".join(f"{k} {v:.3f}" for k, v in exam(net, sets, labels, same, size).items()),
                  flush=True)
        pick = [rows[j] for j in rng.choice(len(rows), 20, p=p)]
        at = [(k, a + int(rng.integers(max(1, n)))) for k, a, n in pick]
        w = torch.from_numpy(np.stack([sets[k].wave[a * HOP:(a + size) * HOP] for k, a in at])).cuda().float() / 32768
        v = torch.from_numpy(np.stack([sets[k].voiced[a:a + size] for k, a in at])).cuda().repeat_interleave(2, 1)
        y = torch.from_numpy(np.stack([labels[k][2 * a:2 * (a + size)] for k, a in at]).astype(np.int64)).cuda()
        it = torch.tensor([sets[k].name in ("it", "vs") for k, _ in at], device="cuda")
        w[::3] = wear(w[::3], dice, draw(dice, len(w[::3]), later="apart"))
        m = look(w)
        m[1::3] = spoil(m[1::3])
        v = v * (torch.rand(len(v), 1, device="cuda") > 0.1)
        with torch.autocast("cuda", torch.bfloat16):
            z = net(m, v)
        lp = F.log_softmax(z.float(), -1)
        use = y != 255
        y = torch.where(use, y, 0)
        one = F.one_hot(y, lp.shape[-1]).bool()
        ok = torch.where(it[:, None, None], same[y], one)
        ce = -0.94 * lp.masked_fill(~ok, -1e9).logsumexp(-1) - 0.06 * lp.mean(-1)
        # an edge that is wrong by a step should not count much, a wrong sound should; consonants are short
        much = use * weight[y]
        loss = (torch.minimum(ce, 4 + 0.15 * ce) * much).sum() / much.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if i % 100 == 0:
            polite.wait()
        if i % 20 == 0:
            hit = (ok.gather(2, lp.argmax(-1)[..., None])[..., 0] & use).sum() / use.sum()
            run = loss.item() if i == 0 else 0.95 * run + 0.05 * loss.item()
            right = hit.item() if i == 0 else 0.95 * right + 0.05 * hit.item()
        if i % 250 == 0 or i == steps - 1:
            print(i, f"loss {run:.3f} right {right:.3f} {time.time() - t0:.0f}s", flush=True)
        if i % 1000 == 999 or i == steps - 1:
            torch.save(dict(net=net.state_dict(), step=i), MODELS / "ear.pt")


def load(device: str = "cuda") -> Ear:
    net = Ear()
    net.load_state_dict(torch.load(need(MODELS / "ear.pt"), weights_only=True, map_location="cpu")["net"])
    return net.to(device).eval()


@torch.inference_mode()
def hear(net: Ear, x: Tensor, voiced: Tensor, longest: int = 4096) -> Tensor:
    """(n,) samples, (n // 512,) voiced -> (2 * n // 512, symbols) log probabilities."""
    n = len(voiced)
    m, v = look(x[None, : n * HOP]), voiced.repeat_interleave(2)[None]
    # no recording is that quiet, so the ear never met it, and would say anything
    still = x[: n * HOP].reshape(2 * n, -1).abs().amax(1) < 1e-5
    out, lap = [], 256
    a = 0
    while True:  # long recordings in overlapping pieces
        b = min(2 * n, a + longest)
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type != "cpu"):
            z = net(m[:, a:b], v[:, a:b])
        z = F.log_softmax(z.float(), -1)[0]
        out.append(z[lap // 2 if a else 0: None if b == 2 * n else longest - lap // 2])
        if b == 2 * n:
            z = torch.cat(out)
            # a breath through an open mouth has the colour of a vowel, but no voice
            mute = F.max_pool1d(voiced[None, None].float(), 5, 1, 2)[0, 0].repeat_interleave(2) == 0
            z[:, torch.from_numpy(VOWELS).to(z.device)] -= 3.0 * mute[:, None]
            z = F.log_softmax(z, -1).masked_fill(still[:, None], -12.0)
            z[still, SP] = 0.0
            return z
        a = b - lap


# ---- 3. lay --------------------------------------------------------------------------------------------------------

VOWELS = np.array([i for i, p in enumerate(phones.SYMBOLS) if p in phones.SYLLABIC])
SHUTS = np.array([i for i, p in enumerate(phones.SYMBOLS) if p[-1] == "|"])
OTHER = np.array([i for i in range(len(phones.SYMBOLS)) if i not in (SP, AP) and i not in set(VOWELS) | set(SHUTS)])
ANY, MORE = "*", "+"  # singing that no label mentions; a vowel after the last consonant of a word, as in belle
# what the labels of a language mix up: the ear may choose
VARIANTS = {k: {"e": ("e", "ɛ"), "ɛ": ("ɛ", "e"), "o": ("o", "ɔ"), "ɔ": ("ɔ", "o"), "s": ("s", "z"), "z": ("z", "s"),
                "ts": ("ts", "dz"), "ts|": ("ts|", "dz|")} for k in ("it", "la")}
VARIANTS["de"] = {a + x: (a + x, b + x) for p in "ptkc" for a, b in ((p, p + "ʰ"), (p + "ʰ", p)) for x in ("", "|")}


def _near() -> np.ndarray:
    """How alike any two sounds are, as the logarithm of a share: 0 the same, -0.3 s and z, -1 p and k, below -2 what
    nobody takes for each other. The ear hesitates between neighbours, and that does not make a label wrong."""
    much = dict(consonant=2, vowel=2, height=1.5, height2=1.5, back=.75, back2=.75, round=.4, round2=.4, nasalized=.6,
                reduced=.3, voiced=.6, aspirated=.6, palatalized=.4, labialized=.4, tense=.3, syllabic=.3, glide=.5,
                shut=8, silence=8, breath=8)
    v = np.array(phones.VECTORS) * [much.get(f, 1.0) for f in phones.FEATURES]
    d = np.abs(v[:, None] - v[None]).sum(-1)
    for a, b in (("j", "i ɪ y e"), ("w", "u ʊ o"), ("ɥ", "y ʏ ø i"), ("ɰ", "ɯ u"), ("n̩", "ə"), ("m̩", "ə")):
        for q in b.split():
            i, j = phones.ID[a], phones.ID[q]
            d[i, j] = d[j, i] = 1.0
    return -0.5 * d


NEAR = _near()
FAR = -1.8  # beyond this something else was sung


@lru_cache
def _spoken(lang: str) -> np.ndarray:
    return np.array([phones.ID[p] for p in (phones.SIL, phones.BREATH, *phones.states(inventory(lang)))])


def among(lp: np.ndarray, lang: str) -> np.ndarray:
    """Log probabilities among the sounds of one language."""
    use = _spoken(lang)
    top = lp[:, use].max(1, keepdims=True)
    return np.minimum(lp - top - np.log(np.exp(lp[:, use] - top).sum(1, keepdims=True)), 0)


def emission(lp: np.ndarray, ph: list[str], lang: str) -> np.ndarray:
    """How well every known sound fits every step. A wrong vowel is still a vowel: some labels name the wrong one, and
    that must not push the rest of the word out of place."""
    v = VARIANTS.get(lang, {})
    use = _spoken(lang)
    known = [phones.ID.get(p, SP) for p in ph]
    e = np.log(np.exp(lp[:, use]) @ np.exp(NEAR[np.ix_(use, known)]) + 1e-6)
    e = np.maximum(e, np.stack([lp[:, [phones.ID[q] for q in v.get(p, (p,)) if q in phones.ID]].max(1, initial=-11.0)
                                for p in ph], 1))
    e[:, [p not in phones.ID for p in ph]] = -11.0
    back = {k: np.logaddexp.reduce(lp[:, i], 1) - less for k, i, less in
            (("v", VOWELS, 1.2), ("s", SHUTS, 1.2), ("c", OTHER, 2.5), ("r", np.array([SP, AP]), 1.5),
             (ANY, use[2:], 3.0), (MORE, np.intersect1d(use, VOWELS), 1.3))}
    kind = [p if p in (ANY, MORE) else "r" if p in (phones.SIL, phones.BREATH) else "s" if p[-1] == "|" else
            "v" if p in phones.SYLLABIC else "c" for p in ph]
    return np.maximum(np.maximum(e, np.stack([back[k] for k in kind], 1)), -11.0)


def viterbi(jobs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    """For every (emit, optional, least, toll) the start step of every state, -1 for one left out.

    emit (T, S): the states in their order; optional: may be left out; least: how many steps a state lasts; toll: what
    it costs to enter it. All jobs walk through time together, because a step costs the same for one state as for a
    thousand.
    """
    own, last, src, begin, size, count = [], [], [], [], [], []
    n = states = 0
    for emit, optional, least, _ in jobs:
        # a state that must last k steps becomes k states in a row that share its score
        ends = np.cumsum(least) + n - 1
        for k in range(len(least)):  # entered from the last step of the one before, or over optional ones
            enter, j = [], k - 1
            while j >= 0:
                enter.append(ends[j])
                if not optional[j]:
                    break
                j -= 1
            src.append(enter)
            begin.append(j < 0)
        own.append(np.repeat(np.arange(len(least)), least) + states)
        tail = np.zeros(least.sum(), bool)
        tail[ends - n] = True
        last.append(tail)
        n += int(least.sum())
        states += len(least)
        size.append(len(emit)), count.append(len(least))
    own, last = np.concatenate(own), np.concatenate(last)
    heads = np.flatnonzero(np.r_[True, own[1:] != own[:-1]])
    wide = np.full((states, max(1, max(map(len, src)))), n)  # n: nowhere
    for k, v in enumerate(src):
        wide[k, :len(v)] = v
    steps = max(size)
    x = np.zeros((steps, states), np.float32)
    until = np.zeros(states, int)
    at = 0
    toll = np.concatenate([j[3] for j in jobs]).astype(np.float32)
    for (emit, *_), t in zip(jobs, size):
        x[:t, at:at + emit.shape[1]] = emit
        until[at:at + emit.shape[1]] = t
        at += emit.shape[1]
    until, x = until[own], x[:, own]
    best = np.full(n + 1, -np.inf, np.float32)
    begin = np.array(begin)
    best[heads[begin]] = x[0, heads[begin]] - toll[begin]
    came = np.empty((steps, n), np.int32)
    came[0] = me = np.arange(n)
    rows = np.arange(states)
    for i in range(1, steps):
        live = until > i
        stay = np.where(last | ~live, best[:-1], -np.inf)  # only the last of a row may repeat
        move = np.r_[-np.inf, best[:-2]].astype(np.float32)
        cand = best[wide]
        which = cand.argmax(1)
        move[heads] = cand[rows, which] - toll
        back = me - 1
        back[heads] = wide[rows, which]
        up = (move > stay) & live
        came[i] = np.where(up, back, me)
        best[:-1] = np.where(up, move, stay) + x[i]
    ends = np.flatnonzero(last)
    out, at = [], 0
    for (_, optional, *_), t, m in zip(jobs, size, count):
        k, tails = at + m - 1, []
        while k >= at:
            tails.append(ends[k])
            if not optional[k - at]:
                break
            k -= 1
        j = max(tails, key=lambda q: best[q])
        starts = np.full(m, -1)
        for i in range(t - 1, 0, -1):
            q = came[i, j]
            if q != j and own[q] != own[j]:
                starts[own[j] - at] = i
            j = q
        starts[own[j] - at] = 0
        out.append(starts)
        at += m
    return out


def sharpen(e: np.ndarray, ph: list[str], t0: np.ndarray, reach: float = 0.013) -> np.ndarray:
    """Move every sharp edge to where the spectrum changes most, at most `reach` seconds away."""
    q = np.maximum(e, e.max() - 62)
    k = 3
    c = np.cumsum(np.pad(q, ((k + 1, k), (0, 0)), mode="edge"), 0)
    after, before = (c[2 * k + 1:] - c[k + 1:-k]) / k, (c[k:-k - 1] - c[:-2 * k - 1]) / k
    d = (after[: len(e)] - before[: len(e)])
    out = t0.copy()
    for i in range(1, len(ph)):
        a, b = ph[i - 1], ph[i]
        up = b not in phones.SYLLABIC and a[-1:] == "|" and b == a[:-1]
        soft = (a in phones.SYLLABIC or a in GLIDE) and (b in phones.SYLLABIC or b in GLIDE)
        quiet = {a, b} <= {phones.SIL, phones.BREATH}
        if soft or quiet:
            continue
        at = t0[i] * SR / FINE - 0.5
        lo, hi = int(np.ceil(at - reach * SR / FINE)), int(at + reach * SR / FINE)
        lo, hi = max(lo, int(out[i - 1] * SR / FINE) + 2, 0), min(hi, len(e) - 1)
        if i + 1 < len(ph):
            hi = min(hi, int(t0[i + 1] * SR / FINE) - 2)
        if hi <= lo:
            continue
        w = d[lo:hi + 1]
        if up:  # a release is a rise above 400 Hz
            score = (w[:, 1:] * (0.6, 1, 1, 1, 0.6)).sum(1)
        else:
            score = np.abs(w * (0.7, 1, 1, 1, 0.8, 0.5)).sum(1)
        score = score - 0.35 * np.abs(np.arange(lo, hi + 1) - at)  # nearer is likelier
        out[i] = (lo + int(score.argmax()) + 0.5) * FINE / SR
    return out


GLIDE = {"j", "w", "ɥ", "ɹ", "ɰ", "ɻ"}
VOICELESS = {p for p in phones.SHUT if not phones.VECTORS[phones.ID[p]][phones.FEATURES.index("voiced")]}


def topology(c: dict) -> tuple[list[str], np.ndarray, list[int]]:
    """The sounds of a clip, what may be missing, and which label each of them comes from.

    A rest is silence, breath, silence. Not every word is in the labels: in a rest and between two words there may be
    singing that nobody mentions, and a word may end in a vowel that is not written.
    """
    ph, opt, src = [], [], []
    i, p, word = 0, c["ph"], c["word"]
    rest = (phones.SIL, phones.BREATH)

    def maybe(*what: str) -> None:
        for q in what:
            ph.append(q), opt.append(True), src.append(i)

    if p[0] not in rest:
        maybe(ANY)
    while i < len(p):
        if p[i] in rest:
            maybe(phones.SIL, phones.BREATH, phones.SIL, ANY, phones.SIL, phones.BREATH, phones.SIL)
            while i < len(p) and p[i] in rest:
                i += 1
            continue
        ph.append(p[i]), opt.append(False), src.append(i)
        last = i + 1 == len(p)
        if last or word[i + 1] != word[i]:
            if p[i] not in phones.SYLLABIC and (last or p[i + 1] not in phones.SYLLABIC):
                maybe(MORE)
            if last or p[i + 1] not in rest:
                maybe(ANY)
        i += 1
    return ph, np.array(opt), src


def _lay(jobs: list[tuple]) -> list[dict]:
    """New times for clips, and which of their sounds the recording does not confirm."""
    ready = [_prepare(*j) for j in jobs]
    todo = [i for i, q in enumerate(ready) if q["least"][~q["opt"]].sum() <= len(q["x"])]
    laid = viterbi([tuple(ready[i][k] for k in ("x", "opt", "least", "toll")) for i in todo]) if todo else []
    found = dict(zip(todo, laid))
    return [_finish(j, q, found[i]) if i in found else j[4] | dict(
        **{k: [-11.0] * len(j[4]["ph"]) for k in ("sure", "fit")}, bad=[1] * len(j[4]["ph"]),
        long=j[4].get("long", [0] * len(j[4]["ph"])))
            for i, (j, q) in enumerate(zip(jobs, ready))]


def sung(e: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """The steps in which somebody sings, whatever the ear thinks of them: there is a voice, not much weaker than the
    loud parts of the line."""
    level = _db(e, 0, 4).reshape(2 * len(voiced), -1).mean(1)
    return (np.repeat(voiced, 2) > 0) & (level > np.percentile(level, 95) - 12)


def _prepare(lp: np.ndarray, e: np.ndarray, voiced: np.ndarray, f0: np.ndarray, c: dict, pull: float) -> dict:
    """How well every sound fits every step."""
    lp = lp.astype(np.float32)
    # held vowels of some high voices are silence to the ear: it took whole phrases for a rest, learnt so from its own
    # labels, and squeezed the words into what was left
    lp[np.ix_(sung(e.astype(np.float32), voiced), (SP, AP))] = -12.0
    lp = among(lp, c["lang"])
    ph, opt, src = topology(c)
    x = emission(lp, ph, c["lang"])
    t = (np.arange(len(x)) + 0.5) / RATE
    a = np.array(c["t0"])
    b = np.append(a[1:], c["n"] / FPS)
    word, g = np.array(c["word"]), np.array(c["guess"], bool)
    for w in np.unique(word[g]):
        k = np.flatnonzero(word == w)
        a[k], b[k] = a[k].min(), b[k].max()
    rest = np.array([p in (phones.SIL, phones.BREATH) for p in ph])
    if "within" in c:
        far = np.maximum(np.maximum(c["within"][src, 0] - t[:, None], t[:, None] - c["within"][src, 1]) - 0.08, 0)
        x = x - np.minimum(pull * far, 8.0)
    elif pull:
        lo, hi = a[src], b[src]
        for i in np.flatnonzero(rest):  # a rest is one place, whatever is in it
            m = src[i]
            while m + 1 < len(c["ph"]) and c["ph"][m + 1] in (phones.SIL, phones.BREATH):
                m += 1
            hi[i] = b[m]
        far = np.maximum(np.maximum(lo[None] - t[:, None], t[:, None] - hi[None]) - 0.08, 0)
        x = x - np.minimum(pull * far, 8.0) * (np.array(ph) != ANY)
    midi = 69 + 12 * np.log2(np.repeat(f0, 2) / 440)
    note = np.array([c["pitch"][k] for k in src], float)
    vowel = np.array([p in phones.SYLLABIC for p in ph]) & (note > 0)
    off = np.minimum(np.abs(midi[:, None] - note[None]), 3.0)
    x = x - 0.25 * off * vowel * (np.repeat(voiced, 2)[:, None] > 0)
    least = np.array([{ANY: 12, MORE: 6}.get(p) or (4 if r else 3 if p in phones.SYLLABIC else 2)
                      for p, r in zip(ph, rest)])
    toll = np.array([{ANY: 8.0, MORE: 3.0}.get(p, 0.0) for p in ph])
    return dict(lp=lp, ph=ph, src=src, rest=rest, x=x, opt=opt, least=least, toll=toll)


def _finish(job: tuple, ready: dict, s: np.ndarray) -> dict:
    e, c = job[1].astype(np.float32), job[4]
    lp, ph, src, rest = (ready[k] for k in ("lp", "ph", "src", "rest"))
    keep = np.flatnonzero(s >= 0)
    start = s[keep] / RATE
    names = [ph[k] for k in keep]
    start = sharpen(e, [{ANY: phones.SIL, MORE: "ə"}.get(p, p) for p in names], start)
    end = np.append(start[1:], c["n"] / FPS)
    v = VARIANTS.get(c["lang"], {}) | {
        MORE: [phones.SYMBOLS[i] for i in np.intersect1d(_spoken(c["lang"]), VOWELS)]}
    rows, sure, fit, holes = [], [], [], []
    use = _spoken(c["lang"])
    for k, p, u, w in zip(keep, names, start, end):
        i, j = int(round(u * RATE)), int(round(w * RATE))
        q = lp[min(i, len(lp) - 1):max(j, i + 1)]
        if p == ANY:
            rows.append((phones.SIL, u, -1, 0, src[k])), sure.append(-11.0), fit.append(-11.0)
            holes.append((round(float(u), 3), round(float(w), 3)))
            continue
        p = max(v.get(p, (p,)), key=lambda z: q[:, phones.ID[z]].mean() + (0.3 if z == p else 0))
        cand = [phones.ID[p]] + ([SP, AP] if rest[k] else [])
        # the best third of its steps decides whether the sound is there at all, and whether something like it is
        best = np.logaddexp.reduce(q[:, cand], 1)
        like = best if rest[k] else np.log(np.exp(q[:, use]) @ np.exp(NEAR[use, phones.ID[p]]) + 1e-6)
        rows.append((p, u, c["word"][src[k]], 0 if rest[k] else c["pitch"][src[k]], src[k]))
        for out, z in ((sure, best), (fit, like)):
            out.append(round(float(np.sort(z)[-max(1, len(q) // 3):].mean()), 2))
    # a stop after a rest: silence is not closure. It begins with the hum, or 60 ms before the release
    odd = set()
    for i in range(1, len(rows) - 1):
        if rows[i][0][-1] == "|" and rows[i - 1][0] in (phones.SIL, phones.BREATH) and names[i - 1] != ANY:
            r, begin = rows[i + 1][1], rows[i][1]
            low = _smooth(e[:, 0], 9)
            u = np.arange(max(0, int((r - 0.25) * SR / FINE)), max(1, int((r - 0.004) * SR / FINE)))
            after = low[int(r * SR / FINE):int((r + 0.12) * SR / FINE)]
            humming = len(u) > 8 and len(after) and low[u[-8:]].mean() > after.max() - 32
            if humming and rows[i + 1][0] in VOICELESS:  # nobody hums before a k: a word is missing in the labels
                odd |= {i - 1, i}
            elif humming:
                on = low[u] > after.max() - 34
                k = len(on) - 1
                while k > 0 and on[k - 1]:
                    k -= 1
                begin = u[k] * FINE / SR
            else:
                begin = r - 0.06
            begin = min(max(begin, rows[i - 1][1] + 0.012), r - 0.004)
            rows[i] = (rows[i][0], begin, *rows[i][2:])
    out = _as_clip(c, rows)
    return out | dict(guess=[0] * len(rows), sure=sure, fit=fit, bad=[2 * int(i in odd) for i in range(len(rows))],
                      long=[int(x and p not in (ANY, MORE)) for x, p in zip(out["long"], names)],
                      holes=holes + _holes(lp, out))


def _holes(lp: np.ndarray, c: dict) -> list[tuple[float, float]]:
    """Seconds where something is sung that no label mentions: consonants in a held vowel, words in a rest, vowels in
    a consonant."""
    p = np.exp(lp)
    vowel, rest = p[:, np.intersect1d(_spoken(c["lang"]), VOWELS)].sum(1), p[:, [SP, AP]].sum(1)
    edge = np.round(np.append(c["t0"], len(lp) / RATE) * RATE).astype(int)
    out = []
    for q, a, b in zip(c["ph"], edge, edge[1:]):
        still, held = q in (phones.SIL, phones.BREATH), q in phones.SYLLABIC
        away = 4 if still or held else 2
        a, b = a + away, b - away
        if b - a < 8:
            continue
        on = np.r_[False, rest[a:b] < 0.15 if still else vowel[a:b] < 0.15 if held else vowel[a:b] > 0.6, False]
        for u, v in zip(np.flatnonzero(on[1:] & ~on[:-1]), np.flatnonzero(on[:-1] & ~on[1:])):
            if v - u >= (12 if still else 6 if held else 8):
                out.append((round((a + u - away) / RATE, 3), round((a + v + away) / RATE, 3)))
    return out


def judge(clips: list[dict]) -> list[dict]:
    """Mark what the recordings do not confirm. At most half of what one singer sings of a kind: a sound that the ear
    does not know yet would otherwise never be learnt."""
    seen = defaultdict(list)
    for c in clips:
        for p, z in zip(c["ph"], c["fit"]):
            seen[c["singer"], p].append(z)
    low = {k: min(FAR, float(np.median(v))) for k, v in seen.items()}
    return [c | dict(bad=[int(b > 0 or z < low[c["singer"], p]) for p, z, b in zip(c["ph"], c["fit"], c["bad"])])
            for c in clips]


def lay(names: list[str], pull: float, look_only: bool = False) -> None:
    net = load()
    with ProcessPoolExecutor(12, mp_context=get_context("spawn")) as pool:
        for name in names:
            t = time.time()
            s = Set(name)

            lp = s.heard(net)

            def jobs() -> Iterator[tuple]:
                for c, e, v in s.tracks():
                    yield lp[2 * c["at"]:2 * (c["at"] + c["n"])], e, v, s.f0[s.cut(c)], c, pull

            out: list[dict] = []
            todo = jobs()
            while batch := list(islice(todo, 768)):
                order = sorted(range(len(batch)), key=lambda i: batch[i][4]["n"])  # equal lengths go together
                part = [order[i:i + 32] for i in range(0, len(order), 32)]
                done = dict(zip(order, (c for v in pool.map(_lay, [[batch[i] for i in p] for p in part]) for c in v)))
                out += [done[i] for i in range(len(batch))]
            out = judge(out)
            move = []
            for a, b in zip(s.clips, out):  # by how much did the edges move?
                p = [x for x, q in zip(a["t0"], a["ph"]) if q not in (phones.SIL, phones.BREATH)]
                q = [x for x, q in zip(b["t0"], b["ph"]) if q not in (phones.SIL, phones.BREATH)]
                if len(p) == len(q):
                    move += np.abs(np.array(p) - q).tolist()
            bad = np.concatenate([c["bad"] for c in out])
            if not look_only:
                s.save(out)
            q = np.percentile(np.array(move) * 1000, (50, 75, 90, 95, 99))
            print(name, len(out), "clips; edges moved, 50/75/90/95/99 %: " + "/".join(f"{x:.0f}" for x in q)
                  + f" ms; not confirmed {bad.mean():.1%}; {time.time() - t:.0f} s", flush=True)


def place(lp: np.ndarray, e: np.ndarray, said: list[list[str]], n: int, lang: str, at: list[list[float]] = (),
          begins: list[float | None] = ()) -> dict:
    """Lay known words over a recording of n frames. Between any two of them there may be a rest.

    at: for every word the seconds at which its vowels begin, to a tenth of a second, or [] where that is not known.
    begins: the same for the word itself, or None. It may also begin later, after a rest: recognisers take that to the
    word."""
    told = any(at) or any(t is not None for t in begins)
    rows = [(phones.SIL, -1)]
    when: list[float | None] = [None]  # where a sound is known to begin
    loose: list[int] = []  # rests that may go on after the sound behind them could have begun
    for w, ph in enumerate(said):
        q = phones.states(ph)
        known = iter(at[w] if at else ())
        rows += [(p, w) for p in q] + [(phones.SIL, -1)]
        some = [next(known, None) if p in phones.SYLLABIC else None for p in q]
        if begins and begins[w] is not None and some[0] is None:
            some[0], loose = begins[w], [*loose, len(when) - 1]
        when += [*some, None]
    m = len(rows)
    c = dict(id="recording", ph=[r[0] for r in rows], word=[r[1] for r in rows], t0=[0.0] * m, n=n, lang=lang,
             guess=[0] * m, bad=[0] * m, pitch=[0] * m, kind=[2] * m, notedur=[0] * m, tech=[0] * m, long=[0] * m)
    if told:  # nothing lies before the sound that was, or after the one that comes
        lo = np.maximum.accumulate([0.0 if t is None else t for t in when])
        hi = np.minimum.accumulate([n / FPS if t is None else t for t in when[::-1]])[::-1]
        hi = np.append(hi[1:], n / FPS)
        hi[loose] = hi[np.array(loose, int) + 1]
        c["within"] = np.stack([lo, hi], 1)
    still = np.zeros(n)
    c = _lay([(lp, e, still, np.full(n, 440.0), c, 25.0 if told else 0.0)])[0]
    c.pop("within", None)
    return c | dict(bad=[int(b > 0 or z < FAR) for b, z in zip(c["bad"], c["fit"])])


def inventory(lang: str) -> list[str]:
    """The sounds that the singers of a language make."""
    known = json.loads((Path(__file__).parent / "inventory.json").read_text("utf-8"))
    return known.get(lang) or sorted({p for v in known.values() for p in v}, key=phones.SYMBOLS.index)


def write_down(lp: np.ndarray, n: int, lang: str = "", change: float = 5.0) -> dict:
    """The sounds of a recording whose words nobody gives: the likeliest string, where every change has its price."""
    use = [phones.SIL, phones.BREATH, *(q for p in inventory(lang) for q in phones.states([p]))]
    ids = np.array([phones.ID[p] for p in use])
    x = among(lp, lang)[:, ids]
    k = len(use)
    price = np.full((k, k), change)  # from, to
    for j, q in enumerate(use):
        if q in phones.SHUT:  # a stop is let go only after it was closed, and a closure opens into its own stop
            price[:, j] = np.inf
            price[use.index(phones.SHUT[q]), j] = 0.5
            price[use.index(phones.SHUT[q]), :j] = price[use.index(phones.SHUT[q]), j + 1:] = np.inf
    np.fill_diagonal(price, 0)
    best, came = x[0].copy(), np.zeros((len(x), k), np.int32)
    for i in range(1, len(x)):
        z = best[:, None] - price
        came[i] = z.argmax(0)
        best = z[came[i], np.arange(k)] + x[i]
    path = np.zeros(len(x), int)
    path[-1] = int(best.argmax())
    for i in range(len(x) - 1, 0, -1):
        path[i - 1] = came[i, path[i]]
    at = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
    ph = [use[path[i]] for i in at]
    word, w = [], -1
    for i, p in enumerate(ph):  # a syllable a word
        w += p in (phones.SIL, phones.BREATH) or i == 0 or p not in phones.SYLLABIC and ph[i - 1] in phones.SYLLABIC \
            or ph[i - 1] in (phones.SIL, phones.BREATH)
        word.append(int(w))
    m = len(ph)
    return dict(id="recording", ph=ph, t0=(at / RATE).round(4).tolist(), word=word, n=n, lang=lang, guess=[0] * m,
                bad=[0] * m, pitch=[0] * m, kind=[2] * m, notedur=[0] * m, tech=[0] * m, long=[0] * m)


def write(names: list[str]) -> None:
    """Rank every sound by how plainly it was heard among all that its singer sings of the kind, or among all singers'
    if those are few, and spread the labels over the frames."""
    clips = {n: json.loads((SETS / n / "clips.json").read_text("utf-8")) for n in names}
    sure = defaultdict(list)
    for c in (c for v in clips.values() for c in v):
        for p, z in zip(c["ph"], c["sure"]):
            sure[p].append(z)
            sure[c["singer"], p].append(z)
    order = {p: np.sort(v) for p, v in sure.items()}
    steps = {p: np.percentile(v, np.arange(101)).round(3).tolist() for p, v in order.items()
             if isinstance(p, str) and len(v) >= 30}
    (MODELS / "plain.json").write_text(json.dumps(steps, ensure_ascii=False), "utf-8")

    def rank(own: np.ndarray, everyone: np.ndarray, z: float) -> int:
        v = own if len(own) >= 20 else everyone
        return 1 + int(253.9 * (np.searchsorted(v, z, "left") + np.searchsorted(v, z, "right")) / 2 / len(v))

    for n, v in clips.items():
        for c in v:
            c["clear"] = [rank(order[c["singer"], p], order[p], z) for p, z in zip(c["ph"], c["sure"])]
        write_labels(n, v)
        print(n, len(v), "clips written", flush=True)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=("guess", "learn", "lay", "write"))
    a.add_argument("sets", nargs="+")
    a.add_argument("--steps", type=int, default=4000)
    a.add_argument("--lr", type=float, default=8e-4)
    a.add_argument("--more", action="store_true")
    a.add_argument("--pull", type=float, default=0.3, help="how strongly the old labels hold a sound in its place")
    a.add_argument("--old", type=Path, help="guess: a folder with other labels to begin with")
    o = a.parse_args()
    if o.what == "write":
        write(o.sets)
        return
    polite.claim()
    if o.what == "guess":
        guess(o.sets, o.old)
    elif o.what == "learn":
        learn(o.sets, o.steps, o.more, o.lr)
    else:
        lay(o.sets, o.pull)


if __name__ == "__main__":
    main()

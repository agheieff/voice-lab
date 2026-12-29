"""Through which medium has a recording come? How far it reaches, its noise, hum and crackle, how much it bends.

    python -m vox.like_medium FILE [FROM TO]          prints what to write under "medium": vox.wear understands it
    python -m vox.like_medium learn MANY [MUSIC]      teaches it again, from so many singers of the sets sent through
                                                      media by chance, two in three with an orchestra from a folder

The hum of the mains, clicks, a copyist's filter and whatever comes back with every turn of a disc are seen outright
(vox/medium_marks.py), or not at all. The noise shows between the overtones and in the rests, the bent waves in their
missing peaks; how that hangs together with what was asked for, and how sure one can be, a few small networks have
learnt. Where a voice has nothing, nobody can say whether the medium has taken it: then the error is as large as media
differ anyway, and what is usual is taken instead (like.fill).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import medium_marks as mm
from .audio import SR, load
from .like import Case, Pair, fill
from .paths import given, plainly
from .wear import KINDS, Medium, draw, loud, wear

NOISE = (60, 200, 600, 2000, 4500, 9000)  # Hz at which the noise is told
SEEN = {  # outright, or left out
    "clicks": ("in a second", "ratio"), "click": ("dB, the peak of the middle one", "plain"),
    "swish": ("dB between the loudest and the softest noise of a turn", "plain"), "turn": ("turns a minute", "ratio"),
    "hum": ("dB", "plain"), "mains": ("Hz", "ratio"),
    "cut": ("Hz, above which there is nothing at all", "ratio"), "mono": ("1: both sides are the same", "plain")}
LEARNT = {
    "low": ("Hz, where the bass is 3 dB down", "ratio"), "low_steep": ("dB an octave", "ratio"),
    "top": ("Hz, where the treble is 3 dB down", "ratio"), "top_steep": ("dB an octave", "ratio"),
    "bend": ("% of overtones", "ratio"), "follow": ("dB in one hertz against the sound of the moment", "plain"),
    **{f"noise {f}": ("dB in one hertz against the loud parts", "plain") for f in NOISE}}
NUMBERS = LEARNT | SEEN
LEAST = dict(bend=0.3, follow=-110.0) | {f"noise {f}": -125.0 for f in NOISE}  # less is nothing
HERE = Path(__file__).with_name("like_medium.npz")
FIFTHS = ((0.1, 0.3), (0.3, 0.55), (0.55, 0.8), (0.8, 1))  # from soft to loud
GAPS = ((300, 600), (600, 1200), (1200, 2400), (2400, 3600), (3600, 5000), (5000, 7000), (7000, 10000), (10000, 14000))


def marks(x: np.ndarray) -> tuple[np.ndarray, dict[str, Pair]]:
    """What the networks look at, for a recording (n,), and what of SEEN it says outright, with errors."""
    x = np.asarray(x, np.float32)
    x = x / float(loud(torch.from_numpy(x[None]))[0, 0])
    p = mm.cells(x)
    d = p @ mm.sixths().T
    floor, over = mm.between(p)
    still, end = mm.last(p)
    level = (d * np.gradient(mm.F)).sum(1)
    soft = mm.mean(level[None], 4)[0]
    loudest = d[soft >= 0.1 * soft.max()].mean(0)
    # how the parts of the range grow with the whole, and what is between the overtones then
    order = np.argsort(level)
    grow, gaps, q = [], [], mm.mean(p, 3)
    for a, b in FIFTHS:
        i = order[int(a * len(order)):int(b * len(order))]
        grow.append(mm.db(np.exp(np.log(d[i] + mm.GROUND).mean(0)))[4::6])
        gaps.append([mm.db(np.median(np.quantile(q[i][:, (mm.BINS >= u) & (mm.BINS < v)], 0.15, 1))) for u, v in GAPS])
    # bent waves have no peaks: size of the fourth power, from soft to loud; and one side higher than the other
    w = x[: len(x) // 1024 * 1024].reshape(-1, 1024)
    two = (w ** 2).mean(1) + 1e-12
    order = np.argsort(two)
    bent = [f(v[order[int(a * len(order)):int(b * len(order))]]) for v in (
        np.log((w ** 4).mean(1) / two ** 2 + 1e-3), np.abs((w ** 3).mean(1) / two ** 1.5)) for a, b in FIFTHS
        for f in (np.mean, np.std)]
    mains, hum, hz = mm.lines(x)
    # what comes and goes with every turn, between the overtones of the treble
    b = mm.BINS
    some = (b > 1200) & (b < 0.9 * (end or 20000)) & (np.interp(b, mm.F, floor) > -115)
    turns, much, turn, clear = np.zeros(5), 0.0, 78.0, 0.0
    if some.sum() > 60 and len(p) > 100:
        y = mm.db(np.quantile(q[:, some] / 10 ** (np.interp(b[some], mm.F, floor) / 10), 0.15, 1))
        turns, much, turn, clear = mm.turning(np.arange(len(p)) * mm.HOP / SR, np.clip(y, *np.percentile(y, (1, 97))))
    course = mm.db(mm.mean(level[None], 9)[0])  # 0.4 s
    out = np.concatenate([
        floor[::3], over[::3], mm.db(loudest)[::2], still, *grow, *gaps, bent, mains, [hum], turns, [much],
        np.percentile(course, (2, 10, 25, 50, 75)) - np.percentile(course, 95),
        [np.log(len(x) / SR), np.log(end or SR / 2)]])
    seen = {}
    if end:
        seen["cut"] = end, 0.04 * end
    if hum > -79:
        seen |= dict(hum=(hum, 1.5), mains=(hz, 0.2))
    if much > 0.35 and clear > 1.6:  # a few of what comes and goes are not noise: it is a quarter more
        seen |= dict(swish=(2.55 * much, max(0.5, 0.6 * much)), turn=(turn, 0.01 * turn))
    a, b = mm.above(d, end or SR / 2)
    if hit := mm.clicks(x, a, b, float(np.median(floor[(mm.F >= 0.9 * a) & (mm.F <= b)]))):
        (many, e), (size, f) = hit[1:]
        seen |= dict(clicks=(many, many * np.hypot(e, 0.4)), click=(size, np.hypot(f, 3)))  # they are not quite so sure
    return out.astype(np.float32), seen


def told(m: Medium, i: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """LEARNT for a medium that is known, on the scales of the networks, and which of them can be asked for at all."""
    a, y, ask = m.some(slice(i, i + 1)), [], []
    end = min(float(a.top), float(a.cut))
    for k, (_, kind) in LEARNT.items():
        name, _, hz = k.partition(" ")
        if hz:
            v = float(np.interp(np.log2(float(hz)), np.log2(mm.F), a.noise[0].numpy()))
        else:
            v = end if k == "top" else float(getattr(a, k))
        v = max(v, LEAST.get(k, -np.inf))
        y.append(np.log(v) if kind == "ratio" else v)
        ask.append(not hz or float(hz) < 0.9 * float(a.cut))
    return np.array(y, np.float32), np.array(ask, np.float32)


@lru_cache(1)
def _known() -> dict:
    return dict(np.load(HERE))


def _reads(v: np.ndarray, k: dict) -> tuple[np.ndarray, np.ndarray]:
    """LEARNT on the scales of the networks, and the errors to expect."""
    v = np.clip((v - k["mean"]) / k["std"], -5, 5)
    out = []
    for j in range(len(k["w0"])):  # a few readers, and what they say together
        h = np.tanh(v @ k["w0"][j] + k["b0"][j])
        h = np.tanh(h @ k["w1"][j] + k["b1"][j])
        out.append(h @ k["w2"][j] + k["b2"][j])
    out, n = np.array(out), len(LEARNT)
    err = np.sqrt(np.exp(np.clip(out[..., n:], -9, 3)).mean(0) + out[..., :n].var(0))
    return out[..., :n].mean(0) * k["scale"] + k["shift"], err * k["scale"]


def numbers(x: np.ndarray) -> dict[str, Pair]:
    """What NUMBERS names, each with its error, from sound (n,) or (2, n) at 44.1 kHz."""
    x = np.atleast_2d(x)
    mono = float(np.square(x[0] - x[-1]).mean() < 1e-4 * np.square(x).mean())
    x = x.mean(0)
    v, seen = marks(x)
    y, e = _reads(v, _known())
    out = {}
    for (k, (_, kind)), a, b in zip(LEARNT.items(), y.tolist(), e.tolist()):
        out[k] = (float(np.exp(a)), float(np.exp(a) * b)) if kind == "ratio" else (a, b)
    return out | seen | dict(mono=(mono, 0.01))


def read(case: Case, a: float, b: float) -> dict[str, Pair]:
    x = case.sound(a, b)
    return {} if x is None else numbers(x)


def usual() -> tuple[dict[str, float], dict[str, float]]:
    """What media are like before one has heard anything, and by how much they differ."""
    k = _known()
    mid, wide = (dict(zip(LEARNT, k[q].tolist())) for q in ("shift", "scale"))
    return {q: float(np.exp(v)) if NUMBERS[q][1] == "ratio" else v for q, v in mid.items()}, wide


def build(seen: dict[str, Pair | float]) -> dict:
    """What to write under "medium"."""
    mid, wide = usual()
    v = fill(mid, seen, wide, NUMBERS)
    out: dict = {k: round(x, 2 if abs(x) < 10 else 1 if abs(x) < 100 else 0) for k, x in v.items() if " " not in k}
    out["noise"] = {str(f): round(v[f"noise {f}"], 1) for f in NOISE}
    for k in ("bend", "follow"):
        if out[k] <= LEAST[k] * (1.3 if LEAST[k] > 0 else 0.97):
            del out[k]
    below, above = np.interp(np.log([0.5 * v["top"], 1.8 * v["top"]]), np.log(NOISE), list(out["noise"].values()))
    return out | dict(early=int(above > below - 10))  # its noise goes on where the sound ends, and so do its clicks


# ---------------------------------------------------------------- learning it


def example(seed: int, sung: list[np.ndarray], band: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Singing in a medium by chance: what is seen, what is so, and what can be asked for."""
    rng, dice = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    x = torch.from_numpy(np.concatenate(sung))[None]
    if band is not None:
        y = torch.from_numpy(band)[None]
        x = x / loud(x) + y / loud(y) * 10 ** (float(rng.uniform(-8, 6)) / 20)
    m = draw(dice, 1, list(KINDS)[int(rng.integers(len(KINDS)))], "raw")
    y, ask = told(m)
    return marks(wear(0.1 * x / loud(x), dice, m)[0].numpy())[0], y, ask


def learn(rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]], file: Path = HERE, readers: int = 5, hidden: int = 96
          ) -> None:
    """A few small networks, each on four fifths of the rows; they also say how sure they are."""
    v, y, ask = (np.stack([r[i] for r in rows]).astype(np.float32) for i in range(3))
    mean, std = v.mean(0), v.std(0) + 1e-2
    shift = (y * ask).sum(0) / ask.sum(0)
    scale = np.sqrt((((y - shift) ** 2) * ask).sum(0) / ask.sum(0)) + 1e-3
    a, b, u = torch.tensor(np.clip((v - mean) / std, -5, 5)), torch.tensor((y - shift) / scale), torch.tensor(ask)
    n, k, out = a.shape[1], b.shape[1], []

    def miss(z: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        far = z[:, k:].clamp(-9, 3)
        return (((z[:, :k] - b[i]) ** 2 / far.exp() + far) * u[i]).sum() / u[i].sum()

    for j in range(readers):
        torch.manual_seed(j)
        net = torch.nn.Sequential(
            torch.nn.Dropout(0.05), torch.nn.Linear(n, hidden), torch.nn.Tanh(), torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Dropout(0.1), torch.nn.Linear(hidden, 2 * k))
        own = np.arange(len(rows)) % readers == j
        use, test = np.flatnonzero(~own), torch.tensor(np.flatnonzero(own))
        opt, best = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=0.03), (np.inf, {})
        for step in range(4000):
            for g in opt.param_groups:
                g["lr"] = 1.5e-3 * min(1, (4000 - step) / 2000)
            i = torch.tensor(np.random.default_rng(step).choice(use, 256))
            loss = miss(net.train()(a[i]), i)
            opt.zero_grad(), loss.backward(), opt.step()
            if step % 100 == 99:
                with torch.no_grad():
                    now = float(miss(net.eval()(a[test]), test))
                if now < best[0]:
                    best = now, {q: w.clone().numpy() for q, w in net.state_dict().items()}
        print(f"reader {j}: {best[0]:.3f}", flush=True)
        out.append(best[1])
    parts = {f"{q[0]}{i}": np.array([o[f"{at}.{q}"].T for o in out], np.float32)
             for i, at in enumerate((1, 4, 7)) for q in ("weight", "bias")}
    np.savez_compressed(file, mean=mean, std=std, shift=shift, scale=scale, **parts)


def judge(rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]], file: Path = HERE) -> None:
    """How far off it is on rows it has not learnt from: guessing what is usual, and filled in with what was read."""
    k = dict(np.load(file))
    v, y, ask = (np.stack([r[i] for r in rows]) for i in range(3))
    r, e = _reads(v, k)
    mid = np.broadcast_to(k["shift"], r.shape)
    f = mid + k["scale"] ** 2 / (k["scale"] ** 2 + e ** 2) * (r - mid)
    print(f"{len(rows)} recordings, singers and music unknown to it. Off by, in the middle and nine in ten; error\n"
          "honest if 1; share of the differences that is explained")
    for j, (n, (_, kind)) in enumerate(LEARNT.items()):
        i, unit = ask[:, j] > 0, (100, "%") if kind == "ratio" else (1, "")
        a, b = (np.abs(q - y)[i, j] * unit[0] for q in (mid, f))
        print(f"  {n:11s} usual {np.median(a):6.2f} read {np.median(b):6.2f} {np.quantile(b, 0.9):6.2f} {unit[1]:1s}  "
              f"{np.sqrt((((r - y) / e)[i, j] ** 2).mean()):.2f}  {1 - (b ** 2).mean() / (a ** 2).mean():4.0%}")


_all: tuple = ()  # the recordings, their clips by singer, and the music: what the workers of _rows inherit


def _sung(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One example; every fifth singer and piece is kept for the test, and is only in every fifth example."""
    import soundfile
    import soxr

    torch.set_num_threads(1)
    tl, by, music = _all
    rng = np.random.default_rng(seed + 10 ** 6)
    own = [[v for i, v in enumerate(some) if (i % 5 == 4) == (seed % 5 == 4)] for some in (sorted(by), music)]
    n, clips, sung = int(np.exp(rng.uniform(np.log(10), np.log(45))) * SR), by[own[0][rng.integers(len(own[0]))]], []
    while sum(map(len, sung)) < n:
        c = clips[rng.integers(len(clips))]
        sung.append(tl.wave(c["at"], min(c["n"], 1400)).astype(np.float32) / 32768)
        if rng.random() < 0.5:
            sung.append(np.zeros(int(rng.uniform(0.1, 1.5) * SR), np.float32))
    band = None
    if own[1] and rng.random() < 0.65:
        path, n = own[1][rng.integers(len(own[1]))], sum(map(len, sung))
        about = soundfile.info(path)
        if (m := int(n / SR * about.samplerate) + 10) < about.frames:
            y, sr = soundfile.read(path, m, int(rng.integers(about.frames - m)), dtype="float32", always_2d=True)
            band = np.resize(soxr.resample(y.mean(1), sr, SR), n).astype(np.float32)
    return example(seed, sung, band)


def _rows(many: int, music: Path | None, workers: int = 4) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    from multiprocessing import get_context

    from .data import Timeline

    global _all
    tl, by = Timeline(["it", "de", "fr", "es", "en", "ru", "vs"]), {}
    for c in tl.clips:
        if c["n"] >= 420:
            by.setdefault(c["singer"], []).append(c)
    _all = tl, by, sorted(music.rglob("*.flac")) if music else []
    with get_context("fork").Pool(workers) as pool:
        yield from pool.imap(_sung, range(many), 8)


@plainly
def main() -> None:
    f, *more = given(__doc__, 1)
    if f == "learn":
        rows = list(_rows(int(more[0]), Path(more[1]) if more[1:] else None))
        learn([r for i, r in enumerate(rows) if i % 5 != 4])
        return judge(rows[4::5])
    got = numbers(load(f, mono=False, span=tuple(map(float, more)) or None))
    for k, (v, e) in got.items():
        print(f"{k:11s} {v:8.2f} ± {e:.2f}  {NUMBERS[k][0]}")
    print(json.dumps({"medium": build(got)}))


if __name__ == "__main__":
    main()

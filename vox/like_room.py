"""Which room does a recording stand in? How long it rings, how much of it there is, how wide it lies.

    python -m vox.like_room FILE [FROM TO]     prints what to write under "hall"

Nobody claps in a recording. But in a room no sound can die away faster than the room lets it, and none of them rises
more slowly for it: how steep the falls are over 20 to 320 milliseconds, against the rises, tells in every octave how
long it rings, and where the falls bend, which is how strong it is. What that means in seconds and decibels was learnt
from dry singing of the public sets and from instruments made of freely licensed single notes, put into rooms of hall.py
by chance. In 250 rooms it had not seen: seconds within 20 %, strength within 3 dB, the middle one of all misses.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from . import hall
from .audio import SR
from .like import Case, fill
from .paths import given
from .timbre import POINTS

NUMBERS = {
    "rings": ("seconds, 500 to 1000 Hz", "ratio"), "bass": ("times as long at 125 Hz", "ratio"),
    "treble": ("times as long at 4 kHz", "ratio"), "wet": ("dB, the room against the direct sound", "plain"),
    "alike": ("left and right above 500 Hz, 1 is mono", "plain")}
# what recordings are like before one has heard anything, and by how much they differ
USUAL = dict(rings=1.6, bass=1.15, treble=.75, wet=-4.0, alike=.5)
DIFFER = dict(rings=.5, bass=.2, treble=.2, wet=4.0, alike=.3)
HERE = Path(__file__).with_name("like_room.npz")
OCTAVES = range(1, 8)  # 125 Hz to 8 kHz
STEP, LAGS, SHARES = 441, (2, 4, 8, 16, 32), (2, 5, 10, 25)


def _courses(x: np.ndarray) -> np.ndarray:
    """(octaves, n): level in dB, a hundred times a second, of sound (2, m) or (m,)."""
    x, out = np.atleast_2d(x), []
    for i in OCTAVES:
        f = 62.5 * 2.0 ** i
        y = sosfilt(butter(3, [f / 2 ** .5, min(f * 2 ** .5, .49 * SR)], "band", fs=SR, output="sos"), x, axis=1)
        e = (y ** 2).mean(0)
        e = e[: len(e) // STEP * STEP].reshape(-1, STEP).mean(1)
        out.append(10 * np.log10(np.convolve(e, [.25, .5, .25], "same") + 1e-12))
    return np.array(out)


def marks(x: np.ndarray) -> np.ndarray:
    """(octaves, 41): how steeply the level falls and rises, for every lag its steepest shares, and the span it has."""
    out = []
    for c in _courses(x):
        top = np.percentile(c, 50)
        floor = np.percentile(c, 2)
        row = [np.percentile(c, 95) - np.percentile(c, 5)]
        for lag in LAGS:
            d = c[lag:] - c[:-lag]
            down = d[(c[:-lag] > top) & (c[:-lag] > floor + 12)]
            up = d[(c[lag:] > top) & (c[lag:] > floor + 12)]
            for v, sign in ((down, 1), (up, -1)):
                row += [sign * np.percentile(sign * v, s) if len(v) > 20 else 0.0 for s in SHARES]
        out.append(row)
    return np.array(out)


def alike(x: np.ndarray) -> float:
    """How much left and right have in common above 500 Hz."""
    if np.ndim(x) == 1 or len(x) == 1:
        return 1.0
    y = sosfilt(butter(3, [500, 4000], "band", fs=SR, output="sos"), x, axis=1)
    return float((y[0] * y[1]).mean() / np.sqrt((y[0] ** 2).mean() * (y[1] ** 2).mean() + 1e-20))


def _wide(m: np.ndarray) -> np.ndarray:
    """What the reader sees for an octave: its marks, those of both neighbours, and which one it is."""
    n = len(m)
    return np.array([np.concatenate([m[max(i - 1, 0)], m[i], m[min(i + 1, n - 1)], np.eye(n)[i]]) for i in range(n)])


@lru_cache(1)
def _known() -> dict:
    return dict(np.load(HERE))


def _reads(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2): log seconds and dB, and the errors to expect of both."""
    k = _known()
    v = np.clip((v - k["mean"]) / k["std"], -5, 5)
    out = []
    for j in range(k["w0"].shape[0]):  # a few readers, and what they say together
        h = np.tanh(v @ k["w0"][j] + k["b0"][j])
        h = np.tanh(h @ k["w1"][j] + k["b1"][j])
        out.append(h @ k["w2"][j] + k["b2"][j])
    out = np.array(out)
    mid = out[..., :2].mean(0)
    err = np.sqrt(np.exp(out[..., 2:]).mean(0) + out[..., :2].var(0))
    return mid * k["scale"] + k["shift"], err * k["scale"]


def octaves(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(7, 2) from 125 Hz to 8 kHz: log seconds the room rings, dB of it against the direct sound; and their errors."""
    return _reads(_wide(marks(x)))


def numbers(x: np.ndarray) -> dict[str, tuple[float, float]]:
    """What NUMBERS names, each with its error, from sound at 44.1 kHz."""
    y, e = octaves(x)
    t, dt = y[:, 0], e[:, 0]
    mid, dmid = t[2:4].mean(), np.sqrt((dt[2:4] ** 2).mean())
    out = {"rings": (float(np.exp(mid)), float(np.exp(mid) * dmid)), "wet": (float(y[2:5, 1].mean()), float(np.sqrt((
        e[2:5, 1] ** 2).mean()))), "alike": (alike(x), .1)}
    for name, i in (("bass", 0), ("treble", 5)):
        r = np.exp(t[i] - mid)
        out[name] = (float(r), float(r * dt[i]))
    return out


def read(case: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    x = case.sound(a, b)
    return {} if x is None else numbers(x)


def build(n: dict) -> dict:
    """What to write under "hall", so that a singer 2.6 metres away stands in such a room."""
    v = {k: (x[0] if np.ndim(x) else x) for k, x in n.items()}
    like = min((h for h in hall.HALLS if h != "dry"), key=lambda h: abs(np.log(
        hall.decay(hall.HALLS[h])[3:5].mean() / v["rings"])))
    pos = np.arange(8)
    rt = v["rings"] * np.exp(np.interp(pos, [1, 3.5, 6, 7], [np.log(v.get("bass", 1)), 0, np.log(v.get("treble", .7)),
                                                             1.4 * np.log(v.get("treble", .7))]))
    pair = "wide" if v.get("alike", .3) < .1 else "mono" if v.get("alike", .3) > .97 else "ortf"
    want = dict(like=like, rt=[round(float(t), 2) for t in rt], pair=pair)
    h = hall.of(want)
    r = np.sqrt(10 ** (v["wet"] / 10) / hall.power(h)[3:6].mean() * _straight(h))
    return want | {"far": round(float(np.clip(r / 2.6, .1, .5 * h.size[1] / 2.6)), 2)}


def says(x: dict[str, float], file: str = "") -> dict:
    return {"hall": build(USUAL | x)}


def tone(what: str | dict | hall.Hall, away: float = 2.6) -> np.ndarray:
    """dB at timbre.POINTS by which a hall colours a long note of somebody who stands `away` in front, against 250 to
    800 Hz: the direct sound and all that comes after it."""
    h, n = hall.of(what), 2 ** 18
    x, y, z = h.at
    y = min(y + away * h.far, h.size[1] - .4)
    r = float(np.hypot(y - h.at[1], 1.6 - z))
    parts = hall.early(h, x, y), hall.tail(h, round(2 * r) / 2) * r
    power = sum((np.abs(np.fft.rfft(i, n)) ** 2).sum(0) for i in parts)
    f = np.fft.rfftfreq(n, 1 / SR)
    db = 10 * np.log10([power[(f > p / 2 ** (1 / 6)) & (f < p * 2 ** (1 / 6))].mean() for p in POINTS])
    return db - db[(POINTS >= 250) & (POINTS <= 800)].mean()


def _straight(h: hall.Hall) -> float:
    """Energy of the direct sound in a microphone that does not look straight at the singer."""
    return float((hall._hears(h, np.array([[0.0, 1.0, 0.0]])) ** 2).mean())


# ---------------------------------------------------------------- learning it


def _truth(ir: np.ndarray, h: hall.Hall) -> np.ndarray:
    """(7, 2): log seconds, and dB of all that comes after the direct sound."""
    k, out = int((hall.AHEAD + .002) * SR), []
    x = np.pad(ir, ((0, 0), (4000, 4000)))
    for i in OCTAVES:
        f = 62.5 * 2.0 ** i
        sos = butter(3, [f / 2 ** .5, min(f * 2 ** .5, .49 * SR)], "band", fs=SR, output="sos")
        own = np.pad(ir[:, :k], ((0, 0), (4000, 4000)))
        a, b = (sosfilt(sos, own, axis=1) ** 2).sum(), (sosfilt(sos, x, axis=1) ** 2).sum()
        out.append((np.log(hall.decay(h)[i]), 10 * np.log10(max(b / a - 1, 1e-3))))
    return np.array(out)


def example(rng: np.random.Generator, dry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dry sound in a room by chance: what is seen, and what is so."""
    h, r = hall.draw(rng)
    h = replace(h, rt=(float(np.exp(rng.uniform(np.log(.25), np.log(5)))),))
    x, y, _ = h.at
    side = float(rng.uniform(-.5, .5) * r)
    e = hall.early(h, float(np.clip(x + side, .4, h.size[0] - .4)), float(min(y + r, h.size[1] - .4)))
    t = hall.tail(h, round(2 * r) / 2) * np.hypot(r, side)
    ir = np.zeros((2, max(e.shape[1], t.shape[1])))
    ir[:, : e.shape[1]] += e
    ir[:, : t.shape[1]] += t
    wet = np.stack([fftconvolve(dry, c)[: len(dry) + SR // 2] for c in ir])
    tone = 10 ** (np.interp(np.fft.rfftfreq(wet.shape[1], 1 / SR), [0, 100, 400, 1600, 6400, 22050],
                            np.r_[0, rng.normal(0, 3, 5)]) / 20)  # recordings differ in their colour
    wet = np.fft.irfft(np.fft.rfft(wet, axis=1) * tone, wet.shape[1])
    wet += rng.normal(size=wet.shape) * wet.std() * 10 ** (rng.uniform(-80, -45) / 20)
    return _wide(marks(wet)), _truth(ir, h)


def learn(rows: list[tuple[np.ndarray, np.ndarray]], file: Path = HERE, readers: int = 5, hidden: int = 48) -> None:
    """A few small networks, each on four fifths of the rows; they also say how sure they are."""
    import torch

    v, y = (np.concatenate([r[i] for r in rows]).astype(np.float32) for i in (0, 1))
    mean, std, shift, scale = v.mean(0), v.std(0) + 1e-3, y.mean(0), y.std(0)
    a, b = torch.tensor(np.clip((v - mean) / std, -5, 5)), torch.tensor((y - shift) / scale)
    n, groups, out = a.shape[1], np.repeat(np.arange(len(rows)), len(rows[0][0])) % readers, []
    for j in range(readers):
        torch.manual_seed(j)
        net = torch.nn.Sequential(torch.nn.Linear(n, hidden), torch.nn.Tanh(), torch.nn.Dropout(.1),
                                  torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 4))
        use, test = np.flatnonzero(groups != j), np.flatnonzero(groups == j)
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        best = (np.inf, None)
        for step in range(3000):
            for g in opt.param_groups:
                g["lr"] = 2e-3 * min(1, (3000 - step) / 1500)
            i = torch.tensor(np.random.default_rng(step).choice(use, 512))
            z = net.train()(a[i])
            loss = ((z[:, :2] - b[i]) ** 2 / z[:, 2:].exp() + z[:, 2:]).mean()
            opt.zero_grad(), loss.backward(), opt.step()
            if step % 100 == 99:
                with torch.no_grad():
                    z = net.eval()(a[test])
                    miss = float(((z[:, :2] - b[test]) ** 2 / z[:, 2:].exp() + z[:, 2:]).mean())
                if miss < best[0]:
                    best = (miss, {k: w.clone() for k, w in net.state_dict().items()})
                    off = (np.abs((z[:, :2] - b[test]).numpy()) * scale)
        a_, b_ = 100 * np.median(off[:, 0]), np.median(off[:, 1])
        print(f"reader {j}: middle miss {a_:.0f} % of the seconds, {b_:.1f} dB")
        out.append({k: w.numpy() for k, w in best[1].items()})
    parts = {f"w{i}": [o[f"{k}.weight"].T for o in out] for i, k in enumerate((0, 3, 5))} | {
        f"b{i}": [o[f"{k}.bias"] for o in out] for i, k in enumerate((0, 3, 5))}
    np.savez_compressed(file, mean=mean, std=std, shift=shift, scale=scale, **{
        k: np.array(v, np.float32) for k, v in parts.items()})


if __name__ == "__main__":
    import json

    from .audio import load

    f, *span = given(__doc__, 1)
    got = numbers(load(f, mono=False, span=tuple(map(float, span)) or None))
    for k, (v, e) in got.items():
        print(f"{k:7s} {v:6.2f} ± {e:.2f}  {NUMBERS[k][0]}")
    print(json.dumps({"hall": build(fill(USUAL, got, DIFFER, NUMBERS))}))

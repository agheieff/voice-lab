"""How alive is a sung line? The same few numbers for real singers and for renders.

Taken on held voiced sound only, at least 0.25 s from a change of note or a gap:
  wander   standard deviation of the pitch around each note's own slow line, semitones
  rate     vibrato rate in Hz (strongest line between 3.5 and 8.5 Hz), extent: its half-width
  swell    standard deviation of the level inside a held sound, dB
  shimmer  how much the shape of the spectrum changes from one 11.6 ms frame to the next, dB
  noise    share of what does not repeat between periods at 1-2, 2-4 and 4-8 kHz, dB
And at the joints:
  turn     time a change of note takes from 10% to 90%, ms

    python -m vox.measure A.wav B.wav ...
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .audio import FPS, HOP, SR, load, mel
from .look import track
from .paths import given
from .rmvpe import fill

NAMES = ("wander", "rate", "extent", "swell", "shimmer", "noise1k", "noise2k", "noise4k", "turn")


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    w = np.hanning(k + 2)[1:-1]
    return np.convolve(np.pad(x, k // 2, mode="edge"), w / w.sum(), "valid")[: len(x)]


def _noise(x: np.ndarray, f0: np.ndarray, voiced: np.ndarray,
           bands: tuple[tuple[int, int], ...] = ((1000, 2000), (2000, 4000), (4000, 8000))) -> list[np.ndarray]:
    """Level of the comb-filtered remainder against the whole, per band and frame; the comb of pack.aperiodic."""
    n = len(f0) * HOP
    y = torch.from_numpy(x[:n].astype(np.float32))
    t = torch.arange(n, dtype=torch.float32)
    f = torch.nn.functional.interpolate(torch.from_numpy(f0.astype(np.float32))[None, None], size=n,
                                        mode="linear")[0, 0]
    p = SR / f

    def at(q: torch.Tensor) -> torch.Tensor:
        q = q.clamp(1, n - 3)
        i = q.long()
        u = q - i
        a, b, c, d = y[i - 1], y[i], y[i + 1], y[i + 2]
        return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))

    r = 0.5 * y - 0.25 * at(t - p) - 0.25 * at(t + p)
    w = torch.hann_window(2048)
    s, q = ((torch.stft(z, 2048, HOP, window=w, return_complex=True).abs() ** 2)[:, : len(f0)] for z in (y, r))
    fr = torch.arange(1025) * SR / 2048
    out = []
    for lo, hi in bands:
        k = (fr >= lo) & (fr < hi)
        out.append((10 * torch.log10(q[k].sum(0) + 1e-10) + 4.26 - 10 * torch.log10(s[k].sum(0) + 1e-10)).numpy())
    return out


def measure(x: np.ndarray, f0: np.ndarray | None = None) -> dict[str, float]:
    f0 = track(x) if f0 is None else f0
    n = min(len(f0), len(x) // HOP)
    f0 = f0[:n]
    on = f0 > 0
    semi = 69 + 12 * np.log2(fill(f0) / 440)
    slow = _smooth(semi, 27)  # 0.31 s: vibrato averages out, the note does not
    m = mel(torch.from_numpy(x[: n * HOP].astype(np.float32))[None])[0].numpy()[:n] * 8.686
    level = np.array([20 * np.log10(np.sqrt(np.mean(x[i * HOP:(i + 1) * HOP] ** 2)) + 1e-6) for i in range(n)])
    level = _smooth(level, 5)
    # held stretches: voiced, loud enough, the slow line not moving on
    move = np.abs(np.gradient(slow)) * FPS
    ok = on & (level > np.percentile(level[on], 95) - 22) & (_smooth(move, 9) < 3.0)
    edge = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    held = [(a + 9, b - 9) for a, b in zip(edge[::2], edge[1::2]) if b - a > 18 + 26]
    if not held:
        return {k: float("nan") for k in NAMES}
    noise = _noise(x, fill(f0), on)
    rows: dict[str, list] = {k: [] for k in NAMES}
    size = []
    for a, b in held:
        d = semi[a:b] - slow[a:b]
        size.append(b - a)
        rows["wander"].append(d.std())
        k = 1024
        s = np.abs(np.fft.rfft((d - d.mean()) * np.hanning(b - a), k))
        fr = np.arange(len(s)) * FPS / k
        q = (fr > 3.5) & (fr < 8.5)
        i = np.flatnonzero(q)[s[q].argmax()]
        rows["rate"].append(fr[i])
        rows["extent"].append(2 * s[i] / np.hanning(b - a).sum())
        t = np.arange(b - a)
        lv = level[a:b]
        rows["swell"].append((lv - np.polyval(np.polyfit(t, lv, 1), t)).std())
        top = m[a:b] - m[a:b].mean(1, keepdims=True)
        loud = m[a:b].mean(0) > m[a:b].mean(0).max() - 35
        rows["shimmer"].append(np.abs(np.diff(top[:, loud], axis=0)).mean())
        for z, key in zip(noise, ("noise1k", "noise2k", "noise4k")):
            rows[key].append(np.median(z[a:b]))
    turn = []
    for i in range(20, n - 20):  # changes of note without a gap
        a, b = np.median(semi[i - 14:i - 7]), np.median(semi[i + 7:i + 14])
        if abs(b - a) > 1.5 and on[i - 14:i + 14].all() and abs(slow[i] - (a + b) / 2) == min(
                abs(slow[j] - (a + b) / 2) for j in range(i - 7, i + 8)):
            seg = (semi[i - 14:i + 14] - a) / (b - a)
            up = np.flatnonzero(seg > 0.9)
            lo = np.flatnonzero(seg[: up[0]] < 0.1) if len(up) else []
            if len(up) and len(lo):
                turn.append((up[0] - lo[-1]) / FPS * 1000)
    w = np.array(size, float)
    out = {k: float(np.average(v, weights=w)) for k, v in rows.items() if v}
    strong = np.array(rows["extent"]) > 0.08
    out["rate"] = float(np.average(np.array(rows["rate"])[strong], weights=w[strong])) if strong.any() else float("nan")
    out["turn"] = float(np.median(turn)) if turn else float("nan")
    return out


def table(rows: dict[str, dict[str, float]]) -> str:
    head = f"{'':34s}" + "".join(f"{k:>9s}" for k in NAMES)
    return "\n".join([head] + [f"{k[:34]:34s}" + "".join(f"{r[c]:9.2f}" for c in NAMES) for k, r in rows.items()])


if __name__ == "__main__":
    files = given(__doc__, 1)
    torch.set_num_threads(8)
    print(table({Path(p).name: measure(load(p)) for p in files}))

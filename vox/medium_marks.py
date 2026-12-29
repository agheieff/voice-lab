"""What a medium leaves in a recording, as it can be seen: its noise, where it ends, the hum of the mains, clicks, and
what comes back with every turn of a disc. vox.like_medium makes numbers of it that vox.wear understands.

Sound is one row of samples whose loud parts have a level of 1; power is that in one hertz.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import stft
from scipy.special import ndtr

from .audio import SR
from .wear import AT

F = AT.numpy().astype(float)
N, HOP = 4096, 2048
BINS = np.arange(N // 2 + 1) * SR / N
TURNS = (78.0, 100 / 3, 45.0)
GROUND = 1e-15  # power of what cannot be told from nothing
SPREAD = 7.0  # dB: clicks are of all sizes


def db(p: np.ndarray) -> np.ndarray:
    return 10 * np.log10(p + GROUND)


def mean(x: np.ndarray, k: int) -> np.ndarray:
    """Over k values around every one, along the last axis."""
    w = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(k // 2, k - 1 - k // 2)], mode="edge")
    c = np.cumsum(np.concatenate((np.zeros_like(w[..., :1]), w), -1), -1, dtype=np.float64)
    return (c[..., k:] - c[..., :-k]) / k


@lru_cache(1)
def sixths() -> np.ndarray:
    """(58, bins): what every sixth of an octave takes from a spectrum."""
    w = np.maximum(0, 1 - np.abs(6 * np.log2(np.maximum(BINS, 1) / 25)[None] - np.arange(len(F))[:, None]))
    for i in np.flatnonzero(w.sum(1) < 1):  # a bin is wider than the band
        w[i] = np.interp(np.arange(len(BINS)), F[i] * N / SR + np.array([-1, 0, 1]), [0, 1, 0])
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


def cells(x: np.ndarray) -> np.ndarray:
    """(frames, bins): power in one hertz, for sound whose loud parts have a level of 1."""
    out = []
    for a in range(0, max(len(x) - N, 1), 512 * HOP):  # a long recording piece by piece
        _, _, s = stft(x[a:a + 511 * HOP + N], SR, "hann", N, N - HOP, boundary=None, padded=False, scaling="psd")
        out.append((np.abs(s) ** 2).astype(np.float32).T)
    return np.concatenate(out)


def between(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dB of what is there all the time, at F, and how far that may be too much. It shows in the rests, and between the
    overtones while others play."""
    q, level = mean(mean(p, 3).T, 3).T, []
    for f in F:
        wide = max(f * (2 ** (1 / 12) - 1), min(150, f * (2 ** 0.25 - 1)), 0.51 * SR / N)
        level.append(np.quantile(q[:, np.abs(BINS - f) <= wide], (0.03, 0.12)))
    low, high = db(np.array(level)).T
    return low + 4.3, np.maximum(0, high - low - 1.7)  # of noise alone 3 cells in 100 lie so far under its mean


def last(p: np.ndarray) -> tuple[np.ndarray, float | None]:
    """How loud every frequency from 2.5 to 20 kHz is in the soft moments, dB, and Hz where even the noise ends, as at a
    wall. A singer's formant ends as suddenly, but in a noise that goes on: behind a wall there is soon nothing."""
    grid = 2500 * 2 ** (np.arange(0, 3.01, 1 / 48))
    y = np.interp(np.log2(grid), np.log2(np.maximum(BINS, 1)), db(np.quantile(mean(mean(p, 3).T, 9), 0.1, 1)))
    drop = y[:-4] - y[4:]  # in a twelfth of an octave
    k = int(drop.argmax())
    before, after = np.median(y[max(0, k - 14):max(1, k - 2)]), y[min(k + 10, len(y) - 4):]
    deep, octave = before - y[k:k + 48].min(), min(1, (len(y) - k) / 48)
    if (k < 8 or drop[k] < 7 or before < -115 or before - max(np.median(after), np.median(after[:12])) < 15
            or deep < 15 + 24 * octave):
        return y[::8], None
    return y[::8], float(grid[np.flatnonzero(y[max(0, k - 12):] < before - 3)[0] + max(0, k - 12)])


def lines(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The mains: dB of 1, 2, 3, 4 and 6 times 50 and 60 Hz over what lies beside them, dB of all that is there, Hz."""
    n = 32768
    if len(x) < 3 * n:
        return np.zeros(10), -80.0, 50.0
    _, _, s = stft(x, SR, "hann", n, n * 3 // 4, boundary=None, padded=False)
    p = np.abs(s[: 500 * n // SR]) ** 2 * 1.5
    line = p[:-2] + p[1:-1] + p[2:]  # the three bins of a line hold its power; the first is round bin 1
    still = np.quantile(line, 0.15, 1)
    near = np.array([np.median(np.r_[still[max(0, i - 9):max(0, i - 3)], still[i + 4:i + 10]])
                     for i in range(len(still))])
    out, best = [], (-80.0, 50.0)
    for mains in (50, 60):
        at = [round(mains * k * n / SR) - 1 for k in (1, 2, 3, 4, 6)]
        at = [i - 2 + int(still[i - 2:i + 2].argmax()) for i in at]
        over = still[at] / (near[at] + GROUND)
        power = float(db(1.15 * ((still - near)[at] * (over > 5)).sum()))
        if (over > 5).sum() >= 2 and power > best[0] + 1:
            best = power, float(mains)
        out.append(np.clip(10 * np.log10(over + 1e-3), -5, 40))
    return np.concatenate(out), *best


def above(d: np.ndarray, end: float) -> tuple[float, float]:
    """Between which Hz clicks show best: above the music, where nothing grows with it, if there is noise up there; else
    from 1 kHz on. d: power by moment, at F."""
    level = (d * np.gradient(F)).sum(1)
    soft, strong = (np.log(d[(level >= a) & (level <= b)] + GROUND).mean(0) for a, b in (
        np.quantile(level, (0.1, 0.4)), np.quantile(level, (0.7, 1))))
    high = max(min(0.95 * end, 16000), 2000.0)
    grows = (strong - soft > 0.7) & (F < high)  # 3 dB
    low = max(1000.0, 1.19 * F[np.flatnonzero(grows)[-1]]) if grows.any() else 1000.0
    return (low, high) if high - low > 1000 else (1000.0, high)


def peaks(x: np.ndarray, low: float, high: float, n: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Millisecond by millisecond the highest wave between these Hz, every frequency measured by what it is like for a
    tenth of a second, in units of the usual one; and dB that a click of 0 dB would have there."""
    h, m = n // 2, SR // 1000
    w = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
    x = x[: 120 * SR]
    s = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x, (h, n + -len(x) % h)), n)[::h] * w)
    f = np.arange(h + 1) * SR / n
    inside = (f > low) & (f < high)
    usual = uniform_filter1d(median_filter(np.abs(s[:, inside]), (9, 1), mode="nearest"), 3, axis=1) + 1e-7
    s = np.where(inside, s, 0)
    s[:, inside] /= usual
    y = np.fft.irfft(s, n) * w
    z = np.zeros((len(y) + 1) * h)
    for k in (0, 1):
        z[k * h:][: len(y[k::2]) * n] += y[k::2].ravel()
    z = np.abs(z[h:])
    z = z[: len(z) // m * m].reshape(-1, m).max(1)
    unit = np.median(z)
    one = 20 * np.log10((1 / usual).sum(1) / h / unit * high / (high - low)) - 0.9
    return z / unit, np.interp((np.arange(len(z)) + 0.5) * m / h, np.arange(len(one)), one)


def clicks(x: np.ndarray, low: float, high: float, floor: float
           ) -> tuple[float, tuple[float, float], tuple[float, float]] | None:
    """How many stand out in a second; and, as they are of all sizes and only the larger ones do, how many there are,
    with the error of its logarithm, and dB of the peak of the middle one, with its error. None if hardly any do.
    floor: dB in one hertz of what is there without a pause; dense crackle is a part of it, and no louder."""
    z, one = peaks(x, low, high)
    side = np.lib.stride_tricks.sliding_window_view(np.pad(z, 12), 25)
    beside = np.maximum(side[:, :11].max(1), side[:, 14:].max(1))  # a low voice is a row of such peaks
    need = np.where(beside < 2.6, 3.0, 2.5 * beside)  # noise alone comes to 2.6
    round_it = np.pad(uniform_filter1d(z ** 2, 25), 17, mode="edge")
    before, after = round_it[: len(z)], round_it[34:]
    even = np.maximum(before, after) < 4 * np.minimum(before, after)  # not where a sound begins
    hit = (z > need) & (z >= np.maximum(side[:, 11], side[:, 13])) & even
    if (seen := 1000 * hit.sum() / len(z)) < 0.15 or hit.sum() < 4:
        return None
    size = 20 * np.log10(z[hit]) - one[hit]
    least = np.where(even, 20 * np.log10(need) - one, 60)  # dB from which on a click would have been seen there
    many, edges = np.histogram(np.clip(least, -60, 60), np.arange(-60, 60.1, 0.5))
    mid, rate = np.arange(-45, 10, 1.0), np.arange(np.log(0.05), np.log(3000), 0.1)
    show = ndtr((mid[:, None] - edges[None, :-1] - 0.25) / SPREAD) @ many / 1000  # seconds in which such ones are seen
    p = hit.sum() * rate[None] - np.exp(rate)[None] * show[:, None]
    p = p - 0.5 * ((size[None] - mid[:, None]) ** 2).sum(1)[:, None] / SPREAD ** 2
    r = np.exp(rate)
    own = mid[:, None] + 10 * np.log10(r / 2 / high ** 2 / (1 + (40 / r) ** 2)) + 8.686 * (SPREAD / 8.686) ** 2
    p = p - 2 * np.maximum(0, own - floor - 2) ** 2 * hit.sum() ** 0.5
    p = np.exp(p - p.max())
    p /= p.sum()

    def about(v: np.ndarray, q: np.ndarray) -> tuple[float, float]:
        return float(v @ q), float(np.sqrt((v - v @ q) ** 2 @ q))

    r, e = about(rate, p.sum(0))
    return float(seen), (float(np.exp(r)), e), about(mid, p.sum(1))


def swing(t: np.ndarray, y: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """How far y swings either way at every one of these frequencies."""
    y, out = y - y.mean(), []
    for f in hz:
        a = np.column_stack((np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)))
        out.append(np.hypot(*np.linalg.lstsq(a - a.mean(0), y, rcond=None)[0]))
    return np.array(out)


def turning(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """How far y goes up and down with every turn of a disc of each of TURNS, and what the same search finds at speeds
    that no disc has: music has a beat of its own. And of the best one the size, the turns a minute, and how many times
    more than at the other speeds that is."""
    beside = np.arange(0.985, 1.0151, max(0.002, 0.25 / max(t[-1] - t[0], 1)))
    size = [swing(t, y, k / 60 * beside) for k in TURNS]
    k = int(np.argmax([s.max() for s in size]))
    others = [float(swing(t, y, TURNS[k] / 60 * q * beside).max()) for q in (0.7, 0.8, 0.9, 1.12, 1.25, 1.4)]
    return (np.array([*(s.max() for s in size), np.median(others), max(others)]), float(size[k].max()),
            float(TURNS[k] * beside[int(size[k].argmax())]), float(size[k].max() / (max(others) + 1e-9)))

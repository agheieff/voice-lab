"""A space to sing in: singers at places in a hall, heard by a pair of microphones.

Direct sound and early reflections come from the geometry, so each singer has a place; the late
sound is a diffuse tail that dies away faster at high frequencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, fftconvolve, oaconvolve, sosfilt, sosfiltfilt

from .audio import SR

SOUND = 343.0


@dataclass(frozen=True)
class Hall:
    size: tuple[float, float, float] = (17.0, 30.0, 12.0)  # width, length, height in metres
    ears: tuple[float, float, float] = (8.5, 12.0, 2.6)
    # reverberation time per octave from 63 Hz up
    rt: tuple[float, ...] = (2.6, 2.5, 2.4, 2.2, 2.0, 1.7, 1.2, 0.7)
    wall: float = 0.80  # reflection of a wall
    late: float = -13.0  # dB of the tail relative to a singer's direct sound
    seed: int = 7


CHURCH = Hall()
CHAMBER = Hall((8.0, 13.0, 5.0), (4.0, 5.5, 1.8), (1.2, 1.15, 1.1, 1.05, 1.0, 0.9, 0.7, 0.45), 0.72, -15.0)
THEATRE = Hall((15.0, 24.0, 10.0), (7.5, 9.5, 2.2), (1.9, 1.8, 1.7, 1.6, 1.5, 1.3, 0.95, 0.6), 0.76, -13.5)


def _place(ir: np.ndarray, t: float, gain: float) -> None:
    """Add an impulse at a fractional sample, by a short windowed sinc."""
    p = t * SR
    i = int(np.floor(p))
    n = np.arange(i - 7, i + 9)
    x = np.sinc(n - p) * np.cos(np.pi * (n - p) / 18) ** 2
    ok = (n >= 0) & (n < len(ir))
    ir[n[ok]] += gain * x[ok]


@lru_cache(64)
def early(hall: Hall, x: float, y: float, z: float = 1.6, order: int = 3) -> np.ndarray:
    """(2, n) response from a mouth at x, y, z to an ORTF-like pair facing the singers (+y)."""
    n = int(0.11 * SR)
    out = np.zeros((2, n))
    w, d, h = hall.size
    e = np.array(hall.ears)
    first = np.linalg.norm(np.array([x, y, z]) - e)
    for a in range(-order, order + 1):
        for b in range(-order, order + 1):
            for c in range(-order, order + 1):
                k = abs(a) + abs(b) + abs(c)
                if k > order:
                    continue
                s = np.array([a * w + (x if a % 2 == 0 else w - x), b * d + (y if b % 2 == 0 else d - y),
                              c * h + (z if c % 2 == 0 else h - z)])
                for ch, side in enumerate((-1, 1)):
                    v = s - (e + np.array([side * 0.085, 0, 0]))
                    r = np.linalg.norm(v)
                    face = np.array([side * np.sin(np.radians(55)), np.cos(np.radians(55)), 0])
                    card = 0.5 + 0.5 * float(v @ face) / r
                    # walls dull the sound a little at every bounce: lower gain stands in for it
                    _place(out[ch], (r - first) / SOUND + 0.004, card * hall.wall ** k * first / r)
    fade = np.ones(n)
    fade[n // 2:] = np.cos(np.linspace(0, np.pi / 2, n - n // 2)) ** 2
    return out * fade


@lru_cache(8)
def tail(hall: Hall) -> np.ndarray:
    rng = np.random.default_rng(hall.seed)
    n = int(1.15 * max(hall.rt) * SR)
    t = np.arange(n) / SR
    out = np.zeros((2, n))
    white = rng.normal(size=(2, n))
    mix = np.array([[1, 0.25], [0.25, 1]]) / np.hypot(1, 0.25)  # real tails are not fully unrelated
    white = mix @ white
    for i, rt in enumerate(hall.rt):
        f = 63 * 2.0 ** i
        lo, hi = f / 2 ** 0.5, min(f * 2 ** 0.5, SR / 2 * 0.98)
        sos = butter(3, hi, "low", fs=SR, output="sos") if i == 0 else \
            butter(3, lo, "high", fs=SR, output="sos") if i == len(hall.rt) - 1 else \
            butter(3, [lo, hi], "band", fs=SR, output="sos")
        level = 1.0 if f < 3000 else (3000 / f) ** 0.5
        out += sosfiltfilt(sos, white) * np.exp(-6.91 * t / rt) * level
    start = 0.022
    k = np.clip((t - start) / 0.05, 0, 1)
    out *= np.sin(0.5 * np.pi * k) ** 2
    return out / np.sqrt((out ** 2).sum(1).mean())


def stage(stems: list[np.ndarray], places: list[tuple[float, float]], hall: Hall = CHURCH,
          gains: list[float] | None = None, wet: float = 0.0) -> np.ndarray:
    """Mix mono stems into stereo. places: metres right of the centre and away from the pair."""
    n = max(map(len, stems)) + tail(hall).shape[1]
    out = np.zeros((2, n))
    send = np.zeros(n)
    rumble = butter(2, 55, "high", fs=SR, output="sos")
    for x, (px, py), g in zip(stems, places, gains or [0.0] * len(stems)):
        x = sosfilt(rumble, np.asarray(x, float)) * 10 ** (g / 20)
        ir = early(hall, hall.ears[0] + px, hall.ears[1] + py)
        for ch in range(2):
            y = fftconvolve(x, ir[ch])
            out[ch, :len(y)] += y
        send[:len(x)] += x
    late = 10 ** ((hall.late + wet) / 20)
    for ch in range(2):
        out[ch] += late * fftconvolve(send, tail(hall)[ch])[:n]
    return out


def _heard(x: np.ndarray) -> np.ndarray:
    """Running energy of mono (n,) or stereo (2, n) sound at 44.1 kHz, weighted as in ITU-R BS.1770."""
    from scipy.signal import lfilter

    x = np.atleast_2d(np.asarray(x, float))
    # the standard's two filters, redesigned for this rate
    k, q, f = 10 ** (3.999843853973347 / 20), 0.7071752369554196, np.tan(np.pi * 1681.974450955533 / SR)
    v = k ** 0.4996667741545416
    a0 = 1 + f / q + f * f
    x = lfilter([(k + v * f / q + f * f) / a0, 2 * (f * f - k) / a0, (k - v * f / q + f * f) / a0],
                [1, 2 * (f * f - 1) / a0, (1 - f / q + f * f) / a0], x)
    q, f = 0.5003270373238773, np.tan(np.pi * 38.13547087602444 / SR)
    a0 = 1 + f / q + f * f
    x = lfilter([1, -2, 1], [1, 2 * (f * f - 1) / a0, (1 - f / q + f * f) / a0], x)
    return np.concatenate([[0], np.cumsum((x ** 2).sum(0))])


def loudness(x: np.ndarray) -> float:
    """Gated loudness of the whole in LUFS."""
    c, n, h = _heard(x), int(0.4 * SR), int(0.1 * SR)
    p = np.array([(c[i + n] - c[i]) / n for i in range(0, max(1, len(c) - 1 - n), h)])
    db = -0.691 + 10 * np.log10(p + 1e-12)
    p = p[db > -70]
    p = p[-0.691 + 10 * np.log10(p) > -0.691 + 10 * np.log10(p.mean()) - 10]
    return float(-0.691 + 10 * np.log10(p.mean()))


def course(x: np.ndarray, window: float = 3.0, hop: float = 0.25) -> np.ndarray:
    """Loudness around every moment, hop by hop."""
    c, n = _heard(x), int(window * SR / 2)
    at = np.arange(0, len(c), int(hop * SR))
    lo, hi = np.maximum(0, at - n), np.minimum(len(c) - 1, at + n)
    return -0.691 + 10 * np.log10((c[hi] - c[lo]) / np.maximum(1, hi - lo) + 1e-12)


def ride(x: np.ndarray, share: float, hop: float = 0.25) -> np.ndarray:
    """Gain over time, as by a hand on the fader, that takes away `share` of the contrast between passages."""
    c = course(x, 4.0, hop)
    on = c > c.max() - 40
    g = -share * np.maximum(c - np.median(c[on]), -20)
    n = np.atleast_2d(x).shape[1]
    return 10 ** (np.interp(np.arange(n) / SR, np.arange(len(c)) * hop, g) / 20)


def beside(voice: np.ndarray, band: np.ndarray) -> float:
    """How much louder the voice is than the band, in the typical moment of singing."""
    a, b = course(voice), course(band)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    sung = a > a.max() - 14
    return float(np.median((a - b)[sung]))


def finish(x: np.ndarray, loud: float = -19.0, peak: float = -1.0) -> np.ndarray:
    """Trim the silence the tail leaves and set the level: `loud` LUFS unless the peak forbids it. No compression."""
    e = np.abs(x).max(0)
    last = np.flatnonzero(e > e.max() * 10 ** (-72 / 20))[-1]
    x = x[:, : min(x.shape[1], last + SR // 4)].copy()
    k = min(SR // 2, x.shape[1] // 4)
    x[:, -k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    return x * min(10 ** ((loud - loudness(x)) / 20), 10 ** (peak / 20) / np.abs(x).max())


def tame(x: np.ndarray, loud: float, peak: float = -1.0, ms: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """`loud` LUFS after all, where a few moments forbid it: these are turned down, for some 60 ms each. The sound, and
    by which factor every sample of it was."""
    k, down = int(ms / 1000 * SR), np.ones(x.shape[1])
    for _ in range(4):
        if (less := loud - loudness(x)) < 0.1:
            break
        x = x * 10 ** (less / 20)
        need = np.minimum(1, 10 ** (peak / 20) / np.maximum(np.abs(x).max(0), 1e-9))
        need = np.pad(minimum_filter1d(need, 2 * k + 1), k, mode="edge")
        need = np.minimum(1, oaconvolve(need, np.hanning(2 * k + 1) / k, "valid"))
        x, down = x * need, down * need
    return x, down

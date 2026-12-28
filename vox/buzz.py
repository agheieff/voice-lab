"""Take the vocoder's own noise out of a voice.

The network that turns mel frames into sound works in steps of 512 samples and leaves a trace of them, a waveform that
returns in every step, some 20 dB under the treble of the voice: exact lines every 86.13 Hz, which no recording of a
singer has. They sound like metal. A line keeps its phase and the voice does not, so in a mean over half a second only
the line is left, and as much of it as is certain is subtracted.
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss

from .audio import HOP, SR

LOWEST = 6500.0  # Hz; below, the voice hides them
WIDE = 22.0  # steps, 0.26 s
RISE = 0.65  # 10 dB more treble brings 6.5 dB more of it


def lines(x: np.ndarray, n: int = 16384) -> float:
    """How far the lines stand above their surroundings between 7 and 16 kHz, in dB; by chance 0.3."""
    f, _, s = ss.stft(x, SR, nperseg=n, noverlap=n // 2)
    p = np.abs(s) ** 2
    high = p[(f > 4000) & (f < 14000)].sum(0)
    v = 10 * np.log10(p[:, high > np.percentile(high, 40)] + 1e-20).mean(1)
    base = ss.medfilt(v, 61)
    at = [round(k * n / HOP) for k in range(1, HOP // 2) if 7000 < k * SR / HOP < 16000]
    return float(np.mean([v[i - 1: i + 2].max() - base[i] for i in at]))


def buzz(x: np.ndarray) -> np.ndarray:
    """What the steps of the network have left in x, which must still begin with a step."""
    m = len(x) // HOP
    if m < 8:
        return np.zeros(len(x))
    # without this filter the low partials, 50 dB louder, leak over everything in frames this short
    high = ss.sosfiltfilt(ss.butter(10, 5500, "high", fs=SR, output="sos"), x)[: m * HOP].reshape(m, HOP)
    e = nd.uniform_filter1d(np.sqrt((high ** 2).mean(1)), 3)[:, None] + 1e-7
    size = e ** RISE
    trust = (size / e) ** 2  # how well a step shows the line: the voice is what hides it

    def mean(a: np.ndarray, wide: float = WIDE) -> np.ndarray:
        return nd.gaussian_filter1d(a, wide, axis=0, truncate=3)

    q = np.fft.rfft(high, axis=1) / size
    every = mean(trust)
    line = (mean(trust * q.real) + 1j * mean(trust * q.imag)) / every
    # what the mean of so many steps has without any line
    chance = mean(trust * np.abs(q) ** 2) * mean(trust, WIDE / np.sqrt(2)) / (2 * np.sqrt(np.pi) * WIDE * every ** 2)
    sure = np.clip(1 - 1.5 * chance / (np.abs(line) ** 2 + 1e-30), 0, 1)
    sure[:, np.arange(HOP // 2 + 1) * SR / HOP < LOWEST] = 0
    steps = np.fft.irfft(line * sure * size, HOP, axis=1)
    fade = (np.arange(HOP) + 0.5) / HOP  # from the middle of one step to the middle of the next
    out = np.zeros(len(x))
    both = np.concatenate([steps, steps], 1)  # the waveform goes round
    h = HOP // 2
    out[h: h + (m - 1) * HOP] = (both[:-1, h: h + HOP] * (1 - fade) + both[1:, h: h + HOP] * fade).ravel()
    return out

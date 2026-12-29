"""The treble that a recording has lost, sung anew above what is left of it.

What the recording has below the edge stays, wave by wave. The voice hears it and paints what belongs above, the
vocoder makes sound of the whole picture, and of that the treble is taken. Two sounds become one voice only if every
pulse of the treble falls on a pulse of the recording. The vocoder is free to begin its pulses anywhere; but below the
edge it has sung what the recording has too, so one can see by how much of a period it lies beside it, and have it sing
in step.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from . import example, like_medium, sing, take
from . import medium_marks as mm
from .audio import BANDS, HOP, SR
from .buzz import buzz
from .data import LANGS
from .wear import loud

LOW = 150.0  # Hz; below there is mostly rumble
PARTS = 48  # of a period
FADE = 1 / 6  # octaves below the edge over which one sound gives way to the other
WHOLE = 0.85  # of where a recording ends: up to there it has lost nothing yet
# dB in one hertz of loud singing against its level, at every half octave from 800 Hz to 12.8 kHz: 420 clips of the sets
VOICE = (-33, -37, -44, -48, -50, -63, -69, -73, -81)


def ends(x: np.ndarray) -> float | None:
    """Hz above which a recording has lost its treble; None if it has not. vox.like_medium has learnt to see that,
    within a quarter of an octave, but it has only met recordings that lost something. So above 6.5 kHz it counts only
    if loud singing is lost in the noise somewhere, or lies far below what any voice has there."""
    x = x / float(loud(torch.from_numpy(np.asarray(x, np.float32)[None]))[0, 0])
    top = like_medium.numbers(x)["top"][0]
    if top < 6500:
        return top
    p = mm.cells(x)
    d = p @ mm.sixths().T
    level = mm.mean((d * np.gradient(mm.F)).sum(1)[None], 4)[0]
    high = mm.db(d[level >= 0.25 * level.max()].mean(0))
    usual = np.interp(np.log2(mm.F), np.log2(800) + np.arange(len(VOICE)) / 2, VOICE)
    there = (high > mm.between(p)[0] + 9) & (high > usual - 20)
    gone = np.flatnonzero(~there & (np.append(~there[1:], True)) & (mm.F > 2500))  # two bands running
    return top if len(gone) and mm.F[gone[0]] < 11000 else None


def behind(x: np.ndarray, y: np.ndarray, f0: np.ndarray, hz: float, wide: int = 2048, stiff: float = 0.02
           ) -> np.ndarray:
    """By how much of a period y comes later than x, frame by frame, by what both have below hz. It goes on past a whole
    period instead of jumping, and stays where it was as long as nothing can be told."""
    n = min(len(f0), len(x) // HOP, len(y) // HOP)
    w, at = np.hanning(wide), np.arange(-(PARTS // 2), PARTS // 2)
    f = np.fft.rfftfreq(2 * wide, 1 / SR)
    use = (f > LOW) & (f < 0.9 * hz)
    pad = (wide - HOP) // 2
    a, b = (np.lib.stride_tricks.sliding_window_view(np.pad(v[: n * HOP], (pad, wide)), wide)[::HOP][:n]
            for v in (x, y))
    score = np.zeros((n, PARTS))
    for i in range(0, n, 512):
        p, q = (np.fft.rfft(v[i:i + 512] * w, 2 * wide) for v in (a, b))
        c = np.conj(p) * q
        size = np.abs(c) + 1e-12
        c = np.fft.irfft(c / size ** 0.7 * use, 2 * wide)  # no part of the range is to outweigh the others
        c = c / ((size ** 0.3 * use).sum(1, keepdims=True) / wide + 1e-9)  # 1 if both are the same
        late = at[None] / PARTS * SR / f0[i:i + 512, None]
        k = np.floor(late).astype(int)
        r = np.arange(len(c))[:, None]
        score[i:i + 512] = c[r, k] * (1 - late + k) + c[r, k + 1] * (late - k)
    steps = np.arange(-4, 5)
    best, came = score[0].copy(), np.zeros((n, PARTS), int)
    for i in range(1, n):
        ways = np.stack([np.roll(best, d) - stiff * d * d for d in steps])
        came[i] = ways.argmax(0)
        best = ways.max(0) + score[i]
    s = int(best.argmax())
    moves = np.zeros(n)
    for i in range(n - 1, 0, -1):
        d = int(steps[came[i, s]])
        moves[i] = d
        s = (s - d) % PARTS
    return gaussian_filter1d((at[s] + np.cumsum(moves)) / PARTS, 2.0)


def over(x: np.ndarray, y: np.ndarray, hz: float) -> np.ndarray:
    """x up to hz, y above."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    u = 0.5 * np.pi * np.clip(1 + np.log2(np.maximum(f, 1) / hz) / FADE, 0, 1)
    return np.fft.irfft(np.fft.rfft(x) * np.cos(u) + np.fft.rfft(y) * np.sin(u), len(x))


@torch.inference_mode()
def add(e: example.Example, singer: sing.Singer, hz: float, st: sing.Style | None = None, steps: int = 8,
        said: bool = True) -> np.ndarray:
    """The recording with a treble of its singer's from hz on, dry and without noise. said: the words are known; else
    a voice with holes goes by its ears."""
    st, dev = st or sing.Style(), singer.dev
    f = e.frames(device=dev)
    low = torch.from_numpy(BANDS < hz).float().to(dev).expand(1, e.n, -1)
    ph = f["ph"][0].cpu().numpy()
    held = np.isin(ph, sing.VOWEL) & (f["since"][0].cpu().numpy() >= 2) & (f["until"][0].cpu().numpy() > 2)
    held = torch.from_numpy(held.astype(np.float32))[None].to(dev)
    clear = np.where(np.isin(ph, sing.VOWEL + sing.REST), 0, take.plainness(st.diction) * said)
    none = torch.zeros(1, device=dev)
    m = singer.voice.paint(f | dict(
        who=singer.who(singer.voice, {}), lang=torch.full_like(f["lang"], len(LANGS)), known=low, know_loud=held,
        know_noise=0 * held, shift=none, air=none.long(), know_words=none + (said or not singer.voice.shape.holes),
        clear=torch.from_numpy(clear)[None].long().to(dev)), steps=steps, seed=st.seed, push=st.push)
    if said and st.diction is not None:  # nothing below tells how strong an s was
        m = sing._sharpen(m, ph, f["loud"][0].cpu().numpy(), st.diction)
    return lay(e.x, m, f["f0"], hz, singer.voc) / e.gain


@torch.inference_mode()
def lay(x: np.ndarray, m: torch.Tensor, f0: torch.Tensor, hz: float, voc: torch.nn.Module) -> np.ndarray:
    """x up to hz, and above it what the picture m has there, in step with x."""
    y = voc.long(m, f0)[0].float().cpu().numpy()
    turn = behind(x, y, f0[0].cpu().numpy(), hz)
    y = voc.long(m, f0, ahead=torch.from_numpy(turn).to(f0)[None])[0].float().cpu().numpy()
    return over(x[: len(y)], y - buzz(y.astype(float)), hz).astype(np.float32)

"""The same singing in other rooms, through other microphones and out of old machines.

The recordings the voice learns from are clean and dry. Those that somebody wants to mend are not. So in part of
the training the sound that is there already goes through this first: a room, the colour of a microphone or of a
horn, a narrow band, hiss, crackle. All of it is one multiplication in the frequency domain plus noise.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .audio import SR


def _uniform(g: torch.Generator, n: int, lo: float, hi: float) -> Tensor:
    return lo + (hi - lo) * torch.rand(n, 1, device=g.device, generator=g)


def _curve(g: torch.Generator, n: int, x: Tensor, sizes: tuple[float, ...]) -> Tensor:
    """Smooth random colour in dB over x, which runs from 0 to 1 along the pitch axis."""
    y = torch.zeros((n, len(x)), device=g.device)
    for j, a in enumerate(sizes, 1):
        y += a * _uniform(g, n, -1, 1) * torch.cos(math.pi * (j * x[None] + _uniform(g, n, 0, 2)))
    return y


def _room(g: torch.Generator, n: int, size: int, f: Tensor) -> Tensor:
    """Spectra of rooms: the direct sound, a few early reflections and a tail that loses its treble first."""
    t = torch.arange(size, device=g.device)[None] / SR
    long = 0.25 * (10 ** _uniform(g, n, 0, 1.05))  # seconds for 60 dB
    short = long * _uniform(g, n, 0.25, 0.8)
    lag = _uniform(g, n, 0.004, 0.04)
    h = 0
    split = torch.sigmoid((torch.log2(f.clamp(min=20))[None] - torch.log2(_uniform(g, n, 1200, 4000))) * 2.5)
    for seconds, part in ((long, 1 - split), (short, split)):
        tail = torch.randn((n, size), device=g.device, generator=g) * torch.exp(-6.91 * (t - lag) / seconds) * (t > lag)
        tail = tail * (t < 2.2)
        h = h + torch.fft.rfft(tail) * part
    h = h / h.abs().square().mean(1, keepdim=True).sqrt()
    early = torch.zeros((n, size), device=g.device)
    for _ in range(8):
        at = (_uniform(g, n, 0.002, 0.06) * SR).long()
        early.scatter_add_(1, at, _uniform(g, n, -0.35, 0.35))
    wet = 10 ** (_uniform(g, n, -26, 0) / 20) * (_uniform(g, n, 0, 1) > 0.2)
    return 1 + torch.fft.rfft(early) * wet * 1.5 + h * wet


def spoil(w: Tensor, g: torch.Generator) -> Tensor:
    """(B, samples) -> the same, as other rooms, microphones and machines would give it."""
    n, m = w.shape
    size = 2 ** math.ceil(math.log2(m))
    f = torch.fft.rfftfreq(size, 1 / SR, device=w.device)
    octave = torch.log2(f.clamp(min=20) / 1000)
    x = ((octave + 4) / 8.5).clamp(0, 1)
    db = _curve(g, n, x, (6, 5, 4, 3))
    for _ in range(3):  # a horn or a cheap microphone rings
        ring = (_uniform(g, n, 0, 1) > 0.8) * _uniform(g, n, 4, 14)
        db = db + ring * torch.exp(-((octave[None] - _uniform(g, n, -2, 2)) * _uniform(g, n, 1.5, 6)).square())
    top, low = _uniform(g, n, math.log2(2.5), math.log2(14)), _uniform(g, n, -3.7, -1.5)
    db = db - (_uniform(g, n, 0, 1) < 0.45) * _uniform(g, n, 24, 90) * (octave[None] - top).clamp(min=0)
    db = db - (_uniform(g, n, 0, 1) < 0.3) * 24 * (low - octave[None]).clamp(min=0)
    y = torch.fft.rfft(w, size) * _room(g, n, size, f) * 10 ** (db / 20)
    level = w.square().mean(1, keepdim=True).sqrt() + 1e-5
    y = torch.fft.irfft(y, size)[:, :m]
    y = y * level / (y.square().mean(1, keepdim=True).sqrt() + 1e-5)
    hiss = torch.fft.rfft(torch.randn((n, size), device=w.device, generator=g))
    tilt = _curve(g, n, x, (8, 5, 3)) + _uniform(g, n, -7, 2) * octave[None]
    hiss = torch.fft.irfft(hiss * 10 ** (tilt / 20), size)[:, :m]
    hiss = hiss / (hiss.square().mean(1, keepdim=True).sqrt() + 1e-5)
    y = y + hiss * level * 10 ** (-_uniform(g, n, 12, 50) / 20) * (_uniform(g, n, 0, 1) < 0.65)
    hit = torch.rand((n, m), device=w.device, generator=g) < 10 ** _uniform(g, n, 0.3, 1.6) / SR
    click = hit * torch.randn((n, m), device=w.device, generator=g) * (_uniform(g, n, 0, 1) < 0.15)
    y = y + click * level * 6
    return y * 10 ** (_uniform(g, n, -4, 3) / 20)


def age(w: Tensor, g: torch.Generator) -> Tensor:
    """(B, samples) -> old recordings from which somebody has taken the noise and the orchestra: a narrow band with
    nothing at all around it, holes wherever the voice was weak, and traces of other music."""
    n, m = w.shape
    w = spoil(w, g)
    w = w + torch.roll(w, 1, 0) * 10 ** (_uniform(g, n, -36, -12) / 20) * (_uniform(g, n, 0, 1) < 0.4)
    size, hop = 2048, 512
    window = torch.hann_window(size, device=w.device)
    s = torch.stft(w, size, hop, window=window, return_complex=True)
    octave = torch.log2(torch.fft.rfftfreq(size, 1 / SR, device=w.device).clamp(min=10))[None]
    low, top = _uniform(g, n, math.log2(60), math.log2(350)), _uniform(g, n, math.log2(2800), math.log2(12000))
    db = -_uniform(g, n, 24, 150) * ((low - octave).clamp(min=0) + (octave - top).clamp(min=0))
    level = 20 * torch.log10(s.abs() + 1e-6)
    level = torch.nn.functional.avg_pool2d(level[:, None], (5, 3), 1, (2, 1))[:, 0]
    deep = level.amax((1, 2), keepdim=True) - _uniform(g, n, 25, 60)[..., None]
    hole = ((level - deep) / 8).clamp(-1, 0) * 90 * (_uniform(g, n, 0, 1) < 0.6)[..., None]
    s = s * 10 ** ((db[..., None] + hole) / 20)
    return torch.istft(s, size, hop, window=window, length=m)

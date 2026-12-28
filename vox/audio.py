"""Sound in and out, and the mel picture of sound that the voice model paints.

The mel settings are those of the vocoder: 44.1 kHz, hop 512, 128 bands from 40 Hz to 16 kHz.
Frame i is centred on (i + 0.5) * HOP / SR seconds.
"""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

SR, HOP, NFFT, MELS, FMIN, FMAX = 44100, 512, 2048, 128, 40.0, 16000.0
FPS = SR / HOP
# analysis windows that move pitch and formants by up to 5 semitones; a fixed few, because the GPU
# compiles an FFT for every new length
WINDOWS = (1536, 1620, 1728, 1800, 1920, 2160, 2304, 2400, 2560, 2700)


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    try:
        x, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:  # a telephone's m4a, the sound of a film
        if not Path(path).is_file() or not shutil.which("ffmpeg"):
            raise
        y = subprocess.run(["ffmpeg", "-v", "error", "-i", f"file:{path}", "-vn", "-ac", "1", "-ar", str(sr),
                            "-f", "f32le", "-"], check=True, stdout=subprocess.PIPE).stdout
        return np.frombuffer(y, "<f4").copy()
    x = x.mean(1)
    return x if rate == sr else soxr.resample(x, rate, sr, quality="HQ")


def save(path: str | Path, x: np.ndarray, sr: int = SR, subtype: str = "PCM_24") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, sr, subtype=subtype)


def _hz2mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, float)
    return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27),
                    f / (200 / 3))


def _mel2hz(m: np.ndarray) -> np.ndarray:
    return np.where(m >= 15, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)), m * 200 / 3)


def _edges(bands: int, lo: float, hi: float) -> np.ndarray:
    return _mel2hz(np.linspace(_hz2mel(np.array(lo)), _hz2mel(np.array(hi)), bands + 2))


def slaney(sr: int, nfft: int, bands: int, lo: float, hi: float) -> np.ndarray:
    """Area-normalised triangular filters on the Slaney scale (librosa's default)."""
    freqs = np.linspace(0, sr / 2, nfft // 2 + 1)
    edges = _edges(bands, lo, hi)
    d = np.diff(edges)
    ramps = edges[:, None] - freqs[None]
    w = np.maximum(0, np.minimum(-ramps[:-2] / d[:-1, None], ramps[2:] / d[1:, None]))
    return (w * (2 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


@lru_cache(8)
def _bank(device: str) -> torch.Tensor:
    return torch.from_numpy(slaney(SR, NFFT, MELS, FMIN, FMAX)).to(device)


BANDS = _edges(MELS, FMIN, FMAX)[1:-1]  # their middles in Hz


def bright(m: torch.Tensor) -> np.ndarray:
    """(frames, 128) mel -> dB above 2.5 kHz in every frame, for comparing one hiss with another."""
    e = _edges(MELS, FMIN, FMAX)
    wide = np.where(BANDS > 2500, (e[2:] - e[:-2]) / 2, 0)
    return 10 * np.log10((np.exp(2 * m.double().cpu().numpy()) * wide).sum(1) + 1e-12)


def mel(x: torch.Tensor, shift: float = 0.0) -> torch.Tensor:
    """(B, samples) -> (B, frames, 128) natural-log mel.

    shift moves pitch and formants together by that many semitones, keeping time, by analysing
    with a longer or shorter window: a cheap way to hear the same singer with another body size.
    """
    factor = 2 ** (shift / 12)
    n = int(round(NFFT * factor))
    pad = n - HOP
    y = F.pad(x[:, None], (pad // 2, (pad + 1) // 2), mode="reflect")[:, 0]
    s = torch.stft(y, n, HOP, n, torch.hann_window(n, device=x.device), center=False,
                   return_complex=True).abs()
    if n != NFFT:
        size = NFFT // 2 + 1
        s = F.pad(s, (0, 0, 0, max(0, size - s.shape[1])))[:, :size] * NFFT / n
    return torch.log(torch.clamp(_bank(str(x.device)) @ s, min=1e-5)).transpose(1, 2)


def frames(samples: int) -> int:
    return samples // HOP


def loudness(x: torch.Tensor) -> torch.Tensor:
    """(B, samples) -> (B, frames) RMS level in dB over the mel window."""
    y = F.pad(x[:, None], ((NFFT - HOP) // 2, (NFFT - HOP) // 2), mode="reflect")
    p = F.avg_pool1d(y.square(), NFFT, HOP)[:, 0]
    return 10 * torch.log10(p + 1e-10)

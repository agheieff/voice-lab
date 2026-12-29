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
import scipy.sparse
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

SR, HOP, NFFT, MELS, FMIN, FMAX = 44100, 512, 2048, 128, 40.0, 16000.0
FPS = SR / HOP
# analysis windows that move pitch and formants by up to 5 semitones; a fixed few, because the GPU
# compiles an FFT for every new length
WINDOWS = (1536, 1620, 1728, 1800, 1920, 2160, 2304, 2400, 2560, 2700)


def _frames(f: sf.SoundFile, n: int | None) -> np.ndarray:
    """The next n frames, or all there are. A flac that was written into a pipe does not know how many it has."""
    if n is not None or len(f) < 1 << 40:
        return f.read(-1 if n is None else n, dtype="float32", always_2d=True)
    out = []
    while len(x := f.read(1 << 20, dtype="float32", always_2d=True)):
        out.append(x)
    return np.concatenate(out)


def load(path: str | Path, sr: int = SR, mono: bool = True, span: tuple[float, float] | None = None) -> np.ndarray:
    """(n,), or (2, n) if not mono; span: only these seconds."""
    a, long = (span[0], span[1] - span[0]) if span else (0.0, None)
    try:
        with sf.SoundFile(path) as f:
            f.seek(min(int(a * f.samplerate), len(f)))
            rate = f.samplerate
            x = _frames(f, None if long is None else int(long * rate))
    except sf.LibsndfileError as e:  # a telephone's m4a, the sound of a film
        if not Path(path).is_file():
            raise FileNotFoundError(f"no {path}") from None
        if not shutil.which("ffmpeg"):
            raise ValueError(f"{path} cannot be read without ffmpeg: {e.error_string}") from None
        cut = ["-ss", str(a), "-t", str(long)] if span else []
        got = subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", f"file:{path}", "-vn", "-ac", "1" if mono else "2",
                              "-ar", str(sr), "-f", "f32le", "-"], stdout=subprocess.PIPE)
        if got.returncode:
            raise ValueError(f"no sound can be read from {path}")
        y = np.frombuffer(got.stdout, "<f4").copy()
        return y if mono else y.reshape(-1, 2).T
    x = x.mean(1) if mono else (np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2])
    return (x if rate == sr else soxr.resample(x, rate, sr, quality="HQ")).T


# the endings of the files that save can write
SOUNDS = tuple(f".{k.lower()}" for k in sf.available_formats() if sf.check_format(k, "PCM_24"))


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


@lru_cache
def _few(n: int) -> scipy.sparse.csr_matrix:
    """The filters for a processor: 98 of 100 numbers in them are zeros, which it need not multiply."""
    bank = _bank("cpu").numpy()
    top = min(n // 2 + 1, int(np.flatnonzero(bank.any(0))[-1]) + 1)
    return scipy.sparse.csr_matrix(bank[:, :top] * np.float32(NFFT / n))


def _mel(y: np.ndarray, n: int) -> torch.Tensor:
    """The same on a processor, a few frames at a time: they stay in its cache, which makes it five times as fast."""
    rows = np.lib.stride_tricks.sliding_window_view(y, n, -1)[:, ::HOP]
    window, bank = torch.hann_window(n).numpy(), _few(n)
    out = np.empty((*rows.shape[:2], MELS), np.float32)
    for row, m in zip(rows, out):
        for i in range(0, len(m), 32):
            s = torch.fft.rfft(torch.from_numpy(row[i:i + 32] * window)).numpy()
            m[i:i + 32] = (bank @ np.abs(s[:, :bank.shape[1]]).T.copy()).T
    return torch.from_numpy(np.log(np.maximum(out, 1e-5, out=out), out=out))


def mel(x: torch.Tensor, shift: float = 0.0) -> torch.Tensor:
    """(B, samples) -> (B, frames, 128) natural-log mel.

    shift moves pitch and formants together by that many semitones, keeping time, by analysing
    with a longer or shorter window: a cheap way to hear the same singer with another body size.
    """
    factor = 2 ** (shift / 12)
    n = int(round(NFFT * factor))
    pad = n - HOP
    y = F.pad(x[:, None], (pad // 2, (pad + 1) // 2), mode="reflect")[:, 0]
    if y.device.type == "cpu" and not y.requires_grad:
        return _mel(y.numpy(), n)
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

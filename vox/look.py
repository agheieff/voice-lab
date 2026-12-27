"""Pictures of sung sound: spectrogram and pitch, and what was meant if the plan (A.npz) lies beside A.wav.

    python -m vox.look OUT.png A.wav [B.wav ...] [--from 0 --to 8 --top 8000]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import soxr  # noqa: E402

from . import phones  # noqa: E402
from .audio import FPS, SR, load  # noqa: E402


def track(x: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Pitch per frame in Hz, 0 where nothing is voiced."""
    from .rmvpe import RATE, Tracker

    t = Tracker(device)
    return t.many([soxr.resample(x.astype(np.float32), SR, RATE, quality="HQ")], [len(x) // 512])[0]


def spectrum(x: np.ndarray, top: float, window: int = 1024, hop: int = 128) -> np.ndarray:
    y = torch.from_numpy(x.astype(np.float32))
    s = torch.stft(y, 2048, hop, window, torch.hann_window(window), return_complex=True).abs()
    s = 20 * torch.log10(s[: int(top / SR * 2048)] + 1e-5)
    return s.numpy()


def picture(path: str | Path, rows: list[dict], a: float = 0.0, b: float | None = None, top: float = 8000,
            window: int = 1024, pitch: bool = True) -> None:
    """rows: dicts with x (samples), title and, if known, rec (a labelled clip) and f0 per frame."""
    k = 2 if pitch else 1
    ratio = [3, 1.3] * len(rows) if pitch else [1] * len(rows)
    fig, axes = plt.subplots(k * len(rows), 1, figsize=(18, (4.6 if pitch else 3.4) * len(rows)),
                             gridspec_kw=dict(height_ratios=ratio), squeeze=False)
    for i, r in enumerate(rows):
        x = r["x"]
        t0 = r.get("at", a)
        t1 = min(len(x) / SR, t0 + ((b - a) if b is not None else 1e9))
        cut = x[int(t0 * SR):int(t1 * SR)]
        s = spectrum(cut, top, window)
        ax = axes[k * i][0]
        hi = np.percentile(s, 99.7)
        ax.imshow(s, origin="lower", aspect="auto", extent=(t0, t1, 0, top / 1000), cmap="magma", vmin=hi - 75,
                  vmax=hi)
        ax.set_title(r.get("title", ""), loc="left", fontsize=10)
        rec = r.get("rec")
        if rec:
            for p, t in zip(rec["ph"], rec["t0"]):
                if t0 <= t <= t1:
                    ax.axvline(t, color="w", lw=0.4, alpha=0.6)
                    ax.text(t, top / 1000 * 0.94, p, color="w", fontsize=8, clip_on=True)
        if pitch:
            f0 = r["f0"] if "f0" in r else track(x)
            tt = (np.arange(len(f0)) + 0.5) / FPS
            m = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
            ax = axes[k * i + 1][0]
            q = (tt >= t0) & (tt <= t1)
            ax.plot(tt[q], m[q], lw=1)
            if rec:
                for p, t, e in zip(rec["pitch"], rec["t0"], [*rec["t0"][1:], len(x) / SR]):
                    if p and e > t0 and t < t1:
                        ax.plot([t, e], [p, p], color="C3", lw=1, alpha=0.6)
            ax.set_xlim(t0, t1)
            ax.grid(alpha=0.3)
            if np.isfinite(m[q]).any():
                ax.set_ylim(np.nanpercentile(m[q], 1) - 2, np.nanpercentile(m[q], 99) + 2)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=75)
    plt.close(fig)


def plan(wav: Path) -> dict | None:
    """Sounds and notes from the plan that songs.show keeps beside a stem."""
    if not wav.with_suffix(".npz").exists():
        return None
    z = np.load(wav.with_suffix(".npz"))
    ph, note = z["ph"].astype(int), z["note"].astype(int)
    new = np.r_[True, ph[1:] != ph[:-1]]
    at = np.flatnonzero(new | np.r_[True, note[1:] != note[:-1]])
    return dict(ph=[phones.SYMBOLS[ph[i]] if new[i] else "" for i in at], t0=at / FPS, pitch=note[at])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("wav", nargs="+")
    p.add_argument("--from", dest="a", type=float, default=0)
    p.add_argument("--to", dest="b", type=float, default=None)
    p.add_argument("--top", type=float, default=8000)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--no-pitch", action="store_true")
    o = p.parse_args()
    torch.set_num_threads(8)
    rows = [dict(x=load(w), title=Path(w).name, rec=plan(Path(w))) for w in o.wav]
    picture(o.out, rows, o.a, o.b, o.top, o.window, not o.no_pitch)

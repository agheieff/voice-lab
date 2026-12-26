"""Consonants one by one: rendered stems against recordings of the singers the voice learnt from.

For every consonant between two sounds of a phrase: length, level against the louder neighbouring
vowel, brightness (centre of the spectrum above 1 kHz) and how much of it is tone rather than noise
below 1.5 kHz. The recordings give the middle and the spread; "far" counts how many spreads the
rendered middle lies away.

    python -m vox.consonants STEM.wav ... --sets it [--singers IT-Bass-1 ...] [--least 8]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import phones
from .audio import FPS, HOP, SR, load
from .data import Timeline

NAMES = ("ms", "level", "kHz", "tone")
WIN = 1024


def facts(x: np.ndarray, ph: np.ndarray, f0: np.ndarray, out: dict[str, list]) -> None:
    n = min(len(ph), len(x) // HOP - 2)
    pad = np.pad(x, (WIN // 2, WIN))
    f = np.fft.rfftfreq(WIN, 1 / SR)
    w = np.hanning(WIN)
    vowel = np.isin(ph, [phones.ID[p] for p in phones.SYLLABIC])
    cut = np.r_[np.flatnonzero(np.r_[True, ph[1:n] != ph[:n - 1]]), n]

    def spectrum(i: int) -> np.ndarray:
        a = i * HOP + HOP // 2
        return np.abs(np.fft.rfft(pad[a:a + WIN] * w)) ** 2

    for k in range(1, len(cut) - 2):
        a, b = cut[k], cut[k + 1]
        p = phones.SYMBOLS[ph[a]]
        if vowel[a] or p in (phones.SIL, phones.BREATH) or not (vowel[a - 1] or vowel[b]) or b - a < 2:
            continue
        near = [np.median([spectrum(i).sum() for i in q]) for q, ok in (
            (range(max(0, a - 7), a - 2), vowel[a - 1]), (range(b + 3, min(n, b + 8)), vowel[b])) if ok and len(q)]
        if not near:
            continue
        s = np.array([spectrum(i) for i in range(a, b)])
        e = s.sum(1)
        ref = max(near) + 1e-9
        stop = "stop" in {g for g, v in zip(phones.FEATURES, phones.VECTORS[ph[a]]) if v == 1}
        top = s[:, f > 1000]
        bright = (top.sum(0) * f[f > 1000]).sum() / (top.sum() + 1e-9) / 1000
        pitch = np.median(f0[a:b][f0[a:b] > 0]) if (f0[a:b] > 0).any() else 0
        tone = np.nan
        if pitch > 60:
            low = (f > 60) & (f < 1500)
            comb = np.abs((f / pitch + 0.5) % 1 - 0.5) * pitch < 60
            tone = 10 * np.log10(s[:, low & comb].sum() / (s[:, low & ~comb].sum() + 1e-9))
        level = 10 * np.log10((e.min() if stop else np.median(e)) / ref + 1e-9)
        out.setdefault(p, []).append(((b - a) * 1000 / FPS, level, bright, tone))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("stems", nargs="+", type=Path)
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--singers", nargs="*")
    a.add_argument("--least", type=int, default=8)
    a.add_argument("--every", type=int, default=3, help="take every so many clips of the recordings")
    o = a.parse_args()
    made: dict[str, list] = {}
    real: dict[str, list] = {}
    for p in o.stems:
        plan = np.load(p.with_suffix(".npz"))
        facts(np.asarray(load(p), float), plan["ph"].astype(int), np.where(plan["note"] > 0, plan["f0"], 0), made)
    tl = Timeline(o.sets)
    for c in [c for c in tl.clips if not o.singers or c["singer"] in o.singers][::o.every]:
        q = slice(c["at"], c["at"] + c["n"])
        facts(tl.wave(c["at"], c["n"]).astype(float) / 32768, tl.f["ph"][q].astype(int),
              np.where(tl.f["voiced"][q] > 0, tl.f["f0"][q], 0), real)
    print(f"{'':4s} {'made':>5s} {'real':>5s}  " + "  ".join(f"{k:>5s} made / real (spread)" for k in NAMES) + "   far")
    away = []
    for p in sorted(made, key=lambda p: -len(made[p])):
        if len(made[p]) < o.least or len(real.get(p, [])) < 20:
            continue
        m, r = np.array(made[p]), np.array(real[p])
        mid, own = np.nanmedian(r, 0), np.nanmedian(m, 0)
        spread = (np.nanpercentile(r, 84, 0) - np.nanpercentile(r, 16, 0)) / 2
        far = np.abs(own - mid) / np.maximum(spread, 1e-3)
        away.append(far)
        print(f"{p:4s} {len(m):5d} {len(r):5d}  " + "  ".join(
            f"{x:8.1f} / {y:6.1f} ({z:5.1f}) " for x, y, z in zip(own, mid, spread)), "", *(f"{v:.1f}" for v in far))
    if away:
        print("mean distance in spreads:", " ".join(f"{k} {v:.2f}" for k, v in zip(NAMES, np.nanmean(away, 0))))


if __name__ == "__main__":
    main()

"""Did the voice slip? Needs only a stem and the plan beside it (.npz), no models and no recordings.

    python -m vox.slips STEM.wav [STEM.wav ...] [--worst 10]

It looks for two things that no average shows. Inside a word the sound breaks off for a moment: that is heard in the
stem. Or a vowel stands beside its note: that is read in the plan, whose pitch the vocoder follows. The worst places are
listed with their time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .audio import FPS, HOP, load
from .phones import SYMBOLS
from .sing import VOWEL, holes, seams

FAR = 60  # cents


def breaks(y: np.ndarray, ph: np.ndarray, word: np.ndarray, loud: np.ndarray) -> list[tuple[int, float]]:
    """At which frame, and by how many dB, the sound y drops out inside a vowel or falls between two of a word."""
    n = min(len(ph), len(y) // HOP)
    level = 10 * np.log10((y[:n * HOP].reshape(n, HOP).astype(float) ** 2).mean(1) + 1e-9)
    out = [((a + c) // 2, much) for a, c, much in holes(y, ph, loud)]
    for t, least in seams(ph[:n], word[:n], level):
        lack = least - level[t]
        if lack.max() > 2 and not any(t[0] <= k <= t[-1] for k, _ in out):
            out.append((int(t[lack.argmax()]), float(lack.max()) + 3))  # seams allows for 3
    return out


def beside(ph: np.ndarray, note: np.ndarray, f0: np.ndarray) -> list[tuple[int, float]]:
    """Where every vowel begins, and how many cents its middle half is above the note."""
    vowel = np.isin(ph, VOWEL) & (note > 0)
    cut = np.flatnonzero(np.r_[True, (note[1:] != note[:-1]) | (vowel[1:] != vowel[:-1]), True])
    cents = 1200 * np.log2(np.maximum(f0, 1) / 440) + 6900 - 100 * note
    return [(int(a), float(np.median(cents[a + (c - a) // 4:c - (c - a) // 4])))
            for a, c in zip(cut[:-1], cut[1:]) if vowel[a] and c - a > 5]


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("stems", nargs="+", type=Path)
    a.add_argument("--worst", type=int, default=10)
    o = a.parse_args()
    for f in o.stems:
        plan = np.load(f.with_suffix(".npz"))
        ph, word, note = (plan[k].astype(int) for k in ("ph", "word", "note"))
        torn, vowels = breaks(np.asarray(load(f)), ph, word, plan["loud"]), beside(ph, note, plan["f0"])
        off = [(k, c) for k, c in vowels if abs(c) > FAR]
        print(f"{f.name}: breaks in {np.isin(ph, VOWEL).sum() / FPS:.0f} s of vowels: {len(torn)}; "
              f"more than {FAR} cents beside their note: {len(off)} of {len(vowels)} vowels")
        rows = [(-d / 8, k, f"breaks off, {d:.0f} dB") for k, d in torn]
        rows += [(-abs(c) / FAR, k, f"{c:+.0f} cents") for k, c in off]
        for _, k, what in sorted(rows)[: o.worst]:
            print(f"   {k / FPS:6.1f} s  {SYMBOLS[ph[k]]}  {what}")


if __name__ == "__main__":
    main()

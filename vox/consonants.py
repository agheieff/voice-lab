"""Consonants one by one: rendered stems against the singers the voice learnt from.

The ear lays the known sounds over a stem exactly as it did over the recordings, and the same few numbers are taken
from both, from band energies every 1.5 ms. Levels are in dB against the vowel that follows (or goes before).

  stops     hum     below 400 Hz while it is shut          shut   above 400 Hz while it is shut
            burst   rise above 1.2 kHz at the release      lag    ms from the release to the full vowel
  s, f, ʃ   level   above 1.2 kHz                          gap    how far it falls before the vowel begins
  n, l, r   level   from 1.2 to 5.5 kHz                    turn   dB in 6 ms where it opens into the vowel

    python -m vox.consonants STEM.wav ... --sets it [--singers IT-Soprano-1 ...] [--least 6] [--list k "d̪"]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import ear, phones
from .audio import FPS, HOP, load
from .measure import track

FINE = ear.SR / ear.FINE  # rows a second
NAMES = dict(stop=("hum", "shut", "burst", "lag"), hiss=("level", "gap"), hum=("level", "turn"))


def _kind(p: str) -> str:
    has = {f for f, x in zip(phones.FEATURES, phones.VECTORS[phones.ID[p]]) if x == 1}
    if p in phones.SHUT:
        return "stop"
    if p in phones.SYLLABIC or p in (phones.SIL, phones.BREATH) or p[-1] == "|":
        return ""
    return "hiss" if "fricative" in has and "voiced" not in has else "hum" if has & {
        "nasal", "lateral", "trill", "tap"} else ""


def _sum(e: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return 10 * np.log10((10 ** (e[:, lo:hi] / 10)).sum(1) + 1e-9)


def facts(e: np.ndarray, c: dict) -> list[tuple[str, float, tuple[float, ...]]]:
    """(sound, second, numbers) for every consonant with a vowel after it. e: ear.bands of the sound of clip c."""
    t = [*c["t0"], c["n"] / FPS]
    ph, bad = c["ph"], c.get("bad", [0] * len(c["ph"]))
    out = []
    low, high, mid = _sum(e, 0, 1), _sum(e, 2, 6), _sum(e, 2, 4)
    rest = _sum(e, 1, 6)
    for i, p in enumerate(ph[:-1]):
        kind = _kind(p)
        a, b = int(t[i] * FINE), int(t[i + 1] * FINE)
        if not kind or ph[i + 1] not in phones.SYLLABIC or t[i + 2] - t[i + 1] < 0.09 or bad[i] or bad[i + 1]:
            continue
        v = slice(b + int(0.035 * FINE), b + int(min(0.12, t[i + 2] - t[i + 1] - 0.01) * FINE))
        if kind == "stop":
            z = int(t[i - 1] * FINE) if i else a
            shut = slice(max(z, a - int(0.035 * FINE)), max(z + 1, a - 2))
            if a - z < 8:
                continue
            near = slice(max(0, a - 12), max(1, a - 2))
            full = np.median(rest[v]) - 10
            on = np.flatnonzero(rest[a:a + int(0.2 * FINE)] > full)
            burst = high[a:a + 9].max() - np.median(high[near])
            # the vowel itself opens within a few steps of a voiced stop: what counts is the rise at the release
            out.append((p, t[i], (np.median(low[shut]) - np.median(low[v]), np.median(rest[shut]) - np.median(rest[v]),
                                  burst, (on[0] if len(on) else np.nan) / FINE * 1000)))
        elif kind == "hiss" and b - a > 12:
            level = np.percentile(high[a:b], 75)
            dip = high[max(a, b - 24):b + 12]
            out.append((p, t[i], (level - np.median(rest[v]), min(level, np.median(high[v])) - dip.min())))
        elif kind == "hum" and b - a > 8:
            turn = np.max(mid[b - 2:b + 14] - mid[b - 6:b + 10])
            out.append((p, t[i], (np.median(mid[a + 2:b - 2]) - np.median(mid[v]), turn)))
    return out


def said(ph: np.ndarray, word: np.ndarray, names: list[str]) -> list[list[str]]:
    """The words of a rendered song as sounds, from its frames."""
    out: list[list[str]] = []
    cut = np.flatnonzero(np.r_[True, (ph[1:] != ph[:-1]) | (word[1:] != word[:-1])])
    last = None
    for i in cut:
        p, w = names[ph[i]], int(word[i])
        if w < 0 or p in (phones.SIL, phones.BREATH):
            continue
        if w != last:
            out.append([])
        if p[-1] != "|":
            out[-1].append(p)
        last = w
    return out


def lay(net: ear.Ear, x: np.ndarray, words: list[list[str]], lang: str) -> tuple[np.ndarray, dict]:
    """Band energies and labels of a sound whose words are known."""
    n = len(x) // HOP
    xt = torch.from_numpy(np.asarray(x[: n * HOP], np.float32)).to(net.inp.weight.device)
    v = torch.from_numpy((track(x)[:n] > 0).astype(np.uint8)).to(xt.device)
    e = ear.bands(xt).float().cpu().numpy()
    return e, ear.place(ear.hear(net, xt, v).cpu().numpy(), e, words, n, lang)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stems", nargs="+", type=Path)
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--singers", nargs="*")
    a.add_argument("--lang", default="", help="of the stems; the first set, if it is not said")
    a.add_argument("--least", type=int, default=6)
    a.add_argument("--every", type=int, default=2, help="take every so many clips of the recordings")
    a.add_argument("--list", nargs="*", default=[], help="these sounds one by one")
    o = a.parse_args()
    torch.set_num_threads(8)
    net = ear.load("cpu")
    made, real = defaultdict(list), defaultdict(list)
    for f in o.stems:
        plan = np.load(f.with_suffix(".npz"))
        e, c = lay(net, np.asarray(load(f), np.float32), said(plan["ph"].astype(int), plan["word"].astype(int),
                                                              phones.SYMBOLS), o.lang or o.sets[0])
        for p, t, v in facts(e, c):
            made[p].append(v)
            if p in o.list:
                print(f"{f.stem} {t:7.2f} s  {p:3s} " + "  ".join(f"{k} {x:6.1f}" for k, x in zip(NAMES[_kind(p)], v)))
    for name in o.sets:
        s = ear.Set(name)
        for c in [c for c in s.clips if not o.singers or c["singer"] in o.singers][:: o.every]:
            e = ear.bands(torch.from_numpy(s.sound(c).astype(np.float32) / 32768)).numpy()
            for p, _, v in facts(e, c):
                real[p].append(v)
    away = defaultdict(list)
    print("median of the stems / of the singers (their middle half)")
    for p in sorted(made, key=lambda p: (_kind(p), -len(made[p]))):
        if len(made[p]) < o.least or len(real[p]) < 20:
            continue
        m, r = np.array(made[p]), np.array(real[p])
        q = np.nanpercentile(r, (25, 50, 75), axis=0)
        row = []
        for k, name in enumerate(NAMES[_kind(p)]):
            x = np.nanmedian(m[:, k])
            away[_kind(p), name].append(abs(x - q[1, k]) / max(1e-3, (q[2, k] - q[0, k]) / 2))
            row.append(f"{name} {x:6.1f} / {q[1, k]:6.1f} ({q[0, k]:5.1f}..{q[2, k]:5.1f})")
        print(f"{p:3s} {len(m):4d} {len(r):5d}  " + "  ".join(row))
    print("mean distance, 1 is the edge of the singers' middle half:",
          "  ".join(f"{k} {n} {np.mean(v):.2f}" for (k, n), v in away.items()))


if __name__ == "__main__":
    main()

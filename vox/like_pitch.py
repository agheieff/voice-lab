"""The section "pitch" of like.json: where a' lies. See like.py.

A sample alone tells the cents beside the nearest semitone, and not that all of it is a semitone lower than printed, as
in old music. That needs the score and its clock: then the notes are looked for where they are written, and a semitone
higher, and one lower, and so on.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, stft

from .audio import SR
from .like import Case

NUMBERS = {"cents": ("cents above the nearest semitone, from a' = 440", "plain"),
           "semitones": ("by which it sounds higher than it is written", "plain")}
USUAL = {"cents": 0.0}
DIFFER = {"cents": 20.0}
SIZE, HOP = 16384, 4096
PART = 2.5  # seconds that tell one thing
LEAST = 2.0  # cents: no scale is tuned as evenly as this


def _pictures(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f, _, z = stft(np.atleast_2d(x).sum(0), SR, "hann", SIZE, SIZE - HOP, padded=False)
    return f, 20 * np.log10(np.abs(z.T) + 1e-7)


def peaks(x: np.ndarray) -> list[np.ndarray]:
    """For every moment rows of MIDI pitch, exact to a cent or so, and weight, of the tones between 90 and 1500 Hz."""
    f, db = _pictures(x)
    use, out = (f > 90) & (f < 1500), []
    lo, top = int(np.flatnonzero(use)[0]), db[:, use].max()
    for y in db:
        i = lo + find_peaks(y[use], height=max(y[use].max() - 35, top - 50), prominence=12)[0]
        a, b, c = y[i - 1], y[i], y[i + 1]
        hz = (i + 0.5 * (a - c) / (a - 2 * b + c)) * f[1]
        # the fifth and the seventh overtone lie 14 and 31 cents beside the scale
        odd = [any(abs(1200 * np.log2(h / (k * g))) < 25 for g in hz for k in (5, 7)) for h in hz]
        out.append(np.stack([69 + 12 * np.log2(hz / 440), 10 ** (b / 40)], 1)[~np.array(odd, bool)])
    return out


def cents(x: np.ndarray) -> tuple[float, float] | None:
    """Above the nearest semitone, and how sure; nothing if there are hardly any tones."""
    rows = peaks(x)
    one = max(1, round(PART * SR / HOP))
    parts = [np.concatenate(rows[k:k + one]) for k in range(0, len(rows), one)]
    z = np.array([(p[:, 1] * np.exp(2j * np.pi * p[:, 0])).sum() for p in parts if len(p) > 3])
    if len(z) < 3:
        return None
    much = 100 / (2 * np.pi) * np.angle(z.sum())
    without = np.angle((z.sum() - z) / z.sum()) * 100 / (2 * np.pi)  # what every part changes in it
    return float(much), float(np.hypot(LEAST, np.sqrt((len(z) - 1) / len(z) * (without ** 2).sum())))


def semitones(x: np.ndarray, notes: list[tuple[float, float, int]], above: float, far: int = 5) -> int | None:
    """notes: second, second, written pitch. above: the cents found before. Nothing if two answers do as well."""
    f, db = _pictures(x)
    loud, by = 10 ** (db / 40), range(-far, far + 1)
    got = []
    for a, b, m in notes:
        i, j = round(a * SR / HOP), round(b * SR / HOP)
        if j <= i or j > len(loud):
            continue
        y = loud[i:j].mean(0)
        hz = 440 * 2 ** ((m - 69 + np.array(by) + above / 100) / 12)
        row = sum(np.interp(k * hz, f, y) for k in (1, 2, 3))
        got.append(row / row.mean())
    if len(got) < 8:
        return None
    mean = np.mean(got, 0)
    best = int(mean.argmax())
    gap = np.delete(np.array(got)[:, [best]] - np.array(got), best, 1)
    sure = (gap.mean(0) / (gap.std(0) / np.sqrt(len(got)) + 1e-9)).min()
    return by[best] if sure > 2 else None


def read(case: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    x = case.sound(a, b, "rest")  # players do not slide
    x = case.sound(a, b) if x is None else x
    if x is None or (c := cents(x)) is None:
        return {}
    out = {"cents": c}
    whole = case.sound(a, b)
    if whole is not None and len(case.sung) + len(case.data.get("played", [])):
        notes = [(r["on"] - a, r["off"] - a, r["midi"][0]) for r in case.sung if len(r["midi"]) == 1]
        notes += [(*(case.second([q, q + d]) - a), m) for q, d, m, *_ in case.data.get("played", [])]
        n = semitones(whole, [x for x in notes if x[0] >= 0 and x[1] <= b - a], c[0])
        if n is not None:
            out["semitones"] = (n, 0.0)
    return out


def says(x: dict[str, float], file: str = "") -> dict:
    return {k: v for k, v in dict(cents=round(x["cents"], 1) if "cents" in x else 0,
                                  pitch=round(x.get("semitones", 0))).items() if v}

"""The section "breath" of like.json: how long somebody goes on without a breath. See like.py.

It needs the words and their times, so a clock. Where the voice stops between two words although no rest is written, and
for longer than their consonants take, somebody has breathed. Then score.breathe, which chooses the breaths when a piece
is sung, is asked with which `ease` it would have chosen the same places. Breaths in written rests say nothing, and
quick ones of less than 0.3 s are not found.
"""

from __future__ import annotations

import numpy as np

from . import phones, score
from .like import Case

NUMBERS = {"ease": ("seconds from breath to breath, as score.breathe takes it", "ratio")}
USUAL = {"ease": 14.0}  # 255 recordings of three kinds; half of them between 12 and 17
DIFFER = {"ease": 0.3}
STOP, EACH = 0.3, 0.1  # seconds without a vowel that are a breath, beside those that every consonant takes
LEAST = 8  # places between two words that tell something
GRID = np.geomspace(2.5, 25, 47)
WORSE = 1.0  # how much less likely one more wrong place makes an `ease`, as a logarithm


def lines(case: Case, a: float, b: float) -> list[list[dict]]:
    """The syllables of every singer between two seconds."""
    rows: dict[str, list[dict]] = {}
    for r in case.sung:
        if a <= r["on"] and r["off"] <= b and not r.get("many"):
            rows.setdefault(r["part"], []).append(r)
    return [x for x in rows.values() if len(x) > 8]


def stops(rows: list[dict]) -> np.ndarray:
    """After which syllable the voice stops where no rest is written: 1 yes, 0 no, nan where that cannot be known."""
    out = np.full(len(rows), np.nan)
    for i, (x, y) in enumerate(zip(rows, rows[1:])):
        if x["w"] != y["w"] and y["q"] - x["to"] < 0.05 and min(x["sure"], y["sure"]) >= 0.7:
            many = sum(p not in phones.SYLLABIC for p in between(x["ph"], y["ph"])) if "ph" in x and "ph" in y else 2
            out[i] = y["on"] - x["off"] > STOP + EACH * many
    return out


def between(x: list[str], y: list[str]) -> list[str]:
    """The sounds from the vowel of one syllable to that of the next."""
    v = [i for i, p in enumerate(x) if p in phones.SYLLABIC]
    w = [i for i, p in enumerate(y) if p in phones.SYLLABIC]
    return x[v[-1] + 1 if v else 0:] + y[:w[0] if w else 0]


def chosen(case: Case, rows: list[dict], ease: float) -> np.ndarray:
    """After which syllable score.breathe breathes, asked for so much ease."""
    notes = []
    for x, y in zip(rows, [*rows[1:], None]):
        more = y is not None and y["w"] == x["w"]
        stop = not more and x["word"].rstrip("\"'”’)")[-1:] in tuple(",.;:!?…")
        notes.append(dict(q=x["q"], dur=x["to"] - x["q"], midi=x["midi"][0], lyric="x" if more else x["word"],
                          join=more, stop=stop))
    score.breathe(notes, lambda q: float(case.second(q)), ease)
    return np.array([bool(n.get("breath")) for n in notes])


def wrong(case: Case, rows: list[dict], heard: np.ndarray, ease: float) -> int:
    ok = np.isfinite(heard)
    return int((chosen(case, rows, ease)[ok] != heard[ok]).sum())


def read(case: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    parts = [(x, stops(x)) for x in lines(case, a, b)]
    if sum(np.isfinite(h).sum() for _, h in parts) < LEAST:
        return {}
    miss = np.array([sum(wrong(case, x, h, e) for x, h in parts) for e in GRID], float)
    w = np.exp(-WORSE * (miss - miss.min()))
    w, x = w / w.sum(), np.log(GRID)
    m = float((w * x).sum())
    one = float(np.exp(m))
    return {"ease": (one, one * (float(np.sqrt((w * (x - m) ** 2).sum())) + 0.1))}


def says(x: dict[str, float], file: str = "") -> dict:
    return {"ease": round(x["ease"], 1)}

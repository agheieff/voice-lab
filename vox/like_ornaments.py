"""The section "ornaments" of like.json: how somebody trills. See like.py and ORNAMENTS.md.

It needs the score and its clock: without the written note a held upper note is a note of its own, and with it the
trill is gone. Only what begins with that held note counts, for a wide vibrato does not. So a trill from the main note
is not read.
"""

from __future__ import annotations

import numpy as np
import soxr

from . import ornament_read
from .audio import FPS, HOP, SR
from .like import Case

NUMBERS = {"trill held": ("of the note, on the upper one before it shakes", "plain"),
           "trill rate": ("turns a second", "ratio")}
USUAL = {"trill held": 0.4, "trill rate": 6.6}
DIFFER = {"trill held": 0.12, "trill rate": 0.12}
LEAST = 3  # trills
LONG = 0.4  # seconds of the shortest note that is looked at
SURE = 0.7
MOST = 900  # ms: no upper note is held longer, as in ornament.STYLES["french"]


def _pitch(case: Case, a: float, b: float) -> np.ndarray | None:
    """MIDI pitch, a frame each, nan where nobody sings: of the voice alone if it is here."""
    from .rmvpe import RATE, Tracker
    x = case.sound(a, b, "voice")
    x = case.sound(a, b) if x is None else x
    if x is None:
        return None
    n = x.shape[1] // HOP
    f0 = Tracker("cpu").many([soxr.resample(x.mean(0)[:n * HOP], SR, RATE, quality="HQ")], [n])[0]
    return np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)


def _steps(m: int, others: list[int]) -> tuple[int, int]:
    """Cents to the next notes of the key: of a semitone and a tone what the notes round about have more of."""
    many = np.bincount(np.array(others) % 12, minlength=12)
    up, down = (1 if many[(m + s) % 12] > many[(m + 2 * s) % 12] else 2 for s in (1, -1))
    return 100 * up, -100 * down


def trills(y: np.ndarray, rows: list[dict], others: list[int]) -> list[dict]:
    """y: the pitch; rows: syllables of one note, `on` and `off` in its seconds, `midi`; others: the pitches of all
    notes there."""
    t = (np.arange(len(y)) + 0.5) / FPS
    inside = [(t > r["on"]) & (t < r["off"]) for r in rows]
    off = [np.nanmedian(y[q]) - r["midi"][0] for r, q in zip(rows, inside) if np.isfinite(y[q]).sum() > 8]
    if not off:
        return []
    above, out = float(np.median(off)), []  # an old pitch, or a singer who sings low
    for r in rows:
        long, q = r["off"] - r["on"], (t > r["on"] - 0.03) & (t < r["off"] + 0.03)
        if long < LONG:
            continue
        up, down = _steps(r["midi"][0], others)
        got, facts = ornament_read.note(100 * (y[q] - r["midi"][0] - above), long, up, down, t=t[q] - r["on"])
        if "trill" in got and facts["above"] and facts["sure"] >= SURE and facts["turns"] >= 2:
            out.append(got["trill"] | dict(on=r["on"], up=up))
    return out


def numbers(rows: list[dict]) -> dict[str, tuple[float, float]]:
    if len(rows) < LEAST:
        return {}
    out = {}
    for name, key, least in (("trill held", "hold", 0.02), ("trill rate", "rate", 0.1)):
        v = np.array([r[key] for r in rows])
        out[name] = float(np.median(v)), float(np.hypot(least, 1.25 * v.std(ddof=1) / np.sqrt(len(v))))
    return out


def read(case: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    there = [r for r in case.sung if a <= r["on"] and r["off"] <= b and r["midi"] and r["sure"] >= 0.7]
    one = [r | dict(on=r["on"] - a, off=r["off"] - a) for r in there if len(r["midi"]) == 1 and not r.get("many")]
    if len(one) < LEAST or (y := _pitch(case, a, b)) is None:
        return {}
    return numbers(trills(y, one, [m for r in there for m in r["midi"]]))


def says(x: dict[str, float], file: str = "") -> dict:
    """All else is as the language has it, also where a trill stands: that is said by the score."""
    d = {"rate": round(x["trill rate"], 1)} if "trill rate" in x else {}
    if "trill held" in x:
        d |= {"begin": "above", "hold": round(x["trill held"], 2), "most": MOST}
    return {"style": {"ornaments": {"trill": d}}} if d else {}

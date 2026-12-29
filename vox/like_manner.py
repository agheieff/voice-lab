"""The section "manner" of like.json: somebody's habits, as a file beside it, and out of them the one number that is
worth having by itself: how much louder the voice gets with height. See like.py and manner.py."""

from __future__ import annotations

from . import manner, take
from .like import Case

HEIGHT = "level by height"
NUMBERS = {HEIGHT: ("dB a semitone", "plain")}
USUAL = {HEIGHT: 0.5}
DIFFER: dict[str, float] = {}  # what is read holds already what is usual, see manner.APART


def _rows(case: Case, a: float, b: float) -> list:
    if "_rows" not in case.data or case.data["_rows"][0] != (a, b):
        e = case.listen(a, b)
        row, said = take.heard(e)[:2] if e else ([], [])
        case.data["_rows"] = (a, b), [(row, said)] if row else []
    return case.data["_rows"][1]


def read(case: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    x = manner.climb(rows) if (rows := _rows(case, a, b)) else None
    return {HEIGHT: x} if x else {}


def card(case: Case, a: float, b: float) -> manner.Habit | None:
    rows = _rows(case, a, b)
    return manner.read(rows, case.who, manner.Prior.load()) if rows else None


def says(x: dict[str, float], file: str = "") -> dict:
    if file:
        return {"habits": {"like": file} | ({"climb": round(x[HEIGHT], 2)} if HEIGHT in x else {})}
    return {"style": {"climb": round(x[HEIGHT] - USUAL[HEIGHT], 2)}} if HEIGHT in x else {}

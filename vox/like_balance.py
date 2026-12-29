"""The section "balance" of like.json: how far the voice stands above the players. It needs both apart, from a program
that separates them. See like.py."""

from __future__ import annotations

import numpy as np

from . import room
from .like import Case

NUMBERS = {"voice over players": ("dB, where both sound", "plain")}
# What stage.py does unasked: the middle of four baroque recordings, which have 5 to 12 dB. The program that
# takes voice and players apart was right to within 0.2 dB with mixes whose parts were known.
USUAL = {"voice over players": 6.5}
DIFFER = {"voice over players": 6.0}
LONG = 3.0  # seconds of which one level is taken, as in room.course


def numbers(voice: np.ndarray, rest: np.ndarray) -> dict[str, tuple[float, float]]:
    """Both as (2, n). Moments half a second apart tell nearly the same; only as many count as there are of 3 s."""
    a, b = room.course(voice, LONG), room.course(rest, LONG)
    n = min(len(a), len(b))
    d = (a[:n] - b[:n])[(a[:n] > a.max() - 14) & (b[:n] > b.max() - 40)]
    if len(d) < 8:  # two seconds
        return {}
    spread = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    return {"voice over players": (float(np.median(d)), 0.5 + 1.25 * spread / np.sqrt(max(1.0, len(d) * 0.25 / LONG)))}


def read(case: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    voice, rest = (case.sound(a, b, k) for k in ("voice", "rest"))
    return {} if voice is None or rest is None else numbers(voice, rest)


def where(case: Case, a: float, b: float) -> list[float]:
    """The quarters it was read from: a voice stands higher above the players in a loud passage."""
    return [round(float(case.quarter(np.clip(t, *case.clock[[0, -1], 1]))), 2) for t in (a, b)]


def says(x: dict, file: str = "") -> dict:
    return {"band_gain": {"is": round(x["voice over players"], 1),
                          **({"quarters": x["quarters"]} if "quarters" in x else {})}}

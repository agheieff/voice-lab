"""The section "colour" of like.json: the colour of the voice, as a card beside it. See like.py and COLOUR.md."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import stft

from . import colour, like_room
from .audio import SR
from .like import Case, fill
from .timbre import POINTS

NUMBERS: dict[str, tuple[str, str]] = {}  # they are in the card
USUAL: dict[str, float] = {}
DIFFER: dict[str, float] = {}


def read(case: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    return {}


def card(case: Case, a: float, b: float) -> colour.Colour | None:
    """The voice as it is without its hall, for it is put into one again, and without what the separation did to it."""
    if (e := case.listen(a, b)) is None:
        return None
    whole, voice, rest = (case.sound(a, b, k) for k in ("audio", "voice", "rest"))
    seen = colour.of_example(e.quiet())
    if whole is not None:
        heard = like_room.numbers(whole)
        room = fill(like_room.USUAL, heard, like_room.DIFFER, like_room.NUMBERS) if heard else {}
        seen = replace(seen, d=seen.d - (like_room.tone(like_room.says(room)["hall"]) if room else 0)
                       + (0 if rest is None else taken(whole, voice, rest)))
    try:
        return colour.believed(colour.read(seen, case.who, f"{case.name}, seconds {a:g} to {b:g}"))
    except ValueError as why:
        return print(f"no colour: {why}")


def taken(whole: np.ndarray, voice: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """dB at timbre.POINTS that the separation took from the voice: where the voice is all there is, the voice alone
    should be what the whole is, but for one gain. That is what they differ by from 300 to 1000 Hz."""
    x = [np.abs(stft(y.mean(0), SR, nperseg=4096)[2]) ** 2 for y in (whole, voice, rest)]
    f, n = np.fft.rfftfreq(4096, 1 / SR), min(y.shape[1] for y in x)
    x = [y[:, :n] for y in x]
    _, v, r = (y[(f > 300) & (f < 4000)].sum(0) for y in x)
    alone = (v > 10 * r) & (v > np.percentile(v, 70))
    if alone.sum() < 2 * SR / 2048:  # two seconds
        return np.zeros(len(POINTS))

    def more(lo: float, hi: float) -> float:
        q = (f > lo) & (f < hi)
        return float(10 * np.log10(x[0][q][:, alone].mean() / x[1][q][:, alone].mean()))

    out = np.array([more(p / 1.122, p * 1.122) - more(300, 1000) if p > 1000 else 0.0 for p in POINTS])
    return np.where((out >= 0.5) & (out < 15), out, 0.0)


def says(x: dict[str, float], file: str = "") -> dict:
    return {"colour": file} if file else {}

"""The plan of a piece: what is known or wanted of single beats, laid over the habits (vox/tempo.py).

A place is a bar, or bar and beat with a colon between them: 12, "12", "12:3", "12:2.5", or "end". Beats are counted
as the time signature says, so 6/8 has six. A plan may hold:

    "phrases":  [[1, 5], ["5", "8:3"], [9, 13, 0.5]]     where they begin and end, and how much each takes part
    "sections", "halves"                                 the same for the longer and the shorter arch
    "clock":    [["1:1", 0.0], ["2:1", 2.31]]            seconds from a recording: from the first to the last of them
                                                         nothing else decides, but how what lies between is divided
    "by hand":  [{"at": "12:3", "times": 1.4},           this beat is held 1.4 times as long
                 {"from": 20, "to": 24, "tempo": 0.8},   from bar 20 to the end of bar 24: 0.8 of the tempo
                 {"from": 1, "to": 8, "bpm": 66},        quarters a minute, instead of the score's; habits stay
                 {"from": 30, "to": "end", "down to": 0.6, "shape": 3},   a ritard; above 1 it moves on
                 {"before": 9, "breath": 0.3},           seconds of silence before bar 9, or "after" a place
                 {"at": 16, "seconds": 41.5},            this place comes at this second, all before it stretched evenly
                 {"note": "15:2", "early": 60}]          the soloist's note there, in ms ("late" is the opposite); in
                                                         vox.stage of every singer who has one there

One line after the other is carried out, so a later one wins. `late` hands the last kind to vox/rubato.py.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from . import phrases

if TYPE_CHECKING:
    from .tempo_score import Piece

KINDS = ({"at", "times"}, {"from", "to", "tempo"}, {"from", "to", "bpm"}, {"from", "to", "down to", "shape"},
         {"before", "breath"}, {"after", "breath"}, {"at", "seconds"}, {"note", "early"}, {"note", "late"})


def place(p: Piece, at: str | float, end: bool = False) -> float:
    """The quarter of a place; with end=True that of its end: a bar's, if only a bar is named, else a beat's."""
    if at == "end":
        return p.end
    bar, _, beat = str(at).partition(":")
    names = p.names or [str(i + 1) for i in range(len(p.bars))]
    if bar not in names:
        raise ValueError(f"no bar {bar!r}; there are {names[0]} to {names[-1]}")
    q, length, sign = p.bars[names.index(bar)]
    unit = 4 / int(sign.split("/")[1])
    if not beat:
        return q + length if end else q
    out = q + (float(beat) - 1) * unit
    if not q - 1e-6 <= out < q + length - 1e-6:
        raise ValueError(f"bar {bar} has no beat {beat}")
    return min(out + unit, q + length) if end else out


def grouped(p: Piece, plan: dict) -> Piece:
    """The piece with the phrases of the plan."""
    if strange := set(plan) - {"phrases", "sections", "halves", "clock", "by hand"}:
        raise ValueError(f"a plan has phrases, sections, halves, clock and by hand, not {sorted(strange)[0]!r}")
    own = {}
    for name, level in (("sections", "section"), ("phrases", "phrase"), ("halves", "half")):
        if name in plan:
            own[level] = [(place(p, a), place(p, b), float(w[0]) if w else 1.0) for a, b, *w in plan[name]]
    if "phrases" in plan:  # what was guessed of the rest belongs to other phrases
        quarter = 60 / float(np.median(p.bpm(np.array([b[0] for b in p.bars]))))
        own = phrases.guess(p.notes, p.bars, quarter, own["phrase"]) | own
    return replace(p, groups=p.groups | own) if own else p


def _fine(q: float) -> int:
    from .tempo import FINE

    return int(round(q * FINE))


def _when(each: np.ndarray, pause: np.ndarray) -> np.ndarray:
    """The second at which every step begins, after the pause before it, and the end."""
    return np.append(0, np.cumsum(each)) + np.cumsum(pause)


def _stretch(each: np.ndarray, pause: np.ndarray, i: int, j: int, wanted: float) -> None:
    """Steps i to j, with the pauses between them and before j, last so many seconds; in place."""
    k = wanted / max(each[i:j].sum() + pause[i + 1:j + 1].sum(), 1e-9)
    each[i:j] *= k
    pause[i + 1:j + 1] *= k


def _follow(p: Piece, points: list, each: np.ndarray, pause: np.ndarray) -> None:
    rows = sorted((_fine(place(p, a)), float(t)) for a, t in points)
    for (i, s), (j, t) in zip(rows, rows[1:]):
        if j <= i or t <= s:
            raise ValueError(f"the clock of the plan does not go forward after {s} s")
        _stretch(each, pause, i, j, t - s)
    if rows:  # and the first of them is where the recording has it, if there is music before it
        i, s = rows[0]
        before = _when(each, pause)[i]
        if 0 < i and before > 0 and s > 0:
            _stretch(each, pause, 0, i, s)
        else:
            pause[0] += s - before


def over(p: Piece, plan: dict, each: np.ndarray, pause: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """each: seconds of every step of a quarter's 48th part; pause: seconds before it. Both as the plan wants them."""
    from .tempo import slowing

    each, pause = each.copy(), pause.copy()
    if plan.get("clock"):
        _follow(p, plan["clock"], each, pause)
    for line in plan.get("by hand", []):
        keys = set(line)
        if not any(keys == k or keys | {"shape"} == k for k in KINDS):
            raise ValueError(f"do not understand {line}; see vox/tempo_hand.py")
        if "times" in keys:
            i, j = _fine(place(p, line["at"])), _fine(place(p, line["at"], True))
            each[i:j] *= line["times"]
        elif "breath" in keys:
            i = _fine(place(p, line["before"]) if "before" in keys else place(p, line["after"], True))
            pause[i] += line["breath"]
        elif "seconds" in keys:
            i, t = _fine(place(p, line["at"])), _when(each, pause)
            before = max((_fine(place(p, x["at"])) for x in plan["by hand"][:plan["by hand"].index(line)]
                          if "seconds" in x and _fine(place(p, x["at"])) < i), default=0)
            if line["seconds"] <= t[before]:
                raise ValueError(f"{line} lies before what comes earlier in the piece")
            if i > before:
                _stretch(each, pause, before, i, line["seconds"] - t[before])
            else:
                pause[0] += line["seconds"]
        elif "from" in keys:
            i, j = _fine(place(p, line["from"])), _fine(place(p, line["to"], True))
            if "bpm" in keys:
                each[i:j] *= p.bpm((np.arange(i, j) + 0.5) / (len(each) / p.end)) / line["bpm"]
            elif "tempo" in keys:
                each[i:j] /= line["tempo"]
            else:
                each[i:j] /= slowing((np.arange(j - i) + 0.5) / max(j - i, 1), line["down to"], line.get("shape", 3.0))
    return each, pause


def late(p: Piece, plan: dict) -> dict[float, float]:
    """Seconds by which single notes of the soloist are late, by the quarter at which they are written."""
    out = {}
    for line in plan.get("by hand", []):
        if "note" in line:
            out[place(p, line["note"])] = (line["late"] if "late" in line else -line["early"]) / 1000
    return out

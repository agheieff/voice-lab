"""What of a score matters to the tempo: bars, melody, phrases, fermatas, ritards. See vox/tempo.py."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import phrases
from .phrases import Bar, Group

SLOWER = re.compile(r"\b(rit|rall|allarg|slentando|smorz|calando|morendo|colla voce|c[eé]dez|retenu|zur[uü]ckh|"
                    r"langsamer w)", re.I)
AGAIN = re.compile(r"\b(a tempo|tempo (primo|i\b|1)|im tempo|au mouv)", re.I)


@dataclass
class Piece:
    """What of a score matters to the tempo. All places in quarters from the beginning."""
    bars: list[Bar]  # first quarter, length, time signature
    tempi: list[tuple[float, float]]  # quarter, quarters a minute, until the next one
    notes: list[dict] = field(default_factory=list)  # the melody: q, dur, midi
    groups: dict[str, list[Group]] = field(default_factory=dict)  # section, phrase, half
    holds: list[tuple[float, float]] = field(default_factory=list)  # fermatas: quarter, written length
    slower: list[tuple[float, float]] = field(default_factory=list)  # ritards of the score, from to
    ends: list[float] = field(default_factory=list)  # where a last ritard ends: the end of the piece, of its parts
    names: list[str] = field(default_factory=list)  # the numbers of the bars, if they do not simply count from 1
    glides: list[float] = field(default_factory=list)  # the quarters of those tempi to which the one before runs evenly

    @property
    def end(self) -> float:
        return self.bars[-1][0] + self.bars[-1][1]

    def beats(self) -> np.ndarray:
        """Rows of quarter, length, which beat of the bar (0 first) and how many there are."""
        rows = []
        for q, length, sign in self.bars:
            b = phrases.beat(sign)
            n = max(1, round(length / b))
            whole = max(n, round(phrases.full(sign) / b))
            # the beats of an upbeat are the last ones of a bar
            rows += [(q + k * b, min(b, length - k * b), k + whole - n, whole) for k in range(n)]
        return np.array(rows)

    def bpm(self, q: np.ndarray) -> np.ndarray:
        at, v = np.array(self.tempi, float).T
        i = np.clip(np.searchsorted(at, np.asarray(q) + 1e-9, "right") - 1, 0, None)
        j = np.minimum(i + 1, len(at) - 1)
        share = np.where(np.isin(at[j], self.glides), (q - at[i]) / np.maximum(at[j] - at[i], 1e-9), 0)
        return v[i] + (v[j] - v[i]) * np.clip(share, 0, 1)

    def held(self) -> list[tuple[float, float]]:
        """The fermatas from first to last quarter; those of several voices, or on notes in a row, are one."""
        out: list[tuple[float, float]] = []
        for a, d in sorted(self.holds):
            if out and a < out[-1][1] + 1e-3:
                out[-1] = (out[-1][0], max(out[-1][1], a + d))
            else:
                out.append((a, a + d))
        return out

    def ritards(self) -> list[tuple[float, float, float]]:
        """The ritards of the score: where each begins, where it is at its slowest, and where that beat is over: the
        note a ritard arrives on belongs to it, even if "a tempo" stands above it, unless a new tempo begins there."""
        rows, new, out = self.beats(), {t[0] for t in self.tempi}, []
        for a, b in self.slower:
            i = int(np.abs(rows[:, 0] - b).argmin())
            goes_on = abs(rows[i, 0] - b) > 1e-3 or b in new or any(q < b + rows[i, 1] - 1e-6 and e > b + 1e-6
                                                                    for q, e in self.held())
            out.append((a, b, b if goes_on else b + rows[i, 1]))
        return out


def piece(notes: list[dict], bars: list[Bar], tempi: list[tuple[float, float]], **more) -> Piece:
    """A piece whose phrases are guessed from its melody; more: holds, slower, ends, or groups of one's own."""
    whole: list[dict] = []
    for n in notes:
        if whole and n.get("tie"):  # to the one before
            whole[-1] = whole[-1] | dict(dur=n["q"] + n["dur"] - whole[-1]["q"], breath=n.get("breath"))
        elif not n.get("rest"):
            whole.append(n)
    p = Piece(bars, tempi, whole, **more)
    quarter = 60 / float(np.median(p.bpm(np.array([b[0] for b in bars]))))
    p.groups = phrases.guess(p.notes, bars, quarter, p.groups.get("phrase")) | p.groups
    p.ends = p.ends or [p.end]
    return p


def melody(lines: list[list[dict]], bars: list[Bar]) -> list[dict]:
    """What a listener follows: in every bar the first of the lines that has notes there."""
    out = []
    for q, length, _ in bars:
        for line in lines:
            if here := [n for n in line if q - 1e-6 <= n["q"] < q + length - 1e-6 and not n.get("rest")]:
                out += here
                break
    return out


def scored(notes: list[dict], info: dict, tempi: list[tuple[float, float]] | None = None, **more) -> Piece:
    """The same from what score.musicxml returns, with its fermatas and the ritards it asks for in words."""
    marks, slower = info["marks"], []
    changes = {q for q, _ in tempi or info["tempi"]}
    length = float(np.median([b[1] for b in info["measures"]]))
    for q, text in marks:
        if SLOWER.search(text):
            stop = [x for x, t in marks if x > q and AGAIN.search(t)] + [x for x in changes if x > q]
            line = [b[0] for b in info["measures"] if b[0] >= q + 1.5 * length] + [info["end"]]
            slower.append((q, min([*stop, line[0]])))
    return piece(notes, info["measures"], tempi or info["tempi"], holds=info["holds"], slower=slower,
                 names=info["numbers"], **more)


def figures(p: Piece, rows: np.ndarray) -> dict[str, list[tuple[float, float, float]]]:
    """Beats that hold just two notes: quarter where they begin, where the second one does, where the beat ends."""
    out: dict[str, list[tuple[float, float, float]]] = dict(dotted=[], pairs=[], triple=[])
    at = np.array(sorted({round(n["q"], 4) for n in p.notes}))
    for q, d, *_ in rows:
        inner = at[(at > q + 1e-3) & (at < q + d - 1e-3)]
        if len(inner) == 1 and len(at) and np.abs(at - q).min() < 1e-3:
            where = (inner[0] - q) / d
            for name, x in (("dotted", 0.75), ("pairs", 0.5), ("triple", 2 / 3)):
                if abs(where - x) < 0.01:
                    out[name].append((q, float(inner[0]), q + d))
    return out

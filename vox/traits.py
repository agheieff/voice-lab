"""A singer and a manner in fourteen numbers, as the performer is told them.

They are read off every recorded clip, the first ones in the units of the habits of manner.py: how wide and fast the
vibrato is, how late it begins, how long a slide takes, how notes swell, how much breath is in the voice; then how true
the singing is, see WISH; and how loud it is and which notes the singer has. While it learns, the performer is told some
of them and has to do without the others, and mostly without the singer's name. So it learns what they mean, and what
they do to each note of a line is left to it. A name is then no more than a set of numbers that somebody has saved.

    python -m vox.traits RECORDING [LANGUAGE]    those of somebody who sings alone, as --manner takes them
    python -m vox.traits NAME [SINGER ...]       those a performer of data/models has learnt, to begin with

A performer trained with vox.perform is told them. perf2, the one to download, is older and knows its singers by name.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import phones, shape
from .audio import FPS
from .pack import label_frames
from .paths import given

if TYPE_CHECKING:
    from .data import Timeline
    from .example import Example
    from .manner import Habit

# name: the habit in manner.HABITS and which of its numbers, or, for what is none, what is added to it before its
# logarithm is taken, "+" if none is; then its middle and its spread among the recorded clips, or those of the logarithm
TRAITS: dict[str, tuple[str, int | float | str, float, float]] = {
    "vibrato width": ("vibrato width", 0, 3.0, 0.7),  # cents either side
    "vibrato rate": ("vibrato rate", 0, 1.64, 0.13),  # turns a second
    "vibrato from": ("vibrato from", 0, -1.9, 0.6),  # seconds after a note begins
    "slide length": ("slide length", 0, 4.77, 0.35),  # ms
    "growing": ("swell", 0, -2.5, 3.2),  # dB, the end of a held note above its beginning
    "swell": ("swell", 1, 2.2, 2.0),  # dB, its middle above both ends
    "air": ("air", 1, -26.4, 3.8),  # dB of the breath against the voice
    "beside": ("", 3.0, 3.26, 0.29),  # cents between vowels and their notes
    "drift": ("", 3.0, 2.7, 0.4),  # cents by which a held note moves, its vibrato aside
    "even": ("", "+", 0.6, 0.23),  # how alike one turn of the vibrato is to the next; 1: the same
    "arrive": ("", 30.0, 4.35, 0.55),  # ms from the middle of a step until the voice stays on the new note
    "level": ("", "+", -21.0, 3.5),  # dB
    "lowest": ("", "+", 51.0, 6.0),  # notes of the singer; one in a hundred is lower, and one higher
    "highest": ("", "+", 70.0, 6.0),
}
KEY = [(k in ("lowest", "highest")) / v[3] for k, v in TRAITS.items()]  # what a semitone higher makes of them
# of a single note: how much louder its vowel is at the end than at the beginning, and in the middle than at the ends,
# in dB; how long the way to it from the note before takes, in ms; after a rest, how far beside its later pitch it
# begins, in cents. Middle and spread; of the slide the logarithm's
EACH = dict(growing=(-0.9, 4.7), swell=(2.8, 3.2), slide=(4.75, 0.55), scoop=(-25.0, 95.0))
# what is told of these for a voice that is to sing the notes: as in the truest of 10 or 15 clips
WISH = dict(beside=-1.5, drift=-1.2, even=1.2, arrive=-1.2)
VOWEL = np.array([k if p in phones.SYLLABIC else 0 for k, p in enumerate(phones.SYMBOLS)])  # which one it is
# frames of the shortest vowel on one note that is asked whether it is in tune, for its level, and for its vibrato
SHORT, LONG, HELD = 8, 17, 52
FAINT = 15  # cents either side; in a vibrato narrower than that nobody sees how fast it is and when it begins


@lru_cache(None)
def _movements(n: int) -> np.ndarray:
    """Reads the level of a note of n frames as manner._parts does: the mean, how much the end is above the beginning
    and the middle above the ends, two smaller movements, attack and release."""
    from .manner import EDGES, FIVE, MOVES
    t, long = (np.arange(n) + 0.5) / FPS, n / FPS
    b = np.column_stack([np.ones(n), shape.spread(np.array(FIVE), t / long) @ MOVES,
                         1 - shape.ease(t / (EDGES["attack"] / 1000)),
                         shape.ease((t - long) / (EDGES["release"] / 1000) + 1)])
    return np.linalg.solve(b.T @ b + np.diag(n * np.array([0, *[0.001] * 4, 0.008, 0.008])), b.T)


def _blur(x: np.ndarray, n: int) -> np.ndarray:
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(x, n // 2, mode="edge"), k / k.sum(), "valid")


def vibrato(x: np.ndarray) -> tuple[float, float, float]:
    """Of a held note in cents: how wide it swings either side, turns a second, and after how many seconds it does."""
    n = len(x)
    t, w = np.linspace(-1, 1, n - 12), np.hanning(n - 12)
    line = np.abs(np.fft.rfft((x[8:-4] - np.polyval(np.polyfit(t, x[8:-4], 3), t)) * w, 1024)) * 2 / w.sum()
    lo, hi = round(3.5 * 1024 / FPS), round(8.5 * 1024 / FPS)
    k = lo + int(line[lo:hi].argmax())
    turn = np.exp(-2j * np.pi * k / 1024 * np.arange(n)) * (x - _blur(x, 19))
    size = np.hypot(_blur(turn.real, 17), _blur(turn.imag, 17))
    there = np.flatnonzero(size > 0.5 * np.percentile(size[n // 3:], 70))
    return float(line[k]), k * FPS / 1024, float(there[0] / FPS) if len(there) else 0.0


def alike(x: np.ndarray, rate: float) -> float:
    """How alike one turn of a vibrato is to the next, 1: the same."""
    y, t = x[8:-4], np.arange(len(x) - 12)
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    k = round(FPS / rate)
    return max(0.0, *(float(np.corrcoef(y[:-i], y[i:])[0, 1]) for i in range(k - 2, k + 3)))


def arrival(semis: np.ndarray, begin: int) -> float:
    """After how many ms the voice stays where it stands later, from the middle of the step that leads there. semis: the
    note before, and from frame begin on the note."""
    n = len(semis) - begin
    slow, there = _blur(semis, 17), float(np.median(semis[begin + int(0.45 * n):-4]))
    before = float(np.median(semis[begin // 3:begin - 3]))
    past = np.flatnonzero((semis[3:] - (there + before) / 2) * np.sign(there - before) > 0)
    if not len(past):
        return np.nan
    far = np.abs(slow - there)[3 + past[0]:-4]
    away = np.flatnonzero(far > max(0.35, 1.2 * float(far[-(n // 2):].max())))
    return 1000 * float(away[-1] + 1 if len(away) else 0) / FPS


def of_curves(semis: np.ndarray, loud: np.ndarray, noise: np.ndarray, note: np.ndarray, new: np.ndarray,
              vowel: np.ndarray, sure: np.ndarray, each: np.ndarray | None = None) -> np.ndarray:
    """The numbers of TRAITS for one performance, nan where it has too few notes to tell. Everything is per frame.

    semis: the pitch; new: where a note begins; vowel: which vowel is sung, 0 for none; sure: whether to count it.
    each, (frames, EACH): is filled with what is known of every single note."""
    rows: dict[str, list[float]] = {k: [] for k in TRAITS}
    starts, name = np.unique(np.r_[0, np.flatnonzero(new), len(note)]), list(EACH)

    def mark(at: int, **said: float) -> None:
        if each is not None:
            i = int(np.searchsorted(starts, at, "right"))
            for k, v in said.items():
                each[starts[i - 1]:starts[i], name.index(k)] = v

    cut = np.flatnonzero(np.r_[True, (np.diff(vowel) != 0) | (np.diff(note) != 0) | new[1:], True])
    for a, b in zip(cut, cut[1:]):
        n = b - a
        if n < SHORT or not vowel[a] or not note[a] or not sure[a:b].all():
            continue
        rows["beside"].append(min(100.0, 100 * abs(float(np.median((semis - note)[a + n // 4:b - n // 4])))))
        if n < LONG:
            continue
        rows["air"].append(float(np.median((noise - loud)[a + n // 4:b - n // 4])))
        rows["level"].append(float(np.median(loud[a + n // 4:b - n // 4])))
        _, grow, swell, *_ = _movements(n) @ loud[a:b]
        mark(a, growing=grow, swell=swell)
        if n >= 2 * LONG:
            rows["growing"].append(grow), rows["swell"].append(swell)
        if n >= HELD:
            x = 100 * (semis[a:b] - note[a])
            wide, rate, begin = vibrato(x)
            rows["vibrato width"].append(wide), rows["drift"].append(float(np.std(_blur(x, 33)[8:-4])))
            if wide > FAINT:
                rows["vibrato rate"].append(rate), rows["vibrato from"].append(begin)
                rows["even"].append(alike(x, rate))
    for i in np.flatnonzero(new):
        if note[i] and (not i or not note[i - 1]):  # out of a rest
            t = i + np.flatnonzero((vowel[i:i + 60] > 0) & sure[i:i + 60] & (note[i:i + 60] == note[i]))
            if len(t) > SHORT + 4 and t[-1] - t[0] < len(t) + 4:
                mark(i, scoop=100 * float(semis[t[:4]].mean() - np.median(semis[t[len(t) // 3:]])))
        u = slice(i - 12, i + 13)
        if i < 12 or i + 13 > len(note) or not (note[u] == np.where(np.arange(25) < 12, note[i - 1], note[i])).all():
            continue
        if note[i - 1] and note[i] != note[i - 1] and sure[u].all():
            z = (semis[u] - note[i - 1]) / (note[i] - note[i - 1])
            there = np.flatnonzero(z > 0.85)
            left = np.flatnonzero(z[: there[0]] < 0.15) if len(there) else []
            if len(left):  # a slide that starts and ends softly goes this part of its way in half of its time
                rows["slide length"].append(2000 * float(there[0] - left[-1]) / FPS)
                mark(i, slide=rows["slide length"][-1])
            k = int(np.searchsorted(starts, i))
            a, b = max(int(starts[k - 1]), i - 25), int(starts[k + 1])
            if b - i >= 26 and sure[a:b].all():
                rows["arrive"].append(arrival(semis[a:b], i - a))
    out = {k: np.nanmedian(v) if np.isfinite(v).sum() > 1 else np.nan for k, v in rows.items()}
    return np.array(list((out | dict(beside=np.mean(rows["beside"]) if len(rows["beside"]) > 7 else np.nan)).values()))


def scale(x: np.ndarray) -> np.ndarray:
    """Into the numbers that the network is told: 0 is the middle of the recorded clips, 1 is much, -1 is little."""
    from .manner import HABITS
    out = np.full(x.shape, np.nan)
    for i, (habit, how, middle, spread) in enumerate(TRAITS.values()):
        how, v = HABITS[habit][1] if habit else how, x[..., i]
        y = v if how == "+" else np.log(np.maximum(v + how, 1e-3))
        out[..., i] = np.clip((y - middle) / spread, -3, 3)
    return out


def of_notes(x: np.ndarray) -> np.ndarray:
    """What the network is told of single notes, from numbers in the units of EACH, (frames or notes, EACH)."""
    y = np.stack([np.log(np.maximum(v, 1)) if k == "slide" else v for k, v in zip(EACH, np.moveaxis(x, -1, 0))], -1)
    return np.clip((y - np.array([m for m, _ in EACH.values()])) / np.array([w for _, w in EACH.values()]), -3, 3)


def wished(own: np.ndarray, true: float) -> np.ndarray:
    """What is told of a manner when somebody sings: the notes are to be hit as WISH says, as far as `true` goes, 0 to
    1; and so is the rest of WISH, where it is not known. Only who has a vibrato is told that it is even."""
    out, swings = own.copy(), own[0] > width(2 * FAINT / 100)
    for k, v in WISH.items():
        i = list(TRAITS).index(k)
        if k == "beside" or np.isnan(own[i]) and (k != "even" or swings):
            out[i] = v * true
    return out


def asked(what: str | dict, at: str | Path = ".") -> str | dict:
    """A manner as somebody writes it: a singer's name, or numbers as by_hand knows them, also as text or as FILE.json
    in the folder `at`."""
    if isinstance(what, str) and what.endswith(".json"):
        what = (Path(at) / what).read_text("utf-8")
    what = json.loads(what) if isinstance(what, str) and what.lstrip().startswith("{") else what
    if isinstance(what, dict):
        by_hand({k: v for k, v in what.items() if k != "like"}, {})  # says now what it does not know
    return what


def by_hand(said: dict, saved: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """A manner that somebody wrote down, {"like": SINGER, "vibrato width": 60, "even": 0.9}, any of TRAITS in the units
    that stand there. -> what is saved of that singer, but for how true the singing was, and what is said besides; both
    as the network is told them, nan for nothing."""
    if odd := set(said) - {"like", *TRAITS}:
        raise ValueError(f"a manner has no {', '.join(sorted(odd))}; it has like, {', '.join(TRAITS)}")
    like, own = said.get("like"), np.full(len(TRAITS), np.nan)
    if like and like not in saved:
        raise ValueError(f"nothing is saved of {like!r}; there are {', '.join(saved)}")
    if like:
        own = np.where([k in WISH for k in TRAITS], np.nan, saved[like])
    return own, scale(np.array([float(said.get(k, np.nan)) for k in TRAITS]))


def in_units(x: np.ndarray) -> dict[str, float]:
    """The way back, from the numbers that the network is told to those that somebody would write down."""
    from .manner import HABITS
    out = {}
    for (k, (habit, how, middle, spread)), v in zip(TRAITS.items(), x):
        how, y = HABITS[habit][1] if habit else how, middle + spread * float(v)
        if np.isfinite(y):
            out[k] = float(f"{y if how == '+' else np.exp(y) - how:.3g}")
    return out


def width(semis: float) -> float:
    """What to tell for a vibrato of so many semitones either side."""
    return float(scale(np.r_[100 * semis, np.full(len(TRAITS) - 1, np.nan)])[0])


def table(tl: Timeline) -> np.ndarray:
    """What every clip of a timeline would be told, (clips, traits), nan where it is not known; and into the timeline,
    as "moves", what is known of single notes. After summarise."""
    f, out = tl.f, np.full((len(tl.clips), len(TRAITS)), np.nan)
    f["moves"] = np.full((tl.n, len(EACH)), np.nan, "f2")
    who, on = np.repeat([tl.singers.index(c["singer"]) for c in tl.clips], [c["n"] for c in tl.clips]), f["note"] > 0
    reach = {s: np.percentile(f["note"][on & (who == i)], [1, 99]) if (on & (who == i)).any() else [np.nan] * 2
             for i, s in enumerate(tl.singers)}
    for row, c in zip(out, tl.clips):
        q = slice(c["at"], c["at"] + c["n"])
        note = f["note"][q].astype(int)
        sure = (f["voiced"][q] > 0) & (f["ok"][q] > 0) & (f["n_ok"][q] > 0)
        each = np.full((c["n"], len(EACH)), np.nan)
        row[:] = of_curves(69 + 12 * np.log2(f["f0"][q].astype(float) / 440), f["loud"][q].astype(float),
                           f["noise"][q].astype(float), note, f["n_since"][q] == 0, VOWEL[f["ph"][q]], sure, each)
        row[-2:], f["moves"][q] = reach[c["singer"]], of_notes(each)
    return scale(out)


def of_example(e: Example) -> np.ndarray:
    """The same numbers of a recording that somebody is to sound like."""
    lab = label_frames(e.clip, e.n)
    return scale(of_curves(69 + 12 * np.log2(np.maximum(e.f0, 1) / 440) - e.tuning, e.loud.astype(float),
                           e.noise.astype(float), lab["note"], lab["n_since"] == 0, VOWEL[lab["ph"]],
                           (e.voiced > 0) & (lab["ok"] > 0)))


def of_habit(h: Habit, own: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """The same numbers out of a habit file, for a note of the usual length. usual: those of whoever sings, of which as
    much stays as the dials of the habit leave; own: what is told of all that is no matter of the habit."""
    from .manner import AT, _bend
    way = _bend(h.way[0], True)
    much = np.array([h.dial(habit) if habit else 0.0 for habit, *_ in TRAITS.values()])
    want = scale(np.array([way[AT[habit][i]] if habit else np.nan for habit, i, *_ in TRAITS.values()]))
    usual = np.nan_to_num(usual)
    return np.where(much > 0, np.clip(usual + much * (want - usual), -3, 3), own)


if __name__ == "__main__":
    name, *more = given(__doc__, 1)
    if Path(name).exists():
        from .example import listen
        found = in_units(of_example(listen(Path(name), *more[:1])))
    else:
        from .perform import load
        known = load(name, "cpu")[1].get("traits") or sys.exit(f"{name} knows its singers by name only")
        found = {s: in_units(np.array(known[s])) for s in more or known}
    print(json.dumps(found, ensure_ascii=False, indent=1))

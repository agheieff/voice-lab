"""How a soloist lies against the beat, read from when the notes were sung: vox/rubato.py the other way round.

    voice, told = read([(notes, clock, on)])      # habits as in rubato.VOICE

notes: q, dur, midi, and lyric where a syllable begins, as score.build takes them; clock: a score.Clock (or any function
from quarters to seconds) of the players; on: the second at which every note began to sound: its vowel, not the
consonant before it. Those habits are looked for that would have put the notes where they were, held back towards the
usual ones.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from .rubato import VOICE, free
from .score import Song, Syllable

# how far a habit may lie from the usual one before it is hardly believed
WIDE = dict(behind=60.0, late=80.0, settle=1.0, high=15.0, long=12.0, leap=12.0, ready=12.0, first=12.0, middle=10.0,
            sigh=10.0, short=15.0, last=12.0)
ERROR = 0.05  # seconds by which a note of the reading may be beside the truth, or beside any habit
MOST = 0.5  # seconds: a note further from its beat than that was not read right, and is left out
Sung = tuple[list[dict], Callable[[float], float], np.ndarray]


def plain(notes: list[dict], clock: Callable[[float], float]) -> Song:
    """The notes on the beat, syllables without sounds."""
    out: list[Syllable] = []
    words = any("lyric" in n for n in notes)
    for n, m in zip(notes, [*notes[1:], None]):
        end = clock(n["q"] + n["dur"])
        if out and words and "lyric" not in n:
            out[-1] = replace(out[-1], notes=[*out[-1].notes, (clock(n["q"]), n["midi"])], end=end)
        else:
            out.append(Syllable([], len(out), [(clock(n["q"]), n["midi"])], end))
        out[-1].breath = bool(n.get("breath"))
    return Song(out, "", out[-1].end)


def _starts(s: Song) -> np.ndarray:
    return np.array([t for y in s.syllables for t, _ in y.notes])


def _first(s: Song) -> np.ndarray:
    """Which notes begin a phrase, as rubato.free sees it."""
    y = s.syllables
    out = []
    for i, x in enumerate(y):
        new = i == 0 or y[i - 1].breath or x.notes[0][0] - y[i - 1].end >= 0.09
        out += [new] + [False] * (len(x.notes) - 1)
    return np.array(out)


def told(song: Song, voice: dict) -> np.ndarray:
    """Seconds after the beat that the habits give to every note, without what is left to chance."""
    return _starts(free(song, 1.0, voice=voice | dict(spread=0.0, drift=0.0))) - _starts(song)


def read(sung: list[Sung], usual: dict | None = None) -> tuple[dict, dict]:
    """The habits, and how well they tell what they were read from: the share of the variation, and how many notes."""
    usual = VOICE | (usual or {})
    songs = [plain(notes, clock) for notes, clock, _ in sung]
    off = [np.asarray(on, float) - _starts(s) for s, (_, _, on) in zip(songs, sung)]
    good = np.abs(np.concatenate(off)) < MOST
    names = list(WIDE)
    mid, wide = (np.array([v[k] for k in names]) for v in (usual, WIDE))

    def voice(x: np.ndarray) -> dict:
        h = dict(zip(names, (float(v) for v in mid + x * wide)))
        return usual | h | dict(late=max(0.0, h["late"]), settle=max(0.2, h["settle"]))

    def miss(x: np.ndarray) -> np.ndarray:
        h = voice(x)
        r = np.concatenate([told(s, h) - o for s, o in zip(songs, off)])[good] / ERROR
        return np.append(np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r ** 2) - 1)), x)  # single wild notes count less

    h = voice(least_squares(miss, np.zeros(len(names)), diff_step=0.02, max_nfev=40).x)
    left = [o - told(s, h) for s, o in zip(songs, off)]
    first = [_first(s) for s in songs]
    begin = np.concatenate([v[f] for v, f in zip(left, first)])
    walk = np.concatenate([np.diff(v)[~f[1:]] for v, f in zip(left, first)])
    h["spread"] = 1.48 * float(np.median(np.abs(begin - np.median(begin)))) * 1000
    # half of what differs from note to note is a note beside its place and comes back; half is lasting drift
    h["drift"] = 1.48 * float(np.median(np.abs(walk))) * 1000 / 2
    h = {k: round(v, 2) for k, v in h.items()}
    return h, dict(notes=int(good.sum()), explained=explained(sung, h),
                   apart=round(1000 * float(np.sqrt(np.mean(np.concatenate(off)[good] ** 2)))))


def explained(sung: list[Sung], voice: dict | None) -> float:
    """Share of what lies between voice and beat that the habits tell; None: that the voice is on the beat."""
    songs = [plain(notes, clock) for notes, clock, _ in sung]
    off = np.concatenate([np.asarray(on, float) - _starts(s) for s, (_, _, on) in zip(songs, sung)])
    by = np.concatenate([told(s, voice) for s in songs]) if voice is not None else np.zeros(len(off))
    good = np.abs(off) < MOST
    return round(float(1 - ((off - by)[good] ** 2).sum() / (off[good] ** 2).sum()), 3)

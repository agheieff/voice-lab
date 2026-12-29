"""Several singers on one part: nobody stands exactly on the others.

Without this every singer hits the middle of the note within 1 to 2 cents and begins within 10 ms of the others, as if
one were doubled. In real choirs the singers of a part lie 16 to 30 cents apart, their vibrato included (Cuesta and
others 2018); listeners like no spread best and tolerate about 14 (Ternström 1993). And no two singers begin a syllable
at the same moment. Both are asked for in numbers, `apart` (cents) and `loose` (ms) in Style; vox.stage does it by
itself where a part has more than one voice: 18 cents and 30 ms. Half of the power of a partial then lies within 100
cents and four fifths within 220; in ten passages of a French opera choir 106 and 222, with everybody on the note 72 and
188.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .audio import FPS
from .score import Song

HABIT = 0.5  # share of the spread that is the singer's own: always a little high, or always a little late
FAR = 2.0  # nobody lies farther out than so many times the spread
GLIDE = 0.07  # seconds in which a voice goes from one place beside the note to the next
SHARE = 0.2  # no note loses or gains more than this share of its length, or of the one beside it


def _draw(rng: np.random.Generator, n: int) -> np.ndarray:
    own, each = np.clip(rng.normal(), -FAR, FAR), np.clip(rng.normal(size=n), -FAR, FAR)
    return np.sqrt(HABIT) * own + np.sqrt(1 - HABIT) * each


def beside(first: np.ndarray, n: int, cents: float, seed: int) -> np.ndarray:
    """Semitones by which a singer stands beside the notes, for n frames. first: the frames where notes begin."""
    if not cents or not len(first):
        return np.zeros(n)
    long = np.diff(np.append(first, n))
    x = np.repeat(_draw(np.random.default_rng([seed, 41]), len(first)) * cents / 100, long)
    x = np.concatenate([np.full(n - len(x), x[0]), x])
    k = np.hanning(2 * max(1, round(GLIDE * FPS)) + 1)[1:-1]
    r = len(k) // 2
    return np.convolve(np.pad(x, r, mode="edge"), k / k.sum(), "valid")[:n]


def loose(song: Song, ms: float, seed: int) -> Song:
    """The same song, every note a little before or after its time. What is spoken keeps the time of its words."""
    if not ms:
        return song
    s = song.syllables
    at = np.array([t for y in s for t, _ in y.notes])
    ends = np.array([y.notes[k + 1][0] if k + 1 < len(y.notes) else y.end for y in s for k in range(len(y.notes))])
    free = np.array([not y.spoken for y in s for _ in y.notes], float)
    room = SHARE * np.minimum(ends - at, np.append(np.inf, np.diff(at)))
    off = np.clip(_draw(np.random.default_rng([seed, 43]), len(at)) * ms / 1000, -room, room) * free
    out, k = [], 0
    for i, y in enumerate(s):
        m = len(y.notes)
        joined = i + 1 < len(s) and s[i + 1].notes[0][0] - y.end < 0.02
        end = y.end + (off[k + m] if joined else off[k + m - 1])
        out.append(replace(y, notes=[(float(t + d), n) for (t, n), d in zip(y.notes, off[k:k + m])], end=float(end)))
        k += m
    return replace(song, syllables=out)

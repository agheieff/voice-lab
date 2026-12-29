"""Stolen time.

Two things bend in a sung phrase, and each has its own dial here. The beat itself breathes, for singer and players
together: a phrase sets out gently, moves on and gives way at its end (`sway`). And the singer moves against the
beat: comes in a little late, stays on the note that matters and gives the time back on those that do not, so that
voice and players meet again (`free`).

What matters in a phrase is guessed from the notes: height, length, a leap, the first note of several on one
syllable. A piece may say it itself: "lean" on a note is how many beats longer it is held, however free the rest is.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import declaim, stress
from .score import Song

# how a singer lies against the beat. "%" is of the length of the note, + longer; what is taken is given back
VOICE = dict(
    behind=0.0,  # ms after the beat (-: before it), all along
    late=50.0, spread=50.0,  # ms after the beat that a phrase comes in, usually, and how much that varies
    settle=1.5,  # seconds in which that is made good
    drift=12.0,  # ms by which one note more or less wanders off
    high=13.2, long=6.6,  # % for the highest note of a phrase; for one much longer than its neighbours
    leap=5.5, ready=11.0,  # % for a note arrived at by a leap up; for the one before a leap
    first=11.0, middle=-8.8, sigh=8.8,  # % for the first of several notes on a syllable, those inside, a step down
    short=-13.2, last=6.6,  # % for quick notes; for the last but one of a phrase
    back=3.0,  # over about how many notes it is given back
    whim=10.0,  # % by which a syllable is longer or shorter for no reason that a rule could know, see DECLAIM.md
    meet=0.7,  # seconds after which hardly a third is left of what a word has taken
    most=320.0)  # ms that singer and players are ever apart, but for what is asked for by hand


def sway(phrases: list[tuple[float, float]], amount: float, deep: float = 0.3, crest: float = 0.45):
    """Factor of the tempo at a place in the piece, for Clock. phrases: first and last quarter; a third number
    says how much a phrase takes part (1)."""
    def factor(q: np.ndarray) -> np.ndarray:
        out = np.ones_like(q, float)
        for a, b, *w in phrases:
            on = (q >= a) & (q < b)
            x = (q[on] - a) / (b - a)
            up, down = np.clip(x / crest, 0, 1), np.clip((x - crest) / (1 - crest), 0, 1)
            # from a little under the tempo to a little over it, and at the end well under it
            curve = -0.3 + 0.7 * np.sin(0.5 * np.pi * up) - 1.4 * down ** 2.2
            out[on] = 1 + amount * deep * (w[0] if w else 1.0) * curve
        return out

    return factor


def phrases(notes: list[dict]) -> list[tuple[float, float]]:
    """From breath to breath, in quarters, of notes as score.build takes them."""
    sung = [n for n in notes if not n.get("rest")]
    out, a = [], sung[0]["q"]
    for n, m in zip(sung, sung[1:] + [None]):
        end = n["q"] + n["dur"]
        if m is None or n.get("breath") or m["q"] - end > 0.2:
            out.append((a, end if m is None else m["q"]))
            a = m["q"] if m else end
    return out


def reasons(d: np.ndarray, midi: np.ndarray, first: np.ndarray, last: np.ndarray) -> dict[str, np.ndarray]:
    """Why a note of a phrase may want to be longer or shorter: how much of every reason in VOICE it has, 0 to 1."""
    usual = float(np.median(d))
    high = (midi - midi.min()) / max(3.0, np.ptp(midi))
    before, after = np.diff(midi, prepend=midi[0]), np.diff(midi, append=midi[-1])
    several = ~(first & last)
    return dict(high=high ** 2 * (d > 0.3), long=1.0 * (d > 1.4 * usual), leap=np.clip(before - 2, 0, 5) / 5,
                ready=np.clip(after - 3, 0, 6) / 6, first=1.0 * (several & first),
                middle=1.0 * (several & ~first & ~last), sigh=1.0 * (several & first & (after < 0) & (after > -3)),
                short=1.0 * (d < 0.6 * usual), last=1.0 * (np.arange(len(d)) == len(d) - 2))


def free(song: Song, amount: float, seed: int = 0, voice: dict | None = None, words: float = 0.0,
         own: dict | None = None) -> Song:
    """The same song with the notes where a singer puts them. amount: 0 on the beat, 1 as free as singers get.
    voice: another singer's habits, any of VOICE. What is asked for by hand, notes that come late or lean, is done
    whatever the amount. words: how much the words have to say, whatever the amount, see declaim.py; own: which syllable
    carries a word."""
    words = words if song.words else 0.0  # sounds alone do not tell what matters in them
    still = amount <= 0 and words <= 0
    if still and not any(any(y.lean) for y in song.syllables):
        return _hand(song)
    h = VOICE | (voice or {})
    if strange := set(h) - set(VOICE):
        raise ValueError(f"voice has {', '.join(VOICE)}, not {sorted(strange)[0]!r}")
    rng, wild = np.random.default_rng(seed + 7), np.random.default_rng(seed + 8)
    limit = 0.06 + 0.26 * max(amount, 0.5 * words) * h["most"] / 320  # seconds that they are ever apart by habit
    s = song.syllables
    heavy = stress.syllables(song, own) if words > 0 else []
    out, i = [], 0
    while i < len(s):
        j = i  # one phrase: up to a breath or a rest
        while j + 1 < len(s) and not s[j].breath and s[j + 1].notes[0][0] - s[j].end < 0.09:
            j += 1
        part = s[i:j + 1]
        if part[0].spoken or still and not any(any(y.lean) for y in part):
            out += part
            i = j + 1
            continue
        rows = [(t, m, k == 0, k == len(y.notes) - 1, y.lean[k] if y.lean else 0.0)
                for y in part for k, (t, m) in enumerate(y.notes)]
        t, midi, first, last, lean = (np.array(v) for v in zip(*rows))
        t, midi = t.astype(float), midi.astype(float)
        end = part[-1].end
        d = np.diff(np.append(t, end))
        w = sum(h[k] / 100 * v for k, v in reasons(d, midi, first, last).items())
        asked = _given_back(d, lean, h["back"])
        lived = np.cumsum(rng.normal(0, h["drift"] / 1000 * amount, len(d)))
        lived -= np.linspace(0, lived[-1], len(d))
        rest = t[0] - (out[-1].end if out else t[0] - 1.0)
        late = amount * abs(rng.normal(h["late"] / 1000, h["spread"] / 1000)) * (1.0 if rest > 0.05 else 0.5)
        lived += _said(part, song, heavy[i:j + 1], d, words, h, wild) if words > 0 else 0.0
        off = _given_back(d, amount * w * np.minimum(d, 1.2) + lean, h["back"]) - asked
        off += lived + late * np.exp(-(t - t[0]) / max(h["settle"], 0.05))
        off = asked + limit * np.tanh(off / limit) + amount * h["behind"] / 1000
        step = np.arange(len(t)) * 1e-4  # no two notes at once
        moved = np.maximum.accumulate(t + off - step) + step
        k = 0
        for a, y in enumerate(part):
            m = len(y.notes)
            stop = moved[k + m] if k + m < len(moved) else end
            if a + 1 == len(part) and not y.breath:
                stop = end + 0.4 * amount * max(0.0, off[-1])  # into the rest that follows
            out.append(replace(y, notes=[(float(u), n) for u, (_, n) in zip(moved[k:k + m], y.notes)],
                               end=float(stop)))
            k += m
        i = j + 1
    return _hand(replace(song, syllables=out))


def _given_back(d: np.ndarray, gain: np.ndarray, back: float) -> np.ndarray:
    """Seconds by which every note of a phrase begins later if they are to last so much longer than d. What is taken is
    given back by the notes that do not matter, sooner rather than later, and they meet at the end of the phrase."""
    poor = np.maximum(0.02, gain.max() - gain) * np.minimum(d, 1.5)
    debt, k = np.zeros(len(d)), np.arange(len(d))
    for i in np.flatnonzero(gain > 0):
        pay = poor * np.exp(-np.abs(k - i - 1) / max(back, 0.1)) * (k != i)
        debt += gain[i] * pay / max(1e-9, pay.sum())
    where = np.append(0, np.cumsum(np.maximum(d + gain - debt, 0.55 * d)))
    return where[:-1] * d.sum() / where[-1] - np.append(0, np.cumsum(d)[:-1])


def _said(part: list, song: Song, heavy: list[float], d: np.ndarray, words: float, h: dict,
          rng: np.random.Generator) -> np.ndarray:
    """Seconds by which every note comes after its place because of the words before it. Singers do not carry them to
    the end of the phrase: after a second they are back with the players."""
    many = [len(y.notes) for y in part]
    whole = np.add.reduceat(d, np.append(0, np.cumsum(many)[:-1]))
    more = declaim.stretch(whole, many, declaim.reasons(part, song.words, heavy), declaim.habits(
        declaim.SUNG, song.lang), words)
    more = np.repeat(more - 1 + words * rng.normal(0, h["whim"] / 100, len(more)), many)
    out = np.zeros(len(d))
    for k in range(len(d) - 1):
        out[k + 1] = out[k] * np.exp(-d[k] / h["meet"]) + more[k] * min(d[k], 1.2)
    return out


def _hand(song: Song) -> Song:
    """Notes that are to come early or late by a given time do; they stay in order."""
    if not any(y.late for y in song.syllables):
        return song
    out, before = [], -np.inf
    for i, y in enumerate(song.syllables):
        notes = []
        for (t, m), by in zip(y.notes, y.late or [0.0] * len(y.notes)):
            before = max(t + by, before + 0.03)
            notes.append((float(before), m))
        out.append(replace(y, notes=notes, end=float(max(y.end, before + 0.05))))
    for y, z in zip(out, out[1:]):  # what was joined stays joined
        y.end = min(y.end, z.notes[0][0])
    for (y, z), (a, b) in zip(zip(out, out[1:]), zip(song.syllables, song.syllables[1:])):
        if b.notes[0][0] - a.end < 1e-6:
            y.end = z.notes[0][0]
    return replace(song, syllables=out)

"""Stolen time.

Two things bend in a sung phrase, and each has its own dial here. The beat itself breathes, for singer and players
together: a phrase sets out gently, moves on and gives way at its end (`sway`). And the singer moves against the
beat: comes in a little late, stays on the note that matters and gives the time back on those that do not, so that
voice and players meet again (`free`).

What matters in a phrase is guessed from the notes: height, length, a leap, the first note of several on one
syllable. A piece may say it itself: "lean" on a note is how much longer it is held, in beats, at full freedom.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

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
    most=320.0)  # ms that singer and players are ever apart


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


def free(song: Song, amount: float, seed: int = 0, voice: dict | None = None) -> Song:
    """The same song with the notes where a singer puts them. amount: 0 on the beat, 1 as free as singers get.
    voice: another singer's habits, any of VOICE. Notes that were moved by hand (late) are moved whatever the amount."""
    if amount <= 0:
        return _hand(song)
    h = VOICE | (voice or {})
    if strange := set(h) - set(VOICE):
        raise ValueError(f"voice has {', '.join(VOICE)}, not {sorted(strange)[0]!r}")
    rng = np.random.default_rng(seed + 7)
    limit = 0.06 + 0.26 * amount * h["most"] / 320  # seconds that singer and players are ever apart
    s = song.syllables
    out, i = [], 0
    while i < len(s):
        j = i  # one phrase: up to a breath or a rest
        while j + 1 < len(s) and not s[j].breath and s[j + 1].notes[0][0] - s[j].end < 0.09:
            j += 1
        part = s[i:j + 1]
        rows = [(t, m, k == 0, k == len(y.notes) - 1, y.lean[k] if y.lean else 0.0)
                for y in part for k, (t, m) in enumerate(y.notes)]
        t, midi, first, last, lean = (np.array(v) for v in zip(*rows))
        t, midi = t.astype(float), midi.astype(float)
        end = part[-1].end
        d = np.diff(np.append(t, end))
        w = sum(h[k] / 100 * v for k, v in reasons(d, midi, first, last).items())
        gain = amount * (w * np.minimum(d, 1.2) + lean)
        # what is taken is given back by the notes that do not matter, sooner rather than later
        poor = np.maximum(0.02, gain.max() - gain) * np.minimum(d, 1.5)
        debt = np.zeros(len(d))
        for k in range(len(d)):
            if gain[k] > 0:
                pay = poor * np.exp(-np.abs(np.arange(len(d)) - k - 1) / max(h["back"], 0.1)) * (np.arange(len(d)) != k)
                debt += gain[k] * pay / max(1e-9, pay.sum())
        new = np.maximum(d + gain - debt, 0.55 * d)
        lived = np.cumsum(rng.normal(0, h["drift"] / 1000 * amount, len(d)))
        lived -= np.linspace(0, lived[-1], len(d))
        rest = t[0] - (out[-1].end if out else t[0] - 1.0)
        late = amount * abs(rng.normal(h["late"] / 1000, h["spread"] / 1000)) * (1.0 if rest > 0.05 else 0.5)
        where = np.append(0, np.cumsum(new))
        where *= (end - t[0]) / where[-1]  # they meet at the end of the phrase
        off = where[:-1] + t[0] - t + lived + late * np.exp(-(t - t[0]) / max(h["settle"], 0.05))
        off = limit * np.tanh(off / limit) + amount * h["behind"] / 1000
        moved = np.maximum.accumulate(t + off + np.arange(len(t)) * 1e-4)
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

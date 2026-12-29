"""What a note says, drawn as curves.

A sung line is a chain of notes, and each of them has a line of its own: the written pitch, how far the singer is off
it (`tune`), where it wanders (`course`), how it is reached from below (`scoop`) and left (`fall`), and the vibrato. A
slide leads from the line of one note over to that of the next. Loudness and breath noise are made in the same way.

Everything here works on dicts with the keys of a take (see take.py; TAKES.md has them all with their units): cents,
milliseconds, dB, hertz; seconds for places in time. A course is a list of points, each a share of the vowel's length,
0 where it begins and 1 where it ends, and a value; a single number is the same all through.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import FPS

SLIDE = dict(ms=70, shape=0.0)  # of a note that does not say how it is reached
VIBRATO = {"from": 0.15, "grow": 0.3, "fade": 0.08, "width": 0, "rate": 5.5, "phase": 0.0}
LEAP = 0.03  # seconds in which the voice is somewhere else, if a slide does not begin on the note before
UNEVEN = 0.3  # by how much less the pace of the turns varies than their width
Course = float | list


@dataclass
class Note:
    """One note in time. Seconds from the beginning of the line."""
    midi: int
    at: float  # where its vowel begins, or where the pitch turns in one that goes on
    off: float  # where the vowel ends, or the next note in it begins
    say: dict  # its keys as in a take
    first: bool = False  # after a rest
    last: bool = False  # before one
    slur: bool = False  # goes on with the vowel of the note before
    onset: float = 0.0  # where the consonants before it begin
    seed: int = 0  # for what is left to chance

    @property
    def long(self) -> float:
        return self.off - self.at


def ease(u: np.ndarray, shape: float = 0.0) -> np.ndarray:
    """From 0 to 1 while u does. shape above 0 leaves late and arrives fast, below 0 the other way round."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1) ** 2.0 ** shape)


def spread(at: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(len(u), len(at)): how much each point counts at every u, for a smooth line through all of them. It is level
    before the first one and after the last."""
    at, u = np.asarray(at, float), np.clip(np.asarray(u, float), at[0], at[-1])
    m = len(at)
    if m == 1:
        return np.ones((len(u), 1))
    slope = np.zeros((m, m))  # slopes at the points, from the values
    d = np.diff(at)
    for i in range(m):
        if i in (0, m - 1):
            j = min(i, m - 2)
            slope[i, [j, j + 1]] = -1 / d[j], 1 / d[j]
        else:
            w = d[i] / (d[i - 1] + d[i])  # of the parabola through three points
            slope[i, i - 1] = -w / d[i - 1]
            slope[i, i + 1] = (1 - w) / d[i]
            slope[i, i] = w / d[i - 1] - (1 - w) / d[i]
    k = np.clip(np.searchsorted(at, u, "right") - 1, 0, m - 2)
    h, x = d[k], (u - at[k]) / d[k]
    out = np.zeros((len(u), m))
    row = np.arange(len(u))
    out[row, k] += 1 - x * x * (3 - 2 * x)
    out[row, k + 1] += x * x * (3 - 2 * x)
    out += (h * x * (1 - x) ** 2)[:, None] * slope[k] - (h * x * x * (1 - x))[:, None] * slope[k + 1]
    return out


def points(c: Course | None) -> tuple[np.ndarray, np.ndarray]:
    if c is None:
        c = 0.0
    if not isinstance(c, list):
        return np.zeros(1), np.array([float(c)])
    x, y = np.array(c, float).reshape(-1, 2).T
    return x, y


def course(c: Course | None, u: np.ndarray) -> np.ndarray:
    x, y = points(c)
    return spread(x, u) @ y


def middle(c: Course | None) -> float:
    """What a course is over the length of the vowel."""
    return float(course(c, np.linspace(0.02, 0.98, 49)).mean())


def turns(v: dict, n: Note, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of the vibrato of a note: how far it swings at every moment, in cents, and where in its turn it is, in turns."""
    v = VIBRATO | v
    begin = n.at + v["from"]
    size = course(v["width"], (t - n.at) / n.long)
    size = size * ease((t - begin) / max(1e-3, v["grow"])) * ease((n.off - t) / max(1e-3, v["fade"]))
    rate = course(v["rate"], (t - n.at) / n.long)
    if v.get("vary"):  # no two turns alike
        rng = np.random.default_rng(n.seed)
        knots = np.arange(0, n.long + 0.4, 1 / max(3.0, middle(v["rate"])))
        some = np.clip(rng.normal(size=(2, len(knots))), -2, 2) * v["vary"] / 100
        size, rate = (x * np.exp(k * spread(knots, t - n.at) @ y) for x, k, y in zip((size, rate), (1, UNEVEN), some))
    turn = np.cumsum(rate) / FPS
    return size, v["phase"] + turn - np.interp(begin, t, turn)


def alone(n: Note, t: np.ndarray) -> np.ndarray:
    """The pitch line of one note in cents above MIDI 0, as if nothing came before and after it."""
    s, u = n.say, (t - n.at) / n.long
    y = 100.0 * n.midi + s.get("tune", 0.0) + course(s.get("course"), u)
    if c := s.get("scoop"):
        y = y + c["from"] * (1 - ease((t - n.at) / (c["ms"] / 1000), c.get("shape", 0.0)))
    if c := s.get("fall"):
        y = y + c["to"] * ease((t - n.off) / (c["ms"] / 1000) + 1, c.get("shape", 0.0))
    if v := s.get("vibrato"):
        size, turn = turns(v, n, t)
        y = y + size * np.sin(2 * np.pi * turn)
    return y


def gone_over(n: Note) -> tuple[float, float]:
    """When the voice begins to leave the note before for this one, and when it is there."""
    c = SLIDE | n.say.get("slide", {})
    begin = n.at + c["at"] / 1000 if "at" in c else 0.5 * (n.onset + n.at) - c["ms"] / 2000
    return begin, begin + c["ms"] / 1000


def way(n: Note, t: np.ndarray) -> np.ndarray:
    """From 0 to 1 while the voice goes over from the note before to this one."""
    c, (begin, _) = SLIDE | n.say.get("slide", {}), gone_over(n)
    return ease((t - begin) / (c["ms"] / 1000), c["shape"])


def pitch(notes: list[Note], t: np.ndarray) -> np.ndarray:
    """The pitch of one phrase in cents above MIDI 0."""
    y = alone(notes[0], t)
    for n in notes[1:]:
        if "from" in (c := n.say.get("slide", {})):  # not from the note before, but from somewhere else
            begin = n.at + c.get("at", -c.get("ms", SLIDE["ms"]) / 2) / 1000
            y = y + ease((t - begin) / LEAP + 1) * (100.0 * n.midi + c["from"] - y)
        y = y + way(n, t) * (alone(n, t) - y)
    return y


def loud(n: Note, t: np.ndarray) -> np.ndarray:
    """The level of one note in dB, against the usual level of the line."""
    s, u = n.say, (t - n.at) / n.long
    y = s.get("level", 0.0) + course(s.get("swell"), u)
    if c := s.get("attack"):
        y = y + c["from"] * (1 - ease((t - n.at) / (c["ms"] / 1000)))
    if c := s.get("release"):
        y = y + c["to"] * ease((t - n.off) / (c["ms"] / 1000) + 1)
    if (c := s.get("swing")) and (v := s.get("vibrato")):
        size, turn = turns(v, n, t)
        full = max(1e-6, float(np.max(points(v.get("width", 0))[1])))
        y = y + c["db"] * size / full * np.cos(2 * np.pi * (turn - 0.25 - c.get("lag", 0.0)))
    return y


def level(notes: list[Note], t: np.ndarray) -> np.ndarray:
    """The level of one phrase. Inside a vowel it goes over from note to note with the pitch, else in the consonant."""
    y = loud(notes[0], t)
    for n in notes[1:]:
        w = way(n, t) if n.slur else ease((t - n.at) / 0.02 + 1)
        y = y + w * (loud(n, t) - y)
    return y


def air(notes: list[Note], t: np.ndarray) -> np.ndarray:
    """The noise of the breath in dB against the voice."""
    y = course(notes[0].say.get("air", -24.0), (t - notes[0].at) / notes[0].long)
    for n in notes[1:]:
        now = course(n.say.get("air", -24.0), (t - n.at) / n.long)
        y = y + ease((t - n.at) / 0.04 + 1) * (now - y)
    return y

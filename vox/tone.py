"""A tone: where a voice is to arrive as a whole, in numbers that can be measured in any recording.

    python -m vox.tone aria.wav --lang it [--out aria-tone.json]     what a singer has, at the notes that are sung
    python -m vox.tone VS-f8                                         the same of a singer whom the voices know
    python -m vox.tone "early tenor"                                 or of a school of singing, see below

A card (colour.py) says how somebody differs from singers in general, and brings along whatever that singer has: by the
card of a soprano without a ring any voice loses its own. A tone says what is to be measured in the end, whoever sings:

  fundamental   dB of the first overtone over the second
  treble        dB of what lies between 1 and 5 kHz over what lies below 1 kHz
  ring          dB of the singer's formant, 2.4 to 3.6 kHz, over what lies below 2 kHz

in the louder half of the vowels, and as if a, e, i, o and u were sung equally often and always as loudly: else a text
full of i would pass for a bright voice, and a lullaby would get the ring of a battle. In a colour it stands as "tone":

  "opera", "early", "choir"    as trained singers have it in songs: women, tenors or basses, by the name of the singer
                               or the height; "early tenor" says which. The voice is held against them in the whole
                               spectrum, vowel by vowel, not only in the three numbers (tone_read.py). Nothing sets the
                               three schools apart so far: the recordings that we may use do not say it
  {"F4": {"ring": -14}, "C5": {"ring": -15, "treble": -5}}     at these notes. Between two of them the one goes over
                               into the other, beyond the last it stays; what is not said is left as it is
  {"ring": -14}                the same on all notes
  "VS-f8", "anna.json"         what a singer has, or a file written by vox.colour or vox.tone, or one like trained.json,
                               of singers of one's own choice; all of it goes into what --keep writes
  {"like": "early", "vary": 1} every seed is another person, about 1.5 dB from the next
  0                            the voice is left as it is

What is turned by hand comes on top: {"tone": "early", "chest": 1} is a step heavier than those singers, {"tone":
"early", "ring": 2} has 2 dB more ring. In a piece whose style names a school of singing the tone is that of the school,
unless something else is said of it or a card is named, which has numbers of its own (by_school).

The picture is measured and changed, differently at every note but alike for all vowels of a note, until the voice is
there. Numbers are reached in the way in which singers differ from each other who differ in them (_ways). That needs no
sound: read from a picture they are within about 1 dB of what is read from the sound itself.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

from . import colour, phones, timbre, tint
from .audio import BANDS, FPS
from .colour import Colour, _height, _note, _numbers, number
from .paths import new, plainly
from .timbre import AT, POINTS, VOWEL, WIDE, General, beyond, height, spread, trained

if TYPE_CHECKING:
    from .sing import Style

NAMES = ("fundamental", "treble", "ring")
SCHOOLS = ("opera", "early", "choir")
KINDS = dict(soprano="women", alto="women", tenor="tenors", bass="basses")  # whose part of trained.json is whose
WHOSE = dict(women=("Soprano", "Alto", "VS-f", "VS-m9"), tenors=("Tenor", "VS-m3", "VS-m6", "VS-m7", "VS-m11"),
             basses=("Bass", "VS-m"))  # and which of them a singer is of that name, the first that fits.
# VS-m9 is a countertenor. He sings where women do, with their first overtone (3.5 dB beside it, 5.7 beside the tenors')
MOST = 15.0  # dB by which a number may be moved
COUNT = np.array([1.0, 0.6, 1.0])  # how much each number counts where not all can be had
APART = np.array([1.5, 1.0, 1.5])  # dB by which people differ who sing alike, once "vary" is 1
LOUD = -20.0  # dB of audio.loudness: so loudly are the louder vowels of a rendering sung, and those of forte exercises
LOBE = 57.0  # Hz over which the window of the mel spreads an overtone. A band wider than this shows it too weak
FEW = 40  # frames of louder vowels from which a note can be measured
REACH = 5 / 12  # octaves around a note that are heard for it
EVEN = [phones.ID[p] for p in "aeiou"]
HEIGHTS = np.linspace(-1.75, 2, 16)  # octaves above C4, from E♭2 to C6
STAIR = np.linspace(-1.75, 2, 46)  # the same, every semitone
ROUNDS = 3  # in which a voice is brought to where trained singers are: one leaves it 1.9 dB beside them, three 1.5
Wish = str | dict | float | None


# -- measuring --

def _part(lo: float, hi: float) -> np.ndarray:
    return ((BANDS >= lo) & (BANDS < hi)).astype(float)


LOW, HIGH, FORMANT, UNDER = _part(60, 1000), _part(1000, 5000), _part(2400, 3600), _part(60, 2000)


def _shares(power: np.ndarray, first: np.ndarray) -> np.ndarray:
    def db(part: np.ndarray) -> np.ndarray:
        return 10 * np.log10(power @ part + 1e-12)
    return np.column_stack([first, db(HIGH) - db(LOW), db(FORMANT) - db(UNDER)])


def marks(m: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """(T, 3) dB: fundamental, treble and ring of every frame of a picture."""
    power = np.exp(2 * m.astype(float)) * WIDE * np.maximum(1, np.minimum(WIDE, f0[:, None]) / LOBE)
    return _shares(power, timbre.first(m, f0))


def of_curves(u: np.ndarray, h: np.ndarray) -> np.ndarray:
    """(T, 3) dB: the same of what singers in general or a card have at heights h, (T, CARD) as in hue.usual. Counting
    single overtones instead brings it no nearer to recorded singers."""
    there = np.clip(2 * BANDS / (0.7 * 440 * 2 ** (h[:, None] - 0.75)) - 1, 0, 1)
    return _shares(10 ** (u[:, :-1] @ spread() / 10) * WIDE * there, u[:, -1])


def of_sound(ph: np.ndarray, h: np.ndarray, loud: np.ndarray) -> np.ndarray:
    """(T, 3) dB by which singers in general have more of each there than in the middle of a, e, i, o and u at LOUD. The
    vowels of a recorded singer are 6.6, 5.6 and 5.7 dB apart without it, with it 4.4, 4.1 and 3.7; and whoever sings
    softly is not asked for the ring of full voice."""
    from .hue import usual
    even = [of_curves(usual(np.full(len(ph), k), h, np.full(len(ph), LOUD)), h) for k in EVEN]
    return of_curves(usual(ph, h, loud), h) - np.mean(even, 0)


def middle(x: np.ndarray) -> np.ndarray:
    """The mean of the middle half. It is as little moved by a few odd frames as the median, but does not jump."""
    k = len(x) // 4
    return np.sort(x, 0)[k:len(x) - k].mean(0)


@dataclass
class Sung:
    """The held vowels of a picture that are listened to: the louder half of those around every note."""
    m: np.ndarray
    f0: np.ndarray
    h: np.ndarray
    less: np.ndarray  # dB that belong to the vowels and their loudness, not to the voice
    rows: list[np.ndarray]  # for every note which of them

    @staticmethod
    def of(m: np.ndarray, f: tint.Frames, at: np.ndarray, most: int = 500) -> Sung:
        q = np.flatnonzero(timbre.held(f, min(len(m), len(f["ph"]))))
        ph, f0, loud = f["ph"][q].astype(int), np.maximum(f["f0"][q], 20).astype(float), f["loud"][q].astype(float)
        h, m = height(f0), m[q]
        strong = np.exp(2 * m.astype(float)) @ (WIDE * _part(60, 5000))
        near, rows = np.abs(h[:, None] - at), []
        for k in range(len(at)):
            i = np.flatnonzero((near.argmin(1) == k) & (near[:, k] < REACH)) if len(at) > 1 else np.arange(len(h))
            i = i[strong[i] >= np.median(strong[i])] if len(i) else i
            rows.append(i[::max(1, len(i) // most)])
        keep = np.unique(np.concatenate(rows)).astype(int)
        return Sung(m[keep], f0[keep], h[keep], of_sound(ph[keep], h[keep], loud[keep]),
                    [np.searchsorted(keep, i) for i in rows])

    def heard(self) -> np.ndarray:
        return np.array([len(i) >= FEW for i in self.rows])

    def numbers(self, more: np.ndarray | float = 0.0) -> np.ndarray:
        """(notes, 3) dB, nan where a note is hardly sung. more: dB laid over the picture."""
        x = marks(self.m + more / 8.686, self.f0) - self.less
        return np.array([middle(x[i]) if len(i) >= FEW else [np.nan] * 3 for i in self.rows])


# -- what is asked for --

def kind(voices: Iterable[str], h: float) -> str:
    """Which of the trained singers a voice is held against that lies so high in the middle, octaves above C4: those who
    sing there. A tenor and an alto may sing the same notes: the names of the singers know better."""
    of = {next((k for k, names in WHOSE.items() if any(n in v for n in names)), "") for v in voices}
    if len(of) == 1 and of != {""}:
        return of.pop()
    return min(WHOSE, key=lambda k: abs(h - np.mean(trained()[k]["heard"][0])))


def _row(d: dict, where: str) -> list[float]:
    _numbers(d, NAMES, "number of a tone", where)
    return [d.get(k, np.nan) for k in NAMES]


def asked(what: Wish, voices: Iterable[str] = (), h: float = 0.0, seed: int = 0
          ) -> tuple[General | None, np.ndarray, np.ndarray]:
    """Whose vowels are the goal, if they are those of trained singers; at which heights, octaves above C4; and what
    there, or beyond those singers: (notes, 3), nan where nothing is said. voices and h say what kind of voice it is."""
    none = np.zeros(1), np.zeros((1, 3))
    if isinstance(what, str):
        name, _, which = what.partition(" ")
        if name not in SCHOOLS:
            raise ValueError(f"no tone is called {what!r}; there are {', '.join(SCHOOLS)}, a singer, a file, numbers")
        if which and which not in KINDS:
            raise ValueError(f"tone {what!r}: no voice is called {which!r}; there are: {', '.join(KINDS)}")
        return General.trained(trained()[KINDS[which] if which else kind(voices, h)]), *none
    if not isinstance(what, dict) or not what:
        raise ValueError(f"a tone is {', '.join(SCHOOLS)}, a singer, a file, or numbers, not {what!r}")
    if "like" in what:
        if odd := set(what) - {"like", "vary"}:
            raise ValueError(f"beside 'like' a tone has 'vary', not {', '.join(sorted(odd))}")
        who, at, goal = asked(what["like"], voices, h)
        one = np.random.default_rng([seed, 23]).normal(size=3)
        return who, at, goal + np.clip(one, -1.5, 1.5) * APART * number(what.get("vary", 0), "vary", "the tone")
    if set(what) & set(WHOSE):  # a file like trained.json
        if (k := kind(voices, h)) not in what:
            raise ValueError(f"the tone says nothing of {k}, only of {', '.join(what)}")
        return General.trained(what[k]), *none
    if all(k in NAMES for k in what):
        return None, np.zeros(1), np.array([_row(what, "the tone")])
    rows = sorted((_height(k), _row(d, k)) for k, d in what.items())
    return None, np.array([x for x, _ in rows]), np.array([g for _, g in rows])


def said(what: Wish, folder: str | Path = ".") -> Wish:
    """The same once it is clear that it can be understood, with the numbers of singers and files in place of their
    names. None: nothing is said; 0: the voice is to be left as it is."""
    if what is None or what in (0, "0"):
        return None if what is None else 0
    if isinstance(what, dict) and "like" in what:
        what = what | dict(like=said(what["like"], folder))
    elif isinstance(what, str) and what.partition(" ")[0] not in SCHOOLS:
        what = _named(what, Path(folder))
    of = set(what) & set(WHOSE) if isinstance(what, dict) else ()
    for k in of:  # which of them is needed the voice will say
        if lacks := {"vowels", "heard", "way", "first", "air"} - set(what[k] if isinstance(what[k], dict) else ()):
            raise ValueError(f"the tone lacks {', '.join(sorted(lacks))} of {k}: such a file is like vox/trained.json")
    if not of:
        asked(what)
    return what


def _named(what: str, folder: Path) -> dict:
    """The numbers of a singer, of a card, or those that vox.tone wrote."""
    if not what.endswith(".json"):
        return written(*_of_card(colour.asked(what)))
    try:
        d = json.loads((folder / what).read_text("utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} is no tone: {e}") from None
    return written(*_of_card(Colour.load(folder / what))) if "usual" in d else d


def written(at: np.ndarray, numbers: np.ndarray) -> dict[str, dict[str, float]]:
    """As a person would write it."""
    return {_note(x): {k: round(float(v), 1) for k, v in zip(NAMES, row)} for x, row in zip(at, numbers)
            if np.isfinite(row).all()}


def fourths(low: float, high: float) -> np.ndarray:
    """Heights from the one to the other, about a fourth from each to the next."""
    return np.linspace(low, high, max(2, round((high - low) * 12 / 5) + 1))


def _of_card(c: Colour) -> tuple[np.ndarray, np.ndarray]:
    """What the singer of a card has, a fourth from note to note. For the singers of the sets that is on average 2.5 dB
    from what their recordings have; read() is exact."""
    if not c.measured:
        raise ValueError("a colour that is only set by hand has no tone of its own")
    at = fourths(*c.heard[0][::2])
    rows = [np.full(5, x) for x in at]
    return at, np.array([_with(*c.says(np.array(EVEN), h, np.full(5, LOUD)), h).mean(0) for h in rows])


def _with(eq: np.ndarray, one: np.ndarray | float, h: np.ndarray) -> np.ndarray:
    """(T, 3) dB: what singers in general have at heights h, on a, e, i, o, u and again a, at LOUD, with (T, POINTS) dB
    and so many dB of the first overtone on top."""
    from .hue import usual
    f0 = 440 * 2 ** (h - 0.75)
    more = np.column_stack([eq, one + timbre.at(eq, f0) - timbre.at(eq, 2 * f0)])
    return of_curves(usual(np.resize(EVEN, len(h)), h, np.full(len(h), LOUD)) + more, h)


def by_school(c: Colour | None, school: str | dict | None, many: bool) -> Colour | None:
    """A colour with the tone of a school of singing where nothing is said of a tone, and no card is named. many:
    several sing the same part, and are to stay different people."""
    what, name = c.tone if c else None, school.get("like") if isinstance(school, dict) else school
    if what is None and name in SCHOOLS and not (c and c.measured and c.amount):
        what = name
    if many and what and not (isinstance(what, dict) and "like" in what):
        what = {"like": what, "vary": 1}
    return c if what is None else replace(c or Colour(), tone=what)


def apart(st: Style) -> tuple[Style, Colour]:
    """The style without what is turned by hand, if it has a tone, and that: it comes on top, or the way to the tone
    would take it back."""
    c = st.colour
    return (replace(st, colour=replace(c, hand={})), Colour(hand=c.hand)) if c and c.tone and c.hand else (st, Colour())


# -- getting there --

@cache
def _ways() -> np.ndarray:
    """(HEIGHTS, 3, POINTS + 1) dB, the last of the first overtone: what changes in a voice in which one number is to be
    1 dB more, and the two others are to stay. Many changes would do that; this is the likeliest among singers, by how
    those of cards.npz differ. A tilt and a bump, as anybody would draw them, took 3 dB more above 8 kHz for 1 dB more
    treble, and pictures given the tone of a recording went from 3.5 to 6.7 dB from it above 4 kHz."""
    from .hue import WHOLE, Palette
    ph, loud, cards = np.array(EVEN), np.full(5, LOUD), Palette.at(WHOLE)
    seen = np.array([np.column_stack(c.says(ph, np.full(5, x), loud)).mean(0)
                     for c in map(cards.colour, cards.names) for x in np.linspace(*c.heard[0][::2], 5)])
    seen[:, :-1] -= seen[:, :-1].mean(1, keepdims=True)
    alike = seen.T @ seen / len(seen)
    # Sixty singers in sixty rooms say too little of 25 numbers. In part, neighbours are taken to go together
    size, near = np.sqrt(np.diag(alike)), np.zeros(alike.shape)
    near[:-1, :-1], near[-1, -1] = np.exp(-0.5 * ((AT[:, None] - AT) / 0.5) ** 2), 1
    alike = 0.7 * alike + 0.3 * near * np.outer(size, size)
    out = []
    for h in np.repeat(HEIGHTS, 5).reshape(-1, 5):
        does = np.transpose([_with(np.tile(d[:-1], (5, 1)), d[-1], h).mean(0) for d in np.eye(len(AT) + 1)]
                            - _with(np.zeros((5, len(AT))), 0.0, h).mean(0))  # 1 dB more at one point
        out.append(np.linalg.solve(does @ alike @ does.T, does @ alike))
    return np.array(out)


def ways(h: np.ndarray) -> np.ndarray:
    """(T, 3, POINTS + 1) dB: the same for frames at heights h."""
    k = np.interp(h, HEIGHTS, np.arange(len(HEIGHTS)))
    i = np.minimum(k.astype(int), len(HEIGHTS) - 2)
    up = (k - i)[:, None, None]
    return _ways()[i] * (1 - up) + _ways()[i + 1] * up


@dataclass
class Curves:
    """What is laid over a voice, alike for all vowels of a note."""
    at: np.ndarray  # heights
    y: np.ndarray  # (heights, POINTS + 1) dB there, the last of the first overtone

    def there(self, h: np.ndarray) -> np.ndarray:
        """(T, POINTS + 1) dB for frames at heights h."""
        x = np.interp(h, self.at, np.arange(len(self.at)))
        i = np.minimum(x.astype(int), len(self.at) - 2)
        up = (x - i)[:, None]
        return self.y[i] * (1 - up) + self.y[i + 1] * up


def _over(y: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """The same dB over the bands of a picture."""
    return np.clip(y[:, :-1] @ spread() + y[:, -1:] * np.clip(2 - BANDS / f0[:, None], 0, 1), -tint.MOST, tint.MOST)


def found(what: Wish, m: np.ndarray, f: tint.Frames, voices: Iterable[str] = (), seed: int = 0) -> Curves | None:
    """What has to be laid over the picture m so that it has the tone. None if hardly anything is sung in it."""
    q = timbre.held(f, min(len(m), len(f["ph"])))
    if q.sum() < 2 * FEW:
        return None
    who, at, goal = asked(what, voices, float(np.median(height(np.maximum(f["f0"][:len(q)][q], 20)))), seed)
    if not who:
        return _to_numbers(at, goal, m, f)
    y = _to_singers(who, m, f)
    return Curves(HEIGHTS, y + np.einsum("k,hkp->hp", goal[0], ways(HEIGHTS)))  # each of a choir a little beside them


def _to_singers(who: General, m: np.ndarray, f: tint.Frames) -> np.ndarray:
    """(HEIGHTS, POINTS + 1) dB, by which the voice has at every height what these singers have with the same vowels, as
    high and as loud. What sets one vowel apart from another it keeps, and so its words, of which a card, that goes
    vowel by vowel, costs more (COLOUR.md)."""
    q = np.flatnonzero(timbre.held(f, min(len(m), len(f["ph"]))))
    strong = timbre.louder(height(f["f0"][q]), f["loud"][q])
    q = q[strong] if strong.sum() >= FEW else q  # a slide of a second stays nowhere long enough for a louder half
    m, f = m[q], {k: np.asarray(v)[q] for k, v in f.items() if np.shape(v)[:1] == np.shape(f["ph"])[:1]}
    f0 = np.maximum(f["f0"], 20).astype(float)
    h, y = np.clip(height(f0), HEIGHTS[0], HEIGHTS[-1]), np.zeros((len(HEIGHTS), len(AT) + 1))
    low = POINTS < 2 * f0[:, None]  # what is heard under the second overtone is the first, which has its own number
    # Points that are nearer to each other than two overtones cannot be told apart. They go together, or high notes
    # would draw them ever further from each other for nothing
    one = np.maximum(0, 1 - np.abs(POINTS[:, None] - POINTS) / (440 * 2 ** (HEIGHTS[:, None, None] - 0.75)))
    one /= one.sum(2, keepdims=True)
    for done in range(ROUNDS + 1):
        x = who.against(timbre.seen(m + _over(Curves(HEIGHTS, y).there(h), f0) / 8.686, f))
        off = _by_height(h, np.column_stack([np.where(low, np.nan, x.d), x.first]))
        if done == ROUNDS:
            break
        off[:, :-1] -= off[:, :-1].mean(1, keepdims=True)  # a frame stays as loud as it is: no curve changes that
        off[:, :-1] = np.einsum("hpq,hq->hp", one, off[:, :-1])
        off[:, -1] = beyond(off, HEIGHTS)
        y = y - off
        y[:, :-1] = np.clip(y[:, :-1], -MOST, MOST)
    sung = np.abs(HEIGHTS[:, None] - h).min(1) < 1 / 8
    k = np.where(sung, np.abs(off[:, -1]), 0).argmax()
    if abs(far := off[k, -1]) > 3:
        print(f"the tone does not come off at {_note(HEIGHTS[k])}: the first overtone is {far:+.0f} dB beside it")
    return y


def _by_height(h: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(HEIGHTS, n): the mean of y, (T, n), of frames at heights h, around every height; a frame between two of them
    counts for both, the nearer the more, as Curves gives it from both. A point that is hardly heard there (nan) gets
    what the next above it has. And every height counts as if FEW frames more said there what is sung within half an
    octave of it: where nobody sings it goes on as beside it, and in a line of a few seconds no note goes by a handful
    of frames, nor all of them by the one that is sung longest."""
    near, on = np.maximum(0, 1 - np.abs(HEIGHTS[:, None] - h) / (HEIGHTS[1] - HEIGHTS[0])), np.isfinite(y)
    much = near @ on
    mean = near @ np.where(on, y, 0) / np.maximum(much, 1e-9)
    for j in reversed(range(y.shape[1] - 1)):
        mean[:, j] = np.where(much[:, j] < 0.5 * much[:, -1], mean[:, j + 1], mean[:, j])
    many = much[:, -1:]
    by = np.exp(-0.5 * ((HEIGHTS[:, None] - HEIGHTS) / 0.5) ** 2) * many.T
    beside = by @ mean / by.sum(1, keepdims=True)
    return (many * mean + FEW * beside) / (many + FEW)


def _to_numbers(at: np.ndarray, goal: np.ndarray, m: np.ndarray, f: tint.Frames) -> Curves | None:
    """So that at these heights the voice has these numbers, in the way in which singers have them."""
    s = Sung.of(m, f, at)
    free = tuple(np.argwhere(np.isfinite(goal) & s.heard()[:, None]).T)  # a dial for every number that is asked for
    if not len(free[0]):
        return None
    near = np.abs(at[:, None] - np.where(s.heard(), at, np.inf)).argmin(1)  # what is hardly sung goes with a neighbour
    way = ways(STAIR)

    def turned(v: np.ndarray) -> Curves:
        x = np.zeros(goal.shape)
        x[free] = v * MOST
        x = np.column_stack([np.interp(STAIR, at, c) for c in x[near].T])
        return Curves(STAIR, np.einsum("nk,nkp->np", x, way))

    def off(v: np.ndarray) -> np.ndarray:
        there = s.numbers(_over(turned(v).there(s.h), s.f0))[free]
        return np.r_[(there - goal[free]) * COUNT[free[1]], 0.3 * v]  # nothing is turned far for nothing

    best = least_squares(off, np.zeros(len(free[0])), bounds=(-1, 1), diff_step=0.05, xtol=1e-3, ftol=1e-3)
    for k, i, d in zip(*free, best.fun[:len(free[0])] / COUNT[free[1]]):
        if abs(d) > 3:
            print(f"the tone does not come off at {_note(at[k])}: {NAMES[i]} {goal[k, i] + d:+.0f} dB, asked for were "
                  f"{goal[k, i]:+.0f}. A colour nearer to it would help")
    return turned(best.x)


def laid(d: Curves | None, m: np.ndarray, f: tint.Frames) -> np.ndarray:
    """(T, 128) dB over the picture m, which stays as loud as it was."""
    n = len(m)
    ph, f0 = f["ph"][:n].astype(int), np.maximum(f["f0"][:n], 20)
    if d is None:
        return np.zeros(m.shape)
    y = np.where((tint.VOICED[ph] | VOWEL[ph])[:, None], d.there(tint.steady(f0)), 0)
    return tint.kept(tint.drawn(y[:, :-1], y[:, -1], f0), m, f0, ph)


def read(m: np.ndarray, f: tint.Frames, step: int = 6) -> dict[str, dict[str, float]]:
    """The tone of a picture as a person would write it, every `step` semitones where enough is sung."""
    q = timbre.held(f, min(len(m), len(f["ph"])))
    h = height(np.maximum(f["f0"][:len(q)][q], 20))
    if len(h) < 2 * FEW:
        raise ValueError("too little is sung on held vowels to read a tone from it")
    lo, hi = np.round(12 * np.percentile(h, (5, 95)))
    at = np.arange(lo, hi + 1, step) / 12 if hi - lo >= step else np.array([np.median(h)])
    return written(at, Sung.of(m, f, at).numbers())


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", help="a recording of one singer alone, a singer the voices know, or 'early tenor'")
    a.add_argument("--lang", default="", help="of the recording")
    a.add_argument("--out", type=new(".json"), help="a file for it, to be named as \"tone\"")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.device != "cpu":
        from . import polite
        polite.claim()
    if o.what in SCHOOLS:
        raise ValueError(f"{o.what} is not the same for women, tenors and basses; there are: "
                         f"{', '.join(f'{o.what} {k}' for k in KINDS)}")
    if Path(o.what).suffix.lower() in ("", ".json"):
        got = said(o.what)
        got = trained()[KINDS[got.partition(" ")[2]]]["numbers"] if isinstance(got, str) else got
    else:
        e = colour.listened(Path(o.what), o.lang, o.device)
        got = read(*colour.frames_of(e))
        print(f"{e.n / FPS:.0f} s")
    text = "{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in got.items()) + "\n}\n"
    print(text, end="")
    if o.out:
        o.out.write_text(text, "utf-8")


if __name__ == "__main__":
    main()

"""A schooled voice: soon on the note, still on it, and what moves is an even vibrato.

The performer learnt its curves from singers who drift, waver and seldom keep a vibrato, and it sings as they do.
Soloists do not. Measured in recordings: in opera the pitch swings on nearly every note, from its beginning, by a
semitone either way, about six times a second; in early music a note stands still for its first half and then swings
just as wide; and beside slides and ornaments nothing else moves in either of them.

So the line of the performer is taken apart. The way into a note and out of it stay, only faster. What drifts and wavers
inside goes, as far as `steady` says. The fine tremble of a living voice stays. And an even vibrato is laid on it.
And a vowel is there in full voice as soon as its consonant is over: where it creeps in, it begins like falsetto and
then cracks into the chest. Trained basses have it within 3 dB after 25 ms, on high notes too.
A held note is never flat either: in a recording of a lament of about 1689 it grows by 6 to 7 dB for three quarters of
its length, and the next one begins softly again; our performer begins in full voice, keeps it and fades.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .audio import FPS


@dataclass
class School:
    steady: float = 0.85  # share of drift and wavering that is taken out of a note
    arrive: float = 0.11  # seconds after its vowel begins in which the voice is on the note, at most
    leave: float = 0.07  # seconds before its end from which it may leave it
    width: float = 0.6  # semitones the vibrato swings either way, where it is widest
    rate: float = 5.9  # turns a second
    start: float = 0.0  # seconds of a note before the vibrato begins
    share: float = 0.0  # and this share of the note besides
    grow: float = 0.2  # seconds in which it gets as wide as it gets
    least: float = 0.25  # seconds of the shortest note that has all of it
    vary: float = 0.12  # by how much the width differs from note to note; the rate by a quarter of that
    swing: float = 1.0  # dB by which the level goes with it
    swell: float = 3.0  # dB by which a held note grows to its loudest place
    over: float = 0.5  # share of that by which it rises above its level; the rest it begins under it, and the softer a
    # vowel begins, the duller it is and the harder the word is to understand
    crest: float = 0.5  # the loudest place is after this share of the note
    wane: float = 1.5  # dB by which it gives way after that
    beyond: float = 0.35  # semitones by which the way from note to note may go past either of them
    under: float = 1.2  # the same downwards where a b, d, g, v or z pulls the pitch down
    open: float = 0.02  # seconds in which a vowel comes two thirds of the way to its level after a consonant; 0: as the
    # performer has it. Out of a silence it takes half as long again


SCHOOLS = {
    "opera": School(),
    "early": School(width=0.55, rate=6.0, start=0.12, share=0.25, grow=0.35, least=0.6, swing=0.8, swell=6, crest=0.75,
                    wane=1.5, open=0.025),
    "choir": School(width=0.12, rate=5.6, start=0.25, grow=0.4, least=0.6, swing=0.3, swell=3, crest=0.6, open=0.03),
}


def of(what: str | dict | School | None, usual: School | None = None) -> School | None:
    """The name of a school, or a dict: {"like": NAME, and any of the numbers}. usual: what they change if there is no
    name."""
    if what is None or isinstance(what, School):
        return what
    if isinstance(what, str):
        what = {"like": what}
    known = {f.name for f in fields(School)} | {"like"}
    if odd := set(what) - known:
        raise ValueError(f"a school has no {', '.join(sorted(odd))}; it has {', '.join(sorted(known))}")
    if what.get("like", "opera") not in SCHOOLS:
        raise ValueError(f"no school {what['like']!r}; there are {', '.join(SCHOOLS)}")
    usual = SCHOOLS[what["like"]] if "like" in what else usual or SCHOOLS["opera"]
    return replace(usual, **{k: float(v) for k, v in what.items() if k != "like"})


def _ease(u: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    reach = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, reach, mode="edge"), k / k.sum(), "valid")


def _spans(on: np.ndarray) -> list[tuple[int, int]]:
    x = np.r_[False, on, False]
    return list(zip(np.flatnonzero(~x[:-1] & x[1:]).tolist(), np.flatnonzero(x[:-1] & ~x[1:]).tolist()))


def corridor(off: np.ndarray, note: np.ndarray, soft: np.ndarray, beyond: float, under: float) -> np.ndarray:
    """No pitch far outside the notes it lies between. The performer swoops past high notes, dips before a leap and
    flicks up at the end of a phrase. soft: vowels, m, n, l, r; other sounds may pull the pitch down further."""
    near = 2 * round(0.09 * FPS) + 1
    top = maximum_filter1d(np.where(note > 0, note, -1e3), near)
    low = minimum_filter1d(np.where(note > 0, note, 1e3), near)
    down = _blur(np.where(soft, beyond, under), 1.5)
    y = note + off
    y = np.where(y > top, top + beyond * np.tanh((y - top) / beyond), y)
    y = np.where(y < low, low - down * np.tanh((low - y) / down), y)
    return np.where(note > 0, y - note, off)


def opened(loud: np.ndarray, noise: np.ndarray, vowel: np.ndarray, hum: np.ndarray, note: np.ndarray, soon: float
           ) -> None:
    """Vowels that creep in are lifted to their level at once, and their breath goes with it. In place."""
    for a, e in _spans(vowel & (note > 0)):
        if e - a < 9 or soon <= 0:
            continue
        rest = a == 0 or note[a - 1] <= 0
        in_ = slice(a + 4, min(e, a + 16))
        full, air = np.median(loud[in_]), np.median(noise[in_] - loud[in_])
        t = np.arange(min(e - a, 14)) / FPS
        way = np.exp(-t / (1.5 * soon if rest else soon))
        i = slice(a, a + len(t))
        loud[i] = np.maximum(loud[i], full - (3 if hum[a - 1] and not rest else 14 if rest else 6) * way)
        noise[i] = np.minimum(noise[i], loud[i] + air * (1 - 0.7 * way))


def line(off: np.ndarray, loud: np.ndarray, noise: np.ndarray, note: np.ndarray, first: np.ndarray, vowel: np.ndarray,
         hum: np.ndarray, school: School, seed: int = 0, ways: dict[int, tuple[float, float]] | None = None
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """off: semitones beside the note; loud, noise: dB; note: 0 for a rest; first: where notes begin;
    vowel, hum: where a vowel is sung, or m, n, l, r. All per frame. ways: of single notes, by their place in first,
    from how many semitones beside them they are reached, and in how many seconds; instead of the performer's own."""
    s, rng = school, np.random.default_rng([seed, 7])
    off, loud, noise = corridor(off, note, vowel | hum, s.beyond, s.under), loud.copy(), noise.copy()
    n = len(off)
    for k, (a, e) in enumerate(zip(first, np.append(first[1:], n))):
        if not note[a]:
            continue
        sung = _spans(vowel[a:e])
        if not sung:
            continue
        v0, v1 = a + sung[0][0], a + sung[-1][1]  # from its first vowel to the end of its last, and of a hum after it
        while v1 < e and hum[v1]:
            v1 += 1
        long = v1 - v0
        if long < 5:
            continue
        slurred = v1 == e and e < n and note[e] > 0
        x, t = off[v0:v1], np.arange(long) / FPS
        away, come = (ways or {}).get(k, (None, s.arrive))
        come = min(come, 0.4 * long / FPS)
        go = min(s.leave if slurred or v1 < e else 0.04, 0.3 * long / FPS)
        if away is not None:  # the way is drawn, from the sounds before the vowel on
            to, x = off[v0], x.copy()
            x[t < come] = away
            off[a:v0] += (away - to) * _ease(np.arange(1, v0 - a + 1) / max(1, v0 - a))
        hold = _ease((t + 0.5 / FPS) / come) * _ease((long / FPS - t) / go)
        hold = hold * _blur((vowel | hum)[v0:v1].astype(float), 2.0)  # a consonant inside pulls the pitch down
        # where the note stands: what of its error is left, and the tremble that is quicker than any vibrato
        inside = slice(long // 4, max(long // 4 + 1, long - long // 5))
        middle = float(np.median(x[inside]))
        fine = 0.07 * np.tanh((x - _blur(x, 2.2)) / 0.07)  # and not where the voice leaps
        still = (1 - s.steady) * (0.25 * np.tanh(middle / 0.25) + np.tanh(x - fine - middle)) + fine
        # the vibrato
        seconds = long / FPS
        width = s.width * float(np.exp(s.vary * np.clip(rng.normal(), -2, 2))) * float(
            _ease(np.array((seconds / s.least - 0.55) / 0.45)))
        rate = s.rate * float(np.exp(0.25 * s.vary * np.clip(rng.normal(), -2, 2)))
        begins = s.start + s.share * seconds
        size = width * _ease((t - begins) / max(s.grow, 1e-3)) * _ease((seconds - t) / 0.06)
        knots = np.arange(0, seconds + 1 / rate, 1 / rate)
        uneven = np.interp(t, knots, np.clip(rng.normal(size=len(knots)), -2, 2))
        turn = np.cumsum(rate * np.exp(0.25 * s.vary * uneven)) / FPS
        turn -= np.interp(min(begins, seconds), t, turn)
        size = size * np.exp(0.5 * s.vary * uneven)
        off[v0:v1] = x + hold * (still + size * np.sin(2 * np.pi * turn) - x)
        # the level: its own turns go, those of the new vibrato come
        slow = _blur(loud[v0:v1], 7.0)
        full = max(1e-6, s.width)
        lift = hold * (s.steady * (slow - loud[v0:v1]) + s.swing * size / full * np.sin(2 * np.pi * turn))
        # and it grows and gives way: the longer it is held the more
        u, held = (t + 0.5 / FPS) / seconds, float(np.clip((seconds - 0.3) / 0.6, 0, 1))
        lift += held * s.swell * (_ease(u / s.crest) - 1 + s.over)
        lift -= held * s.wane * _ease((u - s.crest) / (1 - s.crest + 1e-6))
        loud[v0:v1] += lift
        noise[v0:v1] += lift
    opened(loud, noise, vowel, hum, note, s.open)
    return off, loud, noise


def lines(off: np.ndarray, loud: np.ndarray, noise: np.ndarray, note: np.ndarray, first: np.ndarray,
          vowel: np.ndarray, hum: np.ndarray, schools: list[School | None], seed: int = 0,
          ways: dict[int, tuple[float, float]] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same with a school for every note, or None for the singer's own way. A note does not change because another
    one has a different school."""
    was, out = (off, loud, noise), []
    kinds = [s for i, s in enumerate(schools) if s not in schools[:i]]
    for s in kinds:
        new = line(*was, note, first, vowel, hum, s, seed, ways) if s else was
        mine = np.repeat([x == s for x in schools], np.diff(np.append(first, len(off)))).astype(float)
        out.append((_blur(mine, 1.0) if len(kinds) > 1 else mine, new))
    return tuple(sum(w * new[k] for w, new in out) for k in range(3)) if len(out) > 1 else out[0][1]

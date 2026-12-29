"""What a singer's vowels, breath and hisses are like, against those of singers in general.

A mel picture is looked at without its overtones, so that a vowel sung high can be compared with one sung low, and only
well inside held vowels. What is seen there is then set against what singers in general do with the same vowel, as high
and as loud (vox/colour.json: averages of 40 singers, from which nobody can be known). vox/colour.py makes a card of it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from . import phones
from .audio import BANDS, FMAX, FMIN, MELS, _edges

POINTS = np.array([80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000,
                   5000, 6300, 8000, 10000, 12500, 16000], float)  # the middles of the third-octave bands
AT = np.log2(POINTS)
HZ = np.log2(BANDS)
VOWEL = np.array([p in phones.SYLLABIC for p in phones.SYMBOLS])
HISS = {"s": [k for k, p in enumerate(phones.SYMBOLS) if p[0] == "s" and p[-1] != "|"],
        "ʃ": [k for k, p in enumerate(phones.SYMBOLS) if p[0] in "ʃʂɕ" and p[-1] != "|"]}
REST = (phones.ID[phones.SIL], phones.ID[phones.BREATH])
PIECE = 600  # frames, 7 s: how much of a singer is one piece of evidence


# -- a frame without its overtones --

STEP, LOW = 0.5, 30.0  # semitones between two pitches for which the averages are kept, MIDI of the lowest


@lru_cache(1)
def _kernels() -> np.ndarray:
    """(pitches, bands, bands): averages of power over an overtone to both sides. A comb of overtones f0 apart, seen
    through a triangle that is f0 wide on both sides, always adds up to the same: no ripple is left, and two vowels on
    different notes can be compared."""
    out = []
    for midi in np.arange(LOW, 97, STEP):
        reach = np.maximum(440 * 2 ** ((midi - 69) / 12), 1.5 * WIDE)[:, None]
        k = np.maximum(0, 1 - np.abs(BANDS[None] - BANDS[:, None]) / reach) * WIDE[None]
        out.append(k / k.sum(1, keepdims=True))
    return np.stack(out).astype(np.float32)


_e = _edges(MELS, FMIN, FMAX)
WIDE = (_e[2:] - _e[:-2]) / 2  # Hz that a band stands for


def envelope(m: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """(T, 128) mel in nepers and Hz per frame -> the shape of the spectrum in dB."""
    p = np.exp(2 * np.asarray(m, np.float32))
    i = np.round((69 + 12 * np.log2(np.maximum(f0, 20) / 440) - LOW) / STEP).astype(int)
    i = np.clip(i, 0, len(_kernels()) - 1)
    out = np.empty_like(p)
    for k in np.unique(i):
        out[i == k] = p[i == k] @ _kernels()[k].T
    return 10 * np.log10(out + 1e-12)


def level(m: np.ndarray) -> np.ndarray:
    """dB of every frame as a whole."""
    return 10 * np.log10((np.exp(2 * np.asarray(m, np.float64)) * WIDE).sum(1) + 1e-12)


def first(m: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """dB of the first overtone against the second in every frame, each with the power half way to its neighbours."""
    p, reach = np.exp(2 * np.asarray(m, np.float64)) * WIDE, np.maximum(0.5 * f0, 45.0)[:, None]
    near = [np.maximum(0, 1 - np.abs(BANDS[None] - k * f0[:, None]) / reach) for k in (1, 2)]
    return 10 * np.log10((p * near[0]).sum(1) / (near[0] * WIDE).sum(1)) - 10 * np.log10(
        (p * near[1]).sum(1) / (near[1] * WIDE).sum(1))


def at(eq: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(T, POINTS), T frequencies in Hz: how high every curve is there."""
    x = np.interp(np.log2(np.maximum(f, 20)), AT, np.arange(len(AT)))
    i, k = np.minimum(x.astype(int), len(AT) - 2), np.arange(len(eq))
    return eq[k, i] * (1 - x + i) + eq[k, i + 1] * (x - i)


def beyond(u: np.ndarray, h: np.ndarray) -> np.ndarray:
    """What the curves in u, (T, POINTS + 1), leave open of the first overtone, the last of them, at heights h: that is
    what a card or a tone says of it."""
    f0 = 440 * 2 ** (h - 0.75)
    return u[:, -1] - at(u[:, :-1], f0) + at(u[:, :-1], 2 * f0)


def mean(x: np.ndarray) -> np.ndarray:
    """The average over the rows, 0 where nothing was heard."""
    on = np.isfinite(x)
    return np.where(on, x, 0).sum(0) / np.maximum(1, on.sum(0))


@lru_cache(1)
def spread() -> np.ndarray:
    """(points, bands): the curve through numbers at POINTS, a straight line between two of them."""
    return np.stack([np.interp(HZ, AT, np.eye(len(AT))[k]) for k in range(len(AT))])


@lru_cache(1)
def _narrow() -> np.ndarray:
    """(bands, points): the numbers at POINTS whose curve is nearest to a spectrum."""
    s = spread()
    return np.linalg.solve(s @ s.T + 1e-6 * np.eye(len(s)), s).T


def at_points(e: np.ndarray) -> np.ndarray:
    """(T, bands) in dB, nan where nothing can be learnt -> (T, points), likewise."""
    low = np.isnan(e)
    start = np.argmax(~low, 1)
    y = np.where(low, e[np.arange(len(e)), start][:, None], e) @ _narrow()
    return np.where(POINTS[None] < BANDS[start][:, None] * 0.98, np.nan, y)


def height(f0: np.ndarray) -> np.ndarray:
    """Octaves above C4."""
    return (69 + 12 * np.log2(np.maximum(f0, 20) / 440) - 60) / 12


# -- singers in general --

def short(x: np.ndarray, digits: int) -> list | float:
    """For a file, with so many digits."""
    return [short(y, digits) for y in x] if np.ndim(x) else float(f"{x:.{digits}g}")


@dataclass(eq=False)
class General:
    """What singers do on average with every vowel, at every height and level. Everybody counts the same in it."""
    vowels: list[str]
    way: np.ndarray  # (5 + 2 for every vowel, points): the spectrum in dB against the level of the frame
    air: np.ndarray  # the same for the breath in the tone, dB against the voice
    first: np.ndarray  # and for the first overtone, dB against the second
    sure: np.ndarray | None = None  # by point, and for the first overtone: pieces of a singer that tell as much as the
    # average of all
    hiss: dict[str, tuple[float, float]] | None = None  # s and ʃ: the middle of their power in octaves, dB over the
    # vowel beside
    heard: tuple | None = None  # heights and levels, lowest and highest; beyond them it says what it says at the end

    @staticmethod
    @cache
    def load() -> General:
        d = json.loads((Path(__file__).parent / "colour.json").read_text("utf-8"))
        return General(d["vowels"], *(np.array(d[k]) for k in ("way", "air", "first", "sure")),
                       {k: tuple(v) for k, v in d["hiss"].items()})

    @staticmethod
    def trained(d: dict) -> General:
        """What trained singers do beyond singers in general, from a part of trained.json: to be held against what
        `seen` finds."""
        return General(d["vowels"], *(np.array(d[k]) for k in ("way", "air", "first")), heard=d["heard"])

    def save(self, path: Path = Path(__file__).parent / "colour.json") -> None:
        d = dict(vowels=self.vowels, way=short(self.way, 3), air=short(self.air, 3), first=short(self.first, 3),
                 sure=short(self.sure, 2), hiss={k: short(np.array(v), 4) for k, v in self.hiss.items()})
        path.write_text(json.dumps(d, ensure_ascii=False) + "\n", "utf-8")

    @cache
    def _near(self, k: int) -> int:
        """The vowel in it that is most like the symbol k."""
        have = [phones.ID[p] for p in self.vowels]
        if k in have:
            return have.index(k)
        v = np.array(phones.VECTORS)
        return int(np.square(v[have] - v[k]).sum(1).argmin())

    def rows(self, ph: np.ndarray, h: np.ndarray, loud: np.ndarray) -> np.ndarray:
        """What a spectrum depends on: height, in three stretches, and level in 10 dB above -20; the vowel, and its
        height."""
        if self.heard:
            h, loud = (np.clip(v, *ends) for v, ends in zip((h, loud), self.heard))
        x = np.zeros((len(ph), len(self.way)))
        x[:, 0], x[:, 1], x[:, 2] = 1, np.minimum(h, 0), np.clip(h, 0, 0.75)
        x[:, 3], x[:, 4] = np.maximum(h - 0.75, 0), (loud + 20) / 10
        kinds, at = np.unique(ph, return_inverse=True)
        i = 5 + 2 * np.array([self._near(int(k)) for k in kinds], int)[at]
        x[np.arange(len(ph)), i], x[np.arange(len(ph)), i + 1] = 1, h
        return x

    def against(self, x: Seen) -> Seen:
        """What was seen, against what singers in general have there."""
        a = self.rows(x.ph, x.h, x.loud)
        return replace(x, d=x.d - a @ self.way, air=x.air - a @ self.air, first=x.first - a @ self.first)


@cache
def trained() -> dict[str, dict]:
    """What trained singers do (tone_read.py made it): "women", "tenors", "basses", see General.trained, and "chest"."""
    return json.loads((Path(__file__).parent / "trained.json").read_text("utf-8"))


# -- one singer --

@dataclass
class Seen:
    """The frames well inside held vowels: what they sing and how; and the hisses."""
    ph: np.ndarray
    h: np.ndarray  # octaves above C4
    loud: np.ndarray
    d: np.ndarray  # (frames, POINTS), dB: the spectrum against the level of the frame; nan below the voice
    air: np.ndarray  # dB of breath against the voice
    first: np.ndarray  # dB of the first overtone against the second
    part: np.ndarray  # which piece of evidence a frame belongs to
    hiss: np.ndarray  # (hisses, 3): 0 for s and 1 for ʃ, the middle of the power in octaves, dB over the vowel beside

    def __len__(self) -> int:
        return len(self.ph)

    def __add__(self, other: Seen) -> Seen:
        a, b = vars(self), dict(vars(other))
        b["part"] = b["part"] + (a["part"].max() + 1 if len(self) else 0)
        return Seen(*(np.concatenate([a[k], b[k]]) for k in a))


def held(f: dict[str, np.ndarray], n: int, near: int = 4) -> np.ndarray:
    """Which of the first n frames are well inside a sung vowel that was heard rightly."""
    q = VOWEL[f["ph"][:n]] & (f["since"][:n] > near) & (f["until"][:n] > near) & (f["voiced"][:n] > 0)
    return q & (np.asarray(f["ok"])[:n] > 0) if "ok" in f else q


def louder(h: np.ndarray, loud: np.ndarray) -> np.ndarray:
    """Which are in the louder half of what is sung within a semitone of them."""
    keep, note = np.zeros(len(h), bool), 60 + 12 * h
    for n in range(36, 90, 2):
        if (q := np.abs(note - n) <= 1).sum() >= 10:
            keep[q] |= loud[q] >= np.median(loud[q])
    return keep


def look(m: np.ndarray, f: dict[str, np.ndarray]) -> Seen:
    """The held vowels and the hisses of a picture m, (T, 128). f: ph, since, until, f0, loud, noise, voiced and perhaps
    ok, frame by frame."""
    n = min(len(m), len(f["ph"]))
    f = {k: np.asarray(v)[:n] for k, v in f.items()}
    q = held(f, n)
    f0, loud = f["f0"][q], f["loud"][q].astype(float)
    e = envelope(m[:n][q], f0) - level(m[:n][q])[:, None]
    return Seen(f["ph"][q].astype(int), height(f0), loud,
                at_points(np.where(BANDS[None] < 0.7 * f0[:, None], np.nan, e)),  # under the voice is only the room
                f["noise"][q].astype(float) - loud, first(m[:n][q], f0), np.flatnonzero(q) // PIECE, hisses(m[:n], f))


def hisses(m: np.ndarray, f: dict[str, np.ndarray]) -> np.ndarray:
    ph, loud, high = f["ph"], f["loud"], BANDS > 2000
    p = np.exp(2 * m[:, high].astype(np.float64))
    w, out = WIDE[high], []
    edge = np.flatnonzero(np.diff(np.r_[-1, ph, -1]))
    for a, c in zip(edge[:-1], edge[1:]):
        kind = next((i for i, k in enumerate(HISS.values()) if ph[a] in k), None)
        if kind is None or c - a < 5 or (beside := _beside(ph, loud, a, c)) < -60:
            continue
        s = p[a + 1:c - 1].mean(0) * w
        out.append((kind, (s * HZ[high]).sum() / s.sum(), 10 * np.log10(
            np.percentile((p[a:c, BANDS[high] > 2500] * w[BANDS[high] > 2500]).sum(1), 75) + 1e-12) - beside))
    return np.array(out).reshape(-1, 3)


def _beside(ph: np.ndarray, loud: np.ndarray, a: int, c: int) -> float:
    """How loud the vowel after frames a to c is, or else the one before."""
    v = np.flatnonzero(VOWEL[ph[c:c + 40]])
    if len(v) and c + v[0] + 9 < len(ph) and not np.isin(ph[c:c + v[0]], REST).any():
        return float(np.median(loud[c + v[0] + 3:c + v[0] + 9]))
    v = np.flatnonzero(VOWEL[ph[max(0, a - 40):a]])
    return float(np.median(loud[max(0, a - 40) + int(v[-1]) - 8:max(0, a - 40) + int(v[-1]) - 2])
                 ) if len(v) and a > 48 else -99.0


def seen(m: np.ndarray, f: dict[str, np.ndarray]) -> Seen:
    """What look finds, against singers in general."""
    return General.load().against(look(m, f))


def general(singers: list[list[Seen]]) -> General:
    """The average of singers, from what `look` finds in every clip of each of them."""
    vowels = sorted({phones.SYMBOLS[k] for x in singers for c in x for k in np.unique(c.ph)}, key=phones.ID.get)
    m = 5 + 2 * len(vowels)
    g = General(vowels, np.zeros((m, len(POINTS))), np.zeros(m), np.zeros(m), np.zeros(len(POINTS) + 1), {})
    hold = np.diag(np.r_[1e-3, [30] * 4, np.tile([30, 60], len(vowels))])
    ways, rest = [], []
    for x in singers:
        ph, h, loud, d, air, one = (np.concatenate([vars(c)[k] for c in x]) for k in (
            "ph", "h", "loud", "d", "air", "first"))
        a = g.rows(ph, h, loud)
        w = np.full((m, len(POINTS)), np.nan)
        for j in range(len(POINTS)):  # a high voice says nothing of the lowest points
            if (q := np.isfinite(d[:, j])).sum() > 100:
                w[:, j] = np.linalg.solve(a[q].T @ a[q] + hold, a[q].T @ d[q, j])
        ways.append(w)
        rest.append(np.linalg.solve(a.T @ a + hold, a.T @ np.column_stack([air, one])))
    g.way, (g.air, g.first) = np.nan_to_num(np.nanmean(ways, 0)), np.mean(rest, 0).T
    clips = [np.array([[*np.nanmean(y.d, 0), y.first.mean()] for c in x if len(c) > 40 for y in [g.against(c)]])
             for x in singers]
    clips = [c for c in clips if len(c) > 5]
    within = np.nanmean([np.nanvar(c, 0, ddof=1) for c in clips], 0)
    between = np.nanvar([np.nanmean(c, 0) for c in clips], 0) - within / np.mean([len(c) for c in clips])
    g.sure = np.clip(within / np.maximum(between, 0.1), 0.1, 10)
    for i, k in enumerate(HISS):
        rows = [np.concatenate([c.hiss for c in x]) for x in singers]
        own = [np.median(r[r[:, 0] == i], 0)[1:] for r in rows if (r[:, 0] == i).sum() > 5]
        g.hiss[k] = tuple(np.mean(own, 0))
    return g

"""Another sound in the place of one: ɛ̃ sung as æ̃, or half way to it; an r with the tip of the tongue.

    "say": {"ɛ̃": "æ̃", "ə": ["œ", 0.5], "ʁ": "tongue"}

on the left a sound as the dictionary has it, on the right what is to be sung for it, with how much of the way, 0 to 1.

A vowel is not replaced, it is moved, by the difference between the two sounds. So it stays the vowel of this singer, in
this word. The other vowel may be any that IPA can write: a letter, a tilde for a nasal one and one of these marks:
◌̝ closer ◌̞ opener ◌̟ further front ◌̠ further back ◌̈ towards the middle ◌̹ rounder ◌̜ less round. A vowel that the
voice has learnt it sings itself, leaning towards it. One that it has not learnt, as æ̃, is made from the nearest one
that it has: the two resonances that tell vowels apart are moved in the picture by as much as the two sounds differ.

Consonants are replaced before the timing is made, for a tap is shorter than a roll.

An r depends on where it stands. "ɾ/r" is a tap where an r is light and a roll where it is strong; ROLES has these
places, and {"between": "ɾ", "last": "ʁ"} says it for each. R has the ways of some schools by name. The French voices
do not make an r of the tongue out of it, their tap is nearer to an l (TAKES.md). So in French the touches of the tongue
are made afterwards, in the sound (`touched`).
"""

from __future__ import annotations

import unicodedata
from dataclasses import replace
from functools import cache
from numbers import Real

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import phones, timbre
from .audio import HOP, SR
from .score import Song

LETTERS = {p: v[:3] for p, v in phones._VOW.items() if len(p) == 1 and not v[3].replace("reduced", "")} | {
    "ɘ": (.33, .5, 0), "ɜ": (.67, .5, 0), "ɞ": (.67, .5, 1), "ɒ": (1, 1, 1), "ɶ": (1, 0, 1)}
MARKS = {"": lambda h, b, r: (h, b, r), "\u031d": lambda h, b, r: (max(0, h - .17), b, r),
         "\u031e": lambda h, b, r: (min(1, h + .17), b, r), "\u031f": lambda h, b, r: (h, max(0, b - .2), r),
         "\u0320": lambda h, b, r: (h, min(1, b + .2), r), "\u0308": lambda h, b, r: (h, (b + .5) / 2, r),
         "\u0339": lambda h, b, r: (h, b, min(1, r + .4)), "\u031c": lambda h, b, r: (h, b, max(0, r - .4))}
NASAL = "\u0303"
MOST = 20.0  # dB that a moved resonance may add or take anywhere
ROLES = dict(first="at the beginning of a word", between="between two vowels", after="between a consonant and a vowel",
             before="before a consonant", last="at the end of a word, before a rest or a consonant")
LIGHT = ("between", "after")
TONGUE = {phones.ID["ɾ"]: 1, phones.ID["r"]: 2}  # how often the tongue touches
TOUCH = (30.0, 0.045, 0.045)  # dB, seconds that a touch lasts, seconds from one to the next: as in recorded r's
R = {"tongue": "ɾ/r", "lully": "ɾ/r", "italian": "ɾ/r", "german stage": "ɾ/r", "french": "ʁ",
     "german": dict(first="ʁ", between="ʁ", after="ʁ", before="ɐ", last="ɐ")}


def _name(p: str) -> str:
    """A vowel with its marks in one order: the letter, how it is changed, nasal."""
    q = unicodedata.normalize("NFD", p)
    marks = q[1:].replace(NASAL, "", 1)
    return phones._nfc(q[0] + marks + NASAL * (NASAL in q[1:])) if q else ""


# every vowel with one mark or none that phones.SYMBOLS lacks. Kept renderings have the numbers of this list: something
# new goes to its end
MORE = {n: (*MARKS[m](*v), nasal) for m in MARKS for nasal in (0, 1) for p, v in LETTERS.items()
        if (n := _name(p + m + NASAL * nasal)) not in phones.ID}
ID = phones.ID | {p: len(phones.SYMBOLS) + i for i, p in enumerate(MORE)}
NAMES = list(ID)
VOWELS = phones.VOWELS | set(MORE)


def vowel(text: str) -> int:
    """The number of a vowel, any that can be written with a letter, one mark and a tilde."""
    if (p := phones._nfc(text)) in VOWELS or (p := _name(text)) in VOWELS:
        return ID[p]
    raise ValueError(f"{text!r} is no vowel: one letter of {' '.join(LETTERS)}, with at most one of the marks "
                     + " ".join("\u25cc" + m for m in MARKS if m) + " and a tilde")


def _r(want: str | dict) -> dict[str, str]:
    """What is sung for an r in every place."""
    want = R.get(want, want) if isinstance(want, str) else want
    if isinstance(want, str):
        light, _, strong = want.partition("/")
        want = {k: light if k in LIGHT else strong or light for k in ROLES}
    if strange := set(want) - set(ROLES):
        raise ValueError(f"an r has no place {sorted(strange)[0]!r}; there are {', '.join(ROLES)}")
    return want


RHOTIC = {"r", "ɾ", "ʁ", "ɹ"}


@cache
def _table(rows: tuple) -> tuple[dict[int, tuple[int, float]], dict[str, dict[str, str]]]:
    """Of the vowels, by number, which one they move towards and how far; of the consonants, what is sung for them in
    every place, "" for any."""
    vowels, others = {}, {}
    for p, want in rows:
        p = phones._nfc(p)
        if p not in phones.ID or p in (phones.SIL, phones.BREATH):
            raise ValueError(f"say: {p!r} is no sound of vox/phones.py")
        far = 1.0
        if isinstance(want, tuple) and len(want) == 2 and isinstance(want[1], Real):
            want, far = want
        if p in phones.VOWELS:
            if not isinstance(want, str):
                raise ValueError(f'say: {p} needs a vowel, or ["{p}", 0.5] for half of the way')
            vowels[phones.ID[p]] = vowel(want), float(far)
            continue
        if far != 1:
            raise ValueError(f"say: only a vowel can go a part of the way; {p} is a consonant")
        want = dict(want) if isinstance(want, tuple) else want
        others[p] = _r(want) if p in RHOTIC else {"": want}
        for q in others[p].values():
            if not isinstance(q, str) or q and phones._nfc(q) not in phones.ID:
                raise ValueError(f"say: {q!r} for {p} is no sound of vox/phones.py" + (
                    f", nor one of {', '.join(R)}" if p in RHOTIC else ""))
    return vowels, others


def table(say: dict | None) -> tuple[dict[int, tuple[int, float]], dict[str, dict[str, str]]]:
    """See _table. Says what is wrong with it."""
    if not isinstance(say or {}, dict):
        raise ValueError(f'say is {say!r} and has to be {{sound: what is sung for it}}')
    return _table(tuple((p, tuple(w.items()) if isinstance(w, dict) else tuple(w) if isinstance(w, list) else w)
                        for p, w in (say or {}).items()))


def role(ph: list[str], k: int, first: bool, before: str) -> str:
    """Which place the sound k of a syllable has. first: the syllable begins a word; before: the last sound of the
    syllable before it, "" after a rest."""
    core = next((i for i, p in enumerate(ph) if p in phones.SYLLABIC), len(ph))
    if k < core:
        if k == 0:
            return "first" if first or not before else "between" if before in phones.SYLLABIC else "after"
        return "after"
    return "before" if k + 1 < len(ph) else "last"


def spoken(song: Song, of: list[dict | None]) -> Song:
    """The song with its consonants as they are to be sung. of: what is asked of every syllable."""
    if not any(of):
        return song
    out, last, word = [], "", None
    for i, (y, say) in enumerate(zip(song.syllables, of)):
        here = table(say)[1]
        inside = i + 1 < len(song.syllables) and song.syllables[i + 1].word == y.word
        ph = []
        for k, p in enumerate(y.ph):
            if want := here.get(p):
                place = role(y.ph, k, y.word != word, last)
                p = want.get("before" if place == "last" and inside else place, want.get("", p))
            ph += [phones._nfc(p)] if p else []
        out.append(replace(y, ph=ph) if ph != y.ph else y)
        last, word = "" if y.breath else y.ph[-1], y.word
    return replace(song, syllables=out)


def smooth(x: np.ndarray, k: int = 7) -> np.ndarray:
    """Over k frames, so that nothing jumps where a vowel begins."""
    w = np.hanning(k + 2)[1:-1]
    return np.apply_along_axis(lambda c: np.convolve(np.pad(c, k // 2, mode="edge"), w / w.sum(), "valid"), 0, x)


def heard(ph: np.ndarray, to: np.ndarray, much: np.ndarray) -> np.ndarray:
    """The sounds as an ear that knows only phones.SYMBOLS should take them: a vowel that has gone half of the way to
    another one, or further, is that one."""
    return np.where((to >= 0) & (much >= 0.5), learnt(to), ph)


def learnt(to: np.ndarray) -> np.ndarray:
    """The vowels, by number, or the learnt ones that are nearest to them."""
    return np.array([*range(len(phones.SYMBOLS)), *nearest()])[np.maximum(to, 0)]


# The resonances of its vowels as the voice sings them, in Hz: its three tenors on five notes from D3 to A3
OWN = {"i": (298, 1970), "y": (300, 1750), "e": (448, 1700), "ɛ": (487, 1615), "æ": (594, 1508), "a": (690, 1090),
       "ɑ": (591, 1015), "ɔ": (455, 876), "o": (440, 820), "u": (350, 730), "ø": (451, 1338), "œ": (456, 1360),
       "ə": (465, 1499), "ɐ": (502, 1390), "ɛ̃": (603, 1178), "ɑ̃": (592, 909), "ɔ̃": (465, 735), "œ̃": (672, 1006)}
OWN = {phones._nfc(p): v for p, v in OWN.items()}
TOP = 3000.0  # Hz from which on everything stays: there it is the singer who is heard, not the vowel


def _smooth(v: tuple) -> np.ndarray:
    """Where the two resonances of a vowel lie by how open, how far back and how round it is, in octaves; a line through
    OWN and through the same of a bass."""
    h, b, r = v
    return np.array([8.222 + 1.423 * h - 0.364 * h * h + 0.322 * b - 0.014 * r - 0.491 * h * b,
                     10.982 - 0.593 * h - 0.964 * b - 0.289 * r + 0.648 * h * b - 0.032 * b * r])


def _resonances(v: tuple) -> np.ndarray:
    """The same, and near a vowel of OWN as that one has it."""
    rows = [(phones._VOW[p][:3], np.log2(f)) for p, f in OWN.items() if p[-1] != NASAL]
    w = np.array([np.exp(-sum((x - y) ** 2 for x, y in zip(v, q)) / (2 * 0.12 ** 2)) for q, _ in rows])
    return _smooth(v) + w @ np.array([f - _smooth(q) for q, f in rows]) / (w.sum() + 1e-3)


@cache
def nearest() -> list[int]:
    """Of every vowel in MORE the one of phones.SYMBOLS from which its resonances have the shortest way; a nasal one for
    a nasal one."""
    have = [p for p in phones._VOW if p in LETTERS or p[-1] == NASAL]
    at = np.array([_resonances(phones._VOW[p][:3]) for p in have])
    nasal = np.array([p[-1] == NASAL for p in have])
    return [phones.ID[have[int(np.argmin(((at - _resonances(v[:3])) ** 2).sum(1) + 9 * (nasal != v[3])))]]
            for v in MORE.values()]


@cache
def ways() -> np.ndarray:
    """Of every vowel in MORE how the voice gets there from the nearest one that it has learnt: the two resonances of
    that one, in octaves, and by how many octaves each has to move."""
    out = []
    for v, k in zip(MORE.values(), nearest()):
        p = phones.SYMBOLS[k]
        out.append(np.r_[np.log2(OWN[p]) if p in OWN else _resonances(phones._VOW[p][:3]),
                         _resonances(v[:3]) - _resonances(phones._VOW[p][:3])])
    return np.array(out)


def bend(m: np.ndarray, f0: np.ndarray, note: np.ndarray, to: np.ndarray, much: np.ndarray) -> np.ndarray:
    """dB to add to the picture m, (T, 128), so that the vowels which the voice has not learnt are heard. The resonances
    move and the overtones stay; so does the level, and everything over TOP."""
    new = np.flatnonzero((to >= len(phones.SYMBOLS)) & (much > 0) & (note > 0))
    out = np.zeros(m.shape)
    if not len(new):
        return out
    # a smaller throat has all of them higher
    size = np.log2(1 + 0.17 * np.clip((np.median(note[note > 0]) - 57) / 10, 0, 1))
    way = ways()[to[new] - len(phones.SYMBOLS)]
    e = timbre.envelope(m[new], f0[new])
    for i, row, w, far in zip(new, e, way, much[new]):
        a, b = w[:2] + size
        at = np.array([0, a - 1.5, a, b, max(np.log2(TOP), b + 0.4), 20])
        go = np.array([0, 0, *(far * w[2:]), 0, 0])
        out[i] = np.interp(np.interp(timbre.HZ, at + go, at), timbre.HZ, row) - row
    out = smooth(np.clip(out, -MOST, MOST))
    return out - (timbre.level(m + out / 8.686) - timbre.level(m))[:, None]


def read(text: str) -> dict:
    """ɛ̃=æ̃,ə=œ:0.5,ʁ=tongue, as it is written on a command line."""
    out: dict = {}
    for row in text.split(","):
        p, eq, want = row.strip().partition("=")
        if not (p and eq and want):
            raise ValueError(f"{row!r} is not one sound for another, as in ɛ̃=æ̃ or ə=œ:0.5")
        q, colon, far = want.partition(":")
        out[p] = [q, float(far)] if colon else q
    table(out)
    return out


def touched(y: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """The sound y, HOP samples a frame, with the touches of the tongue in every ɾ and r of ph. Below 400 Hz, where the
    voice hums on through them, they are only a quarter as deep."""
    deep, long, every = TOUCH
    g, half = np.zeros(len(y)), long / 2 * SR
    for p, n in TONGUE.items():
        on = np.flatnonzero(np.diff(np.r_[0, ph == p, 0].astype(int)))
        for a, b in on.reshape(-1, 2):
            for j in range(n):
                mid = (a + b) / 2 * HOP + (j - (n - 1) / 2) * every * SR
                t = np.arange(max(0, int(mid - half)), min(len(y), int(mid + half)))
                u = np.clip((np.abs(t - mid) / half - 0.2) / 0.8, 0, 1)
                g[t] = np.maximum(g[t], 0.5 + 0.5 * np.cos(np.pi * u))
    if not g.any():
        return y
    low = sosfiltfilt(butter(2, 400, fs=SR, output="sos"), y)
    return (low * 10 ** (-g * deep / 80) + (y - low) * 10 ** (-g * deep / 20)).astype(np.float32)

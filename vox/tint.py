"""Lay a colour over a voice: what its picture lacks against the card, laid over the sound that was made of it.

The rendering is measured as the singer was, and gets the difference, smoothly in time. So whatever the voice does by
itself, the recording beats it; and what is turned by hand comes on top of both. The performance stays as it is, and so
does the level of every vowel and voiced consonant.

The sound gets it, not the picture before the vocoder, which knows how voices are and takes some of it back: of 6 dB
less of the first overtone below C4 it left 4.7, and of a card it missed 0.7 to 2.7 dB in every third of an octave
there. Over the sound (sifted) that is 0.4 to 0.7 dB, and 1 at 16 kHz.
"""

from __future__ import annotations

import numpy as np
import torch

from . import phones, timbre
from .audio import BANDS, HOP, NFFT, SR
from .colour import Colour, Reach, chest, curve, read, told
from .timbre import HISS, HZ, REST, VOWEL, height, spread

VOICED = np.array(["voiced" in phones.has(p) for p in phones.SYMBOLS]) & ~np.isin(np.arange(len(phones.SYMBOLS)), REST)
# v, z, d and the like: above their voice they hiss or burst
NOISY = VOICED & [bool({"fricative", "affricate", "stop"} & phones.has(p)) for p in phones.SYMBOLS]
MOST = 15.0  # dB that a card may add or take anywhere
LOUD = 44.7  # dB that timbre.level finds in a sound of 0 dB; 44.6 to 44.8 for 20 singers of the sets
SOFT = 7  # frames over which a change goes from one sound to the next
SLOW = 17  # frames over which a note is heard, see steady
LEAST = 30  # frames of held vowels from which a rendering can be measured
UP = np.clip(np.log2(BANDS / 1200), 0, 1)  # what belongs to a hiss
Frames = dict[str, np.ndarray]
Whole = tuple[np.ndarray, Frames]  # the picture and the frames of a rendering


def frames(b: dict[str, torch.Tensor]) -> Frames:
    """What the voice is told, as vox.timbre wants it."""
    f = {k: b[k][0].float().cpu().numpy() for k in ("since", "until", "f0", "loud", "noise")}
    return f | dict(ph=b["ph"][0].cpu().numpy(), voiced=b["voiced" if "voiced" in b else "note"][0].cpu().numpy() > 0)


def usual_air(f: Frames) -> np.ndarray:
    """dB of breath noise that singers in general have where f sings."""
    g = timbre.General.load()
    return f["loud"] + g.rows(f["ph"], height(f["f0"]), f["loud"].astype(float)) @ g.air


def breath(card: Colour, f: Frames) -> float:
    """dB of breath to add to what the voice is told in the whole performance f, so that the tone has as much as the
    card says. The voice follows it: 1 dB more there is 0.9 dB more in the sound."""
    more = card.hand.get("breath", 0.0)
    if card.measured and card.amount and (q := timbre.held(f, len(f["ph"]))).sum() >= LEAST:
        more += card.amount * (card.usual.get("breath", 0) - float((f["noise"] - usual_air(f))[q].mean()))
    return more


def breathe(card: Colour, f: Frames, whole: Whole | None = None) -> np.ndarray:
    """The breath noise that the voice is to be told: the card's in the vowels."""
    more = breath(card, whole[1] if whole else f)
    return np.where(VOWEL[f["ph"]], np.minimum(f["noise"] + more, f["loud"]), f["noise"]) if more else f["noise"]


def gain(card: Colour, m: np.ndarray, f: Frames, whole: Whole | None = None, few: float = 0.0) -> np.ndarray:
    """(T, 128) dB to add to the picture m so that it has the colour of the card. whole: the rendering of which m is a
    part; it is measured then, not the part. few: frames of vowels in m at which half of what it lacks is given to it;
    more than 0 if the voice had the singer before its eyes, and a chance difference is not to be taken for a lack."""
    if not (card.hand or card.measured and card.amount):
        return np.zeros(m.shape)
    n = len(m)
    f = {k: np.asarray(v)[:n] for k, v in f.items()}
    ph, f0, loud, own = f["ph"], np.maximum(f["f0"], 20), f["loud"], None
    h = height(f0)
    vowel, sung = VOWEL[ph], VOICED[ph] | VOWEL[ph]
    eq, first = np.zeros((n, len(timbre.POINTS))), np.zeros(n)
    if card.measured and card.amount and len(x := timbre.seen(*(whole or (m, f)))) >= LEAST:
        own = read(x, own=True)
        (a, b), (c, d) = card.says(ph, h, loud), own.says(ph, h, loud)
        plain = curve(card.usual) - curve(own.usual)  # a voiced consonant shows the throat, not the vowel
        eq, first = (card.amount * len(x) / (len(x) + few) * v for v in (np.where(vowel[:, None], a - c, plain),
                                                                         np.where(vowel, b - d, 0)))
    if hand := card.hand:
        a, b = told(hand, hand.get("vowels", {}), hand.get("if", {}), card.heard or _middle(whole[1] if whole else f),
                    ph, h, loud)
        eq, first = eq + a, first + b
        if steps := hand.get("chest"):
            more = steps * chest(steady(f0))
            eq, first = eq + more[:, :-1], first + more[:, -1]
    eq, first = (np.where(sung, v.T, 0).T for v in (eq, first))
    out = drawn(eq, first, f0)
    low, high = (1 + (hand.get("formants", 0) + hand.get(k, 0)) / 100 for k in ("low formants", "high formants"))
    if (low, high) != (1, 1):
        out += _blur(np.where(vowel[:, None], _formants(m, f0, low, high), 0))
    return kept(out, m, f0, ph) + _hisses(card, own, m, ph)


def steady(f0: np.ndarray) -> np.ndarray:
    """The height of the note without its vibrato, which is not to be heard in the timbre. Octaves above C4."""
    return _blur(height(f0)[:, None], SLOW)[:, 0]


def drawn(eq: np.ndarray, first: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Curves at POINTS and what comes to the first overtone, frame by frame, as dB over a picture."""
    much = eq @ spread() + first[:, None] * np.clip(2 - BANDS[None] / f0[:, None], 0, 1)
    return _blur(np.clip(much, -MOST, MOST))


def kept(out: np.ndarray, m: np.ndarray, f0: np.ndarray, ph: np.ndarray, loud: np.ndarray | None = None) -> np.ndarray:
    """The same dB, but none under the voice, where there is only the room, nor over the hiss of a v; and every vowel
    and voiced consonant of m as loud as it was, or the vowels as loud as is said, in dB of audio.loudness. A consonant
    gets its level back below 1.2 kHz, where most of it is: raised as a whole, m and n of an aria for bass had 5 dB more
    above 3 kHz than they were painted with."""
    vowel, goal = VOWEL[ph], timbre.level(m)
    if loud is not None:
        goal = np.where(vowel, loud + LOUD, goal)
    voiced, noisy = (_blur(np.where(q, 1.0, 0)[:, None]) * UP for q in (VOICED[ph] & ~vowel, NOISY[ph]))
    out = out * np.clip(2 * BANDS[None] / (0.7 * f0[:, None]) - 1, 0, 1) * (1 - noisy)
    for _ in range(2):  # the first time a nasal is still 1 dB too soft
        more = np.where(vowel | VOICED[ph], timbre.level(m + out / 8.686) - goal, 0)
        out = out - _blur(more[:, None]) * (1 - voiced)
    return out


def _middle(f: Frames) -> Reach:
    """Where "if" adds nothing if no singer was measured: in the middle of what is sung."""
    q = VOWEL[f["ph"]]
    return tuple((-9e9, float(np.median(v[q])) if q.any() else 0.0, 9e9) for v in (height(f["f0"]), f["loud"]))


def sifted(y: np.ndarray, more: np.ndarray) -> np.ndarray:
    """The sound y with `more` over it, (T, 128) dB at the bands of its picture: a filter that moves with the frames."""
    window, hz = np.hanning(NFFT + 1)[:-1], np.log2(np.maximum(np.fft.rfftfreq(NFFT, 1 / SR), 20))
    to = np.stack([np.interp(hz, HZ, one) for one in np.eye(len(BANDS))])  # (128, bins)
    many = len(y) // HOP + 1
    x = np.pad(y.astype(np.float64), (NFFT // 2, NFFT))
    out, much = np.zeros((2, len(x)))
    # a frame of the picture stands half a hop later than one of this filter
    at = np.clip(np.arange(many) - 0.5, 0, len(more) - 1)
    i = np.minimum(at.astype(int), len(more) - 2)
    up = (at - i)[:, None]
    for a in range(0, many, 1000):
        k = slice(a, a + 1000)
        db = (more[i[k]] * (1 - up[k]) + more[i[k] + 1] * up[k]) @ to
        rows = np.lib.stride_tricks.sliding_window_view(x, NFFT)[:many * HOP:HOP][k] * window
        rows = np.fft.irfft(np.fft.rfft(rows) * 10 ** (db / 20), NFFT) * window
        for j, row in enumerate(rows, a):
            out[j * HOP:j * HOP + NFFT] += row
            much[j * HOP:j * HOP + NFFT] += window ** 2
    return (out / np.maximum(much, 1e-3))[NFFT // 2:NFFT // 2 + len(y)].astype(y.dtype)


def _formants(m: np.ndarray, f0: np.ndarray, low: float, high: float) -> np.ndarray:
    """dB that move the formants below 1 kHz by low, those above by high (1.03 is 3 % up), and leave the overtones where
    they are."""
    e = timbre.envelope(m, f0)
    move = np.interp(HZ, np.log2([800, 1250]), np.log2([low, high]))
    return np.stack([np.interp(HZ - move, HZ, r) for r in e]) - e


def _hisses(card: Colour, own: Colour | None, m: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """dB that put every s and ʃ where the card has them."""
    ways = {}
    for k in HISS:
        up, more = np.log2(1 + card.hand.get("s", 0) / 100), float(card.hand.get("hiss", 0))
        if own and k in card.hiss and k in own.hiss:
            up += card.amount * np.clip(np.log2(card.hiss[k]["middle"] / own.hiss[k]["middle"]), -0.7, 0.7)
            more += card.amount * np.clip(card.hiss[k]["level"] - own.hiss[k]["level"], -10, 10)
        ways[k] = up, more
    return hissed(m, ph, ways)


def hissed(m: np.ndarray, ph: np.ndarray, ways: dict[str, tuple[float, float]]) -> np.ndarray:
    """dB that move every s, or ʃ, up by so many octaves and make it so many dB louder."""
    out = np.zeros(m.shape)
    for k, (up, more) in ways.items():
        q = np.isin(ph, HISS[k])
        if q.any() and (up or more):
            x = m[q] * 8.686
            out[q] = np.stack([np.interp(HZ - up * UP, HZ, r) for r in x]) - x + more * UP
    return _blur(out, 3)


def _blur(x: np.ndarray, k: int = SOFT) -> np.ndarray:
    w = np.hanning(k + 2)[1:-1]
    return np.apply_along_axis(lambda c: np.convolve(np.pad(c, k // 2, mode="edge"), w / w.sum(), "valid"), 0, x)

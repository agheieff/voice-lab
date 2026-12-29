"""Lay a colour over a voice: what the picture lacks against the card, added to it before the vocoder.

The rendering is measured as the singer was, and gets the difference, smoothly in time. So whatever the voice does by
itself, the recording beats it; and what is turned by hand comes on top of both. The performance stays as it is, and so
does the level of every vowel.
"""

from __future__ import annotations

import numpy as np
import torch

from . import phones, timbre
from .audio import BANDS
from .colour import Colour, Reach, curve, read, told
from .timbre import HISS, HZ, REST, VOWEL, height, spread

VOICED = np.array(["voiced" in phones.has(p) for p in phones.SYMBOLS]) & ~np.isin(np.arange(len(phones.SYMBOLS)), REST)
MOST = 15.0  # dB that a card may add or take anywhere
LOUD = 44.7  # dB that timbre.level finds in a sound of 0 dB; 44.6 to 44.8 for 20 singers of the sets
SOFT = 7  # frames over which a change goes from one sound to the next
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
    eq, first = (np.where(sung, v.T, 0).T for v in (eq, first))
    out = drawn(eq, first, f0)
    low, high = (1 + (hand.get("formants", 0) + hand.get(k, 0)) / 100 for k in ("low formants", "high formants"))
    if (low, high) != (1, 1):
        out += _blur(np.where(vowel[:, None], _formants(m, f0, low, high), 0))
    return kept(out, m, f0, vowel) + _hisses(card, own, m, ph)


def drawn(eq: np.ndarray, first: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Curves at POINTS and what comes to the first overtone, frame by frame, as dB over a picture."""
    much = eq @ spread() + first[:, None] * np.clip(2 - BANDS[None] / f0[:, None], 0, 1)
    return _blur(np.clip(much, -MOST, MOST))


def kept(out: np.ndarray, m: np.ndarray, f0: np.ndarray, vowel: np.ndarray, loud: np.ndarray | None = None
         ) -> np.ndarray:
    """The same dB, but none under the voice, where there is only the room, and every vowel of m as loud as it was, or
    as loud as is said, in dB of audio.loudness."""
    out = out * np.clip(2 * BANDS[None] / (0.7 * f0[:, None]) - 1, 0, 1)
    more = timbre.level(m + out / 8.686) - (timbre.level(m) if loud is None else loud + LOUD)
    return out - _blur(np.where(vowel & (out.any(1) | (loud is not None)), more, 0)[:, None])


def _middle(f: Frames) -> Reach:
    """Where "if" adds nothing if no singer was measured: in the middle of what is sung."""
    q = VOWEL[f["ph"]]
    return tuple((-9e9, float(np.median(v[q])) if q.any() else 0.0, 9e9) for v in (height(f["f0"]), f["loud"]))


def lay(card: Colour, m: torch.Tensor, f: Frames, whole: Whole | None = None, few: float = 0.0) -> torch.Tensor:
    """The picture (1, T, 128) with the card over it."""
    more = gain(card, m[0].float().cpu().numpy(), f, whole, few) / 8.686
    return m + torch.from_numpy(more.astype(np.float32))[None].to(m.device)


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

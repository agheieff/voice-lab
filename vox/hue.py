"""What the voice is told of a card, and how it learns to go by it.

    python -m vox.hue it de fr es en ru ja ko zh vs m4      reads the cards of all singers of the sets: models/cards.npz
    python -m vox.hue anna                                  joins those of the set anna to them
    python -m vox.hue anna --to cards --name cards-anna     the same in a file of its own

A card (vox/colour.py) reaches the voice as two things. The hue: for every frame of a vowel or a voiced consonant the
spectrum that the card asks for there, in dB against singers in general with the same sound, as high and as loud, at the
third-octave points, and the first overtone. And the facts: a few numbers for all of it (FACTS). Whatever is not known
is said to be unknown. Beside the hue, and not from a card, may stand which stops and hisses are voiced.

A name says no more than words, curves and language betray by themselves, so a voice that learns with names alone does
not listen to them: it sings like the one whose song it is. Therefore half of the clips are painted over with another
card while it learns: somebody else's, one between two singers or beyond, one turned by hand. Words and curves stay, and
only the card can tell what is to be heard.

Even so a voice learns this slowly, because the colour of the whole is a small part of a picture: after 13,000 steps
half of a dial arrived. So the hue is laid over the picture as a wash (see there), whatever the voice does. The voice
learns to paint what is left when the wash is taken off a recording, and that is the same for all singers, and as loud
as the recording (voice.even). And it is only shown which numbers of the hue are known, not what they are: a voice that
saw them took a third of them back, to make up for the third of the singer's colour that it went on guessing from words
and curves.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import convolve1d

from . import phones, timbre, tint
from .audio import BANDS, NFFT, SR, mel
from .colour import IFS, RING, SLOPE, Colour, chest, curve, read, short, split
from .pack import TECH
from .paths import MODELS, need, plainly
from .rmvpe import fill
from .timbre import AT, HISS, HZ, POINTS, VOWEL, WIDE, Seen, beyond, height, spread
from .tint import MOST, SOFT, VOICED

WHOLE = Path(__file__).with_name("cards.npz")
FEW, HISSES = 100, 2  # frames of held vowels, and hisses, from which half of what a picture lacks is believed
CARD = len(POINTS) + 1  # numbers of a card for one frame; the last one is the first overtone against the second
HUES = CARD + 1  # and whether the voice sounds in a stop or a hiss
HUM = 6.0  # what stands there for yes; no is as much below 0
FACTS = {  # and by what a number is divided, so that singers are about 1 apart
    "brightness": 1.0, "ring": 3.0, "fundamental": 3.0, "breath": 3.0,
    **{f"{k} {q}": s for k in IFS for q, s in (("brightness", 1.0), ("ring", 3.0), ("fundamental", 3.0))},
    "s middle": 0.2, "s level": 3.0, "ʃ middle": 0.2, "ʃ level": 3.0,  # octaves and dB from what is usual
    "body": 2.0,  # semitones: how much higher the formants lie than on average, a smaller throat
    "lowest": 0.5, "middle": 0.5, "highest": 0.5}  # octaves above C4: where the singer was heard
NAMES, SCALE = list(FACTS), np.array(list(FACTS.values()), np.float32)
WASHED = [i for i, k in enumerate(NAMES) if k.split()[-1] in ("brightness", "ring", "fundamental")]  # the hue has them
EQ = [NAMES.index(k) for k in ("brightness", "ring", *(f"{k} {q}" for k in IFS for q in ("brightness", "ring")))]
VOWELS = np.flatnonzero(VOWEL)
SUNG = VOWEL | VOICED
EITHER = np.array(["consonant" in (h := phones.has(p)) and not {"nasal", "lateral", "trill", "tap", "approximant",
                                                               "glide"} & set(h) for p in phones.SYMBOLS])
WHICH = np.full(len(phones.SYMBOLS), 3 + len(VOWELS))  # the row of every sound in Flat.way; the last one is empty
WHICH[VOWELS] = 3 + np.arange(len(VOWELS))
KINDS = np.zeros((len(HISS), len(phones.SYMBOLS)), bool)
for _i, _k in enumerate(HISS.values()):
    KINDS[_i, _k] = True


# -- a card as arrays --

@dataclass
class Flat:
    way: np.ndarray  # (4 + vowels, CARD), dB: usual, an octave higher, 10 dB louder, what every vowel adds, nothing
    heard: np.ndarray  # (2, 3): height and level, lowest, middle and highest
    facts: np.ndarray  # as in FACTS, in units
    known: np.ndarray
    move: np.ndarray | None = None  # octaves at POINTS by which the formants are moved by hand
    chest: float = 0.0  # and steps of colour.chest

    def says(self, ph: np.ndarray, h: np.ndarray, loud: np.ndarray) -> np.ndarray:
        """(T, CARD) dB against singers in general; a voiced consonant shows the throat, not the vowel."""
        out = np.tile(self.way[0], (len(ph), 1))
        q = VOWEL[ph]
        low, middle, high = self.heard.T
        x, y = (np.clip(v[q], a, c) - b for v, a, b, c in zip((h, loud), low, middle, high))
        out[q] += x[:, None] * self.way[1] + y[:, None] / 10 * self.way[2] + self.way[WHICH[ph[q]]]
        if self.chest:
            out += self.chest * chest(h)
        if self.move is not None:
            full = usual(ph, h, loud)[:, :-1] + out[:, :-1]
            out[:, :-1] += slid(full, self.move) - full
        return np.where(SUNG[ph][:, None], out, 0)

    def towards(self, other: Flat, much: float) -> Flat:
        """On the way to another card: 0 is this one, 1 that one, and it goes on beyond."""
        way, facts = (a + much * (b - a) for a, b in ((self.way, other.way), (self.facts, other.facts)))
        return Flat(way, self.heard if much < 0.5 else other.heard, facts,
                    other.known if much == 1 else self.known * other.known,
                    other.move if self.move is None else self.move, self.chest + much * (other.chest - self.chest))

    def turned(self, hand: dict) -> Flat:
        """With dials turned by hand, as under "by hand" in a file."""
        way, facts, known = self.way.copy(), self.facts.copy(), self.known.copy()

        def more(name: str, x: float) -> None:
            facts[NAMES.index(name)] += x / FACTS[name]

        for row, name, d in ((0, "", hand), *((1 + IFS.index(k), f"{k} ", d) for k, d in hand.get("if", {}).items()),
                             *((WHICH[phones.ID[p]], None, d) for p, d in hand.get("vowels", {}).items())):
            eq = curve(d)
            way[row] += np.r_[eq, d.get("fundamental", 0)]
            if name is not None:
                for k, x in zip(("brightness", "ring", "fundamental"), (*dials(eq), d.get("fundamental", 0))):
                    more(name + k, x)
        more("breath", hand.get("breath", 0))
        if "s" in hand or "hiss" in hand:
            for k in HISS:
                more(f"{k} middle", np.log2(1 + hand.get("s", 0) / 100))
                more(f"{k} level", hand.get("hiss", 0))
                known[[NAMES.index(f"{k} {q}") for q in ("middle", "level")]] = 1
        low, high = (np.log2(1 + (hand.get("formants", 0) + hand.get(k, 0)) / 100)
                     for k in ("low formants", "high formants"))
        step = self.chest + hand.get("chest", 0)
        if step or low or high:
            known[EQ] = 0  # a curve that has moved has another brightness; the hue says which
        if not (low or high):
            return Flat(way, self.heard, facts, known, self.move, step)
        if low == high:
            more("body", 12 * low)
        else:
            known[NAMES.index("body")] = 0
        return Flat(way, self.heard, facts, known, np.interp(AT, np.log2([800, 1250]), [low, high]), step)


def anybody() -> Flat:
    """Singers in general, to begin from where nobody is named."""
    known = ~np.isin(NAMES, ("lowest", "middle", "highest"))
    return Flat(np.zeros((4 + len(VOWELS), CARD), np.float32), np.array([[-1, 0.25, 1.5], [-45, -25, -10]], np.float32),
                np.zeros(len(NAMES), np.float32), known.astype(np.float32))


def flat(c: Colour, body: float | None = None) -> Flat:
    """What a measured card says, by hand included; body: see bodies()."""
    if not c.measured:
        raise ValueError("a card without a recording has nothing to begin from; lay it over one that was measured")
    way = np.zeros((4 + len(VOWELS), CARD), np.float32)
    for row, d in ((0, c.usual), *((1 + IFS.index(k), d) for k, d in c.ifs.items()),
                   *((WHICH[phones.ID[p]], d) for p, d in c.vowels.items())):
        way[row] = c.amount * np.r_[curve(d), d.get("fundamental", 0)]
    facts = dict(breath=c.amount * c.usual.get("breath", 0)) | dict(zip(("lowest", "middle", "highest"), c.heard[0]))
    for row, name in enumerate(("", *(f"{k} " for k in IFS))):
        for k, x in zip(("brightness", "ring", "fundamental"), (*dials(way[row, :-1]), way[row, -1])):
            facts[name + k] = x
    for k, own in c.hiss.items():
        hz, level = timbre.General.load().hiss[k]
        facts[f"{k} middle"] = c.amount * (np.log2(own["middle"]) - hz)
        facts[f"{k} level"] = c.amount * (own["level"] - level)
    if body is not None:
        facts["body"] = body
    return Flat(way, np.array(c.heard, np.float32), np.array([facts.get(k, 0) for k in NAMES], np.float32) / SCALE,
                np.array([k in facts for k in NAMES], np.float32)).turned(c.hand)


@lru_cache(1)
def _dials() -> np.ndarray:
    return np.linalg.pinv(np.column_stack([np.ones(len(POINTS)), SLOPE, RING]))[1:]


def dials(eq: np.ndarray) -> np.ndarray:
    """Brightness and ring of a curve at POINTS."""
    return _dials() @ eq


@cache
def _usual() -> tuple[np.ndarray, np.ndarray]:
    g = timbre.General.load()
    near = np.array([5 + 2 * g._near(k) for k in range(len(phones.SYMBOLS))])
    return np.column_stack([g.way, g.first]).astype(np.float32), near


def usual(ph: np.ndarray, h: np.ndarray, loud: np.ndarray) -> np.ndarray:
    """(T, CARD): the spectrum against the level of the frame that singers in general have there."""
    way, near = _usual()
    x = np.column_stack([np.ones(len(h)), np.minimum(h, 0), np.clip(h, 0, 0.75), np.maximum(h - 0.75, 0),
                         (loud + 20) / 10]).astype(np.float32)
    return x @ way[:5] + way[near[ph]] + h[:, None] * way[near[ph] + 1]


def within(more: np.ndarray, h: np.ndarray) -> np.ndarray:
    """What of `more` dB, (T, CARD), is laid over a sound: nowhere more than MOST."""
    out = np.clip(more, -MOST, MOST)
    there = timbre.at(out[:, :-1], 440 * 2 ** (h - 0.75))
    out[:, -1] = np.clip(there + more[:, -1], -MOST, MOST) - there
    return out


def slid(eq: np.ndarray, octaves: float | np.ndarray) -> np.ndarray:
    """Curves at POINTS moved up by so many octaves, everywhere or point by point."""
    x = np.clip(np.interp(AT - octaves, AT, np.arange(len(AT))), 0, len(AT) - 1.001)
    i = x.astype(int)
    return eq[..., i] * (1 - x + i) + eq[..., i + 1] * (x - i)


def shade(card: Flat, f: tint.Frames, body: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the card asks for in the frames f, (T, CARD), its facts, and which of them are known. body: semitones by
    which the throat is another one still, as in Style."""
    ph, loud = f["ph"].astype(int), f["loud"].astype(np.float64)
    h = height(f["f0"]) - body / 12  # as it would be sung in the throat of the card
    return Coat(ph, h, loud, card.says(ph, h, loud), card.facts, card.known).shifted(body)


def asks(card: Flat, f: tint.Frames, body: float = 0.0) -> dict[str, torch.Tensor]:
    """What a voice is told that is to sing the frames f in the colour of a card."""
    a, facts, known = shade(card, f, body)
    told = np.zeros((len(a), HUES))  # which stops are voiced is left to the voice
    told[:, :CARD] = SUNG[f["ph"].astype(int)][:, None]
    hue = np.pad(a, ((0, 0), (0, HUES - CARD))) * told
    out = dict(hue=hue, know_hue=told, facts=(facts * known)[None], know_facts=known[None],
               wash=wash(hue[None], f["ph"][None], f["f0"][None], f["loud"][None])[0])
    return veiled({k: torch.from_numpy(v.astype(np.float32))[None] for k, v in out.items()})


def veiled(b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What a voice is told of a card, but for the values of all that the wash lays over its picture by itself."""
    hue, facts, know = (b[k].clone() for k in ("hue", "facts", "know_facts"))
    hue[..., :CARD], facts[..., WASHED], know[..., WASHED] = 0, 0, 0
    return b | dict(hue=hue, facts=facts, know_facts=know)


def lacking(asked: tuple[np.ndarray, np.ndarray, np.ndarray], m: np.ndarray, f: tint.Frames,
            whole: tint.Whole | None = None) -> np.ndarray:
    """(T, MELS) dB that the picture m still lacks of what was asked for, see shade(): no voice follows exactly.
    With this, singers came to 1.7 dB from where they were asked to be instead of 2.1, as near as one song of a singer
    is to the next; the s goes where it belongs, and the vowels are as loud as they were to be, else 1.3 dB off, since
    no wash can know how much louder it makes a picture. whole: the rendering of which m is a part, as in tint.gain."""
    n, x, ways = len(m), timbre.seen(*(whole or (m, f))), {}
    ph, f0, loud = f["ph"][:n].astype(int), np.maximum(f["f0"][:n], 20), f["loud"][:n].astype(float)
    out, (told, facts, known) = np.zeros(m.shape), asked
    if len(x) >= tint.LEAST:
        own = flat(read(x, own=True))
        d = len(x) / (len(x) + FEW) * (told[:n] - own.says(ph, height(f0), loud))
        out = tint.drawn(d[:, :-1], d[:, -1], f0)
        for i, k in enumerate(HISS):
            j, many = [NAMES.index(f"{k} {q}") for q in ("middle", "level")], (x.hiss[:, 0] == i).sum()
            if (known * own.known)[j].all():
                ways[k] = many / (many + HISSES) * np.clip(((facts - own.facts) * SCALE)[j], (-0.7, -10), (0.7, 10))
    return tint.kept(out, m, f0, ph, loud) + tint.hissed(m, ph, ways)


def wash(hue: np.ndarray, ph: np.ndarray, f0: np.ndarray, loud: np.ndarray) -> np.ndarray:
    """(B, T, MELS) nepers: what the hue, (B, T, HUES) and 0 where nothing is told, does to a picture. No frame gets
    louder by it, as far as can be said from how singers in general sound there, and that is 2 dB off; voice.even sees
    to the rest where there is a picture."""
    soft = np.hanning(SOFT + 2)[1:-1].astype(np.float32)
    u = convolve1d(hue[..., :CARD].astype(np.float32), soft / soft.sum(), axis=1, mode="nearest").reshape(-1, CARD)
    ph, f0, loud = ph.reshape(-1).astype(int), np.maximum(f0.reshape(-1), 20).astype(np.float32), loud.reshape(-1)
    s, hz = spread().astype(np.float32), BANDS[None].astype(np.float32) / f0[:, None]
    out = np.clip(u[:, :-1] @ s + u[:, -1:] * np.clip(2 - hz, 0, 1), -2 * MOST, 2 * MOST)  # a singer, and the paint
    there = np.clip(2 * hz / 0.7 - 1, 0, 1)  # under the voice is only the room
    out *= there
    power = 10 ** ((usual(ph, height(f0), loud)[:, :-1] @ s) / 10).astype(np.float32) * WIDE.astype(np.float32) * there
    more = 10 * np.log10((power * 10 ** (out / 10)).sum(1) / (power.sum(1) + 1e-20) + 1e-20)
    out -= np.where(u.any(1), more, 0)[:, None].astype(np.float32)
    return (out / 8.686).reshape(*hue.shape[:2], -1)


# -- all singers of the sets --

@cache
def _beside() -> Path:
    """Has one card of each of the sixty singers, and none of those that were read from less."""
    print(f"the singers' colours come from vox/{WHOLE.name}, since {MODELS} has no {WHOLE.name} of its own")
    return WHOLE


class Palette:
    """The cards of all singers: of each a whole one, and more that were read from less, to know how far off such
    readings are."""

    def __init__(self, d: dict[str, np.ndarray]) -> None:
        self.names = [str(s) for s in d["names"]]
        self.way, self.heard, self.facts, self.known = (d[k].astype(np.float32) for k in (
            "way", "heard", "facts", "known"))  # (singers, cards, ...)
        self.shape = d["shape"].astype(np.float32)  # (2, points of X): what a hiss looks like around its middle
        self.others = np.arange(len(self.names))  # singers in whose colour somebody else may be painted

    @staticmethod
    def load(name: str = "cards") -> Palette:
        """A file of data/models; without cards.npz there, the one beside this code."""
        file = MODELS / f"{name}.npz"
        return Palette.at(_beside() if name == "cards" and not file.exists() else need(file))

    @staticmethod
    def at(file: Path) -> Palette:
        with np.load(file) as d:
            return Palette(dict(d))

    @staticmethod
    def of_voice(meta: dict) -> Palette:
        """The cards that a voice learnt with."""
        return Palette.load(meta.get("cards") or "cards")

    def save(self, name: str) -> None:
        np.savez_compressed(MODELS / f"{name}.npz", names=np.array(self.names), shape=self.shape,
                            **{k: getattr(self, k).astype(np.float16) for k in ("way", "heard", "facts", "known")})

    def joined(self, new: Palette) -> Palette:
        """With the singers of `new`, who take the place of others of the same name. The file beside this code has one
        card of each singer: it stands there as often as the others have cards."""
        keep = [i for i, s in enumerate(self.names) if s not in new.names]
        many = np.arange(max(self.way.shape[1], new.way.shape[1]))
        return Palette(dict(names=[self.names[i] for i in keep] + new.names, shape=self.shape) | {
            k: np.concatenate([v[:, many % v.shape[1]] for v in (getattr(self, k)[keep], getattr(new, k))])
            for k in ("way", "heard", "facts", "known")})

    def of(self, singers: list[str], strangers: list[str]) -> Palette:
        """In the order in which a voice knows the singers. Nobody is painted in the colour of strangers."""
        if missing := [s for s in singers if s not in self.names]:
            raise ValueError(f"no card of {', '.join(missing)}; python -m vox.hue reads them")
        i = [self.names.index(s) for s in singers]
        self.names = singers
        self.way, self.heard, self.facts, self.known = (v[i] for v in (self.way, self.heard, self.facts, self.known))
        self.others = np.array([k for k, s in enumerate(singers) if s not in strangers])
        return self

    def card(self, singer: int, k: int = 0) -> Flat:
        return Flat(self.way[singer, k], self.heard[singer, k], self.facts[singer, k], self.known[singer, k])

    def colour(self, name: str) -> Colour:
        """The whole card of a singer, as a file has it."""
        if name not in self.names:
            raise ValueError(f"no card of {name!r}: neither a file .json, nor one of {', '.join(self.names)}")
        f, general = self.card(self.names.index(name)), timbre.General.load().hiss
        facts = {k: float(v) for k, v, there in zip(NAMES, f.facts * SCALE, f.known) if there}

        def part(row: np.ndarray, **more: float) -> dict:
            return short(split(row[:-1].astype(float)) | dict(fundamental=float(row[-1])) | more)

        return Colour(name, "one of the singers the voices learnt from", 1.0,
                      part(f.way[0], breath=facts.get("breath", 0.0)),
                      {phones.SYMBOLS[p]: d for p, row in zip(VOWELS, f.way[3:]) if (d := part(row))},
                      {k: d for k, row in zip(IFS, f.way[1:]) if (d := part(row))},
                      {k: dict(middle=round(float(2 ** (general[k][0] + facts[f"{k} middle"])), -1),
                               level=round(float(general[k][1] + facts[f"{k} level"]), 1))
                       for k in HISS if f"{k} middle" in facts}, tuple(tuple(v) for v in f.heard.tolist()))

    def mixed(self, mix: dict[str, float]) -> Flat:
        """The card of a singer, or one between several, each with so much weight."""
        if missing := [s for s in mix if s not in self.names]:
            raise ValueError(f"no card of {', '.join(missing)}")
        cards, w = [self.card(self.names.index(s)) for s in mix], np.array(list(mix.values())) / sum(mix.values())
        way, heard, facts = (sum(x * getattr(c, k) for x, c in zip(w, cards)) for k in ("way", "heard", "facts"))
        return Flat(way, heard, facts, np.min([c.known for c in cards], 0))


X = np.arange(-2.5, 1.51, 0.125)  # octaves around the middle of a hiss
ARRIVES = {"s": (0.8, 1.1), "ʃ": (0.9, 1.1)}  # what hiss_gain moves the middle and the level of a hiss by, of 1 asked:
# single ones lie beside the singer's average, for which it is made; 399 of them moved by 0.72 and 1.08, 0.89 and 1.10


def hiss_gain(shape: np.ndarray, before: tuple[float, float], after: tuple[float, float], hz: np.ndarray
              ) -> np.ndarray:
    """dB at log2 frequencies hz that turn a hiss into another one; each is (middle in octaves, level in dB)."""
    def there(middle: float) -> np.ndarray:
        return np.interp(hz - middle, X, shape)
    up = np.clip(hz - np.log2(1200), 0, 1)
    return up * np.clip(there(after[0]) - there(before[0]) + after[1] - before[1], -MOST, MOST)


# -- clips in other colours --

BINS = np.fft.rfftfreq(NFFT, 1 / SR)
STEP = NFFT // 2


@lru_cache(4)
def _to_bins(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    hz = np.log2(np.maximum(BINS, 20))
    to = np.stack([np.interp(hz, AT, np.eye(len(AT))[k]) for k in range(len(AT))])
    return torch.from_numpy(to).float().to(device), torch.from_numpy(BINS).float().to(device)


def lay(w: torch.Tensor, more: torch.Tensor, f0: torch.Tensor, hiss: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """A row of sound with `more` dB, (T, CARD), over it, and every frame as loud as it was. hiss: (2, bins) dB for the
    s and the ʃ, on: (2, T) where they are."""
    dev, n, soft = str(w.device), len(w), torch.hann_window(SOFT + 1, periodic=True, device=w.device)[1:]

    def pairs(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """(T, m), softened over time -> at the middles of the pieces of the spectrum, every two frames."""
        x = F.conv1d(F.pad(x.T[:, None], (len(k) // 2, len(k) // 2), mode="replicate"), (k / k.sum())[None, None])
        x = F.pad(x[:, 0], (1, 1), mode="replicate")
        return (0.5 * (x[:, 0::2] + x[:, 1::2])).T

    to, hz = _to_bins(dev)
    window = torch.hann_window(NFFT, device=w.device).sqrt()
    rows = F.pad(w, (STEP, STEP + -n % STEP)).unfold(0, NFFT, STEP)
    more, f, on = pairs(more, soft), pairs(f0[:, None], soft), pairs(on.T, soft[2:-2])
    out = torch.zeros((len(rows) + 1) * STEP, device=w.device)
    for i in range(0, len(rows), 32):  # so few that they stay in the cache of a processor
        s, u, v, k = torch.fft.rfft(rows[i:i + 32] * window), more[i:i + 32], f[i:i + 32], on[i:i + 32]
        db = (u[:, :-1] @ to).add_(u[:, -1:] * (2 - hz / v).clamp_(0, 1)).clamp_(-MOST, MOST)
        db = db.mul_((2 * hz / (0.7 * v) - 1).clamp_(0, 1)).add_(k @ hiss)  # under the voice is only the room
        y = s * db.mul_(np.log(10) / 20).exp_()
        was, now = (torch.linalg.vector_norm(q, dim=1) for q in (s, y))
        much = (was / (now + 1e-6)).clamp(0.1, 10)
        much = torch.where(k.sum(1) > 0.3, 1.0, much)  # how loud a hiss is belongs to its colour
        r = torch.fft.irfft(y * much[:, None], NFFT) * window
        at = i * STEP
        out[at:at + len(r) * STEP] += r[:, :STEP].flatten()
        out[at + STEP:at + STEP + len(r) * STEP] += r[:, STEP:].flatten()
    return out[STEP:STEP + n]


@dataclass
class Coat:
    """What a clip looks like now: the card that is told, what it says of every frame, and what was laid over it."""
    ph: np.ndarray
    h: np.ndarray
    loud: np.ndarray
    hue: np.ndarray
    facts: np.ndarray
    known: np.ndarray
    more: np.ndarray | None = None
    hiss: np.ndarray | None = None

    def shifted(self, by: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Hue, facts and which of them are known, once the picture is analysed as of a body by semitones smaller."""
        facts, known = self.facts.copy(), self.known.copy()
        if not by:
            return self.hue, facts, known
        o = by / 12
        was, now = (usual(self.ph, h, self.loud) for h in (self.h, self.h + o))
        there = np.column_stack([slid((was + self.hue)[:, :-1], o) - now[:, :-1],
                                 self.hue[:, -1] + beyond(was, self.h) - beyond(now, self.h + o)])
        for k, v in {"body": by, "s middle": o, "ʃ middle": o, "lowest": o, "middle": o, "highest": o}.items():
            facts[NAMES.index(k)] += v / FACTS[k]
        known[EQ] = 0  # a curve that has moved has another brightness; the hue says which
        return np.where(SUNG[self.ph][:, None], there, 0).astype(np.float32), facts, known


def bumps(rng: np.random.Generator, size: float) -> np.ndarray:
    """A smooth random curve at POINTS, about `size` dB."""
    k = int(rng.integers(4, 10))
    return np.interp(np.linspace(0, k - 1, len(POINTS)), np.arange(k), size * rng.normal(size=k))


def twisted(a: Flat, rng: np.random.Generator) -> Flat:
    """A card of which some dials are turned at random."""
    way, facts, known, move = a.way.copy(), a.facts.copy(), a.known.copy(), None
    pick = rng.random(6) < 0.45
    b, r, one = (float(rng.normal()) * s for s in (1.3, 5.0, 5.0))
    eq = pick[0] * b * SLOPE + pick[1] * r * RING + pick[2] * bumps(rng, 2.0)
    way[0] += np.r_[eq, pick[3] * one]
    if pick[4]:  # a single vowel, or how it goes with height or level
        row = int(rng.choice([1, 2, *range(3, 3 + len(VOWELS))]))
        way[row] += np.r_[rng.normal() * SLOPE + 4 * rng.normal() * RING, 3 * rng.normal()]
    for row, name in enumerate(("", *(f"{k} " for k in IFS))):
        for k, v in zip(("brightness", "ring", "fundamental"), (*dials(way[row, :-1]), way[row, -1])):
            facts[NAMES.index(name + k)] = v / FACTS[name + k]
    if pick[5]:
        o = float(np.clip(rng.normal(0, 0.09), -0.25, 0.25))
        move = np.full(len(POINTS), o)
        facts[NAMES.index("body")] += 12 * o / FACTS["body"]
        known[EQ] = 0
    return Flat(way, a.heard, facts, known, move)


def coat(b: dict[str, np.ndarray], singer: int, cards: Palette, rng: np.random.Generator, over: bool) -> Coat:
    """The card of a clip, the singer's or, over, another one. b: ph, f0 and loud of the row.

    What is told is exactly what is painted, else the voice learns to believe any card only in part. When a paint of
    15 dB at most was told as if there were no limit, it soon undid a third of all it was told, and added as much of the
    singer it took the words and curves to be from. Cards read from a few seconds, 3 dB off, are not told either: how
    much of such a reading to believe is for whoever reads it to say."""
    ph, h, loud = b["ph"].astype(int), height(b["f0"]).astype(np.float32), b["loud"].astype(np.float32)
    own = cards.card(singer)
    if not over:
        return Coat(ph, h, loud, own.says(ph, h, loud), own.facts, own.known)
    lot, other = rng.random(), cards.card(int(rng.choice(cards.others)))
    if lot < 0.45:  # somebody else's
        there = other
    elif lot < 0.7:  # on the way to somebody else, or beyond
        there = own.towards(other, float(rng.uniform(0.2, 1.6)))
    else:  # turned by hand
        there = twisted(own if lot < 0.85 else other, rng)
    was, goal, facts, known = own.says(ph, h, loud), there.says(ph, h, loud), there.facts.copy(), there.known.copy()
    more = within(goal - was, h)
    if np.abs(was + more - goal).mean() > 0.5:
        known[EQ] = 0  # these numbers are of the card, not of what became of it
    if lot < 0.7:
        known[NAMES.index("body")] = 0  # formants came along only as far as a curve can bring them
    known[NAMES.index("breath")] = 0  # that is still the singer's
    hiss = np.zeros((2, len(BINS)), np.float32)
    g, hz = timbre.General.load().hiss, np.log2(np.maximum(BINS, 20))
    for i, k in enumerate(HISS):
        j = [NAMES.index(f"{k} middle"), NAMES.index(f"{k} level")]
        if min(own.known[j].min(), there.known[j].min(), known[j].min()) > 0:
            u, v = (g[k] + np.clip(c.facts[j] * SCALE[j], (-0.7, -10), (0.7, 10)) for c in (own, there))
            hiss[i] = hiss_gain(cards.shape[i], u, v, hz)
            facts[j] = own.facts[j] + ARRIVES[k] * (v - u) / SCALE[j]
        else:
            known[j] = 0
    return Coat(ph, h, loud, was + more, facts, known, more, hiss)


def paint(w: torch.Tensor, coats: list[Coat], f0: torch.Tensor) -> torch.Tensor:
    """The rows of sound, those with something to lay over them in their new colour."""
    out = w.clone()
    for i, c in enumerate(coats):
        if c.more is not None:
            on = torch.from_numpy(KINDS[:, c.ph].astype(np.float32)).to(w.device)
            out[i] = lay(w[i], torch.from_numpy(c.more).float().to(w.device), f0[i], torch.from_numpy(c.hiss).to(
                w.device), on)
    return out


def tell(coats: list[Coat], by: np.ndarray, known: np.ndarray, rng: np.random.Generator, voiced: np.ndarray,
         hums: np.ndarray) -> dict[str, torch.Tensor]:
    """What the voice is told of the coats: hue (B, T, HUES), facts (B, 1, FACTS), and flags for both. by: semitones of
    another body. known: (B,) whether a row is told of its card. Now and then some of the facts are left out. voiced:
    (B, T), and hums: (B,) whether a row is told where."""
    n, t = len(coats), len(coats[0].ph)
    hue, facts = np.zeros((2, n, t, HUES), np.float32), np.zeros((2, n, 1, len(NAMES)), np.float32)
    for i, c in enumerate(coats):
        hue[1, i, :, -1] = hums[i] * EITHER[c.ph]
        hue[0, i, :, -1] = hue[1, i, :, -1] * np.where(voiced[i], HUM, -HUM)
        if not known[i]:
            continue
        a, b, k = c.shifted(float(by[i]))
        k = k * (rng.random(len(k)) > (0.0 if rng.random() > 0.6 else rng.uniform(0, 0.8)))
        hue[1, i, :, :-1] = SUNG[c.ph][:, None]
        hue[0, i, :, :-1], facts[0, i], facts[1, i] = a * hue[1, i, :, :-1], b * k, k
    return {k: torch.from_numpy(v) for k, v in zip(("hue", "know_hue", "facts", "know_facts"), (*hue, *facts))}


# -- reading the cards of all singers --

SPECIAL = sum(1 << TECH.index(k) for k in ("falsetto", "breathy", "pharyngeal"))
UNTOLD = ("belt",)  # techniques of VocalSet for which there is no flag


def bodies(cards: list[Colour]) -> list[float]:
    """By how many semitones the formants of each singer lie higher than those of singers in general at C4: the move
    that brings their average vowels nearest to the singer's, whatever the brightness and the ring."""
    vowels = [phones.ID[p] for p in "aeiou"]
    ph, inside = np.array(vowels), (POINTS > 240) & (POINTS < 4600)
    a = np.column_stack([np.ones(inside.sum()), SLOPE[inside], RING[inside]])
    off = np.eye(inside.sum()) - a @ np.linalg.pinv(a)  # takes level, brightness and ring out
    out, moves = [], np.arange(-6, 6.01, 0.25)
    for c in cards:
        h, loud = (np.full(len(ph), c.heard[i][1]) for i in (0, 1))
        own = usual(ph, h, loud)[:, :-1] + flat(c).says(ph, h, loud)[:, :-1]
        general = usual(ph, 0 * h, loud)[:, :-1]
        far = np.array([np.square((own - slid(general, m / 12))[:, inside] @ off).sum() for m in moves])
        i = int(np.clip(far.argmin(), 1, len(moves) - 2))
        p, q, r = far[i - 1:i + 2]
        out.append(float(moves[i] + 0.25 * np.clip(0.5 * (p - r) / (p - 2 * q + r + 1e-9), -1, 1)))
    return out


def thin(x: Seen, rng: np.random.Generator, most: int = 400) -> Seen:
    """No more than so many frames of a clip: neighbours say the same."""
    k = np.sort(rng.permutation(len(x))[:most])
    return dataclasses.replace(x, **{q: v[k] for q, v in vars(x).items() if q != "hiss"})


def join(xs: list[Seen]) -> Seen:
    part = np.concatenate([np.full(len(x), i) for i, x in enumerate(xs)])
    return Seen(**{k: part if k == "part" else np.concatenate([vars(x)[k] for x in xs]) for k in vars(xs[0])})


def around(m: np.ndarray, ph: np.ndarray) -> list[np.ndarray]:
    """Of every hiss of the picture its spectrum in dB around its middle, at X."""
    out, edge, high = [[], []], np.flatnonzero(np.diff(np.r_[-1, ph, -1])), HZ > np.log2(2000)
    for a, c in zip(edge[:-1], edge[1:]):
        kind = np.flatnonzero(KINDS[:, ph[a]])
        if len(kind) and c - a >= 5:
            e = 10 * np.log10(np.exp(2 * m[a + 1:c - 1].astype(np.float64)).mean(0) + 1e-12)
            p = 10 ** (e[high] / 10) * timbre.WIDE[high]
            out[kind[0]].append(np.interp((p * HZ[high]).sum() / p.sum() + X, HZ, e - 10 * np.log10(p.sum())))
    return out


def gather(names: list[str], minutes: float, cards: int, seed: int = 0) -> Palette:
    """Reads the cards of all singers, each from up to so many minutes spread over all they sang plainly: what a
    technique does to a voice is told beside the card, and is not the singer's."""
    from .data import Timeline
    tl, rng = Timeline(names), np.random.default_rng(seed)
    by, whole, rest, shapes, t0 = defaultdict(list), [], [], [[], []], time.time()
    for c in tl.clips:
        if c["n"] > 150 and not any(k in c["id"] for k in UNTOLD):
            by[c["singer"]].append(c)
    for s in tl.singers:
        clips, seen, songs, left = by[s], [], [], minutes * 60 * SR / 512
        for i in rng.permutation(len(clips)):
            c = clips[i]
            n = min(c["n"], 2600)
            f = {k: tl.f[k][c["at"]:c["at"] + n] for k in ("ph", "since", "until", "f0", "loud", "noise", "voiced",
                                                          "ok", "tech")}
            m = mel(torch.from_numpy(tl.wave(c["at"], n).astype(np.float32) / 32768)[None])[0].numpy()
            f |= dict(ph=f["ph"].astype(int), f0=fill(f["f0"]),
                      ok=(f["ok"] > 0) & (f.pop("tech").astype(int) & SPECIAL == 0))
            x = timbre.look(m, f)
            if len(x) >= 30:
                seen.append(thin(timbre.General.load().against(x), rng))
                songs.append(c["song"] + c["id"].rpartition("/")[0])
                for k, v in enumerate(around(m, f["ph"])):
                    shapes[k] += v[:2]
            left -= n
            if left < 0:
                break
        if not seen:
            raise ValueError(f"too little is sung on held vowels by {s} to read a card from it")
        rows = [read(join(seen), s)]
        for k in range(cards):
            most, first = int(np.exp(rng.uniform(0, np.log(40)))), int(rng.integers(len(seen)))
            near = [i for i in range(len(seen)) if songs[i] == songs[first]] if k % 3 == 0 else range(len(seen))
            pick = {first, *rng.permutation(near)[:most].tolist()}
            rows.append(read(join([seen[i] for i in pick]), s))
        whole.append(rows[0])
        rest.append(rows)
        print(f"{s}: {len(seen)} clips, {time.time() - t0:.0f} s; {str(rows[0]).splitlines()[0]}", flush=True)
    b = bodies(whole)
    flats = [[flat(c, x) for c in rows] for rows, x in zip(rest, b)]
    d = {k: np.stack([np.stack([getattr(c, k) for c in rows]) for rows in flats]) for k in (
        "way", "heard", "facts", "known")}
    return Palette(d | dict(names=np.array(tl.singers), shape=np.stack([np.mean(v, 0) for v in shapes])))


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("sets", nargs="+")
    a.add_argument("--minutes", type=float, default=15, help="of every singer")
    a.add_argument("--cards", type=int, default=31, help="of every singer, beside the whole one")
    a.add_argument("--to", default="", help="add them to the cards of this file, which itself stays as it is")
    a.add_argument("--name", default="cards")
    o = a.parse_args()
    p = gather(o.sets, o.minutes, o.cards)
    if o.to or o.name == "cards":  # which --colour VS-f8 reads: nobody is lost there
        p = Palette.load(o.to or "cards").joined(p)
    p.save(o.name)
    print(f"{len(p.names)} singers, {p.way.shape[1]} cards each")


if __name__ == "__main__":
    main()

"""What became of a recording: the same singing off a disc of 1916 or 1926, out of a film of the thirties, from a tape,
through a telephone or out of a church, and what is left of it when somebody has taken the orchestra away.

    python -m vox.wear RECORDING disc OUT.wav          as if off a disc; also horn, film, tape, phone, home, hall
    python -m vox.wear RECORDING NUMBERS.json OUT.wav  as if off the disc whose numbers vox.like_medium has read

A Medium says it in numbers with units: how far it reaches, its colour, noise, crackle and hum, how much it bends what
is loud, how uneven its motor is. Written by hand:

    of("disc")                                  what is usual for a disc
    of({"like": "disc", "top": 5200, "noise": {"100": -52, "1000": -61, "5000": -58}})

read from a recording (vox/like_medium.py), or drawn at random: the recordings the voice learns from are clean and dry,
those that somebody wants to mend are not, so in part of the training it hears its singers through a medium of KINDS,
every row through another one, a little wider than the real recordings that were laid beside them (OLD.md has numbers).

The steps follow the history of a recording: the room, the horn or the microphone, the engineer's hand on the level, a
groove or a film that bends what is loud, the noise of its surface, an uneven motor, whoever copied it, and what was
done later to be rid of the noise. On a processor the rows go one after the other, and every row in pieces that stay in
the cache: with all threads at work the time goes into moving memory. Everything keeps its place in time to a few
milliseconds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import hall
from .audio import SR, load, save
from .paths import DATA, plainly

N, STEP = 2048, 1024  # samples: frames of 46 ms, half over each other
PIECE, PART = 64, 65536  # frames at a time, samples at a time: what stays in the cache of a processor
LAG = 1024  # samples: the delay of the filters, taken back at once
LOUD = 0.1  # rms of the loud parts inside this module
NONE = -200.0  # dB: not there
AT = 25 * 2 ** (torch.arange(58) / 6)  # Hz, 25 to 18100: where a curve is said
ROOMS, MANY = DATA / "rooms.npy", 600

Number = float | Tensor
Curve = float | dict[str, float] | Tensor
Range = tuple[float, float]


@dataclass
class Medium:
    """What a recording has gone through. Levels are dB against its loud parts, as they are heard in the end; noise is
    that in a band of one hertz. A curve is {Hz: dB}. For many rows at once numbers are (n, 1), curves (n, len(AT))."""

    low: Number = 0.0  # Hz, where the bass is 3 dB down, and dB an octave below that
    low_steep: Number = 18.0
    top: Number = 22050.0  # Hz, where the treble is 3 dB down, and dB an octave above that
    top_steep: Number = 36.0
    early: Number = 0.0  # 1: it ended there before the groove was cut, and what the groove adds goes beyond it
    tone: Curve = 0.0  # what horn, microphone and equaliser do between the two ends
    horn: Number = 1.0  # times this tone: what there was of it when the groove was cut, before somebody evened it out
    emphasis: Number = 0.0  # dB an octave above 600 Hz that is cut stronger and played back weaker
    ride: Number = 0.0  # share of the difference between soft and loud that the engineer took away
    bend: Number = 0.0  # % of overtones that a pure tone gets, as loud as the loud parts
    line: Number = 0.0  # 1: over a telephone line of eight bits
    turn: Number = 78.0  # turns in a minute
    begin: Number = 0.0  # where in its turn it begins, 0 to 1
    wow: Number = 0.0  # %, rms, by which the speed goes up and down with every turn
    drift: Number = 0.0  # the same in eight seconds
    noise: Curve = NONE  # dB in one hertz
    swish: Number = 0.0  # dB between the loudest and the softest noise of a turn
    follow: Number = NONE  # dB in one hertz against the sound of the moment: noise that comes and goes with it
    clicks: Number = 0.0  # in a second, and the peak of the middle one in dB
    click: Number = -12.0
    hum: Number = NONE  # dB, and Hz of the mains
    mains: Number = 50.0
    cut: Number = 22050.0  # Hz, above which whoever copied it left nothing, not even noise; dB an octave
    cut_steep: Number = 200.0
    room: Number = NONE  # dB of a room against the singer, and seconds until it has lost 60 dB
    seconds: Number = 1.0
    hushed: Number = 0.0  # dB by which somebody took the noise down later
    coded: Number = 0.0  # dB between the sound and the errors of a sparing coder at 2 kHz; 0: none
    band: Number = NONE  # dB of the music round the singer against the singer
    apart: Number = 0.0  # 1: it was taken away again
    blunt: Number = 0.0  # dB, how far above the noise, or the music, singing is still half taken for it
    wrong: Number = 0.0  # dB, rms, by which whoever judges that errs, over words, sounds and single cells
    deaf: Number = 0.0  # dB more where nothing of the singer stands out: of an s or a t all that is weak goes
    level: Number = 0.0  # dB louder in the end
    mono: Number = 0.0  # 1: both sides are the same

    def rows(self, n: int, device: torch.device) -> Medium:
        """The same for n rows: tensors."""
        def tensor(name: str) -> Tensor:
            v = getattr(self, name)
            if isinstance(v, dict):
                v = np.interp(np.log2(AT.numpy()), *zip(*sorted((math.log2(float(k)), float(x)) for k, x in v.items())))
            v = torch.as_tensor(v, dtype=torch.float32, device=device)
            v = v if v.dim() == 2 else v.reshape(1, -1)
            return v.expand(n, len(AT) if name in ("tone", "noise") else 1)

        return Medium(*(tensor(f.name) for f in fields(self)))

    def some(self, which: slice | Tensor) -> Medium:
        return Medium(*(getattr(self, f.name)[which] for f in fields(self)))


@dataclass(frozen=True)
class Kind:
    """Between which numbers the media of one sort lie, and how often they have what not all of them have."""

    often: float
    low: Range
    low_steep: Range
    top: Range
    top_steep: Range
    early: float
    noise: tuple[float, ...]  # at NOISE_AT
    louder: Range  # dB, how the noise of one of them differs from that
    uneven: float  # dB, how uneven its tone is
    rings: Range = (-2.0, 7.0)  # dB, two resonances
    ride: Range = (0.0, 0.3)
    bend: Range = (0.25, 27.0)
    wow: Range = (0.0, 0.0)
    turn: float = 78.0
    follow: Range = (-88.0, -55.0)
    swish: Range = (0.0, 0.0)
    crackles: float = 0.0  # how often there are clicks
    clicks: Range = (1.0, 1.0)
    click: Range = (-22.0, -2.0)
    hum: float = 0.1
    echo: float = 0.3
    room: Range = (-26.0, -6.0)
    seconds: Range = (0.2, 1.2)
    line: float = 0.0
    mono: float = 1.0


NOISE_AT = (50, 110, 300, 800, 2000, 4000, 8000, 16000)  # Hz
KINDS = dict(
    # sung into a horn, before 1925
    horn=Kind(1.0, (180, 420), (18, 42), (2600, 6000), (18, 54), 0.7,
              (-50, -62, -66, -68, -68, -68, -69, -69), (-8, 14), 7.0, rings=(0.0, 12.0), bend=(0.4, 25.0),
              wow=(0.0, 0.25), swish=(0.0, 7.0), crackles=0.6, clicks=(0.3, 400.0), click=(-26.0, 3.0), echo=0.1),
    # shellac and microphone, from 1925 on
    disc=Kind(3.0, (35, 250), (12, 36), (3000, 7500), (24, 96), 0.7,
              (-52, -63, -64, -63, -60, -60, -60, -60), (-12, 6), 3.5, wow=(0.0, 0.2), swish=(0.0, 7.0), crackles=0.6,
              clicks=(0.3, 3000.0), click=(-26.0, 6.0)),
    # the sound beside the picture, in the thirties
    film=Kind(2.0, (50, 200), (12, 36), (3000, 9000), (18, 72), 0.5,
              (-65, -55, -65, -73, -78, -84, -96, -106), (-5, 17), 4.0, follow=(-98.0, -68.0), wow=(0.0, 0.15),
              crackles=0.6, clicks=(0.1, 10.0), hum=0.3, echo=0.5),
    # tape and long-playing record, in the fifties
    tape=Kind(1.5, (20, 80), (6, 24), (7000, 18000), (12, 48), 0.5,
              (-56, -60, -70, -78, -86, -90, -91, -92), (-6, 14), 3.0, rings=(-2.0, 4.0), ride=(0.0, 0.2),
              bend=(0.03, 10.0), wow=(0.0, 0.1), turn=100 / 3, follow=(-103.0, -73.0), swish=(0.0, 5.0), crackles=0.5,
              clicks=(0.05, 4.0), echo=0.6, seconds=(0.3, 2.2), mono=0.0),
    phone=Kind(0.8, (180, 400), (18, 54), (2800, 3700), (48, 144), 0.0,
               (-70, -70, -68, -68, -68, -70, -90, -100), (-10, 14), 4.0, rings=(-2.0, 9.0), ride=(0.0, 0.5),
               bend=(0.03, 21.0), follow=(-93.0, -63.0), echo=0.6, seconds=(0.2, 0.7), line=0.6),
    # a cheap microphone in a room
    home=Kind(1.2, (60, 250), (6, 24), (5000, 17000), (12, 48), 0.3,
              (-52, -64, -74, -80, -84, -86, -88, -90), (-10, 14), 5.0, rings=(-2.0, 9.0), bend=(0.03, 10.0),
              follow=(-113.0, -83.0), hum=0.2, echo=0.9, room=(-18.0, 0.0), seconds=(0.2, 0.9), mono=0.0),
    # a good one, far away in a church
    hall=Kind(0.8, (30, 120), (6, 24), (7000, 18000), (12, 48), 0.3,
              (-60, -68, -78, -84, -88, -90, -92, -94), (-8, 14), 4.0, rings=(-2.0, 5.0), ride=(0.0, 0.2),
              bend=(0.03, 3.0), follow=(-113.0, -83.0), echo=1.0, room=(-12.0, 4.0), seconds=(1.0, 3.5), mono=0.0),
)
# What was done later, and how often: nothing; noise taken away; a singer taken out of an orchestra; sparing coding.
# The last is for those who take singer and orchestra apart themselves: both are there, as they were recorded
LATER = dict(raw=0.3, hushed=0.14, apart=0.46, coded=0.1, mixed=0.0)

NAMES = list(KINDS)
TABLE = {f.name: torch.tensor([getattr(k, f.name) for k in KINDS.values()], dtype=torch.float32)
         for f in fields(Kind)}
WIDE = ("low", "top", "top_steep", "bend", "clicks", "seconds")  # drawn evenly by their logarithm


def of(what: str | dict | Medium) -> Medium:
    """The name of a kind, for what is usual there, or {"like": NAME, and any of the numbers}; without "like" the rest
    is as good as a medium can be."""
    if isinstance(what, Medium):
        return what
    what = {"like": what} if isinstance(what, str) else dict(what)
    like = what.pop("like", None)
    if odd := set(what) - {f.name for f in fields(Medium)}:
        names = ", ".join(f.name for f in fields(Medium))
        raise ValueError(f"a medium has no {', '.join(sorted(odd))}; it has {names}")
    if like is None:
        return Medium(**what)
    if like not in KINDS:
        raise ValueError(f"no medium {like!r}; there are {', '.join(KINDS)}")
    k = KINDS[like]
    usual = {}
    for f in fields(Medium):
        if isinstance(v := getattr(k, f.name, None), tuple) and f.name != "noise":
            usual[f.name] = math.sqrt(v[0] * v[1]) if f.name in WIDE else (v[0] + v[1]) / 2
    usual |= dict(noise={str(f): x + sum(k.louder) / 2 for f, x in zip(NOISE_AT, k.noise)}, turn=k.turn,
                  early=round(k.early), line=round(k.line), clicks=usual["clicks"] * (k.crackles > 0.5), swish=0.0,
                  mono=k.mono,
                  room=usual["room"] if k.echo > 0.5 else NONE)
    return Medium(**usual | what)


def _uniform(g: torch.Generator, n: int, lo: float | Tensor, hi: float | Tensor) -> Tensor:
    return lo + (hi - lo) * torch.rand((n, 1), device=g.device, generator=g)


def _curve(g: torch.Generator, n: int, f: Tensor) -> Tensor:
    """A smooth random curve over the pitch of f, about 1 in size."""
    x = ((torch.log2(f / 1000) + 4) / 8.5).clamp(0, 1)
    y = torch.zeros((n, len(x)), device=g.device)
    for j, a in enumerate((0.75, 0.6, 0.5, 0.4), 1):
        y += a * _uniform(g, n, -1, 1) * torch.cos(math.pi * (j * x[None] + _uniform(g, n, 0, 2)))
    return y


def draw(g: torch.Generator, n: int, kind: str = "", later: str = "") -> Medium:
    """n media at random, each of a kind of its own or all of this one, with this done to them later."""
    dev = g.device
    table = {k: v.to(dev) for k, v in TABLE.items()}
    which = (torch.full((n,), NAMES.index(kind), device=dev) if kind
             else torch.multinomial(table["often"], n, True, generator=g))
    after = (torch.full((n, 1), list(LATER).index(later), device=dev) if later
             else torch.multinomial(torch.tensor(list(LATER.values()), device=dev), n, True, generator=g)[:, None])
    hushed, apart, coded, mixed = (after == k for k in (1, 2, 3, 4))

    def r(name: str) -> Tensor:
        lo, hi = table[name][which].unbind(1)
        if name in WIDE:
            return torch.exp(_uniform(g, n, lo[:, None].log(), hi[:, None].log()))
        return _uniform(g, n, lo[:, None], hi[:, None])

    def some(x: Tensor, often: float | str, none: float = 0.0) -> Tensor:
        return torch.where(_uniform(g, n, 0, 1) < (table[often][which][:, None] if isinstance(often, str) else often),
                           x, none)

    at, one = AT.to(dev), torch.ones((n, 1), device=dev)
    tone = table["uneven"][which][:, None] * _curve(g, n, at)
    for _ in range(2):
        ring, q = torch.exp(_uniform(g, n, math.log(500), math.log(4200))), _uniform(g, n, 1, 6)
        tone = tone + r("rings") / (1 + (q * (at / ring - ring / at)).square())
    left = _uniform(g, n, 0.1, 1)  # of what the horn did
    place = (torch.log2(at / 50) / torch.log2(torch.tensor(NOISE_AT[-1] / 50))).clamp(0, 1)
    knots = torch.log2(torch.tensor(NOISE_AT, device=dev) / 50) / math.log2(NOISE_AT[-1] / 50)
    i = torch.searchsorted(knots, place, right=True).clamp(1, len(knots) - 1)
    noise = torch.lerp(table["noise"][which][:, i - 1], table["noise"][which][:, i],
                       (place - knots[i - 1]) / (knots[i] - knots[i - 1]))
    wow = some(r("wow"), 0.6)
    return Medium(
        low=r("low"), low_steep=r("low_steep"), top=r("top"), top_steep=r("top_steep"), early=some(one, "early"),
        tone=left * tone, horn=1 / left, emphasis=_uniform(g, n, 0, 5), ride=some(r("ride"), 0.7), bend=r("bend"),
        line=some(one, "line"), turn=table["turn"][which][:, None], begin=_uniform(g, n, 0, 1), wow=wow,
        drift=0.6 * wow, noise=noise + r("louder") + 2 * _curve(g, n, at), swish=some(r("swish"), 0.4),
        follow=some(r("follow"), 0.6, NONE), clicks=some(r("clicks"), "crackles"), click=r("click"),
        hum=some(_uniform(g, n, -47, -22), "hum", NONE), mains=50 * one,
        cut=some(torch.exp(_uniform(g, n, math.log(4500), math.log(16000))), 0.6, SR / 2),
        cut_steep=_uniform(g, n, 72, 360), room=some(r("room"), "echo", NONE), seconds=r("seconds"),
        hushed=torch.where(hushed, _uniform(g, n, 20, 60), 0), coded=torch.where(coded, _uniform(g, n, 4, 22), 0),
        band=torch.where(apart | mixed, _uniform(g, n, -14, 6), NONE), apart=apart.float(),
        blunt=torch.where(apart, _uniform(g, n, -9, 12), _uniform(g, n, -4, 7)),
        wrong=torch.where(apart, _uniform(g, n, 8, 20), _uniform(g, n, 1.3, 5.6)), level=_uniform(g, n, -1.5, 1.5),
        mono=table["mono"][which][:, None], deaf=_uniform(g, n, 20, 38))


def _said(v: Tensor, f: Tensor) -> Tensor:
    """Curves at AT, wherever f is."""
    x = (6 * torch.log2(f / 25)).clamp(0, len(AT) - 1)
    i = x.long().clamp(max=len(AT) - 2)
    return torch.lerp(v[:, i], v[:, i + 1], x - i)


def _slope(x: Tensor, steep: Tensor) -> Tensor:
    """dB: 3 down where x is 1, falling by so many for every octave more, and nothing left at the end."""
    return -10 * torch.log10(1 + x ** (steep / 3.0103)).clamp(max=15)


def loud(w: Tensor) -> Tensor:
    """(n, samples) -> (n, 1): the rms of the parts that are not much softer than the loudest."""
    p = torch.linalg.vector_norm(w[:, :w.shape[1] // STEP * STEP].reshape(len(w), -1, STEP), dim=2).square() / STEP
    p = F.avg_pool1d(p[:, None], min(8, p.shape[1]))[:, 0]
    strong = p >= 0.1 * p.amax(1, keepdim=True)
    return ((p * strong).sum(1, keepdim=True) / strong.sum(1, keepdim=True)).sqrt().clamp(min=1e-5)


def _through(x: Tensor, h: Tensor) -> Tensor:
    """x as it comes through something with the impulse response h (n, 2048 or many times 8192), which begins at LAG."""
    n, m = x.shape
    size = min(h.shape[1], 8192)
    h = torch.fft.rfft(h.view(n, -1, size), 2 * size)
    k = h.shape[1]  # the answer in blocks: what was sung k blocks ago is still to be heard
    rows = F.pad(x, (k * size, size + (-(m + LAG) % size) + LAG)).unfold(1, 2 * size, size)
    out = []
    for i in range(k - 1, math.ceil((m + LAG) / size) + k - 1, PART // size):
        s = torch.fft.rfft(rows[:, i - k + 1:min(i + PART // size, rows.shape[1])])
        y = s[:, k - 1:] * h[:, :1]
        for j in range(1, k):
            y.addcmul_(s[:, k - 1 - j:s.shape[1] - j], h[:, j:j + 1])
        out.append(torch.fft.irfft(y, 2 * size)[..., size:].reshape(n, -1))
    return torch.cat(out, 1)[:, LAG:LAG + m]


@lru_cache(1)
def rooms() -> tuple[np.ndarray, np.ndarray]:
    """The rooms of vox/hall.py as one microphone hears them, one behind the other, and a row for each, ordered by how
    long they ring: first sample, last, last if one stops at -40 dB, seconds, dB of the room against the singer. They
    are made once, which takes a minute; every process then looks at the same file: ask for them before you fork."""
    table = ROOMS.with_suffix(".table.npy")
    if not table.exists():
        bank = [r.astype(np.float16) for r in hall.bank(np.random.default_rng(0), MANY)]
        rows, own = [], int(0.0025 * SR)
        for r in bank:
            left = np.cumsum(r[own:][::-1].astype(float) ** 2)[::-1]
            t = np.arange(len(left)) / SR  # seconds until it has lost 60 dB, from 5 to 25 of them
            inside = (left < 0.3 * left[0]) & (left > 0.003 * left[0])
            slope = np.polyfit(t[inside], 10 * np.log10(left[inside]), 1)[0]
            enough = own + int((left >= 1e-4 * (1 + left[0])).sum())
            rows.append((len(r), enough, -60 / slope, 10 * np.log10(left[0])))
        rows = np.array(rows)
        last = np.cumsum(rows[:, 0])
        about = np.column_stack((last - rows[:, 0], last, last - rows[:, 0] + rows[:, 1], rows[:, 2:]))
        ROOMS.parent.mkdir(parents=True, exist_ok=True)
        for path, v in ((ROOMS, np.concatenate(bank)), (table, about[np.argsort(about[:, 3])])):
            part = path.with_suffix(f".{os.getpid()}.npy")
            np.save(part, v)
            part.replace(path)
    return np.load(ROOMS, mmap_mode="r"), np.load(table)


def _answer(g: torch.Generator, db: Tensor, room: Tensor, seconds: Tensor) -> Tensor:
    """The impulse response of a tone colour (n, N / 2 + 1), and of a room if one of them has any: one that rings about
    so long, made as strong as it is to be and a little duller or brighter."""
    n, dev = len(db), g.device
    colour = 10 ** (db / 20)
    if not (room > NONE).any():
        return torch.fft.irfft(colour.to(torch.complex64), N).roll(LAG, 1)
    sound, table = rooms()
    lot, own, found = torch.rand((n, 26), device=dev, generator=g).cpu().numpy(), int(0.0025 * SR), []
    for i, (much, long) in enumerate(torch.cat((room, seconds), 1).tolist()):
        if much <= NONE:
            found.append(np.zeros(1, np.float32))
            continue
        k = min(max(0, int(np.searchsorted(table[:, 3], long)) - 12), max(0, len(table) - 24))
        near = table[k:k + 24]
        first, last, enough, _, strong = near[np.argmin(np.abs(near[:, 4] - much) + 8 * lot[i, :len(near)])]
        found.append(np.array(sound[int(first):int(last if lot[i, 24] < 0.3 else enough)], np.float32))
        found[-1][own:] *= 10 ** ((much - strong) / 20)
    size = 8192 * math.ceil((max(map(len, found)) + N) / 8192)
    h = torch.from_numpy(np.stack([np.pad(r, (0, size - len(r))) for r in found])).to(dev)
    h[:, 0] += (room <= NONE)[:, 0]
    f = torch.fft.rfftfreq(size, 1 / SR, device=dev)
    tilt = (3 * torch.from_numpy(lot[:, 25:]).to(dev) - 1.5) * torch.log2(f.clamp(60, 16000) / 1000)  # dB
    colour = F.interpolate(colour[:, None], size // 2 + 1, mode="linear", align_corners=True)[:, 0]
    direct = torch.fft.rfft(h[:, :own], size)
    return torch.fft.irfft((direct + (torch.fft.rfft(h) - direct) * 10 ** (tilt / 20)) * colour, size).roll(LAG, 1)


def _pieces(x: Tensor) -> Iterator[Tensor]:
    """The spectra (n, frames, N / 2 + 1) of x, PIECE frames at a time."""
    m = x.shape[1]
    window = torch.hann_window(N, device=x.device).sqrt()
    rows = F.pad(x, (STEP, STEP + -m % STEP)).unfold(1, N, STEP)
    for i in range(0, rows.shape[1], PIECE):
        yield torch.fft.rfft(rows[:, i:i + PIECE] * window)


def _lay(pieces: Iterable[Tensor], n: int, m: int, device: torch.device) -> Tensor:
    """Sound (n, m) from such spectra."""
    window = torch.hann_window(N, device=device).sqrt()
    y = torch.zeros((n, m + -m % STEP + 2 * STEP), device=device)
    at = 0
    for s in pieces:
        r = torch.fft.irfft(s, N) * window
        k = r.shape[1] * STEP
        y[:, at:at + k] += r[..., :STEP].reshape(n, k)
        y[:, at + STEP:at + STEP + k] += r[..., STEP:].reshape(n, k)
        at += k
    return y[:, STEP:STEP + m]


def _ramps(v: Tensor, m: int) -> Iterator[Tensor]:
    """Values (n, frames + 1) every STEP samples, joined by straight lines: samples (n, PART) at a time, m in all."""
    ramp = torch.arange(STEP, device=v.device) / STEP
    for i in range(0, m, PART):
        k = v[:, i // STEP:(i + PART) // STEP + 1, None]
        yield torch.lerp(k[:, :-1], k[:, 1:], ramp).flatten(1)[:, :m - i]


def _pressed(x: Tensor, g: torch.Generator, bend: Tensor, ride: Tensor) -> Tensor:
    """The engineer raises what is soft; the groove, the film or the tape bends what is loud. Changes x."""
    n, m = x.shape
    p = torch.linalg.vector_norm(F.pad(x, (0, -m % STEP)).view(n, -1, STEP), dim=2).square() / STEP
    hand = torch.hann_window(20, device=x.device)[None, None]  # 0.4 s
    p = F.conv1d(F.pad(p[:, None], (10, 10), mode="replicate"), hand / hand.sum())[:, 0]
    by = ((p.sqrt() + 0.07 * LOUD) / LOUD).pow(-ride)
    strong = p >= 0.1 * p.amax(1, keepdim=True)
    now = (p * by.square() * strong).sum(1, keepdim=True) / strong.sum(1, keepdim=True)
    now = now.sqrt().clamp(min=1e-5)
    # how far a pure tone goes up the bend, and a little farther to one side than to the other
    bend = (bend / 100).clamp(1e-5, 0.45)
    far = (12 * bend).sqrt() * (1 - bend / 0.483) ** -0.79
    lean = far * _uniform(g, n, -1 / 6, 1 / 6)
    d = far / math.sqrt(2) / LOUD
    for part, by in zip(x.split(PART, 1), _ramps(by * (LOUD / now) * d, m)):
        part.mul_(by).add_(lean).tanh_().sub_(torch.tanh(lean)).div_(d * (1 - torch.tanh(lean).square()))
    return x


def _line(x: Tensor) -> Tensor:
    """An eight-bit line, whose steps grow with the level."""
    top = x.abs().amax(1, keepdim=True).clamp(min=1e-5)
    y = torch.log1p(255 * x.abs() / top) / math.log(256)
    return x.sign() * top * torch.expm1(torch.round(127 * y) / 127 * math.log(256)) / 255


def _hits(x: Tensor, g: torch.Generator, often: Tensor, size: Tensor) -> Tensor:
    """Clicks and crackle: single samples, a few of them strong."""
    n, m = x.shape
    most = max(1, int(float(often.amax()) * m / SR) + 1)
    at = (torch.rand((n, most), device=x.device, generator=g) * m).long()
    there = torch.arange(most, device=x.device)[None] < often * m / SR
    size = size * 10 ** (0.35 * torch.randn((n, most), device=x.device, generator=g))
    sign = torch.sign(torch.rand((n, most), device=x.device, generator=g) - 0.5)
    return x.scatter_add(1, at, there * size * sign)


def _mains(x: Tensor, g: torch.Generator, hz: Tensor, gain: Tensor) -> Tensor:
    """The hum of the mains and three of its overtones, laid under x. gain: of the bins on the way from here."""
    n, m = x.shape
    k = torch.tensor([1, 2, 3, 6], device=x.device)[None]
    a = torch.rand((n, 4), device=x.device, generator=g)
    a = a / (a.square().sum(1, keepdim=True) / 2).sqrt() / gain.gather(1, (hz * k * N / SR).round().long())
    begin = torch.rand((n, 4), device=x.device, generator=g)
    long = m if (hz % 10).any() else min(m, SR // 10)  # a tenth of a second again and again
    t = torch.arange(long, device=x.device)[None] / SR
    wave = sum(a[:, j:j + 1] * torch.sin(2 * math.pi * (hz * k[:, j:j + 1] * t + begin[:, j:j + 1])) for j in range(4))
    return x + wave.repeat(1, m // long + 1)[:, :m]


def _uneven(x: Tensor, wow: Tensor, drift: Tensor, turn: Tensor, begin: Tensor) -> Tensor:
    """Played by a motor that does not keep its speed: a wave with every turn of the disc, and a slow one."""
    m = x.shape[1]
    t = torch.arange(0, m + 2 * STEP, STEP, device=x.device)[None] / SR
    late = 0
    for hz, much in ((turn / 60, wow), (0.12, drift)):
        late = late + much / 100 * math.sqrt(2) * torch.sin(2 * math.pi * (hz * t + begin)) / (2 * math.pi * hz)
    out = []
    for k, by in enumerate(_ramps(late * SR, m)):
        i = k * PART
        at = (torch.arange(i, i + by.shape[1], device=x.device)[None] + by).clamp(1, m - 3)
        i = at.floor()
        f, i = at - i, i.long()
        a, b, c, d = (x.gather(1, i + j) for j in (-1, 0, 1, 2))
        out.append(b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a))))
    return torch.cat(out, 1)


def _patches(g: torch.Generator, n: int, frames: int, wide: int, *like: int) -> Tensor:
    """(n, frames, N / 2 + 1) normal deviates that hang together over so many bins and frames; for several numbers of
    frames their sum."""
    k, z = N // 2 // wide + 2, 0
    for each in like:
        coarse = torch.randn((n, 1, frames // each + 2, k), device=g.device, generator=g)
        z = z + F.interpolate(coarse, (frames, k), mode="bilinear", align_corners=True)
    return F.interpolate(z, (frames, N // 2 + 1), mode="bilinear", align_corners=True)[:, 0]


def _kept(v: Tensor, rest: Tensor, loud: Tensor, a: Medium, g: torch.Generator) -> Tensor:
    """What a program that takes a singer out of the rest keeps of every cell (n, frames, N / 2 + 1), 0 to 1. v, rest:
    their powers; loud (n, 1): that of a frame in which the singer is loud. Made after BS-RoFormer, with 48 mixtures
    whose singer was known (OLD.md). It goes by how far the singer stands above the rest in a cell. Where nothing of the
    singer stands out, all that is weak goes. And its errors hang together: over a word, a sound, along an overtone."""
    n, m, k = v.shape
    f = torch.arange(k, device=v.device) * SR / N
    above = 10 * torch.log10(v / (rest + 1e-8 * loud[..., None]) + 1e-6)  # dB
    plain = above[..., 5:179].topk(12, 2).values.mean(2, keepdim=True)  # the twelve best cells below 3.9 kHz
    dim = torch.exp(-(plain + 5) / 9.5).clamp(max=1.2)  # 1: nothing stands out, 0.1: a vowel does
    error = 0.54 * _patches(g, n, m, 64, 16, 3) * (1 + 0.5 * torch.log2(f / 3000).clamp(0, 2))
    cells = torch.randn(v.shape, device=v.device, generator=g)
    error += (0.75 * _patches(g, n, m, 4, 16) + 0.7 * cells) / (1 + 2 * dim)
    y = above - a.blunt[..., None] + a.wrong[..., None] * error
    y -= a.deaf[..., None] * dim * torch.sigmoid((4.4 - above) / 2.6)
    return torch.sigmoid(0.26 * y)


def _spared(s: Tensor, fine: Tensor) -> Tensor:
    """What a sparing coder keeps: in every band so many steps of loudness, fewer in the treble, and nothing of what is
    below the smallest."""
    hz = torch.fft.rfftfreq(N, 1 / SR, device=s.device)
    band = (6 * torch.log2(1 + hz / 400)).long()  # about 34 of them
    share = F.one_hot(band).to(s.real.dtype)
    p = s.abs().square() @ (share / share.sum(0).clamp(min=1))
    snr = fine[..., None] - 4 * torch.log2((hz / 2000).clamp(min=1))
    step = (6 * p[..., band]).sqrt() * 10 ** (-snr / 20) + 1e-9
    return torch.view_as_complex(torch.round(torch.view_as_real(s) / step[..., None]) * step[..., None])


def wear(w: Tensor, g: torch.Generator, medium: Medium | None = None, others: Tensor | None = None) -> Tensor:
    """(n, samples) -> the same singing through this medium, as loud as before. If nobody says which, every row gets
    one of its own. others (n, samples): the music round the singer; without it, two other rows."""
    n, m = w.shape
    medium = draw(g, n) if medium is None else medium.rows(n, w.device)

    def round_it(i: Tensor) -> Tensor:
        return w[i - 1].roll(m // 3, 1) + w[i - 2].roll(m // 2, 1) if n > 1 else torch.zeros_like(w)

    if w.device.type != "cpu":
        return _worn(w, g, medium, round_it(torch.arange(n, device=w.device)) if others is None else others)
    out = []
    for i in range(n):
        one = slice(i, i + 1)
        a = medium.some(one)
        band = others[one] if others is not None else round_it(torch.tensor([i])) if a.band > NONE else w[one]
        out.append(_worn(w[one], g, a, band))
    return torch.cat(out)


def _worn(w: Tensor, g: torch.Generator, a: Medium, others: Tensor) -> Tensor:
    n, m = w.shape
    dev = w.device
    # what happens to the tone before the groove, and after it
    f = torch.fft.rfftfreq(N, 1 / SR, device=dev).clamp(min=SR / N / 2)
    tone, hot = _said(a.tone, f), a.emphasis * torch.log2((f / 600).clamp(1, 12))
    top = _slope(f / a.top, a.top_steep)
    first = a.horn * tone + hot + _slope(a.low / f, a.low_steep) + a.early * top
    second = (1 - a.horn) * tone - hot + (1 - a.early) * top

    # the singer, and an orchestra if there was one
    size, much = loud(w), torch.where(a.band > NONE, 10 ** (a.band / 20), 0)
    share = 1 / (1 + much.square()).sqrt()
    voice, band = w * (share * LOUD / size), others * (much * share * LOUD / loud(others))
    x = _through(voice + band if (much > 0).any() else voice, _answer(g, first, a.room, a.seconds))
    level = LOUD / loud(x)
    x = _pressed(x * level, g, a.bend, a.ride)
    if (a.line > 0).any():
        x = torch.where(a.line > 0, _line(x), x)

    # as loud as before, however much the tone has changed; and what comes in after the groove as loud as it was said
    window = torch.hann_window(N, device=dev)
    p = torch.fft.rfft(x.unfold(1, N, 8 * STEP) * window).abs().square().mean(1) + 1e-9
    second = second + 10 * torch.log10(p.sum(1, keepdim=True) / (p * 10 ** (second / 10)).sum(1, keepdim=True)
                                       ) + 20 * torch.log10(LOUD / loud(x))
    cut = _slope(f / a.cut, a.cut_steep)
    gain, cut = 10 ** ((second + cut) / 20), 10 ** (cut / 10)
    if (a.clicks > 0).any():
        x = _hits(x, g, a.clicks, LOUD * 10 ** (a.click / 20) / gain.mean(1, keepdim=True))
    if (a.hum > NONE).any():
        x = _mains(x, g, a.mains, gain / (LOUD * 10 ** (a.hum / 20)))
    if ((a.wow > 0) | (a.drift > 0)).any():
        x = _uneven(x, a.wow, a.drift, a.turn, a.begin)

    # the noise of the surface, in power as one cell of a frame has it, louder and softer with every turn
    whole = SR / 2 * N
    noise = 10 ** (_said(a.noise, f) / 10) * cut * LOUD ** 2 * whole
    swish = 10 ** (a.swish / 20)
    swish = (swish - 1) / (swish + 1)
    # and the noise that comes with the sound
    power = torch.linalg.vector_norm(F.pad(x, (STEP, STEP + -m % STEP)).view(n, -1, STEP), dim=2).square()
    power = (power[:, 1:] + power[:, :-1]) / N * 10 ** (a.follow / 10) * whole
    # what takes the singer out of the rest, or only the noise away, and how well it does
    apart, hushed, coded = a.apart > 0, a.hushed > 0, a.coded > 0
    way = (10 ** (first / 20) * level * gain).square()[:, None]  # from the singer to the recording, in power
    singing = (N * share * LOUD / 2).square()  # the power of a frame in which the singer is loud
    blunt = 10 ** (a.blunt / 10)[..., None]
    wrong = (a.wrong / 4.343 * (1 + 0.35 * torch.log2(f / 500).clamp(0, 4)))[:, None]  # the higher the worse
    floor = 10 ** (-a.hushed / 20)[..., None]

    def finish() -> Iterator[Tensor]:
        k = 0
        none = iter(lambda: None, 0)
        for s, v, o in zip(_pieces(x), _pieces(voice) if apart.any() else none, _pieces(band) if apart.any() else none):
            here = slice(k, k + s.shape[1])
            k = here.stop
            turn = a.turn / 60 * STEP / SR * torch.arange(here.start, k, device=dev) + a.begin
            swell = (1 + swish * torch.cos(2 * math.pi * turn)).square() / (1 + swish.square() / 2)
            size = noise[:, None] * swell[..., None] + power[:, here, None] * cut[:, None]
            hiss = torch.view_as_complex(torch.randn((*s.shape, 2), device=dev, generator=g))
            s = s * gain[:, None] + hiss * (size / 2).sqrt()
            if v is not None:
                keep = _kept(v.abs().square() * way, o.abs().square() * way + size / 2, singing, a, g)
                s = torch.where(apart[..., None], s * keep, s)
            if hushed.any():
                rest = size / 2 * blunt * torch.exp(wrong * _patches(g, n, s.shape[1], 6, 2))
                keep = (1 - rest / (s.abs().square() + 1e-9)).clamp(min=0).sqrt().maximum(floor)
                s = torch.where(hushed[..., None], s * keep, s)
            if coded.any():
                s = torch.where(coded[..., None], _spared(s, a.coded), s)
            yield s

    return _lay(finish(), n, m, dev) * (size / LOUD / share) * 10 ** (a.level / 20)


@plainly
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", type=Path)
    p.add_argument("medium")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    o = p.parse_args()
    what = json.loads(Path(o.medium).read_text("utf-8")) if o.medium.endswith(".json") else o.medium
    medium, x = of(what.get("medium", what) if isinstance(what, dict) else what), load(o.recording, mono=False)
    if medium.mono:
        x = x.mean(0, keepdims=True)
    y = wear(torch.from_numpy(x), torch.Generator().manual_seed(o.seed), medium).numpy()
    save(o.out, y.squeeze(0 if medium.mono else ()).T / max(1.0, np.abs(y).max() / 0.99), SR)


if __name__ == "__main__":
    main()

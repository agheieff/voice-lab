"""A room by its physics: how large it is, what it is made of, who sits in it, where the microphones stand.

The first tenths of a second come from the mirror images of a singer behind the walls: each has its place, and is dulled
by every wall it met, by the air, and by the way a mouth sends less of its treble to the side and to the back. What the
walls scatter, and all that comes later, is a field without direction that builds up and dies away as the statistics of
the room ask for. So the parts hang together by themselves: twice as far from the microphones is four times the energy
of the room against the singer's own, and people in the pews take away treble, length and loudness of the room at once.

In a piece: "hall": "church", or {"like": "church", "people": 0.8, "rt": 3.1, "pair": "ab"}; every field of `Hall`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import lru_cache

import numpy as np

from .audio import SR

SOUND = 343.0
BANDS = 62.5 * 2.0 ** np.arange(9)  # octaves from 63 Hz to 16 kHz
# how much of the energy that hits it a surface keeps, in per cent, from 63 Hz to 8 kHz: the usual tables
KEEPS = dict(
    stone=(1, 1, 1, 1.5, 2, 2, 2.5, 3), rough=(2, 2, 3, 3, 4, 5, 6, 7), brick=(2, 3, 3, 3, 4, 5, 7, 7),
    plaster=(12, 12, 9, 6, 5, 4.5, 4, 4), panel=(28, 28, 22, 17, 9, 10, 11, 11), boards=(15, 15, 11, 10, 7, 6, 7, 7),
    parquet=(4, 4, 4, 7, 6, 6, 7, 7), glass=(30, 30, 22, 15, 10, 7, 4, 3), carpet=(2, 2, 6, 14, 37, 60, 65, 65),
    curtain=(10, 14, 35, 55, 72, 70, 65, 65), scenery=(20, 22, 25, 28, 30, 32, 35, 38),
    seats=(19, 19, 37, 56, 67, 61, 59, 55), people=(28, 39, 57, 80, 94, 92, 87, 85),
    foam=(10, 15, 35, 75, 95, 95, 95, 95))
REST = np.array([1.7, 1.5, 1.3, 1.1, 1, 1, 1, 1, 1])  # doors, windows, furniture and gaps swallow the bass best
AIR = np.array([.1, .44, 1.31, 2.73, 4.66, 9.89, 29.7, 105, 350]) / 4343  # energy lost per metre, 20 °C, half damp
# dB a mouth sends to the side and to the back, against the front, read from the maps of 30 talkers in Trine and others,
# J. Acoust. Soc. Am. 158 (2025) 1145
SIDE = np.array([0, -.5, -1, -2, -1, -6, -7, -10, -12.0])
BACK = np.array([0, -2, -4, -6, -10, -13, -16, -19, -22.0])
# a pair of microphones: 0 hears all round, 0.5 is a cardioid, 1 a figure of eight; degrees off the middle; metres
PAIRS = dict(ortf=(.5, 55, .085), xy=(.5, 45, 0), eights=(1, 45, 0), ab=(0, 0, .25), wide=(0, 0, .9), mono=(.5, 0, 0),
             omni=(0, 0, 0))
IMAGES, LAST = 400, .2  # as many mirror images as this, none later than this
AHEAD = .004  # seconds before the direct sound


@dataclass(frozen=True)
class Hall:
    size: tuple[float, float, float] = (17.0, 30.0, 12.0)  # width, length, height in metres
    walls: str = "stone"  # what they are made of, see KEEPS
    floor: str = "stone"
    ceiling: str = "plaster"
    people: float = 0.1  # share of the floor with people on it
    rest: float = 0.04  # share of a sound that everything else keeps: doors, windows, furniture
    rt: tuple[float, ...] = ()  # seconds of reverberation instead of what this gives: one, or per octave from 63 Hz
    scatter: float = 0.3  # share of a reflection that goes elsewhere than from a mirror: 0.1 bare walls, 0.6 ornament
    ears: tuple[float, float, float] = ()  # where the microphones stand; by themselves in the middle, singers beyond
    pair: str = "ortf"  # which microphones, see PAIRS
    far: float = 1.0  # all singers so many times as far from the microphones as their places say
    late: float = 0.0  # dB more of what the room answers than it would
    early: float = 0.0  # dB more of the first reflections
    delay: float = 0.0  # seconds the room waits longer
    spot: float = -99.0  # dB of a second microphone close to every singer, against the direct sound in the pair
    seed: int = 7

    @property
    def volume(self) -> float:
        return float(np.prod(self.size))

    @property
    def at(self) -> tuple[float, float, float]:
        w, d, h = self.size
        return self.ears or (0.48 * w, 0.42 * d, min(2.4, 0.6 * h))


HALLS = dict(  # what they are made of is chosen so that they ring as such rooms do; seconds at 500 to 1000 Hz
    dry=Hall((6.0, 8.0, 3.0), late=-99, early=-99),
    studio=Hall((7.0, 10.0, 3.6), "panel", "carpet", "scenery", 0, .19, scatter=.6, far=.4),  # 0.35
    salon=Hall((7.0, 10.0, 4.4), "plaster", "parquet", "plaster", .3, .015, scatter=.4, far=.8),  # 0.75
    chamber=Hall((8.0, 13.0, 5.0), "plaster", "parquet", "plaster", .1, .08, scatter=.35, far=.7),  # 1.0
    court=Hall((14.0, 30.0, 11.0), "panel", "boards", "panel", .5, .01, scatter=.6, far=1.3),  # 1.05, a wooden theatre
    theatre=Hall((15.0, 24.0, 10.0), "plaster", "boards", "plaster", .1, .136, scatter=.5, far=1.35),  # 1.45
    hall=Hall((20.0, 44.0, 17.0), "plaster", "parquet", "plaster", .4, .048, scatter=.4, far=1.8),  # 2.0
    chapel=Hall((9.0, 20.0, 10.0), "stone", "stone", "plaster", .15, .066, scatter=.3),  # 1.9
    church=Hall((17.0, 30.0, 12.0), "rough", "stone", "plaster", .1, .097, scatter=.3, far=1.45),  # 2.3
    cathedral=Hall((28.0, 90.0, 25.0), "stone", "stone", "rough", .1, .075, scatter=.4, far=2.0),  # 5.5
)


def of(what: str | dict | Hall | None) -> Hall:
    """A hall by its name, or like one with some things different."""
    if isinstance(what, Hall):
        return what
    what = {"like": what or "chamber"} if not isinstance(what, dict) else dict(what)
    like, known = what.pop("like", "chamber"), {f.name for f in fields(Hall)}
    if like not in HALLS or (odd := set(what) - known):
        raise SystemExit(f"hall: {like!r} is none of {', '.join(HALLS)}" if like not in HALLS else
                         f"hall: does not know {', '.join(sorted(odd))}; it knows {', '.join(sorted(known))}")
    if "rt" in what:
        what["rt"] = np.atleast_1d(what["rt"])
    h = replace(HALLS[like], **{k: tuple(map(float, v)) if np.ndim(v) else v for k, v in what.items()})
    for key, names in (("walls", KEEPS), ("floor", KEEPS), ("ceiling", KEEPS), ("pair", PAIRS)):
        if getattr(h, key) not in names:
            raise SystemExit(f"hall: {key} {getattr(h, key)!r} is none of {', '.join(names)}")
    if len(h.rt) not in (0, 1, 8, 9) or min(h.rt, default=1) < .1:
        raise SystemExit("hall: rt is one number of seconds, or eight from 63 Hz to 8 kHz, none below 0.1")
    return h


def _keeps(h: Hall) -> np.ndarray:
    """(4, 9): per wall, floor, ceiling and all together, the neper of energy lost at a bounce; the last in m²."""
    def lost(kind: str) -> np.ndarray:
        a = np.array(KEEPS[kind]) / 100
        return -np.log(1 - np.append(a, a[-1]))
    w, d, height = h.size
    a = np.array([lost(h.walls), h.people * lost("people") + (1 - h.people) * lost(h.floor), lost(h.ceiling)])
    a += h.rest * REST
    return np.vstack([a, np.array([2 * (w + d) * height, w * d, w * d]) @ a])


def decay(h: Hall) -> np.ndarray:
    """Seconds until a sound that stops is 60 dB softer, in nine octaves."""
    own = 0.161 * h.volume / (_keeps(h)[3] + 4 * AIR * h.volume)
    if not h.rt:
        return own
    if len(h.rt) == 1:  # the shape stays the room's own
        return np.minimum(own * h.rt[0] / own[3:5].mean(), .95 * 0.161 / (4 * AIR))
    return np.append(h.rt, h.rt[-1] * .6)[:9]


def _bounce(h: Hall) -> np.ndarray:
    """(3, 9): neper of energy a wall, the floor and the ceiling take, so that the room has the decay it is to have."""
    a, t = _keeps(h), decay(h)
    return a[:3] * np.maximum((0.161 * h.volume / t - 4 * AIR * h.volume) / a[3], 1e-3)


def _mouth(c: np.ndarray, voice: bool = True) -> np.ndarray:
    """(…, 9): dB against the front, from the cosine of the angle to it; an instrument is taken to send to all sides."""
    c = np.asarray(c)[..., None]
    return voice * (SIDE - BACK / 2 * c + (BACK / 2 - SIDE) * c ** 2)


@lru_cache(1)
def _sphere(n: int = 1500) -> np.ndarray:
    z = 1 - (2 * np.arange(n) + 1) / n
    a = np.pi * (1 + 5 ** .5) * np.arange(n)
    return np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)


def _hears(h: Hall, to: np.ndarray) -> np.ndarray:
    """(2, n): what each microphone of the pair makes of sound that comes from the directions (n, 3)."""
    eight, turn, _ = PAIRS[h.pair]
    turn = np.radians(turn)
    return np.stack([1 - eight + eight * to @ np.array([s * np.sin(turn), np.cos(turn), 0]) for s in (-1, 1)])


def power(h: Hall, voice: bool = True) -> np.ndarray:
    """(9,): energy of all the room answers to a singer a metre from the pair, against the direct sound at its front."""
    q = 1 / (10 ** (_mouth(_sphere()[:, 1], voice) / 10)).mean(0)
    return 4 * np.pi * SOUND / h.volume * decay(h) / 13.8 / q * (_hears(h, _sphere()) ** 2).mean()


def _until(h: Hall) -> float:
    """Seconds up to which mirror images are followed one by one."""
    return min(LAST, (3 * IMAGES * h.volume / (4 * np.pi)) ** (1 / 3) / SOUND)


def _mirrored(h: Hall, t: np.ndarray) -> np.ndarray:
    """Share of the energy at time t after the singer that still comes from single images."""
    w, d, height = h.size
    path = 4 * h.volume / (2 * (w * d + w * height + d * height))  # metres from wall to wall, on average
    end = _until(h)
    fade = np.cos(np.pi / 2 * np.clip((t / end - .5) / .5, 0, 1)) ** 2
    return (1 - h.scatter) ** (t * SOUND / path) * fade


@lru_cache(96)
def early(h: Hall, x: float, y: float, z: float = 1.6, turned: float = 0.0, voice: bool = True) -> np.ndarray:
    """(2, n): the direct sound, whose loudness is one, and the mirror images, for a mouth at x, y, z that looks to the
    microphones or is `turned` away from them, in degrees."""
    src, ear, size = np.array([x, y, z]), np.array(h.at), np.array(h.size)
    direct = np.linalg.norm(src - ear)
    end = max(_until(h), 1.5 * direct / SOUND)
    reach = end * SOUND
    n = np.arange(-int(reach / size.min()) - 2, int(reach / size.min()) + 3)
    k = np.stack(np.meshgrid(*[n[np.abs(n) <= reach / s + 1.5] for s in size], indexing="ij"), -1).reshape(-1, 3)
    odd = k % 2 != 0
    at = k * size + np.where(odd, size - src, src)
    bounces = np.abs(k).sum(1)
    if h.early <= -90:
        k, odd, at, bounces = (v[bounces == 0] for v in (k, odd, at, bounces))
    rng = np.random.default_rng(h.seed)  # no real room is a perfect box: without this its echoes chirp
    at = at + rng.normal(size=at.shape) * .04 * np.sqrt(bounces)[:, None] * np.cbrt(h.volume) / 5
    away = at - ear
    r = np.linalg.norm(away, axis=1)
    ok = r <= reach
    k, odd, away, r, bounces = k[ok], odd[ok], away[ok], r[ok], bounces[ok]
    a = _bounce(h)
    floor = np.where(k[:, 2] < 0, (np.abs(k[:, 2]) + 1) // 2, np.abs(k[:, 2]) // 2)  # below it is met first
    lost = (np.abs(k[:, :2]).sum(1)[:, None] * a[0] + floor[:, None] * a[1] + (np.abs(k[:, 2]) - floor)[:, None] * a[2])
    front = (ear - src) * [1, 1, 0]
    front, s = front / np.linalg.norm(front), np.radians(turned)
    front = np.array([front[0] * np.cos(s) - front[1] * np.sin(s), front[0] * np.sin(s) + front[1] * np.cos(s), 0])
    sent = -away / r[:, None] * np.where(odd, -1, 1)  # the way it left the mouth
    db = _mouth(sent @ front, voice) - 4.343 * (lost + AIR * r[:, None]) + 20 * np.log10(direct / r)[:, None]
    t = (r - direct) / SOUND
    db += np.where(bounces > 0, h.early + 10 * np.log10(np.maximum(_mirrored(h, t), 1e-9) * (t < end)
                                                        + 1e-12), 0)[:, None]
    keep = db.max(1) > -70
    db, away, r, bounces = db[keep], away[keep], r[keep], bounces[keep]
    # nine loudnesses become a short filter that rings only afterwards
    f = np.fft.rfftfreq(512, 1 / SR)
    pos = np.clip(np.log2(np.maximum(f, 1) / BANDS[0]), 0, 8)
    i = np.minimum(pos.astype(int), 7)
    mag = (db[:, i] * (1 - (pos - i)) + db[:, i + 1] * (pos - i)) / 8.686
    cep = np.fft.irfft(mag, axis=1)
    cep[:, 1:256] *= 2
    cep[:, 257:] = 0
    spec = np.exp(np.fft.rfft(cep, axis=1))
    out = np.zeros((2, int((end + AHEAD) * SR) + 700))
    gain, half = _hears(h, away / r[:, None]), PAIRS[h.pair][2]
    for ch, side in enumerate((-1, 1)):
        far = np.linalg.norm(away - [side * half, 0, 0], axis=1)
        p = ((far - direct) / SOUND + AHEAD + h.delay * (bounces > 0)) * SR
        whole = np.floor(p).astype(int) - 8
        y = np.fft.irfft(spec * np.exp(-2j * np.pi * f / SR * (p - whole)[:, None]), axis=1) * gain[ch][:, None]
        for i0, one in zip(whole, y):
            lo, m = max(0, -i0), min(512, out.shape[1] - i0)
            if m > lo:
                out[ch, i0 + lo:i0 + m] += one[lo:m]
    return out


@lru_cache(16)
def tail(h: Hall, away: float = 3.0, voice: bool = True) -> np.ndarray:
    """(2, n): what the room answers without direction to a singer one metre from the pair; `away` metres is where the
    singers stand, for its beginning. Multiply by a singer's own distance."""
    t60 = decay(h)
    n, win, hop = int((1.15 * t60.max() + .1 + h.delay) * SR), 1024, 256
    if h.late <= -90:
        return np.zeros((2, 1))
    rng = np.random.default_rng(h.seed + 1)
    f = np.fft.rfftfreq(win, 1 / SR)
    pos = np.clip(np.log2(np.maximum(f, 1) / BANDS[0]), 0, 8)
    t60 = np.exp(np.interp(pos, np.arange(9), np.log(t60)))
    q = 1 / (10 ** (_mouth(_sphere()[:, 1], voice) / 10)).mean(0)
    q = np.interp(pos, np.arange(9), q)
    g = _hears(h, _sphere())
    apart = 2 * PAIRS[h.pair][2] * _sphere()[:, 0]
    alike = (g[0] * g[1] * np.cos(2 * np.pi * f[:, None] / SOUND * apart)).mean(1) / (g ** 2).mean()
    a, b = np.sqrt(np.clip(1 + alike, 0, 2)), np.sqrt(np.clip(1 - alike, 0, 2))
    first = away / SOUND - AHEAD  # the singer began this long before the pair hears anything
    frames = np.arange(0, n + win, hop)
    t = np.maximum((frames - win / 2) / SR - AHEAD - h.delay, 0)[:, None]
    new = np.where(t > 0, 1 - _mirrored(h, t) * (h.early > -90), 0)
    size = np.sqrt(4 * np.pi * SOUND / h.volume * np.exp(-13.8 * (t + first) / t60) / q * (g ** 2).mean() * new / SR)
    size *= 10 ** (h.late / 20)
    w = np.sqrt(np.hanning(win + 1)[:-1])
    x = rng.normal(size=(2, n + 2 * win))
    x = np.stack([np.fft.rfft(np.stack([y[i:i + win] for i in frames]) * w, axis=1) for y in x])
    x = np.stack([(a + b) / 2 * x[0] + (a - b) / 2 * x[1], (a - b) / 2 * x[0] + (a + b) / 2 * x[1]]) * size
    out, y = np.zeros((2, n + 2 * win)), np.fft.irfft(x, axis=2) * w
    for j, i in enumerate(frames):
        out[:, i:i + win] += y[:, j]
    return out[:, win // 2:win // 2 + n] / 2  # the squared windows add up to two


def draw(rng: np.random.Generator, wild: float = 1.0) -> tuple[Hall, float]:
    """A room by chance and how far away the singer stands, for training: from a cupboard to a cathedral."""
    kinds = ("stone", "rough", "brick", "plaster", "panel", "boards", "glass", "curtain", "scenery")
    v = np.exp(rng.uniform(np.log(30), np.log(30000 * wild)))
    w, d = np.exp(rng.normal(0, .25, 2))
    size = np.array([w, 1.6 * d, .7]) * (v / (1.12 * w * d)) ** (1 / 3)
    size[2] = max(2.3, size[2])
    h = Hall(tuple(size), *(str(rng.choice(kinds)) for _ in range(3)), float(rng.uniform(0, .7)),
             scatter=float(rng.uniform(.1, .7)), pair=str(rng.choice(list(PAIRS))), seed=int(rng.integers(1 << 30)))
    mid = decay(h)[3:5].mean()
    h = replace(h, rt=(float(np.clip(mid, .2, 5)),))
    free = float(np.sqrt(1 / power(h)[3:6].mean()))  # as far as this the singer is as loud as the room
    return h, float(np.clip(free * 10 ** (rng.uniform(-22, 5) / 20), .3, .45 * size[1]))


def bank(rng: np.random.Generator, n: int, longest: float = 3.5) -> list[np.ndarray]:
    """Rooms by chance as one microphone hears them, for training: responses whose direct sound is at the first sample,
    with energy one, cut off where nothing is left. Each takes a tenth of a second to make, so make them beforehand."""
    out = []
    while len(out) < n:
        h, r = draw(rng)
        h = replace(h, rt=(float(np.clip(decay(h)[3:5].mean(), .2, longest)),), pair="omni", people=0.0)
        x, y, _ = h.at
        e, t = early(h, x, min(y + r, h.size[1] - .4), turned=float(rng.normal(0, 25)))[0], tail(h, round(2 * r) / 2)[0]
        ir = np.zeros(max(len(e), len(t)))
        ir[: len(e)] += e
        ir[: len(t)] += r * t
        own = int(AHEAD * SR) - 8
        left = np.cumsum(ir[::-1] ** 2)[::-1]
        ir = ir[own: int(np.argmax(left < 1e-6 * left[0])) or None]
        out.append((ir / np.sqrt((ir[: int(.0025 * SR)] ** 2).sum())).astype(np.float32))
    return out

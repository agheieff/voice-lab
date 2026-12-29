"""A manner: a singer's habits as a file of numbers.

    python -m vox.manner OUT.json RECORDING_OR_TAKE... --lang it [--name anna]

Every habit is a line of the file: what is usual, how much it varies from note to note, and what it depends on: whether
the note is longer, higher, louder, later in the phrase, its first or last, slurred, after a leap, on an open vowel.
All of it can be changed by hand. vox.render --habits FILE sings another piece in this manner, --habits FILE:1.5
overdoes it.

A singer of whom there are only seconds is not known well. What the recordings leave open comes from the habits of
singers in general (habits.json), the less the more notes there are.

Only with the singer's consent.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import chain, phones, shape
from .chain import Link
from .paths import new, plainly, table

GENERAL = Path(__file__).parent / "habits.json"  # see general.py
LONG = 0.38  # seconds of the shortest note that is asked for its vibrato
FIVE = [0.0, 0.25, 0.5, 0.75, 1.0]
# what a line through five points can do, in movements that have nothing to do with each other: rise from beginning to
# end, stand higher in the middle than at the ends, higher in the first half than in the second, waver
MOVES = np.array([[-.5, -.25, 0, .25, .5], [-.5, .25, .5, .25, -.5], [-.25, .5, 0, -.5, .25],
                  [1 / 12, -1 / 3, .5, -1 / 3, 1 / 12]]).T
EDGES = dict(scoop=120, fall=100, attack=90, release=140)  # ms that these take in a habit
GRID = 48
FAINT = 15  # cents either side; in a vibrato narrower than that its rate and its beginning cannot be made out
FACTS = ("longer", "higher", "louder", "later", "arch", "first", "last", "slurred", "up", "down", "open")
# name: unit, how it varies ("+" adds, a number multiplies and is added before the logarithm), which dial turns it,
# how many numbers it has
HABITS: dict[str, tuple[str, str | float, str, int]] = {
    "tuning": ("cents", "+", "tuning", 1),
    "course": ("cents: the end above the beginning, the middle above the ends, the first half above the second, "
               "wavering", "+", "course", 4),
    "wandering": ("cents", 1.0, "course", 1),
    "scoop": ("cents", "+", "slides", 1),
    "slide length": ("ms", 0.0, "slides", 1),
    "slide middle": ("ms after the note begins", "+", "slides", 1),
    "fall": ("cents", "+", "slides", 1),
    "vibrato width": ("cents either side, as far as it is regular", 5.0, "vibrato", 1),
    "vibrato rate": ("turns a second", 0.0, "vibrato", 1),
    "vibrato from": ("seconds", 0.1, "vibrato", 1),
    "vibrato growth": ("width at the end against the beginning", 0.0, "vibrato", 1),
    "vibrato unevenness": ("what is not regular in it, in % of the width", 2.0, "vibrato", 1),
    "level": ("dB", "+", "level", 1),
    "swell": ("dB: the end above the beginning, the middle above the ends, the first half above the second, wavering",
              "+", "swell", 4),
    "unrest": ("dB", 0.1, "swell", 1),
    "swing": ("dB with the vibrato, dB a quarter of a turn after it", "+", "swell", 2),
    "attack": ("dB", "+", "attack", 1),
    "release": ("dB", "+", "attack", 1),
    "air": ("dB under the voice at the beginning, in the middle and at the end", "+", "air", 3),
    "closure": ("ms", 0.0, "consonants", 1),
    "opening": ("ms", 0.0, "consonants", 1),
    "hiss": ("ms", 0.0, "consonants", 1),
    "hum": ("ms", 0.0, "consonants", 1),
    "breath": ("ms", 0.0, "consonants", 1),
}
DIALS = tuple(dict.fromkeys(v[2] for v in HABITS.values()))
SPOKEN = ("closure", "opening", "hiss", "hum", "breath")
COLUMNS = [(k, i) for k, (_, _, _, m) in HABITS.items() for i in range(m)]
AT = {k: [i for i, (q, _) in enumerate(COLUMNS) if q == k] for k in HABITS}
APART = {("level", "higher"): 12.0, ("level", "usual"): 3.0}  # dB: the singers of the sets hardly differ in how much
# louder they get with height, 0.4 to 0.7 dB a semitone; in the few recordings of the stage that we measured 0.5 to 3
BESIDE = 12.0  # notes that what is known of singers in general is worth, for how much something varies


def _kind(p: str) -> str:
    has = phones.has(p)
    return "closure" if "shut" in has else "hum" if has & {"nasal", "lateral", "trill", "tap", "approximant"} else \
        "hiss" if "fricative" in has else "opening"


def _parts(n: Link, d: dict, off: float, loud: bool) -> tuple[np.ndarray, np.ndarray]:
    """The pitch of a note without its vibrato, or its level without its swing, as one number for all of it, four for
    its course, two for its ends; and the rest, at GRID points of its length. The words of a take can say the same thing
    in several ways, a soft attack or a swell that begins low, and here there is only one."""
    long = off - n.at
    note = shape.Note(0, n.at, off, {k: v for k, v in d.items() if k not in ("vibrato", "swing")})
    t = np.linspace(n.at, off, GRID)
    y = (shape.loud if loud else shape.alone)(note, t)
    one, two = ("attack", "release") if loud else ("scoop", "fall")
    b = np.column_stack([np.ones(GRID), shape.spread(np.array(FIVE), (t - n.at) / long) @ MOVES,
                         1 - shape.ease((t - n.at) / (EDGES[one] / 1000)),
                         shape.ease((t - off) / (EDGES[two] / 1000) + 1)])
    hold = GRID * np.array([0, *[0.001] * 4, 0.008, 0.008])
    p = np.linalg.solve(b.T @ b + np.diag(hold), b.T @ y)
    return p, y - b @ p


def _level(n: Link, d: dict, off: float) -> float:
    return float(_parts(n, d, off, True)[0][0]) if "level" in d and off - n.at > 0.06 else 0.0


def _regular(wide: np.ndarray, rate: np.ndarray, t: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """What of a vibrato goes at one pace: its width, that pace, the width as it grows or shrinks evenly; and how much
    there is beside it, against the width. A voice that wavers now and then, now fast and now slow, has not got a
    vibrato of that size."""
    even, f = np.polyval(np.polyfit(t, wide, 1), t), np.arange(3.5, 8.51, 0.05)
    turn = np.concatenate(([0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(t))))
    size = np.abs((wide * np.exp(2j * np.pi * (turn - f[:, None] * t))).mean(1))
    k = int(size.argmax())
    beside = (wide ** 2).mean() - (size[k] / max(1e-6, even.mean())) ** 2 * (even ** 2).mean()
    return float(size[k]), float(f[k]), even, float(np.sqrt(max(0.0, beside)) / max(1e-6, size[k]))


def facts(row: list[Link], said: list[dict]) -> np.ndarray:
    """What a habit can depend on, for every note: 0 is a note of half a second in the middle of everything."""
    offs, out = chain.vowel_ends(row), np.zeros((len(row), len(FACTS)))
    high = [n.midi for n in row if n.midi > 0]  # where the ear hears a vowel and no pitch it is 0
    middle = float(np.median(high)) if high else 0
    for a, b in chain.phrases(row):
        t0, t1 = row[a].at, max(row[b - 1].end, row[a].at + 0.1)
        for k in range(a, b):
            n = row[k]
            x = (n.at - t0) / (t1 - t0)
            p = phones.ID[n.ph or next((m.ph for m in reversed(row[a:k]) if m.ph), "a")]
            jump = (n.midi - row[k - 1].midi) / 12 if k > a and min(n.midi, row[k - 1].midi) > 0 else 0.0
            out[k] = (np.clip(np.log2(max(0.03, offs[k] - n.at) / 0.5), -3, 3), (n.midi - middle) / 12 if n.midi else 0,
                      _level(n, said[k], offs[k]) / 10, x - 0.5, 1 - 4 * (x - 0.5) ** 2, k == a, k == b - 1, not n.ph,
                      max(0, jump), max(0, -jump), phones.VECTORS[p][phones._IDX["height"]] - 0.5)
    return out


def values(row: list[Link], said: list[dict]) -> np.ndarray:
    """What every note does, a column for each number of HABITS; nan where it does not apply."""
    out = np.full((len(row), len(COLUMNS)), np.nan)
    offs = chain.vowel_ends(row)
    for k, (n, d) in enumerate(zip(row, said)):
        long = offs[k] - n.at

        def put(key: str, *v: float) -> None:
            out[k, AT[key]] = v

        for p, s in n.onset:
            if 0.008 < s < 0.4:
                put(_kind(p), 1000 * s)
        if any(p == phones.BREATH for p, _ in n.rest):
            put("breath", 1000 * max(s for p, s in n.rest if p == phones.BREATH))
        if "tune" not in d or long < 0.06:
            continue
        p, rest = _parts(n, d, offs[k], False)
        put("tuning", np.clip(p[0], -150, 150))
        if long > 0.2:
            put("course", *np.clip(p[1:5], -400, 400)), put("wandering", rest[4:-4].std())
        if long > 0.2 or n.ph:
            put("scoop", np.clip(p[5], -500, 300))
        if long > 0.2 or n.end is not None:
            put("fall", np.clip(p[6], -500, 300))
        if (c := d.get("slide")) and k and (not n.ph or all("voiced" in phones.has(p) for p, _ in n.onset)):
            put("slide length", c["ms"]), put("slide middle", c["at"] + c["ms"] / 2)
        if (v := d.get("vibrato")) and long > LONG:
            u = np.linspace(min(0.6, (v.get("from", 0) + v.get("grow", 0)) / long), 0.97, 80)
            wide = np.maximum(shape.course(v["width"], u), 0)
            size, rate, even, uneven = _regular(wide, shape.course(v.get("rate", 5.5), u), u * long)
            put("vibrato width", min(200, size))
            if size > FAINT:
                put("vibrato rate", rate)
                put("vibrato from", min(v["from"] + v["grow"] / 2, 0.8 * long))
                put("vibrato growth", np.clip(max(even[-1], 3) / max(even[0], 3), 0.25, 4))
                put("vibrato unevenness", min(150, 100 * uneven))
                if c := d.get("swing"):
                    db, a = min(6, c["db"]) * wide.mean() / max(1, shape.points(v["width"])[1].max()), c["lag"]
                    put("swing", db * np.cos(2 * np.pi * a), db * np.sin(2 * np.pi * a))
        if "level" in d:
            p, rest = _parts(n, d, offs[k], True)
            put("level", np.clip(p[0], -40, 25))
            if long > 0.2:
                put("swell", *np.clip(p[1:5], -25, 25)), put("unrest", rest[4:-4].std())
            if long > 0.2 or n.ph:
                put("attack", np.clip(p[5], -20, 10))
            if long > 0.2 or n.end is not None:
                put("release", np.clip(p[6], -30, 5))
        if "air" in d:
            put("air", *np.clip(shape.course(d["air"], np.array([0.1, 0.5, 0.9])), -50, 0))
    return out


def _bend(y: np.ndarray, back: bool = False) -> np.ndarray:
    """Into the scale in which habits add up, column by column, and back."""
    out = np.array(y, float)
    for i, (k, _) in enumerate(COLUMNS):
        how = HABITS[k][1]
        if how != "+":
            out[..., i] = np.exp(out[..., i]) - how if back else np.log(np.maximum(out[..., i] + how, 1e-3))
    return out


@dataclass
class Prior:
    """Singers in general, or the performances of the network in general. Rows are 1 and the facts, columns the numbers
    of HABITS."""
    mean: np.ndarray
    between: np.ndarray  # how much singers differ in it
    varies: np.ndarray
    settles: np.ndarray  # how the spread goes with length, an octave of it: long notes are better in tune

    @staticmethod
    def load(whose: str = "singers") -> Prior | None:
        """whose: "singers" or "performer"."""
        d = table(GENERAL).get(whose) if GENERAL.exists() else None
        if not d:
            return None
        p = Prior(**{k: np.array(v) for k, v in d.items()})
        for (key, fact), far in APART.items() if whose == "singers" else ():
            row = p.between[("usual", *FACTS).index(fact)]
            row[AT[key]] = np.maximum(row[AT[key]], far)
        return p

    def save(self, whose: str, f: Path) -> None:
        d = table(f) if f.exists() else {}
        d[whose] = {k: [[float(f"{x:.3g}") for x in r] for r in v] if v.ndim > 1 else [float(f"{x:.3g}") for x in v]
                    for k, v in vars(self).items()}
        f.write_text(json.dumps(d) + "\n", "utf-8")


def _wide(x: np.ndarray, settles: np.ndarray) -> np.ndarray:
    """How much more than usual every note varies, from its length."""
    return 2 ** (np.clip(x[:, [0]], -1, 1.5) * settles)


def learn(x: np.ndarray, y: np.ndarray, prior: Prior | None) -> tuple[np.ndarray, ...]:
    """Of every habit how it depends on the facts, how much it varies, what is left for every note, in units of that,
    and how sure the first is. y is on the scale of _bend."""
    m, c = len(FACTS) + 1, y.shape[1]
    way, varies, left, unsure = np.zeros((m, c)), np.zeros(c), np.full(y.shape, np.nan), np.zeros((m, c))
    for i in range(c):
        a = np.column_stack([np.ones(len(x)), x])
        a[:, 1 + FACTS.index("louder")] *= i not in AT["level"]  # how loud a note is does not depend on that
        much = _wide(x, prior.settles[[i]] if prior else np.zeros(1))[:, 0]
        q = np.isfinite(y[:, i])
        mean = prior.mean[:, i] if prior else np.r_[np.median(y[q, i]) if q.any() else 0.0, np.zeros(m - 1)]
        usual = prior.varies[i] if prior else max(
            1.4826 * float(np.median(np.abs(y[q, i] - mean[0]))) if q.sum() > 2 else 1.0, 1e-3)
        apart = prior.between[:, i] if prior else np.r_[1e3, np.full(m - 1, usual)]
        sd = usual
        for _ in range(3):
            hold = np.diag((sd / np.maximum(apart, 1e-3 * usual)) ** 2)
            aq = a[q] / much[q, None]
            z = y[q, i] / much[q] - aq @ mean
            w = np.ones(q.sum())
            for _ in range(3):  # a note that was read wrongly does not count as much
                back = np.linalg.inv((aq * w[:, None]).T @ aq + hold)
                step = back @ ((aq * w[:, None]).T @ z)
                r = z - aq @ step
                w = 1 / np.maximum(1, np.abs(r) / (2.5 * sd))
            most = 1.4826 * float(np.median(np.abs(r))) if len(r) else 0.0  # not the few that are quite different
            sd = max(1e-3, float(np.sqrt((BESIDE * usual ** 2 + len(r) * most ** 2) / (BESIDE + len(r)))))
        way[:, i], varies[i], unsure[:, i] = mean + step, sd, sd ** 2 * np.diag(back)
        left[q, i] = r / sd
    return way, varies, left, unsure


def _settles() -> np.ndarray:
    return p.settles if (p := Prior.load()) else np.zeros(len(COLUMNS))


@dataclass
class Habit:
    name: str = ""
    about: str = ""
    amount: float = 1.0  # 0 none of it, 1 as measured, above 1 overdone
    dials: dict[str, float] = field(default_factory=dict)  # the same for single kinds of habits, see DIALS
    variety: float = 1.0  # 0: every note does what is usual, 1: they vary as much as the singer's
    chance: float = 0.0  # which note is unusual, and how: 0 the performer knows, 1 as it happened to the singer
    way: np.ndarray | None = None
    varies: np.ndarray | None = None
    left: np.ndarray | None = None  # of the notes that were read: how far each was from what is usual
    seen: np.ndarray | None = None  # and what kind of notes they were
    settles: np.ndarray = field(default_factory=lambda: _settles())

    # -- the file --

    def save(self, path: str | Path) -> None:
        def out(v: np.ndarray, digits: int = 3) -> float | list[float]:
            v = [float(f"{x:.{digits}g}") for x in np.atleast_1d(v)]
            return v[0] if len(v) == 1 else v

        rows = []
        for k, (unit, how, _, _) in HABITS.items():
            i = AT[k]
            d: dict = dict(unit=unit)
            if how == "+":
                d |= dict(usual=out(self.way[0, i]), varies=out(self.varies[i]))
                d["if"] = {f: out(self.way[j + 1, i]) for j, f in enumerate(FACTS) if self._matters(j, i)}
            else:
                d |= dict(usual=out(np.exp(self.way[0, i]) - how), varies=out(np.exp(self.varies[i])))
                d["if"] = {f: out(np.exp(self.way[j + 1, i])) for j, f in enumerate(FACTS) if self._matters(j, i)}
            rows.append(f"  {json.dumps(k)}: {json.dumps(d, ensure_ascii=False)}")
        head = dict(name=self.name, about=self.about, amount=self.amount, variety=self.variety, chance=self.chance,
                    dials={d: self.dials.get(d, 1.0) for d in DIALS})
        text = json.dumps(head, ensure_ascii=False, indent=1).removesuffix("\n}")
        notes = [json.dumps([[round(float(v), 2) for v in s], [None if np.isnan(v) else round(float(v), 1) for v in z]])
                 for s, z in zip(self.seen, self.left)]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text + ',\n "habits": {\n' + ",\n".join(rows) + '\n },\n "notes": [\n  '
                              + ",\n  ".join(notes) + "\n ]\n}\n", "utf-8")

    def _matters(self, j: int, i: list[int]) -> bool:
        return bool((np.abs(self.way[j + 1, i]) > 0.04 * self.varies[i]).any())

    @staticmethod
    def load(path: str | Path) -> Habit:
        d = table(path)
        if not isinstance(d.get("habits"), dict):
            raise ValueError(f"{path} has no habits: vox.manner makes such files")
        way, varies = np.zeros((1 + len(FACTS), len(COLUMNS))), np.zeros(len(COLUMNS))
        dials = d.get("dials", {})
        if strange := [k for k in d["habits"] if k not in HABITS] + [k for k in dials if k not in DIALS]:
            raise ValueError(f"{path}: there is no {strange[0]!r}")
        for k, (_, how, _, m) in HABITS.items():
            x = d["habits"].get(k)
            if x is None:
                raise ValueError(f"{path}: {k!r} is missing; to leave it alone set its dial to 0")
            plain, facts_ = how == "+", x.get("if", {})
            if any(np.size(x.get(q, [])) not in (1, m) for q in ("usual", "varies")):
                raise ValueError(f"{path}: usual and varies of {k!r} need {m} number{'s' * (m > 1)}: {HABITS[k][0]}")
            if strange := [q for q in facts_ if q not in FACTS]:
                raise ValueError(f"{path}: {k} cannot depend on {strange[0]!r}; there are {', '.join(FACTS)}")
            if strange := [q for q, c in facts_.items() if not plain and np.min(c) <= 0]:
                raise ValueError(f"{path}: {strange[0]!r} of {k!r} is a factor, above 0; 1 changes nothing")
            v = {q: np.broadcast_to(np.array(x[q], float), m) for q in ("usual", "varies")}
            way[0, AT[k]] = v["usual"] if plain else np.log(np.maximum(v["usual"] + how, 1e-3))
            varies[AT[k]] = v["varies"] if plain else np.log(np.maximum(v["varies"], 1.0))
            for q, c in facts_.items():
                way[FACTS.index(q) + 1, AT[k]] = c if plain else np.log(c)
        rows = d.get("notes", [])
        left = np.array([[np.nan if v is None else v for v in z] for _, z in rows], float)
        return Habit(d.get("name", ""), d.get("about", ""), d.get("amount", 1.0), dials, d.get("variety", 1.0),
                     d.get("chance", 0.0), way, varies, left.reshape(len(rows), len(COLUMNS)),
                     np.array([s for s, _ in rows], float).reshape(len(rows), len(FACTS)))

    # -- singing with it --

    def dial(self, key: str) -> float:
        return self.amount * self.dials.get(HABITS[key][2], 1.0)

    def _draw(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """For every new note how far it is from the usual: as one of the singer's notes of the same kind was."""
        out = rng.normal(size=(len(x), len(COLUMNS)))
        if self.left is not None and len(self.left) > 7:
            scale = np.array([0.7, 0.4, 0.5, 0.5, 9, 0.5, 0.5, 0.5, 0.5, 0.5, 9])
            for z, q in zip(out, x):
                far = (((self.seen - q) / scale) ** 2).sum(1)
                p = np.exp(-0.5 * (far - far.min()))
                one = self.left[rng.choice(len(p), p=p / p.sum())]
                z[np.isfinite(one)] = one[np.isfinite(one)]
        return np.clip(out, -2.5, 2.5)

    def wishes(self, row: list[Link], was: list[dict], seed: int = 0) -> list[dict]:
        """What a take would have to say for the notes to be sung in this manner. was: how they are sung now."""
        rng = np.random.default_rng(seed + 11)
        x, now, level = facts(row, was), _bend(values(row, was)), AT["level"][0]
        # what the performer does with a note beyond what they do with every such note
        _, _, own, _ = learn(x, now, Prior.load("performer"))
        drawn, c = self._draw(x, rng), np.full(len(COLUMNS), self.chance)
        c[level] = 0  # which notes are strong is always the performer's idea
        left = np.where(np.isfinite(own), ((1 - c) * np.clip(np.nan_to_num(own), -2.5, 2.5) + c * drawn)
                        / np.hypot(1 - c, c), drawn) * self.variety * self.varies * _wide(x, self.settles)
        a = np.column_stack([np.ones(len(x)), x])
        loud = 1 + FACTS.index("louder")
        want = a @ self.way + left
        if self.seen is not None and len(self.seen):  # higher than they were heard, nobody knows how loud somebody is
            high = FACTS.index("higher")
            near = np.clip(x[:, high], self.seen[:, high].min() - 1 / 12, self.seen[:, high].max() + 1 / 12)
            want[:, level] += (near - x[:, high]) * self.way[1 + high, level]
        want[:, level] += np.nanmedian(np.r_[now[:, level] - want[:, level], np.nan if len(row) else 0.0])
        a[:, loud] = np.where(np.isfinite(now[:, level]), now[:, level] + self.dial("level") * (
            want[:, level] - now[:, level]), 0) / 10
        want = np.where(np.arange(len(COLUMNS)) == level, want, a @ self.way + left)
        there = np.where(np.isfinite(now), now, a @ self.way)
        dials = np.array([self.dial(k) for k, _ in COLUMNS])
        want = there + dials * (want - there)
        return [self._say(n, d, *(dict(zip(HABITS, (y[AT[k]] for k in HABITS))) for y in v), off)
                for n, d, off, *v in zip(row, was, chain.vowel_ends(row), _bend(want, True), _bend(now, True))]

    def _say(self, n: Link, was: dict, v: dict[str, np.ndarray], now: dict[str, np.ndarray], off: float) -> dict:
        """One note's wishes from the numbers of its habits. now: what they are in the performance."""
        long = off - n.at

        def one(key: str, digits: int = 0) -> float:
            return round(float(v[key][0]), digits or None)

        def has(key: str) -> bool:
            return bool(np.isfinite(now[key][0]))

        def points(key: str, rest: str, digits: int) -> list:
            """The course as the habit has it, and on it the smaller movements of the performance, in its size."""
            at = np.array(sorted({*FIVE, *(x for x, _ in was[key])} if isinstance(was.get(key), list) else FIVE))
            fine = np.interp(at, np.linspace(0, 1, GRID), _parts(n, was, off, key == "swell")[1])
            fine *= np.clip(v[rest][0] / max(0.01, now[rest][0]), 0, 3)
            y = shape.spread(np.array(FIVE), at) @ MOVES @ v[key] + fine
            return [[round(float(q), 3), round(float(z), digits or None)] for q, z in zip(at, y)]

        def ends(*keys: tuple[str, str, float]) -> None:
            for key, main, least in keys:
                x = float(v[key][0]) if has(key) else 0.0
                out[key] = {main: round(x, 1 if least < 1 else None), "ms": min(EDGES[key], round(600 * long))
                            } if abs(x) > least else 0

        out: dict = {}
        if "tune" not in was:
            return out
        if self.dial("tuning") or self.dial("course") or self.dial("scoop"):
            out["tune"] = one("tuning")
            out["course"] = points("course", "wandering", 0) if has("course") else 0
            ends(("scoop", "from", 8), ("fall", "to", 8))
        if has("slide length") and self.dial("slide length"):
            ms = float(np.clip(one("slide length"), 25, 600))
            out["slide"] = dict(ms=round(ms), at=round(one("slide middle") - ms / 2))
        if has("vibrato width") and self.dial("vibrato width"):
            wide, grow = max(0.0, float(v["vibrato width"][0])), float(np.clip(v["vibrato growth"][0], 0.25, 4))
            begin = float(np.clip(v["vibrato from"][0], 0.05, 0.6 * long))
            soft = min(0.4, 1.4 * begin, 0.5 * long)
            a = min(0.6, (max(0.0, begin - soft / 2) + soft) / long)  # width and growth are those of what follows
            ends_ = wide + (np.array([0.0, 1.0]) - (a + 0.97) / 2) * 2 * wide * (grow - 1) / (grow + 1) / (0.97 - a)
            out["vibrato"] = {"width": [[0.0, round(max(0.0, ends_[0]))], [1.0, round(max(0.0, ends_[1]))]],
                              "from": round(max(0.0, begin - soft / 2), 2), "grow": round(max(0.05, soft), 2),
                              "fade": 0.08, "rate": round(float(np.clip(v["vibrato rate"][0], 3, 9)), 2),
                              "vary": max(0, min(100, round(v["vibrato unevenness"][0] / (0.95 * long ** 0.75))))
                              } if wide > 6 else 0  # the longer a note, the more an uneven pace adds up
        if "level" in was:
            if self.dial("level") or self.dial("swell") or self.dial("attack"):
                out["level"] = one("level", 1)
                out["swell"] = points("swell", "unrest", 1) if has("swell") else 0
                ends(("attack", "from", 0.3), ("release", "to", 0.3))
            wave = out.get("vibrato", was.get("vibrato"))
            if has("swell") and self.dial("swing") and wave and shape.middle(wave.get("width", 0)) > 6:
                a, b = v["swing"]
                full = shape.points(wave["width"])[1]  # how far it swings where the vibrato is widest
                out["swing"] = dict(db=round(float(np.hypot(a, b) * full.max() / max(1, full.mean())), 1),
                                    lag=round(float(np.arctan2(b, a) / 2 / np.pi) % 1, 2))
        if has("air") and self.dial("air"):
            out["air"] = [[0.1, one("air")], [0.5, round(float(v["air"][1]))], [0.9, round(float(v["air"][2]))]]
        return out

    def speak(self, row: list[Link], only: range) -> None:
        """Consonants and breaths as long as the singer's; in place, before anything is sung. Which one is longer than
        another is left to the plan."""
        now = _bend(values(row, [{} for _ in row]))
        for key in SPOKEN:
            i, amount = AT[key][0], self.dial(key)
            q = np.isfinite(now[:, i]) & np.isin(np.arange(len(row)), only)
            if not amount or not q.any():
                continue
            x = np.column_stack([np.ones(len(row)), facts(row, [{} for _ in row])])[q]
            much = float(np.clip(np.exp(amount * np.mean(x @ self.way[:, i] - now[q, i])), 0.5, 2.0))
            for n in (row[k] for k in only):
                if key == "breath":
                    n.rest = [(p, d * much if p == phones.BREATH else d) for p, d in n.rest]
                else:
                    n.onset = [(p, d * much if _kind(p) == key else d) for p, d in n.onset]


def amount(text: str) -> tuple[str, float]:
    """anna.json:1.5 is a file, and one and a half times as much of it as it says."""
    file, much = re.fullmatch(r"(.*?)(?::(\d*\.?\d+))?", text).groups()
    return file, float(much or 1)


def asked(what: str | dict, at: str | Path = ".") -> Habit:
    """FILE.json, looked for in the folder `at`, or FILE.json:1.5. Or {"like": one of these, "climb": 2.4}: with so many
    dB a semitone in the place of those of the file."""
    if isinstance(what, dict):
        if odd := set(what) - {"like", "climb"}:
            raise ValueError(f'habits have no {sorted(odd)[0]!r}; they have "like", a file, and "climb"')
        h = asked(what["like"], at)
        if "climb" in what:
            h.way[1 + FACTS.index("higher"), AT["level"]] = 12 * float(what["climb"])
        return h
    file, much = amount(what)
    h = Habit.load(Path(at) / file)
    h.amount *= much
    return h


def read(parts: list[tuple[list[Link], list[dict]]], name: str = "", prior: Prior | None = None) -> Habit:
    """The habits behind some lines, each given as its notes and what they say."""
    x, y = (np.concatenate([f(*p) for p in parts]) for f in (facts, values))
    way, varies, left, _ = learn(x, _bend(y), prior)
    sung = sum(r[-1].end - r[0].start for r, _ in parts if r)
    keep = np.isfinite(y[:, AT["tuning"][0]])
    held = int(np.isfinite(y[:, AT["vibrato width"][0]]).sum())
    about = f"{len(parts)} line{'s' * (len(parts) > 1)}, {sung:.0f} s, {len(x)} notes, {held} of them held"
    return Habit(name, about, way=way, varies=varies, left=left[keep], seen=x[keep])


def climb(parts: list[tuple[list[Link], list[dict]]]) -> tuple[float, float] | None:
    """By how many dB a semitone the higher notes of some lines are louder, all else being equal, and how sure that is.
    Nothing where fewer than eight notes have a level or all of them lie within two semitones."""
    x, y = (np.concatenate([f(*p) for p in parts]) for f in (facts, values))
    i, j = AT["level"][0], 1 + FACTS.index("higher")
    q = np.isfinite(y[:, i])
    if q.sum() < 8 or 12 * np.ptp(x[q, j - 1]) <= 2:
        return None
    way, _, _, unsure = learn(x, _bend(y), Prior.load())
    return float(way[j, i] / 12), float(np.sqrt(unsure[j, i]) / 12)


def beside(row: list[Link], said: list[dict], hole: range) -> Habit:
    """The habits of the notes around a hole; those in it are not the singer's."""
    rest = [replace(n, onset=[], rest=[]) if k in hole else n for k, n in enumerate(row)]
    return read([(rest, [{} if k in hole else d for k, d in enumerate(said)])], "own", Prior.load())


def general(singers: list[list[tuple[list[Link], list[dict]]]]) -> Prior:
    """What is common to singers, and how far they are apart in it."""
    seen = [[np.concatenate([f(*p) for p in parts]) for f in (facts, values)] for parts in singers]
    prior, settles, long = None, np.zeros(len(COLUMNS)), np.concatenate([x[:, 0] for x, _ in seen])
    bins = [(a, b) for a, b in ((-9, -1), (-1, -0.3), (-0.3, 0.3), (0.3, 1), (1, 9))]
    for _ in range(25):  # what one singer's few notes leave open is not a difference between singers
        ways, varied, left, unsure = zip(*(learn(x, _bend(y), prior) for x, y in seen))
        mean = np.mean(ways, 0)
        for i, r in enumerate(np.concatenate(left).T):
            got = [(np.median(long[q]), np.log2(np.median(np.abs(r[q])) + 1e-3)) for a, b in bins
                   if (q := (long >= a) & (long < b) & np.isfinite(r)).sum() > 60]
            if len(got) > 2 and prior:
                settles[i] = np.clip(settles[i] + 0.5 * np.polyfit(*np.clip(np.array(got).T, -9, 1.5), 1)[0], -0.8, 0.8)
        prior = Prior(mean, np.sqrt(np.mean((np.array(ways) - mean) ** 2 + unsure, 0)), np.median(varied, 0),
                      settles.copy())
    return prior


@plainly
def main() -> None:
    from . import example, take
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=new(".json"))
    a.add_argument("sources", nargs="+", type=Path, help="recordings of one singer alone, or takes read from them")
    a.add_argument("--lang", default="")
    a.add_argument("--name", default="")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.device != "cpu":
        from . import polite
        polite.claim()
    parts = []
    for f in o.sources:
        if f.suffix == ".json":
            parts.append(take.rows(take.load(f)))
        else:  # the words may lie beside it, as for vox.adopt
            words = f.with_suffix(".txt")
            e = example.listen(f, o.lang, words.read_text("utf-8") if words.exists() else "", o.device)
            parts.append(take.heard(e)[:2])
    h = read(parts, o.name, Prior.load())
    h.save(o.out)
    usual = _bend(h.way[0], True)
    print(f"{h.about}: vibrato {usual[AT['vibrato width'][0]]:.0f} cents, {usual[AT['vibrato rate'][0]]:.1f} Hz, "
          f"after {usual[AT['vibrato from'][0]]:.2f} s")


if __name__ == "__main__":
    main()

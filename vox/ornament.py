"""Ornaments: trills, appoggiaturas, mordents, turns, runs of small notes and the trillo, as numbers.

The performer knows no ornaments: it has learnt a line for every written note and sings that. Here the ornament is drawn
over its line. For every moment it is said where the voice is, in cents beside the written note, how much of the
singer's own movement goes on meanwhile, and how loud it is. The written note keeps its place and its length, so the
time of the words and of the players stays what it was. ORNAMENTS.md has every number with its unit, and where the usual
ones were measured.

What is asked of a note is a dict, {"trill": {"hold": 0.3, "rate": 7}}; the name of a sign, "+", "tr", "port de voix";
or "none". The score asks by its signs and small notes, and a take, or "notes" in piece.json, says more, or other. What
is left open comes from a style: french, italian or modern, see Style.ornaments in sing.py.
"""

from __future__ import annotations

import numpy as np

from . import chain
from .audio import FPS
from .chain import Link
from .paths import table
from .shape import Note, ease

# What can be said, and what is taken where neither the note nor the style says anything
KINDS: dict[str, dict] = {
    "trill": dict(begin="above", hold=0.4, most=600, rate=6.5, quicken=1.0, to=None, over=0, under=0, end="stop",
                  last=80, down=None, grow=0, weight=0.0, level=0.0, swing=0.0, still=0.7, vary=5),
    "appoggiatura": dict(side="above", to=None, hold=0.5, most=700, early=0, slide=70, weight=1.5, still=0.5),
    "mordent": dict(side="below", to=None, at=None, times=1, ms=130, weight=0.0),
    "turn": dict(first="above", to=None, down=None, at=0.5, ms=360),
    "run": dict(notes=[], ms=80, early=0, weight=0.0),
    # the middle of twenty singers of VocalSet; how much it quickens differs from one to the next
    "trillo": dict(hold=0.2, rate=5.5, quicken=1.0, deep=7.5, dip=0, last=140, vary=5),
}
MAIN = "like"  # the key a bare word stands for: "trill": "french"
WORDS = {"begin": ("above", "main"), "side": ("above", "below"), "first": ("above", "below"),
         "end": ("plain", "stop", "turn", "anticipate")}

# Over a semitone all go beyond their notes, as the singers of Atys do: 100 cents are no wider than a vibrato.
STYLES: dict[str, dict] = {
    # the soloists of a recording of Lully's Atys, 501 notes with a sign; levels from 11 notes parted from the players.
    # In its choirs about half of a part shakes at a sign (a quarter to two thirds), the others hold the upper note
    "french": {"trill": dict(begin="above", hold=0.45, most=900, rate=6.8, quicken=1.0, over=(28, -50), under=(70, 73),
                             end="stop", last=140, weight=2.5, swing=0.3, still=0.5),
               "appoggiatura": dict(hold=0.33, most=650, slide=150, weight=0.5),
               "who": "some"},
    # NOT measured: the shape is that of Tosi's Opinioni, 1723: prepared from above, even, of the two notes and not
    # wider, "moderately quick"; the numbers in it are the usual ones
    "italian": {"trill": dict(begin="above", hold=0.3, most=600, rate=6.2, over=(28, 0), under=(70, 0), end="stop",
                              last=80, weight=1.5),
                "appoggiatura": dict(hold=0.5, most=900, slide=80, weight=1.5)},
    # nineteen singers of VocalSet, trills on one note: from the main note, opening over the first turns. What is not in
    # such an exercise (the end, appoggiaturas) is the usual
    "modern": {"trill": dict(begin="main", hold=0.0, most=0, rate=5.6, quicken=1.0, over=(28, 3), under=(70, 3),
                             grow=400, swing=0.4, vary=8)},
}
LANGS = dict(fr="french", it="italian", la="italian")  # the usual style of a language; modern for all others

# names of signs, and what they are. A number inside counts more than that of the style.
SIGNS: dict[str, dict] = {
    "trill": {"trill": {}},
    "mordent": {"mordent": {}},
    "short trill": {"trill": {"hold": 0.0, "most": 0}},
    "turn": {"turn": {}},
    "inverted turn": {"turn": {"first": "below"}},
    "trillo": {"trillo": {}},
    "appoggiatura": {"appoggiatura": {}},
    "port de voix": {"appoggiatura": {"side": "below", "hold": 0.33, "early": 60}, "mordent": {}},
    "coulé": {"appoggiatura": {"side": "above", "hold": 0.25, "most": 130, "weight": 0.0}},
    "none": {},
}
ALIKE = {"+": "trill", "t": "trill", "tr": "trill", "tremblement": "trill", "cadence": "trill", "pincé": "mordent",
         "pince": "mordent", "coule": "coulé", "port-de-voix": "port de voix", "tour de gosier": "turn", "": "none"}
XML = {"trill-mark": "trill", "wavy-line": "trill", "shake": "trill", "inverted-mordent": "short trill",
       "mordent": "mordent", "turn": "turn", "delayed-turn": "turn", "inverted-turn": "inverted turn",
       "delayed-inverted-turn": "inverted turn"}
CHOIR = dict(who="all", alike=0.5, others="lean")
STYLE_KEYS = ("like", *KINDS, *CHOIR, "voice")


# ---- what is asked ---------------------------------------------------------------------------------------------------

def check(kind: str, d: dict) -> dict:
    """Says what is wrong rather than leaving it out in silence."""
    if kind not in KINDS:
        raise ValueError(f"no ornament {kind!r}; there are {', '.join(KINDS)}")
    if not isinstance(d, dict):
        one = next(iter(KINDS[kind]))
        raise ValueError(f'{kind} is {d!r}; it needs numbers, {{"{one}": ...}}, or 0 for none')
    for k, v in d.items():
        if k != MAIN and k not in KINDS[kind]:
            raise ValueError(f"{kind} has no {k!r}; it has {', '.join(KINDS[kind])}")
        if k in WORDS and v not in WORDS[k]:
            raise ValueError(f"{kind}: {k} is one of {', '.join(WORDS[k])}, not {v!r}")
        if k == MAIN and v not in STYLES:
            raise ValueError(f"no style of ornaments {v!r}; there are {', '.join(STYLES)}")
        if k not in (*WORDS, MAIN, "notes") and not isinstance(v, (int, float)) and v is not None:
            if not (k in ("over", "under") and isinstance(v, (list, tuple)) and len(v) == 2):  # see full()
                raise ValueError(f"{kind}: {k} is {v!r}, which is no number")
        if k in ("rate", "quicken", "ms", "slide", "times") and v <= 0:
            raise ValueError(f"{kind}: {k} is {v!r} and has to be above 0")
    return d


def said(what: str | dict | int | None) -> dict[str, dict]:
    """A sign, or numbers, as {kind: numbers}. 0 is none; {"trill": 0} takes only the trill away."""
    if isinstance(what, str) or not what:
        name = ALIKE.get((what or "").strip(), (what or "").strip())
        if name not in SIGNS:
            raise ValueError(f"no ornament {what!r}; there are {', '.join(SIGNS)}")
        return {k: dict(v) for k, v in SIGNS[name].items()}
    if not isinstance(what, dict):
        raise ValueError(f"an ornament is a name or {{kind: numbers}}, not {what!r}")
    out = {}
    for kind, d in what.items():
        d = {} if d is True or d == 1 else {MAIN: d} if isinstance(d, str) else d
        check(kind, d or {})
        if d or d == {}:
            out[kind] = dict(d)
    return out


def over(was: str | dict | None, wish: str | dict | int | None) -> str | dict | int | None:
    """One wish over another: a name is a new ornament, numbers change the one that is there."""
    if not isinstance(wish, dict):
        return wish
    out = dict(was if isinstance(was, dict) else said(was))
    for kind, d in wish.items():
        out[kind] = {**out[kind], **d} if isinstance(d, dict) and isinstance(out.get(kind), dict) else d
    return out


def style(what: str | dict | None, lang: str = "") -> dict:
    """The name of a style, or {"like": NAME, "trill": {...}, "who": "one", ...}; without either that of the
    language. With "none" the signs of the score are left out, with "trill": 0 those for a trill. voice: which of how
    many singers of the part this is."""
    d = {"like": what} if isinstance(what, str) else dict(what or {})
    if odd := set(d) - set(STYLE_KEYS):
        raise ValueError(f"ornaments have no {sorted(odd)[0]!r}; they have {', '.join(STYLE_KEYS[:-1])}")
    name = d.pop("like", None) or LANGS.get(lang, "modern")
    if name != "none" and name not in STYLES:
        raise ValueError(f"no style of ornaments {name!r}; there are none, {', '.join(STYLES)}")
    if not (isinstance(d.get("who", 1), int) or d["who"] in ("all", "some", "one")):
        raise ValueError(f"who is all, some, one or a number, not {d['who']!r}")
    if d.get("others", "lean") not in ("lean", "plain"):
        raise ValueError(f"others is lean or plain, not {d['others']!r}")
    has = STYLES.get(name, {})
    out: dict = CHOIR | {k: v for k, v in has.items() if k in CHOIR} | {"like": name, "voice": (0, 1)}
    out["without"] = [kind for kind in KINDS if kind in d and d[kind] in (0, "none")]  # False is 0 as well
    for kind in out["without"]:
        del d[kind]
    for kind in KINDS:
        out[kind] = {**has.get(kind, {}), **check(kind, d.pop(kind, None) or {})}
    return out | d


def asked_by(text: str | None) -> str | dict | None:
    """What a command line says: a style, or a file with numbers."""
    what = table(text) if text and text.endswith(".json") else text
    style(what)
    return what


def full(ask: dict[str, dict], how: dict, up: float | None = None, down: float | None = None) -> dict[str, dict]:
    """Every number of what is asked: its own, else those of the style, else the usual ones. up and down: cents to the
    next step of the key."""
    out = {}
    for kind, d in ask.items():
        like = STYLES[d[MAIN]].get(kind, {}) if d.get(MAIN) in STYLES else how.get(kind, {})
        v = KINDS[kind] | like | {k: x for k, x in d.items() if k != MAIN}
        steps = dict(above=up or 200, below=-abs(down or 200))
        if "down" in v and v["down"] is None:
            v["down"] = steps["below"]
        if "to" in v and v["to"] is None:
            v["to"] = steps[v.get("side", "above")]
        for k in ("over", "under"):  # of a style: for a semitone, and for a whole tone
            if isinstance(v.get(k), (list, tuple)):
                v[k] = round(float(np.interp(abs(v["to"]), (100, 200), v[k])))
        out[kind] = v
    return _one_trill(out, ask["trill"]) if "trill" in out else out


def _one_trill(d: dict[str, dict], own: dict) -> dict[str, dict]:
    """What is asked together with a trill becomes a part of it: an appoggiatura from above is its held first note, a
    turn or a mordent its end. A trillo takes its place. own: what is said of the trill itself, which counts more."""
    d = dict(d)
    if "trillo" in d:
        del d["trill"]
        return d
    more: dict = {}
    if "appoggiatura" in d and d["appoggiatura"]["to"] > 0:
        a = d.pop("appoggiatura")
        more |= {"begin": "above"} | {k: a[k] for k in ("to", "hold", "most", "weight", "still")}
    ends = [d.pop(k) for k in ("mordent", "turn") if k in d]
    for v in ends:
        down = v["down"] if "down" in v else v["to"]
        more |= {"last": v["ms"] / 2 if "down" in v else v["ms"]} | ({"down": down} if down < 0 else {})
    d["trill"] = d["trill"] | {k: v for k, v in more.items() if k not in own} | ({"end": "turn"} if ends else {})
    return d


def graces(notes: list[dict]) -> dict[str, dict]:
    """The small notes before a written one: rows with cents beside it and whether they are struck through."""
    if len(notes) > 1:
        return {"run": {"notes": [g["cents"] for g in notes]}}
    if not notes or not notes[0]["cents"]:
        return {}
    c = notes[0]["cents"]
    if abs(c) > 200:  # a leap is touched, not leant on
        return {"run": {"notes": [c]}}
    short = dict(most=110, weight=0.0) if notes[0].get("slash") else {}
    return {"appoggiatura": {"side": "above" if c > 0 else "below", "to": c} | short}


def sign(n: dict) -> dict[str, dict]:
    """What the score asks of a note, a row of score.musicxml: by its signs and the small notes before and after it."""
    ask: dict[str, dict] = {}
    for s in n.get("signs", []):
        ask |= said(s)
    if "trill" in ask:
        if n.get("graces"):  # a small note before a trill is its first note
            ask["trill"]["begin"] = "above" if n["graces"][-1]["cents"] > 0 else "main"
        if n.get("after"):
            ask["trill"]["end"] = "turn"
    elif n.get("graces"):
        ask |= graces(n["graces"])
    return ask


def steps(pitches: list[int], k: int) -> tuple[int, int]:
    """Semitones from a note up and down to the next steps, guessed from what is sung nearest to it."""
    out = []
    for side in (1, -1):
        far = [min((abs(j - k) for j, m in enumerate(pitches) if (m - pitches[k] - side * s) % 12 == 0), default=1e9)
               for s in (1, 2)]
        out.append(1 if far[0] < far[1] else 2)
    return out[0], out[1]


def asked(pitches: list[int], signs: list[dict] | None, wishes: list | None, how: dict, complete: bool = False,
          seed: int = 0) -> list[dict]:
    """The ornament of every note, with all its numbers, or {}. signs: of the score, "ask", "up" and "down"; wishes: of
    a take. complete: the wishes are all there is, and this singer's own."""
    signs, wishes = signs or [{}] * len(pitches), wishes or [None] * len(pitches)
    out = []
    for k, (x, w) in enumerate(zip(signs, wishes)):
        ask = {} if complete or how["like"] == "none" else x.get("ask") or {}
        ask = {kind: d for kind, d in ask.items() if kind not in how["without"]}
        ask = said(ask if w is None else over(ask, w))
        guess = steps(pitches, k) if ask and not x.get("up") else (0, 0)
        out.append(full(ask, how, 100 * (x.get("up") or guess[0]), 100 * (x.get("down") or guess[1])) if ask else {})
    return out if complete else of_voice(out, how, seed)


def of_voice(asks: list[dict], how: dict, seed: int = 0) -> list[dict]:
    """Where several sing a part: which of them have the ornament, and how far apart they are."""
    k, n = how["voice"]
    if n < 2:
        return asks
    many = dict(all=n, one=1, some=(n + 1) // 2).get(how["who"], how["who"])
    far = 1.0 - float(how["alike"])
    rng = np.random.default_rng([seed, 11])
    own = float(np.exp(0.10 * far * rng.normal()))  # one has a quicker trill than another, all through
    out = []
    for d in asks:
        a, b, c = np.clip(rng.normal(size=3), -2, 2)
        d = {q: dict(v) for q, v in d.items()}
        if k >= many and (t := d.pop("trill", None)) and how["others"] == "lean" and t["begin"] == "above":
            d["appoggiatura"] = KINDS["appoggiatura"] | {q: t[q] for q in ("to", "hold", "most", "weight", "still")}
        if k >= many:
            d = {q: v for q, v in d.items() if q == "appoggiatura" and how["others"] == "lean"}
        for v in d.values():
            if "rate" in v:
                v["rate"] = round(v["rate"] * own * float(np.exp(0.04 * far * a)), 2)
            for q, much in (("hold", 0.35), ("most", 0.35)):
                if v.get(q):
                    v[q] = round(v[q] * float(np.exp(much * far * b)), 3)
            if "over" in v:
                v["over"] = round(v["over"] + 25 * far * float(c))
        out.append(d)
    return out


# ---- the curves ------------------------------------------------------------------------------------------------------

class Line:
    """What one ornament makes of a note. t: seconds after its vowel begins; z: cents beside the written note; own: how
    much of the singer's own movement stays; db: louder or softer."""

    def __init__(self, t: np.ndarray, long: float, after: float = 0.0, seed: int = 0) -> None:
        self.t, self.long, self.after = t, long, after
        self.z, self.own, self.db = np.zeros(len(t)), np.ones(len(t)), np.zeros(len(t))
        self.rng = np.random.default_rng([seed, 5])
        self.a = 0.0  # up to where it is taken
        self.early = 0.0  # what it takes from the time before
        self.turns = self.rate = 0.0  # of a trill
        self.stays = False  # its last note is the next one already

    def between(self, a: float, b: float, soft: float = 0.03) -> np.ndarray:
        """1 from a to b, with edges of `soft` seconds around them."""
        return ease((self.t - a) / soft + 0.5) * (1 - ease((self.t - b) / soft + 0.5))

    def trill(self, v: dict) -> None:
        free, r = self.long - self.a, float(v["rate"])
        last = 0.0 if v["end"] == "plain" else min(v["last"] / 1000, 0.35 * free)
        hold = min(v["hold"] * free, v["most"] / 1000, max(0.0, free - last - 1.6 / r))
        s0, s1 = self.a + hold, self.long - last
        top, bottom = v["to"] + v["over"], -v["under"]
        mid, half = 0.5 * (top + bottom), max(1.0, 0.5 * (top - bottom))
        first = v["to"] if v["begin"] == "above" else 0.0

        def phase(z: float) -> float:
            return float(np.arccos(np.clip((z - mid) / half, -1, 1))) / (2 * np.pi)

        p0 = phase(first) if v["begin"] == "above" else 1 - phase(first)
        q = float(v["quicken"])
        grows = (q - 1) / np.log(q) if abs(q - 1) > 1e-3 else 1.0
        want = r * grows * (s1 - s0)  # turns there is time for; it stops where it comes by the written note
        n = min((k + e - p0 for k in range(int(want) + 3) for e in (phase(0.0), 1 - phase(0.0)) if k + e - p0 > 0.4),
                key=lambda x: abs(x - want))
        self.turns, self.rate = n, r * n / want  # what it really has
        u = np.clip((self.t - s0) / max(1e-3, s1 - s0), 0, 1)
        turn = p0 + n * ((q ** u - 1) / (q - 1) if abs(q - 1) > 1e-3 else u)
        knots = np.arange(0, turn[-1] + 2)
        uneven = np.interp(turn, knots, np.exp(np.clip(self.rng.normal(size=len(knots)), -2, 2) * v["vary"] / 100))
        wave = np.cos(2 * np.pi * turn)
        on = (self.t >= s0) & (self.t < s1)
        wide = 0.35 + 0.65 * ease((self.t - s0) / max(1e-3, v["grow"] / 1000))  # from its first note on
        come = ease((self.t - self.a) / 0.03 + 0.5) if self.a else 1.0  # after what was sung before it
        moves = first + wide * (mid + half * uneven * wave - first)
        self.z += np.where(self.t < s0, first * come, np.where(on, moves, 0.0))
        shake = self.between(s0, s1)
        held = self.between(self.a if self.a else -1, s0) if hold > 0 else 0.0
        self.own *= (1 - shake) * (1 - v["still"] * held)
        self.db += v["weight"] * held + shake * (v["level"] + v["swing"] * wave)
        if v["end"] == "turn":
            self.z += v["down"] * self.between(s1, s1 + 0.5 * last)
        elif v["end"] == "anticipate" and self.after:
            self.z += self.after * ease((self.t - s1) / 0.04 + 0.5)
            self.stays = True
        self.own *= 1 - self.between(s1, self.long) * (v["end"] in ("turn", "anticipate"))
        self.a = self.long

    def appoggiatura(self, v: dict) -> None:
        self.early = v["early"] / 1000
        long = min(v["hold"] * self.long, v["most"] / 1000, max(0.0, self.long - 0.06))
        there = 1 - ease((self.t - long) / max(1e-3, v["slide"] / 1000) + 0.5)
        self.z += v["to"] * there
        self.own *= 1 - v["still"] * there
        self.db += v["weight"] * there
        self.a = long + 0.5 * v["slide"] / 1000

    def mordent(self, v: dict) -> None:
        one = v["ms"] / 1000
        a = self.a if v["at"] is None else v["at"] * self.long
        n = max(1, min(int(v["times"]), int((self.long - a) / one)))
        on = (self.t >= a) & (self.t < a + n * one)
        self.z += np.where(on, v["to"] * (0.5 - 0.5 * np.cos(2 * np.pi * (self.t - a) / one)), 0)
        here = self.between(a, a + n * one)
        self.own *= 1 - here
        self.db += v["weight"] * here
        self.a = max(self.a, a + n * one)

    def turn(self, v: dict) -> None:
        each = min(v["ms"] / 1000, 0.8 * self.long) / 4
        a = min(max(self.a, v["at"] * self.long), self.long - 4 * each)
        ways = (v["to"], v["down"]) if v["first"] == "above" else (v["down"], v["to"])
        for k, c in zip((0, 2), ways):
            self.z += c * self.between(a + k * each, a + (k + 1) * each, 0.8 * each)
        self.own *= 1 - self.between(a, a + 4 * each)
        self.a = a + 4 * each

    def run(self, v: dict) -> None:
        """Small notes, one after the other, and then the written one."""
        self.early = v["early"] / 1000
        n = len(v["notes"])
        each = min(v["ms"] / 1000, 0.7 * self.long / max(1, n))
        a = self.a - self.early
        for k, c in enumerate(v["notes"]):
            self.z += c * self.between(a + k * each if k else a - 1, a + (k + 1) * each, min(0.05, 0.7 * each))
        here = self.between(a - 1, a + n * each)
        self.own *= 1 - here
        self.db += v["weight"] * here
        self.a = max(self.a, a + n * each)

    def trillo(self, v: dict) -> None:
        """One note struck again and again: the level opens and closes, the pitch hardly moves."""
        last, r, q = v["last"] / 1000, float(v["rate"]), float(v["quicken"])
        a, b = self.a + v["hold"] * (self.long - self.a), self.long - last
        u = np.clip((self.t - a) / max(1e-3, b - a), 0, 1)
        grows = (q - 1) / np.log(q) if abs(q - 1) > 1e-3 else 1.0
        n = max(1, round(r * grows * (b - a)))
        turn = n * ((q ** u - 1) / (q - 1) if abs(q - 1) > 1e-3 else u)
        shut = (0.5 - 0.5 * np.cos(2 * np.pi * turn)) ** 2
        self.db -= v["deep"] * shut
        self.z += v["dip"] * shut
        self.own *= 1 - self.between(a, b)
        self.a = self.long


ORDER = ("run", "appoggiatura", "mordent", "turn", "trillo", "trill")  # what comes first in a note


def draw(d: dict[str, dict], t: np.ndarray, long: float, after: float = 0.0, seed: int = 0) -> Line:
    """The ornament of a note that lasts `long` seconds from t = 0. after: cents to the next note, 0 if none follows."""
    x = Line(t, long, after, seed)
    for kind in sorted(d, key=ORDER.index):
        getattr(x, kind)(d[kind])
    return x


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, r, mode="edge"), k / k.sum(), "valid")


def lay(row: list[Link], asks: list[dict], f0: np.ndarray, loud: np.ndarray, noise: np.ndarray, seed: int = 0
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ornaments of a line over what the performer sings. asks: for every note its {kind: numbers}, or {}."""
    f0, loud, noise = (np.asarray(x, float).copy() for x in (f0, loud, noise))
    n, had = len(f0), f0.copy()
    x = 6900 + 1200 * np.log2(np.maximum(had, 20) / 440)
    notes: list[Note] = [y for a, b in chain.phrases(row) for y in chain.notes(row[a:b], asks[a:b], a)]
    for k, (y, d) in enumerate(zip(notes, asks)):
        if not d:
            continue
        after = 0.0 if y.last or k + 1 == len(notes) else 100.0 * (notes[k + 1].midi - y.midi)
        lo, hi = max(0, int((min(y.onset, y.at) - 0.35) * FPS)), min(n, int((y.off + 0.15) * FPS) + 1)
        t = (np.arange(lo, hi) + 0.5) / FPS - y.at
        o = draw(d, t, y.long, after, seed + k)
        start = -o.early
        spoken = y.onset < y.at - 0.02  # the way to the first note is gone while a consonant sounds
        come = min(y.onset - y.at, start - 0.03) if spoken or y.first else start - 0.055
        w = ease((t - come) / max(0.03, start + 0.012 * (not spoken) - come))
        w = w * (1 - ease((t - y.long) / 0.05) if o.stays else 1 - ease((t - y.long) / 0.04 + 1))
        beside = x[lo:hi] - 100.0 * y.midi
        mine = 150 * np.tanh(beside / 150) * ease((t - 0.04) / 0.1) * o.own
        new = beside + w * (o.z + mine - beside)
        sung = had[lo:hi] > 0
        f0[lo:hi] = np.where(sung & (w > 1e-6), 440 * 2 ** ((new + 100.0 * y.midi - 6900) / 1200), f0[lo:hi])
        up = w * (o.db - (1 - o.own) * (loud[lo:hi] - _blur(loud[lo:hi], 7.0)) * (np.abs(t - 0.5 * y.long)
                                                                                < 0.5 * y.long - 0.04))
        loud[lo:hi] += np.where(sung, up, 0)
        noise[lo:hi] += np.where(sung, up, 0)
    return f0, loud, noise

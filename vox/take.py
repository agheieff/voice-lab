"""A take: one performance of one line as a text file, a note a line, that a musician can read and change.

    python -m vox.take RECORDING OUT.json --lang it --words "cara sposa, amante cara" [--detail 1]

writes down what somebody sang; vox.render --write-take does it with what the networks sing, and vox.render --take
sings what is written. A note may say as much or as little as one likes: what it says is done, what it leaves out is
the performer's own idea. TAKES.md has every key with its unit.

How a wish meets the performer's curves: these are first read into the same words, note by note. What a note says takes
the place of what was read there, and the difference between the two descriptions is added to the curves. So everything
nobody asked for, down to the trembling of a single vibrato turn, stays as it was.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field, fields, replace
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import chain, fit, ornament, phones, say, school, shape
from .audio import FPS
from .chain import Link
from .paths import new, plainly, table
from .rmvpe import fill
from .score import Song, Syllable

if TYPE_CHECKING:
    from .example import Example
    from .manner import Habit

# key: the keys inside it, and the one that a bare number stands for
PARTS = dict(slide=(("ms", "at", "shape", "from"), "ms"), scoop=(("from", "ms", "shape"), "from"),
             fall=(("to", "ms", "shape"), "to"),
             vibrato=(("width", "from", "grow", "fade", "rate", "phase", "vary"), "width"),
             attack=(("from", "ms"), "from"), release=(("to", "ms"), "to"), swing=(("db", "lag"), "db"),
             lean=(("to", "much"), "to"), breath=(("ms", "still", "db"), "ms"),
             school=(("like", *(f.name for f in fields(school.School))), "like"))
CURVES = ("tune", "course", "slide", "scoop", "fall", "vibrato", "level", "swell", "attack", "release", "swing", "air")
BEGIN = ("sounds", "before", "breath")  # what a note has only if it does not go on with the vowel before it
KEYS = ("n", "word", "note", "beat", "at", "late", "end", "long", *BEGIN, "school", *CURVES, "ornament", "say", "lean",
        "diction")
WORDS = (("word", "word"), ("sounds", "sounds"), ("note", "note"), ("lean", "to"), ("school", "like"))  # no numbers
STAND = ("tune", "course", "slide", "scoop", "fall", "vibrato", "swing")  # what a school decides
POINTS = ("course", "swell", "air", "width", "rate", "much")  # what may be a course
USUAL = dict(scoop={"from": 0, "ms": 150}, fall=dict(to=0, ms=120), attack={"from": 0, "ms": 60},
             release=dict(to=0, ms=150), swing=dict(db=0, lag=0.0),
             slide=shape.SLIDE, vibrato=shape.VIBRATO)  # what is not said, and not to be read anywhere
NONE = dict(vibrato=dict(width=0), slide=dict(ms=10, at=-5, shape=0.0))  # without them the usual ones would come
NOTES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
ANEW = ("a school is only for a score that is sung anew. In what is there already a note can be asked for vibrato, "
        "slide and tune")
CALM, HUSH = 6.0, 0.4  # cents and dB that may still tremble where another vibrato was
SPARE = 1.0  # seconds of silence that a long rest keeps while it is sung, beside its breath
VOWEL = np.array([p in phones.SYLLABIC for p in phones.SYMBOLS])
CONSONANT = np.array([p not in phones.SYLLABIC and p not in chain.REST for p in phones.SYMBOLS])
VOICED = np.array([{"voiced", "consonant"} <= phones.has(p) for p in phones.SYMBOLS])
AIR = phones.ID[phones.BREATH]


def name(midi: int) -> str:
    return f"{NOTES[midi % 12]}{midi // 12 - 1}"


def midi(text: str | int) -> int:
    if isinstance(text, int):
        return text
    m = re.fullmatch(r"([A-G])([#b♯♭]*)(-?\d+)", text)
    if not m:
        raise ValueError(f"{text!r} is no note: C#4, Eb3 or a MIDI number")
    up = sum(1 if c in "#♯" else -1 for c in m[2])
    return dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[m[1]] + up + 12 * (int(m[3]) + 1)


@dataclass
class Take:
    lang: str = ""
    about: str = ""
    complete: bool = False  # true: what a note leaves out it does not have, false: it is the performer's idea
    detail: float = 0.5  # how closely curves are read into words before wishes are laid over them, 0 to 1
    usual: float | None = None  # dB, the level of its vowels as the voice knows it; for information
    length: float | None = None  # seconds
    each: dict = field(default_factory=dict)  # for all notes
    phrases: list[dict] = field(default_factory=list)  # from and to (numbers of notes), level, swell, each
    notes: list[dict] = field(default_factory=list)
    tempo: dict = field(default_factory=dict)  # not looked at here

    def __post_init__(self) -> None:
        rows: list[dict] = []
        for d in self.notes:
            n = d.get("n", rows[-1]["n"] + 1 if rows else 1)
            rows.append(dict(n=n) | spelt(d, f"note {n}", self.complete))
        self.notes, self.each = rows, spelt(self.each, "each", self.complete)
        if any(b["n"] <= a["n"] for a, b in zip(self.notes, self.notes[1:])):
            raise ValueError("the notes are not in order")
        self.phrases = [_phrase(p, self.complete) for p in self.phrases]
        if self.complete and self.schooled:
            raise ValueError('a complete take says itself how every note stands, so a school has nothing to do. Change '
                             'vibrato, slide and tune, or delete the line "complete": true')

    @property
    def schooled(self) -> bool:
        return any(d.get("school") for d in self.lines())

    def lines(self) -> list[dict]:
        """Everything that is asked of notes, whichever they are."""
        return [self.each, *self.notes, *(p.get("each", {}) for p in self.phrases)]

    def own(self, n: int) -> dict:
        """What the line of note n says."""
        return next((d for d in self.notes if d["n"] == n), {})

    def wish(self, n: int, slurred: bool = False) -> dict:
        """What is asked of note n: by itself, else by its phrase, else by all. slurred: it goes on with the vowel of
        the note before, so what all are asked for at their beginning is not for it."""
        out: dict = {}
        for d in (self.each, *(p.get("each", {}) for p in self.phrases if p["from"] <= n <= p["to"])):
            out = join(out, d)
        return join({k: v for k, v in out.items() if k not in BEGIN} if slurred else out, self.own(n))

    def fits(self, numbers: range) -> None:
        """A wish for a note that is not there would do nothing, and nobody would know."""
        have = [d["n"] for d in self.notes]
        for n in (*have, *(p[k] for p in self.phrases for k in ("from", "to"))):
            if n not in numbers:
                raise ValueError(f"there is no note {n}; the first is {numbers[0]}, the last {numbers[-1]}")
        if self.complete and (lack := sorted(set(numbers) - set(have))):
            raise ValueError(f'the take is "complete", but note {lack[0]} is not in it. To change single notes delete '
                             f'the line "complete": true')

    def with_(self, wish: Take) -> Take:
        """This complete take with what another one says of some of its notes. If that one is complete too, a note no
        longer has what is gone from its line."""
        wish.fits(range(self.notes[0]["n"], self.notes[-1]["n"] + 1))
        if wish.schooled:
            raise ValueError(ANEW)
        if any(say.table(d.get("say"))[1] for d in wish.lines()):
            raise ValueError("another consonant takes another time, so it is only for a score that is sung anew")
        rows, phrases = [], {}
        for d in self.notes:
            d = self.wish(d["n"])
            w = _settled(d, wish.wish(d["n"], "sounds" not in d))
            if "say" in w and "lean" not in w:  # what is said now goes before what was
                d.pop("lean", None)
            if wish.complete:
                kept = {k: v for k, v in d.items() if k not in (*CURVES, "ornament", "lean", "diction", "breath")}
                rows.append(join(kept, w))
            else:
                rows.append({k: v for k, v in join(d, w).items() if k not in CURVES} | {
                    k: v for k, v in merge(d, w).items() if k in CURVES})
        for p in (*(() if wish.complete else self.phrases), *wish.phrases):  # what they ask of each, the notes have now
            at = p["from"], p["to"]
            phrases[at] = phrases.get(at, {}) | {k: v for k, v in p.items() if k != "each"}
        return replace(self, each={}, phrases=[p for p in phrases.values() if len(p) > 2],
                       tempo=wish.tempo or self.tempo, notes=rows)

    def save(self, path: str | Path) -> None:
        head = {k: v for k, v in asdict(self).items() if k != "notes" and v is not False
                and v not in (None, {}, [], "")}
        lines = [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in head.items()]
        rows = [json.dumps({k: x[k] for k in KEYS if k in x}, ensure_ascii=False) for x in self.notes]
        lines.append(' "notes": [\n  ' + ",\n  ".join(rows) + "\n ]")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("{\n" + ",\n".join(lines) + "\n}\n", "utf-8")


def _number(x) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x)


def spelt(d: dict, where: str, complete: bool = False) -> dict:
    """What is asked of a note with every part by its name: "vibrato": 90 as {"width": 90}. Says what is wrong with it
    rather than leaving it out in silence. complete: there is nothing under it that a change could change."""
    out = {}
    for k, v in d.items():
        if k not in KEYS:
            raise ValueError(f"{where}: there is no {k!r}; there are {', '.join(KEYS)}")
        if k == "say":
            try:
                say.table(v)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
            out[k] = dict(v)
            continue
        if k == "ornament":  # its numbers have rules of their own
            try:
                ornament.said(v)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
            out[k] = v
            continue
        parts, main = PARTS.get(k, ((), k))
        if parts and not isinstance(v, dict) and v != 0:
            v = {main: v}
        if isinstance(v, dict) and (strange := [q for q in v if q not in parts]):
            raise ValueError(f"{where}: {k} has no {strange[0]!r}; it has {', '.join(parts) or 'no parts'}")
        for q, x in v.items() if isinstance(v, dict) else [(k, v)]:
            it = k if q == k else f"{q} of {k}"
            change = (k in CURVES or k == "late" or k == "breath" and q != "db") and not complete
            if (k, q) in WORDS:
                if not isinstance(x, str) and not (k == "note" and _number(x)):
                    raise ValueError(f"{where}: {it} is {x!r} and has to be a word in quotation marks")
                if k == "lean":
                    try:
                        say.vowel(x)
                    except ValueError as e:
                        raise ValueError(f"{where}: {it}: {e}") from None
                if k == "school" and x not in school.SCHOOLS:
                    raise ValueError(f"{where}: no school {x!r}; there are {', '.join(school.SCHOOLS)}")
            elif isinstance(x, list) and q in POINTS:
                if not x or not all(isinstance(p, list | tuple) and len(p) == 2 and all(map(_number, p)) for p in x):
                    raise ValueError(f"{where}: {it} is {x!r}; points are [[0, -8], [1, 0]], a share and a value each")
                at = [p[0] for p in x]
                if at != sorted(set(at)) or not all(0 <= u <= 1 for u in at):
                    raise ValueError(f"{where}: the points of {it} need shares from 0 to 1 that rise")
            elif isinstance(x, str) and CHANGE.fullmatch(x):
                if not change:
                    raise ValueError(f"{where}: {it} needs a number; there is nothing that {x!r} could change")
            elif not _number(x):
                raise ValueError(f"{where}: {it} is {x!r}, which is no number" + ' and no change like "+20" or "x1.5"'
                                 * change)
            elif q in ("ms", "long") and x <= 0:
                raise ValueError(f"{where}: {it} is {x!r} and has to be above 0")
        out[k] = v
    if "at" in out and "late" in out:
        raise ValueError(f"{where}: at and late say the same thing; one of them, please")
    return out


def _phrase(p: dict, complete: bool) -> dict:
    where = f"phrase {p.get('from')} to {p.get('to')}"
    if strange := [k for k in p if k not in ("from", "to", "level", "swell", "each")]:
        raise ValueError(f"a phrase has no {strange[0]!r}")
    if not all(isinstance(p.get(k), int) for k in ("from", "to")) or p["from"] > p["to"]:
        raise ValueError(f"{where}: a phrase needs from and to, the numbers of its first and its last note")
    spelt({k: p[k] for k in ("level", "swell") if k in p}, where, True)
    return p | ({"each": spelt(p["each"], where, complete)} if "each" in p else {})


def load(path: str | Path) -> Take:
    d = table(path)
    if strange := [k for k in d if k not in Take.__dataclass_fields__]:
        raise ValueError(f"{path}: a take has no {strange[0]!r}")
    try:
        return Take(**d)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def together(take: Take | None, habit: Habit | None) -> None:
    if take and habit and take.complete:
        raise ValueError('a complete take has its own manner: what it says goes before the habits, and it says '
                         'everything. Delete the line "complete": true and, in the notes, what the habits are to say')


# ---- wishes over what was read -------------------------------------------------------------------------------------

CHANGE = re.compile(r"([x*+-])\s*(\d+\.?\d*|\.\d+)")


def _value(wish, was):
    """A number or points as they are; "x1.5", "+20" and "-20" change what was there."""
    if not isinstance(wish, str) or not (m := CHANGE.fullmatch(wish)):
        return wish
    v = float(m[2]) if m[1] != "-" else -float(m[2])
    one = (lambda x: round(x * v, 3)) if m[1] in "x*" else (lambda x: round(x + v, 3))
    return [[a, one(b)] for a, b in was] if isinstance(was, list) else one(was or 0.0)


def join(a: dict, b: dict) -> dict:
    """b over a, part by part. at and late are two ways to say the same; a school with a name is a new one."""
    out = dict(a)
    for k, v in b.items():
        if k in ("at", "late"):
            out.pop("late" if k == "at" else "at", None)
        if k == "school" and v and "like" in v:
            out.pop(k, None)
        if k == "ornament":
            v = ornament.over(out.pop(k, None), v)
        out[k] = out[k] | v if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def merge(was: dict, wish: dict) -> dict:
    """The curves of a note as they were read, with what is asked for in their place."""
    out = dict(was)
    for k in CURVES:
        if k not in wish or wish[k] == was.get(k, 0 if k not in PARTS else None):
            continue
        v = wish[k]
        if k not in PARTS:
            out[k] = _value(v, was.get(k, 0.0))
        elif not v:  # none of it
            out.pop(k, None)
            if k in NONE:
                out[k] = dict(NONE[k])
        else:
            before = USUAL[k] | (was.get(k) or {})
            out[k] = before | {q: _value(x, before.get(q, 0.0)) for q, x in v.items()}
    return out


def _settled(d: dict, wish: dict) -> dict:
    """A wish for a note of a complete take, d, with numbers in the place of changes to its time and its breath."""
    w = dict(wish)
    if isinstance(w.get("late"), str) and "at" in d:
        w["at"] = round(_value(w.pop("late"), 1000 * d["at"]) / 1000, 3)
    elif "late" in w and "beat" not in d:
        raise ValueError(f'note {d["n"]}: a take of a recording has no beat to be late against. Say at, or how much '
                         f'later than it is: "late": "+20"')
    elif "late" in w:
        w["late"] = _value(w["late"], d.get("late", 0))
    if w.get("breath"):
        w["breath"] = {q: _value(x, (d.get("breath") or {}).get(q)) for q, x in w["breath"].items()}
    return w


def plainness(diction: float | None) -> int:
    """How plain consonants are to be, as the voice is told: 1 the weakest, 255 the plainest, 0 leaves it open."""
    return 0 if diction is None else 1 + round(254 * min(1, max(0, diction)))


@dataclass
class Hand:
    """What a take asks of a line that is about to be sung, and in the end the full description of what was."""
    take: Take
    row: list[Link]
    said: list[dict] = field(default_factory=list)  # of every note, once curves have been laid
    was: list[dict] = field(default_factory=list)  # the same before anybody asked for anything
    cuts: list[tuple[float, int]] = field(default_factory=list)  # of long rests, as sing.fold has them: where, frames
    lead: float = 0.0  # seconds before the first beat, which the cuts do not count
    back: list[int] = field(default_factory=list)  # frames of every cut that had to be given back
    gone: list[float] = field(default_factory=list)  # seconds of long rests that are missing before each note
    words: list[str] = field(default_factory=list)
    habit: Habit | None = None  # see manner.py: gives wishes of its own, for what the take leaves open
    seed: int = 0
    first: int = 1  # number of the first note
    only: range | None = None  # the notes that may be touched
    laid: list[dict] = field(default_factory=list)  # phrases whose dynamics are in the curves already
    laid_down: tuple = ()  # the curves with everything in them
    schooled: bool = False  # the schools of single notes have been asked for
    moved: dict[int, dict] = field(default_factory=dict)  # the leaning that notes have from say
    usual: float = -20.0  # dB, the level of its vowels
    trims: list[dict] = field(default_factory=list)  # the ornament of every note, see ornament.py

    def take_up(self, rec: dict, song: Song, cuts: list[tuple[float, int]], beats: list[tuple[float, float]] | None
                ) -> tuple[dict, Song]:
        """A plan of sing.plan, moved to where the take has its notes, and the song with it. beats: where they begin and
        end in the score, if there is one."""
        self.row, self.words = chain.links(rec, rec["starts"], rec["codas"]), song.words
        self.cuts, self.lead = list(cuts), rec["lead"]
        self.gone = [sum(m for t, m in cuts if t + self.lead < n.start + 1e-6) / FPS for n in self.row]
        self.take.fits(range(self.first, self.first + len(self.row)))
        for k, n in enumerate(self.row):
            n.beat = self.wish(k).get("beat")
            if beats:
                beat, end = beats[k]
                if n.beat is not None and abs(n.beat - beat) > 0.002:
                    raise ValueError(f"note {k + self.first} has its beat at {n.beat:.3f} s in the take and at "
                                     f"{beat:.3f} s here: it was written at another tempo, with another --sway or "
                                     f"--timing, or by another command. Sing the take without the score, or take out "
                                     f"beat, late, at and end")
                n.beat, n.written = beat, end - beat
        if not self.place():
            return rec, song
        if any(self.back):  # the dynamics of the score have to come with their notes
            def later(t: float) -> float:
                return t + sum(m for (at, _), m in zip(cuts, self.back) if at < t) / FPS
            song = replace(song, syllables=[replace(y, notes=[(later(t), m) for t, m in y.notes], end=later(y.end))
                                            for y in song.syllables])
        return chain.clip(self.row, max((rec["n"] + sum(self.back)) / FPS, self.row[-1].end + 0.3), rec), song

    def wish(self, k: int) -> dict:
        """What is asked of note k of the row."""
        if self.only is not None and k not in self.only:
            return {}
        begins = bool(self.row[k].ph)
        w = self.take.wish(k + self.first, not begins)
        return w | dict(breath=0) if self.take.complete and begins and "breath" not in w else w

    def place(self) -> bool:
        """Puts the notes where the habits and the take want them. Says whether anything has moved."""
        together(self.take, self.habit)
        old, asked = [replace(n) for n in self.row], [False] * len(self.row)
        self.gone = list(self.gone) or [0.0] * len(self.row)
        if self.habit is not None:
            self._speak(self.only or range(len(self.row)))
        later = 0.0
        for k in range(len(self.row)):
            later = self._time(k, later)
        for k, n in enumerate(self.row[:-1]):
            if n.end is None and (share := self.wish(k).get("long", 1)) < 1:
                n.end = self.row[k + 1].start - (1 - share) * self._written(k)
                self._part(k + 1)
        for k, n in enumerate(self.row):
            if n.ph and "breath" in (w := self.wish(k)):
                had, n.rest = n.rest, _breath(n.rest, w["breath"])
                asked[k] = n.rest != had
        self._give_back(old)
        for k, n in enumerate(self.row):
            before, had = (r[k - 1].end if k else 0.0 for r in (self.row, old))
            air = chain.air(n.rest)
            if asked[k] and k and (before is None or n.start - before < air):  # the note before gives the time
                before = self.row[k - 1].end = n.start - air - 0.02
            if not k and abs(n.start) < 0.01:  # it begins with its first sound
                n.rest = []
            elif n.ph and before is not None and (
                    abs(n.start - old[k].start) > 1e-9 or n.rest != old[k].rest or before != had):
                n.rest = _pause(n.rest, n.start - before, k + self.first)
        if old == self.row:
            return False
        for k, (n, off) in enumerate(zip(self.row, chain.vowel_ends(self.row))):
            if off - n.at < 0.005:
                raise ValueError(f"note {k + self.first} would begin at {n.at + self.gone[k]:.2f} s, and its vowel end "
                                 f"at {off + self.gone[k]:.2f} s: too much is asked of it or of the note after it")
        return True

    def _speak(self, mine: range) -> None:
        """The habits' consonants and breaths, as far as there is room for them."""
        self.habit.speak(self.row, mine)
        for k in mine:
            n, before = self.row[k], self.row[k - 1] if k else None
            need = sum(d for _, d in n.onset)
            if before and before.end is None:
                need, room = need + sum(d for _, d in before.tail), 0.55 * (n.at - before.at)
            else:
                room = 0.8 * (n.at - before.end) if before else n.at
            if n.ph and need > max(0.0, room):
                n.onset = [(p, d * max(0.0, room) / need) for p, d in n.onset]

    def _written(self, k: int) -> float:
        """Seconds that note k has in the score, or without one those that it has now."""
        n = self.row[k]
        return n.written or chain.vowel_ends(self.row)[k] - n.at

    def _part(self, k: int) -> None:
        """Note k no longer goes on with the vowel before it, if it did, but begins it anew."""
        if not self.row[k].ph:
            self.row[k].ph = next(n.ph for n in self.row[k - 1::-1] if n.ph)

    def _time(self, k: int, later: float) -> float:
        """Puts note k where it is asked to be, and makes its sounds as long. later: the seconds by which it has to wait
        because the note before is longer. Returns the same for the next one."""
        n, w, number = self.row[k], self.wish(k), k + self.first
        if "note" in w and midi(w["note"]) != n.midi:
            raise ValueError(f"note {number} is {w['note']} in the take and {name(n.midi)} in the score")
        if not n.ph and (q := next((q for q in BEGIN if q in w), "")):
            raise ValueError(f"note {number} goes on with the vowel before it, so it has no {q} of its own")
        if text := w.get("sounds"):
            said, core = spell(text)
            n.onset, n.tail = _lengths(n.onset, said[:core]), _lengths(n.tail, said[core + 1:])
        now = n.at + self.gone[k]
        beat = n.beat if n.beat is not None else now
        if "at" in w:
            n.at = _near(w["at"] - self.gone[k], n.at)
        elif "late" in w:
            n.at = _near(beat - self.gone[k] + _value(w["late"], 1000 * (now - beat)) / 1000, n.at)
        if "before" in w:  # the share of the consonants that comes before the beat
            n.at += (1 - w["before"]) * sum(d for _, d in n.onset)
        n.at += later
        if "end" in w:
            n.end = _near(w["end"] - self.gone[k], n.end)
            if k + 1 < len(self.row):
                self._part(k + 1)
        more = (w["long"] - 1) * self._written(k) if "long" in w else 0.0
        if n.end is None:
            return max(0.0, more)
        n.end += more
        return 0.0

    def _give_back(self, old: list[Link]) -> None:
        """Long rests are sung shorter, and the silence that is missing is put in afterwards. Where a note, or a breath,
        now reaches into such a rest, it gets back what it needs, and the silence goes in where nobody sings."""
        self.back = [0] * len(self.cuts)
        for i, (t, frames) in enumerate(self.cuts):
            k = next(j for j, n in enumerate(old) if t + self.lead < n.start + 1e-6)
            n, moved = self.row[k], sum(self.back) / FPS
            a, had = (r[k - 1].end if k else 0.0 for r in (self.row, old))
            t += moved
            if (a, n.start, n.rest) != (had + moved * (k > 0), old[k].start + moved, old[k].rest):
                self.back[i] = min(frames, max(0, int(np.ceil((a + chain.air(n.rest) + SPARE - n.start) * FPS))))
                more = self.back[i] / FPS
                for j in range(k, len(self.row)):
                    m = self.row[j]
                    m.at, m.end = m.at + more, None if m.end is None else m.end + more
                    self.gone[j] -= more
                still = n.start - chain.air(n.rest) - a  # seconds without a sound
                if not a + 0.3 <= t + self.lead <= a + still - 0.1:
                    t = a + min(0.6, still / 2) - self.lead
            self.cuts[i] = t, frames - self.back[i]

    def ornaments(self, how: dict, signs: list[dict] | None = None, seed: int = 0) -> list[dict]:
        """The ornament of every note: that of the score, signs, and what is asked of it here."""
        wishes = [self.wish(k).get("ornament") for k in range(len(self.row))]
        self.trims = ornament.asked([n.midi for n in self.row], signs, wishes, how, self.take.complete, seed)
        return self.trims

    def schools(self, first: np.ndarray, usual: school.School | None) -> list[school.School | None]:
        """The school of every stretch of frames that begins at first, by default the usual one."""
        out, self.schooled = [usual] * len(first), True
        for k, (n, off) in enumerate(zip(self.row, chain.vowel_ends(self.row))):
            if "school" in (w := self.wish(k)):
                out[int(np.searchsorted(first, (n.at + off) / 2 * FPS, "right")) - 1] = school.of(
                    w["school"] or None, usual)
        return out

    def also(self, ph: np.ndarray, clear: np.ndarray, to: np.ndarray | None = None, much: np.ndarray | None = None
             ) -> dict[str, np.ndarray]:
        """What the voice is told beside the curves: the vowel a vowel leans towards, how plain the consonants are to
        be, how loud a breath is. to, much: the leaning that all have, see sing.moved."""
        n, out, t = len(ph), {}, (np.arange(len(ph)) + 0.5) / FPS
        to, much = (np.full(n, -1), np.zeros(n, np.float32)) if to is None else (to.copy(), much.copy())
        for k, (x, off) in enumerate(zip(self.row, chain.vowel_ends(self.row))):
            w = self.wish(k)
            on = (t > x.at) & (t < off) & VOWEL[ph]
            for p, (q, far) in say.table(w.get("say"))[0].items():
                to[on & (ph == p)], much[on & (ph == p)] = q, far
            if "lean" in w:
                if (c := w["lean"]) and "to" not in c:
                    raise ValueError(f"note {k + self.first}: lean needs to, the vowel it leans towards")
                to[on] = say.vowel(c["to"]) if c else -1
                much[on] = shape.course(c.get("much", 0.5), (t[on] - x.at) / (off - x.at)) if c else 0
            elif (here := np.flatnonzero(on & (to >= 0))).size:
                self.moved[k] = dict(to=say.NAMES[to[here[0]]], much=round(float(much[here[0]]), 3))
            if "diction" in w:
                here = (t > x.start) & (t < off + sum(d for _, d in x.tail)) & CONSONANT[ph]
                out.setdefault("clear", clear.copy())[here] = plainness(w["diction"])
            if "db" in (c := w.get("breath") or {}):
                before = np.flatnonzero((ph == AIR) & (t < x.start) & (t > x.start - sum(d for _, d in x.rest)))
                out.setdefault("breath", np.full(n, np.nan, np.float32))[before] = self.usual + c["db"]
        return out | (dict(to=to, much=much) if (to >= 0).any() else {})

    def lay(self, ph: np.ndarray, f0: np.ndarray, loud: np.ndarray, noise: np.ndarray, voiced: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The performer's curves with what is asked for in them."""
        if not self.was:
            self.was, self.usual = read(self.row, ph, f0, loud, noise, voiced, self.take.detail)
        wishes, had = [self.wish(k) for k in range(len(self.row))], self.was
        if self.take.schooled and not self.schooled:
            raise ValueError(ANEW)
        if self.habit is not None:
            had = [merge(a, {q: v for q, v in h.items() if not (w.get("school") and q in STAND)})
                   if self.only is None or k in self.only else a for k, (a, h, w) in enumerate(zip(
                       self.was, self.habit.wishes(self.row, self.was, self.seed), wishes))]
        self.said = [merge(a, w) for a, w in zip(had, wishes)]
        if self.take.complete:
            self.said = [{q: v for q, v in d.items() if q in w} if self.only is None or k in self.only else d
                         for k, (d, w) in enumerate(zip(self.said, wishes))]
        f0, loud, noise = draw(self.row, self.was, self.said, f0, loud, noise, self.first)
        if self.take.phrases != self.laid:
            more = self._dynamics(self.take.phrases, len(ph)) - self._dynamics(self.laid, len(ph))
            loud, noise = loud + more, noise + more
        self.laid_down = f0, loud, noise
        return f0, loud, noise

    def _dynamics(self, phrases: list[dict], n: int) -> np.ndarray:
        """dB that the level and the swell of whole phrases add."""
        t, out = (np.arange(n) + 0.5) / FPS, np.zeros(n)
        for p in phrases:
            lo, hi = self.row[p["from"] - self.first].start, ends(self.row)[p["to"] - self.first]
            q = (t > lo) & (t < hi)
            out[q] += p.get("level", 0.0) + shape.course(p.get("swell"), (t[q] - lo) / (hi - lo))
        return out

    def full(self, lang: str, length: float) -> Take:
        """Everything that was sung, to be read, changed and sung again."""
        rows, word = [], None
        for k, (n, d) in enumerate(zip(self.row, self.said)):
            gone = self.gone[k] if self.gone else 0.0
            out: dict = dict(n=k + self.first)
            if n.word != word and n.word < len(self.words) and self.words[n.word]:
                out["word"] = self.words[n.word]
            word = n.word
            out["note"] = name(n.midi)
            if n.beat is None:
                out["at"] = round(float(n.at + gone), 3)
            else:
                out |= dict(beat=round(n.beat, 3), late=round(1000 * (n.at + gone - n.beat)))
            if n.end is not None:
                out["end"] = round(float(n.end + gone), 3)
            if n.ph:
                out["sounds"] = sounds(n)
            if breath := [(j, d_) for j, (p, d_) in enumerate(n.rest) if p == phones.BREATH]:
                j, ms = breath[-1]
                out["breath"] = dict(ms=round(1000 * ms), still=round(1000 * sum(x for _, x in n.rest[j + 1:])))
            asked = self.wish(k)
            out |= d | ({"lean": self.moved[k]} if k in self.moved else {}) | {
                q: asked[q] for q in ("lean", "diction") if q in asked}
            if self.trims and self.trims[k]:
                out["ornament"] = self.trims[k]
            if "db" in (asked.get("breath") or {}) and "breath" in out:
                out["breath"]["db"] = asked["breath"]["db"]
            rows.append(out)
        phrases = [q for p in self.take.phrases if len(q := {k: v for k, v in p.items() if k != "each"}) > 2]
        return replace(self.take, lang=lang, length=round(length, 3), usual=round(self.usual, 1), complete=True,
                       each={}, phrases=phrases, notes=rows)


def ends(row: list[Link]) -> list[float]:
    """Where every note stops sounding, its last consonants included."""
    return [n.end if n.end is not None else m.start for n, m in zip(row, [*row[1:], row[-1]])]


def _part(row: list[Link], a: int, b: int, n: int) -> tuple[slice, np.ndarray, np.ndarray]:
    """The frames of a phrase with some room on both sides, their times, and which are inside."""
    lo, hi = max(0, int((row[a].start - 0.3) * FPS)), min(n, int((row[b - 1].end + 0.4) * FPS) + 1)
    t = (np.arange(lo, hi) + 0.5) / FPS
    return slice(lo, hi), t, (t > row[a].start - 0.01) & (t < row[b - 1].end + 0.01)


def read(row: list[Link], ph: np.ndarray, f0: np.ndarray, loud: np.ndarray, noise: np.ndarray,
         voiced: np.ndarray | None = None, detail: float = 0.5) -> tuple[list[dict], float]:
    """What every note of a line says, and the usual level of the line in dB."""
    n, sung = len(ph), VOWEL[ph] if voiced is None else VOWEL[ph] & (voiced > 0)
    usual = float(np.median(loud[sung])) if sung.any() else -20.0
    much = np.where(VOWEL[ph], 1.0, np.where(VOICED[ph], 0.15, 0.005))
    if voiced is not None:
        much = np.where(voiced > 0, much, 0.005)
    if (np.asarray(f0) <= 0).any():  # a recording has no pitch in its silences and hisses
        f0 = fill(f0)
    x = 6900 + 1200 * np.log2(np.maximum(f0, 20) / 440)
    said: list[dict] = [{} for _ in row]
    for a, b in chain.phrases(row):
        q, t, inside = _part(row, a, b, n)
        ns = chain.notes(row[a:b], said[a:b], a)
        fit.read_pitch(ns, x[q], much[q] * inside, t, detail=detail)
        w = sung[q] * inside * 1.0
        fit.read_level(ns, loud[q] - usual, w, t, detail=detail)
        fit.read_air(ns, (noise - loud)[q], w, t, detail=detail)
    return said, usual


def write(row: list[Link], said: list[dict], n: int, first: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Curves from the words alone: pitch in cents above MIDI 0, level against the usual one, air against the level."""
    y, lv, air = np.zeros(n), np.full(n, -40.0), np.full(n, -6.0)
    for a, b in chain.phrases(row):
        q, t, inside = _part(row, a, b, n)
        ns = chain.notes(row[a:b], said[a:b], a + first)
        for full, now in ((y, shape.pitch(ns, t)), (lv, shape.level(ns, t)), (air, shape.air(ns, t))):
            full[q] = np.where(inside, now, full[q])
    return y, lv, air


def _here(t: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    """1 inside the spans, 0 outside, with soft edges."""
    return np.max([np.zeros(len(t)), *(shape.ease((t - a) / 0.05) * shape.ease((b - t) / 0.05) for a, b in spans)], 0)


def _left(rest: np.ndarray, here: np.ndarray, most: float) -> np.ndarray:
    """What has to go of the rest, so that no more than `most` of it is left there."""
    k = np.exp(-0.5 * (np.arange(-20, 21) / 8) ** 2)
    size = np.sqrt(np.convolve(rest ** 2 * (here > 0), k / k.sum(), "same") + 1e-9)
    return here * rest * (1 - np.minimum(1, most / size))


def replaced(x: shape.Note, y: shape.Note) -> list[tuple[float, float]]:
    """The seconds in which a note swings or slides otherwise than it did."""
    out = []
    if x.say.get("vibrato") != y.say.get("vibrato"):
        out.append((x.at, x.off))
    if x.say.get("slide") != y.say.get("slide") and not x.first:
        begins, ends_ = zip(*(shape.gone_over(n) for n in (x, y)))
        out.append((min(begins) - 0.05, max(ends_) + 0.05))
    for key, side in (("scoop", 0), ("fall", 1)):
        a, b = x.say.get(key) or {}, y.say.get(key) or {}
        if a != b:
            long = max(a.get("ms", 0), b.get("ms", 0)) / 1000
            out.append((x.off - long - 0.05, x.off + 0.05) if side else (x.at - 0.05, x.at + long + 0.05))
    return out


def draw(row: list[Link], was: list[dict], now: list[dict], f0: np.ndarray, loud: np.ndarray, noise: np.ndarray,
         first: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The curves that `was` describes, changed into what `now` says."""
    n = len(f0)
    f0, loud, noise = (np.asarray(x, float).copy() for x in (f0, loud, noise))
    for a, b in chain.phrases(row):
        if was[a:b] == now[a:b]:
            continue
        q, t, inside = _part(row, a, b, n)
        old, new = (chain.notes(row[a:b], d[a:b], a + first) for d in (was, now))
        before = shape.pitch(old, t)
        more = shape.pitch(new, t) - before
        rest = 6900 + 1200 * np.log2(np.maximum(f0[q], 20) / 440) - before
        # where the vibrato or a slide is another one, what is left of the old one goes too
        more -= _left(rest, _here(t, [w for x, y in zip(old, new) for w in replaced(x, y)]), CALM)
        before = shape.level(old, t)
        up = shape.level(new, t) - before
        if (here := _here(t, [(x.at, x.off) for x, y in zip(old, new)  # the level went with it
                              if x.say.get("vibrato") != y.say.get("vibrato")])).any():
            rest = loud[q] - before
            up -= _left(rest - np.median(rest[here > 0.5]), here, HUSH)
        air = shape.air(new, t) - shape.air(old, t)
        more, up, air = (np.where(inside & (np.abs(x) > 1e-6), x, 0.0) for x in (more, up, air))
        f0[q] *= 2 ** (more / 1200)
        loud[q] += up
        noise[q] = np.minimum(noise[q] + up + air, np.maximum(loud[q], noise[q]))
    return f0, loud, noise


def move(had: list[Link], row: list[Link], said: list[dict], f0: np.ndarray, loud: np.ndarray, noise: np.ndarray,
         usual: float, n: int, first: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The curves of a line whose notes were at the times of `had` and are now at those of `row`. A vibrato does not
    get slower in a longer note: what the words say is written anew, and only the rest is stretched."""
    s, t, old_t = chain.back(had, row, (np.arange(n) + 0.5) / FPS), *((np.arange(k) + 0.5) / FPS for k in (n, len(f0)))
    old, new = write(had, said, len(f0), first), write(row, said, n, first)
    was_in, is_in = (_sung(r, k) for r, k in ((had, len(f0)), (row, n)))
    sound = fill(f0) if (np.asarray(f0) <= 0).any() else f0  # in rests nobody has a pitch
    x = 6900 + 1200 * np.log2(np.maximum(sound, 20) / 440), loud - usual, noise - loud
    out = []
    for have, a, b in zip(x, old, new):
        rest = np.interp(s, old_t, np.where(was_in, have - a, 0.0))
        out.append(np.where(is_in, b + rest, np.interp(s, old_t, have)))
    y, lv, air = 440 * 2 ** ((out[0] - 6900) / 1200), out[1] + usual, out[2] + out[1] + usual
    m = min(n, len(f0))
    still = np.abs(s - t)[:m] < 1e-6  # what has not moved is not to change by a hair either
    still &= np.all([np.abs(a[:m] - b[:m]) < 1e-3 for a, b in zip(old, new)], 0) & (was_in[:m] == is_in[:m])
    for a, b in ((y, f0), (lv, loud), (air, noise)):
        a[:m][still] = b[:m][still]
    return y, lv, air


def _sung(row: list[Link], n: int) -> np.ndarray:
    out = np.zeros(n, bool)
    for a, b in chain.phrases(row):
        q, _, inside = _part(row, a, b, n)
        out[q] |= inside
    return out


# ---- time ----------------------------------------------------------------------------------------------------------

def sounds(n: Link) -> str:
    """k=62+28 a r=55: closure and opening in milliseconds; the vowel takes what is left. lː is a double one."""
    def side(part: list[tuple[str, float]], twice: set[str]) -> list[str]:
        out: list[str] = []
        for p, d in part:
            ms = str(round(1000 * d))
            if out and out[-1].split("=")[0].rstrip("ː") == p + "|":  # its closure
                out[-1] = out[-1].replace("|", "") + f"+{ms}"
            else:
                out.append(f"{p}{'ː' * (p in twice)}={ms}")
        return out

    return " ".join([*side(n.onset, {n.onset[0][0]} if n.double and n.onset else set()), n.ph,
                     *side(n.tail, {p for p, c in n.closes.items() if c == 2})])


def spell(text: str) -> tuple[list[tuple[str, list[float]]], int]:
    """The other way: sounds with their seconds, [] where nothing is said, and which of them holds the note."""
    from .sing import _core
    out = []
    for w in text.split():
        p, _, ms = w.partition("=")
        p = phones._nfc(p).replace("ː", "")
        if p.rstrip("|") not in phones.ID or p in chain.REST:
            raise ValueError(f"{text!r}: no sound {p!r}; vox/phones.py has the list")
        out.append((p, [float(x) / 1000 for x in ms.split("+")] if ms else []))
    return out, _core([p for p, _ in out])


def _syllable(text: str) -> tuple[list[str], list[str]]:
    """Its sounds as a score has them: a double one at its end is there twice, and one at its beginning belongs to the
    end of the syllable before too, which is what comes second."""
    said, core = spell(text)
    twice = ["ː" in w.partition("=")[0] for w in text.split()]
    return ([p for k, (p, _) in enumerate(said) for _ in range(1 + (twice[k] and k > core))],
            [said[0][0]] if twice[0] and core else [])


def respell(song: Song, take: Take | None, usual: dict | None = None) -> Song:
    """The song with the sounds that the take has for some syllables. usual: what is said in the place of what in all of
    them, see say.py."""
    first = np.cumsum([1, *(len(y.notes) for y in song.syllables)])
    song = say.spoken(song, [(usual or {}) | (take.wish(int(k)).get("say") or {} if take else {}) for k in first[:-1]])
    if not take:
        return song
    out, k = [], 0
    for y in song.syllables:
        k += 1
        if text := take.wish(k).get("sounds"):
            ph, before = _syllable(text)
            if before and out and out[-1].ph[-1:] != before:
                out[-1] = replace(out[-1], ph=[*out[-1].ph, *before])
            y = replace(y, ph=ph) if ph != y.ph and phones.states(ph) != phones.states(y.ph) else y
        out.append(y)
        k += len(y.notes) - 1
    return replace(song, syllables=out)


def _near(want: float, have: float | None) -> float:
    """A time that was rounded for writing it down is the one that was there."""
    return want if have is None or abs(want - have) > 0.00055 else have


def _lengths(have: list[tuple[str, float]], want: list[tuple[str, list[float]]]) -> list[tuple[str, float]]:
    """The planned sounds with the lengths that are asked for."""
    ask = [(q, ms[i] if i < len(ms) else None) for p, ms in want for i, q in enumerate(phones.states([p]))]
    if [p for p, _ in ask] != [p for p, _ in have]:  # a consonant may have gone to the note before
        ask = [next(((q, d) for q, d in ask if q == p), (p, None)) for p, _ in have]
    return [(p, d if e is None else _near(e, d)) for (p, d), (_, e) in zip(have, ask)]


def _breath(rest: list[tuple[str, float]], w: dict | float) -> list[tuple[str, float]]:
    """A rest with the breath that is asked for; its first silence gets its length from _pause."""
    j = max((i for i, (p, _) in enumerate(rest) if p == phones.BREATH), default=None)
    if not w:
        return rest if j is None else [(phones.SIL, sum(d for _, d in rest))]
    had = (None, None) if j is None else (rest[j][1], sum(d for _, d in rest[j + 1:]))
    ms, still = (_near(_value(w[q], 1000 * (h or 0)) / 1000, h) if q in w else usual if h is None else h
                 for q, h, usual in zip(("ms", "still"), had, (0.3, 0.06)))
    return rest if (ms, still) == had else [(phones.SIL, 0.02), (phones.BREATH, ms), (phones.SIL, still)]


def _pause(rest: list[tuple[str, float]], seconds: float, number: int) -> list[tuple[str, float]]:
    """The rest before a note, made as long as there is time: the silence before the breath gives or takes first."""
    if seconds < 0.01:
        raise ValueError(f"no room for the consonants of note {number}: they would begin before " + (
            "the recording does" if number == 1 else "the note before it has ended"))
    rest = rest if rest and rest[0][0] == phones.SIL else [(phones.SIL, 0.0), *rest]
    after = sum(d for _, d in rest[1:])
    share = min(1.0, (seconds - 0.005) / after) if after else 1.0
    return [(phones.SIL, seconds - share * after), *((p, d * share) for p, d in rest[1:])]


def song(take: Take) -> Song:
    """The notes, words and times of a take as a score, for singing it without one."""
    out: list[Syllable] = []
    words: list[str] = []
    named = any("word" in d for d in take.notes)  # else every syllable is one
    for d in take.notes:
        w = take.wish(d["n"])
        if "note" not in w or not ("at" in w or "beat" in w):
            raise ValueError(f"note {d['n']}: without a score every note needs note, and at or beat")
        at = w["at"] if "at" in w else w["beat"] + w.get("late", 0) / 1000
        if "sounds" in w:
            if out and out[-1].end < 0:
                out[-1].end = at
            if "word" in w or not words or not named:
                words.append(w.get("word", ""))
            ph, before = _syllable(w["sounds"])
            if before and out:
                out[-1].ph += before
            out.append(Syllable(ph, len(words) - 1, [(at, midi(w["note"]))], -1.0))
        elif not out:
            raise ValueError("the first note has no sounds")
        else:
            out[-1].notes.append((at, midi(w["note"])))
        if "end" in w:
            out[-1].end, out[-1].breath = w["end"], True
    if out[-1].end < 0:
        raise ValueError("the last note needs an end")
    return Song(out, take.lang or "it", out[-1].end, words)


def rows(take: Take) -> tuple[list[Link], list[dict]]:
    """The notes of a complete take, as it was written down, and what each of them says."""
    row: list[Link] = []
    all_: list[dict] = []
    word = -1
    for d in take.notes:
        w = take.wish(d["n"])
        if "note" not in w or not ("at" in w or "beat" in w):
            raise ValueError(f"note {d['n']}: note, and at or beat, are missing")
        word += "word" in w or not row
        n = Link(midi(w["note"]), w["at"] if "at" in w else w["beat"] + w.get("late", 0) / 1000, word, end=w.get("end"))
        if "sounds" in w:
            said, core = spell(w["sounds"])
            n.ph = said[core][0]
            n.onset, n.tail = (_lengths([(q, 0.05) for p, _ in part for q in phones.states([p])], part)
                               for part in (said[:core], said[core + 1:]))
            if b := w.get("breath"):
                n.rest = [(phones.BREATH, b.get("ms", 300) / 1000), (phones.SIL, b.get("still", 60) / 1000)]
        row.append(n)
        d = {k: USUAL.get(k, {}) | v if isinstance(v, dict) else v for k, v in w.items()
             if k in CURVES and (v != 0 or k not in PARTS)}
        if "at" not in (slide := d.get("slide", dict(at=0))):
            begin, _ = shape.gone_over(shape.Note(n.midi, n.at, n.at + 1, d, onset=n.start))
            slide["at"] = round(1000 * (begin - n.at))
        all_.append(d)
    if row[-1].end is None:
        raise ValueError("the last note needs an end")
    return row, all_


# ---- a recording ---------------------------------------------------------------------------------------------------

def heard(e: Example, clip: dict | None = None, detail: float = 1.0) -> tuple[list[Link], list[dict], float]:
    """The notes of a recording that example.listen has read, what they say, and its usual level. clip: other labels
    than its own."""
    clip = clip or e.clip
    row = chain.links(clip)
    return row, *read(row, chain.label_frames(clip, e.n)["ph"], e.f0 * 2 ** (-e.tuning / 12), e.loud, e.noise, e.voiced,
                      detail)


def of_recording(e: Example, words: list[str] | None = None, detail: float = 1.0) -> Take:
    row, said, usual = heard(e, detail=detail)
    return Hand(Take(detail=detail), row, said, words=words or [], usual=usual).full(e.lang, e.n / FPS)


def doubtful(clip: dict) -> list[tuple[str, float]]:
    """The sounds of a recording that could not be found with certainty, and where they were put."""
    return [(p, t) for p, t, bad in zip(clip["ph"], clip["t0"], clip.get("bad") or []) if bad and p not in chain.REST]


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("recording", type=Path)
    a.add_argument("out", type=new(".json"))
    a.add_argument("--lang", default="")
    a.add_argument("--words", default="", help='what is sung; "cara sposa@3.1,4.2" also says when its vowels begin')
    a.add_argument("--detail", type=float, default=1.0, help="0.5 is easier to read, 1 nearer to the recording")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    from . import example
    if o.device != "cpu":
        from . import polite
        polite.claim()
    e = example.listen(o.recording, o.lang, o.words, o.device)
    text = [w for w in re.findall(r"\[[^\]]*\]|[^\s\[\]]+", example.hints(o.words)[0])] if o.words else []
    t = of_recording(e, text, o.detail)
    t.save(o.out)
    print(f"{len(t.notes)} notes, {t.length:.1f} s; tuned {100 * e.tuning:+.0f} cents from 440 Hz, which the take "
          f"leaves out")
    if doubt := doubtful(e.clip):
        print("not sure of", ", ".join(f"{p} at {s:.2f} s" for p, s in doubt),
              '- if a word is in the wrong place, say when its vowels begin: --words "cara sposa@3.1,4.2"')


if __name__ == "__main__":
    main()

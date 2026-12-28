"""A MusicXML score as signs to draw, each tied to its notes, its staff and its place in time.

Verovio decides the heights: stems, beams, slurs, accidentals, what stands above what. The widths come later, from the
singers' clock (space.py), and so do the words, which Verovio never sees. Lengths are in staff spaces; y counts
down from the middle line of the staff.
"""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import verovio

from pen import MUSIC, letters, skia, turned

SPACE = 180.0  # of Verovio's units to a staff space
XML = "{http://www.w3.org/XML/1998/namespace}id"
LINK = "{http://www.w3.org/1999/xlink}href"
STEPS = dict(C=0, D=1, E=2, F=3, G=4, A=5, B=6)
CLEFS = dict(G=("\ue050", 2, 32), F=("\ue062", 4, 24), C=("\ue05c", 3, 28), percussion=("\ue069", 3, 28))
FLAGS = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}
STRETCH = {"hairpin", "octave", "tupletBracket", "ending", "bracketSpan", "gliss", "pedal", "trill", "lv"}
INSIDE = {"", "layer", "note", "chord", "beam", "tuplet", "graceGrp", "notehead", "text", "rend"}  # tell nothing new


@dataclass(eq=False)
class Syllable:
    text: tuple[str, ...]  # several words on one note are tied together
    more: bool  # the word goes on
    line: int  # 0: the first line of words under the staff


@dataclass(eq=False)
class Note:
    id: str
    part: int
    staff: int
    bar: int
    q: Fraction
    end: Fraction
    voice: str
    height: int | None  # diatonic: 28 is middle C
    midi: int | None
    rest: bool = False
    whole: bool = False  # a rest for the whole bar
    grace: bool = False
    chord: bool = False
    words: list[Syllable] = field(default_factory=list)
    tied: bool = False
    before: Note | None = None  # it is tied to this one
    until: Fraction = Fraction(0)  # where the last note tied to it ends

    def first(self) -> Note:
        return self.before.first() if self.before else self


@dataclass(eq=False)
class Staff:
    part: int
    mid: float = 0.0  # its middle line in Verovio's picture
    lines: int = 5
    clefs: list[tuple[Fraction, tuple[str, int, int]]] = field(default_factory=list)  # sign, line, octaves
    keys: list[tuple[Fraction, int]] = field(default_factory=list)

    def now(self, what: str, q: Fraction) -> tuple[str, int, int] | int:
        rows = getattr(self, what)
        return rows[max(0, bisect_right([r[0] for r in rows], q) - 1)][1]


@dataclass(eq=False)
class Sign:
    kind: str
    staff: int
    bar: int
    path: skia.Path
    width: float = 0.0  # of the pen; 0: filled
    note: str | None = None  # the note, chord or rest it belongs to
    ends: tuple[str | None, str | None] = (None, None)  # of a slur or tie
    points: np.ndarray | None = None  # of a line or polygon
    beam: str | None = None
    lit: tuple[str, ...] = ()  # it lights up with these notes
    foot: tuple[float, float] | None = None  # where written words begin


@dataclass(eq=False)
class Score:
    ids: list[str]
    parts: list[str]  # their names
    staves: list[Staff]
    notes: dict[str, Note]
    bars: list[Fraction]  # where each begins, and the end of the last
    signs: list[Sign]
    groups: list[tuple[int, int, str, bool]]  # first and last staff, bracket or brace, barlines through
    crossed: set[int]  # parts whose staves share beams or notes


def number(e: ET.Element, tag: str, otherwise: int = 0) -> int:
    return int(float(e.findtext(tag) or otherwise))


def opened(path: Path) -> ET.Element:
    """A MusicXML file, plain or compressed (.mxl)."""
    try:
        if not zipfile.is_zipfile(path):
            root = ET.fromstring(path.read_bytes())
        else:
            with zipfile.ZipFile(path) as z:
                inside = ET.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile")
                root = ET.fromstring(z.read(inside.get("full-path")))
    except (OSError, ET.ParseError) as e:
        raise SystemExit(f"{path}: {e}") from None
    if root.tag != "score-partwise":
        raise SystemExit(f"{path}: not a score-partwise MusicXML file")
    return root


def load(path: Path) -> Score:
    root = opened(path)
    names = {p.get("id"): " ".join((p.findtext("part-name") or "").split()) for p in root.iter("score-part")}
    parts = root.findall("part")
    staves, first = [], []
    for i, p in enumerate(parts):
        first.append(len(staves))
        count = max([number(a, "staves", 1) for a in p.iter("attributes")] or [1])
        staves += [Staff(i) for _ in range(count)]
    bars = measures(path, parts, names)
    notes = {}
    for i, p in enumerate(parts):
        for n in read(i, p, first[i], bars, staves):
            notes[n.id] = n
    tie(notes)
    ids = [p.get("id") for p in parts]
    score = Score(ids, [names[k] for k in ids], staves, notes, bars, [], grouped(root, ids, first, len(staves)), set())
    engrave(root, score)
    check(score)
    return score


def measures(path: Path, parts: list[ET.Element], names: dict[str | None, str]) -> list[Fraction]:
    """Where every bar begins, and where the last one ends. All parts have to agree on it."""
    rows = [list(lengths(p)) for p in parts]
    if len({len(r) for r in rows}) != 1:
        raise SystemExit(f"{path}: bars per part: {[len(r) for r in rows]}")
    bars = [Fraction(0)]
    for k, row in enumerate(zip(*rows, strict=True)):
        if len(set(row)) > 1:
            told = ", ".join(f"{names[p.get('id')]} {float(x):g}" for p, x in zip(parts, row, strict=True))
            raise SystemExit(f"{path}: bar {k + 1} is not equally long in all parts: {told} quarters")
        bars.append(bars[-1] + row[0])
    return bars


def moments(m: ET.Element, div: int) -> Iterator[tuple[ET.Element, Fraction, Fraction, int]]:
    """Every element of a bar with its beginning and end, in quarters from the barline."""
    now = last = Fraction(0)
    for e in m:
        length = Fraction(0)
        if e.tag == "attributes":
            div = number(e, "divisions", div)
        if e.tag in ("backup", "forward"):
            now += Fraction(number(e, "duration"), div) * (1 if e.tag == "forward" else -1)
        elif e.tag == "note":
            if e.find("grace") is None:
                length = Fraction(number(e, "duration"), div)
            if e.find("chord") is None:
                last = now
                now += length
            yield e, last, last + length, div
            continue
        yield e, now, now, div


def lengths(part: ET.Element) -> Iterator[Fraction]:
    div = 1
    for m in part.findall("measure"):
        high = Fraction(0)
        for _, _, end, div in moments(m, div):
            high = max(high, end)
        yield high


def read(index: int, part: ET.Element, first: int, bars: list[Fraction], staves: list[Staff]) -> Iterator[Note]:
    div = 1
    for k, m in enumerate(part.findall("measure")):
        for j, (e, at, end, div) in enumerate(moments(m, div)):
            q = bars[k] + at
            if e.tag == "attributes":
                attributes(e, q, first, staves, index)
            if e.tag != "note" or e.get("print-object") == "no":
                continue
            e.set("id", f"n{index}-{k}-{j}")
            pitch, rest = e.find("pitch"), e.find("rest")
            height = midi = None
            if pitch is not None:
                step, octave = pitch.findtext("step") or "C", number(pitch, "octave")
                height = 7 * octave + STEPS[step]
                midi = 12 * (octave + 1) + (0, 2, 4, 5, 7, 9, 11)[STEPS[step]] + number(pitch, "alter")
            whole = rest is not None and (rest.get("measure") == "yes" or (
                e.find("type") is None and end - at == bars[k + 1] - bars[k]))
            yield Note(e.get("id") or "", index, first + number(e, "staff", 1) - 1, k, q, bars[k] + end,
                       e.findtext("voice") or "1", height, midi, rest is not None, whole,
                       e.find("grace") is not None, e.find("chord") is not None, words(e),
                       any(t.get("type") == "stop" for t in [*e.findall("tie"), *e.iter("tied")]))


def attributes(e: ET.Element, q: Fraction, first: int, staves: list[Staff], part: int) -> None:
    mine = [s for s in range(first, len(staves)) if staves[s].part == part]
    for c in e.findall("clef"):
        sign = c.findtext("sign") or "G"
        line = number(c, "line", CLEFS[sign][1] if sign in CLEFS else 3)
        staves[first + int(c.get("number") or 1) - 1].clefs.append((q, (sign, line, number(c, "clef-octave-change"))))
    for k in e.findall("key"):
        for s in mine if k.get("number") is None else [first + int(k.get("number") or 1) - 1]:
            staves[s].keys.append((q, number(k, "fifths")))
    for d in e.findall("staff-details"):
        if d.find("staff-lines") is not None:
            staves[first + int(d.get("number") or 1) - 1].lines = number(d, "staff-lines", 5)


def words(e: ET.Element) -> list[Syllable]:
    out = []
    for y in e.findall("lyric"):
        text = tuple(t.text.strip().lstrip("–—-").replace("'", "’")
                     for t in y.findall("text") if t.text and t.text.strip())
        if text:
            line = re.sub(r"\D", "", y.get("number") or "1") or "1"
            out.append(Syllable(text, [s.text for s in y.findall("syllabic")][-1:] in (["begin"], ["middle"]),
                                int(line) - 1))
    return out


def tie(notes: dict[str, Note]) -> None:
    """Tied notes know the one before them, the first of them where the last ends."""
    ending: dict[tuple[int, int | None, Fraction], Note] = {}
    for n in notes.values():
        n.until = n.end
        if not n.rest and not n.grace and n.midi is not None:
            ending[n.part, n.midi, n.end] = n
    for n in sorted(notes.values(), key=lambda n: n.q):
        if n.tied:
            n.before = ending.get((n.part, n.midi, n.q))
    for n in notes.values():
        n.first().until = max(n.first().until, n.end)


def grouped(root: ET.Element, ids: list[str | None], first: list[int], count: int) -> list[tuple[int, int, str, bool]]:
    """Brackets as the score has them; a part with two staves has its brace."""
    last = [b - 1 for b in [*first[1:], count]]
    out, begun = [(a, b, "brace", True) for a, b in zip(first, last, strict=True) if b > a], {}
    k = 0
    for e in root.iterfind("part-list/*"):
        if e.tag == "score-part":
            k = ids.index(e.get("id")) + 1
        elif e.tag == "part-group" and e.get("type") == "start":
            begun[e.get("number")] = (k, e.findtext("group-symbol") or "none", e.findtext("group-barline") == "yes")
        elif e.tag == "part-group" and e.get("number") in begun:
            a, symbol, through = begun.pop(e.get("number"))
            if k > a and (symbol != "none" or through):
                out.append((first[a], last[k - 1], symbol, through))
    return out if any(g[2] != "brace" for g in out) else out + usual(root, first, last, out)


def usual(root: ET.Element, first: list[int], last: list[int],
          have: list[tuple[int, int, str, bool]]) -> list[tuple[int, int, str, bool]]:
    """Where the score sets no brackets: one for the voices, one for the instruments, whose barlines go through."""
    out, k = [], 0
    kinds = ["sung" if next(p.iter("lyric"), None) is not None else "played" for p in root.findall("part")]
    kinds = ["braced" if any(a <= f <= b for a, b, *_ in have) else kind for f, kind in zip(first, kinds, strict=True)]
    while k < len(kinds):
        j = k
        while j + 1 < len(kinds) and kinds[j + 1] == kinds[k]:
            j += 1
        if j > k and len(kinds) > 2 and kinds[k] != "braced":
            out.append((first[k], last[j], "bracket", kinds[k] == "played"))
        k = j + 1
    return out


def engrave(root: ET.Element, score: Score) -> None:
    """Fill the score with Verovio's signs."""
    copied = prepared(root)
    kit = verovio.toolkit()
    kit.setOptions(dict(breaks="none", header="none", footer="none", adjustPageWidth=True, adjustPageHeight=True,
                        pageWidth=100000, pageHeight=60000, font=MUSIC, spacingNonLinear=0.85, spacingLinear=0.1,
                        spacingStaff=14, xmlIdSeed=1))
    if not kit.loadData(ET.tostring(copied, encoding="unicode")):
        raise SystemExit("Verovio cannot read this score")
    said = attributes_of(ET.fromstring(kit.getMEI()))
    score.signs = Drawing(score, said, ET.fromstring(kit.renderToSVG(1))).signs
    for s in score.signs:  # does anything reach from one staff to the other?
        owners = [score.notes[n] for n in (s.note, *s.ends) if n]
        if any(n.staff != s.staff for n in owners):
            score.crossed.add(score.staves[s.staff].part)


def prepared(root: ET.Element) -> ET.Element:
    """The copy that Verovio reads: without words and layout, with beams if the file has none."""
    out = copy.deepcopy(root)
    for p in out.iter("score-part"):
        for tag in ("part-name", "part-abbreviation", "part-name-display", "part-abbreviation-display"):
            for e in p.findall(tag):
                p.remove(e) if tag != "part-name" else setattr(e, "text", "")
    for tag in ("credit", "defaults", "work", "movement-title", "movement-number", "identification"):
        for e in out.findall(tag):
            out.remove(e)
    bare = out.find("part/measure/note/beam") is None and next(out.iter("beam"), None) is None
    for p in out.findall("part"):
        sung = next(p.iter("lyric"), None) is not None
        div, sign = 1, "4/4"
        for m in p.findall("measure"):
            for e in m.findall("print"):
                m.remove(e)
            for a in m.findall("attributes"):
                for e in a.findall("measure-style"):
                    a.remove(e)
                if a.find("time/beats") is not None:
                    sign = f"{a.findtext('time/beats')}/{a.findtext('time/beat-type')}"
            for e in m.findall("direction"):
                if sung and e.find("direction-type/words") is None or sung and e.get("placement") is None:
                    e.set("placement", "above")  # the words need the room below
            for e in m.findall("note"):
                for y in e.findall("lyric"):
                    e.remove(y)
                if sung:
                    for y in e.iter("tuplet"):
                        y.set("placement", "above")
            if bare:
                div = beam(m, div, sign)
    return out


def beam(m: ET.Element, div: int, sign: str) -> int:
    """Beams by the beat, for files that have none."""
    beats, kind = sign.split("/")
    beats = sum(int(b) for b in beats.split("+"))
    unit = Fraction(3, 2) if kind == "8" and beats % 3 == 0 else Fraction(1)
    lines: dict[tuple[str, str], list[tuple[ET.Element, Fraction, Fraction, int]]] = defaultdict(list)
    for e, at, end, div in moments(m, div):
        if e.tag == "note" and e.find("chord") is None and e.find("grace") is None:
            level = 0 if e.find("rest") is not None else FLAGS.get(e.findtext("type") or "", 0)
            lines[e.findtext("voice") or "1", e.findtext("staff") or "1"].append((e, at, end, level))
    for row in lines.values():
        groups: dict[int, list] = defaultdict(list)
        for x in row:
            groups[int(x[1] // unit)].append(x)
        if unit == 1 and kind in "24":  # quavers alone are beamed over two beats
            for k in range(0, 2 * beats, 2):
                pair = groups.get(k, []) + groups.get(k + 1, [])
                quavers = all(x[3] == 1 and x[2] - x[1] == Fraction(1, 2) for x in pair)
                if (kind == "2" or beats % 4 == 0) and len(pair) == 4 and quavers:
                    groups[k] = pair
                    groups.pop(k + 1, None)
        for group in groups.values():
            run: list = []
            for x in [*group, None]:
                if x and x[3]:
                    run.append(x)
                    continue
                if len(run) > 1:
                    joined(run)
                run = []
    return div


def joined(run: list) -> None:
    for level in range(1, max(x[3] for x in run) + 1):
        for i, (e, at, end, own) in enumerate(run):
            if own < level:
                continue
            left, right = i > 0 and run[i - 1][3] >= level, i + 1 < len(run) and run[i + 1][3] >= level
            word = {(True, True): "continue", (False, True): "begin", (True, False): "end"}.get((left, right))
            if word is None:
                ahead = i == 0 or (i + 1 < len(run) and at % (2 * (end - at)) == 0)
                word = "forward hook" if ahead else "backward hook"
            b = ET.Element("beam", number=str(level))
            b.text = word
            where = next((k for k, c in enumerate(e) if c.tag in ("notations", "lyric", "play")), len(e))
            e.insert(where, b)


def attributes_of(mei: ET.Element) -> dict[str, dict[str, str]]:
    out = {}
    for e in mei.iter():
        if key := e.get(XML):
            out[key] = dict(e.attrib) | {"tag": e.tag.split("}")[-1]}
            if e.tag.endswith("}chord"):
                out[key]["notes"] = " ".join(n.get(XML) or "" for n in e if n.tag.endswith("}note"))
    return out


class Drawing:
    """Walks through the SVG and collects the signs."""

    def __init__(self, score: Score, said: dict[str, dict[str, str]], svg: ET.Element) -> None:
        self.score, self.said, self.signs = score, said, []
        self.spans = {}  # note: the beam across two staves that it hangs on; Verovio keeps those outside the notes
        for key, about in said.items():
            a, b = self.named(about.get("startid")), self.named(about.get("endid"))
            if about["tag"] == "beamSpan" and a and b:
                a, b = score.notes[a], score.notes[b]
                mine = [n for n in score.notes.values() if (n.part, n.voice) == (a.part, a.voice)]
                self.spans |= {n.id: key for n in mine if a.q <= n.q <= b.q and not n.rest and not n.grace}
        self.glyphs = {e.get("id"): traced(e.get("d") or "")
                       for e in svg.iter() if e.tag.endswith("}path") and e.get("id")}
        page = next(e for e in svg.iter() if e.get("class") == "page-margin")
        bar = -1
        for m in (e for e in page.iter() if e.get("class") == "measure"):
            bar += 1
            staves = [g for g in m if g.get("class") == "staff"]
            if len(staves) != len(score.staves):
                raise SystemExit(f"bar {bar + 1}: Verovio shows {len(staves)} staves of {len(score.staves)}")
            for s, g in enumerate(staves):
                rows = [float(e.get("d").split()[1]) for e in g if e.tag.endswith("}path")]
                staff = score.staves[s]
                if bar == 0:
                    staff.mid, staff.lines = (rows[0] + rows[-1]) / 2, len(rows)
                for e in g:
                    if e.tag.endswith("}g"):
                        self.walk(e, s, bar, "", None, skia.Matrix(), None)
            for g in m:
                if (g.get("class") or "").startswith("barLine"):
                    self.barline(g, bar)
                elif g.get("class") != "staff" and g.tag.endswith("}g"):
                    self.walk(g, self.where(g.get("id") or ""), bar, "", None, skia.Matrix(), None)
        if bar + 2 != len(score.bars):
            raise SystemExit(f"Verovio shows {bar + 1} bars of {len(score.bars) - 1}")

    def barline(self, g: ET.Element, bar: int) -> None:
        """Its strokes as they cross the first staff; the film draws them through all of them."""
        mid, found = self.score.staves[0].mid, {}
        for e in g.iter():
            if e.tag.endswith("}path"):
                x, a, _, b = (float(v) for v in re.findall(r"-?[\d.]+", e.get("d") or "")[:4])
                if min(a, b) < mid + 2 * SPACE and max(a, b) > mid - 2 * SPACE:
                    found[x] = float(e.get("stroke-width") or 27)
        for x, width in found.items():
            points = np.array([[x, -2 * SPACE], [x, 2 * SPACE]]) / SPACE
            self.signs.append(Sign("barLine", 0, bar, outline(points, False), width / SPACE, points=points))

    def named(self, key: str | None) -> str | None:
        """A note's id from a reference to it or to its chord."""
        key = (key or "").lstrip("#")
        if key in self.score.notes:
            return key
        return next((n for n in self.said.get(key, {}).get("notes", "").split() if n in self.score.notes), None)

    def where(self, key: str) -> int:
        about = self.said.get(key, {})
        if about.get("staff"):
            return int(about["staff"].split()[0]) - 1
        for ref in (about.get("startid"), *(about.get("plist") or "").split(), about.get("endid")):
            if note := self.named(ref):
                return self.score.notes[note].staff
        return 0

    def walk(self, e: ET.Element, staff: int, bar: int, kind: str, note: str | None, m: skia.Matrix,
             beam: str | None, lit: tuple[str, ...] = (), owner: str = "") -> None:
        tag, key = e.tag.split("}")[-1], e.get("id") or ""
        if tag == "g":
            word = (e.get("class") or "").split()[0] if e.get("class") else ""
            if "placeholder" in (e.get("class") or ""):
                return
            kind = kind if word in INSIDE else word
            if word in ("note", "rest", "mRest") and key in self.score.notes:
                note, lit, beam = key, (key,), beam or self.spans.get(key)
            elif word == "chord":
                note = self.named(key) or note
                lit = tuple(n for n in self.said.get(key, {}).get("notes", "").split() if n in self.score.notes)
                beam = beam or self.spans.get(note or "")
            elif word in ("beam", "beamSpan") and beam is None:
                beam = key
            if word == "notehead":
                kind = "head"
            elif word in ("beam", "beamSpan", "tuplet"):
                kind = word.removesuffix("Span")
            elif word in ("note", "chord", "layer"):
                kind = ""
            if e.get("transform"):
                m = skia.Matrix.Concat(m, moved(e.get("transform") or ""))
            for c in e:
                self.walk(c, staff, bar, kind, note, m, beam, lit, key or owner)
            return
        path, width, points = self.shape(e, tag, kind, m)
        if path is None:
            return
        mid = self.score.staves[staff].mid
        to = skia.Matrix().setScale(1 / SPACE, 1 / SPACE)
        to.preTranslate(0, -mid)
        path = turned(path, to)
        if points is not None:
            points = (points - [0, mid]) / SPACE
        about = self.said.get(owner, {}) if kind in ("slur", "tie", "lv", "phrase") else {}
        ends = self.named(about.get("startid")), self.named(about.get("endid"))
        foot = (float(e.get("x") or 0) / SPACE, (float(e.get("y") or 0) - mid) / SPACE) if tag == "text" else None
        self.signs.append(Sign(kind, staff, bar, path, width / SPACE, note, ends, points, beam, lit, foot))

    def shape(self, e: ET.Element, tag: str, kind: str,
              m: skia.Matrix) -> tuple[skia.Path | None, float, np.ndarray | None]:
        """The outline in Verovio's units, the width of the pen, the corners of straight things."""
        if tag == "use":
            name = (e.get(LINK) or e.get("href") or "").lstrip("#")
            aside = skia.Matrix().setTranslate({"E26C": -45, "E26A": -20, "E26D": 45, "E26B": 20}.get(name[:4], 0), 0)
            flip = skia.Matrix().setScale(1, -1)  # brackets around an accidental get some air
            return turned(self.glyphs[name], flip, moved(e.get("transform") or ""), aside, m), 0, None
        if tag == "text":
            return turned(self.lettered(e, kind), m), 0, None
        width = float(e.get("stroke-width") or 0)
        if tag == "ellipse":
            cx, cy, rx, ry = (float(e.get(k) or 0) for k in ("cx", "cy", "rx", "ry"))
            path = skia.Path()
            path.addOval(skia.Rect.MakeLTRB(cx - rx, cy - ry, cx + rx, cy + ry))
            return turned(path, m), 0, None
        if tag == "rect":
            x, y, w, h = (float(e.get(k) or 0) for k in ("x", "y", "width", "height"))
            points = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            return turned(outline(points, True), m), 0, points
        if tag in ("polygon", "polyline"):
            points = np.array([float(v) for v in re.findall(r"-?[\d.]+", e.get("points") or "")]).reshape(-1, 2)
            return turned(outline(points, tag == "polygon"), m), 0 if tag == "polygon" else width, points
        if tag == "path":
            d = e.get("d") or ""
            line = re.fullmatch(r"M\s*(-?[\d.]+)[ ,]+(-?[\d.]+)\s*L\s*(-?[\d.]+)[ ,]+(-?[\d.]+)\s*", d)
            if line:
                points = np.array([float(v) for v in line.groups()]).reshape(2, 2)
                return turned(outline(points, False), m), width, points
            return turned(traced(d), m), 0, None
        raise SystemExit(f"unknown element <{tag}> in Verovio's picture")

    def lettered(self, e: ET.Element, kind: str) -> skia.Path:
        """Words of the score (tempo, expression, figures) in the film's own letters."""
        path, x = skia.Path(), 0.0
        for text, size, heavy, slanted in self.runs(e, 405.0, kind in ("tempo", "reh", "ending"), None):
            slanted = kind in ("dir", "dynam") and not heavy if slanted is None else slanted
            style = "bold" if heavy else "italic" if slanted else "roman"
            piece, wide = letters(text, "music" if "\ue000" <= text[0] <= "\uf8ff" else style)
            to = skia.Matrix().setScale(size, size)
            to.postTranslate(x, 0)
            path.addPath(piece, to)
            x += wide * size
        lead = {"middle": x / 2, "end": x}.get(e.get("text-anchor") or "", 0.0)
        return turned(path, skia.Matrix().setTranslate(float(e.get("x") or 0) - lead, float(e.get("y") or 0)))

    def runs(self, e: ET.Element, size: float, heavy: bool,
             slanted: bool | None) -> Iterator[tuple[str, float, bool, bool | None]]:
        size = float((e.get("font-size") or "0").removesuffix("px")) or size
        heavy = {"bold": True, "normal": False}.get(e.get("font-weight") or "", heavy)
        slanted = {"italic": True, "normal": False}.get(e.get("font-style") or "", slanted)
        if e.text and "\n" not in e.text:  # with line ends it is only the layout of the file
            yield re.sub(r"\s+", " ", e.text), size, heavy, slanted
        for c in e:
            yield from self.runs(c, size, heavy, slanted)


def outline(points: np.ndarray, closed: bool) -> skia.Path:
    path = skia.Path()
    path.moveTo(*points[0])
    for p in points[1:]:
        path.lineTo(*p)
    if closed:
        path.close()
    return path


def traced(d: str) -> skia.Path:
    path, verb, row = skia.Path(), "", []
    need = dict(M=2, L=2, C=6, Q=4)
    for token in re.findall(r"[A-Za-z]|-?[\d.]+(?:e-?\d+)?", d):
        if token.isalpha():
            verb = token
            if verb == "Z":
                path.close()
            elif verb not in need:
                raise SystemExit(f"unknown command {verb} in a path")
            continue
        row.append(float(token))
        if len(row) == need[verb]:
            {"M": path.moveTo, "L": path.lineTo, "C": path.cubicTo, "Q": path.quadTo}[verb](*row)
            row = []
            verb = "L" if verb == "M" else verb
    return path


def moved(text: str) -> skia.Matrix:
    m = skia.Matrix()
    for name, inside in re.findall(r"(\w+)\(([^)]*)\)", text):
        v = [float(x) for x in re.findall(r"-?[\d.]+(?:e-?\d+)?", inside)]
        if name == "translate":
            m.preTranslate(v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale":
            m.preScale(v[0], v[-1])
        elif name == "rotate":
            m.preRotate(v[0], *v[1:3]) if len(v) == 3 else m.preRotate(v[0])
        else:
            raise SystemExit(f"unknown transform {name}")
    return m


def check(score: Score) -> None:
    """No note may be missing, and every head has to stand where its pitch and clef want it."""
    heads: dict[str, float] = {}
    for s in score.signs:
        if s.kind == "head" and s.note:
            box, own = s.path.getBounds(), score.staves[score.notes[s.note].staff].mid
            heads[s.note] = (box.top() + box.bottom()) / 2 + (score.staves[s.staff].mid - own) / SPACE
    lost, wrong = [], Counter()
    for n in score.notes.values():
        if n.rest or n.height is None:
            continue
        if n.id not in heads:
            lost.append(n)
            continue
        sign, line, octaves = score.staves[n.staff].now("clefs", n.q)
        middle = CLEFS[sign][2] + 7 * octaves - 2 * (line - 3)  # height of the note on the middle line
        off = heads[n.id] - (middle - n.height) / 2
        if abs(off) > 0.3:
            wrong[n.bar + 1, score.parts[n.part]] += 1
    if lost:
        raise SystemExit(f"{len(lost)} notes are missing in the picture, the first in bar {lost[0].bar + 1}")
    if wrong:
        raise SystemExit(f"note heads at the wrong height (bar, part): {dict(wrong.most_common(8))}")

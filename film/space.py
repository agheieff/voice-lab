"""The widths of the rolling score.

An engraver spaces notes by their value and the words by their letters, so a score rolling past a fixed place would
lurch. Here the places of the notes and the way of the score past the fixed place are found together: the way is a
smooth curve of time, every note wants to stand where the way is when it sounds, and nothing may come closer to its
neighbour than it can be read. Lengths are in staff spaces.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction

import clarabel
import numpy as np
from scipy import sparse

from pen import letters, skia, turned
from score import STRETCH, Note, Score, Sign, outline

HEAD = 1.18  # width of a note head
AIR = 0.85  # between two heads
CLOSE = 0.3  # between a head and the accidental after it
WORD, HYPHEN = 0.8, 1.1  # between two words; between two syllables
SLIP = 1.0  # how far a syllable may stand beside its note
STEP = 0.25  # seconds between the knots of the way
CALM = 8.0  # seconds over which the speed may change
FIXED = 0.6  # what it costs when a note stands beside the way: barlines four times that
REST = 12.0  # after the last barline the score is to come to a stop: how much more its speed costs there
EVEN = 0.72  # the quietest places move at least at this share of the pace of the busiest


class Clock:
    """Quarters to seconds. Two points at one quarter are a pause."""

    def __init__(self, points: list[list[float]], length: float) -> None:
        self.q, self.s = np.array(points, float).T
        self.length = length
        if (np.diff(self.q) < 0).any() or (np.diff(self.s) < 0).any():
            raise SystemExit("the clock runs backwards")

    def on(self, q: float | Fraction) -> float:
        """When a note at this quarter begins: after a pause made there."""
        i = int(np.searchsorted(self.q, float(q) + 1e-6, "right")) - 1
        return self.between(i, float(q))

    def off(self, q: float | Fraction) -> float:
        """When a note that lasts until this quarter ends: before a pause made there."""
        i = int(np.searchsorted(self.q, float(q) - 2e-4, "left"))
        if i < len(self.q) and self.q[i] < float(q) + 1e-6:
            return float(self.s[i])
        return self.between(i - 1, float(q))

    def between(self, i: int, q: float) -> float:
        i = min(max(i, 0), len(self.q) - 1)
        j = i + 1
        while j < len(self.q) and self.q[j] - self.q[i] < 1e-3:
            j += 1
        if j >= len(self.q):  # beyond the last point the tempo goes on
            k = max(0, i - 8)
            pace = (self.s[i] - self.s[k]) / max(self.q[i] - self.q[k], 1e-6)
            return float(self.s[i] + (q - self.q[i]) * pace)
        return float(self.s[i] + (q - self.q[i]) * (self.s[j] - self.s[i]) / (self.q[j] - self.q[i]))


@dataclass
class Way:
    """Where the fixed place is on the score at a second of the sound: a cubic spline."""

    start: float
    knots: np.ndarray

    def __call__(self, t: np.ndarray | float) -> np.ndarray:
        rows, cols, weight = basis(np.atleast_1d(np.asarray(t, float)), self.start, len(self.knots))
        return np.bincount(rows, weight * self.knots[cols])


def basis(t: np.ndarray, start: float, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.clip((t - start) / STEP, 0, count - 3 - 1e-9)
    k = u.astype(int)
    f = u - k
    weight = np.stack([(1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3], 1) / 6
    return np.repeat(np.arange(len(t)), 4), (k[:, None] + np.arange(4)).ravel(), weight.ravel()


@dataclass(eq=False)
class Lyric:
    """A syllable where it stands."""

    note: Note
    last: Note  # the last note it is sung on
    path: skia.Path
    x: float  # where the path begins
    width: float
    more: bool
    line: int


@dataclass(eq=False)
class Placed:
    path: skia.Path
    width: float
    staff: int
    kind: str
    lit: tuple[str, ...]
    points: np.ndarray | None = None
    foot: tuple[float, float] | None = None


@dataclass
class Space:
    q: list[Fraction]  # places in time
    t: np.ndarray  # seconds of them
    x: np.ndarray  # the middle of the note heads there
    way: Way
    signs: list[Placed]
    lyrics: list[list[Lyric]]  # for every staff
    size: float  # of the words
    bars: list[float]  # barlines
    end: float  # where the staff ends
    heads: dict[str, float] = field(default_factory=dict)


class Columns:
    """Everything that sounds together stands together. Verovio's places, and what belongs to each of them."""

    def __init__(self, score: Score) -> None:
        self.score = score
        self.q = sorted({n.q for n in score.notes.values() if not n.grace and not n.whole} | set(score.bars))
        self.index = {q: i for i, q in enumerate(self.q)}
        n, m = len(self.q), len(score.staves)
        found: list[Counter[float]] = [Counter() for _ in self.q]
        for s in score.signs:
            if s.kind in ("head", "rest") and s.note and not score.notes[s.note].grace:
                box = s.path.getBounds()
                left = box.left() if s.kind == "head" else (box.left() + box.right() - HEAD) / 2
                found[self.index[score.notes[s.note].q]][round(left, 2)] += 1 if s.kind == "head" else 0.01
        self.old = np.full(n, np.nan)
        for i, c in enumerate(found):
            if c:
                self.old[i] = max(c, key=lambda x: (c[x], -x)) + HEAD / 2
        bars = [[], *[[] for _ in score.bars]]
        for s in score.signs:
            if s.kind == "barLine":
                bars[s.bar + 1].append(s.path.getBounds().right())
        for k, q in enumerate(score.bars):  # where nothing sounds at a barline, the barline itself
            i = self.index[q]
            if np.isnan(self.old[i]):
                self.old[i] = (max(bars[k]) if bars[k] else 0.0) + 1.6
        if np.isnan(self.old).any() or (np.diff(self.old) <= 0).any():
            i = int(np.flatnonzero(~(np.diff(self.old) > 0))[0])
            raise SystemExit(f"Verovio's columns are out of order at quarter {float(self.q[i]):g}")
        self.at: dict[int, int] = {}  # sign to column
        self.left, self.right = np.zeros((n, m)), np.zeros((n, m))
        self.near, self.far = np.zeros((n, m)), np.zeros((n, m))  # the same without accidentals
        self.used = np.zeros((n, m), bool)
        for k, s in enumerate(score.signs):
            if (i := self.belongs(s)) is not None:
                self.at[k] = i
                self.widen(i, s)

    def belongs(self, s: Sign) -> int | None:
        """The column a sign moves with, if it moves with one."""
        if s.kind in STRETCH or s.kind in ("beam", "slur", "tie", "mRest", "phrase"):
            return None
        if s.note:
            return self.index[self.score.notes[s.note].q]
        box = s.path.getBounds()
        middle = (box.left() + box.right()) / 2
        if s.kind in ("barLine", "clef", "keyAccid", "meterSig", "arpeg"):
            return min(int(np.searchsorted(self.old, middle)), len(self.q) - 1)
        if s.kind == "ledgerLines":
            return int(np.argmin(np.abs(self.old - middle)))
        return None

    def widen(self, i: int, s: Sign) -> None:
        box, k = s.path.getBounds(), s.staff
        left, right = self.old[i] - box.left() + s.width / 2, box.right() + s.width / 2 - self.old[i]
        for staff in range(len(self.score.staves)) if s.kind == "barLine" else [k]:
            self.used[i, staff] = True
            self.left[i, staff], self.right[i, staff] = max(self.left[i, staff], left), max(self.right[i, staff], right)
            if s.kind in ("head", "rest"):
                self.near[i, staff], self.far[i, staff] = max(self.near[i, staff], left), max(self.far[i, staff], right)

    def distances(self) -> list[tuple[int, int, float]]:
        """How far two neighbours on a staff have to be apart."""
        out = [(i, i + 1, 0.35) for i in range(len(self.q) - 1)]
        for staff in range(self.used.shape[1]):
            rows = np.flatnonzero(self.used[:, staff])
            for a, b in zip(rows, rows[1:], strict=False):
                out.append((a, b, max(self.far[a, staff] + AIR + self.near[b, staff],
                                      self.right[a, staff] + CLOSE + self.left[b, staff])))
        return out


def syllables(score: Score, size: float) -> list[list[tuple[Note, Note, skia.Path, float, float, bool, int]]]:
    """For every staff: the note, the last note of the syllable, its letters, how far they reach left of the middle of
    the note head, their width, whether the word goes on, the line."""
    out: list[list] = [[] for _ in score.staves]
    rows: dict[tuple[int, str], list[Note]] = defaultdict(list)
    for n in score.notes.values():
        if not n.grace and not n.chord:
            rows[n.staff, n.voice].append(n)
    for (staff, _), notes in rows.items():
        mine = []
        for line in sorted({w.line for n in notes for w in n.words}):
            begins = [i for i, n in enumerate(notes) if any(w.line == line for w in n.words)]
            for i, j in zip(begins, [*begins[1:], len(notes)], strict=True):
                note = notes[i]
                last = i
                while last + 1 < j and not notes[last + 1].rest and notes[last + 1].q == notes[last].end:
                    last += 1
                word = next(w for w in note.words if w.line == line)
                path, width = bound(word.text)
                path, width = turned(path, skia.Matrix().setScale(size, size)), width * size
                held = any(n.before is None for n in notes[i + 1:last + 1])
                reach = HEAD / 2 if held else min(width / 2, 1.9)  # a long word begins near its note
                mine.append((note, notes[last], path, reach, width, word.more, line))
        down = 0  # what a second voice on the staff sings meanwhile stands under the words of the first
        while any(a[6] == b[6] + down and a[0].q < b[1].end and b[0].q < a[1].end for a in out[staff] for b in mine):
            down += 1
        out[staff] += [(*row, line + down) for *row, line in mine]
    for row in out:
        row.sort(key=lambda r: (r[6], r[0].q))
    return out


def bound(text: tuple[str, ...]) -> tuple[skia.Path, float]:
    """Several words on one note, with the little bow between them."""
    path, x = skia.Path(), 0.0
    for i, part in enumerate(text):
        if i:
            bow = skia.Path()
            bow.moveTo(x - 0.10, 0.10)
            bow.cubicTo(x + 0.02, 0.235, x + 0.20, 0.235, x + 0.32, 0.10)
            bow.cubicTo(x + 0.20, 0.185, x + 0.02, 0.185, x - 0.10, 0.10)
            path.addPath(bow)
            x += 0.22
        piece, wide = letters(part)
        path.addPath(piece, x, 0)
        x += wide
    return path, x


def spaced(score: Score, clock: Clock, scale: float, size: float, slowest: float, before: float, after: float) -> Space:
    """Twice: the second time the quiet places know how fast the busy ones go."""
    space = found(score, clock, scale, size, slowest, before, after)
    t = np.arange(space.t[0], space.t[-1], 0.1)
    busy = float(np.percentile(np.diff(space.way(t)) / 0.1 * scale, 95))
    return space if EVEN * busy <= slowest else found(score, clock, scale, size, EVEN * busy, before, after)


def found(score: Score, clock: Clock, scale: float, size: float, slowest: float, before: float, after: float) -> Space:
    """scale: pixels to a staff space. size: of the words. slowest: pixels a second. before, after: seconds of the
    picture before the clock's zero and after the end of the sound."""
    c = Columns(score)
    t = np.array([clock.on(q) for q in c.q])
    t[-1] = clock.off(c.q[-1])
    texts = syllables(score, size)
    count = len(c.q)
    pairs = c.distances()
    say = [(staff, *row) for staff, rows in enumerate(texts) for row in rows]
    start, end = -before, clock.length + after
    knots = int(np.ceil((end - start) / STEP)) + 3
    n = knots + count + len(say)
    speed = np.zeros(knots - 1)
    middle = start + (np.arange(knots - 1) - 0.5) * STEP
    k = np.clip(np.searchsorted(t, middle, "right") - 1, 0, count - 2)
    wait = np.where(middle < t[0], t[0] - np.minimum(middle, t[0]), t[k + 1] - t[k])
    speed[:] = slowest / scale * np.clip(1.25 - 0.25 * wait, 0.45, 1)
    speed[middle > t[-1]] = 0.0
    needed = [d / max(t[b] - t[a], 0.05) for a, b, d in pairs[count - 1:]]
    usual = max(slowest / scale, float(np.percentile(needed, 60)))

    rows, cols, vals, low = [], [], [], []

    def need(entries: list[tuple[int, float]], least: float) -> None:
        for col, val in entries:
            rows.append(len(low))
            cols.append(col)
            vals.append(val)
        low.append(least)

    for i in range(knots - 1):
        need([(i + 1, 1.0), (i, -1.0)], speed[i] * STEP)
    for a, b, d in pairs:
        need([(knots + b, 1.0), (knots + a, -1.0)], d)
    for i, (staff, note, _, _, reach, width, more, line) in enumerate(say):
        me, own = knots + count + i, knots + c.index[note.q]
        need([(me, 1.0)], -SLIP)
        need([(me, -1.0)], -SLIP)
        if i + 1 < len(say) and say[i + 1][0] == staff and say[i + 1][7] == line:
            following = say[i + 1]
            d = width - reach + following[4] + (HYPHEN if more else WORD) * size / 2.4
            need([(knots + c.index[following[1].q], 1.0), (me + 1, 1.0), (own, -1.0), (me, -1.0)], d)
    fixed = sparse.csc_matrix((vals, (rows, cols)), shape=(len(low), n))

    rough = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(knots - 2, n)) * (CALM / STEP**1.5 / usual)
    quick = sparse.diags([-1.0, 1.0], [0, 1], shape=(knots - 1, n)) * (1 / STEP**0.5 / usual)
    quick = sparse.diags(np.where(middle > t[-1], REST, 1.0)) @ quick
    r, k, w = basis(t, start, knots)
    each = np.arange(count)
    beside = sparse.csc_matrix((np.r_[w, -np.ones(count)], (np.r_[r, each], np.r_[k, knots + each])), shape=(count, n))
    bars = set(score.bars)
    weight = np.array([4.0 if q in bars else 1.5 if q.denominator == 1 else 0.7 for q in c.q]) * FIXED
    each = np.arange(len(say))
    slip = sparse.csc_matrix((np.ones(len(say)), (each, knots + count + each)), shape=(len(say), n))
    price = 2 * (rough.T @ rough + quick.T @ quick + beside.T @ sparse.diags(weight) @ beside + 2.0 * slip.T @ slip)
    pin = sparse.csc_matrix(([1.0], ([knots], [knots])), shape=(n, n))  # the first note stands at 0
    price = sparse.triu(price + 1e3 * pin + 1e-9 * sparse.eye(n), format="csc")
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    answer = clarabel.DefaultSolver(price, np.zeros(n), sparse.csc_matrix(-fixed), -np.array(low),
                                    [clarabel.NonnegativeConeT(len(low))], settings).solve()
    if "Solved" not in str(answer.status):
        raise SystemExit(f"no spacing found: {answer.status}")
    z = np.array(answer.x)
    way, x, beside_note = Way(start, z[:knots]), z[knots:knots + count], z[knots + count:]
    lyrics: list[list[Lyric]] = [[] for _ in score.staves]
    for i, (staff, note, last, path, reach, width, more, line) in enumerate(say):
        left = float(x[c.index[note.q]] + beside_note[i] - reach)
        lyrics[staff].append(Lyric(note, last, path, left, width, more, line))
    signs, heads, lines = moved_signs(score, c, x)
    return Space(c.q, t, x, way, signs, lyrics, size, lines, lines[-1] if lines else float(x[-1]), heads)


def moved_signs(score: Score, c: Columns, x: np.ndarray) -> tuple[list[Placed], dict[str, float], list[float]]:
    """Every sign at its new place."""
    shift = x - c.old
    left = c.old - np.maximum(c.left.max(1), HEAD / 2)
    right = c.old + np.maximum(c.right.max(1), HEAD / 2)
    old, new = [], []
    for i in range(len(c.old)):  # what belongs to a column keeps its shape, the room between two of them stretches
        a = max(left[i], old[-1] + 0.01) if old else left[i]
        b = max(right[i], a + 0.01)
        if i + 1 < len(c.old):
            b = max(a + 0.01, min(b, (c.old[i] + c.old[i + 1]) / 2))
        old += [a, b]
        new += [a + shift[i], b + shift[i]]
    new = list(np.maximum.accumulate(new))

    def place(at: float) -> float:
        if at < old[0]:
            return at + shift[0]
        if at > old[-1]:
            return at + shift[-1]
        return float(np.interp(at, old, new))

    def of(note: str | None, at: float) -> float:
        return at + shift[c.index[score.notes[note].q]] if note else place(at)

    stems: dict[str, list[float]] = defaultdict(list)
    for s in score.signs:
        if s.kind == "stem" and s.beam and s.points is not None and s.note:
            stems[s.beam].append((float(s.points[0][0]), float(shift[c.index[score.notes[s.note].q]])))
    beams: dict[str, list[Sign]] = defaultdict(list)
    for s in score.signs:
        if s.kind == "beam" and s.beam:
            beams[s.beam].append(s)
    slopes = {key: Slope(beams[key], rows) for key, rows in stems.items() if beams[key]}
    initial = {id(s) for s in score.signs
               if s.bar == 0 and s.kind in ("clef", "keyAccid") and s.path.getBounds().right() < c.old[0]}
    out, heads, lines = [], {}, set()
    for k, s in enumerate(score.signs):
        if id(s) in initial:
            continue  # the panel at the left shows them
        box = s.path.getBounds()
        a, b = box.left(), box.right()
        points = s.points
        if k in c.at:
            i = c.at[k]
            if s.kind == "stem" and s.beam in slopes and points is not None:
                points = slopes[s.beam].stem(points, shift[i])
                path = outline(points, False)
            else:
                path = turned(s.path, skia.Matrix().setTranslate(float(shift[i]), 0))
                points = None if points is None else points + [shift[i], 0]
            if s.kind == "head" and s.note:
                heads[s.note] = (a + b) / 2 + float(shift[i])
            if s.kind == "barLine":
                lines.add(round((a + b) / 2 + float(shift[i]), 3))
        elif s.kind == "beam" and s.beam in slopes and points is not None:
            points = slopes[s.beam].beam(points)
            path = outline(points, True)
        elif s.kind == "mRest":
            i, j = c.index[score.bars[s.bar]], c.index[score.bars[s.bar + 1]]
            middle = (x[i] - HEAD / 2 + x[j] - c.left[j].max()) / 2
            path = turned(s.path, skia.Matrix().setTranslate(float(middle - (a + b) / 2), 0))
        elif s.kind in STRETCH or s.kind in ("slur", "tie", "phrase"):
            na, nb = of(s.ends[0], a), of(s.ends[1], b)
            stretch = max(0.05, (nb - na) / max(b - a, 0.01))
            m = skia.Matrix().setTranslate(-a, 0)
            m.postScale(float(stretch), 1)
            m.postTranslate(float(na), 0)
            path = turned(s.path, m)
            points = None if points is None else (points - [a, 0]) * [stretch, 1] + [na, 0]
        else:
            at = a + 0.3 if s.foot or s.kind == "dynam" else (a + b) / 2
            path = turned(s.path, skia.Matrix().setTranslate(place(at) - at, 0))
        foot = (s.foot[0] + path.getBounds().left() - a, s.foot[1]) if s.foot else None
        out.append(Placed(path, s.width, s.staff, s.kind, s.lit, points, foot))
    return out, heads, sorted(lines)


class Slope:
    """A beam that keeps its ends at the stems while the stems move apart."""

    def __init__(self, beams: list[Sign], stems: list[tuple[float, float]]) -> None:
        self.stems = sorted(stems)
        widest = max(beams, key=lambda s: np.ptp(s.points[:, 0]))
        p = widest.points
        i, j = int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0]))
        self.x, self.y = float(p[i][0]), 0.0
        same = p[np.argsort(p[:, 0])]
        rise = (same[-2:, 1].mean() - same[:2, 1].mean()) / max(np.ptp(p[:, 0]), 1e-6)
        self.rise = float(rise)
        self.left, self.right = self.x + self.by(self.x), float(p[j][0]) + self.by(float(p[j][0]))
        self.new = self.rise * np.ptp(p[:, 0]) / max(self.right - self.left, 1e-6)

    def by(self, x: float) -> float:
        """How far a point of the beam moves: with the stem next to it."""
        return min(self.stems, key=lambda s: abs(s[0] - x))[1]

    def lift(self, x: float, to: float) -> float:
        """What the new slope adds to a height."""
        return self.new * (to - self.left) - self.rise * (x - self.x)

    def beam(self, points: np.ndarray) -> np.ndarray:
        a, b = points[:, 0].min(), points[:, 0].max()
        near = [min(abs(s[0] - v) for s in self.stems) for v in (a, b)]
        move = [self.by(a), self.by(b)]
        if near[0] > 0.3:  # a short piece hangs on one stem only
            move[0] = move[1]
        if near[1] > 0.3:
            move[1] = move[0]
        out = []
        for x, y in points:
            to = x + (move[0] if abs(x - a) < abs(x - b) else move[1])
            out.append((to, y + self.lift(x, to)))
        return np.array(out)

    def stem(self, points: np.ndarray, shift: float) -> np.ndarray:
        """The end at the beam follows the beam; the longer reach from the head tells which end that is."""
        out = points + [shift, 0]
        x = float(points[0][0])
        out[1][1] += self.lift(x, x + shift)
        return out

"""One piece as pictures. The score rolls under a panel with names, clefs and keys.

What sounds is coloured, what has been sung turns pale, so the place where the ink is full is now. A held note draws a
line from its head to that place, and a syllable that is still sung waits at the panel. The line of music is drawn once,
tile by tile, at a few positions between two pixels; a picture is cut from it.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from pen import INK, Colour, Planes, ease, glyph, letters, pen, sheet, skia, turned, yuv
from score import CLEFS, Score, load
from space import HEAD, Clock, Lyric, Placed, Space, spaced

TILE = 1024
WEIGHTS = dict(stem=0.13, ledgerLines=0.17, barLine=0.17, hairpin=0.13, tupletBracket=0.12)  # pens, in staff spaces
SOUNDING = {"head", "stem", "flag", "accid", "dots", "artic"}
RISE, FALL = 0.03, 0.14  # seconds in which a note takes its colour and loses it
HELD, THREAD = 0.55, 0.22  # a note longer than this draws a line behind it; how thick, in staff spaces
LINES, PAST = 190, 0.42  # strength of the staff lines, of 255; share of the ink that is left behind the fixed place
SHARPS, FLATS = (0, 3, -1, 2, 5, 1, 4), (4, 1, 5, 2, 6, 3, 7)  # half spaces down from the top line, treble clef


@dataclass(frozen=True)
class Look:
    width: int = 1920
    height: int = 1080
    paper: Colour = (250, 247, 240)
    ink: Colour = (33, 29, 26)
    quiet: Colour = (122, 113, 104)
    lit: Colour = (206, 66, 24)
    fixed: float = 1 / 3  # of the width: where the music sounds
    largest: float = 21.0  # pixels to a staff space, at a height of 1080
    slowest: float = 125.0  # pixels a second, at a height of 1080
    fastest: float = 320.0  # the usual pace of a fast piece: its staves are drawn smaller until it is no faster
    fps: int = 60

    @property
    def phases(self) -> int:
        """Positions between two pixels: steps of a quarter of a pixel at a height of 1080."""
        return max(1, round(4 / self.unit))

    @property
    def unit(self) -> float:
        return self.height / 1080


class Roll:
    BEFORE, AFTER = 3.0, 2.0  # seconds the way reaches beyond the sound

    def __init__(self, path: Path, look: Look, about: dict, times: dict | None = None, length: float = 0.0) -> None:
        """path: of the score. about: the texts over and under it. times: what a .clock.json says; without it the music
        goes at 80 quarters a minute, to proof-read a score. length: of the sound, in seconds."""
        self.look, self.about = look, about
        self.score: Score = load(path)
        last = float(self.score.bars[-1])
        times = times or dict(clock=[[0.0, 0.9], [last, 0.9 + 0.75 * last]], sung={})
        self.clock = Clock(times["clock"], max(times["clock"][-1][1] + 1.5, length))
        self.sung = self.singers(times.get("sung", {}))
        u = look.unit
        self.top, self.bottom = round(42 * u) * 2, round(502 * u) * 2  # the music's share of the picture
        self.settle()
        self.spans = self.sounding()
        self.tiles: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self.table = np.rint(np.linspace(yuv(look.paper)[0], yuv(look.ink)[0], 256)).astype(np.uint8)
        self.lit = yuv(look.lit)
        self.panels = self.panel()
        self.weights = self.paling()
        self.rows = np.concatenate([self.ruled(m, s.lines) for m, s in zip(self.mids, self.score.staves, strict=True)])
        self.base = self.frame_around()
        self.out = self.base.copy()

    def singers(self, sung: dict[str, list]) -> dict[int, np.ndarray]:
        """For the parts that are sung: the quarter of every note, when it begins, when it ends."""
        ids, names = self.score.ids, self.score.parts
        if lost := set(sung) - {*ids, *names}:
            raise SystemExit(f"the clock tells of {', '.join(sorted(lost))}; the score has {', '.join(names)}")
        return {k: np.array(sorted(sung[who])) for k, both in enumerate(zip(ids, names)) for who in both if who in sung}

    # the page

    def settle(self) -> None:
        """Choose the size, and with it the spacing and the heights."""
        look, u, score = self.look, self.look.unit, self.score
        room, largest = self.bottom - self.top, look.largest
        scale, tried = int(min(largest * u, room / (9.0 * len(score.staves) + 3))), {}
        words = 27 if len(score.staves) > 7 else 32 if len(score.staves) > 4 else 38  # the least height of the letters
        while True:  # whole pixels to a space, or the five lines would not look alike
            size = max(2.15, words * u / scale)
            space = spaced(score, self.clock, scale, size, look.slowest * u, self.BEFORE, self.AFTER)
            self.enlarge(space, 24 * u / scale)
            tried[scale] = space, (stack := Stack(score, space))
            pace = float(np.median(np.diff(space.way(np.arange(space.t[0], space.t[-1], 0.1))))) / 0.1 * scale
            if pace > 1.03 * look.fastest * u:
                largest = min(largest, max(12.0, scale * look.fastest / pace))
            fits = min(int(largest * u), int(room / stack.height))
            if fits >= scale and (fits == scale or scale + 1 in tried):
                break
            scale = scale + 1 if fits > scale else max(fits, 4) if fits not in tried else scale - 1
            if scale in tried:
                break
        self.scale, (self.space, self.stack) = scale, tried[scale]
        self.line = max(1, round(0.11 * scale))  # thickness of a staff line
        spare = room - self.stack.height * scale
        gaps = max(1, len(score.staves) - 1)
        extra = min(spare / (gaps + 1), 1.5 * scale)
        y = self.top + (spare - extra * gaps) / 2 - self.stack.above * scale
        half = 0.5 if self.line % 2 else 0.0
        self.mids = [round(y + m * scale + k * extra) + half for k, m in enumerate(self.stack.mids)]
        self.fixed = round(look.width * look.fixed)
        self.blocks = self.joined()

    @staticmethod
    def enlarge(space: Space, least: float) -> None:
        """Words of tempo and expression are not to be smaller than this; Verovio sets them 2.25 high."""
        for s in space.signs:
            if s.foot and least > 2.25:
                m = skia.Matrix().setTranslate(-s.foot[0], -s.foot[1])
                m.postScale(least / 2.25, least / 2.25)
                m.postTranslate(*s.foot)
                s.path = turned(s.path, m)

    def joined(self) -> list[tuple[float, float]]:
        """Top and bottom of the barlines: from staff to staff where the score binds staves together."""
        rows = [[k, k] for k in range(len(self.mids))]
        for first, last, _, through in self.score.groups:
            if through:
                rows = [r for r in rows if r[1] < first or r[0] > last] + [[first, last]]
        edge = [max(1, s.lines - 1) / 2 * self.scale + self.line / 2 for s in self.score.staves]
        edge = [e if s.lines > 1 else 2 * self.scale for e, s in zip(edge, self.score.staves, strict=True)]
        return [(self.mids[a] - self.top - edge[a], self.mids[b] - self.top + edge[b]) for a, b in sorted(rows)]

    def sounding(self) -> dict[str, tuple[float, float]]:
        """Seconds in which every note sounds: as it is sung, or by the clock."""
        out = {}
        for n in self.score.notes.values():
            if n.rest or n.grace:
                continue
            first = n.first()
            a, b = self.clock.on(n.q), self.clock.off(first.until)
            if n.part in self.sung:
                rows = self.sung[n.part]
                i, j, begin, end = np.searchsorted(rows[:, 0], np.array(
                    [n.q, n.end, first.q, first.until], float) - 0.02)
                if i < j:
                    a = rows[i, 1]
                elif begin < end and n is not first:  # held over: when the clock comes to it
                    a = min(max(a, rows[begin, 1]), rows[end - 1, 2])
                if begin < end:
                    b = rows[end - 1, 2]
            out[n.id] = (float(a), float(max(b, a + 0.05)))
        return out

    def ruled(self, mid: float, count: int) -> np.ndarray:
        """The rows of the staff lines."""
        tops = [round(mid - self.top + (i - (count - 1) / 2) * self.scale - self.line / 2) for i in range(count)]
        return np.concatenate([np.arange(y, y + self.line) for y in tops])

    def paling(self) -> np.ndarray:
        """How much ink is left, of 256, from the left edge to the fixed place, where a note has its full ink yet."""
        u = self.look.unit
        x = np.arange(self.fixed - round(0.6 * HEAD * self.scale))
        past = PAST + (1 - PAST) * np.clip(1 - (x[-1] - x) / (28 * u), 0, 1)
        self.fade = np.array([ease(float(v)) for v in (x - self.panel_width) / (70 * u)])
        return np.rint(past * self.fade * 256).astype(np.uint16)

    # the line of music

    def tile(self, k: int, phase: int) -> np.ndarray:
        key = k, phase
        if key in self.tiles:
            self.tiles.move_to_end(key)
            return self.tiles[key]
        a, canvas = sheet(TILE, self.bottom - self.top)
        self.draw(canvas, k * TILE + phase / self.look.phases, TILE)
        self.tiles[key] = a = self.table[a]
        while len(self.tiles) > 8 * self.look.phases:
            self.tiles.popitem(last=False)
        return a

    def draw(self, canvas: skia.Canvas, left: float, width: int) -> None:
        """Everything between two places on the line, given in pixels, but the staves themselves."""
        scale, space = self.scale, self.space
        for s in self.near(left - 40, left + width + 40):
            if s.kind == "barLine" and s.points is not None:
                x, w = float(s.points[0][0]) * scale - left, max(s.width, WEIGHTS["barLine"]) * scale / 2
                for a, b in self.blocks:
                    canvas.drawRect(skia.Rect.MakeLTRB(x - w, a, x + w, b), INK)
                continue
            canvas.save()
            canvas.translate(-left, self.mids[s.staff] - self.top)
            canvas.scale(scale, scale)
            self.stroke(canvas, s)
            canvas.restore()
        for staff, rows in enumerate(space.lyrics):
            for i, w in enumerate(rows):
                following = rows[i + 1] if i + 1 < len(rows) and rows[i + 1].line == w.line else None
                reach = max(w.x + w.width, space.heads.get(w.last.id, 0) + 1)
                reach = max(reach, following.x) if following and w.more else reach
                if reach * scale < left or w.x * scale > left + width:
                    continue
                canvas.save()
                canvas.translate(-left, self.mids[staff] - self.top)
                canvas.scale(scale, scale)
                y = self.stack.words[staff] + w.line * 1.2 * space.size
                canvas.translate(0, y)
                canvas.save()
                canvas.translate(w.x, 0)
                canvas.drawPath(w.path, INK)
                canvas.restore()
                self.between(canvas, w, following)
                canvas.restore()

    def between(self, canvas: skia.Canvas, w: Lyric, following: Lyric | None) -> None:
        """Hyphens inside a word, or the line after the last syllable of a long melisma."""
        size = self.space.size
        a = w.x + w.width
        if w.more and following:
            room, long = following.x - a, 0.26 * size
            count = max(1, int(room / 9.0)) if room > long + 0.2 else 0
            for i in range(count):
                x = a + room * (i + 1) / (count + 1) if count > 1 else a + room / 2
                canvas.drawRect(skia.Rect.MakeLTRB(x - long / 2, -0.285 * size, x + long / 2, -0.225 * size), INK)
        elif not w.more and w.last is not w.note:
            b = self.space.heads.get(w.last.id, 0) + HEAD / 2
            if following:
                b = min(b, following.x - 0.4)
            if b - a > 1.2:
                canvas.drawRect(skia.Rect.MakeLTRB(a + 0.25, -0.055 * size, b, -0.005 * size), INK)

    def stroke(self, canvas: skia.Canvas, s: Placed) -> None:
        if s.width:
            canvas.drawPath(s.path, pen(max(s.width, WEIGHTS.get(s.kind, 0))))
        else:
            canvas.drawPath(s.path, INK)

    def near(self, left: float, right: float) -> list[Placed]:
        if not hasattr(self, "bounds"):
            boxes = [s.path.getBounds() for s in self.space.signs]
            self.bounds = np.array([[b.left(), b.right()] for b in boxes]) * self.scale
        hit = np.flatnonzero((self.bounds[:, 0] <= right) & (self.bounds[:, 1] >= left))
        return [self.space.signs[i] for i in hit]

    def strip(self, left: int, phase: int, out: np.ndarray) -> None:
        """Cut the brightness of one picture out of the tiles."""
        width = self.look.width
        x = 0
        while x < width:
            k, inside = divmod(left + x, TILE)
            take = min(TILE - inside, width - x)
            out[:, x:x + take] = self.tile(k, phase)[:, inside:inside + take]
            x += take

    # what stands still

    def panel(self) -> list[tuple[float, np.ndarray]]:
        """Names, clefs and keys at the left, for every stretch of the piece in which they stay the same."""
        u, scale, score = self.look.unit, self.scale, self.score
        size = max(27 * u, min(36 * u, 1.9 * scale))
        names = self.names()
        wide = max(letters(n)[1] for n in score.parts) * size if any(score.parts) else 0
        signs = {g[2] for g in score.groups}
        gap = 1.5 * scale if "brace" in signs else 1.2 * scale if "bracket" in signs else 0
        start = round(44 * u + wide + (22 * u if wide else 0) + gap)  # where the staves begin
        changes = sorted({Fraction(0), *(q for s in score.staves for q, _ in [*s.clefs, *s.keys])})
        keys = max((abs(k) for s in score.staves for _, k in s.keys), default=0)
        music = round((0.7 + 2.75 + 0.5 + 1.0 * keys + 0.6) * scale)
        self.start, self.panel_width = start, start + music
        out = []
        for q in changes:
            a, canvas = sheet(self.panel_width, self.bottom - self.top)
            for (first, last), text in names.items():
                path, w = letters(text)
                y = (self.mids[first] + self.mids[last]) / 2 - self.top + 0.33 * size
                canvas.drawPath(turned(path, skia.Matrix().setScale(size, size),
                                       skia.Matrix().setTranslate(44 * u + wide - w * size, y)), INK)
            self.edge(canvas, start)
            for s, staff in enumerate(score.staves):
                rows = self.ruled(self.mids[s], staff.lines)
                a[rows, start:] = np.maximum(a[rows, start:], LINES)
                canvas.save()
                canvas.translate(start, self.mids[s] - self.top)
                canvas.scale(scale, scale)
                self.signature(canvas, staff.now("clefs", q), int(staff.now("keys", q)) if staff.keys else 0)
                canvas.restore()
            out.append((self.passes(q), self.table[a]))
        return out

    def names(self) -> dict[tuple[int, int], str]:
        out: dict[tuple[int, int], str] = {}
        for k, name in enumerate(self.score.parts):
            mine = [s for s, staff in enumerate(self.score.staves) if staff.part == k]
            before = next(((a, b) for (a, b), n in out.items() if n == name and b == mine[0] - 1), None)
            braces = [(a, b) for a, b, symbol, _ in self.score.groups if symbol == "brace"]
            if before and any(a <= before[0] and mine[-1] <= b for a, b in braces):
                del out[before]  # a piano written as two parts
                mine[0] = before[0]
            out[mine[0], mine[-1]] = name
        return out

    def edge(self, canvas: skia.Canvas, x: float) -> None:
        """The line at the left of all staves, braces and brackets."""
        scale, mids = self.scale, [m - self.top for m in self.mids]
        if len(mids) > 1:
            canvas.drawRect(skia.Rect.MakeLTRB(x - 0.16 * scale, mids[0] - 2 * scale - self.line / 2, x,
                                               mids[-1] + 2 * scale + self.line / 2), INK)
        for first, last, symbol, _ in self.score.groups:
            a, b = mids[first] - 2 * scale, mids[last] + 2 * scale
            if symbol == "brace":
                brace = glyph("\ue000")
                box = brace.getBounds()
                m = skia.Matrix().setTranslate(-box.right(), -box.bottom())
                m.postScale(0.62 * scale * 1.6 / box.width(), (b - a) / box.height())
                m.postTranslate(x - 0.45 * scale, b)
                canvas.drawPath(turned(brace, m), INK)
            elif symbol in ("bracket", "square", "line"):
                sides = x - 0.85 * scale, a - 0.25 * scale, x - 0.45 * scale, b + 0.25 * scale
                canvas.drawRect(skia.Rect.MakeLTRB(*sides), INK)

    def signature(self, canvas: skia.Canvas, clef: tuple[str, int, int], fifths: int) -> None:
        sign, line, octaves = clef
        symbol, _, _ = CLEFS.get(sign, CLEFS["G"])
        if octaves:
            symbol = {("G", -1): "\ue052", ("G", 1): "\ue053", ("F", -1): "\ue064"}.get((sign, octaves), symbol)
        y = 0.0 if sign == "percussion" else 3.0 - line
        canvas.save()
        canvas.translate(0.7, y)
        canvas.drawPath(glyph(symbol), INK)
        canvas.restore()
        drop = {"G": 0, "F": 2, "C": 1}.get(sign, 0)
        drop += {("C", 4): -2, ("C", 1): 4, ("C", 2): 2, ("G", 1): -2}.get((sign, line), 0)
        for i in range(abs(fifths)):
            half = (SHARPS if fifths > 0 else FLATS)[i] + drop
            if fifths > 0 and (sign, line) == ("C", 4):  # tenor clef: sharps would climb out of the staff
                half = (6, 2, 5, 1, 4, 0, 3)[i]
            canvas.save()
            canvas.translate(3.95 + i, -2 + half / 2)
            canvas.drawPath(glyph("\ue262" if fifths > 0 else "\ue260"), INK)
            canvas.restore()

    def passes(self, q: Fraction) -> float:
        """When a change of clef or key has gone under the panel."""
        if q == 0:
            return -1e9
        at = (self.space.x[self.space.q.index(q)] - 1.5) * self.scale + self.fixed
        t = np.arange(-self.BEFORE, self.clock.length + self.AFTER, 0.02)
        gone = np.flatnonzero(at - self.space.way(t) * self.scale < self.panel_width + 30 * self.look.unit)
        return float(t[gone[0]]) if len(gone) else 1e9

    def frame_around(self) -> Planes:
        look, u = self.look, self.look.unit
        out = Planes.plain(look.width, look.height, look.paper)
        by, title, voice, about = (self.about.get(k, "") for k in ("by", "title", "voice", "about"))
        self.text(out, [(by, "roman", look.quiet), (title, "roman", look.ink)], 64 * u, 40 * u)
        self.text(out, [(voice, "roman", look.ink), (about, "roman", look.quiet)], 1046 * u, 34 * u)
        return out

    def text(self, out: Planes, pieces: list[tuple[str, str, Colour]], y: float, size: float) -> None:
        x = 44 * self.look.unit
        for text, style, colour in pieces:
            if text:
                x += write(out, text, style, x, y, size, colour, self.look.paper) + 0.9 * size

    def told(self) -> str:
        """How the score fits, in numbers."""
        t = np.arange(0, self.space.t[-1], 0.05)
        pace = np.percentile(np.diff(self.space.way(t)) / 0.05 * self.scale, [0, 50, 100])
        beside = np.percentile((self.space.x - self.space.way(self.space.t)) * self.scale, [0, 5, 95, 100])
        notes = [n for n in self.score.notes.values() if not n.rest]
        return (f"{len(self.score.staves)} staves, {len(self.score.bars) - 1} bars, {len(notes)} notes, "
                f"{sum(map(len, self.space.lyrics))} syllables; {self.scale} pixels to a staff space, "
                f"letters {self.space.size * self.scale:.0f}; "
                f"rolls at {pace[1]:.0f} pixels a second ({pace[0]:.0f} to {pace[2]:.0f}); "
                f"notes stand {beside[1]:.0f} to {beside[2]:.0f} pixels beside their second, "
                f"{beside[0]:.0f} and {beside[3]:.0f} at most")

    def sheet(self) -> np.ndarray:
        """The whole line of music, folded, to proof-read."""
        wide = self.look.width
        rows = []
        for left in range(-self.scale * 4, round(self.space.end * self.scale) + 1, wide):
            row = np.empty((self.bottom - self.top, wide), np.uint8)
            self.strip(left, 0, row)
            row[self.rows] = np.minimum(row[self.rows], self.table[LINES])
            rows.append(row)
        return np.concatenate(rows)

    # a picture

    def at(self, t: float) -> float:
        """The place on the line, in pixels, that stands at the left edge."""
        return float(self.space.way(t)[0]) * self.scale - self.fixed

    def frame(self, t: float) -> Planes:
        look = self.look
        steps = round(self.at(t) * self.look.phases)
        left, phase = divmod(steps, self.look.phases)
        out = self.out
        y, paper = out.y[self.top:self.bottom], self.table[0]
        self.strip(left, phase, y)
        y[:, :self.panel_width] = self.standing(t)
        side = y[:, self.panel_width:len(self.weights)]  # what has been sung
        side[:] = paper - ((paper - side) * self.weights[self.panel_width:] >> 8)
        until = max(self.panel_width, min(look.width, round(self.space.end * self.scale) - left))
        y[self.rows, self.panel_width:until] = np.minimum(y[self.rows, self.panel_width:until], self.table[LINES])
        half = slice(self.top // 2, self.bottom // 2)
        out.u[half], out.v[half] = self.base.u[0, 0], self.base.v[0, 0]
        for i, strength in self.now(t):
            self.light(out, i, t, left, phase, strength)
        return out

    def standing(self, t: float) -> np.ndarray:
        """The panel; a new clef or key fades in."""
        k = max(i for i, (since, _) in enumerate(self.panels) if since <= t)
        since, new = self.panels[k]
        share = ease((t - since) / 0.3)
        if share == 1:
            return new
        old = self.panels[k - 1][1]
        return np.rint(old + (new.astype(np.float32) - old) * share).astype(np.uint8)

    def now(self, t: float) -> list[tuple[int, float]]:
        if not hasattr(self, "lights"):
            self.lights = [(a, b, key) for key, (a, b) in self.spans.items()]
            for staff, words in enumerate(self.space.lyrics):
                for i, w in enumerate(words):
                    if own := self.spans.get(w.note.id):
                        self.lights.append((own[0], self.spans.get(w.last.id, own)[1], f"word {staff} {i}"))
            self.begins, self.ends = (np.array([r[k] for r in self.lights]) for k in (0, 1))
        hit = np.flatnonzero((self.begins <= t) & (self.ends + FALL > t))
        return [(int(i), min(ease((t - self.begins[i]) / RISE + 0.34), 1 - ease((t - self.ends[i]) / FALL)))
                for i in hit]

    def light(self, out: Planes, i: int, t: float, left: int, phase: int, strength: float) -> None:
        begin, end, key = self.lights[i]
        x, y, mask = self.mask(key, phase)
        x -= left
        edge, waits = self.panel_width + round(0.5 * self.scale), False
        if key.startswith("word"):
            if waits := x < edge and end - begin > 1.0:  # still sung: it waits at the edge
                x = edge
                self.clear(out, x, y, mask, strength)
        elif end - begin > HELD:
            self.thread(out, key, min(t, end), left + phase / self.look.phases, strength)
        self.dye(out, x, y, mask * strength, waits)

    def clear(self, out: Planes, x: int, y: int, mask: np.ndarray, strength: float) -> None:
        """Paper under a waiting syllable: no hyphen shines through."""
        area = out.y[y:y + mask.shape[0], x - 4:x + mask.shape[1] + round(0.25 * self.scale)]
        area[...] = np.rint(area + (float(self.table[0]) - area.astype(np.float32)) * strength).astype(np.uint8)

    def thread(self, out: Planes, key: str, t: float, left: float, strength: float) -> None:
        """A line from the head of a held note to where the music is now."""
        a, y = self.behind(key)
        a, b = max(a * self.scale - left, float(self.panel_width)), float(self.space.way(t)[0]) * self.scale - left
        if b - a < 1:
            return
        thick = max(2.0, THREAD * self.scale)
        x0, y0 = int(a), int(np.floor(y - thick / 2))
        rows = np.arange(y0, int(np.ceil(y + thick / 2)))
        cols = np.arange(x0, int(np.ceil(b)))
        high = np.clip(np.minimum(rows + 1, y + thick / 2) - np.maximum(rows, y - thick / 2), 0, 1)
        wide = np.clip(np.minimum(cols + 1, b) - np.maximum(cols, a), 0, 1)
        self.dye(out, x0, y0, (high[:, None] * wide[None] * strength).astype(np.float32))

    @lru_cache(4000)  # noqa: B019
    def behind(self, key: str) -> tuple[float, float]:
        """Where the line of a note begins, and its height in the picture."""
        signs = self.owned()[key]
        heads = [s for s in signs if s.kind == "head"]
        right = max(s.path.getBounds().right() for s in signs if s.kind in ("head", "dots"))
        box = heads[0].path.getBounds()
        return right + 0.35, self.mids[heads[0].staff] + (box.top() + box.bottom()) / 2 * self.scale

    def dye(self, out: Planes, x: int, y: int, mask: np.ndarray, whole: bool = False) -> None:
        """Lay the colour of what sounds over the picture. It fades towards the panel, unless it is to stay whole."""
        if x + mask.shape[1] <= self.panel_width or x >= self.look.width:
            return
        if x < self.panel_width + 70 * self.look.unit and not whole:
            mask = mask * self.fade[np.clip(np.arange(x, x + mask.shape[1]), 0, len(self.fade) - 1)].astype(np.float32)
        x2 = x // 2 * 2  # the colour planes have half the size
        y2 = y // 2 * 2
        h, w = mask.shape
        box = np.zeros(((y - y2 + h + 1) // 2 * 2, (x - x2 + w + 1) // 2 * 2), np.float32)
        box[y - y2:y - y2 + h, x - x2:x - x2 + w] = mask
        a, b = max(0, self.panel_width + 1 - x2) // 2 * 2, min(box.shape[1], (self.look.width - x2) // 2 * 2)
        if b <= a:
            return
        box = box[:, a:b]
        rows, cols = slice(y2, y2 + box.shape[0]), slice(x2 + a, x2 + b)
        if rows.stop > self.look.height:
            return
        small = (box[::2, ::2] + box[1::2, ::2] + box[::2, 1::2] + box[1::2, 1::2]) / 4
        half = slice(rows.start // 2, rows.stop // 2), slice(cols.start // 2, cols.stop // 2)
        for plane, place, part, value in ((out.y, (rows, cols), box, self.lit[0]), (out.u, half, small, self.lit[1]),
                                          (out.v, half, small, self.lit[2])):
            area = plane[place]
            area[...] = np.rint(area + (value - area.astype(np.float32)) * part).astype(np.uint8)

    @lru_cache(4000)  # noqa: B019
    def mask(self, key: str, phase: int) -> tuple[int, int, np.ndarray]:
        """The ink of a note or a syllable alone, with its place in the picture's rows and on the line."""
        scale = self.scale
        if key.startswith("word"):
            _, staff, i = key.split()
            w = self.space.lyrics[int(staff)][int(i)]
            y = self.mids[int(staff)] + (self.stack.words[int(staff)] + w.line * 1.2 * self.space.size) * scale
            items = [(w.path, 0.0, w.x * scale, y)]
        else:
            items = [(s.path, max(s.width, WEIGHTS.get(s.kind, 0)) if s.width else 0.0, 0.0, self.mids[s.staff])
                     for s in self.owned()[key]]
        boxes = []
        for path, width, x, y in items:
            b = path.getBounds()
            boxes.append((x + (b.left() - width) * scale, y + (b.top() - width) * scale,
                          x + (b.right() + width) * scale, y + (b.bottom() + width) * scale))
        x0, y0 = int(np.floor(min(b[0] for b in boxes))) - 1, int(np.floor(min(b[1] for b in boxes))) - 1
        x1, y1 = int(np.ceil(max(b[2] for b in boxes))) + 2, int(np.ceil(max(b[3] for b in boxes))) + 2
        a, canvas = sheet(x1 - x0, y1 - y0)
        for path, width, x, y in items:
            canvas.save()
            canvas.translate(x - x0 - phase / self.look.phases, y - y0)
            canvas.scale(scale, scale)
            canvas.drawPath(path, pen(width) if width else INK)
            canvas.restore()
        return x0, y0, a.astype(np.float32) / 255

    def owned(self) -> dict[str, list[Placed]]:
        if not hasattr(self, "mine"):
            self.mine: dict[str, list[Placed]] = defaultdict(list)
            for s in self.space.signs:
                if s.kind in SOUNDING:
                    for n in s.lit[:1]:
                        self.mine[n].append(s)
        return self.mine


class Stack:
    """The heights: words under their notes, staves as close as their contents allow."""

    BIN = 0.25

    def __init__(self, score: Score, space: Space) -> None:
        lo = min(s.path.getBounds().left() for s in space.signs) - 4
        hi = max(s.path.getBounds().right() for s in space.signs) + 4
        self.lo, n = lo, int((hi - lo) / self.BIN) + 2
        count = len(score.staves)
        high, low = np.full((count, n), -2.1), np.full((count, n), 2.1)
        for s in space.signs:
            if s.kind == "barLine":
                continue
            for a, b, top, bottom in self.boxes(s):
                i, j = self.bins(a, b)
                high[s.staff, i:j] = np.minimum(high[s.staff, i:j], top)
                low[s.staff, i:j] = np.maximum(low[s.staff, i:j], bottom)
        self.words = [0.0] * count
        for k, rows in enumerate(space.lyrics):
            if not rows:
                continue
            base = 2.1 + 0.55 + 0.72 * space.size
            for w in rows:
                b = w.path.getBounds()
                i, j = self.bins(w.x + b.left(), w.x + b.right())
                base = max(base, float(low[k, i:j].max()) + 0.4 - b.top())
            self.words[k] = base
            for w in rows:
                b = w.path.getBounds()
                i, j = self.bins(w.x + b.left() - 0.5, w.x + b.right() + 0.5)
                low[k, i:j] = np.maximum(low[k, i:j], base + w.line * 1.2 * space.size + max(b.bottom(), 0.05))
        mids = [0.0]
        for k in range(1, count):
            same = score.staves[k].part == score.staves[k - 1].part
            if same and score.staves[k].part in score.crossed:
                mids.append(mids[-1] + (score.staves[k].mid - score.staves[k - 1].mid) / 180)
                continue
            mids.append(mids[-1] + max(6.6, float((low[k - 1] - high[k]).max()) + 0.8))
        self.mids = mids
        self.above = float(high[0].min())
        self.height = mids[-1] + float(low[-1].max()) - self.above
        self.high, self.low = high, low

    def bins(self, a: float, b: float) -> tuple[int, int]:
        return max(0, int((a - self.lo) / self.BIN)), int((b - self.lo) / self.BIN) + 1

    def boxes(self, s: Placed) -> list[tuple[float, float, float, float]]:
        b = s.path.getBounds()
        w = s.width / 2
        if b.width() < 2.5 or s.kind in ("dir", "tempo", "dynam", "harm"):
            return [(b.left() - w, b.right() + w, b.top() - w, b.bottom() + w)]
        if s.kind in ("slur", "tie", "phrase"):
            p = np.array([(q.x(), q.y()) for q in (s.path.getPoint(i) for i in range(4))])
            t = np.linspace(0, 1, 33)[:, None]
            c = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t**3 * p[3]
        elif s.points is not None:
            t = np.linspace(0, 1, 17)[:, None]
            c = np.concatenate([a + (b - a) * t for a, b in zip(s.points, np.roll(s.points, -1, 0), strict=True)])
        else:
            return [(b.left(), b.right(), b.top(), b.bottom())]
        cells = np.floor(c[:, 0] / 0.5)
        out = []
        for x in np.unique(cells):
            y = c[cells == x, 1]
            out.append((x * 0.5, x * 0.5 + 0.5, float(y.min()) - 0.1, float(y.max()) + 0.1))
        return out


def write(out: Planes, text: str, style: str, x: float, y: float, size: float, colour: Colour, paper: Colour,
          anchor: float = 0.0) -> float:
    """Lay a line of text over a still picture. Returns its width."""
    path, wide = letters(text, style)
    x -= anchor * wide * size
    left, top = int(x - size) // 2 * 2, int(y - 1.2 * size) // 2 * 2
    a, canvas = sheet((int(wide * size + 2 * size) + 3) // 2 * 2, (int(1.8 * size) + 3) // 2 * 2)
    canvas.translate(x - left, y - top)
    canvas.scale(size, size)
    canvas.drawPath(path, INK)
    cut = max(0, -left), max(0, -top)
    a = a[cut[1]:, cut[0]:]
    left, top = left + cut[0], top + cut[1]
    h, w = min(a.shape[0], out.y.shape[0] - top), min(a.shape[1], out.y.shape[1] - left)
    m = a[:h // 2 * 2, :w // 2 * 2].astype(np.float32) / 255
    small = (m[::2, ::2] + m[1::2, ::2] + m[::2, 1::2] + m[1::2, 1::2]) / 4
    c = yuv(colour)
    for plane, part, value, f in ((out.y, m, c[0], 1), (out.u, small, c[1], 2), (out.v, small, c[2], 2)):
        area = plane[top // f:top // f + part.shape[0], left // f:left // f + part.shape[1]]
        area[...] = np.rint(area + (value - area.astype(np.float32)) * part).astype(np.uint8)
    return wide * size

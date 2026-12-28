"""Letters as outlines, colours, and pictures in the encoder's own format (BT.709, studio range, 4:2:0)."""

from __future__ import annotations

import io
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import uharfbuzz as hb

FONTS, SYSTEM = Path(__file__).resolve().parent / "fonts", dict(os.environ)
# a root without rules: Skia's reader is older than those of the system and would complain about each of them
os.environ |= dict(FONTCONFIG_SYSROOT=str(FONTS), FONTCONFIG_FILE="/")
import skia  # noqa: E402

MUSIC = "Bravura"
Colour = tuple[int, int, int]


class Face:
    def __init__(self, font: bytes, index: int = 0) -> None:
        self.type = skia.Typeface.MakeFromData(skia.Data.MakeWithCopy(font), index)
        self.pen = skia.Font(self.type, self.type.getUnitsPerEm())
        self.pen.setHinting(skia.FontHinting.kNone)
        self.pen.setLinearMetrics(True)
        self.upem = self.type.getUnitsPerEm()
        self.shaper = hb.Font(hb.Face(font, index))

    def has(self, letter: str) -> bool:
        return letter.isspace() or bool(self.type.unicharToGlyph(ord(letter)))


@lru_cache
def face(style: str) -> Face:
    return Face(music() if style == "music" else (FONTS / f"Edwin-{style.title()}.otf").read_bytes())


def music() -> bytes:
    """The font of the musical signs. Verovio brings it along, packed as for a web page."""
    import verovio
    from fontTools.ttLib import TTFont

    font, out = TTFont(Path(verovio.__file__).parent / f"data/fonts/{MUSIC}.woff2"), io.BytesIO()
    font.flavor = None
    font.save(out)
    return out.getvalue()


@lru_cache
def spare(letter: str) -> Face:
    """For letters that Edwin lacks, Chinese for example: a font of this computer."""
    ask = ["fc-match", "-f", "%{index}:%{file}", f"serif:charset={ord(letter):x}"]
    try:
        index, _, path = subprocess.run(ask, env=SYSTEM, capture_output=True, text=True).stdout.partition(":")
        if (found := installed(path, int(index))).has(letter):
            return found
    except (OSError, ValueError):
        pass  # no fontconfig here
    raise SystemExit(f"no font for the letter {letter!r}; fc-match, a part of fontconfig, looks for one")


@lru_cache
def installed(path: str, index: int) -> Face:
    return Face(Path(path).read_bytes(), index)


def glyph(sign: str) -> skia.Path:
    """A sign of the music font in staff spaces: four of them are its em."""
    return turned(letters(sign, "music")[0], skia.Matrix().setScale(4, 4))


@lru_cache(20000)
def letters(text: str, style: str = "roman") -> tuple[skia.Path, float]:
    """The outline of a line of text, one em high, from its beginning on the baseline, and how wide it is."""
    path, x = skia.Path(), 0.0
    for part, f in runs(text, style):
        buffer = hb.Buffer()
        buffer.add_str(part)
        buffer.guess_segment_properties()
        hb.shape(f.shaper, buffer)
        for info, at in zip(buffer.glyph_infos, buffer.glyph_positions, strict=True):
            glyph = f.pen.getPath(info.codepoint)
            if glyph is not None:
                to = skia.Matrix().setTranslate(x * f.upem + at.x_offset, -at.y_offset)
                to.postScale(1 / f.upem, 1 / f.upem)
                path.addPath(glyph, to)
            x += at.x_advance / f.upem
    return path, x


def turned(path: skia.Path, *steps: skia.Matrix) -> skia.Path:
    """A copy, moved by one matrix after the other."""
    m, out = skia.Matrix(), skia.Path()
    for step in steps:
        m.postConcat(step)
    path.transform(m, out)
    return out


def runs(text: str, style: str) -> list[tuple[str, Face]]:
    out: list[tuple[str, Face]] = []
    for c in text:
        f = face(style) if face(style).has(c) else spare(c)
        if out and out[-1][1] is f:
            out[-1] = out[-1][0] + c, f
        else:
            out.append((c, f))
    return out


def yuv(rgb: np.ndarray | Colour) -> np.ndarray:
    r, g, b = np.moveaxis(np.asarray(rgb, np.float32), -1, 0) / 255
    light = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return np.stack([16 + 219 * light, 128 + 224 * (b - light) / 1.8556, 128 + 224 * (r - light) / 1.5748], -1)


@dataclass
class Planes:
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray

    @classmethod
    def plain(cls, width: int, height: int, colour: Colour) -> Planes:
        c = np.rint(yuv(colour)).astype(np.uint8)
        half = height // 2, width // 2
        return cls(np.full((height, width), c[0]), np.full(half, c[1]), np.full(half, c[2]))

    def copy(self) -> Planes:
        return Planes(self.y.copy(), self.u.copy(), self.v.copy())

    def write(self, pipe) -> None:
        for p in (self.y, self.u, self.v):
            pipe.write(memoryview(np.ascontiguousarray(p)))

    def rgb(self) -> np.ndarray:
        """To look at."""
        y = (self.y.astype(np.float32) - 16) / 219
        u, v = (np.repeat(np.repeat(p, 2, 0), 2, 1).astype(np.float32) / 224 - 128 / 224 for p in (self.u, self.v))
        r, b = y + 1.5748 * v, y + 1.8556 * u
        g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
        return (np.stack([r, g, b], -1) * 255 + 0.5).clip(0, 255).astype(np.uint8)


def mix(a: Planes, b: Planes, share: float) -> Planes:
    part = round(share * 256)
    if part in (0, 256):
        return b if part else a
    return Planes(*(((p.astype(np.uint16) * (256 - part) + q.astype(np.uint16) * part + 128) >> 8).astype(np.uint8)
                    for p, q in ((a.y, b.y), (a.u, b.u), (a.v, b.v))))


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def sheet(width: int, height: int) -> tuple[np.ndarray, skia.Canvas]:
    """An empty grey picture that a canvas draws on: 0 paper, 255 ink."""
    a = np.zeros((height, width), np.uint8)
    return a, skia.Canvas(a, skia.kAlpha_8_ColorType, skia.kPremul_AlphaType)


INK = skia.Paint(AntiAlias=True, Color=skia.ColorBLACK)


def pen(width: float) -> skia.Paint:
    return skia.Paint(AntiAlias=True, Color=skia.ColorBLACK, Style=skia.Paint.kStroke_Style, StrokeWidth=width,
                      StrokeCap=skia.Paint.kButt_Cap, StrokeJoin=skia.Paint.kMiter_Join)

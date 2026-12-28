# /// script
# requires-python = "==3.13.*"
# dependencies = [
#     "brotli", "clarabel", "fonttools", "numpy", "pillow", "scipy", "skia-python", "soundfile", "soxr", "uharfbuzz",
#     "verovio==6.5.0",
# ]
# [tool.uv]
# exclude-newer = "2026-12-28T00:00:00Z"
# ///
"""The film of a piece: its score rolls to its sound.

    uv run --script film/film.py strip PIECE [OUT.png]          the whole line of music, to proof-read; needs no sound
    uv run --script film/film.py still PIECE SECOND OUT.png     one picture; "title" instead of a second: the title
    uv run --script film/film.py excerpt PIECE FROM TO OUT.mp4  these seconds, with their sound
    uv run --script film/film.py whole PIECE OUT.mp4            title and piece
    uv run --script film/film.py whole ORDER.json OUT.mp4       several pieces, a list before them, sources after them
    uv run --script film/film.py verify OUT.mp4                 does every note light up when it sounds?

PIECE is a folder as vox/stage.py leaves it, with score.musicxml, piece.json, mix.wav and mix.clock.json; or a score
alone, and --sound names its sound. The clock has the name of the sound: OUT.clock.json beside OUT.wav.

ORDER.json: {"title": "...", "pieces": ["sumer", {"piece": "score.musicxml", "sound": "out.wav", "title": "..."}],
"credits": "credits.txt"}. Its paths begin where it lies itself. What stands beside a piece replaces what piece.json or
the score say: title, by, from, voice, language, about. credits.txt: lines of text, "# " before a heading. Seconds, if
they are to be others: title_seconds (4), list_seconds (10), credits_seconds (12, for every page). Beside the film come
OUT.chapters.txt; OUT.plan.json, for verify; and OUT.parts, from which the next film takes what has not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import card
import check
import encode
from pen import Planes, ease, mix
from roll import Look, Roll
from score import opened

TITLE, LIST, SOURCES = 4.0, 10.0, 12.0  # seconds, with coming and going; YouTube wants chapters of ten at least
FADE = 0.5
Picture = Callable[[int], Planes]
CODE = b"".join(Path(__file__).with_name(f"{x}.py").read_bytes() for x in ("pen", "score", "space", "roll", "card"))


@dataclass
class Piece:
    name: str
    score: Path
    sound: Path
    about: dict

    @property
    def clock(self) -> Path:
        return self.sound.with_suffix(".clock.json")

    def roll(self, look: Look, length: float = 0.0) -> Roll:
        """length: seconds of the sound, if it goes on after the last note."""
        return Roll(self.score, look, self.about, json.loads(self.clock.read_text()), length)


@dataclass
class Part:
    """A stretch of the film that is encoded by itself. It begins and ends with empty paper."""

    kind: str  # list, piece, sources
    count: int  # pictures
    zero: int = 0  # the picture at which the sound begins
    end: float = 0.0  # of the sound that is heard, in seconds
    first: int = 0  # place in the film
    piece: Piece | None = None
    sound: np.ndarray | None = None
    page: Planes | None = None


def found(path: Path, sound: Path | None = None, sounding: bool = True, **more: str) -> Piece:
    """sounding: there has to be a sound with its clock. more: what is to be said of the piece."""
    about, name = {}, path.resolve().stem
    if path.is_dir():
        if (said := path / "piece.json").exists():
            about = json.loads(said.read_text("utf-8"))
        sound, path = sound or path / "mix.wav", path / "score.musicxml"
        path = path if path.exists() else path.with_suffix(".mxl")
    root = opened(path)
    makers = {e.get("type"): e.text for e in root.iterfind("identification/creator")}
    title = root.findtext("work/work-title") or root.findtext("movement-title") or name
    about = dict(title=title, by=makers.get("composer") or "") | about | more
    about["voice"] = card.sung(about)
    piece = Piece(name, path.resolve(), (sound or path.with_suffix(".wav")).resolve(), about)
    for f in (piece.sound, piece.clock) if sounding else ():
        if not f.exists():
            raise SystemExit(f"no {f}; vox.stage and vox.render leave a sound and its clock beside each other")
    return piece


# the pictures


def stands(part: Part, look: Look, stays: bool) -> Picture:
    """A still page that comes and goes; or it comes and stays."""
    empty, n = Planes.plain(look.width, look.height, look.paper), FADE * look.fps
    return lambda k: mix(empty, part.page, ease(min(k + 0.5, 1e9 if stays else part.count - k - 0.5) / n))


def rolls(part: Part, look: Look) -> Picture:
    """Title, score, empty paper."""
    roll = part.piece.roll(look, part.end)
    page, empty = card.title(part.piece.about, look), Planes.plain(look.width, look.height, look.paper)
    n = FADE * look.fps

    def picture(k: int) -> Planes:
        to = part.zero - k - 0.5  # until the sound begins; by then the score is there
        if to > n:
            return mix(empty, page, ease(min(k + 0.5, to - n) / n))
        return mix(empty, roll.frame(-to / look.fps), ease(min(n - to, part.count - k - 0.5) / n))

    return picture


# commands


def strip(o: argparse.Namespace, look: Look) -> None:
    start, piece = time.time(), found(o.piece, o.sound, sounding=False)
    if clocked := piece.clock.exists():
        roll = piece.roll(look)
    else:
        roll = Roll(piece.score, look, piece.about)
    print(f"{piece.name}: {roll.told()}; {time.time() - start:.1f} s")
    if not clocked:
        print(f"there is no {piece.clock.name} yet, so it is spaced as for 80 quarters a minute")
    if o.out:
        Image.fromarray(roll.sheet()).save(o.out)


def still(o: argparse.Namespace, look: Look) -> None:
    piece = found(o.piece, o.sound, sounding=o.second != "title")
    page = card.title(piece.about, look) if o.second == "title" else piece.roll(look).frame(float(o.second))
    Image.fromarray(page.rgb()).save(o.out, quality=88)


def excerpt(o: argparse.Namespace, look: Look) -> None:
    start, piece, since = time.time(), found(o.piece, o.sound), float(o.since)
    y = encode.sound(piece.sound)
    part = Part("piece", round((float(o.to) - since) * look.fps), round(-since * look.fps), encode.audible(y), 0, piece)
    roll, stream = piece.roll(look, part.end), o.out.with_suffix(".h264")
    encode.encode(lambda k: roll.frame(since + (k + 0.5) / look.fps), part.count, stream, look, o.workers)
    track = np.zeros((part.count * encode.RATE // look.fps, 2), np.float32)
    lay(track, y, -since)
    encode.join([stream], track, [], "", o.out, look)
    stream.unlink()
    noted(o.out, [part], look)
    print(f"{o.out}: {done(part.count, o.out, start, look)}")


def whole(o: argparse.Namespace, look: Look) -> None:
    start, home, order = time.time(), Path(), dict(pieces=[dict(piece=o.piece, sound=o.sound)])
    if o.piece.suffix == ".json":
        home, order = o.piece.parent, json.loads(o.piece.read_text("utf-8"))
    parts, streams = planned(home, order, look), []
    for part in parts:
        streams.append(kept(part, look, part is parts[-1], o.out.with_suffix(".parts"), o.workers))
    for old in set(streams[0].parent.glob("*.h264")) - set(streams):
        old.unlink()
    track = np.zeros(((parts[-1].first + parts[-1].count) * encode.RATE // look.fps, 2), np.float32)
    for part in parts:
        if part.sound is not None:
            lay(track, part.sound, (part.first + part.zero) / look.fps)
    if (top := float(np.abs(track).max())) > 1:
        print(f"the sound is too loud: {20 * math.log10(top):.1f} dB over full scale")
    begins = [(p.first / look.fps, chapter(p)) for p, before in zip(parts, [None, *parts])
              if p.kind != "sources" or before.kind != "sources"]
    ends = [t for t, _ in begins[1:]] + [len(track) / encode.RATE]
    title = order.get("title") or (parts[0].piece.about["title"] if parts[0].piece else "")
    encode.join(streams, track, [(a, b, name) for (a, name), b in zip(begins, ends)], title, o.out, look)
    if len(begins) > 1:
        lines = [f"{card.clock(t)} {name}\n" for t, name in begins]
        o.out.with_suffix(".chapters.txt").write_text("".join(lines), "utf-8")
    noted(o.out, parts, look)
    print(f"{o.out}: {done(parts[-1].first + parts[-1].count, o.out, start, look)}")


def verify(o: argparse.Namespace, _: Look) -> None:
    check.verify(o.film)


# what they share


def planned(home: Path, order: dict, look: Look) -> list[Part]:
    """What the film consists of, in order. The sounds are cut where they have died away."""
    parts = []
    for row in order["pieces"]:
        row = dict(piece=row) if isinstance(row, str) else dict(row)
        sound = row.pop("sound", None)
        piece = found(home / row.pop("piece"), sound and home / sound, **row)
        y = encode.sound(piece.sound)
        end = math.ceil(2 * encode.audible(y)) / 2  # so that a new mix rarely asks for new pictures
        y = y[:round((end + FADE) * encode.RATE)]
        n = min(len(y), round(FADE * encode.RATE))
        y[-n:] *= np.cos(np.linspace(0, np.pi / 2, n, dtype=np.float32))[:, None] ** 2
        zero = round(order.get("title_seconds", TITLE) * look.fps)
        parts.append(Part("piece", zero + math.ceil((end + FADE) * look.fps), zero, end, 0, piece, y))
    if len(parts) > 1:
        parts.insert(0, Part("list", round(order.get("list_seconds", LIST) * look.fps)))
    if "credits" in order:
        parts += [Part("sources", round(order.get("credits_seconds", SOURCES) * look.fps), page=page)
                  for page in card.sources((home / order["credits"]).read_text("utf-8"), look)]
    first = 0
    for p in parts:
        p.first, first = first, first + p.count
    if parts[0].kind == "list":
        rows = [(p.first / look.fps, p.piece.about) for p in parts if p.piece]
        parts[0].page = card.contents(order.get("title", ""), rows, look)
    return parts


def kept(part: Part, look: Look, last: bool, folder: Path, workers: int) -> Path:
    """The encoded stretch: the one made before if nothing it shows has changed."""
    h = hashlib.sha256(CODE + repr((astuple(look), part.kind, part.count, part.zero, part.end, last, FADE, encode.X264,
                                    encode.KEY, encode.CHUNK)).encode())
    if part.page:
        h.update(part.page.y.tobytes())
    if part.piece:
        h.update(json.dumps(part.piece.about, sort_keys=True).encode())
        h.update(part.piece.score.read_bytes() + part.piece.clock.read_bytes())
    name = part.piece.name if part.piece else part.kind
    out, start = folder / f"{name}-{h.hexdigest()[:12]}.h264", time.time()
    if not out.exists():
        encode.encode(rolls(part, look) if part.piece else stands(part, look, last), part.count, out, look, workers)
        print(f"{name}: {done(part.count, out, start, look)}", flush=True)
    return out


def lay(track: np.ndarray, y: np.ndarray, at: float) -> None:
    """Add a sound to the film's, at a second of the film."""
    a = round(at * encode.RATE)
    y = y[max(0, -a):]
    a = max(0, a)
    n = min(len(y), len(track) - a)
    track[a:a + n] += y[:n]


def chapter(p: Part) -> str:
    return ": ".join(filter(None, (p.piece.about["by"], p.piece.about["title"]))) if p.piece else dict(
        list="Pieces", sources="Sources")[p.kind]


def noted(out: Path, parts: list[Part], look: Look) -> None:
    rows = [dict(kind=p.kind, first=p.first, count=p.count, zero=p.zero, length=p.end) | (dict(
        name=p.piece.name, about=p.piece.about, score=str(p.piece.score), sound=str(p.piece.sound),
        clock=str(p.piece.clock)) if p.piece else {}) for p in parts]
    told = json.dumps(dict(height=look.height, fps=look.fps, parts=rows), ensure_ascii=False, indent=1)
    out.with_suffix(".plan.json").write_text(told, "utf-8")


def done(count: int, out: Path, start: float, look: Look) -> str:
    size = out.stat().st_size
    return (f"{card.clock(count / look.fps)} in {time.time() - start:.0f} s, {size / 1e6:.0f} MB, "
            f"{size * 8 / count * look.fps / 1e6:.1f} Mbit/s")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    usual = argparse.ArgumentParser(add_help=False)
    usual.add_argument("--sound", type=Path, help="for a score alone; or instead of mix.wav, with its own clock")
    usual.add_argument("--height", type=int, default=1080, help="2160 for 3840 x 2160")
    usual.add_argument("--fps", type=int, default=60)
    usual.add_argument("--workers", type=int, default=4, help="processes that draw and encode")
    what = a.add_subparsers(dest="what", required=True)
    for f, rest in ((strip, "piece out?"), (still, "piece second out"), (excerpt, "piece since to out"),
                    (whole, "piece out"), (verify, "film")):
        p = what.add_parser(f.__name__, parents=[usual])
        p.set_defaults(run=f)
        for name in rest.split():
            p.add_argument(name.strip("?"), nargs="?" if name[-1] == "?" else None,
                           type=Path if name.strip("?") in ("piece", "out", "film") else str)
    o = a.parse_args()
    o.run(o, Look(width=o.height * 16 // 9, height=o.height, fps=o.fps))


if __name__ == "__main__":
    main()

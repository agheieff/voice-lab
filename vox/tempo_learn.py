"""From recordings and their scores to a tempo file for --timing.

    python -m vox.tempo_learn my.json song.musicxml=song.wav                      # this performance, beat by beat
    python -m vox.tempo_learn anna.json a.musicxml=a.wav b.musicxml=b.wav ...     # somebody's habits, for other pieces

The recording may be of voice and instruments together. With one of them, the file holds its clock as well, so that the
piece is played as it was there. Habits need many pieces: of few, only what they show clearly is believed, and the rest
is as in vox/tempi/usual.json (--near: as in another file). Repeats have to be written out in the score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import beats, phrases, score, tempo, tempo_read
from .audio import load
from .tempo_score import Piece

STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
QUIET = 1.0  # seconds put before and after a recording: one that begins with the first note gives no time to find it
SUNG = 0.5  # what a note with words, or beside one, counts: a singer is often off the beat


def sounding(path: str | Path, without: tuple[str, ...] = ()) -> tuple[np.ndarray, float]:
    """All notes of a MusicXML score as they sound, for beats.clock (quarter, length, pitch, weight), and its end.
    without: parts that the recording does not have, by name."""
    root, rows, end = score.read(path), [], 0.0
    names = score.parts(root)
    if strange := set(without) - set(names.values()):
        raise ValueError(f"no part {sorted(strange)[0]!r} in {path}; there are: {', '.join(names.values())}")
    for p in [p for p in root.findall("part") if names[p.get("id")] not in without]:
        div, bar, up, open_ = 1, 0.0, 0, {}
        weight = SUNG if p.find(".//lyric") is not None else 1.0
        for m in p.findall("measure"):
            q = high = last = bar
            for e in m:
                if e.tag == "attributes":
                    div = int(e.findtext("divisions") or div)
                    if e.find("transpose") is not None:
                        up = int(e.findtext("transpose/chromatic") or 0) + 12 * int(
                            e.findtext("transpose/octave-change") or 0)
                elif e.tag in ("backup", "forward"):
                    q += (1 if e.tag == "forward" else -1) * int(e.findtext("duration")) / div
                elif e.tag == "note" and e.find("grace") is None:
                    d = int(e.findtext("duration") or 0) / div
                    at = last if e.find("chord") is not None else q
                    if (x := e.find("pitch")) is not None:
                        midi = 12 * (int(x.findtext("octave")) + 1) + STEP[x.findtext("step")] + up + int(
                            float(x.findtext("alter") or 0))
                        ties = {t.get("type") for t in e.findall("tie")}
                        if "stop" in ties and midi in open_:
                            rows[open_[midi]][1] = at + d - rows[open_[midi]][0]
                        else:
                            open_[midi] = len(rows)
                            rows.append([at, d, midi, weight])
                        if "start" not in ties:
                            open_.pop(midi, None)
                    last, q = at, max(q, at + d)
                high = max(high, q)
            bar = high
        end = max(end, bar)
    return np.array(sorted(rows)), end


def heard(path: str | Path, sound: str | Path, part: str = "", without: tuple[str, ...] = ()
          ) -> tuple[Piece, np.ndarray]:
    """A piece, and the clock of a recording of it. part: whose melody the habits look at; else the first with words."""
    root = score.read(path)
    if root.find(".//repeat") is not None:
        raise ValueError(f"{path} has repeats; write them out first")
    if not part:
        sung = [p.get("id") for p in root.findall("part") if p.find(".//lyric") is not None]
        part = (sung or [root.find("part").get("id")])[0]
    notes, info = score.musicxml(path, part)
    p = tempo.scored(notes, info, info["tempi"] or [(0.0, tempo.MIDDLE)])
    rows, end = sounding(path, without)
    quiet = np.zeros(int(QUIET * beats.SR), "f4")
    x = np.concatenate([quiet, load(sound, beats.SR), quiet])
    return p, beats.clock(rows, end, x, beat=phrases.beat(p.bars[0][2])) - [0, QUIET, 0]


def learnt(played: list[tuple[Piece, np.ndarray]], about: str = "", near: dict | None = None) -> dict:
    """A tempo file: habits, and of a single performance also its clock."""
    few = len(played) < 10
    manner = tempo_read.read(played, toward=near if few else None, about=about, strict=2.0 if few else 1.0)
    if len(played) == 1:
        p, rows = played[0]
        at = p.beats()[:, 0]
        s, there = beats.beats(rows, at)
        there[0] = True
        names = p.names or [str(i + 1) for i in range(len(p.bars))]
        manner["plan"] = dict(clock=[[_name(p, names, q), round(float(t), 3)] for q, t in zip(at[there], s[there])])
    return manner


def _name(p: Piece, names: list[str], q: float) -> str:
    i = int(np.searchsorted([b[0] for b in p.bars], q + 1e-6)) - 1
    return f"{names[i]}:{1 + (q - p.bars[i][0]) * int(p.bars[i][2].split('/')[1]) / 4:g}"


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("pieces", nargs="+", metavar="SCORE=RECORDING")
    a.add_argument("--part", default="", help="whose melody the habits look at")
    a.add_argument("--without", nargs="+", default=[], metavar="PART", help="parts of the score not in the recording")
    a.add_argument("--about", default="", help="who played, when")
    a.add_argument("--near", default=str(Path(__file__).parent / "tempi/usual.json"))
    o = a.parse_args()
    played = []
    for pair in o.pieces:
        path, _, sound = pair.partition("=")
        p, rows = heard(path, sound, o.part, tuple(o.without))
        sure = np.mean(rows[:-1, 2] > tempo_read.SURE)
        print(f"{sound}: {rows[0, 1]:.1f} to {rows[-1, 1]:.1f} s, {sure:.0%} of the places are surely found")
        played.append((p, rows))
    manner = learnt(played, o.about, tempo.load(o.near))
    o.out.write_text(json.dumps(manner, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"{o.out}: explains {manner['measured']['explained_beats']:.0%} of the tempo from beat to beat")


if __name__ == "__main__":
    main()

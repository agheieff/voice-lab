"""One phrase, many voices: the first half of songs/dona with one thing changed at a time.

    python -m songs.tour OUT_DIR [--voice voice2 --perf perf2 --time time2 --device cpu --steps 8]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vox import room, score
from vox.audio import SR, save
from vox.sing import Singer, Style
from vox.stage import PLAN, Piece

BASS, TENOR, SOP = {"IT-Bass-1": 1.0}, {"DE-Tenor-1": 1.0}, {"IT-Soprano-1": 1.0}
TOUR = [  # what one hears, semitones from the written pitch, style
    ("bass", 0, Style(voice=BASS)),
    ("tenor", 5, Style(voice=TENOR, accent="IT-Bass-1")),
    ("soprano", 17, Style(voice=SOP, vibrato=0.5)),
    ("a singer who does not exist: half tenor, half bass", 3, Style(
        voice={"FR-Tenor-1": .5, "IT-Bass-2": .5}, manner="IT-Bass-2")),
    ("bass, straight tone", 0, Style(voice=BASS, vibrato=0.0)),
    ("bass, wide vibrato", 0, Style(voice=BASS, vibrato=1.0)),
    ("bass with a larger body", 0, Style(voice=BASS, body=-3.0)),
    ("bass with a smaller body", 0, Style(voice=BASS, body=3.0)),
    ("bass, breathy", 0, Style(voice=BASS, tech=4)),
    ("a pop singer", 12, Style(voice={"EN-Alto-1": 1.0}, accent="IT-Soprano-1", manner="EN-Alto-1", bel=0)),
]


def phrase(transpose: int) -> score.Song:
    p = Piece(Path(__file__).parent / "dona")
    p.want["pitch"] = transpose
    return p.song("Bass", to="5")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--voice", default="voice2")
    a.add_argument("--perf", default="perf2")
    a.add_argument("--time", default="time2")
    a.add_argument("--device", default="cpu")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--tries", type=int, default=1, help="renderings of each, of which the clearest is kept")
    a.add_argument("--only", type=int, nargs="*")
    o = a.parse_args()
    if o.device != "cpu":
        from vox import polite
        polite.claim()
    g = Singer(o.voice, o.perf, o.time, o.device)
    parts, index, at = [], [], 0.0
    for k, (name, shift, st) in enumerate(TOUR):
        if o.only and k not in o.only:
            continue
        st.seed, st.tries = 3, o.tries
        y, f = g.sing(phrase(shift), st, lead=0.5, tail=0.8, steps=o.steps)
        save(o.out / f"stems/tour-{k}.wav", y, SR, "FLOAT")
        np.savez_compressed(o.out / f"stems/tour-{k}.npz", **{q: f[q] for q in PLAN})
        y = room.stage([y * 10 ** ((-24 - room.loudness(y)) / 20)], [(0.0, 2.6)], room.CHAMBER, None, -3.0)
        y = y[:, : int(11.2 * SR)]
        y[:, -SR // 2:] *= np.cos(np.linspace(0, np.pi / 2, SR // 2)) ** 2
        parts.append(y)
        index.append(dict(start=round(at, 1), what=name))
        at += y.shape[1] / SR
        print(name, flush=True)
    save(o.out / "tour.wav", room.finish(np.concatenate(parts, 1)).T, SR)
    (o.out / "tour.json").write_text(json.dumps(index, indent=1), "utf-8")
    print("\n".join(f"{int(x['start']) // 60}:{int(x['start']) % 60:02d}  {x['what']}" for x in index))


if __name__ == "__main__":
    main()

"""Render the pieces: one stem per singer, then the room.

    python -m songs.show OUT_DIR PIECE [PIECE ...] [--voice voice2 --perf perf2 --time time2]
                         [--device cpu] [--steps 8] [--seed 1] [--takes 16 --tries 6] [--only Basso]
                         [--style rubato=0.9 diction=0.8] [--timing vox/tempi/norris-1926.json]

PIECE is dona, cara, apres, cruda or jacques. Stems are kept (OUT_DIR/stems), so a mix can be redone
without singing again: --mix. The accompaniments are not part of this repository; without them the voice
sings alone. MuseScore makes them: python -m songs.apres OUT_DIR, python -m songs.cara OUT_DIR. --timing is for these
two and has to be given there too, so every timing needs an OUT_DIR of its own.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from vox import room, tempo
from vox.audio import SR, save
from vox.score import Song
from vox.sing import Singer, Style

from . import apres, cara, cruda, dona, jacques

LEAD = 0.9
PLAN = ("ph", "word", "note", "f0", "loud", "noise")  # what is kept beside a stem


@dataclass
class Part:
    song: Callable[[], Song]
    style: Style
    place: tuple[float, float] = (0.0, 2.6)  # metres right of the centre, away from the microphones
    gain: float = 0.0


@dataclass
class Piece:
    parts: dict[str, Part]
    hall: room.Hall = room.CHURCH
    wet: float = 0.0
    band: str = ""  # an accompaniment already recorded, in OUT_DIR
    band_gain: float = 0.0  # dB above the singers while they sing
    band_at: float = LEAD  # when it starts
    players: dict[str, tuple[str, tuple[float, float], float]] = field(default_factory=dict)  # file, place, gain


def choir(song: Callable[[str], Song], rows: dict[str, tuple], vibrato: float, seed: int) -> dict[str, Part]:
    """rows: singer, whose pronunciation is borrowed if the language is foreign to the singer, place, gain."""
    return {v: Part(lambda v=v: song(v), Style(voice={who: 1.0}, accent=accent, vibrato=vibrato, rubato=0.0,
                                               seed=seed + i),  # they have to stay together
                    place, gain) for i, (v, (who, accent, place, gain)) in enumerate(rows.items())}


def pieces(timing: dict | None = None) -> dict[str, Piece]:
    """timing: habits of tempo or a plan (vox/tempo.py), for apres and cara."""
    own = tempo.soloist(timing or {})
    out = {"dona": Piece({"solo": Part(dona.song, Style(voice={"IT-Bass-1": 1.0}))}, room.CHAMBER, -3.0)}
    out["cruda"] = Piece(choir(lambda v: cruda.song(v, transpose=-5), {
        "Canto": ("IT-Soprano-1", "", (-1.3, 2.8), 0), "Quinto": ("FR-Tenor-1", "IT-Bass-1", (1.35, 2.8), 0),
        "Alto": ("DE-Soprano-1", "IT-Soprano-1", (-0.65, 2.55), 0),
        "Tenor": ("DE-Tenor-1", "IT-Bass-1", (0.7, 2.55), 0),
        "Basso": ("IT-Bass-2", "", (0.0, 2.45), 1)}, 0.3, 10), room.CHAMBER, 1.5)
    out["apres"] = Piece({"voice": Part(lambda: apres.song(transpose=-12, timing=timing), Style(
        voice={"FR-Tenor-1": 1.0}, seed=5, **(dict(rubato=0.7) | own)), (0.0, 2.6))},
                         room.CHAMBER, 1.0, band="piano/apres.wav", band_gain=-6.0)
    desk = dict(V1=(-2.6, 4.2), V2=(2.6, 4.2), VA=(1.0, 5.4), VC=(-1.0, 5.4), DB=(0.4, 7.0))
    out["cara"] = Piece({"rinaldo": Part(lambda: cara.song(timing=timing), Style(
        voice={"IT-Soprano-1": 1.0}, seed=7, **(dict(rubato=0.7) | own)), (0.0, 2.9))},
                        room.THEATRE, 1.0, band_gain=-6.0, band_at=LEAD - 0.08,  # bows speak late
                        players={k: (f"strings/cara-{k}.wav", x, -3.0 * (k == "DB")) for k, x in desk.items()})
    native = dict(fr=("FR-Soprano-1", 62, 0), it=("IT-Bass-1", 50, 1), de=("DE-Soprano-1", 62, 1),
                  ru=("RU-Alto-1", 62, 0), es=("ES-Bass-1", 50, 0), en=("EN-Alto-1", 62, 0),
                  zh=("ZH-Tenor-1", 50, 0))
    out["jacques"] = Piece({k: Part(lambda k=k, n=n, i=i: jacques.song(k, n, start=8.0 * i, bpm=104),
                                    Style(voice={v: 1.0}, bel=b, rubato=0.0, seed=40 + i),
                                    ((i - 3) * 0.55, 2.2 + 0.1 * abs(i - 3)))
                            for i, (k, (v, n, b)) in enumerate(native.items())}, room.CHAMBER)
    return out


def sing(g: Singer, p: Part, seed: int, steps: int, plan: Path) -> np.ndarray:
    st = p.style
    st.seed += 1000 * seed
    y, f = g.sing(p.song(), st, lead=LEAD, tail=1.5, steps=steps)
    plan.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(plan, **{k: f[k] for k in PLAN})
    return y


def _stereo(f: Path) -> np.ndarray:
    x, rate = sf.read(f, always_2d=True)
    return np.stack([soxr.resample(c, rate, SR, quality="HQ") for c in x.T])


def mix(piece: Piece, stems: dict[str, np.ndarray], out: Path) -> np.ndarray:
    """Every voice at the same loudness plus its gain; the accompaniment band_gain above the voices."""
    rows = [(v * 10 ** ((-24 - room.loudness(v)) / 20), piece.parts[k].place, piece.parts[k].gain)
            for k, v in stems.items()]
    late = int(piece.band_at * SR)
    files = [f for f in [piece.band, *(f for f, *_ in piece.players.values())] if f]
    alone = [f for f in files if not (out / f).exists()]
    if alone:
        print(f"no accompaniment, the voice sings alone ({out / alone[0]} is missing)")
    if piece.players and not alone:
        crew = {k: np.pad(_stereo(out / f).mean(0), (late, 0)) for k, (f, _, _) in piece.players.items()}
        n = max(map(len, [*crew.values(), *(r[0] for r in rows)]))
        crew = {k: np.pad(x, (0, n - len(x))) for k, x in crew.items()}
        hand = room.ride(sum(crew.values()), 0.35)
        sung = sum(np.pad(x, (0, n - len(x))) for x, *_ in rows)
        level = piece.band_gain + room.beside(sung, sum(crew.values()) * hand)
        rows += [(crew[k] * hand, place, gain + level) for k, (_, place, gain) in piece.players.items()]
    y = room.stage([r[0] for r in rows], [r[1] for r in rows], piece.hall, [r[2] for r in rows], piece.wet)
    if piece.band and not alone:
        b = np.pad(_stereo(out / piece.band), ((0, 0), (late, 0)))
        n = max(y.shape[1], b.shape[1])
        y, b = (np.pad(x, ((0, 0), (0, n - x.shape[1]))) for x in (y, b))
        y = y + b * 10 ** ((piece.band_gain + room.beside(y, b)) / 20)
    return room.finish(y)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("pieces", nargs="+")
    a.add_argument("--voice", default="voice2")
    a.add_argument("--perf", default="perf2")
    a.add_argument("--time", default="time2")
    a.add_argument("--device", default="cpu")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--takes", type=int, default=8, help="performances per part; each phrase keeps the cleanest")
    a.add_argument("--tries", type=int, default=1, help="renderings per part, of which the clearest is kept")
    a.add_argument("--only", nargs="*")
    a.add_argument("--style", nargs="*", default=[], metavar="KEY=NUMBER", help="any number of vox.sing.Style")
    a.add_argument("--timing", default="", help="habits of tempo or a plan of the piece: FILE.json[:AMOUNT]")
    a.add_argument("--mix", action="store_true")
    o = a.parse_args()
    all_, g = pieces(tempo.asked(o.timing) if o.timing else None), None
    for name in o.pieces:
        piece, stems = all_[name], {}
        for part, p in piece.parts.items():
            f = o.out / f"stems/{name}-{part}.wav"
            if not o.mix and (not o.only or part in o.only):
                if g is None:
                    if o.device != "cpu":
                        from vox import polite
                        polite.claim()
                    g = Singer(o.voice, o.perf, o.time, o.device)
                t = time.time()
                p.style.takes, p.style.tries = o.takes, o.tries
                for k, v in (q.split("=") for q in o.style):
                    setattr(p.style, k, type(getattr(p.style, k))(float(v)))
                y = sing(g, p, o.seed, o.steps, f.with_suffix(".npz"))
                save(f, y, SR, "FLOAT")
                print(f"{name} {part}: {len(y) / SR:.1f} s in {time.time() - t:.0f} s", flush=True)
            if f.exists():
                stems[part] = sf.read(f)[0]
        y = mix(piece, stems, o.out)
        save(o.out / f"{name}.wav", y.T, SR)
        print("wrote", o.out / f"{name}.wav", f"{y.shape[1] / SR:.1f} s", flush=True)


if __name__ == "__main__":
    main()

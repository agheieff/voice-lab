"""Singers of the sets as a real separator takes them out of a real orchestra, for some rows of the training.

    python -m vox.apart mix DIR --music FOLDER --sets it de ... [--of it de] [--hours 10]    writes DIR/mix-00.flac ...
    python -m vox.apart pack DIR...                                      when DIR/voice-00.flac ... are there, too

In between any separator turns every mix-NN.flac into the voice in it, voice-NN.flac, as long as before
(colab/separate.py does it on a rented card). vox/wear.py imitates what such a program leaves of a singer, but the real
one is harder to understand (OLD.md), and an imitation knows only what somebody has noticed.

mix lays stretches of the sets into music of FOLDER, instruments without singers, and wears all of it as an old
recording is worn. Clips that are kept out of the training stay out here, too. pack lays the voices into data/apart,
beside the sets and not into them; vox.train_voice draws from there if it finds something.
"""

from __future__ import annotations

import argparse
import os
from bisect import bisect_right
from dataclasses import fields
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from .audio import BANDS, FPS, HOP, SR, mel
from .data import Timeline
from .paths import DATA, fresh, plainly
from .wear import Medium, draw, loud, wear

FOLDER = DATA / "apart"
LONG, EDGE = 2048, 24  # frames of a stretch, and at its ends, where the separator hears two of them, what is not used
FILE = 50  # stretches in a file: twenty minutes
SHARE = 0.4  # of the rows that hear an old recording throughout, how many hear one of these
OFTEN = dict(horn=1.0, disc=3.0, film=2.0, tape=1.5, hall=0.8)  # what orchestras were recorded with
SOUNDS = (".flac", ".wav", ".aif", ".aiff", ".ogg", ".mp3")


def places(tl: Timeline, held: set[str], weight: dict[str, float], many: int, rng: np.random.Generator,
           only: list[str] | None = None) -> list[int]:
    """First frames of so many stretches, each of one singer, drawn as the training draws clips. None overlap.
    only: from these sets."""
    begin, at, p = [c["at"] for c in tl.clips], [], []
    for a, b in (part for row in tl.stretches(held) for part in row):
        for s in range(a + int(rng.integers((b - a) % LONG + 1)), b - LONG + 1, LONG):
            c = tl.clips[bisect_right(begin, s + LONG // 2) - 1]
            if not only or c["set"] in only:
                at.append(s)
                p.append(weight.get(c["singer"], 1.0) * weight.get(c["id"], 1.0))
    return sorted(at[i] for i in rng.choice(len(at), min(many, len(at)), False, np.array(p) / np.sum(p)))


def music(files: list[Path], rng: np.random.Generator) -> tuple[str, float, np.ndarray]:
    """A stretch out of one of them, where something is played: file, second, sound."""
    for _ in range(100):
        path = files[int(rng.integers(len(files)))]
        about = sf.info(path)
        n = int(LONG * HOP / SR * about.samplerate) + 64
        if about.frames <= n:
            continue
        a = int(rng.integers(about.frames - n))
        x, sr = sf.read(path, n, a, dtype="float32", always_2d=True)
        x = soxr.resample(x.mean(1), sr, SR)[:LONG * HOP]
        if float(loud(torch.from_numpy(x)[None])) > 0.003:
            return path.name, a / sr, x
    raise ValueError("this music is too short or too soft")


def mix(tl: Timeline, held: set[str], weight: dict[str, float], folder: Path, out: Path, hours: float, seed: int,
        only: list[str] | None = None) -> None:
    fresh(out, "mix-*", "voice-*", "table.npz")
    rng, dice = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SOUNDS)
    if not files:
        raise ValueError(f"no music in {folder}")
    at = [int(a) for a in rng.permutation(places(tl, held, weight, round(hours * 3600 * FPS / LONG), rng, only))]
    out.mkdir(parents=True, exist_ok=True)
    rows, media = [], []
    for k in range(0, len(at), FILE):
        sound = []
        for a in at[k:k + FILE]:
            kind = str(rng.choice(list(OFTEN), p=np.array(list(OFTEN.values())) / sum(OFTEN.values())))
            medium, (piece, begin, x) = draw(dice, 1, kind, "mixed"), music(files, rng)
            own = int(rng.integers(2 ** 31))
            w = torch.from_numpy(tl.wave(a, LONG).astype(np.float32) / 32768)[None]
            y = wear(w, torch.Generator().manual_seed(own), medium, torch.from_numpy(x)[None])[0].numpy()
            scale = min(1.0, 0.7 / float(np.abs(y).max()))
            i = bisect_right(tl.base, a) - 1
            top = float(torch.minimum(medium.top, medium.cut))
            rows.append((tl.names[i], a - tl.base[i], scale, top, own, kind, piece, begin))
            media.append(np.concatenate([getattr(medium, f.name)[0].numpy() for f in fields(Medium)]))
            sound.append(y * scale)
        y = np.concatenate(sound)  # both sides alike: some of these programs want two
        sf.write(out / f"mix-{k // FILE:02d}.flac", np.stack([y, y], 1), SR, subtype="PCM_16")
        print(f"{k + len(sound)} of {len(at)} stretches", flush=True)
    names = ("set", "at", "scale", "top", "seed", "kind", "piece", "second")
    np.savez(out / "table.npz", medium=np.array(media, np.float32), **dict(zip(names, map(np.array, zip(*rows)))))


def alike(voice: np.ndarray, clean: np.ndarray) -> float:
    """How well the course of the loudness between 300 and 3500 Hz agrees, -1 to 1."""
    m = mel(torch.from_numpy(np.stack([voice, clean]).astype(np.float32)))[..., (BANDS > 300) & (BANDS < 3500)]
    a, b = m.mul(2).exp().sum(2).add(1e-7).log().numpy()
    there = b > b.max() - 7  # 30 dB
    return float(np.corrcoef(a[there], b[there])[0, 1])


def pack(folders: list[Path], tl: Timeline, out: Path = FOLDER) -> None:
    """The voices one behind the other, as loud as the singers were; without those that the separator did not find."""
    out.mkdir(parents=True, exist_ok=True)
    part, keep = out / f"wave.{os.getpid()}.part", []
    with open(part, "wb") as to:
        for d in folders:
            t = dict(np.load(d / "table.npz"))
            for k in range(0, len(t["at"]), FILE):
                x, sr = sf.read(d / f"voice-{k // FILE:02d}.flac", dtype="float32", always_2d=True)
                many = min(FILE, len(t["at"]) - k)
                if sr != SR or len(x) != many * LONG * HOP:
                    raise ValueError(f"{d}/voice-{k // FILE:02d}.flac is not as long as its mixture")
                for i, y in enumerate(x.mean(1).reshape(many, -1), k):
                    clean = tl.wave(tl.base[tl.names.index(str(t["set"][i]))] + int(t["at"][i]), LONG) / 32768
                    if (same := alike(y, clean)) > 0.4:
                        to.write((y / t["scale"][i] * 32767).clip(-32767, 32767).round().astype("<i2").tobytes())
                        keep.append((t["set"][i], t["at"][i], t["top"][i], t["kind"][i], same))
            print(f"{d}: {len(keep)} stretches so far", flush=True)
    np.savez(out / "table.npz", **dict(zip(("set", "at", "top", "kind", "same"), map(np.array, zip(*keep)))))
    part.replace(out / "wave.i16")


class Apart:
    """What pack has laid down, as far as it belongs to these sets and to nothing that is held back."""

    def __init__(self, tl: Timeline, held: set[str], folder: Path = FOLDER) -> None:
        t = np.load(folder / "table.npz")
        self.file = folder / "wave.i16"
        kept = np.zeros(tl.n + 1, np.int32)
        for c in tl.clips:
            if c["id"] in held:
                kept[c["at"] + 1:c["at"] + c["n"] + 1] = 1
        kept = np.cumsum(kept)
        self.rows, self.at = [], []
        for i, (s, a) in enumerate(zip(t["set"].tolist(), t["at"].tolist())):
            if s in tl.names and kept[(a := a + tl.base[tl.names.index(s)]) + LONG] == kept[a]:
                self.rows.append(i)
                self.at.append(a)
        self.top = t["top"]

    def some(self, rng: np.random.Generator, size: int, rows: range, lay: list[list[tuple[int, int]]]
             ) -> dict[str, torch.Tensor]:
        """Lets some of these rows of a batch begin where there is a stretch, and gives its sound for them; top is
        where it ends, in Hz, 0 for the other rows."""
        sound, top = np.zeros((len(rows), size * HOP), "<i2"), np.zeros(len(rows), np.float32)
        for j, row in enumerate(rows):
            if self.rows and rng.random() < SHARE:
                k = int(rng.integers(len(self.rows)))
                a = int(rng.integers(EDGE, LONG - EDGE - size + 1))
                lay[row] = [(self.at[k] + a, size)]
                sound[j] = np.fromfile(self.file, "<i2", size * HOP, offset=2 * (self.rows[k] * LONG + a) * HOP)
                top[j] = self.top[self.rows[k]]
        return dict(apart=torch.from_numpy(sound), apart_top=torch.from_numpy(top))


@plainly
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = p.add_subparsers(dest="what", required=True)
    a = does.add_parser("mix")
    a.add_argument("out", type=Path)
    a.add_argument("--music", type=Path, required=True)
    a.add_argument("--sets", nargs="+", required=True, help="all sets of the training, in its order")
    a.add_argument("--of", nargs="*", default=[], help="singers of these only")
    a.add_argument("--keep", nargs="*", default=[], help="singers never to learn from")
    a.add_argument("--new", nargs="*", default=[])
    a.add_argument("--hours", type=float, default=10)
    a.add_argument("--seed", type=int, default=0)
    a = does.add_parser("pack")
    a.add_argument("folders", type=Path, nargs="+")
    o = p.parse_args()
    if o.what == "mix":
        from .train_voice import plan
        mix(*plan(o), o.music, o.out, o.hours, o.seed, o.of)
    else:
        sets = list(dict.fromkeys(s for d in o.folders for s in np.load(d / "table.npz")["set"].tolist()))
        pack(o.folders, Timeline(sets))


if __name__ == "__main__":
    main()

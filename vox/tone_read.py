"""How tones.json was made: from the twenty trained singers of VocalSet, where they sing out.

    python -m vox.tone_read        reads the packed set "vs" and writes vox/tones.json

Each of them sang the same scales, arpeggios and long notes on a, e, i, o and u, some with forte, some with vibrato
asked for. There the three numbers of a tone are read, singer by singer and note by note. "early" and "choir" are the
middle of the singers. "opera" has the treble and the ring that only the upper quarter of them reach: a voice that is to
fill a house. Whether trained singers have less ring in a choir is disputed, so nothing is said of it here.

The first overtone of the women is read from the three songs that each of them sang. In the exercises they have 5 to 11
dB more of it, and a voice that is brought there sings an aria more lightly than they do. Men sing both alike. No song
goes up to F sharp 5; what stands there is what they do at E flat.

One man, who sang as high as the women, is left out. The numbers are rounded: the singers themselves lie 4 to 9 dB
apart, so nobody should take a decimal for knowledge.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .audio import mel
from .colour import _note
from .data import Timeline
from .paths import given
from .rmvpe import fill
from .tone import NAMES, Sung

OUT = ("forte", "vibrato")  # in the name of an exercise in which they sing out
SONG = re.compile(r"[fm]\d+_(caro|dona|row)")  # the names of the songs begin like this
SCHOOLS = dict(opera=(50, 75, 75), early=(50, 50, 50), choir=(50, 50, 50))  # so many of 100 singers have less of each
KEPT = dict(women=(60, 66, 72, 78), men=(45, 51, 57, 63))  # MIDI notes that stand in the file
BESIDE = {-3: 0.25, 0: 0.5, 3: 0.25}  # semitones: where an overtone meets a formant one note stands out by itself
KEYS = "ph since until f0 loud noise voiced".split()


def read(tl: Timeline, clips: list[dict], notes: np.ndarray) -> np.ndarray:
    """(notes, 3): the numbers of one singer, nan where hardly anything is sung."""
    pictures, frames = [], []
    for c in clips:
        z = slice(c["at"], c["at"] + c["n"])
        f = {k: np.asarray(tl.f[k][z]) for k in KEYS}
        m = mel(torch.from_numpy(tl.wave(z.start, c["n"]).astype(np.float32) / 32768)[None])[0].numpy()
        n = min(len(m), c["n"])
        pictures.append(m[:n])
        frames.append({k: v[:n] for k, v in (f | dict(ph=f["ph"].astype(int), f0=fill(f["f0"]))).items()})
    f = {k: np.concatenate([x[k] for x in frames]) for k in KEYS}
    return Sung.of(np.concatenate(pictures), f, (notes - 60) / 12, most=2000).numbers()


def _reached(xs: list[np.ndarray]) -> np.ndarray:
    """(singers, notes, 3), without the notes that fewer than half of them reach."""
    x = np.stack(xs)
    x[:, np.isfinite(x[..., 0]).sum(0) < len(xs) / 2] = np.nan
    return x


def table(tl: Timeline) -> dict[str, dict]:
    """What stands in tones.json."""
    by, songs = defaultdict(list), defaultdict(list)
    for c in tl.clips:
        name = Path(c["id"]).name
        if any(k in name for k in OUT):
            by[c["singer"]].append(c)
        if SONG.match(name) and c["singer"].startswith("VS-f"):
            songs[c["singer"]].append(c)
    notes = np.array(sorted({k + d for at in KEPT.values() for k in at for d in BESIDE}))
    seen = {s: read(tl, cs, notes) for s, cs in sorted(by.items())}
    middle = {s: np.median(notes[np.isfinite(x[:, 0])]) for s, x in seen.items()}
    groups = dict(women=[x for s, x in seen.items() if s.startswith("VS-f")],
                  men=[x for s, x in seen.items() if s.startswith("VS-m") and middle[s] < 60])
    out = {school: {} for school in SCHOOLS}
    for sex, xs in groups.items():
        x = _reached(xs)
        if sex == "women":
            x[..., 0] = _reached([read(tl, songs[s], notes) for s in sorted(songs)])[..., 0]
        apart = np.nanmean(np.subtract(*np.nanpercentile(x, (75, 25), 0)), 0)
        print(f"{sex}: {len(xs)} singers; between their quarters lie {', '.join(f'{v:.1f}' for v in apart)} dB")
        for school, parts in SCHOOLS.items():
            v = np.stack([np.nanpercentile(x[..., i], q, 0) for i, q in enumerate(parts)], 1)
            rows = out[school][sex] = {}
            for k in KEPT[sex]:
                near = np.array([v[notes == k + d][0] for d in BESIDE])
                mean = np.ma.average(np.ma.masked_invalid(near), 0, list(BESIDE.values()))
                rows[_note((k - 60) / 12)] = dict(zip(NAMES, map(int, np.round(mean))))
    return out


def main() -> None:
    if more := given(__doc__):
        raise SystemExit(f"{' '.join(more)}: vox.tone_read knows no options")
    rows = [f' "{school}": {{\n' + ",\n".join(f'  "{sex}": {json.dumps(x)}' for sex, x in d.items()) + "\n }"
            for school, d in table(Timeline(["vs"])).items()]
    path = Path(__file__).parent / "tones.json"
    path.write_text("{\n" + ",\n".join(rows) + "\n}\n", "utf-8")
    print(path.read_text("utf-8"), end="")


if __name__ == "__main__":
    main()

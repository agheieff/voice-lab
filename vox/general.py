"""What singers have in common: the first half of vox/habits.json, from which vox.manner starts with a new singer.

    python -m vox.general [OUT.json]

reads 24 lines each of 22 singers in the sets it, fr, de, es, en, ru and m4 of vox.pack and writes what they share, how
far they are apart in it and how much one of them varies; without OUT into vox/habits.json. M4-Soprano-1 and M4-Tenor-4,
on whom it is measured how well an unknown voice is copied, are not among them.

The other half of the file, "performer", says the same of the network vox/perform.py, and is not made here. It was read
from 168 of its performances: eight lines each of seven singers, sung as nobody, after a recording of the singer, and
with the singer's name. With another performer it has to be measured anew.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import numpy as np

from . import chain, ear, example, manner, take
from .paths import SETS, new, plainly

WHO = dict(it="IT-Soprano-1 IT-Bass-1 IT-Bass-2", fr="FR-Tenor-1 FR-Soprano-1", de="DE-Soprano-1 DE-Tenor-1",
           es="ES-Bass-1 ES-Soprano-1", en="EN-Alto-1 EN-Tenor-1", ru="RU-Alto-1",
           m4="M4-Alto-1 M4-Alto-2 M4-Alto-4 M4-Tenor-1 M4-Tenor-2 M4-Tenor-5 M4-Bass-1 M4-Bass-2 M4-Soprano-2 "
              "M4-Soprano-3")
LINES, SIZE = 24, (250, 1400)  # of every singer, of so many frames


def lines(s: ear.Set, who: str) -> Iterator[tuple[list[chain.Link], list[dict]]]:
    """The notes of somebody's lines and what they say, with the pitches that are sung and not those of the score."""
    loud, noise = (np.memmap(SETS / s.name / f"{k}.bin", "f2", "r") for k in ("loud", "noise"))
    clips = [c for c in s.clips if c["singer"] == who and SIZE[0] < c["n"] < SIZE[1]]
    for i in np.random.default_rng(0).permutation(len(clips))[:LINES]:
        q = s.cut(clips[i])
        f0, voiced = s.f0[q], s.voiced[q]
        note, off = example.notes(np.where(voiced > 0, f0, 0), voiced)
        clip = example.give_notes(dict(clips[i]), note)
        row = chain.links(clip)
        if len(row) > 2:
            yield row, take.read(row, chain.label_frames(clip, clip["n"])["ph"], f0 * 2 ** (-off / 12),
                                 np.asarray(loud[q], float), np.asarray(noise[q], float), voiced, 1.0)[0]


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=new(".json"), nargs="?", default=manner.GENERAL)
    o = a.parse_args()
    singers = []
    for name, who in WHO.items():
        s = ear.Set(name)
        for w in who.split():
            singers.append(list(lines(s, w)))
            print(f"{w}: {len(singers[-1])} lines, {sum(len(row) for row, _ in singers[-1])} notes", flush=True)
    manner.general(singers).save("singers", o.out)


if __name__ == "__main__":
    main()

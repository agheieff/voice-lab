"""Dona nobis pacem: eight bars written for trying out voices. Traditional words, a melody of its own."""

from __future__ import annotations

from vox.phones import _nfc
from vox.score import Clock, Song, build

# quarter, length, MIDI pitch, syllable, its sounds; - the word goes on; no syllable: the last one goes on
NOTES = [(0, 2, 62, "Do-", "d̪ o"), (2, 1, 65, "na", "n a"), (3, 2, 69, "no-", "n o"), (5, 1, 67, "bis", "b i s"),
         (6, 1, 65, "pa-", "p a"), (7, 1, 64), (8, 1, 62), (9, 1, 61, "cem", "k e m"), (10, 2, 62),
         (13, 1, 69, "Do-", "d̪ o"), (14, 1, 67, "na", "n a"), (15, 1, 65, "no-", "n o"), (16, 2, 64, "bis", "b i s"),
         (18, 1, 67, "pa-", "p a"), (19, 1, 65), (20, 1, 64), (21, 1, 61, "cem", "k e m"), (22, 2, 62)]


def notes() -> list[dict]:
    out = []
    for q, dur, midi, *word in NOTES:
        n = dict(q=q, dur=dur, midi=midi)
        if word:
            n |= dict(lyric=word[0].rstrip("-"), join=word[0].endswith("-"), ph=_nfc(word[1]).split())
        out.append(n)
    return out


def song(transpose: int = -12, bars: int = 8) -> Song:
    return build([n for n in notes() if n["q"] < 3 * bars], "la", Clock([(0, 72)]), transpose)

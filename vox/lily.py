"""Reads single-voice staves from a simple LilyPond score: \\relative, German note names, no macros."""

from __future__ import annotations

import re

STEP = dict(c=0, d=2, e=4, f=5, g=7, a=9, h=11)
LETTERS = "cdefgah"
NOTE = re.compile(r"^(r|R|[a-h](?:is|es|s)*)([',]*)(\d*)(\.*)(?:\*(\d+))?$")


def _white(letter: str, steps: int) -> int:
    i = LETTERS.index(letter) + steps
    return STEP[LETTERS[i % 7]] + 12 * (i // 7) - STEP[letter]


def relative(text: str, start: str) -> list[dict]:
    """Notes and rests: q, dur, midi, name, clef, tie (to the next), new (a syllable may begin here).

    start is the pitch after \\relative. Notes under one written beam, and those between \\melisma
    and \\melismaEnd, belong to one syllable. Reading ends at a \\bar or after a \\fermata.
    """
    last, letter = 48 + 12 * (start.count("'") - start.count(",")) + STEP[start[0]], start[0]
    q, dur, dots, clef, out = 0.0, 4, 0, "", []
    beam = melisma = tie = False
    for tok in re.sub(r"([\[\]~|])", r" \1 ", text.replace("\\", " \\")).split():
        if tok == "~":
            tie = out[-1]["tie"] = True
        elif tok in "[]":
            beam = tok == "["
        elif tok in ("\\melisma", "\\melismaEnd"):
            melisma = tok == "\\melisma"
        elif tok in ("\\bar", "\\fermata"):
            break
        elif tok in ("treble", "alto", "tenor", "bass"):
            clef = tok
        elif m := NOTE.match(tok):
            name, octave, d, dot, times = m.groups()
            if d:
                dur, dots = int(d), len(dot)
            n = dict(q=q, dur=4 / dur * (2 - 0.5 ** dots) * int(times or 1), clef=clef)
            if name in "rR":
                n["rest"] = True
            else:
                to = "h" if name[0] == "b" else name[0]
                near = (LETTERS.index(to) - LETTERS.index(letter) + 3) % 7 - 3  # the nearest, by letters
                last += _white(letter, near) + 12 * (octave.count("'") - octave.count(","))
                letter = to
                alter = name.count("is") - len(re.findall("e?s", name[1:].replace("is", ""))) - (name[0] == "b")
                n |= dict(midi=last + alter, name=to.upper().replace("H", "B"), alter=alter,
                          new=not (tie or beam or melisma))
            tie = False
            out.append(n)
            q += n["dur"]
        elif tok != "|" and tok[0] != "\\":
            raise ValueError(f"cannot read {tok!r}")
    return out


def words(text: str) -> list[tuple[str, bool]]:
    """(syllable, joined to the next) from \\lyricmode text."""
    out: list[tuple[str, bool]] = []
    for tok in text.split():
        if tok == "--":
            out[-1] = (out[-1][0], True)
        else:
            out.append((tok, False))
    return out

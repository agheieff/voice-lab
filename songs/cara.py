"""G. F. Handel, "Cara sposa, amante cara" from Rinaldo, HWV 7 (1711): the first part, with its strings.

Score: cara-sposa.ly, typeset by Björn Sothmann for the Mutopia Project (1308) after Chrysander's
edition of 1874, CC BY-SA 3.0. Tempo, dynamics, breaths and bowing are ours.

    python -m songs.cara OUT_DIR      the strings, played by MuseSounds at the singer's tempo
"""

from __future__ import annotations

import re
import sys
from functools import cache
from pathlib import Path

from vox import lily
from vox.score import Clock, Song, build

TEXT = (Path(__file__).parent / "cara-sposa.ly").read_text("utf-8")
SOUNDS = dict(cara="k a r a", sposa="s p ɔ z a", amante="a m a n t̪ e", dove="d̪ o v e", sei="s ɛ i", deh="d̪ ɛ",
              ritorna="r i t̪ o r n a", ritorna_a="r i t̪ o r n a", a="a", pianti="p j a n t̪ i", miei="m j ɛ i")


def at(bar: int, beat: float = 1) -> float:
    return 3 * (bar - 1) + beat - 1


# bar, beat: quarter notes a minute; the pulse walks on, cadences take their time
TEMPO = [(1, 1, 59), (9, 1, 61), (11, 1, 56), (12, 1, 57), (14, 1, 60), (20, 1, 58), (21, 1, 61), (24, 1, 57),
         (25, 1, 62), (28, 1, 60), (32, 1, 62), (36, 1, 60), (37, 2, 55), (38, 1, 58), (41, 1, 62), (45, 2, 56),
         (46, 2, 59), (50, 1, 57), (52, 1, 59), (55, 1, 60), (58, 1, 64), (61, 2, 60), (62, 1, 60), (64, 1, 63),
         (66, 2, 54), (67, 2, 61), (69, 2, 60), (71, 2, 50), (72, 1, 57), (73, 1, 62), (78, 1, 60), (80, 1, 50),
         (80, 3, 42), (81, 1, 40)]
VOICE = [(12, "mp"), (17, "mf"), (21, "f"), (23, "mf"), (28, "mp"), (32, "f"), (36, "mf"), (38, "mf"), (41, "f"),
         (45, "mf"), (46, "mp"), (48, "mf"), (50, "p"), (52, "mf"), (55, "mf"), (56, "f"), (57, "ff"), (60, "f"),
         (66, "mf"), (67, "f"), (70, "mf"), (71, "p")]
STRINGS = [(1, "p"), (4, "mp"), (8, "mf"), (11, "mp"), (12, "p"), (24, "mp"), (25, "mf"), (28, "p"), (32, "mp"),
           (37, "p"), (41, "mp"), (46, "p"), (52, "p"), (55, "mp"), (57, "mf"), (61, "mp"), (66, "p"), (67, "mp"),
           (70, "p"), (72, "mf"), (74, "f"), (78, "mf"), (80, "mp")]
# the voice breathes here although no rest is written
BREATHS = [at(15), at(30), at(46, 2), at(50), at(56, 2), at(57, 2), at(60, 2), at(62), at(67, 2)]


def clock(lead: float = 0.0) -> Clock:
    return Clock([(at(b, x), t) for b, x, t in TEMPO], lead, ramp=True)


@cache
def staff(name: str) -> tuple[dict, ...]:
    """The notes of Violin, ViolinII, Viola, Soprano or Cello up to the end of the first part."""
    a = TEXT.index(f"staff{name} = ")
    s = TEXT[a:TEXT.index("\n}", a)]
    m = re.search(r"\\relative (\w+[',]*) \{", s)
    body = re.sub(r'\\context Voice = "melodySop" \{|\\dynamicUp|\\autoBeamOff', "", s[m.end():])
    return tuple(lily.relative(body, m.group(1)))


def song(lead: float = 0.0, transpose: int = 0) -> Song:
    words = iter(lily.words(re.search(r"verse= \\lyricmode \{(.*?)\}", TEXT, re.S).group(1)))
    line = [dict(n) for n in staff("Soprano") if not n.get("rest")]
    tied = False
    for n in line:
        if n.pop("new"):
            n["lyric"], n["join"] = next(words)
        tied, n["tie"] = n.get("tie", False), tied  # there: to the next note; here: from the one before
        n["dyn"] = [d for b, d in VOICE if at(b) <= n["q"] + 1e-6][-1]
        n["breath"] = any(abs(n["q"] + n["dur"] - b) < 1e-6 for b in BREATHS)
    return build(line, "it", clock(lead), transpose, sounds={k: v.split() for k, v in SOUNDS.items()})


def strings(out: Path) -> None:
    from vox.accompany import section

    loud = [(at(b), d) for b, d in STRINGS]
    parts = {"V1": staff("Violin"), "V2": staff("ViolinII"), "VA": staff("Viola"), "VC": staff("Cello"),
             # the basses rest where the line goes up into the tenor clef
             "DB": tuple(n | dict(rest=True) if n["clef"] == "tenor" else n for n in staff("Cello"))}
    for name, notes in parts.items():
        section(name, notes, clock(), out / f"cara-{name}.wav", loud, beats=3, fifths=1)
        print(name, flush=True)


if __name__ == "__main__":
    strings(Path(sys.argv[1]) / "strings")

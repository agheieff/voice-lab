"""G. F. Handel, "Cara sposa, amante cara" from Rinaldo, HWV 7 (1711): the first part, with its strings.

Score: cara-sposa.ly, typeset by Björn Sothmann for the Mutopia Project (1308) after Chrysander's
edition of 1874, CC BY-SA 3.0. Tempo, dynamics, breaths and bowing are ours.

    python -m songs.cara OUT_DIR [TIMING.json]     the strings, played by MuseSounds at the singer's tempo

Without a file of habits (vox/tempo.py) the tempo is TEMPO and PHRASES below; with one, the habits shape a steady pulse.
"""

from __future__ import annotations

import re
import sys
from functools import cache
from pathlib import Path

from vox import lily, tempo
from vox.rubato import sway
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
PULSE = 60  # and without all that
VOICE = [(12, "mp"), (17, "mf"), (21, "f"), (23, "mf"), (28, "mp"), (32, "f"), (36, "mf"), (38, "mf"), (41, "f"),
         (45, "mf"), (46, "mp"), (48, "mf"), (50, "p"), (52, "mf"), (55, "mf"), (56, "f"), (57, "ff"), (60, "f"),
         (66, "mf"), (67, "f"), (70, "mf"), (71, "p")]
STRINGS = [(1, "p"), (4, "mp"), (8, "mf"), (11, "mp"), (12, "p"), (24, "mp"), (25, "mf"), (28, "p"), (32, "mp"),
           (37, "p"), (41, "mp"), (46, "p"), (52, "p"), (55, "mp"), (57, "mf"), (61, "mp"), (66, "p"), (67, "mp"),
           (70, "p"), (72, "mf"), (74, "f"), (78, "mf"), (80, "mp")]
# the voice breathes here although no rest is written; deh! is a sigh, and never runs on into the next word
BREATHS = [at(15), at(21, 3.5), at(30), at(41, 3.5), at(43, 3.5), at(46, 2), at(50), at(56, 2), at(57, 2),
           at(57, 3.5), at(60, 2), at(62), at(67, 2), at(67, 3), at(69, 3)]
# and here everybody waits for the breath, so many seconds: the shorter the sigh is written, the longer
WAITS = {at(21, 3.5): .12, at(41, 3.5): .12, at(43, 3.5): .15, at(57, 3.5): .15, at(67, 3): .35, at(69, 3): .55}
# notes the singer leans on, by how many beats at full freedom; what is taken is given back in the same phrase
LEAN = {(12, 2): .2, (13, 3): .15, (14, 1): .1, (15, 1): .2, (16, 1): .25, (17, 2): .1, (18, 1): .3, (19, 3.5): .2,
        (20, 1): .15, (22, 1): .35, (23, 1): .15, (24, 1): .2, (29, 1): .25, (30, 2): .1, (31, 1): .3, (33, 1): .3,
        (34, 1): .25, (35, 1): .2, (35, 3): .15, (36, 3): .1, (37, 1): .15, (38, 2): .2, (39, 2): -.1, (39, 2.5): -.1,
        (39, 3): -.05, (40, 1): .15, (40, 1.5): .1, (42, 1): .2, (44, 1): .25, (44, 2.5): .1, (45, 1): .1,
        (45, 2): .25, (47, 1): .25, (49, 1): .25, (51, 1): .3, (53, 2): .05, (53, 2.5): .05, (53, 3): .1, (53, 3.5): .1,
        (54, 1): .3, (56, 1): -.05, (57, 1): -.05, (58, 1): .45, (59, 2): .1, (61, 1): .15, (61, 2): .2,
        (65, 2.5): .1, (65, 3): .05, (65, 3.5): .1, (66, 1): .15, (66, 1.5): .1, (66, 2): .4, (68, 1): .25,
        (70, 1): .35, (70, 2.5): .05, (70, 3.5): .1, (71, 1): .15, (71, 1.5): .1, (71, 2): .5}
# where the beat itself breathes, for singer and strings: from bar to bar, and how much
PHRASES = [(1, 5, .6), (5, 9, .6), (9, 12, 1), (12, 15, .5), (15, 17, .5), (17, 19, .4), (19, 21, .5), (21, 25, 1),
           (25, 28, .6), (28, 30, .5), (30, 32, .5), (32, 33.5, .4), (33.5, 38, 1), (38, 41, .7), (41, 43, .5),
           (43, 46.3, 1), (46.3, 48, .5), (48, 50, .6), (50, 52, .8), (52, 55, .9), (55, 57.3, .3), (57.3, 60.3, .8),
           (60.3, 67.3, 1), (67.3, 69, .7), (69, 73, 1.2), (73, 78, .5), (78, 82, .8)]


def clock(lead: float = 0.0, breathe: float = 0.4, timing: dict | None = None, seed: int = 0) -> Clock:
    """breathe: how much the beat gives and takes with the phrases; 0 is what the tempi say. timing: habits of tempo
    or a plan by hand, in the place of all that."""
    parts = [(at(int(a)) + 3 * (a % 1), at(int(b)) + 3 * (b % 1), w) for a, b, w in PHRASES]
    if timing:
        bars = [(at(b), 3.0, "3/4") for b in range(1, 82)]
        line = tempo.melody([staff("Soprano"), staff("Violin")], bars)
        return tempo.clock(tempo.piece(line, bars, [(0, PULSE)], groups=dict(phrase=parts)), timing, None, seed, lead)
    return Clock([(at(b, x), t) for b, x, t in TEMPO], lead, ramp=True, sway=sway(parts, breathe)).wait(WAITS)


@cache
def staff(name: str) -> tuple[dict, ...]:
    """The notes of Violin, ViolinII, Viola, Soprano or Cello up to the end of the first part."""
    a = TEXT.index(f"staff{name} = ")
    s = TEXT[a:TEXT.index("\n}", a)]
    m = re.search(r"\\relative (\w+[',]*) \{", s)
    body = re.sub(r'\\context Voice = "melodySop" \{|\\dynamicUp|\\autoBeamOff', "", s[m.end():])
    return tuple(lily.relative(body, m.group(1)))


def song(lead: float = 0.0, transpose: int = 0, breathe: float = 0.4, timing: dict | None = None) -> Song:
    words = iter(lily.words(re.search(r"verse= \\lyricmode \{(.*?)\}", TEXT, re.S).group(1)))
    line = [dict(n) for n in staff("Soprano") if not n.get("rest")]
    tied = False
    for n in line:
        if n.pop("new"):
            n["lyric"], n["join"] = next(words)
        tied, n["tie"] = n.get("tie", False), tied  # there: to the next note; here: from the one before
        n["dyn"] = [d for b, d in VOICE if at(b) <= n["q"] + 1e-6][-1]
        n["breath"] = any(abs(n["q"] + n["dur"] - b) < 1e-6 for b in BREATHS)
        n["lean"] = next((v for (b, x), v in LEAN.items() if abs(at(b, x) - n["q"]) < 1e-6), 0.0)
    return build(line, "it", clock(lead, breathe, timing), transpose, sounds={k: v.split() for k, v in SOUNDS.items()})


def strings(out: Path, timing: dict | None = None) -> None:
    from vox.accompany import section

    loud = [(at(b), d) for b, d in STRINGS]
    parts = {"V1": staff("Violin"), "V2": staff("ViolinII"), "VA": staff("Viola"), "VC": staff("Cello"),
             # the basses rest where the line goes up into the tenor clef
             "DB": tuple(n | dict(rest=True) if n["clef"] == "tenor" else n for n in staff("Cello"))}
    for name, notes in parts.items():
        section(name, notes, clock(timing=timing), out / f"cara-{name}.wav", loud, beats=3, fifths=1)
        print(name, flush=True)


if __name__ == "__main__":
    strings(Path(sys.argv[1]) / "strings", tempo.asked(sys.argv[2]) if len(sys.argv) > 2 else None)

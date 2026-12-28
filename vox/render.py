"""Sing one line of a MusicXML score.

    python -m vox.render SCORE.musicxml OUT.wav --lang it [--part Voice --verse 1 --singer IT-Bass-1]

--singer takes one singer or a mix: --singer DE-Tenor-1:1 IT-Bass-2:2. Words come from the spelling; a
lyric in square brackets gives the sounds themselves, [k o r], and then every syllable of the word needs
them. Breath marks and rests are breaths; where they are too far apart, breaths are chosen, after
punctuation if possible. The first voice of the part is read, and repeats are not unrolled. --list names
the singers and the range in which each sang 96 % of the time, as MIDI pitches.

--like RECORDING borrows voice and manner from a recording of somebody alone, a few seconds up to a minute; what is
sung there, if you give it with --like-words and --like-lang, makes it a little better.

--rubato is how freely the voice moves against the beat, --sway how much the beat itself gives and takes with the
phrases: 0 is a machine, about 0.4 a sober singer, 1 as free as singers get. --timing FILE.json puts a performer's
habits of tempo, or a plan of the piece, bar by bar, in the place of both; FILE.json:0.5 is half of it. The files in
vox/tempi were read from recordings; TEMPO.md has all that such a file can say.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from . import phones, room, rubato, score, sing, tempo
from .audio import SR, save
from .data import LANGS
from .perform import SINGERS


def song(path: Path, lang: str, part: str | None = None, verse: str = "1", transpose: int = 0,
         bpm: float | None = None, hard_c: bool = False, sway: float = 0.0, timing: dict | None = None,
         seed: int = 0) -> tuple[score.Song, dict]:
    if part is None:  # the first part that has words
        part = next((p.get("id") for p in score.read(path).findall("part") if p.find(".//lyric") is not None), None)
    notes, info = score.musicxml(path, part, verse) if part else ([], {})
    if not any(n.get("lyric") for n in notes):
        raise ValueError(f"no words under the notes of {path}" + (f", part {part}, verse {verse}" if part else ""))
    dyn = [(q, d) for q, d in info["dynamics"] if d in score.LEVELS]
    for n in notes:
        text = n.get("lyric", "")
        if text.endswith("-"):  # rends-moi
            n["join"] = False
        if text.startswith("["):
            n["ph"] = score.dental(text.strip("[]").split(), lang)
            if strange := [p for p in n["ph"] if p not in phones.ID]:
                raise ValueError(f"{text}: no sound {strange[0]!r}; vox/phones.py has the list")
        n["stop"] = bool(re.search(r"[,.;:!?…]\W*$", text))
        n["dyn"] = next((d for q, d in reversed(dyn) if q <= n["q"] + 1e-6), "mf")
    tempi = info["tempi"] or [(0.0, 72.0)]
    if tempi[0][0] > 0:
        tempi = [(0.0, tempi[0][1]), *tempi]
    if bpm:
        tempi = [(q, t * bpm / tempi[0][1]) for q, t in tempi]
    clock = score.Clock(tempi)
    score.breathe([n for n in notes if not n.get("rest")], clock)
    if timing:
        clock, notes = tempo.played(tempo.scored(notes, info, tempi), notes, timing, seed=seed)
    elif sway:
        clock = score.Clock(tempi, sway=rubato.sway(rubato.phrases(notes), sway))
    return score.build(notes, lang, clock, transpose, hard_c), info


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("score", type=Path, nargs="?")
    a.add_argument("out", type=Path, nargs="?")
    a.add_argument("--list", action="store_true")
    a.add_argument("--lang", default="la", choices=LANGS, help="ja, ko and zh need sounds in brackets")
    a.add_argument("--part")
    a.add_argument("--verse", default="1")
    a.add_argument("--singer", nargs="+", default=[])
    a.add_argument("--like", type=Path, help="a recording whose voice and manner to borrow")
    a.add_argument("--like-words", default="", help="what is sung there")
    a.add_argument("--like-lang", default="", choices=("", *LANGS))
    a.add_argument("--clean", action="store_true", help="that voice, but as if recorded in a dry studio")
    a.add_argument("--manner", default="", help="whose way of singing, if not the singer's own")
    a.add_argument("--accent", default="", help="whose pronunciation, for a language the singer never sang")
    a.add_argument("--transpose", type=int, default=0)
    a.add_argument("--tempo", type=float, help="quarter notes a minute at the beginning")
    a.add_argument("--hard-c", action="store_true", help="Latin c is always k")
    a.add_argument("--pop", action="store_true", help="plain instead of classical singing")
    a.add_argument("--tech", type=int, default=sing.Style.tech, help="4 is breathy; -1 leaves it to the singer")
    a.add_argument("--body", type=float, default=0.0)
    a.add_argument("--vibrato", type=float)
    a.add_argument("--rubato", type=float, default=sing.Style.rubato)
    a.add_argument("--sway", type=float, default=0.3)
    a.add_argument("--timing", default="", help="habits of tempo or a plan of the piece: FILE.json[:AMOUNT]")
    a.add_argument("--diction", type=float, default=sing.Style.diction, help="0 the weakest consonants, 1 the plainest")
    a.add_argument("--life", type=float, default=sing.Style.life)
    a.add_argument("--push", type=float, default=sing.Style.push)
    a.add_argument("--fit", type=float, default=sing.Style.fit, help="1 sets singers twice as far apart")
    a.add_argument("--takes", type=int, default=sing.Style.takes, help="performances to choose from")
    a.add_argument("--tries", type=int, default=1, help="renderings to choose from")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--dry", action="store_true", help="without a room")
    a.add_argument("--voice", default="voice2")
    a.add_argument("--perf", default="perf2")
    a.add_argument("--time", default="time2")
    a.add_argument("--device", default="cpu")
    a.add_argument("--steps", type=int, default=8)
    o = a.parse_args()
    if o.list:
        print("\n".join(f"{k:13s} {a}–{b}" for k, (a, b, _) in SINGERS.items()))
        print("VS-f1 to VS-f9, VS-m1 to VS-m11: VocalSet, mostly exercises; choose a --manner from the list above")
        return
    if not o.out:
        a.error("a score and an output file, please")
    if o.device != "cpu":
        from . import polite
        polite.claim()
    try:
        timing = tempo.asked(o.timing) if o.timing else {}
        s, _ = song(o.score, o.lang, o.part, o.verse, o.transpose, o.tempo, o.hard_c, o.sway, timing, o.seed)
    except (KeyError, ValueError) as e:
        raise SystemExit(e.args[0]) from None
    except OSError as e:
        raise SystemExit(str(e)) from None
    except SyntaxError as e:  # what the reader of XML raises
        raise SystemExit(f"{o.score} is not MusicXML: {e}") from None
    pitch = [m for y in s.syllables for _, m in y.notes]
    print(f"{len(s.syllables)} syllables, {s.length:.0f} s, MIDI {min(pitch)}–{max(pitch)}")
    names = o.singer or ([] if o.like else ["IT-Bass-1"])
    mix = {k: float(w or 1) for k, _, w in (x.partition(":") for x in " ".join(names).split())}
    st = sing.Style(voice=mix, manner=o.manner, accent=o.accent, bel=int(not o.pop), tech=o.tech, body=o.body,
                    vibrato=o.vibrato, life=o.life, push=o.push, fit=o.fit, takes=o.takes, tries=o.tries,
                    seed=o.seed, diction=o.diction, clean=o.clean, **(dict(rubato=o.rubato) | tempo.soloist(timing)))
    singer = sing.Singer(o.voice, o.perf, o.time, o.device)
    if strange := [k for k in (*mix, o.manner, o.accent) if k and k not in singer.meta["singers"]]:
        raise SystemExit(f"no singer {strange[0]}; --list names them")
    for k in mix:
        low, high, _ = singer.habits.get(k, (0, 127, None))
        if min(pitch) < low or max(pitch) > high:
            print(f"some notes lie outside the range of {k}, {low}–{high}: words blur there")
    like = None
    if o.like:
        from . import example
        like = example.listen(o.like, o.like_lang, o.like_words, o.device)
    y, _ = singer.sing(s, st, steps=o.steps, like=like)
    if o.dry:
        save(o.out, y / max(1e-9, np.abs(y).max()) * 0.8, SR)
    else:
        save(o.out, room.finish(room.stage([y], [(0.0, 2.6)], room.CHAMBER, None, -3.0)).T, SR)


if __name__ == "__main__":
    main()

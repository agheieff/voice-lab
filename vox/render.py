"""Sing one line of a MusicXML score.

    python -m vox.render SCORE.musicxml OUT.wav --lang it [--part Voice --verse 1 --singer IT-Bass-1]

--singer takes one singer or a mix: --singer DE-Tenor-1:1 IT-Bass-2:2. Words come from the spelling; a
lyric in square brackets gives the sounds themselves, [k o r], and then every syllable of the word needs
them. Breath marks and rests are breaths; where they are too far apart, breaths are chosen, after
punctuation if possible. The first voice of the part is read, and repeats are not unrolled. --list names
the singers and the range in which each sang 96 % of the time, as MIDI pitches.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import phones, room, score, sing
from .audio import SR, save
from .data import LANGS

RANGES: dict[str, list[int]] = json.loads((Path(__file__).parent / "ranges.json").read_text("utf-8"))


def song(path: Path, lang: str, part: str | None = None, verse: str = "1", transpose: int = 0,
         tempo: float | None = None, hard_c: bool = False) -> tuple[score.Song, dict]:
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
    if tempo:
        tempi = [(q, t * tempo / tempi[0][1]) for q, t in tempi]
    clock = score.Clock(tempi)
    score.breathe([n for n in notes if not n.get("rest")], clock)
    return score.build(notes, lang, clock, transpose, hard_c), info


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("score", type=Path, nargs="?")
    a.add_argument("out", type=Path, nargs="?")
    a.add_argument("--list", action="store_true")
    a.add_argument("--lang", default="la", choices=LANGS, help="ja, ko and zh need sounds in brackets")
    a.add_argument("--part")
    a.add_argument("--verse", default="1")
    a.add_argument("--singer", nargs="+", default=["IT-Bass-1"])
    a.add_argument("--manner", default="", help="whose way of singing, if not the singer's own")
    a.add_argument("--accent", default="", help="whose pronunciation, for a language the singer never sang")
    a.add_argument("--transpose", type=int, default=0)
    a.add_argument("--tempo", type=float, help="quarter notes a minute at the beginning")
    a.add_argument("--hard-c", action="store_true", help="Latin c is always k")
    a.add_argument("--pop", action="store_true", help="plain instead of classical singing")
    a.add_argument("--tech", type=int, default=sing.Style.tech, help="16 with vibrato, 0 straight")
    a.add_argument("--body", type=float, default=0.0)
    a.add_argument("--vibrato", type=float)
    a.add_argument("--life", type=float, default=0.9)
    a.add_argument("--push", type=float, default=sing.Style.push)
    a.add_argument("--takes", type=int, default=sing.Style.takes, help="performances to choose from")
    a.add_argument("--tries", type=int, default=1, help="renderings to choose from")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--dry", action="store_true", help="without a room")
    a.add_argument("--voice", default="voice1")
    a.add_argument("--perf", default="perf1")
    a.add_argument("--time", default="time1")
    a.add_argument("--device", default="cpu")
    a.add_argument("--steps", type=int, default=24)
    o = a.parse_args()
    if o.list:
        print("\n".join(f"{k:13s} {a}–{b}" for k, (a, b) in RANGES.items()))
        print("VS-f1 to VS-f9, VS-m1 to VS-m11: VocalSet, mostly exercises; choose a --manner from the list above")
        return
    if not o.out:
        a.error("a score and an output file, please")
    if o.device != "cpu":
        from . import polite
        polite.claim()
    try:
        s, _ = song(o.score, o.lang, o.part, o.verse, o.transpose, o.tempo, o.hard_c)
    except (KeyError, ValueError) as e:
        raise SystemExit(e.args[0]) from None
    except OSError as e:
        raise SystemExit(str(e)) from None
    except SyntaxError as e:  # what the reader of XML raises
        raise SystemExit(f"{o.score} is not MusicXML: {e}") from None
    pitch = [m for y in s.syllables for _, m in y.notes]
    print(f"{len(s.syllables)} syllables, {s.length:.0f} s, MIDI {min(pitch)}–{max(pitch)}")
    mix = {k: float(w or 1) for k, _, w in (x.partition(":") for x in " ".join(o.singer).split())}
    for k in mix:
        if k in RANGES and (min(pitch) < RANGES[k][0] or max(pitch) > RANGES[k][1]):
            print(f"some notes lie outside the range of {k}, {RANGES[k][0]}–{RANGES[k][1]}: words blur there")
    st = sing.Style(voice=mix, manner=o.manner, accent=o.accent, bel=int(not o.pop), tech=o.tech, body=o.body,
                    vibrato=o.vibrato, life=o.life, push=o.push, takes=o.takes, tries=o.tries, seed=o.seed)
    singer = sing.Singer(o.voice, o.perf, o.time, o.device)
    if strange := [k for k in (*mix, o.manner, o.accent) if k and k not in singer.meta["singers"]]:
        raise SystemExit(f"no singer {strange[0]}; --list names them")
    y, _ = singer.sing(s, st, steps=o.steps)
    if o.dry:
        save(o.out, y / max(1e-9, np.abs(y).max()) * 0.8, SR)
    else:
        save(o.out, room.finish(room.stage([y], [(0.0, 2.6)], room.CHAMBER, None, -3.0)).T, SR)


if __name__ == "__main__":
    main()

"""Sing one line of a MusicXML score.

    python -m vox.render SCORE.musicxml OUT.wav --lang it [--part Voice --xml-voice 2 --verse 1 --singer IT-Bass-1]

--singer takes one singer or a mix: --singer DE-Tenor-1:1 IT-Bass-2:2. Words come from the spelling; a
lyric in square brackets gives the sounds themselves, [k o r], and then every syllable of the word needs
them. Breath marks and rests are breaths; where they are too far apart, breaths are chosen, after
punctuation if possible. The first voice of the part is read, or --xml-voice, which needs words of its own;
repeats are not unrolled. --list names the singers and the range in which each sang 96 % of the time, as
MIDI pitches.

--like RECORDING borrows voice and manner from a recording of somebody alone, a few seconds up to a minute; what is
sung there, if you give it with --like-words and --like-lang, makes it a little better. The voice then goes twice as
far from nobody's as it does by itself, --fit 1, and has the colour of the recording if that is 20 seconds long or more,
--colour own. Say another number for more or less of each, --fit 0.5 --colour own:0.5; --fit 0 --colour own:0 is without
both.

--colour FILE.json, made by vox.colour or by hand, puts somebody's colour over any of these voices, or more ring, more
fundamental, darker vowels; --colour VS-m1 that of a singer the voices learnt from; VS-m1:1.5 is one and a half times as
much. With --like it can also be own, the colour of that recording, or own:0.5. '{"tone": "opera"}' says instead where
the voice is to arrive, whoever sings, and '{"tone": "opera", "chest": 1}' the same a step heavier: see vox/tone.py.
COLOUR.md has all that such a file can say.

--write-take FILE.json writes down what was sung, a note a line, and --take FILE.json sings what such a file says, about
all notes or a few; the rest is the performer's. A complete take can stand in the place of the score. --keep FILE.npz
keeps a rendering, and OUT.wav --after FILE.npz --take FILE.json sings only the notes again that the take changes; who
sings, and how, is kept too. --habits FILE.json, made by vox.manner, sings in somebody's manner; FILE.json:1.5 overdoes
it. TAKES.md has all that a note can say.

--rubato is how freely the voice moves against the beat, --sway how much the beat itself gives and takes with the
phrases: 0 is a machine, about 0.4 a sober singer, 1 as free as singers get. --timing FILE.json puts a performer's
habits of tempo, or a plan of the piece, bar by bar, in the place of both; FILE.json:0.5 is half of it. The files in
vox/tempi were read from recordings; TEMPO.md has all that such a file can say.

--say "ʁ=tongue,ɛ̃=æ̃:0.5" sings one sound for another, a vowel also a part of the way: see vox/say.py.

OUT.clock.json, beside the sound, says when every note was sung, also after a take or habits have moved it; with it
film/ draws the score to the sound. Where a take stands in the place of the score there is none, since nobody knows the
bars. For several voices, instruments and a hall see vox/stage.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import colour, edit, manner, ornament, room, rubato, say, score, sing, take, tempo, traits
from .audio import SOUNDS, SR, save
from .data import LANGS
from .paths import new, plainly
from .perform import SINGERS

if TYPE_CHECKING:
    from .example import Example

LEAD = 0.8  # seconds before the first beat
FIT = 1.0  # what --fit is for a voice that has a recording and no name, see lent
ENOUGH = 20.0  # seconds of a recording; a shorter one says too little of a colour
# what may be said beside --after, and what says nothing where a take stands in the place of the score
AFTER = {"out", "take", "after", "keep", "write_take", "dry", "steps", "device", "like", "like_words", "like_lang"}
SCORE = {"part", "xml_voice", "staff", "verse", "transpose", "tempo", "hard_c", "sway", "timing", "rubato"}


def song(path: Path, lang: str, part: str | None = None, verse: str = "1", transpose: int = 0,
         bpm: float | None = None, hard_c: bool = False, sway: float = 0.0, timing: dict | None = None,
         seed: int = 0, *, xml_voice: str | int = "1", staff: str | int | None = None) -> tuple[score.Song, dict]:
    notes, info = score.sung_line(path, part, verse, xml_voice=xml_voice, staff=staff)
    score.marked(notes, lang, info["dynamics"])
    tempi = info["tempi"] or [(0.0, 72.0)]
    if tempi[0][0] > 0:
        tempi = [(0.0, tempi[0][1]), *tempi]
    if bpm:
        tempi = [(q, t * bpm / tempi[0][1]) for q, t in tempi]
    clock = score.Clock(tempi, end=info["end"])
    sung = [n for n in notes if not n.get("rest")]
    score.breathe(sung, clock)
    score.relieve(sung, clock)
    if timing:
        clock, notes = tempo.played(tempo.scored(notes, info, tempi), notes, timing, seed=seed)
    elif sway:
        clock = score.Clock(tempi, sway=rubato.sway(rubato.phrases(notes), sway), end=info["end"])
    return score.build(notes, lang, clock, transpose, hard_c), info | dict(clock=clock)


def typed(a: argparse.ArgumentParser, o: argparse.Namespace) -> set[str]:
    """The options that somebody wrote, and not those that have their usual values."""
    none = object()
    a.set_defaults(**dict.fromkeys(vars(o), none))
    return {k for k, v in vars(a.parse_args()).items() if v is not none}


def free(said: set[str], much: float, timing: dict) -> dict:
    """How the voice lies against the beat, for sing.Style: as a timing has it, and what somebody wrote goes before."""
    return dict(rubato=much) | tempo.soloist(timing) | (dict(rubato=much) if "rubato" in said else {})


def coloured(what: str, like: Example) -> colour.Colour:
    """The colour that is asked for, with that of the recording in it. Not all that rustles there is breath."""
    return colour.believed(colour.asked(what, like.quiet()))


def lent(st: sing.Style, said: set[str], like: Example) -> str:
    """What a voice gets by itself that has a recording and no name; what somebody wrote goes before. Shown an example,
    voice2 comes out near nobody in particular. With both of these it was taken for the right one of 68 people twice as
    often, and its sounds were less plain (COLOUR.md has the numbers). Back comes why it goes without the colour."""
    if "fit" not in said:
        st.fit = FIT
    if "colour" in said or st.clean:  # it would bring the recording's room and microphone, --clean is without them
        return ""
    if like.seconds < ENOUGH:
        return f", without its colour, which is read from {ENOUGH:g} s on"
    try:
        st.colour = coloured("own", like)
    except ValueError as e:  # nobody asked for it, so the song is sung all the same
        return f", without its colour: {e}"
    return ""


def written(o: argparse.Namespace, said: set[str]) -> take.Take:
    """The complete take that stands in the place of the score, with what --take says beside it."""
    whole = take.load(o.score)
    if idle := sorted(said & SCORE):
        raise ValueError(f"{o.score} has its notes and their times, so --{idle[0].replace('_', '-')} would do nothing")
    if "lang" in said and whole.lang and whole.lang != o.lang:
        raise ValueError(f"{o.score} is in {whole.lang}, not in {o.lang}")
    whole.lang = whole.lang or o.lang
    return whole.with_(take.load(o.take)) if o.take else whole


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("score", type=Path, nargs="?")
    a.add_argument("out", type=Path, nargs="?")
    a.add_argument("--list", action="store_true")
    a.add_argument("--lang", default="la", choices=LANGS, help="ja, ko and zh need sounds in brackets")
    a.add_argument("--part")
    a.add_argument("--xml-voice", default="1", help="MusicXML voice within the part (default: 1)")
    a.add_argument("--staff", help="limit the voice to this MusicXML staff")
    a.add_argument("--verse", default="1")
    a.add_argument("--singer", nargs="+", default=[])
    a.add_argument("--like", type=Path, help=f"a recording whose voice and manner to borrow; then --fit is {FIT:g} "
                                             f"and, from {ENOUGH:g} s on, --colour own, if you do not say otherwise")
    a.add_argument("--like-words", default="", help="what is sung there")
    a.add_argument("--like-lang", default="", choices=("", *LANGS))
    a.add_argument("--clean", action="store_true", help="that voice, but as if recorded in a dry studio")
    a.add_argument("--colour", default="", help="""a file of vox.colour or a singer, VS-m1:0.5 half of it; own with
                   --like; or {"like": "VS-m1", "ring": 4}""")
    a.add_argument("--manner", default="", help="""whose way of singing, if not the singer's own; or in numbers,
                   {"like": "IT-Bass-1", "vibrato width": 60}, or FILE.json with them, which perf2 does not know,
                   see vox/traits.py""")
    a.add_argument("--take", type=Path, help="what single notes are to do, see vox/take.py")
    a.add_argument("--write-take", type=new(".json"), help="where to write down what was sung")
    a.add_argument("--habits", default="", help="somebody's habits, see vox/manner.py; FILE:0.5 half of them")
    a.add_argument("--keep", type=new(".npz"), help="keep the rendering in this .npz, for --after")
    a.add_argument("--after", type=Path, help="a kept rendering, of which only what --take changes is sung again")
    a.add_argument("--say", default="", help="one sound for another, ʁ=tongue,ɛ̃=æ̃:0.5, see vox/say.py")
    a.add_argument("--accent", default="", help="whose pronunciation, for a language the singer never sang")
    a.add_argument("--transpose", type=int, default=0)
    a.add_argument("--tempo", type=float, help="quarter notes a minute at the beginning")
    a.add_argument("--hard-c", action="store_true", help="Latin c is always k")
    a.add_argument("--pop", action="store_true", help="plain instead of classical singing")
    a.add_argument("--tech", type=int, default=sing.Style.tech, help="4 is breathy; -1 leaves it to the singer")
    a.add_argument("--body", type=float, default=0.0)
    a.add_argument("--vibrato", type=float)
    a.add_argument("--rubato", type=float, default=sing.Style.rubato)
    a.add_argument("--ornaments", help="how the trills and small notes of the score are sung: french, italian, modern, "
                                       "none; or a file with numbers, see ORNAMENTS.md. Usual is the language's")
    a.add_argument("--sway", type=float, default=0.3)
    a.add_argument("--timing", default="", help="habits of tempo or a plan of the piece: FILE.json[:AMOUNT]")
    a.add_argument("--diction", type=float, default=sing.Style.diction, help="0 the weakest consonants, 1 the plainest")
    a.add_argument("--life", type=float, default=sing.Style.life,
                   help="0: the average singer, with every seed the same; 1: a real one, with every seed another")
    a.add_argument("--push", type=float, default=sing.Style.push)
    a.add_argument("--fit", type=float, default=sing.Style.fit, help=f"1 sets singers twice as far apart; usual is "
                                                                     f"{sing.Style.fit:g}, after --like {FIT:g}")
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
    said = typed(a, o)
    if o.after and o.score and not o.out:  # the score is in it
        o.score, o.out, said = None, Path(o.score), said - {"score"} | {"out"}
    if not o.out:
        a.error("a score and an output file, please")
    if o.out.suffix.lower() not in SOUNDS:
        a.error(f"{o.out} will be the sound, so it has to end in .wav or .flac")
    if o.after and not o.take:
        a.error("--after needs --take")
    if o.after and (more := sorted(said - AFTER)):
        a.error(f"{o.after} has its {more[0].replace('_', ' ')} in it; beside --after only what --take says is changed")
    own = colour.is_own(o.colour)
    if own and not o.like:
        a.error("--colour own is the colour of a recording: --like RECORDING")
    if o.device != "cpu":
        from . import polite
        polite.claim()
    s = info = habit = kept = None
    timing = tempo.asked(o.timing) if o.timing else {}
    tone = colour.asked(o.colour) if o.colour and not own else None
    if o.after:
        kept, wish = edit.Kept.load(o.after), take.load(o.take)
        kept.take.with_(wish)  # says now what it cannot do
        pitch = [n.midi for n in kept.row]
    else:
        habit = manner.asked(o.habits) if o.habits else None
        if o.score.suffix == ".json":
            wish = written(o, said)
        else:
            wish = take.load(o.take) if o.take else None
            try:
                s, info = song(o.score, o.lang, o.part, o.verse, o.transpose, o.tempo, o.hard_c, o.sway, timing, o.seed,
                               xml_voice=o.xml_voice, staff=o.staff)
            except SyntaxError as e:  # what the reader of XML raises
                raise ValueError(f"{o.score} is not MusicXML: {e}") from None
        take.together(wish, habit)
        lines = s or take.song(wish)
        pitch = [m for y in lines.syllables for _, m in y.notes]
        print(f"{len(lines.syllables)} syllables, {lines.length:.0f} s, MIDI {min(pitch)}–{max(pitch)}")
    names = o.singer or ([] if o.like else ["IT-Bass-1"])
    mix = {k: float(w or 1) for k, _, w in (x.partition(":") for x in " ".join(names).split())}
    st = sing.Style(voice=mix, manner=traits.asked(o.manner), accent=o.accent, bel=int(not o.pop), tech=o.tech,
                    body=o.body, vibrato=o.vibrato, life=o.life, push=o.push, fit=o.fit, takes=o.takes, tries=o.tries,
                    seed=o.seed, diction=o.diction, clean=o.clean, say=say.read(o.say) if o.say else None,
                    ornaments=ornament.asked_by(o.ornaments), **free(said, o.rubato, timing))
    models, example_ = [o.voice, o.perf, o.time], [str(o.like.resolve()), o.like_words, o.like_lang] if o.like else None
    if kept:  # its colour is in its style
        st, models, example_ = kept.st, kept.how.get("models", models), example_ or kept.how.get("like")
    singer = sing.Singer(*models, o.device)
    if who := singer.unknown(st):
        raise SystemExit(f"no singer {who}; --list names them")
    for k in st.voice:
        low, high, _ = singer.habits.get(k, (0, 127, None))
        if min(pitch) < low or max(pitch) > high:
            print(f"some notes lie outside the range of {k}, {low}–{high}: words blur there")
    like = None
    if example_:
        from . import example
        if not Path(example_[0]).exists():
            raise ValueError(f"{example_[0]}, after which this was sung, is gone; say with --like where it is")
        like = example.listen(Path(example_[0]), example_[2], example_[1], o.device)
    if not kept:
        st.colour = coloured(o.colour, like) if own else tone
        if like and not st.voice and not singer.voice.shape.hues:  # one that goes by cards has a way of its own
            why = lent(st, said, like)
            print(f"after {o.like.name}, {like.seconds:g} s: --fit {st.fit:g}" +
                  (f" --colour {o.colour or 'own'}" if st.colour else "") + why)
    if kept:
        kept, spans = edit.again(singer, kept, wish, o.steps, like)
        print("sung again: " + (", ".join(f"{a:.2f} to {b:.2f} s" for a, b in spans) or "nothing"))
        y = kept.sound()
    else:
        y, f = singer.sing(s, st, LEAD, steps=o.steps, like=like, take=wish, habit=habit,
                           tell=bool(o.write_take or o.keep))
        kept = f.get("kept")
    if o.dry:
        save(o.out, y / max(1e-9, np.abs(y).max()) * 0.8, SR)
    else:
        save(o.out, room.finish(room.stage([y], [(0.0, 2.6)], "chamber", None, -3.0)).T, SR)
    clock = kept.how.get("clock") if kept else None
    if info:
        sung = {info["part"]: score.placed(rubato.free(
            s, st.rubato, st.seed, st.against, st.words, st.stress))}
        clock = score.timetable(info["clock"], info["end"], sung, LEAD)
    if clock and kept:  # a take or habits may have moved the notes
        clock |= dict(sung={part: [(q, round(a + kept.lead, 4), round(b + kept.lead, 4))
                                   for (q, *_), (a, b) in zip(notes, kept.times())]
                            for part, notes in clock["sung"].items()})
    if clock:
        o.out.with_suffix(".clock.json").write_text(json.dumps(clock))
    else:  # one that lies there is of another sound
        o.out.with_suffix(".clock.json").unlink(missing_ok=True)
    if o.write_take:
        kept.take.save(o.write_take)
    if o.keep:
        kept.how |= dict(models=models, clock=clock) | (dict(like=example_) if example_ else {})
        kept.save(o.keep)


if __name__ == "__main__":
    main()

"""A whole piece: several voices, instruments, a hall. A folder with a score becomes a recording.

    python -m vox.stage look FOLDER                    what the singers will read, how high it lies, how long it lasts,
                                                       and what of piece.json does nothing
    python -m vox.stage sing FOLDER [--device cuda]    everybody who has not sung yet; then the mix
    python -m vox.stage band FOLDER                    the instruments, played by MuseScore (vox/accompany.py); the mix
    python -m vox.stage mix FOLDER                     the mix alone, after a change of places or levels

The folder has score.musicxml (or .mxl) and piece.json. What comes out goes there as well: every singer alone and dry in
stems/, with the plan beside it (.npz); band.wav, without which the voices sing alone; mix.wav; and mix.clock.json, from
which film/ draws the score to the sound. A stem that exists is not sung again without --fresh.

It may also have
  sounds.json      {"word": "s o u n d s"} where the dictionary has none or another. Under the name of a part, or of a
                   line of it as `look` calls it, all its words at once, "d̪ o , n a | n o , b i s". vox/phones.py has
                   the symbols
  sung.musicxml    if what is sung is not what is printed, as with ornaments; played.musicxml, the same for the band

piece.json, where only "singers" is needed. A place is a bar or bar:beat, "12", "12:3", "12:2.5", as the score numbers
its bars, or "end". Of two bars 12 the second is "12b":
  lang       la, it, fr, de, es, en, ru, ja, ko or zh; also {part: lang}
  like       like.json: what a sample of another performance says goes wherever this file says nothing itself, see
             vox/like.py. In the row of a singer: the colour and the manner of that sample for this one
  pitch      semitones by which everything sounds higher than written; -1 for a' = 415
  cents      and so many cents more, for voices and players
  tempo      [[place, quarters a minute], ...] instead of that of the score; it runs evenly from one to the next, unless
             a third entry says "step". {"shape": [[place, ...], ...]} are only proportions, and a sample says how fast;
             one number is the first tempo, and those of the score are in proportion
  phrases    [[from, to, weight], ...], and sway: how much the beat gives and takes with them, 0.4 for example
  timing     instead of sway a file as for --timing of vox.render, here or in vox/tempi, or what would be in it
  recit      how much of it is a recitative, sung in the time of its words while the players follow the voice: 1 as in
             recordings, more for more, for all of it; or [[from, to, 1.0], ...]; or {part: ...}. See vox/declaim.py
  stress     {word: 2}: the second syllable carries this word, 0 for none, where vox/stress.py does not know better
  waits      {place: seconds}: everybody waits before it
  breaths    {part: [place, ...]}: a breath before it; a part that is not named breathes by itself, after `ease`
             seconds or so (12). [] are the rests of the score only. More than 13 s on one breath get some more. false:
             none
  lean       {part: [[place, beats], ...]}: the singer stays so much longer on the note there
  loud       {part: [[place, "mf"], ...]} instead of the dynamics of the score, for the instruments too; pppp to ffff. A
             part that is softer than another is so in the mix as well, before its gain
  tech       {part: [[place, "breathy falsetto"], ...]}: from there on; mix falsetto breathy pharyngeal vibrato, or ""
  notes      {part: [["12:3", {"vibrato": 0}], ["40", "44", {"school": "early"}], ...]}: what one note is asked for, or
             every note from a place up to another, or "mute" for all mute endings, as in "dire"; these also in a
             stretch, ["mute", "40", "44", {...}]. TAKES.md has the keys; "long": 0.5 is half as long as written,
             "late": 60 so many ms after the beat, "ornament": "trill" or its numbers, see ORNAMENTS.md, "none" where
             the score has one, "school" as in style. What a note says itself goes before what a stretch says, a later
             line before an earlier one, and all of it before take and habits
             In these five "*" stands for all other parts, and without names they are meant for all. A part may
             also be one line of it, "SA-v2", see xml_voice
  style      whatever vox.sing.Style has, for everybody. Several voices on one part have no rubato and little vibrato,
             0.35, but stand "apart", 18 cents, and are "loose", 30 ms, unless these say otherwise. "say" in it, here
             and in the row of a singer, is one sound for another, {"ʁ": "tongue", "ɛ̃": ["æ̃", 0.5]}, any vowel of
             IPA: see vox/say.py. For a stretch or a note it stands in notes. "ornaments": how the signs of the score
             are sung, "french" or {"like": "french", "trill": {"hold": 0.3}, "who": "one", "alike": 0.8}; "none"
             leaves them out
             "way": "declaimed": a quick aria, its words declaimed, see DECLAIM.md
  singers    [{"part": ..., "voices": [...]}, ...]: a voice is a singer or a mix, {singer: weight}. More, if wanted:
             xml_voice, 2 for the second voice on the staff, by its number in MusicXML; and staff, if two staves of the
             part use the same number. That line needs words of its own; it and its stems are called SA-v2 or SA-s1-v2;
             style and notes, for these alone; accent; manners, one for each voice: a singer, or numbers as in
             vox/traits.py, {"like": NAME, "vibrato width": 60}, which perf2 does not know; seed; gain, dB more;
             colour, for all voices, or a list with one for each: somebody's colour or one made by hand, "anna.json", or
             the name of a singer, "VS-m1:1.5" for more of it, or {"like": "VS-m1", "amount": 0.8, "ring": 4}
             (COLOUR.md); under style it is for everybody. {"tone": "early"} is where the voice is to arrive, whoever
             sings. Where style names a school, opera, early or choir, that is so by itself, unless a card is named;
             {"tone": 0} leaves the voices as they are; {"chest": 1} makes them a step heavier, -1 a step lighter;
             take, a file that says what single notes are to do; habits, a file with somebody's habits, "anna.json:1.5"
             for more of them (TAKES.md has both), or {"like": "anna.json", "climb": 2}, 2 dB louder a semitone;
             at, metres right of the middle and away from the microphones; turned, degrees away from them; spread,
             metres from the first to the last;
             only, [[from, to], ...], silent elsewhere; tag, for a second row with the same line;
             group: rows with the same name are one singer, with one level. If sung.musicxml has as several parts
             what the score prints as one, it is the name of that part, and film/ finds its notes
  band       [{"part": ..., "as": "V1"}, ...], with gain, pan, pedal; vox/accompany.py has the instruments.
             band_gain: {"is": dB of the voices over them, "quarters": [from, to]}, as heard in the hall and between
             these, or in the whole piece; {"is": 6.5} unasked, the middle of four recordings. Or a number: dB over
             the voices before the hall, which adds 3 to 5 to the players, because they stand further away.
             band_at: metres to either side and away; early: seconds before the voices, because bows and hammers speak
             late; ride: the share of its contrasts that is taken away
  hall       dry, studio, salon, chamber, court, theatre, hall, chapel, church or cathedral; or like one of them with
             other numbers, {"like": "church", "people": 0.8, "rt": 3.1, "pair": "ab"}: vox/hall.py has them all;
             wet, dB more of what it answers; lufs, how loud the whole is to be (-18)
  title, by, from, voice, language, about are shown by film/; words: whose they are
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import fields, replace
from functools import cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf
import soxr

from . import (
    accompany,
    colour,
    declaim,
    idle,
    like,
    manner,
    ornament,
    room,
    rubato,
    school,
    score,
    take,
    tempo,
    tone,
    traits,
    words,
)
from . import hall as halls
from .audio import SR, save
from .pack import TECH
from .paths import plainly
from .perform import SINGERS
from .phones import SYLLABIC
from .sing import Singer, Style
from .tempo_hand import late, place

LEAD, TAIL = 0.9, 1.5  # seconds before the first beat and after the last note
PLAN = ("ph", "word", "note", "f0", "loud", "noise")  # what is kept beside a stem
KEYS = dict(piece="like lang pitch cents tempo phrases sway timing waits breaths ease lean loud tech style singers "
                  "band band_gain recit stress band_at early ride hall wet lufs title from by words voice language "
                  "about notes",
            singers="part xml_voice staff voices like style accent manners colour take habits notes seed gain at "
                    "turned spread only tag group",
            band="part as gain pan pedal")
TABLES = "lang recit breaths lean loud tech notes".split()  # what may be said by part


def _line(row: dict) -> dict:
    """The written line, independent of how many singers sing it."""
    return dict(part=row["part"], xml_voice=str(row.get("xml_voice", 1)),
                staff=str(row["staff"]) if row.get("staff") is not None else None)


def _name(part: str, xml_voice: str | int = "1", staff: str | int | None = None) -> str:
    """Keep existing stem names for the default line. Voice ids can be arbitrary text."""
    if staff is None and str(xml_voice) == "1":
        return part
    where = f"-s{quote(str(staff), safe='')}" if staff is not None else ""
    return f"{part}{where}-v{quote(str(xml_voice), safe='')}"


class Piece:
    def __init__(self, folder: str | Path) -> None:
        self.dir = Path(folder).resolve()
        self.name, self.sung = self.dir.name, self.file("sung", "score")
        self.want, sounds = (json.loads(f.read_text("utf-8")) if (f := self.dir / n).exists() else {}
                             for n in ("piece.json", "sounds.json"))
        for what, keys in KEYS.items():  # a slip of the pen would do nothing, and nobody would know
            for row in [self.want] if what == "piece" else self.want.get(what, []):
                for k in row:
                    _one(keys.split(), k, f"key of {what}")
        root = score.read(self.sung)
        self.all = score.parts(root)
        self._names()
        self.parts = [self.all[p.get("id")] for p in root.findall("part") if p.find(".//lyric") is not None]
        if not self.parts:
            raise ValueError(f"no words under the notes of {self.sung}")
        if len(set(self.parts)) < len(self.parts):
            raise ValueError(f"{self.sung} has two parts of the same name: {', '.join(self.parts)}")
        self.written = {self.all[p.get("id")]: score.lyric_lines(p) for p in root.findall("part")}
        names = set(self.parts) | {_name(**line) for line in self.lines(self.parts)}
        lines = {_name(p, v, s) for p, x in self.written.items() for v, w in x for s in (None, w)} | names
        known = [*self.names, *sorted(lines - self.names.keys()), "*"]
        for key in TABLES:
            for part in self.want[key] if isinstance(self.want.get(key), dict) else []:
                _one(known, part, f"part of the score in {key}")
        self.texts = {k: v for k, v in sounds.items() if k in names}
        self.sounds = {words._clean(k): v for k, v in sounds.items() if k not in names}
        self.info = score.musicxml(self.sung, self.parts[0])[1]
        self.map = tempo.Piece(self.info["measures"], self.info["tempi"], names=self.info["numbers"])
        self.want = like.use(self.want, self.dir)
        halls.of(self.want.get("hall"))  # says now what is wrong with it, and not after the singing
        if "pitch" in self.want:
            if (by := self.want["pitch"]) != round(by):
                raise ValueError(f"pitch is {by}, but it has to be whole semitones; the rest goes under cents")
            self.want["pitch"] = round(by)
        self.end = self.map.end
        self.eased: dict[str, list[float]] = {}  # by the name of a line: where it got breaths that nobody has marked
        self.lost: dict[str, list[str]] = {}  # and what is written for it and does nothing

    def _names(self) -> None:
        """A part may be called by its id; from here on it has its name."""
        rows = self.want.get("band", [])
        more = score.parts(score.read(self.file("played", "score"))) if rows else {}
        self.names = dict.fromkeys([*self.all.values(), *more.values()])
        for r, ids in [*((r, self.all) for r in self.want.get("singers", [])), *((r, more) for r in rows)]:
            if "part" in r:
                r["part"] = ids.get(r["part"], r["part"])
                _one(list(ids.values()), r["part"], "part of the score")
        for key in TABLES:
            if isinstance(x := self.want.get(key), dict):
                self.want[key] = {(more | self.all).get(part, part): v for part, v in x.items()}

    @property
    def manner(self) -> dict:
        """How the tempo moves, see vox/tempo.py."""
        t = self.want.get("timing") or {}
        if isinstance(t, str):
            here = (self.dir / t[:t.find(".json") + 5]).exists()
            t = tempo.asked((self.dir if here else Path(__file__).parent / "tempi") / t)
        return tempo.load(t)

    def file(self, *names: str) -> Path:
        for f in (self.dir / f"{n}.{end}" for n in names for end in ("musicxml", "mxl")):
            if f.exists():
                return f
        raise FileNotFoundError(f"no {names[-1]}.musicxml in {self.dir}")

    def at(self, where: str | float) -> float:
        """The quarter of a place."""
        return place(self.map, where)

    def named(self, q: float) -> str:
        """The place of a quarter."""
        k = max(k for k, (a, *_) in enumerate(self.map.bars) if a < q + 1e-3)
        a, _, sign = self.map.bars[k]
        return f"{(self.map.names or range(1, k + 2))[k]}:{(q - a) * int(sign.split('/')[1]) / 4 + 1:.4g}"

    def whose(self, key: str, line: dict) -> str | None:
        """The name under which piece.json has something for a line: its own, else that of its part, else "*"."""
        x = self.want.get(key)
        return next((k for k in (_name(**line), line["part"], "*") if k in x), None) if isinstance(x, dict) else None

    def own(self, key: str, line: dict, none=None):
        """What piece.json says of a line, else of its part, else of all."""
        x = self.want.get(key, none)
        return x if not isinstance(x, dict) else none if (k := self.whose(key, line)) is None else x[k]

    def lines(self, parts: list[str]) -> list[dict]:
        """Each selected line once, in score order and then the order of the singers."""
        lines = []
        for part in parts:
            rows = [r for r in self.want.get("singers", []) if self.all.get(r.get("part"), r.get("part")) == part]
            if not rows:  # look also works before piece.json is written
                written = self.written.get(part, [])
                for v, s in written:
                    row = dict(part=part, xml_voice=v)
                    if sum(w == v for w, _ in written) > 1:
                        row["staff"] = s
                    rows.append(row)
            for row in rows or [dict(part=part)]:
                if (line := _line(row)) not in lines:
                    lines.append(line)
        return lines

    def clock(self) -> score.Clock:
        """Quarters to seconds, for everybody: in a recitative as the voices speak, else as `beat` has them."""
        c = self.beat()
        for line in self.lines(self.parts):
            if rows := self.recit(line):
                c = declaim.speak(self._built(line, c), c, rows, own=self.want.get("stress"))
        return c

    def recit(self, line: dict) -> list[tuple[float, float, float]]:
        """Where a line is a recitative: from, to, and how much."""
        x = self.own("recit", line) or []
        return [(0.0, self.end, float(x))] if isinstance(x, (int, float)) else [
            (self.at(a), self.at(b), float(w[0]) if w else 1.0) for a, b, *w in x]

    def beat(self) -> score.Clock:
        """What tempo, sway, timing and waits make of the score."""
        own = self.want.get("tempo") or []
        own = own if isinstance(own, dict) else {"shape": own} if isinstance(own, list) else {"is": own}
        tempi = sorted(((self.at(q), *t) for q, *t in _rows(own.get("shape", []), "tempo")), key=lambda x: x[0]) or [
            (q, t, "step") for q, t in self.info["tempi"]] or [(0.0, 72.0)]
        c = self._beat(tempi)
        if "is" in own:
            a, b = own.get("quarters") or (0, 0)
            now = 60 * (b - a) / (c(b) - c(a)) if b > a else tempi[0][1]
            c = self._beat([(q, t * own["is"] / now, *step) for q, t, *step in tempi])
        if not isinstance(waits := self.want.get("waits", {}), dict):
            raise ValueError(f"waits is {{place: seconds}}, not {json.dumps(waits)}")
        waits = {self.at(q): s for q, s in waits.items()}
        return c.wait(waits) if waits else c

    def _beat(self, tempi: list[tuple]) -> score.Clock:
        phrases = [(self.at(a), self.at(b), *(w or [1.0])) for a, b, *w in self.want.get("phrases", [])]
        if self.manner:
            order = sorted(self.all.values(), key=lambda p: p not in self.parts)  # who sings goes before who plays
            tune = tempo.melody([score.musicxml(self.sung, **x)[0] for x in self.lines(order)], self.info["measures"])
            own = dict(groups=dict(phrase=phrases)) if phrases else {}
            own |= dict(glides=[q for q, _, *step in tempi if not step])
            return tempo.clock(tempo.scored(tune, self.info, [t[:2] for t in tempi], **own), self.manner)
        rows: list[tuple[float, float]] = []
        for q, bpm, *step in tempi:
            rows += [(q - 1e-3, rows[-1][1]), (q, bpm)] if step and rows else [(q, bpm)]
        sway = self.want.get("sway")
        return score.Clock(rows, ramp=True, sway=rubato.sway(phrases, sway) if phrases and sway else None, end=self.end)

    def notes(self, part: str, *, xml_voice: str | int = "1", staff: str | int | None = None) -> list[dict]:
        """What is sung, as score.build takes it, with all that is said about it."""
        line = dict(part=part, xml_voice=xml_voice, staff=staff)
        name = _name(**line)

        def table(key: str) -> list[tuple]:
            return sorted(((self.at(q), x) for q, x in _rows(self.own(key, line) or [], key)), key=lambda x: x[0])

        def there(q: float, rows: list[tuple]) -> float:
            return next((x for p, x in rows if abs(p - q) < 1e-3), 0.0)

        lang = self.own("lang", line, "la")
        notes, info = score.sung_line(self.sung, **line)
        loud = table("loud")
        for _, d in loud:
            _one(score.LEVELS, d, "dynamic")
        score.marked(notes, lang, loud or info["dynamics"])
        self.lost[name] = [] if loud else [f"{self.named(q)} {d}" for q, d in info["dynamics"] if d not in score.LEVELS]
        if name in self.texts:
            text = [(score.spoken(s, lang), i + 1 < len(w)) for w in (w.split(",") for w in self.texts[name].split("|"))
                    for i, s in enumerate(w)]
            sung = [n for n in notes if n.get("lyric")]
            if len(text) != len(sung):
                raise ValueError(f"{name} has {len(sung)} syllables in the score and {len(text)} in sounds.json")
            for n, (ph, join) in zip(sung, text):
                n |= dict(ph=ph, join=join)
        lean, tech, moved = table("lean"), table("tech"), list(late(self.map, self.manner.get("plan") or {}).items())
        ends = [(self.at(q), True) for q in self.own("breaths", line) or []]
        for n in notes:
            n |= dict(lean=there(n["q"], lean), late=there(n["q"], moved))
            asked = next((t.split() for q, t in reversed(tech) if q <= n["q"] + 1e-6), [])
            n["tech"] = sum(1 << _one(TECH, t, "technique") for t in asked)
            n["breath"] = n.get("breath") or bool(there(n["q"] + n["dur"], ends))
        asked, ease = self.own("breaths", line), self.want.get("ease", score.EASE)
        if asked is None:
            score.breathe(notes, self.beat(), ease)
            score.relieve(notes, self.beat(), ease)
        elif asked is not False:
            self.eased[name] = [n["q"] + n["dur"] for n in score.relieve(notes, self.beat(), ease)]
        return notes

    def song(self, part: str, to: str = "end", *, xml_voice: str | int = "1",
             staff: str | int | None = None) -> score.Song:
        """What a singer sings, up to a place."""
        line = dict(part=part, xml_voice=xml_voice, staff=staff)
        song, spoken = self._built(line, self.clock(), self.at(to)), self.recit(line)
        for y in song.syllables:
            y.spoken = any(a - 1e-6 <= y.at[0] < b - 1e-6 and w for a, b, w in spoken)
        return song

    def _built(self, line: dict, clock: score.Clock, end: float = np.inf) -> score.Song:
        lang = self.own("lang", line, "la")
        return score.build([n for n in self.notes(**line) if n["q"] < end], lang, clock, self.want.get("pitch", 0),
                           sounds={k: score.spoken(v, lang) for k, v in self.sounds.items()})

    def crew(self) -> list[tuple[str, dict, int]]:
        """Every singer: the name of the stem, the row of piece.json, which of its voices."""
        rows = self.want.get("singers", [])
        if not rows or not all(r.get("part") and r.get("voices") for r in rows):
            raise ValueError(f"{self.dir / 'piece.json'} needs singers, each with part and voices; see vox/stage.py")
        out = [(re.sub(r"[/\\:]", "-", f"{_name(**_line(r))}{r.get('tag', '')}-{k + 1}"), r, k)
               for r in rows for k in range(len(r["voices"]))]
        if len({name for name, *_ in out}) < len(out):
            raise ValueError("where two rows have the same line, one needs a tag")
        return out

    def style(self, row: dict, k: int, **more) -> Style:
        """How the voice k of a row sings. Several voices to a part keep together."""
        usual = dict(rubato=0.0, vibrato=0.35, apart=18.0, loose=30.0) if len(row["voices"]) > 1 else dict(
            rubato=0.5) | tempo.soloist(self.manner)
        who, manners = row["voices"][k], row.get("manners")
        for key in ("manners", "colour"):
            if isinstance(x := row.get(key), list) and len(x) < len(row["voices"]):
                raise ValueError(f"{_name(**_line(row))} has {len(row['voices'])} voices and {len(x)} {key}")
        rows = self.want.get("style", {}), row.get("style", {}), more
        sounds = {p: x for r in rows for p, x in (r.get("say") or {}).items()}
        st = dict(voice=who if isinstance(who, dict) else {who: 1.0}, accent=row.get("accent", ""),
                  manner=manners[k] if manners else "", seed=row.get("seed", 1),
                  stress=self.want.get("stress"), above=self.want.get("cents", 0.0)
                  ) | usual | rows[0] | rows[1] | more | (dict(say=sounds) if sounds else {})
        for key in st:
            _one([f.name for f in fields(Style)], key, "key of style")
        st["seed"] += 37 * k  # nobody sings quite like the next
        own = row.get("colour", st.get("colour"))
        own = own[k] if isinstance(own, list) else own
        st = Style(**st | dict(manner=traits.asked(st["manner"], self.dir),
                               colour=colour.asked(own, at=self.dir) if own else None))
        st.colour = tone.by_school(st.colour, st.school, len(row["voices"]) > 1)
        if len(row["voices"]) > 1:  # who of them trills, and how much alike
            own = {"like": st.ornaments} if isinstance(st.ornaments, str) else st.ornaments or {}
            st.ornaments = own | {"voice": (k, len(row["voices"]))}
        ornament.style(st.ornaments), school.of(st.school)  # say now what is wrong with them
        return st

    def asked(self, row: dict) -> list[tuple[float, float | None, dict, bool]]:
        """What piece.json says of single notes of a row: from which quarter, up to which (None: the note there), what,
        and whether it is only for mute endings."""
        out, name = [], _name(**_line(row))
        for x in [*(self.own("notes", _line(row)) or []), *row.get("notes", [])]:
            mute = isinstance(x, list) and x[:1] == ["mute"]
            *where, wish = x[mute:] if isinstance(x, list) and len(x) > 1 else (None, None)
            if not isinstance(wish, dict) or len(where) not in ((0, 2) if mute else (1, 2)):
                raise ValueError(f"notes, {name}: {json.dumps(x)} is neither [place, {{...}}] nor [from, to, "
                                 '{...}] nor ["mute", {...}]')
            a, b = (self.at(q) for q in where) if len(where) == 2 else (0.0, self.end) if mute else (
                self.at(where[0]), None)
            out.append((a, b, wish, mute))
        return out

    def wishes(self, row: dict, written: take.Take | None = None) -> take.Take | None:
        """The same for the notes by their numbers, on top of a written take."""
        if not (asked := self.asked(row)):
            return written
        s = self.song(**_line(row)).syllables
        notes = [(q, k > 0, _mute(y, x, z)) for x, y, z in zip([None, *s], s, [*s[1:], None])
                 for k, q in enumerate(y.at)]
        many, single = [], {}
        for a, b, wish, mute in asked:
            here = f"notes, {_name(**_line(row))}, " + (self.named(a) if not mute else "mute")
            n = [k + 1 for k, (q, _, m) in enumerate(notes) if a - 1e-3 < q < (a + 1e-3 if b is None else b - 1e-3)
                 and (m or not mute)]
            if not n and mute:
                raise ValueError(f"{here}: there are no mute endings")
            if not n:
                near = sorted({self.named(q) for q, *_ in sorted(notes, key=lambda x: abs(x[0] - a))[:2]})
                raise ValueError(f"{here}: no note begins " + ("there" if b is None else f"before {self.named(b)}")
                                 + f"; the nearest begin at {' and '.join(near)}")
            for k in ("n", "beat"):
                if k in wish:
                    raise ValueError(f"{here}: {k} is not for piece.json; the place says which note it is")
            wish = take.spelt(wish, here)
            if b is None:
                single[n[0]] = take.join(single.get(n[0], {}), wish)
            elif mute:
                many += [{"from": k, "to": k, "each": wish} for k in n]
            else:
                many.append({"from": n[0], "to": n[-1], "each": wish})
        by = take.Take(phrases=many, notes=[dict(n=n) | single[n] for n in sorted(single)])
        whole = written and written.complete
        rows = [dict(n=n) | w for n, (_, slurred, _) in enumerate(notes, 1) if (w := take.join(
            written.own(n) if written and not whole else {}, by.wish(n, slurred)))]
        by = take.Take(notes=rows)
        return by if not written else written.with_(by) if whole else replace(written, notes=rows)

    def hand(self, row: dict, song: score.Song | None = None) -> dict:
        """What is asked of single notes, by hand or because they are a recitative, and in whose manner the rest is."""
        st, asked = self.style(row, 0), self.wishes(row, take.load(self.dir / row["take"]) if row.get("take") else None)
        song = song or self.song(**_line(row))
        if st.approach and not st.school and (words := declaim.approach(song, st.stress)):  # a school does it itself
            asked, by = asked or take.Take(), {d["n"]: d for d in words}
            for d in asked.notes:
                by[d["n"]] = take.join(by.get(d["n"], {}), d)
            asked = replace(asked, notes=[by[n] for n in sorted(by)])
        out = dict(take=asked, habit=manner.asked(row["habits"], self.dir) if row.get("habits") else None)
        take.together(**out)
        return out


def _rows(x: list, key: str) -> list:
    if not isinstance(x, list) or not all(isinstance(r, (list, tuple)) and len(r) > 1 for r in x):
        raise ValueError(f"{key} needs rows, [[place, ...], ...], not {json.dumps(x, ensure_ascii=False)[:80]}")
    return x


def _mute(y: score.Syllable, before: score.Syllable | None, after: score.Syllable | None) -> bool:
    """A mute e that ends a word of several syllables."""
    return "ə" in y.ph and before is not None and before.word == y.word and (after is None or after.word != y.word)


def _one(names: list | tuple | dict, name: str, what: str) -> int:
    if name not in names:
        raise ValueError(f"no {what} {name!r}; there are: {', '.join(names)}")
    return list(names).index(name)


def look(p: Piece) -> None:
    c = p.clock()
    print(f"{p.name}: {p.end:g} quarters, {c(p.end):.0f} s; language: {p.want.get('lang', 'la')}")
    for line in p.lines(p.parts):
        name, s = _name(**line), p.song(**line)
        midi = np.array([m for y in s.syllables for _, m in y.notes])
        long = np.array([b - a for _, a, b in score.placed(s)])
        most = np.percentile(np.repeat(midi, (long * 50).astype(int) + 1), [5, 95])
        print(f"\n{name}: {len(s.syllables)} syllables, {len(midi)} notes, MIDI {midi.min()} to {midi.max()}, for nine "
              f"tenths of the time {most[0]:.0f} to {most[1]:.0f}; the shortest note {long.min() * 1000:.0f} ms")
        air, begin = (0.0, 0, 0), 0
        for i, (y, z) in enumerate(zip(s.syllables, [*s.syllables[1:], None])):
            if z is None or y.breath or z.notes[0][0] - y.end > 0.15:
                air, begin = max(air, (y.end - s.syllables[begin].notes[0][0], begin, i)), i + 1
        print(f"   longest on one breath: {air[0]:.1f} s, {' … '.join(s.words[s.syllables[k].word] for k in air[1:])}")
        if p.eased.get(name):
            print("   nobody has the air for it as marked, so breaths were added before",
                  ", ".join(map(p.named, p.eased[name])))
        for who in sorted({w for r in p.want.get("singers", []) if _line(r) == line for v in r["voices"]
                           for w in ([v] if isinstance(v, str) else v)} & set(SINGERS)):
            if out := sum(not SINGERS[who][0] <= m <= SINGERS[who][1] for m in midi):
                print(f"   {out} notes outside the range of {who}, {SINGERS[who][0]} to {SINGERS[who][1]}")
        for r in p.want.get("singers", []):
            if _line(r) == line and (t := p.hand(r)["take"]):
                print(f"   {len(t.notes)} notes{r.get('tag', '')} are asked for something")
        if p.lost[name]:
            print("   the voice knows nothing to do for", ", ".join(p.lost[name]))
        if signs := [x for y in s.syllables for x in y.signs if x["ask"]]:
            print(f"   {len(signs)} notes have an ornament")
        said: dict[int, list[str]] = defaultdict(list)
        for y in s.syllables:
            said[y.word].append(" ".join(y.ph) + "‖" * y.breath)
        print(" ".join(f"{s.words[k]} [{'.'.join(v)}]" for k, v in said.items()))
        if odd := [s.words[y.word] for y in s.syllables if not set(y.ph) & set(SYLLABIC)]:
            print("   no vowel in", ", ".join(odd))
    for r in p.want.get("singers", []):
        for k in range(len(r["voices"])):
            p.style(r, k)  # says now what is wrong with it
    if lost := idle.of(p):
        print("\ndoes nothing:", *lost, sep="\n   ")


def sing(p: Piece, load: Callable[[], Singer], o: argparse.Namespace) -> None:
    def names(name: str, row: dict) -> set[str]:
        return {name, row["part"], _name(**_line(row))}

    crew, only = p.crew(), set(o.only)
    if strange := only - {x for name, r, _ in crew for x in names(name, r)}:
        raise ValueError(f"nobody sings {sorted(strange)[0]!r}; there are: {', '.join(name for name, *_ in crew)}")
    crew = [(name, r, k) for name, r, k in crew if not only or names(name, r) & only]
    todo = [x for x in crew if o.fresh or not (p.dir / f"stems/{x[0]}.wav").exists()]
    if there := [x[0] for x in crew if x not in todo]:
        print(f"sung already: {', '.join(there)}; with --fresh they sing again" + (
            ", and only then a take is written" if o.write_takes else ""))
    how = dict(takes=o.takes, tries=o.tries, again=o.again)
    songs = {_name(**x): p.song(**x) for x in (_line(r) for _, r, _ in todo)}
    ready = [(name, s, p.style(r, k, **how), p.hand(r, s)) for name, r, k in todo for s in [songs[_name(**_line(r))]]]
    for _, _, st, _ in ready:
        if who := load().unknown(st):
            raise ValueError(f"no singer {who!r}; python -m vox.render --list names them")
    for name, song, st, hand in ready:
        t = time.time()
        y, plan = load().sing(song, st, LEAD, TAIL, **hand, tell=o.write_takes)
        f = p.dir / f"stems/{name}.wav"
        f.parent.mkdir(exist_ok=True)
        np.savez_compressed(f.with_suffix(".npz"), **{k: plan[k] for k in PLAN},
                            **(dict(sung=plan["kept"].times()) if "kept" in plan else {}))
        save(f, y, SR, "FLOAT")
        if o.write_takes:
            plan["take"].save(f.with_suffix(".json"))
        print(f"{p.name}, {name}: {len(y) / SR:.1f} s in {time.time() - t:.0f} s", flush=True)


def _balance(p: Piece) -> dict | float:
    return p.want.get("band_gain", {"is": like.section("balance").USUAL["voice over players"]})


def _above(p: Piece, c: score.Clock, voices: np.ndarray, band: np.ndarray) -> float:
    """dB by which the players have to be louder for the balance that is asked for."""
    asked = _balance(p)
    a, b = asked.get("quarters", (0, p.end))
    cut = slice(max(0, round((c(a) + LEAD) * SR)), round((c(b) + LEAD) * SR))
    now = like.section("balance").numbers(voices[:, cut], band[:, cut])
    if not now:
        if "band_gain" not in p.want:  # they hardly sound together, so nothing is covered
            return 0.0
        raise ValueError(f"{p.name}: band_gain is about quarters {a:g} to {b:g}, and nobody sings there")
    more = now["voice over players"][0] - asked["is"]
    print(f"{p.name}: in quarters {a:g} to {b:g} the voices stand {now['voice over players'][0]:.1f} dB over the "
          f"players; these are changed by {more:+.1f} dB")
    return more


def _moved(notes: list[tuple[float, float, float]], plan: Path) -> list[tuple[float, float, float]]:
    """The notes at the times to which a take or habits have moved them, if the plan beside the stem knows of any."""
    at = np.load(plan).get("sung", []) if plan.exists() else []
    return [(q, float(a), float(b)) for (q, *_), (a, b) in zip(notes, at)] if len(at) == len(notes) else notes


def band(p: Piece) -> None:
    rows = p.want.get("band") or []
    if not rows:
        return print(f"{p.dir / 'piece.json'} has no band")
    loud = {r["part"]: [(p.at(q), d) for q, d in x] for r in rows if (x := p.own("loud", _line(r)))}
    accompany.band(p.file("played", "score"), p.dir / "band.wav", rows, p.clock(), p.want.get("pitch", 0), loud,
                   p.want.get("cents", 0.0))
    print("wrote", p.dir / "band.wav")


def _more(sung: list[tuple[float, float]]) -> float:
    """dB that the dynamics ask for, over the whole. sung: seconds and dB of every syllable. As in room.loudness, what
    lies 10 dB below the rest does not count."""
    long, x = np.array(sung).T
    x = 10 ** (x / 10)
    on = x >= (long * x).sum() / long.sum() / 10
    return float(10 * np.log10((long * x)[on].sum() / long[on].sum()))


def mix(p: Piece) -> None:
    want, c, crew = p.want, p.clock(), p.crew()
    songs = {_name(**x): p.song(**x) for x in map(_line, want["singers"])}
    stems = {name: sf.read(p.dir / f"stems/{name}.wav")[0] for name, *_ in crew}
    for name, r, _ in crew:
        now, then = LEAD + songs[_name(**_line(r))].length + TAIL, len(stems[name]) / SR
        if abs(now - then) > 1:
            print(f"{name} was sung at another tempo, {then:.1f} s long and not {now:.1f}; with --fresh it sings again")
    size = max(map(len, stems.values()))
    t = np.arange(size) / SR - LEAD
    # what one singer sings, in several rows perhaps
    whole, sung, asked = defaultdict(float), defaultdict(list), defaultdict(list)
    for name, r, k in crew:
        y = stems[name] = np.pad(stems[name], (0, size - len(stems[name])))
        only = [(p.at(a), p.at(b)) for a, b in r.get("only", [])]
        if only:
            y *= np.clip(np.max([np.minimum(t - c(a) + 0.35, c.end(b) + 0.12 + TAIL * (b == p.end) - t)
                                 for a, b in only], 0) / 0.05, 0, 1)
        whole[r.get("group", name)] += y
        song = songs[_name(**_line(r))]

        def here(q: float) -> bool:
            return not only or any(a - 1e-6 <= q < b - 1e-6 for a, b in only)

        asked[r.get("group", name)] += [(x.end - x.notes[0][0], x.level) for x in song.syllables if here(x.at[0])]
        if not k:
            st = p.style(r, k)
            notes = score.placed(rubato.free(song, st.rubato, st.seed, st.against, st.words, st.stress))
            sung[r.get("group", r["part"])] += [x for x in _moved(notes, p.dir / f"stems/{name}.npz") if here(x[0])]
    more = {name: _more(x) if x else 0.0 for name, x in asked.items()}
    if np.ptp(list(more.values())) > 0.05:
        print("the dynamics ask for so many dB more or less than mf:", ", ".join(
            f"{name.removesuffix('-1')} {more[r.get('group', name)]:+.1f}" for name, r, k in crew if not k))
    sounds, seats, gains = [], [], []
    for name, r, k in crew:
        n, (right, away) = len(r["voices"]), r.get("at", [0.0, 2.6])
        side = (k / (n - 1) - 0.5) * r.get("spread", 0.55 * (n - 1)) if n > 1 else 0.0
        who = r.get("group", name)
        loud = room.loudness(whole[who])  # of silence it is -inf
        sounds.append(stems[name] * (10 ** ((-24 + more[who] - loud) / 20) if np.isfinite(loud) else 0.0))
        seats.append((right + side, away + 0.7 * (k % 2) * (n > 2), r.get("turned", 0.0)))
        gains.append(r.get("gain", 0.0) - 10 * np.log10(n))
    if want.get("band") and (p.dir / "band.wav").exists():
        x, rate = sf.read(p.dir / "band.wav", always_2d=True)
        x = np.stack([soxr.resample(y, rate, SR, quality="HQ") for y in x.T])
        x = np.pad(x, ((0, 0), (round((LEAD + c(0) - want.get("early", 0.035)) * SR), 0)))
        x = x * room.ride(x.sum(0), want.get("ride", 0.25))
        voices, gain = sum(y * 10 ** (g / 20) for y, g in zip(sounds, gains)), _balance(p)
        gains += [room.beside(voices, x.sum(0)) + (-6.0 if isinstance(gain, dict) else gain)] * 2
        right, away = want.get("band_at", [2.4, 4.6])
        sounds, seats = [*sounds, *x], [*seats, (-right, away), (right, away)]
    elif want.get("band"):
        print(f"no {p.dir / 'band.wav'}: the voices sing alone")
    lufs, players = want.get("lufs", -18.0), len(sounds) - len(crew)

    def heard(voices: float, band: float) -> np.ndarray:
        x = [y * (band if i >= len(crew) else voices) for i, y in enumerate(sounds)]
        return room.stage(x, seats, want.get("hall", "chamber"), gains, want.get("wet", 0.0), players)

    if players and isinstance(_balance(p), dict):
        y, z = heard(1.0, 0.0), heard(0.0, 1.0)
        y = y + z * 10 ** (_above(p, c, y, z) / 20)
    else:
        y = heard(1.0, 1.0)
    y, down = room.tame(room.finish(y, lufs), lufs)
    save(p.dir / "mix.wav", y.T, SR)
    (p.dir / "mix.clock.json").write_text(json.dumps(score.timetable(c, p.end, sung, LEAD)))
    print(f"wrote {p.dir / 'mix.wav'}: {y.shape[1] / SR:.1f} s, {room.loudness(y):.1f} LUFS; "
          f"{(down < 0.98).sum() / SR:.1f} s of it turned down, by {20 * np.log10(1 / down.min()):.1f} dB at most")


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("look", "sing", "band", "mix"))
    a.add_argument("folder", nargs="+", type=Path)
    a.add_argument("--only", nargs="*", default=[], metavar="NAME", help="these parts, lines or individual stems")
    a.add_argument("--fresh", action="store_true", help="sing again what is there already")
    a.add_argument("--write-takes", action="store_true", help="also stems/NAME.json: every note as it was sung")
    a.add_argument("--takes", type=int, default=8, help="performances to choose from, phrase by phrase")
    a.add_argument("--tries", type=int, default=3, help="renderings to choose from")
    a.add_argument("--again", type=int, default=6, help="how often a place that did not come off is sung again")
    a.add_argument("--voice", default="voice2")
    a.add_argument("--perf", default="perf2")
    a.add_argument("--time", default="time2")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()

    @cache
    def load() -> Singer:
        if o.device != "cpu":
            from . import polite
            polite.claim()
        return Singer(o.voice, o.perf, o.time, o.device)

    for p in map(Piece, o.folder):
        if o.what == "look":
            look(p)
            continue
        if o.what == "sing":
            sing(p, load, o)
        if o.what == "band":
            band(p)
        if lost := [name for name, *_ in p.crew() if not (p.dir / f"stems/{name}.wav").exists()]:
            print("not sung yet, so there is no mix:", ", ".join(lost))
        else:
            mix(p)


if __name__ == "__main__":
    main()

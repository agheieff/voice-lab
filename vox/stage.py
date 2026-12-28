"""A whole piece: several voices, instruments, a hall. A folder with a score becomes a recording.

    python -m vox.stage look FOLDER                    what the singers will read, how high it lies, how long it lasts
    python -m vox.stage sing FOLDER [--device cuda]    everybody who has not sung yet; then the mix
    python -m vox.stage band FOLDER                    the instruments, played by MuseScore (vox/accompany.py); the mix
    python -m vox.stage mix FOLDER                     the mix alone, after a change of places or levels

The folder has score.musicxml (or .mxl) and piece.json. What comes out goes there as well: every singer alone and dry in
stems/, with the plan beside it (.npz); band.wav, without which the voices sing alone; mix.wav; and mix.clock.json, from
which film/ draws the score to the sound. A stem that exists is not sung again without --fresh.

It may also have
  sounds.json      {"word": "s o u n d s"} where the dictionary has none or another. Under a line name from look all its
                   words at once, "d̪ o , n a | n o , b i s". vox/phones.py has the symbols
  sung.musicxml    if what is sung is not what is printed, as with ornaments; played.musicxml, the same for the band

piece.json, where only "singers" is needed. A place is a bar or bar:beat, "12", "12:3", "12:2.5", as the score numbers
its bars, or "end":
  lang       la, it, fr, de, es, en, ru, ja, ko or zh; also {part: lang}
  pitch      semitones by which everything sounds higher than written; -1 for a' = 415
  tempo      [[place, quarters a minute], ...] instead of that of the score; it runs evenly from one to the next, unless
             a third entry says "step"
  phrases    [[from, to, weight], ...], and sway: how much the beat gives and takes with them, 0.4 for example
  timing     instead of sway a file as for --timing of vox.render, here or in vox/tempi, or what would be in it
  waits      {place: seconds}: everybody waits before it
  breaths    {part: [place, ...]}: a breath before it; a part that is not named breathes by itself, every 7 s or `ease`
  lean       {part: [[place, beats], ...]}: the singer stays so much longer on the note there
  loud       {part: [[place, "mf"], ...]} instead of the dynamics of the score, for the instruments too
  tech       {part: [[place, "breathy falsetto"], ...]}: from there on; mix falsetto breathy pharyngeal vibrato, or ""
             In these four "*" stands for all other parts, and without names they are meant for all
  style      whatever vox.sing.Style has, for everybody
  singers    [{"part": ..., "voices": [...]}, ...]: a voice is a singer or a mix, {singer: weight}. More, if wanted:
             xml_voice, the MusicXML voice to sing (default 1), and staff if the part reuses a voice number;
             style, for these alone; accent; manners, one singer for each voice; seed; gain;
             at, metres right of the middle and away from the microphones; spread, metres from the first to the last;
             only, [[from, to], ...], silent elsewhere; tag, for a second row with the same written line;
             group: rows with the same name are one singer, with one level. If sung.musicxml has as several parts
             what the score prints as one, it is the name of that part, and film/ finds its notes
  band       [{"part": ..., "as": "V1"}, ...], with gain, pan, pedal; vox/accompany.py has the instruments.
             band_gain: dB over the voices (-6); band_at: metres to either side and away; early: seconds before the
             voices, because bows and hammers speak late; ride: the share of its contrasts that is taken away
  hall       church, chamber or theatre; wet, dB more of its sound; lufs, how loud the whole is to be (-18)
  title, by, from, voice, language, about are shown by film/; words: whose they are
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable
from functools import cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf
import soxr

from . import accompany, room, rubato, score, tempo, words
from .audio import SR, save
from .pack import TECH
from .perform import SINGERS
from .phones import SYLLABIC
from .sing import Singer, Style
from .tempo_hand import late, place

LEAD, TAIL = 0.9, 1.5  # seconds before the first beat and after the last note
HALLS = dict(church=room.CHURCH, chamber=room.CHAMBER, theatre=room.THEATRE)
PLAN = ("ph", "word", "note", "f0", "loud", "noise")  # what is kept beside a stem
KEYS = dict(piece="lang pitch tempo phrases sway timing waits breaths ease lean loud tech style singers band band_gain "
                  "band_at early ride hall wet lufs title from by words voice language about",
            singers="part xml_voice staff voices style accent manners seed gain at spread only tag group",
            band="part as gain pan pedal")


def _line(row: dict) -> dict:
    """The written line, independent of how many singers sing it."""
    return dict(part=row["part"], xml_voice=str(row.get("xml_voice", 1)),
                staff=str(row["staff"]) if row.get("staff") is not None else None)


def _name(part: str, xml_voice: str | int, staff: str | int | None) -> str:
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
        self.parts = [self.all[p.get("id")] for p in root.findall("part") if p.find(".//lyric") is not None]
        if not self.parts:
            raise ValueError(f"no words under the notes of {self.sung}")
        if len(set(self.parts)) < len(self.parts):
            raise ValueError(f"{self.sung} has two parts of the same name: {', '.join(self.parts)}")
        self.written = {self.all[p.get("id")]: score.lyric_lines(p) for p in root.findall("part")}
        names = set(self.parts) | {_name(**line) for line in self.lines(self.parts)}
        self.texts = {k: v for k, v in sounds.items() if k in names}
        self.sounds = {words._clean(k): v for k, v in sounds.items() if k not in names}
        self.info = score.musicxml(self.sung, self.parts[0])[1]
        self.map = tempo.Piece(self.info["measures"], self.info["tempi"], names=self.info["numbers"])
        self.end = self.map.end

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

    def own(self, key: str, part: str, none=None):
        """What piece.json says of a part, or of all."""
        x = self.want.get(key, none)
        return x.get(part, x.get("*", none)) if isinstance(x, dict) else x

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
        """Quarters to seconds, for everybody."""
        tempi = [(self.at(q), *t) for q, *t in self.want.get("tempo", [])] or [
            (q, t, "step") for q, t in self.info["tempi"]] or [(0.0, 72.0)]
        phrases = [(self.at(a), self.at(b), *(w or [1.0])) for a, b, *w in self.want.get("phrases", [])]
        if self.manner:
            order = sorted(self.all.values(), key=lambda p: p not in self.parts)  # who sings goes before who plays
            tune = tempo.melody([score.musicxml(self.sung, **line)[0] for line in self.lines(order)],
                                self.info["measures"])
            own = dict(groups=dict(phrase=phrases)) if phrases else {}
            c = tempo.clock(tempo.scored(tune, self.info, [t[:2] for t in tempi], **own), self.manner)
        else:
            rows: list[tuple[float, float]] = []
            for q, bpm, *step in tempi:
                rows += [(q - 1e-3, rows[-1][1]), (q, bpm)] if step and rows else [(q, bpm)]
            sway = self.want.get("sway")
            c = score.Clock(rows, ramp=True, sway=rubato.sway(phrases, sway) if phrases and sway else None)
        waits = {self.at(q): s for q, s in self.want.get("waits", {}).items()}
        return c.wait(waits) if waits else c

    def notes(self, part: str, *, xml_voice: str | int = "1", staff: str | int | None = None) -> list[dict]:
        """What is sung, as score.build takes it, with all that is said about it."""
        def table(key: str) -> list[tuple]:
            return [(self.at(q), x) for q, x in self.own(key, part) or []]

        def there(q: float, rows: list[tuple]) -> float:
            return next((x for p, x in rows if abs(p - q) < 1e-3), 0.0)

        lang = self.own("lang", part, "la")
        notes, info = score.sung_line(self.sung, part, xml_voice=xml_voice, staff=staff)
        score.marked(notes, lang, table("loud") or info["dynamics"])
        name = _name(part, xml_voice, staff)
        if name in self.texts:
            text = [(score.spoken(s, lang), i + 1 < len(w)) for w in (w.split(",") for w in self.texts[name].split("|"))
                    for i, s in enumerate(w)]
            sung = [n for n in notes if n.get("lyric")]
            if len(text) != len(sung):
                raise ValueError(f"{name} has {len(sung)} syllables in the score and {len(text)} in sounds.json")
            for n, (ph, join) in zip(sung, text):
                n |= dict(ph=ph, join=join)
        lean, tech, moved = table("lean"), table("tech"), list(late(self.map, self.manner.get("plan") or {}).items())
        ends = [(self.at(q), True) for q in self.own("breaths", part) or []]
        for n in notes:
            n |= dict(lean=there(n["q"], lean), late=there(n["q"], moved))
            asked = next((t.split() for q, t in reversed(tech) if q <= n["q"] + 1e-6), [])
            n["tech"] = sum(1 << _one(TECH, t, "technique") for t in asked)
            n["breath"] = n.get("breath") or bool(there(n["q"] + n["dur"], ends))
        if self.own("breaths", part) is None:
            score.breathe(notes, self.clock(), self.want.get("ease", 7.0))
        return notes

    def song(self, part: str, to: str = "end", *, xml_voice: str | int = "1",
             staff: str | int | None = None) -> score.Song:
        """What a singer sings, up to a place."""
        lang, end = self.own("lang", part, "la"), self.at(to)
        notes = self.notes(part, xml_voice=xml_voice, staff=staff)
        return score.build([n for n in notes if n["q"] < end], lang, self.clock(), self.want.get("pitch", 0),
                           sounds={k: score.spoken(v, lang) for k, v in self.sounds.items()})

    def crew(self) -> list[tuple[str, dict, int]]:
        """Every singer: the name of the stem, the row of piece.json, which of its voices."""
        rows = self.want.get("singers", [])
        if not rows or not all(r.get("part") and r.get("voices") for r in rows):
            raise ValueError(f"{self.dir / 'piece.json'} needs singers, each with part and voices; see vox/stage.py")
        out = [(f"{_name(**_line(r))}{r.get('tag', '')}-{k + 1}".replace("/", "-"), r, k)
               for r in rows for k in range(len(r["voices"]))]
        if len({name for name, *_ in out}) < len(out):
            raise ValueError("where two rows have the same line, one needs a tag")
        return out

    def style(self, row: dict, k: int, **more) -> Style:
        """How the voice k of a row sings. Several voices to a part keep together."""
        usual = dict(rubato=0.0, vibrato=0.35) if len(row["voices"]) > 1 else dict(
            rubato=0.5) | tempo.soloist(self.manner)
        who, manners = row["voices"][k], row.get("manners")
        return Style(**dict(voice=who if isinstance(who, dict) else {who: 1.0}, accent=row.get("accent", ""),
                            manner=manners[k] if manners else "", seed=row.get("seed", 1) + 37 * k)
                     | usual | self.want.get("style", {}) | row.get("style", {}) | more)


def _one(names: list | tuple | dict, name: str, what: str) -> int:
    if name not in names:
        raise ValueError(f"no {what} {name!r}; there are: {', '.join(names)}")
    return list(names).index(name)


def look(p: Piece) -> None:
    c = p.clock()
    print(f"{p.name}: {p.end:g} quarters, {c(p.end):.0f} s; language: {p.want.get('lang', 'la')}")
    for line in p.lines(p.parts):
        part, s = _name(**line), p.song(**line)
        midi = np.array([m for y in s.syllables for _, m in y.notes])
        long = np.array([b - a for _, a, b in score.placed(s)])
        most = np.percentile(np.repeat(midi, (long * 50).astype(int) + 1), [5, 95])
        print(f"\n{part}: {len(s.syllables)} syllables, {len(midi)} notes, MIDI {midi.min()} to {midi.max()}, for nine "
              f"tenths of the time {most[0]:.0f} to {most[1]:.0f}; the shortest note {long.min() * 1000:.0f} ms")
        for who in sorted({w for r in p.want.get("singers", []) if _line(r) == line for v in r["voices"]
                           for w in ([v] if isinstance(v, str) else v)} & set(SINGERS)):
            if out := sum(not SINGERS[who][0] <= m <= SINGERS[who][1] for m in midi):
                print(f"   {out} notes outside the range of {who}, {SINGERS[who][0]} to {SINGERS[who][1]}")
        said: dict[int, list[str]] = defaultdict(list)
        for y in s.syllables:
            said[y.word].append(" ".join(y.ph) + "‖" * y.breath)
        print(" ".join(f"{s.words[k]} [{'.'.join(v)}]" for k, v in said.items()))
        if odd := [s.words[y.word] for y in s.syllables if not set(y.ph) & set(SYLLABIC)]:
            print("   no vowel in", ", ".join(odd))


def sing(p: Piece, load: Callable[[], Singer], o: argparse.Namespace) -> None:
    def names(name: str, row: dict) -> set[str]:
        return {name, row["part"], _name(**_line(row))}

    crew, only = p.crew(), set(o.only)
    if strange := only - {x for name, r, _ in crew for x in names(name, r)}:
        raise ValueError(f"nobody sings {sorted(strange)[0]!r}; there are: {', '.join(name for name, *_ in crew)}")
    todo = [(name, r, k) for name, r, k in crew if (not only or names(name, r) & only)
            and (o.fresh or not (p.dir / f"stems/{name}.wav").exists())]
    how = dict(takes=o.takes, tries=o.tries, again=o.again)
    ready = [(name, p.song(**_line(r)), p.style(r, k, **how)) for name, r, k in todo]
    for *_, st in ready:
        if who := load().unknown(st):
            raise ValueError(f"no singer {who!r}; python -m vox.render --list names them")
    for name, song, st in ready:
        t = time.time()
        y, plan = load().sing(song, st, LEAD, TAIL)
        f = p.dir / f"stems/{name}.wav"
        f.parent.mkdir(exist_ok=True)
        np.savez_compressed(f.with_suffix(".npz"), **{k: plan[k] for k in PLAN})
        save(f, y, SR, "FLOAT")
        print(f"{p.name}, {name}: {len(y) / SR:.1f} s in {time.time() - t:.0f} s", flush=True)


def band(p: Piece) -> None:
    rows = p.want.get("band") or []
    if not rows:
        return print(f"{p.dir / 'piece.json'} has no band")
    loud = {r["part"]: [(p.at(q), d) for q, d in x] for r in rows if (x := p.own("loud", r["part"]))}
    accompany.band(p.file("played", "score"), p.dir / "band.wav", rows, p.clock(), p.want.get("pitch", 0), loud)
    print("wrote", p.dir / "band.wav")


def mix(p: Piece) -> None:
    want, c, crew = p.want, p.clock(), p.crew()
    stems = {name: sf.read(p.dir / f"stems/{name}.wav")[0] for name, *_ in crew}
    size = max(map(len, stems.values()))
    t = np.arange(size) / SR - LEAD
    whole, sung = defaultdict(float), defaultdict(list)  # what one singer sings, in several rows perhaps
    for name, r, k in crew:
        y = stems[name] = np.pad(stems[name], (0, size - len(stems[name])))
        only = [(p.at(a), p.at(b)) for a, b in r.get("only", [])]
        if only:
            y *= np.clip(np.max([np.minimum(t - c(a) + 0.35, c.end(b) + 0.12 + TAIL * (b == p.end) - t)
                                 for a, b in only], 0) / 0.05, 0, 1)
        whole[r.get("group", name)] += y
        if not k:
            st = p.style(r, k)
            sung[r.get("group", r["part"])] += [
                x for x in score.placed(rubato.free(p.song(**_line(r)), st.rubato, st.seed, st.against))
                if not only or any(a - 1e-6 <= x[0] < b - 1e-6 for a, b in only)]
    sounds, seats, gains = [], [], []
    for name, r, k in crew:
        n, (right, away) = len(r["voices"]), r.get("at", [0.0, 2.6])
        side = (k / (n - 1) - 0.5) * r.get("spread", 0.55 * (n - 1)) if n > 1 else 0.0
        sounds.append(stems[name] * 10 ** ((-24 - room.loudness(whole[r.get("group", name)])) / 20))
        seats.append((right + side, away + 0.7 * (k % 2) * (n > 2)))
        gains.append(r.get("gain", 0.0) - 10 * np.log10(n))
    if want.get("band") and (p.dir / "band.wav").exists():
        x, rate = sf.read(p.dir / "band.wav", always_2d=True)
        x = np.stack([soxr.resample(y, rate, SR, quality="HQ") for y in x.T])
        x = np.pad(x, ((0, 0), (round((LEAD - want.get("early", 0.035)) * SR), 0)))
        x = x * room.ride(x.sum(0), want.get("ride", 0.25))
        voices = sum(y * 10 ** (g / 20) for y, g in zip(sounds, gains))
        gains += [want.get("band_gain", -6.0) + room.beside(voices, x.sum(0))] * 2
        right, away = want.get("band_at", [2.4, 4.6])
        sounds, seats = [*sounds, *x], [*seats, (-right, away), (right, away)]
    elif want.get("band"):
        print(f"no {p.dir / 'band.wav'}: the voices sing alone")
    hall, lufs = want.get("hall", "chamber"), want.get("lufs", -18.0)
    _one(HALLS, hall, "hall")
    y, down = room.tame(room.finish(room.stage(sounds, seats, HALLS[hall], gains, want.get("wet", 0.0)), lufs), lufs)
    save(p.dir / "mix.wav", y.T, SR)
    (p.dir / "mix.clock.json").write_text(json.dumps(score.timetable(c, p.end, sung, LEAD)))
    print(f"wrote {p.dir / 'mix.wav'}: {y.shape[1] / SR:.1f} s, {room.loudness(y):.1f} LUFS; "
          f"{(down < 0.98).sum() / SR:.1f} s of it turned down, by {20 * np.log10(1 / down.min()):.1f} dB at most")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("look", "sing", "band", "mix"))
    a.add_argument("folder", nargs="+", type=Path)
    a.add_argument("--only", nargs="*", default=[], metavar="NAME", help="these parts, lines or individual stems")
    a.add_argument("--fresh", action="store_true", help="sing again what is there already")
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

    try:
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
    except (KeyError, ValueError, FileNotFoundError) as e:
        raise SystemExit(e.args[0] if len(e.args) == 1 else str(e)) from None


if __name__ == "__main__":
    main()

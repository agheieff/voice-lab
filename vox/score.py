"""What is to be sung: syllables on notes, in seconds, whatever the source."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import ornament, phones, words


@dataclass
class Syllable:
    ph: list[str]
    word: int
    notes: list[tuple[float, int]]  # start in seconds, MIDI pitch; more than one is a melisma
    end: float
    level: float = 0.0  # dB asked for by the dynamics
    breath: bool = False  # take a breath after it, even if there is no rest
    lean: list[float] = field(default_factory=list)  # per note: seconds it wants to be longer, see rubato.py
    late: list[float] = field(default_factory=list)  # per note: seconds it is sung after its place, by hand
    at: list[float] = field(default_factory=list)  # per note: the quarter at which it is written
    tech: int = 0  # how the word is to be sung: bits of pack.TECH
    signs: list[dict] = field(default_factory=list)  # per note: its ornament in the score, and the steps beside it
    spoken: bool = False  # its time is that of the words already, see declaim.speak
    again: bool = False  # no syllable of its own: the vowel of the one before goes on after a rest or a breath


@dataclass
class Song:
    syllables: list[Syllable]
    lang: str
    length: float
    words: list[str] = field(default_factory=list)


class Clock:
    """Quarter notes to seconds. tempi: (quarter, bpm); ramp: a tempo runs to the next one; sway: a factor of the
    tempo for every quarter, see rubato.sway; end: up to where all of this is reckoned with, in quarters. After it the
    last tempo goes on."""

    def __init__(self, tempi: list[tuple[float, float]], lead: float = 0.0, ramp: bool = False,
                 sway: Callable[[np.ndarray], np.ndarray] | None = None, end: float = 0.0) -> None:
        q = [t[0] for t in tempi]
        grid = np.arange(0, max(4000, end), 1 / 16)
        bpm = np.interp(grid, q, [t[1] for t in tempi]) if ramp else \
            np.array([t[1] for t in tempi])[np.searchsorted(q, grid, "right") - 1]
        if sway:
            bpm = bpm * sway(grid)
        sec = lead + np.cumsum(np.append(0, 60 / bpm / 16))
        far = 1e6
        self.grid = np.append(grid, [grid[-1] + 1 / 16, far])
        self.sec = np.append(sec, sec[-1] + (far - self.grid[-2]) * 60 / bpm[-1])

    @classmethod
    def of(cls, q: np.ndarray, each: np.ndarray, pause: np.ndarray, lead: float = 0.0) -> Clock:
        """From places q, the seconds between one and the next, and the pause before every one, see tempo.py. After the
        last place the usual tempo goes on."""
        new = cls.__new__(cls)
        t = lead + np.append(0, np.cumsum(each)) + np.cumsum(pause)
        i = np.flatnonzero(pause[1:] > 0) + 1
        far = np.arange(1, 257) / 4
        new.grid = np.concatenate([np.insert(q, i, q[i] - 1e-4), q[-1] + far])
        new.sec = np.concatenate([np.insert(t, i, t[i] - pause[i]),
                                  t[-1] + far * float(np.median(each) / np.median(np.diff(q)))])
        return new

    def wait(self, places: dict[float, float]) -> Clock:
        """The same, but before these quarters everybody waits so many seconds, and no note pays for the breath."""
        q = np.union1d(self.grid, list(places))
        pause = np.zeros(len(q))
        pause[np.searchsorted(q, list(places))] = list(places.values())
        t = np.interp(q, self.grid, self.sec)
        return Clock.of(q, np.diff(t), pause, t[0])

    def through(self, q: np.ndarray, t: np.ndarray) -> Clock:
        """The same, but quarter q comes at second t. Between two of these places it runs evenly in proportion to what
        it was, and outside of them as before."""
        q, i = np.unique(q, return_index=True)
        new = Clock.__new__(Clock)
        new.grid = np.concatenate([self.grid, q[~np.isin(q, self.grid)]])
        order = np.argsort(new.grid, kind="stable")
        new.grid = new.grid[order]
        old = np.interp(new.grid, self.grid, self.sec)
        moved = np.asarray(t, float)[i] - np.interp(q, self.grid, self.sec)
        new.sec = old + np.interp(old, np.interp(q, self.grid, self.sec), moved)
        return new

    def __call__(self, q: float) -> float:
        return float(np.interp(q, self.grid, self.sec))

    def quarter(self, t: float) -> float:
        """Which quarter it is at second t."""
        return float(np.interp(t, self.sec, self.grid))

    def end(self, q: float) -> float:
        """When a note that lasts until q ends: before a pause that is made there."""
        i = int(np.searchsorted(self.grid, q - 2e-4))
        return float(self.sec[i]) if self.grid[i] < q - 5e-5 else self(q)


LEVELS = dict(pppp=-17, ppp=-14, pp=-11, p=-7.5, mp=-4, mf=-1.5, f=1.5, ff=4, fff=6, ffff=8,
              fp=-7.5)  # from there on soft; its loud beginning is not sung


def _stops(x: dict, y: dict) -> bool:
    """Whether the voice is silent between two notes of a syllable: a rest is written there, or a breath is taken."""
    return not y.get("tie") and (bool(x.get("breath")) or y["q"] - x["q"] - x["dur"] > 0.02)


def build(notes: list[dict], lang: str, clock: Clock, transpose: int = 0, hard_c: bool = False,
          sounds: dict[str, list[str]] | None = None) -> Song:
    """notes: q, dur, midi and, where a syllable begins, lyric; join=True ties it to the next.

    A note without a lyric continues the syllable; after a rest or a breath its vowel begins again. ph gives sounds
    outright; sounds maps whole words to theirs. Two notes on one pitch with tie=True are one. level is in dB on the
    scale of LEVELS and takes the place of dyn. signs, graces, after, up, down: its ornaments, as musicxml has them.
    lean: how many beats longer the note wants to be, see rubato.py. late: by how many seconds it is sung after its
    place (negative: before), whatever the rubato. tech: bits of pack.TECH.
    """
    notes = [n for n in notes if not n.get("rest")]
    if not notes or not (notes[0].get("lyric") or notes[0].get("ph")):
        raise ValueError("the first note has no syllable" if notes else "no notes to sing")
    groups: list[list[dict]] = []
    for n in notes:  # syllable: the notes sung on it
        if n.get("lyric") or n.get("ph") or not groups:
            groups.append([n])
        else:
            groups[-1].append(n)
    out: list[Syllable] = []
    text, i = [], 0
    while i < len(groups):
        j = i
        while groups[j][0].get("join") and j + 1 < len(groups):  # an excerpt may end inside a word
            j += 1
        part = groups[i:j + 1]
        spelled = "".join(g[0].get("lyric") or "" for g in part)
        key = words._clean(spelled)
        if all(g[0].get("ph") for g in part):
            deal = [list(g[0]["ph"]) for g in part]
        elif any(g[0].get("ph") for g in part):
            raise ValueError(f"{spelled!r}: give the sounds of every syllable of the word, or of none")
        else:
            ph = (sounds or {}).get(key) or words.text(
                [g[0].get("lyric") or "" for g in part], lang, **({"hard_c": True} if hard_c and lang == "la" else {}))
            deal = words.share(list(ph), len(part))
            before = groups[i - 1][-1] if i else {}
            if i and part[0][0]["q"] - before["q"] - before["dur"] < .02 and not before.get("breath") \
                    and not re.search(r"[,.;:!?…]\W*$", text[-1]):
                deal[0] = [*words.link(text[-1], spelled, lang), *deal[0]]
                if lang == "fr" and deal[0][0] in phones.SYLLABIC and out[-1].ph[-1] not in phones.SYLLABIC:
                    deal[0].insert(0, out[-1].ph.pop())  # pur et: pu-ret
        for g, ph in zip(part, deal):
            runs = [[g[0]]]  # what is sung without a rest or a breath
            for x, n in zip(g, g[1:]):
                runs.append([n]) if _stops(x, n) else runs[-1].append(n)
            core = next((k for k, p in enumerate(ph) if p in phones.SYLLABIC), len(ph) - 1)
            for run in runs:
                line: list[tuple[float, int]] = []
                lean: list[float] = []
                late: list[float] = []
                at: list[float] = []
                signs: list[dict] = []
                for n in run:
                    m = int(n["midi"]) + transpose
                    if not (n.get("tie") and line and line[-1][1] == m):
                        line.append((clock(n["q"]), m))
                        lean.append(n.get("lean", 0.0) * (clock(n["q"] + 1) - clock(n["q"])))
                        late.append(n.get("late", 0.0))
                        at.append(n["q"])
                        signs.append(dict(ask=ornament.sign(n), up=n.get("up"), down=n.get("down")))
                    elif not signs[-1]["ask"]:  # the sign may stand over the second of two tied notes
                        signs[-1]["ask"] = ornament.sign(n)
                n, last, again = run[0], run[-1], run is not runs[0]
                level = n["level"] if "level" in n else LEVELS[n.get("dyn", "mf")]
                out.append(Syllable(ph[core * again:None if run is runs[-1] else core + 1], len(text), line,
                                    clock.end(last["q"] + last["dur"]), level - LEVELS["mf"], bool(last.get("breath")),
                                    lean, late if any(late) else [], at, n.get("tech", 0), signs, again=again))
        text.append(spelled)
        i = j + 1
    return Song(out, lang, out[-1].end, text)


# words that lean on the next one: nobody breathes after them
LEAN = {words._clean(w) for w in """
    qui veut du bon à la un des pour son tout je n’ai cha tous le les l de d que qu tu il ne se me te
    ce mon ton sa ma ta ses mes tes au aux en dans sur par et ou où sans plus si une nos vos leur leurs
    comme vers avec entre sous chez très ô quand
    il lo i gli una uno del della dei degli delle di da dal nel nella al alla con per tra fra che chi non
    mi ti si ci vi mio mia tuo tua suo sua e o a in et ad ab ex cum pro non ne nec sed ut sub de
    der die das den dem des ein eine einen einem einer im am zu zum zur mit von vom auf und oder ich du er
    sie es wir ihr mein meine dein deine sein seine so wie nicht kein keine an bei nach aus für
    the a an of to and or in on at my your his her our their is are was be i you he she we they with from by
    el los las un del al mi tu su y que con por para se no lo""".split()}


# Seconds. In 325 recordings of early music, songs and operetta it was looked at with which ease the breaths would fall
# where the singers took them (vox/like_breath.py). With 7 about twice as many places are wrong as with 12 in early
# music and songs. With 14 it is a few less still; but breaths of less than 0.3 s were not found, so 12
EASE = 12.0


def breathe(notes: list[dict], clock: Clock, ease: float = EASE, inside: bool = False, word: float = 1.8) -> None:
    """Choose the breaths that keep every stretch near `ease` seconds and cost the text least.

    Cheapest after a stop, then after a word (at the price `word`); inside a melisma, if allowed, only
    after a long note, and the vowel then starts again. Breaths already marked and rests stay as they are.
    """
    groups: list[list[dict]] = []
    for n in notes:
        groups.append([n]) if n.get("lyric") or not groups else groups[-1].append(n)
    spot: list[tuple[float, float, float, dict | None, dict | None]] = []  # end, next start, price, notes
    said = ""
    for g, h in zip(groups, groups[1:] + [None]):
        said += g[0].get("lyric") or ""
        for x, y in zip(g, g[1:]):
            t, e = clock(x["q"]), clock(x["q"] + x["dur"])
            if _stops(x, y) and (x.get("breath") or clock(y["q"]) - e > 0.15):
                spot.append((e, clock(y["q"]), 0.0, None, None))
            elif inside and e - t > 0.8:
                spot.append((e, e, 3.0 - min(1.0, 0.4 * (e - t)), x, y))
        e = clock(g[-1]["q"] + g[-1]["dur"])
        leans = words._clean(re.split(r"[\s~‿]+", said.strip())[-1]) in LEAN
        if h is None:
            spot.append((e, e, 0.0, None, None))
        elif clock(h[0]["q"]) - e > 0.15 or g[-1].get("breath"):
            spot.append((e, clock(h[0]["q"]), 0.0, None, None))  # breathing is free
        elif not g[0].get("join") and not leans and e - clock(g[-1]["q"]) > 0.4:
            spot.append((e, e, 0.35 if any(n.get("stop") for n in g) else word, g[-1], None))
        said = said if g[0].get("join") else ""
    best, came = [0.0], [-1]
    begin = [clock(notes[0]["q"])] + [x[1] for x in spot]
    for j, x in enumerate(spot):
        must = max([-1] + [k for k in range(j) if spot[k][3] is None])  # a rest is never sung over
        price = [(best[i] + x[2] + ((x[0] - begin[i]) / ease) ** 4, i) for i in range(must + 1, j + 1)]
        v, i = min(price)
        best.append(v), came.append(i)
    k = len(spot)
    while k > 0:
        x = spot[k - 1]
        if x[3] is not None:
            x[3]["breath"] = True
            if x[4] is not None:
                x[4]["again"] = True
        k = came[k]


# Seconds on one breath. Of 285 stretches between two stops in the solos of an opera recording nineteen in twenty were
# under 9 s and the longest was 14.7; a slow lament of about 1689 was sung with none over 13
MOST = 13.0


def relieve(notes: list[dict], clock: Clock, ease: float = EASE, most: float = MOST) -> list[dict]:
    """Breaths where somebody has marked them, or marked none, and what is left is more than a singer has air for. A
    long run on one vowel stays whole, with whatever is little beside it. `ease` becomes smaller until nothing is longer
    than `most`. Returns the notes that got one."""
    given = [n for n in notes if n.get("breath")]
    def ends(n: dict, after: dict | None) -> bool:
        return after is None or bool(n.get("breath")) or clock(after["q"]) - clock(n["q"] + n["dur"]) > 0.15

    def stretches(part: list[dict]) -> list[list[dict]]:
        out: list[list[dict]] = [[]]
        for n, after in zip(part, [*part[1:], None]):
            out[-1].append(n)
            if ends(n, after) and after:
                out.append([])
        return out

    def seconds(part: list[dict]) -> float:
        return clock(part[-1]["q"] + part[-1]["dur"]) - clock(part[0]["q"])

    for part in stretches(notes) if notes else []:
        if (whole := seconds(part)) > most:
            last, much = part[-1].get("breath"), ease

            def without() -> None:
                for n in part[:-1]:
                    n.pop("breath", None)
                part[-1]["breath"] = last

            while True:
                breathe(part, clock, much)
                if (left := max(map(seconds, stretches(part)))) <= most or much < 4:
                    break
                without()
                much *= 0.85
            if left > 0.75 * whole:  # it does not help
                without()
    return [n for n in notes if n.get("breath") and not any(n is g for g in given)]


def dental(ph: list[str], lang: str) -> list[str]:
    """t and d as the labels of the language have them; outside German, English, Korean and Chinese they are dental."""
    swap = {"g": "ɡ"} if lang in ("de", "en", "ko", "zh") else {"t": "t̪", "d": "d̪", "g": "ɡ"}
    return [swap.get(p, p) for p in map(phones._nfc, ph)]


def spoken(text: str, lang: str) -> list[str]:
    """Sounds that somebody has written down, k o r."""
    ph = dental(text.split(), lang)
    if strange := [p for p in ph if p not in phones.ID]:
        raise ValueError(f"{text}: no sound {strange[0]!r}; vox/phones.py has the list")
    return ph


def marked(notes: list[dict], lang: str, loud: list[tuple[float, str]]) -> None:
    """Adds what a lyric says beside its word, [k o r] or a stop, and how loud every note is; loud: quarter, mark."""
    loud = sorted(((q, d) for q, d in loud if d in LEVELS), key=lambda x: x[0])
    for n in notes:
        text = n.get("lyric", "")
        if text.endswith("-"):  # rends-moi
            n["join"] = False
        if text.startswith("["):
            n["ph"] = spoken(text.strip("[]"), lang)
        n["stop"] = bool(re.search(r"[,.;:!?…]\W*$", text))
        n["dyn"] = next((d for q, d in reversed(loud) if q <= n["q"] + 1e-6), "mf")


def placed(song: Song) -> list[tuple[float, float, float]]:
    """Of every note the quarter at which it is written, and the seconds at which it begins and ends."""
    return [(q, t, e) for y in song.syllables
            for q, (t, _), e in zip(y.at, y.notes, [*(t for t, _ in y.notes[1:]), y.end])]


def timetable(clock: Clock, end: float, sung: dict[str, list[tuple[float, float, float]]], lead: float = 0.0) -> dict:
    """What film/ has to know beside the score: the seconds of the quarters up to `end`, two where everybody waits, and
    the notes of every singer, as `placed` has them."""
    at = np.union1d(np.arange(0, end, 0.25), clock.grid[1:][np.diff(clock.grid) < 2e-4])  # and where a wait is over
    rows = [(q, s) for q in at[at < end - 1e-6] for s in sorted({clock.end(q) if q else clock(q), clock(q)})]
    return dict(clock=[(round(float(q), 4), round(s + lead, 4)) for q, s in [*rows, (end, clock.end(end))]],
                sung={who: [(round(q, 4), round(t + lead, 4), round(e + lead, 4)) for q, t, e in sorted(notes)]
                      for who, notes in sung.items()})


def read(path: str | Path) -> ET.Element:
    """A MusicXML file, plain or compressed (.mxl)."""
    if not zipfile.is_zipfile(path):
        return ET.parse(path).getroot()
    with zipfile.ZipFile(path) as z:
        inside = ET.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile").get("full-path")
        return ET.fromstring(z.read(inside))


def parts(root: ET.Element) -> dict[str, str]:
    """Their names by their ids."""
    return {p.get("id"): (p.findtext("part-name") or "").strip() or p.get("id") for p in root.iter("score-part")}


def find(root: ET.Element, part: str) -> str:
    """The id of a part, by its name or its id."""
    names = parts(root)
    if part not in names and part not in names.values():
        raise ValueError(f"no part {part!r}; there are: {', '.join(names.values())}")
    return part if part in names else next(i for i, name in names.items() if name == part)


STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def midi(pitch: ET.Element) -> int:
    return 12 * (int(pitch.findtext("octave")) + 1) + STEP[pitch.findtext("step")] + int(
        float(pitch.findtext("alter") or 0))


def steps(m: int, fifths: int, name: str = "", here: dict[tuple[str, int], int] | None = None) -> tuple[int, int]:
    """Semitones from a note up and down to the next steps of the key. fifths: its sharps, or flats below 0. name: the
    letter of the note, if known; here: accidentals that hold in this bar, by letter and octave."""
    letters = "CDEFGAB"
    sharp = {x: (1 if fifths > 0 else -1) for x in ("FCGDAEB" if fifths > 0 else "BEADGCF")[:abs(fifths)]}

    def pitch(x: str, octave: int) -> int:
        return 12 * (octave + 1) + STEP[x] + (here or {}).get((x, octave), sharp.get(x, 0))

    if not name:  # the letter whose step in the key it is, else the one below or above
        name = min(letters, key=lambda x: min(abs(pitch(x, o) - m) for o in (m // 12 - 2, m // 12 - 1, m // 12)))
    octave = round((m - STEP[name]) / 12) - 1
    i = letters.index(name) + 7 * octave
    up, down = (pitch(letters[j % 7], j // 7) for j in (i + 1, i - 1))
    return min(3, max(1, up - m)), min(3, max(1, m - down))


def signs(e: ET.Element) -> tuple[list[str], dict[str, int]]:
    """The ornaments printed at a note, by the names of ornament.py, and accidentals beside them."""
    found, alter = [], {}
    for o in e.findall("notations/ornaments"):
        for x in o:
            if x.tag in ornament.XML and not (x.tag == "wavy-line" and (x.get("type") != "start" or found)):
                found.append(ornament.XML[x.tag])
            elif x.tag == "accidental-mark" and x.text in ALTER:
                alter["down" if x.get("placement") == "below" else "up"] = ALTER[x.text]
    for x in (*e.findall("notations/technical/stopped"), *e.findall("notations/technical/other-technical")):
        if x.tag == "stopped" or (x.text or "").strip() in ("+", "t", "tr"):  # how some programs write the French sign
            found = found or ["trill"]
    return found, alter


ALTER = {"sharp": 1, "natural": 0, "flat": -1, "double-sharp": 2, "flat-flat": -2}


def _pitched(e: ET.Element) -> bool:
    return e.find("pitch") is not None and e.find("chord") is None and e.find("grace") is None


def lyric_lines(part: ET.Element, verse: str = "1") -> list[tuple[str, str]]:
    """MusicXML voice and staff ids with lyrics, in the order in which they first sing."""
    lines = {}
    for n in part.iter("note"):
        if _pitched(n) and any(ly.get("number", "1") == verse and ly.findtext("text") for ly in n.findall("lyric")):
            lines[n.findtext("voice", "1"), n.findtext("staff", "1")] = None
    return list(lines)


def sung_line(path: str | Path, part: str | None, verse: str = "1", *, xml_voice: str | int = "1",
              staff: str | int | None = None) -> tuple[list[dict], dict]:
    """The requested line, in the first part with words on that line if no part was named."""
    voice, staff = str(xml_voice), None if staff is None else str(staff)
    if part is None:
        for p in read(path).findall("part"):
            if any(v == voice and (staff is None or s == staff) for v, s in lyric_lines(p, verse)):
                part = p.get("id")
                break
    notes, info = musicxml(path, part, verse, xml_voice=voice, staff=staff) if part else ([], {})
    if not any(n.get("lyric") for n in notes):
        where = (f", part {part}" if part else "") + (f", staff {staff}" if staff else "")
        raise ValueError(f"no words under the notes of {path}{where}, MusicXML voice {voice}, verse {verse}")
    if staff is None and any(b["q"] < a["q"] + a["dur"] - 1e-3 for a, b in zip(notes, notes[1:])):
        raise ValueError(f"overlapping notes in part {part}, MusicXML voice {voice}. Choose a staff.")
    return notes, info | dict(part=part)


def musicxml(path: str | Path, part: str, verse: str = "1", *, xml_voice: str | int = "1",
             staff: str | int | None = None) -> tuple[list[dict], dict]:
    """One sung line of a MusicXML score: notes as in build(), and tempi, dynamics and bar starts; of all parts the
    fermatas (holds: quarter, length), words over the staff (marks), the bars with their time signature (measures) and
    numbers.

    part is a name or an id. One of its voices is read, and with a staff only what stands there; the others move the
    place in the bar and nothing else. Repeats are not unrolled. Small notes are not notes here: they stand in the row
    of the one they lead to, as "graces", or "after" at the end of a bar; "signs" has the ornaments of a note, "up" and
    "down" the semitones to the next steps of the key.
    """
    root = read(path)
    pid = find(root, part)
    voice, staff = str(xml_voice), None if staff is None else str(staff)
    notes: list[dict] = []
    info: dict = dict(tempi=[], dynamics=[], bars=[], repeats=[], measures=[], marks=[])
    info["numbers"], holds, often = [], {}, Counter()
    for p in root.findall("part"):
        div, bar, sign, fifths = 1, 0.0, "4/4", 0
        for m in p.findall("measure"):
            q, high = bar, bar
            here: dict[tuple[str, int], int] = {}  # accidentals in this bar
            small: list[dict] = []  # grace notes that wait for theirs
            if p.get("id") == pid:
                info["bars"].append(bar)
            for e in m:
                if e.tag == "attributes":
                    div = int(e.findtext("divisions") or div)
                    fifths = int(e.findtext("key/fifths") or fifths)
                    if e.find("time/beats") is not None:
                        sign = f"{e.findtext('time/beats')}/{e.findtext('time/beat-type')}"
                elif e.tag in ("backup", "forward"):
                    q += (1 if e.tag == "forward" else -1) * int(e.findtext("duration")) / div
                elif e.tag == "barline" and e.find("repeat") is not None:
                    info["repeats"].append((q, e.find("repeat").get("direction")))
                elif e.tag in ("direction", "sound"):
                    for s in ([e] if e.tag == "sound" else e.iter("sound")):
                        if s.get("tempo"):
                            info["tempi"].append((q, float(s.get("tempo"))))
                    info["marks"] += [(q, w.text.strip()) for w in e.iter("words") if w.text]
                    if p.get("id") == pid and e.findtext("voice", voice) == voice \
                            and staff in (None, e.findtext("staff", staff)) \
                            and (d := e.find("direction-type/dynamics")) is not None:
                        info["dynamics"].append((q, d[0].tag))
                elif e.tag == "note":
                    d = int(e.findtext("duration") or 0) / div
                    if e.find("notations/fermata") is not None:
                        holds[q] = max(d, holds.get(q, 0.0))
                    mine = p.get("id") == pid and e.findtext("voice", "1") == voice \
                        and staff in (None, e.findtext("staff", "1")) and e.find("chord") is None \
                        and (x := e.find("pitch")) is not None
                    if mine:
                        letter, octave = x.findtext("step"), int(x.findtext("octave"))
                        here[letter, octave] = int(float(x.findtext("alter") or 0))
                    if mine and (g := e.find("grace")) is not None:
                        small.append(dict(midi=midi(x), slash=g.get("slash") == "yes"))
                    elif mine:
                        n = dict(q=q, dur=d, midi=midi(x))
                        found, alter = signs(e)
                        n["up"], n["down"] = steps(n["midi"], fifths, letter, here)
                        if small:
                            n["graces"] = [dict(cents=100 * (g["midi"] - n["midi"]), slash=g["slash"]) for g in small]
                            small = []
                        if found:
                            n["signs"] = found
                            i = "CDEFGAB".index(letter) + 7 * octave
                            for k, j in (("up", i + 1), ("down", i - 1)):
                                if k in alter:
                                    n[k] = abs(12 * (j // 7 + 1) + STEP["CDEFGAB"[j % 7]] + alter[k] - n["midi"])
                        if any(t.get("type") == "stop" for t in e.findall("tie")):
                            n["tie"] = True
                        for ly in e.findall("lyric"):
                            if ly.get("number", "1") == verse and ly.findtext("text"):
                                n["lyric"] = "~".join(  # some editions print a dash in front of a syllable
                                    t.text.strip().lstrip("–—- \u00a0") for t in ly.findall("text") if t.text)
                                n["join"] = ly.findtext("syllabic") in ("begin", "middle")
                        if e.find("notations/articulations/breath-mark") is not None:
                            n["breath"] = True
                        notes.append(n)
                    if e.find("chord") is None:
                        q += d
                high = max(high, q)
            if small and notes:
                notes[-1]["after"] = [g["midi"] for g in small]
            high = round(high * 40320) / 40320  # triplets do not add up to whole quarters in floating point
            if p.get("id") == pid and high > bar:
                info["measures"].append((bar, high - bar, sign))
                name = m.get("number") or str(len(info["measures"]))
                often[name] += 1  # the second bar 12, as in a second ending, is 12b
                info["numbers"].append(name + (chr(96 + often[name]) if often[name] > 1 else ""))
            bar = high
    info["tempi"], info["marks"] = sorted(set(info["tempi"])), sorted(set(info["marks"]))
    info["holds"] = sorted(holds.items())
    info["end"] = bar
    return notes, info

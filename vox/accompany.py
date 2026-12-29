"""Instruments for the singers: parts of a score, played by MuseScore 4 with MuseSounds on the singers' clock.

They are played in one go and dry; the hall comes later, with the voices. A silent part goes along and carries the
clock: a rest for every half beat, each with a tempo of its own, and shorter ones where the time does not run evenly in
it, as before a wait.

$MUSESCORE is the command that starts MuseScore, "mscore" if it is not set. MuseScore needs a screen; where there
is none, let the command begin with xvfb-run -a. The MuseSounds instruments must be installed.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from pathlib import Path

import soundfile as sf
import soxr

from . import score

# number in MuseSampler (None: MuseScore takes what fits the name), name, pack, and where it sits, -100 left, 100 right
SOUND = {
    "V1": (91, "Violins 1", "Strings", -38), "V2": (92, "Violins 2", "Strings", 22),
    "VA": (93, "Violas", "Strings", 34), "VC": (94, "Violoncellos", "Strings", 12),
    "DB": (95, "Contrabasses", "Strings", -8), "violin": (103, "Violin 1 Solo", "Strings", -15),
    "viola": (105, "Viola Solo", "Strings", 10), "cello": (106, "Cello Solo", "Strings", 15),
    "flute": (118, "Flute 1", "Woodwinds", -8), "flute2": (119, "Flute 2", "Woodwinds", -4),
    "oboe": (124, "Oboe", "Woodwinds", -6), "englishhorn": (125, "English Horn", "Woodwinds", -2),
    "clarinet": (127, "Clarinet in Bb", "Woodwinds", 6), "bassclarinet": (128, "Bass Clarinet", "Woodwinds", 10),
    "bassoon": (133, "Bassoon", "Woodwinds", 8), "horn": (108, "Horn in F", "Brass", -20),
    "horns": (96, "Horns a6", "Brass", -20), "trumpet": (110, "Trumpet", "Brass", 25),
    "piano": (167, "Grand Piano", "Keys", 0), "harpsichord": (168, "Harpsichord", "Keys", 0),
    "epiano": (None, "Electric Piano", "Keys", 0), "harp": (165, "Harp", "Harp", -30),
    "timpani": (156, "Timpani", "Percussion", 30), "drum": (135, "Bass Drum", "Percussion", -10),
    "tambourine": (154, "Tambourine", "Percussion", 14)}
DRUM = {"drum": ("drum.bass-drum", 36, "F4"), "tambourine": ("drum.tambourine", 54, "F5")}  # sound, key, line
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
TYPES = {.5: "eighth", .25: "16th", .125: "32nd"}
JUMP = re.compile(r"\b(d\. ?[cs]\.|capo|segno|fine|coda)", re.I)


def _direction(kind: str, what: str = "", tempo: float = 0, staff: str = "", **more: str) -> ET.Element:
    d = ET.Element("direction", placement="above" if kind == "words" else "below")
    x = ET.SubElement(ET.SubElement(d, "direction-type"), kind, more)
    if kind == "words":
        x.text = what
    elif what:
        ET.SubElement(x, what)
    if staff:
        ET.SubElement(d, "staff").text = staff
    if tempo:
        ET.SubElement(d, "sound", tempo=f"{tempo:.4f}")
    return d


def _walk(part: ET.Element) -> Iterator[tuple[float, ET.Element, ET.Element]]:
    """Quarter, measure and element of every note and rest that moves the time on."""
    div, bar = 1, 0.0
    for m in part.findall("measure"):
        q = high = bar
        for e in list(m):
            if e.tag == "attributes":
                div = int(e.findtext("divisions") or div)
            elif e.tag in ("backup", "forward"):
                q += (1 if e.tag == "forward" else -1) * int(e.findtext("duration")) / div
            elif e.tag == "note" and e.find("chord") is None and e.find("grace") is None:
                yield q, m, e
                q += int(e.findtext("duration") or 0) / div
            high = max(high, q)
        bar = high


def _bare(part: ET.Element, dynamics: bool) -> None:
    """Without tempi, jumps, repeats and words, and without dynamics if there are others."""
    out = {"metronome", "segno", "coda"} | ({"dynamics"} if dynamics else set())
    for m in part.findall("measure"):
        for e in list(m):
            if e.tag in ("sound", "print", "harmony", "figured-bass") or e.tag == "direction" and (
                    out & {x.tag for x in e.iterfind("direction-type/*")}
                    or any(JUMP.search(x.text or "") for x in e.iter("words"))):
                m.remove(e)
            for x in [x for x in e if x.tag in ("sound", "lyric", "instrument", "repeat", "ending")]:
                e.remove(x)


def _shift(part: ET.Element, by: int) -> None:
    for x in part.iter("pitch"):
        midi = score.midi(x) + by
        name = NAMES[midi % 12]
        x[:] = []
        ET.SubElement(x, "step").text = name[0]
        if name[1:]:
            ET.SubElement(x, "alter").text = "1" if name[1] == "#" else "-1"
        ET.SubElement(x, "octave").text = str(midi // 12 - 1)
    for k in part.iter("key"):
        k[:] = []
        ET.SubElement(k, "fifths").text = "0"
    for n in part.iter("note"):
        for a in n.findall("accidental"):
            n.remove(a)


def _drum(part: ET.Element, player: str, line: str) -> None:
    for n in part.iter("note"):
        for old in n.findall("pitch") + n.findall("unpitched"):
            new = ET.Element("unpitched")
            ET.SubElement(new, "display-step").text, ET.SubElement(new, "display-octave").text = line[0], line[1]
            n[list(n).index(old)] = new
            after = max(k for k, x in enumerate(n) if x.tag in ("duration", "tie"))
            n.insert(after + 1, ET.Element("instrument", id=player))


def _pedal(part: ET.Element) -> None:
    """Changed in every bar, and with every beat on which the left hand brings another bass."""
    bass: dict[int, tuple] = {}  # by beat: the first note of the left hand, the lowest if there are several
    for i, (q, m, e) in enumerate(_walk(part)):
        if e.findtext("staff") == "2" and e.find("pitch") is not None:
            bass[int(q + 1e-6)] = min(bass.get(int(q + 1e-6), (q + 1,)), (q, score.midi(e.find("pitch")), i, m, e))
    last, kind = (None, None), "start"
    for _, low, _, m, e in (bass[b] for b in sorted(bass)):
        if last != (low, m):
            m.insert(list(m).index(e), _direction("pedal", staff="2", type=kind, line="yes"))
            last, kind = (low, m), "change"
    if bass:
        part.findall("measure")[-1].append(_direction("pedal", staff="2", type="stop", line="yes"))


def _conductor(first: ET.Element, bars: list[float], clock: score.Clock) -> ET.Element:
    """The silent part. first: another part, for its measures; bars: where they begin, and the end."""
    part = ET.Element("part")
    for i, (old, a, b) in enumerate(zip(first.findall("measure"), bars, bars[1:])):
        m = ET.SubElement(part, "measure", {k: v for k, v in old.attrib.items() if k != "width"})
        if not i:
            ET.SubElement(ET.SubElement(m, "attributes"), "divisions").text = "8"
        for time in old.findall("attributes/time")[:1]:
            ET.SubElement(m, "attributes").append(time)
        q, end = 0.0, b - a

        def even(d: float) -> bool:
            return abs(clock(a + q + d / 2) - (clock(a + q) + clock(a + q + d)) / 2) < 0.005

        while q < end - 1e-6:
            d = next((d for d in TYPES if d < end - q + 1e-6 and (d == min(TYPES) or even(d))), None)
            if d is None:
                raise ValueError(f"bar {old.get('number')} has {end:g} quarters, which cannot be counted")
            m.append(_direction("words", ".", 60 * d / (clock(a + q + d) - clock(a + q))))
            n = ET.SubElement(m, "note")
            ET.SubElement(n, "rest")
            ET.SubElement(n, "duration").text = str(int(8 * d))
            ET.SubElement(n, "voice").text = "1"
            ET.SubElement(n, "type").text = TYPES[d]
            q += d
    return part


def _prepare(source: Path, rows: list[dict], clock: score.Clock, by: int, loud: dict) -> ET.ElementTree:
    root = score.read(source)
    parts = {p.get("id"): p for p in root.findall("part")}
    new = ET.Element("score-partwise", version="4.0")
    heads = ET.SubElement(new, "part-list")
    for i, r in enumerate(rows):
        if r.get("as") not in SOUND:
            raise ValueError(f"no instrument {r.get('as')!r}; there are: {', '.join(SOUND)}")
        pid, player, title = f"P{i + 1}", f"P{i + 1}-I1", SOUND[r["as"]][1]
        head = ET.SubElement(heads, "score-part", id=pid)
        ET.SubElement(head, "part-name").text = title
        x = ET.SubElement(head, "score-instrument", id=player)
        ET.SubElement(x, "instrument-name").text = title
        if r is rows[-1]:
            _, info = score.musicxml(source, rows[0]["part"])
            p = _conductor(new.find("part"), [*info["bars"], info["end"]], clock)
        else:
            p, marks = copy.deepcopy(parts[score.find(root, r["part"])]), sorted(loud.get(r["part"], []))
            _bare(p, bool(marks))
            if r.get("pedal"):
                _pedal(p)
            for q, m, e in _walk(p) if marks else []:
                while marks and marks[0][0] < q + 1e-6:
                    m.insert(list(m).index(e), _direction("dynamics", marks.pop(0)[1]))
        if r["as"] in DRUM:
            sound, key, line = DRUM[r["as"]]
            ET.SubElement(x, "instrument-sound").text = sound
            x = ET.SubElement(head, "midi-instrument", id=player)
            ET.SubElement(x, "midi-channel").text, ET.SubElement(x, "midi-unpitched").text = "10", str(key + 1)
            _drum(p, player, line)
        elif by:
            _shift(p, by)
        p.set("id", pid)
        new.append(p)
    return ET.ElementTree(new)


def export(source: Path, out: Path) -> None:
    """What MuseScore makes of a score, by the ending of `out`: a sound file or another kind of score."""
    program = os.environ.get("MUSESCORE", "").strip() or "mscore"
    # A Windows executable path can contain spaces and backslashes. Try it whole before splitting a command.
    if exe := shutil.which(program):
        cmd = [exe]
    else:
        cmd = shlex.split(program)
        if not shutil.which(cmd[0]):
            raise FileNotFoundError(f"no {cmd[0]!r} here; let $MUSESCORE be the command that starts MuseScore 4")
    subprocess.run([*cmd, "--sound-profile", "MuseSounds", "-o", str(out.resolve()), str(source.resolve())], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not out.is_file() or not out.stat().st_size:
        raise RuntimeError(f"no export: {out}")


def _settings(source: Path, out: Path, rows: list[dict]) -> None:
    """Which sound every part has, how loud and where, and none of MuseScore's own reverberation."""
    with zipfile.ZipFile(source) as z:
        files = {n: z.read(n) for n in z.namelist() if not n.startswith("Thumbnails")}
    main = ET.fromstring(next(v for k, v in files.items() if k.endswith(".mscx") and "/" not in k)).find("Score")
    tracks = []
    for part, r in zip(main.findall("Part"), rows, strict=True):
        uid, title, pack, pan = SOUND[r["as"]]
        if uid is None:
            continue
        tracks.append({"partId": part.get("id"), "instrumentId": part.find("Instrument").get("id"), "in": {
            "resourceMeta": {"id": str(uid), "type": "muse_sampler_sound_pack", "vendor": "MuseSounds",
                             "hasNativeEditorSupport": False, "attributes": {
                                 "museUID": str(uid), "museName": title, "museVendorName": "Muse",
                                 "museCategory": f"Muse {pack}", "musePack": f"Muse {pack}"}}, "unitConfiguration": {}},
            "out": {"volumeDb": r.get("gain", 0), "balance": r.get("pan", pan) / 100, "fxChain": {},
                    "auxSends": [{"active": False, "signalAmount": 0}] * 2}})
    files["audiosettings.json"] = json.dumps(dict(activeSoundProfile="MuseSounds", aux=[], tracks=tracks,
                                                  master=dict(balance=0, fxChain={}, volumeDb=0))).encode()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)


def band(source: Path, out: Path, rows: list[dict], clock: score.Clock, by: int = 0,
         loud: dict[str, list[tuple[float, str]]] | None = None, cents: float = 0.0) -> None:
    """rows: part, its name in the score; as, a key of SOUND; gain in dB; pan; pedal=True, for a piano whose score does
    not say where. by: semitones; cents: what is left, for which they play slower and the sound is then run faster.
    loud: by part, (quarter, mark) in the place of the dynamics of the score."""
    rows = [*rows, {"as": "piano", "gain": -60}]  # the last one is silent
    faster = 2 ** (cents / 1200)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        xml, raw, ready, sound = (Path(tmp) / f"band.{k}" for k in ("musicxml", "raw.mscz", "mscz", "wav"))
        _prepare(source, rows, lambda q: faster * clock(q), by, loud or {}).write(
            xml, encoding="UTF-8", xml_declaration=True)
        export(xml, raw)
        _settings(raw, ready, rows)
        export(ready, sound)
        if cents:
            x, rate = sf.read(sound, always_2d=True)
            sf.write(sound, soxr.resample(x, faster * rate, rate, quality="VHQ"), rate, sf.info(sound).subtype)
        sound.replace(out)

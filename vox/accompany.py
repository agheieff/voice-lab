"""An accompaniment that follows the singer: a part with the clock of the song written into it as
tempo marks, played by MuseScore 4 with MuseSounds. follow() takes the part from a MusicXML score, section()
from notes.

$MUSESCORE is the command that starts MuseScore, "mscore" if it is not set. MuseScore needs a screen; where there
is none, let the command begin with xvfb-run -a. The MuseSounds instruments must be installed.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from .score import Clock

STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def follow(source: Path, out: Path, part: str, clock: Clock, transpose: int = 0, pedal: bool = True,
           loud: list[tuple[float, str]] | None = None) -> None:
    """Writes `out`: the part alone, a tempo per beat, and the pedal changed with the bass.

    loud: (quarter, mark) dynamics to play instead of the printed ones; hairpins stay.
    """
    tree = ET.parse(source)
    root = tree.getroot()
    keep = next(p.get("id") for p in root.iter("score-part") if p.findtext("part-name") == part)
    plist = root.find("part-list")
    for p in list(plist):
        if p.tag == "part-group" or p.get("id") not in (None, keep):
            plist.remove(p)
    for p in root.findall("part"):
        if p.get("id") != keep:
            root.remove(p)
    p = root.find("part")
    div, bar, down, bass = 1, 0.0, False, None
    marks = sorted(loud or [])
    for m in p.findall("measure"):
        for e in m.iter("attributes"):
            if e.find("divisions") is not None:
                div = int(e.findtext("divisions"))
        q, high, at, low = bar, bar, [], {}
        for i, e in enumerate(list(m)):
            if e.tag == "direction" and ((e.find("sound") is not None and e.find("sound").get("tempo")) or (
                    loud and e.find("direction-type/dynamics") is not None)):
                m.remove(e)
            elif e.tag in ("backup", "forward"):
                q += (1 if e.tag == "forward" else -1) * int(e.findtext("duration")) / div
            elif e.tag == "note":
                first = e.find("chord") is None
                if first and e.find("grace") is None and q >= high:
                    at.append((q, e))  # notes that move time on: tempo marks can stand before them
                if e.find("pitch") is not None and e.findtext("staff") == "2" and first:
                    x = e.find("pitch")
                    midi = 12 * (int(x.findtext("octave")) + 1) + STEP[x.findtext("step")] + \
                        int(float(x.findtext("alter") or 0))
                    low[q] = min(low.get(q, 999), midi)
                if first and e.find("grace") is None:
                    q += int(e.findtext("duration") or 0) / div
            high = max(high, q)
        beats = [(b, e) for b, e in at if abs(b - round(b)) < 1e-6 or b == bar]
        for k, (b, e) in enumerate(beats):
            end = beats[k + 1][0] if k + 1 < len(beats) else high
            i = list(m).index(e)
            d = ET.Element("direction", placement="above")
            t = ET.SubElement(ET.SubElement(d, "direction-type"), "words")
            t.text = "."
            ET.SubElement(d, "sound", tempo=f"{60 * (end - b) / (clock(end) - clock(b)):.3f}")
            m.insert(i, d)
            while marks and marks[0][0] < end - 1e-6:
                v = marks.pop(0)[1]
                d = ET.Element("direction", placement="below")
                ET.SubElement(ET.SubElement(ET.SubElement(d, "direction-type"), "dynamics"), v)
                ET.SubElement(d, "staff").text = "1"
                m.insert(i, d)
            here = [low[x] for x in sorted(low) if b <= x + 1e-6 and x < end]
            if pedal and here and (here[0] != bass or b == bar):
                bass = here[0]
                d = ET.Element("direction", placement="below")
                ET.SubElement(ET.SubElement(d, "direction-type"), "pedal", type="change" if down else "start",
                              line="yes")
                ET.SubElement(d, "staff").text = "2"
                m.insert(i, d)
                down = True
        bar = high
    if down:
        d = ET.SubElement(m, "direction")
        ET.SubElement(ET.SubElement(d, "direction-type"), "pedal", type="stop", line="yes")
        ET.SubElement(d, "staff").text = "2"
    if transpose:
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        for x in p.iter("pitch"):
            midi = 12 * (int(x.findtext("octave")) + 1) + STEP[x.findtext("step")] + \
                int(float(x.findtext("alter") or 0)) + transpose
            n = names[midi % 12]
            for c in list(x):
                x.remove(c)
            ET.SubElement(x, "step").text = n[0]
            if "#" in n:
                ET.SubElement(x, "alter").text = "1"
            ET.SubElement(x, "octave").text = str(midi // 12 - 1)
        for k in p.iter("key"):
            k.find("fifths").text = "0"
        for n in p.iter("note"):
            for a in n.findall("accidental"):
                n.remove(a)
    tree.write(out, encoding="UTF-8", xml_declaration=True)


def export(source: Path, out: Path, sounds: bool = True) -> None:
    """What MuseScore makes of a score, by the ending of `out`: a sound file or another kind of score."""
    cmd = [*shlex.split(os.environ.get("MUSESCORE", "mscore")), *(["--sound-profile", "MuseSounds"] if sounds else []),
           "-o", str(out.resolve()), str(source.resolve())]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not out.is_file() or not out.stat().st_size:
        raise RuntimeError(f"no export: {out}")


# MuseSampler's number, name, pack, MusicXML sound, clef
PATCH = {"V1": (91, "Violins 1", "Strings", "strings.group", "G2"),
         "V2": (92, "Violins 2", "Strings", "strings.group", "G2"),
         "VA": (93, "Violas", "Strings", "strings.group", "C3"),
         "VC": (94, "Violoncellos", "Strings", "strings.group", "F4"),
         "DB": (95, "Contrabasses", "Strings", "strings.group", "F4"),
         "HC": (168, "Harpsichord", "Keys", "keyboard.harpsichord", "G2")}
KIND = {4: ("whole", 0), 3: ("half", 1), 2: ("half", 0), 1.5: ("quarter", 1), 1: ("quarter", 0), .75: ("eighth", 1),
        .5: ("eighth", 0), .25: ("16th", 0)}


def _slurs(notes: tuple[dict, ...]) -> dict[int, str]:
    """Two quavers of a beat that move by step or third are taken in one bow."""
    out = {}
    for i, (a, b) in enumerate(zip(notes, notes[1:])):
        if not a.get("rest") and not b.get("rest") and a["dur"] == b["dur"] == .5 and a["q"] % 1 == 0 \
                and 0 < abs(a["midi"] - b["midi"]) < 5 and not (i and notes[i - 1].get("tie")):
            out[i], out[i + 1] = "start", "stop"
    return out


def section(name: str, notes: tuple[dict, ...], clock: Clock, out: Path, loud: list[tuple[float, str]], beats: int = 4,
            fifths: int = 0) -> None:
    """Notes q, dur, midi, name, alter, tie (to the next) or rest, as lily.relative gives them, to a WAV.

    notes that share q and have chord=True sound together. Ties run over the bar lines already.
    """
    uid, title, pack, sound, clef = PATCH[name]
    root = ET.Element("score-partwise", version="4.0")
    sp = ET.SubElement(ET.SubElement(root, "part-list"), "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = title
    ET.SubElement(ET.SubElement(sp, "score-instrument", id="I1"), "instrument-name").text = title
    ET.SubElement(sp[-1], "instrument-sound").text = sound
    part = ET.SubElement(root, "part", id="P1")
    marks, bow, bar, tied = sorted(loud), _slurs(notes), None, False
    starts = sorted({n["q"] for n in notes})
    until = {q: r for q, r in zip(starts, [*starts[1:], notes[-1]["q"] + notes[-1]["dur"]])}
    for i, n in enumerate(notes):
        left = [n["q"], n["dur"]]
        while left[1] > 1e-9:  # long rests are written bar by bar
            q = left[0]
            if bar is None or q >= bar + beats - 1e-9:
                bar = q
                m = ET.SubElement(part, "measure", number=str(int(q // beats) + 1))
                if q == 0:
                    a = ET.SubElement(m, "attributes")
                    ET.SubElement(a, "divisions").text = "4"
                    ET.SubElement(ET.SubElement(a, "key"), "fifths").text = str(fifths)
                    t = ET.SubElement(a, "time")
                    ET.SubElement(t, "beats").text, ET.SubElement(t, "beat-type").text = str(beats), "4"
                    c = ET.SubElement(a, "clef")
                    ET.SubElement(c, "sign").text, ET.SubElement(c, "line").text = clef
            d = min(left[1], bar + beats - q)
            end = q + d if n.get("rest") else until[n["q"]]
            if not n.get("chord"):
                e = ET.SubElement(m, "direction", placement="above")
                ET.SubElement(ET.SubElement(e, "direction-type"), "words").text = "."
                ET.SubElement(e, "sound", tempo=f"{60 * (end - q) / (clock(end) - clock(q)):.4f}")
                v = None
                while marks and marks[0][0] < q + 1e-6:
                    v = marks.pop(0)[1]
                if v:
                    e = ET.SubElement(m, "direction", placement="below")
                    ET.SubElement(ET.SubElement(ET.SubElement(e, "direction-type"), "dynamics"), v)
            e = ET.SubElement(m, "note")
            if n.get("chord"):
                ET.SubElement(e, "chord")
            if n.get("rest"):
                ET.SubElement(e, "rest", **({"measure": "yes"} if d == beats else {}))
            else:
                x = ET.SubElement(e, "pitch")
                ET.SubElement(x, "step").text = n["name"]
                if n["alter"]:
                    ET.SubElement(x, "alter").text = str(n["alter"])
                ET.SubElement(x, "octave").text = str((n["midi"] - n["alter"]) // 12 - 1)
            ET.SubElement(e, "duration").text = str(round(4 * d))
            ties = [k for k, on in (("stop", tied), ("start", n.get("tie"))) if on and not n.get("rest")]
            for k in ties:
                ET.SubElement(e, "tie", type=k)
            ET.SubElement(e, "voice").text = "1"
            if d in KIND and not (n.get("rest") and d == beats):
                ET.SubElement(e, "type").text = KIND[d][0]
                for _ in range(KIND[d][1]):
                    ET.SubElement(e, "dot")
            if ties or i in bow:
                k = ET.SubElement(e, "notations")
                for x in ties:
                    ET.SubElement(k, "tied", type=x)
                if i in bow:
                    ET.SubElement(k, "slur", type=bow[i], number="1")
            left = [q + d, left[1] - d]
        tied = bool(n.get("tie"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        xml, raw, ready = (Path(tmp) / f"{name}.{k}" for k in ("musicxml", "raw.mscz", "mscz"))
        ET.ElementTree(root).write(xml, encoding="UTF-8", xml_declaration=True)
        export(xml, raw)
        _patch(raw, ready, uid, title, pack)
        export(ready, out)


def _patch(source: Path, out: Path, uid: int, title: str, pack: str) -> None:
    """Fix the sound of the only part of a MuseScore file, without MuseScore's own reverb."""
    with zipfile.ZipFile(source) as z:
        files = {n: z.read(n) for n in z.namelist() if not n.startswith("Thumbnails")}
    score = ET.fromstring(next(v for k, v in files.items() if k.endswith(".mscx") and "/" not in k)).find("Score")
    part = score.find("Part")
    meta = {"id": str(uid), "type": "muse_sampler_sound_pack", "vendor": "MuseSounds", "hasNativeEditorSupport": False,
            "attributes": {"museUID": str(uid), "museName": title, "museVendorName": "Muse",
                           "museCategory": f"Muse {pack}",
                           "musePack": f"Muse {pack}"}}
    dry = [{"active": False, "signalAmount": 0}] * 2
    files["audiosettings.json"] = json.dumps({
        "activeSoundProfile": "MuseSounds", "aux": [], "master": {"balance": 0, "fxChain": {}, "volumeDb": 0},
        "tracks": [{"partId": part.get("id"), "instrumentId": part.find("Instrument").get("id"),
                    "in": {"resourceMeta": meta, "unitConfiguration": {}},
                    "out": {"volumeDb": 0, "balance": 0, "fxChain": {}, "auxSends": dry}}]}).encode()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)

"""A whole piece: what piece.json says reaches the singers, the players and the mix. No models, no MuseScore."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vox import accompany, phones, room, score, sing, stage, timing
from vox.audio import SR
from vox.paths import MODELS

SONGS = Path(__file__).resolve().parents[1] / "songs"
PIECES = sorted(f.parent.name for f in SONGS.glob("*/piece.json"))


def bar(n: int, *notes: str, more: str = "") -> str:
    """Quarters, each as pitch, or pitch and syllable: "C5 la"."""
    head = "<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
    rows = ""
    for x in notes:
        name, _, word = x.partition(" ")
        rows += (f"<note><pitch><step>{name[0]}</step><octave>{name[1]}</octave></pitch><duration>4</duration><voice>1"
                 "</voice>" + (f"<lyric><syllabic>single</syllabic><text>{word}</text></lyric>" if word else "")
                 + "</note>")
    return f'<measure number="{n}">{head if n == 1 else ""}{more}{rows}</measure>'


def folder(path: Path, want: dict, sounds: dict | None = None, **parts: str) -> Path:
    path.mkdir(exist_ok=True)
    names = "".join(f'<score-part id="{k}"><part-name>{k}</part-name></score-part>' for k in parts)
    (path / "score.musicxml").write_text(f"<score-partwise><part-list>{names}</part-list>" + "".join(
        f'<part id="{k}">{v}</part>' for k, v in parts.items()) + "</score-partwise>", "utf-8")
    (path / "piece.json").write_text(json.dumps(want), "utf-8")
    (path / "sounds.json").write_text(json.dumps(sounds or {}), "utf-8")
    return path


LA = [f"{p} la" for p in ("C5", "D5", "E5", "F5")]
TWO = {k: "".join(bar(n, *LA) for n in (1, 2, 3, 4)) for k in ("High", "Low")}


@pytest.mark.parametrize("name", PIECES)
def test_the_pieces_here_can_be_sung(name: str) -> None:
    p = stage.Piece(SONGS / name)
    assert {r["part"] for _, r, _ in p.crew()} == set(p.parts)
    for part in score.parts(score.read(p.sung)).values():
        assert score.musicxml(p.sung, part)[1]["measures"][-1][:2] == p.map.bars[-1][:2]
    for part in p.parts:
        s = p.song(part)
        assert all(x in phones.ID for y in s.syllables for x in y.ph) and s.length <= p.clock()(p.end) + 1e-6
    for r in p.want.get("band", []):
        assert r["as"] in accompany.SOUND and r["part"] in p.all.values()


def test_a_piece_with_only_singers_is_enough(tmp_path: Path) -> None:
    p = stage.Piece(folder(tmp_path / "p", {"singers": [{"part": "High", "voices": ["IT-Soprano-1"]}]}, **TWO))
    assert p.clock()(8) == pytest.approx(8 * 60 / 72) and len(p.song("High").syllables) == 16
    st = p.style(p.want["singers"][0], 0, takes=1)
    assert st.voice == {"IT-Soprano-1": 1.0} and st.rubato == 0.5 and st.takes == 1
    p.want = {}
    with pytest.raises(ValueError, match="singers"):
        p.crew()


def test_the_clock_has_steps_and_waits_and_a_pitch(tmp_path: Path) -> None:
    p = stage.Piece(folder(tmp_path / "p", dict(tempo=[["1", 60], ["2", 120], ["3", 60, "step"]], waits={"3": 0.5}),
                           **TWO))
    c = p.clock()
    assert c(4) == pytest.approx(4 * np.log(2), abs=0.03) and c.end(8) - c(4) == pytest.approx(2, abs=0.01)
    assert c(8) - c.end(8) == pytest.approx(0.5) and c(12) - c(8) == pytest.approx(4)
    table = score.timetable(c, p.end, {"High": score.placed(p.song("High"))}, lead=1.0)
    q, s = np.array(table["clock"]).T
    assert (np.diff(s) > 0).all() and (q == 8).sum() == 2 and s[0] == 1 and q[-1] == 16
    assert len(table["sung"]["High"]) == 16 and table["sung"]["High"][8][:2] == (8, pytest.approx(1 + c(8), abs=1e-3))


def test_everything_said_of_a_part_is_heard(tmp_path: Path) -> None:
    want = dict(breaths={"High": ["2:3"], "*": []}, loud={"High": [["1", "p"], ["3", "f"]], "*": [["1", "ff"]]},
                lean=[["2", 0.5]], tech={"High": [["2", "breathy falsetto"], ["3", ""]]}, lang={"High": "it"}, pitch=-2)
    sounds = {"la": "l ɛ", "Low": " | ".join(["l a , l a"] * 8)}
    p = stage.Piece(folder(tmp_path / "p", want, sounds, **TWO))
    s, low = p.song("High"), p.song("Low")
    assert [i for i, y in enumerate(s.syllables) if y.breath] == [5] and not any(y.breath for y in low.syllables)
    assert s.syllables[0].level < s.syllables[8].level < low.syllables[0].level
    assert [y.tech for y in s.syllables[3:9:4]] == [0, 6] and s.syllables[8].tech == 0 and s.syllables[4].lean[0] > 0
    assert s.syllables[0].ph == ["l", "ɛ"] and low.syllables[0].ph == ["l", "a"] and s.syllables[0].notes[0][1] == 70
    assert (s.lang, low.lang) == ("it", "la") and [y.word for y in low.syllables[:4]] == [0, 0, 1, 1]
    for key, bad, why in (("tech", [["1", "yodel"]], "yodel"), ("loud", [["9", "f"]], "no bar '9'"),
                          ("sounds", {}, "syllables"), ("lang", "tlh", "tlh")):
        with pytest.raises((ValueError, KeyError), match=why):
            p = stage.Piece(folder(tmp_path / "p", {key: bad} if key != "sounds" else {},
                                   {"High": "l a"} if key == "sounds" else {}, **TWO))
            p.song("High")
    for bad in ({"wait": {"2": 1}}, {"singers": [{"part": "High", "voice": ["a"]}]}, {"band": [{"is": "piano"}]}):
        with pytest.raises(ValueError, match="no key of"):
            stage.Piece(folder(tmp_path / "p", bad, **TWO))


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_a_technique_reaches_the_plan(tmp_path: Path) -> None:
    p = stage.Piece(folder(tmp_path / "p", dict(tech=[["2", "breathy"], ["3", ""]], breaths=[]), **TWO))
    rec = sing.plan(p.song("High"), *timing.load("time2"), sing.Style(voice={"IT-Bass-1": 1.0}))
    assert {(w // 4 == 1, t) for w, t in zip(rec["word"], rec["tech"]) if w >= 0} == {(True, 4), (False, 0)}


def test_two_rows_for_a_part_and_unknown_names(tmp_path: Path) -> None:
    row = dict(part="High", voices=["IT-Soprano-1", {"IT-Soprano-1": 1, "DE-Soprano-1": 2}])
    p = stage.Piece(folder(tmp_path / "p", dict(singers=[row, row | dict(tag=" solo")]), **TWO))
    assert [n for n, *_ in p.crew()] == ["High-1", "High-2", "High solo-1", "High solo-2"]
    st = p.style(row, 1)
    assert (st.rubato, st.vibrato, st.seed, st.voice) == (0.0, 0.35, 38, {"IT-Soprano-1": 1, "DE-Soprano-1": 2})
    p.want["singers"] = [row, row]
    with pytest.raises(ValueError, match="tag"):
        p.crew()
    with pytest.raises(FileNotFoundError, match="score.musicxml"):
        stage.Piece(tmp_path)


def test_the_mix_has_places_levels_silences_and_a_clock(tmp_path: Path) -> None:
    want = dict(tempo=[["1", 120]], hall="chamber", band=[{"part": "Low", "as": "piano"}], singers=[
        dict(part="High", voices=["a"], at=[-2.0, 2.5], only=[["1", "2"]]),
        dict(part="Low", voices=["b"], at=[2.0, 2.5])])
    d = folder(tmp_path / "p", want, **TWO)
    n = int((stage.LEAD + 8 + stage.TAIL) * SR)
    (d / "stems").mkdir()

    def noise(hz: float) -> np.ndarray:
        """A band of it, 400 Hz wide: a single tone can vanish between the walls."""
        x = np.fft.rfft(np.random.default_rng(1).normal(size=n))
        x[np.abs(np.fft.rfftfreq(n, 1 / SR) - hz) > 200] = 0
        x = np.fft.irfft(x, n)
        return x / x.std()

    def heard(hz: float) -> np.ndarray:
        """Its loudness in dB, left and right, in every second."""
        x, _ = sf.read(d / "mix.wav")
        near = np.abs(np.fft.rfftfreq(SR, 1 / SR) - hz) < 190
        power = [np.abs(np.fft.rfft(x[i:i + SR], axis=0)[near]) ** 2 for i in range(0, len(x) - SR, SR)]
        return 10 * np.log10(np.array(power).sum(1) / SR ** 2 + 1e-12)

    for name, hz, level in (("High-1", 600, 0.2), ("Low-1", 1100, 0.004)):
        sf.write(d / f"stems/{name}.wav", level * noise(hz), SR, subtype="FLOAT")
    stage.mix(stage.Piece(d))  # without band.wav
    high, low = heard(600), heard(1100)
    assert high[1, 0] > high[1, 1] + 3 and low[1, 1] > low[1, 0] + 3  # to the left and to the right
    assert abs(high[1].max() - low[1].max()) < 4  # sung 34 dB apart, mixed alike
    assert high[1].max() > high[6].max() + 20  # silent after the first bar
    assert room.loudness(sf.read(d / "mix.wav")[0].T) == pytest.approx(-18, abs=0.3)
    table = json.loads((d / "mix.clock.json").read_text())
    assert len(table["sung"]["High"]) == 4 and len(table["sung"]["Low"]) == 16 and table["clock"][0] == [0, stage.LEAD]
    before = heard(2000)[2].max()
    sf.write(d / "band.wav", 0.2 * noise(2000), SR)
    stage.mix(stage.Piece(d))
    assert before + 20 < heard(2000)[2].max() < heard(1100)[2].max()  # and the instruments below the voices


def test_peaks_are_turned_down_so_that_the_rest_can_be_loud() -> None:
    t = np.arange(6 * SR) / SR
    x = np.stack([0.05 * np.sin(2 * np.pi * 300 * t)] * 2)
    x[:, 3 * SR: 3 * SR + 400] *= 16
    y, down = room.tame(room.finish(x, -18), -18)
    assert room.loudness(y) == pytest.approx(-18, abs=0.15) and np.abs(y).max() <= 10 ** (-1 / 20) + 1e-9
    assert (down < 0.98).mean() * 6 < 0.2 and down.max() <= 1


def test_the_silent_part_counts_as_the_singers_do(tmp_path: Path) -> None:
    want = dict(tempo=[["1", 60], ["4", 100]], waits={"3": 0.4}, band=[{"part": "Low", "as": "V1"}], pitch=1,
                loud={"Low": [["2:2", "pp"]]})
    more = "<direction><direction-type><dynamics><f/></dynamics></direction-type><sound tempo='300'/></direction>" \
           "<direction><direction-type><words>D.C. al Fine</words></direction-type></direction>"
    p = stage.Piece(folder(tmp_path / "p", want, High=TWO["High"], Low=bar(1, *LA, more=more) + "".join(
        bar(n, *LA) for n in (2, 3, 4))))
    rows = [*want["band"], {"as": "piano"}]
    root = accompany._prepare(p.sung, rows, p.clock(), 1, {"Low": [(p.at("2:2"), "pp")]}).getroot()
    low, clock = root.findall("part")
    q = t = 0.0
    for m in clock.findall("measure"):
        for d, n in zip(m.findall("direction"), m.findall("note"), strict=True):
            long = int(n.findtext("duration")) / 8
            q, t = q + long, t + 60 * long / float(d.find("sound").get("tempo"))
            assert t == pytest.approx(p.clock()(q), abs=2e-3)
    assert q == 16 and low.find(".//lyric") is None and low.find(".//sound") is None and low.find(".//words") is None
    assert [d.tag for d in low.iterfind(".//dynamics/*")] == ["pp"]
    assert score.midi(low.find(".//pitch")) == 73 and low.findtext(".//key/fifths", "0") == "0"
    marks = low.findall("measure")[1]
    assert [x.tag for x in marks][:3] == ["note", "direction", "note"]


def test_the_pedal_changes_with_the_bass() -> None:
    def note(name: str, staff: int) -> str:
        return (f"<note><pitch><step>{name}</step><octave>2</octave></pitch><duration>1</duration>"
                f"<voice>{staff}</voice><staff>{staff}</staff></note>")

    part = ET.fromstring("<part>" + "".join(
        f"<measure><attributes><divisions>1</divisions></attributes>{note('G', 1) * 4}<backup><duration>4</duration>"
        f"</backup>{''.join(note(x, 2) for x in left)}</measure>" for left in ("CCDD", "DDDE")) + "</part>")
    accompany._pedal(part)
    seen = [[x.find(".//pedal").get("type") if x.tag == "direction" else x.findtext("pitch/step") for x in m
             if x.tag == "direction" or x.findtext("staff") == "2"] for m in part]
    assert seen == [["start", "C", "C", "change", "D", "D"], ["change", "D", "D", "D", "change", "E", "stop"]]


@pytest.mark.parametrize("wrapper", [False, True])
def test_musescore_executable_or_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrapper: bool) -> None:
    exe = str(tmp_path / "Music Editor.exe")
    source, out = tmp_path / "a score.musicxml", tmp_path / "a score.wav"
    command = ["wrapper", "-a", "two words"] if wrapper else [exe]
    monkeypatch.setenv("MUSESCORE", 'wrapper -a "two words"' if wrapper else exe)
    monkeypatch.setattr(accompany.shutil, "which", lambda name: name if name == command[0] else None)

    def run(args: list[str], **kwargs) -> None:
        assert args == [*command, "--sound-profile", "MuseSounds", "-o", str(out.resolve()), str(source.resolve())]
        out.write_bytes(b"export")

    monkeypatch.setattr(accompany.subprocess, "run", run)
    accompany.export(source, out)


def test_without_musescore_the_voices_sing_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setenv("MUSESCORE", "no-such-musescore --quiet")
    want = dict(band=[{"part": "Low", "as": "piano"}], singers=[dict(part="High", voices=["a"])])
    d = folder(tmp_path / "p", want, **TWO)
    with pytest.raises(FileNotFoundError, match="MUSESCORE"):
        stage.band(stage.Piece(d))
    (d / "stems").mkdir()
    sf.write(d / "stems/High-1.wav", 0.1 * np.sin(np.arange(3 * SR) / 9), SR, subtype="FLOAT")
    stage.mix(stage.Piece(d))
    assert "alone" in capsys.readouterr().out and (d / "mix.wav").exists() and not (d / "band.wav").exists()

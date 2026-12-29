"""A whole piece: what piece.json says reaches the singers, the players and the mix. No models, no MuseScore."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vox import accompany, manner, phones, room, score, sing, stage, stress, timing
from vox import take as vox_take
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
    want = dict(breaths={"High": ["2:3"], "*": False}, loud={"High": [["1", "p"], ["3", "f"]], "*": [["1", "ff"]]},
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
    assert high[1, 0] > high[1, 1] + 2 and low[1, 1] > low[1, 0] + 2  # to the left and to the right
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


def test_a_note_is_asked_for_something_by_its_place(tmp_path: Path) -> None:
    row, more = dict(part="High", voices=["a"]), "".join(bar(n, "C5 la", "D5", "E5 la", "F5 la") for n in (1, 2, 3, 4))
    want = dict(notes={"High": [["2:3", {"vibrato": 0, "late": 60}], ["2", "3", {"school": "early", "before": 0}],
                                ["2:2", "2:4", {"vibrato": 40}], ["2:3", {"late": 90}]], "*": [["1", {"long": 0.5}]]})
    p = stage.Piece(folder(tmp_path / "p", want | dict(singers=[row]), High=more, Low=more))
    t = p.hand(row)["take"]
    early = dict(like="early")
    assert t.notes == [dict(n=5, school=early, before=0), dict(n=6, school=early, vibrato=dict(width=40)),
                       dict(n=7, school=early, before=0, vibrato=0, late=90), dict(n=8, school=early, before=0)]
    assert p.hand(dict(part="Low", voices=["a"]))["take"].notes == [dict(n=1, long=0.5)]
    (p.dir / "own.json").write_text(json.dumps(dict(detail=1, notes=[dict(n=7, late=5, tune=3), dict(n=9, tune=4)])))
    t = p.hand(row | dict(take="own.json", notes=[["2:3", {"vibrato": 9}]]))["take"]
    assert t.own(7) == dict(n=7, school=early, before=0, vibrato=dict(width=9), late=90, tune=3) and t.detail == 1
    assert t.own(9) == dict(n=9, tune=4) and [p.named(q) for q in (0, 4.5, 15)] == ["1:1", "2:1.5", "4:4"]


@pytest.mark.parametrize("wish, word", [
    (["2:2.5", {"tune": 3}], "High, 2:2.5: no note begins there; the nearest begin at 2:2 and 2:3"),
    (["2:3.2", "2:3.8", {}], "no note begins before 2:3.8"), (["9", {}], "no bar '9'"), (["1", {"n": 3}], "says which"),
    (["1", {"tone": 3}], "High, 1:1: there is no 'tone'"), ([{"tune": 3}], "neither"), (["1", {"long": 0}], "above 0")])
def test_a_wish_for_a_place_without_a_note_is_an_error(tmp_path: Path, wish: list, word: str) -> None:
    p = stage.Piece(folder(tmp_path / "p", dict(notes=dict(High=[wish])), **TWO))
    with pytest.raises(ValueError, match=word):
        p.hand(dict(part="High", voices=["a"]))


def test_two_voices_on_a_staff_are_asked_for_different_things(tmp_path: Path) -> None:
    def both(n: int) -> str:
        low = bar(n, *(f"{p} lu" for p in ("C4", "D4", "E4", "F4"))).replace("<voice>1", "<voice>2")
        return bar(n, *LA).replace("</measure>", "<backup><duration>16</duration></backup>" + low[low.index("<note>"):])

    rows = [dict(part="SA", voices=["a"]), dict(part="SA", xml_voice=2, voices=["b"], notes=[["4:4", {"tune": 5}]])]
    want = dict(singers=rows, breaths={"SA": ["3"], "SA-v2": ["2"]}, recit={"SA-v2": 1}, lang={"SA": "la", "*": "it"},
                notes={"SA-v2": [["2:3", {"vibrato": 0}]], "*": [["1", {"long": 0.5}]]})
    p = stage.Piece(folder(tmp_path / "p", want, SA="".join(map(both, (1, 2, 3, 4)))))
    high, low = p.song("SA"), p.song("SA", xml_voice=2)
    assert [[i for i, y in enumerate(s.syllables[:-1]) if y.breath] for s in (high, low)] == [[7], [3]]
    assert [{y.spoken for y in s.syllables} for s in (high, low)] == [{False}, {True}]
    asked = [p.hand(r)["take"].notes for r in rows]
    assert asked == [[dict(n=1, long=0.5)], [dict(n=7, vibrato=0), dict(n=16, tune=5)]]
    with pytest.raises(ValueError, match="notes, SA-v2, 1:1: there is no 'tone'"):
        p.hand(rows[1] | dict(notes=[["1", {"tone": 3}]]))
    with pytest.raises(ValueError, match="no words .* voice 3"):
        p.song("SA", xml_voice=3)


def test_a_singer_may_have_a_take_and_somebodys_habits(tmp_path: Path) -> None:
    (tmp_path / "wish.json").write_text('{"notes": [{"n": 2, "vibrato": 0}]}', "utf-8")
    kinds, facts = len(manner.COLUMNS), len(manner.FACTS)
    manner.Habit("anna", way=np.zeros((1 + facts, kinds)), varies=np.zeros(kinds), left=np.zeros((0, kinds)),
                 seen=np.zeros((0, facts))).save(tmp_path / "anna.json")
    d = folder(tmp_path, dict(singers=[dict(part="High", voices=["a"], take="wish.json", habits="anna.json:1.5"),
                                       dict(part="Low", voices=["a"])]), **TWO)
    asked = {}

    class Fake:
        def unknown(self, st: sing.Style) -> str:
            return ""

        def sing(self, song: score.Song, st: sing.Style, *_, take=None, habit=None, tell=False) -> tuple:
            asked[len(asked)] = (take, habit)
            plan = dict.fromkeys(stage.PLAN, np.zeros(3))
            return np.zeros(300), plan | (dict(take=vox_take.Take(notes=[{"n": 1, "note": "C5"}])) if tell else {})

    o = argparse.Namespace(only=[], fresh=True, takes=1, tries=1, again=0, write_takes=True)
    stage.sing(stage.Piece(d), Fake, o)
    assert asked[0][0].notes == [{"n": 2, "vibrato": 0}] and asked[0][1].amount == 1.5 and asked[1] == (None, None)
    assert vox_take.load(d / "stems/High-1.json").notes[0]["note"] == "C5"


def test_nobody_sings_half_a_minute_on_one_breath(tmp_path: Path, capsys) -> None:
    """Even if piece.json has no breaths, or too few; only false means none at all."""
    text = [f"{p} pax{',' * (k % 2)}" for k, p in enumerate(("C5", "D5", "E5", "F5"))]
    high = {"High": "".join(bar(n, *text) for n in range(1, 9))}  # 32 s

    def sung(want: dict, added: bool = False) -> list[float]:
        p = stage.Piece(folder(tmp_path / "p", dict(tempo=[["1", 60]], **want), **high))
        s, begin, out = p.song("High").syllables, 0.0, []
        for y in s:
            if y.breath or y is s[-1]:
                out, begin = [*out, y.end - begin], y.end
        stage.look(p)
        told = capsys.readouterr().out
        assert f"longest on one breath: {max(out):.1f} s" in told
        assert ("breaths were added before" in told) == added
        return out

    assert max(sung(dict(breaths={"*": []}), added=True)) < score.MOST and max(sung({})) < score.MOST
    assert sung(dict(breaths={"High": False})) == pytest.approx([32])
    by_hand = sung(dict(breaths={"High": ["4"]}), added=True)  # 12 s, which stay, and 20
    assert by_hand[0] == pytest.approx(12) and max(by_hand[1:]) < score.MOST
    assert max(sung(dict(ease=25))) < score.MOST  # whatever is asked for


def test_unasked_a_singer_breathes_every_twelve_seconds_or_so(tmp_path: Path) -> None:
    high = {"High": "".join(bar(n, *(f"{p} pax" for p in ("C5", "D5", "E5", "F5"))) for n in range(1, 13))}  # 48 s

    def breaths(**want: float) -> int:
        p = stage.Piece(folder(tmp_path / "p", dict(tempo=[["1", 60]], **want), **high))
        return sum(y.breath for y in p.song("High").syllables[:-1])

    assert 3 <= breaths() == breaths(ease=12) < breaths(ease=7)


def test_a_run_without_a_word_to_breathe_after_stays_whole(tmp_path: Path) -> None:
    run = {"High": bar(1, "C5 pax", "D5 pax", "E5", "F5") + "".join(bar(n, "C5", "D5", "E5", "F5") for n in (2, 3, 4))}
    p = stage.Piece(folder(tmp_path / "p", dict(tempo=[["1", 60]], breaths={"*": []}), **run))
    assert not any(y.breath for y in p.song("High").syllables[:-1])


def tone(level: float, hz: float, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return 10 ** (level / 20) * 0.1 * np.sin(2 * np.pi * hz * t)


def strength(y: np.ndarray, hz: float) -> float:
    """dB of what lies within 100 Hz of it."""
    x = np.abs(np.fft.rfft(y)) ** 2
    return float(10 * np.log10(x[np.abs(np.fft.rfftfreq(len(y), 1 / SR) - hz) < 100].sum()))


def test_a_soft_part_is_softer_in_the_mix(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rows = [dict(part="High", voices=["a"]), dict(part="Low", voices=["b"])]

    def apart(loud: dict, **more) -> float:
        """dB by which Low is softer than High; the stems are as loud as the dynamics say, or all alike."""
        d = folder(tmp_path / "p", dict(tempo=60, hall="dry", loud=loud, singers=[rows[0], rows[1] | more]), **TWO)
        (d / "stems").mkdir(exist_ok=True)
        p = stage.Piece(d)
        for part, hz in (("High", 700), ("Low", 2500)):
            sf.write(d / f"stems/{part}-1.wav", tone(p.song(part).syllables[0].level, hz, 18.4), SR, subtype="FLOAT")
        stage.mix(p)
        y = sf.read(d / "mix.wav")[0].mean(1)
        return strength(y, 700) - strength(y, 2500)

    alike = apart({})
    assert "dynamics" not in capsys.readouterr().out
    assert apart({"*": [["1", "f"]]}) == pytest.approx(alike, abs=0.01)
    assert apart({"High": [["1", "f"]], "Low": [["1", "pp"]]}) == pytest.approx(alike + 12.5, abs=0.1)
    assert "High +3.0, Low -9.5" in capsys.readouterr().out
    # a bar that lies far below the rest is not what one hears as the loudness of the whole
    assert stage._more([(4.0, 3.0), (4.0, -12.5)]) == pytest.approx(3.0) and stage._more([(1.0, 0.0), (2, 0)]) == 0
    late = {"High": [["1", "f"]], "Low": [["1", "pp"], ["3", "f"]]}
    assert apart(late, only=[["3", "end"]]) == pytest.approx(apart({}, only=[["3", "end"]]), abs=0.1)


def test_a_rest_or_a_breath_inside_a_syllable_is_silent(tmp_path: Path) -> None:
    rest = "<note><rest/><duration>4</duration><voice>1</voice></note>"
    one = bar(1, "C5 ma", "D5", "E5", "F5").replace("<note><pitch><step>D", rest + "<note><pitch><step>D", 1)
    one = one[:one.rindex("<note>")] + "</measure>"
    two = bar(2, "C5 men", "D5", "E5", "F5 la")
    want = dict(tempo=60, breaths=["2:3"], loud=[["1:3", "f"]])
    s = stage.Piece(folder(tmp_path / "p", want, High=one + two)).song("High")
    assert [(y.ph, y.at, y.end, y.breath, y.again) for y in s.syllables] == [
        (["m", "a"], [0], 1, False, False), (["a"], [2, 3], 4, False, True), (["m", "ɛ"], [4, 5], 6, True, False),
        (["ɛ", "n"], [6], 7, False, True), (["l", "a"], [7], 8, False, False)]
    assert s.syllables[0].level == 0 < s.syllables[1].level and s.words == ["ma", "men", "la"]
    tied = one.replace("<step>E</step><octave>5</octave></pitch><duration>4</duration>",
                       "<step>D</step><octave>5</octave></pitch><duration>4</duration><tie type='stop'/>")
    p = stage.Piece(folder(tmp_path / "p", dict(tempo=60, breaths=["1:4"]), High=tied + two))
    assert [y.at for y in p.song("High").syllables[:2]] == [[0], [2]]  # nobody breathes inside a tied note


def test_a_rest_inside_a_syllable_counts_as_a_breath() -> None:
    def added(rest: float) -> list[float]:
        """Where 18 s get breaths that nobody has written; the first word has 11 of them."""
        notes = [dict(q=0, dur=8, midi=60, lyric="pax"), dict(q=8 + rest, dur=3 - rest, midi=62),
                 dict(q=11, dur=7, midi=60, lyric="pax")]
        score.breathe(notes, score.Clock([(0, 60)]))
        return [n["q"] + n["dur"] for n in notes if n.get("breath")]

    assert added(0) == [11] and added(1) == []


def test_a_vowel_that_goes_on_after_a_breath_does_not_take_the_accent() -> None:
    c = score.Clock([(0, 60)])
    text = [("A", 1), ("", 1), ("men", 0), ("do", 1), ("mi", 1), ("ne", 0)]
    notes = [dict(q=q, dur=1, midi=60 + q) | (dict(lyric=x, join=bool(j)) if x else {})
             for q, (x, j) in enumerate(text)]
    notes[0]["breath"] = True
    whole = [n for n in notes if n.get("lyric")]
    many = stress.syllables(score.build(notes, "la", c))
    few = stress.syllables(score.build(whole, "la", c))
    assert many == [few[0], *few] and few == [1, 0, 1, 0, 0]


def test_the_voices_of_a_choir_have_seeds_of_their_own(tmp_path: Path) -> None:
    row = dict(part="High", voices=["a", "b", "c"], seed=5)
    p = stage.Piece(folder(tmp_path / "p", dict(singers=[row]), **TWO))
    assert [p.style(row, k).seed for k in range(3)] == [5, 42, 79]
    for style in (dict(seed=7), dict(seed=7, loose=20)):
        assert [p.style(row | dict(style=style), k).seed for k in range(3)] == [7, 44, 81]
    p.want["style"] = dict(seed=9)
    assert [p.style(row, k).seed for k in range(3)] == [9, 46, 83]


def test_the_players_wait_as_long_before_the_first_bar_as_the_voices(tmp_path: Path) -> None:
    want = dict(tempo=60, hall="dry", singers=[dict(part="High", voices=["a"])], band=[{"part": "Low", "as": "piano"}])

    def early(**more) -> float:
        """Seconds by which the first sound of the band comes before that of the voice."""
        d = folder(tmp_path / "p", want | more, **TWO)
        (d / "stems").mkdir(exist_ok=True)
        p = stage.Piece(d)
        sf.write(d / "stems/High-1.wav", np.append(np.zeros(round((stage.LEAD + p.clock()(0)) * SR)), tone(0, 700, 16)),
                 SR, subtype="FLOAT")
        sf.write(d / "band.wav", tone(0, 2500, 16), SR)  # MuseScore begins with the first bar
        stage.mix(p)
        y, first = sf.read(d / "mix.wav")[0].mean(1), []
        for hz in (700, 2500):
            x = np.fft.rfft(y)
            x[np.abs(np.fft.rfftfreq(len(y), 1 / SR) - hz) > 300] = 0
            x = np.abs(np.fft.irfft(x, len(y)))
            first.append(np.argmax(x > 0.4 * x.max()) / SR)
        return first[0] - first[1]

    assert early() == pytest.approx(0.035, abs=0.01)
    assert early(waits={"1": 2.0}) == pytest.approx(0.035, abs=0.01)
    assert early(timing=dict(plan={"by hand": [{"before": 1, "breath": 0.5}]})) == pytest.approx(0.035, abs=0.01)


@pytest.mark.parametrize("key, said", [
    ("lean", [["1", 1]]), ("tech", [["1", "falsetto"]]), ("breaths", ["1:2"]), ("lang", "it"), ("recit", 1),
    ("notes", [["1", {"vibrato": 0}]]), ("loud", [["1", "ff"]])])
def test_a_misspelt_part_is_an_error(tmp_path: Path, key: str, said: object) -> None:
    with pytest.raises(ValueError, match=f"no part of the score in {key} 'Hihg'; there are: High, Low"):
        stage.Piece(folder(tmp_path / "p", {key: {"Hihg": said}}, **TWO))
    for part in ("High", "Low", "*"):
        stage.Piece(folder(tmp_path / "p", {key: {part: said}}, **TWO))


def test_a_part_may_be_called_by_its_id_everywhere(tmp_path: Path) -> None:
    for row, table in (("High", "Soprano"), ("Soprano", "High"), ("High", "High")):
        want = dict(singers=[dict(part=row, voices=["a"])], lang={table: "it"}, loud={table: [["1", "ff"]]},
                    band=[{"part": "Low", "as": "piano"}])
        d = folder(tmp_path / "p", want, **TWO)
        f = d / "score.musicxml"
        f.write_text(f.read_text("utf-8").replace("<part-name>High", "<part-name>Soprano"), "utf-8")
        p = stage.Piece(d)
        name, r, _ = p.crew()[0]
        s = p.song(**stage._line(r))
        assert (name, s.lang, s.syllables[0].level) == ("Soprano-1", "it", score.LEVELS["ff"] - score.LEVELS["mf"])
    for what in (dict(singers=[dict(part="Hihg", voices=["a"])]), dict(band=[{"part": "Hihg", "as": "piano"}])):
        with pytest.raises(ValueError, match="Hihg"):
            stage.Piece(folder(tmp_path / "p", what, **TWO))


def test_dynamics_and_tempi_go_by_their_places(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    def first(want: dict, **parts: str) -> list[float]:
        """The level of the first note of every bar."""
        p = stage.Piece(folder(tmp_path / "p", want, **(TWO | parts)))
        stage.look(p)
        return [y.level + score.LEVELS["mf"] for y in p.song("High").syllables[::4]]

    v = score.LEVELS
    assert first(dict(loud=[["1", "p"], ["3", "ff"], ["2", "mf"]])) == [v["p"], v["mf"], v["ff"], v["ff"]]
    p = stage.Piece(folder(tmp_path / "p", dict(tech=[["3", ""], ["2", "breathy"]]), **TWO))
    assert [y.tech for y in p.song("High").syllables[::4]] == [0, 4, 0, 0]
    steps = dict(tempo=[["1", 60], ["4", 120, "step"], ["2", 80, "step"]])
    c = stage.Piece(folder(tmp_path / "p", steps, **TWO)).clock()
    assert [round(240 / (c(q + 4) - c(q))) for q in (0, 4, 8, 12)] == [60, 80, 80, 120]
    with pytest.raises(ValueError, match="no dynamic 'fortissimo'; there are: pppp"):
        first(dict(loud=[["1", "fortissimo"]]))

    def mark(d: str, voice: str = "") -> str:
        return f"<direction><direction-type><dynamics><{d}/></dynamics></direction-type>{voice}</direction>"

    capsys.readouterr()
    marks = ("f", "pppp", "sfz", "fp")
    got = first({}, High="".join(bar(n, *LA, more=mark(d)) for n, d in enumerate(marks, 1)))
    assert got == [v["f"], v["pppp"], v["pppp"], v["p"]] and v["pppp"] < v["ppp"] and v["ffff"] > v["fff"]
    assert "3:1 sfz" in capsys.readouterr().out
    # the second voice on the staff is written after the first; its p belongs to the beginning of the bar
    go = "<{0}><duration>16</duration></{0}>"
    one = bar(1, *LA[:2], more=mark("p"))[:-10] + mark("ff") + bar(9, *LA[2:]).partition(">")[2][:-10]
    one += go.format("backup") + mark("p") + go.format("forward") + "</measure>"
    assert first({}, High=one + "".join(bar(n, *LA) for n in (2, 3, 4)))[1] == v["ff"]


def test_stress_may_be_written_as_the_word_is(tmp_path: Path) -> None:
    c = score.Clock([(0, 60)])
    rows = [dict(q=q, dur=1, midi=60, lyric=x, join=q < 2) for q, x in enumerate(("Be", "lin", "da,"))]
    s = score.build(rows, "it", c)
    assert stress.syllables(s)[1] == 1 and stress.syllables(s, {"Belinda,": 1})[:2] == [1, 0]
    assert stress.syllables(s, {"Belinda": 3}) == stress.syllables(s, {"belinda": 3}) != stress.syllables(s)


def test_look_says_what_does_nothing(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    def said(want: dict, **more: str) -> list[str]:
        stage.look(stage.Piece(folder(tmp_path / "p", want, **(TWO | more))))
        rows = capsys.readouterr().out.partition("does nothing:\n")[2].splitlines()
        return [x.strip() for x in rows]

    good = dict(tempo=60, lean={"High": [["2:3", 1]]}, breaths={"High": ["2:3"], "*": ["3"]}, sway=0.4,
                phrases=[["1", "3"]], stress={"La": 1})
    assert said(good) == []
    assert said(dict(lean={"High": [["2:2.5", 1], ["2", 1]]})) == ["lean for High at 2:2.5: no note begins there"]
    half = TWO["High"].replace('<measure number="3">', '<measure number="3"><note><rest/><duration>16</duration>'
                                                       '<voice>1</voice></note></measure><measure number="4">', 1)
    # a place for all is one for whoever has a note there; before a rest there is a breath anyway
    assert said(dict(lean=[["3:2", 1]], breaths=["3:2"]), High=half) == []
    tie = "<duration>4</duration><tie type='stop'/>"
    held = bar(1, "C5 la", "C5", "D5 la", "D5 la").replace("<duration>4</duration>", tie) + TWO["High"]
    assert said(dict(lean=[["1:2", 1]], breaths=["1:2"]), High=held, Low=held) == [
        "lean at 1:2: no note begins there", "breaths at 1:2: everybody is in the middle of a note"]
    assert said(dict(lean=[["1:4", 1]], breaths=["1:4"]), High=held, Low=held) == []  # a new word is a new note
    assert said(dict(breaths=["1:2.5"])) == ["breaths at 1:2.5: everybody is in the middle of a note"]
    assert said(dict(sway=0.4)) == ["sway: it goes with phrases, and there are none"]
    assert said(dict(phrases=[["1", "3"]])) == ["phrases: they need sway or timing"]
    assert said(dict(sway=0.4, phrases=[["1", "3"]], timing=dict(habits={}))) == ["sway: timing takes its place"]
    assert said(dict(stress={"lo": 1})) == ["stress for 'lo': nobody sings this word"]
    plan = {"plan": {"by hand": [{"note": "2:1.5", "early": 60}]}}
    assert said(dict(timing=plan)) == ["timing, early or late at 2:1.5: no note begins there"]
    assert said(dict(lean=[["2", 1]], recit=1)) == ["lean at 2: in a recitative the words say how long a note is"]


def test_stems_of_another_tempo_are_not_mixed_without_a_word(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    want = dict(tempo=60, singers=[dict(part="High", voices=["a"])])
    d = folder(tmp_path / "p", want, **TWO)
    (d / "stems").mkdir()
    sf.write(d / "stems/High-1.wav", tone(0, 700, 16 + stage.LEAD + stage.TAIL), SR, subtype="FLOAT")
    o = argparse.Namespace(only=[], fresh=False, takes=1, tries=1, again=0, write_takes=False)
    stage.sing(stage.Piece(d), None, o)
    stage.mix(stage.Piece(d))
    told = capsys.readouterr().out
    assert "sung already: High-1; with --fresh they sing again" in told and "another tempo" not in told
    stage.mix(stage.Piece(folder(d, want | dict(tempo=90), **TWO)))
    assert "High-1 was sung at another tempo, 18.4 s long and not 13.1" in capsys.readouterr().out


def test_a_silent_stem_is_silent_in_the_mix(tmp_path: Path) -> None:
    want = dict(tempo=60, hall="dry", singers=[dict(part="High", voices=["a"]), dict(part="Low", voices=["b"])])
    d = folder(tmp_path / "p", want, **TWO)
    (d / "stems").mkdir()
    for part, x in (("High", tone(0, 700, 18.4)), ("Low", np.zeros(int(18.4 * SR)))):
        sf.write(d / f"stems/{part}-1.wav", x, SR, subtype="FLOAT")
    assert room.loudness(np.zeros(SR)) == -np.inf
    stage.mix(stage.Piece(d))
    y = sf.read(d / "mix.wav")[0]
    assert np.isfinite(y).all() and room.loudness(y.T) == pytest.approx(-18, abs=0.3)


def test_the_players_do_not_wait_before_the_wait(tmp_path: Path) -> None:
    quick = bar(1, *["C3"] * 16).replace("<duration>4<", "<duration>1<")
    want = dict(tempo=60, waits={"2": 1.0}, band=[{"part": "Low", "as": "piano"}])
    low = quick + "".join(bar(n, *["C3"] * 4) for n in (2, 3, 4))
    p = stage.Piece(folder(tmp_path / "p", want, High=TWO["High"], Low=low))
    c = p.clock()
    root = accompany._prepare(p.sung, [*want["band"], {"as": "piano"}], c, 0, {}).getroot()
    q, t, when = 0.0, 0.0, {0.0: 0.0}
    steps = []
    for m in root.findall("part")[-1].findall("measure"):
        for d, n in zip(m.findall("direction"), m.findall("note"), strict=True):
            long = int(n.findtext("duration")) / 8
            q, t = q + long, t + 60 * long / float(d.find("sound").get("tempo"))
            when[q] = t
            steps.append(long)
    assert when[3.75] == pytest.approx(3.75, abs=1e-3) and when[4] == pytest.approx(c(4), abs=1e-3) == 5
    assert set(steps[:7]) == {0.5} == set(steps[10:]) and len(steps) == 34


def test_an_old_band_is_not_taken_for_a_new_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    want = dict(band=[{"part": "Low", "as": "piano"}], cents=30, singers=[dict(part="High", voices=["a"])])
    p = stage.Piece(folder(tmp_path / "p", want, **TWO))
    sf.write(p.dir / "band.wav", tone(0, 440, 1), SR)
    was = (p.dir / "band.wav").read_bytes()
    monkeypatch.setattr(accompany, "_settings", lambda a, b, rows: b.write_bytes(a.read_bytes()))
    monkeypatch.setattr(accompany.shutil, "which", lambda name: name)

    def nothing(args: list[str], **kwargs) -> None:
        if args[-2].endswith(".mscz"):
            Path(args[-2]).write_bytes(b"project")

    monkeypatch.setattr(accompany.subprocess, "run", nothing)
    with pytest.raises(RuntimeError, match="no export"):
        stage.band(p)
    assert (p.dir / "band.wav").read_bytes() == was and not list(p.dir.glob("tmp*"))


ROW = dict(part="High", voices=["a", "b"])


@pytest.mark.parametrize("want, word", [
    (dict(style=dict(vibratto=1)), "no key of style 'vibratto'"), (dict(waits=[["2", 1]]), "waits is"),
    (dict(tempo=["1", 60]), "tempo needs rows"), (dict(lean={"High": ["2", 1]}), "lean needs rows"),
    (dict(singers=[ROW | dict(manners=["IT-Bass-1"])]), "High has 2 voices and 1 manners"),
    (dict(singers=[ROW | dict(colour=["VS-m1"])]), "High has 2 voices and 1 colour"),
    (dict(style=dict(school="oper")), "no school 'oper'"), (dict(hall="kitchen"), "'kitchen' is none of"),
    (dict(pitch=-0.5), "whole semitones"),
    (dict(singers=[ROW | dict(style=dict(school=dict(wide=1)))]), "a school has no")])
def test_look_finds_what_would_go_wrong_after_the_singing(tmp_path: Path, want: dict, word: str,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    d = folder(tmp_path / "p", dict(singers=[ROW]) | want, **TWO)
    monkeypatch.setattr("sys.argv", ["stage", "look", str(d)])
    with pytest.raises(SystemExit, match=word):
        stage.main()


def test_names_of_stems_are_names_of_files_everywhere(tmp_path: Path) -> None:
    d = folder(tmp_path / "p", dict(singers=[dict(part="High", voices=["a"])], pitch=-1.0), **TWO)
    f = d / "score.musicxml"
    f.write_text(f.read_text("utf-8").replace("<part-name>High", "<part-name>S: 1\\2/3"), "utf-8")
    p = stage.Piece(d)
    assert p.crew()[0][0] == "S- 1-2-3-1" and p.song("S: 1\\2/3").syllables[0].notes[0][1] == 71

"""Independent lines on a shared MusicXML staff."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vox import render, score, stage


def piece(**parts: str) -> str:
    names = "".join(f'<score-part id="P{i}"><part-name>{p}</part-name></score-part>'
                    for i, p in enumerate(parts, 1))
    body = "".join(f'<part id="P{i}">{bars}</part>' for i, bars in enumerate(parts.values(), 1))
    return f"<score-partwise><part-list>{names}</part-list>{body}</score-partwise>"


TOP = """<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration>
    <lyric><text>la</text></lyric></note>"""
BACK = "<backup><duration>4</duration></backup>"
FIRST = """<measure number="1"><attributes><divisions>1</divisions></attributes>"""
SECOND = '<measure number="2">'
LOW = """<note><rest/><duration>1</duration><voice>2</voice></note>
    <forward><duration>1</duration><voice>2</voice></forward>
    <note><grace/><pitch><step>B</step><octave>3</octave></pitch><voice>2</voice></note>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><tie type="start"/><voice>2</voice>
    <lyric><text>lu</text></lyric><lyric number="2"><text>tu</text></lyric></note>
    <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice></note>"""
CONTINUED = """<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration>
    <tie type="stop"/><voice>2</voice></note>
    <note><pitch><step>D</step><octave>4</octave></pitch><duration>3</duration><voice>2</voice>
    <lyric number="2"><text>mi</text></lyric></note>"""
PAIR = f"{FIRST}{TOP}{BACK}{LOW}</measure>{SECOND}{TOP}{BACK}{CONTINUED}</measure>"


def test_two_lines_keep_the_same_bars_and_their_own_words(tmp_path: Path) -> None:
    path = tmp_path / "pair.musicxml"
    path.write_text(piece(Pair=PAIR), "utf-8")
    high, a = score.musicxml(path, "Pair")
    low, b = score.musicxml(path, "P1", xml_voice="2")
    assert a["bars"] == b["bars"] == [0, 4]
    assert [(n["q"], n["midi"], n["lyric"]) for n in high] == [(0, 72, "la"), (4, 72, "la")]
    assert [(n["q"], n["midi"], n.get("lyric")) for n in low] == [(2, 60, "lu"), (4, 60, None), (5, 62, None)]
    s, _ = render.song(path, "la", "Pair", "2", bpm=60, xml_voice="2")
    assert s.words == ["tu", "mi"] and s.length == 8
    assert [y.notes for y in s.syllables] == [[(2, 60)], [(5, 62)]]
    assert s.syllables[0].end == 5


def test_first_part_with_words_in_the_requested_voice(tmp_path: Path) -> None:
    path = tmp_path / "pair.mxl"
    solo = f"{FIRST}{TOP}</measure>{SECOND}{TOP}</measure>"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml", """<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
            <rootfiles><rootfile full-path="a.xml"/></rootfiles></container>""")
        z.writestr("a.xml", piece(Solo=solo, Pair=PAIR))
    s, info = render.song(path, "la", xml_voice="2")
    assert info["part"] == "P2" and s.words == ["lu"]
    with pytest.raises(ValueError, match="voice"):
        render.song(path, "la", "Solo", xml_voice="2")
    with pytest.raises(ValueError, match="verse"):
        render.song(path, "la", "Pair", "2", xml_voice="1")


def test_two_staves_can_use_the_same_voice_name(tmp_path: Path) -> None:
    path = tmp_path / "staves.musicxml"
    rows = [f"""<note><pitch><step>{step}</step><octave>4</octave></pitch><duration>4</duration>
        <voice>inner</voice><staff>{i}</staff><lyric><text>{word}</text></lyric></note>"""
            for i, (step, word) in enumerate([("E", "la"), ("C", "lu")], 1)]
    bars = ('<measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes>'
            f'{BACK.join(rows)}</measure>')
    path.write_text(piece(Pair=bars), "utf-8")
    with pytest.raises(ValueError, match="staff"):
        render.song(path, "la", xml_voice="inner")
    s, _ = render.song(path, "la", xml_voice="inner", staff="2")
    assert s.words == ["lu"] and s.syllables[0].notes == [(0, 60)]


def test_dynamics_can_belong_to_one_voice(tmp_path: Path) -> None:
    path = tmp_path / "pair.musicxml"
    mark = '<direction><direction-type><dynamics><p/></dynamics></direction-type><voice>2</voice></direction>'
    path.write_text(piece(Pair=PAIR.replace(BACK, BACK + mark, 1)), "utf-8")
    assert score.musicxml(path, "Pair")[1]["dynamics"] == []
    assert score.musicxml(path, "Pair", xml_voice=2)[1]["dynamics"] == [(0, "p")]


def test_stage_shows_each_line_and_keeps_pronunciations_separate(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    (tmp_path / "score.musicxml").write_text(piece(Pair=PAIR), "utf-8")
    (tmp_path / "sounds.json").write_text(json.dumps({"Pair": "m i | m i"}), "utf-8")
    p = stage.Piece(tmp_path)
    stage.look(p)  # before there is a piece.json
    out = capsys.readouterr().out
    assert "Pair: 2 syllables" in out and "Pair-v2: 1 syllables" in out
    assert p.song("Pair").syllables[0].ph == ["m", "i"]
    assert p.song("Pair", xml_voice=2).syllables[0].ph == ["l", "u"]


def test_stage_assigns_each_singer_the_selected_music(tmp_path: Path) -> None:
    (tmp_path / "score.musicxml").write_text(piece(Pair=PAIR), "utf-8")
    singers = [dict(part="Pair", voices=["a"]), dict(part="Pair", xml_voice=2, voices=["b", "c"])]
    (tmp_path / "piece.json").write_text(json.dumps(dict(singers=singers)), "utf-8")
    p = stage.Piece(tmp_path)
    assert [name for name, *_ in p.crew()] == ["Pair-1", "Pair-v2-1", "Pair-v2-2"]
    heard = []

    class Singer:
        def unknown(self, style):
            return ""

        def sing(self, song, style, lead, tail, **more):
            heard.append((next(iter(style.voice)), song.words))
            return np.zeros(8), dict.fromkeys(stage.PLAN, np.zeros(1))

    args = argparse.Namespace(only=["Pair-v2"], fresh=False, takes=1, tries=1, again=0, write_takes=False)
    stage.sing(p, Singer, args)
    assert heard == [("b", ["lu"]), ("c", ["lu"])]
    args.only = ["Pair"]
    stage.sing(p, Singer, args)  # the lower stems are already there
    assert heard[2:] == [("a", ["la", "la"])]

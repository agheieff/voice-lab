"""The film of a small score. film.py has packages of its own, so this runs apart from the other tests:

    uv run --no-project --with pytest --with-requirements film/film.py pytest tests/test_film.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import zipfile
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

film = pytest.importorskip("film", reason="film.py has packages of its own")
card, check, Look, Roll, Clock = film.card, film.check, film.Look, film.Roll, import_module("space").Clock

SONGS = Path(__file__).resolve().parents[1] / "songs"
SMALL = Look(width=640, height=360, fps=30)
CLOCK = [[0, 1.0], [4, 3.0], [8, 5.0], [8, 5.5], [12, 7.5], [16, 9.5]]  # half a second of silence before the third bar


def score(*parts: str) -> str:
    """Four bars; every part begins on another line of the staff."""
    out = ""
    for k, name in enumerate(parts):
        out += f'<part id="P{k + 1}">'
        for bar in range(4):
            out += f'<measure number="{bar + 1}">' + (
                "<attributes><divisions>2</divisions><key><fifths>-2</fifths></key><time><beats>4</beats><beat-type>4"
                "</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>" if not bar else "")
            for i, step in enumerate("GABCD"):
                long, kind = (1, "eighth") if i > 2 else (2, "quarter")
                word = f"<lyric><syllabic>{'begin' if i % 2 == 0 else 'end'}</syllabic><text>la</text></lyric>"
                out += (f"<note><pitch><step>{step}</step><octave>{4 + (step in 'CD') - k}</octave></pitch>"
                        f"<duration>{long}</duration><voice>1</voice><type>{kind}</type>{word if i < 4 else ''}</note>")
            out += "</measure>"
        out += "</part>"
    names = "".join(f'<score-part id="P{k + 1}"><part-name>{p}</part-name></score-part>' for k, p in enumerate(parts))
    return ("<score-partwise><work><work-title>Four bars</work-title></work><identification><creator type='composer'>"
            f"Nobody</creator></identification><part-list>{names}</part-list>{out}</score-partwise>")


def piece(folder: Path, name: str = "out") -> Path:
    """A score, and a sound with its clock. The upper voice comes 50 ms after the beat."""
    (folder / "score.musicxml").write_text(score("High", "Low"), "utf-8")
    clock, t = Clock(CLOCK, 11.0), np.arange(11 * 44100) / 44100
    quarters = [4 * bar + q for bar in range(4) for q in (0, 1, 2, 3, 3.5)]
    sung = {"P1": [[q, clock.on(q) + 0.05, clock.off(q + (1 if q % 4 < 3 else 0.5)) + 0.05] for q in quarters]}
    (folder / f"{name}.clock.json").write_text(json.dumps(dict(clock=CLOCK, sung=sung)))
    y = sum(np.sin(2 * np.pi * (300 + 37 * k) * t) * ((t > a) & (t < b)) for k, (_, a, b) in enumerate(sung["P1"]))
    sf.write(folder / f"{name}.wav", 0.2 * y, 44100)
    return folder / "score.musicxml"


def red(roll: Roll, note: str, t: float) -> float:
    """How much of its colour the middle of a head has: 0 to 1."""
    x, y, *_ = check.head(roll, note, t)
    return (int(roll.frame(t).v[int(y / 2), int(x / 2)]) - 128) / (check.yuv(roll.look.lit)[2] - 128)


def test_a_note_lights_up_when_it_sounds_and_stands_at_the_fixed_place(tmp_path: Path) -> None:
    path = piece(tmp_path)
    roll = Roll(path, SMALL, {}, json.loads((tmp_path / "out.clock.json").read_text()))
    assert len(roll.score.notes) == 40 and roll.score.parts == ["High", "Low"]
    for n in roll.score.notes.values():
        begin, end = roll.spans[n.id]
        assert begin == pytest.approx(Clock(CLOCK, 11).on(n.q) + (0.05 if n.part == 0 else 0), abs=1e-6)
        assert abs(check.head(roll, n.id, begin)[0] - roll.fixed) < 12
        assert red(roll, n.id, begin - 0.02) < 0.1 and red(roll, n.id, begin + 0.06) > 0.8
        assert red(roll, n.id, end + 0.2) < 0.1
    assert max(b for (a, b), n in zip(roll.spans.values(), roll.score.notes.values()) if n.q < 8) < 5.1  # then silence
    alone = Roll(path, SMALL, {}, dict(clock=CLOCK))  # nobody goes against the beat
    assert {round(a, 6) for (a, _), n in zip(alone.spans.values(), alone.score.notes.values()) if n.q == 8} == {5.5}


def test_words_of_a_second_voice_on_the_staff_stand_under_the_first(tmp_path: Path) -> None:
    def lines(together: bool) -> set[int]:
        """Where the words of the lower voice stand. It sings with the upper one, or by turns with it."""
        def both(m: re.Match) -> str:
            low = re.sub(r"<attributes>.*</attributes>", "", m[2]).replace("<voice>1", "<voice>2").replace("la<", "lu<")
            voices = [m[2], low] if together else [low if int(m[1]) % 2 == 0 else m[2]]
            return f'<measure number="{m[1]}">{"<backup><duration>8</duration></backup>".join(voices)}</measure>'

        path = tmp_path / "x.musicxml"
        path.write_text(re.sub(r'<measure number="(.)">(.*?)</measure>', both, score("Both")), "utf-8")
        words = Roll(path, SMALL, {}).space.lyrics[0]
        assert len(words) == (32 if together else 16)
        return {w.line for w in words if w.note.words[0].text == ("lu",)}

    assert lines(together=True) == {1} and lines(together=False) == {0}


def test_the_pieces_here_can_be_drawn() -> None:
    for folder in sorted(f.parent for f in SONGS.glob("*/score.musicxml")):  # load() looks for every note by itself
        p = film.found(folder, sounding=False)
        try:
            roll = Roll(p.score, SMALL, p.about)
        except SystemExit as e:
            assert folder.name == "jacques" and "no font for the letter" in str(e)  # none for Chinese here
            continue
        assert p.about["title"] != folder.name and roll.score.notes and roll.frame(10.0).y.min() < 60


def test_what_is_said_of_a_piece(tmp_path: Path) -> None:
    path = piece(tmp_path)
    with zipfile.ZipFile(tmp_path / "small.mxl", "w") as z:
        z.writestr("META-INF/container.xml", '<container><rootfile full-path="x.xml"/></container>')
        z.write(path, "x.xml")
    p = film.found(tmp_path / "small.mxl", tmp_path / "out.wav", lang="ko", voice="two voices")
    assert (p.about["title"], p.about["by"], p.about["voice"]) == ("Four bars", "Nobody", "two voices, Korean")
    assert p.roll(SMALL).score.notes.keys() and p.name == "small"
    (tmp_path / "piece.json").write_text('{"title": "Another name", "lang": {"High": "it"}}')
    assert film.found(tmp_path, tmp_path / "out.wav").about["title"] == "Another name"
    with pytest.raises(SystemExit, match="mix.wav"):
        film.found(tmp_path)
    with pytest.raises(SystemExit, match="Middle"):
        Roll(path, SMALL, {}, dict(clock=CLOCK, sung={"Middle": []}))
    assert [card.clock(t) for t in (0, 61.9, 3661)] == ["0:00", "1:01", "1:01:01"]
    assert len(card.sources("# Heading\nA line of text.\n" * 60, SMALL)) > 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg here")
def test_a_film_passes_its_own_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture) -> None:
    def run(*command: str) -> str:
        monkeypatch.setattr(sys, "argv", ["film.py", *map(str, command)])
        film.main()
        return capsys.readouterr().out

    small, path = ("--height", "360", "--fps", "30", "--workers", "2"), piece(tmp_path)
    run("whole", path, tmp_path / "one.mp4", "--sound", tmp_path / "out.wav", *small)
    assert "nothing wrong" in run("verify", tmp_path / "one.mp4")
    run("excerpt", path, "2", "8", tmp_path / "part.mp4", "--sound", tmp_path / "out.wav", *small)
    assert "nothing wrong" in run("verify", tmp_path / "part.mp4")
    assert not (tmp_path / "one.chapters.txt").exists()
    (tmp_path / "order.json").write_text(json.dumps(dict(title="Twice", list_seconds=1, title_seconds=1, pieces=[
        dict(piece="score.musicxml", sound="out.wav", title=x) for x in ("First", "Second")])))
    out = run("whole", tmp_path / "order.json", tmp_path / "two.mp4", *small)
    assert "nothing wrong" in run("verify", tmp_path / "two.mp4") and out.count("score: ") == 2
    lines = (tmp_path / "two.chapters.txt").read_text().splitlines()
    assert lines == ["0:00 Pieces", "0:01 Nobody: First", "0:12 Nobody: Second"]
    assert "score: " not in run("whole", tmp_path / "order.json", tmp_path / "two.mp4", *small)  # nothing drawn twice

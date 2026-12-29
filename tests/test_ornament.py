"""Rules of ornaments: what is drawn is read again, signs of a score, wishes, choirs. No model is needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vox import ornament, ornament_read, score, take  # noqa: E402
from vox.audio import FPS  # noqa: E402
from vox.chain import Link  # noqa: E402

N = 520


def line() -> list[Link]:
    return [Link(60, 0.5, 0, "a", [("l", 0.06)]), Link(62, 1.5, 0), Link(60, 3.5, 1, "a", [("m", 0.1)], end=5.0)]


def flat(row: list[Link]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Somebody who sings every note where it stands, with a little vibrato."""
    t = (np.arange(N) + 0.5) / FPS
    midi = np.array([row[max(0, sum(n.at - 0.03 <= x for n in row) - 1)].midi for x in t])
    f0 = 440 * 2 ** ((midi - 69 + 0.2 * np.sin(2 * np.pi * 5.5 * t)) / 12)
    return f0, np.full(N, -20.0), np.full(N, -45.0)


def cents(f0: np.ndarray, midi: float) -> np.ndarray:
    return 6900 + 1200 * np.log2(f0 / 440) - 100 * midi


def drawn(ask: str | dict, long: float = 1.6, lang: str = "fr", up: int = 200, after: float = -200) -> tuple:
    t = (np.arange(int(long * FPS) + 1) + 0.5) / FPS
    d = ornament.full(ornament.said(ask), ornament.style(None, lang), up, 200)
    x = ornament.draw(d, t, long, after)
    noise = np.random.default_rng(0).normal(0, 6, len(t))
    return d, x, ornament_read.note(x.z + noise, long, up, -200, after, loud=x.db - 20)


@pytest.mark.parametrize("trill", [
    dict(hold=0.45, rate=6.5, end="plain"),
    dict(hold=0.3, rate=5.6, quicken=1.4, end="turn", last=200),
    dict(hold=0.25, rate=7.6, end="stop", last=180, over=40, under=60),
    dict(begin="main", hold=0.3, rate=6.0, end="anticipate", last=200, over=0, under=0),
])
def test_a_trill_that_is_drawn_is_read(trill: dict) -> None:
    d, x, (got, facts) = drawn({"trill": trill})
    was, got = d["trill"], got["trill"]
    assert got["begin"] == was["begin"] and got["end"] == was["end"]
    assert got["hold"] == pytest.approx(was["hold"], abs=0.05)
    assert got["rate"] == pytest.approx(x.rate, rel=0.12)
    assert got["over"] == pytest.approx(was["over"], abs=25) and got["under"] == pytest.approx(was["under"], abs=25)
    assert facts["sure"] > 0.5


@pytest.mark.parametrize("step", [1, 2])
def test_the_held_note_of_a_trill_may_look_like_a_note_of_its_own(step: int) -> None:
    long, t = 1.6, (np.arange(200) + 0.5) / FPS
    d = ornament.full(ornament.said({"trill": {"hold": 0.4}}), ornament.style(None, "it"), 100 * step, 200)
    z = np.where(t < 0.2 + long, 7100 + ornament.draw(d, t - 0.2, long).z, np.nan)
    row = [Link(71 + step, 0.2, 0, "a"), Link(71, 0.2 + 0.4 * long, 0, end=0.2 + long)]
    (n, got, facts), = ornament_read.heard(row, t, z, np.full(len(t), -20.0))
    assert n.midi == 71 and n.at == 0.2 and facts["sure"] > 0.5
    assert got["trill"]["hold"] == pytest.approx(0.4, abs=0.06) and got["trill"]["to"] == 100 * step
    plain = ornament_read.heard(row, t, np.where(t < 0.84, 7100.0 + 100 * step, 7100), np.full(len(t), -20.0))
    assert [n.midi for n, *_ in plain] == [71 + step, 71] and not any("trill" in got for _, got, _ in plain)


def test_other_ornaments_are_read() -> None:
    _, _, (got, _) = drawn({"appoggiatura": {"side": "below", "hold": 0.4}})
    assert got["appoggiatura"]["side"] == "below" and got["appoggiatura"]["hold"] == pytest.approx(0.4, abs=0.05)
    _, _, (got, _) = drawn({"mordent": {"ms": 150}})
    assert got["mordent"]["to"] == pytest.approx(-200, abs=30) and got["mordent"]["times"] == 1
    d, _, _ = drawn("trillo")
    t = (np.arange(260) + 0.5) / FPS
    x = ornament.draw(d, t, 3.0)
    got = ornament_read.trillo(x.db, 3.0)
    assert got["rate"] == pytest.approx(d["trillo"]["rate"], rel=0.1) and got["deep"] > 5


def test_a_plain_note_and_a_vibrato_are_no_trill() -> None:
    t = (np.arange(140) + 0.5) / FPS
    for y in (0 * t, 60 * np.sin(2 * np.pi * 5.6 * t), 95 * np.sin(2 * np.pi * 6 * t)):
        assert ornament_read.note(y, 1.6)[0] == {}


def test_only_the_note_that_is_asked_changes() -> None:
    row, (f0, loud, noise) = line(), flat(line())
    asks = ornament.asked([n.midi for n in row], None, [None, "trill", None], ornament.style("french"))
    assert not asks[0] and not asks[2]
    a, lv, air = ornament.lay(row, asks, f0, loud, noise)
    t = (np.arange(N) + 0.5) / FPS
    away = (t < 1.4) | (t > 3.45)
    assert np.allclose(a[away], f0[away]) and np.allclose(lv[away], loud[away])
    held = (t > 1.7) & (t < 2.1)
    assert np.median(cents(a, 62)[held]) == pytest.approx(asks[1]["trill"]["to"], abs=25)
    assert np.allclose(lv - loud, air - noise)
    same = ornament.lay(row, [{}, {}, {}], f0, loud, noise)
    assert np.allclose(same[0], f0) and np.allclose(same[1], loud)


def test_there_is_no_pitch_where_there_was_none() -> None:
    row, (f0, loud, noise) = line(), flat(line())
    f0[150:160] = 0
    asks = ornament.asked([60, 62, 60], None, [None, "+", None], ornament.style("french"))
    assert (ornament.lay(row, asks, f0, loud, noise)[0][150:160] == 0).all()


XML = """<score-partwise version="4.0"><part-list>
<score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>2</divisions><key><fifths>1</fifths></key>
<time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>B</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type>
<notations><ornaments><trill-mark/></ornaments></notations><lyric><text>la</text></lyric></note>
<note><grace/><pitch><step>A</step><octave>4</octave></pitch><type>eighth</type></note>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type>
<lyric><text>lo</text></lyric></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><type>half</type>
<notations><ornaments><trill-mark/><accidental-mark>sharp</accidental-mark></ornaments></notations>
<lyric><text>mi</text></lyric></note>
</measure></part></score-partwise>"""


def test_the_signs_of_a_score(tmp_path: Path) -> None:
    f = tmp_path / "a.musicxml"
    f.write_text(XML)
    notes, _ = score.musicxml(f, "P1")
    b, g, e = notes
    assert ornament.sign(b) == {"trill": {}} and (b["up"], b["down"]) == (1, 2)  # C and A in G major
    assert ornament.sign(g)["appoggiatura"]["to"] == 200
    assert e["up"] == 2  # F sharp
    song = score.build(notes, "it", score.Clock([(0, 60)]))
    assert [bool(x["ask"]) for y in song.syllables for x in y.signs] == [True, True, True]


def test_a_wish_counts_more_than_the_sign_and_the_sign_more_than_the_style() -> None:
    how, signs = ornament.style("french"), [dict(ask={"trill": {"begin": "main"}}, up=1, down=2)]

    def one(wish=None, how=how) -> dict:
        return ornament.asked([64], signs, [wish], how)[0]
    assert one()["trill"]["begin"] == "main" and one()["trill"]["rate"] == ornament.STYLES["french"]["trill"]["rate"]
    assert one({"trill": {"rate": 5}})["trill"]["begin"] == "main" and one({"trill": {"rate": 5}})["trill"]["rate"] == 5
    assert one("none") == {} and one(0) == {} and one({"trill": 0}) == {}
    assert set(one("port de voix")) == {"appoggiatura", "mordent"}
    assert one(how=ornament.style("none")) == {} and one("tr", ornament.style("none"))["trill"]
    assert one()["trill"]["to"] == 100


def test_styles_differ_by_language_and_by_hand() -> None:
    assert ornament.style(None, "fr")["like"] == "french" and ornament.style(None, "de")["like"] == "modern"
    assert ornament.style(None, "it")["trill"]["begin"] == "above"
    d = ornament.style({"like": "french", "trill": {"rate": 5}}, "it")
    assert d["trill"]["rate"] == 5 and d["trill"]["hold"] == ornament.STYLES["french"]["trill"]["hold"]
    wide = [ornament.full({"trill": {}}, d, up, 200)["trill"]["over"] for up in (100, 200)]
    assert wide == list(ornament.STYLES["french"]["trill"]["over"])


@pytest.mark.parametrize("wrong", ["triller", {"trill": {"speed": 3}}, {"trill": {"end": "loud"}},
                                   {"trill": {"rate": 0}}, {"trill": {"hold": "long"}}, 3.5])
def test_a_wish_nobody_understands_is_named(wrong: object) -> None:
    with pytest.raises(ValueError, match="ornament|trill|rate"):
        ornament.said(wrong)
    with pytest.raises(ValueError):
        take.spelt({"ornament": wrong}, "here")


def test_a_style_nobody_understands_is_named() -> None:
    for wrong in ("baroque", {"who": "two"}, {"others": "hum"}, {"width": 3}):
        with pytest.raises(ValueError):
            ornament.style(wrong)


def test_who_of_a_choir_trills() -> None:
    def ask(who: str | int, k: int, alike: float = 0.5) -> dict:
        how = ornament.style({"like": "french", "who": who, "alike": alike, "voice": (k, 3)})
        return ornament.asked([64], [dict(ask={"trill": {}}, up=1, down=2)], None, how, seed=k)[0]
    assert ["trill" in ask("some", k) for k in range(3)] == [True, True, False]
    assert ["trill" in ask("one", k) for k in range(3)] == [True, False, False]
    assert ["trill" in ask(0, k) for k in range(3)] == [False] * 3
    assert ask("one", 1)["appoggiatura"]["to"] == 100
    assert len({ask("all", k)["trill"]["rate"] for k in range(3)}) == 3
    assert len({ask("all", k, 1)["trill"]["rate"] for k in range(3)}) == 1


def test_a_short_note_still_ends_in_its_time() -> None:
    for long in (0.12, 0.2, 0.35):
        t = (np.arange(int((long + 0.3) * FPS)) + 0.5) / FPS
        for name in ornament.SIGNS:
            d = ornament.full(ornament.said(name), ornament.style("french"), 200, 200)
            x = ornament.draw(d, t, long, 200)
            assert np.isfinite(x.z).all() and np.abs(x.z).max() < 420


def test_a_style_without_trills_leaves_their_signs_out() -> None:
    signs = [dict(ask={"trill": {}}, up=1, down=2), dict(ask={"mordent": {}}, up=1, down=2)]
    for zero in (0, False):
        how = ornament.style({"like": "french", "trill": zero})
        assert [list(d) for d in ornament.asked([64, 64], signs, None, how)] == [[], ["mordent"]]
        assert "trill" in ornament.asked([64, 64], signs, ["trill", None], how)[0]  # by hand counts more
    assert "trill" in ornament.asked([64], signs[:1], None, ornament.style({"like": "french", "trill": {}}))[0]


@pytest.mark.parametrize("end", ["mordent", "turn"])
def test_a_mordent_or_a_turn_with_a_trill_is_its_end(end: str) -> None:
    long, t = 1.6, (np.arange(170) + 0.5) / FPS
    for style in ornament.STYLES:
        d = ornament.full({"trill": {}, end: {}}, ornament.style(style), 200, 200)
        z = ornament.draw(d, t, long).z
        assert d["trill"]["end"] == "turn" and not z[t > long + 0.02].any()
        assert z[(t > long - 0.25) & (t < long)].min() < -190
        assert z[t < long - 0.25].min() > -90 and z.max() < 260
    assert ornament.full({"trill": {"last": 90}, end: {}}, ornament.style("french"), 200, 200)["trill"]["last"] == 90


@pytest.mark.parametrize("style", list(ornament.STYLES))
def test_two_ornaments_on_one_note_are_not_added_up(style: str) -> None:
    t = (np.arange(170) + 0.5) / FPS
    for a in ornament.KINDS:
        for b in ornament.KINDS:
            ask = {k: {"notes": [-200]} if k == "run" else {} for k in (a, b)}
            z = ornament.draw(ornament.full(ask, ornament.style(style), 200, 200), t, 1.6, -200).z
            assert np.isfinite(z).all() and -260 < z.min() and z.max() < 260, (a, b)
            assert not z[t > 1.63].any(), (a, b)
    d = ornament.full({"run": {"notes": [-200]}, "trill": {}}, ornament.style(style), 200, 200)
    low = ornament.draw(d, t, 1.6).z
    assert low[(t > 0.02) & (t < 0.06)].max() < -150  # the small note before a trill is there

"""Rules of a tone: numbers that are asked for are there in the end, whoever sings. No model is needed."""

import json
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_colour import LONG, sung, throat  # noqa: E402

from vox import colour, hue, paths, phones, sing, timbre, tint, tone, tone_read  # noqa: E402
from vox.colour import Colour, asked  # noqa: E402
from vox.data import Timeline  # noqa: E402
from vox.stage import Piece  # noqa: E402

NOTES = {"D3": 50, "A3": 57, "D4": 62}  # what sung() sings
AT = np.array([colour._height(k) for k in NOTES])
AS_LOUD = -14.0  # as the pictures of sung() are, more or less


@cache
def _anybody(vowel: str, f0: float) -> np.ndarray:
    h = timbre.height(np.array([f0]))
    u = hue.usual(np.array([phones.ID[vowel]]), h, np.array([AS_LOUD]))
    return np.r_[u[0, :-1], hue.beyond(u, h)]


def anybody(f: float, vowel: str, f0: float) -> float:
    """dB of the overtones of singers in general: the vowels of the voice in test_colour are nobody's."""
    u = _anybody(vowel, float(f0))
    return np.interp(np.log2(f), timbre.AT, u[:-1]) + u[-1] * (f < 1.5 * f0)


def dressed(m: np.ndarray, f: dict, st: sing.Style, **how) -> np.ndarray:
    return sing.Singer.dressed(torch.from_numpy(m)[None], f, st, **how)[0].numpy()


def style(what, **more) -> sing.Style:
    return sing.Style(colour=dict(tone=what) | more)


def numbers(m: np.ndarray, f: dict, at: np.ndarray = AT) -> np.ndarray:
    return tone.Sung.of(m, f, at).numbers()


def test_what_a_picture_says_is_what_the_sound_has() -> None:
    """The overtones of these voices are known, so the numbers can be counted out."""
    for ring, bright, first in ((0, 0, 0), (8, 0, 6), (0, -2, 0)):
        m, f = sung(ring=ring, bright=bright, first=first)
        q = np.flatnonzero(timbre.held(f, len(m)))[::7]
        want = []
        for p, f0 in zip(f["ph"][q], f["f0"][q].astype(float)):
            hz = np.arange(1, 90) * f0
            db = np.array([throat(x, phones.SYMBOLS[p], f0) for x in hz]) + first * (hz == f0)
            db += np.interp(np.log2(hz), np.log2([1900, 2400, 3600, 4600]), [0, ring, ring, 0])
            db += bright * np.clip(np.log2(hz / 800), -2, np.log2(10))
            low, high, ringing, under = (10 * np.log10((10 ** (db / 10))[(hz >= a) & (hz < b)].sum()) for a, b in (
                (60, 1000), (1000, 5000), (2400, 3600), (60, 2000)))
            want.append((db[0] - db[1], high - low, ringing - under))
        off = tone.marks(m[q], f["f0"][q]) - want
        assert np.abs(np.median(off, 0)).max() < 1.2 and np.percentile(np.abs(off), 90) < 2.5


def test_every_note_gets_the_numbers_that_are_asked_for_it() -> None:
    m, f = sung()
    want = {"D3": dict(fundamental=-4, treble=-12, ring=-15), "A3": dict(fundamental=0, treble=-13, ring=-14),
            "D4": dict(fundamental=10, treble=-12, ring=-17)}
    assert np.abs(numbers(m, f) - [list(d.values()) for d in want.values()]).max() > 4
    x = dressed(m, f, style(want))
    assert np.abs(numbers(x, f) - [list(d.values()) for d in want.values()]).max() < 0.7
    q = timbre.held(f, len(m))
    assert np.abs(timbre.level(x[q]) - timbre.level(m[q])).max() < 0.5  # and no vowel is louder or softer by it


def test_between_two_notes_one_goes_over_into_the_other() -> None:
    m, f = sung()
    x = dressed(m, f, style({"D3": dict(ring=-20), "D4": dict(ring=-8)}))
    low, middle, high = numbers(x, f)[:, 2] - numbers(m, f)[:, 2]
    assert low < middle < high
    assert middle == pytest.approx(low + (high - low) * 7 / 12, abs=1.5)


def test_what_is_not_said_is_left_as_it_is() -> None:
    m, f = sung()
    d = tone.found({"ring": -10}, m, f)
    assert d.x[0, 2] and not d.x[0, :2].any()
    before, after = numbers(m, f), numbers(dressed(m, f, style(dict(ring=-10))), f)
    assert np.abs(after[:, 0] - before[:, 0]).max() < 0.5
    assert np.average(after[:, 2]) == pytest.approx(-10, abs=1.5)


@pytest.mark.parametrize("notes", [(50, 57, 62), (74, 79, 84)])
def test_a_number_changes_what_singers_change_who_differ_in_it(notes) -> None:
    """And not what no singer has, a tilt that goes on up to 16 kHz."""
    m, f = sung(notes=notes, who=anybody)
    at, q = (np.array(notes) - 60) / 12, timbre.held(f, len(m))
    was = numbers(m, f, at)
    for i in range(3):
        goal = tone.written(at, was + 5 * np.eye(3)[i])
        x = dressed(m, f, style(goal))
        if max(notes) < 72:  # above, only the first overtone is below 1 kHz, and no number goes without the others
            assert np.abs(numbers(x, f, at) - was - 5 * np.eye(3)[i]).max() < 0.4
        d = 8.686 * np.abs((x - m)[q].mean(0))
        assert d[(timbre.BANDS > 5000) | (timbre.BANDS < 100)].max() < 5


def test_whoever_reads_cards_of_new_singers_has_the_same_dials(monkeypatch) -> None:
    """The numbers would otherwise mean something else on every machine."""
    was = tone.ways(AT)
    monkeypatch.setattr(hue.Palette, "load", staticmethod(lambda name="cards": pytest.fail("cards of this machine")))
    tone._ways.cache_clear()
    assert np.array_equal(tone.ways(AT), was)


def test_whoever_sings_it_arrives_at_the_same_place() -> None:
    want, people = {"A3": dict(fundamental=3, treble=-13, ring=-16)}, ({}, dict(ring=9), dict(bright=-1, first=4))
    before = [numbers(*sung(**d), AT[1:2]) for d in people]
    after = [numbers(dressed(*sung(**d), style(want)), sung(**d)[1], AT[1:2]) for d in people]
    assert np.ptp(before, 0).min() > 5 and np.ptp(after, 0).max() < 1


def test_a_text_full_of_i_is_not_a_bright_voice() -> None:
    of = {w: sung(words=w, times=10 // len(w), who=anybody) for w in ("aeiou", "i", "u")}
    raw = {w: tone.marks(m, f["f0"])[timbre.held(f, len(m)) & (f["f0"] == f["f0"][LONG])] for w, (m, f) in of.items()}
    assert raw["i"][:, 2].mean() - raw["u"][:, 2].mean() > 12
    got = [numbers(m, f | dict(loud=np.full_like(f["loud"], AS_LOUD)), AT[1:2])[0] for m, f in of.values()]
    assert np.ptp(got, 0).max() < 4


def test_what_is_read_can_be_written_back() -> None:
    there, (m, f) = sung(ring=8, first=4), sung(bright=-1)
    got = tone.read(*there)
    x = dressed(m, f, style(got))
    again = tone.read(x, f)
    assert got.keys() == again.keys() and len(got) >= 2
    for k in got:
        assert np.allclose(list(got[k].values()), list(again[k].values()), atol=1.0)


def test_by_hand_comes_on_top() -> None:
    m, f = sung()
    plain, more = (numbers(dressed(m, f, style(dict(ring=-14), **d)), f)[:, 2] for d in ({}, dict(ring=4)))
    assert np.mean(more - plain) == pytest.approx(4, abs=0.8)
    st = style(dict(ring=-14), ring=4)
    assert tone.apart(st)[0].colour.hand == {} and st.colour.hand == {"ring": 4}


def test_a_part_that_is_sung_again_gets_what_the_whole_got() -> None:
    m, f = sung()
    a, c = 300, 900
    part = {k: v[a:c] for k, v in f.items()}
    st = style({"A3": dict(fundamental=3, ring=-10)}, ring=2)
    whole, alone = dressed(m, f, st), dressed(m[a:c], part, st, whole=(m, f))
    assert np.abs(alone[20:-20] - whole[a + 20:c - 20]).max() * 8.686 < 0.6


def test_the_line_goes_by_the_singer_and_then_by_the_height() -> None:
    low, middle, high = (np.array([48, 62, 70]) - 60) / 12
    assert [tone.kind([], x) for x in (low, middle, high)] == ["men", "women", "women"]
    assert tone.kind(["DE-Tenor-1"], middle) == "men" and tone.kind({"VS-f1": 1, "IT-Soprano-1": 1}, low) == "women"
    assert tone.kind(["DE-Tenor-1", "IT-Soprano-1"], middle) == "women"  # both: the height says it
    for name, lines in tone.styles().items():
        assert set(lines) == {"women", "men"}
        for k in tone.KINDS:
            at, goal = tone.asked(f"{name} {k}")
            assert (np.diff(at) > 0).all() and np.isfinite(goal).all()
    assert (tone.asked("opera", ["IT-Bass-1"], middle)[1] == tone.asked("opera tenor")[1]).all()


def test_the_schools_are_what_the_command_makes_of_the_singers() -> None:
    if not (paths.SETS / "vs").exists():
        pytest.skip("the packed set of VocalSet is not here")
    assert tone_read.table(Timeline(["vs"])) == tone.styles()


def test_who_sings_softly_is_not_asked_for_the_ring_of_full_voice() -> None:
    m, f = sung()
    soft = f | dict(loud=f["loud"] - 12)
    off = numbers(m, soft) - numbers(m, f)
    assert (off[:, 1:] > 1).all() and (off[:, 0] < -1).all()  # so much nearer is it to what is asked for


def test_the_singers_of_a_choir_are_different_people() -> None:
    one, two, again = (tone.asked({"like": "choir alto", "vary": 1}, seed=k)[1] for k in (1, 2, 1))
    assert (one == again).all() and np.abs(one - two).max() > 0.5
    off = one - tone.asked("choir alto")[1]
    assert np.abs(off).max() <= 1.5 * tone.APART.max() and np.allclose(off, off[0])  # at all heights the same


@pytest.mark.parametrize("what, why", [
    ("operetta", "no card of 'operetta'"), ("opera countertenor", "countertenor"), ({"H4": {"ring": -3}}, "no note"),
    ({"F4": {"rign": -3}}, "'rign'"), ({"like": "early", "ring": 2}, "'vary'"), ({}, "a tone is"), (7, "a tone is"),
    ({"ring": "6"}, "ring .* number, not '6'"), ({"F4": 3}, "3 in F4 .* which number"),
    ({"like": "early", "vary": "much"}, "vary .* number")])
def test_a_slip_of_the_pen_is_told(monkeypatch, what, why) -> None:
    nobody = {k: np.zeros((0, 1, 1)) for k in ("way", "heard", "facts", "known")}
    monkeypatch.setattr(hue.Palette, "load", staticmethod(lambda name="cards": hue.Palette(
        nobody | dict(names=np.array([]), shape=np.zeros((2, 3))))))
    with pytest.raises(ValueError, match=why):
        asked({"tone": what})


def test_the_line_of_a_school_can_be_looked_at(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["tone", "early tenor", "--out", str(tmp_path / "mine.json")])
    tone.main()
    there = json.loads((tmp_path / "mine.json").read_text())
    assert there == json.loads(capsys.readouterr().out) and len(there) > 2
    at, goal = tone.asked("early tenor")
    assert np.allclose(tone.asked(there)[0], at, atol=1 / 24) and np.allclose(tone.asked(there)[1], goal, atol=0.05)


def test_files_are_read_when_they_are_named(tmp_path) -> None:
    """A style is kept with a rendering, and may be opened again somewhere else."""
    numbers_ = {"F4": {"fundamental": 3.0, "treble": -6.0, "ring": -14.0}}
    (tmp_path / "anna-tone.json").write_text(json.dumps(numbers_))
    assert asked({"tone": "anna-tone.json"}, at=tmp_path).tone == numbers_
    card = colour.read(timbre.seen(*sung(ring=6)), "anna")
    replace(card, tone={"like": "early", "vary": 0.5}).save(tmp_path / "anna.json")
    back = asked("anna.json:0.5", at=tmp_path)
    assert back.tone == {"like": "early", "vary": 0.5} and back.amount == 0.5
    of = asked({"tone": {"like": "anna.json", "vary": 1}}, at=tmp_path).tone
    assert set(of["like"]) and all(set(d) == set(tone.NAMES) for d in of["like"].values())
    assert asked({"like": "anna.json", "tone": 0}, at=tmp_path).tone == 0


def test_a_card_has_about_the_tone_of_its_singer() -> None:
    m, f = sung(ring=6, first=3, who=anybody)
    at, got = tone._of_card(colour.read(timbre.seen(m, f), own=True))
    there = np.array([[np.interp(x, at, v) for v in got.T] for x in AT])
    assert np.abs(there - numbers(m, f)).max() < 4 and np.abs(there - numbers(m, f)).mean() < 2
    with pytest.raises(ValueError, match="only set by hand"):
        tone._of_card(Colour(hand={"ring": 3}))


def test_a_school_brings_its_tone_and_whatever_is_said_counts_more() -> None:
    def there(what, school, many=False):
        c = tone.by_school(asked(what) if what else None, school, many)
        return c.tone if c else None

    card = Colour(usual={"ring": 3.0}, heard=((0.0, 0.5, 1.0), (-30.0, -20.0, -10.0)))
    assert there(None, "early") == there(None, {"like": "early", "width": 0.3}) == "early"
    assert there(None, None) is None and there(None, {"width": 0.3}) is None
    assert there({"ring": 2}, "opera") == "opera"  # a dial comes on top
    assert there({"tone": 0}, "opera") == 0 and there({"tone": "choir"}, "opera") == "choir"
    assert tone.by_school(card, "opera", False).tone is None  # it has numbers of its own
    assert tone.by_school(replace(card, amount=0), "opera", False).tone == "opera"
    assert there(None, "choir", many=True) == {"like": "choir", "vary": 1}
    assert there({"tone": {"like": "early", "vary": 0}}, "choir", many=True) == {"like": "early", "vary": 0}
    assert there({"tone": 0}, "choir", many=True) == 0


def test_the_voice_is_left_alone_without_a_tone(monkeypatch) -> None:
    m, f = sung()
    monkeypatch.setattr(tone, "found", lambda *a, **k: pytest.fail("nobody asked for a tone"))
    for c in ({"ring": 3}, {"ring": 3, "tone": 0}):
        st = sing.Style(colour=c)
        want = tint.lay(st.colour, torch.from_numpy(m)[None], f)
        assert torch.equal(sing.Singer.dressed(torch.from_numpy(m)[None], f, st), want)


def test_too_little_to_measure_is_left_as_it_is() -> None:
    m, f = sung(words="a", times=1, notes=(57,))
    assert tone.found("opera", m, f) is None
    assert np.abs(dressed(m, f, style("opera")) - m).max() < 1e-5


def test_in_a_piece_every_row_has_the_tone_of_its_school(tmp_path, monkeypatch) -> None:
    (tmp_path / "piece.json").write_text(json.dumps({"style": {"school": "early"}, "singers": [
        {"part": "Cantus", "voices": ["IT-Soprano-1"]},
        {"part": "Bassus", "voices": ["IT-Bass-1", "IT-Bass-2"], "style": {"school": "choir"}},
        {"part": "Altus", "voices": ["DE-Soprano-1"], "colour": {"tone": 0}}]}))
    monkeypatch.setattr(Piece, "manner", property(lambda self: {}))
    p = object.__new__(Piece)
    p.dir, p.want = tmp_path, json.loads((tmp_path / "piece.json").read_text())
    one, two, three = p.want["singers"]
    assert p.style(one, 0).colour.tone == "early"
    assert p.style(two, 1).colour.tone == {"like": "choir", "vary": 1}
    assert p.style(three, 0).colour.tone == 0


def test_a_tone_is_no_noise_in_the_rests() -> None:
    """Only what is voiced is turned: a rest stays a rest, and an s an s."""
    m, f = sung()
    f = f | dict(ph=f["ph"].copy())
    f["ph"][300:360], f["ph"][420:480] = phones.ID[phones.SIL], phones.ID["s"]
    more = dressed(m, f, style(dict(ring=-6))) - m
    assert np.abs(more[310:350]).max() < 1e-6 and np.abs(more[430:470]).max() < 1e-6
    assert np.abs(more[200:280]).max() > 0.1

"""Rules of a tone: numbers that are asked for are there in the end, whoever sings. No model is needed."""

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_colour import LONG, hand, sung, throat  # noqa: E402

from vox import colour, hue, phones, sing, timbre, tint, tone, tone_read  # noqa: E402
from vox.audio import FPS  # noqa: E402
from vox.colour import Colour, asked  # noqa: E402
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
    return m + sing.Singer.over(torch.from_numpy(m)[None], f, st, **how) / 8.686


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
    d, way = tone.found({"ring": -10}, m, f), tone.ways(tone.STAIR)[:, 2]
    assert np.allclose(d.y, d.y[0, 0] / way[0, 0] * way)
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


@pytest.mark.parametrize("what", [{"A3": dict(fundamental=3, ring=-10)}, "opera"])
def test_a_part_that_is_sung_again_gets_what_the_whole_got(what) -> None:
    m, f = sung()
    a, c = 300, 900
    part = {k: v[a:c] for k, v in f.items()}
    st, kept = style(what, ring=2), f | dict(know_tech=np.zeros(1))  # not all that is kept goes by frames
    whole, alone = dressed(m, f, st), dressed(m[a:c], part, st, whole=(m, kept))
    assert np.abs(alone[20:-20] - whole[a + 20:c - 20]).max() * 8.686 < 0.6


def test_the_goal_goes_by_the_singer_and_then_by_the_height() -> None:
    low, middle, high = (np.array([50, 60, 70]) - 60) / 12
    assert [tone.kind([], x) for x in (low, middle, high)] == ["basses", "tenors", "women"]
    assert tone.kind(["DE-Tenor-1"], high) == "tenors" and tone.kind({"VS-f1": 1, "IT-Soprano-1": 1}, low) == "women"
    assert tone.kind(["DE-Tenor-1", "IT-Soprano-1"], high) == "women"  # both: the height says it
    assert [tone.kind([f"VS-m{k}"], high) for k in (1, 3, 10, 11)] == ["basses", "tenors", "basses", "tenors"]
    for name in tone.SCHOOLS:
        for k, who in tone.KINDS.items():
            assert np.array_equal(tone.asked(f"{name} {k}")[0].way, timbre.trained()[who]["way"])


@cache
def trained(what: str) -> Callable:
    """dB of the overtones of trained singers."""
    who = tone.asked(what)[0]

    @cache
    def more(vowel: str, f0: float) -> np.ndarray:
        h = timbre.height(np.array([f0]))
        x = who.rows(np.array([phones.ID[vowel]]), h, np.array([AS_LOUD]))
        return np.r_[(x @ who.way)[0], timbre.beyond(np.column_stack([x @ who.way, x @ who.first]), h)]

    def one(f: float, vowel: str, f0: float) -> float:
        u = more(vowel, float(f0))
        return anybody(f, vowel, f0) + np.interp(np.log2(f), timbre.AT, u[:-1]) + u[-1] * (f < 1.5 * f0)
    return one


def beside(goal: timbre.General, m: np.ndarray, f: dict) -> tuple[np.ndarray, np.ndarray]:
    """dB by which every note of a picture is beside trained singers, over its vowels: the spectrum from the second
    overtone on, without its level, and the first overtone against the second."""
    x = goal.against(timbre.seen(m, f))
    note, d = np.round(60 + 12 * x.h), np.where(timbre.POINTS < 880 * 2 ** (x.h[:, None] - 0.75), np.nan, x.d)
    d = np.array([d[note == n].mean(0) for n in np.unique(note)])
    return np.abs(d - np.nanmean(d, 1, keepdims=True)), np.abs([x.first[note == n].mean() for n in np.unique(note)])


@pytest.mark.parametrize("notes, what", [((50, 57, 62), "opera bass"), ((62, 67, 72), "early soprano")])
def test_whoever_sings_has_what_trained_singers_have(notes, what) -> None:
    """Not only the three numbers but the whole spectrum, taken over the vowels of a note."""
    goal = tone.asked(what)[0]
    for d in (dict(ring=9), dict(bright=-1, first=8), dict(first=-6)):
        m, f = sung(notes=notes, who=trained(what), **d)
        (was, first), (now, last) = (beside(goal, x, f) for x in (m, dressed(m, f, style(what))))
        assert max(np.nanmean(was), first.mean()) > 2.5
        assert np.nanmean(now) < 0.7 and last.max() < 1


def spoken(m: np.ndarray, f: dict, words: str = "nlvz") -> tuple[np.ndarray, dict]:
    """The same, but every vowel ends in a consonant, which has 12 dB less above 1 kHz."""
    at, k = np.arange(len(m)) % LONG, np.arange(len(m)) // LONG
    q = at >= LONG - 15
    ph = np.where(q, np.array([phones.ID[p] for p in words])[k % len(words)], f["ph"])
    since, until = np.where(q, at - LONG + 15, at), np.where(q, LONG - 1 - at, LONG - 16 - at)
    return (m - 12 / 8.686 * (q[:, None] & (timbre.BANDS > 1000))).astype(np.float32), f | dict(
        ph=ph, since=since.astype(np.float32), until=until.astype(np.float32))


@pytest.mark.parametrize("how", [dict(tone="opera bass"), dict(chest=2), dict(fundamental=-8, ring=4)])
def test_voiced_consonants_go_with_their_vowels(how) -> None:
    """Nearly all that an n has is its first overtone. In an aria for bass n and m came out 7 dB too soft by it, and
    then, raised as a whole, 5 dB too bright."""
    m, f = spoken(*sung(first=8, who=anybody))
    x = dressed(m, f, sing.Style(colour=how))
    here = np.minimum(f["since"], f["until"]) >= 4
    louder, first = timbre.level(x) - timbre.level(m), timbre.first(x, f["f0"]) - timbre.first(m, f["f0"])
    above = 8.686 * (x - m)[:, timbre.BANDS > 3000].mean(1)
    a = here & timbre.VOWEL[f["ph"]]
    assert first[a].mean() < -5
    for p in "nlvz":
        q = here & (f["ph"] == phones.ID[p])
        assert np.abs(louder[q]).max() < 1 and first[q].mean() == pytest.approx(first[a].mean(), abs=1.5), p
        if p in "nl":
            assert above[q].mean() < above[a].mean() + 0.5, p
        else:  # that is hiss
            assert np.abs(above[q]).max() < 0.5, p


def test_a_card_too_leaves_voiced_consonants_as_loud_as_they_were() -> None:
    m, f = spoken(*sung(first=8))
    card = colour.read(timbre.seen(*sung(first=-3, bright=1)), own=True)
    x = m + tint.gain(card, m, f) / 8.686
    q = (np.minimum(f["since"], f["until"]) >= 4) & tint.VOICED[f["ph"]]
    assert np.abs(timbre.level(x) - timbre.level(m))[q].max() < 1 < 8.686 * np.abs(x - m)[q].max()


def test_who_sings_softly_half_of_the_time_is_known_by_the_other_half() -> None:
    m, f = sung(who=anybody)
    f = f | dict(loud=np.full(len(m), AS_LOUD))
    soft = sung(who=anybody, bright=-2, first=8)[0] - 12 / 8.686
    both = np.concatenate([m, soft.astype(np.float32)]), {k: np.concatenate([v, v]) for k, v in f.items()}
    both[1]["loud"] = np.r_[f["loud"], f["loud"] - 12]
    one, two = (tone.found("opera bass", *x).y for x in ((m, f), both))
    assert np.abs(one - two).max() < 1


def test_the_lower_the_voice_the_more_ring_it_is_asked_for() -> None:
    """On the same note, C4. So it is in the recordings, and whoever reads the goals again should find it again."""
    def ring(kind: str) -> float:
        g, ph, loud = timbre.General.trained(timbre.trained()[kind]), np.array(tone.EVEN), np.full(5, tone.LOUD)
        more = g.rows(ph, np.zeros(5), loud) @ np.column_stack([g.way, g.first])
        return tone.of_curves(hue.usual(ph, np.zeros(5), loud) + more, np.zeros(5))[:, 2].mean()
    assert ring("basses") > ring("tenors") + 3 > ring("women") + 6


def test_whoever_is_too_far_away_comes_nearer(capsys) -> None:
    """15 dB is the most that anything is moved; a singer without any ring needs 20."""
    goal, (m, f) = tone.asked("opera bass")[0], sung(who=anybody, bright=-1, first=8)
    (was, first), (now, last) = (beside(goal, x, f) for x in (m, dressed(m, f, style("opera bass"))))
    assert np.nanmean(now) < 0.4 * np.nanmean(was) and last.max() < 0.7 * first.max()
    told = capsys.readouterr().out
    assert any(f"does not come off at {n}:" in told for n in ("D#3", "A3", "D#4")), told  # near what is sung
    assert np.abs(tone.found("opera bass", m, f).y[:, :-1]).max() <= tone.MOST  # or it would go on for ever


def test_a_height_that_is_hardly_sung_takes_after_those_beside_it() -> None:
    h, there = np.repeat([-0.5, 0.0, 0.1], 1000), np.array([1.0, 5.0, 5.0]).repeat(1000)
    y = tone._by_height(h, np.column_stack([np.full(3000, np.nan), there + 1, there]))
    assert np.allclose(y[:, 0], y[:, 1])  # under the voice: as the next point above
    assert y[tone.HEIGHTS == -0.5, 2] == pytest.approx(1, abs=0.2)
    assert y[tone.HEIGHTS < -0.5, 2].max() < 3 and y[tone.HEIGHTS >= 0, 2].min() > 4.5
    assert np.isfinite(tone._by_height(h[:9], np.ones((9, 2)))).all()  # however little is sung


def test_in_a_short_line_no_note_speaks_for_all() -> None:
    """The note with a few frames more than the others did once, and a line of 8 s got 2 dB too much everywhere."""
    h, there = np.repeat([-0.5, 0.0, 0.5], (12, 10, 11)), np.array([-4.0, 0.0, 4.0]).repeat((12, 10, 11))
    y = np.interp([-0.5, 0, 0.5], tone.HEIGHTS, tone._by_height(h, there[:, None])[:, 0])
    assert abs(y.mean()) < 0.5 and y[0] < -1 and y[2] > 1


@pytest.mark.parametrize("low, high", [(38, 90), (30, 32), (89, 91)])
def test_a_slide_gets_a_tone_too_and_what_nobody_else_sings(low, high) -> None:
    """A slide of a second stays on no note long enough for a louder half, and the goals end long before D♯6 and B1. In
    all three there was no number in what is laid over the voice, and then none in its sound."""
    m, f = sung(notes=(57,), words="a", times=2)
    n = len(m)
    f = f | dict(f0=440 * 2 ** ((np.linspace(low, high, n) - 69) / 12), since=np.arange(n), until=n - 1 - np.arange(n))
    more = 8.686 * (dressed(m, f, style("opera")) - m)
    assert np.isfinite(more).all() and np.abs(more).max() > 1


def test_what_sets_the_vowels_apart_is_left_to_the_voice() -> None:
    """Words live by it."""
    m, f = sung(who=anybody)
    more, q = 8.686 * (dressed(m, f, style("opera")) - m), timbre.held(f, len(m)) & (f["f0"] == f["f0"][LONG])
    by = np.array([more[q & (f["ph"] == phones.ID[v])].mean(0) for v in "aeiou"])
    by -= by[:, 30:90].mean(1, keepdims=True)  # each stays as loud as it was
    assert np.abs(by - by.mean(0))[:, 10:].max() < 0.5 < np.ptp(by.mean(0))


@pytest.mark.parametrize("by", ["tone", "chest"])
def test_a_vibrato_is_not_heard_in_the_timbre(by, monkeypatch) -> None:
    """Not even where the ring grows by 2 dB from semitone to semitone."""
    def steep(h: np.ndarray) -> np.ndarray:
        ring = np.interp(timbre.AT, np.log2([1900, 2400, 3600, 4600]), [0, 24, 24, 0])
        return np.column_stack([h[:, None] * ring, 0 * h])
    m, f = sung(notes=(57,), words="a", times=3)
    f = f | dict(f0=f["f0"] * 2 ** (np.sin(2 * np.pi * 6 * np.arange(len(m)) / FPS) / 12))  # a semitone up and down
    monkeypatch.setattr(tint, "chest", steep)
    more = tone.laid(tone.Curves(tone.HEIGHTS, steep(tone.HEIGHTS)), m, f) if by == "tone" else tint.gain(
        hand(chest=1), m, f)
    ring = more[20:-20, np.abs(timbre.BANDS - 3000).argmin()] - more[20:-20, np.abs(timbre.BANDS - 1000).argmin()]
    assert ring.mean() == pytest.approx(-6, abs=0.5) and np.ptp(ring) < 1.5


def test_singers_of_ones_own_choice(tmp_path) -> None:
    """A file like trained.json, of recordings that are only for oneself."""
    d = json.loads(json.dumps({k: timbre.trained()[k] for k in ("women", "tenors")}))
    for r in d["tenors"]["way"][:1]:
        r[:] = [v + 3 * (k == 13) for k, v in enumerate(r)]
    (tmp_path / "mine.json").write_text(json.dumps(d))
    mine = asked({"tone": {"like": "mine.json", "vary": 1}}, at=tmp_path).tone
    assert mine["like"] == d
    assert tone.asked(mine, ["DE-Tenor-1"])[0].way[0][13] == pytest.approx(timbre.trained()["tenors"]["way"][0][13] + 3)
    with pytest.raises(ValueError, match="nothing of basses, only of women, tenors"):
        tone.asked(mine, ["IT-Bass-1"])
    del d["tenors"]["heard"], d["tenors"]["vowels"]
    (tmp_path / "mine.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="lacks heard, vowels of tenors"):  # and not when all has been sung
        asked({"tone": {"like": "mine.json"}}, at=tmp_path)


def test_beyond_what_was_heard_nothing_goes_on() -> None:
    g = timbre.General.trained(timbre.trained()["women"])
    a = np.full(3, phones.ID["a"])
    low, high = g.heard[0]
    x = g.rows(a, np.array([high, high + 0.5, high + 1]), np.array([-20.0, -20, -20])) @ g.way
    y = g.rows(a, np.array([low, low, low - 1]), np.array([-60.0, -80, -80])) @ g.way
    assert max(np.ptp(x, 0).max(), np.ptp(y, 0).max()) < 1e-9


def _voices(rng: np.random.Generator) -> tuple[dict, np.ndarray, np.ndarray]:
    """Six women, each with a colour of her own, who sing songs, and in three ways with more or less of one thing."""
    goes, usual = rng.normal(size=26) * 0.5, np.r_[rng.normal(size=24) * 3, 5.0, 0]
    goes[24], out = 1.0, {}
    for s in range(1, 7):
        way, ph = (v.repeat(400) for v in np.meshgrid([tone_read.SONG, "belt", "pp", "straight"],
                                                      [phones.ID[v] for v in "aeo"]))
        h = rng.uniform(0.2, 0.9, len(ph))
        much = np.select([way == "belt", way == "pp"], [-4.0, 4.0], 0.0)
        y = usual + much[:, None] * goes + rng.normal(size=26) * 0.3 + rng.normal(size=(len(ph), 26)) * 0.5
        out[f"VS-f{s}"] = dict(way=way, ph=ph, h=h, loud=rng.normal(-20, 4, len(ph)), y=y, numbers=y[:, 23:26])
    return out, usual, goes


def test_how_the_goals_were_read() -> None:
    singers, usual, goes = _voices(np.random.default_rng(3))
    d = tone_read.usual(singers, dict.fromkeys(singers, 1), (tone_read.SONG,))
    g = timbre.General.trained(json.loads(json.dumps(d)))
    a = g.rows(np.array([phones.ID[v] for v in "aeo"]), np.full(3, 0.5), np.full(3, -20.0))
    assert g.vowels == sorted("aeo", key=phones.ID.get)
    assert np.abs(a @ g.way - usual[:24]).max() < 0.5 and np.abs(a @ g.first - 5).max() < 0.5  # as in songs
    assert all(d["treble"] == pytest.approx(5, abs=0.5) for d in d["numbers"].values())
    step = np.array(tone_read.chest(singers)["way"])[tone_read.NOTES == 68][0]
    much = np.std([-4, 0, 4])  # as far as each goes from one way to the next
    assert step[-1] == pytest.approx(-much, abs=0.1) and np.abs(step[:-1] + much * goes[:24]).max() < 0.3


def test_who_sings_softly_is_not_asked_for_the_ring_of_full_voice() -> None:
    m, f = sung()
    soft = f | dict(loud=f["loud"] - 12)
    off = numbers(m, soft) - numbers(m, f)
    assert (off[:, 1:] > 1).all() and (off[:, 0] < -1).all()  # so much nearer is it to what is asked for


def test_the_singers_of_a_choir_are_different_people() -> None:
    one, two, again = (tone.asked({"like": "choir alto", "vary": 1}, seed=k)[2] for k in (1, 2, 1))
    assert (one == again).all() and np.abs(one - two).max() > 0.5
    assert 0 < np.abs(one).max() <= 1.5 * tone.APART.max() and not tone.asked("choir alto")[2].any()
    m, f = sung()
    alike, a, b = (tone.found(w, m, f, seed=k) for w, k in (
        ("choir bass", 1), ({"like": "choir bass", "vary": 1}, 1), ({"like": "choir bass", "vary": 1}, 2)))
    assert np.abs(a.y - alike.y).max() > 0.5 and np.abs(a.y - b.y).max() > 0.5


@pytest.mark.parametrize("what, why", [
    ("operetta", "no card of 'operetta'"), ("opera countertenor", "countertenor"), ({"H4": {"ring": -3}}, "no note"),
    ({"F4": {"rign": -3}}, "'rign'"), ({"like": "early", "ring": 2}, "'vary'"), ({}, "a tone is"), (7, "a tone is"),
    ({"ring": "6"}, "ring .* number, not '6'"), ({"F4": 3}, "3 in F4 .* which number"),
    ({"women": 3}, "lacks air, first, heard, vowels, way of women"),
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
    assert all(set(d) == set(tone.NAMES) for d in there.values())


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
        assert np.array_equal(sing.Singer.over(torch.from_numpy(m)[None], f, st), tint.gain(st.colour, m, f))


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

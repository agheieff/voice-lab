"""Which syllable carries a word, what that does to its time, and players who follow a recitative."""

import json

import numpy as np
import pytest

from vox import declaim, phones, rubato, score, sing, stress, timing, words
from vox.paths import MODELS, RAW
from vox.stage import Piece

english = pytest.mark.skipif(not (RAW / f"lexicon/{words.DICTS['en']}.dict").exists(), reason="python -m vox.fetch")


def line(text: str, lang: str, dur: float = 1.0, rests: tuple = ()) -> score.Song:
    """One note to a syllable: "Be-lin-da, come"; a rest of two quarters after the syllables in rests."""
    notes, q = [], 0.0
    for w in text.split():
        part = w.split("-")
        for k, s in enumerate(part):
            notes.append(dict(q=q, dur=dur, midi=60, lyric=s, join=k + 1 < len(part)))
            q += dur + 2 * (len(notes) - 1 in rests)
    return score.build(notes, lang, score.Clock([(0, 60)]))


@pytest.mark.parametrize("word, lang, n, main", [
    ("tempeste", "it", 3, 1), ("anima", "it", 3, 0), ("città", "it", 2, 1), ("porto,", "it", 2, 0),
    ("Dominus", "la", 3, 0), ("miserere", "la", 4, 2), ("beatus", "la", 3, 1), ("corazón", "es", 3, 2),
    ("canto", "es", 2, 0), ("gegangen", "de", 3, 1), ("allein", "de", 2, 1)])
def test_the_syllable_that_carries_a_word(word, lang, n, main):
    assert np.argmax(stress.of(word, lang, ["a"] * n)) == main


def test_mute_and_small_words_and_a_word_of_ones_own():
    assert stress.of("belle", "fr", ["ɛ", "ə"]) == [1, -1]
    assert stress.of("the", "en", ["ə"]) == [0] == stress.of("thy", "en", ["aɪ"])
    assert stress.of("belinda", "xx", ["ɪ", "ɪ", "a"], {"belinda": 2}) == [0, 1, 0]
    assert stress.of("gibberishly", "en", ["a", "a", "a"]) is None


def test_two_words_on_one_vowel_are_judged_each_by_itself():
    assert stress.of("tempeste~il", "it", ["e", "e", "ei"]) == [0, 1, 0]
    assert stress.of("legno~in", "it", ["e", "oi"]) == [1, 0]


def test_the_words_move_time_from_one_syllable_to_another_but_make_none():
    s = line("se poi sal-vo giun-ge por-to", "it", 0.5)
    x = declaim.reasons(s.syllables, s.words, stress.syllables(s))
    d = np.full(len(s.syllables), 0.5)
    h = declaim.habits(declaim.SUNG, "it")
    f = declaim.stretch(d, [1] * len(d), x, h)
    assert (f * d).sum() == pytest.approx(d.sum())
    assert f[2] > f[0]  # l and v before the next vowel, not p alone
    assert declaim.stretch(d, [1] * len(d), x, h, 0) == pytest.approx(1)


def test_a_long_note_gives_and_a_run_does_not():
    h = declaim.SUNG["en"]
    d, x = np.array([0.5, 2.0, 0.5]), {k: np.zeros(3) for k in h}
    assert declaim.stretch(d, [1, 1, 1], x, h)[1] < 0.95
    assert declaim.stretch(d, [1, 4, 1], x, h)[1] == pytest.approx(1)


@english
def test_consonants_are_firmer_before_a_strong_syllable():
    s = line("the hand of dark-ness", "en")
    weak, strong = 1.10, 1.35
    assert declaim.firm(s) == pytest.approx([weak, strong, weak, strong, weak])
    assert declaim.firm(s, 0.5) == pytest.approx(declaim.firm(s) ** 0.5)
    assert declaim.firm(s, 0) == pytest.approx(1)


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="python -m vox.fetch")
@pytest.mark.parametrize("text, lang", [("shake the cloud from off thy brow", "en"),
                                        ("se poi sal-vo giun-ge por-to", "it")])
def test_firm_consonants_take_time_from_what_is_before_them_and_move_no_vowel(text, lang):
    s, model = line(text, lang, 0.7, rests=(2,)), timing.load("time2")
    with_, without = (sing.plan(s, *model, sing.Style(firm=k), lead=0.9) for k in (1.0, 0.0))

    def starts(rec: dict, core: bool) -> list[float]:
        return [t for t, p in zip(rec["t0"], rec["ph"]) if p not in (phones.SIL, phones.BREATH)
                and (p in phones.SYLLABIC) == core]

    assert with_["starts"] == without["starts"]  # every note has its vowel there; a glide (poi) may give way
    assert {t for t, _ in with_["starts"]} <= {round(t, 4) for t in starts(with_, True)}
    a, b = starts(with_, False), starts(without, False)
    assert len(a) == len(b) and all(x <= y + 1e-3 for x, y in zip(a, b)) and min(np.subtract(a, b)) < -0.01
    air = [next(t for t, p in zip(r["t0"][5:], r["ph"][5:]) if p in (phones.SIL, phones.BREATH))
           for r in (with_, without)]
    assert air[0] == pytest.approx(air[1])  # the vowel before a breath ends when it did


def test_words_are_silent_at_nought_and_never_far_from_the_beat():
    s = line("da tem-pes-te le-gno fran-to se poi sal-vo giun-ge por-to " * 4, "it", 0.5)
    assert rubato.free(s, 0, words=0) is s
    free = rubato.free(s, 0, words=1.0)
    off = np.array([a.notes[0][0] - b.notes[0][0] for a, b in zip(free.syllables, s.syllables)])
    assert 0.01 < np.abs(off).max() < 0.2
    assert abs(np.corrcoef(off[:-6], off[6:])[0, 1]) < 0.7 and abs(off.mean()) < 0.03  # they come back


@english
def test_players_follow_a_recitative_and_a_long_rest_is_their_own():
    s = line("Thy hand, Be-lin-da, dark-ness shades me", "en", 1.0, rests=(4,))
    c = score.Clock([(0, 60)])
    new = declaim.speak(s, c, [(0, 100, 1.0)])
    on = np.array([new(y.at[0]) for y in s.syllables])
    assert (np.diff(new.sec) >= 0).all() and new(0) == c(0) and new(11) == pytest.approx(c(11))
    assert np.ptp(np.diff(on)[:4]) > 0.1  # equal notes are no longer equal
    assert on[5] - on[4] > 1.4  # 0.8 s of the rest are not the singer's
    assert declaim.speak(s, c, [(0, 100, 0.0)]) is c


@english
def test_every_phrase_of_a_recitative_has_its_own_pace():
    """What is written in long notes goes on a little more, beside short ones; a stop without a rest waits."""
    notes = [dict(q=float(q), dur=d, midi=60, lyric=w, join=False) for q, d, w in [
        (0, 2, "shades"), (2, 2, "shades"), (4, 2, "shades"), (6, 2, "shades."), (8, .5, "shades"), (8.5, .5, "shades"),
        (9, .5, "shades"), (9.5, .5, "shades")]]
    s, c = score.build(notes, "en", score.Clock([(0, 60)])), score.Clock([(0, 60)])
    new = declaim.speak(s, c, [(0, 100, 1.0)])
    d = np.diff([new(y.at[0]) for y in s.syllables])
    assert d[4:].mean() > 0.26 * d[1] and d[3] > 1.2 * d[1]


@english
def test_weak_syllables_of_a_recitative_go_straight_to_their_notes():
    s = line("the hand of dark-ness", "en", rests=(1,))
    assert declaim.approach(s) == []  # not a recitative
    for y, m in zip(s.syllables, (60, 62, 62, 62, 60)):
        y.spoken, y.notes = True, [(y.notes[0][0], m)]
    a = {d["n"]: d for d in declaim.approach(s)}
    assert a[1] == dict(n=1, scoop=0) and a[3] == dict(n=3, scoop=0)  # the first of a phrase
    assert a[4]["scoop"]["from"] < 0 and 2 not in a
    assert a[5]["scoop"] == 0 and a[5]["slide"]["ms"] < 100  # from the note before, but quickly
    assert declaim.ways(s)[0] == (0.0, 0.03) and declaim.ways(s)[3][0] < 0  # the same for a schooled voice


XML = """<score-partwise><part-list><score-part id="P1"><part-name>Dido</part-name></score-part></part-list>
<part id="P1">{}</part></score-partwise>"""
BAR = """<measure number="{}"><attributes><divisions>1</divisions><time><beats>4</beats>
<beat-type>4</beat-type></time></attributes>{}</measure>"""
NOTE = """<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><lyric>
<syllabic>{}</syllabic><text>{}</text></lyric></note>"""


@english
def test_a_recitative_in_a_piece(tmp_path):
    said = [("single", "Thy"), ("single", "hand,"), ("begin", "dark"), ("end", "ness")]
    bars = "".join(BAR.format(k + 1, "".join(NOTE.format(*x) for x in said)) for k in range(2))
    (tmp_path / "score.musicxml").write_text(XML.format(bars))
    want = dict(lang="en", tempo=[["1", 60]], breaths={"*": []}, singers=[dict(part="Dido", voices=["EN-Alto-1"])])
    (tmp_path / "piece.json").write_text(json.dumps(want))
    assert Piece(tmp_path).clock()(2) == pytest.approx(2)
    (tmp_path / "piece.json").write_text(json.dumps(want | dict(recit=[["1", "2"]])))
    p = Piece(tmp_path)
    s, c = p.song("Dido"), p.clock()
    assert [y.spoken for y in s.syllables] == [True] * 4 + [False] * 4
    assert max(abs(c(q) - q) for q in (1, 2, 3)) > 0.02
    assert c(4) == pytest.approx(4) and c(6) == pytest.approx(6)  # bar 2 is in time
    assert [y.notes[0][0] for y in s.syllables][:4] == pytest.approx([c(q) for q in range(4)])
    asked = p.hand(p.want["singers"][0], s)["take"]
    assert {d["n"] for d in asked.notes} <= {1, 2, 3, 4} and asked.wish(1)["scoop"] == 0
    (tmp_path / "t.json").write_text(json.dumps(dict(notes=[dict(n=1, scoop=-100, tune=5)])))
    by_hand = p.hand(dict(p.want["singers"][0], take="t.json"), s)["take"]
    assert by_hand.wish(1) == dict(n=1, scoop={"from": -100}, tune=5)  # what is said by hand counts most
    assert p.hand(dict(p.want["singers"][0], style=dict(school="early")), s)["take"] is None  # the school does it
    free = rubato.free(s, 0.5, 1, words=1.0)
    assert [y.notes for y in free.syllables[:4]] == [y.notes for y in s.syllables[:4]]  # it is not bent twice


def test_a_syllable_that_carries_its_word_is_louder():
    s = line("la li-ber-tà a-mo-re", "it")
    la, li, ber, ta, a, mo, re = declaim.accents(s, 4.0)
    assert ta - ber == mo - re == 4 and la == li == a == -2
    assert not declaim.accents(s, 0.0).any() and declaim.accents(s, 4.0, {"amore": 3})[-1] == 2


def test_a_singer_who_is_hardly_free_is_not_late_after_many_notes():
    """Notes were kept apart by a tenth of a millisecond each, one after the other: the 600th came 60 ms late."""
    s = score.build([dict(q=k / 4, dur=0.25, midi=60 + k % 5) | (dict(lyric="a") if not k else {}) for k in range(600)],
                    "it", score.Clock([(0, 120)]))
    was, now = (np.array([t for t, _ in x.syllables[0].notes]) for x in (s, rubato.free(s, 1e-6)))
    assert np.abs(now - was).max() < 1e-3


def test_a_way_of_singing_sets_what_is_not_said_by_hand():
    st = sing.Style(way="declaimed", detach=2.0)
    assert (st.closed, st.detach, st.stay) == (1.0, 2.0, 1.0) and st.accents > 0
    st = sing.Style()
    assert (st.closed, st.detach, st.stay, st.accents) == (0, 0, 0, 0)
    assert sing.replace(sing.Style(way="declaimed"), seed=3).closed == 1
    with pytest.raises(ValueError, match="there is declaimed"):
        sing.Style(way="shouted")

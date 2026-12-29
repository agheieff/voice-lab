"""What can be checked without a graphics card: words, scores, the plan, the corrections, the room.

    pytest -q tests

What needs the dictionaries or the trained models is skipped until python -m vox.fetch has got them.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vox import (
    adopt,
    buzz,
    critic,
    ear,
    example,
    mend,
    mmconv,
    odd,
    pack,
    perform,
    phones,
    render,
    room,
    rubato,
    score,
    sing,
    slips,
    timing,
    traits,
    vocoder,
    voice,
    words,
)
from vox.audio import BANDS, FPS, HOP, SR, load, save
from vox.paths import MODELS, RAW
from vox.stage import Piece

SONGS = Path(__file__).resolve().parents[1] / "songs"

spelling = pytest.mark.skipif(not all((RAW / f"lexicon/{d}.dict").exists() for d in words.DICTS.values()),
                              reason="no dictionaries here")


@spelling
@pytest.mark.parametrize("lang, word, sounds", [
    ("la", "agnus", "a ɲ u s"), ("la", "excelsis", "ɛ k ʃ ɛ l s i s"), ("la", "qui", "k w i"),
    ("it", "figlio", "f i ʎ o"), ("it", "ghirlanda", "ɡ i r l a n d̪ a"), ("fr", "vous", "v u"),
    ("de", "nacht", "n a x t"), ("es", "hijo", "i x o"), ("ru", "спишь", "s pʲ i ʂ")])
def test_words(lang: str, word: str, sounds: str) -> None:
    assert words.transcribe(word, lang) == phones._nfc(sounds).split()


def test_latin_c_is_a_choice() -> None:
    assert words.latin("pacem")[2] == "tʃ"
    assert words.latin("pacem", hard_c=True)[2] == "k"


@spelling
def test_two_words_on_one_note() -> None:
    assert words.share(words.text(["t’ap", "pel", "le,\u00a0ô"], "fr"), 3) == [["t̪", "a"], ["p", "ɛ"], ["l", "o"]]
    assert words.share(words.text(["ri", "tor", "na~a"], "it"), 3)[-1] == ["n", "a", "a"]
    assert words.text(["rends", "moi"], "fr") == [*words.transcribe("rends", "fr"), *words.transcribe("moi", "fr")]


@spelling
def test_french_as_it_is_sung() -> None:
    said = {w: "".join(words.transcribe(w, "fr")) for w in ("dans", "nuit", "las", "plus", "vers", "hélas")}
    assert said == dict(dans="d̪ɑ̃", nuit="nɥi", las="lɑ", plus="ply", vers="vɛʁ", hélas="elɑs")
    linked = {"dans un": "z", "tes yeux": "z", "est un": "t̪", "mon âme": "n", "et un": "", "un haut": "", "un son": ""}
    assert {k: "".join(words.link(*k.split(), "fr")) for k in linked} == linked
    assert words.link("dans", "un", "it") == []


@spelling
def test_spanish_keeps_its_ends() -> None:
    said = {w: "".join(words.transcribe(w, "es")) for w in ("corazón", "paz", "canción")}
    assert said == dict(corazón="koɾason", paz="pas", canción="kansjon")


@spelling
def test_english_is_sung_and_not_spoken() -> None:
    """The dictionary has goo(d), no(t) and hwun first, by the alphabet."""
    want = dict(good="ɡʊd", one="wʌn", been="bɪn", to="tʰu", the="ðə", fit="fɪtʰ", wait="weɪtʰ", what="hwʌtʰ")
    want["don't"], want["not"] = "doʊntʰ", "nɑtʰ"
    assert {w: "".join(words.transcribe(w, "en")) for w in want} == want
    assert {w: "".join(words.transcribe(w, "en", 1)) for w in want} == want
    assert ["".join(words.transcribe("every", "en", n)) for n in (2, 3)] == ["ɛvɹi", "ɛvɝi"]


@spelling
def test_an_unknown_word_is_an_error() -> None:
    with pytest.raises(KeyError):
        words.transcribe("xqzw", "fr")


@spelling
def test_a_score_file_is_read_with_its_words() -> None:
    s, _ = render.song(SONGS / "apres/score.musicxml", "fr")
    assert "".join(p for y in s.syllables[:6] for p in y.ph).startswith("d̪ɑ̃")
    assert all(p in phones.ID for y in s.syllables for p in y.ph)
    ends = [(y, z) for y, z in zip(s.syllables, s.syllables[1:]) if y.breath]
    assert 12 < len(ends) < 22 and not any("".join(y.ph) == "kɔm" for y, _ in ends)  # nobody breathes after comme
    by_hand = Piece(SONGS / "apres").song("Voice")
    assert sum(x.ph != y.ph for x, y in zip(s.syllables, by_hand.syllables, strict=True)) < 8


def test_melisma_and_tie() -> None:
    n = [dict(q=0, dur=1, midi=60, lyric="a"), dict(q=1, dur=1, midi=60, tie=True), dict(q=2, dur=2, midi=62)]
    s = score.build(n, "la", score.Clock([(0, 60)]))
    assert len(s.syllables) == 1
    assert s.syllables[0].notes == [(0.0, 60), (2.0, 62)]
    assert s.length == pytest.approx(4)


def one_line(notes: str) -> str:
    return f"""<score-partwise>
        <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
        <part id="P1"><measure><attributes><divisions>1</divisions></attributes>{notes}</measure></part>
        </score-partwise>"""


def sung(text: str, more: str = "") -> str:
    return f"""<note><pitch><step>A</step><octave>3</octave></pitch><duration>2</duration>{more}
        <lyric><syllabic>single</syllabic><text>{text}</text></lyric></note>"""


def test_a_breath_mark_is_a_breath(tmp_path: Path) -> None:
    mark = "<notations><articulations><breath-mark/></articulations></notations>"
    for more, breath in (("", False), (mark, True)):
        (tmp_path / "x.musicxml").write_text(one_line(sung("[k a]", more) + sung("[t a]")), "utf-8")
        s, _ = render.song(tmp_path / "x.musicxml", "ja")
        assert [y.breath for y in s.syllables] == [breath, False]
        assert s.syllables[1].ph == ["t̪", "a"]  # as the Japanese labels have it


def test_a_compressed_score_is_read(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "x.mxl", "w") as z:
        z.writestr("META-INF/container.xml", """<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
            <rootfiles><rootfile full-path="in/x.xml"/></rootfiles></container>""")
        z.writestr("in/x.xml", one_line(sung("a")))
    s, _ = render.song(tmp_path / "x.mxl", "la", "Voice")
    assert [y.ph for y in s.syllables] == [["a"]]


@pytest.mark.parametrize("lyrics, part, says", [
    ("a", "Tenor", "there are: Voice"), ("", None, "no words"), ("", "Voice", "no words"), ("さ", None, "in brackets"),
    ("[k å]", None, "no sound")])
def test_mistakes_are_explained(tmp_path: Path, lyrics: str, part: str | None, says: str) -> None:
    (tmp_path / "x.musicxml").write_text(one_line(sung(lyrics)), "utf-8")
    with pytest.raises((KeyError, ValueError), match=says):
        render.song(tmp_path / "x.musicxml", "la" if lyrics in ("a", "") else "ja", part)


def test_the_first_note_needs_a_syllable() -> None:
    with pytest.raises(ValueError, match="first note"):
        score.build([dict(q=0, dur=1, midi=60), dict(q=1, dur=1, midi=60, lyric="a")], "la", score.Clock([(0, 60)]))


def test_an_excerpt_may_end_inside_a_word() -> None:
    n = [dict(q=0, dur=1, midi=60, lyric="no", join=True), dict(q=1, dur=1, midi=60, lyric="bis"),
         dict(q=2, dur=1, midi=60, lyric="pa", join=True)]
    s = score.build(n, "la", score.Clock([(0, 60)]))
    assert s.words == ["nobis", "pa"] and len(s.syllables) == 3


def test_sounds_are_given_for_whole_words() -> None:
    n = [dict(q=0, dur=1, midi=60, lyric="pa", join=True), dict(q=1, dur=1, midi=60, lyric="[k e m]", ph=list("kem"))]
    with pytest.raises(ValueError, match="every syllable"):
        score.build(n, "la", score.Clock([(0, 60)]))


def test_a_syllable_without_a_vowel_is_hummed() -> None:
    assert [sing._core(x.split()) for x in ("s t a r", "ɴ", "h m", "k n̩")] == [2, 0, 1, 1]
    with pytest.raises(ValueError):
        sing._core(["s"])


def test_long_rests_come_back() -> None:
    y = [score.Syllable(["a"], 0, [(1.0, 60)], 2.0), score.Syllable(["a"], 1, [(12.0, 60)], 13.0)]
    s, cuts = sing.fold(score.Song(y, "la", 13.0))
    assert s.syllables[1].notes[0][0] + sum(n for _, n in cuts) / FPS == pytest.approx(12.0)
    assert s.syllables[1].notes[0][0] - s.syllables[0].end <= 2.6


def note(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.arange(n), np.array([0]), np.full(n, 60.0)


def test_long_notes_keep_their_pitch_and_vibrato() -> None:
    t, first, pitch = note(800)
    drift, wave = np.where(t > 400, 1.5, -0.5), 0.5 * np.sin(2 * np.pi * 5.5 * t / FPS)
    out = sing._steady(drift + wave, first, pitch, 0.75)
    mean = np.convolve(out, np.ones(47) / 47, "valid")
    assert np.abs(mean[60:300]).max() < 0.5 and np.abs(mean[460:680]).max() < 0.5
    assert np.ptp(out[100:300]) == pytest.approx(1.0, abs=0.2)


def test_vibrato_is_told_from_a_slide() -> None:
    n = 200
    t = np.arange(n) / FPS
    since, note, held = np.arange(n) % 100, np.r_[np.full(100, 60), np.full(100, 64)], np.ones(n, bool)
    slide = note + 1.5 * np.exp(-since / 6)  # into every note from above
    assert perform.swing(slide + 0.4 * np.sin(2 * np.pi * 5.5 * t), held, note, since) == pytest.approx(0.4, rel=0.1)
    assert perform.swing(slide, held, note, since) < 0.05
    assert perform.swing(slide[:40], held[:40], note[:40], since[:40]) is None


def test_how_a_singer_sings_is_read_off_the_recordings() -> None:
    n, t = 240, np.arange(240) / FPS
    clips, f0 = [], []
    for k, (who, wide) in enumerate([("A", 0.1), ("A", 0.3), ("A", 0.3), ("B", 0.8), ("C", 0.0)]):
        clips.append(dict(singer=who, at=k * n, n=n))
        f0.append(440 * 2 ** ((k + wide * np.sin(2 * np.pi * 5.5 * t)) / 12))
    f = dict(ph=np.full(5 * n, phones.ID["a"]), voiced=np.ones(5 * n), note=np.repeat(np.arange(69, 74), n),
             n_since=np.tile(np.arange(n), 5), f0=np.concatenate(f0))
    f["ph"][4 * n:] = phones.ID["m"]
    tl = SimpleNamespace(clips=clips, f=f)
    assert perform.habit(tl, "A") == [69, 71, pytest.approx(0.3, abs=0.04)]
    assert perform.habit(tl, "B") == [72, 72, pytest.approx(0.8, abs=0.08)]
    assert perform.habit(tl, "C") == [73, 73, None]  # not a single long vowel


@pytest.mark.parametrize("wish", [0.1, 0.4, 0.9])
def test_the_vibrato_becomes_as_wide_as_wished(wish: float) -> None:
    def answer(told: float) -> float:  # hardly anything for a while, and then much
        return 0.05 + 1.2 / (1 + np.exp(-8 * (told - 1.0)))

    assert answer(sing.aim(answer, wish)) == pytest.approx(wish, abs=0.1 * wish + 0.03)
    assert sing.aim(lambda told: None, wish) == wish  # no long notes to tell it from


def test_a_vibrato_is_tried_all_over_the_song() -> None:
    held = np.zeros(6500, bool)
    held[100:300] = held[1200:2000] = held[4100:4900] = held[6100:6480] = True
    at = sing.places(held, size=1000, most=3)
    assert list(at[[0, -1]]) == [1000, 6499] and len(at) == 2500 and (np.diff(at) > 0).all()
    assert list(sing.places(held[:700])) == list(range(700))


def test_vibrato_has_a_limit() -> None:
    t, first, pitch = note(400)
    out = sing._steady(2.0 * np.sin(2 * np.pi * 5.5 * t / FPS), first, pitch, 0.75)
    assert 0.6 < np.ptp(out[100:300]) / 2 < 1.0


def test_dips_are_found() -> None:
    n = 200
    loud = np.full(n, -20.0)
    loud[90:100] = -32
    vowel, sound, turn = np.ones(n, bool), np.zeros(n, int), np.zeros(n, bool)
    (left, low, right, depth), = sing.sags(vowel, sound, turn, loud)
    assert left < 90 <= low < 100 <= right and depth == pytest.approx(12)


def test_the_clean_take_is_kept_and_mended() -> None:
    row = [("SP", 20), ("AP", 10), ("a", 90), ("s", 12), ("a", 90), ("SP", 20)]
    ph = np.array([phones.ID[p] for p, n in row for _ in range(n)])
    rest = np.isin(ph, sing.REST)
    clean = np.where(rest, -60.0, -20.0)
    holed = clean.copy()
    holed[70:80] = -45
    loud = np.stack([holed, clean])
    off, level, _ = sing.best(ph, np.array([0, 30]), (np.zeros_like(loud), loud, loud - 25))
    assert level[70:80].min() == pytest.approx(-20)


def test_two_vowels_of_a_word_are_one_line() -> None:
    ph, word = np.repeat([phones.ID["i"], phones.ID["a"], phones.ID["e"]], 40), np.repeat([1, 1, 2], 40)
    loud = np.full(120, -20.0)
    loud[34:46] = loud[74:86] = -55
    turn, noise = np.zeros(120, bool), loud - 25
    price = sing.accidents(ph, turn, np.zeros(120), loud, word) - sing.accidents(ph, turn, np.zeros(120), loud)
    assert price[:60].max() > 30 and price[60:].max() == 0
    sing.mend(ph, turn, loud, noise, word)
    assert loud[30:50].min() > -24 and loud[78:82].max() < -50  # "mia" goes on, but a word may begin anew


def test_a_hiccup_is_found_and_what_was_asked_for_is_not() -> None:
    ph, loud = np.full(100, phones.ID["a"]), np.full(100, -20.0)
    loud[60:70] = -40
    sound = loud.copy()
    sound[30:32] = -40
    y = np.repeat(10 ** (sound / 20), sing.HOP) * np.random.default_rng(1).choice([-1, 1], 100 * sing.HOP)
    (a, c, much), = sing.holes(y, ph, loud)
    assert (a, c) == (30, 32) and much == pytest.approx(20, abs=1)


def test_slips_are_found_where_they_are() -> None:
    ph, word, note = (np.repeat(x, [20, 40, 40, 20]) for x in (
        [phones.ID[p] for p in (phones.SIL, "i", "a", phones.SIL)], [-1, 1, 1, -1], [0, 60, 62, 0]))
    loud = np.where(note > 0, -20.0, -60)
    loud[56:64] = -45  # the plan itself falls in the middle of "mia"
    sound = loud.copy()
    sound[80:82] = -40  # and here only the voice
    y = np.repeat(10 ** (sound / 20), sing.HOP) * np.random.default_rng(1).choice([-1, 1], 120 * sing.HOP)
    (there, sudden), (here, planned) = slips.breaks(y, ph, word, loud)
    assert there in (80, 81) and sudden == pytest.approx(20, abs=1)
    assert 56 <= here < 64 and planned == pytest.approx(25, abs=2)
    f0 = np.where(note > 0, 440 * 2 ** ((note + 0.8 * (note == 62) - 69) / 12), 0)
    assert slips.beside(ph, note, f0) == [(20, pytest.approx(0, abs=0.1)), (60, pytest.approx(80, abs=0.1))]


def test_no_vowel_is_swallowed_beside_a_consonant() -> None:
    row = [("SP", 20), ("d̪|", 8), ("d̪", 2), ("o", 90), ("v", 8), ("e", 90), ("SP", 20)]
    ph = np.array([phones.ID[phones._nfc(p)] for p, n in row for _ in range(n)])
    clean = np.where(np.isin(ph, sing.REST), -60.0, -20.0)
    late, early, soft = clean.copy(), clean.copy(), clean.copy()
    late[30:42] = -42  # the o comes in late, the e goes early
    early[206:218] = -42
    soft[128:218] = -20 + 8 * np.linspace(-1, 1, 90)  # a swell is none of this
    price = [sing.accidents(ph, np.zeros(len(ph), bool), 0 * x, x).sum() for x in (clean, late, early, soft)]
    assert price == pytest.approx([0, 22, 0, 0])  # before a breath a vowel may die away
    early[108:120] = -42
    assert sing.accidents(ph, np.zeros(len(ph), bool), 0 * early, early).sum() == pytest.approx(22)
    for x in (late, early):
        sing.mend(ph, np.zeros(len(ph), bool), x, noise := x - 25)
        assert x[32] >= -26.5 and x[117] >= -26.5 and x[40] >= -22.5 and (noise < x - 20).all()


def test_the_straightest_take_is_not_the_best() -> None:
    row = [("SP", 20), ("a", 160), ("SP", 20)]
    ph = np.array([phones.ID[p] for p, n in row for _ in range(n)])
    note = np.where(np.isin(ph, sing.REST), 0, 60)
    wide = np.array([0.02, 0.35, 0.4, 0.45])[:, None]
    off = wide * np.sin(2 * np.pi * 5.5 * np.arange(200) / FPS)
    loud = np.tile(np.where(note > 0, -20.0, -60.0), (4, 1))
    loud[1:, 100:106] = -29  # the takes with a vibrato all have a small accident
    first = np.array([0, 20, 180])
    assert np.abs(sing.best(ph, first, (off, loud, loud - 25))[0]).max() < 0.1
    assert np.abs(sing.best(ph, first, (off, loud, loud - 25), note)[0]).max() > 0.3
    assert np.abs(sing.best(ph, first, (off, loud, loud - 25), note, 0.0)[0]).max() < 0.1


def test_no_long_note_stands_still_where_a_vibrato_is_wished() -> None:
    ph = np.array([phones.ID[p] for p, n in [("SP", 20), ("a", 300), ("SP", 20)] for _ in range(n)])
    note = np.repeat([0, 60, 62, 64, 0], [20, 100, 100, 100, 20])
    wave = 0.5 * np.sin(2 * np.pi * 5.5 * np.arange(340) / FPS)
    off = np.stack([np.where(note == 62, 0.02 * wave, wave), wave])
    loud = np.tile(np.where(note > 0, -20.0, -60.0), (2, 1))
    loud[1, 150:156] = -26  # the lively take has a small accident
    first = np.flatnonzero(np.r_[True, np.diff(note) != 0])
    kept = [np.abs(sing.best(ph, first, (off, loud, loud - 25), note, w)[0][note == 62]).max() for w in (0.5, 0.0)]
    assert kept[0] > 0.4 and kept[1] < 0.1


def test_the_song_gets_the_vibrato_and_every_phrase_its_own() -> None:
    ph = np.array([phones.ID[p] for p in ["AP"] * 20 + ["a"] * 120] * 3)
    note, first = np.where(ph == phones.ID["a"], 60, 0), np.array([0, 20, 140, 160, 280, 300])
    phrase = np.repeat([0, 1, 2], 140)
    wide = np.array([0.2, 0.3, 0.4])[phrase] * np.linspace(0.5, 1.5, 11)[:, None]  # one phrase is warmer than another
    off = wide * np.sin(2 * np.pi * 5.5 * np.arange(420) / FPS)
    loud = np.tile(np.where(note > 0, -20.0, -60.0), (11, 1))
    for wave, want in ((None, (0.2, 0.3, 0.4)), (0.3, (0.2, 0.3, 0.4)), (0.39, (0.26, 0.39, 0.52)),
                       (0.0, (0.1, 0.15, 0.2))):
        got = np.abs(sing.best(ph, first, (off, loud, loud - 25), note, wave)[0])
        assert [got[phrase == k].max() for k in range(3)] == pytest.approx(want, rel=0.32)
        assert got[phrase == 0].max() < got[phrase == 2].max()


def test_a_stop_is_a_closure_and_a_release() -> None:
    assert phones.states("k a tʃ".split()) == ["k|", "k", "a", "tʃ|", "tʃ"]
    assert phones.spoken(phones.states("k a tʃ".split())) == "k a tʃ".split()
    c = dict(id="x", ph=["SP", "k|", "k", "a", "a", "SP"], word=[-1, 0, 0, 0, 0, -1], t0=[0, 0.1, 0.171, 0.2, 0.5, 0.9],
             pitch=[0, 60, 60, 60, 62, 0], notedur=[0] * 6, kind=[1, 2, 2, 2, 2, 1], tech=[0] * 6, guess=[0] * 6)
    f = pack.label_frames(c, 100)
    k = np.flatnonzero(f["ph"] == phones.ID["k|"])
    assert f["until"][k[0]] / FPS + k[0] / FPS == pytest.approx(0.171, abs=1e-3)  # to the millisecond
    a = np.flatnonzero(f["ph"] == phones.ID["a"])
    assert f["since"][a[-1]] > 55 and f["n_since"][a[-1]] < 40  # one held vowel, two notes


def test_a_consonant_in_which_the_pitch_turns_is_one_sound() -> None:
    c = dict(id="x", ph=["SP", "o", "n", "n", "a", "SP"], word=[-1, 0, 0, 0, 0, -1], t0=[0, 0.1, 0.5, 0.55, 0.6, 0.9],
             pitch=[0, 60, 60, 62, 62, 0], notedur=[0] * 6, kind=[1, 2, 2, 2, 2, 1], tech=[0] * 6, guess=[0] * 6)
    f = pack.label_frames(c, int(FPS))
    n = np.flatnonzero(f["ph"] == phones.ID["n"])
    assert np.all(np.diff(f["since"][n]) == pytest.approx(1)) and f["until"][n[0]] == pytest.approx(len(n), abs=1)
    assert set(f["ph_next"][n]) == {phones.ID["a"]} and set(f["note"][n]) == {60, 62}


def test_known_sounds_are_laid_over_a_recording() -> None:
    truth, best = np.repeat([0, 2, 3], [10, 5, 15]), np.array([0, 10, 15])  # of four states the second is not there
    emit = np.where(truth[:, None] == np.arange(4), -0.1, -5.0)
    row = (emit, np.array([False, True, False, False]), np.array([2, 2, 4, 2]), np.zeros(4))
    for starts in ear.viterbi([row, (emit, np.zeros(4, bool), *row[2:]), row])[::2]:
        assert starts[1] == -1 and np.array_equal(starts[[0, 2, 3]], best)
    must = ear.viterbi([(emit, np.zeros(4, bool), *row[2:])])[0]
    assert (np.diff(must) >= [2, 2, 4]).all()


def test_words_may_say_when_they_are_sung() -> None:
    text, at, begins = example.hints("0.5:the sun,@0.7 3:glory@3.2,3.9 [l o a]@5,5.5 6.1:[e] end")
    assert text == "the sun, glory [l o a] [e] end" and at == [[], [0.7], [3.2, 3.9], [5.0, 5.5], [], []]
    assert begins == [0.5, None, 3.0, None, 6.1, None]
    n = 200  # a recording in which nothing can be told from anything
    lp = np.full((2 * n, len(phones.SYMBOLS)), -3.0, np.float32)
    c = ear.place(lp, np.zeros((n * 8, 6)), [["n", "a"], ["n", "a"]], n, "it", [[0.5], [1.6]])
    begin = [t for p, t in zip(c["ph"], c["t0"]) if p == "a"]
    assert abs(begin[0] - 0.5) < 0.15 and abs(begin[1] - 1.6) < 0.15
    c = ear.place(lp, np.zeros((n * 8, 6)), [["n", "a"], ["n", "a"]], n, "it", begins=[None, 1.6])
    assert [round(t, 1) for p, t in zip(c["ph"], c["t0"]) if p == "n"][-1] in (1.5, 1.6, 1.7)
    assert example.spell("[ɡ| ɡ l ɔ ɹ i]", "en") == example.spell("[ɡ l ɔ ɹ i]", "en")  # as vox.mend prints them


def test_a_word_may_begin_after_a_rest_that_was_taken_for_it() -> None:
    """na, a second of rest, na; and somebody says that the second word begins where the rest does, or in the middle."""
    lp = np.full((2 * 260, len(phones.SYMBOLS)), -5.0, np.float32)
    for p, i, j in (("n", 0, 20), ("a", 20, 160), (phones.SIL, 160, 330), ("n", 330, 350), ("a", 350, 520)):
        lp[i:j, phones.ID[p]] = -0.1
    for told in (160, 250):
        c = ear.place(lp, np.full((260 * 8, 6), -40.0), [["n", "a"], ["n", "a"]], 260, "it",
                      begins=[None, told / ear.RATE])
        begin = [t * ear.RATE for t in c["t0"]]
        assert c["ph"] == ["n", "a", phones.SIL, "n", "a"] and np.allclose(begin, [0, 20, 160, 330, 350], atol=4)


def test_singing_without_words_is_left_alone() -> None:
    """The recording says "la mino la mino belle"; the labels know only the last word, and not its last vowel."""
    heard = "l a m i n o l a m i n o b| b ɛ ɛ ɛ l ə ə ə".split()
    lp = np.full((8 * len(heard), len(phones.SYMBOLS)), -9.0, np.float32)
    for i, q in enumerate(heard):
        lp[8 * i:8 * i + 8, phones.ID[q]] = -0.1
    n = len(lp) // 2
    e = np.full((8 * n, 6), -40.0)
    c = ear.place(lp, e, [["b", "ɛ", "l"]], n, "fr")
    said = [(p, round(t * ear.RATE / 8)) for p, t in zip(c["ph"], c["t0"]) if p not in (phones.SIL, phones.BREATH)]
    assert said == [("b|", 12), ("b", 13), ("ɛ", 14), ("l", 17), ("ə", 18)]
    assert c["holes"] and c["holes"][0][0] < 0.02 and abs(c["holes"][0][1] - 96 / ear.RATE) < 0.02


def test_nothing_is_learnt_beside_a_mistake() -> None:
    n = 40
    c = dict(id="x", ph=["a", "v", "e"], t0=[0.0, 20 / FPS, 21 / FPS], word=[0, 0, 0], pitch=[60, 62, 62],
             notedur=[1, 1, 1], kind=[2, 2, 2], tech=[0, 0, 0], guess=[0, 0, 0], bad=[0, 1, 0], n=n)
    ok = pack.label_frames(c, n)["ok"]
    assert list(np.flatnonzero(ok == 0)) == [0, *range(20 - pack.NEAR, 21 + pack.NEAR), n - 1]


def test_a_neighbour_is_no_mistake() -> None:
    near = {(a, b): ear.NEAR[phones.ID[phones._nfc(a)], phones.ID[phones._nfc(b)]]
            for a, b in (("œ̃", "a"), ("s", "z"), ("d̪", "t̪"), ("k", "a"), ("d̪|", "d̪"), ("n", "e"))}
    assert [z > ear.FAR for z in near.values()] == [True, True, True, False, False, False]

    def clip(singer: str, fit: list[float]) -> dict:
        return dict(singer=singer, ph=["d"] * len(fit), fit=fit, bad=[0] * len(fit))
    # one is seldom understood, which costs the other nothing: at most half of what each sings is left out
    odd, good = ear.judge([clip("A", [-5, -4, -3, -2.5]), clip("B", [-5, -1, -1, 0])])
    assert odd["bad"] == [1, 1, 0, 0] and good["bad"] == [1, 0, 0, 0]


def test_the_ear_takes_no_sound_for_silence() -> None:
    torch.manual_seed(0)
    x = torch.zeros(60 * ear.HOP)
    x[20 * ear.HOP:40 * ear.HOP] = 0.1 * torch.randn(20 * ear.HOP)
    heard = ear.hear(ear.Ear().eval(), x, torch.zeros(60)).exp()
    assert (heard[:40, ear.SP] == 1).all() and (heard[80:, ear.SP] == 1).all()
    assert heard[45:75, ear.SP].max() < 0.9


def test_a_rest_is_not_voiced_and_loud() -> None:
    """Held vowels of some high voices are silence to the ear: whole phrases became rests, their words an instant."""
    n = 120
    said = [("SP", -1), ("l", 0), ("a", 0), ("SP", -1)]
    c = dict(id="x", lang="zh", n=n, ph=[p for p, _ in said], word=[w for _, w in said], guess=[1] * 4, kind=[2] * 4,
             t0=[0.0, 0.3, 0.7, 1.0], **{k: [0] * 4 for k in ("pitch", "notedur", "tech", "bad", "long")})
    heard = np.full((2 * n, len(phones.SYMBOLS)), -9.0, np.float32)
    heard[:, phones.ID["SP"]] = -0.01  # so sure that nobody sings
    heard[60:66, phones.ID["l"]], heard[66:180, phones.ID["a"]] = -4.0, -5.0
    voiced = np.zeros(n)
    voiced[30:90] = 1
    e = np.full((n * HOP // ear.FINE, 6), -80.0)
    e[30 * 8:90 * 8] = -30.0
    out, = ear._lay([(heard, e, voiced, np.full(n, 440.0), c, 0.0)])
    at = dict(zip(out["ph"], np.append(out["t0"], n / FPS)))
    assert out["ph"] == ["SP", "l", "a", "SP"]
    assert abs(at["l"] - 30 / FPS) < 0.03 and abs(out["t0"][-1] - 90 / FPS) < 0.03
    assert at["a"] - at["l"] < 0.08
    e[:] = -80.0  # a voice as weak as everything else is only what the ear hears
    assert ear.sung(e, voiced).sum() == 120 and not ear.sung(e, np.zeros(n)).any()


def test_the_longest_consonants_are_not_copied() -> None:
    n = 101
    ln = timing.Line(np.full(n, phones.ID["s"]), np.linspace(0.1, 0.2, n), np.ones(n), np.zeros(n, bool),
                     np.zeros(n, bool), np.zeros(n, int))
    most = timing.longest([ln])
    assert np.allclose(most[phones.ID["s"]], (0.19, 0.285)) and np.isfinite(most).all()


def test_the_release_of_a_stop_is_found() -> None:
    n = 400  # steps of 1.45 ms: a vowel, silence, a burst, a vowel
    e = np.full((n, 6), -20.0)
    e[150:200] = -80
    e[200:204, 3:] = -25
    e[204:215] = -45
    at = ear.release(e, 0.2, 0.32, 0.15, 0.35)
    assert at == pytest.approx(200 * ear.FINE / SR, abs=0.003)


def test_notes_are_read_from_a_recording() -> None:
    t = np.arange(400) / FPS
    midi = np.where(t < 2, 69.3, 71.3) + 0.5 * np.sin(2 * np.pi * 5.5 * t)
    note, off = example.notes(440 * 2 ** ((midi - 69) / 12), np.ones(400))
    assert off == pytest.approx(0.3, abs=0.08)
    assert set(note[:160]) == {69} and set(note[185:]) == {71}


def test_a_recording_is_cut_in_its_rests() -> None:
    n = int(20 * FPS)
    c = dict(ph=["SP", "l", "a", "SP", "l", "a", "SP"], t0=[0, 3.0, 3.1, 5.0, 12.0, 12.1, 14.0],
             word=[-1, 0, 0, -1, 1, 1, -1], n=n)
    c |= {k: [0] * 7 for k in ("pitch", "kind", "notedur", "tech", "guess", "bad", "clear")}
    a, b = adopt.parts(c)
    assert abs(a[0] / FPS - 2.65) < 0.02 and abs(a[1] / FPS - 5.35) < 0.02 and abs(b[1] / FPS - 14.35) < 0.02
    d = adopt.cut(c, *b)
    assert d["ph"] == ["SP", "l", "a", "SP"] and abs(d["t0"][1] - 0.35) < 0.02 and d["t0"][0] == 0
    assert d["n"] == b[1] - b[0] and d["word"] == [-1, 1, 1, -1]
    assert len(pack.label_frames(d, d["n"])["ph"]) == d["n"]


def test_a_recording_becomes_a_score() -> None:
    rows = [("SP", 0, -1, 0), ("t̪|", .1, 0, 64), ("t̪", .2, 0, 64), ("o", .25, 0, 64), ("o", .7, 0, 62),
            ("ð", .8, 0, 64), ("a", .9, 0, 64), ("AP", 1.4, -1, 0), ("s", 1.8, 1, 60), ("i", 2.0, 1, 60),
            ("l", 2.4, 2, 59)]
    ph, t0, word, pitch = zip(*[(phones._nfc(p), t, w, m) for p, t, w, m in rows])
    e = example.Example(*[np.zeros(1)] * 1, 1.0, dict(ph=ph, t0=t0, word=word, pitch=pitch, n=int(3 * FPS)),
                        *[np.zeros(1)] * 5, "es", 0.0)
    a, b, c = example.as_song(e).syllables
    assert [a.ph, b.ph, c.ph] == [[phones._nfc("t̪"), "o"], ["ð", "a"], ["s", "i", "l"]]
    assert a.notes == [(.25, 64), (.7, 62)] and a.end == b.notes[0][0] == .9
    assert b.end == 1.4 and c.notes == [(2.0, 60)]


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_a_worn_record_is_told_when_its_vowels_begin() -> None:
    model, singers = timing.load("time2")
    n = int(5 * FPS)
    loud = np.full(n, -20.0)
    loud[int(3.4 * FPS):] = -70
    e = example.Example(np.zeros(n * 512), 1.0, {}, np.full(n, 440.0), np.ones(n), loud, np.full(n, -45.0),
                        np.zeros((n, 128)), "en", 0.0)
    who = SimpleNamespace(timing=model, tsingers=singers)
    c = mend.by_times(e, "[ɡ l ɔ ɹ i]@1.0,2.0 [tʰ u]@2.6", who, sing.Style()).clip
    vowels = [t for p, t in zip(c["ph"], c["t0"]) if p in phones.SYLLABIC]
    assert vowels == pytest.approx([1.0, 2.0, 2.6], abs=0.05)
    assert c["ph"][-1] == "SP" and c["t0"][-1] == pytest.approx(3.4, abs=0.05)
    sounds = [p for p, t, b in zip(c["ph"], c["t0"], [*c["t0"][1:], 5.0]) if p == "tʰ|" and b - t > 0.02]
    assert sounds  # however little there is to be heard, a consonant has the time it needs
    with pytest.raises(ValueError, match=r"begin|\[ɡ l ɔ ɹ i\] \(2\)$"):
        mend.by_times(e, "[ɡ l ɔ ɹ i]@1.0 [tʰ u]@2.6", who, sing.Style())
    c = mend.by_times(e, "[l] [a]@1.0 [s i]@2.0 [s]", who, sing.Style()).clip  # l'a, s'y: a word without a vowel
    assert [p for p in c["ph"] if p not in ("SP", "AP")] == ["l", "a", "s", "i", "s"]


def test_a_mended_place_joins_without_a_seam() -> None:
    t = np.arange(2 * SR) / SR
    x, y = np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 220 * t + 1.2)  # the new part is out of step
    out = mend.join(x, y, SR // 2, SR, (220.0, 220.0))
    assert np.array_equal(out[: SR // 2 - 800], x[: SR // 2 - 800]) and np.array_equal(out[SR + 800:], x[SR + 800:])
    level = np.sqrt(np.convolve(out ** 2, np.ones(401) / 401, "valid"))
    assert level.min() > 0.68  # where the two overlap they do not cancel


def test_the_hiss_of_a_record_runs_through_the_mended_place() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(6 * SR) / SR
    tone = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 9)) * 0.1
    x = tone + rng.normal(size=len(t)) * 0.01
    a, b = 3 * SR, 4 * SR
    more = mend.hiss(x, tone, a, b)
    assert more[a:b].std() == pytest.approx(0.01, rel=0.15)
    assert mend.hiss(tone, tone, a, b).std() < 1e-4  # none in a studio recording
    assert mend.hiss(x, x, a, b).std() < 0.004  # nor twice


def test_the_first_d_of_a_phrase_hums_and_a_t_does_not() -> None:
    def frames(shut: str) -> np.ndarray:
        return np.array([phones.ID[phones._nfc(p)] for p, n in (("AP", 20), (shut + "|", 8), (shut, 2), ("o", 40))
                         for _ in range(n)])

    d, t = frames("d̪"), frames("t̪")
    f0, loud, noise = np.full(70, 440.0), np.full(70, -20.0), np.full(70, -45.0)
    loud[:30], noise[:30] = -60, -60
    level = sing._hum(d, f0, loud, noise)
    assert np.flatnonzero(level > -90).tolist() == [*range(20, 28)] and level[20] == -33
    assert -36 < loud[24] < -31 and noise[24] < loud[24] - 12 and 360 < f0[24] < 410 and f0[30] == 440
    before = loud.copy()
    assert (sing._hum(t, f0, loud, noise) == -99).all() and (loud == before).all()
    drawn = sing._draw(torch.full((1, 70, 128), -11.0), d, f0, level)[0].numpy()
    low = sing.mel(torch.from_numpy(10 ** (-33 / 20) * np.sqrt(2) * np.sin(2 * np.pi * 380 * np.arange(20480) / SR)
                                    ).float()[None])[0, 20].numpy()
    assert (drawn[:20] == -11).all() and (drawn[28:] == -11).all() and abs(drawn[24].max() - low.max()) < 0.5
    hum, shut = (20 * np.log10(sing._hush(p, 70 * 512)[int(24.5 * 512)]) for p in (d, t))
    assert hum == 0 and shut == pytest.approx(-40)


def test_a_sound_leans_towards_another() -> None:
    un, vin, a, ch = (phones.ID[phones._nfc(p)] for p in ("œ̃", "ɛ̃", "a", "ʃ"))
    b = dict(ph=[[a, un, un, un]], note=[[45, 45, 60, 70]], ph_next=[[un, a, a, a]])
    way = sing.lean({k: torch.tensor(v) for k, v in b.items()})
    assert way["far"][0].tolist() == pytest.approx([0, 1, 0.45, 0]) and way["other"][0].tolist() == [a, vin, vin, vin]
    assert way["ph_next"][0].tolist() == [un, ch, ch, ch]
    net = voice.Context(8, 1).eval()
    b = {k: torch.full((1, 2), v) for k, v in dict(ph=un, ph_prev=a, ph_next=a, since=3, until=3).items()}
    there = net.frames(b | dict(other=torch.full((1, 2), vin), far=torch.ones(1, 2)))
    assert torch.allclose(there, net.frames(b | dict(ph=torch.full((1, 2), vin))), atol=1e-6)


def test_the_critic_goes_by_what_can_be_heard() -> None:
    g = torch.Generator().manual_seed(0)
    real, made = (0.3 * torch.randn(72, critic.SIZE, critic.MELS, generator=g) for _ in range(2))
    for m in (real, made):
        m[..., 100:] -= 9  # 78 dB below the rest
    ph = torch.zeros(72, critic.SIZE, dtype=torch.long)

    def right(m: torch.Tensor) -> float:
        a, b = critic.judge(real, m, ph, 24)
        return float((a.mean(1)[:, None] > b.mean(1)[None]).float().mean())

    quiet, loud = made.clone(), made.clone()
    quiet[..., 100:] += 1
    loud[..., 40:44] += 1
    assert torch.equal(critic.audible(quiet), critic.audible(made)) and right(loud) > 0.9


def test_a_breath_can_be_heard() -> None:
    ph = np.array([phones.ID[p] for p in ["a"] * 40 + ["SP"] * 5 + ["AP"] * 35 + ["SP"] * 8 + ["r"] * 8 + ["a"] * 40])
    noise = np.random.default_rng(0).normal(size=len(ph) * 512)

    def up(breath: float) -> np.ndarray:
        level = np.where(np.isin(ph, sing.VOWEL), -20.0, breath).repeat(512)
        return sing._breaths(ph, noise * 10 ** (level / 20), 0)

    soft, loud = up(-55), up(-35)
    air = ph == phones.ID["AP"]
    assert 3 < soft[air].max() <= 10 and not soft[~air].any() and not loud.any() and np.abs(np.diff(soft)).max() < 2.5


def test_a_z_has_a_voice_but_not_beside_an_s() -> None:
    def hums(*sounds: str) -> bool:
        ph = np.array([phones.ID[phones._nfc(p)] for p in ("AP", *sounds, "a") for _ in range(20)])
        n = len(ph)
        return bool((sing._hum(ph, np.full(n, 300.0), np.full(n, -20.0), np.full(n, -45.0))[20:40] == -34).all())

    assert hums("ʒ") and hums("v") and hums("v", "ʁ") and not hums("ʁ", "s") and not hums("s") and not hums("m")


def test_rubato_can_be_turned_off_and_keeps_the_order() -> None:
    p = Piece(SONGS / "cara")
    assert rubato.free(s := p.song("Rinaldo"), 0) is not s  # what is asked for by hand is done all the same
    p.want["lean"] = []
    assert rubato.free(s := p.song("Rinaldo"), 0) is s
    for amount in (0.4, 1.0):
        f = rubato.free(s, amount)
        t, u = (np.array([t for y in q.syllables for t, _ in y.notes]) for q in (s, f))
        assert (np.diff(u) > 0).all() and np.abs(u - t).max() < 0.06 + 0.26 * amount
    assert np.abs(u - t).std() > 0.03


def test_the_fixed_lines_of_the_vocoder_go() -> None:
    t = np.arange(4 * SR) / SR
    rng = np.random.default_rng(0)
    sung = 0.01 * rng.normal(size=len(t))
    lines = sum(0.004 * np.cos(2 * np.pi * SR / 512 * k * t) for k in range(80, 120))
    left = buzz.buzz(sung + lines) - lines
    assert np.sqrt(np.mean(left[SR:-SR] ** 2)) < 0.5 * np.sqrt(np.mean(lines ** 2))


def test_long_products_go_in_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    x, w, b = torch.randn(2, 6, 50).double(), torch.randn(4, 6, 7).double(), torch.randn(4).double()
    u = torch.randn(6, 4, 16).double()
    whole = mmconv.conv1d(x, w, b, 3, 9), mmconv.upconv1d(x, u, b, 8, 4)
    monkeypatch.setattr(mmconv, "ROWS", 16)
    assert torch.allclose(mmconv.conv1d(x, w, b, 3, 9), whole[0])
    assert torch.allclose(mmconv.upconv1d(x, u, b, 8, 4), whole[1])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg here")
def test_a_recording_from_a_telephone_can_be_read(tmp_path: Path) -> None:
    x = 0.3 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
    save(tmp_path / "a.wav", x)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "a.wav"), str(tmp_path / "a.m4a")], check=True)
    y = load(tmp_path / "a.m4a")
    assert len(y) == pytest.approx(SR, abs=2048) and y.std() == pytest.approx(x.std(), rel=0.05)


def test_loudness_follows_the_standard() -> None:
    t = np.arange(5 * SR) / SR
    assert room.loudness(np.sin(2 * np.pi * 997 * t)) == pytest.approx(-3.01, abs=0.05)


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_vowels_sit_on_the_beat() -> None:
    model, singers = timing.load("time2")
    s = Piece(SONGS / "dona").song("Bass")
    rec = sing.plan(s, model, singers, sing.Style(voice={"IT-Bass-1": 1.0}), lead=0.9)
    first = {}
    for t, p, w in zip(rec["t0"], rec["ph"], rec["word"]):
        if p in phones.SYLLABIC and w >= 0:
            first.setdefault(w, t)
    beat = {}
    for y in s.syllables:
        beat.setdefault(y.word, y.notes[0][0] + 0.9)
    assert max(abs(first[w] - beat[w]) for w in beat) < 0.06
    assert rec["t0"] == sorted(rec["t0"])
    t = [*rec["t0"], rec["n"] / FPS]
    opens = {p: [t[i + 1] - t[i] for i, q in enumerate(rec["ph"]) if q == phones._nfc(p)] for p in ("p", "d̪")}
    assert max(opens["p"]) < 0.04 and max(opens["d̪"]) < 0.03  # Italian does not breathe after a stop


def test_no_s_is_weaker_than_singers_have_it():
    ids = np.array([phones.ID[p] for p in ["SP"] * 5 + ["a"] * 60 + ["s"] * 12 + ["e"] * 40])
    loud, m, hiss = np.full(len(ids), -20.0), torch.full((1, len(ids), 128), -6.0), slice(65, 77)

    def level(x):
        return np.percentile(sing.bright(x[0, hiss]), 75)

    m[0, :, 4:40] = 0  # the overtones of the vowels
    m[0, hiss] = -5.0
    m[0, hiss] += (11 - 20 - level(m)) / 8.686
    out = sing._sharpen(m, ids, loud, 0.7)
    assert level(out) == pytest.approx(level(m) + 14, abs=1)  # raised as far as it may be
    assert torch.equal(out[0, :65], m[0, :65]) and torch.equal(out[0, 77:], m[0, 77:])
    assert torch.equal(out[..., :20], m[..., :20])  # what sounds below the hiss stays
    m[0, hiss] += (11 - 3 - level(m)) / 8.686
    assert level(sing._sharpen(m, ids, loud, 0.7)) == pytest.approx(11, abs=0.2)  # 31 dB above the vowel
    m[0, hiss] += 4 / 8.686
    assert torch.equal(sing._sharpen(m, ids, loud, 0.7), m)
    m[0, 71:77] -= 12 / 8.686  # it may fade
    assert torch.equal(sing._sharpen(m, ids, loud, 0.7), m)
    m[0, 65:71] -= 13 / 8.686  # but it may not begin weakly, even if the rest is strong
    m[0, 71:77] += 12 / 8.686
    assert sing.bright(sing._sharpen(m, ids, loud, 0.7)[0, 67:69]).min() > 9.5


def test_no_s_hums_like_a_z():
    ids = np.array([phones.ID[p] for p in ["SP"] * 5 + ["a"] * 60 + ["s"] * 14 + ["e"] * 40])
    loud, m, low = np.full(len(ids), -20.0), torch.full((1, len(ids), 128), -6.0), (BANDS > 100) & (BANDS < 1000)
    m[0, 5:, low] = 0
    m[0, 65:79, 80:] = 0  # the hiss is as strong as it should be
    for hum, want in ((-10, -36), (-16, -16)):
        m[0, 65:79, low] = hum / 8.686
        out = sing._sharpen(m, ids, loud, 0.7)
        assert out[0, 68:76, low].numpy() * 8.686 == pytest.approx(want, abs=0.1)
        assert torch.equal(out[0, :66], m[0, :66]) and torch.equal(out[0, 78:], m[0, 78:])
        assert torch.equal(out[..., 100:], m[..., 100:])


def test_the_rendering_with_a_strange_vowel_is_not_chosen(monkeypatch):
    ph = np.array([phones.ID[p] for p, k in [("SP", 30), ("s", 10), ("a", 100), ("SP", 30)] for _ in range(k)])
    monkeypatch.setattr(sing.diction, "heard", lambda net, y, voiced, ids: [(20, 30, float(y[0]), "s")])
    tries = [torch.zeros(1, len(ph), 128) for _ in range(3)]
    tries[2][:, 40:140, 40] = 3
    net = SimpleNamespace(inp=SimpleNamespace(weight=torch.zeros(1)))
    for plain, best in (((40, 41, 44), 1), ((20, 21, 20), 1), ((40, 45, 44), 1), ((44, 41, 40), 0)):
        pairs = [(m, np.full(len(ph) * sing.HOP, x, np.float32)) for m, x in zip(tries, plain)]
        assert sing.diction.clearest(net, pairs, ph, ph > 0)[1] == [best]
    assert sing.diction.clearest(net, pairs[::2], ph, ph > 0)[1] == [0]  # of two nobody knows which one is astray


def test_what_did_not_come_off_is_sung_again(monkeypatch):
    row = [("SP", 20), ("a", 300), ("s", 10), ("e", 200), ("n", 10), ("a", 60), ("SP", 20)]
    ph = np.array([phones.ID[p] for p, k in row for _ in range(k)])
    n, s_, e_ = len(ph), slice(317, 334), slice(330, 530)

    def heard(net, y, voiced, ids):  # a sound is as plain as the first band of its picture is high
        cut = [0, *(np.flatnonzero(np.diff(ids)) + 1), len(ids)]
        return [(a, c, float(y[(a + c) // 2 * sing.HOP]), phones.SYMBOLS[ids[a]]) for a, c in zip(cut, cut[1:])]

    def mistaken(net, y, voiced, ids, alike=None):  # and a vowel is taken for another one where that band is over 60
        return [(a, c, 0.5 if r > 60 else -0.5, "o") for a, c, r, p in heard(net, y, voiced, ids) if p in "ae"]

    monkeypatch.setattr(sing.diction, "heard", heard)
    monkeypatch.setattr(sing.diction, "mistaken", mistaken)
    s = sing.Singer.__new__(sing.Singer)
    s.ear, s.voc = None, SimpleNamespace(
        long=lambda x, f0: x[..., 0].repeat_interleave(sing.HOP, 1), source=lambda f0: torch.zeros(1, 1, 64 * n),
        part=lambda x, f0, sine, a, c: x[:, a:c, 0].repeat_interleave(sing.HOP, 1))
    b = dict(ph=torch.from_numpy(ph)[None], note=torch.full((1, n), 60), f0=torch.full((1, n), 262.0),
             loud=torch.zeros(1, n))
    b["clear"] = torch.where(b["ph"] == phones.ID["a"], 0, 180)  # as it was asked for at first
    asked = []

    def paint(part, k, push):
        assert (part["clear"][0].numpy() == np.where(ph == phones.ID["a"], 0, 255)).all()
        cut = np.flatnonzero(np.diff(part["known"][0].numpy(), prepend=1, append=1))
        asked.append([(int(a), int(c)) for a, c in cut.reshape(-1, 2)])
        x = torch.zeros(1, n, 128)
        x[..., 0] = [20.0, 45.0, 5.0, 0.0, 0.0, 0.0][k]
        x[..., 40] = 0.1 * k
        return x

    good = torch.zeros(1, n, 128)
    good[..., 0] = 42
    weak, closed = good.clone(), good.clone()
    weak[:, 320:330, 0], weak[:, 530:540, 0] = 2, 39  # the second one is as good as it gets
    closed[:, e_, 40] = 3  # one rendering has another vowel
    assert torch.equal(s.again(b, [good] * 3, good, paint), good) and not asked
    out = s.again(b, [weak], weak, paint)
    assert asked == [[(317, 334), (527, 544)]] * 6 and (out[0, s_, 0] == 45).all()
    assert torch.equal(out[0, :317], weak[0, :317]) and torch.equal(out[0, 334:], weak[0, 334:])
    asked.clear()
    s.again(b | dict(known=(torch.arange(n) < 535).float()[None]), [weak], weak, paint)
    assert asked == [[(527, 544)]] * 6  # of a rendering that is only sung again in part, what stays is not tried
    asked.clear()
    out = s.again(b, [good, closed, good], closed, paint)
    assert asked == [[(330, 530)]] * 6 and out[0, e_, 40].max() < 0.3 and torch.equal(out[0, :330], good[0, :330])
    asked.clear()
    taken = good.clone()
    taken[:, e_, 0] = 65  # all renderings have it, so only the ear can know
    out = s.again(b, [taken] * 3, taken, paint)
    assert asked == [[(330, 530)]] * 6 and (out[0, e_, 0] == 20).all()  # the first try that is heard as itself

    def hard(part, k, push):
        x = paint(part, k, push)
        x[..., 0], x[..., 100] = 45 + (k == 0), 5.0 * (k == 0)
        return x

    out = s.again(b, [weak], weak, hard)
    assert (out[0, s_, 0] == 45).all() and (out[0, s_, 100] == 0).all()  # plain, but not by hitting harder
    asked.clear()
    torn = good.clone()
    torn[:, 100:103, 0] = 1  # the voice breaks off for a moment
    out = s.again(b, [good] * 3, torn, paint)
    assert asked == [[(94, 109)]] * 6 and (out[0, 94:109, 0] == 45).all() and torch.equal(out[0, 109:], good[0, 109:])


def test_a_held_english_vowel_is_also_tried_as_a_classical_singer_holds_it(monkeypatch):
    row = [("SP", 20), ("n", 10), ("oʊ", 200), ("SP", 20)]
    ph = np.array([phones.ID[p] for p, k in row for _ in range(k)])
    clip = dict(id="x", ph=[p for p, _ in row], t0=list(np.cumsum([0, 20, 10, 200]) / sing.FPS), word=[-1, 0, 0, -1])
    clip |= {k: [0] * 4 for k in ("pitch", "notedur", "kind", "tech", "guess", "bad", "clear")}
    lab = sing.label_frames(clip, len(ph))
    b = {k: torch.from_numpy(lab[k].astype(np.float32 if k in ("since", "until") else np.int64))[None]
         for k in ("ph", "ph_prev", "ph_next", "since", "until", "clear")}
    b |= {k: b[k].clamp(max=sing.SIGHT) for k in ("since", "until")}
    out = {k: v[0].numpy() for k, v in sing.hold(b, [(30, 230)]).items()}
    turn = 230 - round(0.18 * sing.FPS)
    clip |= dict(ph=["SP", "n", "o", "ʊ", "SP"], t0=list(np.array([0, 20, 30, turn, 230]) / sing.FPS))
    clip["word"] = [-1, 0, 0, 0, -1]
    clip |= {k: [0] * 5 for k in ("pitch", "notedur", "kind", "tech", "guess", "bad", "clear")}
    want = sing.label_frames(clip, len(ph))  # inside the vowel all is as if it had been written so at first
    for k in ("ph", "ph_prev", "ph_next", "since", "until"):
        assert np.allclose(out[k][30:230], np.minimum(want[k], sing.SIGHT)[30:230]), k
        assert (out[k][:30] == b[k][0, :30].numpy()).all() and (out[k][230:] == b[k][0, 230:].numpy()).all()

    def hear(net, x, v):  # the ear is sure of what the sound says: the number of a vowel
        q = torch.full((2 * len(v), len(phones.SYMBOLS)), -20.0)
        q[torch.arange(2 * len(v)), x[:: sing.HOP // 2].long()] = 0
        return q

    monkeypatch.setattr(sing.diction.ear, "hear", hear)
    monkeypatch.setattr(sing.diction, "heard", lambda *_: [])
    s = sing.Singer.__new__(sing.Singer)
    n = len(ph)
    s.ear, s.voc = None, SimpleNamespace(
        long=lambda x, f0: x[..., 0].repeat_interleave(sing.HOP, 1), source=lambda f0: torch.zeros(1, 1, 64 * n),
        part=lambda x, f0, sine, a, c: x[:, a:c, 0].repeat_interleave(sing.HOP, 1))
    b |= dict(note=torch.full((1, n), 79), f0=torch.full((1, n), 784.0), loud=torch.zeros(1, n))

    def paint(part, k, push):  # this voice has no oʊ up there and sings an i, but it has an o
        x = torch.zeros(1, n, 128)
        x[..., 0] = torch.where(part["ph"] == phones.ID["o"], phones.ID["o"], phones.ID["i"]).float()
        return x

    was = paint(b, 0, None)
    assert torch.equal(s.again(b, [was], was, paint), was)
    out = s.again(b, [was], was, paint, english=True)[0, :, 0]
    assert (out[30:turn] == phones.ID["o"]).all() and (out[:30] == phones.ID["i"]).all()


@pytest.mark.parametrize("k, dilation, up", [(7, 1, 0), (11, 5, 0), (16, 1, 8), (4, 1, 2)])
def test_the_vocoder_computes_the_same_by_products(k: int, dilation: int, up: int):
    c, x = vocoder.Conv(6, 4, k, dilation, up), torch.randn(2, 6, 50)
    with torch.no_grad():
        c.weight_g += torch.rand_like(c.weight_g)
        w = c.weight_v * (c.weight_g / c.weight_v.norm(dim=(1, 2), keepdim=True))
        y = (vocoder.upconv1d(x, w, c.bias, up, (k - up) // 2) if up else
             vocoder.conv1d(x, w, c.bias, dilation, (k - 1) * dilation // 2))
        assert torch.allclose(c(x), y, atol=1e-6)


def test_the_pitch_of_a_frame_is_that_of_its_middle():
    t = (torch.arange(260 * 64).double() + 0.5) / 64 - 0.5  # in frames, from the middle of the first

    def pitch(at):
        return 440 * 2 ** (torch.sin(2 * torch.pi * 6 * at / FPS) / 12)
    want = torch.sin(2 * torch.pi * pitch(t).cumsum(0) / (SR / 8))
    got = vocoder.Vocoder.source(pitch(torch.arange(260.0))[None])[0, 0]
    assert (want - got).abs().max() < 0.3  # half a frame early it was 0.9
    f0 = torch.tensor([[0.0, 0.0, 300.0, 300.0, 0.0]])
    assert vocoder.Vocoder.source(f0)[0, 0, :64].abs().max() == 0  # nothing before somebody sings


def test_the_vocoder_hears_no_further_than_its_edge():
    torch.manual_seed(0)
    net, x = vocoder.Vocoder(32), torch.randn(1, 90, 128)
    f0 = torch.full((1, 90), 220.0)
    z = x.clone()
    z[:, 40:44] += 1
    y, sine = net.long(x, f0), net.source(f0)
    assert torch.equal(y, net(x, f0)) and torch.allclose(net.long(x, f0, 32), y, atol=1e-6)
    far = (net(z, f0) - y).abs().reshape(90, -1).amax(1)
    e = vocoder.EDGE
    assert not far[:40 - e].any() and not far[44 + e:].any() and far[40 - e // 2] > 0 and far[43 + e // 2] > 0
    a, c = 40 - e, 44 + e  # so what a change does is all in here
    assert torch.allclose(net.part(z, f0, sine, a, c), net(z, f0)[:, a * 512:c * 512], atol=1e-6)


def test_a_clock_can_wait():
    c = score.Clock([(0, 60)]).wait({4: 0.5, 6: 0.25})
    assert [c(q) for q in (3, 4, 5, 6)] == [3, 4.5, 5.5, 6.75] and (c.end(4), c.end(6), c.end(5)) == (4, 6.5, 5.5)
    notes = [dict(q=0, dur=4, midi=60, lyric="[a]"), dict(q=4, dur=2, midi=62, lyric="[o]")]
    a, b = score.build(notes, "la", c).syllables
    assert (a.end, b.notes[0][0], b.end) == (4, 4.5, 6.5)


def test_the_pitch_does_not_jump_where_a_slurred_note_begins():
    note = np.repeat([0, 57, 55, 0], [10, 60, 60, 10])
    pitch = np.interp(np.arange(140), [10, 62, 78, 130], [57, 57, 55, 55])  # a slide of 0.2 seconds, half way at 70
    off = np.where(note > 0, pitch - note, 0)
    first = np.array([0, 10, 70, 130])
    out = note + sing._steady(sing._smooth(off, note), first, note, 0.75)
    assert np.abs(np.diff(out[10:130])).max() < 0.2  # as steep as the slide itself


def test_a_step_in_one_frame_is_seen_among_the_joints():
    ph = np.repeat([phones.ID[p] for p in ("SP", "a", "SP")], [60, 160, 60])
    note = np.repeat([0, 57, 55, 0], [60, 80, 80, 60])
    level = np.full(280, -20.0)

    def step(pitch):
        got = odd.joints(ph, note, 440 * 2 ** ((pitch - 69) / 12), level, level - 20)
        return dict((kind, v[0]) for kind, _, v in got)["slurred note"]

    assert step(np.where(np.arange(280) < 140, 57.0, 55.0)) == pytest.approx(2)
    assert step(np.interp(np.arange(280), [132, 148], [57, 55])) == pytest.approx(0.125, abs=0.01)


def test_a_picture_is_nearest_to_itself():
    t = np.arange(SR) / SR
    x = np.random.default_rng(0).normal(0, 0.05, SR) + 0.2 * np.sin(2 * np.pi * 220 * t) * (t > 0.5)
    c = dict(ph=["SP", "s", "a"], t0=[0.0, 0.35, 0.5], n=86, word=[-1, 0, 0], pitch=[0, 57, 57])
    (s, a) = odd.sounds(x, c)
    assert s[:3] == ("s", "after a rest before a vowel", 57) and a[0] == "a"
    assert odd.apart([s[4]], [s[4], s[4] + 3])[0] == pytest.approx([0, 3], abs=1e-3)


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_a_long_note_leaves_more_time_to_breathe():
    model, singers = timing.load("time2")

    def pauses(last):
        line = [dict(q=0, dur=1, midi=57, lyric="[o]"), dict(q=1, dur=last, midi=55, lyric="[a]", breath=True),
                dict(q=1 + last, dur=2, midi=57, lyric="[l a]")]
        out = []
        for seed in range(12):
            rec = sing.plan(score.build(line, "it", score.Clock([(0, 60)])), model, singers, sing.Style(
                voice={"IT-Bass-1": 1.0}, seed=seed), lead=0.9)
            k, t = max(i for i, q in enumerate(rec["ph"]) if q == phones.BREATH), rec["t0"]
            assert rec["ph"][k + 1] == phones.SIL  # before the voice begins, a singer is still for a moment
            out.append((t[k + 2] - t[rec["ph"].index("a") + 1], t[k + 2] - t[k + 1]))
        return np.array(out).T

    (short, still), (long, longer) = pauses(0.6), pauses(3)
    assert 0.19 < np.median(short) < 0.32 and 0.45 < np.median(long) < 0.75 and long.std() > 0.02
    assert 0.03 < np.median(still) < 0.08 < np.median(longer) < 0.17


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_the_last_note_of_a_syllable_keeps_its_vowel():
    model, singers = timing.load("time2")
    clock, third = score.Clock([(0, 141)]), 1 / 3
    line = [dict(q=0, dur=1, midi=58, lyric="spiel", ph=list("ʃpil"))]
    line += [dict(q=1 + k * third, dur=third, midi=m) for k, m in enumerate((57, 58, 60))]

    def share(*more):
        """Of the last note of "spiel", how much is gone when its [l] begins; never nothing."""
        got = []
        for seed in range(8):
            song = score.build([dict(x) for x in (*line, *more)], "de", clock)
            rec = sing.plan(song, model, singers, sing.Style(voice={"DE-Tenor-1": 1.0}, seed=seed), lead=0.9)
            begin = rec["starts"][3][0]
            end = rec["starts"][4][0] if more else begin + third * 60 / 141
            got.append((rec["t0"][rec["ph"].index("l")] - begin) / (end - begin))
        assert min(got) > 0
        return np.mean(got)

    after = dict(q=2, dur=1, midi=58)
    assert share(after | dict(lyric="ich", ph=["ɪ", "ç"])) > 0.15  # it was "spi-l-l": no vowel on two notes of three
    assert share(after | dict(lyric="schweif", ph=["ʃ", "v", "aɪ", "f"])) > 0.15  # what follows takes its share too
    assert share() > 0.15  # the same at the end


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_consonants_keep_their_time_on_a_quick_last_note():
    model, singers = timing.load("time2")
    clock = score.Clock([(0, 116)])

    def taken(dur, *lead):
        """Milliseconds between the vowels of "franto", and what is left of the first one on its last note."""
        line = [dict(q=0.5 * k, dur=0.5, midi=m) for k, m in enumerate((*lead, 69))]
        line[-1]["dur"] = dur
        line[0] |= dict(lyric="fran", ph=["f", "r", "a", "n"])
        line += [dict(q=0.5 * len(lead) + dur, dur=1, midi=67, lyric="to", ph=["t̪", "o"])]
        got = []
        for seed in range(8):
            song = score.build([dict(x) for x in line], "it", clock)
            rec = sing.plan(song, model, singers, sing.Style(voice={"IT-Soprano-1": 1.0}, seed=seed), lead=0.9)
            t = dict(zip(rec["ph"][::-1], rec["t0"][::-1]))  # where each sound begins
            got.append((t["o"] - t["n"], t["n"] - rec["starts"][len(lead)][0]))
        return 1000 * np.mean(got, 0)

    took, left = taken(0.25, 71, 74)  # 129 ms: singers give them 115 to 125
    assert 90 < took < 125 and left > 15
    for quick in (0.25, 0.45):  # a word on one quick note has to keep a vowel
        assert taken(quick)[1] > 50
    assert taken(1.0, 71, 74)[0] > 170  # where there is time they take it


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_the_performer_is_told_only_what_recordings_say():
    model, singers = timing.load("time2")
    line = [dict(q=0, dur=1, midi=57, lyric="[l a]", join=True), dict(q=1, dur=4, midi=55, lyric="[n o]"),
            dict(q=5, dur=1, midi=55, lyric="[m e]"), dict(q=6, dur=1, midi=55, lyric="[s i]")]
    song = score.build(line, "it", score.Clock([(0, 90)]))
    rec = sing.plan(song, model, singers, sing.Style(voice={"IT-Bass-1": 1.0}), lead=0.9)
    words = {}
    for w, q, t in zip(rec["word"], rec["pitch"], rec["tech"]):
        words.setdefault(w, (set(), set()))
        words[w][0].add(q), words[w][1].add(t)
    assert all(t == {32 * (len(q) > 1)} for q, t in words.values()) and any(len(q) > 1 for q, _ in words.values())
    told = []

    def curves(b, **_):
        told.append(b)
        return (torch.zeros(4, b["ph"].shape[1]),) * 3

    one = sing.Singer.__new__(sing.Singer)
    one.dev, one.voice, one.pmeta, one.habits = "cpu", None, dict(singers=["IT-Bass-1"]), perform.SINGERS
    one.perf = SimpleNamespace(sing=curves, ctx=SimpleNamespace(singer=SimpleNamespace(weight=torch.zeros(2, 8))),
                               shape=perform.Shape(1), traits=None, stress=None)
    one.performance(song, rec | dict(lead=0.9), sing.Style(voice={"IT-Bass-1": 1.0}))
    b = told[-1]
    long = b["n_since"] + b["n_until"] + 1 >= perform.STEADY
    assert b["know_tech"].item() == 0  # nobody knows what the singer would do
    assert (b["n_vib"][~long] == -1).all() and (b["n_vib"][long & (b["note"] > 0)] > 0).all()
    assert b["n_vib"].max() <= 1.6  # wider than in the recordings, it would not know what to do
    breathy = [t | 4 * (w == 2) for t, w in zip(rec["tech"], rec["word"])]  # asked for on one word only
    one.performance(song, rec | dict(lead=0.9, tech=breathy), sing.Style(voice={"IT-Bass-1": 1.0}))
    assert told[-1]["know_tech"].item() == 1 and set(told[-1]["tech"].unique().tolist()) >= {0, 4}
    line = [dict(q=0, dur=1, midi=57, lyric="fa", join=True), dict(q=1, dur=2, midi=55, lyric="rà"),
            dict(q=3, dur=1, midi=55, lyric="la")]
    song = score.build(line, "it", score.Clock([(0, 90)]))
    rec = sing.plan(song, model, singers, sing.Style(voice={"IT-Bass-1": 1.0}), lead=0.9) | dict(lead=0.9)
    one.performance(song, rec, sing.Style(voice={"IT-Bass-1": 1.0}, accents=3.0))
    asked = [told[-1]["n_loud"][b["note"] == q].unique().tolist() for b in told[-1:] for q in (57, 55)]
    assert told[-1]["know_level"].item() == 1 and asked == [[-1.5], [-1.5, 1.5]]
    one.performance(song, rec, sing.Style(voice={"IT-Bass-1": 1.0}, climb=2.0, above=-50.0))
    asked = [told[-1]["n_loud"][told[-1]["note"] == q].unique().tolist() for q in (57, 55)]
    assert told[-1]["know_level"].item() == 1 and asked == [[4.0], [0.0]]  # two semitones over the middle one
    # a manner in numbers goes to a performer that knows what they mean, and no name with it
    by_hand = sing.Style(voice={"IT-Bass-1": 1.0}, manner={"like": "IT-Bass-1", "vibrato width": 0, "drift": 20})
    with pytest.raises(ValueError):
        one.performance(song, rec | dict(lead=0.9), by_hand)
    one.perf.traits, names = True, list(traits.TRAITS)
    one.perf.ctx.singer.weight = torch.tensor([[1.0] * 8, [0.0] * 8])
    one.pmeta["traits"] = {"IT-Bass-1": [0.5] * len(names)}
    one.performance(song, rec | dict(lead=0.9), by_hand)
    x, known = (dict(zip(names, told[-1][k][0, 0].tolist())) for k in ("traits", "know_traits"))
    assert (told[-1]["who"] == 0).all() and x["swell"] == 0.5 and x["arrive"] == pytest.approx(traits.WISH["arrive"])
    assert x["drift"] == pytest.approx(traits.by_hand({"drift": 20}, {})[1][names.index("drift")])
    assert x["vibrato width"] == pytest.approx(traits.width(0)) and not known["even"]
    much = dict(zip(names, told[-1]["asked"][0, 0].tolist()))
    assert much["swell"] and much["drift"] and not much["arrive"] and not much["beside"]  # the usual wishes count once
    one.performance(song, rec | dict(lead=0.9), sing.Style(voice={"IT-Bass-1": 1.0}))
    assert (told[-1]["who"] == 1).all() and not told[-1]["know_traits"][0, 0, names.index("swell")]
    assert not told[-1]["asked"].any()


def test_noise_that_never_stops_is_not_the_singers_breath():
    rng, n = np.random.default_rng(0), 600
    rest = np.arange(n) % 100 > 85
    breath, hiss = np.where(rest, -80.0, -42.0) + rng.normal(0, 1, n), -40.0 + rng.normal(0, 1, n)

    def heard(noise: np.ndarray) -> np.ndarray:
        e = example.Example(np.zeros(1), 1.0, {}, np.full(n, 220.0), np.ones(n), np.full(n, -20.0), noise, np.zeros(1),
                            "it", 0.0)
        return e.quiet().noise[~rest]

    both = 10 * np.log10(10 ** (breath / 10) + 10 ** (hiss / 10))
    assert abs(heard(breath) - breath[~rest]).max() < 0.1  # nothing is taken from a clean recording
    assert (both - breath)[~rest].mean() > 4 and abs((heard(both) - breath[~rest]).mean()) < 1.5


def test_fit_sets_singers_apart_and_leaves_nobody_alone():
    torch.manual_seed(0)
    net = voice.Voice(voice.Shape(2, dim=64, heads=2, enc=1, dec=1)).eval()
    torch.nn.init.normal_(net.head.weight, std=0.1)
    n = 32
    b = dict(ph=torch.full((1, n), phones.ID["a"]), ph_prev=torch.full((1, n), phones.ID["a"]),
             ph_next=torch.full((1, n), phones.ID["a"]), since=torch.ones(1, n), until=torch.ones(1, n),
             clear=torch.zeros(1, n).long(), f0=torch.full((1, n), 220.0), loud=torch.full((1, n), -20.0),
             noise=torch.full((1, n), -40.0), tech=torch.zeros(1, n).long(), lang=torch.zeros(1, n).long(),
             bel=torch.ones(1, n).long(), shift=torch.zeros(1))

    def sung(who: int, **k) -> torch.Tensor:
        return net.paint(b | dict(singer=torch.full((1, n), who)), steps=2, size=n, lap=8, **k)

    first, second, nobody = (sung(k) for k in range(3))
    assert torch.allclose(sung(0, fit=0.0), first)
    assert torch.allclose(sung(2, fit=1.0), nobody, atol=1e-4)
    apart = (sung(0, fit=1.0) - sung(1, fit=1.0)).square().mean()
    assert apart > 1.5 * (first - second).square().mean()
    # as far in every frame as is said for it
    assert torch.equal(sung(0, fit=torch.ones(1, n)), sung(0, fit=1.0))
    assert torch.equal(sung(0, fit=torch.zeros(1, n)), first)
    moved = (sung(0, fit=(torch.arange(n) < n // 2)[None].float()) - first).square().mean((0, 2))
    assert moved[:n // 2 - 4].mean() > 5 * moved[n // 2 + 4:].mean()
    # a lent accent: what is pressed is the singer of the voice, not the one who lends the accent
    lent = dict(singer=torch.zeros(1, n).long(), timbre=net.ctx.singer(torch.ones(1, 1).long()))
    plain = net.paint(b | lent, steps=2, size=n, lap=8)
    more = net.paint(b | lent, steps=2, size=n, lap=8, fit=1.0)
    towards = net.paint(b | dict(singer=torch.ones(1, n).long()), steps=2, size=n, lap=8) - nobody
    assert ((more - plain) * towards).sum() > 0


def test_a_borrowed_voice_goes_no_further_where_nobody_sings():
    ph = np.repeat([phones.ID[p] for p in ("SP", "a", "t|", "a", "AP")], 12)
    n, given = len(ph), []

    class Voice:
        shape, ctx = SimpleNamespace(hues=0), SimpleNamespace(singer=SimpleNamespace(weight=torch.zeros(2, 4)))

        def paint(self, b, fit, examples, **_):
            given.append((fit, len(examples)))
            return torch.zeros(1, n, 128)

    s = sing.Singer.__new__(sing.Singer)
    s.dev, s.voice, s.meta = "cpu", Voice(), dict(singers=["IT-Bass-1"])
    s.voc = SimpleNamespace(long=lambda m, f0: torch.zeros(1, n * HOP))
    whole = torch.zeros(1, n, dtype=torch.long)
    b = dict(ph=torch.from_numpy(ph)[None], note=whole + 60, f0=torch.full((1, n), 220.0), **{k: whole for k in (
        "lang", "bel", "ph_prev", "ph_next", "clear", "tech")}, **{k: whole - 40.0 for k in ("hum", "loud", "noise")},
             **{k: whole + 6.0 for k in ("since", "until", "n_since")})
    like = SimpleNamespace(pieces=lambda: [(0, 8)], frames=lambda u, v, dev: dict(lang=torch.zeros(1, v - u).long()))
    for voice_, example_, fit in (({}, like, 1.5), ({}, like, 0.0), ({"IT-Bass-1": 1.0}, like, 1.5), ({}, None, 1.5)):
        s.sound(b, sing.Style(voice=voice_, fit=fit, diction=None), like=example_)
    (far, shown), *rest = given
    assert shown == 1 and rest == [(0.0, 1), (1.5, 1), (1.5, 0)]  # nothing is new for a name, nor without an example
    assert far.shape == (1, n) and torch.allclose(far[0, [*range(15, 21), *range(39, 45)]], torch.tensor(1.5))
    assert not far[0, [*range(9), *range(27, 33), *range(51, n)]].any() and far.diff().abs().max() < 0.4  # no steps


def test_a_light_syllable_is_on_its_note():
    vowel = np.r_[np.zeros(14, bool), np.ones(22, bool), np.zeros(4, bool), np.ones(60, bool)]
    note = np.r_[np.full(36, 55.0), np.full(64, 63.0)]
    off = np.r_[np.zeros(14), np.linspace(1, 5, 22), np.zeros(4), 0.3 * np.sin(np.arange(60) / 2.5)]
    out = sing._true(off, vowel, note)
    assert abs(np.median(out[20:30])) < 0.45 and out[35] > 3  # it still leads to the next note
    assert np.array_equal(out[36:], off[36:]) and np.array_equal(out[:14], off[:14])  # what is right stays as it is


def test_a_quick_note_is_the_one_that_is_written():
    note = np.repeat([62.0, 59.0, 55.0], [30, 10, 30])  # the middle one falls short by more than two semitones
    first = np.array([0, 30, 40])
    off = np.zeros(70)
    off[30:40] = [0, -1.4, -2.9, -3.5, -2.9, -1.7, -0.9, -0.2, 0.2, 0]
    out = sing._steady(off, first, note, 0.75)
    assert abs(np.median(out[33:37])) < 0.8 < abs(np.median(off[33:37]))
    assert np.abs(np.diff(out)).max() < 2 * np.abs(np.diff(off)).max()  # and no jump comes of it
    small = np.zeros(70)
    small[30:40] = 0.15 * np.hanning(10)
    assert np.abs(sing._steady(small, first, note, 0.75)[30:40] - small[30:40]).max() < 0.02  # what is right stays

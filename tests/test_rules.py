"""What can be checked without a graphics card: words, scores, the plan, the corrections, the room.

    pytest -q tests

What needs the dictionaries or the trained models is skipped until python -m vox.fetch has got them.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from songs import apres, cara, dona, jacques, show  # noqa: E402
from vox import lily, mmconv, phones, render, room, score, sing, timing, words  # noqa: E402
from vox.audio import FPS, SR  # noqa: E402
from vox.paths import MODELS, RAW  # noqa: E402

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
def test_an_unknown_word_is_an_error() -> None:
    with pytest.raises(KeyError):
        words.transcribe("xqzw", "fr")


@spelling
def test_a_score_file_is_read_with_its_words() -> None:
    s, _ = render.song(Path(cara.__file__).parent / "apres-un-reve.musicxml", "fr")
    assert "".join(p for y in s.syllables[:6] for p in y.ph).startswith("d̪ɑ̃")
    assert all(p in phones.ID for y in s.syllables for p in y.ph)
    ends = [(y, z) for y, z in zip(s.syllables, s.syllables[1:]) if y.breath]
    assert 12 < len(ends) < 22 and not any("".join(y.ph) == "kɔm" for y, _ in ends)  # nobody breathes after comme
    by_hand = apres.song()
    assert sum(x.ph != y.ph for x, y in zip(s.syllables, by_hand.syllables, strict=True)) < 8


def test_every_song_uses_known_sounds() -> None:
    songs = [cara.song(), *(p.song() for x in show.pieces().values() for p in x.parts.values())]
    assert all(p in phones.ID for s in songs for y in s.syllables for p in y.ph)
    assert set(jacques.TEXT) == {"fr", "it", "de", "en", "es", "ru", "zh"}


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


def test_sounds_are_given_for_whole_words() -> None:
    n = [dict(q=0, dur=1, midi=60, lyric="pa", join=True), dict(q=1, dur=1, midi=60, lyric="[k e m]", ph=list("kem"))]
    with pytest.raises(ValueError, match="every syllable"):
        score.build(n, "la", score.Clock([(0, 60)]))


def test_a_syllable_without_a_vowel_is_hummed() -> None:
    assert [sing._core(x.split()) for x in ("s t a r", "ɴ", "h m", "k n̩")] == [2, 0, 1, 1]
    with pytest.raises(ValueError):
        sing._core(["s"])


def test_lilypond() -> None:
    n = lily.relative("c4 d8 e f2 | g1", "c'")
    assert [x["midi"] for x in n] == [60, 62, 64, 65, 67]
    assert [x["dur"] for x in n] == [1, .5, .5, 2, 4]
    lengths = {k: sum(x["dur"] for x in cara.staff(k)) for k in ("Violin", "ViolinII", "Viola", "Soprano", "Cello")}
    assert len(set(lengths.values())) == 1, lengths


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
    clean[120:132] = -50  # an s nobody would hear
    holed = clean.copy()
    holed[70:80] = -45
    loud = np.stack([holed, clean])
    off, level, _ = sing.best(ph, np.array([0, 30]), (np.zeros_like(loud), loud, loud - 25))
    assert level[70:80].min() == pytest.approx(-20)
    assert level[122:130].max() == pytest.approx(-40, abs=1)


def test_a_soft_stop_is_let_go() -> None:
    ph = np.array([phones.ID[p] for p, n in [("a", 60), ("p", 10), ("ɔ", 60)] for _ in range(n)])
    loud = np.interp(np.arange(130), [55, 61, 63, 78], [-20, -45, -45, -20])
    assert sing._release(loud, 60, 70)[0] < 4
    sing.mend(ph, np.zeros(130, bool), loud, loud - 25)
    assert sing._release(loud, 60, 70)[0] > 8
    assert loud[40:55] == pytest.approx(-20) and loud[80:] == pytest.approx(-20)


def test_a_hissing_stop_is_closed() -> None:
    ph = np.array([phones.ID[p] for p, n in [("a", 60), ("k", 11), ("e", 60)] for _ in range(n)])
    loud = np.interp(np.arange(131), [57, 61, 69, 74], [-20, -36, -36, -20])
    noise = np.where(ph == phones.ID["k"], loud - 1, -45)
    sing.mend(ph, np.zeros(131, bool), loud, noise)
    assert (loud[60:71] < -45).sum() >= 4 and loud[68:71].max() > -38
    assert loud[:56] == pytest.approx(-20) and loud[80:] == pytest.approx(-20)


def test_phrases_begin_and_end_as_singers_do() -> None:
    row = [("AP", 20), ("p", 10), ("a", 60), ("n", 10), ("SP", 20), ("d̪", 12), ("a", 60)]
    ph = np.array([phones.ID[p] for p, n in row for _ in range(n)])
    loud = np.where(np.isin(ph, sing.VOWEL), -20.0, -55.0)
    noise = loud - 25
    sing.mend(ph, np.zeros(len(ph), bool), loud, noise)
    assert loud[24] < -55 and noise[27] == pytest.approx(-39) and loud[27] == pytest.approx(-39)  # shut, burst
    assert loud[94:97] == pytest.approx(-26) and loud[99] < -34  # the n holds and lets go
    assert loud[127] > -39 and noise[127] < -50  # d hums, without noise
    assert loud[40:80] == pytest.approx(-20)


def test_long_products_go_in_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    x, w, b = torch.randn(2, 6, 50).double(), torch.randn(4, 6, 7).double(), torch.randn(4).double()
    u = torch.randn(6, 4, 16).double()
    whole = mmconv.conv1d(x, w, b, 3, 9), mmconv.upconv1d(x, u, b, 8, 4)
    monkeypatch.setattr(mmconv, "ROWS", 16)
    assert torch.allclose(mmconv.conv1d(x, w, b, 3, 9), whole[0])
    assert torch.allclose(mmconv.upconv1d(x, u, b, 8, 4), whole[1])


def test_loudness_follows_the_standard() -> None:
    t = np.arange(5 * SR) / SR
    assert room.loudness(np.sin(2 * np.pi * 997 * t)) == pytest.approx(-3.01, abs=0.05)


@pytest.mark.skipif(not (MODELS / "time1.pt").exists(), reason="no trained timing model here")
def test_vowels_sit_on_the_beat() -> None:
    model, singers = timing.load("time1")
    s = dona.song()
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

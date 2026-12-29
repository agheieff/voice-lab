"""One sound for another: which vowel a vowel moves to and how far, and which r stands where."""

import numpy as np
import pytest
import torch

from vox import edit, phones, say, score, sing, take, timbre, timing
from vox.audio import BANDS, FPS, HOP
from vox.chain import Link
from vox.paths import MODELS

N = phones._nfc


def song(text: str, lang: str = "fr") -> score.Song:
    """Words with - between syllables and / where a breath is; every syllable is a note of a second."""
    out, k = [], 0
    for i, w in enumerate(text.split()):
        for s in w.removesuffix("/").split("-"):
            out.append(score.Syllable(phones.split(s), i, [(float(k), 60)], k + 1.0, at=[float(k)]))
            k += 1
        out[-1].breath = w[-1] == "/"
    return score.Song(out, lang, float(k), [str(i) for i in range(len(text.split()))])


def said(text: str, sounds: dict) -> str:
    s = song(text)
    return " ".join("".join(y.ph) for y in say.spoken(s, [sounds] * len(s.syllables)).syllables)


def test_any_vowel_of_ipa_has_a_place() -> None:
    assert say.vowel("ɛ") == phones.ID["ɛ"] and say.vowel("ɛ\u0303") == phones.ID[N("ɛ\u0303")]
    new = say.vowel("æ\u0303")
    assert new >= len(phones.SYMBOLS) and say.vowel("ä") == say.vowel("a\u0308") and say.NAMES[new] == N("æ\u0303")
    assert say.vowel("ɛ\u0303\u031e") == say.vowel("ɛ\u031e\u0303")  # in whatever order the marks are typed
    near = {p: phones.SYMBOLS[k] for p, k in zip(say.MORE, say.nearest())}
    assert near[N("æ\u0303")] == N("ɛ\u0303") and near[N("e\u031e")] in "eɛə" and near[N("ã")][-1] == say.NASAL
    assert len(set(say.ID.values())) == len(say.ID)
    for wrong in ("k", "", "ɛɛ", "a\u0308\u031e"):
        with pytest.raises(ValueError, match="no vowel"):
            say.vowel(wrong)


def test_an_r_depends_on_where_it_stands() -> None:
    text = "di-ʁə o-ʁø/ ʁə-ɡʁɛ fli-œʁ paʁ-lə pɔʁ/ to-ʁə"
    assert said(text, {"ʁ": "tongue"}) == "di ɾə o ɾø rə ɡɾɛ fli œr par lə pɔr to ɾə"
    assert said(text, {"ʁ": "german"}) == "di ʁə o ʁø ʁə ɡʁɛ fli œɐ paɐ lə pɔɐ to ʁə"
    assert said(text, {"ʁ": {"last": "ʁ", "first": "ɹ"}}) == "di ʁə o ʁø ɹə ɡʁɛ fli œʁ paʁ lə pɔʁ to ʁə"
    assert said("ʁwa", {"ʁ": "ɾ"}) == "ɾwa" and said("ʒu-ə", {"ʒ": "z", "ə": "œ"}) == "zu ə"


@pytest.mark.parametrize("sounds, word", [
    ({"q": "k"}, "no sound"), ({"ɛ": "k"}, "no vowel"), ({"ʁ": "spanish"}, "tongue"),
    ({"ʁ": {"middle": "ɾ"}}, "no place"),
    ({"s": ["z", 0.5]}, "consonant"), ({"ɛ": 1}, "needs a vowel"), ("ɛ", "has to be")])
def test_what_cannot_be_said(sounds: dict, word: str) -> None:
    with pytest.raises(ValueError, match=word):
        say.table(sounds)
    with pytest.raises(ValueError, match="note 4: .*" + word):
        take.Take(notes=[dict(n=4, say=sounds)])


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_a_roll_has_time_for_two_touches_and_a_tap_has_not() -> None:
    s = take.respell(song("paʁ-lə pɔʁ-tə a-ʁə fɛʁ-mə flœʁ lə ɡa-ʁə/"), None, {"ʁ": "tongue"})
    for seed in range(4):
        rec = sing.plan(s, *timing.load("time2"), sing.Style(voice={"FR-Tenor-1": 1.0}, seed=seed))
        long = {p: [b - a for a, b, q in zip(rec["t0"], rec["t0"][1:], rec["ph"]) if q == p] for p in "rɾ"}
        assert len(long["r"]) == 4 and min(long["r"]) > 0.055 and max(long["r"]) < 0.145
        assert len(long["ɾ"]) == 2 and max(long["ɾ"]) < 0.1


def test_the_command_line_has_a_short_form() -> None:
    assert say.read("ɛ=æ,ə=œ:0.5, ʁ=ɾ/r") == {"ɛ": "æ", "ə": ["œ", 0.5], "ʁ": "ɾ/r"}
    with pytest.raises(ValueError, match="not one sound for another"):
        say.read("ɛæ")


def top(row: np.ndarray, lo: float, hi: float) -> float:
    """Hz at which a picture without overtones is highest between lo and hi, between two bands too."""
    on = np.flatnonzero((BANDS > lo) & (BANDS < hi))
    k = on[row[on].argmax()] + np.arange(-2, 3)
    a, b, _ = np.polyfit(np.log2(BANDS[k]), row[k], 2)
    return float(2 ** (-b / (2 * a)))


def test_a_vowel_that_was_not_learnt_has_its_resonances_moved() -> None:
    new, old, n = say.vowel("æ\u0303"), phones.ID[N("ɛ\u0303")], 60
    f1, f2 = say.OWN[N("ɛ\u0303")]
    row = sum(-10 * np.log10((1 - (BANDS / f) ** 2) ** 2 + (0.12 * BANDS / f) ** 2) for f in (f1, f2, 3400))
    m, f0, note = np.tile(row / 8.686, (n, 1)), np.full(n, 90.0), np.full(n, 42.0)
    to, much = np.where(np.arange(n) < 30, new, old), np.ones(n)
    d = say.bend(m, f0, note, to, much)
    was, now = (timbre.envelope(x, f0)[10] for x in (m, m + d / 8.686))
    way = 2 ** say.ways()[new - len(phones.SYMBOLS)][2:]
    # a picture has no sharp peaks, so they do not go all of the way
    assert 1 + 0.6 * (way[0] - 1) < top(now, 400, 850) / top(was, 400, 850) < way[0]
    assert (d[40:] == 0).all()  # a vowel that the voice knows is left to it
    assert abs(d[10, BANDS > 3500]).max() < 3 and np.ptp(d[10, BANDS > 3500]) < 1e-9  # only the level is made up for
    assert timbre.level(m + d / 8.686) == pytest.approx(timbre.level(m), abs=0.01)
    half = say.bend(m, f0, note, to, much / 2)
    assert 0.2 * abs(d[10]).sum() < abs(half[10]).sum() < 0.8 * abs(d[10]).sum()
    assert not say.bend(m, f0, note, to, much * 0).any() and not say.bend(m, f0, note * 0, to, much).any()


def test_the_voice_leans_to_the_nearest_vowel_that_it_has_learnt() -> None:
    ph = torch.full((1, 4), phones.ID["ə"])
    b = dict(ph=ph, ph_next=ph, note=torch.full((1, 4), 60.0), bel=torch.zeros(1, 4), lang=torch.zeros(1, 4))
    b |= sing.moved(ph, {"ə": ["æ\u0303", 0.7]})
    out = sing.lean(b)
    assert (out["other"] == phones.ID[N("ɛ\u0303")]).all() and out["far"][0, 0] == pytest.approx(0.7)


def test_what_is_said_of_all_and_of_one_note() -> None:
    ph = np.repeat([phones.ID[p] for p in ("ɛ", "ə", "ɛ")], 86)
    b = sing.moved(torch.from_numpy(ph)[None], {"ɛ": "æ", "ə": ["œ", 0.4]})
    to, much = b["to"][0].numpy(), b["much"][0].numpy()
    assert to[0] == phones.ID["æ"] and much[0] == 1 and much[100] == pytest.approx(0.4)
    assert (say.heard(ph, to, much)[[0, 100]] == [phones.ID["æ"], phones.ID["ə"]]).all()
    row = [Link(60, 0.0, 0, "ɛ"), Link(60, 1.0, 1, "ə"), Link(60, 2.0, 2, "ɛ", end=3.0)]
    h = take.Hand(take.Take(notes=[dict(n=2, say={"ə": "e"}), dict(n=3, lean=dict(to="a", much=0.2))]), row,
                  said=[{}] * 3)
    got = h.also(ph, np.zeros(len(ph)), to, much)
    assert [say.NAMES[got["to"][int(t * FPS)]] for t in (0.5, 1.5, 2.5)] == ["æ", "e", "a"]
    full = h.full("fr", 3.0)
    assert [n["lean"] for n in full.notes] == [dict(to="æ", much=1.0), dict(to="e", much=1.0), dict(to="a", much=0.2)]
    new = full.with_(take.Take(notes=[dict(n=1, say={"ɛ": "e"})]))
    assert "lean" not in new.own(1) and new.own(2)["lean"]["to"] == "e"
    with pytest.raises(ValueError, match="sung anew"):
        full.with_(take.Take(each=dict(say={"ʁ": "ɾ"})))
    assert "to" not in take.Hand(take.Take(), row).also(ph, np.zeros(len(ph)))


def test_the_sounds_of_a_song_change_before_its_timing_is_made() -> None:
    s, one = song("di-ʁə o-ʁø"), take.Take(notes=[dict(n=2, say={"ʁ": "r"}), dict(n=4, sounds="l ø")])
    assert ["".join(y.ph) for y in take.respell(s, one, {"ʁ": "ɾ", "d": "t"}).syllables] == ["ti", "rə", "o", "lø"]
    assert take.respell(s, None) is s and isinstance(edit.EDGE, int)


def test_the_tongue_touches_once_in_a_tap_and_twice_in_a_roll() -> None:
    rng = np.random.default_rng(1)
    ph = np.full(200, phones.ID["a"])
    ph[50:56], ph[100:112] = phones.ID["ɾ"], phones.ID["r"]
    y = rng.normal(size=len(ph) * HOP).astype(np.float32)
    z = say.touched(y, ph)
    level = 20 * np.log10(np.abs(z / y)[:len(y) // 256 * 256].reshape(-1, 256)).mean(1)  # 6 ms each
    deep = np.flatnonzero(np.diff(np.r_[0, level < -12, 0]) == 1) * 256 / HOP
    assert [round(float(a)) for a in deep // 25] == [2, 4, 4]
    assert np.abs(z - y)[:45 * HOP].max() < 1e-6 and np.abs(z - y)[120 * HOP:].max() < 1e-6


def test_a_voice_without_an_r_is_left_as_it_is() -> None:
    y = np.ones(20 * HOP, np.float32)
    assert say.touched(y, np.full(20, phones.ID["a"])) is y

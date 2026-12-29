"""Rules of colours. No model is needed: the voices here are sums of overtones whose colour is known."""

import json
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vox import colour, example, like_colour, phones, sing, timbre, tint, tone  # noqa: E402
from vox.audio import BANDS, FPS, HOP, SR, loudness, mel  # noqa: E402
from vox.colour import Colour, asked  # noqa: E402
from vox.stage import Piece  # noqa: E402

LONG = 60  # frames of a sound
FORMANTS = {"a": (750, 1250), "e": (420, 2000), "i": (300, 2300), "o": (450, 850), "u": (320, 750)}


def throat(f: float, vowel: str, f0: float = 0.0) -> float:
    """dB of an overtone at f Hz. This one does not care which note is sung."""
    bump = sum(16 * np.exp(-0.5 * (np.log2(f / p) / 0.22) ** 2) for p in (*FORMANTS[vowel], 2900))
    return bump - 9 * np.log2(f / 200)


@cache
def sung(ring: float = 0, bright: float = 0, first: float = 0, notes: tuple[int, ...] = (50, 57, 62),
         words: str = "aeiou", times: int = 2, who: Callable = throat) -> tuple[np.ndarray, dict]:
    """The picture of somebody who sings every vowel on every note, and its frames."""
    ph, f0 = [], []
    for v in words * times:
        for n in notes:
            ph += [phones.ID[v]] * LONG
            f0 += [440 * 2 ** ((n - 69) / 12)] * LONG
    ph, f0 = np.array(ph), np.array(f0, np.float32)
    turn = 2 * np.pi * np.cumsum(np.repeat(f0, HOP)) / SR
    x = np.zeros(len(turn))
    for k in range(1, 90):
        f = k * f0
        db = np.array([who(q, phones.SYMBOLS[p], n) for q, p, n in zip(f, ph, f0)])
        db += np.interp(np.log2(f), np.log2([1900, 2400, 3600, 4600]), [0, ring, ring, 0])
        db += bright * np.clip(np.log2(f / 800), -2, np.log2(10)) + first * (k == 1)
        x += np.repeat(np.where(f < 15000, 10 ** (db / 20), 0), HOP) * np.sin(k * turn + k * k)
    x = torch.from_numpy((x / np.abs(x).max() * 0.5).astype(np.float32))[None]
    loud = loudness(x)[0].numpy()[:len(ph)]
    at = np.arange(len(ph)) % LONG
    return mel(x)[0].numpy()[:len(ph)], dict(ph=ph, f0=f0, loud=loud, noise=loud - 25, voiced=np.ones(len(ph), int),
                                             since=at.astype(np.float32), until=(LONG - 1 - at).astype(np.float32))


def seen(card: Colour, m: np.ndarray, f: dict, **how) -> timbre.Seen:
    return timbre.seen(m + tint.gain(card, m, f, **how) / 8.686, f)


def hand(**dials) -> Colour:
    return Colour(hand={k.replace("_", " "): v for k, v in dials.items()})


def test_a_card_says_what_one_singer_has_more_than_another() -> None:
    a, b = (colour.read(timbre.seen(*sung(**d)), own=True) for d in ({}, dict(ring=6, bright=-1)))
    assert b.usual["ring"] - a.usual["ring"] == pytest.approx(6, abs=0.8)
    assert b.usual["brightness"] - a.usual["brightness"] == pytest.approx(-1, abs=0.3)
    assert abs(b.usual["fundamental"] - a.usual["fundamental"]) < 0.8


def test_the_rendering_gets_what_it_lacks_and_no_more() -> None:
    there, (m, f) = sung(ring=6, bright=-1), sung()
    card, goal = colour.read(timbre.seen(*there), own=True), timbre.seen(*there)
    before, after = (np.nanmean(np.abs(x.d - goal.d)) for x in (timbre.seen(m, f), seen(card, m, f)))
    assert before > 1.5 and after < 0.5
    assert np.abs(tint.gain(card, *there)).max() < 0.5  # who has it already gets nothing


def test_the_first_overtone_is_as_strong_as_the_singers() -> None:
    there, (m, f) = sung(first=5), sung()
    card, goal = colour.read(timbre.seen(*there), own=True), timbre.seen(*there).first.mean()
    assert goal - timbre.seen(m, f).first.mean() == pytest.approx(5, abs=0.6)
    assert seen(card, m, f).first.mean() == pytest.approx(goal, abs=0.6)


def test_seconds_of_a_singer_say_less_than_minutes() -> None:
    m, f = sung(ring=8)
    x = timbre.seen(m, f)
    little = colour.read(x)
    much = colour.read(sum([x] * 20, x))
    assert 0 < little.usual["ring"] < much.usual["ring"] < colour.read(x, own=True).usual["ring"] + 0.1


def test_by_hand_beats_the_recording() -> None:
    card, (m, f) = colour.read(timbre.seen(*sung(ring=6)), own=True), sung()
    before = colour.read(seen(card, m, f), own=True).usual["ring"]
    card.hand = dict(ring=4)
    assert colour.read(seen(card, m, f), own=True).usual["ring"] == pytest.approx(before + 4, abs=0.6)


def test_nothing_of_a_card_is_nothing() -> None:
    m, f = sung()
    card = colour.read(timbre.seen(*sung(ring=6)), own=True)
    card.hand = dict(ring=3, brightness=1, fundamental=4, breath=5, formants=5, s=9, hiss=3, vowels=dict(a={"ring": 1}))
    none = card.times(0)
    assert not tint.gain(none, m, f).any() and tint.breathe(none, f) is f["noise"]
    assert not tint.gain(Colour(), m, f).any()


def test_twice_as_much_is_twice_as_much() -> None:
    m, f = sung()
    card = hand(ring=2)
    one = tint.gain(card, m, f)
    card = card.times(2)
    held = timbre.held(f, len(m))
    at = np.abs(BANDS - 3000).argmin(), np.abs(BANDS - 800).argmin()
    one, two = (np.ptp(g[held][:, at], axis=1).mean() for g in (one, tint.gain(card, m, f)))
    assert one == pytest.approx(2, abs=0.1) and two == pytest.approx(4, abs=0.1)


def test_the_fundamental_goes_with_the_note() -> None:
    m, f = sung(notes=(57, 69, 76))
    low = timbre.look(m, f)
    more = timbre.look(m + tint.gain(hand(fundamental=6), m, f) / 8.686, f).first - low.first
    for n in (57, 69, 76):
        here = np.abs(low.h - (n - 60) / 12) < 0.01
        assert more[here].mean() == pytest.approx(6, abs=0.8), n


def test_formants_move_and_overtones_stay() -> None:
    m, f = sung(notes=(45,), words="a")
    y = m + tint.gain(hand(formants=12), m, f) / 8.686
    held = timbre.held(f, len(m))
    region = (BANDS > 500) & (BANDS < 2000)
    a, b = (timbre.envelope(x[held], f["f0"][held]).mean(0)[region] for x in (m, y))
    ways = np.linspace(-0.4, 0.4, 161)
    x = np.log2(BANDS[region])
    fits = [np.corrcoef(np.interp(x - w, x, a)[12:-12], b[12:-12])[0, 1] for w in ways]
    assert 100 * (2 ** ways[int(np.argmax(fits))] - 1) == pytest.approx(12, abs=2.5)
    low = BANDS < 600  # where every overtone is a peak of its own
    assert m[held].mean(0)[low].argmax() == y[held].mean(0)[low].argmax()
    up = tint.gain(hand(low_formants=12), m, f)[held].mean(0)
    assert np.ptp(up[BANDS > 2200]) < 0.2 < np.ptp(up[BANDS < 1000])  # those above 1 kHz have a dial of their own


def test_a_step_of_chest_is_as_far_as_singers_go() -> None:
    m, f = sung()
    held, note = timbre.held(f, len(m)), np.round(60 + 12 * timbre.height(f["f0"]))
    d = timbre.trained()["chest"]
    for steps in (1, 2, -1):
        y = m + tint.gain(hand(chest=steps), m, f) / 8.686
        got = (timbre.first(y, f["f0"]) - timbre.first(m, f["f0"]))[held]
        for n in (50, 57, 62):
            want = steps * np.interp(n / 12 - 5, [colour._height(k) for k in d["notes"]], np.array(d["way"])[:, -1])
            assert got[note[held] == n].mean() == pytest.approx(want, abs=0.5)
        assert np.abs(timbre.level(y) - timbre.level(m))[held].mean() < 0.3


def test_a_step_of_chest_comes_on_top_of_a_school() -> None:
    m, f = sung()
    q = timbre.held(f, len(m))
    plain, more = (sing.Singer.over(torch.from_numpy(m)[None], f, sing.Style(colour=dict(tone="opera", **d)))
                   for d in ({}, dict(chest=1)))
    alone = tint.gain(hand(chest=1), m + plain / 8.686, f)
    assert np.abs(more - plain - alone)[q].max() < 1e-6 and np.abs(alone[q]).max() > 2


def test_what_is_laid_over_a_picture_is_in_the_sound() -> None:
    """And nothing where nothing is laid."""
    rng = np.random.default_rng(1)
    y = np.convolve(rng.normal(size=200 * HOP), [1, 0.9], "same").astype(np.float32) * 0.1
    more = np.zeros((200, len(BANDS)))
    more[60:140] = 8 * np.sin(np.arange(len(BANDS)) / 12)
    z = tint.sifted(y, more)
    assert z.dtype == y.dtype and len(z) == len(y)
    assert np.abs(z[:55 * HOP] - y[:55 * HOP]).max() < 1e-6 and np.abs(z[145 * HOP:] - y[145 * HOP:]).max() < 1e-6
    was, now = (np.exp(2 * mel(torch.from_numpy(v)[None])[0].numpy()[70:130]).mean(0) for v in (y, z))
    assert np.abs(10 * np.log10(now / was) - more[100]).max() < 0.5
    assert np.array_equal(tint.sifted(y, np.zeros_like(more)).round(6), y.round(6))


def test_a_vowel_stays_as_loud_as_it_was() -> None:
    m, f = sung()
    held = timbre.held(f, len(m))
    for card in (hand(fundamental=10), hand(ring=12), hand(brightness=-2), hand(formants=8)):
        y = m + tint.gain(card, m, f) / 8.686
        assert np.abs(timbre.level(y) - timbre.level(m))[held].mean() < 0.3


def test_what_depends_on_height_does() -> None:
    m, f = sung(notes=(50, 56, 62))
    d = tint.gain(Colour(hand={"if": {"higher": {"ring": 6}}}), m, f)
    held, at = timbre.held(f, len(m)), (np.abs(BANDS - 3000).argmin(), np.abs(BANDS - 1200).argmin())
    ring = [(d[q][:, at[0]] - d[q][:, at[1]]).mean() for n in (50, 56, 62)
            for q in [held & (np.abs(timbre.height(f["f0"]) * 12 + 60 - n) < 0.1)]]
    assert ring == pytest.approx([-3, 0, 3], abs=0.3)  # the middle of the piece stays


def test_one_vowel_alone() -> None:
    m, f = sung()
    d = np.abs(tint.gain(hand(vowels=dict(a=dict(ring=6))), m, f)).max(1)
    here = f["ph"] == phones.ID["a"]
    inside = np.minimum(f["since"], f["until"]) > tint.SOFT
    assert d[here & inside].min() > 3 and d[~here & inside].max() < 1e-4


def test_a_part_gets_what_the_whole_got() -> None:
    m, f = sung()
    card = colour.read(timbre.seen(*sung(ring=6, bright=1)), own=True)
    all_, (a, c) = tint.gain(card, m, f), (400, 800)
    part = tint.gain(card, m[a:c], {k: v[a:c] for k, v in f.items()}, whole=(m, f))
    assert np.abs(part - all_[a:c])[tint.SOFT:-tint.SOFT].max() < 1e-3


def test_little_in_a_hole_is_corrected_little() -> None:
    m, f = sung()
    card = colour.read(timbre.seen(*sung(ring=6)), own=True)
    half = tint.gain(card, m, f, few=int(timbre.held(f, len(m)).sum()))
    held = timbre.held(f, len(m))
    assert np.abs(half[held]).mean() == pytest.approx(0.5 * np.abs(tint.gain(card, m, f)[held]).mean(), rel=0.1)


def test_more_breath_in_the_vowels_alone_and_never_more_than_voice() -> None:
    _, f = sung()
    f = f | dict(ph=np.where(np.arange(len(f["ph"])) < 300, phones.ID["s"], f["ph"]))
    more = tint.breathe(hand(breath=6), f) - f["noise"]
    assert not more[:300].any() and more[300:] == pytest.approx(6, abs=1e-4)
    assert (tint.breathe(hand(breath=60), f) <= f["loud"]).all()


def recorded(always: float = -90, along: float = -90) -> example.Example:
    """Somebody who sings and then is silent, as vox.example hears it: with noise that never stops, so many dB, and with
    noise that comes and goes with the voice, so many dB beside it."""
    (m, f), rest = sung(), 2 * LONG
    n, ph = len(m) + rest, f["ph"][::LONG]
    noise = [10 ** (np.r_[x, np.full(rest, -90.0)] / 10) for x in (f["noise"], f["loud"] + along)]
    none = dict.fromkeys(("word", "pitch", "kind", "notedur", "tech", "guess", "bad", "clear"), [0] * (len(ph) + 1))
    clip = none | dict(id="recording", ph=[*(phones.SYMBOLS[k] for k in ph), phones.SIL], n=n, lang="it",
                       t0=[k * LONG / FPS for k in range(len(ph) + 1)])
    still = np.zeros(rest)
    return example.Example(np.zeros(1), 1.0, clip, np.r_[f["f0"], still], np.r_[f["voiced"], still], np.r_[
        f["loud"], still - 90], 10 * np.log10(sum(noise) + 10 ** (always / 10)), np.r_[m, np.full((rest, 128), -11.5)],
        "it", 0.0)


def by_colour(e: example.Example, monkeypatch, folder: Path) -> Colour:
    monkeypatch.setattr(colour, "listened", lambda *_: e)
    monkeypatch.setattr("sys.argv", ["colour", str(folder / "anna.json"), "aria.wav"])
    colour.main()
    return Colour.load(folder / "anna.json")


def by_like(e: example.Example, *_) -> Colour:
    case = SimpleNamespace(listen=lambda a, b: e, sound=lambda *_: None, who="anna", name="aria")
    return like_colour.card(case, 0, 9)


@pytest.mark.parametrize("read", [by_colour, by_like])
def test_the_noise_of_a_recording_is_not_the_singers_breath(read, monkeypatch, tmp_path, capsys) -> None:
    clean, steady, along = (read(recorded(**d), monkeypatch, tmp_path) for d in (
        {}, dict(always=recorded().noise[:LONG].mean() + 6), dict(along=-3)))
    assert steady.usual["breath"] == pytest.approx(clean.usual["breath"], abs=1.5)
    assert clean.usual["breath"] < 4 and along.usual["breath"] == colour.AIR
    assert "dB more breath than usual was heard" in capsys.readouterr().out
    assert clean.usual | dict(breath=0) == steady.usual | dict(breath=0) == along.usual | dict(breath=0)


def test_a_hiss_is_moved_and_the_vowels_are_not() -> None:
    m, f = sung()
    m, ph = m.copy(), f["ph"].copy()
    ph[60:120] = phones.ID["s"]
    m[60:120] = -9 + 4 * np.exp(-0.5 * (np.log2(BANDS / 6000) / 0.3) ** 2)
    f = f | dict(ph=ph)
    d = tint.gain(hand(s=-15, hiss=3), m, f)
    assert np.abs(d[130:]).max() < 1e-9

    def middle(x: np.ndarray) -> float:
        p = np.exp(2 * x[80:100].mean(0)) * timbre.WIDE * (BANDS > 2000)
        return 2 ** float((p * np.log2(BANDS)).sum() / p.sum())

    assert middle(m + d / 8.686) / middle(m) == pytest.approx(0.85, abs=0.03)


def test_a_card_is_the_same_when_opened_again(tmp_path) -> None:
    c = colour.read(timbre.seen(*sung(ring=5)), "anna", "a line")
    c.hand = {"formants": -3, "vowels": {"a": {"ring": 2, "eq": {"500": 1.5}}}, "if": {"louder": {"brightness": 0.2}}}
    c.save(tmp_path / "anna.json")
    d = asked(str(tmp_path / "anna.json"))
    assert (d.amount, d.hand, d.usual, d.vowels, d.ifs) == (1, c.hand, c.usual, c.vowels, c.ifs)
    m, f = sung()
    assert np.abs(tint.gain(c, m, f) - tint.gain(d, m, f)).max() < 0.5  # its notes are written as whole ones


@pytest.mark.parametrize("d, what", [
    ({"usuall": {}}, "usuall"), ({"by hand": {"rign": 3}}, "rign"), ({"by hand": {"vowels": {"q": {}}}}, "q"),
    ({"by hand": {"vowels": {"a": {"breath": 1}}}}, "breath"), ({"by hand": {"if": {"faster": {}}}}, "faster"),
    ({"by hand": {"if": {"higher": {"formants": 2}}}}, "formants"), ({"s": {"hz": 7000}}, "hz"),
    ({"usual": {"ring": 3}}, "by hand"), ({"heard": {"notes": ["H4"], "level": [0]}, "usual": {}}, "H4"),
    ({"by hand": {"ring": "6"}}, "ring .* number, not '6'"), ({"by hand": {"if": {"higher": 2}}}, "which number"),
    ({"by hand": {"eq": {"520": 1}}}, "no band is called '520'"), ({"by hand": {"eq": {"500": "1"}}}, "500 .* number"),
    ({"by hand": {"eq": 3}}, "3 in .* which band"), ({"amount": "much"}, "amount .* number"),
    ({"by hand": {"vowels": {"a": {"brightness": None}}}}, "brightness .* number")])
def test_a_slip_of_the_pen_is_told(tmp_path, d, what) -> None:
    (tmp_path / "c.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match=what):
        Colour.load(tmp_path / "c.json")


def test_bands_that_are_not_named_stay_as_they_are() -> None:
    """They were filled up from their neighbours, so one band alone moved all, and a card said something else in the
    file than when it was read."""
    y = dict(zip(colour.BANDS, colour.curve({"eq": {"6300": -4, "500": 1.5}})))
    assert {k: v for k, v in y.items() if v} == {"500": 1.5, "6300": -4}
    m, f = sung()
    d = tint.gain(hand(eq={"6300": -4}), m, f)
    here, there = (d[:, np.abs(BANDS - hz).argmin()] for hz in (6300, 1000))
    assert (here - there).mean() == pytest.approx(-4, abs=0.5)
    assert np.ptp(d[:, (BANDS > 200) & (BANDS < 4500)], axis=1).max() < 0.01  # the whole may be a little louder


@pytest.mark.parametrize("main, words", [
    (colour.main, "aria.wav song.wav"), (tone.main, "song.wav --out aria.wav"), (tone.main, "VS-f8 --out aria.wav")])
def test_a_recording_is_not_written_over(tmp_path, monkeypatch, capsys, main, words) -> None:
    """Whoever forgets the name of the card names a recording in its place."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["vox", *words.split()])
    (tmp_path / "aria.wav").write_bytes(b"sung once")
    with pytest.raises(SystemExit):
        main()
    assert "aria.wav will be written" in capsys.readouterr().err
    assert (tmp_path / "aria.wav").read_bytes() == b"sung once"


WITHOUT = "words.txt cannot be read without ffmpeg"  # what is said where it is missing


@pytest.mark.parametrize("main, words, what", [
    (colour.main, "a.json aria.wav", "no recording aria.wav"), (tone.main, "aria.wav", "no recording aria.wav"),
    (colour.main, "a.json words.txt", f"from words.txt|{WITHOUT}"),
    (tone.main, "words.txt", f"can be read from words.txt|{WITHOUT}"),
    (colour.main, "a.json VS-f88", "no card of 'VS-f88'"), (tone.main, "VS-f88", "no card of 'VS-f88'"),
    (tone.main, "nobody.json", "nobody.json"), (tone.main, "opera", "opera tenor")])
def test_what_is_wrong_is_said_in_a_line(tmp_path, monkeypatch, main, words, what) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["vox", *words.split()])
    (tmp_path / "words.txt").write_text("Da tempeste")
    with pytest.raises(SystemExit, match=what):
        main()
    assert not (tmp_path / "a.json").exists()


def test_a_few_words_are_a_card_too(tmp_path) -> None:
    c = colour.read(timbre.seen(*sung(ring=5)), "anna")
    c.hand = dict(ring=2, s=-6)
    c.save(tmp_path / "anna.json")
    d = asked({"like": "anna.json", "amount": 0.5, "ring": 4, "vowels": {"a": {"brightness": 1}}}, at=tmp_path)
    # by hand beats the recording, and stays as it was said however little of the recording is taken
    assert d.amount == 0.5 and d.hand == {"ring": 4, "s": -6, "vowels": {"a": {"brightness": 1}}} and d.usual == c.usual
    e = asked("anna.json:1.5", at=tmp_path)
    assert e.amount == 1.5 and e.hand == dict(ring=3, s=-9)
    text = json.dumps({"like": str(tmp_path / "anna.json"), "ring": 4})  # as on a command line
    assert asked(text).hand == sing.Style(colour=text).colour.hand == dict(ring=4, s=-6)
    assert sing.Style(colour={"ring": 3}).colour == Colour(hand=dict(ring=3)) and sing.Style(colour="").colour is None
    with pytest.raises(ValueError, match="rign"):
        asked({"like": "anna.json", "rign": 4}, at=tmp_path)


def test_several_cards_make_one_between_them(tmp_path) -> None:
    a, b = (colour.read(timbre.seen(*sung(**k)), n) for k, n in ((dict(ring=6), "a"), (dict(bright=-2, first=4), "b")))
    a.save(tmp_path / "a.json"), b.save(tmp_path / "b.json")
    f = sung()[1]
    ph, h, loud = f["ph"], timbre.height(f["f0"]), f["loud"]
    one, two = (c.says(ph, h, loud) for c in (a, b))
    even = colour.asked({"like": ["a.json", "b.json"]}, at=tmp_path)
    more = colour.asked({"like": {"a.json": 1, "b.json": 3}, "ring": 2}, at=tmp_path)
    for c, w in ((even, 0.5), (more, 0.75)):
        for x, y, z in zip(c.says(ph, h, loud), one, two):
            assert np.abs(x - (1 - w) * y - w * z)[timbre.VOWEL[ph]].max() < 0.25  # as far as they are rounded
    assert more.hand == dict(ring=2) and even.name == "a and b"
    even.save(tmp_path / "c.json")
    assert colour.asked("c.json", at=tmp_path).heard is not None
    assert colour.is_own({"like": ["a.json", "own"]}) and not colour.is_own({"like": ["a.json"]})
    with pytest.raises(ValueError, match="nothing to mix"):
        colour.between([a, colour.Colour(hand=dict(ring=3))], [1, 1])


def test_ones_own_colour_needs_a_recording() -> None:
    for what in ("own:0.5", {"like": "own", "ring": 2}, '{"like": "own:2"}'):
        assert colour.is_own(what)
        with pytest.raises(ValueError, match="recording"):
            asked(what)
    assert not any(colour.is_own(x) for x in ("", "owner.json", "VS-m1", {"ring": 2}))


def paints(m: np.ndarray, f: dict) -> tuple[sing.Singer, dict, dict]:
    """A singer whose voice paints m whatever it is told; f as it wants its frames; and what the vocoder was given."""
    s, n, given, zero = object.__new__(sing.Singer), len(m), {}, torch.zeros(1, len(m), dtype=torch.long)

    class Voice:
        class shape:
            hues = 0

        class ctx:
            class singer:
                weight = torch.zeros(1, 4)

        @staticmethod
        def paint(b, **_):
            return torch.from_numpy(m)[None]

    class Voc:
        @staticmethod
        def long(x, f0):
            given["m"] = x
            return torch.zeros(1, n * HOP)

    s.dev, s.voice, s.voc, s.meta = "cpu", Voice, Voc, dict(singers=[])
    b = {k: torch.from_numpy(np.asarray(v))[None] for k, v in f.items()} | dict(
        lang=zero, hum=torch.full((1, n), -99.0), note=torch.ones(1, n), ph_prev=zero, ph_next=zero,
        clear=torch.zeros(1, n), tech=zero, n_since=torch.zeros(1, n))
    return s, b, given


def test_without_a_colour_the_picture_is_what_the_voice_painted(monkeypatch) -> None:
    for name in ("gain", "sifted", "breathe", "frames"):
        monkeypatch.setattr(sing.tint, name, None)  # to call one of them would fail
    assert sing.Style().colour is None
    m, f = sung(times=1)
    s, b, given = paints(m, f)
    _, back = s.sound(b, sing.Style(diction=None))
    assert np.array_equal(given["m"][0].numpy(), m) and np.array_equal(back, m)


def test_what_is_sung_again_is_held_against_the_whole(monkeypatch) -> None:
    """Three notes on one vowel say little of a voice."""
    m, f = sung(ring=6)
    a, c = 180, 360
    s, b, given = paints(m[a:c], {k: v[a:c] for k, v in f.items()})
    monkeypatch.setattr(tint, "sifted", lambda y, more: given.update(more=more) or y)
    st = sing.Style(diction=None, colour={"tone": "opera bass"})
    s.sound(b, st, whole=(m, f))
    whole = s.over(torch.from_numpy(m)[None], f, st)[a:c]
    assert np.abs(given["more"] - whole)[20:-20].max() < 0.6


def test_the_filter_comes_when_the_picture_does() -> None:
    more = np.zeros((200, len(BANDS)))
    more[100:] = 1  # dB, from the beginning of frame 100 on
    y = tint.sifted(np.ones(200 * HOP), more)
    assert abs(np.argmax(20 * np.log10(y) > 0.5) - 100 * HOP) < HOP / 10


def test_every_voice_of_a_row_may_have_its_own(tmp_path, monkeypatch) -> None:
    for k, v in (("one", 2), ("two", 5)):
        Colour(hand=dict(ring=v)).save(tmp_path / f"{k}.json")
    p = object.__new__(Piece)
    p.dir, p.want = tmp_path, {}
    monkeypatch.setattr(Piece, "manner", property(lambda self: {}))
    row = dict(part="Bass", voices=["IT-Bass-1", "IT-Bass-2"], colour=["one.json", "two.json:2"])
    assert [p.style(row, k).colour.hand["ring"] for k in (0, 1)] == [2, 10]
    assert [p.style(row | dict(colour="two.json"), k).colour.hand["ring"] for k in (0, 1)] == [5, 5]
    alone = dict(part="Bass", voices=["IT-Bass-1"])
    assert p.style(alone, 0).colour is None
    p.want = dict(style=dict(colour={"like": "one.json", "brightness": -1}))  # for everybody who has none
    assert p.style(alone, 0).colour.hand == dict(ring=2, brightness=-1)
    assert p.style(row, 0).colour.hand == dict(ring=2) and p.style(alone | dict(colour=None), 0).colour is None


def test_the_average_names_nobody() -> None:
    g = timbre.General.load()
    assert g.way.shape == (5 + 2 * len(g.vowels), 24) and len(g.sure) == 25 and set(g.hiss) == {"s", "ʃ"}
    text = (Path(timbre.__file__).parent / "colour.json").read_text("utf-8")
    assert not any(n in text for n in ("Soprano", "Tenor", "Bass", "Alto", "VS-"))

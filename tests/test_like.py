"""A sample is read, and a piece is sung with it. Here the truth is known: what is made up comes back."""
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import test_stage
from test_stage import folder

from vox import (
    accompany,
    chain,
    colour,
    example,
    like,
    like_balance,
    like_breath,
    like_colour,
    like_ornaments,
    like_pitch,
    like_room,
    manner,
    ornament,
    room,
    stage,
    timbre,
)
from vox.audio import FPS, SR

ROW = [dict(part="High", voices=["a"])]


def line(climb: float, rng: np.random.Generator, notes: int = 35) -> tuple[list[chain.Link], list[dict]]:
    """Half a minute of a singer who gets `climb` dB louder with every semitone, ends phrases softly, and varies."""
    row, level, t, h = [], [], 0.5, 0
    for k in range(notes):
        last = k % 7 == 6 or k == notes - 1
        h, d = int(np.clip(h + rng.integers(-4, 5), -7, 7)), float(np.exp(rng.normal(np.log(0.5), 0.4)))
        row.append(chain.Link(69 + h, t, k, "a", onset=[("l", 0.06)], end=t + d if last else None))
        level.append(climb * h - 2 * last + 2.3 * rng.normal())
        t += d + 0.5 * last
    return row, [dict(tune=0, level=float(v - np.median(level))) for v in level]


@pytest.mark.parametrize("climb", [0.0, 0.5, 1.2, 2.6])
def test_how_much_louder_with_height_comes_back(climb: float) -> None:
    rng = np.random.default_rng(1)
    got = np.array([manner.climb([line(climb, rng)]) for _ in range(30)])
    off = np.abs(got[:, 0] - climb)
    assert (off < 2 * got[:, 1]).mean() >= 0.75 and got[:, 1].max() < 0.3 and off.mean() < 0.2
    assert manner.climb([line(climb, rng, 6)]) is None  # too little to say anything


def test_a_note_without_a_pitch_is_not_a_low_one() -> None:
    row, said = line(1.0, np.random.default_rng(1))
    row[10].midi = 0  # the ear heard a vowel there and no pitch
    x = manner.facts(row, said)[:, [manner.FACTS.index(k) for k in ("higher", "up", "down")]]
    assert not x[10].any() and np.abs(x).max() < 1


def tones(rows: list[tuple[float, float, float]], long: float) -> np.ndarray:
    """(2, n): seconds a to b on a MIDI pitch, with overtones."""
    t = np.arange(int(long * SR)) / SR
    x = 0.001 * np.random.default_rng(0).normal(size=len(t))
    for a, b, m in rows:
        on = np.clip(np.minimum(t - a, b - t) / 0.03, 0, 1)
        x += on * sum(0.1 / k * np.sin(2 * np.pi * k * 440 * 2 ** ((m - 69) / 12) * t) for k in range(1, 9))
    return np.stack([x, x])


@pytest.mark.parametrize("above", [-113.0, -98.0, -31.0, 0.0, 17.0, 44.0])
def test_the_pitch_of_the_players_comes_back(above: float) -> None:
    rng = np.random.default_rng(2)
    scale = [50, 53, 57, 60, 62, 65, 69]
    notes = [(k / 2, k / 2 + 0.48, int(m)) for k in range(40) for m in rng.choice(scale, 2, False)]
    x = tones([(a, b, m + above / 100) for a, b, m in notes], 20)
    cents, error = like_pitch.cents(x)
    whole = round((above - cents) / 100)
    assert abs(whole * 100 + cents - above) < 2 * error < 8
    assert like_pitch.semitones(x, notes, cents) == whole
    assert like_pitch.cents(x[:, :SR]) is None


@pytest.mark.parametrize("db", [-4.0, 3.0, 12.0])
def test_how_far_the_voice_stands_above_the_players_comes_back(db: float) -> None:
    rng = np.random.default_rng(3)
    swell = np.interp(np.arange(30 * SR) / SR, np.arange(31), rng.normal(0, 2, 31))
    voice, rest = (0.05 * rng.normal(size=(2, 30 * SR)) for _ in range(2))
    voice = voice * 10 ** ((db + swell) / 20)
    voice[:, 12 * SR:18 * SR] = 0  # an interlude is not a soft voice
    (v, e), = like_balance.numbers(voice, rest).values()
    assert abs(v - db) < 2 * e < 5


def test_an_empty_section_changes_nothing(tmp_path: Path) -> None:
    want = dict(band=[dict(part="Low", **{"as": "piano"})], singers=ROW, style=dict(life=0.5))
    a = stage.Piece(folder(tmp_path / "a", want, **test_stage.TWO))
    d = folder(tmp_path / "b", want | dict(like="like.json"), **test_stage.TWO)
    (d / "like.json").write_text(json.dumps({"from": "nobody"} | {k: {} for k in (*like.WHOLE, *like.ONE)}), "utf-8")
    b = stage.Piece(d)
    assert {k: v for k, v in b.want.items() if k != "like"} == a.want and b.beat()(16) == a.beat()(16)
    assert b.style(b.want["singers"][0], 0) == a.style(ROW[0], 0) and b.hand(b.want["singers"][0]) == a.hand(ROW[0])


def sampled(d: Path, want: dict, **sections: dict) -> stage.Piece:
    kinds, facts = len(manner.COLUMNS), len(manner.FACTS)
    folder(d, want | dict(like="like.json"), **test_stage.TWO)
    manner.Habit("anna", way=np.zeros((1 + facts, kinds)), varies=np.zeros(kinds), left=np.zeros((0, kinds)),
                 seen=np.zeros((0, facts))).save(d / "like-manner.json")
    colour.Colour("anna").save(d / "like-colour.json")
    (d / "like.json").write_text(json.dumps(dict(
        room=dict(rings=[2.0, 0.01]), balance={"voice over players": [9.0, 0.0]}, pitch=dict(cents=[-12, 0], semitones=[
            -1, 0]), time=dict(tempo=[60, 1], late=[-20, 0]), colour=dict(file="like-colour.json"), manner={
            "file": "like-manner.json", "level by height": [2.5, 0.2]}) | sections), "utf-8")
    return stage.Piece(d)


def test_a_piece_is_sung_as_the_sample_says(tmp_path: Path) -> None:
    choir = dict(part="Low", voices=["a", "b"])
    p = sampled(tmp_path, dict(singers=[*ROW, choir]))
    high, low = p.want["singers"]
    assert p.want["hall"]["rt"][3] == pytest.approx(2.0, abs=0.1) and p.want["band_gain"] == {"is": 9.0}
    assert p.want["pitch"] == -1 and p.song("High").syllables[0].notes[0][1] == 71 and p.beat()(4) == pytest.approx(4)
    st, habit = p.style(high, 0), p.hand(high)["habit"]
    assert st.above == -12 and st.against == {"behind": -40} and st.colour.name == "anna" and st.climb == 0
    assert habit.way[1 + manner.FACTS.index("higher"), manner.AT["level"][0]] == 30
    assert low == choir and p.style(low, 0).colour is None  # one singer is not a choir
    with_error = sampled(tmp_path, dict(singers=ROW), balance={"voice over players": [18.0, 6.0]})
    assert with_error.want["band_gain"] == {"is": 12.2}  # half as sure as usual is half believed
    by_hand = sampled(tmp_path, dict(singers=ROW), balance={"voice over players": 18}, manner={"level by height": 1.5})
    assert by_hand.want["band_gain"] == {"is": 18.0} and by_hand.style(by_hand.want["singers"][0], 0).climb == 1


def test_what_the_piece_says_itself_counts_more(tmp_path: Path) -> None:
    colour.Colour("berta").save(tmp_path / "berta.json")
    row = ROW[0] | dict(habits="like-manner.json", style=dict(climb=1.0))
    own = dict(hall="church", band_gain=0.0, pitch=2, cents=5, tempo=[["1", 90]], style=dict(
        against=dict(behind=7), colour="berta.json", climb=0.5), singers=[row])
    p = sampled(tmp_path, own)
    assert all(p.want[k] == own[k] for k in own if k != "singers") and p.want["singers"] == [row]
    st = p.style(p.want["singers"][0], 0)
    assert st.colour.name == "berta" and st.climb == 1.0 and st.against == dict(behind=7) and st.above == 5
    (tmp_path / "all.json").write_text('{"complete": true, "notes": []}', "utf-8")
    p = sampled(tmp_path, dict(singers=[ROW[0] | dict(take="all.json")]))
    assert "habits" not in p.want["singers"][0]  # it says everything itself


@pytest.mark.parametrize("wrong, word", [(dict(rooms={}), "section 'rooms'"), (dict(room=dict(ring=2)), "no 'ring'")])
def test_a_slip_in_the_file_is_an_error(tmp_path: Path, wrong: dict, word: str) -> None:
    with pytest.raises(ValueError, match=word):
        sampled(tmp_path, dict(singers=ROW), **wrong)


def test_one_number_as_tempo_keeps_the_proportions_of_the_score(tmp_path: Path) -> None:
    p = stage.Piece(folder(tmp_path, dict(tempo=120), **test_stage.TWO))
    p.info["tempi"] = [(0.0, 60.0), (8.0, 30.0)]
    assert p.beat()(8) == pytest.approx(4, abs=0.01) and p.beat()(12) == pytest.approx(8, abs=0.01)


def test_a_tempo_may_be_a_shape_and_the_sample_says_how_fast(tmp_path: Path) -> None:
    shape = [["1", 40], ["3", 80, "step"]]
    want = dict(singers=ROW, tempo=dict(shape=shape))
    time = dict(tempo=[40, 0], quarters=[8, 16])  # it was read from bars 3 and 4
    c = sampled(tmp_path, want, time=time).beat()
    assert c(16) - c(8) == pytest.approx(12, abs=0.05) and c(8) == pytest.approx(24, abs=0.05)
    assert sampled(tmp_path, want | dict(tempo=shape), time=time).beat()(16) == pytest.approx(18, abs=0.05)  # its own
    assert sampled(tmp_path, want, time={}).beat()(16) == pytest.approx(18, abs=0.05)


def test_a_case_knows_the_words_and_their_places() -> None:
    words = (0, "When", 5), (1, "laid", 6), (2, "earth", 9)
    sung = [dict(part="a", w=w, word=x, on=t, off=t + 0.3) for w, x, t in words]
    sung.insert(2, sung[1] | dict(on=7, off=7.5))
    c = like.Case("a", "a", "", "", dict(clock=[[0, 0], [1, 1]], bars=[], sung=sung))
    assert c.words(4, 8) == "When@1.00 laid@2.00,3.00" and c.words(20, 30) == ""
    sung[0]["part"] = "b"
    assert c.words(4, 8) == ""  # two people


def test_what_the_separation_took_away_is_given_back() -> None:
    rng = np.random.default_rng(4)
    voice = 0.1 * rng.normal(size=(1, 10 * SR)).repeat(2, 0)
    f = np.fft.rfftfreq(voice.shape[1], 1 / SR)
    cut = np.where((f > 5000 / 1.122) & (f < 5000 * 1.122), 0.5, 1.0)
    alone = np.fft.irfft(np.fft.rfft(voice) * cut)
    for louder in (1, 3):  # a recording and its parts need not be equally loud
        got = dict(zip(timbre.POINTS, like_colour.taken(louder * voice, alone, 1e-3 * voice)))
        assert got.pop(5000) == pytest.approx(6, abs=0.5) and not any(got.values())


def test_a_hall_colours_what_sounds_in_it() -> None:
    assert np.abs(like_room.tone("dry")[timbre.POINTS <= 10000]).max() < 0.6
    assert np.abs(like_room.tone("church")).max() > 2
    x = room.stage([np.random.default_rng(1).normal(size=20 * SR)], [(0.0, 2.6)], "church")[:, 5 * SR:20 * SR]
    f, p = np.fft.rfftfreq(x.shape[1], 1 / SR), (np.abs(np.fft.rfft(x)) ** 2).sum(0)
    db = 10 * np.log10([p[(f > z / 1.122) & (f < z * 1.122)].mean() for z in timbre.POINTS])
    q = timbre.POINTS >= 250
    assert (db - db[q & (timbre.POINTS <= 800)].mean())[q] == pytest.approx(like_room.tone("church")[q], abs=0.7)


def test_the_card_is_that_of_the_voice_without_its_hall(monkeypatch: pytest.MonkeyPatch) -> None:
    rng, n, how = np.random.default_rng(1), 3000, dict(rings=(3.0, 0.01), wet=(0.0, 0.01))
    own = 4 * np.sin(np.arange(len(timbre.POINTS)))
    one = np.zeros(n)
    dry = timbre.Seen(one.astype(int) + 9, rng.normal(size=n), -20 + rng.normal(size=n), own + rng.normal(
        size=(n, len(own))), one, one, np.arange(n) // 300, np.zeros((0, 3)))
    hall = like_room.says(like.fill(like_room.USUAL, how, like_room.DIFFER, like_room.NUMBERS))["hall"]
    wet = replace(dry, d=dry.d + like_room.tone(hall))
    monkeypatch.setattr(like.Case, "listen", lambda *a: SimpleNamespace(quiet=lambda: "without its noise"))
    monkeypatch.setattr(like.Case, "sound", lambda c, a, b, which: None if which == "rest" else np.zeros((2, 9)))
    monkeypatch.setattr(like_room, "numbers", lambda x: how)
    monkeypatch.setattr(colour, "of_example", lambda e: {"without its noise": wet}[e])
    got = like_colour.card(like.Case("a", "a", "", "", dict(clock=[[0, 0], [1, 1]], bars=[])), 0, 40)
    assert got.amount == 1 and np.abs(like_room.tone(hall)).max() > 2
    assert colour.curve(got.usual) == pytest.approx(colour.curve(colour.read(dry).usual), abs=0.15)


def trilled(n: int, plain: int = 8, low: float = -1.0) -> tuple[np.ndarray, list[dict]]:
    """n trills, held 0.55 of the note and 7.6 turns a second, between plain notes with a wide vibrato; and the case's
    rows. Everything sounds `low` semitones from what is written."""
    rng, long, y, rows = np.random.default_rng(2), 1.4, [], []
    for k in range(n + plain):
        midi, at = (72, 74, 76)[k % 3], k * 1.6
        d = ornament.full(ornament.said({"trill": dict(begin="above", hold=0.55, rate=7.6)}),
                          ornament.style(None, "fr"), (200, 200, 100)[k % 3], 200)
        t = (np.arange(int(1.6 * FPS)) + 0.5) / FPS
        z = ornament.draw(d, t, long, 0).z if k < n else 45 * np.sin(2 * np.pi * 5.6 * t)
        y.append(np.where(t < long, midi + low + (z + rng.normal(0, 6, len(t))) / 100, np.nan))
        rows.append(dict(part="a", q=2 * k, to=2 * k + 2, midi=[midi], word="ah", w=k, k=0, on=at, off=at + long,
                         sure=1))
    return np.concatenate(y), rows


def test_who_seldom_breathes_is_heard_to(tmp_path: Path) -> None:
    def case(ease: float) -> like.Case:
        text = "come away, fellow sailors, come away, your anchors be weighing. time and tide will admit no delaying,"
        words_ = (text + " " + text.replace(",", "") + " ").split() * 2
        sung = [dict(part="a", q=k, to=k + 1, midi=[70], word=x, w=k, k=0, on=0.8 * k, off=0.8 * k + 0.65, sure=1,
                     ph=["t", "a"]) for k, x in enumerate(words_)]
        c = like.Case("a", "a", "", "", dict(clock=[[0, 0], [999, 799.2]], bars=[], sung=sung))
        for r, stops in zip(sung, like_breath.chosen(c, sung, ease)):
            r["off"] -= 0.4 * stops
        return c

    got = {e: like_breath.read(case(e), 0, 60)["ease"] for e in (4.0, 8.0, 16.0)}
    for true, (x, error) in got.items():
        assert abs(np.log(x / true)) < max(0.12, 2 * error / x), (true, x, error)
    assert like_breath.read(case(8.0), 0, 4) == {}
    assert 9 < sampled(tmp_path, dict(singers=ROW), breath=dict(ease=got[8.0])).want["ease"] < 13


def test_the_trills_of_a_sample_come_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def got(n: int) -> dict:
        y, rows = trilled(n)
        rows += [dict(rows[0], midi=[m, m], on=0.01, off=0.02) for m in (65, 67, 69, 71)]  # the others of the key
        c = like.Case("a", "a", "", "", dict(clock=[[0, 0], [99, 99]], bars=[], sung=rows))
        monkeypatch.setattr(like_ornaments, "_pitch", lambda *a: y)
        return like_ornaments.read(c, 0, 99)

    x = got(6)
    for k, true in (("trill held", 0.55), ("trill rate", 7.6)):
        assert abs(x[k][0] - true) < 2 * x[k][1] < 0.6 * true, (k, x[k])
    assert got(2) == {} and got(0) == {}  # too few, and vibrato alone

    p = sampled(tmp_path, dict(singers=ROW), ornaments={k: list(v) for k, v in x.items()})
    how = p.style(p.want["singers"][0], 0).ornaments["trill"]
    assert how["begin"] == "above" and 0.5 < how["hold"] < 0.56 and 7.2 < how["rate"] < 7.7
    p = sampled(tmp_path, dict(singers=ROW, style=dict(ornaments="modern")), ornaments=x)
    assert p.style(p.want["singers"][0], 0).ornaments == "modern"


def test_the_players_stand_below_the_voice_as_in_the_sample(tmp_path: Path) -> None:
    def noise(hz: float) -> np.ndarray:
        x = np.fft.rfft(np.random.default_rng(1).normal(size=18 * SR))
        x[np.abs(np.fft.rfftfreq(18 * SR, 1 / SR) - hz) > 200] = 0
        return np.fft.irfft(x)

    def heard(p: stage.Piece, a: float, b: float) -> float:
        stage.mix(p)
        x = np.fft.rfft(sf.read(p.dir / "mix.wav")[0].T)
        f = np.fft.rfftfreq(len(sf.read(p.dir / "mix.wav")[0]), 1 / SR)
        voice, band = (np.fft.irfft(x * (abs(f - hz) < 250))[:, int(a * SR):int(b * SR)] for hz in (600, 1800))
        return like_balance.numbers(voice, band)["voice over players"][0]

    where = {"voice over players": [9.0, 0.0], "quarters": [8, 16]}
    p = sampled(tmp_path, dict(singers=ROW, band=[{"part": "Low", "as": "lute"}], tempo=[["1", 60]]), balance=where)
    (p.dir / "stems").mkdir()
    voice = noise(600) * np.where(np.arange(18 * SR) < 9 * SR, 1.0, 0.3)  # softer in the second half
    sf.write(p.dir / "stems/High-1.wav", voice, SR, subtype="FLOAT")
    sf.write(p.dir / "band.wav", 0.01 * noise(1800), SR, subtype="FLOAT")
    assert p.want["band_gain"] == {"is": 9.0, "quarters": [8, 16]}
    assert heard(p, 8.9, 16.9) == pytest.approx(9, abs=0.3)
    p.want["band_gain"] = {"is": 9.0, "quarters": [0, 8]}
    assert heard(p, 0.9, 8.9) == pytest.approx(9, abs=0.3)
    del p.want["band_gain"]  # unasked as far as in recordings, whatever the hall does to them
    for hall in ("chamber", "church"):
        p.want["hall"] = hall
        assert heard(p, 0.9, 16.9) == pytest.approx(like_balance.USUAL["voice over players"], abs=0.3)
    apart = np.arange(18 * SR) < 5 * SR  # they never sound together: nothing to balance, unless it was asked for
    sf.write(p.dir / "stems/High-1.wav", voice * apart, SR, subtype="FLOAT")
    sf.write(p.dir / "band.wav", 0.01 * noise(1800) * np.roll(apart, 12 * SR), SR, subtype="FLOAT")
    stage.mix(p)
    p.want["band_gain"] = {"is": 9.0}
    with pytest.raises(ValueError, match="nobody sings there"):
        stage.mix(p)


def test_the_players_are_tuned_by_cents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    long: list[float] = []

    def export(source: Path, out: Path) -> None:
        if out.suffix == ".wav":
            sf.write(out, 0.1 * np.sin(2 * np.pi * 440 * np.arange(int(long[0] * SR)) / SR), SR)

    monkeypatch.setattr(accompany, "export", export)
    monkeypatch.setattr(accompany, "_settings", lambda *a: None)
    monkeypatch.setattr(accompany, "_prepare", lambda source, rows, clock, by, loud: long.append(clock(10))
                        or ET.ElementTree(ET.Element("a")))
    accompany.band(tmp_path / "a", tmp_path / "band.wav", [], lambda q: q / 2, cents=-50)
    x, _ = sf.read(tmp_path / "band.wav")
    turns = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    assert len(x) / SR == pytest.approx(5, abs=1e-3)  # in time as before
    assert 1200 * np.log2(SR * (len(turns) - 1) / (turns[-1] - turns[0]) / 440) == pytest.approx(-50, abs=0.5)


def test_from_a_recording_to_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    rows = [(k, k + 0.9, 57 + 0.2 + (3 * k) % 7) for k in range(12)]
    for name, x in dict(all=1.5 * tones(rows, 12), voice=tones(rows, 12), rest=0.5 * tones(rows, 12)).items():
        sf.write(tmp_path / f"{name}.wav", x.T, SR)
    monkeypatch.setattr(like.Case, "listen", lambda self, a, b: None)  # the ear is not here
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", "like . all.wav 0 12 --rest rest.wav --voice voice.wav".split())
    like.main()
    d = like.opened(tmp_path / "like.json")
    assert {"room", "balance", "pitch"} <= set(d) and not {"colour", "manner", "time"} & set(d)
    assert d["pitch"]["cents"][0] == pytest.approx(20, abs=4) and "all.wav, seconds 0 to 12" in d["from"]
    assert d["balance"]["voice over players"][0] == pytest.approx(6, abs=0.5)
    with pytest.raises(SystemExit, match="there already"):
        like.main()


def test_a_sample_of_another_folder_brings_its_own_files(tmp_path: Path) -> None:
    p = sampled(tmp_path / "samples", dict(singers=ROW))
    song = tmp_path / "songs" / "one"
    song.mkdir(parents=True)
    for f in p.dir.glob("*.*xml"):
        (song / f.name).write_bytes(f.read_bytes())
    (song / "piece.json").write_text(json.dumps(dict(singers=ROW, like="../../samples/like.json", lang="it")))
    p = stage.Piece(song)
    high = p.want["singers"][0]
    assert p.style(high, 0).colour.name == "anna"
    assert p.hand(high)["habit"].way[1 + manner.FACTS.index("higher"), manner.AT["level"][0]] == 30


def test_a_sample_in_which_the_voice_is_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What the players say is kept, though nothing can be said of the singer."""
    n = int(12 * FPS)
    clip = dict(id="recording", ph=["SP"], t0=[0.0], word=[-1], pitch=[0], kind=[1], n=n, lang="it", **{
        k: [0] for k in ("notedur", "tech", "guess", "bad", "clear", "long")})
    quiet = example.Example(np.zeros(12 * SR, np.float32), 1.0, clip, np.zeros(n), np.zeros(n), np.full(n, -90.0),
                            np.full(n, -90.0), np.full((n, 128), -11.5), "it", 0.0)
    monkeypatch.setattr(example, "listen", lambda *a, **k: quiet)
    monkeypatch.chdir(tmp_path)
    rows = [(k, k + 0.9, 57 + (3 * k) % 7) for k in range(12)]
    sf.write("all.wav", tones(rows, 12).T, SR)
    sf.write("voice.wav", np.zeros((12 * SR, 2)), SR)
    monkeypatch.setattr("sys.argv", "like . all.wav 0 12 --voice voice.wav --rest all.wav".split())
    like.main()
    d = like.opened(tmp_path / "like.json")
    assert "pitch" in d and not {"colour", "manner"} & set(d)


@pytest.mark.parametrize("line, says", [
    ("gone all.wav 0 12", "no folder gone"), (". all.wav 20 40", "all.wav.*between 20 and 40"),
    (". all.wav 8 40", "all.wav.*between 8 and 40"), (". all.wav 0 12 --voice short.wav", "short.wav")])
def test_seconds_and_folders_that_are_not_there(line: str, says: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(like, "read", lambda *_: pytest.fail("it began"))
    monkeypatch.chdir(tmp_path)
    for name, long in (("all", 12), ("short", 2)):
        sf.write(f"{name}.wav", 0.1 * np.random.default_rng(0).normal(size=long * SR), SR)
    monkeypatch.setattr("sys.argv", ["like", *line.split()])
    with pytest.raises(SystemExit, match=says):
        like.main()

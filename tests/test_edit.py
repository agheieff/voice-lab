"""Takes, habits and kept renderings through the commands, and what these say to mistakes. No model is needed: the
singer is made up, their sound is noise as loud as the performance."""

import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vox import chain, colour, edit, example, manner, mend, paths, phones, render, school, sing, stage, take
from vox.audio import FPS, HOP

ROWS = [(1, 60, "la"), (1, 62, "ma"), (1, 64, "na"), (1, 62, "ta"), (1, None), (1, 60, "sa"), (1, 62, "la"),
        (10, None), (1, 64, "ma"), (2, 60, "na"), (1, None)]


class Clock:
    """Every consonant takes 70 ms."""
    most = torch.full((len(phones.SYMBOLS), 2), 0.2)

    def __call__(self, ids: torch.Tensor, *_) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full(ids.shape, float(np.log(0.07))), torch.full(ids.shape, 0.01)


class Singer(sing.Singer):
    """A vibrato, a swell, and noise that is new every time."""
    sung: list[dict] = []
    air = -1.0  # dB by which the noise of a breath lies over its level
    hues = 0  # as in a voice that knows singers by their names

    def __init__(self, *models: str) -> None:
        self.dev, self.timing, self.tsingers, self.habits = "cpu", Clock(), [], {}
        self.meta, self.models = dict(singers=["IT-Bass-1", "DE-Soprano-1"]), models
        self.voice = SimpleNamespace(shape=SimpleNamespace(hues=self.hues))
        self.rng = np.random.default_rng(0)

    def performance(self, song, rec, st, steps=4, like=None, hand=None):
        b = self.frames(rec, song.lang, st)
        if like:
            b["bel"] = torch.full_like(b["bel"], 2)
        note, ph, t = b["note"][0].numpy(), b["ph"][0].numpy(), np.arange(rec["n"]) / FPS
        turns = np.clip(b["n_since"][0].numpy() / FPS / 0.3 - 0.6, 0, 1) * np.sin(2 * np.pi * 5.3 * t)
        air = ph == phones.ID[phones.BREATH]
        loud = np.where(note > 0, -20 + 3 * np.sin(2 * t), np.where(air, -40.0, -58.0))
        f0 = np.where(note > 0, 440 * 2 ** ((note + 0.4 * turns - 69) / 12), 0).astype(np.float32)
        return b | self.told(song.lang, b, f0, loud, np.where(air, loud + self.air, loud - 24), hand) | dict(
            know_tech=torch.zeros(1))

    def sound(self, b, st, steps=8, like=None, whole=None):
        n = b["ph"].shape[1]
        self.sung.append(dict(who=st.voice, like=like, models=self.models, fit=st.fit, colour=st.colour))
        amp = np.repeat(10 ** (b["loud"][0].numpy() / 20), HOP) * (np.repeat(b["loud"][0].numpy(), HOP) > -50)
        return (self.rng.normal(size=n * HOP) * amp).astype(np.float32), np.zeros((n, 128), np.float32)


def written(path: Path, rows: list[tuple], tempo: int = 60) -> Path:
    """rows: quarters, MIDI pitch or None, syllable."""
    steps = dict(zip((0, 2, 4, 5, 7, 9, 11), "CDEFGAB"))
    out = ""
    for long, midi, *word in rows:
        out += f"<note>{'<rest/>' if midi is None else ''}" + (
            f"<pitch><step>{steps[midi % 12]}</step><octave>{midi // 12 - 1}</octave></pitch>" if midi else ""
        ) + f"<duration>{long}</duration><voice>1</voice>" + "".join(
            f"<lyric><syllabic>single</syllabic><text>{w}</text></lyric>" for w in word) + "</note>"
    path.write_text('<score-partwise><part-list><score-part id="P1"><part-name>Voice</part-name></score-part>'
                    '</part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes>'
                    f'<direction><sound tempo="{tempo}"/></direction>{out}</measure></part></score-partwise>', "utf-8")
    return path


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A folder with a score, and vox.render as a function there; files that begin with { are written before."""
    written(tmp_path / "song.musicxml", ROWS)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sing, "Singer", Singer)
    monkeypatch.setattr(Singer, "sung", [])

    def run(line: str, **files: dict) -> None:
        for k, v in files.items():
            Path(f"{k}.json").write_text(json.dumps(v))
        monkeypatch.setattr(sys, "argv", ["vox.render", *line.split()])
        render.main()

    def kept(more: str = "", **files: dict) -> edit.Kept:
        run(f"song.musicxml out.wav --dry --write-take full.json --keep song.npz {more}", **files)
        Singer.sung.clear()
        return edit.Kept.load("song.npz")

    return SimpleNamespace(run=run, kept=kept, singer=Singer())


def note(n: int, **wish) -> dict:
    return dict(notes=[dict(n=n, **wish)])


def when(k: edit.Kept) -> list[float]:
    return [round(a + k.lead, 3) for a, _ in k.times()]


# ---- a kept rendering ----

def test_a_kept_rendering_knows_who_sang_it_and_how(lab, capsys) -> None:
    lab.kept("--singer DE-Soprano-1 --diction 0.4 --voice other")
    lab.run("two.wav --after song.npz --take wish.json", wish=note(3, vibrato=80))
    assert [x["who"] for x in Singer.sung] == [{"DE-Soprano-1": 1.0}] and Singer.sung[0]["models"][0] == "other"
    assert len(re.findall(" to ", capsys.readouterr().out)) == 1  # one place, not every consonant
    for more in ("--singer IT-Bass-1", "--diction 1", "--pop", "--habits x.json"):
        with pytest.raises(SystemExit):
            lab.run(f"two.wav --after song.npz --take wish.json {more}")
        assert "has its" in capsys.readouterr().err


def test_what_was_sung_after_a_recording_has_to_hear_it_again(lab) -> None:
    song = render.song(Path("song.musicxml"), "la")[0]
    like, st = object(), sing.Style(voice={})
    kept = lab.singer.sing(song, st, like=like, tell=True)[1]["kept"]
    wish = take.Take(**note(3, vibrato=80))
    with pytest.raises(ValueError, match="--like"):
        edit.again(lab.singer, kept, wish)
    _, spans = edit.again(lab.singer, kept, wish, like=like)
    assert len(spans) == 1 and spans[0][1] - spans[0][0] < 1.5 and Singer.sung[-1]["like"] is like


def test_a_breath_nobody_asked_for_is_not_sung_again(lab, monkeypatch) -> None:
    monkeypatch.setattr(Singer, "air", 3.0)  # as recorded breaths are: their noise lies over their level
    was = lab.kept()
    now, spans = edit.again(lab.singer, was, take.Take(**note(2, long=0.6)))
    assert len(spans) == 1  # and not every breath of the song
    a = int((spans[0][1] + 0.2) * FPS) * HOP
    assert np.array_equal(now.sound()[a:], was.sound()[a:])


@pytest.mark.parametrize("longer", [0.4, 0.8, 2.0, 5.0, 8.0])
def test_a_note_before_a_long_rest_can_be_longer(lab, longer: float) -> None:
    was = lab.kept()
    assert was.cuts and was.row[5].end  # note 6, and then ten beats of rest
    end = was.take.notes[5]["end"] + longer
    now, spans = edit.again(lab.singer, was, take.Take(**note(6, end=end)))
    whole = lab.singer.sing(render.song(Path("song.musicxml"), "la", sway=0.3)[0], was.st, take=take.Take(
        **note(6, end=end)))[1]["kept"]
    y, old = now.sound(), was.sound()
    for k in (now, whole):
        assert k.times()[5][1] + k.lead == pytest.approx(end, abs=0.01) and when(k) == when(was)
        on = np.abs(k.sound()[:len(old)]).reshape(-1, HOP).max(1) > 0
        a, b, c = (int(x * FPS) for x in (now.take.notes[5]["beat"] + 0.2, end - 0.05, when(was)[6] - 1))
        assert on[a:b].all() and not on[b + 8:c].any()  # the silence is after the note, and not in it
        assert k.frames["f0"].min() > 200  # a rest that has moved has the pitch of its neighbours too
    later = int((when(was)[6] - 0.3) * FPS) * HOP
    assert len(y) == len(old) and np.array_equal(y[later:], old[later:]) and len(spans) == 1


def test_a_second_change_leaves_the_first(lab) -> None:
    was = lab.kept()

    def step(k: edit.Kept, **wish) -> edit.Kept:
        return edit.again(lab.singer, k, take.Take(**wish))[0]

    q = slice(int(1.0 * FPS), int(1.6 * FPS))
    one = step(was, phrases=[{"from": 1, "to": 3, "level": -6}])
    two = step(one, phrases=[{"from": 7, "to": 8, "level": -3}])
    three = step(two, phrases=[{"from": 1, "to": 3, "level": -2}])
    assert [round(float(np.mean((k.curves[1] - was.curves[1])[q]))) for k in (one, two, three)] == [-6, -6, -2]
    assert np.array_equal(one.y[:3 * HOP * 86], two.y[:3 * HOP * 86])


def test_what_a_phrase_asks_of_each_note_is_done_once(lab) -> None:
    was = lab.kept()
    one, _ = edit.again(lab.singer, was, take.Take(phrases=[{"from": 2, "to": 4, "each": {
        "before": 0, "attack": {"from": 5, "ms": 70}}}]))
    assert when(one)[1:4] != when(was)[1:4]
    two, spans = edit.again(lab.singer, one, take.Take(**note(3, attack=0)))
    assert when(two) == when(one) and len(spans) == 1 and "attack" not in two.said[2] and "attack" in two.said[1]
    two.take.save("t.json")
    alone = lab.singer.sing(None, was.st, take=take.load("t.json"))[1]["kept"]
    assert when(alone) == pytest.approx(when(two), abs=2e-3)


def test_what_is_deleted_from_a_written_take_is_gone(lab) -> None:
    was = lab.kept()
    full = json.loads(Path("full.json").read_text())
    assert "vibrato" in full["notes"][2] and "breath" in full["notes"][4]
    del full["notes"][2]["vibrato"], full["notes"][4]["breath"]
    lab.run("two.wav --dry --after song.npz --take less.json --write-take now.json", less=full)
    assert len(Singer.sung) == 2
    now = take.load("now.json").notes
    assert "vibrato" not in now[2] and "breath" not in now[4] and "breath" in was.take.notes[4]
    f = lab.singer.sing(None, was.st, take=take.load("less.json"))[1]
    air = np.flatnonzero(f["ph"] == phones.ID[phones.BREATH]) / FPS
    assert not ((air > 4) & (air < 6)).any() and "breath" not in f["take"].notes[4]


def test_a_complete_take_with_missing_lines_is_refused(lab) -> None:
    lab.kept()
    full = json.loads(Path("full.json").read_text())
    for where in ("song.musicxml out.wav --take", "out.wav --after song.npz --take"):
        with pytest.raises(SystemExit, match="complete.*note 1 is not in it"):
            lab.run(f"{where} few.json", few=full | dict(notes=[full["notes"][2]]))
    assert not Singer.sung


# ---- after a recording ----

@pytest.fixture
def recording(lab, monkeypatch) -> SimpleNamespace:
    """a.wav, half a minute, and short.wav, of which nothing is read but a colour; sung with one of them says how it was
    done: --fit, and how much of whose colour."""
    quiet, card = object(), colour.Colour("own", usual=dict(ring=5.0), heard=((-1, 0, 1), (-30, -20, -10)))
    for name in ("a.wav", "short.wav"):
        Path(name).touch()
    monkeypatch.setattr(example, "listen", lambda f, *_: SimpleNamespace(
        quiet=lambda: quiet, seconds=30.0 if f.name == "a.wav" else 19.9))
    monkeypatch.setattr(colour, "of_example", lambda e: e)
    monkeypatch.setattr(colour, "read", lambda e, name: {quiet: card}[e])

    def sung(more: str, **files: dict) -> tuple[float, tuple[str, float] | None]:
        Singer.sung.clear()
        lab.run(f"song.musicxml out.wav --dry {more}", **files)
        x, = Singer.sung
        return x["fit"], x["colour"] and (x["colour"].name, x["colour"].amount)

    return SimpleNamespace(sung=sung, lab=lab)


@pytest.mark.parametrize("said, fit, much, line", [
    ("a.wav", 1, ("own", 1), "after a.wav, 30 s: --fit 1 --colour own"),
    ("a.wav --fit 0", 0, ("own", 1), "after a.wav, 30 s: --fit 0 --colour own"),
    ("a.wav --fit 2.5", 2.5, ("own", 1), "after a.wav, 30 s: --fit 2.5 --colour own"),
    ("a.wav --colour own:0", 1, ("own", 0), "after a.wav, 30 s: --fit 1 --colour own:0"),
    ("a.wav --fit 0.5 --colour own:0.4", 0.5, ("own", 0.4), "after a.wav, 30 s: --fit 0.5 --colour own:0.4"),
    ("a.wav --colour anna.json", 1, ("anna", 1), "after a.wav, 30 s: --fit 1 --colour anna.json"),
    ("a.wav --clean", 1, None, "after a.wav, 30 s: --fit 1"),
    ("a.wav --clean --colour own", 1, ("own", 1), "after a.wav, 30 s: --fit 1 --colour own"),
    ("short.wav", 1, None, "after short.wav, 19.9 s: --fit 1, without its colour, which is read from 20 s on"),
    ("short.wav --colour own", 1, ("own", 1), "after short.wav, 19.9 s: --fit 1 --colour own"),
    ("a.wav --singer IT-Bass-1", 0, None, None), ("a.wav --singer IT-Bass-1 --fit 1", 1, None, None)])
def test_a_strangers_voice_goes_further_and_has_the_colour_of_the_recording(recording, capsys, said, fit, much, line
                                                                            ) -> None:
    assert recording.sung(f"--like {said}", anna={"name": "anna", "by hand": {"ring": 2}}) == (fit, much)
    assert [x for x in capsys.readouterr().out.splitlines() if x.startswith("after ")] == ([line] if line else [])


def test_a_singer_with_a_name_and_a_voice_that_goes_by_cards_are_sung_as_before(recording, monkeypatch) -> None:
    assert recording.sung("--singer IT-Bass-1") == recording.sung("") == (0, None)
    monkeypatch.setattr(Singer, "hues", 9)
    assert recording.sung("--like a.wav") == (0, None)


def test_a_recording_with_too_little_singing_for_a_colour_does_without(recording, monkeypatch, capsys) -> None:
    def short(*_) -> None:
        raise ValueError("too little is sung")
    monkeypatch.setattr(colour, "read", short)
    assert recording.sung("--like a.wav") == (1, None)
    assert "--fit 1, without its colour: too little is sung" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="too little is sung"):  # who asks for it has to know
        recording.sung("--like a.wav --colour own")


@pytest.mark.parametrize("said", ["", "--colour own:0.5", '--colour {"like":"own","ring":2}'])
def test_not_all_that_rustles_in_a_recording_is_breath(recording, monkeypatch, said) -> None:
    for heard, want in ((18.0, 5.0), (3.0, 3.0), (-4.0, -4.0)):
        card = colour.Colour("own", usual=dict(ring=5.0, breath=heard), heard=((-1, 0, 1), (-30, -20, -10)))
        monkeypatch.setattr(colour, "read", lambda *_, card=card: card)
        recording.sung(f"--like a.wav {said}")
        assert [x["colour"].usual for x in Singer.sung] == [dict(ring=5.0, breath=want)]


def test_what_was_kept_keeps_its_way(recording) -> None:
    for said, how in (("", (1, 1)), ("--fit 0 --colour own:0", (0, 0))):
        recording.lab.kept(f"--like a.wav {said}")
        recording.lab.run("two.wav --after song.npz --take wish.json", wish=note(3, vibrato=80))
        assert [(x["fit"], x["colour"].amount) for x in Singer.sung] == [how]


# ---- how a note may be written ----

@pytest.mark.parametrize("wish, key, want", [
    (dict(breath=400), "breath", dict(ms=400)), (dict(lean="o"), "lean", dict(to="o")),
    (dict(vibrato=dict(width=90)), "vibrato", dict(width=90)), (dict(release=dict(ms=300)), "release", dict(ms=300)),
    (dict(attack=dict(ms=90)), "attack", dict(ms=90)), (dict(scoop=dict(ms=90)), "scoop", dict(ms=90)),
    (dict(late="+20"), "late", None), (dict(slide=dict(ms=200)), "slide", dict(ms=200))])
def test_short_forms_are_sung(lab, wish: dict, key: str, want: dict | None) -> None:
    lab.run("song.musicxml a.wav --dry --take wish.json --write-take now.json", wish=note(5, **wish))
    lab.run("song.musicxml b.wav --dry --write-take was.json")
    now, was = (take.load(f"{k}.json").notes[4] for k in ("now", "was"))
    assert now["late"] == was["late"] + 20 if want is None else want.items() <= now[key].items()
    assert manner.values(*take.rows(take.load("now.json"))).shape[0] == 8  # and vox.manner can read them


def test_what_all_notes_are_asked_for_adds_to_what_one_is() -> None:
    t = take.Take(each=dict(vibrato=dict(rate=5.2)), notes=[dict(n=1, vibrato=90), dict(n=2, vibrato=0), dict(n=3)])
    assert [t.wish(n)["vibrato"] for n in (1, 2, 3)] == [dict(rate=5.2, width=90), 0, dict(rate=5.2)]


@pytest.mark.parametrize("wish, word", [
    (dict(tune="1.5x"), "tune is '1.5x'"), (dict(diction="+0.2"), "diction needs a number"),
    (dict(vibrato=dict(width=[60, 110])), r"width of vibrato is \[60, 110\]"), (dict(swell=[]), "points"),
    (dict(lean="k"), "no vowel"), (dict(breath=-3), "above 0"), (dict(at=1, late=3), "at and late"),
    (dict(level=float("nan")), "no number")])
def test_a_wrong_value_is_named_with_its_note(wish: dict, word: str) -> None:
    with pytest.raises(ValueError, match=f"^note 7: .*{word}"):
        take.Take(**note(7, **wish))


def test_a_detail_of_nothing_is_written_down_too(tmp_path: Path) -> None:
    take.Take(notes=[dict(n=1)], detail=0).save(tmp_path / "new" / "t.json")
    assert take.load(tmp_path / "new" / "t.json").detail == 0
    take.Take(notes=[dict(n=1)], detail=None).save(tmp_path / "t.json")
    assert take.load(tmp_path / "t.json").notes == [dict(n=1)]


def test_a_note_can_be_longer_and_shorter_than_it_is_written(lab) -> None:
    def row(k: edit.Kept) -> np.ndarray:
        return np.array(k.times()) + k.lead

    was = lab.kept()
    had = row(was)

    def sung(n: int, long: float) -> np.ndarray:
        t = take.Take(**note(n, long=long))
        both = edit.again(lab.singer, was, t)[0], lab.singer.sing(render.song(Path("song.musicxml"), "la", sway=0.3)[0],
                                                                  was.st, take=t)[1]["kept"]
        assert row(both[0]) == pytest.approx(row(both[1]), abs=0.02)  # the second one had the times of sung.plan again
        assert both[0].take.notes[n - 1]["n"] == n and "long" not in both[0].take.notes[n - 1]
        return row(both[1])

    beat = [b["beat"] for b in was.take.notes]
    short, rest = sung(2, 0.5), sung(4, 0.5)
    at = was.row[2].start + was.gone[2]
    assert short[2] == pytest.approx(had[2]) and at - short[1][1] == pytest.approx(0.5 * (beat[2] - beat[1]), abs=2e-3)
    assert had[3][1] - rest[3][1] == pytest.approx(0.5 * (beat[3] - beat[2]), abs=0.05)
    assert rest[4] == pytest.approx(had[4])
    joined = sung(2, 1.3)  # the next one waits for it, and is over when it was
    assert joined[2][0] - had[2][0] == pytest.approx(0.3 * (beat[2] - beat[1]), abs=2e-3)
    assert joined[3] == pytest.approx(had[3])
    with pytest.raises(ValueError, match="too much is asked"):
        sung(2, 2.5)


def test_a_note_can_be_cut_off_inside_a_syllable(lab) -> None:
    written(Path("song.musicxml"), [(1, 60, "la"), (1, 62), (1, 64), (1, 62, "ma")])
    was = lab.kept()
    now, _ = edit.again(lab.singer, was, take.Take(**note(2, long=0.6)))
    a, b = now.row[1].end, now.row[2].at
    assert b - a == pytest.approx(0.4, abs=0.05) and now.row[2].ph == "a" and now.take.notes[2]["sounds"] == "a"
    ph = now.frames["ph"][int(a * FPS) + 2:int(b * FPS) - 1]
    assert (ph == phones.ID[phones.SIL]).all() and len(ph) > 20
    now.take.save("t.json")
    for k in (lab.singer.sing(None, was.st, take=take.load("t.json")), lab.singer.sing(
            render.song(Path("song.musicxml"), "la", sway=0.3)[0], was.st, take=take.load("t.json"))):
        assert when(k[1]["kept"]) == pytest.approx(when(now), abs=2e-3) and k[1]["kept"].row[1].end


def test_a_school_for_one_note() -> None:
    line, first = [chain.Link(60, 0.1, 0, "a"), chain.Link(62, 1.0, 0, end=2.0)], np.array([0, 86, 172])
    t = take.Take(each=dict(school=dict(like="early", width=0.2)), notes=[dict(n=2, school=dict(arrive=0.3))])
    early = school.of("early")
    assert take.Hand(t, line).schools(first, None) == [replace(early, width=0.2), replace(
        early, width=0.2, arrive=0.3), None]
    one = take.Hand(take.Take(notes=[dict(n=2, school=dict(width=1))]), line).schools(first, early)
    assert one == [early, replace(early, width=1.0), early]
    none = take.Hand(take.Take(**note(1, school=0)), line).schools(first, early)
    assert none == [None, early, early]
    assert take.join(dict(school=dict(like="early", width=0.2)), dict(school=dict(like="opera")))["school"] == dict(
        like="opera")
    with pytest.raises(ValueError, match="note 2: no school 'rock'"):
        take.Take(**note(2, school="rock"))
    with pytest.raises(ValueError, match="note 2: school has no 'speed'"):
        take.Take(**note(2, school=dict(speed=3)))
    with pytest.raises(ValueError, match="a school has nothing to do"):
        take.Take(complete=True, **note(2, school="early"))


def test_a_school_is_not_for_what_is_sung_already(lab) -> None:
    lab.kept()
    with pytest.raises(SystemExit, match="only for a score that is sung anew"):
        lab.run("two.wav --after song.npz --take wish.json", wish=note(3, school="early"))


# ---- wishes that cannot be met ----

@pytest.mark.parametrize("wish, word", [
    (note(99, tune=3), "no note 99"), (dict(phrases=[{"from": 90, "to": 95, "level": -12}]), "no note 90"),
    (dict(phrases=[{"to": 5, "level": -12}]), "from and to"),
    (note(2, end=2.85), "no room for the consonants of note 3"),
    (note(3, sounds="t a"), "no sounds of its own"), (note(3, breath=300), "no breath of its own"),
    (note(3, before=0), "no before of its own"), (note(1, note="D4"), "note 1 is D4"),
    (note(5, end=2.0), "note 5 would begin at"), (note(2, late=2500), "note 2 would begin at"),
    (note(5, sounds="l=1900 a"), "no room for the consonants of note 5"),
    (note(4, breath=990), "note 3 would begin at")])
def test_what_cannot_be_done_is_said_before_anybody_sings(lab, wish: dict, word: str) -> None:
    written(Path("song.musicxml"), [(1, 60, "la"), (1, 62), (1, 64), (1, 62, "ma"), (1, None), (2, 60, "la")])
    lab.kept()
    for where in ("song.musicxml a.wav --take", "a.wav --after song.npz --take"):
        with pytest.raises(SystemExit, match=word):
            lab.run(f"{where} wish.json", wish=wish)
    assert not Singer.sung and not Path("a.wav").exists()


def test_a_take_of_a_recording_has_no_beat() -> None:
    row = [chain.Link(60, 1.0, 0, "a", [("l", 0.06)], end=2.0)]
    full = take.Hand(take.Take(), row, said=[{}]).full("it", 3.0)
    with pytest.raises(ValueError, match="no beat"):
        full.with_(take.Take(**note(1, late=200)))
    assert full.with_(take.Take(**note(1, late="+200"))).notes[0]["at"] == 1.2


def test_a_take_in_the_place_of_the_score_has_its_own_time_and_language(lab) -> None:
    lab.kept("--lang it")
    for more, word in (("--tempo 90", "--tempo"), ("--transpose 2", "--transpose"), ("--lang de", "in it, not in de")):
        with pytest.raises(SystemExit, match=word):
            lab.run(f"full.json a.wav {more}")
    whole = json.loads(Path("full.json").read_text())
    del whole["lang"]
    lab.run("whole.json a.wav --dry --lang de --write-take b.json", whole=whole)
    assert take.load("b.json").lang == "de"


def test_a_take_is_not_laid_over_another_tempo(lab) -> None:
    lab.kept()
    with pytest.raises(SystemExit, match="note 2 has its beat at .* another tempo"):
        lab.run("song.musicxml a.wav --take full.json --tempo 70")
    lab.run("song.musicxml a.wav --dry --take full.json --write-take b.json")
    assert take.load("b.json").notes == take.load("full.json").notes


def test_a_complete_take_leaves_nothing_to_habits(lab) -> None:
    lab.kept()
    manner.read([take.rows(take.load("full.json"))], "x", manner.Prior.load()).save("anna.json")
    for line in ("full.json a.wav", "song.musicxml a.wav --take full.json"):
        with pytest.raises(SystemExit, match="complete take has its own manner"):
            lab.run(f"{line} --habits anna.json")
    lab.run("song.musicxml a.wav --dry --habits anna.json")


# ---- the clock beside the sound ----

def test_the_clock_says_when_the_notes_were_sung(lab) -> None:
    def begins() -> list[float]:
        return [t for _, t, _ in json.loads(Path("out.clock.json").read_text())["sung"]["P1"]]

    lab.kept("--take wish.json", wish=note(3, late=300))
    first = begins()
    beat = take.load("full.json").notes[2]["beat"]
    assert first[2] == pytest.approx(beat + 0.3, abs=1e-3)
    lab.run("out.wav --dry --after song.npz --take wish.json --keep song.npz", wish=note(8, late=500))
    beat = take.load("full.json").notes[7]["beat"]
    assert begins()[:7] == first[:7] and begins()[7] == pytest.approx(beat + 0.5, abs=1e-3)
    assert begins() == pytest.approx(when(edit.Kept.load("song.npz")), abs=1e-3)
    lab.run("full.json out.wav --dry")  # without a score nobody knows its bars, and the old clock is of another sound
    assert not Path("out.clock.json").exists()


def test_the_clock_of_a_piece_too(tmp_path: Path) -> None:
    np.savez(tmp_path / "a.npz", sung=[(1.5, 2.0), (2.0, 3.0)])
    np.savez(tmp_path / "b.npz", ph=[1])
    notes = [(0.0, 1.0, 2.0), (1.0, 2.0, 3.0)]
    assert stage._moved(notes, tmp_path / "a.npz") == [(0.0, 1.5, 2.0), (1.0, 2.0, 3.0)]
    assert stage._moved(notes, tmp_path / "b.npz") == stage._moved(notes, tmp_path / "c.npz") == notes


# ---- files ----

@pytest.mark.parametrize("main, line", [
    (manner.main, "aria.wav song.wav"), (take.main, "aria.wav song.wav"), (mend.main, "aria.wav song.xml --lang it"),
    (mend.main, "aria.wav b.wav --lang it --write-take aria.wav"),
    (render.main, "song.xml aria.wav --write-take aria.wav"), (render.main, "song.xml aria.wav --keep song"),
    (render.main, "song.xml aria.xml"), (render.main, "song.xml --after song.npz --take t.json")])
def test_no_file_is_written_over_by_mistake(main, line: str, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["vox", *line.split()])
    for name in ("aria.wav", "song.wav", "song.xml"):
        Path(name).write_text("mine")
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and "has to end in" in capsys.readouterr().err
    assert {f.read_text() for f in Path().iterdir()} == {"mine"}


def test_new_folders_are_made(lab) -> None:
    lab.run("song.musicxml new/a.wav --dry --write-take new/b/t.json --keep new/c/k.npz")
    assert take.load("new/b/t.json").notes and edit.Kept.load("new/c/k.npz").row


def test_a_file_that_is_wrong_is_named(lab) -> None:
    was = lab.kept()
    habits = Path("anna.json")
    manner.read([take.rows(was.take)], "x", manner.Prior.load()).save(habits)
    whole = json.loads(habits.read_text())

    def says(line: str, word: str, **files: dict) -> None:
        with pytest.raises(SystemExit, match=word):
            lab.run(f"{line} a.wav" if line[0] == "s" else f"a.wav {line}", **files)

    Path("torn.json").write_text('{"notes": [')
    says("song.musicxml --take torn.json", "torn.json is not JSON")
    says("song.musicxml --take list.json", "list.json has to begin with {", list=[1])
    says("song.musicxml --take gone.json", "gone.json")
    says("song.musicxml --take t.json", "t.json: note 3: ", t=note(3, tune="much"))
    says("--take full.json --after full.json", "full.json is not what --keep wrote")
    whole["habits"]["vibrato width"]["if"] = dict(longer=0)
    says("song.musicxml --habits bad.json", "bad.json: 'longer' of 'vibrato width'", bad=whole)
    says("song.musicxml --habits full.json", "full.json has no habits")
    whole["habits"]["vibrato width"].pop("if")
    whole.pop("dials")
    lab.run("song.musicxml a.wav --dry --habits few.json", few=whole)  # dials may be left out


def test_the_amount_after_the_name_of_a_file() -> None:
    assert manner.amount("own") == ("own", 1) and manner.amount("own:0.5") == ("own", 0.5)
    assert manner.amount(r"C:\x\anna.json") == (r"C:\x\anna.json", 1)
    assert manner.amount(r"C:\x\anna.json:1.5") == (r"C:\x\anna.json", 1.5)


def test_a_mistake_is_one_line_and_not_a_traceback() -> None:
    @paths.plainly
    def main() -> None:
        raise KeyError("no such word")

    with pytest.raises(SystemExit, match="^no such word$"):
        main()


# ---- mending ----

def test_plain_consonants_for_one_note_leave_the_others() -> None:
    row = [chain.Link(60, 1.0 + k, k, "a", [("k|", 0.05), ("k", 0.03)]) for k in range(3)]
    row[-1].end, n = 4.0, 420
    clip = chain.clip(row, n / FPS, dict(word=[0], tech=[0]))
    flat = np.full(n, 262.0), np.full(n, -20.0), np.full(n, -44.0)
    e = SimpleNamespace(tuning=0.0, f0=flat[0], loud=flat[1], noise=flat[2], voiced=np.ones(n, int), n=n)
    hand = take.Hand(take.Take(**note(2, diction=1)), row)
    here = np.ones(n, bool)
    more = mend._tell(e, clip, 0, n, here, flat[0], (None, flat[1], flat[2]), hand, 0.7)[2]
    assert set(more["clear"]) == {0, take.plainness(0.7), 255}
    assert (np.flatnonzero(more["clear"] == 255) / FPS > 1.9).all()


def test_the_doubtful_words_of_a_recording_are_named() -> None:
    clip = dict(ph=["SP", "s", "a", "k"], t0=[0, 0.5, 0.6, 1.5], bad=[1, 0, 1, 0])
    assert take.doubtful(clip) == [("a", 0.6)] and take.doubtful(dict(ph=["a"], t0=[0])) == []


def test_without_words_every_syllable_is_one() -> None:
    row = [chain.Link(60 + k, 1.0 + k, 0, "a", [("l", 0.06)]) for k in range(3)]
    row[-1].end = 4.0
    song = take.song(take.Hand(take.Take(), row, said=[{}] * 3).full("it", 5.0))
    assert [y.word for y in song.syllables] == [0, 1, 2] and song.words == ["", "", ""]

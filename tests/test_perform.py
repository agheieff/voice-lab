"""What the performer learns from, and what it is told."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vox import notes, pack, perform, phones, score, sing, timing, traits
from vox.audio import FPS
from vox.paths import MODELS

SILENT = -60.0


def clip(row: list[tuple], **more) -> dict:
    """Labels from (sound, frames, word, note)."""
    n = sum(f for _, f, *_ in row)
    t = np.cumsum([0, *(f for _, f, *_ in row)])[:-1] / FPS
    k = len(row)
    return dict(id="x", ph=[p for p, *_ in row], t0=t.tolist(), word=[w for *_, w, _ in row],
                pitch=[m for *_, m in row], kind=[2 if m else 1 for *_, m in row], notedur=[0] * k, tech=[0] * k,
                guess=[0] * k, bad=[0] * k, n=n, at=0, singer="A", lang="it") | more


def shown(c: dict) -> list[tuple[str, int]]:
    t = np.round(np.append(np.array(c["t0"]) * FPS, c["n"])).astype(int)
    return [(p, int(n)) for p, n in zip(c["ph"], np.diff(t))]


def timeline(clips: list[dict], semis: np.ndarray, loud: np.ndarray, voiced: np.ndarray) -> SimpleNamespace:
    at, f = 0, {}
    for c in clips:
        c["at"] = at
        at += c["n"]
        for k, v in pack.label_frames(c, c["n"]).items():
            f.setdefault(k, []).append(v)
    f = {k: np.concatenate(v) for k, v in f.items()}
    f["ok"][:] = 1
    f |= dict(f0=440 * 2 ** ((semis - 69) / 12), loud=loud, noise=loud - 25, voiced=voiced)
    return SimpleNamespace(clips=clips, f=f, n=at)


def test_rests_are_put_where_the_voice_rests() -> None:
    c = clip([("a", 100, 0, 60), ("SP", 40, 1, 0), ("o", 100, 2, 62), ("t̪|", 10, 2, 62), ("t̪", 5, 2, 62),
              ("i", 120, 2, 62), ("e", 80, 3, 64)])
    loud = np.full(c["n"], -20.0)
    loud[80:146] = SILENT  # stops 20 frames before its label does, and begins 6 frames after the next one has begun
    loud[230:255] = SILENT  # the t begins 10 frames earlier
    loud[300:320] = SILENT  # a rest that nobody wrote down
    got = notes.rests(c, loud, loud > -40)
    assert shown(got) == [("a", 80), ("SP", 66), ("o", 84), ("t̪|", 20), ("t̪", 5), ("i", 45), ("SP", 20), ("i", 55),
                          ("e", 80)]
    assert got["word"][6] == -1 and got["pitch"][6] == 0 and got["pitch"][7] == 62
    assert notes.rests(got, loud, loud > -40) is None  # and now everything is in its place
    loud[300:320] = -20
    loud[300:306] = SILENT  # too short for a rest
    assert len(notes.rests(c, loud, loud > -40)["ph"]) == 7


def test_a_vowel_that_nobody_sings_is_not_learnt() -> None:
    c = clip([("a", 100, 0, 60), ("SP", 40, 1, 0), ("o", 100, 2, 62)])
    loud = np.r_[np.full(100, -20.0), np.full(140, SILENT)]
    assert notes.rests(c, loud, loud > -40)["guess"] == [0, 0, 1]


def line(parts: list[tuple[int, float]]) -> np.ndarray:
    """A voice that goes from note to note in a tenth of a second, and shakes on long ones."""
    x = np.concatenate([np.full(n, m, float) for n, m in parts])
    k = np.hanning(11) / np.hanning(11).sum()
    x = np.convolve(np.pad(x, 5, mode="edge"), k, "valid")
    return x + 0.5 * np.sin(2 * np.pi * 5.5 * np.arange(len(x)) / FPS)


def test_the_notes_that_were_sung_are_read() -> None:
    n = 240
    x = line([(80, 60.4), (80, 62.4), (80, 57.4)])  # almost half a semitone above concert pitch
    ph, on = np.full(n, phones.ID["a"]), np.ones(n, bool)
    label = np.full(n, 60)  # one note, says the label
    new = np.arange(n) == 0
    tune, got, first = notes.read(x, on, ph, label, new, np.zeros(n, int))
    assert tune == pytest.approx(0.4, abs=0.051)
    assert got[[20, 120, 220]].tolist() == [60, 62, 57]
    at = np.flatnonzero(first)
    assert len(at) == 3 and np.abs(at - [0, 80, 160]).max() <= 4


def test_a_slide_and_a_label_that_fits_make_no_new_notes() -> None:
    n = 200
    x = np.interp(np.arange(n), [0, 80, 120, 200], [60, 60, 67, 67])  # half a second from note to note
    ph, on, new = np.full(n, phones.ID["a"]), np.ones(n, bool), np.isin(np.arange(n), [0, 100])
    label = np.where(np.arange(n) < 100, 60, 67)
    _, got, first = notes.read(x, on, ph, label, new, np.zeros(n, int))
    assert (got == label).all() and np.flatnonzero(first).tolist() == [0, 100]


def test_what_is_written_into_a_timeline_is_what_the_labels_would_say() -> None:
    c = clip([("SP", 30, 0, 0), ("a", 160, 1, 60), ("SP", 30, 2, 0)], txt=["", "a", ""], tech=[0, 1, 0])
    x = np.r_[np.full(30, 60.0), line([(80, 60), (80, 64)]), np.full(30, 64.0)]
    loud = np.r_[np.full(30, SILENT), np.full(160, -20.0), np.full(30, SILENT)]
    tl = timeline([c, dict(c)], np.tile(x, 2), np.tile(loud, 2), np.tile(loud > -40, 2))
    perform.prepare(tl)
    f, cut = tl.f, int(np.flatnonzero(tl.f["note"][:220] == 64)[0])
    want = pack.runs(np.array([0, 60, 64, 0]), np.array([0, 30, cut, 190]), 220, 0)
    for k, w in dict(note="cur", note_prev="prev", note_next="next", n_since="since", n_until="until").items():
        assert (f[k][:220] == want[w]).all() and (f[k][220:] == want[w]).all(), k
    assert abs(cut - 110) <= 4 and (f["n_ok"] == (f["note"] > 0)).all()
    assert (f["tech"][:220] == np.repeat([0, 1 | notes.GLISSANDO, 0], [30, 160, 30])).all()
    assert f["clip"].tolist() == [0] * 220 + [1] * 220


def test_a_level_that_breaks_down_is_not_learnt_from() -> None:
    n = 200
    ph, word, new = np.full(n, phones.ID["a"]), np.zeros(n, int), np.arange(n) == 0
    loud = -20 + 2 * np.sin(2 * np.pi * 5.5 * np.arange(n) / FPS)  # it goes up and down with the vibrato
    assert notes.whole(ph, word, new, loud).all()
    loud[100:106] = -45
    use = notes.whole(ph, word, new, loud)
    assert not use[100:106].any() and use[:90].all() and use[116:].all()


def test_a_rest_with_singing_in_it_is_not_believed() -> None:
    note, loud = np.repeat([60, 0, 62], 100), np.full(300, -20.0)
    use = notes.silent(note, np.ones(300, bool), loud)
    assert not use[88:212].any() and use[:88].all() and use[212:].all()
    loud[100:200] = SILENT
    assert notes.silent(note, loud > -40, loud).all()


def small(**more) -> perform.Performer:
    torch.manual_seed(0)
    return perform.Performer(perform.Shape(2, dim=32, heads=2, enc=1, dec=1, **more)).eval()


def test_the_training_looks_at_both_ends_of_the_way() -> None:
    t = perform.Performer.times(20000, torch.device("cpu"))
    assert t.min() >= 0 and t.max() <= 1
    assert 0.15 < (t < 0.1).float().mean() < 0.25 and 0.1 < (t > 0.9).float().mean() < 0.2


def test_the_line_of_the_notes_has_no_steps() -> None:
    note = torch.tensor([[0] * 20 + [60] * 40 + [67] * 40 + [0] * 20 + [55] * 40])
    assert (small().line(note) == note).all()
    y = small(line=13).line(note)[0]
    assert (y[note[0] == 0] == 0).all()
    assert torch.allclose(y[[20, 40, 80, 99, 120]], torch.tensor([60.0, 60, 67, 67, 55]))  # a rest pulls at nothing
    assert y[60:].diff()[:12].abs().max() < 1.2 and y[59] + y[60] == pytest.approx(127, abs=0.01)
    cut = small(line=13).line(note, torch.tensor([60]))[0]  # two performances laid end to end
    assert torch.allclose(cut, note[0].float())


def score_of(note: torch.Tensor) -> dict[str, torch.Tensor]:
    """What a performer is asked with, for (1, frames) of notes."""
    one = torch.ones_like(note)
    b = {k: one * 40 for k in ("ph", "ph_prev", "ph_next", "since", "until", "n_since", "n_until")}
    return b | dict(note=note, note_prev=0 * one, note_next=0 * one, tech=0 * one, singer=0 * one, lang=0 * one,
                    bel=one, n_loud=0.0 * one, n_vib=0.0 * one - 1)


@pytest.mark.parametrize("n", [0, 13])
def test_curves_that_are_there_come_back_as_they_are(n: int) -> None:
    note = torch.tensor([[60] * 70 + [64] * 90])
    one, net = torch.ones_like(note), small(line=n)
    f0 = 440 * 2 ** ((note + 0.3 * torch.sin(torch.arange(160) / 3) - 69) / 12)
    b = score_of(note) | dict(f0=f0, loud=-20.0 * one, noise=-45.0 * one, known=1.0 * one)
    off, loud, noise = net.sing(b, steps=1)
    assert torch.allclose(440 * 2 ** ((note + off - 69) / 12), f0, atol=0.02)
    assert torch.allclose(loud, b["loud"]) and torch.allclose(noise, b["noise"])


def test_facts_that_a_performer_does_not_know_change_nothing() -> None:
    b = {k: torch.ones(1, 64, dtype=torch.long) for k in (
        "ph", "ph_prev", "ph_next", "since", "until", "note", "note_prev", "note_next", "n_since", "n_until", "tech",
        "singer", "lang", "bel", "n_loud", "n_vib")}
    one = torch.ones(1, 64, 7)
    more = dict(traits=one, know_traits=one, stress=torch.full((1, 64), 4), moves=one[..., :4], know_moves=one[..., :4])
    old, new = small(), small(traits=7, stress=1, moves=4)
    assert (old.listen(b) == old.listen(b | more)).all()
    for m in (new.traits, new.stress, new.moves):
        torch.nn.init.normal_(m.weight)
    for k in ("traits", "stress", "moves"):
        some = {q: v for q, v in more.items() if q.endswith(k)}
        assert not torch.allclose(new.listen(b), new.listen(b | some))
        assert torch.allclose(new.listen(b), new.listen(b | {q: 0 * v if q == "stress" or "know" in q else v
                                                             for q, v in some.items()}))
    part = torch.zeros(1, 64)
    part[:, :32] = 1  # the level of a few notes only
    assert (old.listen(b | dict(know_level=part)) != old.listen(b | dict(know_level=torch.ones(1)))).any()
    assert (old.listen(b | dict(know_level=0 * part)) == old.listen(b | dict(know_level=torch.zeros(1)))).all()


def test_narrow_last_steps_keep_the_fine_detail() -> None:
    size = 0.02  # of what is to be made; the velocity of a network that knows this perfectly:

    def velocity(x: torch.Tensor, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return x * (t * size ** 2 - (1 - t)) / (t ** 2 * size ** 2 + (1 - t) ** 2)

    left = {}
    for late in (1.0, 2.0):
        net = small(late=late)
        net.velocity = velocity
        off, *_ = net.sing(score_of(torch.full((1, 512), 60)), steps=12)
        left[late] = float(torch.asinh(off / perform.BEND).std()) / size
    assert left[1.0] < 0.75 and 0.9 < left[2.0] < 1.05


def test_what_is_told_can_count_for_more() -> None:
    net = small(traits=7)
    torch.nn.init.normal_(net.traits.weight)
    net.velocity = lambda x, t, h: h.repeat_interleave(net.shape.fold, 1)[..., :3]
    b, one = score_of(torch.full((1, 900), 60)), torch.ones(1, 900, 7)
    bare, told, twice = (net.sing(b | more, steps=2, much=much)[1] for more, much in (
        ({}, 2), (dict(traits=one, know_traits=one), 1), (dict(traits=one, know_traits=one), 2)))
    assert (told - bare).abs().max() > 1 and torch.allclose(twice - bare, 2 * (told - bare), atol=1e-3)
    assert torch.equal(net.sing(b | dict(traits=one, know_traits=one), steps=2)[1], twice)  # unless somebody says so
    first = torch.arange(7).expand(1, 900, 7) < 3  # only these are asked for, the others count once
    some, rest, all_ = (net.sing(b | dict(traits=one, know_traits=one * k, asked=first), steps=2, much=much)[1]
                        for k, much in ((1, 2), (~first, 1), (1, 1)))
    assert torch.allclose(some - rest, 2 * (all_ - rest), atol=1e-3) and (some - twice).abs().max() > 1


def test_the_level_of_a_vowel_is_counted_more_finely() -> None:
    old, new = small(), small(level=4.0)
    dB = torch.tensor([[-90.0, -60.0, -30.0, -21.0, -20.0, -10.0]])
    for net in (old, new):
        assert torch.allclose(net.decibels(net.count(dB)), dB, atol=1e-3)
    fine, coarse = (net.count(dB)[0].diff() for net in (new, old))
    assert fine[3] > 2.9 * coarse[3] and fine[0] < 0.3 * coarse[0]


def test_a_performer_takes_in_new_singers() -> None:
    net = small(line=13)
    who = net.ctx.singer.weight.detach().clone()
    shape, state = perform.grow(net.state_dict(), ["A", "B", "C"], ["C", "A"], net.shape)
    perform.Performer(shape).load_state_dict(state)
    assert shape.line == 13 and (state["ctx.singer.weight"] == who[[1, 2, 0, 2]]).all()


@pytest.mark.skipif(not (MODELS / "perf2.pt").exists(), reason="no trained performer here")
def test_the_published_performer_still_loads() -> None:
    net, meta = perform.load("perf2", "cpu")
    assert net.shape.line == net.shape.traits == net.shape.stress == 0 and "IT-Bass-1" in meta["singers"]


def test_a_manner_is_read_off_curves() -> None:
    n = 200
    t, ease = np.arange(n) / FPS, np.clip((np.arange(n) / FPS - 0.35) / 0.1, 0, 1)
    held = 0.6 * ease * np.sin(2 * np.pi * 5.8 * t)
    k = np.hanning(19)
    step = np.convolve(np.pad(np.r_[np.full(40, 57.0), np.full(40, 60.0)], 9, mode="edge"), k / k.sum(), "valid")
    semis = np.r_[60 + held, step, 60 + held, step]
    note = np.tile(np.r_[np.full(n, 60), np.full(40, 57), np.full(40, 60)], 2)
    new = np.isin(np.arange(len(note)), [0, 200, 240, 280, 480, 520])  # the third note is the fourth again
    loud = np.tile(np.r_[-20 + 3 * np.arange(n) / n, np.full(80, -20)], 2)
    got = dict(zip(traits.TRAITS, traits.of_curves(semis, loud, loud - 30, note, new, np.ones(len(note), int),
                                                   np.ones(len(note), bool))))
    assert got["vibrato width"] == pytest.approx(60, rel=0.25) and got["vibrato rate"] == pytest.approx(5.8, abs=0.2)
    assert got["vibrato from"] == pytest.approx(0.4, abs=0.1) and got["air"] == pytest.approx(-30)
    assert got["slide length"] == pytest.approx(1000 * 9.5 / FPS, rel=0.4)
    assert got["even"] > 0.85 and got["drift"] < 6 and got["arrive"] < 100 and got["level"] == pytest.approx(-20, abs=1)
    few = traits.of_curves(semis[:n], loud[:n], loud[:n] - 30, note[:n], new[:n], np.ones(n, int), np.ones(n, bool))
    assert np.isnan(few).all()  # one note does not make a manner


def test_how_soon_how_still_and_how_evenly_a_note_is_sung() -> None:
    t = np.arange(120) / FPS
    soon, late = (np.r_[np.full(40, 57.0), 60 - 3 * np.exp(-t / s)] for s in (0.02, 0.15))
    assert traits.arrival(soon, 40) < 120 < 220 < traits.arrival(late, 40) < 500
    swing = 50 * np.sin(2 * np.pi * 5.5 * t)
    wild = 50 * np.sin(2 * np.pi * (5.5 * t + 0.5 * np.sin(2 * np.pi * 1.7 * t)))
    assert traits.alike(swing, 5.5) > 0.98 and traits.alike(wild, 5.5) < 0.8
    new, one = np.arange(240) % 120 == 0, np.ones(240)
    loud = -20 * one
    for much in (0, 20):
        semis = 60 + np.tile(swing + much * np.sin(2 * np.pi * 0.9 * t), 2) / 100
        got = dict(zip(traits.TRAITS, traits.of_curves(semis, loud, loud, 60 * one, new, one.astype(int), one > 0)))
        assert got["drift"] == pytest.approx(much / 2 ** 0.5, abs=3)


def test_what_is_left_open_is_sung_as_the_truest_do() -> None:
    names = list(traits.TRAITS)
    own = np.full(len(names), np.nan)
    own[names.index("beside")], own[names.index("drift")] = 2.0, 1.0
    got = dict(zip(names, traits.wished(own, 1.0)))
    assert got["beside"] == traits.WISH["beside"] and got["arrive"] == traits.WISH["arrive"]
    assert got["drift"] == 1.0  # known of whoever is sung after
    assert np.isnan(got["vibrato width"]) and np.isnan(got["even"]) and np.isnan(own[names.index("arrive")])
    for width, even in ((0.05, np.nan), (0.6, traits.WISH["even"])):
        got = traits.wished(np.r_[traits.width(width), own[1:]], 1.0)[names.index("even")]
        assert got == even or np.isnan(got) and np.isnan(even)
    assert dict(zip(names, traits.wished(own, 0.0)))["beside"] == 0


def test_a_manner_can_be_written_down() -> None:
    names, saved = list(traits.TRAITS), {"A": [0.5] * len(traits.TRAITS)}
    units = traits.in_units(np.array(saved["A"]))
    assert 23 < units["vibrato width"] < 24 and 5 < units["vibrato rate"] < 6 and units["lowest"] == 54
    own, said = (dict(zip(names, x)) for x in traits.by_hand({"like": "A", "vibrato width": 60, "drift": 0}, saved))
    assert own["swell"] == own["lowest"] == 0.5 and all(np.isnan(own[k]) for k in traits.WISH)
    assert said["vibrato width"] == pytest.approx(traits.width(0.6)) and said["drift"] == -3 and np.isnan(said["even"])
    back = traits.by_hand(units, {})[1]
    assert np.allclose(back, 0.5, atol=0.02)
    for wrong in ({"like": "B"}, {"wobble": 1}):
        with pytest.raises(ValueError):
            traits.by_hand(wrong, saved)


def test_what_is_known_of_single_notes() -> None:
    n = 80
    note = np.repeat([0, 60, 64, 0], [20, n, n, 20])
    new = np.isin(np.arange(len(note)), [0, 20, 100, 180])
    k = np.hanning(17)
    semis = np.convolve(np.pad(np.where(np.arange(len(note)) < 100, 60.0, 64.0), 8, mode="edge"), k / k.sum(), "valid")
    semis[20:32] -= np.linspace(1.2, 0, 12)  # the first one begins below
    t = np.linspace(-1, 1, n)
    loud = np.r_[np.full(20, SILENT), -20 + 3 * t, -20 + 4 * (1 - t ** 2), np.full(20, SILENT)]
    each = np.full((len(note), 4), np.nan)
    traits.of_curves(semis, loud, loud - 30, note, new, (note > 0).astype(int), note > 0, each)
    first, second = (dict(zip(traits.EACH, each[i])) for i in (60, 140))
    assert first["growing"] == pytest.approx(6, abs=1.5) and abs(first["swell"]) < 1 and np.isnan(first["slide"])
    assert second["swell"] == pytest.approx(4, abs=1.2) and abs(second["growing"]) < 1 and np.isnan(second["scoop"])
    assert -120 < first["scoop"] < -70 and 100 < second["slide"] < 197  # of 17 frames in all
    assert np.isnan(each[:20]).all() and np.isnan(each[180:]).all() and (each[20:100, 0] == each[60, 0]).all()
    told = traits.of_notes(np.array([[-0.9, 2.8, np.exp(4.75), 70], [np.nan, 100, 0, np.nan]]))
    assert np.allclose(told[0], [0, 0, 0, 1]) and (told[1, 1:3] == [3, -3]).all() and np.isnan(told[1, [0, 3]]).all()


def test_which_notes_a_row_is_told_about() -> None:
    torch.manual_seed(0)
    note = torch.tensor([60] * 30 + [62] * 40 + [62] * 30).expand(800, -1)
    since = torch.cat([torch.arange(k) for k in (30, 40, 30)]).expand(800, -1)
    told = perform.notewise(note, since, 3)
    parts = told[:, :30], told[:, 30:70], told[:, 70:]
    assert all((p == p[:, :1]).all() for p in parts)  # a note is told as one
    one = torch.stack([p[:, 0] for p in parts], 1)
    count = one.sum(1)
    assert (count == 0).float().mean() == pytest.approx(0.5, abs=0.05)
    assert ((count > 0) & (count < 3)).float().mean() == pytest.approx(0.16, abs=0.05)
    assert (one[..., 0] != one[..., 1]).any()


def test_how_far_the_vowels_lie_beside_their_notes() -> None:
    note = np.repeat(np.tile([60, 62], 5), 20)
    new = np.arange(len(note)) % 20 == 0
    semis = note + np.repeat(np.tile([0.1, -0.3], 5), 20)
    one, level = np.ones(len(note), int), np.full(len(note), -20.0)
    at = list(traits.TRAITS).index("beside")
    assert traits.of_curves(semis, level, level - 30, note, new, one, one > 0)[at] == pytest.approx(20)
    assert traits.scale(np.full(len(traits.TRAITS), 14.0))[at] == pytest.approx(traits.WISH["beside"], abs=0.1)  # cents


def test_a_habit_is_told_as_far_as_its_dials_say() -> None:
    from vox.manner import AT, COLUMNS, FACTS, Habit, _bend
    way = np.zeros((1 + len(FACTS), len(COLUMNS)))
    way[0] = _bend(np.ones(len(COLUMNS)))
    way[0, AT["vibrato width"]] = np.log(80 + 5.0)
    size = len(traits.TRAITS)
    usual, own = np.array([-1.0, np.nan, *[0.7] * (size - 2)]), np.r_[np.full(size - 1, np.nan), 0.3]
    full = traits.of_habit(Habit(way=way), own, usual)
    assert full[0] == pytest.approx(traits.width(0.8))
    assert np.isnan(full[7:-1]).all() and full[-1] == 0.3  # what is no matter of the habit stays open, or as known
    half = traits.of_habit(Habit(way=way, amount=0.5), own, usual)
    assert half[0] == pytest.approx((full[0] - 1) / 2)
    none = traits.of_habit(Habit(way=way, dials=dict(vibrato=0.0)), own, usual)
    assert np.isnan(none[:2]).all()


def test_what_a_row_is_told_of_a_manner() -> None:
    torch.manual_seed(0)
    x = torch.randn(400, 32, 7)
    x[:, :, 3] = torch.nan
    y, known = perform.hint(x, torch.tensor([0, 16] * 200))
    assert y.isfinite().all() and not known[..., 3].any()
    assert (known[::2] == known[::2, :1]).all()  # one performance, one manner
    told = known[::2, 0]
    assert 0.35 < (~told.any(1)).float().mean() < 0.65
    assert (known[1::2, 0] != known[1::2, 20]).any()  # an example and what follows it are told apart


def test_a_syllable_carries_its_consonants_with_it() -> None:
    row = [("SP", 5, -1, 0), ("b|", 5, 0, 60), ("b", 5, 0, 60), ("ɛ", 9, 0, 60), ("ɛ", 9, 0, 62), ("l", 5, 0, 62),
           ("ə", 9, 0, 62), ("m", 5, 1, 60), ("ɔ", 9, 1, 60), ("ʁ", 5, 1, 60), ("l", 5, 2, 60), ("a", 9, 2, 60)]
    c = clip(row)
    said = perform.carried(c, ["belle", "mort", "la"], "fr")
    main, weak, mute = perform.SAID[1.0], perform.SAID[0.0], perform.SAID[-1.0]
    assert said.tolist() == [0, main, main, main, main, mute, mute, main, main, main, weak, weak]
    assert not perform.carried(c, ["belle", "mort", "la"], "zh").any()


@pytest.mark.skipif(not (MODELS / "time2.pt").exists(), reason="no trained timing model here")
def test_a_plan_and_a_recording_of_it_say_the_same() -> None:
    line = [dict(q=0, dur=1, midi=57, lyric="ca", join=True), dict(q=1, dur=2, midi=59, lyric="ra"),
            dict(q=3, dur=1, midi=60, lyric="spo", join=True), dict(q=4, dur=3, midi=57, lyric="sa"),
            dict(q=8, dur=1, midi=55, lyric="non")]
    song = score.build(line, "it", score.Clock([(0, 90)]))
    model, singers = timing.load("time2")
    rec = sing.plan(song, model, singers, sing.Style(voice={"IT-Bass-1": 1.0}), lead=0.9)
    one = sing.Singer.__new__(sing.Singer)
    one.dev, one.perf = "cpu", small(line=13, traits=7, stress=1)
    told = one.facts(rec, song, sing.Style())
    c = rec | dict(txt=song.words, lang="it", singer="A", at=0)
    x = np.where(pack.label_frames(c, c["n"])["note"] > 0, pack.label_frames(c, c["n"])["note"], 57).astype(float)
    loud = np.where(np.isin(pack.label_frames(c, c["n"])["ph"], sing.REST), SILENT, -20.0)
    tl = timeline([c], x, loud, loud > -40)
    perform.prepare(tl)
    assert (told["stress"][0].numpy() == tl.f["stress"]).all() and len(set(tl.f["stress"].tolist())) == 3
    for k in ("since", "until", "n_since", "n_until"):
        assert np.allclose(told[k][0].numpy(), np.minimum(tl.f[k], sing.FAR)), k

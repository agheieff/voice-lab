"""Rules of takes, habits and edits. No model is needed: the singer here is a made-up curve."""

import sys
from pathlib import Path
from types import MethodType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vox import chain, manner, phones, shape, sing, take  # noqa: E402
from vox.audio import FPS, HOP  # noqa: E402
from vox.chain import Link  # noqa: E402
from vox.edit import Kept, again  # noqa: E402

N = 860  # frames, ten seconds


def line() -> list[Link]:
    """Two phrases: ka-la~ (three notes) ta, breath, ma so."""
    b = [(phones.SIL, 0.3), (phones.BREATH, 0.3), (phones.SIL, 0.06)]
    return [
        Link(60, 1.0, 0, "a", [("k|", 0.05), ("k", 0.03)], rest=[(phones.SIL, 0.92)]),
        Link(62, 2.0, 0, "a", [("l", 0.06)]),
        Link(64, 3.2, 0),
        Link(65, 4.0, 1, "a", [("t|", 0.05), ("t", 0.02)], end=5.0),
        Link(60, 5.8, 2, "a", [("m", 0.14)], rest=b),
        Link(57, 7.0, 2, "o", [("s", 0.12)], end=8.6),
    ]


SAID = [
    dict(tune=5, course=[[0, 0], [0.5, 12], [1, -10]], scoop={"from": -120, "ms": 140}, level=1, air=-22,
         swell=[[0, 0], [0.5, 2], [1, -1]]),
    dict(tune=-8, slide=dict(ms=110, at=-70, shape=0.0), level=0, swell=[[0, 0], [0.5, 1.5], [1, 0]], air=-24,
         vibrato={"from": 0.2, "grow": 0.3, "fade": 0.08, "width": 40, "rate": 5.0, "phase": 0.0}),
    dict(tune=0, slide=dict(ms=80, at=-30, shape=0.0), level=-1, air=-24),
    dict(tune=4, slide=dict(ms=60, at=-60, shape=0.0), level=-2, air=-20, release=dict(to=-9, ms=160)),
    dict(tune=0, level=0, air=-24, attack={"from": -6, "ms": 80}),
    dict(tune=3, slide=dict(ms=90, at=-120, shape=0.0), level=2, air=-26,
         vibrato={"from": 0.3, "grow": 0.4, "fade": 0.1, "width": 70, "rate": [[0, 5.6], [1, 6.0]], "phase": 0.3}),
]


def sung(row: list[Link] | None = None, said: list[dict] | None = None, rough: float = 0.0) -> tuple[np.ndarray, ...]:
    """ph, f0, loudness and noise of a line, with a trembling that no word describes."""
    row, said = row or line(), said or SAID
    ph = chain.label_frames(clip(row), N)["ph"]
    y, lv, air = take.write(row, said, N)
    rng = np.random.default_rng(0)
    y = np.where(y > 0, y, 6000) + rough * rng.normal(size=N)
    loud = lv - 20
    return ph, 440 * 2 ** ((y - 6900) / 1200), loud, loud + air


def clip(row: list[Link]) -> dict:
    return chain.clip(row, N / FPS, dict(id="x", lang="it", n=N, word=[0], tech=[0]))


def cents(f0: np.ndarray) -> np.ndarray:
    return 6900 + 1200 * np.log2(f0 / 440)


def frames(a: float, b: float) -> slice:
    return slice(int(a * FPS), int(b * FPS))


def rate(y: np.ndarray) -> tuple[float, float]:
    """Hertz and cents either side of the strongest swing between 3 and 9 Hz."""
    x = np.arange(len(y))
    y, w = y - np.polyval(np.polyfit(x, y, 2), x), np.hanning(len(y))
    s, f = np.abs(np.fft.rfft(y * w, 8192)), np.fft.rfftfreq(8192, 1 / FPS)
    k = np.flatnonzero((f > 3) & (f < 9))[s[(f > 3) & (f < 9)].argmax()]
    return f[k], 2 * s[k] / w.sum()


# ---- curves and words ----

def test_a_course_goes_through_its_points() -> None:
    c = [[0.0, 3.0], [0.3, -5.0], [0.7, 8.0], [1.0, 1.0]]
    assert np.allclose(shape.course(c, np.array([0, 0.3, 0.7, 1])), [3, -5, 8, 1])
    assert np.allclose(shape.course(c, np.array([-1, 2])), [3, 1])  # level outside
    assert np.allclose(shape.course(4, np.linspace(0, 1, 5)), 4)


def test_what_is_written_is_read_again() -> None:
    row, (ph, f0, loud, noise) = line(), sung()
    said, usual = take.read(row, ph, f0, loud, noise, detail=1.0)
    y, lv, air = take.write(row, said, N)
    q = take.VOWEL[ph]
    assert np.percentile(np.abs(y - cents(f0))[q], [50, 95]).tolist() < [3, 12]
    assert np.percentile(np.abs(lv + usual - loud)[q], 95) < 1.0
    assert np.percentile(np.abs(air - (noise - loud))[q], 95) < 1.5


def test_a_vibrato_is_read_as_it_was_sung() -> None:
    ph, *curves = sung()
    said, _ = take.read(line(), ph, *curves, detail=0.5)
    v = said[5]["vibrato"]
    assert abs(shape.middle(v["rate"]) - 5.8) < 0.15
    assert abs(shape.middle(v["width"]) - 70) < 7
    assert 0.3 < v["from"] + v["grow"] / 2 < 0.7
    assert "vibrato" not in said[2] or shape.middle(said[2]["vibrato"]["width"]) < 8


def hand(wish: take.Take, rough: float = 0.0, **more) -> tuple[take.Hand, tuple, tuple]:
    ph, *curves = sung(rough=rough)
    h = take.Hand(wish, line(), gone=[0.0] * 6, **more)
    return h, tuple(curves), h.lay(ph, *curves)


def test_nothing_asked_nothing_changed() -> None:
    _, was, now = hand(take.Take(), rough=3.0)
    assert all(np.array_equal(a, b) for a, b in zip(was, now))


def test_only_the_note_that_is_asked_for_changes() -> None:
    _, was, now = hand(take.Take(notes=[dict(n=2, vibrato={"width": 90, "from": 0.4, "rate": 6.2})]), rough=3.0)
    q = np.ones(N, bool)
    q[frames(1.9, 3.35)] = False
    assert all(np.array_equal(a[q], b[q]) for a, b in zip(was, now))
    assert not np.array_equal(was[0], now[0])


def test_another_vibrato_takes_the_place_of_the_one_there() -> None:
    wish = dict(n=6, vibrato={"width": 60, "from": 0.2, "grow": 0.2, "rate": 4.6})
    h, was, now = hand(take.Take(notes=[wish]), rough=1.0)
    f, wide = rate(cents(now[0])[frames(7.45, 8.45)])
    assert abs(f - 4.6) < 0.15 and abs(wide - 60) < 6
    straight = cents(hand(take.Take(notes=[dict(n=6, vibrato=0)]), rough=1.0)[2][0])[frames(7.45, 8.45)]
    assert rate(straight)[1] < 4


def test_what_a_note_leaves_out_stays() -> None:
    h, was, now = hand(take.Take(notes=[dict(n=2, vibrato=dict(width=90))]))
    assert h.said[1]["vibrato"]["width"] == 90
    assert h.said[1]["vibrato"]["rate"] == h.was[1]["vibrato"]["rate"]
    assert {k: v for k, v in h.said[1].items() if k != "vibrato"} == {
        k: v for k, v in h.was[1].items() if k != "vibrato"}


@pytest.mark.parametrize("wish, part, want", [
    (dict(tune="+20"), "tune", 10), (dict(tune="-20"), "tune", -30), (dict(tune=7), "tune", 7)])
def test_wishes_may_be_relative(wish: dict, part: str, want: float) -> None:
    assert take.merge(dict(tune=-10), wish)[part] == want


def test_wishes_for_parts() -> None:
    was = dict(vibrato=dict(width=[[0, 40], [1, 60]], rate=5), slide=dict(ms=80, at=-40, shape=0.0))

    def now(**wish) -> dict:
        return take.merge(was, take.spelt(wish, "note 1"))

    assert now(vibrato="x1.5")["vibrato"]["width"] == [[0, 60], [1, 90]]
    assert now(vibrato=0)["vibrato"] == dict(width=0)
    assert now(slide=200)["slide"] == dict(ms=200, at=-40, shape=0.0)
    assert now(slide=0)["slide"]["ms"] < 12
    assert now(release=dict(ms=300))["release"] == dict(to=0, ms=300)
    assert "release" not in take.merge(dict(release=dict(to=-5, ms=100)), dict(release=0))


def test_a_mistake_is_named() -> None:
    for bad, word in ((dict(vibrat=3), "vibrat"), (dict(vibrato=dict(depth=3)), "depth"),
                      (dict(swell=[[0.5, 1], [0.2, 1]]), "rise")):
        with pytest.raises(ValueError, match=word):
            take.Take(notes=[dict(n=1, **bad)])


def test_a_slide_goes_as_long_as_it_says() -> None:
    _, _, now = hand(take.Take(notes=[dict(n=2, vibrato=0, course=0, tune=0),
                                       dict(n=3, slide=dict(ms=300, at=-300))]))
    y = cents(now[0])
    up = (y - 6200) / 200
    t = (np.arange(N) + 0.5) / FPS
    q = (t > 2.6) & (t < 3.4)
    begin, end = t[q][up[q] > 0.1][0], t[q][up[q] > 0.9][0]
    assert abs((end - begin) - 0.3 * 0.59) < 0.04  # a cosine goes from 10 to 90 % in 59 % of its time
    assert abs((begin + end) / 2 - 3.05) < 0.03


def test_a_swell_is_added_in_db() -> None:
    _, was, now = hand(take.Take(notes=[dict(n=5, attack=0, swell=[[0, -10], [0.5, 0], [1, -10]])]))
    x = now[1][frames(5.85, 6.8)]
    assert np.argmax(x) / len(x) == pytest.approx(0.5, abs=0.08) and x.max() - x[2] > 8


def test_phrases_have_a_level_of_their_own() -> None:
    h, was, now = hand(take.Take(phrases=[{"from": 5, "to": 6, "level": -6}]))
    d = now[1] - was[1]
    assert np.allclose(d[frames(5.8, 8.5)], -6) and np.allclose(d[frames(1, 5)], 0)


# ---- notes and labels ----

def placed(wish: take.Take) -> list[Link]:
    h = take.Hand(wish, line(), gone=[0.0] * 6)
    h.place()
    return h.row


def test_labels_become_notes_and_labels_again() -> None:
    row = line()
    c = clip(row)
    back = chain.links(c, [(n.at, n.midi) for n in row])
    assert clip(back)["ph"] == c["ph"] and np.allclose(clip(back)["t0"], c["t0"])
    assert [(n.midi, n.ph, n.end is None) for n in back] == [(n.midi, n.ph, n.end is None) for n in row]


def test_sounds_are_written_and_read() -> None:
    n = line()[0]
    assert take.sounds(n) == "k=50+30 a"
    said, core = take.spell("k=50+30 a r=55")
    assert core == 1 and said == [("k", [0.05, 0.03]), ("a", []), ("r", [0.055])]


def test_a_written_take_leaves_everything_where_it_is(tmp_path) -> None:
    h, _, _ = hand(take.Take())
    full = h.full("it", N / FPS)
    full.save(tmp_path / "t.json")
    again_ = take.load(tmp_path / "t.json")
    assert again_.notes == full.notes
    row = line()
    assert placed(again_) == row
    song = take.song(again_)
    assert [m for y in song.syllables for _, m in y.notes] == [n.midi for n in row]


def test_somebody_elses_take_is_sung_as_it_is_written() -> None:
    """What the take leaves out was not there; the performer adds no vibrato of their own."""
    full = hand(take.Take(detail=1.0))[0].full("it", N / FPS)
    wide = {"from": 0.0, "grow": 0.1, "fade": 0.08, "width": 80, "rate": 6.5, "phase": 0.0}
    other = [dict(tune=-30, course=25, vibrato=wide, scoop={"from": 90, "ms": 100}, swell=[[0, -9], [1, 4]])] * 6
    full.notes[2].pop("vibrato", None)
    ph, *curves = sung(said=other)
    h = take.Hand(full, line())
    f0, loud, _ = h.lay(ph, *curves)
    want, q = sung(), np.isin(ph, sing.VOWEL)
    assert full.complete and "vibrato" in h.was[2] and "vibrato" not in h.said[2]
    assert np.percentile(np.abs(cents(f0) - cents(want[1]))[q], 90) < 12
    assert np.percentile(np.abs(loud - h.usual - want[2] - 20)[q], 90) < 1.5
    free = take.Hand(take.replace(full, complete=False), line())
    free.lay(ph, *curves)
    assert free.said[2]["vibrato"] == free.was[2]["vibrato"]


def test_a_change_to_a_written_take_is_a_change_to_what_is_written() -> None:
    full = hand(take.Take())[0].full("it", N / FPS)
    new = full.with_(take.Take(notes=[dict(n=6, vibrato=dict(width="x0.5"), tune="+10")]))
    was, now = full.notes[5], new.notes[5]
    assert now["tune"] == was["tune"] + 10 and now["vibrato"]["rate"] == was["vibrato"]["rate"]
    assert shape.middle(now["vibrato"]["width"]) == pytest.approx(shape.middle(was["vibrato"]["width"]) / 2)
    assert new.notes[:5] == full.notes[:5]


def test_a_recording_has_no_pitch_in_its_consonants() -> None:
    ph, f0, loud, noise = sung()
    voiced = (take.VOWEL | take.VOICED)[ph]
    said, _ = take.read(line(), ph, np.where(voiced, f0, 0), loud, noise, voiced.astype(int), 1.0)
    y, q = take.write(line(), said, N)[0], take.VOWEL[ph]
    assert np.percentile(np.abs(y - cents(f0))[q], 95) < 8


def test_what_is_left_of_an_old_slide_goes_with_it() -> None:
    row = line()
    ph, f0, loud, noise = sung()
    t = (np.arange(N) + 0.5) / FPS
    shake = 60 * np.sin(2 * np.pi * 14 * t) * np.exp(-0.5 * ((t - 1.95) / 0.06) ** 2)  # no word describes that
    f0 = f0 * 2 ** (shake / 1200)
    h = take.Hand(take.Take(notes=[dict(n=2, slide=dict(ms=240, at=-200, shape=0.0))]), row)
    now = cents(h.lay(ph, f0, loud, noise)[0])
    q = frames(1.75, 2.1)
    assert np.abs(now - take.write(row, h.said, N)[0])[q].max() < 25


def test_a_take_may_begin_with_its_first_sound() -> None:
    row = placed(take.Take(notes=[dict(n=1, at=0.08)]))
    assert row[0].start == pytest.approx(0) and row[0].rest == []


def test_a_note_can_come_late_and_its_neighbours_do_not() -> None:
    row, was = placed(take.Take(notes=[dict(n=2, at=2.1), dict(n=5, breath=dict(ms=500, still=80))])), line()
    assert row[1].at == 2.1 and [n.at for n in row[2:]] == [n.at for n in was[2:]]
    assert row[4].rest[1:] == [(phones.BREATH, 0.5), (phones.SIL, 0.08)]
    assert sum(d for _, d in row[4].rest) == pytest.approx(row[4].start - row[3].end)


def test_consonants_as_long_as_asked_and_after_the_beat() -> None:
    row = placed(take.Take(notes=[dict(n=1, sounds="k=120+40 a"), dict(n=6, before=0.0)]))
    assert row[0].onset == [("k|", 0.12), ("k", 0.04)]
    assert row[5].start == pytest.approx(7.0) and row[5].at == pytest.approx(7.12)


def test_a_wrong_note_is_refused() -> None:
    with pytest.raises(ValueError, match="note 1 is D4"):
        placed(take.Take(notes=[dict(n=1, note="D4")]))


def test_a_longer_note_has_the_same_vibrato() -> None:
    had, row = line(), line()
    row[5].end = 9.4
    _, f0, loud, noise = sung()
    y, lv, _ = take.move(had, row, SAID, f0, loud, noise, -20.0, N)
    q = frames(0, 6.6)
    assert np.array_equal(y[q], f0[q]) and np.array_equal(lv[q], loud[q])
    assert abs(rate(cents(y)[frames(7.7, 9.2)])[0] - 5.85) < 0.15


# ---- habits ----

def singer(wide: float, pace: float, seed: int = 0, swell: float = 2.0) -> list[tuple[list[Link], list[dict]]]:
    """Lines of somebody whose vibrato is wider in longer notes."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(12):
        row, now = [], 1.0
        for k in range(10):
            long = float(rng.choice([0.3, 0.6, 1.2]))
            row.append(Link(int(rng.integers(55, 70)), now, k, "a", [("l", 0.06)]))
            now += long + 0.06
        row[-1].end = now
        said = [dict(tune=float(rng.normal(0, 10)), level=float(rng.normal(0, 2)), air=-24,
                     swell=[[0, 0], [0.5, swell + float(rng.normal(0, 0.3))], [1, 0]],
                     vibrato={"width": wide * (n2 - n.at) ** 0.5 * float(np.exp(rng.normal(0, 0.1))),
                              "rate": pace + float(rng.normal(0, 0.1)), "from": 0.2, "grow": 0.2})
                for n, n2 in zip(row, [*(m.start for m in row[1:]), now])]
        out.append((row, said))
    return out


def usual(h: manner.Habit, key: str) -> float:
    return float(manner._bend(h.way[0], True)[manner.AT[key][0]])


def test_habits_are_what_the_singer_does() -> None:
    h = manner.read(singer(80, 6.2), "x")
    assert usual(h, "vibrato rate") == pytest.approx(6.2, abs=0.1)
    assert usual(h, "vibrato width") == pytest.approx(80 * 0.5 ** 0.5, rel=0.1)  # a note of half a second
    longer = h.way[1 + manner.FACTS.index("longer"), manner.AT["vibrato width"][0]]
    assert longer > 0.2


def test_the_file_of_habits_says_the_same(tmp_path) -> None:
    h = manner.read(singer(80, 6.2), "x")
    h.save(tmp_path / "h.json")
    g = manner.Habit.load(tmp_path / "h.json")
    assert np.allclose(g.way[0], h.way[0], atol=0.02 * np.maximum(1, np.abs(h.way[0])))
    assert len(g.left) == len(h.left) and manner.asked(f"{tmp_path}/h.json:1.5").amount == 1.5


def test_a_piece_takes_over_the_habits_as_far_as_asked() -> None:
    h = manner.read(singer(80, 6.2, swell=6), "x")
    row, said = singer(20, 5.0, seed=5)[0]
    got = {}
    for a in (0.0, 1.0, 1.5):
        h.amount = a
        new = [take.merge(w, x) for w, x in zip(said, h.wishes(row, said, 1))]
        y = manner._bend(manner.values(row, new))
        got[a] = [float(np.exp(np.nanmedian(y[:, manner.AT["vibrato width"][0]]))),
                  float(np.exp(np.nanmedian(y[:, manner.AT["vibrato rate"][0]]))),
                  float(np.nanmedian([shape.course(d["swell"], np.array([0, 0.5, 1])) @ [-0.5, 1, -0.5] for n, d in
                                      zip(row, new)]))]
        if not a:
            assert new == said
    assert got[0.0][0] < 40 < got[1.0][0] < got[1.5][0]
    assert got[1.0][1] == pytest.approx(6.2, abs=0.3) and got[1.5][1] > got[1.0][1]
    assert got[1.0][2] == pytest.approx(6, abs=1.5)


def test_dials_are_for_single_habits() -> None:
    h = manner.read(singer(80, 6.2, swell=6), "x")
    h.dials = {k: float(k == "swell") for k in manner.DIALS}
    row, said = singer(20, 5.0, seed=5)[0]
    assert all(set(w) <= {"level", "swell", "attack", "release", "swing", "air"} for w in h.wishes(row, said, 1))


def test_by_hand_beats_the_habit() -> None:
    h = manner.read(singer(80, 6.2), "x")
    got, _, _ = hand(take.Take(notes=[dict(n=6, vibrato=dict(width=33), tune=1)]), habit=h)
    assert got.said[5]["vibrato"]["width"] == 33 and got.said[5]["tune"] == 1
    assert abs(shape.middle(got.said[5]["vibrato"]["rate"]) - 6.2) < 0.8  # what the hand leaves out is the habit's


# ---- a finished rendering ----

def test_only_the_changed_place_is_sung_again() -> None:
    row, rec = line(), clip(line()) | dict(lead=0.0)
    s = object.__new__(sing.Singer)
    s.dev = "cpu"
    ph, *curves = sung(rough=2.0)
    h = take.Hand(take.Take(), row, gone=[0.0] * 6)
    st = sing.Style()
    b = s.frames(rec, "it", st)
    b |= s.told("it", b, *curves, h)
    rng = np.random.default_rng(3)
    y = rng.normal(size=N * HOP).astype(np.float32)
    f = {k: v[0].numpy() for k, v in b.items() if v.ndim == 2}
    kept = Kept("it", 0.0, [], h.gone, row, h.said, h.full("it", 10.0), h.usual, rec, h.laid_down,
                f | dict(know_tech=np.zeros(1)), np.zeros((N, 128), np.float32), y, st)
    calls = []

    def sound(self, b, st, steps, like, whole):
        n = b["ph"].shape[1]
        calls.append(n)
        return np.zeros(n * HOP, np.float32), np.ones((n, 128), np.float32)

    s.sound = MethodType(sound, s)
    same, spans = again(s, kept, kept.take)
    assert not spans and np.array_equal(same.y, y) and not calls
    new, spans = again(s, kept, take.Take(notes=[dict(n=4, vibrato=dict(width=50, rate=5))]))
    (a, c), = spans
    assert 3.9 < a and c < 5.2
    i, j = int((a - 0.05) * FPS) * HOP, int((c + 0.05) * FPS) * HOP
    assert np.array_equal(new.y[:i], y[:i]) and np.array_equal(new.y[j:], y[j:])
    assert not np.array_equal(new.y[i:j], y[i:j])
    once_more, spans = again(s, new, new.take)
    assert not spans


def test_a_kept_rendering_can_be_opened_again(tmp_path) -> None:
    row, rec = line(), clip(line())
    ph, *curves = sung()
    h = take.Hand(take.Take(), row, gone=[0.0] * 6)
    h.lay(ph, *curves)
    k = Kept("it", 0.0, [(0.0, 3)], h.gone, row, h.said, h.full("it", 10.0), h.usual, rec, h.laid_down,
             dict(ph=ph), np.zeros((4, 128)), np.ones(2 * HOP), sing.Style(voice={"x": 0.5}))
    k.save(tmp_path / "k.npz")
    g = Kept.load(tmp_path / "k.npz")
    assert g.row == k.row and g.said == k.said and g.take == k.take and g.st == k.st
    assert np.array_equal(g.curves[0], k.curves[0])
    assert len(g.sound()) == 5 * HOP

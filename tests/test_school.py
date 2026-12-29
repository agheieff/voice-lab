import numpy as np
import pytest

from vox import school
from vox.audio import FPS


def sung(*notes, drift=0.6, seed=1, c=6):
    """A singer who wavers: rows of MIDI, seconds, with an s of c frames before every note."""
    rng, off, note, vowel, first = np.random.default_rng(seed), [], [], [], []
    for midi, seconds in notes:
        n = int(seconds * FPS)
        first.append(len(note))
        note += [midi] * n
        vowel += [False] * c + [True] * (n - c)
        t = np.arange(n) / FPS
        off += list(drift * np.sin(2 * np.pi * (1.3 * t + rng.random())) + 0.35 + 0.2 * np.sin(2 * np.pi * 3.1 * t))
    n = len(note)
    return (np.array(off), np.full(n, -20.0), np.full(n, -45.0), np.array(note, float), np.array(first),
            np.array(vowel), np.zeros(n, bool))


def test_a_note_is_where_it_is_written_and_swings_evenly():
    x = sung((60, 2.0), (64, 1.5))
    off, loud, noise = school.line(*x, school.of("opera"), 3)
    a = slice(int(0.4 * FPS), int(1.8 * FPS))
    assert abs(off[a].mean()) < 0.08 and abs(x[0][a].mean()) > 0.2
    s = np.abs(np.fft.rfft((off[a] - off[a].mean()) * np.hanning(a.stop - a.start), 4096))
    assert np.arange(len(s))[s.argmax()] * FPS / 4096 == pytest.approx(5.9, abs=0.5)
    assert np.percentile(np.abs(off[a]), 95) == pytest.approx(0.6, abs=0.2)
    assert np.abs(loud - x[1]).max() < 5 and noise - loud == pytest.approx(x[2] - x[1], abs=0.6)


def test_early_music_stands_still_first_and_quick_notes_do_not_swing():
    off, *_ = school.line(*sung((60, 2.0)), school.of("early"), 1)
    still, later = off[int(0.18 * FPS):int(0.3 * FPS)], off[int(1.0 * FPS):int(1.8 * FPS)]
    assert np.abs(still).max() < 0.2 and np.abs(later).max() > 0.35
    x = sung(*[(60 + k % 2, 0.15) for k in range(8)], drift=0.2, c=0)
    off, *_ = school.line(*x, school.of("opera"), 1)
    middle, before = ([y[a + 5:a + 8].mean() for a in x[4]] for y in (off, x[0]))
    assert np.abs(middle).max() < 0.2 < np.abs(before).max()


def test_every_note_may_have_a_school_of_its_own():
    x, (opera, early) = sung((60, 1.0), (64, 1.0), (62, 1.0)), map(school.of, ("opera", "early"))
    three = [school.lines(*x, [s] * 3, 3) for s in (opera, early, None)]
    assert all((a == b).all() for a, b in zip(three[0], school.line(*x, opera, 3)))
    assert all(a is b for a, b in zip(three[2], x[:3]))
    y = school.lines(*x, [opera, early, None], 3)
    for k, (a, b) in enumerate(zip(x[4], [*x[4][1:], len(x[0])])):
        assert all(p[a + 4:b - 4] == pytest.approx(q[a + 4:b - 4]) for p, q in zip(y, three[k]))


def test_nobody_leaves_the_corridor_between_two_notes():
    off = np.zeros(200)
    off[95:105] = 3
    note = np.r_[np.full(100, 60.0), np.full(100, 62.0)]
    y = note + school.corridor(off, note, np.ones(200, bool), 0.35, 1.2)
    assert y.max() < 62.36 and y.min() >= 60
    assert (school.corridor(off, np.zeros(200), np.ones(200, bool), 0.35, 1.2) == off).all()


def test_the_word_says_how_a_note_is_reached():
    x = sung((60, 0.6), (60, 0.6), (60, 0.6))
    x[0][:] = -2.0  # the performer swoops
    own, off = (school.line(*x, school.of("early"), 1, w)[0] for w in (None, {1: (0.0, 0.03), 2: (-0.6, 0.12)}))
    v = x[4] + 6  # where the vowels begin
    assert (off[:v[1] - 6] == own[:v[1] - 6]).all()  # the first is left alone
    assert abs(off[v[1]:v[1] + 4].mean()) < 0.25 and own[v[1]:v[1] + 4].mean() < -0.3
    assert off[v[2]] == pytest.approx(-0.6, abs=0.1) and abs(off[v[2] + int(0.13 * FPS)]) < 0.2


def test_what_can_be_asked_for():
    assert school.of(None) is None and school.of("choir").width < 0.2
    assert school.of({"like": "early", "width": 0.3}) == school.replace(school.SCHOOLS["early"], width=0.3)
    with pytest.raises(ValueError, match="no speed"):
        school.of({"speed": 6})
    with pytest.raises(ValueError, match="no school"):
        school.of("rock")


def test_a_vowel_does_not_creep_in() -> None:
    n = 60
    vowel, hum, note = np.arange(n) >= 10, np.zeros(n, bool), np.where(np.arange(n) >= 4, 60.0, 0.0)
    loud = np.where(vowel, -18 - 16 * np.exp(-(np.arange(n) - 10) / 6), -40.0)
    noise = np.where(vowel, loud - np.where(np.arange(n) < 15, 6, 24), -30.0)
    a, b = loud.copy(), noise.copy()
    school.opened(a, b, vowel, hum, note, 0.02)
    k = 10 + round(0.03 * FPS)
    assert loud[k] < -27 and a[k] > -23 and (a >= loud).all() and (a[:10] == loud[:10]).all()
    assert (a - b)[k] > 14 and np.allclose(a[30:], loud[30:])
    school.opened(c := loud.copy(), noise.copy(), vowel, hum, note, 0.0)
    assert (c == loud).all()


def test_a_held_note_grows_and_gives_way_and_a_short_one_does_not() -> None:
    x, much = sung((60, 2.0), (62, 0.3)), {"like": "early", "swing": 0, "swell": 6, "crest": 0.75, "wane": 2}
    for over in (0.0, 0.5, 1.0):  # how much of it lies above the level that the note has anyway
        _, loud, _ = school.line(*x, school.of(much | {"over": over}), 3)
        at = [loud[int(k * 2 * FPS)] - x[1][0] - 6 * over for k in (0.12, 0.4, 0.75, 0.97)]
        assert at[0] < -4.5 and at[0] < at[1] < at[2] and at[2] == pytest.approx(0, abs=0.7) and at[3] < at[2] - 1
        assert np.abs(loud[int(2.12 * FPS):] - x[1][0]).max() < 0.7


def test_the_vibrato_may_wait_for_a_share_of_the_note() -> None:
    off, _, _ = school.line(*sung((60, 3.0), drift=0.0), school.of({"like": "early", "start": 0, "share": 0.5}), 3)
    assert np.ptp(off[int(0.5 * FPS):int(1.4 * FPS)]) < 0.25 < 0.7 < np.ptp(off[int(2.0 * FPS):int(2.8 * FPS)])

import numpy as np
import pytest

from vox import unison
from vox.audio import FPS
from vox.score import Clock, build


def song():
    rows = [dict(q=k * 0.5, dur=0.5, midi=60 + k % 5, lyric="la", join=False) for k in range(24)]
    rows[12] |= dict(dur=0.25)
    rows[16:] = [r | dict(q=r["q"] + 1) for r in rows[16:]]  # a rest before the last eight
    return build(rows, "it", Clock([(0, 90)]))


def times(s):
    return np.array([t for y in s.syllables for t, _ in y.notes])


def test_a_part_is_as_wide_as_asked_and_every_note_keeps_its_place():
    first = np.arange(0, 40 * 60, 60)
    x = np.array([unison.beside(first, 40 * 60, 13, seed) for seed in range(60)]) * 100
    middle = x[:, first + 30]
    assert middle.std(0).mean() == pytest.approx(13, rel=0.15) and np.abs(middle).max() < 13 * 2 * 1.5
    assert np.abs(x[:, first + 15] - x[:, first + 45]).max() < 1e-6  # still inside a note
    assert np.abs(np.diff(x, axis=1)).max() < 13 * 4 / (unison.GLIDE * FPS)  # and no leap between two
    assert middle.mean(1).std() > 0.6 * 13  # part of it is the singer's habit


def test_nothing_is_done_unasked():
    s = song()
    assert unison.loose(s, 0, 1) is s and not unison.beside(np.array([0, 50]), 100, 0, 1).any()


def test_nobody_begins_at_the_same_moment_and_no_note_is_lost():
    s = song()
    who = [unison.loose(s, 22, seed) for seed in range(40)]
    off = np.array([times(x) for x in who]) - times(s)
    assert 0.6 * 22 < 1000 * off.std(0).mean() < 1.1 * 22
    long = np.array([y.end - y.notes[0][0] for y in s.syllables])
    for x in who:
        t, e = times(x), np.array([y.end for y in x.syllables])
        assert (e - t > 0.55 * long).all()
        joined = np.abs(np.array([y.end for y in s.syllables[:-1]]) - times(s)[1:]) < 0.02
        assert np.abs(e[:-1] - t[1:])[joined].max() < 0.021 and (t[1:] >= e[:-1] - 1e-9)[~joined].all()


def test_what_is_spoken_keeps_its_time():
    s = song()
    for y in s.syllables[:5]:
        y.spoken = True
    assert (times(unison.loose(s, 30, 4))[:5] == times(s)[:5]).all()

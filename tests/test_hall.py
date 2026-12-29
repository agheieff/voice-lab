"""The room by its physics: what it answers must be what the formulas of room acoustics say."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from vox import hall, like_room, room
from vox.audio import SR


def _octave(x: np.ndarray, i: int) -> np.ndarray:
    f = 62.5 * 2.0 ** i
    return sosfiltfilt(butter(3, [f / 2 ** 0.5, f * 2 ** 0.5], "band", fs=SR, output="sos"), x)


def _rings(x: np.ndarray) -> float:
    """Reverberation time from the way the energy that is left falls."""
    e = np.cumsum(x[::-1] ** 2)[::-1]
    e = 10 * np.log10(e / e[0] + 1e-12)
    a, b = np.argmax(e < -5), np.argmax(e < -25)
    return 3 * (b - a) / SR


@pytest.mark.parametrize("name", ["salon", "theatre", "church"])
def test_a_room_rings_as_long_as_it_should(name: str) -> None:
    h = hall.HALLS[name]
    tails = [t[int(0.1 * SR):] for seed in range(3) for t in hall.tail(replace(h, seed=seed))]
    for i in (2, 4, 6):
        assert np.mean([_rings(_octave(t, i)) for t in tails]) == pytest.approx(hall.decay(h)[i], rel=0.12)


def test_people_take_away_length_and_loudness_treble_first() -> None:
    empty, full = (replace(hall.HALLS["church"], people=p) for p in (0, 0.9))
    a, b = hall.decay(empty), hall.decay(full)
    assert (b < a).all() and b[4] / a[4] < b[1] / a[1] < 1
    assert (hall.power(full) < hall.power(empty)).all()


def test_seconds_may_be_said() -> None:
    assert hall.decay(hall.of({"like": "church", "rt": 3.0}))[3:5].mean() == pytest.approx(3.0, rel=0.02)
    want = [2.0, 1.9, 1.8, 1.6, 1.4, 1.2, 0.9, 0.6]
    assert hall.decay(hall.of({"rt": want}))[:8] == pytest.approx(want)


def test_the_room_against_the_singer_is_what_the_distance_makes_it() -> None:
    h, (x, y, z) = hall.of({"like": "hall", "pair": "omni", "far": 1}), hall.of("hall").at
    ratio = []
    for r in (2.0, 4.0, 8.0):
        e, t = hall.early(h, x, y + r, z)[0], hall.tail(h, r)[0] * r
        k = int((hall.AHEAD + 0.0015) * SR)
        ir = np.zeros(max(len(e), len(t)))
        ir[: len(e)] += e
        ir[: len(t)] += t
        one = np.eye(1, 18000, 9000)[0]
        own = 10 * np.log10((_octave(np.pad(e[:k], 9000), 4) ** 2).sum() / (_octave(one, 4) ** 2).sum())
        assert own == pytest.approx(0, abs=0.6)  # the singer is as loud from anywhere
        ratio.append(10 * np.log10((_octave(ir[k:], 4) ** 2).sum() / (_octave(np.pad(e[:k], (0, 9000)), 4) ** 2).sum()))
        assert ratio[-1] == pytest.approx(10 * np.log10(hall.power(h)[4] * r * r), abs=2.5)
    assert ratio[2] - ratio[0] == pytest.approx(12, abs=2)


def test_who_turns_away_loses_treble() -> None:
    h = hall.HALLS["dry"]
    a, b = (hall.early(h, h.at[0], h.at[1] + 2, turned=t)[0] for t in (0.0, 180.0))
    drop = [10 * np.log10((_octave(b, i) ** 2).sum() / (_octave(a, i) ** 2).sum()) for i in (2, 4, 6)]
    assert drop == pytest.approx([-4, -10, -16], abs=1.5)


def test_pairs_of_microphones_differ_in_width() -> None:
    def alike(pair: str) -> float:
        t = hall.tail(hall.of({"like": "church", "pair": pair}))
        return float(np.corrcoef(_octave(t[0], 4), _octave(t[1], 4))[0, 1])

    assert alike("mono") > 0.99 and alike("xy") == pytest.approx(0.75, abs=0.05) and abs(alike("wide")) < 0.1


def test_a_mix_stands_where_it_was_put_and_dry_is_dry() -> None:
    x = np.random.default_rng(0).normal(size=SR) * np.hanning(SR) * 0.1
    y = room.stage([x], [(-1.5, 2.6)], "chamber")
    assert (y[0] ** 2).sum() > 1.3 * (y[1] ** 2).sum()
    y = room.stage([x], [(0.0, 2.6)], "dry")
    late = (y[:, SR + int(0.05 * SR):] ** 2).sum()
    assert late < 1e-6 * (y ** 2).sum()
    near = room.stage([x], [(0.0, 2.6)], {"like": "dry", "spot": 0.0})
    assert (near ** 2).sum() > 2 * (y ** 2).sum()


@pytest.mark.parametrize("wrong", ["cellar", {"wals": "stone"}, {"walls": "cheese"}, {"rt": [1, 2, 3]}])
def test_an_unknown_room_is_refused(wrong) -> None:
    with pytest.raises(SystemExit):
        hall.of(wrong)


def test_rooms_by_chance_are_rooms() -> None:
    rng = np.random.default_rng(3)
    for _ in range(40):
        h, r = hall.draw(rng)
        t = hall.decay(h)
        assert 0.15 < t[3:5].mean() < 5.5 and np.isfinite(hall.power(h)).all() and 0.2 < r < 30


def test_a_bank_of_rooms_begins_with_the_singer() -> None:
    for ir in hall.bank(np.random.default_rng(5), 12):
        k = int(0.0025 * SR)
        assert (ir[:k] ** 2).sum() == pytest.approx(1, abs=1e-3) and 0.02 < len(ir) / SR < 4.5
        assert 10 * np.log10((ir[k:] ** 2).sum()) < 12


def test_a_room_is_read_from_what_sounds_in_it() -> None:
    """Notes of an instrument that stops at once, in two rooms: the reader finds the longer one, and about how long."""
    rng, dry = np.random.default_rng(2), np.zeros(25 * SR)
    t = np.arange(SR) / SR
    for i in range(0, 24 * SR, SR // 2):
        f, n = 130 * 2 ** (rng.integers(0, 25) / 12), int(SR * rng.uniform(0.15, 0.4))
        note = sum(np.sin(2 * np.pi * f * k * t[:n]) / k for k in range(1, 30) if f * k < 16000)
        dry[i:i + n] += note * np.minimum(1, np.minimum(t[:n], t[:n][::-1]) / 0.01) * rng.uniform(0.3, 1)
    got = [like_room.numbers(room.stage([dry * 0.1], [(0.0, 2.6)], {"like": "church", "rt": rt})) for rt in (0.7, 3.0)]
    assert got[0]["rings"][0] == pytest.approx(0.7, rel=0.4) and got[1]["rings"][0] == pytest.approx(3.0, rel=0.4)
    want = like_room.build(got[1])
    assert 1.5 < hall.decay(hall.of(want))[3:5].mean() < 4.5

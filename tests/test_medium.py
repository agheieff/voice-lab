"""What was set in a medium is found again in the sound. No recordings needed: somebody made of overtones sings."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vox import like_medium, wear
from vox import medium_marks as mm
from vox.audio import SR


def sung(seconds: float, seed: int = 0) -> np.ndarray:
    """Notes with vibrato, three formants and rests, in a room where it is -98 dB quiet."""
    rng, out = np.random.default_rng(seed), []
    while sum(map(len, out)) < seconds * SR:
        t = np.arange(int(rng.uniform(0.4, 1.6) * SR)) / SR
        hz = 220 * 2 ** (rng.integers(-3, 13) / 12) * 2 ** (0.4 / 12 * np.sin(2 * np.pi * 5.5 * t))
        turn, peaks = 2 * np.pi * np.cumsum(hz) / SR, (rng.uniform(300, 800), rng.uniform(900, 2200), 2900)
        note = np.zeros(len(t))
        for h in range(1, int(11000 / hz.mean())):
            f = h * hz.mean()
            much = sum(a / (1 + ((f - p) / (0.12 * p)) ** 2) for a, p in zip((1, 0.6, 0.5), peaks))
            note += (much + 0.01) / h * np.sin(h * turn + rng.uniform(0, 6))
        rise = np.minimum(1, np.minimum(t, t[::-1]) / 0.06)
        out += [rng.uniform(0.4, 1) * note * rise, np.zeros(int(rng.choice((0.0, 0.0, 0.3)) * SR))]
    x = np.concatenate(out)
    still = 0.1 * 10 ** (-98 / 20) * np.sqrt(SR / 2)
    return (0.1 * x / np.sqrt((x ** 2).mean()) + still * rng.normal(size=len(x))).astype(np.float32)


def through(x: np.ndarray, seed: int = 0, **numbers) -> np.ndarray:
    dice = torch.Generator().manual_seed(seed)
    return wear.wear(torch.from_numpy(x)[None], dice, wear.of(numbers))[0].numpy()


def test_the_reader_finds_what_was_set() -> None:
    x = sung(35)
    asked = dict(like="disc", low=120, top=4500, noise=-66, clicks=60, click=-8, swish=4, hum=-34, cut=12000)
    seen = like_medium.numbers(through(x, **asked))
    for k in like_medium.NOISE[2:]:
        assert abs(seen[f"noise {k}"][0] + 66) < 3 * seen[f"noise {k}"][1] < 10, k
    assert 3000 < seen["top"][0] < 6500 and abs(seen["cut"][0] / 12000 - 1) < 0.06
    assert abs(np.log(seen["clicks"][0] / 60)) < 0.8 and abs(seen["click"][0] + 8) < 9
    assert abs(seen["swish"][0] - 4) < 1.8 and abs(seen["turn"][0] - 78) < 0.8
    assert abs(seen["hum"][0] + 34) < 2 and seen["mains"][0] == 50
    # and written down it makes the same again
    more = like_medium.numbers(through(x, 1, **like_medium.build(seen)))
    assert all(abs(more[f"noise {k}"][0] - seen[f"noise {k}"][0]) < 3 for k in like_medium.NOISE[2:5])
    assert abs(np.log(more["top"][0] / seen["top"][0])) < 0.25


def test_nothing_is_found_where_nothing_is() -> None:
    seen = like_medium.numbers(sung(30, 1))
    assert not {"clicks", "swish", "hum", "cut"} & set(seen)
    assert abs(seen["noise 2000"][0] + 98) < 3 * seen["noise 2000"][1] and seen["top"][0] > 6500



@pytest.mark.parametrize("floor, wall", [(-91, False), (-150, True)])
def test_a_formant_ends_as_suddenly_as_a_filter_but_not_in_nothing(floor: int, wall: bool) -> None:
    octaves = np.log2(np.maximum(mm.BINS, 1) / 3200)
    level = np.clip(-67 - 100 * np.maximum(octaves, 0), floor, None)  # dB in one hertz, in the soft moments
    p = 10 ** (level / 10) * np.random.default_rng(0).exponential(size=(300, len(level)))
    end = mm.last(p.astype(np.float32))[1]
    assert abs(end / 3200 - 1) < 0.06 if wall else end is None


@pytest.mark.parametrize("many, size", [(4, 0), (300, 0), (900, -10)])
def test_crackle_is_counted_though_most_of_it_is_hidden(many: int, size: int) -> None:
    y = through(sung(30, 2), noise=-62, clicks=many, click=size, top=5000, early=1)
    seen = like_medium.marks(y)[1]
    assert abs(np.log(seen["clicks"][0] / many)) < 0.8 and abs(seen["click"][0] - size) < 4

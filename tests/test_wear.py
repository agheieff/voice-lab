"""What becomes of a recording. No models and no recordings needed."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.signal import butter, fftconvolve, find_peaks, hilbert, sosfilt, welch

from vox import wear
from vox.audio import SR

M = 131072  # three seconds


def dice(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def singing(rows: int = 3) -> torch.Tensor:
    """Notes with overtones up to 9 kHz and rests between them."""
    t = torch.arange(M) / SR
    out = []
    for k in range(rows):
        hz = 220 * 2 ** (k * 5 / 12)
        tone = sum(torch.sin(2 * np.pi * hz * h * t) / h for h in range(1, int(9000 / hz)))
        out.append(0.1 * tone * ((t * 1.5 + 0.2 * k) % 1 < 0.7))
    return torch.stack(out)


def power(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    f = torch.fft.rfftfreq(x.shape[1], 1 / SR)
    return 10 * torch.log10(torch.fft.rfft(x)[:, (f >= lo) & (f < hi)].abs().square().mean(1) + 1e-12)


def test_the_pieces_fit_together_again() -> None:
    x = torch.randn((2, 70001), generator=dice())
    assert (wear._lay(wear._pieces(x), 2, 70001, x.device) - x).abs().max() < 1e-5
    for size in (2048, 24576):  # a tone colour, a room
        h = torch.randn((2, size), generator=dice(1)) * torch.exp(-torch.arange(size) / (size / 5))
        right = np.stack([fftconvolve(a, b)[wear.LAG:wear.LAG + 70001] for a, b in zip(x.double(), h.double())])
        assert np.abs(wear._through(x, h).numpy() - right).max() < 1e-5 * np.abs(right).max()


@pytest.mark.parametrize("kind", wear.NAMES)
@pytest.mark.parametrize("later", list(wear.LATER))
def test_every_history_gives_sound_as_loud_as_before(kind: str, later: str) -> None:
    x = torch.cat((singing(), torch.zeros(1, M)))  # nothing at all does no harm
    for seed in range(3):
        y = wear.wear(x, dice(seed), wear.draw(dice(seed), 4, kind, later))
        assert y.shape == x.shape and y.isfinite().all() and y[3].abs().max() < 0.5
        if later == "raw":
            assert (20 * torch.log10(wear.loud(y[:3]) / wear.loud(x[:3]))).abs().max() < 4


@pytest.mark.parametrize("kind", wear.NAMES)
def test_nothing_moves_in_time(kind: str) -> None:
    t = torch.arange(8000) / SR
    x = torch.zeros(1, M)
    x[0, 60000:68000] = torch.sin(2 * np.pi * 900 * t) * torch.exp(-t * 60)
    for seed in range(4):
        medium = wear.draw(dice(seed), 1, kind, "raw")
        medium.room[:] = wear.NONE  # whose echoes together may be louder than the singer
        y = wear.wear(x, dice(seed), medium)
        both = torch.fft.rfft(y, 2 * M) * torch.fft.rfft(x, 2 * M).conj()
        both[:, 1:-1] *= 2
        both = torch.nn.functional.pad(both, (0, M - 1))  # only one side: the size of the result is its envelope
        at = int(torch.fft.ifft(both)[0].abs().argmax())
        assert abs((at + M) % (2 * M) - M) < 0.006 * SR


def test_a_telephone_ends_early_and_a_tape_does_not() -> None:
    x = singing(1).repeat(18, 1)

    def treble(kind: str) -> float:
        y = wear.wear(x, dice(), wear.draw(dice(), 18, kind, "raw"))
        return float((power(y, 5000, 9000) - power(x, 5000, 9000) - power(y, 300, 2500) + power(x, 300, 2500)).median())

    assert treble("phone") < -18 and treble("tape") > -6


def test_whoever_takes_the_orchestra_away_leaves_silence_in_the_rests() -> None:
    x = singing(3).repeat(4, 1)
    pause = torch.nn.functional.avg_pool1d(x.abs(), 4096, 4096) < 1e-6
    level = {}
    for k in ("raw", "apart"):
        y = wear.wear(x, dice(2), wear.draw(dice(2), 12, "disc", k)).square()
        level[k] = torch.nn.functional.avg_pool1d(y, 4096, 4096)[pause].median()
    assert level["apart"] < level["raw"] / 100


def test_whoever_takes_the_singer_out_of_a_noisy_disc_takes_an_s_for_noise() -> None:
    t = torch.arange(M) / SR
    vowel = sum(torch.sin(2 * np.pi * 330 * h * t) / h for h in range(1, 12)) * 0.1
    s = torch.randn(M, generator=dice()) * 0.01  # as loud as the noise of the disc
    s = torch.fft.irfft(torch.fft.rfft(s) * (torch.fft.rfftfreq(M, 1 / SR) > 3000), M)
    first = t % 0.5 < 0.3
    x = torch.where(first, vowel, s)[None]
    left = {}
    for noise in (-60.0, -90.0):
        for deaf in (0.0, 30.0):
            y = wear.wear(x, dice(1), wear.of(dict(noise={1000: noise}, apart=1.0, deaf=deaf)), 0 * x)[0]
            y = torch.fft.irfft(torch.fft.rfft(y) * (torch.fft.rfftfreq(M, 1 / SR) > 3000), M)
            here = ~first & (t % 0.5 > 0.35) & (t % 0.5 < 0.45)
            left[noise, deaf] = float(10 * torch.log10(y[here].square().mean() / x[0][here].square().mean()))
            left[noise, deaf, "vowel"] = float(y[first].square().mean().sqrt())
    assert left[-60, 30] < left[-60, 0] - 6 and left[-90, 30] > left[-90, 0] - 2  # a quiet film keeps it
    assert abs(left[-60, 30, "vowel"] / left[-60, 0, "vowel"] - 1) < 0.05


def test_the_same_dice_give_the_same_recording() -> None:
    a, b, c = (wear.wear(singing(), dice(s)) for s in (7, 7, 8))
    assert (a == b).all() and not (a == c).all()


def tone(hz: float) -> torch.Tensor:
    return 0.1 * 2 ** 0.5 * torch.sin(2 * np.pi * hz * torch.arange(4 * M) / SR)[None]


def through(x: torch.Tensor, **numbers: float | dict) -> np.ndarray:
    return wear.wear(x, dice(3), wear.of(numbers))[0].double().numpy()


def density(y: np.ndarray, hz: float) -> float:
    """dB in one hertz around there, against a loudness of 0.1."""
    f, p = welch(y, SR, nperseg=8192)
    return 10 * np.log10(p[np.abs(f - hz) < hz / 12].mean()) + 20


def test_a_perfect_medium_changes_nothing() -> None:
    x = singing()
    assert (wear.wear(x, dice(), wear.of({})) - x).abs().max() < 0.03 * x.abs().max()


def test_the_ends_are_where_they_are_said_to_be() -> None:
    x = 0.1 * torch.randn((1, 4 * M), generator=dice())
    y = through(x, low=200, low_steep=24, top=4000, top_steep=48)
    all_there = density(y, 1000)
    for hz, down in ((200, 3), (100, 24.1), (4000, 3), (8000, 48)):
        assert abs(all_there - density(y, hz) - down) < 2, hz


def test_bent_by_so_many_percent() -> None:
    for much in (1, 5, 15):
        y = np.abs(np.fft.rfft(through(tone(500), bend=much) * np.hanning(4 * M)))
        size = [np.sqrt((y[round(500 * k * 4 * M / SR) + np.arange(-3, 4)] ** 2).sum()) for k in range(1, 30)]
        assert 0.9 * much < 100 * np.linalg.norm(size[1:]) / size[0] < 1.5 * much


def test_noise_swish_and_hum_as_loud_as_they_are_said_to_be() -> None:
    y = through(tone(500), noise={"100": -60, "10000": -80})
    assert abs(density(y, 1000) + 70) < 1 and abs(density(y, 6000) + 77.8) < 1
    y = through(tone(500), noise=-60, swish=6)
    y = sosfilt(butter(4, 2000, "high", fs=SR, output="sos"), y)[SR:]
    turns = np.arange(len(y)) / SR * 78 / 60 % 1
    level = [10 * np.log10((y[np.abs(turns - k) < 0.05] ** 2).mean()) for k in np.arange(0.1, 0.95, 0.1)]
    level.append(10 * np.log10((y[(turns < 0.05) | (turns > 0.95)] ** 2).mean()))
    assert 4.5 < max(level) - min(level) < 7.5
    y = through(tone(1000), hum=-30, mains=60)
    y = sosfilt(butter(8, 500, "low", fs=SR, output="sos"), y)[SR:]
    assert abs(10 * np.log10((y ** 2).mean()) + 50) < 0.5


def test_the_speed_varies_by_so_many_percent() -> None:
    y = np.unwrap(np.angle(hilbert(through(tone(1000), wow=0.4))[SR:-SR]))
    hz = np.diff(y[::441]) / (2 * np.pi * 0.01)
    assert abs(100 * hz.std() / 1000 - 0.4) < 0.03 and abs(hz.mean() - 1000) < 1


def test_so_many_clicks_and_so_loud() -> None:
    y = np.abs(through(tone(500), clicks=5, click=0, top=6000)[SR:] - through(tone(500), top=6000)[SR:])
    peaks = find_peaks(y, height=0.004, distance=200)[0]
    assert 35 < len(peaks) < 65 and abs(20 * np.log10(np.median(y[peaks]) / 0.1)) < 3  # 55 in eleven seconds


def test_a_room_as_strong_as_it_is_said_to_be_and_the_singer_first() -> None:
    for much, seconds in ((-20.0, 0.3), (-6.0, 1.0), (2.0, 2.0)):
        h = wear._answer(dice(1), torch.zeros(1, 1025), torch.tensor([[much]]), torch.tensor([[seconds]]))[0].numpy()
        own, rest = (h[:wear.LAG + 110] ** 2).sum(), (h[wear.LAG + 110:] ** 2).sum()
        assert abs(10 * np.log10(rest / own) - much) < 3 and (h[:wear.LAG - 100] ** 2).sum() < 1e-3 * own
    dry = wear._answer(dice(1), torch.zeros(2, 1025), torch.tensor([[wear.NONE], [0.0]]), torch.ones(2, 1))[0]
    assert abs(float(dry[wear.LAG]) - 1) < 1e-3 and dry.square().sum() < 1.01  # one row with a room, one without


def test_what_is_not_said_comes_from_the_kind() -> None:
    a = wear.of({"like": "disc", "top": 5200})
    assert a.top == 5200 and a.wow == wear.of("disc").wow > 0 and wear.of({"top": 5200}).wow == 0
    for wrong in ({"like": "disk"}, {"tops": 1}):
        with pytest.raises(ValueError, match="medium"):
            wear.of(wrong)

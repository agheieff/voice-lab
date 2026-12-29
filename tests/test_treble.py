"""A new treble above an old recording. No models needed."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vox import example, mend, mislabel, phones, treble
from vox.audio import BANDS, FPS, HOP, SR, save


def tone(f0: np.ndarray, late: float = 0.0, top: float = 11000) -> np.ndarray:
    """Pulses at the pitch f0 (by frame), late by so much of a period, with nothing above top."""
    hz = np.interp(np.arange(len(f0) * HOP) / HOP - 0.5, np.arange(len(f0)), f0)
    turn = 2 * np.pi * (np.cumsum(hz) / SR - late)
    return sum(np.cos(h * turn) * (h * hz < top) for h in range(1, int(top / hz.min()) + 1)) * 0.02


def test_how_much_of_a_period_one_sound_is_behind_another() -> None:
    t = np.arange(400) / FPS
    f0 = 196 * 2 ** (0.5 / 12 * np.sin(2 * np.pi * 5.5 * t))
    for late in (0.0, 0.3, -0.4):
        got = treble.behind(tone(f0), tone(f0, late), f0, 4000)[10:-10]
        assert np.abs((got - late + 0.5) % 1 - 0.5).max() < 0.03
    # a pitch that was read a hair too high runs away from the recording, past whole periods
    got = treble.behind(tone(f0), tone(f0 * 1.003), f0, 4000)[10:-10]
    assert np.polyfit(np.arange(len(got)) / FPS, got, 1)[0] == -0.003 * 196 or abs(
        np.polyfit(np.arange(len(got)) / FPS, got, 1)[0] + 0.003 * 196) < 0.03


def test_the_recording_stays_below_the_edge() -> None:
    f0 = np.full(200, 220.0)
    x, y = tone(f0, top=11000), 0.5 * tone(f0, top=11000)
    f, p = np.fft.rfftfreq(len(x), 1 / SR), [np.abs(np.fft.rfft(v)) for v in (x, treble.over(x, y, 4000))]
    low, high = (f > 100) & (f < 3500) & (p[0] > 50), (f > 4100) & (f < 10000) & (p[0] > 50)
    assert np.allclose(p[1][low], p[0][low]) and np.allclose(p[1][high], 0.5 * p[0][high])


def test_where_a_recording_ends() -> None:
    rng, f0 = np.random.default_rng(0), np.full(900, 196.0)
    x = tone(f0, top=16000) + 0
    n = len(x)
    f = np.fft.rfftfreq(n, 1 / SR)

    def shaped(v: np.ndarray, top: float) -> np.ndarray:  # it falls like a voice, and 60 dB an octave above top
        fall = np.minimum(1, (np.maximum(f, 1) / 1000) ** -1.2) * np.minimum(1, (np.maximum(f, 1) / top) ** -10)
        return np.fft.irfft(np.fft.rfft(v) * fall, n)

    hiss = 1e-4 * rng.normal(size=n)
    assert treble.ends(shaped(x, 1e6) + 0.1 * hiss) is None
    assert 4000 < treble.ends(shaped(x, 4200) + 0.1 * hiss) < 6800
    assert treble.ends(shaped(x, 1e6) + 100 * hiss) < 6000  # lost in the noise before it ends


def test_where_a_singer_ends_is_seen_in_the_recording_before(tmp_path) -> None:
    n, rng = 6 * SR, np.random.default_rng(0)
    f = np.fft.rfftfreq(n, 1 / SR)
    fall = np.minimum(1, (np.maximum(f, 1) / 1000) ** -1.2) * np.minimum(1, (np.maximum(f, 1) / 4200) ** -10)
    x = np.fft.irfft(np.fft.rfft(tone(np.full(n // HOP + 1, 196.0), top=16000)[:n]) * fall, n)
    save(tmp_path / "disc.wav", x + 1e-5 * rng.normal(size=n))
    assert mend.told_lost("3900", n) == 3900 and mend.told_lost("0", n) == 0
    assert 4000 < mend.told_lost(str(tmp_path / "disc.wav"), n) < 6800
    with pytest.raises(ValueError, match="same stretch"):
        mend.told_lost(str(tmp_path / "disc.wav"), n // 2)


def test_a_voice_with_holes_goes_by_its_ears() -> None:
    n, asked = 200, []

    def paint(b: dict, **more) -> torch.Tensor:
        asked.append(b | more)
        return torch.zeros(1, n, 128)

    voc = SimpleNamespace(long=lambda m, f0, **_: torch.zeros(1, n * HOP))
    clip = dict(ph=["SP", "a", "SP"], t0=[0.0, 0.2, 2.0], word=[-1, 0, -1], pitch=[0, 60, 0], kind=[1, 2, 1], n=n,
                notedur=[0] * 3, tech=[0] * 3, guess=[0] * 3, bad=[0] * 3, clear=[0] * 3, long=[0] * 3)
    e = example.Example(np.zeros(n * HOP, np.float32), 1.0, clip, np.full(n, 220.0), np.ones(n), np.full(n, -20.0),
                        np.full(n, -40.0), np.zeros((n, 128)), "it", 0.0)
    for holes in (True, False):
        singer = SimpleNamespace(voice=SimpleNamespace(paint=paint, shape=SimpleNamespace(holes=holes)), voc=voc,
                                 dev="cpu", who=lambda net, mix: torch.zeros(1, 1, 8))
        mend.anew(e, singer, said=False, lost=0)
        assert asked[-1]["anew"] and asked[-1]["known"].min() == 1 and asked[-1]["air"].max() == 0
        assert bool(asked[-1]["know_words"]) is not holes  # no words were given: a voice without holes needs the guess
        mend.anew(e, singer, lost=4000.0)
        known = asked[-1]["known"]
        assert known.shape == ((1, n, 128) if holes else (1, n)) and bool(asked[-1]["know_words"])
        assert not holes or known[..., 0].min() == 1 and known[..., BANDS > 4000].max() == 0
        treble.add(e, singer, 4000.0)
        known = asked[-1]["known"]
        assert known[..., 0].min() == 1 and known[..., -1].max() == 0 and bool(asked[-1]["know_words"])


def test_a_voice_that_hears_needs_the_times_of_a_few_words_only(tmp_path, monkeypatch) -> None:
    asked = []
    e = SimpleNamespace(x=np.zeros(SR, np.float32), clip=dict(ph=[], t0=[]), lang="it")
    monkeypatch.setattr(example, "listen", lambda file, lang, words, dev: asked.append(words) or e)
    monkeypatch.setattr(mend, "anew", lambda e, singer, st, **more: asked.append((st.push, more["lost"])) or e.x)
    monkeypatch.setattr(treble, "add", lambda e, singer, hz, st, **more: asked.append((st.push, hz)) or e.x)
    monkeypatch.setattr(mend, "save", lambda *a: None)
    for holes in (True, False):
        singer = SimpleNamespace(voice=SimpleNamespace(shape=SimpleNamespace(holes=holes)), timing=None, tsingers=[])
        monkeypatch.setattr(mend.sing, "Singer", lambda *a, singer=singer: singer)
        for way, got in ((["--clean"], (1.6, 4000.0)), (["--treble"], (1.6, treble.WHOLE * 4000))):
            monkeypatch.setattr("sys.argv", ["mend", "old.wav", str(tmp_path / "new.wav"), "--lang", "it", "--words",
                                             "cara@3.2 sposa", "--lost", "4000", *way])
            if holes:
                mend.main()
                assert asked[-2:] == ["cara@3.2 sposa", got]
            else:
                with pytest.raises((ValueError, SystemExit)):
                    mend.main()


def test_who_says_when_every_vowel_begins_gets_the_consonants_of_a_singer() -> None:
    said = [["k", "a", "ɾ", "a"], ["l"], ["s", "p", "ɔ", "z", "a"]]
    for at in ([[3.2, 3.9], [], [4.4, 5.0]], [[3.2, 3.9], [4.2], [4.4, 5.0]]):
        assert mend.timed(said, at)
    for at in ([[3.2], [], [4.4, 5.0]], [[], [], []]):
        assert not mend.timed(said, at)
    assert not mend.timed([], [])


def test_a_rest_may_begin_later_than_its_label_says() -> None:
    a, sil, b, most = *(phones.ID[p] for p in ("a", phones.SIL, "b")), round(mislabel.MOST)
    ph = np.array([sil] * 40 + [a] * 20 + [sil] * 100 + [b] * 5 + [a] * 20)
    sung = np.zeros(len(ph), bool)
    sung[0:10] = sung[40:72] = sung[95:105] = sung[157:] = True  # before it, too long, the orchestra, too early
    rest = mend.still(ph, sung) == sil
    assert rest[:40].all() and not rest[40:72].any() and rest[72:157].all() and not rest[157:].any()
    assert (mend.still(ph, np.ones(len(ph), bool)) == sil).sum() == 40 - most + 100 - 2 * most

"""A hole in a recording: what is sung anew, what stays, and what the command says to a mistake. No model is needed."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from vox import audio, ear, example, mend, phones, sing, tint, voice
from vox.audio import FPS, HOP, SR


def recording(seconds: float, gain: float = 1.0) -> example.Example:
    """"a la la la ...", every syllable half a second."""
    n = int(seconds * FPS)
    clip = dict(ph=["a"], t0=[0.0], word=[0], pitch=[60])
    for k in range(1, int(2 * seconds)):
        for p, t in (("l", 0.5 * k), ("a", 0.5 * k + 0.07)):
            clip["ph"].append(p), clip["t0"].append(t), clip["word"].append(k), clip["pitch"].append(60)
    m = len(clip["ph"])
    clip |= dict(id="recording", n=n, lang="it", kind=[2] * m, **{k: [0] * m for k in (
        "notedur", "tech", "guess", "bad", "clear", "long")})
    x = 0.3 * np.sin(2 * np.pi * 261.63 * np.arange(n * HOP) / SR).astype(np.float32)
    return example.Example(x * gain, gain, clip, np.full(n, 261.63), np.ones(n), np.full(n, -20.0), np.full(n, -45.0),
                           np.zeros((n, 128)), "it", 0.0)


def singer(amp: float = 0.3, net: voice.Voice | None = None) -> SimpleNamespace:
    """Sings a hiss as loud as amp. told: what the performer and the voice were given."""
    told, dice = {}, np.random.default_rng(0)

    def curves(b: dict, **_) -> tuple[torch.Tensor, ...]:
        told["performer"] = b
        flat = torch.ones(2, b["ph"].shape[1])
        return 0 * flat, -20 * flat, -45 * flat

    def paint(b: dict, **more) -> torch.Tensor:
        told["voice"] = b
        return net.paint(b, **more) if net else torch.zeros(1, b["ph"].shape[1], 128)

    def sound(m: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(dice.uniform(-amp, amp, m.shape[1] * HOP).astype(np.float32))[None]

    return SimpleNamespace(dev="cpu", told=told, voc=SimpleNamespace(long=sound), who=lambda *_: torch.zeros(1, 1, 64),
                           perf=SimpleNamespace(sing=curves), voice=SimpleNamespace(paint=paint))


def filled(e: example.Example, a: float, b: float, who: SimpleNamespace) -> np.ndarray:
    return mend.into(e, e.clip, a, b, who, sing.Style(tune=0.4))


def test_a_hole_in_a_short_recording() -> None:
    torch.manual_seed(0)
    who = singer(net=voice.Voice(voice.Shape(2, dim=64, heads=2, enc=1, dec=1)).eval())
    for seconds in (1.5, 2.5, 3.2):
        e = recording(seconds)
        assert len(filled(e, 0.5, 1.0, who)) == len(e.x)


@pytest.mark.parametrize("a", [0.0, 0.01, 0.03, 0.04, 1.0])
def test_a_hole_is_sung_anew_from_its_first_moment(a: float) -> None:
    who = singer()
    e = recording(4)
    y = filled(e, a, a + 0.8, who)
    for told in who.told.values():
        new = 1 - told["known"][0].numpy()
        assert new[int(np.ceil(a * FPS)):int((a + 0.8) * FPS)].min() == 1 and new.sum() < 0.8 * FPS + 9
    changed = np.abs(y - e.x) > 1e-6
    assert changed[int((a + 0.05) * SR):int((a + 0.75) * SR)].mean() > 0.99
    assert not changed[int((a + 0.85) * SR):].any() and not changed[:max(0, int((a - 0.05) * SR))].any()


def test_only_what_is_new_is_turned_down() -> None:
    """The voice comes out too loud for a file. The recording itself has a peak of 1 and keeps it."""
    e = recording(4, gain=0.5)
    e.x[3 * SR] = 0.5
    y = filled(e, 1.0, 2.0, singer(amp=0.9))
    assert 0.9 < np.abs(y[SR:2 * SR]).max() <= 0.99
    assert y[3 * SR] == 1 and np.array_equal(y[int(2.1 * SR):], (e.x / e.gain)[int(2.1 * SR):])


def test_a_hole_gets_the_colour_and_the_recording_around_it_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    given = {}
    monkeypatch.setattr(tint, "sifted", lambda y, more: given.update(more=more) or y)
    e = recording(4)
    mend.into(e, e.clip, 1, 2, singer(), sing.Style(tune=0.4, colour=dict(ring=6)))
    more, a, b = np.abs(given["more"]).max(1), int(1 * FPS) - mend.EDGE, int(np.ceil(2 * FPS)) + mend.EDGE
    assert more[a:b].max() > 3 and not more[:a].any() and not more[b:].any()


def test_a_breath_is_as_loud_as_it_is_asked_for_with_a_colour_too(monkeypatch: pytest.MonkeyPatch) -> None:
    e = recording(4)
    a, b = int(1.4 * FPS), int(1.7 * FPS)
    performed = mend.performed

    def breathing(*how) -> tuple:
        f, here, f0, curves, more = performed(*how)
        f["ph"][0, a:b] = phones.ID[phones.BREATH]
        ask = np.full(len(here), np.nan, np.float32)
        ask[a:b] = -25
        return f, here, f0, curves, more | dict(breath=ask)

    monkeypatch.setattr(mend, "performed", breathing)
    for colour in (None, dict(ring=1)):
        y = mend.into(e, e.clip, 1, 2, singer(0.001), sing.Style(tune=0.4, colour=colour), clean=True)
        loud = audio.loudness(torch.from_numpy(y.astype(np.float32))[None])[0].numpy()
        assert loud[a + 5:b - 5].mean() == pytest.approx(-25, abs=3)


def test_a_recording_that_is_sung_anew_gets_the_colour() -> None:
    def heard(colour: dict | None) -> np.ndarray:
        who = singer()
        who.voice.shape, who.over = SimpleNamespace(holes=False), sing.Singer.over
        return np.abs(np.fft.rfft(mend.anew(recording(4), who, sing.Style(colour=colour))))

    plain, ringing = heard(None), heard(dict(ring=6))
    hz = np.linspace(0, SR / 2, len(plain))
    up = {k: 20 * np.log10(ringing[abs(hz - k) < 200].mean() / plain[abs(hz - k) < 200].mean()) for k in (800, 3000)}
    assert up[3000] - up[800] == pytest.approx(6, abs=1)


def test_the_command_leaves_the_rest_as_it_is(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    e = recording(4, gain=0.5)
    e.x[3 * SR] = 0.5
    monkeypatch.setattr(example, "listen", lambda *a, **k: e)
    monkeypatch.setattr(sing, "Singer", lambda *a: singer(amp=0.9))
    monkeypatch.setattr(mend, "fit", lambda e, *a: e.clip)
    monkeypatch.setattr(sys, "argv", ["vox.mend", "a.wav", str(tmp_path / "b.wav"), "--lang", "it", "--words",
                                      "{[l a]}", "--hole", "1", "2"])
    mend.main()
    y, rate = sf.read(tmp_path / "b.wav")
    rest = np.r_[0:int(0.9 * SR), int(2.1 * SR):3 * SR, 3 * SR + 1:len(e.x)]
    assert rate == SR and y.ndim == 1 and np.abs(y - e.x / e.gain)[rest].max() < 1e-6 and y[3 * SR] > 0.9999


@pytest.mark.parametrize("line, says", [
    ("--treble --transpose 2", "--transpose is for"), ("--hole 1 2 --words {la} --transpose 2", "--transpose is for"),
    ("--treble --colour anna.json", "--colour is for"), ("--clean --notes 60", "--notes is for"),
    ("--singer IT-Bass-1 --lost 4000", "--lost is for"), ("--hole 1 2 --words {la} --clean --lost 0", "--lost is for"),
    ("--clean --tries 4", "--tries is for"), ("--treble --take a.json", "--take, --write-take and --habits"),
    ("--treble --words la@1 --tries 4", "--tries is for")])
def test_an_option_that_would_do_nothing_is_refused(line: str, says: str, monkeypatch, capsys) -> None:
    monkeypatch.setattr(example, "listen", lambda *a, **k: pytest.fail("it began"))
    monkeypatch.setattr(sys, "argv", ["vox.mend", "a.wav", "b.wav", "--lang", "it", *line.split()])
    with pytest.raises(SystemExit):
        mend.main()
    assert says in capsys.readouterr().err


@pytest.mark.parametrize("line", ["--clean --transpose 2 --colour IT-Bass-1", "--singer IT-Bass-1 --tries 4 --colour a",
                                  "--clean --words la@1 --tries 4", "--clean --lost 0", "--treble 4000 --words la",
                                  "--hole 1 2 --words {la} --clean --notes 60 --take t.json"])
def test_the_others_are_taken(line: str, monkeypatch) -> None:
    def listen(*_, **__) -> None:
        raise InterruptedError

    monkeypatch.setattr(example, "listen", listen)
    monkeypatch.setattr(mend.colour, "asked", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["vox.mend", "a.wav", "b.wav", "--lang", "it", *line.split()])
    with pytest.raises((SystemExit, InterruptedError)) as e:
        mend.main()
    assert "is for" not in str(e.value)


@pytest.mark.parametrize("hole", [(2.2, 1.2), (9, 10), (-1, 1), (1, 1)])
def test_a_hole_that_is_not_in_the_recording(hole: tuple[float, float], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(example, "Tracker", lambda *_: pytest.fail("it began"))
    monkeypatch.setattr(ear, "load", lambda *_: pytest.fail("it began"))
    with pytest.raises(ValueError, match="hole.*8.0 s"):
        example.listen(np.zeros(8 * SR, np.float32), "it", hole=hole)


def test_a_file_that_is_no_recording_is_named(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "words.wav").write_text("cara sposa")
    for command in (True, False):  # with ffmpeg and without it
        if not command:
            monkeypatch.setattr(audio.shutil, "which", lambda _: None)
        with pytest.raises(OSError, match="gone.wav"):
            audio.load(tmp_path / "gone.wav")
        with pytest.raises(ValueError, match="words.wav"):
            audio.load(tmp_path / "words.wav")

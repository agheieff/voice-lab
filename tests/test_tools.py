"""The commands around the models: who takes the graphics card, what is said to a mistake, what an earlier run left."""

from __future__ import annotations

import pickle
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import vox
from vox import adopt, apart, audio, check_fill, example, like_medium, polite, wear
from vox.audio import SR


@pytest.fixture
def order(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What happened, in its order."""
    done: list[str] = []
    monkeypatch.setattr(polite, "claim", lambda: done.append("claim"))
    return done


def run(main, line: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["vox", *line.split()])
    main()


def test_every_tool_that_may_use_the_card_waits_for_it() -> None:
    texts = {f.name: f.read_text("utf-8") for f in Path(vox.__file__).parent.glob("*.py")}
    can = {k for k, t in texts.items() if re.search(r'add_argument\("--device"', t)}
    assert len(can) > 10 and not {k for k in can if "polite.claim()" not in texts[k]}


@pytest.mark.filterwarnings("ignore:.*found in sys.modules")
@pytest.mark.parametrize("name", sorted(
    f.stem for f in Path(vox.__file__).parent.glob("*.py") if '__name__ == "__main__"' in f.read_text("utf-8")))
def test_a_command_that_is_asked_for_help_does_nothing_else(name, order, monkeypatch, capsys) -> None:
    if name == "mmconv":
        pytest.skip("compares two ways to compute, and takes nothing")
    if name in ("tpu", "train_tpu"):
        pytest.importorskip("jax")
    monkeypatch.setattr(sys, "argv", [name, "--help"])
    with pytest.raises(SystemExit) as end:
        runpy.run_module(f"vox.{name}", run_name="__main__")
    assert not end.value.code and not order and name in capsys.readouterr().out


def test_a_recording_is_read_after_the_card_is_ours(order, monkeypatch) -> None:
    def listen(*_) -> SimpleNamespace:
        order.append("listen")
        return SimpleNamespace(save=lambda _: None, clip=dict(ph=[], t0=[], pitch=[]))

    monkeypatch.setattr(example, "listen", listen)
    run(example.main, "a.wav a.npz --device cuda", monkeypatch)
    run(example.main, "a.wav a.npz", monkeypatch)
    assert order == ["claim", "listen", "listen"]


def test_a_singer_is_learnt_by_programs_that_each_wait_for_the_card(order, monkeypatch, tmp_path) -> None:
    """The one that starts them never has the card itself, or the next one would wait for it for ever."""
    monkeypatch.setattr(adopt, "gather", lambda *a: order.append("gather") or 1.0)
    run(adopt.main, "anna a.wav --lang it --device cuda --only-read", monkeypatch)
    assert order == ["claim", "gather"]
    order.clear()
    jobs = []
    monkeypatch.setattr(subprocess, "run", lambda c, **_: jobs.append(c[2:]) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(adopt, "need", lambda path: path)
    monkeypatch.setattr(adopt.torch, "load", lambda *a, **k: dict(sets=["it"], shape=dict(hues=1)))
    run(adopt.main, "anna a.wav b.wav --lang it --device cuda", monkeypatch)
    assert order == [] and [j[0] for j in jobs] == ["vox.adopt", "vox.hue", "vox.train_voice", "vox.perform"]
    assert jobs[0][1:] == "anna a.wav b.wav --lang it --device cuda --only-read".split()
    jobs.clear()
    monkeypatch.setattr(subprocess, "run", lambda c, **_: jobs.append(c[2:]) or SimpleNamespace(returncode=3))
    with pytest.raises(SystemExit) as e:  # what failed has said why
        run(adopt.main, "anna a.wav --lang it", monkeypatch)
    assert e.value.code == 3 and len(jobs) == 1


@pytest.mark.parametrize("main, line", [
    (adopt.main, "anna gone.wav --lang it --only-read"), (wear.main, "gone.wav disc out.wav"),
    (wear.main, "a.wav gone.json out.wav"), (like_medium.main, "gone.wav")])
def test_a_recording_that_does_not_exist_is_said_in_a_line(main, line, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(adopt, "SETS", tmp_path)
    sf.write("a.wav", np.zeros(44100), 44100)
    with pytest.raises(SystemExit, match="gone"):
        run(main, line, monkeypatch)


def test_nothing_of_an_earlier_run_is_taken_for_new(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(check_fill, "Timeline", lambda *_: pytest.fail("it began"))
    for name in ("chosen.pkl", "3.npz"):
        d = tmp_path / name[0]
        d.mkdir()
        (d / name).write_bytes(pickle.dumps(0))
        with pytest.raises(SystemExit, match="earlier run"):
            run(check_fill.main, f"choose {d}", monkeypatch)
        assert (d / name).read_bytes() == pickle.dumps(0)
    for name in ("mix-00.flac", "voice-00.flac", "table.npz"):
        d = tmp_path / name[0:2]
        d.mkdir()
        (d / name).write_bytes(b"old")
        with pytest.raises(ValueError, match="earlier run"):
            apart.mix(None, set(), {}, tmp_path, d, 1.0, 0)
        assert (d / name).read_bytes() == b"old"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg here")
def test_a_flac_from_a_pipe_does_not_know_its_length(tmp_path: Path) -> None:
    x = np.sin(np.arange(SR) / 20).astype(np.float32) / 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-f", "flac",
                          "-"], input=x.tobytes(), stdout=subprocess.PIPE, check=True).stdout
    (tmp_path / "piped.flac").write_bytes(raw)
    y = audio.load(tmp_path / "piped.flac")
    assert len(y) == len(x) and np.abs(y - x).max() < 1e-3
    assert len(audio.load(tmp_path / "piped.flac", span=(0.25, 0.75))) == SR // 2

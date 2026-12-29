"""A training that is taken up again: only with all that belongs to it, and in the shape it had."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from vox import train_voice
from vox.train_voice import begun, keep
from vox.voice import Shape, Voice

SMALL = Shape(2, 16, 2, 1, 1, holes=True)


@pytest.fixture
def models(tmp_path: Path, monkeypatch) -> Path:
    """A voice that knows a and b, and the state of its training."""
    monkeypatch.setattr(train_voice, "MODELS", tmp_path)
    keep(dict(shape=asdict(SMALL), singers=["a", "b"], sets=["it", "de"], cards="cards"), tmp_path / "mine.pt")
    keep(dict(net=Voice(SMALL).state_dict(), step=5), tmp_path / "mine.train.pt")
    return tmp_path


def asked(**o) -> argparse.Namespace:
    return argparse.Namespace(**dict(name="mine", resume=True, cards="cards") | o)


def test_it_keeps_the_shape_it_had(models: Path) -> None:
    state = torch.load(models / "mine.train.pt", weights_only=True)
    Voice(begun(asked(), ["a", "b"])).load_state_dict(state["net"])
    assert begun(asked(resume=False), ["a", "b"]) is None


def test_an_older_voice_knows_nothing_of_holes_and_cards(models: Path) -> None:
    old = dict(singers=2, dim=16, heads=2, enc=1, dec=1, fold=2)
    keep(dict(shape=old, singers=["a", "b"], sets=["it", "de"]), models / "mine.pt")
    assert begun(asked(cards=""), ["a", "b"]) == Shape(2, 16, 2, 1, 1, holes=False, hues=0)
    with pytest.raises(SystemExit, match="without --cards"):
        begun(asked(), ["a", "b"])


@pytest.mark.parametrize("lost", ["mine.pt", "mine.train.pt"])
def test_not_with_one_of_its_two_files(models: Path, lost: str) -> None:
    (models / lost).unlink()
    with pytest.raises(SystemExit, match=r"both .*/mine\.pt and .*/mine\.train\.pt"):
        begun(asked(), ["a", "b"])


def test_only_with_those_it_knows(models: Path) -> None:
    with pytest.raises(SystemExit, match="--sets it de"):
        begun(asked(), ["a", "c"])
    with pytest.raises(SystemExit, match="--cards cards"):
        begun(asked(cards=""), ["a", "b"])


def test_a_break_while_saving_leaves_the_file_before(models: Path, monkeypatch) -> None:
    def breaks(d: dict, path: Path) -> None:
        path.write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", breaks)
    with pytest.raises(KeyboardInterrupt):
        keep(dict(step=6), models / "mine.train.pt")
    assert torch.load(models / "mine.train.pt", weights_only=True)["step"] == 5

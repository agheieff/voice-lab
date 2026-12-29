"""Random reads of packed audio, including on systems without pread."""

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vox import data
from vox.audio import HOP


@pytest.mark.parametrize("without_pread", [False, True])
def test_concurrent_wave_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, without_pread: bool) -> None:
    monkeypatch.setattr(data, "SETS", tmp_path)
    monkeypatch.setattr(data, "FRAME", {})
    if without_pread:
        monkeypatch.setattr(data, "os", SimpleNamespace())
    frames = np.arange(-24 * HOP, 24 * HOP, dtype="<i2").reshape(48, HOP)
    names = ["a", "b"]
    for name, samples in zip(names, np.split(frames, 2)):
        folder = tmp_path / name
        folder.mkdir()
        samples.tofile(folder / "wave.i16")
        clip = dict(singer=name, at=0, n=len(samples), lang="en", method="")
        (folder / "clips.json").write_text(json.dumps([clip]), "utf-8")

    with ExitStack() as stack:
        timeline = data.Timeline(names)
        for f in timeline.files:
            stack.enter_context(f)
        stack.enter_context(timeline.readers)
        starts = [36, 0, 22, 24, 1, 46] * 16
        samples = timeline.window(starts, 2, ())["wave"].numpy()
        expected = np.stack([frames[a:a + 2].ravel() for a in starts])
        np.testing.assert_array_equal(samples, expected, strict=True)

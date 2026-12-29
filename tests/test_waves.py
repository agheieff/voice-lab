"""The sound of a set is made again from its recordings, and nothing that differs gets the name of the original."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
import soundfile as sf

from vox import waves
from vox.audio import HOP, SR
from vox.pack import TARGET


@pytest.fixture
def small(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Three clips of two songs, a loud one and a soft one, and what vox.pack makes of them."""
    dice, clips, sound = np.random.default_rng(0), [], []
    for song, p95, size in (("a", -30.0, 20), ("a", -28.0, 12), ("b", -3.0, 9)):
        x = (0.02 * dice.standard_normal(size * HOP + 100)).clip(-1, 1).astype(np.float32)
        path = tmp_path / "raw/gtsinger/wav" / f"{len(clips)}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, x, SR, subtype="FLOAT")
        clips.append(dict(wav=f"/elsewhere/gtsinger/wav/{path.name}", singer="s", song=song, p95=p95, n=size))
        db = TARGET - (-28.4 if song == "a" else -3.0)  # what 80 % of the clips of a song stay below
        peak = float(np.abs(x[:size * HOP]).max()) * 1.05
        y = (x[:size * HOP] / peak * 32767).round().astype(np.int16) * (peak * 10 ** (db / 20) / 32767)
        sound.append((y.astype(np.float32) * 32767).round().astype("<i2"))
    (tmp_path / "sets/ru").mkdir(parents=True)
    (tmp_path / "sets/ru/clips.json").write_text(json.dumps(clips))
    monkeypatch.setattr(waves, "SETS", tmp_path / "sets")
    monkeypatch.setattr(waves, "RAW", tmp_path / "raw")
    return tmp_path / "sets/ru", np.concatenate(sound).tobytes()


def test_the_same_again(small, monkeypatch: pytest.MonkeyPatch) -> None:
    where, sound = small
    monkeypatch.setitem(waves.SHA256, "ru", hashlib.sha256(sound).hexdigest())
    with ProcessPoolExecutor(1) as ex:
        waves.make("ru", ex)
    assert (where / "wave.i16").read_bytes() == sound


def test_what_differs_is_not_taken(small) -> None:
    with ProcessPoolExecutor(1) as ex, pytest.raises(SystemExit, match="not what vox.pack made"):
        waves.make("ru", ex)
    assert not (small[0] / "wave.i16").exists()

"""Singers taken out of a real orchestra come back at their own place in the sets. The separator here is perfect."""

import json

import numpy as np
import pytest
import soundfile as sf
import torch

from vox import apart, data, train_voice
from vox.audio import HOP, SR
from vox.data import Timeline
from vox.pack import FRAME

CLIP = 1500  # frames


@pytest.fixture
def tl(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Timeline:
    """Two sets, two singers in each, eight clips by every singer: noise that swells in its own way."""
    dice = np.random.default_rng(0)
    for name in ("it", "de"):
        d, clips = tmp_path / "sets" / name, []
        d.mkdir(parents=True)
        for k in range(16):
            clips.append(dict(id=f"{name}{k}", singer=f"{name}-{k // 8}", at=k * CLIP, n=CLIP, lang=name, method=""))
        n = 16 * CLIP
        swell = np.interp(np.arange(n * HOP) / HOP, np.arange(0, n + 40, 20), dice.uniform(0.01, 1, n // 20 + 2))
        (3000 * swell * dice.normal(size=n * HOP)).clip(-32767, 32767).astype("<i2").tofile(d / "wave.i16")
        for key, kind in FRAME.items():
            np.zeros(n, kind).tofile(d / f"{key}.bin")
        (d / "clips.json").write_text(json.dumps(clips))
    monkeypatch.setattr(data, "SETS", tmp_path / "sets")
    return Timeline(["it", "de"])


def test_stretches_have_one_singer_and_nothing_that_is_kept_out(tl: Timeline) -> None:
    at = apart.places(tl, {"it3", "de12"}, {"it-0": 5.0}, 100, np.random.default_rng(0))
    assert len(at) == 5 + 4 + 5 + 4  # a singer has twelve thousand frames, and a clip in the way costs one stretch
    assert all(b - a >= apart.LONG for a, b in zip(at, at[1:]))
    assert min(apart.places(tl, set(), {}, 100, np.random.default_rng(0), ["de"])) >= 16 * CLIP
    for a in at:
        inside = [c for c in tl.clips if c["at"] < a + apart.LONG and a < c["at"] + c["n"]]
        assert len({c["singer"] for c in inside}) == 1 and not {c["id"] for c in inside} & {"it3", "de12"}


def test_from_the_mixture_back_to_the_row_of_a_batch(tl: Timeline, tmp_path) -> None:
    held, work, music = {"it3"}, tmp_path / "work", tmp_path / "music"
    music.mkdir()
    sf.write(music / "a.wav", 0.1 * np.random.default_rng(1).normal(size=30 * 22050), 22050)
    apart.mix(tl, held, {}, music, work, hours=6 * apart.LONG * HOP / SR / 3600, seed=0)
    t = np.load(work / "table.npz")
    mixed, _ = sf.read(work / "mix-00.flac", always_2d=True)
    assert mixed.shape == (6 * apart.LONG * HOP, 2) and np.abs(mixed).max() < 0.71 and len(set(t["at"])) == 6

    def clean(i: int) -> np.ndarray:
        return tl.wave(tl.base[tl.names.index(str(t["set"][i]))] + int(t["at"][i]), apart.LONG) / 32768

    voice = [clean(i) * t["scale"][i] for i in range(6)]
    voice[2] = 0.01 * np.random.default_rng(2).normal(size=len(voice[2]))  # nobody was found
    sf.write(work / "voice-00.flac", np.concatenate(voice), SR, subtype="PCM_24")
    apart.pack([work], tl, tmp_path / "apart")
    found = apart.Apart(tl, held, tmp_path / "apart")
    assert len(found.rows) == 5 and len(apart.Apart(tl, {c["id"] for c in tl.clips}, tmp_path / "apart").rows) == 0

    tl.apart = found
    b = next(tl.batches(512, 8, 0, ("ph",), pairs=2, apart=range(3, 7), device="cpu"))
    there = b["apart_top"] > 0
    assert b["apart"].shape == (4, 512 * HOP) and 0 < there.sum()
    assert (b["wave"][3:7][there].int() - b["apart"][there].int()).abs().max() <= 1
    assert not b["apart"][~there].any() and set(b["apart_top"][there].tolist()) <= set(t["top"].astype("f4").tolist())


def test_the_voice_hears_it_and_paints_what_was_sung(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_old import batch
    b, (*_, first, last) = batch(20), train_voice.ends(20)
    sound = torch.zeros((last - first, b["wave"].shape[1]), dtype=torch.int16)
    top = torch.zeros(last - first)
    top[1] = 5000.0  # of the second one there is nothing but silence left
    forms = set()
    for more in ({}, dict(apart=sound, apart_top=0 * top), dict(apart=sound, apart_top=top)):
        rng, dice = np.random.default_rng(0), torch.Generator().manual_seed(0)
        out, m, _ = train_voice.prepare(b | more, rng, 2, dice)
        forms.add(tuple((k, tuple(v.shape), v.dtype) for k, v in sorted(out.items())))
        silent = out["heard"][first:last].amax((1, 2)) < -6
        assert silent.nonzero().flatten().tolist() == ([1] if more and more["apart_top"].any() else [])
        assert m[first:last].amax((1, 2)).min() > -6
    assert len(forms) == 1

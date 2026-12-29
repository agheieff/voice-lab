"""Old and incomplete recordings: what the voice is shown of them, and what it learns from. No models needed."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vox import check_old, phones, train_voice
from vox.audio import FPS, HOP, MELS, NFFT, WINDOWS, mel
from vox.data import Timeline
from vox.mislabel import KEYS, MOST, mislabel
from vox.pack import label_frames
from vox.voice import Shape, Voice

SMALL = dict(singers=2, dim=64, heads=2, enc=1, dec=1)


def clip(words: str, n: int) -> dict:
    ph = phones.states(words.split())
    m = len(ph)
    return dict(id="x", ph=ph, t0=[round(0.95 * n / FPS * k / m, 4) for k in range(m)], word=[0] * m, pitch=[60] * m,
                kind=[2] * m, notedur=[0] * m, tech=[0] * m, guess=[0] * m, bad=[0] * m,
                clear=[100 + k for k in range(m)], n=n)


def labels(rows: int, n: int = 256) -> dict[str, torch.Tensor]:
    lab = label_frames(clip("SP a m o r e s i k u s a SP", n), n)
    return {k: torch.from_numpy(np.asarray(lab[k]).astype(np.float32 if k in ("since", "until") else np.int64)
                                )[None].repeat(rows, 1) for k in KEYS}


def voices() -> tuple[Voice, Voice]:
    torch.manual_seed(0)
    old, new = Voice(Shape(**SMALL)).eval(), Voice(Shape(**SMALL, holes=True)).eval()
    for p in old.parameters():
        torch.nn.init.normal_(p, std=0.05)
    new.adopt(old.state_dict(), ["a", "b"], ["a", "b"])
    return old, new


def frames(n: int = 256) -> dict[str, torch.Tensor]:
    one = torch.ones(1, n)
    return labels(1, n) | dict(
        f0=220 * one, loud=-20 * one, noise=-40 * one, tech=0 * one, bel=one, lang=0 * one, shift=torch.zeros(1),
        singer=0 * one, heard=torch.randn(1, n, MELS))


def test_a_voice_with_holes_begins_as_the_one_without() -> None:
    old, new = voices()
    b = frames()
    b["known"] = (torch.arange(256) % 50 < 30).float()[None]
    for known in (b["known"], b["known"][..., None].expand(-1, -1, MELS)):
        for one, two in zip(old.listen(b), new.listen(b | dict(known=known))):
            assert torch.allclose(one, two, atol=2e-5)


def test_only_the_missing_bands_are_painted() -> None:
    _, net = voices()
    low = (torch.arange(MELS) < 70).expand(1, 256, MELS).float()
    b = frames() | dict(known=low)
    m = net.paint(b, steps=2, size=128, lap=32)
    assert torch.equal(m[..., :70], b["heard"][..., :70])
    assert (m[..., 70:] - b["heard"][..., 70:]).abs().mean() > 0.1
    assert (net.paint(b, steps=2, size=128, lap=32, anew=True)[..., :70] - b["heard"][..., :70]).abs().mean() > 0.1


def test_after_an_example_all_of_a_worn_recording_is_painted_anew() -> None:
    _, net = voices()
    b = frames() | dict(known=torch.ones(1, 256), who=net.ctx.singer.weight[0].expand(1, 256, -1))
    example = frames(64) | dict(who=net.ctx.singer.weight[-1].expand(1, 64, -1))
    m = net.paint(b, steps=2, size=128, lap=32, anew=True, examples=[example])
    assert (m - b["heard"]).abs().mean() > 0.1


def test_without_words_the_voice_goes_by_its_ears() -> None:
    _, net = voices()
    b = frames() | dict(known=torch.ones(1, 256))
    other = b | dict(ph=b["ph"].roll(20, 1))
    for k, same in ((1.0, False), (0.0, True)):
        one, two = (net.listen(x | dict(know_words=torch.tensor([k])))[0] for x in (b, other))
        assert torch.equal(one, two) == same


def test_labels_lie_only_when_and_where_they_are_to() -> None:
    b, dice = labels(8), torch.Generator().manual_seed(0)
    zero, everywhere = torch.zeros(8), torch.ones((8, 256), dtype=torch.bool)
    out = mislabel(b, everywhere, zero, zero, dice)
    assert all(torch.allclose(out[k].float(), b[k].float(), atol=0.02) for k in KEYS)
    out = mislabel(b, everywhere, zero + 50, zero + 0.5, dice)
    assert (out["ph"] != b["ph"]).float().mean() > 0.2
    late = torch.arange(256)[None].repeat(8, 1) >= 128
    out = mislabel(b, late, zero + 50, zero + 0.5, dice)
    before = slice(0, 128 - int(MOST) - 1)
    assert torch.equal(out["ph"][:, before], b["ph"][:, before]) and not torch.equal(out["ph"], b["ph"])


def test_a_sound_moves_by_less_than_a_quarter_of_a_second_and_keeps_its_place_in_the_row() -> None:
    b, dice = labels(16), torch.Generator().manual_seed(1)
    out = mislabel(b, torch.ones((16, 256), dtype=torch.bool), torch.full((16,), 5.0), torch.zeros(16), dice)

    def starts(ph: torch.Tensor) -> list[int]:
        return (torch.diff(ph) != 0).nonzero()[:, 0].tolist()

    off = np.concatenate([np.subtract(starts(x), starts(y)) for x, y in zip(out["ph"], b["ph"])
                          if len(starts(x)) == len(starts(y))])
    assert len(off) > 100 and 10 < np.abs(off).mean() / FPS * 1000 < 80 and np.abs(off).max() <= MOST + 1
    assert (out["since"] > -0.51).all() and (out["until"] > 0.49).all()


def batch(n: int, t: int = 256) -> dict[str, torch.Tensor]:
    torch.manual_seed(3)
    one = torch.ones(n, t)
    b = labels(n, t) | dict(f0=220 * one, loud=-20 * one, noise=-40 * one, tech=one.byte(), tech_said=one.byte(),
                            singer=0 * one, lang=0 * one, bel=one, ok=one.byte(), use=one.bool(), voiced=one.byte())
    cut = torch.zeros(n, dtype=torch.long)
    cut[: train_voice.ends(n)[0]] = 64
    return b | dict(wave=(torch.randn(n, t * HOP) * 3000).short(), cut=cut)


@pytest.mark.parametrize("n", [20, 8])
def test_every_batch_has_the_same_form_and_paints_only_what_is_missing(n: int) -> None:
    b, forms = batch(n), set()
    rng, dice = np.random.default_rng(0), torch.Generator().manual_seed(0)
    some = train_voice.ends(n)[-1]
    for _ in range(6):
        out, m, use = train_voice.prepare(b, rng, 2, dice)
        forms.add(str([(k, v.shape, v.dtype) for k, v in sorted((out | dict(m=m, use=use)).items())]))
        assert all(torch.isfinite(v.float()).all() for v in (*out.values(), m, use))
        known = out["known"] * out["told"][:, None, None]
        assert not known[some:].any() and (use[some:] > 0).all()
        assert (known[:some].amax((1, 2)) == out["told"][:some]).all()
        stays = use == 0
        assert torch.equal(m[stays], out["heard"][stays]) and (known[stays] == 1).all()
        assert (use.sum((1, 2)) > 0).all()  # there is something to paint in every row
    assert len(forms) == 1


def test_of_half_of_the_old_recordings_the_voice_is_told_where_they_end() -> None:
    b, (*_, first, last) = batch(20), train_voice.ends(20)
    rng, dice = np.random.default_rng(0), torch.Generator().manual_seed(0)
    ends = []
    for _ in range(15):
        known = train_voice.prepare(b, rng, 2, dice)[0]["known"][first:last]
        many = known.amax(1).sum(1)  # the bands that are heard, from the lowest on
        assert (known == known[:, :, :1] * (torch.arange(128) < many[:, None])[:, None]).all()
        ends += many.tolist()
    assert 0.25 < np.mean(np.array(ends) < 128) < 0.6 and min(ends) > 30


@pytest.mark.parametrize("n", [NFFT, WINDOWS[0], WINDOWS[-1]])
def test_the_quick_picture_of_sound_is_the_same_as_the_slow_one(n: int) -> None:
    x = 0.1 * torch.randn(2, 40 * HOP, generator=torch.Generator().manual_seed(0))
    by = 12 * np.log2(n / NFFT)
    slow = mel(x.clone().requires_grad_(), by).detach()  # what is learnt through goes the long way
    assert (mel(x, by) - slow).abs().max() < 2e-5


def test_a_run_is_found_and_not_a_vibrato_or_a_glide() -> None:
    t = np.arange(172)  # two seconds
    held = 60 + np.sin(2 * np.pi * 5.6 * t / FPS)
    glide = 60 + np.clip((t - 80) / 14, 0, 1) * 7
    run = 60 + 2.0 * (np.clip(t - 50, 0, 70) // 10)  # up by whole tones, eight and a half in a second
    semi = np.concatenate([held, glide, run]).astype(np.float32)
    tl = Timeline.__new__(Timeline)
    tl.n = len(semi)
    tl.f = dict(f0=440 * 2 ** ((semi - 69) / 12), voiced=np.ones(tl.n, "u1"),
                ph=np.full(tl.n, phones.SYMBOLS.index("a"), "u1"))
    tl.clips = [dict(at=k * len(t), n=len(t)) for k in range(3)]
    much = tl.runs()
    assert much[0] == much[1] == 0 and 45 < much[2] < 90


@pytest.mark.parametrize("by", [-5, 0, 3])
def test_how_late_a_picture_is_and_how_late_its_labels_were(by: int) -> None:
    rng = np.random.default_rng(0)
    m = np.cumsum(rng.normal(size=(400, 30)), 0)
    late, at = check_old.moved(m[20:320], m[20 - by:320 - by])
    assert len(late) > 8 and np.abs(late - by).max() < 0.3
    row = clip("SP a m o r e s i k u s a SP", 300)
    true, said = (label_frames(row | dict(t0=[max(0, t + k / FPS) for t in row["t0"]]), 300) for k in (0, by))
    assert np.abs(check_old.displaced(true, said, at) - by).max() < 0.5

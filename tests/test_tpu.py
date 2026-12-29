"""Learning on a TPU: the same weights give the same numbers there as in voice.py, and learn the same from a batch.
Compared on the processor and in single precision, where nothing is lost on the way. No models needed."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from test_hue import palette
from test_old import batch
from torch import nn

from vox import reader, train_voice
from vox.feed import pack, shapes, unpack
from vox.hue import HUES, NAMES
from vox.muon import Muon
from vox.voice import Shape, Voice

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vox import tpu  # noqa: E402
from vox.train_tpu import Ledger  # noqa: E402

ROWS, FRAMES, ONE = 8, 256, jnp.float32


def alive(net: nn.Module) -> nn.Module:
    """Weights that begin as zeros would hide mistakes."""
    for p in net.parameters():
        if not p.any():
            nn.init.normal_(p, std=0.05)
    return net.eval()


def voice(holes: bool = True, cards: bool = False) -> Voice:
    torch.manual_seed(0)
    more = dict(hues=HUES, facts=len(NAMES), wash=True) if cards else {}
    net = alive(Voice(Shape(2, dim=64, heads=2, enc=2, dec=2, holes=holes, **more)))
    net.mean.normal_(-5, 1)
    net.std.uniform_(1, 2)
    return net


def lesson(cards: bool = False) -> tuple[tuple, dict, dict]:
    """A batch for the one and for the other, and what chance gives both."""
    raw = batch(ROWS, FRAMES)
    b, m, use = train_voice.prepare(raw, np.random.default_rng(0), 2, torch.Generator().manual_seed(0),
                                    palette() if cards else None)
    b = b | dict(true=raw["ph"])
    x = pack(b, m, use)
    assert {k: v.shape for k, v in x.items()} == {k: s for k, (s, _) in shapes(ROWS, FRAMES, cards).items()}
    if cards:  # to the TPU the colour goes in half precision
        b |= dict(hue=torch.from_numpy(x["hue"][0]).float(), wash=torch.from_numpy(x["wash"]).float())
        assert b["wash"].any()
    return (b, m, use), x, dict(z=torch.randn(ROWS), x0=torch.randn_like(m))


def near(a: dict, b: dict) -> float:
    """How long the difference is compared with the thing itself, where it is worst."""
    assert a.keys() == b.keys()
    a, b = ({k: np.asarray(v, np.float64) for k, v in d.items()} for d in (a, b))
    return max(float(np.linalg.norm(a[k] - b[k]) / (np.linalg.norm(b[k]) + 1e-12)) for k in a)


@pytest.mark.parametrize("holes, cards", [(True, False), (False, False), (True, True)])
def test_the_same_picture(holes: bool, cards: bool) -> None:
    net, ((b, *_), x, dice) = voice(holes, cards), lesson(cards)
    t = torch.sigmoid(dice["z"])
    with torch.no_grad():
        h, who = net.listen(b)
        one = dict(h=h, who=who, guess=net.guess(h), v=net.velocity(dice["x0"], t, h, who))
    twin = tpu.Twin(tpu.put(net.state_dict()), net.shape, half=ONE)
    h, who = twin.listen(unpack(x)[0])
    two = dict(h=h, who=who, guess=twin.guess(h), v=twin.velocity(dice["x0"].numpy(), t.numpy(), h, who))
    off = {k: near({k: two[k]}, {k: one[k]}) for k in one}
    print(off)
    assert max(off.values()) < 1e-4


def test_chance_leaves_out_as_much() -> None:
    """How far symbols that are hidden and connections that are left out move the picture, on average."""
    net, ((b, *_), x, dice) = voice(), lesson()
    t, x0 = torch.sigmoid(dice["z"]), dice["x0"]
    p, y = tpu.put(net.state_dict()), unpack(x)[0]

    @jax.jit
    def two(key: jax.Array | None) -> jax.Array:
        twin = tpu.Twin(p, net.shape, key, half=ONE)
        return twin.velocity(x0.numpy(), t.numpy(), *twin.listen(y))

    with torch.no_grad():
        still = net.velocity(x0, t, *net.listen(b))
        net.train()
        one = [float((net.velocity(x0, t, *net.listen(b)) - still).square().mean()) for _ in range(16)]
    other = [float(jnp.square(two(jax.random.key(i, impl="rbg")) - still.numpy()).mean()) for i in range(16)]
    print(np.mean(one), np.std(one), np.mean(other), np.std(other))
    assert abs(np.mean(other) / np.mean(one) - 1) < 0.1


def test_what_is_given_is_not_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    """However odd the voice's own idea of what is given, it costs nothing: neither can it be driven anywhere."""
    net, ((b, m, use), *_) = voice(cards=True), lesson(cards=True)
    own, look = net.velocity, reader.slips(alive(reader.Reader(40, 2)), reader.alike("cpu"), b, m, use)
    parts = []
    for odd in (0.0, 50.0):
        monkeypatch.setattr(net, "velocity", lambda *x: own(*x) + odd * (use == 0))
        torch.manual_seed(0)
        with torch.no_grad():
            parts.append([float(x) for x in net.loss(b, m, use, look)])
    assert (use == 0).any() and parts[0] == pytest.approx(parts[1]) and len(parts[0]) == 4


@pytest.mark.parametrize("much, cards", [(0.0, False), (0.1, True)])
def test_the_same_lesson(much: float, cards: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loss, gradients, and weights, memory and running mean after three steps."""
    net, ((b, m, use), x, dice) = voice(cards=cards), lesson(cards)
    eye = alive(reader.Reader(40, 2)).requires_grad_(False)
    ear, still = tpu.put(eye.state_dict()), dict(mean=net.mean.numpy(), std=net.std.numpy())
    monkeypatch.setattr(torch, "randn", lambda *a, **k: dice["z"])
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.full((ROWS,), 0.5))
    monkeypatch.setattr(torch, "randn_like", lambda *a, **k: dice["x0"])
    monkeypatch.setattr(torch.Tensor, "bfloat16", torch.Tensor.float)
    opt, ledger = Muon(net, 1e-3), Ledger(net)
    first = tpu.put(dict(net.named_parameters()))
    ema = {k: v.detach().clone() for k, v in net.named_parameters()}
    s = dict(net=first, ema=first, n=jnp.zeros((), int),
             buf={k: jnp.zeros_like(first[k]) for k in ledger.mat},
             **{q: {k: jnp.zeros_like(first[k]) for k in ledger.rest} for q in ("m", "v")})

    @jax.jit
    def step(s: dict, x: dict) -> tuple:
        b, m, use = unpack(x | dict(much=x["much"].astype(ONE)))
        look = tpu.slips(tpu.Net(ear, 5, half=ONE), b["true"], b["f0"], m, use) if much else None

        def total(w: dict) -> tuple:
            parts = tpu.Twin(w | still, net.shape, half=ONE).loss(
                b, m, use, jax.nn.sigmoid(dice["z"].numpy()), dice["x0"].numpy(), look)
            return sum(a * p for a, p in zip((*net.weights, much), parts)), parts

        g, parts = jax.grad(total, has_aux=True)(s["net"])
        s, size = tpu.learn(s, g, 1e-3, 0.9, half=ONE)
        return s, g, parts, size

    for _ in range(3):
        look = reader.slips(eye, reader.alike("cpu"), b | dict(ph=b["true"]), m, use) if much else None
        parts = net.loss(b, m, use, look)
        opt.zero()
        sum(a * p for a, p in zip((*net.weights, much), parts)).backward()
        g = {k: p.grad.clone() for k, p in net.named_parameters()}
        size = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ema = {k: v.lerp(p.detach(), 0.1) for (k, v), p in zip(ema.items(), net.parameters())}
        s, g_, parts_, size_ = step(s, x)
        memory = ledger.read(opt.state())
        moved = {k: p.detach() - np.asarray(first[k]) for k, p in net.named_parameters()}
        off = dict(loss=near(dict(enumerate(parts_)), dict(enumerate([p.detach() for p in parts]))),
                   size=abs(float(size_) / float(size) - 1), gradients=near(g_, g),
                   moved=near({k: np.asarray(s["net"][k]) - np.asarray(first[k]) for k in first}, moved),
                   mean=near(s["ema"], ema), **{k: near(s[k], memory[k]) for k in ("buf", "m", "v")})
        print({k: f"{v:.1e}" for k, v in off.items()})
        assert float(parts[-1]) > 0 and int(s["n"]) == memory["n"]
        assert max(off.values()) < 5e-4


def test_a_lesson_in_half_precision_and_a_file_for_both() -> None:
    """What the TPU does as a whole: it learns, and what it has learnt goes on in PyTorch and comes back."""
    net, (_, x, dice) = voice(), lesson()
    learner = tpu.Learner(net, net.state_dict(), None, 0.0)
    y = learner.move(x)
    paper = y | dict(t=jax.nn.sigmoid(dice["z"].numpy()), x0=dice["x0"].numpy())
    before = learner.mark(paper)[0]
    one = [float(learner.step(y, 1e-3, 0.5)[0][0]) for _ in range(12)]
    assert len(set(one)) == 12 and learner.mark(paper)[0] < before  # new noise every time, and it learns
    own, ema, memory = learner.state()
    ledger, opt = Ledger(net), Muon(net, 1e-3)
    opt.restore(ledger.write(memory, 1e-3))
    net.load_state_dict(own)
    again = tpu.Learner(net, ema, None, 0.0)
    again.recall(ledger.read(opt.state()))
    for a, b in zip(jax.tree.leaves(learner.s), jax.tree.leaves(again.s), strict=True):
        assert np.array_equal(a, b)

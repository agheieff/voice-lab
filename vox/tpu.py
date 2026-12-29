"""The voice once more, in JAX, to learn on a TPU: what that needs of voice.py, nets.py, reader.py and muon.py.

Those stay the definition; tests/test_tpu.py holds this against them. Weights are a flat dict with the names they have
in PyTorch, so every file serves both.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import Array, lax, random

from . import phones, reader
from .feed import unpack
from .timbre import VOWEL
from .voice import EARLY, N_TECH, SOON, STRETCH, Shape, Voice, thirds

INNER = re.compile(r"(enc|dec)\.\d+\.(qkv|out|up|down)\.weight")  # what Muon trains
MADE = np.array(phones.VECTORS, np.float32)
SAME = reader.alike("cpu").numpy()
MUTE = np.array([phones.ID[phones.SIL], phones.ID[phones.BREATH]])
Tree = dict[str, Array]
TOGETHER = 2  # rows whose attention is worked out at once


def sinusoid(t: Array, dim: int, scale: float = 1000.0) -> Array:
    a = t[..., None] * scale * np.exp(-math.log(10000) * np.arange(dim // 2, dtype=np.float32) / (dim // 2))
    return jnp.concatenate((jnp.cos(a), jnp.sin(a)), -1)


def turn(x: Array) -> Array:
    """nets.rope for one of the two; x (B, T, heads, dim)."""
    t, d = x.shape[1], x.shape[3]
    a = np.arange(t, dtype=np.float32)[:, None, None] * 10000 ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    c, s = jnp.cos(a).astype(x.dtype), jnp.sin(a).astype(x.dtype)
    u, v = jnp.split(x, 2, -1)
    return jnp.concatenate((u * c - v * s, u * s + v * c), -1)


def drop(x: Array, p: float, key: Array | None) -> Array:
    if key is None:
        return x
    return jnp.where(random.bits(key, x.shape, "uint16") >= round(p * 2**16), x / (1 - p), 0)


class Net:
    """One pass: weights by name, and chance for what is left out on the way (without a key nothing is)."""

    def __init__(self, p: Tree, heads: int, key: Array | None = None, half: type = jnp.bfloat16) -> None:
        self.p, self.heads, self.key, self.half = p, heads, key, half

    def chance(self) -> Array | None:
        if self.key is None:
            return None
        self.key, k = random.split(self.key)
        return k

    def lin(self, name: str, x: Array) -> Array:
        """In half precision whatever comes in, as torch.autocast has it."""
        y = x.astype(self.half) @ self.p[f"{name}.weight"].astype(self.half).T
        return y + self.p[f"{name}.bias"].astype(self.half) if f"{name}.bias" in self.p else y

    def norm(self, name: str, x: Array) -> Array:
        y = x.astype(jnp.float32)
        y = y * lax.rsqrt(jnp.square(y).mean(-1, keepdims=True) + np.finfo(np.float32).eps)
        return (y * self.p[f"{name}.weight"]).astype(x.dtype)

    def attend(self, name: str, x: Array, p: float) -> Array:
        b, t, d = x.shape
        q, k, v = jnp.moveaxis(self.lin(f"{name}.qkv", x).reshape(b, t, 3, self.heads, -1), 2, 0)
        q, k = turn(self.norm(f"{name}.qn", q)), turn(self.norm(f"{name}.kn", k))
        key = self.chance()

        @jax.checkpoint
        def row(x: tuple) -> Array:
            q, k, v, key = x
            a = jnp.einsum("qhe,khe->hqk", q, k, preferred_element_type=jnp.float32) / math.sqrt(q.shape[-1])
            return jnp.einsum("hqk,khe->qhe", drop(jax.nn.softmax(a).astype(self.half), p, key), v)

        # A few rows at a time, and once more on the way back. So the weights of every frame for every other, by far the
        # largest thing here, stay in the fast memory of the chip: 38 ms a step instead of 62
        y = lax.map(row, (q, k, v, None if key is None else random.split(key, b)), batch_size=TOGETHER)
        return self.lin(f"{name}.out", y.reshape(b, t, d))

    def feed(self, name: str, x: Array, p: float) -> Array:
        a, g = jnp.split(self.lin(f"{name}.up", x), 2, -1)
        return self.lin(f"{name}.down", drop(a * jax.nn.silu(g), p, self.chance()))

    def block(self, name: str, x: Array, c: Array | None = None, p: float = 0.05) -> Array:
        if c is None:
            x = x + self.attend(name, self.norm(f"{name}.n1", x), p)
            return x + self.feed(name, self.norm(f"{name}.n2", x), p)
        s1, k1, g1, s2, k2, g2 = jnp.split(self.lin(f"{name}.mod", jax.nn.silu(c)), 6, -1)
        x = x + g1 * self.attend(name, self.norm(f"{name}.n1", x) * (1 + k1) + s1, p)
        return x + g2 * self.feed(name, self.norm(f"{name}.n2", x) * (1 + k2) + s2, p)


class Twin(Net):
    """voice.Voice, as far as it is needed to learn. A batch says everything, see feed.pack()."""

    def __init__(self, p: Tree, shape: Shape, key: Array | None = None, half: type = jnp.bfloat16) -> None:
        super().__init__(p, shape.heads, key, half)
        self.shape = shape

    def phone(self) -> Array:
        own = self.p["ctx.phone.own.weight"]
        if (key := self.chance()) is not None:
            own = own * (random.uniform(key, (len(own), 1)) > 0.05)
        return own + self.lin("ctx.phone.made", MADE)

    def frames(self, b: Tree) -> Array:
        x = sum(self.lin(f"ctx.roles.{i}", self.phone())[b[k]] for i, k in enumerate(("ph", "ph_prev", "ph_next")))
        c = b["clear"].astype(jnp.float32)
        k = (c > 0).astype(jnp.float32)
        x = x + self.lin("ctx.clear", jnp.stack(((c / 128 - 1) * k, k), -1))
        s, u = b["since"], b["until"]
        at = jnp.stack((jnp.log1p(s) / 4, jnp.log1p(u) / 4, s / (s + u), jnp.exp(-s / 3), jnp.exp(-u / 3),
                        jnp.exp(-s / 12), jnp.exp(-u / 12)), -1)
        return x + self.lin("ctx.place.2", jax.nn.silu(self.lin("ctx.place.0", at)))

    def bits(self, b: Tree) -> Array:
        k = b["know_tech"][:, None, None]
        t = b["tech"][..., None] >> np.arange(N_TECH, dtype=np.uint8) & 1
        yes, no = b["bel"][..., None] == 1, b["bel"][..., None] == 0
        return jnp.concatenate((t * k, yes * k, no * k, jnp.broadcast_to(k, yes.shape)), -1)

    def fold(self, x: Array) -> Array:
        return x.reshape(len(x), -1, self.shape.fold * x.shape[-1])

    def listen(self, b: Tree) -> tuple[Array, Array]:
        p, told = self.p, b["told"][:, None, None]
        singer = p["ctx.singer.weight"]
        who = singer[b["singer"]] * told + singer[-1] * (1 - told) + p["air.weight"][b["air"].astype(int)][:, None]
        if self.shape.hues:
            k = b["know_facts"] * told
            who = who + self.lin("facts.2", jax.nn.silu(self.lin("facts.0", jnp.concatenate((b["facts"] * k, k), -1))))
        k = b["know_words"][..., None]
        x = self.frames(b) * k + p["blank"] * (1 - k)
        x = x + p["ctx.lang.weight"][b["lang"]] + self.lin("ctx.tech", self.bits(b))
        k = b["known"].astype(jnp.float32) * told
        k = k if self.shape.holes else k.min(-1, keepdims=True)
        q = jnp.concatenate(((b["heard"] - p["mean"]) / p["std"] * k, k), -1)
        x = x + self.lin("heard", q)
        x = x * told + p["blank"] * (1 - told) + who
        if self.shape.hues:
            k = b["know_hue"].astype(jnp.float32)
            hue = jnp.concatenate((b["hue"].astype(jnp.float32) / 6 * k, k), -1)
            x = x + self.lin("hue", hue)
        x = x + self.lin("pitch", sinusoid(jnp.log2(b["f0"] / 220), 64, 24.0))
        kl, kn = b["know_loud"], b["know_noise"]
        x = x + self.lin("dyn", jnp.stack(
            ((b["loud"] + 25) / 12 * kl, kl, (b["noise"] - b["loud"] + 18) / 8 * kn, kn), -1))
        x = self.lin("fold", self.fold(x + self.lin("shift", b["shift"][:, None, None] / 4)))
        for i in range(self.shape.enc):
            x = self.block(f"enc.{i}", x)
        x = self.norm("enc_norm", x) + self.lin("again", self.fold(q))
        return x + self.lin("tint", self.fold(hue)) if self.shape.hues else x, who

    def velocity(self, xt: Array, t: Array, h: Array, who: Array) -> Array:
        c = self.lin("time.2", jax.nn.silu(self.lin("time.0", sinusoid(t, 256))))[:, None]
        c = c + who.mean(1, keepdims=True)
        x = self.lin("inp", self.fold(xt)) + h
        for i in range(self.shape.dec):
            x = self.block(f"dec.{i}", x, c)
        return self.lin("head", self.norm("norm", x)).reshape(xt.shape).astype(jnp.float32)

    def guess(self, h: Array) -> Array:
        return self.lin("rough", h).reshape(len(h), self.shape.fold * h.shape[1], -1).astype(jnp.float32)

    def loss(self, b: Tree, m: Array, use: Array, t: Array, x0: Array, look: Callable | None = None) -> list[Array]:
        """The time t and the noise x0 are given; use (B, T, bands)."""
        still = self.p["mean"] + (b["wash"].astype(jnp.float32) if self.shape.wash else 0)
        x1, s, k = (m - still) / self.p["std"], t[:, None, None], use / (use.sum() + 1e-6)
        h, who = self.listen(b)
        v = self.velocity(s * x1 + (1 - s) * x0, t, h, who)
        e = v - (x1 - x0)
        out = [(jnp.square(e) * k).sum(), (jnp.abs(self.guess(h) - x1) * k).sum()]
        if self.shape.wash:
            out.append(broad(e * (k > 0), jnp.asarray(VOWEL)[b["true"]] & (k.max(-1) > 0)))
        if look:
            out.append(look(jnp.where(k > 0, s * x1 + (1 - s) * (x0 + v), x1) * self.p["std"] + still, t))
        return out


def broad(e: Array, on: Array) -> Array:
    """voice.broad()"""
    on = on.astype(jnp.float32).reshape(len(on), -1, STRETCH)
    many = on.sum(2)
    y = (e.reshape(*on.shape, -1) * on[..., None]).sum(2) / (many + 1)[..., None]
    return (jnp.square(y @ thirds().numpy()).mean(-1) * many).sum() / (many.sum() + 1e-6)


def read(eye: Net, m: Array, f0: Array) -> Array:
    """reader.Reader."""
    m = (m - lax.stop_gradient(m.max((1, 2), keepdims=True)) + 5) / 2.5
    edge = jnp.zeros_like(m[:, :1])
    on = (f0 > 0)[..., None]
    x = eye.lin("inp", jnp.concatenate((
        jnp.concatenate((edge, m[:, :-1]), 1), m, jnp.concatenate((m[:, 1:], edge), 1), on,
        sinusoid(jnp.log2(jnp.maximum(f0, 40) / 220), 64, 24.0) * on), -1))
    for i in range(sum(k.endswith(".n1.weight") for k in eye.p)):
        x = eye.block(f"blocks.{i}", x)
    return jax.nn.log_softmax(eye.lin("head", eye.norm("norm", x)).astype(jnp.float32))


def slips(eye: Net, ph: Array, f0: Array, real: Array, use: Array) -> Callable[[Array, Array], Array]:
    """reader.slips()."""
    def share(m: Array) -> Array:
        return jax.nn.logsumexp(jnp.where(jnp.asarray(SAME)[ph], read(eye, m, f0), -1e9), -1)

    want = jnp.maximum(share(real), -3)
    w = use.mean(-1) * ~jnp.isin(ph, MUTE)

    def look(m: Array, t: Array) -> Array:
        late = jnp.clip((t - 0.3) / 0.4, 0, 1)[:, None] * w
        lack = jnp.minimum(jax.nn.relu(want - share(m) - 0.3), 4)
        return (lack * late).sum() / (late.sum() + 1e-6)

    return look


def orthogonal(g: Array, steps: int = 5, half: type = jnp.bfloat16) -> Array:
    """muon.orthogonal()."""
    tall, x = g.shape[1] > g.shape[2], g.astype(half)
    x = x.mT if tall else x
    x = x / (jnp.sqrt(jnp.square(x.astype(jnp.float32)).sum((1, 2), keepdims=True)) + 1e-7).astype(half)
    for _ in range(steps):
        y = x @ x.mT
        z = y @ x
        x = 3.4445 * x - 4.7750 * z + 2.0315 * (y @ z)
    return (x.mT if tall else x).astype(jnp.float32)


def learn(s: dict, g: Tree, lr: Array, keep: Array, decay: float = 0.05, half: type = jnp.bfloat16
          ) -> tuple[dict, Array]:
    """A step of muon.Muon with gradients cut to a length of 1, and of the running mean. s: net, ema, buf, m, v, n."""
    size = jnp.sqrt(sum(jnp.square(w).sum() for w in g.values()))
    g = {k: w * jnp.minimum(1 / (size + 1e-6), 1) for k, w in g.items()}
    n = s["n"] + 1
    m = {k: 0.9 * w + 0.1 * g[k] for k, w in s["m"].items()}
    v = {k: 0.98 * w + 0.02 * jnp.square(g[k]) for k, w in s["v"].items()}
    buf = {k: 0.95 * w + g[k] for k, w in s["buf"].items()}
    net = {k: w * (1 - lr * decay * (w.ndim > 1)) for k, w in s["net"].items()}
    for k in m:
        net[k] -= lr / (1 - 0.9 ** n) * m[k] / (jnp.sqrt(v[k] / (1 - 0.98 ** n)) + 1e-8)
    for shape in {w.shape: 0 for w in buf.values()}:
        ks = [k for k in buf if buf[k].shape == shape]
        for k, u in zip(ks, orthogonal(jnp.stack([g[k] + 0.95 * buf[k] for k in ks]), half=half)):
            net[k] -= lr * 0.2 * max(shape) ** 0.5 * u
    ema = {k: w + (1 - keep) * (net[k] - w) for k, w in s["ema"].items()}
    return dict(net=net, ema=ema, buf=buf, m=m, v=v, n=n), size


def put(d: dict[str, torch.Tensor]) -> Tree:
    return {k: jnp.array(v.detach().cpu().numpy()) for k, v in d.items()}


def home(d: Tree) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.array(v)) for k, v in d.items()}


class Learner:
    """Everything that changes while the voice learns, on the TPU."""

    def __init__(self, net: Voice, ema: dict, eye: reader.Reader | None, much: float) -> None:
        own = [k for k, _ in net.named_parameters()]
        self.still = {k: v for k, v in net.state_dict().items() if k not in own}
        self.fixed = put(self.still), put(eye.state_dict()) if eye else {}
        w, shape = put(net.state_dict()), net.shape
        self.s = dict(
            net={k: w[k] for k in own}, ema=put({k: ema[k] for k in own}), n=jnp.zeros((), int),
            buf={k: jnp.zeros_like(w[k]) for k in own if INNER.fullmatch(k)},
            **{q: {k: jnp.zeros_like(w[k]) for k in own if not INNER.fullmatch(k)} for q in ("m", "v")})

        def step(s: dict, fixed: tuple, x: Tree, lr: Array, keep: Array, key: Array) -> tuple[dict, Array, Array]:
            still, ear = fixed
            b, m, use = unpack(x | dict(much=x["much"].astype(jnp.float32)))
            key, *k = random.split(random.fold_in(key, s["n"]), 4)
            flat = random.uniform(k[0], len(m))
            t = jnp.where(flat < 0.15, flat / 0.15, jax.nn.sigmoid(random.normal(k[1], len(m))))
            t = jnp.where(flat > 1 - EARLY, (1 - flat) / EARLY * SOON, t) if shape.wash else t
            look = slips(Net(ear, 5), b["true"], b["f0"], m, use) if much else None

            def total(w: Tree) -> tuple[Array, Array]:
                parts = Twin(w | still, shape, key).loss(b, m, use, t, random.normal(k[2], m.shape), look)
                return sum(a * p for a, p in zip((*net.weights, much), parts)), jnp.stack(parts)

            g, parts = jax.grad(total, has_aux=True)(s["net"])
            s, size = learn(s, g, lr, keep)
            return s, parts, size

        def ask(w: Tree, fixed: tuple, x: Tree) -> Array:
            b, m, use = unpack(x | dict(much=x["much"].astype(jnp.float32)))
            return jnp.stack(Twin(w | fixed[0], shape).loss(b, m, use, x["t"], x["x0"]))

        self._step, self._ask = jax.jit(step, donate_argnums=0), jax.jit(ask)
        self.key = random.key(int(time.time()), impl="rbg")

    def move(self, x: dict[str, np.ndarray]) -> Tree:
        """Back when all of it has been read: the arrays may be written again."""
        return jax.block_until_ready(jax.device_put(x, may_alias=False))

    def step(self, x: Tree, lr: float, keep: float) -> tuple[Array, Array]:
        """Learns from one batch; gives flow, rough and slips, and the size of the gradient, still on the TPU."""
        self.s, parts, size = self._step(self.s, self.fixed, x, lr, keep, self.key)
        return parts, size

    def mark(self, x: Tree) -> np.ndarray:
        """The parts of the loss of the running mean on one paper of the exam."""
        return np.asarray(self._ask(self.s["ema"], self.fixed, x))

    def state(self) -> tuple[dict, dict, dict]:
        """The weights, their running mean, and Muon's memory by the names of the weights."""
        s = self.s
        return home(s["net"]) | self.still, home(s["ema"]) | self.still, dict(
            {k: home(s[k]) for k in ("buf", "m", "v")}, n=int(s["n"]))

    def recall(self, past: dict) -> None:
        self.s |= {k: put(past[k]) for k in ("buf", "m", "v")} | dict(n=jnp.array(past["n"]))

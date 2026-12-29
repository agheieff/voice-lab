"""Teach the voice on a TPU. Resumable, there or with vox.train_voice on a graphics card: the files are the same.

    python -m vox.train_tpu NAME --sets it de fr es en ru ja ko zh vs m4 --steps 100000 --start voice2 --reader 0.1

What it learns from is made by train_voice.prepare() on the processors of the machine (feed.py), so that there is one
definition of it. Learning is tpu.py. colab/README.md tells how to get such a machine and all that it needs.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import threading
import time
from collections import deque
from dataclasses import asdict
from queue import Queue

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"  # nothing may touch the TPU before the feed has forked
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .audio import mel  # noqa: E402
from .feed import Feed, pack  # noqa: E402
from .hue import HUES, NAMES, Palette  # noqa: E402
from .muon import Muon  # noqa: E402
from .paths import MODELS, need  # noqa: E402
from .reader import Reader  # noqa: E402
from .train_voice import SIZE, begun, exam, keep, plan, saying  # noqa: E402
from .voice import Shape, Voice  # noqa: E402


class Ledger:
    """Where Muon keeps what it remembers of every weight, so that a file can be read and written by name."""

    def __init__(self, net: Voice) -> None:
        self.opt = Muon(net, 0.0)
        name = {id(p): k for k, p in net.named_parameters()}
        self.mat = [name[id(p)] for p in self.opt.mat]
        self.rest = [name[id(p)] for g in self.opt.adam.param_groups for p in g["params"]]

    def read(self, s: dict) -> dict:
        a = s["adam"]["state"]
        return dict(buf=dict(zip(self.mat, s["buf"])), m={k: a[i]["exp_avg"] for i, k in enumerate(self.rest)},
                    v={k: a[i]["exp_avg_sq"] for i, k in enumerate(self.rest)}, n=int(a[0]["step"]))

    def write(self, s: dict, lr: float) -> dict:
        self.opt.set_lr(lr)
        d = self.opt.state()
        d["adam"]["state"] = {i: dict(step=torch.tensor(float(s["n"])), exp_avg=s["m"][k], exp_avg_sq=s["v"][k])
                              for i, k in enumerate(self.rest)}
        return d | dict(buf=[s["buf"][k] for k in self.mat])


def load(name: str) -> dict:
    return torch.load(need(MODELS / f"{name}.pt"), weights_only=True, map_location="cpu")


def noise(papers: dict[str, list[tuple]]) -> dict[str, list[tuple]]:
    """The exam as arrays, with times and noise that are the same every time and on every machine. They are also the
    same for all kinds of papers: how hard a paper is depends more on them than on what is asked."""
    out = {}
    for name, ps in papers.items():
        dice, out[name] = torch.Generator().manual_seed(0), []
        for b, m, use in ps:
            t = torch.sigmoid(torch.randn(len(m), generator=dice))
            flat = torch.rand(len(m), generator=dice)
            out[name].append((pack(b, m, use), torch.where(flat < 0.15, flat / 0.15, t).numpy(),
                              torch.randn(m.shape, generator=dice).numpy()))
    return out


def ahead(feed: Feed, move, most: int = 2):
    """Batches on their way to the TPU while it learns from the one before. Gives the batch and how long it was
    waited for."""
    q: Queue = Queue(most)

    def work() -> None:
        try:
            while True:
                i, x = feed.next()
                y = move(x)
                feed.give(i)
                q.put(y)
        except Exception as e:  # the program that learns has to hear of it
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        t = time.time()
        x = q.get()
        if isinstance(x, Exception):
            raise x
        yield x, time.time() - t


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--steps", type=int, required=True)
    a.add_argument("--batch", type=int, default=20)
    a.add_argument("--lr", type=float, default=4e-4)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--start", default="", help="begin with the weights of this voice")
    a.add_argument("--keep", nargs="*", default=[], help="singers never to learn from")
    a.add_argument("--reader", type=float, default=0.0, help="weight of the reader's verdict on the sounds")
    a.add_argument("--new", nargs="*", default=[], help="singers who get half of the time")
    a.add_argument("--dim", type=int, default=512, help="numbers a frame. With --resume this and the next four are "
                                                        "ignored: the voice keeps its shape")
    a.add_argument("--heads", type=int, default=8)
    a.add_argument("--enc", type=int, default=4)
    a.add_argument("--dec", type=int, default=10)
    a.add_argument("--whole", action="store_true", help="what is heard is known by frames, not by bands (voice2)")
    a.add_argument("--cards", default="", help="tell it these cards of the singers (vox.hue) instead of their names")
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a.add_argument("--save", type=float, default=10, help="minutes between two files")
    a.add_argument("--stop", type=int, default=0, help="end after so many steps, although more are planned")
    o = a.parse_args()
    tl, held, weight = plan(o)
    n = len(tl.singers)
    shape = begun(o, tl.singers)
    cards = Palette.load(o.cards).of(tl.singers, o.keep) if o.cards else None
    feed = Feed(tl, held, weight, o.batch, o.workers, int(time.time()), cards)
    papers = exam(tl, held, [tl.singers.index(s) for s in o.keep], device="cpu", cards=cards)
    if o.keep:  # two thirds of that is by singers it never meets; so also some by those it knows by name
        mine = held - {c["id"] for c in tl.clips if c["singer"] in o.keep}
        papers["known"] = exam(tl, mine, [], rows=20, device="cpu", cards=cards)["plain"]
    papers = noise(papers)

    net = Voice(shape or Shape(n, o.dim, o.heads, o.enc, o.dec, holes=not o.whole, hues=HUES if cards else 0,
                               facts=len(NAMES) if cards else 0, wash=bool(cards), even=bool(cards)))
    i0, spent, past = 0, 0.0, None
    ledger = Ledger(net)
    if o.resume:
        d = load(f"{o.name}.train")
        net.load_state_dict(d["net"])
        ema, past, i0, spent = d["ema"], ledger.read(d["opt"]), d["step"], d["spent"]
    else:
        if o.start:
            d = load(o.start)
            net.adopt(d["net"], d["singers"], tl.singers)
        else:
            rng = np.random.default_rng(0)
            at = [tl.clips[k]["at"] for k in rng.integers(0, len(tl.clips) - 50, 400)]
            ms = torch.cat([mel(tl.window([k], SIZE, ())["wave"].float() / 32768) for k in at]).flatten(0, 1)
            net.mean.copy_(ms.mean(0))
            net.std.copy_(ms.std(0))
        ema = {k: v.clone() for k, v in net.state_dict().items()}
    eye = None
    if o.reader:
        eye = Reader().eval().requires_grad_(False)
        eye.load_state_dict(load("reader")["net"])
    from .tpu import Learner  # only now: JAX must not be there when the feed forks
    learner = Learner(net, ema, eye, o.reader)
    if past:
        learner.recall(past)
    papers = {k: [learner.move(x | dict(t=t, x0=x0)) for x, t, x0 in v] for k, v in papers.items()}
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, {tl.n / 86.13 / 3600:.1f} h, "
          f"{n} singers, {o.workers} processes prepare", flush=True)

    about = dict(singers=tl.singers, sets=o.sets, held=sorted(held), cards=o.cards)
    t0, last, saved, waited, run = time.time(), time.time(), time.time(), 0.0, None
    best, i, told = math.inf, i0, i0
    batches, seen = ahead(feed, learner.move), deque()

    def write(whole: bool, name: str = o.name) -> None:
        net_, ema_, opt = learner.state()
        keep(dict(shape=asdict(net.shape), net=ema_, **about, step=i), MODELS / f"{name}.pt")
        if whole:
            keep(dict(net=net_, ema=ema_, opt=ledger.write(opt, o.lr), step=i, spent=spent + time.time() - t0),
                 MODELS / f"{name}.train.pt")

    def marks() -> float:
        got = {k: sum(learner.mark(x) for x in v) / len(v) for k, v in papers.items() if v}
        print(f"{i} held-out " + " ".join(f"{k} " + "/".join(f"{q:.4f}" for q in (v[0], *v[2:])) for k, v in got.items(
              )), flush=True)  # behind the stroke in broad strokes
        return sum(v[0] for v in got.values())

    halt: list[int] = []
    signal.signal(signal.SIGTERM, lambda sign, _: halt.append(sign))  # whoever stops it finds its last file
    while i < (o.stop or o.steps) and not halt:
        rise = min(1, (i + 1) / min(1000, max(1, o.steps // 8)))
        lr = o.lr * rise * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * i / o.steps)))
        x, w = next(batches)
        waited += w
        parts, size = learner.step(x, lr, min(0.9997, (i + 1) / (i + 20)))
        seen.append((i, parts, size))
        if i % 20 == 0:
            while len(seen) > 1 or i % 500 == 0 and seen:  # the last one is not waited for
                k, parts, size = seen.popleft()
                if k % 20 == 0:
                    q = [float(v) for v in parts]
                    if not all(map(math.isfinite, q)):
                        raise SystemExit(f"step {k}: {q}")
                    run = q if run is None else [0.95 * r + 0.05 * v for r, v in zip(run, q)]
        if i % 500 == 0:
            now, k = time.time(), max(1, i - told)
            print(f"{i} {saying(run, cards, o.reader)} |g| {float(size):.2f} lr {lr:.1e} "
                  f"{(spent + now - t0) / 3600:.2f}h {(now - last) / k * 1000:.0f} ms/step, {waited / k * 1000:.0f} of "
                  f"them waiting, {feed.ready()} batches ready", flush=True)
            if i % 2500 == 0:
                score = marks()
                if i >= 20000 and score < best:
                    best = score
                    write(False, f"{o.name}.best")
            last, told, waited = time.time(), i, 0.0
        i += 1
        if time.time() - saved > 60 * o.save:
            write(True)
            saved = time.time()
    write(True)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if not halt:
        marks()
    feed.close()
    print("stopped at" if halt else "done", i, flush=True)


if __name__ == "__main__":
    main()

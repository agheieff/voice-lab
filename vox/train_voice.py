"""Teach the voice. Resumable.

    python -m vox.train_voice NAME --hours 6 --sets it de fr es en ...
"""

from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import torch

from . import polite
from .audio import NFFT, WINDOWS, mel
from .data import LANGS, Timeline
from .muon import Muon
from .paths import MODELS
from .voice import Shape, Voice, save

SIZE = 768
KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "f0", "loud", "noise", "tech", "singer",
        "lang", "bel", "ok")
CLASSICAL = {"IT-Bass-1": 2.5, "IT-Bass-2": 2.5, "IT-Soprano-1": 3.0, "DE-Tenor-1": 2.0,
             "DE-Soprano-1": 2.0, "FR-Tenor-1": 2.0, "ZH-Alto-1": 0.6, "ZH-Tenor-1": 0.6}


def prepare(b: dict, rng: np.random.Generator, singers: int, shifted: float = 0.5
            ) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Augment a batch: other body sizes, and facts withheld so the voice can do without them."""
    n = len(b["ph"])
    w = b["wave"].float() / 32768
    k = int(n * shifted) // 4 * 4
    sizes = [NFFT] * (n - k) + [int(s) for s in rng.choice(WINDOWS, k // 4) for _ in range(4)]
    shift = torch.tensor([12 * math.log2(s / NFFT) for s in sizes], device=w.device)
    parts, i = [], 0
    while i < n:
        j = i
        while j < n and sizes[j] == sizes[i]:
            j += 1
        parts.append(mel(w[i:j], 12 * math.log2(sizes[i] / NFFT)))
        i = j
    m = torch.cat(parts)

    def known(p: float) -> torch.Tensor:
        return (torch.rand(n, device=w.device) < p).float()

    b = b | dict(shift=shift, f0=b["f0"] * 2 ** (shift[:, None] / 12), loud=b["loud"].float(),
                 noise=b["noise"].float(), know_loud=known(0.75), know_noise=known(0.6),
                 know_tech=known(0.85), told=known(0.9))
    hide = torch.rand(n, 1, device=w.device)
    b["lang"] = torch.where(hide < 0.35, len(LANGS), b["lang"].long())
    b["singer"] = torch.where(torch.rand(n, 1, device=w.device) < 0.04, singers,
                              b["singer"].long())
    return b, m, (b["ok"] > 0) & b["use"]


def exam(tl: Timeline, held: set[str], singers: int, rows: int = 48) -> list[tuple]:
    """Fixed windows of clips the voice never learns from, with everything known."""
    c = [c for c in tl.clips if c["id"] in held and c["n"] > SIZE * 0.6
         and c["at"] + SIZE <= tl.end(c)]
    c = [c[i] for i in np.linspace(0, len(c) - 1, min(rows, len(c))).astype(int)]
    out = []
    for i in range(0, len(c), 16):
        part = c[i:i + 16]
        b = {k: v.cuda() for k, v in tl.window([x["at"] for x in part], SIZE, KEYS).items()}
        inside = torch.arange(SIZE, device="cuda")[None] < torch.tensor([x["n"] for x in part],
                                                                       device="cuda")[:, None]
        m = mel(b.pop("wave").float() / 32768)
        b |= dict(loud=b["loud"].float(), noise=b["noise"].float(),
                  shift=torch.zeros(len(part), device="cuda"))
        out.append((b, m, (b["ok"] > 0) & inside))
    return out


@torch.no_grad()
def mark(net: Voice, papers: list[tuple]) -> float:
    """Loss on the exam with the same noise every time."""
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(0)
    total = 0.0
    with torch.autocast("cuda", torch.bfloat16):
        for b, m, use in papers:
            total += net.loss(b, m, use)[0].item()
    torch.set_rng_state(state[0]), torch.cuda.set_rng_state(state[1])
    return total / len(papers)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--hours", type=float, default=6)
    a.add_argument("--steps", type=int, default=0)
    a.add_argument("--batch", type=int, default=24)
    a.add_argument("--lr", type=float, default=4e-4)
    a.add_argument("--resume", action="store_true")
    o = a.parse_args()
    polite.claim()
    torch.backends.cuda.matmul.allow_tf32 = True
    tl = Timeline(o.sets)
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 150 == 7}
    net = Voice(Shape(len(tl.singers))).cuda()
    rng = np.random.default_rng(int(time.time()))
    feed = tl.batches(SIZE, o.batch, int(time.time()), KEYS, weight=CLASSICAL, held=held)
    opt = Muon(net, o.lr)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    for block in (*net.enc, *net.dec):
        block.compile()
    path, i0, spent = MODELS / f"{o.name}.pt", 0, 0.0
    if o.resume and path.exists():
        d = torch.load(MODELS / f"{o.name}.train.pt", weights_only=True)
        net.load_state_dict(d["net"])
        ema.load_state_dict(d["ema"])
        opt.restore(d["opt"])
        i0, spent = d["step"], d["spent"]
    else:
        ms = torch.cat([mel(next(feed)["wave"].float() / 32768) for _ in range(20)]).flatten(0, 1)
        net.mean.copy_(ms.mean(0))
        net.std.copy_(ms.std(0))
        ema.mean.copy_(net.mean)
        ema.std.copy_(net.std)
    papers = exam(tl, held, len(tl.singers))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, {tl.n / 86.13 / 3600:.1f}"
          f" h, {len(tl.singers)} singers", flush=True)
    t0, last, total, run = time.time(), time.time(), o.hours * 3600, [0.0, 0.0]
    i, best = i0, math.inf

    def meta(step: int) -> dict:
        return dict(singers=tl.singers, sets=o.sets, step=step, held=sorted(held))

    while True:
        el = spent + time.time() - t0
        frac = i / o.steps if o.steps else el / total
        if frac >= 1:
            break
        lr = o.lr * min(1, (i + 1) / 1000) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.set_lr(lr)
        b, m, use = prepare(next(feed), rng, len(tl.singers))
        with torch.autocast("cuda", torch.bfloat16):
            flow, rough = net.loss(b, m, use)
            loss = flow + 0.3 * rough
        opt.zero()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            k = min(0.9997, (i + 1) / (i + 20))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - k)
        if i % 100 == 0:
            t0 += polite.wait()
        if i % 20 == 0:
            q = [flow.item(), rough.item()]
            run = q if i == i0 else [0.95 * r + 0.05 * x for r, x in zip(run, q)]
        if i % 500 == 0:
            now = time.time()
            print(f"{i} flow {run[0]:.4f} rough {run[1]:.4f} |g| {gn:.2f} lr {lr:.1e} "
                  f"{el / 3600:.2f}h {(now - last) / 500 * 1000:.0f} ms/step "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if i % 2500 == 0:
                score = mark(ema, papers)
                print(f"{i} held-out {score:.4f}", flush=True)
                if i >= 20000 and score < best:
                    best = score
                    save(MODELS / f"{o.name}.best.pt", net, ema.state_dict(), meta(i))
            last = time.time()
        if i % 5000 == 0 and i > i0 or frac + 2 / max(1, total) >= 1:
            save(path, net, ema.state_dict(), meta(i))
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state(), step=i,
                            spent=el), MODELS / f"{o.name}.train.pt")
            last = time.time()
        i += 1
    save(path, net, ema.state_dict(), meta(i))
    print("done", i)


if __name__ == "__main__":
    main()

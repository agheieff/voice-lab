"""Teach the voice. Resumable.

    python -m vox.train_voice NAME --hours 6 --sets it de fr es en ... [--start voice1]

Of every batch some rows are sung from nothing, by a singer named or unnamed. In the others part of the sound is
there already: something else by the same singer goes before, or only a gap is missing, or all of it is heard, but
through an old machine or in a church.
"""

from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import torch

from . import phones, polite, reader
from .audio import NFFT, WINDOWS, loudness, mel
from .data import LANGS, Timeline
from .muon import Muon
from .paths import MODELS, need
from .spoil import spoil
from .voice import Shape, Voice, save

SIZE = 1024
KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "clear", "f0", "loud", "noise", "tech", "tech_said", "singer",
        "lang", "bel", "ok")
CLASSICAL = {"IT-Bass-1": 2.5, "IT-Bass-2": 2.5, "IT-Soprano-1": 3.0, "DE-Tenor-1": 2.0,
             "DE-Soprano-1": 2.0, "FR-Tenor-1": 2.0, "ZH-Alto-1": 0.6, "ZH-Tenor-1": 0.6}
PAIRS, GAPS, CLEAN = 5, 4, 2  # rows of a batch, in this order; the rest is sung from nothing
VOWEL = torch.tensor([p in phones.SYLLABIC for p in phones.SYMBOLS])
REST = torch.tensor([p in (phones.SIL, phones.BREATH) for p in phones.SYMBOLS])


def gaps(rng: np.random.Generator, n: int, size: int) -> torch.Tensor:
    """1 where the sound is there, 0 in one or two gaps of a fifth of a second up to most of the row."""
    k = np.ones((n, size), np.float32)
    for row in k:
        for _ in range(1 + (rng.random() < 0.3)):
            m = int(np.exp(rng.uniform(np.log(16), np.log(0.85 * size))))
            a = int(rng.integers(0, size - m + 1))
            row[a:a + m] = 0
    return torch.from_numpy(k)


def inside(ph: torch.Tensor, since: torch.Tensor, until: torch.Tensor, a: torch.Tensor, b: torch.Tensor
           ) -> torch.Tensor:
    """Frames well inside a vowel: a after its beginning, b before its end."""
    return VOWEL.to(ph.device)[ph.long()] & (since >= a) & (until > b)


def prepare(b: dict, rng: np.random.Generator, singers: int, dice: torch.Generator
            ) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Augment a batch and withhold facts, so that the voice can do without them.

    Gives what the voice is told, the mel it should paint and how much every frame counts.
    """
    n, t = b["ph"].shape
    w = b["wave"].float() / 32768
    dev = w.device

    def rnd(*s: int) -> torch.Tensor:
        return torch.rand(s, device=dev, generator=dice)

    def known(p: float) -> torch.Tensor:
        return (rnd(n) < p).float()

    some = PAIRS + GAPS
    head = min(n, some + CLEAN)
    # other acoustics for what is heard, and in part of the rows for what is painted
    pick = np.r_[rng.permutation(some)[:4], np.arange(some, head)]
    both = torch.zeros(n, dtype=torch.bool, device=dev)
    both[pick[:4]] = torch.from_numpy(rng.random(4) < 0.6).to(dev)
    heard = w.clone()
    heard[pick] = spoil(w[pick], dice)
    w = torch.where(both[:, None], heard, w)
    # other bodies: half of the rows analysed with a longer or a shorter window
    k = n // 2 // 4 * 4
    sizes = np.r_[np.full(n - k, NFFT), np.repeat(rng.choice(WINDOWS, k // 4), 4)]
    order = rng.permutation(n)
    shift = torch.zeros(n, device=dev)
    m, h = (torch.empty((n, t, 128), device=dev) for _ in range(2))
    i = 0
    while i < n:
        j = i
        while j < n and sizes[j] == sizes[i]:
            j += 1
        rows, by = torch.from_numpy(order[i:j]).to(dev), 12 * math.log2(sizes[i] / NFFT)
        m[rows], h[rows], shift[rows] = mel(w[rows], by), mel(heard[rows], by), by
        i = j
    f0 = b["f0"] * 2 ** (shift[:, None] / 12)
    told = known(0.9)
    # who sings: hidden mostly where it can be heard, and with it that the body is another one
    name = torch.full((n,), 0.96, device=dev)
    name[:PAIRS], name[PAIRS:head] = 0.35, 0.5
    named = rnd(n) < name
    singer = torch.where(named[:, None], b["singer"].long(), singers)
    shift = torch.where(named | (torch.arange(n, device=dev) >= head), shift, 0.0)
    # what is there already
    there = torch.zeros((n, t), device=dev)
    there[:PAIRS] = (torch.arange(t, device=dev)[None] < b["cut"][:PAIRS, None]).float()
    there[PAIRS:some] = gaps(rng, GAPS, t).to(dev)
    alone = (torch.arange(n, device=dev) < PAIRS) & (b["cut"] == 0)  # no second piece was found
    there[alone] = gaps(rng, 1, t).to(dev)
    there[some:head] = 1
    # level and breath: everywhere, only inside the vowels, or not at all
    ph, since, until = b["ph"].long(), b["since"].float(), b["until"].float()
    how = rnd(n, 1)
    core = inside(ph, since, until, 5 * rnd(n, 1), 5 * rnd(n, 1))
    know = torch.where(how < 0.3, torch.ones_like(core), core & (how < 0.75)).float()
    loud = torch.where(both[:, None], loudness(w), b["loud"].float())
    air = known(0.75) * ~both
    # how plainly a sound is heard: for all, for the consonants, or left open
    c = b["clear"].long()
    how = rnd(n, 1)
    c = torch.where((how < 0.35) | (how < 0.75) & ~VOWEL.to(dev)[ph], c, 0)
    lang = torch.where(rnd(n, 1) < 0.35, len(LANGS), b["lang"].long())
    out = {k: b[k] for k in ("ph", "ph_prev", "ph_next", "tech", "bel")} | dict(
        since=since, until=until, clear=c, f0=f0, loud=loud, noise=b["noise"].float(), shift=shift, singer=singer,
        lang=lang, know_loud=know, know_noise=know * air[:, None],
        know_tech=known(0.85) * b["tech_said"][:, -1].float(), told=told, air=both.long(), known=there, heard=h)
    use = ((b["ok"] > 0) & b["use"]).float()
    use[:some] *= 1 - there[:some] * told[:some, None]  # what is given need not be painted
    use = use * (1 + 1.0 * ~(VOWEL.to(dev)[ph] | REST.to(dev)[ph]) - 0.5 * REST.to(dev)[ph])
    return out, m, use


def exam(tl: Timeline, held: set[str], strangers: list[int], rows: int = 40) -> dict[str, list[tuple]]:
    """Fixed windows of clips the voice never learns from: sung from nothing, and with a gap by nobody in particular.

    Strangers are singers it has never met: their names would mean nothing to it."""
    nobody = len(tl.singers)
    c = [c for c in tl.clips if c["id"] in held and c["n"] > SIZE * 0.5 and c["at"] + SIZE <= tl.end(c)]
    c = [c[i] for i in np.linspace(0, len(c) - 1, min(rows, len(c))).astype(int)]
    out: dict[str, list[tuple]] = dict(plain=[], gap=[])
    for i in range(0, len(c) // 10 * 10, 10):
        part = c[i:i + 10]
        b = {k: v.cuda() for k, v in tl.window([x["at"] for x in part], SIZE, KEYS).items()}
        end = torch.tensor([x["n"] for x in part], device="cuda")[:, None]
        within = torch.arange(SIZE, device="cuda")[None] < end
        m = mel(b.pop("wave").float() / 32768)
        core = inside(b["ph"], b["since"].float(), b["until"].float(), 2, 2).float()
        b["singer"] = b["singer"].long()
        b["singer"][torch.isin(b["singer"], torch.tensor(strangers, device="cuda", dtype=torch.long))] = nobody
        b |= dict(loud=b["loud"].float(), noise=b["noise"].float(), shift=torch.zeros(len(part), device="cuda"),
                  know_loud=core, know_noise=core, know_tech=b["tech_said"][:, 0].float(),
                  clear=torch.zeros_like(b["clear"]))
        use = ((b["ok"] > 0) & within).float()
        out["plain"].append((b, m, use))
        gap = (torch.arange(SIZE, device="cuda")[None] - end / 2).abs() < 80  # 1.9 s
        out["gap"].append((b | dict(singer=torch.full_like(b["singer"], nobody), known=(~gap).float(), heard=m),
                           m, use * gap))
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
    return total / max(1, len(papers))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--hours", type=float, default=6)
    a.add_argument("--steps", type=int, default=0)
    a.add_argument("--batch", type=int, default=20)
    a.add_argument("--lr", type=float, default=4e-4)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--start", default="", help="begin with the weights of this voice")
    a.add_argument("--keep", nargs="*", default=[], help="singers never to learn from")
    a.add_argument("--reader", type=float, default=0.0, help="weight of the reader's verdict on the sounds")
    a.add_argument("--new", nargs="*", default=[], help="singers who get half of the time")
    o = a.parse_args()
    polite.claim()
    torch.backends.cuda.matmul.allow_tf32 = True
    tl = Timeline(o.sets)
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 150 == 7 or c["singer"] in o.keep}
    net = Voice(Shape(len(tl.singers))).cuda()
    rng = np.random.default_rng(int(time.time()))
    weight = tl.half(o.new, CLASSICAL | tl.weight) if o.new else CLASSICAL | tl.weight
    feed = tl.batches(SIZE, o.batch, int(time.time()), KEYS, weight=weight, held=held, pairs=PAIRS)
    opt = Muon(net, o.lr)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    for block in (*net.enc, *net.dec):
        block.compile()
    path, i0, spent = MODELS / f"{o.name}.pt", 0, 0.0
    if o.resume and path.exists():
        d = torch.load(need(MODELS / f"{o.name}.train.pt", "resume"), weights_only=True)
        net.load_state_dict(d["net"])
        ema.load_state_dict(d["ema"])
        opt.restore(d["opt"])
        i0, spent = d["step"], d["spent"]
    elif o.start:
        d = torch.load(need(MODELS / f"{o.start}.pt", "train" if o.start == "voice1" else ""), weights_only=True)
        net.adopt(d["net"], d["singers"], tl.singers)
        ema.load_state_dict(net.state_dict())
    else:
        ms = torch.cat([mel(next(feed)["wave"].float() / 32768) for _ in range(20)]).flatten(0, 1)
        net.mean.copy_(ms.mean(0))
        net.std.copy_(ms.std(0))
        ema.mean.copy_(net.mean)
        ema.std.copy_(net.std)
    eye, same = (reader.load(), reader.alike()) if o.reader else (None, None)
    papers = exam(tl, held, [tl.singers.index(s) for s in o.keep])
    dice = torch.Generator("cuda").manual_seed(int(time.time()))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, {tl.n / 86.13 / 3600:.1f}"
          f" h, {len(tl.singers)} singers", flush=True)
    t0, last, total, run = time.time(), time.time(), o.hours * 3600, [0.0, 0.0, 0.0]
    i, best = i0, math.inf

    def meta(step: int) -> dict:
        return dict(singers=tl.singers, sets=o.sets, step=step, held=sorted(held))

    while True:
        el = spent + time.time() - t0
        frac = i / o.steps if o.steps else el / total
        if frac >= 1:
            break
        rise = min(1, (i + 1) / (min(1000, max(1, o.steps // 8)) if o.steps else 1000))
        lr = o.lr * rise * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.set_lr(lr)
        b, m, use = prepare(next(feed), rng, len(tl.singers), dice)
        with torch.autocast("cuda", torch.bfloat16):
            flow, rough, *slip = net.loss(b, m, use, eye and reader.slips(eye, same, b, m, use))
            loss = flow + 0.3 * rough + o.reader * sum(slip)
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
            q = [flow.item(), rough.item(), *(x.item() for x in slip)]
            run = q if i == i0 else [0.95 * r + 0.05 * x for r, x in zip(run, q)]
        if i % 500 == 0:
            now = time.time()
            slips = f"slips {run[2]:.4f} " if eye else ""
            print(f"{i} flow {run[0]:.4f} rough {run[1]:.4f} {slips}|g| {gn:.2f} lr {lr:.1e} "
                  f"{el / 3600:.2f}h {(now - last) / 500 * 1000:.0f} ms/step "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if i % 2500 == 0:
                marks = {k: mark(ema, v) for k, v in papers.items()}
                score = sum(marks.values())
                print(f"{i} held-out " + " ".join(f"{k} {v:.4f}" for k, v in marks.items()), flush=True)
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

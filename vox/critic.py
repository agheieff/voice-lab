"""Can a network tell the voice from the singer?

It gets pictures of the same 4.5 seconds, the recording and what the voice makes of the same sounds, pitch, level and
breath, learns from some hundred pairs which is which, and is asked about others. 50 of 100 right is guessing. What
lies 45 dB below the loudest around it cannot be heard and is left out; without that the critic goes by the treble.

Reported for every setting: how often the real one of any two gets the higher mark, how often the real one of a pair,
and which kinds of sound give the voice away most.

--gap: the voice sings only a word or two in the middle of the recording, told nobody's name. The critic sees what is
around it, knows where to look, and marks that place alone.

    python -m vox.critic voice2 [--gap] [--push 1 2.2] [--heat 0.9] [--steps 8] [--diction 0.7] [--n 440]
                         [--sets it de fr] [--device cpu]
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as fn

from . import hue, phones, voice
from .audio import MELS, mel
from .check import REST, VOWEL, carded, finished, frames
from .data import Timeline
from .paths import MODELS

SIZE, CROP, ROWS, ROUNDS = 384, 256, 24, 12


def kinds() -> dict[str, np.ndarray]:
    """Sounds by what they are, as masks over the inventory."""
    has = [{f for f, x in zip(phones.FEATURES, v) if x == 1} for v in phones.VECTORS]
    out = {"vowels": VOWEL, "rests": REST}
    for name, want in (("hums", {"nasal", "lateral", "trill", "tap"}), ("hisses", {"fricative"}), ("stops", {"shut"})):
        out[name] = np.array([bool(h & want) and "consonant" in h for h in has])
    stops = np.array([p + "|" in phones.ID for p in phones.SYMBOLS])
    return out | dict(stops=out["stops"] | stops, hisses=out["hisses"] & ~stops)


def audible(m: Tensor, near: float = 45, all_: float = 60) -> Tensor:
    """(B, T, bands) in nepers. Nothing lower than `near` dB below the loudest of the half second around."""
    top = m.amax(-1)
    around = fn.max_pool1d(top[:, None], 43, 1, 21)[:, 0]
    return torch.maximum(m, torch.maximum(around - near / 8.686, top.amax(1, keepdim=True) - all_ / 8.686)[..., None])


class Critic(nn.Module):
    """A mark for every frame, from the picture and the sounds that are meant."""

    def __init__(self, wide: int = 96) -> None:
        super().__init__()
        self.sound = nn.Embedding(len(phones.SYMBOLS), 24)
        self.inp = nn.Conv1d(MELS + 24, wide, 5, padding=2)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.GroupNorm(8, wide), nn.GELU(), nn.Conv1d(wide, wide, 5, padding=2 * r, dilation=r),
            nn.GroupNorm(8, wide), nn.GELU(), nn.Dropout(0.15), nn.Conv1d(wide, wide, 1)) for r in (1, 2, 4, 1, 2, 4))
        self.out = nn.Conv1d(wide, 1, 1)

    def forward(self, m: Tensor, ph: Tensor) -> Tensor:
        x = self.inp(torch.cat((m, self.sound(ph)), -1).mT)
        for b in self.blocks:
            x = x + b(x)
        return self.out(x)[:, 0]


def judge(real: Tensor, made: Tensor, ph: Tensor, asked: int, seed: int = 0, at: Tensor | None = None
          ) -> tuple[Tensor, Tensor]:
    """Marks for the first `asked` pairs, after learning from the others. Pictures are (B, T, bands), `ph` (B, T);
    `at`, also (B, T), is 1 where to look."""
    at = torch.ones_like(ph, dtype=torch.float32) if at is None else at
    real, made = audible(real), audible(made)
    mean, std = real.mean((0, 1)), real.std((0, 1)).clamp(min=0.1)
    real, made = (real - mean) / std, (made - mean) / std
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Critic().to(real.device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    learn = np.arange(asked, len(real))
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, ROUNDS * (len(learn) // ROWS))
    y = torch.tensor([1.0] * ROWS + [0.0] * ROWS, device=real.device)
    for _ in range(ROUNDS):
        order = rng.permutation(learn)
        for i in range(0, len(order) // ROWS * ROWS, ROWS):
            j, a = torch.from_numpy(order[i:i + ROWS]).to(real.device), int(rng.integers(0, SIZE - CROP + 1))
            x, look = torch.cat((real[j, a:a + CROP], made[j, a:a + CROP])), at[j, a:a + CROP].repeat(2, 1)
            mark = (net(x, ph[j, a:a + CROP].repeat(2, 1)) * look).sum(1) / look.sum(1).clamp(min=1)
            loss = fn.binary_cross_entropy_with_logits(mark, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
    net.eval()
    with torch.inference_mode():
        return net(real[:asked], ph[:asked]).cpu(), net(made[:asked], ph[:asked]).cpu()


def word(ph: np.ndarray, near: int = 75) -> tuple[int, int]:
    """A stretch of whole sounds, about 0.9 seconds, that lies in every crop."""
    edges = np.flatnonzero(np.diff(ph)) + 1
    edges = edges[(edges > SIZE - CROP + 4) & (edges < CROP - 4)]
    both = [(abs(b - a - near), int(a), int(b)) for a in edges for b in edges if 40 <= b - a <= 110]
    return min(both)[1:] if both else (SIZE // 2 - near // 2, SIZE // 2 + near // 2)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("voice")
    a.add_argument("--push", nargs="+", type=float, default=[1.0])
    a.add_argument("--heat", nargs="+", type=float, default=[0.9])
    a.add_argument("--steps", nargs="+", type=int, default=[8])
    a.add_argument("--diction", nargs="+", type=float, default=[0.7])
    a.add_argument("--sets", nargs="+", default=["it", "de", "fr"])
    a.add_argument("--gap", action="store_true")
    a.add_argument("--colour", action="store_true", help="with the singer's own card laid over what the voice paints")
    a.add_argument("--n", type=int, default=440, help="pairs; a third of them for the examination")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    dev = o.device
    if dev != "cpu":
        from . import polite
        polite.claim()
    net, meta = voice.load(MODELS / f"{o.voice}.pt", dev)
    tl, rng = Timeline(o.sets), np.random.default_rng(0)
    clips = [c for c in tl.clips if c["n"] >= SIZE and tl.f["bel"][c["at"]] == 1 and c["singer"] in meta["singers"]]
    clips = [clips[i] for i in rng.permutation(len(clips))[:o.n]]
    at = [c["at"] + int(rng.integers(0, c["n"] - SIZE + 1)) for c in clips]
    real = torch.cat([mel(torch.from_numpy(tl.wave(i, SIZE).astype(np.float32) / 32768)[None].to(dev))[:, :SIZE]
                      for i in at]).float()
    ph = torch.from_numpy(np.stack([tl.f["ph"][i:i + SIZE] for i in at]).astype(np.int64)).to(dev)
    asked, quiet = o.n // 3, torch.from_numpy(VOWEL | REST).to(dev)
    look = torch.zeros_like(ph, dtype=torch.float32) if o.gap else torch.ones_like(ph, dtype=torch.float32)
    for row, sounds in zip(look, ph.cpu().numpy()):
        a, b = word(sounds)
        row[a:b] = 1
    nobody = net.ctx.singer.weight[-1][None, None].expand(1, SIZE, -1)
    cards = hue.Palette.of_voice(meta) if net.shape.hues or o.colour else None
    print(f"{o.voice} at step {meta['step']}: learns from {len(at) - asked} pairs, is asked about {asked}", flush=True)
    for push, heat, steps, plain in itertools.product(o.push, o.heat, o.steps, o.diction):
        t, made, fed = time.time(), [], []
        for k, (i, c) in enumerate(zip(at, clips)):
            f = frames(tl, i, SIZE, dev)
            f |= dict(clear=torch.where(quiet[f["ph"]], 0, 1 + round(254 * plain)),
                      singer=torch.full_like(f["ph"], meta["singers"].index(c["singer"])))
            if o.gap:
                f |= dict(who=nobody, bel=torch.full_like(f["bel"], 2), know_tech=torch.zeros(1, device=dev),
                          known=1 - look[k:k + 1], heard=real[k:k + 1])
            elif net.shape.hues:
                f |= carded(cards, c["singer"], f)
            made.append(net.paint(f, steps=steps, push=push, heat=heat, seed=k, size=SIZE))
            fed.append(f)
        if cards and not o.gap:
            made = finished(cards, [c["singer"] for c in clips], made, fed, told=net.shape.hues > 0)
        marks = [judge(real, torch.cat(made).float(), ph, asked, seed, look) for seed in range(3)]
        r, m = (torch.stack(x).mean(0) * look[:asked].cpu() for x in zip(*marks))
        one, two = (x.sum(1) / look[:asked].cpu().sum(1) for x in (r, m))
        any_two, pair = (one[:, None] > two[None]).float().mean(), (one > two).float().mean()
        sound = np.where(look[:asked].cpu().numpy() > 0, ph[:asked].cpu().numpy(), phones.ID[phones.SIL])
        where = {k: float((r - m)[torch.from_numpy(v[sound])].mean()) for k, v in kinds().items()
                 if v[sound].any() and not (o.gap and k == "rests")}
        print(f"push {push:g} heat {heat:g} steps {steps} diction {plain:g}: right for {any_two:.0%} of any two, "
              f"{pair:.0%} of the pairs; by "
              + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(where.items(), key=lambda x: -x[1]))
              + f"  ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

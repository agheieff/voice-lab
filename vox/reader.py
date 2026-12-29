"""The reader: which sound a picture of sound shows. The ear for what the voice paints, before it is a sound.

The ear (vox/ear.py) judges what is finished. The reader looks at the same mel picture that the voice paints, so it can
say while a picture is being painted, or while the voice is being taught, that an [i] is turning into an [e], and in
which direction the [i] lies.

    python -m vox.reader it de fr es en ru ja ko zh vs [--steps 6000]
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import phones, polite
from .audio import BANDS, NFFT, WINDOWS, mel
from .data import Timeline
from .nets import Block, sinusoid
from .paths import MODELS
from .wear import draw, wear

SIZE = 512
BESIDE = (("e", "ɛ"), ("o", "ɔ"), ("s", "z"), ("ts", "dz"), ("ts|", "dz|"))  # Italian labels mix these up
SOFT = [phones.ID[p] for p in (*phones.SYLLABIC, phones.SIL, phones.BREATH)]


class Reader(nn.Module):
    def __init__(self, dim: int = 320, layers: int = 6) -> None:
        super().__init__()
        self.inp = nn.Linear(3 * len(BANDS) + 1 + 64, dim)
        self.blocks = nn.ModuleList(Block(dim, 5, drop=0.1) for _ in range(layers))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, len(phones.SYMBOLS))

    def forward(self, m: Tensor, f0: Tensor) -> Tensor:
        """m (B, T, bands) as from audio.mel, f0 (B, T) in Hz, 0 where there is none -> log shares (B, T, symbols).
        Loudness as such is hidden."""
        m = (m - m.detach().amax((1, 2), keepdim=True) + 5) / 2.5
        near = torch.cat((F.pad(m, (0, 0, 1, 0))[:, :-1], m, F.pad(m, (0, 0, 0, 1))[:, 1:]), -1)
        on = (f0 > 0).float()[..., None]
        pitch = sinusoid(torch.log2(f0.clamp(min=40) / 220), 64, 24.0) * on
        x = self.inp(torch.cat((near, on, pitch), -1))
        for b in self.blocks:
            x = b(x)
        return F.log_softmax(self.head(self.norm(x)).float(), -1)


def alike(device: str = "cuda") -> Tensor:
    """(symbols, symbols): which sounds count as the same."""
    same = torch.eye(len(phones.SYMBOLS), dtype=torch.bool)
    for a, b in BESIDE:
        same[phones.ID[a], phones.ID[b]] = same[phones.ID[b], phones.ID[a]] = True
    return same.to(device)


def share(lp: Tensor, ph: Tensor, same: Tensor) -> Tensor:
    """(B, T): the log share of the sound that is meant, or of one that counts as the same."""
    return lp.masked_fill(~same[ph.long()], -1e9).logsumexp(-1)


def slips(net: Reader, same: Tensor, b: dict[str, Tensor], real: Tensor, use: Tensor) -> Callable[..., Tensor]:
    """A loss for the voice: by how much its picture shows a sound less plainly than the recording did. Where the
    singer was not plain either nothing is asked, so it is never paid for more than singers do."""
    ph = b["ph"].long()
    use = use if use.ndim == 2 else use.mean(-1)
    with torch.no_grad():
        want = share(net(real, b["f0"]), ph, same).clamp(min=-3)
    w = use * (~torch.isin(ph, torch.tensor([phones.ID[phones.SIL], phones.ID[phones.BREATH]], device=ph.device)))

    def look(m: Tensor, t: Tensor) -> Tensor:
        late = ((t - 0.3) / 0.4).clamp(0, 1)[:, None] * w  # early on there is no more than a blur
        lack = F.relu(want - share(net(m, b["f0"]), ph, same) - 0.3).clamp(max=4)
        return (lack * late).sum() / (late.sum() + 1e-6)

    return look


def half_done(m: Tensor, dice: torch.Generator) -> Tensor:
    """Pictures as they look while they are being painted: smooth, as the mean of what they may become, and grainy."""
    b, t, k = m.shape

    def blur(x: Tensor, most: float, reach: int) -> Tensor:
        s = most * torch.rand(b, device=m.device, generator=dice)[:, None] + 1e-3
        w = torch.exp(-0.5 * (torch.arange(-reach, reach + 1, device=m.device)[None] / s) ** 2)
        w = w / w.sum(1, keepdim=True)
        x = F.pad(x.transpose(0, 1), (reach, reach), mode="replicate")
        return F.conv1d(x, w[:, None], groups=b).transpose(0, 1)

    x = blur(m, 1.2, 4)  # over the bands
    x = blur(x.transpose(1, 2), 1.5, 5).transpose(1, 2)  # over time
    grain = 0.5 * torch.rand((b, 1, 1), device=m.device, generator=dice)
    return x + grain * torch.randn((b, t, k), device=m.device, generator=dice)


def learn(names: list[str], steps: int, lr: float, batch: int = 32) -> None:
    polite.claim()
    tl = Timeline(names)
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 50 == 0}
    keys = ("ph", "f0", "ok", "singer")
    heavy = {c["singer"]: {"it": 2.5, "de": 1.3, "fr": 1.3, "vs": 0.5, "zh": 0.7}.get(c["set"], 1.0) for c in tl.clips}
    feed = tl.batches(SIZE, batch, 5, keys, weight=heavy, held=held)
    italian = torch.tensor([any(c["singer"] == s and c["set"] in ("it", "vs") for c in tl.clips) for s in tl.singers],
                           device="cuda")
    same, one = alike(), torch.eye(len(phones.SYMBOLS), dtype=torch.bool, device="cuda")
    net = Reader().cuda()
    for b in net.blocks:
        b.compile()
    opt = torch.optim.AdamW(net.parameters(), lr, betas=(0.9, 0.98), weight_decay=0.05, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.05)
    dice, rng = torch.Generator("cuda").manual_seed(5), np.random.default_rng(5)
    weight = torch.full((len(phones.SYMBOLS),), 2.0, device="cuda")
    weight[SOFT] = 1.0
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters", flush=True)
    t0, run = time.time(), [0.0, 0.0]
    for i in range(steps):
        if i % 1000 == 0 or i == steps - 1:
            print(i, "held-out", exam(net, tl, held, same), flush=True)
        b = next(feed)
        w = b["wave"].float() / 32768
        w[::5] = wear(w[::5], dice, draw(dice, len(w[::5]), later="apart"))
        w[1::5] = wear(w[1::5], dice)
        n_fft = int(rng.choice(WINDOWS)) if rng.random() < 0.4 else NFFT  # another body
        by = 12 * math.log2(n_fft / NFFT)
        m = mel(w, by)
        part = torch.arange(batch, device="cuda") % 2 == 0
        m = torch.where(part[:, None, None], half_done(m, dice), m)
        f0 = b["f0"] * 2 ** (by / 12) * (torch.rand((batch, 1), device="cuda", generator=dice) > 0.1)
        with torch.autocast("cuda", torch.bfloat16):
            lp = net(m, f0)
        ph = b["ph"].long()
        lp = lp.float()
        ok = torch.where(italian[b["singer"].long()][..., None], same[ph], one[ph])
        ce = -0.94 * lp.masked_fill(~ok, -1e9).logsumexp(-1) - 0.06 * lp.mean(-1)
        much = (b["ok"] > 0) * b["use"] * weight[ph]
        loss = (torch.minimum(ce, 4 + 0.15 * ce) * much).sum() / much.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if i % 100 == 0:
            polite.wait()
        if i % 20 == 0:
            hit = (ok.gather(2, lp.argmax(-1)[..., None])[..., 0] * much).sum() / much.sum()
            run = [loss.item(), hit.item()] if i == 0 else [0.95 * r + 0.05 * x
                                                            for r, x in zip(run, (loss.item(), hit.item()))]
        if i % 500 == 0 or i == steps - 1:
            print(i, f"loss {run[0]:.3f} right {run[1]:.3f} {time.time() - t0:.0f}s", flush=True)
        if i % 1000 == 999 or i == steps - 1:
            torch.save(dict(net=net.state_dict(), step=i, sets=names), MODELS / "reader.pt")


@torch.inference_mode()
def exam(net: Reader, tl: Timeline, held: set[str], same: Tensor, rows: int = 64) -> str:
    """Share of the frames of held-out clips that are read right: vowels, consonants; the same half done."""
    c = [c for c in tl.clips if c["id"] in held and c["at"] + SIZE <= tl.end(c)]
    c = [c[i] for i in np.linspace(0, len(c) - 1, min(rows, len(c))).astype(int)]
    b = {k: v.cuda() for k, v in tl.window([x["at"] for x in c], SIZE, ("ph", "f0", "ok")).items()}
    m, ph = mel(b["wave"].float() / 32768), b["ph"].long()
    vowel = torch.isin(ph, torch.tensor([phones.ID[p] for p in phones.SYLLABIC], device="cuda"))
    rest = torch.isin(ph, torch.tensor([phones.ID[phones.SIL], phones.ID[phones.BREATH]], device="cuda"))
    out = []
    net.eval()
    for x in (m, half_done(m, torch.Generator("cuda").manual_seed(1))):
        with torch.autocast("cuda", torch.bfloat16):
            y = net(x, b["f0"]).argmax(-1)
        hit = same[ph].gather(2, y[..., None])[..., 0]
        out += [f"{(hit & u).sum() / u.sum():.3f}" for u in (vowel & (b["ok"] > 0), ~vowel & ~rest & (b["ok"] > 0))]
    net.train()
    return f"vowels {out[0]} consonants {out[1]}; half done {out[2]} {out[3]}"


def load(device: str = "cuda") -> Reader:
    net, path = Reader(), MODELS / "reader.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; python -m vox.reader makes it")
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["net"])
    return net.to(device).eval().requires_grad_(False)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("sets", nargs="+")
    a.add_argument("--steps", type=int, default=6000)
    a.add_argument("--lr", type=float, default=1e-3)
    o = a.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    learn(o.sets, o.steps, o.lr)


if __name__ == "__main__":
    main()

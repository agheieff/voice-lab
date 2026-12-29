"""How long the consonants take.

In singing the vowel falls on the beat; what lies between two vowels borrows its time from the
first. How much each consonant takes depends on the sound, its neighbours, the room there is, the
language and the singer; of a stop the closure and the release have each their own length. A small network
learns that from the aligned singers and gives a distribution, so repeated syllables are not stamped from one mould.

    python -m vox.timing NAME it de fr ...
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from . import phones, polite
from .data import LANGS
from .nets import Block, PhoneEmbedding
from .paths import MODELS, SETS, given, need

SIZE = 96
SYL = np.array([p in phones.SYLLABIC for p in phones.SYMBOLS])


@dataclass
class Line:
    """A string of sounds between rests. gap: seconds from this vowel to the next, for all."""
    ph: np.ndarray
    dur: np.ndarray
    gap: np.ndarray
    core: np.ndarray  # the vowels that carry the notes
    edge: np.ndarray  # first sound of a word
    long: np.ndarray  # a double consonant, as in fatto


def features(ph: np.ndarray, core: np.ndarray, gap: np.ndarray, edge: np.ndarray, long: np.ndarray) -> np.ndarray:
    """Per sound: is it the vowel, room in the interval, how many share it, position, word edge, double."""
    n = len(ph)
    k = np.cumsum(core)
    count = np.bincount(k, minlength=k.max() + 1)[k]
    first = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    place = np.arange(n) - first[np.searchsorted(first, np.arange(n), "right") - 1]
    last = np.r_[edge[1:], True]
    return np.stack([core, np.log(np.clip(gap, 0.05, 6)) , count / 4, place / 4, edge, last, long], 1
                    ).astype(np.float32)


def lines(c: dict) -> list[Line]:
    """Training material from one aligned clip."""
    t0 = np.array(c["t0"])
    end = np.append(t0[1:], c["n"] * 512 / 44100)
    ids = np.array([phones.ID[p] for p in c["ph"]])
    word = np.array(c["word"])
    # a held vowel split over several notes is one sound
    new = np.r_[True, (ids[1:] != ids[:-1]) | (word[1:] != word[:-1])]
    ids, word, a, long = ids[new], word[new], t0[new], np.array(c.get("long", [0] * len(ids)))[new]
    bad = np.maximum.reduceat(np.maximum(c["guess"], c.get("bad", 0)), np.flatnonzero(new))
    b = np.append(a[1:], end[-1])
    dur = b - a
    for u, v in c.get("holes", ()):  # something else is sung there
        bad = np.maximum(bad, (a < v - 0.01) & (b > u + 0.01))
    core = SYL[ids].copy()
    for i in np.flatnonzero(core[1:] & core[:-1]) + 1:  # two vowels in a row: a short one leans
        if word[i] == word[i - 1] and dur[i] < 0.45 * dur[i - 1] and dur[i] < 0.35:
            core[i] = False
    if core.sum() < 3:
        return []
    v = np.flatnonzero(core)
    k = np.cumsum(core) - 1
    gaps = np.append(np.diff(a[v]), 0)
    gap = np.where(k >= 0, gaps[k], 0)
    keep = slice(v[0], v[-1])
    edge = np.r_[True, word[1:] != word[:-1]]
    dur = np.where(bad, 0.0, dur)  # 0: not to be learnt from
    return [Line(ids[keep], dur[keep], gap[keep], core[keep], edge[keep], long[keep])]


class Timing(nn.Module):
    def __init__(self, singers: int, dim: int = 192) -> None:
        super().__init__()
        self.phone = PhoneEmbedding(dim)
        self.feat = nn.Sequential(nn.Linear(7, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.singer = nn.Embedding(singers + 1, dim)
        self.lang = nn.Embedding(len(LANGS) + 1, dim)
        self.bel = nn.Embedding(3, dim)
        self.blocks = nn.ModuleList(Block(dim, 4, drop=0.1) for _ in range(4))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 2)
        for e in (self.singer, self.lang, self.bel):
            nn.init.normal_(e.weight, std=0.02)
        self.register_buffer("most", torch.full((len(phones.SYMBOLS), 2), 0.2))  # seconds, see longest

    def forward(self, ph: Tensor, feat: Tensor, singer: Tensor, lang: Tensor, bel: Tensor
                ) -> tuple[Tensor, Tensor]:
        """Mean and spread of log seconds."""
        x = self.phone(ph) + self.feat(feat)
        x = x + (self.singer(singer) + self.lang(lang) + self.bel(bel))[:, None]
        for b in self.blocks:
            x = b(x)
        m, s = self.head(self.norm(x)).unbind(-1)
        return m - 2.5, 0.05 + torch.nn.functional.softplus(s - 0.5)


def longest(rows: list[Line]) -> np.ndarray:
    """Seconds that nine in ten do not exceed, for every sound as a single and as a double consonant. The network has
    never seen a song begin, so it needs a limit there."""
    ph, dur, long = (np.concatenate([getattr(r, k)[~r.core & (r.dur > 0.003)] for r in rows])
                     for k in ("ph", "dur", "long"))
    out = np.full((len(phones.SYMBOLS), 2), np.nan)
    for p in np.unique(ph):
        for k in (0, 1):
            v = dur[(ph == p) & (long == k)]
            if len(v) >= 30:
                out[p, k] = np.percentile(v, 90)
    out[np.isnan(out[:, 0]), 0] = np.nanmedian(out[:, 0]) if len(ph) else 0.2
    return np.where(np.isnan(out[:, 1:]) & (np.arange(2) == 1), 1.5 * out[:, :1], out)


def train(name: str, sets: list[str], steps: int = 6000) -> None:
    """Takes four minutes on the graphics card."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        polite.claim()
    torch.set_num_threads(8)
    rows = []
    clips = [c for s in sets for c in json.loads((SETS / s / "clips.json").read_text("utf-8"))]
    singers = sorted({c["singer"] for c in clips})
    for c in clips:
        if c["lang"]:
            for ln in lines(c):
                rows.append((ln, singers.index(c["singer"]), LANGS.index(c["lang"]),
                             {"bel canto": 1, "": 2}.get(c["method"], 0)))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(rows))
    held, rows = [rows[i] for i in order[:400]], [rows[i] for i in order[400:]]
    p = np.array([len(r[0].ph) * (2.5 if r[3] == 1 else 1) for r in rows], float)
    p /= p.sum()
    net = Timing(len(singers)).to(dev)
    net.most.copy_(torch.from_numpy(longest([r[0] for r in rows])))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.05)

    def batch(pick: list, train: bool) -> tuple[Tensor, ...]:
        n = len(pick)
        ph = np.zeros((n, SIZE), int)
        feat, dur, use = np.zeros((n, SIZE, 7), np.float32), np.ones((n, SIZE), np.float32), \
            np.zeros((n, SIZE), bool)
        for i, (ln, *_) in enumerate(pick):
            a = int(rng.integers(max(1, len(ln.ph) - SIZE + 1))) if train else 0
            q = slice(a, a + SIZE)
            m = len(ln.ph[q])
            ph[i, :m], dur[i, :m] = ln.ph[q], np.maximum(ln.dur[q], 1e-3)
            feat[i, :m] = features(ln.ph, ln.core, ln.gap, ln.edge, ln.long)[q]
            use[i, :m] = ~ln.core[q] & (ln.ph[q] != 0) & (ln.dur[q] > 0.003)
        who, lang = np.array([r[1] for r in pick]), np.array([r[2] for r in pick])
        bel = np.array([r[3] for r in pick])
        if train:
            who = np.where(rng.random(n) < 0.15, len(singers), who)
            lang = np.where(rng.random(n) < 0.3, len(LANGS), lang)
            bel = np.where(rng.random(n) < 0.15, 2, bel)
        return tuple(torch.from_numpy(x).to(dev) for x in (ph, feat, who, lang, bel, np.log(dur), use))

    def nll(b: tuple[Tensor, ...]) -> tuple[Tensor, Tensor, Tensor]:
        ph, feat, who, lang, bel, y, use = b
        m, s = net(ph, feat, who, lang, bel)
        z = (y.float() - m) / s
        # heavy tails: some source timings are wrong
        e = torch.log(s) + 2.5 * torch.log1p(z * z / 4)
        return (e * use).sum() / use.sum(), (y - m), use

    t0 = time.time()
    for i in range(steps):
        loss, _, _ = nll(batch([rows[k] for k in rng.choice(len(rows), 48, p=p)], True))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if i % 1000 == 0 or i == steps - 1:
            net.eval()
            with torch.no_grad():
                v, err, use = nll(batch(held, False))
            net.train()
            print(i, f"train {loss.item():.3f} held {v.item():.3f}; half of the guesses within a "
                  f"factor {np.exp(np.median(np.abs(err[use].cpu().numpy()))):.2f}",
                  f"{time.time() - t0:.0f}s", flush=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()}, singers=singers), MODELS / f"{name}.pt")


def load(name: str) -> tuple[Timing, list[str]]:
    d = torch.load(need(MODELS / f"{name}.pt"), weights_only=True)
    net = Timing(len(d["singers"]))
    net.load_state_dict(d["net"])
    return net.eval(), d["singers"]


if __name__ == "__main__":
    name, *sets = given(__doc__, 2)
    train(name, sets)

"""Find out when each sound really starts, and which of two near sounds it is.

About a tenth of the source labels are placeholders: the word is in place, its sounds are split
evenly. A small network learns what each sound looks like from the good labels; dynamic
programming then lays each clip's known sequence of sounds and notes over the recording.

    python -m vox.align train it de fr es en ...
    python -m vox.align more it de fr ...      (go on training)
    python -m vox.align try it de ...          (only report)
    python -m vox.align fix it de fr es en ...
    python -m vox.align vocalset vs
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import phones, polite
from .audio import FPS, MELS, NFFT, WINDOWS, mel
from .data import LANGS, Timeline
from .nets import Block
from .pack import write_labels
from .paths import MODELS, given, need

SIZE = 768
# sounds the labels of a language do not tell apart; the recording decides
VARIANTS = {k: {"e": ("e", "ɛ"), "ɛ": ("ɛ", "e"), "o": ("o", "ɔ"), "ɔ": ("ɔ", "o"),
                "s": ("s", "z"), "z": ("z", "s"), "ts": ("ts", "dz")} for k in ("it", "la")}
VARIANTS[""] = {"a": ("a", "ɑ"), "e": ("e", "ɛ"), "o": ("o", "ɔ")}


class Aligner(nn.Module):
    def __init__(self, dim: int = 384, layers: int = 6) -> None:
        super().__init__()
        self.inp = nn.Linear(MELS + 1, dim)
        self.blocks = nn.ModuleList(Block(dim, 6, drop=0.1) for _ in range(layers))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, len(phones.SYMBOLS))

    def forward(self, m: Tensor, voiced: Tensor) -> Tensor:
        x = self.inp(torch.cat(((m + 5) / 3, voiced[..., None].float()), -1))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def train(sets: list[str], steps: int = 4500, lr: float = 8e-4, more: bool = False) -> None:
    tl = Timeline(sets)
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 50 == 0}
    # what Italian labels lump together must not teach the difference: there a label means "one of"
    one = torch.eye(len(phones.SYMBOLS), dtype=torch.bool)
    some = one.clone()
    for k, v in VARIANTS["it"].items():
        some[phones.ID[k], [phones.ID[q] for q in v]] = True
    may = torch.stack((one, some)).cuda()
    net = Aligner().cuda()
    if more:
        net.load_state_dict(torch.load(need(MODELS / "aligner.pt", "train"), weights_only=True)["net"])
    for blk in net.blocks:
        blk.compile()
    opt = torch.optim.AdamW(net.parameters(), lr, betas=(0.9, 0.98), weight_decay=0.05, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.05)
    t0, run = time.time(), 0.0
    heavy = {c["singer"]: 2.5 for c in tl.clips if c["lang"] == "it"}
    for i, b in enumerate(tl.batches(SIZE, 24, 1 + more, ("ph", "ok", "voiced", "lang"), held=held,
                                     weight=heavy)):
        w = b["wave"].float() / 32768
        w = w * 10 ** (torch.rand(len(w), 1, device=w.device) * 0.9 - 0.6)
        m = mel(w, 12 * np.log2(np.random.choice(WINDOWS) / NFFT) if i % 2 else 0.0)
        with torch.autocast("cuda", torch.bfloat16):
            y = net(m, b["voiced"])
        lp = F.log_softmax(y.float(), -1)
        allowed = may[(b["lang"] == LANGS.index("it")).long(), b["ph"].long()]
        ce = -0.95 * lp.masked_fill(~allowed, -1e9).logsumexp(-1) - 0.05 * lp.mean(-1)
        k = (b["ok"] > 0) & b["use"]
        loss = (ce * k).sum() / k.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        run = loss.item() if i == 0 else 0.98 * run + 0.02 * loss.item() if i % 10 == 0 else run
        if i % 100 == 0:
            polite.wait()
        if i % 250 == 0:
            print(i, round(run, 3), f"{time.time() - t0:.0f}s", flush=True)
        if i % 500 == 499 or i == steps - 1:
            MODELS.mkdir(parents=True, exist_ok=True)
            torch.save(dict(net=net.state_dict(), held=sorted(held), step=i), MODELS / "aligner.pt")
        if i == steps - 1:
            break


def viterbi(emit: np.ndarray, optional: np.ndarray | None = None, stay: float = -0.05
            ) -> np.ndarray:
    """Start frame of each state, -1 for a skipped one. emit (T, S) scores, states in order."""
    t, s = emit.shape
    skip = np.zeros(s, bool) if optional is None else optional
    best = np.full(s, -np.inf)
    best[0] = emit[0, 0]
    if skip[0]:
        best[1] = emit[0, 1]
    came = np.zeros((t, s), np.int8)
    over = np.zeros(s, bool)  # the state before this one may be left out
    over[2:] = skip[1:-1]
    for i in range(1, t):
        c = np.full((3, s), -np.inf)
        c[0] = best + stay
        c[1, 1:] = best[:-1]
        c[2, 2:] = np.where(over[2:], best[:-2], -np.inf)
        came[i] = c.argmax(0)
        best = c.max(0) + emit[i]
    starts = np.full(s, -1)
    k = s - 1
    if skip[k] and s > 1 and best[k - 1] > best[k]:
        k -= 1
    for i in range(t - 1, 0, -1):
        if came[i, k]:
            starts[k] = i
            k -= int(came[i, k])
    starts[k] = 0
    return starts


def decode(emit: np.ndarray, switch: float) -> np.ndarray:
    """Best state per frame when any state may follow any other at a price."""
    t, s = emit.shape
    best, came = emit[0].copy(), np.zeros((t, s), int)
    for i in range(1, t):
        j = int(best.argmax())
        jump = best[j] + switch > best
        came[i] = np.where(jump, j, np.arange(s))
        best = np.maximum(best, best[j] + switch) + emit[i]
    path = np.zeros(t, int)
    path[-1] = best.argmax()
    for i in range(t - 1, 0, -1):
        path[i - 1] = came[i, path[i]]
    return path


@torch.inference_mode()
def posteriors(net: Aligner, wave: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    n = len(voiced)
    m = mel(torch.from_numpy(wave.astype(np.float32) / 32768)[None].cuda())
    v = torch.from_numpy(voiced.astype(np.float32))[None].cuda()
    with torch.autocast("cuda", torch.bfloat16):
        y = net(m[:, :n], v)
    return F.log_softmax(y.float(), -1)[0].cpu().numpy()


def emission(lp: np.ndarray, ph: list[str], lang: str) -> np.ndarray:
    """Score of each labelled sound per frame. A wrong vowel is still a vowel: some labels name the
    wrong one, and that must not push the rest of the word out of place."""
    v = VARIANTS.get(lang, {})
    e = np.stack([lp[:, [phones.ID[q] for q in v.get(p, (p,))]].max(1) for p in ph], 1)
    rest = [phones.ID[phones.SIL], phones.ID[phones.BREATH]]
    vowel = [i for i, p in enumerate(phones.SYMBOLS) if p in phones.SYLLABIC]
    other = [i for i in range(len(phones.SYMBOLS)) if i not in vowel and i not in rest]
    back = {k: np.logaddexp.reduce(lp[:, i], 1) - less for k, i, less in
            (("v", vowel, 1.0), ("c", other, 2.5), ("r", rest, 0.7))}
    kind = ["r" if phones.ID[p] in rest else "v" if p in phones.SYLLABIC else "c" for p in ph]
    return np.maximum(np.maximum(e, np.stack([back[k] for k in kind], 1)), -12.0)


def choose(lp: np.ndarray, p: str, lang: str, a: int, b: int) -> str:
    """The variant the recording supports over frames a to b."""
    v = VARIANTS.get(lang, {}).get(p, (p,))
    return max(v, key=lambda q: lp[a:max(b, a + 1), phones.ID[q]].mean() + (0.3 if q == p else 0))


def near(c: dict, t: int, free: float = 0.06, pull: float = 10.0) -> np.ndarray:
    """(T, S) log price of a sound outside its labelled place; a placeholder's place is its word."""
    a = np.array(c["t0"])
    b = np.append(a[1:], c["n"] / FPS)
    word, g = np.array(c["word"]), np.array(c["guess"], bool)
    for w in np.unique(word[g]):
        k = np.flatnonzero(word == w)
        a[k], b[k] = a[k].min(), b[k].max()
    x = (np.arange(t)[:, None] + 0.5) / FPS
    far = np.maximum(np.maximum(a[None] - x, x - b[None]) - free, 0)
    return -np.minimum(pull * far, 10.0)


def lay(job: tuple) -> tuple[np.ndarray, list[str]]:
    """Start times in seconds for every labelled sound of a clip, and the variants heard.

    Labels are kept where they are good: only placeholders and starts the recording contradicts by
    more than trust seconds move. The first row is what the recording says with the labels as a
    weak hint, the last what it says alone.
    """
    lp, voiced, f0, c, trust = job
    lp = lp.astype(np.float32)
    e = emission(lp, c["ph"], c["lang"])
    # within a melisma only the pitch tells one note from the next
    midi = 69 + 12 * np.log2(f0 / 440)
    note = np.array(c["pitch"], float)
    vowel = np.array([p in phones.SYLLABIC for p in c["ph"]]) & (note > 0)
    off = np.minimum(np.abs(midi[:, None] - note[None]), 3.0)
    e = e - 0.25 * off * vowel * (voiced[:, None] > 0)
    alone = viterbi(e) / FPS
    t = viterbi(e + near(c, len(e))) / FPS
    old, g = np.array(c["t0"]), np.array(c["guess"], bool)
    far = ~g & (np.abs(t - old) > trust)
    far[0] = False
    # a doubtful start takes its neighbours along, so that the order stays sensible
    g = g | far | np.append(far[1:], False)
    new, lo = np.where(g, t, old), -1.0
    for i in range(len(new)):
        new[i] = max(new[i], lo + 1 / FPS) if i else 0.0
        lo = new[i]
    end = np.append(new[1:], c["n"] / FPS)
    ph = [choose(lp, p, c["lang"], round(x * FPS), round(y * FPS))
          for p, x, y in zip(c["ph"], new, end)]
    return np.stack([t, new, far, alone]), ph


def _aligner() -> tuple[Aligner, set[str]]:
    d = torch.load(need(MODELS / "aligner.pt", "train"), weights_only=True)
    net = Aligner().cuda().eval()
    net.load_state_dict(d["net"])
    return net, set(d["held"])


def fix(sets: list[str], trust: float = 0.05, write: bool = True) -> None:
    """Replace placeholders and contradicted labels, and settle which variant was sung."""
    net, held = _aligner()
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        for s in sets:
            tl = Timeline([s])

            def jobs() -> Iterator[tuple]:
                for c in tl.clips:
                    q = slice(c["at"], c["at"] + c["n"])
                    v = tl.f["voiced"][q]
                    yield (posteriors(net, tl.wave(c["at"], c["n"]), v).astype(np.float16), v,
                           tl.f["f0"][q], {k: c[k] for k in ("ph", "lang", "pitch", "t0", "guess", "n",
                                                          "word")},
                           trust)

            if any("t0_source" in c for c in tl.clips):
                raise SystemExit(f"{s} is repaired already; run vox.pack relabel first")
            err, moved, wrong, total, turned, todo = [], 0, 0, 0, 0, iter(jobs())
            at = 0
            while batch := list(islice(todo, 400)):
                for (tab, ph) in pool.map(lay, batch, chunksize=10):
                    c = tl.clips[at]
                    at += 1
                    t, new, far, alone = tab
                    old, g = np.array(c["t0"]), np.array(c["guess"], bool)
                    if c["id"] in held:
                        k = ~g & ~np.roll(g, 1)
                        k[0] = False
                        err.extend(np.abs(np.stack((alone, t)) - old)[:, k].T)
                    moved, wrong, total = moved + int(g.sum()), wrong + int(far.sum()), total + len(g)
                    turned += sum(p != q for p, q in zip(ph, c["ph"]))
                    c |= dict(ph=ph, t0_source=c["t0"], t0=new.round(4).tolist(),
                              t0_model=t.round(4).tolist(), guess_source=c["guess"],
                              guess=[0] * len(ph))
            if write:
                write_labels(s, [{k: v for k, v in c.items() if k != "set"} for c in tl.clips])
            e = np.array(err or [[np.nan] * 2]).T * 1000
            print(s, f"placeholders {moved}, contradicted {wrong}, of {total}; variants {turned} | "
                  "against labels it never saw, 50/75/90/95%: alone "
                  + "/".join(f"{x:.0f}" for x in np.percentile(e[0], (50, 75, 90, 95))) + " ms, with them as a hint "
                  + "/".join(f"{x:.0f}" for x in np.percentile(e[1], (50, 75, 90, 95))) + f" (n={e.shape[1]})",
                  flush=True)


def vocalset(name: str) -> None:
    """Find the sounds of clips that come with their text only."""
    net, _ = _aligner()
    tl = Timeline([name])
    sp, ap = phones.ID[phones.SIL], phones.ID[phones.BREATH]
    syl = [phones.ID[p] for p in phones.SYLLABIC]
    for c in tl.clips:
        a, n = c["at"], c["n"]
        voiced = tl.f["voiced"][a:a + n].astype(float)
        lp = posteriors(net, tl.wave(a, n), voiced)
        rest = np.stack([lp[:, sp], lp[:, ap]], 1) - 2 * voiced[:, None]
        if len(c["ph"]) == 1:
            sung = np.logaddexp.reduce(lp[:, syl], 1) + 2 * voiced
            path = decode(np.maximum(np.column_stack([rest, sung]), -10), -8.0)
            on = path == 2
            v = VARIANTS[""].get(c["ph"][0], (c["ph"][0],))
            vowel = max(v, key=lambda q: lp[on, phones.ID[q]].mean() if on.any() else 0)
            edge = np.flatnonzero(np.diff(path, prepend=-1))
            ph = [(phones.SIL, phones.BREATH, vowel)[path[i]] for i in edge]
            t0, word = edge, list(range(len(edge)))
        else:
            ph, word, opt = [phones.SIL], [-1], [True]
            for i, (p, w) in enumerate(zip(c["ph"], c["word"])):
                if i and w != c["word"][i - 1]:
                    ph, word, opt = ph + [phones.SIL], word + [-1], opt + [True]
                ph, word, opt = ph + [p], word + [w], opt + [False]
            ph, word, opt = ph + [phones.SIL], word + [-1], np.array(opt + [True])
            e = emission(lp, ph, c["lang"])
            e[:, opt] = np.maximum(rest.max(1), -12)[:, None]
            t0 = viterbi(e, opt)
            keep = np.flatnonzero(t0 >= 0)
            t0, end = t0[keep], np.append(t0[keep][1:], n)
            ph = [("SP", "AP")[int(rest[x:y].mean(0).argmax())] if opt[k]
                  else choose(lp, ph[k], c["lang"], x, y) for k, x, y in zip(keep, t0, end)]
            word = [word[k] for k in keep]
        m = len(ph)
        c |= dict(ph=ph, word=word, t0=(np.array(t0) / FPS).round(4).tolist(), pitch=[0] * m,
                  kind=[1 if p in ("SP", "AP") else 2 for p in ph], notedur=[0] * m,
                  tech=[c["tech_all"]] * m, guess=[0] * m)
    write_labels(name, [{k: v for k, v in c.items() if k != "set"} for c in tl.clips])
    sung = sum(np.diff(np.append(c["t0"], c["n"] / FPS))[[p not in ("SP", "AP") for p in c["ph"]]
                                                         ].sum() for c in tl.clips)
    print(name, len(tl.clips), "clips labelled,", round(sung / 3600, 2), "h sung of",
          round(tl.n / FPS / 3600, 2))


if __name__ == "__main__":
    given(__doc__, 2)
    polite.claim()
    if sys.argv[1] == "vocalset":
        vocalset(sys.argv[2])
    else:
        {"train": train, "fix": fix, "more": lambda x: train(x, 2200, 4e-4, True),
         "try": lambda x: fix(x, write=False)}[sys.argv[1]](sys.argv[2:])

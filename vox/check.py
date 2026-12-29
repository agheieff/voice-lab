"""How close does the voice come to clips it has never heard, and with which settings?

It is given what was sung (sounds, pitch, loudness, breath) and paints the sound itself. Three tasks:
  plain    the singer is named and nothing is there yet
  example  nobody is named; a few seconds of other singing by the same singer go before
  gap      nobody is named; 1.9 seconds in the middle of the clip are missing
Reported for every setting, on what was made:
  far      Frechet distance between made and real singing (realness.py); below it the floor
  dB       spectral distance on audible parts; colour: that of the mean spectrum of the vowels alone
  plain    how plainly the ear hears consonants and vowels, as ranks among the recordings (50 is usual); weak: share of
           the sounds that are weaker than nine in ten
  shape    mean distance of closures, bursts, hisses and hums from those of the recordings (consonants.py)
  shim     frame-to-frame change of the spectrum in held vowels, made / real
  hiss     noise share at 4-8 kHz in held vowels, made minus real, dB

    python -m vox.check VOICE [--task plain gap] [--push 1 1.6 2.2] [--steps 8] [--diction 0 0.7] [--n 24]
                        [--sets it de fr] [--who IT-Soprano-1] [--save DIR] [--device cpu]
"""

from __future__ import annotations

import argparse
import itertools
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import consonants, diction, ear, hue, phones, tint, vocoder, voice
from .audio import FPS, HOP, SR, mel, save
from .data import LANGS, Timeline
from .measure import _noise
from .paths import MODELS
from .realness import Ear as Listener
from .realness import Space, frechet, reference

KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "f0", "loud", "noise", "tech", "singer", "lang", "bel", "note")
VOWEL = np.array([p in phones.SYLLABIC for p in phones.SYMBOLS])
REST = np.array([p in (phones.SIL, phones.BREATH) for p in phones.SYMBOLS])


def cut(c: dict, a: int, n: int) -> dict:
    """The labels of n frames of a clip from frame a."""
    t = np.array(c["t0"]) * FPS - a
    keep = np.flatnonzero((np.append(t[1:], c["n"] - a) > 0) & (t < n))
    return {k: [c[k][i] for i in keep] for k in ("ph", "word", "pitch", "bad", "sure")} | dict(
        t0=[max(0.0, float(t[i])) / FPS for i in keep], n=n, lang=c["lang"], id=c["id"])


def frames(tl: Timeline, a: int, n: int, dev: str) -> dict[str, torch.Tensor]:
    b = {k: torch.from_numpy(np.asarray(tl.f[k][a:a + n]).astype(np.float32 if k in (
        "since", "until", "f0", "loud", "noise") else np.int64))[None].to(dev) for k in KEYS}
    core = VOWEL[tl.f["ph"][a:a + n]] & (tl.f["since"][a:a + n] >= 2) & (tl.f["until"][a:a + n] > 2)
    know = torch.from_numpy(core.astype(np.float32))[None].to(dev)
    return b | dict(shift=torch.zeros(1, device=dev), know_loud=know, know_noise=know,
                    know_tech=torch.full((1,), float(tl.f["tech_said"][a]), device=dev))


def carded(cards: hue.Palette | None, singer: str, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What a voice is told beside the name if it goes by cards."""
    if not cards:
        return {}
    return {k: v.to(b["f0"].device) for k, v in hue.asks(cards.mixed({singer: 1}), tint.frames(b)).items()}


def finished(cards: hue.Palette, singers: list[str], ms: list[torch.Tensor], bs: list[dict[str, torch.Tensor]],
             told: bool = True) -> list[torch.Tensor]:
    """The pictures ms, (1, T, MELS), as they are heard: with what they lack of the cards of their singers laid over
    them. told: whether the voice goes by cards, see sing.dressed. All clips of a singer are measured together, like the
    parts of one piece: measured alone, every few seconds would be forced to the singer's average, and nobody sings like
    that. From clip to clip a singer differs by 2 to 5 dB, and vox.critic missed it."""
    out = list(ms)
    for s in set(singers):
        rows = [i for i, x in enumerate(singers) if x == s]
        fs = [tint.frames(bs[i]) for i in rows]
        f = {k: np.concatenate([x[k] for x in fs]) for k in fs[0]}
        m = np.concatenate([ms[i][0].float().cpu().numpy() for i in rows])
        more = hue.lacking(hue.shade(cards.mixed({s: 1}), f), m, f) if told else tint.gain(cards.colour(s), m, f)
        ends = np.cumsum([ms[i].shape[1] for i in rows])
        for i, part in zip(rows, np.split(more / 8.686, ends[:-1])):
            out[i] = ms[i] + torch.from_numpy(part.astype(np.float32))[None].to(ms[i])
    return out


class Exam:
    """Clips, what was really sung there, and the numbers for what somebody makes of them."""

    def __init__(self, tl: Timeline, clips: list[dict], span: int, dev: str) -> None:
        self.tl, self.dev, self.net = tl, dev, ear.load(dev)
        self.listener = Listener()
        self.space = Space(np.concatenate(list(reference(self.listener).values())))
        self.rows = []
        for c in clips:
            n = min(c["n"], span)
            x = tl.wave(c["at"], n).astype(np.float32) / 32768
            self.rows.append((cut(c, 0, n), c, x, self.space(self.listener(x, 0.5)), mel(torch.from_numpy(x)[None])[0]))
        self.real = np.concatenate([r[3] for r in self.rows])
        self.shape = defaultdict(list)
        for lab, _, x, *_ in self.rows:
            for p, _, v in consonants.facts(ear.bands(torch.from_numpy(x)).numpy(), lab):
                self.shape[p].append(v)

    def marks(self, ys: list[np.ndarray], parts: list[slice] | None = None) -> str:
        w = np.concatenate([self.space(self.listener(y, 0.5)) for y in ys])
        db, colour, rank, shim, hiss, shape = [], [], ([], []), [], [], defaultdict(list)
        for i, ((lab, c, x, _, m0), y) in enumerate(zip(self.rows, ys)):
            n = lab["n"]
            part = parts[i] if parts else slice(0, n)
            f = {k: self.tl.f[k][c["at"]:c["at"] + n] for k in ("ph", "voiced", "since", "until", "f0")}
            m1 = mel(torch.from_numpy(y[: n * HOP])[None])[0]
            on = (m0 > m0.amax(-1, keepdim=True) - 7) & (m0 > -7)
            d = (m1 - m0) * 8.686
            db.append(float(d[part].abs()[on[part]].mean()))
            held = VOWEL[f["ph"]] & (f["since"] > 4) & (f["until"] > 4)
            q = np.zeros(n, bool)
            q[part] = held[part]
            if q.sum() > 20:
                e = d[torch.from_numpy(q)][:, :100].mean(0)
                colour.append(float((e - e.mean()).abs().mean()))
            for a, _, r, _ in diction.heard(self.net, torch.from_numpy(y[: n * HOP]).to(self.dev), f["voiced"],
                                            f["ph"].astype(int)):
                if not REST[f["ph"][a]] and part.start <= a < part.stop and r == r:
                    rank[int(VOWEL[f["ph"][a]])].append(r)
            for p, t, v in consonants.facts(ear.bands(torch.from_numpy(y[: n * HOP])).numpy(), lab):
                if part.start <= t * FPS < part.stop:
                    shape[p].append(v)
            still = held & (f["voiced"] > 0) & (f["since"] > 6) & (f["until"] > 6)
            if still.sum() > 30:
                s = [np.abs(np.diff(m.numpy()[:, :90] * 8.686, axis=0))[still[1:]].mean() for m in (m0, m1)]
                shim.append(s[1] / s[0])
                h = [_noise(z, f["f0"], still)[2][still].mean() for z in (x, y)]
                hiss.append(h[1] - h[0])
        off = []
        for p, v in shape.items():
            r = np.array(self.shape[p])
            if len(v) >= 5 and len(r) >= 5:
                lo, mid, hi = np.nanpercentile(r, (20, 50, 80), axis=0)
                off.append(np.abs(np.nanmedian(np.array(v), 0) - mid) / np.maximum((hi - lo) / 2, 0.5))
        r = np.array(rank[0] + rank[1])
        return (f"far {frechet(w, self.real):6.2f}  {np.mean(db):5.2f} dB  colour {np.mean(colour):4.2f}  plain "
                f"{np.mean(rank[0]):3.0f} {np.mean(rank[1]):3.0f}  weak {np.mean(r < 10):4.0%}  shape "
                f"{np.mean(np.concatenate(off)) if off else np.nan:4.2f}  shim {np.mean(shim):4.2f}  hiss "
                f"{np.mean(hiss):+4.1f}")


@torch.inference_mode()
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("voice")
    a.add_argument("--task", nargs="+", default=["plain"], choices=("plain", "example", "gap"))
    a.add_argument("--push", nargs="+", type=float, default=[1.0])
    a.add_argument("--steps", nargs="+", type=int, default=[8])
    a.add_argument("--diction", nargs="+", type=float, default=[0.7], help="below 0: left open")
    a.add_argument("--sets", nargs="+", default=["it", "de", "fr"])
    a.add_argument("--who", nargs="*", default=[])
    a.add_argument("--n", type=int, default=24)
    a.add_argument("--span", type=int, default=700, help="frames per clip")
    a.add_argument("--save", type=Path)
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    torch.set_num_threads(10)
    if o.device != "cpu":
        from . import polite
        polite.claim()
    net, meta = voice.load(MODELS / f"{o.voice}.pt", o.device)
    voc = vocoder.load(device=o.device)
    tl = Timeline(o.sets)
    held, by = set(meta["held"]), defaultdict(list)
    for c in tl.clips:
        if c["id"] in held and c["n"] > 350 and (not o.who or c["singer"] in o.who):
            by[c["singer"]].append(c)
    clips = [v[k] for k in range(60) for v in by.values() if len(v) > k][: o.n]
    x, cards = Exam(tl, clips, o.span, o.device), hue.Palette.of_voice(meta) if net.shape.hues else None
    nobody = net.ctx.singer.weight[-1][None, None]
    half = [np.concatenate([r[3] for r in x.rows[k::2]]) for k in (0, 1)]
    print(f"{o.voice} at step {meta['step']}: {len(clips)} clips, {len(by)} singers; one half of the recordings "
          f"against the other: far {frechet(*half):.2f}", flush=True)
    sounds = [torch.from_numpy(r[2])[None].to(o.device) for r in x.rows]
    fs = [frames(tl, c["at"], lab["n"], o.device) for lab, c, *_ in x.rows]
    print(f"{'the recordings':44s}", x.marks([r[2] for r in x.rows]), flush=True)
    print(f"{'the recordings through the vocoder':44s}",
          x.marks([voc(mel(w), f["f0"])[0].float().cpu().numpy() for w, f in zip(sounds, fs)]), flush=True)

    def others(c: dict, many: int = 3, size: int = 448) -> list[dict]:
        """Other singing by the same singer, for an example."""
        pool = [d for d in tl.clips if d["singer"] == c["singer"] and d["song"] != c["song"] and d["n"] >= size]
        out = []
        for i in np.random.default_rng(c["at"]).permutation(len(pool))[:many]:
            d = pool[i]
            f = frames(tl, d["at"], size, o.device) | dict(who=nobody.expand(1, size, -1), heard=mel(torch.from_numpy(
                tl.wave(d["at"], size).astype(np.float32) / 32768)[None].to(o.device)))
            out.append(f | dict(lang=torch.full_like(f["lang"], len(LANGS)), bel=torch.full_like(f["bel"], 2),
                                know_tech=torch.zeros(1, device=o.device)))
        return out

    for task, push, steps, plain in itertools.product(o.task, o.push, o.steps, o.diction):
        t, ms, fed, parts = time.time(), [], [], []
        for i, ((lab, c, *_), f, w) in enumerate(zip(x.rows, fs, sounds)):
            n, more = lab["n"], {}
            level = 0 if plain < 0 else 1 + round(254 * plain)
            f = f | dict(clear=torch.where(torch.from_numpy(VOWEL | REST).to(o.device)[f["ph"]], 0, level))
            part = slice(0, n)
            if task != "plain":
                f |= dict(who=nobody.expand(1, n, -1), bel=torch.full_like(f["bel"], 2),
                          know_tech=torch.zeros(1, device=o.device))
            else:
                f |= carded(cards, c["singer"], f)
            if task == "example":
                more = dict(examples=others(c))
            elif task == "gap":
                part = slice(n // 2 - 82, n // 2 + 82)
                known = torch.ones(1, n, device=o.device)
                known[:, part] = 0
                f |= dict(known=known, heard=mel(w)[:, :n])
            ms.append(net.paint(f, steps=steps, push=push, seed=i, size=640 if more else 768, **more))
            fed.append(f)
            parts.append(part)
        who = [r[1]["singer"] for r in x.rows]
        if cards and task == "plain":
            ms = finished(cards, who, ms, fed)
        ys = [voc(m, f["f0"])[0].float().cpu().numpy() for m, f in zip(ms, fed)]
        if o.save:
            for i, (s, w, y) in enumerate(zip(who, sounds, ys)):
                save(o.save / f"{s}-{i}.sung.wav", w[0].cpu().numpy(), SR)
                save(o.save / f"{s}-{i}.{task}-{push:g}-{plain:g}.wav", y, SR)
        t = time.time() - t
        name = f"{task}: push {push:g} steps {steps} diction " + (f"{plain:g}" if plain >= 0 else "open")
        print(f"{name:44s}", x.marks(ys, parts), f" {t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

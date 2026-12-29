"""Change a few notes of a finished rendering; everything else stays the sound it was, sample by sample.

vox.render --keep FILE.npz keeps what is needed for it, and vox.render --after FILE.npz --take EDITED.json sings only
what the take says differently, into what is there. What it does not mention stays as it was in the kept rendering,
and who sings, and how, is in there too.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from . import chain, ornament, phones, take
from .audio import FPS, HOP
from .chain import Link
from .colour import Colour
from .mend import join
from .sing import REST, Style, _runs

if TYPE_CHECKING:
    from .example import Example
    from .sing import Singer

EDGE = 4  # frames beside a change that are sung again with it
ROOM = 350  # frames around it that are listened to
NEAR = 40  # changes that are nearer than this are one


@dataclass
class Kept:
    """A rendering before its long rests were given back."""
    lang: str
    lead: float
    cuts: list[tuple[float, int]]
    gone: list[float]
    row: list[Link]
    said: list[dict]
    take: take.Take  # the full description
    usual: float
    rec: dict
    curves: tuple[np.ndarray, np.ndarray, np.ndarray]  # pitch, level, breath noise, as the take describes them
    frames: dict[str, np.ndarray]
    mel: np.ndarray  # as the voice painted it, without the colour
    y: np.ndarray
    st: Style  # who sang, and how
    # like: an example was heard, and to vox.render which one: file, words, language. models: voice, performer, timing;
    # clock: what OUT.clock.json said
    how: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        about = dict(lang=self.lang, lead=self.lead, cuts=self.cuts, gone=self.gone, row=[asdict(n) for n in self.row],
                     said=self.said, take=asdict(self.take), usual=self.usual, st=asdict(self.st), how=self.how,
                     rec={k: np.asarray(v).tolist() if isinstance(v, list | np.ndarray) else v
                          for k, v in self.rec.items() if k not in ("starts", "codas")})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, about=np.array(json.dumps(about, default=float)), curves=np.array(self.curves), mel=self.mel,
                 y=self.y, **{"_" + k: v for k, v in self.frames.items()})

    def sound(self) -> np.ndarray:
        """With its long rests."""
        y = self.y
        for t, n in reversed(self.cuts):
            y = np.insert(y, round((t + self.lead) * FPS) * HOP, np.zeros(n * HOP, y.dtype))
        return y

    def times(self) -> list[tuple[float, float]]:
        """When every note begins and ends, in seconds from the first beat."""
        off = [g - self.lead for g in self.gone]
        return [(n.at + a, m.at + b if n.end is None else n.end + a) for n, m, a, b in zip(
            self.row, [*self.row[1:], self.row[-1]], off, [*off[1:], 0.0])]

    def opened(self, back: list[int], singer: Singer) -> Kept:
        """The same sound with so many frames of its long rests in it that were left out before."""
        k = replace(self, row=[replace(n) for n in self.row], gone=list(self.gone), rec=dict(self.rec))
        for i in reversed(range(len(back))):
            t, m, more = k.cuts[i][0] + k.lead, back[i], back[i] / FPS
            at = round(t * FPS)
            for j, n in enumerate(k.row):
                if n.start > t:
                    n.at, n.end, k.gone[j] = n.at + more, None if n.end is None else n.end + more, k.gone[j] - more
            k.rec |= dict(n=k.rec["n"] + m, t0=[x + more * (x > t) for x in k.rec["t0"]])
            k.frames = {q: np.insert(v, at, np.full(m, v[at])) if len(v) == len(k.mel) else v
                        for q, v in k.frames.items()}
            k.curves = tuple(np.insert(v, at, np.full(m, v[at])) for v in k.curves)
            k.mel = np.insert(k.mel, at, np.full((m, 1), k.mel.min()), 0)
            k.y = np.insert(k.y, at * HOP, np.zeros(m * HOP))
            k.cuts = [(u + more * (j > i), f - m * (j == i)) for j, (u, f) in enumerate(k.cuts)]
        lab = singer.frames(k.rec, k.lang, k.st)
        k.frames |= {q: lab[q][0].cpu().numpy() for q in ("since", "until")}
        return k

    @staticmethod
    def load(path: str | Path) -> Kept:
        try:
            z = np.load(path)
            d = json.loads(str(z["about"]))
            tone = d["st"].pop("colour", None)
            row = [Link(**n | {k: [(p, s) for p, s in n[k]] for k in ("onset", "tail", "rest")}) for n in d["row"]]
            st = Style(**d["st"], colour=Colour(**tone) if tone else None)
            return Kept(**d | dict(cuts=[(t, n) for t, n in d["cuts"]], row=row, take=take.Take(**d["take"]), st=st),
                        curves=tuple(z["curves"]), mel=z["mel"], y=z["y"],
                        frames={k[1:]: z[k] for k in z.files if k[0] == "_"})
        except (KeyError, TypeError, ValueError, IndexError):
            raise ValueError(f"{path} is not what --keep wrote, or an older version wrote it") from None


def _grown(on: np.ndarray, by: int) -> np.ndarray:
    return np.convolve(on, np.ones(2 * by + 1), "same") > 0


def again(singer: Singer, kept: Kept, wish: take.Take, steps: int = 8, like: Example | None = None
          ) -> tuple[Kept, list[tuple[float, float]]]:
    """The rendering with what the take asks for, and the seconds between which it was sung again. like: the example
    after which it was sung, if there was one."""
    if "like" in kept.how and like is None:
        raise ValueError("this was sung after a recording, and has to hear it again: --like")
    whole, st = kept.take.with_(wish), kept.st
    first = whole.notes[0]["n"]
    row = [replace(n) for n in kept.row]
    hand = take.Hand(whole, row, cuts=list(kept.cuts), lead=kept.lead, gone=kept.gone, words=[], first=first,
                     usual=kept.usual, laid=kept.take.phrases)
    moved = hand.place()
    if any(hand.back):
        kept = kept.opened(hand.back, singer)
    curves, rec, n = kept.curves, kept.rec, kept.rec["n"]
    old = kept.mel, kept.frames | dict(voiced=kept.frames["note"] > 0)  # what a colour is measured on
    if moved:
        n = max(n, int(np.ceil((row[-1].end + 0.3) * FPS)))
        rec = chain.clip(row, n / FPS, rec) | dict(lead=kept.lead)
        n = rec["n"]
        curves = take.move(kept.row, row, kept.said, *curves, kept.usual, n, first)
    b = singer.frames(rec, kept.lang, st)
    b["bel"] = torch.full_like(b["bel"], int(kept.frames["bel"][0]))
    if moved:  # a rest may now be where somebody sang, and the other way
        ph = b["ph"][0].cpu().numpy()
        same = np.arange(n) < len(kept.frames["ph"])
        same[same] = ph[:len(kept.frames["ph"])] == kept.frames["ph"][:n]
        f0, loud, noise = curves
        sil, air = (~same & (ph == phones.ID[p]) for p in (phones.SIL, phones.BREATH))
        loud = np.where(sil, np.minimum(loud, -58), np.where(air, np.minimum(loud, kept.usual - 18), loud))
        noise = np.where(ph == phones.ID[phones.BREATH], noise, np.minimum(noise, loud))  # breaths that were there stay
        curves = f0, loud, np.where(air, np.maximum(noise, loud - 1), noise)
    hand.was = kept.said
    trims = row, hand.ornaments(ornament.style(st.ornaments, kept.lang))
    b |= singer.told(kept.lang, b, *curves, hand, trims, st.seed, st.above)
    b |= {k: torch.from_numpy(np.array(v)).to(singer.dev) for k, v in kept.frames.items() if k == "know_tech"}
    new = {k: v[0].cpu().numpy() for k, v in b.items() if v.ndim == 2 and v.shape[1] == n}
    change = np.zeros(n, bool)
    m = min(n, len(kept.frames["ph"]))
    for k in (new.keys() | kept.frames.keys()) - {"know_tech", "n_since", "n_until"}:  # the voice is not told of these
        if k not in new or k not in kept.frames:  # a leaning that was not there, or is no longer
            v = new.get(k, kept.frames.get(k))
            idle = dict(to=-1).get(k, 0)
            on = np.isfinite(v) & (v != idle)
            change[:min(n, len(v))] |= on[:n]
        else:
            u, v = new[k][:m].astype(float), kept.frames[k][:m].astype(float)
            sung = ~np.isin(new["ph"][:m], REST) if k == "f0" else True  # a breath has no pitch
            change[:m] |= sung & ~((np.abs(u - v) < 1e-3 * (1 + 0.1 * np.abs(v))) | (np.isnan(u) & np.isnan(v)))
    change[m:] = True
    still = new["ph"][:m] == phones.ID[phones.SIL]
    change[:m] &= ~(still & (kept.frames["ph"][:m] == new["ph"][:m]))  # a rest may get longer without a sound
    rest = np.isin(new["ph"], REST)
    y, mel = (np.concatenate([v, np.zeros((k - len(v), *v.shape[1:]), v.dtype) + np.min(v)]) if k > len(v)
              else v[:k].copy() for v, k in ((kept.y, n * HOP), (kept.mel, n)))
    y[len(kept.y):] = 0
    spans: list[list[int]] = []
    for a, c in _runs(_grown(change, EDGE)):
        if spans and a - spans[-1][1] < NEAR:
            spans[-1][1] = c
        else:
            spans.append([a, c])
    told = []
    for a, c in spans:
        # a join in a rest is no join
        a = next((k + 1 for k in range(a, max(-1, a - 30), -1) if rest[k]), a)
        c = next((k for k in range(c, min(n, c + 30)) if rest[k]), c)
        lo, hi = max(0, a - ROOM), min(n, c + ROOM)
        part = {k: v[:, lo:hi] if v.ndim > 1 and v.shape[1] == n else v for k, v in b.items()}
        known = np.ones(hi - lo, np.float32)
        known[a - lo:c - lo] = 0
        z, new_mel = singer.sound(part | dict(
            known=torch.from_numpy(known)[None].to(singer.dev),
            heard=torch.from_numpy(mel[lo:hi]).float()[None].to(singer.dev)), st, steps, like, old)
        mel[a:c] = new_mel[a - lo:c - lo]
        f0 = new["f0"]
        y[lo * HOP:hi * HOP] = join(y[lo * HOP:hi * HOP], z[:(hi - lo) * HOP], (a - lo) * HOP, (c - lo) * HOP,
                                    (float(f0[max(0, a - 2)]), float(f0[min(n - 1, c + 1)])))
        told.append(tuple(x / FPS + sum(k / FPS for t, k in hand.cuts if t + kept.lead < x / FPS) for x in (a, c)))
    full = hand.full(kept.lang, n / FPS + sum(k for _, k in hand.cuts) / FPS)
    for d, e in zip(full.notes, whole.notes):
        if "word" in e:
            d["word"] = e["word"]
    return Kept(kept.lang, kept.lead, hand.cuts, hand.gone, row, hand.said, full, kept.usual, rec, hand.laid_down,
                new | {k: v for k, v in kept.frames.items() if k == "know_tech"}, mel, y, st, kept.how), told


"""The performer: how a singer sings the notes.

From notes, words and style it makes the pitch line around the written notes, the loudness and the
breathiness, frame by frame. Scoops, slides, vibrato that starts late, dips on consonants and
swells are not rules here; they are what the recorded singers do. Like the voice it works by flow
matching, so each seed is another take. And like the voice it can go on from what is there already: it takes up
the manner of an example, or bridges a gap. It can also be told a manner in numbers, see traits.py, and which syllables
carry the words, see stress.py.

It learns the notes and the rests that were sung, not those of the labels, and nothing from places where the level of a
vowel breaks down, see notes.py.

    python -m vox.perform NAME --sets it de ... [--steps 40000]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Collection
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from . import phones, polite, stress
from .audio import FPS
from .data import LANGS, Timeline
from .mmconv import ROWS
from .muon import Muon
from .nets import Block, sinusoid
from .pack import rows
from .paths import MODELS, need
from .voice import Context, _flat, _stretch

BEND = 0.5  # semitones; below this the pitch axis is linear, above it logarithmic
USUAL = -21.0  # dB of a vowel, the middle of the recorded clips
LATE, EARLY, ENOUGH = 25, 10, 35  # frames of a note before and after what counts as held, and how many it takes
STEADY = LATE + EARLY + ENOUGH + 1  # frames of the shortest note of which it is known how wide its vibrato is
# the lowest and the highest note where a singer is at home, and how wide the vibrato of such notes gets in the warmer
# quarter of the recordings, in semitones either side
SINGERS: dict[str, list[float]] = json.loads((Path(__file__).parent / "singers.json").read_text("utf-8"))
KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "f0", "voiced", "loud", "noise", "note",
        "note_prev", "note_next", "n_since", "n_until", "tech", "singer", "lang", "bel", "ok",
        "n_loud", "n_vib", "n_ok", "tech_said", "whole", "clip", "stress")
SAID = {-1.0: 1, 0.0: 2, 0.5: 3, 1.0: 4}  # how much a syllable carries, as the network is told it; 0: nobody says
# against learning the few classical singers by heart, who are heard two or three times as often as the others
DROP = 0.1  # share of a block that is left out
HIDE = 0.5  # share of the rows in which nobody says who sings, only how
CORE = [p in phones.SYLLABIC for p in phones.SYMBOLS]


@dataclass
class Shape:
    singers: int
    dim: int = 384
    heads: int = 6
    enc: int = 3
    dec: int = 7
    fold: int = 4
    line: int = 0  # over how many frames the steps from note to note are rounded, see Performer.line
    traits: int = 0  # how many numbers of a manner it can be told
    stress: int = 0  # whether it can be told which syllables carry the words
    moves: int = 0  # how many things it can be told of a single note, see traits.EACH
    late: float = 1.0  # above 1 the steps of the singing are narrower towards the end, where the fine detail is made
    level: float = 0.0  # dB in which the level of a vowel is counted, softer sounds more coarsely; 0: 12 dB for all
    much: float = 2.0  # how far the traits that are asked for move the singing, 1 as learnt, see Performer.sing


def swings(semis: np.ndarray, held: np.ndarray, note: np.ndarray, since: np.ndarray, least: int = 45
           ) -> list[tuple[int, float]]:
    """Of every note of so many frames its length and how wide its vibrato is, in semitones either side.

    held: where a vowel is sung; since: frames since the note began."""
    rows = []
    edge = np.flatnonzero(np.r_[True, (np.diff(note) != 0) | (since[1:] == 0) | (np.diff(held.astype(int)) != 0), True])
    for a, b in zip(edge, edge[1:]):
        if held[a] and b - a >= least:  # the strongest line from 3.5 to 8.5 turns a second, slides left out
            w, t = np.hanning(b - a - 12), np.linspace(-1, 1, b - a - 12)
            x = semis[a + 8:b - 4]
            line = np.abs(np.fft.rfft((x - np.polyval(np.polyfit(t, x, 3), t)) * w, 1024)) * 2 / w.sum()
            rows.append((b - a, float(line[round(3.5 * 1024 / FPS):round(8.5 * 1024 / FPS)].max())))
    return rows


def swing(semis: np.ndarray, held: np.ndarray, note: np.ndarray, since: np.ndarray, least: int = 45) -> float | None:
    """The width that half of the time sung on longer notes has. None if there are none."""
    rows = swings(semis, held, note, since, least)
    if not rows:
        return None
    n, size = np.array(sorted(rows, key=lambda r: r[1])).T
    n = n - 12
    return float(size[np.searchsorted(np.cumsum(n), n.sum() / 2)])


def habit(tl: Timeline, singer: str) -> list[float | None]:
    """Of a singer in the recordings what SINGERS says of the ones the performer comes with."""
    vowel = [phones.ID[p] for p in phones.SYLLABIC]
    notes, width = [], []
    for c in tl.clips:
        if c["singer"] == singer:
            ph, voiced, note, since, f0 = (np.asarray(tl.f[k][c["at"]:c["at"] + c["n"]])
                                           for k in ("ph", "voiced", "note", "n_since", "f0"))
            notes.append(note[note > 0].astype(int))
            width.append(swing(69 + 12 * np.log2(f0 / 440), np.isin(ph, vowel) & (voiced > 0), note.astype(int),
                               since.astype(int), STEADY))
    width = [w for w in width if w is not None]
    low, high = np.percentile(np.concatenate(notes), [1, 99])
    return [int(low), int(high), round(float(np.percentile(width, 75)), 2) if width else None]


def prepare(tl: Timeline, only: Collection[str] | None = None) -> None:
    """The timeline as the performer learns it: the notes that were sung, and what is known of each of them. only: the
    ids of the clips that matter, which saves time."""
    from .notes import renote
    renote(tl, only)
    summarise(tl)
    size = [c["n"] for c in tl.clips]
    tl.f["clip"] = np.repeat(np.arange(len(size), dtype="i4"), size)
    said = [carried(c, c.get("txt", []), c["lang"])[rows(c, c["n"])] for c in tl.clips]
    tl.f["stress"] = np.concatenate(said).astype("u1")


def carried(c: dict, words: list[str], lang: str, own: dict[str, int] | None = None) -> np.ndarray:
    """For every row in the labels of a clip, or of a plan, how much its syllable carries the word, by SAID. Consonants
    go with the vowel after them, at the end of a word with the one before. own: see stress.of."""
    out, by = np.zeros(len(c["ph"]), int), {}
    for i, w in enumerate(c["word"] if words and lang in (*stress.RULES, "en", "fr", "ru") else ()):
        by.setdefault(w, []).append(i)
    for w, at in by.items():
        core = [i for k, i in enumerate(at) if c["ph"][i] in phones.SYLLABIC and (
            not k or c["ph"][at[k - 1]] != c["ph"][i])]
        said = stress.of(words[w], lang, [c["ph"][i] for i in core], own) if w >= 0 and core else None
        if said:
            for i in at:
                k = np.searchsorted(core, i, "right" if c["ph"][i] in phones.SYLLABIC else "left")
                out[i] = SAID[said[min(k - (c["ph"][i] in phones.SYLLABIC), len(core) - 1)]]
    return out


def summarise(tl: Timeline) -> None:
    """Per note: mean loudness, vibrato size in semitones (-1 unknown), and whether to trust it."""
    f = tl.f
    for c in tl.clips:
        if c.get("tuning"):  # recorded above or below 440 Hz: that is not the singer's doing
            f["f0"][c["at"]:c["at"] + c["n"]] *= 2 ** (-c["tuning"] / 12)
    first = np.flatnonzero((f["n_since"] == 0) | (np.arange(tl.n) == 0))
    n = np.diff(np.append(first, tl.n))
    on = (f["voiced"] > 0) & (f["note"] > 0)
    semis = 69 + 12 * np.log2(f["f0"] / 440)
    off = np.where(on, semis - f["note"], 0.0)

    def mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x * w, first) / np.maximum(np.add.reduceat(w.astype(float), first), 1)

    k = 9  # a 0.21 s window averages a vibrato cycle away
    c = np.cumsum(np.concatenate([np.zeros(k + 1), semis, np.zeros(k)]))
    slow = (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
    steady = on & (f["n_since"] > LATE) & (f["n_until"] > EARLY)
    wave = np.sqrt(2 * mean((semis - slow[: tl.n]) ** 2, steady))
    wave[np.add.reduceat(steady.astype(int), first) < ENOUGH] = -1
    held = np.add.reduceat(on.astype(int), first)
    bias = mean(off, on & (f["n_since"] > 8))
    f["n_loud"] = np.repeat(mean(f["loud"].astype(float), on), n).astype("f4")
    f["n_vib"] = np.repeat(wave.clip(-1, 2), n).astype("f4")
    f["n_ok"] = np.repeat((held > 4) & (np.abs(bias) < 0.8), n).astype("u1")


class Performer(nn.Module):
    def __init__(self, shape: Shape) -> None:
        super().__init__()
        d, k = shape.dim, shape.fold
        self.shape = shape
        self.ctx = Context(d, shape.singers)
        self.pitch = nn.Linear(32, d)
        self.notes = nn.Sequential(nn.Linear(13, d), nn.SiLU(), nn.Linear(d, d))
        self.plan = nn.Linear(4, d, bias=False)
        self.given = nn.Linear(4, d, bias=False)  # curves that are there already
        self.traits = nn.Linear(2 * shape.traits, d, bias=False) if shape.traits else None
        self.stress = nn.Embedding(len(SAID) + 1, d) if shape.stress else None
        self.moves = nn.Linear(2 * shape.moves, d, bias=False) if shape.moves else None
        self.fold = nn.Linear(k * d, d, bias=False)
        self.enc = nn.ModuleList(Block(d, shape.heads, drop=DROP) for _ in range(shape.enc))
        self.inp = nn.Linear(k * 3, d)
        self.time = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.dec = nn.ModuleList(Block(d, shape.heads, cond=d, drop=DROP) for _ in range(shape.dec))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, k * 3)
        for m in (self.head, self.traits, self.stress, self.moves):  # one that learnt without them begins as it was
            if m is not None:
                nn.init.zeros_(m.weight)

    def listen(self, b: dict[str, Tensor]) -> Tensor:
        n = len(b["ph"])
        yes = torch.ones(n, device=b["ph"].device)
        note, before, after = (b[k].float() for k in ("note", "note_prev", "note_next"))
        on, on0, on1 = note > 0, before > 0, after > 0
        step = torch.stack((
            torch.where(on & on0, before - note, 0) / 6, torch.where(on & on1, after - note, 0) / 6,
            torch.where(on & on0, (before - note).clamp(-2, 2), 0) / 2,
            torch.where(on & on1, (after - note).clamp(-2, 2), 0) / 2,
            on.float(), on0.float(), on1.float()), -1)
        place = Context.position(b["n_since"], b["n_until"])[..., [0, 1, 2, 3, 4, 5]]
        x = self.ctx.frames(b) + self.ctx.lang(b["lang"].long())
        x = x + self.ctx.tech(self.ctx.bits(b["tech"], b["bel"], b.get("know_tech", yes)))
        x = x + (b["who"] if "who" in b else self.ctx.singer(b["singer"].long()))
        x = x + self.pitch(sinusoid((note - 57) / 12, 32, 24.0) * on[..., None])
        x = x + self.notes(torch.cat((step, place), -1))
        kl, kv = (k if k.ndim > 1 else k[:, None] for k in (b.get("know_level", yes), b.get("know_vib", yes)))
        kl, kv = kl * on, kv * (b["n_vib"] >= 0) * on
        x = x + self.plan(torch.stack(((b["n_loud"] + 20) / 8 * kl, kl,
                                       (b["n_vib"] - 0.3) / 0.3 * kv, kv), -1))
        if "known" in b:
            k = b["known"][..., None].float()
            x = x + self.given(torch.cat((b["given"] * k, k), -1))
        for net, what in ((self.traits, "traits"), (self.moves, "moves")):
            if net is not None and what in b:
                k = b[f"know_{what}"].float()
                x = x + net(torch.cat((b[what] * k, k), -1))
        if self.stress is not None:
            x = x + self.stress(b["stress"].long() if "stress" in b else torch.zeros_like(b["ph"]).long())
        x = self.fold(x.reshape(n, -1, self.shape.fold * x.shape[-1]))
        for blk in self.enc:
            x = blk(x)
        return x

    def velocity(self, xt: Tensor, t: Tensor, h: Tensor) -> Tensor:
        c = self.time(sinusoid(t, 256))[:, None]
        x = self.inp(xt.reshape(len(xt), -1, self.shape.fold * 3)) + h
        for blk in self.dec:
            x = blk(x, c)
        return self.head(self.norm(x)).view(xt.shape)

    def line(self, note: Tensor, cut: Tensor | None = None) -> Tensor:
        """The written notes as one line. In it a step takes as long as singers take for it, so that the distance of
        the pitch from it does not jump where a note begins. cut: frames of every row that belong to something else."""
        n, on = self.shape.line, (note > 0).float()
        if not n:
            return note.float()
        k = torch.hann_window(n + 2, periodic=False, device=note.device)[None, None, 1:-1]
        first = torch.arange(note.shape[1], device=note.device) < (0 if cut is None else cut[:, None])
        out = torch.zeros(note.shape, device=note.device)
        with torch.autocast(note.device.type, enabled=False):  # half precision is a quarter tone here
            for part in (on * first, on * ~first):
                w = nn.functional.conv1d(part[:, None], k, padding=n // 2)[:, 0]
                out += part * nn.functional.conv1d((note * part)[:, None], k, padding=n // 2)[:, 0] / w.clamp(min=1e-6)
        return out

    def pack(self, b: dict[str, Tensor]) -> Tensor:
        note = b["note"].float()
        off = torch.where(note > 0, 69 + 12 * torch.log2(b["f0"] / 440) - self.line(note, b.get("cut")), 0)
        off = off.clamp(-14, 14)
        loud, noise = b["loud"].float(), b["noise"].float()
        return torch.stack((torch.asinh(off / BEND), self.count(loud), (noise - loud + 18) / 8), -1)

    def count(self, loud: Tensor) -> Tensor:
        """dB as the network counts them."""
        fine = self.shape.level
        return torch.asinh((loud - USUAL) / fine) if fine else (loud + 25) / 12

    def decibels(self, x: Tensor) -> Tensor:
        fine = self.shape.level
        return torch.sinh(x.clamp(-6, 6)) * fine + USUAL if fine else x * 12 - 25

    @staticmethod
    def times(n: int, device: torch.device) -> Tensor:
        """How far on its way from noise to curve every row of a batch is looked at. Three in ten near the beginning:
        there it is decided what the whole will be like, how loud, how wide, how true, and only there what is told of
        that has a say. Three around the middle, and four mostly near the end, where the fine movement is made."""
        x, which = torch.rand(n, device=device), torch.rand(n, device=device)
        middle = torch.sigmoid(torch.randn(n, device=device))
        return torch.where(which < 0.3, 0.3 * x ** 2, torch.where(which < 0.6, middle, 1 - x ** 2))

    def loss(self, b: dict[str, Tensor]) -> Tensor:
        x1 = self.pack(b)
        t = self.times(len(x1), x1.device)
        x0 = torch.randn_like(x1)
        s = t[:, None, None]
        v = self.velocity(s * x1 + (1 - s) * x0, t, self.listen(b | dict(given=x1)))
        good = (b["ok"] > 0) & b["use"]
        tune, level = good & (b["note"] > 0) & (b["n_ok"] > 0), good & (b["whole"] > 0)
        # outside the vowels the voice does not listen to the level, see sing.told
        level = level * (0.3 + 0.7 * torch.tensor(CORE, device=x1.device)[b["ph"].long()])
        w = torch.stack((tune * (0.1 + 1.9 * b["voiced"].float()), level, level * 0.5), -1)
        if "known" in b:  # what is given need not be sung
            w = w * (1 - b["known"][..., None])
        return ((v.float() - (x1 - x0)).square() * w).sum() / w.sum()

    @torch.inference_mode()
    def sing(self, b: dict[str, Tensor], steps: int = 32, seed: int = 0, heat: float = 1.0, takes: int = 1,
             size: int = 768, lap: int = 256, example: dict[str, Tensor] | None = None, much: float | None = None
             ) -> tuple[Tensor, Tensor, Tensor]:
        """Pitch offset in semitones, loudness and noise level in dB, (takes, T) each, for a (1, T) score.

        Long pieces are sung in overlapping windows that agree on every step. Where b["known"] is 1 the curves
        (f0, loud, noise) are taken as they are. example: the frames of another performance with its curves; the
        singing goes on in its manner. much: it tends to do only a part of what the traits say, for the notes, the
        language and all else tell it who sings; with 2 they move it twice as far, those that b["asked"] marks, or all
        of them without it. None: as its Shape has it.
        """
        n, k = b["ph"].shape[1], self.shape.fold
        much = self.shape.much if much is None else much
        full = max(size, -(-n // k) * k)
        dev = b["note"].device
        p = 0
        if "known" in b or example is not None:
            b = b | dict(given=self.pack(b) if "known" in b else torch.zeros((1, n, 3), device=dev),
                         known=b.get("known", torch.zeros(1, n, device=dev)))
        b = {q: _stretch(v, full) if v.ndim >= 2 else v for q, v in b.items()}
        if "known" in b:
            b["known"] = b["known"].clone()
            b["known"][:, n:] = 0
        old: dict[str, Tensor] = {}
        if example is not None:
            p = example["ph"].shape[1] // k * k
            old = {q: _flat(example, q, v, p) for q, v in b.items()}
            old |= dict(given=self.pack(example)[:, :p].to(dev), known=torch.ones(1, p, device=dev))
        at = sorted({*range(0, full - size, size - lap), full - size})
        rows = {q: torch.cat([torch.cat((old[q], v[:, a:a + size]), 1) if p else v[:, a:a + size] for a in at])
                if v.ndim >= 2 else v.expand(len(at)) for q, v in b.items()}
        h, bare = self.listen(rows).repeat_interleave(takes, 0), None
        if much != 1 and "traits" in rows and (asked := rows.get("asked", rows["know_traits"]).bool()).any():
            rest = dict(know_traits=rows["know_traits"].bool() & ~asked)
            bare = self.listen(rows | rest).repeat_interleave(takes, 0)
        g = torch.Generator(dev).manual_seed(seed)
        x0 = torch.randn((takes, full, 3), device=dev, generator=g) * heat
        x = x0
        w = (torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).clamp(max=lap) / lap).to(x)[:, None]
        known = None
        if "known" in rows:
            known, given = (rows[q].repeat_interleave(takes, 0) for q in ("known", "given"))
            known = known[..., None] > 0
            first = torch.randn((takes, p, 3), device=dev, generator=g)
            noise = torch.cat([torch.cat((first, x0[:, a:a + size]), 1) for a in at])

        def velocity(x: Tensor, t: Tensor) -> Tensor:
            xs = torch.cat([x[:, a:a + size] for a in at])
            if known is not None:
                xs = torch.where(known, t * given + (1 - t) * noise, torch.nn.functional.pad(xs, (0, 0, p, 0)))
            most = ROWS // (size + p)  # windows at once, see mmconv

            def of(h: Tensor) -> Tensor:
                return torch.cat([self.velocity(q, t[None], u) for q, u in zip(xs.split(most), h.split(most))]).float()

            v = of(h)
            if bare is not None:
                v = v + (much - 1) * (v - of(bare))
            v = v[:, p:].chunk(len(at))
            y, z = torch.zeros_like(x), torch.zeros_like(x)
            for a, part in zip(at, v):
                y[:, a:a + size] += part * w
                z[:, a:a + size] += w
            return y / z

        ts = torch.linspace(0, 1, steps + 1, device=x.device)
        if self.shape.late != 1:
            ts = 1 - (1 - ts) ** self.shape.late
        for a, c in zip(ts[:-1], ts[1:]):  # midpoint rule
            m = (a + c) / 2
            x = x + (c - a) * velocity(x + (m - a) * velocity(x, a), m)
        if "known" in b:
            x = torch.where(b["known"][..., None] > 0, b["given"], x)
        off, loud, noise = x[:, :n].unbind(-1)
        loud, note = self.decibels(loud), b["note"][:, :n].float()
        off = torch.sinh(off) * BEND + (self.line(note) - note)
        return off, loud, torch.minimum(noise * 8 - 18 + loud, loud)


def load(name: str, device: str = "cuda") -> tuple[Performer, dict]:
    d = torch.load(need(MODELS / f"{name}.pt"), map_location="cpu", weights_only=True)
    m = Performer(Shape(**d.pop("shape")))
    m.load_state_dict(d.pop("net"))
    return m.to(device).eval(), d


def grow(state: dict, singers: list[str], had: list[str], shape: Shape) -> tuple[Shape, dict[str, Tensor]]:
    """The weights of a performer for other singers than it had. Whoever is new begins as "somebody"."""
    who = state["ctx.singer.weight"]
    state["ctx.singer.weight"] = torch.stack([who[had.index(s)] if s in had else who[-1] for s in singers] + [who[-1]])
    return replace(shape, singers=len(singers)), state


def exam(tl: Timeline, held: set[str], size: int, rows: int = 72, dev: str = "cuda") -> list[dict[str, Tensor]]:
    """Fixed windows of clips the performer never learns from, sung by the named singer without further wishes."""
    c = [c for c in tl.clips if c["id"] in held and c["n"] > size // 2 and c["at"] + size <= tl.end(c)]
    c = [c[i] for i in np.linspace(0, len(c) - 1, min(rows, len(c))).astype(int)]
    out = []
    for i in range(0, len(c) // 24 * 24, 24):
        part = c[i:i + 24]
        b = {k: v.to(dev) for k, v in tl.window([x["at"] for x in part], size, KEYS, sound=False).items()}
        end = torch.tensor([x["n"] for x in part], device=dev)[:, None]
        none = torch.zeros(len(part), device=dev)
        out.append(b | dict(use=torch.arange(size, device=dev)[None] < end, know_level=none, know_vib=none,
                            know_tech=b["tech_said"][:, 0].float()))
    return out


def hint(x: Tensor, cut: Tensor) -> tuple[Tensor, Tensor]:
    """Which of the traits of every frame, (rows, frames, traits), a row is told while it learns: in half of them none,
    in the others most. What a row begins with, before cut, is told apart from the rest."""
    n, size, k = x.shape
    some = (torch.rand(n, 2, k, device=x.device) < 0.7) & (torch.rand(n, 2, 1, device=x.device) < 0.5)
    late = (torch.arange(size, device=x.device) >= cut[:, None]).long()
    return x.nan_to_num(), some.gather(1, late[..., None].expand(-1, -1, k)) & x.isfinite()


def notewise(note: Tensor, since: Tensor, kinds: int) -> Tensor:
    """Which facts about its single notes a row is told while it learns, (rows, frames, kinds): of every kind in half of
    the rows nothing, in a quarter all, in a quarter that of most notes."""
    note, since = note.long(), since.long()  # a card compares no short whole numbers
    new = torch.nn.functional.pad((note[:, 1:] != note[:, :-1]) | (since[:, 1:] < since[:, :-1]), (1, 0))
    which = new.cumsum(1)[..., None].expand(-1, -1, kinds)
    row = torch.rand(len(note), 1, kinds, device=note.device)
    most = torch.rand(len(note), int(which.max()) + 1, kinds, device=note.device) < 0.7
    return (row < 0.25) | (row < 0.5) & most.gather(1, which)


def usually(x: np.ndarray, tl: Timeline, singer: str) -> list[float]:
    """The traits of a singer, (clips, traits) for all of them: the middle of the clips; 0 where there are none."""
    mine = x[[c["singer"] == singer for c in tl.clips]]
    return [round(float(np.median(v[np.isfinite(v)])), 3) if np.isfinite(v).any() else 0.0 for v in mine.T]


@torch.no_grad()
def mark(net: Performer, papers: list[dict[str, Tensor]]) -> float:
    """Loss on the exam with the same noise every time."""
    dev = net.head.weight.device
    with torch.random.fork_rng(), torch.autocast(dev.type, torch.bfloat16):
        torch.manual_seed(0)
        total = sum(net.loss(b).item() for b in papers for _ in range(4))
    return total / max(1, len(papers)) / 4


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--steps", type=int, default=40000)
    a.add_argument("--batch", type=int, default=36)
    a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--start", default="", help="begin with this performer")
    a.add_argument("--new", nargs="*", default=[], help="singers who get half of the time")
    o = a.parse_args()
    from .traits import EACH, KEY, TRAITS, table
    tl = Timeline(o.sets)
    prepare(tl)
    manner = table(tl)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        polite.claim()
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 60 == 7}
    shape, weights = Shape(len(tl.singers), line=13, traits=len(TRAITS), stress=1, moves=len(EACH), late=2.0,
                           level=4.0), None
    if o.start:
        d = torch.load(need(MODELS / f"{o.start}.pt"), map_location="cpu", weights_only=True)
        shape, weights = grow(d["net"], tl.singers, d["singers"], Shape(**d["shape"]))
    net = Performer(shape).to(dev)
    if weights:
        net.load_state_dict(weights)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    mean, saves = copy.deepcopy(ema), 0  # of the saves in the last quarter, each of which knows more songs by heart
    for blk in (*net.enc, *net.dec):
        blk.compile()
    opt = Muon(net, o.lr)
    from .train_voice import CLASSICAL, gaps
    size, pairs, gap = 1024, o.batch // 4, o.batch // 5  # rows that go on from something else, and with a gap
    rng = np.random.default_rng(1)
    weight = tl.half(o.new, CLASSICAL | tl.weight) if o.new else CLASSICAL | tl.weight
    feed = tl.batches(size, o.batch, 1, (*KEYS, "moves"), sound=False, weight=weight, held=held, pairs=pairs,
                      device=dev)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M, {tl.n / 86.13 / 3600:.1f} h, trusted"
          f" notes {tl.f['n_ok'][tl.f['note'] > 0].mean():.3f}", flush=True)
    bel = {c["id"] for c in tl.clips if c["method"] == "bel canto"}
    papers, best = [exam(tl, ids, size, dev=dev) for ids in (held, held & bel)], math.inf
    habits = {s: habit(tl, s) for s in o.new}
    usual = {s: usually(manner, tl, s) for s in tl.singers}
    told, higher = (torch.from_numpy(np.asarray(x, "f4")).to(dev) for x in (manner, KEY))

    def save(which: Performer, path) -> None:
        torch.save(dict(shape=asdict(net.shape), net=which.state_dict(), singers=tl.singers, step=i, held=sorted(held),
                        habits=habits, traits=usual), path)

    run, t0 = 0.0, time.time()
    for i in range(o.steps):
        rise = min(1, (i + 1) / min(500, max(1, o.steps // 8)))
        opt.set_lr(o.lr * rise * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / o.steps))))
        b = next(feed)
        n = len(b["ph"])
        single = notewise(b["note"], b["n_since"], 2 + len(EACH))
        know = dict(know_tech=(torch.rand(n, device=dev) < 0.8).float() * b["tech_said"][:, -1],
                    know_level=single[..., 0].float(), know_vib=single[..., 1].float(),
                    know_moves=single[..., 2:] & b["moves"].isfinite(), moves=b["moves"].float().nan_to_num())
        move = torch.randint(-3, 4, (n, 1), device=dev)  # the same line in another key
        for k in ("note", "note_prev", "note_next"):
            v = b[k].long()
            b[k] = torch.where(v > 0, v + move, 0)
        b["f0"] = b["f0"] * 2 ** (move / 12)
        b["lang"] = torch.where(torch.rand(n, 1, device=dev) < 0.3, len(LANGS), b["lang"].long())
        there = torch.zeros((n, size), device=dev)
        there[:pairs] = (torch.arange(size, device=dev)[None] < b["cut"][:pairs, None]).float()
        there[pairs:pairs + gap] = gaps(rng, gap, size).to(dev)
        b["known"] = there
        hide = torch.full((n, 1), HIDE, device=dev)  # whose manner it is: mostly hidden where it can be seen
        hide[:pairs + gap] = 0.6
        b["singer"] = torch.where(torch.rand(n, 1, device=dev) < hide, len(tl.singers), b["singer"].long())
        b["traits"], b["know_traits"] = hint(told[b["clip"].long()] + move[..., None] * higher, b["cut"])
        b["stress"] = torch.where(torch.rand(n, 1, device=dev) < 0.3, 0, b["stress"].long())
        with torch.autocast(dev, torch.bfloat16):
            loss = net.loss(b | know)
        opt.zero()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            k = min(0.9995, (i + 1) / (i + 20))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - k)
        if i % 100 == 0 and dev == "cuda":
            polite.wait()
        if i % 10 == 0:
            run = loss.item() if i == 0 else 0.98 * run + 0.02 * loss.item()
        if i % 1000 == 0:
            print(i, round(run, 4), f"{time.time() - t0:.0f}s", flush=True)
        if i % 2000 == 1999 or i == o.steps - 1:
            m = [mark(ema, p) for p in papers]
            print(i, f"held-out {m[0]:.4f}, classical {m[1]:.4f}", flush=True)
            if sum(m) < best:
                best = sum(m)
                save(ema, MODELS / f"{o.name}.best.pt")
            if i + 1 >= 0.75 * o.steps:
                saves += 1
                torch._foreach_lerp_(list(mean.parameters()), list(ema.parameters()), 1 / saves)
                m = [mark(mean, p) for p in papers]
                print(f"the mean of {saves}: held-out {m[0]:.4f}, classical {m[1]:.4f}", flush=True)
            save(mean if saves else ema, MODELS / f"{o.name}.pt")
    print("done")


if __name__ == "__main__":
    main()

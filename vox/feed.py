"""Batches made ahead by many processes, for a machine whose TPU learns faster than one processor can prepare.

Every process draws and prepares whole batches with train_voice.prepare(), so there is one definition of what the voice
learns from. Through shared memory they reach the program that learns as a few large arrays: a TPU takes those quickly,
and many small ones slowly.
"""

from __future__ import annotations

import gc
import mmap
import multiprocessing as mp
import queue
from collections.abc import Mapping

import numpy as np
import torch

from .audio import MELS
from .data import Timeline
from .hue import HUES, NAMES, Palette
from .train_voice import KEYS, SIZE, TASKS, TOLD, ends, prepare

FRAME = ("since", "until", "f0", "loud", "noise", "know_loud", "know_noise", "know_words")
LABEL = ("ph", "ph_prev", "ph_next", "clear", "bel", "lang", "singer", "tech", "true")  # true: what was sung
CLIP = ("shift", "told", "know_tech", "air")
CARD = dict(hue=("hue", "know_hue"), facts=("facts", "know_facts"))  # only if the voice is told cards
USUAL = dict(know_words=1.0, told=1.0, air=0.0)  # what a batch means that says nothing about it


def shapes(n: int, t: int = SIZE, cards: bool = False) -> dict[str, tuple[tuple[int, ...], str]]:
    more = dict(hue=((2, n, t, HUES), "f2"), facts=((2, n, 1, len(NAMES)), "f4"),
                wash=((n, t, MELS), "f2")) if cards else {}
    return dict(frame=((len(FRAME), n, t), "f4"), label=((len(LABEL), n, t), "u1"), clip=((len(CLIP), n), "f4"),
                mel=((2, n, t, MELS), "f4"),  # what is painted, what is heard
                much=((2, n, t, MELS), "f2"), **more)  # how much of it is known, how much it counts


def pack(b: Mapping, m: torch.Tensor, use: torch.Tensor, out: dict[str, np.ndarray] | None = None
         ) -> dict[str, np.ndarray]:
    """What prepare() or exam() gives, as few large arrays; `out` are arrays to write into."""
    n, t = b["ph"].shape
    out = out or {k: np.empty(s, d) for k, (s, d) in shapes(n, t, "hue" in b).items()}
    b = dict(b) | {k: torch.full((n,), v) for k, v in USUAL.items() if k not in b}
    b.setdefault("true", b["ph"])

    def lay(to: np.ndarray, v: torch.Tensor, ndim: int) -> None:
        v = v.detach().numpy()
        to[...] = v.reshape(v.shape + (1,) * (ndim - v.ndim))

    for name, keys in dict(frame=FRAME, label=LABEL, clip=CLIP).items():
        for i, k in enumerate(keys):
            lay(out[name][i], b[k], 1 if name == "clip" else 2)
    for name, keys in CARD.items():
        if name in out:
            for i, k in enumerate(keys):
                lay(out[name][i], b[k], 3)
    if "wash" in out:
        lay(out["wash"], b["wash"], 3)
    lay(out["mel"][0], m, 3)
    lay(out["much"][1], use, 3)
    if "known" in b:
        lay(out["mel"][1], b["heard"], 3)
        lay(out["much"][0], b["known"], 3)
    else:  # nothing is heard: to the voice the same as silence that nobody calls known
        out["mel"][1] = out["much"][0] = 0
    return out


def unpack(x: Mapping) -> tuple[dict, object, object]:
    """The batch again, by name, from arrays of any kind: b, m, use."""
    b = {k: x[name][i] for name, keys in (dict(frame=FRAME, label=LABEL, clip=CLIP) | CARD).items() if name in x
         for i, k in enumerate(keys)}
    return b | {k: x[k] for k in ("wash",) if k in x} | dict(
        heard=x["mel"][1], known=x["much"][0]), x["mel"][0], x["much"][1]


class Feed:
    """Make it before anything touches the TPU: its libraries do not survive a fork."""

    def __init__(self, tl: Timeline, held: set[str], weight: dict[str, float], batch: int, workers: int, seed: int,
                 cards: Palette | None = None, spare: int = 8) -> None:
        self.tl, self.held, self.weight, self.batch, self.seed, self.cards = tl, held, weight, batch, seed, cards
        want = shapes(batch, cards=bool(cards))
        size = sum(int(np.prod(s)) * np.dtype(d).itemsize for s, d in want.values())
        self.slots = []
        for _ in range(workers + spare):
            room, at = mmap.mmap(-1, size), 0
            slot = {}
            for k, (s, d) in want.items():
                slot[k] = np.frombuffer(room, d, int(np.prod(s)), at).reshape(s)
                at += slot[k].nbytes
            self.slots.append(slot)
        # a clip's own labels are in the timeline by now; without them the processes share nearly all memory
        tl.clips = [{k: c[k] for k in ("id", "set", "singer", "at", "n")} for c in tl.clips]
        gc.collect()
        gc.freeze()
        fork = mp.get_context("fork")
        self.free, self.full = fork.Queue(), fork.Queue()
        for i in range(len(self.slots)):
            self.free.put(i)
        self.hands = [fork.Process(target=self._work, args=(k,), daemon=True) for k in range(workers)]
        for h in self.hands:
            h.start()

    def _work(self, k: int) -> None:
        torch.set_num_threads(1)
        seed = [self.seed, k]
        rng, dice = np.random.default_rng(seed), torch.Generator().manual_seed(int(rng_seed(seed)))
        tasks = ends(self.batch, TOLD if self.cards else TASKS)
        raw = self.tl.batches(SIZE, self.batch, int(rng_seed([*seed, 1])), KEYS, weight=self.weight, held=self.held,
                              pairs=tasks[0], apart=range(*tasks[2:]), ahead=1, device="cpu")
        while True:
            w = next(raw)
            b, m, use = prepare(w, rng, len(self.tl.singers), dice, self.cards)
            i = self.free.get()
            pack(b | dict(true=w["ph"]), m, use, self.slots[i])
            self.full.put(i)

    def next(self) -> tuple[int, dict[str, np.ndarray]]:
        """A finished batch and the number of its slot; give(number) when it has been copied."""
        while True:
            try:
                i = self.full.get(timeout=30)
                return i, self.slots[i]
            except queue.Empty:
                if dead := [h.exitcode for h in self.hands if not h.is_alive()]:
                    raise RuntimeError(f"{len(dead)} of the processes that prepare batches ended: {dead}") from None

    def give(self, i: int) -> None:
        self.free.put(i)

    def ready(self) -> int:
        return self.full.qsize()

    def close(self) -> None:
        for h in self.hands:
            h.terminate()


def rng_seed(x: list[int]) -> int:
    return int(np.random.SeedSequence(x).generate_state(1)[0])

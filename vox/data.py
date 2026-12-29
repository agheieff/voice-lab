"""Random windows of the packed timeline."""

from __future__ import annotations

import json
import os
import queue
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .audio import FPS, HOP
from .pack import FRAME
from .paths import SETS
from .phones import SYLLABIC, SYMBOLS

LANGS = ["it", "de", "fr", "es", "en", "ru", "ja", "ko", "zh", "la"]


class Timeline:
    """Several sets laid end to end. Small facts live in memory, the waveform stays on disk."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.apart = None  # vox.apart.Apart: some of the singing again, as it was taken out of an orchestra
        self.files, self.clips, parts, base = [], [], {k: [] for k in FRAME}, 0
        self.readers = ThreadPoolExecutor(4)
        self._wave_locks = [threading.Lock() for _ in names]
        self.base = []
        for s in names:
            d = SETS / s
            n = (d / "wave.i16").stat().st_size // (2 * HOP)
            for k, t in FRAME.items():
                a = np.fromfile(d / f"{k}.bin", t)
                assert len(a) == n, (s, k, len(a), n)
                parts[k].append(a)
            for c in json.loads((d / "clips.json").read_text("utf-8")):
                self.clips.append(c | dict(set=s, at=c["at"] + base))
            self.files.append(open(d / "wave.i16", "rb"))
            self.base.append(base)
            base += n
        self.n = base
        self.f = {k: np.concatenate(v) for k, v in parts.items()}
        self.singers = sorted({c["singer"] for c in self.clips})
        self.weight = {c["singer"]: c["weight"] for c in self.clips if "weight" in c}
        sid = {s: i for i, s in enumerate(self.singers)}
        n_of = [c["n"] for c in self.clips]
        self.f["singer"] = np.repeat([sid[c["singer"]] for c in self.clips], n_of).astype("u1")
        # whether the technique was written down at all
        self.f["tech_said"] = np.repeat([int(c.get("tech_said", 1)) for c in self.clips], n_of).astype("u1")
        self.f["lang"] = np.repeat([LANGS.index(c["lang"]) if c["lang"] else len(LANGS)
                                    for c in self.clips], n_of).astype("u1")
        self.f["bel"] = np.repeat([{"bel canto": 1, "": 2}.get(c["method"], 0) for c in self.clips],
                                  n_of).astype("u1")  # 2: not said

    def wave(self, a: int, n: int) -> np.ndarray:
        """n frames of sound from frame a; a window must not leave its set.

        Not through a memory map: when memory is short that fetches a window in hundreds of small pieces."""
        i = int(np.searchsorted(self.base, a, "right")) - 1
        f = self.files[i]
        size, offset = 2 * n * HOP, 2 * (a - self.base[i]) * HOP
        if hasattr(os, "pread"):
            samples = os.pread(f.fileno(), size, offset)
        else:
            # On Windows the readers share a file position. Keep each seek and read together.
            with self._wave_locks[i]:
                f.seek(offset)
                samples = f.read(size)
        return np.frombuffer(samples, "<i2")

    def end(self, clip: dict) -> int:
        """The frame after the last one of the clip's set."""
        i = self.names.index(clip["set"])
        return self.base[i + 1] if i + 1 < len(self.base) else self.n

    def stretches(self, held: set[str] = frozenset()) -> list[list[tuple[int, int]]]:
        """For every singer the parts of the timeline where nobody else sings, held clips left out."""
        out: list[list[tuple[int, int]]] = [[] for _ in self.singers]
        last = None
        for c in self.clips:
            key = (c["set"], c["singer"])
            if c["id"] in held:
                last = None
                continue
            row = out[self.singers.index(c["singer"])]
            if last == key and row and row[-1][1] == c["at"]:
                row[-1] = (row[-1][0], c["at"] + c["n"])
            else:
                row.append((c["at"], c["at"] + c["n"]))
            last = key
        return out

    def half(self, new: list[str], weight: dict[str, float]) -> dict[str, float]:
        """Weights by which the new singers together are drawn as often as all the others."""
        much = {s: 0.0 for s in self.singers}
        for c in self.clips:
            much[c["singer"]] += c["n"] * weight.get(c["singer"], 1.0)
        rest = sum(v for s, v in much.items() if s not in new)
        return weight | {s: weight.get(s, 1.0) * rest / (len(new) * much[s]) for s in new if rest}

    def runs(self) -> np.ndarray:
        """Frames of every clip in fast runs: the pitch, without its vibrato, goes on moving by more than a whole tone
        in a fifth of a second for longer than a glide takes. By ear: the labels leave most runs out."""
        vowel = np.array([p in SYLLABIC for p in SYMBOLS])[self.f["ph"]] & (self.f["voiced"] > 0)
        semi = np.r_[0, np.cumsum(np.where(vowel, 12 * np.log2(np.maximum(self.f["f0"], 20)), 0), dtype=np.float64)]
        there, k = np.r_[0, np.cumsum(vowel)], 15  # frames, one wave of a vibrato: its mean before and after
        go = np.zeros(self.n + 1, bool)
        go[k:self.n + 1 - k] = (there[2 * k:] - there[:-2 * k] == 2 * k) & (
            np.abs(semi[2 * k:] - 2 * semi[k:-k] + semi[:-2 * k]) > 1.7 * k)
        edge = np.flatnonzero(np.diff(go, prepend=False))
        a, b = edge[::2], edge[1::2]
        a, b = a[b - a > 0.35 * FPS], b[b - a > 0.35 * FPS]
        begin = np.array([c["at"] for c in self.clips])
        return np.bincount(np.searchsorted(begin, a, "right") - 1, b - a, len(begin))

    def windows(self, size: int, weight: dict[str, float] | None = None, held: set[str] = frozenset()
                ) -> tuple[np.ndarray, np.ndarray]:
        """Start frames that may be drawn and their probabilities, clip by clip. weight: of singers, and of clips."""
        at, p, weight = [], [], weight or {}
        for c in self.clips:
            end = self.end(c) - size
            if c["id"] in held or c["at"] > end:
                continue
            at.append((c["at"], min(c["n"], end - c["at"] + 1)))
            p.append(c["n"] * weight.get(c["singer"], 1.0) * weight.get(c["id"], 1.0))
        return np.array(at), np.array(p) / np.sum(p)

    def window(self, starts: list[int], size: int, keys: tuple[str, ...], sound: bool = True
               ) -> dict[str, torch.Tensor]:
        return self.pieces([[(a, size)] for a in starts], keys, sound)

    def pieces(self, rows: list[list[tuple[int, int]]], keys: tuple[str, ...], sound: bool = True
               ) -> dict[str, torch.Tensor]:
        """Every row is one or more pieces of the timeline, (first frame, frames), laid end to end."""
        def lay(get) -> torch.Tensor:
            return torch.from_numpy(np.stack([np.concatenate([get(a, n) for a, n in r]) for r in rows]))

        b = {k: lay(lambda a, n, v=self.f[k]: v[a:a + n]) for k in keys}
        if sound:
            b["wave"] = torch.from_numpy(np.stack(list(self.readers.map(
                lambda r: np.concatenate([self.wave(a, n) for a, n in r]), rows))))
        return b

    def batches(self, size: int, batch: int, seed: int, keys: tuple[str, ...], sound: bool = True,
                weight: dict[str, float] | None = None, held: set[str] = frozenset(),
                ahead: int = 6, pairs: int = 0, apart: range = range(0), device: str = "cuda"
                ) -> Iterator[dict[str, torch.Tensor]]:
        """Random windows. The first `pairs` rows of a batch begin with something else by the same singer; cut says
        how many frames of it. Of the rows `apart` some are there twice, see vox.apart.Apart.some."""
        at, p = self.windows(size, weight, held)
        held_mask = np.ones(self.n, bool)
        for c in self.clips:
            if c["id"] in held:
                held_mask[c["at"]:c["at"] + c["n"]] = False
        own = self.stretches(held)
        q: queue.Queue = queue.Queue(ahead)

        def pair(rng: np.random.Generator, a: int) -> list[tuple[int, int]]:
            n = 64 * int(rng.integers(2, 8 * size // 1024))  # frames of the example
            m = size - n
            mine = own[int(self.f["singer"][a])]
            home = next(((u, v) for u, v in mine if u <= a < v), None)
            if home is None or home[1] - home[0] < m:
                return [(a, size)]
            a = min(a, home[1] - m)
            for _ in range(20):
                if rng.random() < 0.4:  # close by: the same song and the same day
                    u, v = home
                    c = a + int(rng.integers(-6000, 6000))
                else:
                    room = np.array([max(0, v - u - n) for u, v in mine], float)
                    if not room.any():
                        break
                    u, v = mine[int(rng.choice(len(mine), p=room / room.sum()))]
                    c = int(rng.integers(u, v - n + 1))
                if u <= c <= v - n and (c + n <= a or c >= a + m):
                    return [(c, n), (a, m)]
            return [(a, size)]

        def work() -> None:
            rng = np.random.default_rng(seed)
            while True:
                rows = at[rng.choice(len(at), batch, p=p)]
                s = [int(a + rng.integers(max(1, n))) for a, n in rows]
                lay = [pair(rng, a) if i < pairs else [(a, size)] for i, a in enumerate(s)]
                more = self.apart.some(rng, size, apart, lay) if self.apart and apart else {}
                b = self.pieces(lay, keys, sound) | more
                b["use"] = torch.from_numpy(np.stack([np.concatenate([held_mask[a:a + n] for a, n in r]) for r in lay]))
                b["cut"] = torch.tensor([r[0][1] if len(r) > 1 else 0 for r in lay])
                q.put({k: v if device == "cpu" else v.pin_memory() for k, v in b.items()})

        threading.Thread(target=work, daemon=True).start()
        while True:
            yield {k: v.to(device, non_blocking=True) for k, v in q.get().items()}


def seconds(frames: int) -> float:
    return frames / FPS

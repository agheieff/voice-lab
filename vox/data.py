"""Random windows of the packed timeline."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Iterator

import numpy as np
import torch

from .audio import FPS, HOP
from .pack import FRAME
from .paths import SETS

LANGS = ["it", "de", "fr", "es", "en", "ru", "ja", "ko", "zh", "la"]


class Timeline:
    """Several sets laid end to end. Small facts live in memory, the waveform stays on disk."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.waves, self.clips, parts, base = [], [], {k: [] for k in FRAME}, 0
        self.base = []
        for s in names:
            d = SETS / s
            w = np.memmap(d / "wave.i16", "<i2", "r")
            n = len(w) // HOP
            for k, t in FRAME.items():
                a = np.fromfile(d / f"{k}.bin", t)
                assert len(a) == n, (s, k, len(a), n)
                parts[k].append(a)
            for c in json.loads((d / "clips.json").read_text("utf-8")):
                self.clips.append(c | dict(set=s, at=c["at"] + base))
            self.waves.append(w)
            self.base.append(base)
            base += n
        self.n = base
        self.f = {k: np.concatenate(v) for k, v in parts.items()}
        self.singers = sorted({c["singer"] for c in self.clips})
        sid = {s: i for i, s in enumerate(self.singers)}
        n_of = [c["n"] for c in self.clips]
        self.f["singer"] = np.repeat([sid[c["singer"]] for c in self.clips], n_of).astype("u1")
        self.f["lang"] = np.repeat([LANGS.index(c["lang"]) if c["lang"] else len(LANGS)
                                    for c in self.clips], n_of).astype("u1")
        self.f["bel"] = np.repeat([{"bel canto": 1, "": 2}.get(c["method"], 0) for c in self.clips],
                                  n_of).astype("u1")  # 2: not said

    def wave(self, a: int, n: int) -> np.ndarray:
        """n frames of sound from frame a; a window must not leave its set."""
        i = int(np.searchsorted(self.base, a, "right")) - 1
        o = (a - self.base[i]) * HOP
        return np.asarray(self.waves[i][o:o + n * HOP])

    def end(self, clip: dict) -> int:
        """The frame after the last one of the clip's set."""
        i = self.names.index(clip["set"])
        return self.base[i + 1] if i + 1 < len(self.base) else self.n

    def windows(self, size: int, weight: dict[str, float] | None = None, held: set[str] = frozenset()
                ) -> tuple[np.ndarray, np.ndarray]:
        """Start frames that may be drawn and their probabilities, clip by clip."""
        at, p = [], []
        for c in self.clips:
            end = self.end(c) - size
            if c["id"] in held or c["at"] > end:
                continue
            at.append((c["at"], min(c["n"], end - c["at"] + 1)))
            p.append(c["n"] * (weight or {}).get(c["singer"], 1.0))
        return np.array(at), np.array(p) / np.sum(p)

    def window(self, starts: list[int], size: int, keys: tuple[str, ...], sound: bool = True
               ) -> dict[str, torch.Tensor]:
        b = {k: torch.from_numpy(np.stack([self.f[k][a:a + size] for a in starts])) for k in keys}
        if sound:
            b["wave"] = torch.from_numpy(np.stack([self.wave(a, size) for a in starts]))
        return b

    def batches(self, size: int, batch: int, seed: int, keys: tuple[str, ...], sound: bool = True,
                weight: dict[str, float] | None = None, held: set[str] = frozenset(),
                ahead: int = 6) -> Iterator[dict[str, torch.Tensor]]:
        at, p = self.windows(size, weight, held)
        held_mask = np.ones(self.n, bool)
        for c in self.clips:
            if c["id"] in held:
                held_mask[c["at"]:c["at"] + c["n"]] = False
        q: queue.Queue = queue.Queue(ahead)

        def work() -> None:
            rng = np.random.default_rng(seed)
            while True:
                rows = at[rng.choice(len(at), batch, p=p)]
                s = [int(a + rng.integers(max(1, n))) for a, n in rows]
                b = self.window(s, size, keys, sound)
                b["use"] = torch.from_numpy(np.stack([held_mask[a:a + size] for a in s]))
                q.put({k: v.pin_memory() for k, v in b.items()})

        threading.Thread(target=work, daemon=True).start()
        while True:
            yield {k: v.cuda(non_blocking=True) for k, v in q.get().items()}


def seconds(frames: int) -> float:
    return frames / FPS

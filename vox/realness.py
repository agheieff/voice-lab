"""How far is a set of renders from real singing, as a set?

Two-second windows of sound become vectors: middle layers of a wav2vec 2.0 network (up to 8 kHz)
beside the level and movement of the mel bands (up to 16 kHz). The Frechet distance between two
clouds of vectors is small when they could be the same singers. It is relative: read it beside the
distance between two halves of the real recordings. It hears artefacts, not musicianship.

    python -m vox.realness A.wav B.wav ... [--like IT-Bass-1]
"""

from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn.functional as F

from .audio import SR, load, mel
from .judge import Judge
from .paths import DATA

CLASSICAL = ("IT-Bass-1", "IT-Bass-2", "IT-Soprano-1", "DE-Tenor-1", "DE-Soprano-1", "FR-Tenor-1")
SPAN = 2.0


class Ear:
    def __init__(self, layer: int = 9) -> None:
        self.net, self.layer = Judge().net, layer

    @torch.inference_mode()
    def __call__(self, x: np.ndarray, hop: float = 1.0) -> np.ndarray:
        """(windows, features) of a 44.1 kHz clip; windows that are mostly silence are left out."""
        import soxr

        x = np.asarray(x, np.float32)
        n = int(SPAN * SR)
        top = np.sqrt(np.mean(x ** 2)) + 1e-9
        out = []
        for a in range(0, max(1, len(x) - n + 1), int(hop * SR)):
            w = x[a:a + n]
            if len(w) < n or np.mean(np.abs(w) > 0.1 * top) < 0.5:
                continue
            y = torch.from_numpy(soxr.resample(w, SR, 16000, quality="HQ"))[None]
            h = self.net.extract_features(F.layer_norm(y, y.shape), num_layers=self.layer)[0][-1][0]
            m = mel(torch.from_numpy(w / top * 0.08)[None])[0]
            d = m[1:] - m[:-1]
            out.append(torch.cat((h.mean(0), h.std(0), 2 * m[:, ::2].mean(0), 4 * d[:, ::2].abs().mean(0))))
        return torch.stack(out).numpy() if out else np.zeros((0, 2 * 1024 + 128), np.float32)


class Space:
    """Directions in which real singing varies; distances are measured there."""

    def __init__(self, real: np.ndarray, dims: int = 40) -> None:
        self.mid, self.scale = real.mean(0), real.std(0) + 1e-3
        _, s, v = np.linalg.svd((real - self.mid) / self.scale, full_matrices=False)
        self.v = v[:dims] / (s[:dims, None] / np.sqrt(len(real)))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mid) / self.scale) @ self.v.T


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Between Gaussians fitted to two clouds, with a little shrinkage because they are small."""
    ma, mb = a.mean(0), b.mean(0)

    def cov(x: np.ndarray) -> np.ndarray:
        c = np.cov(x.T)
        return 0.8 * c + 0.2 * np.diag(np.diag(c)) + 1e-3 * np.eye(len(c))

    ca, cb = cov(a), cov(b)
    w, v = np.linalg.eigh(ca)
    r = v * np.sqrt(np.maximum(w, 0)) @ v.T
    return float(((ma - mb) ** 2).sum() + np.trace(ca + cb) - 2 * np.sqrt(
        np.maximum(np.linalg.eigvalsh(r @ cb @ r), 0)).sum())


def reference(ear: Ear, singers: tuple[str, ...] = CLASSICAL, clips: int = 24) -> dict[str, np.ndarray]:
    """Windows of real recordings per singer, kept on disk."""
    path = DATA / "ear.npz"
    have = dict(np.load(path)) if path.exists() else {}
    miss = [s for s in singers if s not in have]
    if miss:
        from .data import Timeline

        tl = Timeline(["it", "de", "fr", "vs"])
        rng = np.random.default_rng(0)
        for s in miss:
            c = [c for c in tl.clips if c["singer"] == s and c["n"] > 300]
            pick = [c[i] for i in rng.choice(len(c), min(clips, len(c)), replace=False)]
            have[s] = np.concatenate([ear(tl.wave(c["at"], min(c["n"], 900)).astype(np.float32) / 32768)
                                      for c in pick])
        np.savez_compressed(path, **have)
    return {s: have[s] for s in singers}


def main() -> None:
    torch.set_num_threads(8)
    args = sys.argv[1:]
    like = None
    if "--like" in args:
        i = args.index("--like")
        like = args[i + 1]
        del args[i:i + 2]
    ear = Ear()
    ref = reference(ear)
    pool = np.concatenate(list(ref.values()))
    sp = Space(pool)
    rng = np.random.default_rng(1)
    n = 40
    floor = [frechet(sp(pool[i[:n]]), sp(pool[i[n:]])) for i in (rng.permutation(len(pool)) for _ in range(8))]
    print(f"{n} windows of real classical singers against the rest: {np.mean(floor):.1f}")
    for s, r in ref.items():
        others = np.concatenate([v for k, v in ref.items() if k != s])
        print(f"  {s} ({len(r)} windows) against the other singers: {frechet(sp(r), sp(others)):.1f}")
    target = pool if like is None else ref[like]
    for f in args:
        w = ear(load(f), hop=0.5)
        print(f"{frechet(sp(w), sp(target)):8.1f}  ({len(w)} windows)  {f}")


if __name__ == "__main__":
    main()

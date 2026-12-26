"""Are the words there? The aligner listens to a rendered song and says which sounds it recognises.

Each sound of the plan gets the best probability the aligner gives it anywhere inside its place,
divided by what the same sound gets on average in recordings of real singers (1.0 = as clear as
theirs). The worst syllables are listed with their time.

    python -m vox.diction STEM.wav [STEM.wav ...] [--worst 10]

songs.show leaves the plan beside every stem (.npz).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import phones
from .align import Aligner
from .audio import FPS, HOP, load, mel
from .data import Timeline
from .measure import track
from .paths import MODELS, need


def places(ph: np.ndarray) -> list[tuple[int, int]]:
    cut = np.flatnonzero(np.r_[True, ph[1:] != ph[:-1], True])
    return [(int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])]


@torch.inference_mode()
def heard(net: Aligner, m: torch.Tensor, voiced: np.ndarray, ph: np.ndarray) -> list[tuple[int, int, float, str]]:
    """(from, to, best probability, what it sounds like most) for every sound in a row of frames."""
    every = net(m, torch.from_numpy(voiced.astype(np.float32))[None]).softmax(-1)[0].float().numpy()
    every[:, [phones.ID[phones.SIL], phones.ID[phones.BREATH]]] = 0  # two singers' labels mix these up with sung sounds
    every /= every.sum(1, keepdims=True) + 1e-3
    p = every[np.arange(len(ph)), ph]
    p = np.convolve(np.pad(p, 1, mode="edge"), np.ones(3) / 3, "valid")
    return [(a, b, float(p[max(0, a - 2):b + 2].max()), phones.SYMBOLS[int(every[a:b].mean(0).argmax())])
            for a, b in places(ph)]


def phrases(ph: np.ndarray, longest: int = 700, margin: tuple[int, int] = (20, 12)) -> list[tuple[int, int]]:
    """Stretches of a few seconds, cut in the rests: the aligner has only ever heard short clips."""
    rest = np.isin(ph, [phones.ID[phones.SIL], phones.ID[phones.BREATH]])
    sung = [(a, b) for a, b in places(~rest) if not rest[a]]
    out: list[list[int]] = []
    for a, b in sung:
        if out and b - out[-1][0] < longest:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(max(0, a - margin[0]), min(len(ph), b + margin[1])) for a, b in out]


def clearest(net: Aligner, tries: list[torch.Tensor], ph: np.ndarray, voiced: np.ndarray, gain: float = 0.12
             ) -> tuple[torch.Tensor, list[int]]:
    """Of several pictures (1, T, 128) of one song the one whose words are understood best.

    Another one lends a phrase only where it is much clearer (gain: mean log probability), because
    every picture has a colour of its own.
    """
    quiet = [phones.ID[phones.SIL], phones.ID[phones.BREATH]]

    def clear(m: torch.Tensor, i: int, j: int) -> tuple[float, int]:
        p = [p for a, _, p, _ in heard(net, m[:, i:j].float().cpu(), voiced[i:j], ph[i:j]) if ph[i + a] not in quiet]
        return float(np.log(np.maximum(p, 0.02)).sum()), len(p)

    spans, sung = phrases(ph), phrases(ph, margin=(0, 0))
    got = np.array([[clear(m, i, j) for i, j in spans] for m in tries])  # try, phrase, (sum, sounds)
    best = int(got[..., 0].sum(1).argmax())
    out, used = tries[best].clone(), [best] * len(spans)
    cut = [0, *((a[1] + b[0]) // 2 for a, b in zip(sung, sung[1:])), len(ph)]
    for s, (a, b) in enumerate(zip(cut, cut[1:])):
        k = int(got[:, s, 0].argmax())
        if got[k, s, 0] - got[best, s, 0] > gain * got[k, s, 1]:
            out[:, a:b], used[s] = tries[k][:, a:b], k
    return out, used


def aligner() -> Aligner:
    net = Aligner().eval()
    net.load_state_dict(torch.load(need(MODELS / "aligner.pt"), weights_only=True, map_location="cpu")["net"])
    return net


def usual(net: Aligner, sets: list[str], held: set[str]) -> dict[str, float]:
    """How well each sound is recognised in clips of real singers that the voice never saw."""
    f = MODELS / "diction.json"
    if f.exists():
        return json.loads(f.read_text("utf-8"))
    tl, got = Timeline(sets), {}
    for c in tl.clips:
        if c["id"] in held and 300 < c["n"] < 1400:
            q = slice(c["at"], c["at"] + c["n"])
            x = torch.from_numpy(tl.wave(c["at"], c["n"]).astype(np.float32) / 32768)[None]
            ph = tl.f["ph"][q].astype(int)
            for a, _, p, _ in heard(net, mel(x)[:, :c["n"]], tl.f["voiced"][q], ph):
                if phones.SYMBOLS[ph[a]] not in (phones.SIL, phones.BREATH):
                    got.setdefault(phones.SYMBOLS[ph[a]], []).append(p)
    out = {k: float(np.mean(v)) for k, v in got.items() if len(v) > 7}
    out["*"] = float(np.mean([p for v in got.values() for p in v]))
    f.write_text(json.dumps(out, ensure_ascii=False, indent=0), "utf-8")
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("stems", nargs="+", type=Path)
    a.add_argument("--worst", type=int, default=10)
    a.add_argument("--voice", default="voice1")
    o = a.parse_args()
    torch.set_num_threads(6)
    net = aligner()
    meta = torch.load(MODELS / f"{o.voice}.pt", weights_only=True, map_location="cpu", mmap=True)
    ref = usual(net, meta["sets"], set(meta["held"]))
    for f in o.stems:
        plan = np.load(f.with_suffix(".npz"))
        ph, word = plan["ph"].astype(int), plan["word"].astype(int)
        x = np.asarray(load(f), np.float32)
        f0, got = track(x), []
        for i, j in phrases(ph[:len(f0)]):
            m = mel(torch.from_numpy(x[i * HOP:j * HOP])[None])[:, :j - i]
            here = slice(i, i + m.shape[1])
            got += [(a + i, b + i, p, k) for a, b, p, k in heard(net, m, f0[here] > 0, ph[here])]
        rows, sounds = [], []
        for w in range(word.max() + 1):
            q = [(a, p, phones.SYMBOLS[ph[a]], other) for a, _, p, other in got if word[a] == w]
            s = [min(1.2, p / max(.05, ref.get(k, ref["*"]))) for _, p, k, _ in q]
            sounds += s
            if s:
                rows.append((float(np.mean(s)), q[0][0] / FPS, "  ".join(
                    f"{k} {p:.2f}" + (f" ({other}?)" if x < .7 and other != k else "")
                    for (_, p, k, other), x in zip(q, s))))
        clear = np.mean(np.array(sounds) > .7)
        print(f"{f.name}: {clear:.0%} of the sounds are clear; {np.mean(sounds):.2f} of a singer's")
        for s, t, what in sorted(rows)[: o.worst]:
            print(f"   {t:6.1f} s  {s:.2f}  {what}")


if __name__ == "__main__":
    main()

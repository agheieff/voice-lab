"""Are the words there? The ear listens to a rendered song and says how plainly it hears every sound.

Every sound of the plan is ranked among the same sound of all the singers in the recordings: 50 is as plain as
theirs, 10 is a sound that nine in ten of them make plainer. The worst syllables are listed with their time.

    python -m vox.diction STEM.wav [STEM.wav ...] [--worst 10]

vox.stage leaves the plan beside every stem (.npz).
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import ear, phones
from .audio import BANDS, FPS, HOP, load
from .measure import track
from .paths import MODELS, need

QUIET = [phones.ID[phones.SIL], phones.ID[phones.BREATH]]
STRANGE = 4  # dB; one vowel in 25 is as far from the middle of eight renderings, in some songs hardly any
WEAK = 40  # rank under which a consonant is sung again
TAKEN = 0.2  # by how much surer the ear may be of another vowel. One recorded vowel in six passes that, and so do ours
# What an English vowel may also be heard as when it is held: a classical singer sings "sun" and "earth" on an open a,
# stays on the first half of a double vowel, and the higher the note, the less a short vowel differs from its long one.
ALIKE = {"ʌ": "a ɐ ɑ ə", "ɑ": "a ɐ ʌ", "ə": "a ɐ ʌ ɝ œ", "ɝ": "ə œ ø", "æ": "a ɛ", "ɔ": "o oʊ", "ʊ": "u o", "u": "ʊ",
         "ɪ": "i e", "i": "ɪ", "ɛ": "e æ", "aɪ": "a ɐ ɑ ʌ", "aʊ": "a ɐ ɑ ʌ", "eɪ": "e ɛ", "oʊ": "o ɔ", "ɔɪ": "o ɔ oʊ"}


def places(ph: np.ndarray) -> list[tuple[int, int]]:
    cut = np.flatnonzero(np.r_[True, ph[1:] != ph[:-1], True])
    return [(int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])]


@lru_cache
def ranks() -> dict[str, np.ndarray]:
    """For every sound how plainly it was heard in the recordings: 101 steps from the worst to the best."""
    return {k: np.array(v) for k, v in json.loads(need(MODELS / "plain.json").read_text("utf-8")).items()}


def rank(p: str, sure: float) -> float:
    r = ranks().get(p)
    if r is None:
        return float("nan")
    return float(np.searchsorted(r, sure, "left") + np.searchsorted(r, sure, "right")) / 2


def heard(net: ear.Ear, x: torch.Tensor, voiced: np.ndarray, ph: np.ndarray) -> list[tuple[int, int, float, str]]:
    """(from, to, rank, what it sounds like most) for every sound in a row of frames; x: their sound."""
    v = torch.from_numpy(voiced.astype(np.float32)).to(x.device)
    lp = ear.hear(net, x[: len(ph) * HOP], v).float().cpu().numpy()
    out = []
    for a, b in places(ph):
        q = lp[max(0, 2 * a - 2):2 * b + 2]  # the plan may be a few milliseconds off
        z = np.sort(q[:, ph[a]])[-max(1, 2 * (b - a) // 3):].mean()
        mean = np.exp(q).mean(0)
        mean[QUIET] = 0
        p = phones.SYMBOLS[ph[a]]
        out.append((a, b, rank(p, z), phones.SYMBOLS[int(mean.argmax())]))
    return out


def phrases(ph: np.ndarray, longest: int = 1000, margin: tuple[int, int] = (20, 12)) -> list[tuple[int, int]]:
    """Stretches of a few seconds, cut in the rests: the ear has only ever heard so much at once."""
    rest = np.isin(ph, QUIET)
    sung = [(a, b) for a, b in places(~rest) if not rest[a]]
    out: list[list[int]] = []
    for a, b in sung:
        if out and b - out[-1][0] < longest:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(max(0, a - margin[0]), min(len(ph), b + margin[1])) for a, b in out]


def vowels(ph: np.ndarray, least: int = 14) -> list[tuple[int, int]]:
    """The vowels of a plan that last long enough to have a colour."""
    return [(a, b) for a, b in places(ph) if phones.SYMBOLS[ph[a]] in phones.SYLLABIC and b - a >= least]


@lru_cache
def _vowels() -> np.ndarray:
    return np.array([phones.ID[p] for p in phones.SYLLABIC])


def mistaken(net: ear.Ear, x: torch.Tensor, voiced: np.ndarray, ph: np.ndarray, least: int = 8,
             alike: dict[str, str] | None = None) -> list[tuple[int, int, float, str]]:
    """(from, to, how much surer the ear is of another vowel, which) for every vowel in a row of frames; x: their sound.
    Below 0 it is heard as itself. alike: what counts as itself too, see ALIKE."""
    v = torch.from_numpy(voiced.astype(np.float32)).to(x.device)
    p, out = np.exp(ear.hear(net, x[: len(ph) * HOP], v).float().cpu().numpy()), []
    for a, b in vowels(ph, least):
        k = (b - a) // 4  # the middle; the ends belong to the neighbours too
        q = p[2 * (a + k):2 * (b - k)].mean(0)
        own = [ph[a], *(phones.ID[s] for s in (alike or {}).get(phones.SYMBOLS[ph[a]], "").split())]
        rest = [i for i in _vowels() if i not in own]
        other = rest[int(q[rest].argmax())]
        out.append((a, b, float(q[other] - q[own].sum()), phones.SYMBOLS[other]))
    return out


def burst(m: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """The loudest moment of a consonant above 1.2 kHz, dB, for every picture in m."""
    high = torch.from_numpy(BANDS > 1200).to(m.device)
    return 10 * m[:, a:b, high].float().mul(2).exp().sum(2).amax(1).log10()


def colour(m: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """What makes a vowel, one row for every picture in m: its overtones from 300 to 3000 Hz in dB under the loudest."""
    some = torch.from_numpy((BANDS > 300) & (BANDS < 3000)).to(m.device)
    y = m[:, a + (b - a) // 4:b - (b - a) // 6, some].float().mean(1) * 20 / np.log(10)
    return (y - y.amax(1, keepdim=True)).clamp(min=-40)


def astray(x: torch.Tensor, others: torch.Tensor) -> np.ndarray:
    """How far vowels are, in dB, from the middle of the same one in several renderings."""
    return (x - others.quantile(0.5, 0)).square().mean(1).sqrt().cpu().numpy()


def clearest(net: ear.Ear, tries: list[tuple[torch.Tensor, np.ndarray]], ph: np.ndarray, voiced: np.ndarray,
             gain: float = 6.0) -> tuple[torch.Tensor, list[int]]:
    """Of several renderings of one song, (picture, sound), the picture whose consonants are understood best.

    How plain a vowel is does not count: the plainest one is that of the textbook, not that of the singer. But one that
    is not as in the other renderings does. Another rendering lends a phrase only where it is much clearer (gain: mean
    rank), because every picture has a colour of its own.
    """
    silent = np.array([p in phones.SYLLABIC or i in QUIET for i, p in enumerate(phones.SYMBOLS)])

    def clear(x: np.ndarray, i: int, j: int) -> tuple[float, int]:
        got = heard(net, torch.from_numpy(x[i * HOP:j * HOP]).to(net.inp.weight), voiced[i:j], ph[i:j])
        r = [v for a, _, v, _ in got if not silent[ph[i + a]] and v == v]
        return float(np.minimum(r, 50).sum()), len(r)  # what is plain enough need not be plainer

    spans, sung = phrases(ph), phrases(ph, margin=(0, 0))
    got = np.array([[clear(x, i, j) for i, j in spans] for _, x in tries])  # try, phrase, (sum, sounds)
    for a, b in vowels(ph) if len(tries) > 2 else ():
        them = torch.cat([colour(m, a, b) for m, _ in tries])
        s = max(k for k, (i, _) in enumerate(spans) if i <= a)
        got[astray(them, them) > STRANGE, s, 0] -= 50
    best = int(got[..., 0].sum(1).argmax())
    out, used = tries[best][0].clone(), [best] * len(spans)
    cut = [0, *((a[1] + b[0]) // 2 for a, b in zip(sung, sung[1:])), len(ph)]
    for s, (a, b) in enumerate(zip(cut, cut[1:])):
        k = int(got[:, s, 0].argmax())
        if got[k, s, 0] - got[best, s, 0] > gain * got[k, s, 1]:
            out[:, a:b], used[s] = tries[k][0][:, a:b], k
    return out, used


def report(x: np.ndarray, ph: np.ndarray, word: np.ndarray, net: ear.Ear, f0: np.ndarray | None = None
           ) -> tuple[list[tuple[int, int, float, str]], list[tuple[float, float, str]]]:
    """Every sound of a stem with its rank, and the words from the worst to the best: mean rank, second, sounds."""
    f0 = track(x) if f0 is None else f0
    ph, got = ph[: min(len(ph), len(x) // HOP)], []
    for i, j in phrases(ph):
        s = torch.from_numpy(np.asarray(x[i * HOP:j * HOP], np.float32))
        got += [(a + i, b + i, r, k) for a, b, r, k in heard(net, s.to(net.inp.weight.device), f0[i:j] > 0, ph[i:j])]
    got = [g for g in got if ph[g[0]] not in QUIET and g[2] == g[2]]
    rows = []
    for w in range(int(word.max()) + 1):
        q = [g for g in got if word[g[0]] == w]
        if q:
            rows.append((float(np.mean([min(50, g[2]) for g in q])), q[0][0] / FPS, "  ".join(
                f"{phones.SYMBOLS[ph[a]]} {r:.0f}" + (f" ({k}?)" if r < 15 and k != phones.SYMBOLS[ph[a]] else "")
                for a, _, r, k in q)))
    return got, sorted(rows)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("stems", nargs="+", type=Path)
    a.add_argument("--worst", type=int, default=10)
    o = a.parse_args()
    torch.set_num_threads(6)
    net = ear.load("cpu")
    for f in o.stems:
        plan = np.load(f.with_suffix(".npz"))
        ph = plan["ph"].astype(int)
        got, rows = report(np.asarray(load(f), np.float32), ph, plan["word"].astype(int), net)
        r = np.array([g[2] for g in got])
        vowel = np.array([phones.SYMBOLS[ph[g[0]]] in phones.SYLLABIC for g in got])
        print(f"{f.name}: rank {r.mean():.0f} of 100 (50 is a real singer), vowels {r[vowel].mean():.0f}, consonants "
              f"{r[~vowel].mean():.0f}; {np.mean(r < 10):.0%} of the sounds weaker than nine in ten")
        for s, t, what in rows[: o.worst]:
            print(f"   {t:6.1f} s  {s:3.0f}  {what}")


if __name__ == "__main__":
    main()

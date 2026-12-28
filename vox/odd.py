"""What in a rendered voice is unlike its singer's recordings, place by place?

A mean over a whole song hides a fault that sits in one sound or lasts for one frame.

Sounds. Every vowel and consonant as a picture, 40 bands in dB against the vowel beside it, and its distance from the
third nearest recorded one of the same sound, in the same surroundings, at about the same pitch. 97: further away than
97 of 100 recorded ones are from each other. A sound may also be odd because a rule wants it so, see `sing.HUMMED`.

Joints. The sharpest step and the sharpest bend of pitch, level and breath where two sounds or notes meet, and their
place among the singer's own: 50 is usual, 98 is a jump, 2 is dull.

    python -m vox.odd songs/cara/stems/Rinaldo-1.wav --set it --singer IT-Soprano-1 [--worst 20] [--picture odd.png]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from . import ear, phones
from .audio import FPS, HOP, SR, load, slaney
from .consonants import lay, said

NFFT, STEP, BANDS = 1024, 256, 40
RATE = SR / STEP
BEFORE, AFTER = int(0.14 * RATE), int(0.07 * RATE)  # of a consonant's picture, around the vowel after it
NEAR = 24  # frames on both sides of a joint
REST = (phones.SIL, phones.BREATH)
VOWEL = np.array([phones.ID[p] for p in phones.SYLLABIC])
CURVES = ("pitch", "level", "breath")


def picture(x: np.ndarray) -> np.ndarray:
    """(time, bands) in dB, a row every 5.8 ms."""
    side = (NFFT - STEP) // 2
    y = torch.nn.functional.pad(torch.from_numpy(np.asarray(x, np.float32))[None, None], (side, side), mode="reflect")
    s = torch.stft(y[0], NFFT, STEP, NFFT, torch.hann_window(NFFT), center=False, return_complex=True).abs()[0]
    return 20 * torch.log10(torch.from_numpy(slaney(SR, NFFT, BANDS, 100.0, 12000.0)) @ s + 1e-6).T.numpy()


def sounds(x: np.ndarray, c: dict) -> list[tuple[str, str, int, float, np.ndarray]]:
    """(sound, surroundings, note, second, picture) of every sound of a labelled clip."""
    s = picture(x)
    level = 10 * np.log10((10 ** (s / 10)).mean(1))
    ph, bad, note, t = c["ph"], c.get("bad", [0] * len(c["ph"])), c["pitch"], [*c["t0"], c["n"] / FPS]
    out, i = [], 0
    while i < len(ph):
        j, p = i, ph[i]
        while j + 1 < len(ph) and ph[j + 1] == p and c["word"][j + 1] == c["word"][i]:
            j += 1
        a, b, k, i = t[i], t[j + 1], i, j + 1
        if p in REST or p[-1] == "|" or any(bad[k:i]) or b - a < 0.01:
            continue
        last = [q for q in ph[max(0, k - 2):k] if q[-1] != "|"][-1:] or [phones.SIL]
        after = ph[i] if i < len(ph) else phones.SIL
        if p in phones.SYLLABIC:
            u, v = int((a + 0.25 * (b - a)) * RATE), int((a + 0.85 * (b - a)) * RATE)
            if b - a > 0.14 and v - u > 5:
                m = s[u:v].mean(0)
                out.append((p, "", note[j], a, np.append(m - m.max(), 1.5 * s[u:v].std(0))[None]))
            continue
        opens = after in phones.SYLLABIC
        e = int((b if opens else a) * RATE)
        beside = level[e + 6:e + 16] if opens else level[max(0, e - 16):max(0, e - 4)]
        if e >= BEFORE and e + AFTER < len(s) and len(beside):
            place = " ".join(("after a rest" if last[0] in REST else "after a vowel" if last[0] in phones.SYLLABIC
                              else "after a consonant", "before a vowel" if opens else "before a rest"
                              if after in REST else "before a consonant"))
            out.append((p, place, note[min(i, len(ph) - 1)] or note[j], a,
                        np.maximum(s[e - BEFORE:e + AFTER] - np.median(beside), -50)))
    return out


def apart(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    """Mean difference in dB of every picture of a from every one of b, the best of five small shifts in time."""
    x, y = (torch.from_numpy(np.stack(v)).float() for v in (a, b))
    n = x.shape[1]
    if n == 1:
        return torch.cdist(x.flatten(1), y.flatten(1), p=1).numpy() / x.shape[2]
    here = y[:, 2:n - 2].flatten(1)
    return torch.stack([torch.cdist(x[:, 2 + k:n - 2 + k].flatten(1), here, p=1) for k in range(-2, 3)]).amin(
        0).numpy() / here.shape[1]


def joints(ph: np.ndarray, note: np.ndarray, f0: np.ndarray, loud: np.ndarray, noise: np.ndarray
           ) -> list[tuple[str, float, tuple[float, ...]]]:
    """(kind, second, step and bend of pitch, level and breath) of every joint and every long vowel."""
    out = []
    vowel, rest = np.isin(ph, VOWEL) & (note > 0), np.isin(ph, [phones.ID[p] for p in REST])
    pitch = 69 + 12 * np.log2(np.maximum(f0, 30) / 440)
    curves = (pitch, loud, noise - loud)

    def add(kind: str, k: int, a: int, b: int, of: Callable[[np.ndarray], float]) -> None:
        if (np.abs(np.diff(pitch[a:b])) < 9).all():  # else the tracker has lost it
            out.append((kind, k / FPS, tuple(float(of(np.abs(np.diff(x[a:b], n)))) for x in curves for n in (1, 2))))

    cut = np.flatnonzero((ph[1:] != ph[:-1]) | (note[1:] != note[:-1])) + 1
    for k, after in zip(cut, np.append(cut[1:], len(ph))):
        if k < 2 * NEAR or k > len(ph) - 2 * NEAR:
            continue
        if vowel[k] and vowel[k - 1] and ph[k] == ph[k - 1]:
            add("slurred note", k, k - 9, k + 9, np.max)
        elif vowel[k] and not vowel[k - 1]:
            before = np.flatnonzero(vowel[k - 30:k] | rest[k - 30:k])
            if len(before):
                add("phrase start" if rest[k - 30 + before[-1]] else "new syllable", k,
                    k if rest[k - 30 + before[-1]] else k - 9, k + 14, np.max)
        elif rest[k] and vowel[k - 1]:
            add("phrase end", k, k - 28, k, np.max)
        if vowel[k] and after - k > 40:
            add("inside a long vowel", k, k + 8, after - 6, np.median)
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stems", nargs="+", type=Path, help="with the .npz of the plan beside them")
    a.add_argument("--set", required=True)
    a.add_argument("--singer", required=True)
    a.add_argument("--lang", default="", help="of the stems, if it is not that of the set")
    a.add_argument("--clips", type=int, default=1000, help="as many of the singer's recordings, at most")
    a.add_argument("--worst", type=int, default=12)
    a.add_argument("--picture", type=Path, help="the worst sounds beside their nearest recorded ones")
    o = a.parse_args()
    torch.set_num_threads(8)
    from .data import Timeline  # needs the packed recordings
    tl = Timeline([o.set])
    mine = [c for c in tl.clips if c["singer"] == o.singer]
    mine = [mine[i] for i in np.random.default_rng(0).permutation(len(mine))[:o.clips]]
    known, moves = defaultdict(list), defaultdict(list)
    for n, c in enumerate(mine):
        at = slice(c["at"], c["at"] + c["n"])
        for p, place, note, t, y in sounds(tl.wave(c["at"], c["n"]).astype(np.float32) / 32768, c):
            known[p, place].append((note, n, t, y))
        for kind, _, v in joints(*(np.array(tl.f[k][at]).astype(float) for k in ("ph", "note", "f0", "loud", "noise"))):
            moves[kind].append(v)
    net = ear.load("cpu")
    for f in o.stems:
        z, x = np.load(f.with_suffix(".npz")), np.asarray(load(f), np.float32)
        ph, word, note = (z[k].astype(int) for k in ("ph", "word", "note"))
        _, c = lay(net, x, said(ph, word, phones.SYMBOLS), o.lang or o.set)
        ends = [int(t * FPS) for t in [*c["t0"], c["n"] / FPS]]
        c["pitch"] = [int(note[u:max(u + 1, v)].max()) for u, v in zip(ends, ends[1:])]
        rows = []
        for p, place, m, t, y in sounds(x[:len(ph) * HOP], c):
            ref = known[p, place]
            for wide in (1.5, 3, 5, 9):
                some = [r for r in ref if abs(r[0] - m) <= wide][:400]
                if len(some) >= 40:
                    break
            if not m or len(some) < 25:
                continue
            clip = np.array([r[1] for r in some])
            usual = apart([r[3] for r in some], [r[3] for r in some])
            usual[clip[:, None] == clip[None]] = 999
            usual = np.sort(usual, 1)[:, 2]
            d = apart([y], [r[3] for r in some])[0]
            order = np.argsort(d)
            rows.append((d[order[2]] / np.median(usual), (usual < d[order[2]]).mean() * 100, p, place, m, t, y,
                         [some[k] for k in order[:3]]))
        far = np.array([r[1] for r in rows])
        still = np.array([r[2] in phones.SYLLABIC for r in rows])
        print(f"{f.stem}: {len(rows)} sounds; beyond 95 of 100 recorded ones: vowels {np.mean(far[still] > 95):.0%}, "
              f"consonants {np.mean(far[~still] > 95):.0%}")
        kinds = defaultdict(list)
        for r in rows:
            kinds[r[2], r[3]].append(r[1])
        print("  oddest kinds: " + "; ".join(f"[{p}] {k} {np.median(v):.0f} ({len(v)})" for (p, k), v in sorted(
            kinds.items(), key=lambda q: -np.median(q[1])) if len(v) > 2 and np.median(v) > 80))
        rows.sort(key=lambda r: -r[0])
        for k, q, p, place, m, t, *_ in rows[:o.worst]:
            print(f"  {t:7.2f} s  [{p}] {place}, note {m}: {q:.0f}, {k:.1f} times the usual distance")
        made = defaultdict(list)
        for kind, _, v in joints(*(z[k].astype(float) for k in ("ph", "note", "f0", "loud", "noise"))):
            made[kind].append(v)
        print("  joints, place among the recorded ones: step and bend of " + ", ".join(CURVES))
        for kind, v in made.items():
            ref, v = np.array(moves[kind]), np.array(v)
            if len(ref) > 20:
                at = [np.median([(ref[:, k] < y).mean() * 100 for y in v[:, k]]) for k in range(6)]
                print(f"  {kind:20s} {len(v):4d}  " + "  ".join(f"{u:3.0f} {w:3.0f}" for u, w in zip(at[::2], at[1::2]))
                      + ("  !" if max(at) > 90 or min(at) < 10 else ""))
        if o.picture:
            draw(o.picture.with_stem(f"{o.picture.stem}-{f.stem}"), rows[:o.worst])


def draw(path: Path, rows: list[tuple]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in rows if len(r[6]) > 1]
    fig, ax = plt.subplots(len(rows), 4, figsize=(14, 2 * len(rows)), squeeze=False)
    for line, (_, q, p, place, m, t, y, near) in zip(ax, rows):
        for k, (one, name) in enumerate(((y, f"{t:.2f} s [{p}] note {m}: {q:.0f}"), *((r[3], f"note {r[0]}")
                                                                                     for r in near))):
            line[k].imshow(one.T, origin="lower", aspect="auto", vmin=-45, vmax=5, cmap="magma",
                           extent=(-1000 * BEFORE / RATE, 1000 * AFTER / RATE, 0, BANDS))
            line[k].set_title(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=70)


if __name__ == "__main__":
    main()

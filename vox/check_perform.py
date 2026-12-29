"""Does the performer move like the singers it has never heard sing these songs?

For held-out clips it gets the notes, words and true timing and makes its own pitch and loudness.
The numbers of both are listed side by side, singer by singer: how the notes move, and how often in a minute of vowels
something goes wrong that sing.py would mend in a performance. A singer's own count is not nothing, for the labels are
not perfect.

    python -m vox.check_perform PERF [--n 6] [--who ...] [--plot OUT.png]

And does it do what it is told? One number of traits.py after the other is told, little of it and much, and nothing
else, not even who sings; what comes out is read from the curves as from a recording:

    python -m vox.check_perform PERF --told [--n 2] [--steps 12]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from . import perform, sing, traits
from .audio import FPS
from .data import Timeline
from .measure import _smooth
from .pack import rows

NAMES = ("wander", "rate", "extent", "swell", "bias", "scoop", "turn", "dip")
FAULTS = ("off", "hole", "edge", "seam")


def numbers(semi: np.ndarray, loud: np.ndarray, note: np.ndarray, since: np.ndarray, voiced: np.ndarray
            ) -> dict[str, float]:
    """semi: sung pitch in semitones; everything per frame."""
    rows: dict[str, list] = {k: [] for k in NAMES}
    w: list[float] = []
    first = np.flatnonzero(np.r_[True, since[1:] == 0])
    slow = _smooth(semi, 27)
    for a, b in zip(first, np.append(first[1:], len(semi))):
        if not note[a]:
            continue
        off = semi[a:b] - note[a]
        v = voiced[a:b]
        if a and not note[a - 1] and b - a > 20 and v[:20].any():
            i = np.flatnonzero(v)[0]
            rows["scoop"].append(off[i:i + 5].mean() - np.median(off[v]))
        run = b - a
        if run > 45 and v[12:-8].all() and np.ptp(slow[a + 14:b - 10]) < 1.0:
            d = (semi - slow)[a + 14:b - 10]
            win = np.hanning(len(d))
            s = np.abs(np.fft.rfft((d - d.mean()) * win, 1024))
            fr = np.arange(len(s)) * FPS / 1024
            q = (fr > 3.5) & (fr < 8.5)
            i = np.flatnonzero(q)[s[q].argmax()]
            rows["wander"].append(d.std()), rows["rate"].append(fr[i]), rows["extent"].append(2 * s[i] / win.sum())
            lv = _smooth(loud, 5)[a + 14:b - 10]
            t = np.arange(len(lv))
            rows["swell"].append((lv - np.polyval(np.polyfit(t, lv, 1), t)).std())
            rows["bias"].append(np.median(off[14:-10]))
            w.append(len(d))
        if a > 14 and note[a - 1] and abs(note[a] - note[a - 1]) >= 2 and voiced[a - 12:a + 14].all() and b - a > 14:
            lo, hi = np.median(semi[a - 14:a - 7]), np.median(semi[a + 8:a + 14])
            if abs(hi - lo) > 1.2:
                seg = (semi[a - 14:a + 14] - lo) / (hi - lo)
                up = np.flatnonzero(seg > 0.9)
                down = np.flatnonzero(seg[: up[0]] < 0.1) if len(up) else []
                if len(down):
                    rows["turn"].append((up[0] - down[-1]) / FPS * 1000)
                    rows["dip"].append(loud[a - 5:a + 6].min() - np.median(loud[a - 14:a + 14]))
    out = {}
    for k, v in rows.items():
        x = np.array(v)
        if k in ("wander", "extent", "swell") and len(x):
            out[k] = float(np.average(x, weights=w))
        elif k == "rate" and len(x):
            strong = np.array(rows["extent"]) > 0.1
            out[k] = float(np.median(x[strong])) if strong.any() else float("nan")
        elif k == "bias" and len(x):
            out[k] = float(np.median(np.abs(x)))
        else:
            out[k] = float(np.median(x)) if len(x) else float("nan")
    return out


def faults(ph: np.ndarray, word: np.ndarray, note: np.ndarray, since: np.ndarray, semi: np.ndarray, loud: np.ndarray
           ) -> dict[str, int]:
    """How many vowels stay more than 60 cents beside their note, how often the level caves in inside a vowel, at its
    edge and between two of a word. Everything is per frame."""
    vowel = np.isin(ph, sing.VOWEL) & (note > 0)
    cut = np.flatnonzero(np.r_[True, (since[1:] == 0) | (ph[1:] != ph[:-1]) | (vowel[1:] != vowel[:-1]), True])
    far = [abs(np.median((semi - note)[a + (b - a) // 4:b - (b - a) // 4])) > 0.6
           for a, b in zip(cut, cut[1:]) if vowel[a] and b - a > 5]
    return dict(off=int(sum(far)), hole=sum(d > 6 for *_, d in sing.sags(vowel, ph, since == 0, loud)),
                edge=sum(level - loud[t[2:9]].mean() > 5 for t, level in sing.edges(ph, loud)),
                seam=sum((least > loud[t]).any() for t, least in sing.seams(ph, word, loud)))


def answers(net: perform.Performer, tl: Timeline, clips: list[dict], steps: int) -> None:
    """What is sung when a trait is told, in the units of traits.TRAITS, the middle of the clips."""
    size, names = min(c["n"] for c in clips), [k for k in traits.TRAITS if k not in ("lowest", "highest")]
    b = tl.window([c["at"] for c in clips], size, [k for k in perform.KEYS if k != "stress"], sound=False)
    b["singer"] = torch.full((len(clips), size), net.shape.singers)
    note = b["note"].numpy().astype(int)
    sure = ((b["voiced"] > 0) & (b["ok"] > 0) & (b["n_ok"] > 0)).numpy()

    def read(semis: np.ndarray, loud: np.ndarray, noise: np.ndarray) -> dict[str, float]:
        x = [traits.of_curves(semis[i], loud[i], noise[i], note[i], b["n_since"][i].numpy() == 0,
                              traits.VOWEL[b["ph"][i].numpy()], sure[i]) for i in range(len(clips))]
        with np.errstate(all="ignore"):
            return dict(zip(traits.TRAITS, np.nanmedian(x, 0)))

    def sung(said: np.ndarray) -> dict[str, float]:
        z, no = torch.from_numpy(np.tile(said, (1, size, 1)).astype("f4")), torch.zeros(1)
        way = dict(traits=z.nan_to_num(), know_traits=z.isfinite(), know_tech=no, know_level=no, know_vib=no)
        x = [net.sing({k: v[i:i + 1] for k, v in b.items()} | way, steps, seed=i) for i in range(len(clips))]
        off, loud, noise = (torch.cat(v).double().numpy() for v in zip(*x))
        return read(note + off, loud, noise)

    f0, loud, noise = (b[k].double().numpy() for k in ("f0", "loud", "noise"))
    none = np.full(len(traits.TRAITS), np.nan)
    own, free = read(69 + 12 * np.log2(f0 / 440), loud, noise), sung(none)
    print(f"{len(clips)} clips of {size / FPS:.0f} s".ljust(24) + "".join(f"{k:>11s}" for k in (
        "recorded", "untold", "told", "sung", "told", "sung")))
    for k in names:
        row = [own[k], free[k]]
        for much in (-1.0, 1.0):
            said = np.where([j == k for j in traits.TRAITS], much, none)
            row += [traits.in_units(said)[k], sung(said)[k]]
        print(k.ljust(24) + "".join(f"{x:11.2f}" for x in row), flush=True)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("perf")
    a.add_argument("--told", action="store_true")
    a.add_argument("--sets", nargs="+", default=["it", "de", "fr"])
    a.add_argument("--who", nargs="*", default=[])
    a.add_argument("--n", type=int, default=6)
    a.add_argument("--heat", type=float, default=1.0)
    a.add_argument("--steps", type=int, default=32)
    a.add_argument("--plot")
    o = a.parse_args()
    torch.set_num_threads(6)
    net, meta = perform.load(o.perf, "cpu")
    tl, held = Timeline(o.sets), set(meta["held"])
    perform.prepare(tl, held)
    by: dict[str, list] = {}
    for c in tl.clips:
        if c["id"] in held and 400 < c["n"] < 1400 and (not o.who or c["singer"] in o.who):
            by.setdefault(c["singer"], []).append(c)
    if o.told:
        return answers(net, tl, [c for v in by.values() for c in [c for c in v if c["n"] > 700][: o.n]], o.steps)
    print(f"{o.perf} at step {meta['step']}".ljust(28) + "".join(f"{k:>16s}" for k in (*NAMES, *FAULTS))
          + "   (sung / made)")
    keep = []
    for s, clips in by.items():
        got: dict[str, list] = {"sung": [], "made": []}
        wrong = {k: dict.fromkeys(FAULTS, 0) for k in got}
        time = 0.0
        for j, c in enumerate(clips[: o.n]):
            q = slice(c["at"], c["at"] + c["n"])
            b = tl.window([c["at"]], c["n"], perform.KEYS, sound=False)
            b["singer"] = torch.full((1, c["n"]), meta["singers"].index(s))
            b |= dict(know_tech=b["tech_said"][:, 0].float(), know_level=torch.zeros(1), know_vib=torch.zeros(1))
            off, loud, _ = (x[0] for x in net.sing(b, steps=o.steps, seed=j, heat=o.heat))
            note, since = tl.f["note"][q].astype(int), tl.f["n_since"][q]
            real = 69 + 12 * np.log2(tl.f["f0"][q] / 440)
            made = np.where(note > 0, note + off.numpy(), real)
            v = tl.f["voiced"][q] > 0
            got["sung"].append(numbers(real, tl.f["loud"][q].astype(float), note, since, v))
            got["made"].append(numbers(made, loud.numpy().astype(float), note, since, v))
            ph, word = tl.f["ph"][q].astype(int), np.array(c["word"])[rows(c, c["n"])]
            time += (np.isin(ph, sing.VOWEL) & (note > 0)).sum() / FPS / 60
            for k, x, y in ("sung", real, tl.f["loud"][q]), ("made", made, loud.numpy()):
                for f, n in faults(ph, word, note, since, x, y.astype(float)).items():
                    wrong[k][f] += n
            if j == 0:
                keep.append((c, real, made, tl.f["loud"][q].astype(float), loud.numpy(), note, v))
        with np.errstate(all="ignore"):
            m = {k: {x: np.nanmean([r[x] for r in v]) if any(np.isfinite(r[x]) for r in v) else np.nan
                     for x in NAMES} for k, v in got.items()}
        print(f"{s:13s} {len(clips[: o.n])} clips".ljust(28) + "".join(
            f"{m['sung'][k]:8.2f}/{m['made'][k]:7.2f}" for k in NAMES) + "".join(
            f"{wrong['sung'][k] / time:8.1f}/{wrong['made'][k] / time:7.1f}" for k in FAULTS), flush=True)
    if o.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2 * len(keep), 1, figsize=(18, 4.2 * len(keep)), squeeze=False)
        for i, (c, real, made, l0, l1, note, v) in enumerate(keep):
            t = np.arange(len(real)) / FPS
            x = ax[2 * i][0]
            x.plot(t, np.where(note > 0, note, np.nan), color="0.6", lw=3, alpha=0.5)
            x.plot(t, np.where(v, real, np.nan), lw=1, label="sung")
            x.plot(t, np.where(v, made, np.nan), lw=1, label="made")
            x.set_title(f"{c['singer']}  {c['song']}  {' '.join(c['txt'])[:120]}", loc="left", fontsize=9)
            x.legend(loc="upper right")
            x.grid(alpha=0.3)
            ax[2 * i + 1][0].plot(t, l0, lw=1), ax[2 * i + 1][0].plot(t, l1, lw=1)
            ax[2 * i + 1][0].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(o.plot, dpi=60)


if __name__ == "__main__":
    main()

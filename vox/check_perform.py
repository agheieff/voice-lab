"""Does the performer move like the singers it has never heard sing these songs?

For held-out clips it gets the notes, words and true timing and makes its own pitch and loudness.
The numbers of both are listed side by side, singer by singer.

    python -m vox.check_perform PERF [--n 6] [--who ...] [--plot OUT.png]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from . import perform
from .audio import FPS
from .data import Timeline
from .measure import _smooth

KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "note", "note_prev", "note_next", "n_since", "n_until",
        "tech", "singer", "lang", "bel", "n_loud", "n_vib")
NAMES = ("wander", "rate", "extent", "swell", "bias", "scoop", "turn", "dip")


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


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("perf")
    a.add_argument("--sets", nargs="+", default=["it", "de", "fr"])
    a.add_argument("--who", nargs="*", default=[])
    a.add_argument("--n", type=int, default=6)
    a.add_argument("--heat", type=float, default=1.0)
    a.add_argument("--steps", type=int, default=32)
    a.add_argument("--plot")
    o = a.parse_args()
    torch.set_num_threads(6)
    net, meta = perform.load(o.perf, "cpu")
    tl = Timeline(o.sets)
    perform.summarise(tl)
    held = set(meta["held"])
    by: dict[str, list] = {}
    for c in tl.clips:
        if c["id"] in held and 400 < c["n"] < 1400 and (not o.who or c["singer"] in o.who):
            by.setdefault(c["singer"], []).append(c)
    print(f"{o.perf} at step {meta['step']}   " + "".join(f"{k:>16s}" for k in NAMES) + "   (sung / made)")
    keep = []
    for s, clips in by.items():
        got: dict[str, list] = {"sung": [], "made": []}
        for j, c in enumerate(clips[: o.n]):
            q = slice(c["at"], c["at"] + c["n"])
            b = {k: torch.from_numpy(np.asarray(tl.f[k][q]))[None] for k in KEYS}
            b["singer"] = torch.full((1, c["n"]), meta["singers"].index(s))
            b |= dict(know_level=torch.zeros(1), know_vib=torch.zeros(1))
            off, loud, _ = (x[0] for x in net.sing(b, steps=o.steps, seed=j, heat=o.heat))
            note, since = tl.f["note"][q].astype(int), tl.f["n_since"][q]
            real = 69 + 12 * np.log2(tl.f["f0"][q] / 440)
            made = np.where(note > 0, note + off.numpy(), real)
            v = tl.f["voiced"][q] > 0
            got["sung"].append(numbers(real, tl.f["loud"][q].astype(float), note, since, v))
            got["made"].append(numbers(made, loud.numpy().astype(float), note, since, v))
            if j == 0:
                keep.append((c, real, made, tl.f["loud"][q].astype(float), loud.numpy(), note, v))
        with np.errstate(all="ignore"):
            m = {k: {x: np.nanmean([r[x] for r in v]) if any(np.isfinite(r[x]) for r in v) else np.nan
                     for x in NAMES} for k, v in got.items()}
        print(f"{s:13s} {len(clips[: o.n])} clips        " + "".join(
            f"{m['sung'][k]:8.2f}/{m['made'][k]:7.2f}" for k in NAMES), flush=True)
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

"""Does a word that was filled in give itself away? Several ways of performing it are compared.

    python -m vox.check_fill choose DIR [--n 440]            # recordings, their notes, the habits of their singers
    python -m vox.check_fill sing DIR --part 0 220 [--device cuda]
    python -m vox.check_fill judge DIR [--device cuda]

About 0.9 seconds are cut out of every recording and sung again, told nobody's name. For each way a critic learns from
two thirds of the pairs which is the recording, and is asked about the rest; it knows where to look. 50 of 100 is
guessing. The words, their times and the voice are the same in all of them; what differs is who gives pitch, level and
breath noise:

recording    the recording itself: what the voice alone gives away
words        the recording's, written as a take and read back
performer    the network by itself, as vox.mend does it
own habits   the network with the habits of the notes around the hole, --habits own
habits       the network with the singer's habits, from other lines of the same singer
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from . import chain, critic, example, manner, mend, sing, take
from .audio import FPS, mel
from .data import Timeline
from .paths import fresh, plainly

WAYS = ("recording", "words", "performer", "own habits", "habits")
SIZE, LINES = critic.SIZE, 12


def lines(tl: Timeline, clips: list[dict]) -> list[tuple[dict, example.Example]]:
    """Clips of a set as if they had been heard by example.listen, with the notes that are sung in them."""
    out = []
    for c in clips:
        q = slice(c["at"], c["at"] + c["n"])
        f0, voiced = tl.f["f0"][q].astype(float), tl.f["voiced"][q]
        loud = tl.f["loud"][q].astype(np.float32)
        note, tuning = example.notes(np.where(voiced > 0, f0, 0), voiced)
        try:
            clip = example.give_notes(dict(c, bad=c.get("bad", [0] * len(c["ph"]))), note)
        except ValueError:  # a sound without a frame of its own
            continue
        x = tl.wave(c["at"], c["n"]).astype(np.float32) / 32768
        out.append((c, example.Example(x, 1.0, clip, np.where(voiced > 0, f0, 0), voiced, loud,
                                       np.minimum(tl.f["noise"][q].astype(np.float32), loud),
                                       mel(torch.from_numpy(x)[None])[0].numpy()[:c["n"]], c["lang"], tuning)))
    return out


def choose(folder: Path, names: list[str], n: int) -> None:
    fresh(folder, "chosen.pkl", "*.npz")
    tl, rng = Timeline(names), np.random.default_rng(0)
    clips = [c for c in tl.clips if c["n"] >= SIZE and tl.f["bel"][c["at"]] == 1]
    clips = [clips[i] for i in rng.permutation(len(clips))]
    chosen = lines(tl, clips[: n + n // 8])[:n]
    rows, ids = [], {c["id"] for c, _ in chosen}
    for c, e in chosen:
        lo = int(rng.integers(0, c["n"] - SIZE + 1))
        a, b = critic.word(tl.f["ph"][c["at"] + lo:c["at"] + lo + SIZE])
        rows.append(dict(singer=c["singer"], e=e, lo=lo, a=lo + a, b=lo + b))
    habits = {}
    for who in sorted({r["singer"] for r in rows}):
        other = [c for c in clips if c["singer"] == who and c["id"] not in ids] or [
            c for c in tl.clips if c["singer"] == who and c["id"] not in ids and c["n"] > 300]
        parts = [take.heard(e)[:2] for _, e in lines(tl, other[:LINES])]
        if parts:
            habits[who] = manner.read(parts, who, manner.Prior.load())
        print(who, sum(r["singer"] == who for r in rows), "holes; habits from", habits[who].about if parts else
              "nothing", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chosen.pkl").write_bytes(pickle.dumps((rows, habits)))


def ways(r: dict, habits: dict, singer: sing.Singer, seed: int, steps: int) -> dict[str, np.ndarray]:
    """The picture of the window for each way of performing the hole."""
    e, lo, hi, a, b = r["e"], r["lo"], r["lo"] + SIZE, r["a"], r["b"]
    st = sing.Style(tune=0.4, seed=seed)
    f, here, f0, curves, _ = mend.performed(e, e.clip, lo, hi, a, b, singer, st)
    real = example.fill(e.f0)[lo:hi].astype(np.float32), (None, e.loud[lo:hi], e.noise[lo:hi])
    row, said, usual = take.heard(e)
    y, lv, air = take.write(row, said, e.n)
    sung = (here & (y[lo:hi] > 0))
    y, lv, air = y[lo:hi], lv[lo:hi] + usual, np.minimum(air, 0)[lo:hi]
    out = {"recording": real, "performer": (f0, curves), "words": (
        np.where(sung, 440 * 2 ** ((y - 6900) / 1200 + e.tuning / 12), real[0]).astype(np.float32),
        (None, np.where(sung, lv, real[1][1]), np.where(sung, lv + air, real[1][2])))}
    inside = [k for k, n in enumerate(row) if a / FPS - 0.01 <= n.at < b / FPS - 0.01]
    hole = range(inside[0], inside[-1] + 1) if inside else range(0)
    for name in ("own habits", "habits"):
        h = habits.get(r["singer"]) if name == "habits" else manner.beside(row, said, hole) if hole else None
        out[name] = out["performer"]
        if h and hole:
            hand = take.Hand(take.Take(), row, habit=h, seed=seed, only=hole)
            out[name] = mend._tell(e, e.clip, lo, hi, here, f0, curves, hand, st.diction)[:2]
    return {name: mend.picture(singer, f, here, *out[name], {}, st, False, steps)[0][0, :SIZE].float().cpu().numpy()
            for name in WAYS}


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("task", choices=("choose", "sing", "judge"))
    a.add_argument("folder", type=Path)
    a.add_argument("--sets", nargs="+", default=["it", "de", "fr"])
    a.add_argument("--n", type=int, default=440)
    a.add_argument("--part", nargs=2, type=int, default=[0, 10 ** 6])
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.device != "cpu":
        from . import polite
        polite.claim()
    t = time.time()
    if o.task == "choose":
        return choose(o.folder, o.sets, o.n)
    rows, habits = pickle.loads((o.folder / "chosen.pkl").read_bytes())
    if o.task == "sing":
        singer = sing.Singer(device=o.device)
        for k in range(o.part[0], min(o.part[1], len(rows))):
            if not (f := o.folder / f"{k}.npz").exists():
                np.savez(f, **{w: v.astype(np.float16) for w, v in ways(rows[k], habits, singer, k, o.steps).items()})
        return print(f"{time.time() - t:.0f} s")
    made = [np.load(o.folder / f"{k}.npz") for k in range(len(rows))]
    look, ph = np.zeros((len(rows), SIZE), np.float32), np.zeros((len(rows), SIZE), np.int64)
    for k, r in enumerate(rows):
        look[k, r["a"] - r["lo"]:r["b"] - r["lo"]] = 1
        ph[k] = chain.label_frames(r["e"].clip, r["e"].n)["ph"][r["lo"]:r["lo"] + SIZE]
    real = torch.from_numpy(np.stack([r["e"].mel[r["lo"]:r["lo"] + SIZE] for r in rows])).float()
    asked = len(rows) // 3
    for way in WAYS:
        x = [v.to(o.device) for v in (real, torch.from_numpy(np.stack([m[way] for m in made])).float(),
                                      torch.from_numpy(ph))]
        got = []
        for seed in range(6):  # the examination goes round, and every critic is another one
            turn = torch.from_numpy(np.roll(np.arange(len(rows)), -asked * (seed % 3))).to(o.device)
            see = torch.from_numpy(look).to(o.device)[turn]
            r, m = critic.judge(*(v[turn] for v in x), asked, seed, see)
            w = see[:asked].cpu()
            one, two = ((v * w).sum(1) / w.sum(1) for v in (r, m))
            got.append((float((one > two).float().mean()), float((one[:, None] > two[None]).float().mean())))
        pair, two = np.array(got).T
        print(f"{way:12s} right for {pair.mean():.1%} of the pairs (from {pair.min():.0%} to {pair.max():.0%} in six "
              f"examinations), {two.mean():.1%} of any two", flush=True)
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()

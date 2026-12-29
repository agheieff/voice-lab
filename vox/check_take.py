"""Does a take do what it says?

    python -m vox.check_take loss [--device cuda]     # curves written as words and read again: what is lost
    python -m vox.check_take edits [--device cuda]    # what notes were asked for, against what is found in the sound

loss: a rendering of a line, another one from its curves as the words give them back, and for comparison one with
another seed of the voice (the same curves) and one with another performance. The distances are taken between sounds:
pitch as the tracker hears it, the level and the picture of the spectrum, inside vowels.

edits: long notes are asked for vibratos, slides, swells and tunings at random, the line is sung, and the take is read
from the sound alone; only which sound and note is where is known beforehand.
"""

from __future__ import annotations

import argparse
import functools
import time
from pathlib import Path

import numpy as np
import soxr
import torch

from . import chain, edit, shape, sing, stage, take
from .audio import FPS, HOP, SR, mel
from .pack import aperiodic, loudness
from .rmvpe import RATE, Tracker, fill


@functools.cache
def _tracker() -> Tracker:
    return Tracker("cpu")


def heard(y: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Pitch, level, breath noise and picture of a sound."""
    x = torch.from_numpy(np.pad(y, (0, max(0, n * HOP - len(y))))[: n * HOP].astype(np.float32))
    f0 = np.asarray(_tracker().many([soxr.resample(x.numpy(), SR, RATE, quality="HQ")], [n])[0], float)
    lv = loudness(x[None])[0]
    air = torch.minimum(aperiodic(x, torch.from_numpy(fill(f0)).float()), lv)
    return dict(f0=f0, loud=lv.numpy().astype(float)[:n], noise=air.numpy().astype(float)[:n],
                mel=mel(x[None])[0].numpy()[:n] * 8.686)


def apart(a: dict, b: dict, ph: np.ndarray) -> list[float]:
    """Cents, dB and dB of the picture between two sounds inside vowels: median and 95 %."""
    q = take.VOWEL[ph] & (a["f0"] > 0) & (b["f0"] > 0)
    cents = np.abs(1200 * np.log2(a["f0"][q] / b["f0"][q]))
    level = np.abs(a["loud"][q] - b["loud"][q])
    top = np.maximum(a["mel"], b["mel"]).max(1, keepdims=True) - 45  # what is lower cannot be heard
    picture = np.abs(np.maximum(a["mel"], top) - np.maximum(b["mel"], top))[q].mean(1)
    return [float(np.percentile(v, p)) for v in (cents, level, picture) for p in (50, 95)]


def loss(singer: sing.Singer, song, st: sing.Style, steps: int) -> None:
    _, f = singer.sing(song, st, steps=steps, tell=True)
    k = f["kept"]
    n, ph = k.rec["n"], k.frames["ph"]
    first = heard(k.y, n)
    b = singer.frames(k.rec, k.lang, st)
    base = {q: torch.from_numpy(np.array(v)).to(singer.dev)[None] for q, v in k.frames.items() if q != "know_tech"}
    base |= dict(know_tech=torch.from_numpy(k.frames["know_tech"]).to(singer.dev))
    print(f"{len(k.row)} notes, {n / FPS:.0f} s; from the first rendering in cents, dB, dB of the picture: "
          "median and 95 %")
    rows = {}
    for detail in (0.5, 1.0):
        said, usual = take.read(k.row, ph, *k.curves, detail=detail)
        y, lv, air = take.write(k.row, said, n)
        sung_ = y > 0
        f0, loud, noise = (np.where(sung_, new, old) for new, old in zip(
            (440 * 2 ** ((y - 6900) / 1200), lv + usual, np.minimum(lv + usual + air, lv + usual)), k.curves))
        c = b | singer.told(k.lang, b, f0, loud, noise) | {q: base[q] for q in ("know_tech",)}
        rows[f"from its words, detail {detail:g}"] = singer.sound(c, st, steps)[0]
    other = sing.replace(st, seed=st.seed + 1)
    rows["another seed of the voice, same curves"] = singer.sound(b | base, other, steps)[0]
    rows["another performance"] = singer.sound(singer.performance(song, k.rec, other), st, steps)[0]
    for name, y in rows.items():
        print(f"{name:42s}" + " ".join(f"{v:6.2f}" for v in apart(first, heard(y, n), ph)), flush=True)


def asked(rng: np.random.Generator, long: float, before: bool) -> dict:
    """Something to ask of a long note."""
    out: dict = dict(tune=int(rng.integers(-30, 31)))
    begin = float(rng.uniform(0.1, 0.45 * long))
    out["vibrato"] = {"width": int(rng.integers(25, 130)), "rate": round(float(rng.uniform(4.3, 6.8)), 1),
                      "from": round(begin, 2), "grow": 0.2} if rng.random() > 0.2 else 0
    out["swell"] = [[0, -int(rng.integers(0, 9))], [round(float(rng.uniform(0.3, 0.7)), 1), 0],
                    [1, -int(rng.integers(0, 9))]]
    out |= dict(scoop=0, course=0, attack=0, release=0, fall=0, swing=0)
    if before:
        ms = int(rng.integers(50, 300))
        out["slide"] = dict(ms=ms, at=-ms + 20, shape=0.0)
    return out


def passage(hz: np.ndarray, at: float, a: int, b: int) -> tuple[float, float] | None:
    """How a pitch gets from note a to note b around a time: ms from a fifth to four fifths of the way, and when half
    of it is done."""
    t = (np.arange(len(hz)) + 0.5) / FPS
    q = (t > at - 0.4) & (t < at + 0.3) & (hz > 0)
    share = (69 + 12 * np.log2(np.maximum(hz[q], 20) / 440) - a) / (b - a)
    if len(share) < 9 or share.max() < 0.85 or share[:np.argmax(share)].min(initial=1) > 0.15:
        return None
    over = [int(np.argmax(share > x)) for x in (0.5, 0.8)]
    under = int(np.flatnonzero(share[: over[0] + 1] < 0.2)[-1]) if (share[: over[0] + 1] < 0.2).any() else 0
    fine = [np.interp(x, share[under:over[1] + 1], t[q][under:over[1] + 1]) for x in (0.2, 0.5, 0.8)]
    return 1000 * (fine[2] - fine[0]), 1000 * (fine[1] - at)


def edits(singer: sing.Singer, song, st: sing.Style, steps: int, rounds: int) -> None:
    _, f = singer.sing(song, st, steps=steps, tell=True)
    k, rows, curves = f["kept"], [], []
    offs = chain.vowel_ends(k.row)
    long = [i for i, (n, off) in enumerate(zip(k.row, offs)) if off - n.at > 0.7]
    rng = np.random.default_rng(st.seed)
    for _ in range(rounds):
        for part in (long[::2], long[1::2]):  # what is asked of a note must not depend on a neighbour's wish
            wish = {i: asked(rng, offs[i] - k.row[i].at, i > 0 and k.row[i - 1].end is None and all(
                "voiced" in take.phones.has(p) for p, _ in k.row[i].onset)) for i in part}
            new, spans = edit.again(singer, k, take.Take(notes=[
                dict(n=i + 1, **{q: v for q, v in w.items() if v != {}}) for i, w in wish.items()]), steps)
            h = heard(new.y, new.rec["n"])
            said, usual = take.read(new.row, new.frames["ph"], fill(h["f0"]), h["loud"], h["noise"],
                                    (h["f0"] > 0).astype(int), 1.0)
            q = take.VOWEL[new.frames["ph"]] & (h["f0"] > 0)
            curves.append(np.abs(1200 * np.log2(h["f0"][q] / new.curves[0][q])))
            for i, w in wish.items():
                way = [None, None]
                if "slide" in w and abs(k.row[i].midi - k.row[i - 1].midi) > 1:
                    asked_for = take.write(new.row, [d | (dict(vibrato=take.NONE["vibrato"]) if j == i else {})
                                                     for j, d in enumerate(new.said)], len(h["f0"]))[0]
                    way = [passage(x, new.row[i].at, k.row[i - 1].midi, k.row[i].midi) for x in (
                        np.where(asked_for > 0, 440 * 2 ** ((asked_for - 6900) / 1200), 0), h["f0"])]
                rows.append((w, way, said[i], offs[i] - k.row[i].at))
    got: dict[str, list] = {q: [] for q in ("tune", "vibrato width", "vibrato rate", "vibrato begins, ms",
                                            "slide lasts, ms", "slide is halfway, ms", "swell at the beginning",
                                            "swell at the end")}
    straight = []
    for w, way, r, long_ in rows:
        got["tune"].append((w["tune"], r["tune"] + shape.middle(r.get("course"))))
        v, u = w["vibrato"], r.get("vibrato")
        if not v:
            straight.append(shape.middle(u["width"]) if u else 0.0)
        elif u:
            late = np.linspace(min(0.8, (v["from"] + v["grow"]) / long_), 0.95, 30)
            got["vibrato width"].append((v["width"], shape.course(u["width"], late).mean()))
            got["vibrato rate"].append((v["rate"], shape.course(u["rate"], late).mean()))
            t = np.linspace(0, long_, 400)  # where it has half its size
            wide = shape.course(u["width"], t / long_) * shape.ease((t - u["from"]) / max(1e-3, u["grow"]))
            got["vibrato begins, ms"].append((1000 * (v["from"] + 0.1),
                                              1000 * t[np.argmax(wide > 0.5 * wide[t > 0.5 * long_].max())]))
        if all(way):
            got["slide lasts, ms"].append((way[0][0], way[1][0]))
            got["slide is halfway, ms"].append((way[0][1], way[1][1]))
        c = shape.course(r.get("swell"), np.array([0.06, *np.linspace(0.3, 0.7, 9), 0.94]))
        a = shape.course(w["swell"], np.array([0.06, *np.linspace(0.3, 0.7, 9), 0.94]))
        got["swell at the beginning"].append((a[0] - a[1:-1].max(), c[0] - c[1:-1].max()))
        got["swell at the end"].append((a[-1] - a[1:-1].max(), c[-1] - c[1:-1].max()))
    print(f"{len(rows)} wishes for {len(long)} notes; asked and found in the sound")
    x = np.concatenate(curves)
    print(f"the pitch heard is {np.median(x):.1f} cents from the curves that the voice was given (95 %: "
          f"{np.percentile(x, 95):.0f}), in vowels")
    for q, v in got.items():
        if len(v) < 3:
            continue
        a, b = np.array(v, float).T
        print(f"{q:24s} n={len(a):3d}  off by {np.median(np.abs(a - b)):6.2f} (95 %: "
              f"{np.percentile(np.abs(a - b), 95):6.2f}), on average {np.mean(b - a):+6.2f}, "
              f"correlation {np.corrcoef(a, b)[0, 1]:.2f}")
    print(f"asked for none: a vibrato of {np.median(straight):.0f} cents is found (95 %: "
          f"{np.percentile(straight, 95):.0f})" if straight else "")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("task", choices=("loss", "edits"))
    a.add_argument("--piece", type=Path, default=Path(__file__).parents[1] / "songs/dona", help="a folder of vox.stage")
    a.add_argument("--bars", type=int, default=0, help="only the beginning of the piece")
    a.add_argument("--rounds", type=int, default=4)
    a.add_argument("--singer", default="IT-Bass-1")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--takes", type=int, default=4)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.device != "cpu":
        from . import polite
        polite.claim()
    t = time.time()
    piece = stage.Piece(o.piece)
    song = piece.song(piece.parts[0], str(o.bars + 1) if o.bars else "end")
    st = sing.Style(voice={o.singer: 1.0}, takes=o.takes, seed=o.seed)
    singer = sing.Singer(device=o.device)
    if o.task == "loss":
        loss(singer, song, st, o.steps)
    else:
        edits(singer, song, st, o.steps, o.rounds)
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()

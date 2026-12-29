"""Learn a singer from minutes of recordings. That brings the vowels nearer to the singer's than --like does.

    python -m vox.adopt NAME RECORDING... --lang it [--steps 1200]

Every recording is one voice alone. If a text file of the same name lies beside it (aria.wav, aria.txt), that has the
words; without it the ear writes down what it hears, which is less exact. For half an hour of recordings the learning
takes ten minutes on the card.

It makes voice2-NAME and perf2-NAME, in which the singer is called NAME:

    python -m vox.render SCORE OUT.wav --voice voice2-NAME --perf perf2-NAME --singer NAME

The sets that the models learnt from are mixed in, as far as they are here: from them the voice keeps the sounds and
the notes that NAME never sang. A voice that goes by cards (vox/hue.py) gets one of NAME, read from the same recordings.

Only with the singer's consent.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from . import example, phones
from .audio import FPS, HOP
from .pack import FRAME, label_frames
from .paths import MODELS, SETS, need, plainly
from .rmvpe import fill

REST = (phones.SIL, phones.BREATH)


def parts(clip: dict, longest: float = 1.5, room: float = 0.35) -> list[tuple[int, int]]:
    """Frames of the recording between its long rests, with a little of the rest on both sides."""
    t = [*clip["t0"], clip["n"] / FPS]
    rows: list[list[float]] = []
    for i, p in enumerate(clip["ph"]):
        if p in REST:
            continue
        if rows and t[i] - rows[-1][1] < longest:
            rows[-1][1] = t[i + 1]
        else:
            rows.append([t[i], t[i + 1]])
    out = [(max(0, int((a - room) * FPS)), min(clip["n"], int((b + room) * FPS))) for a, b in rows]
    return [(a, b) for a, b in out if b - a > 100]


def cut(clip: dict, a: int, b: int) -> dict:
    """The labels between two frames."""
    t = np.array(clip["t0"]) * FPS
    keep = [i for i in range(len(t)) if t[i] < b and (t[i + 1] if i + 1 < len(t) else clip["n"]) > a]
    out = {k: [clip[k][i] for i in keep] for k in ("ph", "word", "pitch", "kind", "notedur", "tech", "guess", "bad",
                                                   "clear")}
    return out | dict(t0=[max(0.0, float(t[i] - a) / FPS) for i in keep], n=b - a)


def gather(name: str, recordings: list[Path], lang: str, device: str) -> float:
    """A set of the training format from recordings; gives its minutes."""
    out = SETS / name
    if out.exists() and not (out / "adopted").exists():
        raise SystemExit(f"{out} is a set of another kind; choose another name")
    out.mkdir(parents=True, exist_ok=True)
    (out / "adopted").touch()
    clips, at = [], 0
    files = {k: open(out / f"{k}.bin", "wb") for k in FRAME}
    with open(out / "wave.i16", "wb") as w:
        for f in recordings:
            text = f.with_suffix(".txt")
            e = example.listen(f, lang, text.read_text("utf-8") if text.exists() else "", device)
            hz = fill(e.f0)
            for a, b in parts(e.clip):
                c = cut(e.clip, a, b)
                lab = label_frames(c, b - a) | dict(f0=hz[a:b], voiced=e.voiced[a:b], loud=e.loud[a:b],
                                                    noise=e.noise[a:b])
                (e.x[a * HOP:b * HOP] * 32767).round().clip(-32767, 32767).astype("<i2").tofile(w)
                for k, t in FRAME.items():
                    np.asarray(lab[k]).astype(t).tofile(files[k])
                clips.append(c | dict(id=f"{name}/{f.stem}/{a}", singer=name, song=f.stem, lang=lang, method="", at=at,
                                      tuning=e.tuning, tech_said=0))
                at += b - a
            print(f"{f.name}: {e.n / FPS:.0f} s, {sum(p not in REST for p in e.clip['ph'])} sounds, "
                  f"{np.mean(np.array(e.clip['bad']) > 0):.0%} not confirmed", flush=True)
    for q in files.values():
        q.close()
    (out / "clips.json").write_text(json.dumps(clips, ensure_ascii=False), "utf-8")
    return at / FPS / 60


def run(*job: str) -> None:
    """In a program of its own. Every one of them waits for the graphics card and gives it back when it ends; whoever
    starts them must not have it."""
    if code := subprocess.run([sys.executable, "-m", *job]).returncode:
        raise SystemExit(code)


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("recordings", nargs="+", type=Path)
    a.add_argument("--lang", required=True)
    a.add_argument("--steps", type=int, default=1200)
    a.add_argument("--voice", default="voice2")
    a.add_argument("--perf", default="perf2")
    a.add_argument("--device", default="cpu", help="where the recordings are read; the learning needs a card")
    a.add_argument("--only-read", action="store_true", help="make the set and stop")
    o = a.parse_args()
    if o.only_read:
        if o.device != "cpu":
            from . import polite
            polite.claim()
        much = gather(o.name, o.recordings, o.lang, o.device)
        return print(f"{much:.1f} minutes of singing", flush=True)
    run("vox.adopt", o.name, *map(str, o.recordings), "--lang", o.lang, "--device", o.device, "--only-read")
    voice = torch.load(need(MODELS / f"{o.voice}.pt"), weights_only=True, map_location="cpu")
    sets = [s for s in voice["sets"] if (SETS / s / "clips.json").exists()] + [o.name]
    if len(sets) == 1:
        print("none of the sets the voice learnt from is here: it will know NAME better, and everything else less")
    same = ["--steps", str(o.steps), "--lr", "1e-4", "--sets", *sets, "--new", o.name]
    jobs = [["vox.train_voice", f"{o.voice}-{o.name}", "--start", o.voice, *same],
            ["vox.perform", f"{o.perf}-{o.name}", "--start", o.perf, *same]]
    if voice["shape"].get("hues"):
        cards = f"cards-{o.name}"
        jobs[0] += ["--cards", cards]
        jobs.insert(0, ["vox.hue", o.name, "--to", voice.get("cards") or "cards", "--name", cards])
    for job in jobs:
        run(*job)


if __name__ == "__main__":
    main()

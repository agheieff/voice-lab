"""How close does the voice come to clips it has never heard?

For held-out clips it is given what was sung (sounds, pitch, loudness, breath noise) and paints the
sound itself. Compared with the recording: spectral distance on the parts one can hear, and how
well the aligner still recognises every sound. The recording passed through the vocoder alone
shows what the last step costs by itself.

    python -m vox.check VOICE [--n 12] [--push 2.2] [--out DIR]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import phones, vocoder, voice
from .align import Aligner
from .audio import FPS, SR, mel, save
from .data import Timeline
from .paths import DATA, MODELS

KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "f0", "loud", "noise", "tech", "singer", "lang",
        "bel")
GROUPS = {"vowels": lambda p: p in phones.VOWELS,
          "voiced consonants": lambda p: p not in phones.VOWELS and "voiced" in _what(p),
          "voiceless consonants": lambda p: p not in phones.VOWELS and p not in ("SP", "AP")
          and "voiced" not in _what(p)}


def _what(p: str) -> set[str]:
    return {f for f, x in zip(phones.FEATURES, phones.VECTORS[phones.ID[p]]) if x == 1}


def recognise(net: Aligner, m: torch.Tensor, voiced: torch.Tensor, ph: np.ndarray) -> np.ndarray:
    """Probability the aligner gives to the sound that should be there, per frame."""
    p = net(m, voiced).softmax(-1)[0].float().cpu().numpy()
    return p[np.arange(len(ph)), ph]


@torch.inference_mode()
def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("voice")
    a.add_argument("--n", type=int, default=12)
    a.add_argument("--push", type=float, default=2.2)
    a.add_argument("--steps", type=int, default=16)
    a.add_argument("--device", default="cpu")
    a.add_argument("--out", default=str(DATA / "check"))
    a.add_argument("--who", nargs="*", default=[])
    o = a.parse_args()
    torch.set_num_threads(10)
    if o.device != "cpu":
        from . import polite
        polite.claim()
    net, meta = voice.load(MODELS / f"{o.voice}.pt", o.device)
    voc = vocoder.load(device=o.device)
    al = Aligner().to(o.device).eval()
    al.load_state_dict(torch.load(MODELS / "aligner.pt", weights_only=True, map_location="cpu")["net"])
    tl = Timeline(meta["sets"])
    held = [c for c in tl.clips if c["id"] in set(meta["held"]) and 500 < c["n"] < 1100
            and (not o.who or c["singer"] in o.who)]
    by: dict[str, list] = {}
    for c in held:
        by.setdefault(c["singer"], []).append(c)
    pick = [v[k] for k in range(9) for v in by.values() if len(v) > k][:o.n]
    out = Path(o.out) / f"{o.voice}-{meta['step']}"
    rows = []
    for c in pick:
        t0 = time.time()
        s = slice(c["at"], c["at"] + c["n"])
        b = {k: torch.from_numpy(np.asarray(tl.f[k][s]))[None].to(o.device) for k in KEYS}
        b |= dict(loud=b["loud"].float(), noise=b["noise"].float(), shift=torch.zeros(1, device=o.device))
        x = torch.from_numpy(tl.wave(c["at"], c["n"]).astype(np.float32) / 32768)[None].to(o.device)
        real = mel(x)
        made = net.paint(b, steps=o.steps, push=o.push)
        ys = [x[0], voc(real, b["f0"])[0], voc(made, b["f0"])[0]]
        n = c["n"]
        v = torch.from_numpy(tl.f["voiced"][s].astype(np.float32))[None].to(o.device)
        ph = tl.f["ph"][s].astype(int)
        ms = [mel(y[None])[:, :n] for y in ys]
        rec = [recognise(al, m, v, ph) for m in ms]
        loud = (ms[0] > ms[0].amax(-1, keepdim=True) - 7) & (ms[0] > -7)
        dist = [float((m - ms[0]).abs()[loud].mean()) * 8.686 for m in ms[1:]]
        names = np.array(phones.SYMBOLS)[ph]
        parts = {g: np.array([f(p) for p in names]) for g, f in GROUPS.items()}
        rows.append([*dist, *[r[q].mean() if q.any() else np.nan for q in parts.values() for r in rec]])
        tag = f"{c['singer']}_{c['id'].split('#')[-1].replace('/', '_')}"
        for y, kind in zip(ys, ("real", "vocoded", "made")):
            save(out / f"{tag}.{kind}.wav", y.float().cpu().numpy(), SR)
        print(f"{tag:28s} {n / FPS:4.1f} s | distance dB vocoder {dist[0]:.1f} voice {dist[1]:.1f} | "
              + " ; ".join(f"{g} " + "/".join(f"{r[q].mean():.2f}" if q.any() else "-" for r in rec)
                           for g, q in parts.items()) + f" | {time.time() - t0:.0f}s", flush=True)
    m = np.nanmean(np.array(rows, float), 0)
    print(f"\n{o.voice} at step {meta['step']}, {len(rows)} clips. Spectral distance: vocoder alone "
          f"{m[0]:.2f} dB, whole voice {m[1]:.2f} dB. Recognised (real / vocoded / made):")
    for i, g in enumerate(GROUPS):
        print(f"  {g}: " + " / ".join(f"{x:.3f}" for x in m[2 + 3 * i:5 + 3 * i]))


if __name__ == "__main__":
    main()

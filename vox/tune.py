"""Choose how to render: the same held-out clips, sung for real and made with different settings.

Every setting repaints the same clips from the true timing, pitch and loudness. Reported per setting:
  far     Frechet distance between the made and the real set (realness.py); the vocoder alone and
          two halves of the real set show the floor
  dB      spectral distance on audible parts
  sounds  mean probability the aligner gives to the right consonant and vowel
  shim    frame-to-frame change of the spectrum in held vowels, made / real
  hiss    noise share at 4-8 kHz, made minus real, dB

    python -m vox.tune VOICE --push 1 1.5 2 --steps 8 16 [--heat 1] [--n 24] [--device cpu]
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch

from . import phones, vocoder, voice
from .align import Aligner
from .audio import mel
from .check import KEYS, recognise
from .data import Timeline
from .measure import _noise
from .paths import MODELS
from .realness import CLASSICAL, Ear, Space, frechet, reference


@torch.inference_mode()
def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("voice")
    a.add_argument("--push", nargs="+", type=float, default=[1.0, 1.5, 2.0])
    a.add_argument("--steps", nargs="+", type=int, default=[16])
    a.add_argument("--heat", nargs="+", type=float, default=[1.0])
    a.add_argument("--start", nargs="+", type=float, default=[0.0])
    a.add_argument("--n", type=int, default=24)
    a.add_argument("--span", type=int, default=700, help="frames per clip")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    torch.set_num_threads(12)
    if o.device != "cpu":
        from . import polite
        polite.claim()
    net, meta = voice.load(MODELS / f"{o.voice}.pt", o.device)
    voc = vocoder.load(device=o.device)
    al = Aligner().to(o.device).eval()
    al.load_state_dict(torch.load(MODELS / "aligner.pt", weights_only=True, map_location="cpu")["net"])
    tl = Timeline(meta["sets"])
    held = set(meta["held"])
    by: dict[str, list] = {}
    for c in tl.clips:
        if c["id"] in held and c["n"] > 350 and c["singer"] in CLASSICAL + ("FR-Soprano-1",):
            by.setdefault(c["singer"], []).append(c)
    pick = [v[k] for k in range(40) for v in by.values() if len(v) > k][: o.n]
    ear = Ear()
    sp = Space(np.concatenate(list(reference(ear).values())))
    real_w, clips = [], []
    vowel = np.array([p in phones.VOWELS for p in phones.SYMBOLS])
    rest = np.array([p in ("SP", "AP") for p in phones.SYMBOLS])
    for c in pick:
        n = min(c["n"], o.span)
        s = slice(c["at"], c["at"] + n)
        b = {k: torch.from_numpy(np.asarray(tl.f[k][s]))[None].to(o.device) for k in KEYS}
        b |= dict(loud=b["loud"].float(), noise=b["noise"].float(), shift=torch.zeros(1, device=o.device))
        x = torch.from_numpy(tl.wave(c["at"], n).astype(np.float32) / 32768)[None].to(o.device)
        v = torch.from_numpy(tl.f["voiced"][s].astype(np.float32))[None].to(o.device)
        still = (tl.f["voiced"][s] > 0) & vowel[tl.f["ph"][s]] & (tl.f["since"][s] > 6) & (tl.f["until"][s] > 6)
        clips.append((c, n, b, x, v, tl.f["ph"][s].astype(int), still, tl.f["f0"][s]))
        real_w.append(sp(ear(x[0].cpu().numpy(), 0.5)))
    whole = np.concatenate(real_w)

    def judge(ys: list[np.ndarray]) -> str:
        w = np.concatenate([sp(ear(y, 0.5)) for y in ys])
        db, con, vow, shim, hiss = [], [], [], [], []
        for (c, n, b, x, v, ph, still, f0), y in zip(clips, ys):
            m0, m1 = mel(x)[:, :n], mel(torch.from_numpy(y)[None].to(o.device))[:, :n]
            loud = (m0 > m0.amax(-1, keepdim=True) - 7) & (m0 > -7)
            db.append(float((m1 - m0).abs()[loud].mean()) * 8.686)
            r = recognise(al, m1, v, ph)
            con.append(r[~vowel[ph] & ~rest[ph]].mean()), vow.append(r[vowel[ph]].mean())
            if still.sum() > 30:
                d = [np.abs(np.diff(m[0].cpu().numpy()[:, :90] * 8.686, axis=0))[still[1:]].mean() for m in (m0, m1)]
                shim.append(d[1] / d[0])
                h = [_noise(z, f0, still)[2][still].mean() for z in (x[0].cpu().numpy(), y)]
                hiss.append(h[1] - h[0])
        return (f"far {frechet(w, whole):6.2f}   {np.mean(db):5.2f} dB   sounds {np.mean(con):.3f} {np.mean(vow):.3f}"
                f"   shim {np.mean(shim):.2f}   hiss {np.mean(hiss):+.1f}")

    half = [np.concatenate(real_w[k::2]) for k in (0, 1)]
    print(f"{o.voice} at step {meta['step']}, {len(clips)} clips, {sum(c[1] for c in clips) / 86.13:.0f} s;"
          f" real half against real half: {frechet(*half):.2f}", flush=True)
    print(f"{'recording':34s}", judge([c[3][0].cpu().numpy() for c in clips]), flush=True)
    print(f"{'recording through the vocoder':34s}",
          judge([voc(mel(c[3]), c[2]["f0"])[0].float().cpu().numpy() for c in clips]), flush=True)
    for push, steps, heat, start in itertools.product(o.push, o.steps, o.heat, o.start):
        t = time.time()
        ys = [voc(net.paint(c[2], steps=steps, push=push, heat=heat, start=start, seed=i), c[2]["f0"])[0]
              .float().cpu().numpy() for i, c in enumerate(clips)]
        t = time.time() - t
        name = f"push {push:g} steps {steps} heat {heat:g} start {start:g}"
        print(f"{name:34s}", judge(ys), f"  {t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

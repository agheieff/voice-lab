"""How well does the voice mend an old recording? Clips it never learnt from are worn by known media, so that the right
answer is known.

    python -m vox.check_old sing VOICE DIR [--n 16] [--device cuda]     the renderings, a minute or two on a card
    python -m vox.check_old judge DIR [DIR ...]                         the numbers, without a card

Every clip is worn twice: taken off an old recording and out of an orchestra (apart), and as it came (raw). Then
  treble      all below 4 kHz is there, clean or worn, and the voice sings what is above
  anew 0..80  all of it is heard, worn, and is sung clean, by labels whose sounds begin so many ms beside the truth
  by ear      the same without being told the words at all
  others      a few seconds of the same singer, worn, go before, and other words are sung
  blind 50    the same by labels that are 50 ms off: how it is when a voice does not listen to what it sings anew

  dB          distance from the true recording in four parts of the range, up to 1, 4, 6 and 9 kHz, the level put right
  course      how the level at 4 to 9 kHz moves: the error in dB, and the correlation
  between     what lies between the overtones at 4 to 6 and 6 to 9 kHz, against the whole; dB
  colour      dB, of the mean spectrum of the held vowels, and vowel by vowel
  ear, read   how plainly the consonants and the vowels are heard: rank among the recordings by vox.ear, from which no
              voice has learnt; % of the frames that vox.reader reads as they were meant, from which one may have learnt
  rests       dB under the loud parts
  tune        with --tune: cents from the true pitch; % of the frames more than half a semitone away
  late        ms by which it lies beside the truth; and % of the error of the labels that it takes over: 100 trusts the
              labels, 0 the ears
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from torch import Tensor

from . import diction, ear, measure, reader, vocoder, voice
from .audio import BANDS, FPS, HOP, SR, load, loudness, mel, save
from .data import LANGS, Timeline
from .mislabel import mislabel
from .paths import MODELS
from .train_voice import KEYS, REST, VOWEL, inside
from .wear import draw, wear

SIZE, BEFORE = 640, 448  # frames of a clip, and of what goes before it
EDGE = 4000  # Hz
OFF = (0, 25, 50, 80)  # ms
MEDIA = dict(apart=("disc", "horn", "film"), raw=("film", "disc", "phone", "tape", "horn", "home", "hall"))
PARTS = ((100, 1000), (1000, 4000), (4000, 6000), (6000, 9000))


def choose(tl: Timeline, held: set[str], n: int) -> list[tuple[dict, dict]]:
    """Clips with sure labels, singer by singer, and another one by the same singer for each."""
    by, more = defaultdict(list), defaultdict(list)
    for c in tl.clips:
        if c["n"] >= SIZE and c["at"] + SIZE <= tl.end(c) and tl.f["ok"][c["at"]:c["at"] + SIZE].mean() > 0.97:
            more[c["singer"]].append(c)
            if c["id"] in held:
                by[c["singer"]].append(c)
    out = []
    for k in range(99):
        for singer, clips in by.items():
            if len(clips) > k and len(out) < n:
                other = [c for c in more[singer] if c["song"] != clips[k]["song"]]
                if other:
                    out.append((clips[k], other[(k * 7919 + 13) % len(other)]))
    return out


def told(b: dict[str, Tensor], i: int, n: int, nobody: Tensor, loud: Tensor, off: float = 0.0, seed: int = 0
         ) -> dict[str, Tensor]:
    """What one is told of an old recording: sounds, more or less in their place, pitch and level, and no names."""
    b = {k: v[i:i + 1, :n] for k, v in b.items()}
    one = torch.ones((1, n), device=nobody.device)
    lie = mislabel(b, one > 0, one[:, 0] * off * FPS / 1000, 0 * one[:, 0],
                   torch.Generator(nobody.device).manual_seed(seed))
    core = inside(lie["ph"], lie["since"], lie["until"], 2, 2).float()
    return b | lie | dict(
        who=nobody.expand(1, n, -1), bel=torch.full_like(b["bel"], 2), lang=torch.full_like(b["lang"], len(LANGS)),
        know_tech=0 * one[:, 0], loud=loud[:, :n], noise=b["noise"].float(), know_loud=core, know_noise=0 * core,
        shift=0 * one[:, 0], clear=torch.zeros_like(b["clear"]))


@torch.inference_mode()
def sing(name: str, folder: Path, n: int, sets: list[str], steps: int, dev: str) -> None:
    net, meta = voice.load(MODELS / f"{name}.pt", dev)
    voc = vocoder.load(device=dev)
    tl = Timeline(sets)
    clips = choose(tl, set(meta["held"]), n)
    b, ex = ({k: v.to(dev) for k, v in tl.window([c[j]["at"] for c in clips], SIZE, KEYS).items()} for j in (0, 1))
    clean, other = (q.pop("wave").float() / 32768 for q in (b, ex))
    nobody = net.ctx.singer.weight[-1][None, None]
    folder.mkdir(parents=True, exist_ok=True)
    said = []

    def keep(way: str, i: int, m: Tensor, f0: Tensor) -> None:
        save(folder / f"{way}.{i}.flac", voc(m, f0)[0, :SIZE * HOP].float().cpu().numpy(), SR)

    low = torch.from_numpy(BANDS < EDGE).to(dev).expand(1, SIZE, -1).float()
    for i, c in enumerate(clips):
        x, z = clean[i:i + 1], other[i:i + 1]
        f = told(b, i, SIZE, nobody, loudness(x))
        f0 = f["f0"]
        keep("vocoder", i, mel(x), f0)
        keep("treble, clean", i, net.paint(f | dict(known=low, heard=mel(x)), steps, i, size=SIZE), f0)
        said.append(dict(id=c[0]["id"], singer=c[0]["singer"]))
        for later, kinds in MEDIA.items():
            kind = kinds[i % len(kinds)]
            dice = torch.Generator(dev).manual_seed(i + 1000 * (later == "raw"))
            medium = draw(dice, 1, kind, later)
            crowd = clean[(i + 1) % len(clips)] + clean[(i + 2) % len(clips)].roll(SIZE * HOP // 2)
            y, before = (wear(v, dice, medium, crowd[None]) for v in (x, z))
            said[-1][later] = kind
            save(folder / f"worn, {later}.{i}.flac", y[0].cpu().numpy(), SR)
            heard, loud = dict(known=torch.ones_like(low), heard=mel(y)), loudness(y)
            f = told(b, i, SIZE, nobody, loud, 25, i)
            keep(f"treble, {later}", i, net.paint(f | heard | dict(known=low), steps, i, size=SIZE), f0)
            keep(f"by ear, {later}", i, net.paint(
                f | heard | dict(know_words=torch.zeros(1, device=dev)), steps, i, size=SIZE, anew=True), f0)
            for off in OFF:
                f = told(b, i, SIZE, nobody, loud, off, i)
                keep(f"anew {off}, {later}", i, net.paint(f | heard, steps, i, size=SIZE, anew=True), f0)
                np.savez(folder / f"labels {off}.{i}.npz", **{k: f[k][0].cpu().numpy() for k in ("ph", "since")})
            ex_ = told(ex, i, BEFORE, nobody, loudness(before), 25, i) | dict(heard=mel(before)[:, :BEFORE])
            for way, off in (("others", 0), ("blind 50", 50)):
                f = told(b, i, SIZE, nobody, loudness(x), off, i)
                keep(f"{way}, {later}", i, net.paint(f, steps, i, size=SIZE + BEFORE, examples=[ex_]), f0)
        print(i, said[-1], flush=True)
    (folder / "clips.json").write_text(json.dumps(dict(voice=name, step=meta["step"], sets=sets, clips=said), indent=1))


def moved(m0: np.ndarray, m1: np.ndarray, reach: int = 12, wide: int = 40, hop: int = 20
          ) -> tuple[np.ndarray, np.ndarray]:
    """Frames by which the picture m1 is later than m0, stretch by stretch, and the middles of the stretches."""
    late, at = [], []
    for a in range(reach, len(m0) - wide - reach, hop):
        x = m0[a:a + wide] - m0[a:a + wide].mean(0)
        if x.std() < 0.5:
            continue  # nothing happens there
        r = []
        for k in range(-reach, reach + 1):
            y = m1[a + k:a + k + wide]
            y = y - y.mean(0)
            r.append((x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum() + 1e-9))
        k = int(np.argmax(r))
        if 0 < k < 2 * reach and r[k] > 0.4:
            left, mid, right = r[k - 1:k + 2]
            late.append(k - reach + 0.5 * (left - right) / (left - 2 * mid + right - 1e-9))
            at.append(a + wide / 2)
    return np.array(late), np.array(at)


def displaced(true: dict, said: dict, at: np.ndarray) -> np.ndarray:
    """Frames by which the labels are late there."""
    def begins(f: dict) -> list[tuple[int, float]]:
        new = np.r_[True, (np.abs(np.diff(f["since"]) - 1) > 0.4) | (np.diff(f["ph"]) != 0)]
        return [(int(f["ph"][a]), float(a - f["since"][a])) for a in np.flatnonzero(new)]

    x, y, by = begins(said), [], []
    for p, t in begins(true):
        near = [u for q, u in x if q == p and abs(u - t) < 0.12 * FPS]
        if near:
            y.append(t)
            by.append(min(near, key=lambda u: abs(u - t)) - t)
    return np.interp(at, y, by) if y else np.zeros(len(at))


class Judge:
    def __init__(self, dev: str = "cpu", tune: bool = False) -> None:
        self.ear, self.reader, self.same = ear.load(dev), reader.load(dev), reader.alike(dev)
        self.dev, self.tune = dev, tune

    @torch.inference_mode()
    def __call__(self, x: np.ndarray, y: np.ndarray, f: dict[str, np.ndarray], said: dict | None) -> dict[str, float]:
        """y against the true recording x. f: the true labels."""
        out: dict[str, float] = {}
        n = SIZE
        m0, m1 = (mel(torch.from_numpy(v[: n * HOP])[None])[0].numpy() * 8.686 for v in (x, y))
        vowel, rest = VOWEL.numpy()[f["ph"]], REST.numpy()[f["ph"]]
        held = vowel & (f["since"] > 4) & (f["until"] > 4) & (f["voiced"] > 0)
        audible = (m0 > m0.max(1, keepdims=True) - 60) & (m0 > m0.max() - 60)
        d = m1 - m0
        body = audible & ((BANDS > 300) & (BANDS < 3500))[None]
        level = float(np.median(d[body]))
        d = d - level
        for lo, hi in PARTS:
            q = audible & ((BANDS >= lo) & (BANDS < hi))[None]
            out[f"dB {hi // 1000}"] = float(np.abs(d[q]).mean())
        treble = (BANDS >= 4000) & (BANDS < 9000)
        a, b = (uniform_filter1d(10 * np.log10((10 ** (m[:, treble] / 10)).sum(1)), 3) for m in (m0, m1))
        q = a > a.max() - 35
        out["course"], out["course r"] = float(np.std((b - a)[q])), float(np.corrcoef(a[q], b[q])[0, 1])
        still = held & (f["since"] > 6) & (f["until"] > 6)
        if still.sum() > 30:
            noise = measure._noise(y, f["f0"], still, ((4000, 6000), (6000, 9000)))
            out["between 6"], out["between 9"] = (float(v[still].mean()) for v in noise)
        some = BANDS < 9000
        if held.sum() > 20:
            e = d[held][:, some].mean(0)
            out["colour"] = float(np.abs(e - e.mean()).mean())
            each = [d[held & (f["ph"] == p)][:, some].mean(0) for p in np.unique(f["ph"][held])
                    if (held & (f["ph"] == p)).sum() >= 12]
            if each:
                out["vowels"] = float(np.mean([np.abs(e - e.mean()).mean() for e in each]))
        s = torch.from_numpy(y[: n * HOP]).to(self.dev)
        rank: tuple[list, list] = ([], [])
        for i, _, r, _ in diction.heard(self.ear, s, f["voiced"], f["ph"]):
            if not rest[i] and r == r:
                rank[int(vowel[i])].append(r)
        out["ear c"], out["ear v"] = (float(np.mean(r)) if r else np.nan for r in rank)
        out["weak"] = 100 * float(np.mean(np.array(rank[0] + rank[1]) < 10))
        ph = torch.from_numpy(f["ph"]).to(self.dev)[None]
        got = self.reader(mel(s[None]), torch.from_numpy(f["f0"] * (f["voiced"] > 0)).float().to(self.dev)[None])
        hit = self.same[ph].gather(2, got.argmax(-1)[..., None])[0, :, 0].cpu().numpy()
        out["read c"], out["read v"] = 100 * float(hit[~vowel & ~rest].mean()), 100 * float(hit[vowel].mean())
        pause = rest & (f["since"] > 8) & (f["until"] > 8)
        if pause.sum() > 10:
            e = 10 * np.log10((10 ** (m1[:, some] / 10)).sum(1))
            out["rests"] = float(10 * np.log10((10 ** (e[pause] / 10)).mean()) - np.percentile(e, 95))
        if self.tune:
            hz = measure.track(y[: n * HOP])[:n]
            q = (hz > 0) & held[: len(hz)]
            cents = np.abs(1200 * np.log2(hz[q] / f["f0"][: len(hz)][q]))
            out["tune"], out["astray"] = float(np.median(cents)), 100 * float((cents > 50).mean())
        late, at = moved(m0 / 8.686, m1 / 8.686)
        out["late"] = 1000 / FPS * float(np.sqrt((late ** 2).mean())) if len(late) else np.nan
        if said is not None and len(late):
            by = displaced(f, said, at)
            out["follows xy"], out["follows xx"] = float((late * by).sum()), float((by ** 2).sum())
        return out


SHOW = (("dB 1", 5, 1), ("dB 4", 5, 1), ("dB 6", 5, 1), ("dB 9", 5, 1), ("course", 7, 1), ("course r", 9, 2),
        ("between 6", 10, 1), ("between 9", 10, 1), ("colour", 7, 1), ("vowels", 7, 1), ("ear c", 6, 0),
        ("ear v", 6, 0), ("weak", 5, 0), ("read c", 7, 0), ("read v", 7, 0), ("rests", 6, 0), ("tune", 5, 0),
        ("astray", 7, 1), ("late", 5, 0), ("follows", 8, 0))


def judge(folder: Path, dev: str, tune: bool = False) -> dict[str, dict[str, float]]:
    """The means over all clips, way by way; kept beside the sounds."""
    about = json.loads((folder / "clips.json").read_text())
    tl = Timeline(about["sets"])
    at = {c["id"]: c["at"] for c in tl.clips}
    j, rows = Judge(dev, tune), defaultdict(list)
    for i, c in enumerate(about["clips"]):
        a = at[c["id"]]
        x = tl.wave(a, SIZE).astype(np.float32) / 32768
        f = {k: tl.f[k][a:a + SIZE] for k in ("ph", "voiced", "since", "until", "f0")}
        f = {k: v.astype(np.int64 if k == "ph" else np.float32) for k, v in f.items()}
        rows["the recording"].append(j(x, x, f, None))
        for p in sorted(folder.glob(f"*.{i}.flac")):
            way = p.name.rsplit(".", 2)[0]
            off = way.split(",")[0].split()[-1] if way.startswith(("anew", "blind")) else ""
            said = dict(np.load(folder / f"labels {off}.{i}.npz")) if off and off != "0" else None
            rows[way].append(j(x, load(p), f, said))
        print(".", end="", flush=True)
    out = {}
    for way, r in rows.items():
        mean = {k: float(np.nanmean([q[k] for q in r if k in q])) for k in {k for q in r for k in q}}
        if "follows xx" in mean:
            mean["follows"] = 100 * mean.pop("follows xy") / max(mean.pop("follows xx"), 1e-9)
        out[way] = mean
    (folder / "numbers.json").write_text(json.dumps(dict(about, numbers=out, each=rows), indent=1))
    return out


def show(folder: Path, numbers: dict[str, dict[str, float]]) -> None:
    about = json.loads((folder / "clips.json").read_text())
    print(f"\n{about['voice']} at step {about['step']}, {len(about['clips'])} clips")
    print(" " * 15, " ".join(f"{k:>{w}s}" for k, w, _ in SHOW))
    ways = ["the recording", "vocoder", *(f"worn, {k}" for k in MEDIA), *(f"treble, {k}" for k in ("clean", *MEDIA))]
    ways += [f"{k}, {q}" for q in MEDIA for k in (*(f"anew {o}" for o in OFF), "by ear", "others", "blind 50")]
    for way in ways:
        if way in numbers:
            print(f"{way:15s}", " ".join(f"{numbers[way].get(k, np.nan):{w}.{d}f}" for k, w, d in SHOW))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    a = s.add_parser("sing")
    a.add_argument("voice")
    a.add_argument("folder", type=Path)
    a.add_argument("--n", type=int, default=16)
    a.add_argument("--sets", nargs="+", default=["it", "de", "fr", "es", "en"])
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--device", default="cpu")
    a = s.add_parser("judge")
    a.add_argument("folder", type=Path, nargs="+")
    a.add_argument("--tune", action="store_true", help="the pitch too; it takes most of the time and is mostly right")
    a.add_argument("--device", default="cpu")
    o = p.parse_args()
    if o.device != "cpu":
        from . import polite
        polite.claim()
    if o.do == "sing":
        sing(o.voice, o.folder, o.n, o.sets, o.steps, o.device)
    else:
        for folder in o.folder:
            show(folder, judge(folder, o.device, o.tune))


if __name__ == "__main__":
    main()

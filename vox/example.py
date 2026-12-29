"""A recording as the models see it: its sounds, its notes, its curves.

What somebody sang is worth more than any description of it. The voice takes the timbre from here and the performer
the manner; and a recording with a hole in it is mended from what is around the hole.

    python -m vox.example RECORDING OUT.npz --lang it --words "cara sposa, amante cara"

Without words the ear writes down what it hears; that is good enough to borrow a voice from. Where it can hardly make
out anything, as on a worn disc, a word may say when its vowels begin, to a tenth of a second: glory@3.2,3.9
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soxr
import torch

from . import ear, perform, phones, words
from .audio import FPS, HOP, SR, load, loudness, mel
from .data import LANGS
from .pack import TARGET, aperiodic, label_frames
from .paths import plainly
from .rmvpe import RATE, Tracker, fill
from .score import Song, Syllable


@dataclass
class Example:
    x: np.ndarray  # the sound, at the level the models are used to
    gain: float  # what it was multiplied with
    clip: dict  # its labels, as in the training sets
    f0: np.ndarray
    voiced: np.ndarray
    loud: np.ndarray
    noise: np.ndarray
    mel: np.ndarray
    lang: str
    tuning: float  # semitones above the concert pitch of 440 Hz
    under: list[tuple[float, str]] | None = None  # the vowels heard in the hole, with their beginnings

    @property
    def n(self) -> int:
        return len(self.f0)

    @property
    def seconds(self) -> float:
        return round(self.n / FPS, 1)

    def frames(self, a: int = 0, b: int | None = None, device: str = "cpu") -> dict[str, torch.Tensor]:
        """Frames a to b for the voice and the performer."""
        lab = label_frames(self.clip, self.n)
        s = slice(a, b)

        def t(v: np.ndarray, kind: type = np.int64) -> torch.Tensor:
            return torch.from_numpy(np.asarray(v[s]).astype(kind))[None].to(device)

        one = np.ones(self.n)
        out = {k: t(v, np.float32 if k in ("since", "until") else np.int64) for k, v in lab.items() if k != "ok"}
        off = torch.zeros(1, device=device)
        return out | dict(
            f0=t(fill(self.f0), np.float32), loud=t(self.loud, np.float32), noise=t(self.noise, np.float32),
            heard=t(self.mel, np.float32), voiced=t(self.voiced), lang=t(one * LANGS.index(self.lang) if self.lang else
                                                                       one * len(LANGS)),
            bel=t(2 * one), know_tech=off, n_loud=t(0 * one, np.float32), n_vib=t(-one, np.float32), know_level=off,
            know_vib=off)

    def quiet(self) -> Example:
        """The same, its noise without that which never stops: this is the recording's and not the singer's breath. Read
        with it, the colours of four singers were 5 dB too breathy in a room and 14 off a disc; without, 2 and 6, and 2
        and 5 with the limit of colour.believed."""
        power, always = (10 ** (np.asarray(x, float) / 10) for x in (self.noise, np.percentile(self.noise, 3)))
        return replace(self, noise=(10 * np.log10(np.maximum(power - always, power / 20))).astype(np.float32))

    def swing(self) -> float | None:
        """How wide the vibrato is, in semitones either side; None if there is no longer note."""
        lab = label_frames(self.clip, self.n)
        vowel = np.isin(lab["ph"], [phones.ID[p] for p in phones.SYLLABIC])
        return perform.swing(69 + 12 * np.log2(fill(self.f0) / 440), vowel & (self.voiced > 0), lab["note"],
                             lab["n_since"])

    def pieces(self, count: int = 4, size: int = 448) -> list[tuple[int, int]]:
        """The parts that show most of the voice: full of sound, and not twice the same."""
        size = min(size, self.n // 64 * 64)
        if size < 128:
            raise ValueError("an example needs a second and a half of singing at least")
        on = np.cumsum(np.r_[0, (self.voiced > 0) & (self.loud > np.percentile(self.loud, 95) - 25)])
        start = np.arange(0, self.n - size + 1, 16)
        full = (on[start + size] - on[start]) / size
        out: list[tuple[int, int]] = []
        for i in np.argsort(-full):
            a = int(start[i])
            if all(abs(a - u) >= size // 2 for u, _ in out) and (not out or full[i] > 0.5 * full.max()):
                out.append((a, a + size))
            if len(out) == count:
                break
        return out

    def save(self, path: Path) -> None:
        import json
        np.savez_compressed(path, **{k: getattr(self, k) for k in ("x", "f0", "voiced", "loud", "noise", "mel")},
                            rest=json.dumps(dict(gain=self.gain, clip=self.clip, lang=self.lang, tuning=self.tuning,
                                                 under=self.under)))


def open_(path: Path) -> Example:
    import json
    z = np.load(path)
    return Example(**{k: z[k] for k in z.files if k != "rest"}, **json.loads(str(z["rest"])))


def notes(f0: np.ndarray, voiced: np.ndarray) -> tuple[np.ndarray, float]:
    """The note of every frame, and how far the whole is above concert pitch. Vibrato and slides do not count."""
    x = 69 + 12 * np.log2(fill(f0) / 440)
    k = np.hanning(21) / np.hanning(21).sum()  # a quarter of a second averages a vibrato away
    v = np.convolve(np.pad((voiced > 0).astype(float), 10, mode="edge"), k, "valid") + 1e-6
    slow = np.convolve(np.pad(x * (voiced > 0), 10, mode="edge"), k, "valid") / v
    slow = np.where(voiced > 0, slow, x)
    still = (np.abs(np.gradient(slow)) < 0.03) & (voiced > 0)
    off = float(np.angle(np.exp(2j * np.pi * slow[still]).sum()) / (2 * np.pi)) if still.sum() > 20 else 0.0
    slow = slow - off
    lo, hi = int(np.floor(slow.min())) - 1, int(np.ceil(slow.max())) + 2
    m = np.arange(lo, hi)
    cost = np.minimum(np.abs(slow[:, None] - m[None]), 2.5) * (0.25 + 0.75 * (voiced[:, None] > 0))
    best, came = cost[0].copy(), np.zeros((len(x), len(m)), np.int32)
    for i in range(1, len(x)):
        j = int(best.argmin())
        jump = best[j] + 4.0 < best
        came[i] = np.where(jump, j, np.arange(len(m)))
        best = np.where(jump, best[j] + 4.0, best) + cost[i]
    out = np.zeros(len(x), int)
    j = int(best.argmin())
    for i in range(len(x) - 1, -1, -1):
        out[i] = m[j]
        j = came[i, j]
    return out, off


def give_notes(clip: dict, note: np.ndarray) -> dict:
    """Write the notes into the labels: a vowel is cut where the note changes, a consonant goes with what follows."""
    t = [*clip["t0"], clip["n"] / FPS]
    rows: list[list] = []  # sound, start, word, pitch, doubt
    doubt = clip.get("bad") or [0] * len(clip["ph"])
    for i, p in enumerate(clip["ph"]):
        a, b = int(round(t[i] * FPS)), max(int(round(t[i] * FPS)) + 1, int(round(t[i + 1] * FPS)))
        if p in (phones.SIL, phones.BREATH):
            rows.append([p, t[i], clip["word"][i], 0, doubt[i]])
        elif p in phones.SYLLABIC:
            q = note[a:b]
            cut = [0, *(np.flatnonzero(np.diff(q)) + 1).tolist(), len(q)]
            part = [(u, v) for u, v in zip(cut, cut[1:]) if v - u > 7] or [(0, len(q))]
            for k, (u, v) in enumerate(part):
                rows.append([p, t[i] if k == 0 else (a + u) / FPS, clip["word"][i],
                             int(np.bincount(np.maximum(q[u:v], 0)).argmax()), doubt[i]])
        else:
            rows.append([p, t[i], clip["word"][i], -1, doubt[i]])
    later = 0
    for r in reversed(rows):
        if r[3] == -1:
            r[3] = later
        else:
            later = r[3]
    for before, r in zip(rows, rows[1:]):  # the last consonants of a phrase go with the vowel before them
        if r[3] == 0 and r[0] not in (phones.SIL, phones.BREATH):
            r[3] = before[3]
    m = len(rows)
    return clip | dict(ph=[r[0] for r in rows], t0=[round(float(r[1]), 4) for r in rows], word=[r[2] for r in rows],
                       pitch=[int(r[3]) for r in rows], kind=[1 if r[3] == 0 else 2 for r in rows], notedur=[0] * m,
                       tech=[0] * m, guess=[0] * m, bad=[r[4] for r in rows], clear=[0] * m, long=[0] * m)


def as_song(e: Example) -> Song:
    """What is sung there as a score: every vowel where it was sung, on the notes it was sung on."""
    c, t = e.clip, [*e.clip["t0"], e.clip["n"] / FPS]
    said: dict[int, list[int]] = {}
    for i, w in enumerate(c["word"]):
        if w >= 0:
            said.setdefault(w, []).append(i)
    out: list[Syllable] = []
    for k, rows in enumerate(said.values()):
        ph, at = [], []  # the sounds of the word, and the labels of each; a vowel on two notes has two
        for i in rows:
            if c["ph"][i][-1] == "|" and i + 1 < len(c["ph"]) and c["ph"][i + 1] == c["ph"][i][:-1]:
                continue  # closure and release are one sound
            if ph and c["ph"][i] == ph[-1] and ph[-1] in phones.SYLLABIC and at[-1][-1] == i - 1:
                at[-1].append(i)
            else:
                ph.append(c["ph"][i]), at.append([i])
        vowels = words.count(ph)
        if not vowels:  # a consonant alone belongs to the word before
            if out:
                out[-1].ph += ph
            continue
        j = 0
        for part in words.share(ph, vowels):
            mine = [i for q, a in zip(part, at[j:j + len(part)]) if q in phones.SYLLABIC for i in a]
            j += len(part)
            out.append(Syllable(part, k, [(t[i], c["pitch"][i]) for i in mine], t[mine[-1] + 1]))
    for y, z in zip(out, out[1:]):  # up to the next vowel, unless there is a rest in between
        still = any(q in (phones.SIL, phones.BREATH) for q, u in zip(c["ph"], t) if y.end - 0.01 < u < z.notes[0][0])
        y.end = y.end if still else z.notes[0][0]
    return Song(out, e.lang or "it", out[-1].end)


def hints(text: str) -> tuple[str, list[list[float]], list[float | None]]:
    """3.1:glory@3.2,3.9 -> glory, that its vowels begin at 3.2 and 3.9 seconds, and the word itself at 3.1."""
    import re
    rows = re.findall(r"(?:(\d[\d.]*):)?(\[[^\]]*\]|[^\s\[\]@]+)(?:@([\d.,]+))?", text)
    rows = [(a, w, at) for a, w, at in rows if w[0] == "[" or words._clean(w)]
    return (" ".join(w for _, w, _ in rows), [[float(t) for t in at.split(",") if t] for *_, at in rows],
            [float(a) if a else None for a, *_ in rows])


def spell(text: str, lang: str) -> list[list[str]]:
    """Words to sounds. What stands in square brackets is sounds already: [k o r]. The silence of a stop, b|, comes by
    itself, so that it may be left out or not."""
    import re
    out, before = [], ""
    for w in re.findall(r"\[[^\]]*\]|[^\s\[\]]+", text):
        if w[0] == "[":
            out.append(phones.spoken(phones.split(w[1:-1])))
        elif words._clean(w):
            out.append([*(words.link(before, w, lang) if before else []), *words.transcribe(w, lang)])
        before = "" if w[0] == "[" or w[-1] in ",.;:!?" else w
    return out


def _around(lp: np.ndarray, e: np.ndarray, i: int, j: int, left: list[list[str]], right: list[list[str]], n: int,
            lang: str) -> dict:
    """Known words on both sides of a hole between frames i and j."""
    rows: list[tuple[str, float, int]] = []
    k = HOP // ear.FINE
    for a, b, said in ((0, i, left), (j, n, right)):
        if a == j:
            rows.append((phones.SIL, i / FPS, -1))
        if b - a > 12:
            c = ear.place(lp[2 * a:2 * b], e[a * k:b * k], said, b - a, lang)
            top = max((w for *_, w in rows), default=-1) + 1
            rows += [(p, t + a / FPS, w + top if w >= 0 else -1) for p, t, w in zip(c["ph"], c["t0"], c["word"])]
    if j < n and rows[0][1] > 0 or not rows:
        rows.insert(0, (phones.SIL, 0.0, -1))
    m = len(rows)
    return dict(id="recording", ph=[q[0] for q in rows], t0=[q[1] for q in rows], word=[q[2] for q in rows], n=n,
                lang=lang, guess=[0] * m, bad=[0] * m, pitch=[0] * m, kind=[2] * m, notedur=[0] * m, tech=[0] * m,
                long=[0] * m)


def listen(source: str | Path | np.ndarray, lang: str = "", text: str = "", device: str = "cpu",
           hole: tuple[float, float] | None = None, beside: tuple[list[list[str]], list[list[str]]] = ([], [])
           ) -> Example:
    """Read a recording (a file, or samples at 44.1 kHz).

    hole: seconds that are to be sung anew; then `beside` has the sounds of the words before and after it.
    """
    x = load(source) if isinstance(source, (str, Path)) else np.asarray(source, np.float32)
    n = len(x) // HOP
    x = x[: n * HOP]
    if hole and not 0 <= hole[0] < min(hole[1], n / FPS):
        raise ValueError(f"no hole from {hole[0]:g} to {hole[1]:g} s in a recording of {n / FPS:.1f} s")
    lv = loudness(torch.from_numpy(x)[None])[0].numpy()
    gain = min(10 ** ((TARGET - float(np.percentile(lv, 95))) / 20), 1.0 / max(1e-4, float(np.abs(x).max())))
    x = x * gain
    f0 = Tracker(device).many([soxr.resample(x, SR, RATE, quality="HQ")], [n])[0]
    voiced = (f0 > 0).astype(np.uint8)
    xt = torch.from_numpy(x).to(device)
    lv = loudness(xt[None])[0]
    air = torch.minimum(aperiodic(xt, torch.from_numpy(fill(f0)).to(device)), lv)
    picture = mel(xt[None])[0]
    net = ear.load(device)
    lp = ear.hear(net, xt, torch.from_numpy(voiced).to(device)).cpu().numpy()
    under = None
    if hole:
        i, j = max(0, int(hole[0] * FPS)), min(n, int(np.ceil(hole[1] * FPS)))
        clip = _around(lp, ear.bands(xt).cpu().numpy(), i, j, *beside, n, lang)
        c = ear.write_down(lp[2 * i:2 * j], j - i, lang)
        under = [(t + i / FPS, p) for p, t in zip(c["ph"], c["t0"]) if p in phones.SYLLABIC]
    elif text:
        text, at, begins = hints(text)
        clip = ear.place(lp, ear.bands(xt).cpu().numpy(), spell(text, lang), n, lang, at, begins)
    else:
        clip = ear.write_down(lp, n, lang)
    note, tuning = notes(f0, voiced)
    return Example(x, gain, give_notes(clip, note), f0, voiced, lv.cpu().numpy(), air.cpu().numpy(),
                   picture.cpu().numpy(), lang, tuning, under)


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("recording", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--lang", default="")
    a.add_argument("--words", default="")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.device != "cpu":
        from . import polite
        polite.claim()
    e = listen(o.recording, o.lang, o.words, o.device)
    e.save(o.out)
    c = e.clip
    print(" ".join(f"{p}@{t:.2f}" + (f"/{m}" if m else "") for p, t, m in zip(c["ph"], c["t0"], c["pitch"])))


if __name__ == "__main__":
    main()

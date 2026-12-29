"""Sing a passage of a recording anew, so that it belongs to what is around it.

    python -m vox.mend RECORDING OUT.wav --lang it --words "cara sposa, {amante} cara" --hole 3.10 4.25

The words in braces are sung in the hole, the others are found in the recording. The melody of the hole is read
from the recording if it can still be made out; --notes gives it otherwise, one group for every syllable: a MIDI
pitch, or several joined by commas for a melisma, each with its length in beats after a colon: 71:1 69,67:0.5 66:2.
Everything outside the hole stays the recording itself, sample by sample, as mono at 44.1 kHz.

--clean sings it as in a dry studio instead of as in the recording. Without a hole it does so with the whole
recording: the same performance and the same singer, but without the noise, the room and the narrow band; OLD.md says
how near that comes. A voice that has learnt from old recordings (one with holes, which voice2 is not) is told from
where on nothing is left of the singer. That is found out, but where the singer was taken out of an orchestra it can
only be seen in the same stretch as it was before: --lost DISC.wav. --lost HZ says it outright.

--treble HZ leaves the recording as it is below, and sings only what is above. Without HZ it begins where the recording
begins to lose something, a little below where it ends; --lost says here, too, where that is.

--take FILE.json says how the new notes are to be sung, one by one, the first note of the hole being number 1, and
--write-take FILE.json writes them down. --habits FILE.json sings them as the habits in the file have it; --habits own
reads the habits from the notes around the hole. See vox/take.py and vox/manner.py.

--colour FILE.json lays somebody's colour over what is sung anew, or what the file says by hand: more ring, darker
vowels; FILE.json:0.5 half of it. In a hole --colour own is that of the recording around it. See vox/colour.py.

--singer IT-Soprano-1 [--transpose 12] lets another voice sing the whole recording, with every turn of the
performance. That is also the shortest way to a phrasing one has in mind: sing it, however badly.

A record so worn that the words are lost in it can still be sung anew, if every word says when its vowels begin:
--words "glory@3.2,3.9 to@4.4". Time, pitch and swell are the record's then, the consonants a guess. A voice that has
learnt from worn recordings (one with holes) goes by its ears instead, and can do without any words. Where it hears
little it sings what the words say, so they have to lie right: 3.1:glory says when a word begins. The times of some
words help, those of all vowels most: then no consonant is looked for in the noise, but put where singers have it.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import chain, colour, example, manner, mislabel, phones, sing, take, tint, treble, words
from .audio import BANDS, FPS, HOP, SOUNDS, SR, load, loudness, save
from .buzz import buzz
from .data import LANGS
from .paths import new, plainly
from .score import Song, Syllable

EDGE = 3  # frames next to the hole that still hear into it
FEW = 150  # frames of vowels in a hole at which half of what they lack against a card is given to them. In 66 holes of
# 1.3 s, cut into recordings, that brought the colour from 2.7 to 2.2 dB from what had been sung there; all of it to 2.8
FADE = 768  # samples on both sides of a hole in which the old goes over into the new
TOP = 0.99  # the loudest sample of what is new


Tune = list[list[tuple[float, int]]]  # for every syllable its notes: second, MIDI pitch


def melody(text: str, a: float, b: float, open_: bool) -> Tune:
    """71:1 69,67:0.5 66 -> notes that fill the time from a to b seconds. open_: the first sound is a vowel."""
    rows = []
    for group in text.split():
        pitch, _, length = group.partition(":")
        ps = [int(p) for p in pitch.split(",")]
        rows.append([(p, float(length or 1) / len(ps)) for p in ps])
    head = 0.0 if open_ else min(0.14, 0.3 * (b - a) / len(rows))  # consonants come before the beat
    beat = (b - a - head) / sum(d for g in rows for _, d in g)
    out, now = [], a + head
    for g in rows:
        out.append([])
        for p, d in g:
            out[-1].append((now, p))
            now += d * beat
    return out


def read_melody(e: example.Example, a: float, b: float, n: int, open_: bool) -> Tune:
    """n syllables on what is sung there now: on its own vowels if there are as many, else evenly spread."""
    note, _ = example.notes(e.f0, e.voiced)
    at = [t for t, _ in e.under or []]
    if len(at) != n:
        head = 0.0 if open_ else min(0.14, 0.3 * (b - a) / n)
        at = [a + head + (b - a - head) * k / n for k in range(n)]
    elif not open_:  # room for the first consonant
        at[0] = max(at[0], min(a + 0.08, 0.5 * (a + (at[1] if n > 1 else b))))
    out = []
    for u, v in zip(at, [*at[1:], b]):
        i, j = int(u * FPS), int(v * FPS)
        q, on = note[i:j], e.voiced[i:j] > 0
        if on.sum() < 4:
            raise ValueError("the melody in the hole cannot be made out; give it with --notes")
        cut = [0, *(np.flatnonzero(np.diff(q)) + 1).tolist(), len(q)]
        part = [(c, int(q[c])) for c, d in zip(cut, cut[1:]) if on[c:d].sum() > 9]
        out.append([(u + c / FPS if k else u, p) for k, (c, p) in enumerate(part)] or [(u, int(np.median(q[on])))])
    return out


def fit(e: example.Example, a: float, b: float, sounds: list[list[str]], notes: str, singer: sing.Singer,
        st: sing.Style) -> dict:
    """The labels of the recording with new sounds between a and b seconds."""
    c = e.clip
    t = np.array([*c["t0"], c["n"] / FPS])
    rest = {phones.SIL, phones.BREATH}
    many = [max(1, words.count(w)) for w in sounds]
    syl = [s for w, k in zip(sounds, many) for s in words.share(list(w), k)]
    of = [k for k, m in enumerate(many) for _ in range(m)]
    open_ = syl[0][0] in phones.SYLLABIC
    tune = melody(notes, a, b, open_) if notes else read_melody(e, a, b, len(syl), open_)
    if len(tune) != len(syl):
        raise ValueError(f"{len(syl)} syllables in the hole and notes for {len(tune)}")
    after = [i for i in range(len(c["ph"])) if t[i] >= b - 0.02]
    before = [i for i in range(len(c["ph"])) if t[i] < a - 1 / FPS]
    # the vowels on both sides hold the passage in time
    left = next((i for i in reversed(before) if c["ph"][i] in phones.SYLLABIC), None)
    right = next((i for i in after if c["ph"][i] in phones.SYLLABIC), None)
    rows: list[Syllable] = []
    if left is not None and before and c["ph"][before[-1]] not in rest:
        rows.append(Syllable([c["ph"][left]], 0, [(t[left], c["pitch"][left])], tune[0][0][0]))
    for k, (ph, line) in enumerate(zip(syl, tune)):
        rows.append(Syllable(list(ph), of[k] + 1, line, tune[k + 1][0][0] if k + 1 < len(syl) else b))
    if after and c["ph"][after[0]] not in rest and right is not None:
        rows.append(Syllable([c["ph"][right]], len(sounds) + 1, [(t[right], c["pitch"][right] or tune[-1][-1][1])],
                             t[right] + 0.5))
        rows[-2].end = b if t[right] - b < 0.09 else t[right]
    song = Song(rows, e.lang or "it", rows[-1].end)
    new = sing.plan(song, singer.timing, singer.tsingers, st, 0.0, 0.5)
    inside = [i for i, w in enumerate(new["word"]) if 1 <= w <= len(sounds) or w < 0 and a <= new["t0"][i] < b]
    keys = ("ph", "t0", "word", "pitch")
    out = {k: [c[k][i] for i in before] for k in keys}
    top = max([w for w in c["word"]] + [0])
    # whatever does not fit between a and b as it is, is moved together
    u = np.array([new["t0"][i] for i in inside])
    if u[0] < a:
        k = int(np.searchsorted(u, tune[0][0][0] - 1e-3))
        u[:k] = a + (u[:k] - u[0]) * (tune[0][0][0] - a) / max(1e-3, tune[0][0][0] - u[0])
    for i, v in zip(inside, u):
        if v < b - 0.012:
            out["ph"].append(new["ph"][i]), out["t0"].append(float(v))
            out["word"].append(top + new["word"][i] if new["word"][i] >= 0 else -1)
            out["pitch"].append(new["pitch"][i])
    if after:
        t[after[0]] = b
    behind = top + len(sounds) + 2
    for i in after:
        out["ph"].append(c["ph"][i]), out["t0"].append(float(t[i]))
        out["word"].append(behind + c["word"][i] if c["word"][i] >= 0 else -1), out["pitch"].append(c["pitch"][i])
    m = len(out["ph"])
    return dict(id="mended", n=c["n"], lang=c["lang"], kind=[2 if p else 1 for p in out["pitch"]], notedur=[0] * m,
                tech=[0] * m, guess=[0] * m, bad=[0] * m, clear=[0] * m, **out)


def seam(x: np.ndarray, y: np.ndarray, at: int, period: float, wide: int = 1024) -> int:
    """By how many samples y must be moved so that it runs on where x ends, near sample `at`."""
    reach = int(min(400, max(24, 0.6 * period)))
    i, j = max(reach, at - wide), min(len(x) - reach, at + wide)
    if j - i < 256:
        return 0
    w = np.hanning(j - i)
    u = x[i:j] * w
    score = [float(u @ (y[i + d:j + d] * w)) / (np.linalg.norm(y[i + d:j + d] * w) + 1e-9)
             for d in range(-reach, reach + 1)]
    return int(np.argmax(score)) - reach


def hiss(x: np.ndarray, y: np.ndarray, a: int, b: int, seed: int = 0, n: int = 4096) -> np.ndarray:
    """The steady noise that x has on both sides of a to b and y lacks there: a hole in a record's hiss is heard."""
    w, rng = np.hanning(n), np.random.default_rng(seed)

    def low(z: np.ndarray) -> np.ndarray:  # what is there all the time, and between the overtones
        s = np.array([np.abs(np.fft.rfft(z[i:i + n] * w)) ** 2 for i in range(0, len(z) - n + 1, n // 8)])
        s = np.percentile(s, 20, axis=0)
        s = np.lib.stride_tricks.sliding_window_view(np.pad(s, 8, mode="edge"), 17).min(1)
        return np.convolve(np.pad(s, 8, mode="edge"), np.ones(17) / 17, "valid")

    def floor(z: np.ndarray) -> np.ndarray:
        return low(z) / low(rng.normal(size=len(z))).mean()

    sides = [z for z in (x[max(0, a - 3 * SR):a], x[b:b + 3 * SR]) if len(z) > 0.4 * SR]
    if b - a < 2 * n or not sides:
        return np.zeros(len(y))
    lack = np.maximum(0, np.min([floor(z) for z in sides], 0) - floor(y[a:b]))
    m = len(y) + n
    white = np.fft.rfft(rng.normal(size=m))
    shape = np.interp(np.linspace(0, 1, len(white)), np.linspace(0, 1, n // 2 + 1), np.sqrt(lack))
    return np.fft.irfft(white * shape, m)[: len(y)]


def join(x: np.ndarray, y: np.ndarray, a: int, b: int, pitch: tuple[float, float], fade: int = FADE) -> np.ndarray:
    """x with y between samples a and b. y is stretched by a hair so that the waves meet on both sides."""
    da = seam(x, y, a - fade // 2, SR / pitch[0]) if a > 2 * fade else 0
    db = seam(x, y, b + fade // 2, SR / pitch[1]) if b < len(x) - 2 * fade else 0
    lo, hi = max(0, a - fade), min(len(x), b + fade)
    at = np.arange(lo, hi)
    where = at + np.interp(at, [a, b], [da, db])
    new = np.interp(where, np.arange(len(y)), y)
    up = np.clip((at - lo + 0.5) / max(1, a - lo), 0, 1)
    down = np.clip((hi - at - 0.5) / max(1, hi - b), 0, 1)
    w = np.sin(0.5 * np.pi * np.minimum(up, down)) ** 2
    out = x.copy()
    out[lo:hi] = x[lo:hi] * (1 - w) + new * w
    return out


@torch.inference_mode()
def performed(e: example.Example, clip: dict, lo: int, hi: int, i: int, j: int, singer: sing.Singer, st: sing.Style,
              hand: take.Hand | None = None) -> tuple[dict, np.ndarray, np.ndarray, tuple, dict]:
    """The frames lo to hi with a performance between i and j that goes on from what is on both sides: the frames, which
    of them are new, pitch, the other curves (their second and third are level and breath), and what else a take
    says."""
    whole = example.Example(e.x, e.gain, clip, e.f0, e.voiced, e.loud, e.noise, e.mel, e.lang, e.tuning)
    f = whole.frames(lo, hi, singer.dev)
    n = hi - lo
    known = torch.ones(1, n, device=singer.dev)
    known[:, max(0, i - lo - EDGE):j - lo + EDGE] = 0
    # pitch, level and breath go on from both sides
    off = 2 ** (-e.tuning / 12)
    who = singer.who(singer.perf, {})
    takes = singer.perf.sing(f | dict(f0=f["f0"] * off, known=known, who=who), steps=20, seed=st.seed, heat=st.life,
                             takes=st.takes, size=1024)
    ph, note = f["ph"][0].cpu().numpy(), f["note"][0].cpu().numpy()
    first = np.flatnonzero(np.r_[True, f["n_since"][0].cpu().numpy()[1:] == 0])
    takes = tuple(v.float().cpu().numpy().astype(float) for v in takes)
    here = known[0].cpu().numpy() == 0
    if (sung := here & np.isin(ph, sing.VOWEL)).any():  # the takes that are about as loud there as is to be expected
        level = takes[1][:, sung].mean(1)
        usual = np.argsort(np.abs(level - np.median(level)))[:max(1, len(level) // 2)]
        takes = tuple(v[usual] for v in takes)
    curves = sing.best(ph, first, takes, note)
    bend = sing._steady(sing._smooth(curves[0], note), first, note, st.tune)
    f0 = f["f0"][0].cpu().numpy().copy()
    made = np.where(note > 0, 440 * 2 ** ((note + bend + e.tuning - 69) / 12), 0)
    f0 = np.where(here, made, f0).astype(np.float32)
    f0 = example.fill(f0)
    more: dict = {}
    if hand:
        f0, curves, more = _tell(whole, clip, lo, hi, here, f0, curves, hand, st.diction)
        f |= {k: torch.from_numpy(v)[None].to(singer.dev) for k, v in more.items()}
    return f, here, f0, curves, more


@torch.inference_mode()
def mend(e: example.Example, a: float, b: float, sounds: list[list[str]], singer: sing.Singer, notes: str = "",
         st: sing.Style | None = None, clean: bool = False, steps: int = 8, around: float = 5.0,
         hand: take.Hand | None = None, own: float = 0.0) -> tuple[np.ndarray, dict]:
    """The recording with new sounds between a and b seconds, at its own level, and the new labels.

    hand: what is asked of the new notes, by a take or by habits; afterwards what was sung. own: how much of the
    habits of the notes around the hole."""
    st = st or sing.Style(tune=0.4)
    clip = fit(e, a, b, sounds, notes, singer, st)
    if hand:
        clip = place(e, clip, a, b, hand, own)
    return into(e, clip, a, b, singer, st, clean, steps, around, hand), clip


@torch.inference_mode()
def picture(singer: sing.Singer, f: dict, here: np.ndarray, f0: np.ndarray, curves: tuple, more: dict, st: sing.Style,
            clean: bool, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The mel of a stretch of the recording with new sounds where `here` is, and its pitch."""
    ph = f["ph"][0].cpu().numpy()

    def t(v: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(v, np.float32))[None].to(singer.dev)

    core = np.isin(ph, sing.VOWEL) & (f["since"][0].cpu().numpy() >= 2) & (f["until"][0].cpu().numpy() > 2)
    plain = take.plainness(st.diction)
    g = f | sing.lean(f) | dict(
        f0=t(f0), known=t(~here), know_loud=t(core | ~here), know_noise=t(core & here),
        who=singer.who(singer.voice, {}), shift=torch.zeros(1, device=singer.dev),
        loud=t(np.where(here, curves[1], f["loud"][0].cpu().numpy())),
        noise=t(np.where(here, curves[2], f["noise"][0].cpu().numpy())),
        air=torch.full((1,), int(not clean), device=singer.dev),
        lang=torch.full_like(f["lang"], len(LANGS)),  # it would sound like those who sang it for the models
        clear=t(np.where(here & ~np.isin(ph, sing.VOWEL + sing.REST), more.get("clear", plain), 0)
                ).long())
    g = {k: v for k, v in g.items() if k not in ("to", "much", "breath")}
    size = min(1024, max(256, -(-len(ph) // 64) * 64))
    return singer.voice.paint(g, steps=steps, seed=st.seed, push=st.push, size=size,
                              lap=min(256, size // 2)), g["f0"]


@torch.inference_mode()
def into(e: example.Example, clip: dict, a: float, b: float, singer: sing.Singer, st: sing.Style, clean: bool = False,
         steps: int = 8, around: float = 5.0, hand: take.Hand | None = None) -> np.ndarray:
    """The recording with what the labels say between a and b seconds sung anew."""
    i, j = int(np.floor(a * FPS)), int(np.ceil(b * FPS))
    lo, hi = max(0, i - int(around * FPS)), min(e.n, j + int(around * FPS))
    n = hi - lo
    f, here, f0, curves, more = performed(e, clip, lo, hi, i, j, singer, st, hand)
    if st.colour:
        seen = {k: f[k][0].cpu().numpy() for k in ("ph", "since", "until")} | dict(
            f0=f0, loud=curves[1], noise=curves[2], voiced=here)  # of what is there already nothing is measured
        curves = *curves[:2], np.where(here, tint.breathe(st.colour, seen), curves[2])
    m, heights = picture(singer, f, here, f0, curves, more, st, clean, steps)
    y = singer.voc.long(m, heights)[0].float().cpu().numpy()
    y = (y - buzz(y.astype(float))).astype(np.float32)
    if st.colour:
        over = tint.gain(st.colour, m[0].float().cpu().numpy(), seen, few=FEW)
        y = tint.sifted(y, np.where(here[:, None], over, 0))
    if "breath" in more:  # as loud as the take has it
        ask = more["breath"]
        up = np.where(np.isfinite(ask), sing._breaths(f["ph"][0].cpu().numpy(), y, st.seed, ask), 0)
        y = y * np.repeat(10 ** (up / 20), HOP)[:len(y)].astype(np.float32)
    x = e.x[lo * HOP:hi * HOP]
    pitch = (float(f0[max(0, i - lo - 4)]), float(f0[min(n - 1, j - lo + 4)]))
    p, q = int(a * SR) - lo * HOP, int(b * SR) - lo * HOP
    if not clean:
        y = y + hiss(x, y, p, q, st.seed)
    y = y * min(1.0, TOP * e.gain / max(1e-9, float(np.abs(y[max(0, p - FADE):q + FADE]).max())))
    out = e.x.copy()
    out[lo * HOP:hi * HOP] = join(x, y, p, q, pitch)
    return out / e.gain


def place(e: example.Example, clip: dict, a: float, b: float, hand: take.Hand, own: float) -> dict:
    """The labels with the notes of the hole where the hand wants them, and the hand knows its notes."""
    row, said, _ = take.heard(e, clip)
    inside = [k for k, n in enumerate(row) if a - 0.01 <= n.at < b - 0.01]
    if not inside:
        raise ValueError("no note begins in the hole")
    hand.row, hand.only, hand.first = row, range(inside[0], inside[-1] + 1), 1 - inside[0]
    hand.take.fits(range(1, len(hand.only) + 1))
    if own:
        hand.habit = manner.beside(row, said, hand.only)
        hand.habit.amount = own
    return chain.clip(row, e.n / FPS, clip) if hand.place() else clip


def _tell(e: example.Example, clip: dict, lo: int, hi: int, here: np.ndarray, f0: np.ndarray, curves: tuple,
          hand: take.Hand, diction: float | None) -> tuple[np.ndarray, tuple, dict]:
    """The performer's curves for the hole with what is asked for in them. The notes around it are read with them,
    and stay."""
    off, full = 2 ** (-e.tuning / 12), [v.astype(float).copy() for v in (example.fill(e.f0), e.loud, e.noise)]
    full[0][lo:hi] = f0
    for v, c in zip(full[1:], curves[1:]):
        v[lo:hi] = np.where(here, c, v[lo:hi])
    ph, voiced = chain.label_frames(clip, e.n)["ph"], e.voiced.copy()
    voiced[lo:hi] = np.where(here, 1, voiced[lo:hi])
    x, loud, noise = hand.lay(ph, full[0] * off, full[1], full[2], voiced)
    clear = np.where(np.isin(ph, sing.VOWEL + sing.REST), 0, take.plainness(diction))
    more = {k: v[lo:hi] for k, v in hand.also(ph, clear).items()}
    return np.where(here, x[lo:hi] / off, f0).astype(np.float32), (curves[0], loud[lo:hi], noise[lo:hi]), more


def by_times(e: example.Example, text: str, singer: sing.Singer, st: sing.Style) -> example.Example:
    """The recording with labels made from the times of its vowels, the consonants where a singer would put them.

    In a worn voice the ear finds next to nothing of an s or an f, and gives it a fifth of its time; and as short as it
    is told the voice sings it. On four solos with known answers, the vowels in their right places, a recogniser
    understood 42 % of the words when the ear had laid the consonants, and about two thirds with these."""
    text, at, _ = example.hints(text)
    said = example.spell(text, e.lang)
    if not timed(said, at):
        raise ValueError("every word needs the time of each of its vowels: " + " ".join(
            f"{w} ({words.count(s)})" for w, s, t in zip(re.findall(r"\[[^\]]*\]|\S+", text), said, at)
            if not timed([s], [t])))
    rows: list[tuple[int, list[str], float]] = []
    lead: list[str] = []  # a word without a vowel goes with the next one
    for k, (w, t) in enumerate(zip(said, at)):
        if words.count(w):
            rows += [(k, list(part), u) for part, u in zip(words.share([*lead, *w], len(t)), t)]
        lead = [] if words.count(w) else [*lead, *w]
    if lead and rows:
        rows[-1][1].extend(lead)
    midi = 69 + 12 * np.log2(example.fill(e.f0) / 440) - e.tuning
    faint = np.percentile(e.loud[e.voiced > 0], 60) - 24
    out = []
    for (k, ph, t), after in zip(rows, [*(u for *_, u in rows[1:]), e.n / FPS - 0.2]):
        a, b = int((t + 0.03) * FPS), max(int((t + 0.03) * FPS) + 4, int(after * FPS) - 2)
        on, quiet = e.voiced[a:b] > 0, np.flatnonzero(e.loud[a:b] < faint)
        end = (a + int(quiet[0])) / FPS if after - t > 0.5 and len(quiet) > 14 else after  # a rest
        out.append(Syllable(ph, k, [(t, round(float(np.median(midi[a:b][on]))) if on.any() else 60)], end,
                            breath=end < after - 0.1))
    rec = sing.plan(Song(out, e.lang, e.n / FPS), singer.timing, singer.tsingers, st, 0.0, 0.2)
    m = len(rec["ph"])
    clip = rec | dict(id="timed", n=e.n, lang=e.lang, bad=[0] * m, clear=[0] * m, long=[0] * m)
    return example.Example(e.x, e.gain, clip, e.f0, e.voiced, e.loud, e.noise, e.mel, e.lang, e.tuning)


def timed(said: list[list[str]], at: list[list[float]]) -> bool:
    """Every vowel has its time."""
    return bool(said) and all(len(t) == n if (n := words.count(w)) else len(t) < 2 for w, t in zip(said, at))


def still(ph: np.ndarray, sung: np.ndarray) -> np.ndarray:
    """The labels of an old recording lie: somebody may sing on where a rest begins, or already where it ends. There it
    is no rest. What sounds in the midst of one is what the orchestra left behind."""
    ph, most = ph.copy(), round(mislabel.MOST)
    for a, c in sing._runs(ph == phones.ID[phones.SIL]):
        i, j = a, c
        while a and i < min(c, a + most) and sung[i]:
            i += 1
        while c < len(ph) and j > max(i, c - most) and sung[j - 1]:
            j -= 1
        ph[a:i] = ph[j:c] = phones.ID["a"]
    return ph


@torch.inference_mode()
def anew(e: example.Example, singer: sing.Singer, st: sing.Style | None = None, steps: int = 8,
         transpose: float = 0.0, worn: bool = False, said: bool = True, lost: float | None = None) -> np.ndarray:
    """The whole recording sung again in the same way, as in a dry studio: by the same singer, or by st.voice.

    worn: its consonants are lost. A voice that never met such recordings does not listen to it then sound by sound,
    but only hears whose voice it is. said: the words are known; else a voice that did goes by its ears alone.
    lost: Hz from which on nothing of the singer is left, 0 if nothing is lost; found out if it is not said. A voice
    with holes is told so. It would take the gap for the singer's tone and sing it, too."""
    st = st or sing.Style()
    hears = singer.voice.shape.holes and not st.voice  # it has learnt from worn recordings
    worn, said = worn and not hears, said or not hears
    f = e.frames(device=singer.dev)

    def t(v: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(v, np.float32))[None].to(singer.dev)

    ph, f0, loud, noise = (f[k][0].cpu().numpy().copy() for k in ("ph", "f0", "loud", "noise"))
    core = np.isin(ph, sing.VOWEL) & (f["since"][0].cpu().numpy() >= 2) & (f["until"][0].cpu().numpy() > 2)
    clear = t(np.where(np.isin(ph, sing.VOWEL + sing.REST), 0, take.plainness(st.diction))).long()
    f0 *= 2 ** (transpose / 12)
    if not st.voice and not worn:
        known = torch.ones(1, e.n, device=singer.dev)
        end = (treble.ends(e.x) if lost is None else lost) if hears else None
        there = known[..., None] * torch.from_numpy(BANDS < end).to(known) if end else known
        seen, breath = {}, {}
        if st.colour:  # how much breath there is in the tone is not to be learnt from a recording that hisses
            seen = tint.frames(f | dict(f0=t(f0)))
            seen["noise"] = tint.usual_air(seen)
            breath = dict(noise=t(tint.breathe(st.colour, seen)), know_noise=t(core))
        m = singer.voice.paint(f | dict(
            who=singer.who(singer.voice, {}), lang=torch.full_like(f["lang"], len(LANGS)), known=there, f0=t(f0),
            know_loud=t(core), know_noise=0 * known, shift=known[:, 0] * st.body, air=0 * known[:, 0].long(),
            know_words=known[:, 0] * said, clear=clear * int(hears and said)) | breath,
            steps=steps, seed=st.seed, push=st.push, anew=True)
        if hears and said and st.diction is not None:  # an s that the medium took cannot be heard, only known
            m = sing._sharpen(m, ph, loud, st.diction)
    hum = np.full(e.n, -99.0)
    if e.lang in (*sing.HUMMED, "de"):
        hum = sing._hum(ph, f0, loud, noise, e.lang in sing.HUMMED)
    if st.voice or worn:
        del f["heard"]
        f |= dict(hum=t(hum), f0=t(f0), loud=t(loud), noise=t(noise), know_noise=t(0 * core), bel=0 * f["bel"] + st.bel,
                  know_loud=t(core | np.isin(ph, sing.VOICED) & (hum > -90)), air=torch.zeros_like(f["ph"][:, 0]),
                  clear=clear)
        return singer.sound(f, replace(st, clean=True), steps, e if worn and not st.voice else None)[0] / e.gain
    if not hears:  # nor a hum where they say so
        m = sing._draw(m, ph, f0, hum)
    y = singer.voc.long(m, t(f0))[0].float().cpu().numpy()
    y = y - buzz(y.astype(float))
    if st.colour:
        y = tint.sifted(y, singer.over(m, seen, st))
    if hears:
        level = loudness(torch.from_numpy(y.astype(np.float32))[None])[0].numpy()
        ph = still(ph, level > np.percentile(level, 95) - 30)
    return (y * sing._hush(ph, len(y)) if said else y).astype(np.float32) / e.gain


def told_lost(text: str, long: int) -> float:
    """--lost: Hz, or the same stretch, of so many samples, as it was before somebody took the singer out of it."""
    try:
        return float(text)
    except ValueError:
        x = load(text)
    if abs(len(x) - long) > SR / 2:
        raise ValueError(f"{text} has to be the same stretch: it has {len(x) / SR:.1f} s, the voice {long / SR:.1f}")
    return treble.ends(x) or 0.0


@plainly
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", type=Path)
    p.add_argument("out", type=new(*SOUNDS))
    p.add_argument("--lang", required=True)
    p.add_argument("--words", default="")
    p.add_argument("--hole", nargs=2, type=float)
    p.add_argument("--notes", default="")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--lost", metavar="HZ or FILE", help="with --clean or --treble: nothing of the singer is left "
                   "above, 0 if nothing is lost; or the same stretch before the singer was taken out of it, where it "
                   "can be seen")
    p.add_argument("--treble", nargs="?", type=float, const=0.0, metavar="HZ")
    p.add_argument("--take", type=Path, help="how the new notes are to be sung, see vox/take.py")
    p.add_argument("--write-take", type=new(".json"), help="where to write down how they were sung")
    p.add_argument("--habits", default="", help="a file of vox.manner, or own: the habits of the notes around the hole")
    p.add_argument("--colour", default="", help="a file of vox.colour, a singer, or own: the colour of the recording")
    p.add_argument("--singer", nargs="+", default=[], help="who is to sing the recording; a mix as in vox.render")
    p.add_argument("--transpose", type=float, default=0.0)
    p.add_argument("--push", type=float, help="above 1 the words are exaggerated; 2.2 if their times are given, 1.6 if "
                   "a voice that has learnt from old recordings sings one anew, else 1")
    p.add_argument("--tries", type=int, default=1, help="with --singer or given times: as in vox.render")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--voice", default="voice2")
    p.add_argument("--perf", default="perf2")
    p.add_argument("--time", default="time2")
    p.add_argument("--device", default="cpu")
    o = p.parse_args()
    parts = re.fullmatch(r"(.*?)\{(.*)\}(.*)", o.words, re.S)
    if o.hole and not parts:
        p.error("put the words to be sung in braces: cara sposa, {amante} cara")
    if bool(o.hole) + bool(o.singer) + (o.clean and not o.hole) + (o.treble is not None) != 1:
        p.error("what is to be done? --hole FROM TO, or --clean, or both, or --treble, or --singer NAME")
    whole = not o.hole and o.treble is None
    for option, said, does, what in (
            ("--take, --write-take and --habits are", o.take or o.write_take or o.habits, o.hole, "a --hole"),
            ("--notes is", o.notes, o.hole, "a --hole"),
            ("--transpose is", o.transpose, whole, "--clean and --singer"),
            ("--colour is", o.colour, o.treble is None, "--clean, --singer and a --hole"),
            ("--lost is", o.lost, not o.hole and not o.singer, "--clean and --treble, without a hole"),
            ("--tries is", o.tries > 1, whole and (o.singer or "@" in o.words), "--singer and for given times")):
        if said and not does:
            p.error(f"{option} for {what}")
    if colour.is_own(o.colour) and not o.hole:
        p.error("--colour own is for a --hole")
    if o.device != "cpu":
        from . import polite
        polite.claim()
    mix = {k: float(w or 1) for k, _, w in (x.partition(":") for x in " ".join(o.singer).split())}
    worn = not o.hole and "@" in o.words  # an example that hardly has words makes the new ones faint too
    st = sing.Style(voice=mix, tune=0.4, seed=o.seed, push=o.push or (2.2 if worn else 1.0), tries=o.tries)
    if o.hole:
        left, mid, right = (example.spell(w, o.lang) for w in parts.groups())
        e = example.listen(o.recording, o.lang, device=o.device, hole=tuple(o.hole), beside=(left, right))
        st.colour = colour.asked(o.colour, e) if o.colour else None
        if st.colour and st.colour.tone:
            p.error("a tone is found on a whole piece; in a --hole --colour own has that of the recording around it")
        habits, much = manner.amount(o.habits)
        own = habits == "own"
        hand = take.Hand(take.load(o.take) if o.take else take.Take(), [], seed=o.seed,
                         habit=manner.asked(o.habits) if o.habits and not own else None
                         ) if o.take or o.write_take or o.habits else None
        y, clip = mend(e, *o.hole, mid, sing.Singer(o.voice, o.perf, o.time, o.device), o.notes, st, o.clean,
                       hand=hand, own=much if own else 0.0)
    else:
        st.colour = colour.asked(o.colour) if o.colour else None
        e = example.listen(o.recording, o.lang, o.words, o.device)
        singer = sing.Singer(o.voice, o.perf, o.time, o.device)
        hears = singer.voice.shape.holes and not mix  # by its ears, and where they fail by the words
        if hears and o.words:
            st.push = o.push or 1.6
            text, at, _ = example.hints(o.words)
            worn = timed(example.spell(text, o.lang), at)
        if worn:
            e = by_times(e, o.words, singer, st)
        lost = told_lost(o.lost, len(e.x)) if o.lost else None
        if o.treble is None:
            y = anew(e, singer, st, transpose=o.transpose, worn=worn, said=bool(o.words), lost=lost)
        elif hz := o.treble or treble.WHOLE * ((treble.ends(e.x) if lost is None else lost) or 0):
            print(f"from {hz:.0f} Hz on")
            y = treble.add(e, singer, hz, st, said=bool(o.words))
        else:
            p.error("this recording has its treble; say from where on it is to be sung: --treble HZ")
        clip = e.clip
    peak = float(np.abs(y).max())
    save(o.out, y / peak * TOP if peak > TOP and not o.hole else y, SR)
    if o.write_take:
        full = hand.full(o.lang, e.n / FPS)
        replace(full, notes=[d for d in full.notes if 1 <= d["n"] <= len(hand.only)]).save(o.write_take)
    print(" ".join(f"{q}@{u:.2f}" for q, u in zip(clip["ph"], clip["t0"])))


if __name__ == "__main__":
    main()

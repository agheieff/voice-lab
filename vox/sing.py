"""Sing a score: words and notes to a plan, the plan to a performance, the performance to sound."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import torch

from . import diction, perform, phones, timing, vocoder, voice
from .audio import FPS, HOP, SR
from .data import LANGS
from .pack import label_frames
from .paths import MODELS
from .rmvpe import fill
from .score import Song


@dataclass
class Style:
    """How to sing. Names refer to the singers the models learnt from; mixes are allowed."""
    voice: dict[str, float] = field(default_factory=dict)  # whose timbre
    accent: str = ""  # whose pronunciation; empty: the voices' own. For a language they never sang
    manner: str = ""  # whose way of singing; empty: that of the accent, or else of the first voice
    bel: int = 1  # 1 classical, 0 pop, 2 not said
    tech: int = 16  # bits of pack.TECH, or -1 to leave it open; 16: with vibrato, 0: a straight, plain tone
    body: float = 0.0  # semitones by which the vocal tract is scaled; negative is larger
    vibrato: float | None = None  # semitones either side; None leaves it to the singer
    tune: float = 0.75  # share of the pitch error of each note that is taken out
    life: float = 0.9  # 0 is the average singer, 1 a real one
    push: float = 2.2  # articulation beyond the average; at 2.2 made words are as clear as sung ones
    takes: int = 8  # performances to choose from, phrase by phrase
    tries: int = 1  # renderings of the chosen one, of which the clearest is kept
    seed: int = 0


def _has(p: str) -> set[str]:
    return {f for f, x in zip(phones.FEATURES, phones.VECTORS[phones.ID[p]]) if x == 1}


SIGHT = int(1.5 * FPS)
REST = [phones.ID[phones.SIL], phones.ID[phones.BREATH]]
VOWEL = [phones.ID[p] for p in phones.SYLLABIC]
STOPS = [phones.ID[p] for p in phones.SYMBOLS if "stop" in _has(p) and "unreleased" not in _has(p)]
FREE = [*VOWEL, *(phones.ID[p] for p in phones.SYMBOLS if "voiced" in _has(p) and not _has(p) & {
    "stop", "fricative", "affricate"})]  # what a stop opens into
HUM = [phones.ID[p] for p in phones.SYMBOLS if "voiced" in _has(p) and _has(p) & {"nasal", "lateral", "trill", "tap"}]
PLAIN = [phones.ID[p] for p in phones.SYMBOLS if "stop" in _has(p) and not _has(p) & {"aspirated", "voiced"}]
SHARP = [phones.ID[p] for p in phones.SYMBOLS if "fricative" in _has(p) and "voiced" not in _has(p)
         and _has(p) & {"alveolar", "postalveolar", "retroflex", "palatal"}]  # s and its kin


def _longest(p: str) -> float:
    """Seconds that nine in ten singers do not exceed. The timing model has never seen a song begin."""
    has = _has(p)
    return 0.16 if "stop" in has else 0.26 if has & {"fricative", "affricate"} else 0.24 if "nasal" in has else 0.21


def _core(ph: list[str]) -> int:
    """Which sound holds the note: the vowel, or the first hum where there is none, as in Japanese ɴ."""
    for kind in (VOWEL, HUM):
        for k, p in enumerate(ph):
            if phones.ID[p] in kind:
                return k
    raise ValueError(f"no sound to hold a note on in {' '.join(ph)!r}")


def plan(song: Song, model: timing.Timing, singers: list[str], st: Style, lead: float = 0.0,
         tail: float = 1.0) -> dict:
    """A labelled clip in the format of the training data, except that nobody has sung it yet."""
    rng = np.random.default_rng(st.seed + 1)
    s = song.syllables
    n = len(s)
    core = [_core(x.ph) for x in s]
    drift = np.zeros(n)  # singers are a little early or late, and stay so for a while
    for i in range(1, n):
        drift[i] = 0.6 * drift[i - 1] + rng.normal(0, 0.011)
    beat = np.array([x.notes[0][0] for x in s]) + drift + lead
    end = np.array([x.end for x in s]) + lead
    gap = np.diff(np.append(beat, end[-1] + 1.0))
    rest = np.array([i + 1 == n or beat[i + 1] - end[i] > 0.09 or s[i].breath for i in range(n)])
    # a sound that ends one syllable and begins the next is one long sound
    ph = [list(x.ph) for x in s]
    long = [False] * n
    for i in range(1, n):
        if not rest[i - 1] and len(ph[i - 1]) > core[i - 1] + 1 and core[i] and ph[i - 1][-1] == ph[i][0]:
            ph[i - 1].pop()
            long[i] = True
    # the string of sounds with breaths in the rests, for the timing model
    ids, is_core, room, edge, who = [], [], [], [], []

    def add(p: str, c: bool, g: float, e: bool, i: int, role: str) -> None:
        ids.append(phones.ID[p]), is_core.append(c), room.append(g), edge.append(e)
        who.append((i, role))

    for i, x in enumerate(s):
        new = i == 0 or s[i - 1].word != x.word
        before = gap[i - 1] if i else 1.5
        if i == 0 or rest[i - 1]:
            add(phones.BREATH, False, before, True, i, "breath")
        for k, p in enumerate(ph[i][:core[i]]):
            add(p, False, before, new and k == 0, i, "onset")
        add(ph[i][core[i]], True, gap[i], new and core[i] == 0, i, "core")
        for p in ph[i][core[i] + 1:]:
            add(p, False, gap[i], False, i, "coda")
    f = timing.features(np.array(ids), np.array(is_core), np.array(room), np.array(edge))
    manner = st.manner or st.accent or next(iter(st.voice), "")
    w = singers.index(manner) if manner in singers else len(singers)
    with torch.inference_mode():
        m, sd = model(torch.tensor(ids)[None], torch.from_numpy(f)[None], torch.tensor([w]),
                      torch.tensor([LANGS.index(song.lang)]), torch.tensor([st.bel]))
    z = np.clip(rng.normal(size=len(ids)), -1.6, 1.6) * 0.7 * st.life
    dur = np.exp(m[0].numpy() + sd[0].numpy() * z)
    air = np.array(ids) == phones.ID[phones.BREATH]
    dur = np.where(air, dur, np.minimum(dur, [_longest(phones.SYMBOLS[k]) for k in ids]))
    for k, (i, role) in enumerate(who):
        if long[i] and role == "onset" and who[k - 1] != (i, role):
            dur[k] = max(1.7 * dur[k], dur[k] + 0.06)
    ev: list[tuple[float, str, int]] = []  # start, sound, word

    def block(i: int, role: str) -> tuple[list[str], np.ndarray]:
        k = [j for j, (a, r) in enumerate(who) if a == i and r == role]
        return [phones.SYMBOLS[ids[j]] for j in k], np.array([dur[j] for j in k])

    ev.append((0.0, phones.SIL, -1))
    for i, x in enumerate(s):
        on, on_d = block(i, "onset")
        prev_end = 0.0
        if i:  # the end of the syllable before
            off, off_d = block(i - 1, "coda")
            v0 = beat[i - 1]
            if rest[i - 1]:
                stop = end[i - 1] if beat[i] - end[i - 1] > 0.09 else beat[i] - on_d.sum() - 0.28
                stop = max(stop, v0 + 0.12)
                off_d = off_d * min(1, 0.5 * (stop - v0) / max(1e-6, off_d.sum()))
                a = stop - 0.6 * off_d.sum()
                for p, d in zip(off, off_d):
                    ev.append((a, p, s[i - 1].word))
                    a += d
                prev_end = a
            else:
                k = min(1, 0.55 * (beat[i] - v0) / max(1e-6, off_d.sum() + on_d.sum()))
                off_d, on_d = off_d * k, on_d * k
                a = beat[i] - on_d.sum() - off_d.sum()
                for p, d in zip(off, off_d):
                    ev.append((a, p, s[i - 1].word))
                    a += d
        if i == 0 or rest[i - 1]:
            on_d = on_d * min(1, 0.8 * (beat[i] - prev_end) / max(1e-6, on_d.sum()))
            a = beat[i] - on_d.sum()
            _, bd = block(i, "breath")
            b = min(float(np.clip(bd[0], 0.18, 0.75)), 0.95 * (a - prev_end))
            if a - b - prev_end > 0.02 and i:
                ev.append((prev_end, phones.SIL, -1))
            if b > 0.12:
                ev.append((a - b, phones.BREATH, -1))
        a = beat[i] - on_d.sum()
        for p, d in zip(on, on_d):
            ev.append((a, p, x.word))
            a += d
        ev.append((beat[i], ph[i][core[i]], x.word))
    off, off_d = block(n - 1, "coda")
    a = end[-1] - 0.6 * off_d.sum()
    for p, d in zip(off, off_d):
        ev.append((a, p, s[-1].word))
        a += d
    ev.append((a, phones.SIL, -1))
    total = a + tail
    # notes: a word's first note starts with its first sound, a later one between vowel and vowel
    marks: list[tuple[float, int]] = []
    first_of: dict[int, float] = {}
    for t, p, wd in ev:
        if wd >= 0:
            first_of.setdefault(wd, t)
    seen: set[int] = set()
    starts = {round(t, 6): k for k, (t, *_ ) in enumerate(ev)}
    for i, x in enumerate(s):
        for k, (t, midi) in enumerate(x.notes):
            if k:
                at = t + lead + rng.normal(0, 0.012)
            elif x.word not in seen:
                at = first_of[x.word]
            else:  # inside a word the pitch turns within the consonant
                on_d = block(i, "onset")[1]
                j = starts[round(beat[i], 6)]
                a = ev[j - len(on_d)][0] if len(on_d) else beat[i]
                at = a + rng.uniform(0.15, 0.7) * (beat[i] - a)
            marks.append((at, midi))
        seen.add(x.word)
    cuts = sorted({round(t, 4) for t, *_ in ev} | {round(t, 4) for t, _ in marks})
    et, mt = np.array([round(t, 4) for t, *_ in ev]), np.array([round(t, 4) for t, _ in marks])
    rec: dict = dict(id="plan", ph=[], t0=[], word=[], pitch=[])
    for t in cuts:
        _, p, wd = ev[int(np.searchsorted(et, t, "right")) - 1]
        k = int(np.searchsorted(mt, t, "right")) - 1
        rec["ph"].append(p), rec["t0"].append(max(0.0, t)), rec["word"].append(wd)
        rec["pitch"].append(marks[k][1] if wd >= 0 and k >= 0 else 0)
    m = len(cuts)
    # one number per sung note, so that repeated pitches inside a word stay one note
    rec |= dict(kind=[2 if w >= 0 else 1 for w in rec["word"]], notedur=[0] * m,
                tech=[max(0, st.tech)] * m, guess=[0] * m, n=int(total * FPS))
    return rec


def fold(song: Song, longest: float = 2.5) -> tuple[Song, list[tuple[float, int]]]:
    """Shorten rests to `longest` seconds: the models have only heard short ones.

    Returns the song and, for every cut, where it is in the new time and how many frames went.
    """
    out, cuts, gone, end = [], [], 0.0, 0.0
    for y in song.syllables:
        gap = y.notes[0][0] - end
        if gap > longest + 0.5:
            n = int((gap - longest) * FPS)
            cuts.append((end - gone + 0.6, n))
            gone += n / FPS
        out.append(replace(y, notes=[(t - gone, m) for t, m in y.notes], end=y.end - gone))
        end = y.end
    return replace(song, syllables=out, length=song.length - gone), cuts


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    """Where a condition holds: first frames and the frames after the last."""
    x = np.r_[False, on, False]
    return list(zip(np.flatnonzero(~x[:-1] & x[1:]).tolist(), np.flatnonzero(x[:-1] & ~x[1:]).tolist()))


def _hush(ph: np.ndarray, n: int) -> np.ndarray:
    """Gain that lets rests die away into silence: the voice has learnt the noise of the studios too."""
    g = np.zeros(len(ph))
    for a, c in _runs(ph == phones.ID[phones.SIL]):
        since, until = np.arange(c - a) if a else np.full(c - a, 99), np.arange(c - a, 0, -1) if c < len(ph) else 99
        g[a:c] = np.maximum(-90, np.maximum(-2.5 * since, -10.0 * (until - 1)))  # 0.2 dB a millisecond, then back
    return 10 ** (np.interp((np.arange(n) + 0.5) / HOP - 0.5, np.arange(len(ph)), g) / 20)


def _blur(x: np.ndarray, sigma: float, reach: int) -> np.ndarray:
    k = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, reach, mode="edge"), k / k.sum(), "valid")


def _steady(off: np.ndarray, first: np.ndarray, note: np.ndarray, tune: float, room: float = 0.25,
            widest: float = 0.8) -> np.ndarray:
    """Keep a note where it is written: part of its mean error goes, and slow wandering inside it is
    held to `room` semitones, as a singer may well leave a long note for a while but should not.
    Vibrato keeps its shape but no more than `widest` semitones either side. The way into a note and
    the way to the next one stay as they are.
    """
    out = off.copy()
    for a, e in zip(first, np.append(first[1:], len(off))):
        n = e - a
        if not note[a] or n < 15:
            continue
        x, t = off[a:e], np.arange(n)
        last = e == len(off) or not note[e]  # before a breath there is nothing to slide to
        inside = slice(min(8, n // 4), n - min(4, n // 6))
        slow = _blur(x, 9, min(27, n // 2)) if n > 34 else _blur(x, 5, n // 3)
        mid = float(np.median(slow[inside]))
        away = (n + 1 - t) / 3 if last else (n - min(4, n // 6) - t) / min(12, n // 4)
        ease = np.sin(0.5 * np.pi * np.clip(np.minimum((t - min(6, n // 5)) / min(14, n // 3), away), 0, 1)) ** 2
        near = np.clip(np.minimum((t + 1) / 4, (n - t) / 4), 0, 1)
        wave = x - _blur(x, 6, min(18, n // 2))
        size = np.sqrt(2 * _blur((wave * ease) ** 2, 8, min(24, n // 2)) + 1e-9)
        x = x - ease * wave * (1 - np.minimum(1, widest / size))
        drift = slow - mid
        give = room if n > 34 else 2.5 * room
        out[a:e] = x - tune * mid * near - ease * (drift - give * np.tanh(drift / give)) - (1 - tune) * ease * (
            mid - room * np.tanh(mid / room))
    return out


def _near(loud: np.ndarray, reach: int = 24) -> np.ndarray:
    """The level of the loudest sound around every frame."""
    return np.lib.stride_tricks.sliding_window_view(np.pad(_blur(loud, 3, 9), reach, mode="edge"), 2 * reach + 1).max(1)


def sags(vowel: np.ndarray, sound: np.ndarray, turn: np.ndarray, loud: np.ndarray, edge: int = 6, wide: int = 16
         ) -> list[tuple[int, int, int, float]]:
    """Places inside a held vowel where the level caves in: left shoulder, bottom, right shoulder, depth in dB.

    The labels of the recordings are not perfect, so the performer has learnt that this happens now
    and then. Nobody wants to hear it. Where the pitch turns, some of it is natural.
    """
    out = []
    cut = np.flatnonzero(np.r_[True, sound[1:] != sound[:-1], True])
    for a, b in zip(cut[:-1], cut[1:]):
        if not vowel[a]:
            continue
        i = a + edge
        while i < b - edge:
            lo, hi = max(a, i - wide), min(b, i + wide + 1)
            if loud[i] == loud[max(a, i - 4):min(b, i + 5)].min():
                left, right = lo + int(loud[lo:i].argmax()), i + 1 + int(loud[i + 1:hi].argmax())
                depth = min(loud[left], loud[right]) - loud[i]
                if depth > (7.5 if turn[max(0, i - 10):i + 11].any() else 4.0):
                    out.append((left, i, right, float(depth)))
                    i = right
            i += 1
    return out


# level from the last closed frame on, against the sound that follows: the median of three Italian singers,
# the same within 2 dB for p, t, k, b, d and g
RELEASE = np.array([-21, -11, -6.5, -4, -2, -1])
# The performer is weakest at the edges of a phrase, so what those singers do there is written down. After a
# breath, level and noise from 8 frames before the vowel to 3 after it begins: b, d and g hum first, p is shut
# until a burst some 35 ms before the vowel (of ten shapes the one the recogniser heard most often as p)
ENTER_P = np.array([[-40, -40, -40, -40, -22, -19, -21, -14, -6, -3, -1, 0],
                    [-42, -42, -42, -42, -22, -19, -22, -21, -20, -20, -21, -22]], float)
ENTER_VOICED = np.array([[-24, -20, -18, -17, -17, -16, -13, -9, -6, -3, -2, -1],
                         [-36, -36, -35, -34, -32, -27, -25, -24, -22, -21, -22, -23]], float)


def _release(loud: np.ndarray, a: int, c: int) -> tuple[float, int]:
    """How fast the stop in frames a to c lets go (dB in two frames) and its last closed frame."""
    t = np.arange(max(a, c - 3), c + 2)
    j = t[: max(1, c - max(a, c - 3))]
    return float((loud[t + 2] - loud[t]).max()), int(j[(loud[j + 1] - loud[j]).argmax()])


def _shut(loud: np.ndarray, near: np.ndarray, a: int, c: int) -> int:
    """Frames of the stop in a to c that are really closed: 22 dB below its neighbours."""
    return int((loud[a:c] < near[a:c].min() - 22).sum())


def _due(ph: np.ndarray, a: int) -> float:
    """The release a stop should have at least: half of the singers' b, d and g are soft."""
    return 8.0 if ph[a] in PLAIN else 4.0


def accidents(ph: np.ndarray, turn: np.ndarray, off: np.ndarray, loud: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """What nobody wants to hear in a take, as a price per frame (roughly dB)."""
    vowel, near = np.isin(ph, VOWEL), _near(loud)
    cost = 0.4 * np.maximum(0, np.abs(_blur(off, 5, 15)) - 0.9) * vowel  # far from the note
    for _, i, _, depth in sags(vowel, ph, turn, loud):
        cost[i] += depth
    for a, c in _runs(np.isin(ph, PLAIN)):  # p, t, k that puff as in English, or hardly close
        cost[a] += 0.5 * np.maximum(0, noise[a:c] - near[a:c] + 14).sum()
        cost[a] += 0.7 * max(0, loud[a:c].min() - near[a:c].min() + 20) + 1.5 * max(0, min(4, c - a - 3) - _shut(
            loud, near, a, c))
    for a, c in _runs(np.isin(ph, STOPS)):  # a stop is let go at once: most singers rise 7 to 20 dB
        if c + 9 < len(ph) and ph[c] in FREE:
            cost[a] += 0.5 * max(0, _due(ph, a) - _release(loud, a, c)[0])
    for a, c in _runs(np.isin(ph, SHARP)):  # an s that is swallowed
        cost[a] += 0.7 * max(0, near[a:c].max() - 20 - loud[a:c].max())
    return cost


def _edges(ph: np.ndarray, loud: np.ndarray, noise: np.ndarray) -> None:
    """The first p, b, d, g after a breath and the last n, m, l, r before one, as singers do them; in place."""
    for a, c in _runs(np.isin(ph, STOPS)):
        lip = ph[a] == phones.ID["p"]
        if a and ph[a - 1] in REST and c + 9 < len(ph) and ph[c] in FREE and (lip or ph[a] not in PLAIN):
            t = np.arange(max(a, c - 8), c + 4)
            level, air = (ENTER_P if lip else ENTER_VOICED)[:, t - c + 8] + float(np.median(loud[c + 3:c + 9]))
            calm = t < c - 4 if lip else t < c - 2
            noise[t[calm]] = np.minimum(noise[t[calm]], air[calm])
            if lip:
                loud[a:c - 4] = np.minimum(loud[a:c - 4], level[0])
                noise[c:c + 4] = np.minimum(noise[c:c + 4], air[-4:])
            loud[t], noise[t] = np.maximum(loud[t], level), np.maximum(noise[t], air)
    for a, c in _runs(np.isin(ph, HUM)):
        if a > 9 and c - a > 3 and c < len(ph) and ph[c] in REST:  # held at -6 dB, then let go in 4 frames
            t = np.arange(c - a)
            shape = np.maximum(-6, -2 - t) - 3.5 * np.maximum(0, t - (c - a) + 4)
            loud[a:c] = np.maximum(loud[a:c], shape + float(np.median(loud[a - 9:a - 3])))


def mend(ph: np.ndarray, turn: np.ndarray, loud: np.ndarray, noise: np.ndarray) -> None:
    """Fill what level holes are left inside vowels, shut the p, t, k that are not, let go of the stops that
    melt into the next sound, set the edges of the phrases and lift an s that is swallowed; in place."""
    vowel = np.isin(ph, VOWEL)
    for wide in (16, 24, 40):
        for left, _, right, _ in sags(vowel, ph, turn, loud, wide=wide):
            here = slice(left, right + 1)
            line = np.interp(np.arange(left, right + 1), [left, right], [loud[left], loud[right]])
            up = np.maximum(loud[here], line - 1.5) - loud[here]
            loud[here] += up
            noise[here] += np.minimum(up, 3)
    near = _near(loud)
    for a, c in _runs(np.isin(ph, PLAIN)):  # a p, t or k that hisses through is closed for 35 to 60 ms
        if c - a > 5 and _shut(loud, near, a, c) < 3:
            t = np.arange(a + 1, c - 3)[-5:]
            low = near[a:c].min() - 28
            loud[t], noise[t] = np.minimum(loud[t], low), np.minimum(noise[t], low)
            loud[t[0] - 1] = min(loud[t[0] - 1], low + 14)
    for a, c in _runs(np.isin(ph, STOPS)):
        hums = ph[a] not in PLAIN and a and ph[a - 1] in REST
        if not hums and c - a > 2 and c + 9 < len(ph) and ph[c] in FREE and _release(loud, a, c)[0] < _due(ph, a):
            j = _release(loud, a, c)[1]
            curve = float(np.median(loud[c + 3:c + 9])) + RELEASE * (0.6 if _due(ph, a) < 8 else 1)
            shut = slice(max(a + 1, j - 2), j + 1)
            loud[shut] = np.minimum(loud[shut], curve[0])
            loud[j + 1:j + 6] = np.maximum(loud[j + 1:j + 6], curve[1:])
    _edges(ph, loud, noise)
    near = _near(loud)
    for a, c in _runs(np.isin(ph, SHARP)):
        slope = np.minimum(1, np.minimum(np.arange(1, c - a + 1), np.arange(c - a, 0, -1)) / 3)
        up = max(0, near[a:c].max() - 20 - loud[a:c].max()) * slope
        loud[a:c] += up
        noise[a:c] += up


def phrases(ph: np.ndarray) -> list[tuple[int, int]]:
    """From breath to breath."""
    rest, edge = np.isin(ph, REST), [0]
    for a, c in _runs(rest):
        if 0 < a and c < len(ph):
            air = np.flatnonzero(ph[a:c] == phones.ID[phones.BREATH])
            edge.append(a + int(air[0]) if len(air) else (a + c) // 2)
    return list(zip(edge, [*edge[1:], len(ph)]))


def best(ph: np.ndarray, first: np.ndarray, takes: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[np.ndarray]:
    """The cleanest take of every phrase. takes: pitch offset, loudness and noise, one row per take."""
    turn = np.zeros(len(ph), bool)
    turn[first] = True
    cost = np.array([accidents(ph, turn, *x) for x in zip(*takes)])
    out = [np.zeros(len(ph)) for _ in takes]
    for a, c in phrases(ph):
        k = int(cost[:, a:c].sum(1).argmin())
        for y, x in zip(out, takes):
            y[a:c] = x[k, a:c]
    mend(ph, turn, out[1], out[2])
    return out


class Singer:
    """The three models and the vocoder together. On a fast processor a song takes about four times its length."""

    def __init__(self, voice_name: str, perform_name: str, timing_name: str, device: str = "cpu") -> None:
        self.dev = device
        self.voice, self.meta = voice.load(MODELS / f"{voice_name}.pt", device)
        self.perf, self.pmeta = perform.load(perform_name, device)
        self.timing, self.tsingers = timing.load(timing_name)
        self.voc = vocoder.load(device=device)
        self.ear: torch.nn.Module | None = None

    def _who(self, table: torch.nn.Embedding, names: list[str], mix: dict[str, float]) -> torch.Tensor:
        if not mix:
            return table.weight[-1][None, None]
        w = sum(mix.values())
        return sum(table.weight[names.index(k)] * v / w for k, v in mix.items())[None, None]

    def frames(self, rec: dict, lang: str, st: Style) -> dict[str, torch.Tensor]:
        lab = label_frames(rec, rec["n"])
        # deep inside a long note the ends are out of sight: in the recordings, whatever is labelled as
        # one note of six seconds is mostly several, and the models have learnt to wander there
        b = {k: torch.from_numpy(np.asarray(v).astype(np.int64))[None].to(self.dev) for k, v in lab.items()
             if k != "ok"}
        b |= {k: b[k].clamp(max=SIGHT) for k in ("since", "until", "n_since", "n_until")}
        one = torch.ones(1, rec["n"], dtype=torch.long, device=self.dev)
        return b | dict(lang=one * LANGS.index(lang), bel=one * st.bel)

    @torch.inference_mode()
    def performance(self, song: Song, rec: dict, st: Style, steps: int = 20) -> dict[str, torch.Tensor]:
        """Adds pitch, loudness and breath noise to the frames."""
        b = self.frames(rec, song.lang, st)
        n = rec["n"]
        manner = st.manner or st.accent or next(iter(st.voice), "")
        known = self.pmeta["singers"]
        b["who"] = self._who(self.perf.ctx.singer, known, {manner: 1.0} if manner in known else {})
        note = b["note"][0].cpu().numpy()
        first = np.flatnonzero(np.r_[True, (b["n_since"][0].cpu().numpy()[1:] == 0)])
        which = np.repeat(np.arange(len(first)), np.diff(np.append(first, n)))
        vib = -1.0 if st.vibrato is None else st.vibrato
        zeros = torch.zeros(1, n, device=self.dev)
        flags = dict(know_tech=torch.full((1,), float(st.tech >= 0), device=self.dev))
        plan_ = dict(n_loud=zeros, n_vib=zeros + vib, know_level=torch.zeros(1, device=self.dev),
                     know_vib=torch.ones(1, device=self.dev))

        def sung() -> list[np.ndarray]:
            with torch.autocast(torch.device(self.dev).type, torch.bfloat16, enabled=self.dev != "cpu"):
                x = self.perf.sing(b | plan_ | flags, steps=steps, seed=st.seed, heat=st.life, takes=st.takes)
            return [y.float().cpu().numpy().astype(float) for y in x]

        off, loud, noise = sung()
        on = note > 0
        level = np.zeros(n)
        for y in song.syllables:
            level[max(0, int((y.notes[0][0] + rec["lead"] - 0.25) * FPS)):] = y.level
        if np.abs(level).max() > 0.5:  # again, with the dynamics of the score laid over the singer's own
            ask, lv = np.zeros(len(first)), loud.mean(0)
            for k in range(len(first)):
                q = (which == k) & on
                if q.any():
                    ask[k] = lv[q].mean() + level[q].mean()
            plan_ |= dict(n_loud=torch.from_numpy(ask[which].astype(np.float32))[None].to(self.dev),
                          know_level=torch.ones(1, device=self.dev))
            off, loud, noise = sung()
        off, loud, noise = best(b["ph"][0].cpu().numpy(), first, (off, loud, noise))
        off = _steady(_blur(off, 1.1, 3), first, note, st.tune, widest=max(0.8, st.vibrato or 0))
        f0 = np.where(note > 0, 440 * 2 ** ((note + off - 69) / 12), 0).astype(np.float32)
        ph = b["ph"][0].cpu().numpy()
        loud = np.where(ph == phones.ID[phones.SIL], np.minimum(loud, -58), loud)
        air = ph == phones.ID[phones.BREATH]  # some labels call a sung sound a breath; a breath is only noise
        loud = np.where(air, np.minimum(loud, np.median(loud[on]) - 18), loud)
        noise = np.where(air, np.maximum(noise, loud - 1), np.minimum(noise, loud))

        def t(x: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.asarray(x, np.float32))[None].to(self.dev)

        return b | dict(f0=t(fill(f0)), loud=t(loud), noise=t(noise), **flags)

    @torch.inference_mode()
    def sound(self, b: dict[str, torch.Tensor], st: Style, steps: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Waveform and mel of a performance."""
        names = self.meta["singers"]
        b = {k: v for k, v in b.items() if k != "who"}
        b |= dict(who=self._who(self.voice.ctx.singer, names, {st.accent: 1.0} if st.accent else st.voice),
                  shift=torch.full((1,), st.body, device=self.dev))
        if st.accent:
            b["timbre"] = self._who(self.voice.ctx.singer, names, st.voice)
        ms = [self.voice.paint(b, steps=steps, seed=st.seed + 100 * k, push=st.push) for k in range(st.tries)]
        m = ms[0]
        if st.tries > 1:
            if self.ear is None:
                self.ear = diction.aligner()
            m, _ = diction.clearest(self.ear, ms, b["ph"][0].cpu().numpy(), b["note"][0].cpu().numpy() > 0)
        y = self.voc.long(m, b["f0"])[0].float().cpu().numpy()
        return y * _hush(b["ph"][0].cpu().numpy(), len(y)), m[0].float().cpu().numpy()

    def sing(self, song: Song, st: Style, lead: float = 0.8, tail: float = 1.2, steps: int = 20
             ) -> tuple[np.ndarray, dict]:
        """The sound, and for every frame what was meant: ph, word, note, f0, loud ..."""
        song, cuts = fold(song)
        rec = plan(song, self.timing, self.tsingers, st, lead, tail)
        rec["lead"] = lead
        b = self.performance(song, rec, st)
        y, _ = self.sound(b, st, steps)
        f = {k: v[0].cpu().numpy() for k, v in b.items() if v.ndim > 1 and v.shape[1] == rec["n"]}
        at = np.round(np.append(rec["t0"], rec["n"] / FPS) * FPS).astype(int)
        f["word"] = np.repeat(rec["word"], np.diff(at))
        idle = dict(ph=phones.ID[phones.SIL], word=-1, loud=-60, noise=-60)
        for t, n in reversed(cuts):  # give the long rests back
            i = round((t + lead) * FPS)
            y = np.insert(y, i * HOP, np.zeros(n * HOP, y.dtype))
            f = {k: np.insert(v, i, np.full(n, idle.get(k, 0), v.dtype)) for k, v in f.items()}
        return y, f


__all__ = ["Singer", "Style", "plan", "SR", "HOP"]

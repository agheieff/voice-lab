"""The notes as they were sung, and what in a recording is not to be learnt.

The labels of the recordings were written by a program. Often a word that was sung on two or three notes has one, and
a song may stand almost half a semitone beside concert pitch. A performer that learns from such labels learns to leave
its notes. So the notes are read again, from the pitch. A label stays where the voice does not clearly contradict it.

The labels of some singers let a vowel go on until the next word, though the voice has long stopped; from them a
performer learns to fall silent in its vowels. So the rests are put where the voice rests.

Eight times a minute the level caves in for a moment inside what the labels call a vowel. Mostly it is a consonant that
lies beside its label. Nothing is learnt from such a place, or there would be holes in the vowels.
"""

from __future__ import annotations

from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import phones, sing
from .audio import FPS
from .data import Timeline
from .pack import TECH, held, label_frames, rows

VOWEL = np.array([p in phones.SYLLABIC for p in phones.SYMBOLS])
GLISSANDO = 1 << TECH.index("glissando")
# prices, in semitones beside the pitch times frames: every frame that leaves the label; a new note where the label has
# one, between two sounds, and inside a sound
LEAVE, EDGE, SEAM, INSIDE = 0.35, 0.7, 2.0, 5.0
LEAST = 8  # frames of a vowel that make a note, if the label does not have it
DEEP = 6.0  # dB; how far the level goes down with a wide vibrato, or where the pitch turns, is less
QUIET, GAP = 18.0, 8  # dB under a vowel where the better labels let it end; frames of that inside one that make a rest
ROWS = dict(ph=phones.SIL, word=-1, pitch=0, kind=1, notedur=0, tech=0, guess=0, bad=0, clear=0)  # a rest in the labels


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    x = np.r_[False, on, False]
    return list(zip(np.flatnonzero(~x[:-1] & x[1:]).tolist(), np.flatnonzero(x[:-1] & ~x[1:]).tolist()))


def rests(c: dict, loud: np.ndarray, voiced: np.ndarray) -> dict | None:
    """The labels of a clip with its silences where they are; None if they are there already. A silence at the end or
    the beginning of a vowel belongs to the rest or to the consonant beside it, otherwise it is a rest of its own."""
    n, word, sound = c["n"], c["word"], c["ph"]
    t = np.append(np.clip(np.array(c["t0"], float) * FPS, 0, n), n)
    t[0] = 0
    new = [*np.flatnonzero(held(c)).tolist(), len(sound)]
    sung = voiced & (np.repeat([p in phones.SYLLABIC for p in sound], np.diff(np.round(t).astype(int))))
    if not sung.any():
        return None
    usual, parts, wrong = float(np.median(loud[sung])), [], set()  # parts: from, to, row of the labels or -1

    def filler(i: int, w: int, long: int) -> int | None:
        """Who gets a silence of so many frames that lies between a vowel of word w and row i."""
        beside = sound[i] if 0 <= i < len(sound) else phones.BREATH
        if beside in (phones.SIL, phones.BREATH):
            return None if long < 2 else i if beside == phones.SIL else -1
        return None if long < GAP else i if word[i] == w and beside not in phones.SYLLABIC else -1

    for i, j in zip(new, new[1:]):
        a, b, cuts = round(t[i]), round(t[j]), []
        if sound[i] in phones.SYLLABIC and b - a > 2:
            low = loud[a:b] < max(np.percentile(loud[a:b], 80), usual - 12) - QUIET
            if low.all():  # nobody sings here
                wrong.update(range(i, j))
                low[:] = False
            for u, w in _runs(low):
                who = filler(j, word[i], w - u) if w == b - a else filler(i - 1, word[i], w - u) if not u else (
                    -1 if w - u >= GAP else None)
                if who is not None:
                    cuts.append((t[i] if not u else a + u, t[j] if w == b - a else a + w, who))
        for r in range(i, j):
            u, v = t[r], t[r + 1]
            here = [(max(u, x), min(v, y), who) for x, y, who in cuts if x < v and y > u]
            for x, y, who in here:
                if x > u:
                    parts.append((u, x, r))
                parts.append((x, y, who))
                u = y
            if u < v or not here:
                parts.append((u, v, r))
    if not wrong and [r for *_, r in parts] == list(range(len(sound))):
        return None
    out = [q for k, q in enumerate(parts) if not k or q[2] != parts[k - 1][2]]
    return c | {k: [rest if r < 0 else c[k][r] for *_, r in out] for k, rest in ROWS.items() if k in c} | dict(
        t0=[u / FPS for u, *_ in out]) | dict(guess=[int(r in wrong or r >= 0 and c["guess"][r]) for *_, r in out])


def _blur(x: np.ndarray, n: int) -> np.ndarray:
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(x, n // 2, mode="edge"), k / k.sum(), "valid")


def slow(semis: np.ndarray, voiced: np.ndarray, n: int = 23) -> np.ndarray:
    """The pitch without its vibrato: a quarter of a second averages one turn away."""
    w = _blur(voiced.astype(float), n)
    return np.where(w > 0.02, _blur(semis * voiced, n) / np.maximum(w, 0.02), semis)


def tuning(pitch: np.ndarray, note: np.ndarray) -> float:
    """How many semitones a clip stands above concert pitch, from the frames where the voice keeps still. The labels
    only decide between a quarter tone up and one down."""
    off = pitch - note
    off = off[np.abs(off) < 0.9]
    if len(off) < 60:
        return 0.0
    grid = np.arange(-0.45, 0.46, 0.05)
    far = np.abs(pitch[:, None] - grid)
    far = np.minimum(np.abs(far - np.round(far)), 0.35).mean(0)
    usual = np.clip(np.median(off), -0.45, 0.45)
    return float(grid[(far + 0.06 * np.abs(grid - usual) + 0.04 * np.abs(grid)).argmin()])


def _cheapest(pitch: np.ndarray, weight: np.ndarray, label: np.ndarray, jump: np.ndarray) -> np.ndarray:
    """The line of semitones that costs least: near the pitch where that has weight, seldom moving, near the label."""
    heard = pitch[weight > 0.1]
    lo, hi = (min(label.min(), np.floor(heard.min())), max(label.max(), np.ceil(heard.max()))) if len(heard) else (
        label.min(), label.max())
    semi = np.arange(max(lo - 1, label.min() - 14), min(hi + 2, label.max() + 14)).astype(int)
    cost = np.minimum(np.abs(pitch[:, None] - semi), 2) * weight[:, None] + LEAVE * (
        semi != label[:, None]) * np.maximum(weight, 0.05)[:, None]
    best, came, stay = cost[0].copy(), np.zeros(cost.shape, np.int32), np.arange(len(semi))
    for i in range(1, len(pitch)):
        j = int(best.argmin())
        move = best[j] + jump[i] < best
        came[i] = np.where(move, j, stay)
        best = np.where(move, best[j] + jump[i], best) + cost[i]
    j, out = int(best.argmin()), np.empty(len(pitch), int)
    for i in range(len(pitch) - 1, -1, -1):
        out[i] = semi[j]
        j = came[i, j]
    return out


def _settle(line: np.ndarray, pitch: np.ndarray, sung: np.ndarray, label: np.ndarray) -> None:
    """Steps on a slide are no notes: they go to the notes beside them, in place. sung: how much a frame counts."""
    while True:
        cut = np.flatnonzero(np.r_[True, np.diff(line) != 0, True])
        parts = [slice(a, b) for a, b in zip(cut, cut[1:])]
        short = [i for i, q in enumerate(parts) if sung[q].sum() < LEAST and (line[q] != label[q]).any()]
        if len(parts) == 1 or not short:
            return
        i = min(short, key=lambda k: sung[parts[k]].sum())
        q = parts[i]
        before = line[q.start - 1] if i else None
        after = line[q.stop] if i + 1 < len(parts) else None
        if before is None or after is None or before == after:
            line[q] = after if before is None else before
        else:  # shared out where the slide crosses the middle
            late = np.abs(pitch[q] - before) > np.abs(pitch[q] - after)
            k = q.start + (int(late.argmax()) if late.any() else q.stop - q.start)
            line[q.start:k], line[k:q.stop] = before, after


def read(semis: np.ndarray, voiced: np.ndarray, ph: np.ndarray, note: np.ndarray, new: np.ndarray, word: np.ndarray
         ) -> tuple[float, np.ndarray, np.ndarray]:
    """The tuning of a clip in semitones, its notes, and where one begins. Everything is per frame.

    semis: the pitch; note, new: what the label says and where it begins a note; word: whose word it is."""
    pitch, vowel, on = slow(semis, voiced), VOWEL[ph], note > 0
    move = np.abs(np.gradient(slow(semis, voiced, 31)))
    still = vowel & voiced & on & (move < 0.02)
    tune = tuning(pitch[still], note[still])
    pitch = pitch - tune
    # where the voice moves it is on its way; consonants pull the pitch down
    weight = np.where(voiced, np.where(vowel, 1.0, 0.2), 0.02) / (1 + (move / 0.06) ** 2)
    jump = np.where(new, EDGE, np.where(np.r_[True, ph[1:] != ph[:-1]], SEAM, INSIDE))
    out = np.where(on, note, 0)
    cut = np.flatnonzero(np.r_[True, on[1:] != on[:-1], True])
    for a, b in zip(cut, cut[1:]):
        if on[a]:
            q = slice(a, b)
            line = _cheapest(pitch[q], weight[q], note[q], jump[q])
            _settle(line, pitch[q], voiced[q] * np.where(vowel[q], 1.0, 0.5), note[q])
            out[q] = line
    first = np.r_[True, (np.diff(out) != 0) | (np.diff(word) != 0) | new[1:] & ~on[1:]]
    return tune, out, first


def whole(ph: np.ndarray, word: np.ndarray, new: np.ndarray, loud: np.ndarray) -> np.ndarray:
    """Where the level can be learnt from: not where it breaks down inside a vowel, at its edge or between two of a
    word. sing.mend would fill these places in a performance."""
    out = np.ones(len(ph), bool)
    for left, _, right, depth in sing.sags(VOWEL[ph], ph, new, loud):
        if depth > DEEP:
            out[left:right + 1] = False
    for t, level in sing.edges(ph, loud):
        if level - loud[t[2:9]].mean() > 5:
            out[t] = False
    for t, least in sing.seams(ph, word, loud):
        if (least > loud[t]).any():
            out[t] = False
    return out


def silent(note: np.ndarray, voiced: np.ndarray, loud: np.ndarray, beside: int = 12) -> np.ndarray:
    """Where the rests can be believed. In some songs only a part of the words is written down, and what is sung
    between them is called a rest; there the notes beside it do not begin or end either."""
    out = np.ones(len(note), bool)
    cut = np.flatnonzero(np.r_[True, (note[1:] > 0) != (note[:-1] > 0), True])
    for a, b in zip(cut, cut[1:]):
        if not note[a] and (voiced[a:b] & (loud[a:b] > -35)).sum() > 15:
            out[max(0, a - beside):b + beside] = False
    return out


def _one(job: tuple) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    semis, voiced, ph, note, new, word, loud = job
    tune, sung, first = read(semis, voiced, ph, note, new, word)
    return tune, sung, first, whole(ph, word, first, loud), silent(note, voiced, loud)


def renote(tl: Timeline, only: Collection[str] | None = None, workers: int = 4) -> None:
    """Writes the rests and the notes as they were sung, and the tuning, into a timeline, and where its levels and rests
    are to be believed: "whole" and "ok". The files stay as they are. only: the ids of the clips that matter."""
    f = tl.f
    clips = [c for c in tl.clips if only is None or c["id"] in only]
    for c in clips:
        q = slice(c["at"], c["at"] + c["n"])
        if better := rests(c, f["loud"][q].astype(float), f["voiced"][q] > 0):
            c.update(better)
            for k, v in label_frames(c, c["n"]).items():
                if k in f:
                    f[k][q] = v
    whose = [np.array(c["word"])[rows(c, c["n"])] for c in clips]

    def job(c: dict, word: np.ndarray) -> tuple:
        f0, voiced, ph, note, since, loud = (f[k][c["at"]:c["at"] + c["n"]] for k in (
            "f0", "voiced", "ph", "note", "n_since", "loud"))
        semis = 69 + 12 * np.log2(f0.astype(float) / 440) - c.get("tuning", 0.0)
        return semis, voiced > 0, ph.astype(int), note.astype(int), since == 0, word, loud.astype(float)

    f["whole"] = np.ones(tl.n, "u1")
    jobs = map(job, clips, whose)
    if len(clips) > 200:
        with ProcessPoolExecutor(workers) as ex:
            got = list(ex.map(_one, jobs, chunksize=64))
    else:
        got = list(map(_one, jobs))
    for c, word, (tune, note, first, level, still) in zip(clips, whose, got):
        q, n = slice(c["at"], c["at"] + c["n"]), c["n"]
        c["tuning"] = c.get("tuning", 0.0) + tune
        f["whole"][q], f["ok"][q] = level, f["ok"][q] * still
        e = np.flatnonzero(first)
        each = np.diff(np.append(e, n))
        f["note"][q] = note
        f["note_prev"][q] = np.repeat(np.append(0, note[e[:-1]]), each)
        f["note_next"][q] = np.repeat(np.append(note[e[1:]], 0), each)
        f["n_since"][q] = np.minimum(np.arange(n) - np.repeat(e, each), 65535)
        f["n_until"][q] = np.minimum(np.repeat(e + each, each) - np.arange(n), 65535)
        if c.get("tech_said", 1):  # as the sets have it, and sing.plan: said of every word with more than one pitch
            w = np.flatnonzero(np.r_[True, np.diff(word) != 0])
            low = np.minimum.reduceat(np.where(note > 0, note, 999), w)
            many = np.repeat(np.maximum.reduceat(note, w) > low, np.diff(np.append(w, n)))
            tech = f["tech"][q].astype(int)
            f["tech"][q] = np.where(note > 0, tech & ~GLISSANDO | GLISSANDO * many, tech)

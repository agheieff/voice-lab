"""Labels as notes, and notes as labels.

The networks are told frame by frame which sound and which note it is, from a list of sounds with their beginnings (the
"clip" of the training sets, the plan of sing.plan). A musician counts in notes: a vowel, the consonants before it, the
breath before them. Link is one note of that kind, and the way there and back loses nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import phones
from .audio import FPS
from .pack import held, label_frames
from .shape import Note

REST = (phones.SIL, phones.BREATH)
GLIDES = {"l", "r", "ɾ", "ʁ", "ɹ", "j", "w", "ɥ"}


@dataclass
class Link:
    """One sung note. Seconds from the beginning of the line."""
    midi: int
    at: float  # where the vowel begins, or where the pitch turns inside one
    word: int
    ph: str = ""  # the vowel; empty if the one of the note before goes on
    onset: list[tuple[str, float]] = field(default_factory=list)  # the sounds before it and their lengths
    tail: list[tuple[str, float]] = field(default_factory=list)  # those after it, up to the next onset
    end: float | None = None  # where the last sound ends, if there is a rest after it
    rest: list[tuple[str, float]] = field(default_factory=list)  # silence and breath before the onset, their lengths
    beat: float | None = None  # where the score has it
    under: int | None = None  # the note its first consonants are counted to, if it is the one before
    written: float | None = None  # how many seconds it lasts in the score
    closes: dict[str, int] = field(default_factory=dict)  # which sounds of the tail close the syllable, see sing.plan
    double: bool = False  # the first sound of the onset ends the syllable before too

    @property
    def start(self) -> float:
        return self.at - sum(d for _, d in self.onset)


def _sounds(c: dict) -> list[dict]:
    """The labels without the places where only the note changes."""
    t, new, out = [*c["t0"], c["n"] / FPS], held(c), []
    for i, p in enumerate(c["ph"]):
        if new[i]:
            out.append(dict(ph=p, a=t[i], word=c["word"][i], turns=[(t[i], c["pitch"][i])],
                            closes=c["closes"][i] if "closes" in c else 0))
        elif c["pitch"][i] != out[-1]["turns"][-1][1]:
            out[-1]["turns"].append((t[i], c["pitch"][i]))
        out[-1]["b"] = t[i + 1]
    return out


def _coda(between: list[dict], word: int) -> int:
    """How many of the consonants between two vowels belong to the first."""
    own = sum(s["word"] != word for s in between)
    if own or not between:
        return own
    kinds = [s["ph"].rstrip("|") for s in between]
    groups = [i for i in range(len(kinds)) if i == 0 or kinds[i] != kinds[i - 1]]
    return 0 if len(groups) < 2 or len(groups) == 2 and kinds[-1] in GLIDES else groups[1]


def _closes(tail: list[dict]) -> dict[str, int]:
    return {y["ph"]: y["closes"] for y in tail if y["closes"]}


def links(c: dict, starts: list[tuple[float, int]] | None = None, codas: list[int] | None = None) -> list[Link]:
    """The notes of a clip. starts: when every one of them begins, vowel or turn, and its pitch, if that is known; and
    codas: how many sounds of its own follow each vowel, for the notes that end a syllable, else -1."""
    s = _sounds(c)
    if starts is None:
        starts = []
        for i, x in enumerate(s):
            if x["ph"] in phones.SYLLABIC:
                starts += [(t, m) for t, m in x["turns"]]
        lone, a = [], 0
        for i, x in enumerate([*s, dict(ph=phones.SIL, a=0)]):  # a word that is only hummed
            if x["ph"] in REST:
                part = s[a:i]
                if part and not any(y["ph"] in phones.SYLLABIC for y in part):
                    y = next((y for y in part if y["ph"][-1] != "|" and "voiced" in phones.has(y["ph"])), part[-1])
                    lone.append((y["a"], y["turns"][0][1]))
                a = i + 1
        starts = sorted(starts + lone)
    starts = list(starts)
    out: list[Link] = []
    at = np.array([x["a"] for x in s])
    core = [int(np.searchsorted(at, t + 6e-5, "right")) - 1 for t, _ in starts]
    for k in range(1, len(core)):  # a long consonant may cover the last note on a vowel: that keeps a moment of it
        if codas and codas[k - 1] < 0 and core[k] != core[k - 1]:
            core[k] = core[k - 1]
            starts[k] = max(starts[k - 1][0] + 0.01, min(starts[k][0], s[core[k]]["b"] - 0.03)), starts[k][1]
    for k, ((t, midi), i) in enumerate(zip(starts, core)):
        x = s[i]
        go_on = k > 0 and core[k - 1] == i
        n = Link(int(midi), float(t), x["word"], "" if go_on else x["ph"])
        if not go_on:
            before = s[core[k - 1] + 1 if k else 0:i]
            r = max((j + 1 for j, y in enumerate(before) if y["ph"] in REST), default=0)
            q = min((j for j, y in enumerate(before) if y["ph"] in REST), default=len(before))
            if r:
                tail, on = before[:q], before[r:]
                n.rest = [(y["ph"], y["b"] - y["a"]) for y in before[q:r]]
            else:
                m = _coda(before, x["word"]) if not codas or codas[k - 1] < 0 else codas[k - 1]
                tail, on = (before[:m], before[m:]) if k else ([], before)
            n.onset = [(y["ph"], y["b"] - y["a"]) for y in on]
            n.double = bool(on) and on[0]["closes"] == 2
            if on and on[0]["turns"][0][1] != midi:
                n.under = on[0]["turns"][0][1]
            if k:
                out[-1].tail, out[-1].closes = [(y["ph"], y["b"] - y["a"]) for y in tail], _closes(tail)
                if r:
                    out[-1].end = (tail or [s[core[k - 1]]])[-1]["b"]
        out.append(n)
    if out:
        after = s[core[-1] + 1:]
        q = min((j for j, y in enumerate(after) if y["ph"] in REST), default=len(after))
        out[-1].tail, out[-1].closes = [(y["ph"], y["b"] - y["a"]) for y in after[:q]], _closes(after[:q])
        out[-1].end = (after[:q] or [s[core[-1]]])[-1]["b"]
    return out


def vowel_ends(row: list[Link]) -> list[float]:
    """Where the sung part of every note ends: with its vowel, or where the next note in it begins."""
    out = []
    for n, m in zip(row, [*row[1:], None]):
        end = n.end if n.end is not None else m.at if not m.ph else m.start
        for p, d in reversed(n.tail):
            if p in phones.SYLLABIC:
                break
            end -= d
        out.append(end)
    return out


def stretches(row: list[Link], first: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The frames where the notes of the row begin, and which note begins there; a rest is counted to the one after it.
    first: the frames where those of the labels begin. These, and so the performer, have the syllables of a word that
    stay on one pitch as one note. Here each of them begins anew, with its consonants."""
    middle = (np.array([n.at for n in row]) + vowel_ends(row)) / 2 * FPS
    inside = np.searchsorted(first, middle, "right")
    more = [round(n.start * FPS) for n, a, b in zip(row[1:], inside, inside[1:]) if a == b]
    first = np.unique(np.r_[first, np.array(more, int)])
    return first, np.minimum(np.searchsorted(middle, first), len(row) - 1)


def air(rest: list[tuple[str, float]]) -> float:
    """Seconds of a rest that are not the silence it begins with."""
    return sum(d for _, d in rest[1 if rest and rest[0][0] == phones.SIL else 0:])


def back(had: list[Link], row: list[Link], t: np.ndarray) -> np.ndarray:
    """When there was, in the line `had`, what is at the times t in `row`: the same notes at other times."""
    marks = []
    for r in (had, row):
        out = [r[0].start - sum(d for _, d in r[0].rest)]
        for k, (n, off) in enumerate(zip(r, vowel_ends(r))):
            end = n.end if n.end is not None else r[k + 1].start if k + 1 < len(r) and r[k + 1].ph else off
            after = r[k + 1].start - air(r[k + 1].rest) if n.end is not None and k + 1 < len(r) else end
            out += [n.start, n.at, off, end, max(end, after)]
        marks.append(np.maximum.accumulate(out))
    old, new = marks
    keep = np.r_[True, np.diff(new) > 1e-6]
    old, new = old[keep], new[keep]
    return np.where(t < new[0], t - new[0] + old[0], np.where(t > new[-1], t - new[-1] + old[-1],
                                                             np.interp(t, new, old)))


def phrases(row: list[Link]) -> list[tuple[int, int]]:
    """From rest to rest."""
    cut = [0, *(k + 1 for k, n in enumerate(row[:-1]) if n.end is not None), len(row)]
    return list(zip(cut, cut[1:])) if row else []


def notes(row: list[Link], say: list[dict], first: int = 0) -> list[Note]:
    """For the curves. first: the number of the first note, for what is left to chance."""
    return [Note(n.midi, n.at, max(off, n.at + 0.02), d, k == 0, n.end is not None, not n.ph, n.start, first + k)
            for k, (n, off, d) in enumerate(zip(row, vowel_ends(row), say))]


def clip(row: list[Link], total: float, like: dict) -> dict:
    """Labels again. total: seconds of the whole; like: a clip whose other facts are taken over."""
    ph, t0, word, pitch, closes = [], [], [], [], []

    def add(p: str, t: float, w: int, m: int, c: int = 0) -> None:
        if t0 and t - t0[-1] < 1e-4 and p in REST:
            return
        ph.append(p), t0.append(max(0.0, t)), word.append(w), pitch.append(m), closes.append(c)

    now = 0.0
    for k, n in enumerate(row):
        if n.ph:
            start = n.start
            gap = k == 0 or row[k - 1].end is not None
            if gap:
                a = start - sum(d for _, d in n.rest)
                if a > now + 1e-4 and not (n.rest and n.rest[0][0] == phones.SIL):
                    add(phones.SIL, now, -1, 0)
                for j, (p, d) in enumerate(n.rest):
                    add(p, now if j == 0 and p == phones.SIL else a, -1, 0)
                    a += d
            a = start
            for j, (p, d) in enumerate(n.onset):
                add(p, a, n.word, n.midi if n.under is None else n.under, 2 * (n.double and j == 0))
                a += d
            add(n.ph, n.at, n.word, n.midi)
        else:
            add(ph[-1], n.at, n.word, n.midi)
        end = n.end if n.end is not None else row[k + 1].start if row[k + 1].ph else row[k + 1].at
        a = end - sum(d for _, d in n.tail)
        for p, d in n.tail:
            add(p, a, n.word, n.midi, n.closes.get(p, 0))
            a += d
        now = end
    if total > now + 1e-4:
        add(phones.SIL, now, -1, 0)
    m = len(ph)
    if any(b < a - 1e-6 for a, b in zip(t0, t0[1:])):
        i = next(i for i, (a, b) in enumerate(zip(t0, t0[1:])) if b < a - 1e-6)
        raise ValueError(f"no room for {ph[i]!r} at {t0[i]:.2f} s: the next sound begins at {t0[i + 1]:.2f} s")
    tech = {}
    for w, x in zip(like["word"], like["tech"]):
        tech[w] = x
    return like | dict(ph=ph, t0=[round(t, 6) for t in t0], word=word, pitch=pitch, n=int(total * FPS + 1e-6),
                       kind=[2 if w >= 0 else 1 for w in word], notedur=[0] * m, tech=[tech.get(w, 0) for w in word],
                       guess=[0] * m, **({k: [0] * m for k in ("bad", "clear", "long") if k in like}),
                       **(dict(closes=closes) if "closes" in like else {}))


__all__ = ["Link", "links", "clip", "label_frames", "notes", "phrases", "stretches", "vowel_ends"]

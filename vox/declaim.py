"""How the words want to be sung, whatever stands in the score.

A singer does not give every quaver its worth. The syllable that carries the word comes with more time than the one
that leans on it, small words run, a word before a comma is let go. `reasons` says which of these a syllable has, from
the words alone (vox/stress.py) and from its place; HABITS says how much longer or shorter each of them makes it, as
measured in recordings (DECLAIM.md has the numbers and their errors).

In measured music the players go on in time, and the voice bends between them (`rubato.free`). In a recitative the
written values are believed less, there is no beat, and the players follow the voice (`speak`, which gives the clock).
"""

from __future__ import annotations

import re

import numpy as np

from . import phones, stress
from .audio import FPS
from .score import Clock, Song, Syllable

STOP = re.compile(r"[.;:!?…]\W*$")
COMMA = re.compile(r"[,)–—]\W*$")


def reasons(part: list[Syllable], texts: list[str], heavy: list[float], ahead: int | None = None) -> dict:
    """Of every syllable of one phrase how much of each reason it has. texts: the words of the song; heavy: from
    stress.syllables, of these syllables; ahead: which one the phrase is aimed at, if not the last heavy one."""
    n, s = len(part), np.array(heavy, float)
    word = np.array([y.word for y in part])
    begins, ends = np.append(True, word[1:] != word[:-1]), np.append(word[1:] != word[:-1], True)
    alone = begins & ends
    core = [next((k for k, p in enumerate(y.ph) if p in phones.SYLLABIC), 0) for y in part]
    after = [len(y.ph) - 1 - k for y, k in zip(part, core)]
    between = np.array([a + b for a, b in zip(after, [*core[1:], 0])], float)
    comma = np.array([e and bool(COMMA.search(texts[w])) for w, e in zip(word, ends)])
    stop = np.array([e and bool(STOP.search(texts[w])) for w, e in zip(word, ends)])
    strong = s >= 1
    if ahead is None:
        ahead = int(np.flatnonzero(strong)[-1]) if strong.any() else None
    aim = np.arange(n) == (-1 if ahead is None else ahead)
    upbeat = ~strong & np.append(strong[1:], False)
    return dict(strong=1.0 * strong, second=1.0 * (s == 0.5), small=1.0 * (alone & ~strong), mute=1.0 * (s < 0),
                upbeat=1.0 * upbeat, ending=1.0 * (ends & ~alone & ~strong), comma=1.0 * comma, stop=1.0 * stop,
                aim=1.0 * aim, sounds=np.clip(between, 0, 4) - 1.5, last=1.0 * (np.arange(n) == n - 1))


# How much longer (+) or shorter a syllable is for each reason, in %; sounds: for every consonant more before the next
# vowel; written: which power of its written length it gets, 1 all of it. Measured; DECLAIM.md says where, how surely.
# Where a language has no numbers of its own, "" stands for it: what the others have in common
SUNG = {"": dict(strong=2.0, upbeat=8.0, ending=5.0, comma=8.0, stop=8.0, sounds=10.0, written=0.85),
        "en": dict(strong=6.0, upbeat=10.0, ending=8.0, comma=8.0, stop=8.0, sounds=12.0, written=0.77),
        "de": dict(small=-4.0, mute=-4.0, upbeat=7.0, comma=8.0, stop=8.0, sounds=10.0, written=0.9),
        "fr": dict(mute=-8.0, comma=10.0, stop=16.0, aim=10.0, sounds=8.0, written=0.96)}
# In a recitative also: stop, a full stop where no rest is written (with one it counts as a comma); phrase: the power
# for how long the notes of a whole phrase are, beside its neighbours. What French has does not foretell English; so ""
# is only a guess, half of the French
SPOKEN = {"": dict(strong=5.0, mute=-9.0, upbeat=6.0, ending=6.0, comma=18.0, stop=40.0, aim=11.0, sounds=13.0,
                   written=0.78, phrase=0.95),
          "en": dict(mute=-7.0, ending=15.0, stop=60.0, sounds=11.0, written=0.7, phrase=0.95),
          "fr": dict(strong=10.0, mute=-17.0, upbeat=12.0, ending=13.0, comma=36.0, stop=42.0, aim=22.0, sounds=15.0,
                     written=0.78, phrase=0.95)}


# The timing network does not know the words: by how much longer singers make the consonants with which a weak and a
# strong syllable begin than it does, in %. Where a language has no numbers, "" stands for it
FIRM = {"": (0.0, 22.0), "en": (10.0, 35.0), "de": (0.0, 28.0), "it": (0.0, 32.0), "la": (0.0, 24.0), "fr": (0.0, 8.0)}


def firm(song: Song, amount: float = 1.0, own: dict | None = None) -> np.ndarray:
    """How much longer than the network has them the consonants are with which every syllable begins."""
    weak, strong = FIRM.get(song.lang, FIRM[""])
    return (1 + np.where(np.array(stress.syllables(song, own)) >= 1, strong, weak) / 100) ** amount


def habits(table: dict[str, dict[str, float]], lang: str) -> dict[str, float]:
    return table.get(lang, table[""])


def stretch(d: np.ndarray, many: list[int], x: dict[str, np.ndarray], habits: dict[str, float],
            amount: float = 1.0) -> np.ndarray:
    """By how much every syllable is longer than d, which it lasts as written; all together they last as long as before.
    many: how many notes it has, for a run is not a long note; x: reasons."""
    d = np.maximum(d, 1e-3)
    new = np.log(d / many) * (habits["written"] - 1) + _wish(x, habits)
    new = np.exp(amount * (new - np.average(new, weights=d)))
    return new * d.sum() / (new * d).sum()


def _wish(x: dict[str, np.ndarray], habits: dict[str, float]) -> np.ndarray:
    return sum(np.log1p(v / 100) * x[k] for k, v in habits.items() if k not in ("written", "phrase"))


def groups(s: list[Syllable], rest: float = 0.09, texts: list[str] | None = None) -> list[tuple[int, int]]:
    """First and last syllable + 1 of every phrase: up to a breath, a rest of so many seconds or, in texts, a stop."""
    out, i = [], 0
    for j in range(len(s)):
        if j + 1 == len(s) or s[j].breath or s[j + 1].notes[0][0] - s[j].end >= rest or (
                texts and s[j + 1].word != s[j].word and STOP.search(texts[s[j].word])):
            out.append((i, j + 1))
            i = j + 1
    return out


def speak(song: Song, clock: Clock, places: list[tuple[float, float, float]], own: dict | None = None,
          pause: float = 1.2) -> Clock:
    """The clock of a recitative: the voice sings `song` as the words want it, and the players wait for it.

    places: from and to which quarter, and how much, 0 as written, 1 as in the recordings, above it more. All of it
    lasts as long as its tempo says; how that is shared out, among phrases and in them, is the voice's business. Where
    the voice rests for longer than `pause` seconds, the players have what is more to themselves."""
    h, s = habits(SPOKEN, song.lang), song.syllables
    heavy = stress.syllables(song, own)
    q, t = [], []
    for a, b, amount in places:
        i = [k for k, y in enumerate(s) if a - 1e-6 <= y.at[0] < b - 1e-6]
        if not i or not amount:
            continue
        part = s[i[0]:i[-1] + 1]
        on = np.array([clock(y.at[0]) for y in part])
        d = np.maximum(np.append(np.diff(on), min(clock.end(b), part[-1].end) - on[-1]), 1e-3)
        sung = np.minimum(d, np.array([y.end for y in part]) - on + pause)  # the rest of a long rest is not the voice's
        # in quarters, not in seconds: a tempo that somebody has given a phrase by hand is not to be smoothed away
        value = np.array([(clock.quarter(u + v) - y.at[0]) / len(y.notes) for u, v, y in zip(on, sung, part)])
        note, pace, wish = np.log(np.maximum(value, 1e-3)), np.zeros(len(d)), np.zeros(len(d))
        rest = d - (np.array([y.end for y in part]) - on) > 0.05
        for m, n in groups(part, 0.05, song.words):
            x = reasons(part[m:n], song.words, heavy[i[0] + m:i[0] + n])
            x["comma"], x["stop"] = np.maximum(x["comma"], x["stop"] * rest[m:n]), x["stop"] * ~rest[m:n]
            wish[m:n] = _wish(x, h)
            pace[m:n] = np.mean(note[m:n])
        new = (h["phrase"] - 1) * pace + (h["written"] - 1) * (note - pace) + wish
        new = np.exp(amount * new)
        new *= sung.sum() / (new * sung).sum() * sung
        q += [y.at[0] for y in part]
        t += [*on[0] + np.append(0, np.cumsum(new + d - sung)[:-1])]
        q.append(min(b, clock.quarter(on[-1] + d[-1])))
        t.append(on[0] + (new + d - sung).sum())
    return clock.through(np.array(q), np.array(t)) if q else clock


# A way of singing by its name: what of Style it sets, unless that is said by hand. In quick arias a singer who
# declaims does what our timing and our performer do not, or not enough; DECLAIM.md has the numbers
WAYS = {"declaimed": dict(closed=1.0, detach=5.0, stay=1.0, accents=2.5)}
SHUT = 0.65, 0.17  # consonants that close a syllable have this share of the time from vowel to vowel, at most so long
VOWEL = 0.07  # but the vowel keeps so many seconds, as it does there
ASIDE = {"l": 5.0, "n": 3.0}  # and by so many dB such an l or n is softer than the voice sings it
STROKES, LATE = 0.085, 0.03  # seconds of a double r, and how late the vowel after it may come for its sake
STROKE, DEEP = 3, 14.0  # frames from stroke to stroke, 35 ms, and by how many dB the sound falls in one at most
RUN, DIP = 0.2, 0.016  # seconds: a note of a run is shorter; how wide the gap is that parts it from the one before
STAY = 0.25, 1.0, 0.06  # seconds: last vowels from which length to which are held, and how long before the end let go


def closing(d: np.ndarray, held: np.ndarray, room: float, usual: float, much: float) -> tuple[np.ndarray, float]:
    """Seconds of the consonants d between two vowels, of which the first closes a syllable: ven-det-ta, al-ma; and the
    share of the time that they may take. room: from vowel to vowel; usual: the share that they may take anyway; held:
    which can be held, as a closure, m or s can, and an opening or a glide cannot."""
    share, most = SHUT
    have = min(d.sum(), usual * room)
    want = have + much * max(0.0, min(share * room, most, room - VOWEL) - have)
    want = min(want, max(have, room - VOWEL))  # also if somebody wants more than all of it
    more = want - d.sum()
    return d * (1 + more / d[held].sum() * held) if more > 0 and held.any() else d, max(usual, want / max(room, 1e-3))


def detached(ph: np.ndarray, vowel: np.ndarray, note: np.ndarray, first: np.ndarray, deep: float) -> np.ndarray:
    """dB for every frame: by `deep` the level falls where a new note of a run begins on the same vowel."""
    out, t = np.zeros(len(ph)), np.arange(len(ph))
    long = np.diff(np.append(first, len(ph))) / FPS
    for k in range(1, len(first)):
        i = first[k]
        if min(long[k - 1], long[k]) < RUN and vowel[i - 1] and vowel[i] and ph[i - 1] == ph[i] and note[i - 1] > 0:
            out = np.minimum(out, -deep * np.exp(-0.5 * ((t - i) / (DIP * FPS)) ** 2))
    return out


def stayed(loud: np.ndarray, vowel: np.ndarray, spans: list[tuple[int, int]], much: float) -> np.ndarray:
    """dB for every frame that a last syllable lacks to keep its voice to the end; more than all of it, above 1, there
    is not. spans: from its vowel to its end."""
    (least, most, go), out = STAY, np.zeros(len(loud))
    for a, e in spans:
        e = a + int(np.argmin(np.append(vowel[a:e], False)))
        t = np.arange(e - a) / FPS
        if least < len(t) / FPS < most:
            full = np.median(loud[a:e][(t > 0.04) & (t < len(t) / FPS / 2)]) - 2
            go_on = (t > 0.04) * np.clip((len(t) / FPS - t) / go, 0, 1)
            out[a:e] = min(much, 1.0) * np.maximum(0, full - loud[a:e]) * go_on
    return out


def approach(song: Song, own: dict | None = None) -> list[dict]:
    """What a take (take.py) asks of the notes of a recitative: a syllable that does not carry its word goes to its note
    at once. In recordings half of them are there 12 ms after the vowel begins; the performer mostly does that too, but
    now and then it lets one swoop up by several semitones. In English a strong one on the note of the one before comes
    from a little below. The numbers are in DECLAIM.md."""
    out, n, before = [], 1, None  # before: the pitch just left, if there was no rest
    ys = song.syllables
    for y, z, s in zip(ys, [*ys[1:], None], stress.syllables(song, own)):
        here = y.notes[0][1]
        if y.spoken and s < 1:
            out.append(dict(n=n, scoop=0) | (dict(slide=dict(ms=70, at=-50)) if before not in (None, here) else {}))
        elif y.spoken and song.lang == "en" and before == here:
            out.append(dict(n=n, scoop={"from": -60, "ms": 120}))
        n += len(y.notes)
        joined = z and not y.breath and z.notes[0][0] - y.end < 0.05
        before = y.notes[-1][1] if joined else None
    return out


def ways(song: Song, own: dict | None = None) -> dict[int, tuple[float, float]]:
    """The same for a schooled voice (school.line): from how many semitones beside the note of a syllable, and in how
    many seconds. By number of the note, from 0."""
    return {d["n"] - 1: (c["from"] / 100, c["ms"] / 1000) if (c := d["scoop"]) else (0.0, 0.03)
            for d in approach(song, own)}


def accents(song: Song, much: float, own: dict | None = None) -> np.ndarray:
    """dB for every syllable: `much` is what one that carries its word is louder than a weak one; a mute e is softer
    than that by half as much again. Singers of the recordings do it by 0 to 1 dB, and make the strong one longer."""
    size = {1.0: 0.5, 0.5: 0.1, 0.0: -0.5, -1.0: -1.0}
    return much * np.array([size[x] for x in stress.syllables(song, own)])

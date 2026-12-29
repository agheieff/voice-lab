"""Sing a score: words and notes to a plan, the plan to a performance, the performance to sound.

Whose voice it is can be said by name, or shown: `like` is a recording of a singer whom the models have never met.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.ndimage import median_filter

from . import (
    chain,
    colour,
    declaim,
    diction,
    ear,
    hue,
    ornament,
    perform,
    phones,
    rubato,
    say,
    school,
    timing,
    tint,
    tone,
    traits,
    unison,
    vocoder,
    voice,
)
from .audio import BANDS, FPS, HOP, SR, bright, mel
from .buzz import buzz
from .colour import Colour
from .data import LANGS
from .example import Example
from .pack import TECH, label_frames, rows
from .paths import MODELS
from .rmvpe import fill
from .score import Song
from .take import Hand, Take, plainness, respell
from .take import song as as_song
from .vocoder import EDGE

if TYPE_CHECKING:
    from .manner import Habit


@dataclass
class Style:
    """How to sing. Names refer to the singers the models learnt from; mixes are allowed."""
    voice: dict[str, float] = field(default_factory=dict)  # whose timbre
    accent: str = ""  # whose pronunciation; empty: the voices' own. It brings much of that singer's voice along. For a
    # language a singer never sang, a mix of the two as voice was as plain
    manner: str | dict = ""  # whose way of singing; empty: that of the accent, or else of the first voice. Or in
    # numbers, {"like": NAME, "vibrato width": 60, "even": 0.9}, see traits.py
    bel: int = 1  # 1 classical, 0 pop, 2 not said
    tech: int = -1  # bits of pack.TECH, 4 is breathy; -1 leaves it to the singer
    body: float = 0.0  # semitones by which the vocal tract is scaled; negative is larger
    vibrato: float | None = None  # semitones either side; None leaves it to the singer
    tune: float = 0.75  # share of the pitch error of each note that is taken out
    above: float = 0.0  # cents by which everything lies higher than with a' = 440, whatever the notes
    school: str | dict | None = None  # how a schooled voice stands on its notes: opera, early, choir, or numbers of
    # one's own, see school.py; None leaves it to the singer
    approach: bool = True  # in a recitative weak syllables go straight to their notes, see declaim.approach
    ornaments: str | dict | None = None  # how trills and the like are sung: french, italian, modern, or numbers of
    # one's own, see ornament.py; none leaves out those of the score; None is the manner of the language
    life: float = 1.0  # 0 is the average singer, 1 a real one
    push: float = 1.0  # above 1 articulation is exaggerated: plainer words, and easier to tell from a singer
    fit: float = 0.0  # how much more of a character than the model gives by itself: 1 sets singers twice as far apart
    colour: Colour | str | dict | None = None  # laid over whatever voice it is: a card, anna.json, or VS-m1, or a few
    # words, {"like": "VS-f8", "amount": 0.8, "ring": 4}, see colour.py; with "tone" also where it is to arrive, tone.py
    diction: float | None = 0.7  # how plain the consonants are, 0 the weakest of the recordings, 1 the plainest
    firm: float = 1.0  # how much longer they are where a word needs it: 1 as singers have them, 0 as if it had no words
    rubato: float = 0.35  # how freely the voice moves against the beat: 0 on it, 1 as free as singers get
    against: dict | None = None  # another singer's habits of rubato, any of rubato.VOICE
    apart: float = 0.0  # cents by which a singer of several on one part stands beside its notes, see unison.py
    loose: float = 0.0  # and milliseconds by which each of them comes before or after its time
    words: float = 0.0  # how much the words have to say about it, whatever the rubato: 0 nothing, 1 as in recordings
    stress: dict | None = None  # which syllable carries a word, where vox/stress.py is wrong: {"belinda": 2}
    way: str = ""  # a way of singing words by its name, declaimed: it sets those of the next four that are not said
    accents: float | None = None  # by how many dB such a syllable is louder than a weak one, see declaim.accents
    closed: float | None = None  # where a consonant closes a syllable, as in ven-det-ta: 0 its length as the singers of
    # the models have it, 1 long, and the vowel before it short, as in quick arias that are clearly declaimed
    detach: float | None = None  # by how many dB the level falls between the notes of a run, on top of the singer's own
    # 1 or 2: 0 bound, 5 every note by itself
    stay: float | None = None  # 1: a last syllable up to a second long keeps its voice until it ends; 0: as it comes
    climb: float = 0.0  # by how many dB a semitone higher notes are louder, on top of what the singer does anyway,
    # which is 0.4 to 0.7; in the few recordings of the stage that we measured it is 0.5 to 3 altogether
    say: dict | None = None  # one sound for another, {"ɛ̃": "æ̃", "ʁ": "ɾ/r"}, see say.py
    clean: bool = False  # after an example: as in a dry studio, not as the example was recorded
    takes: int = 8  # performances to choose from, phrase by phrase
    tries: int = 1  # renderings of the chosen one, of which the clearest is kept
    again: int = 6  # and how often a place that did not come off is then sung again
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.colour, (str, dict)):
            self.colour = colour.asked(self.colour) if self.colour else None
        if self.way and self.way not in declaim.WAYS:
            raise ValueError(f"no way of singing {self.way!r}; there is {', '.join(declaim.WAYS)}")
        for k in ("accents", "closed", "detach", "stay"):
            if getattr(self, k) is None:
                setattr(self, k, declaim.WAYS.get(self.way, {}).get(k, 0.0))


def whose(st: Style) -> str:
    """The singer whose way of singing is meant, or whose numbers; empty for nobody's."""
    return st.manner.get("like", "") if isinstance(st.manner, dict) else (
        st.manner or st.accent or next(iter(st.voice), ""))


_has = phones.has
SIGHT, FAR = int(1.5 * FPS), int(3 * FPS)
GLISSANDO = 1 << TECH.index("glissando")
REST = [phones.ID[phones.SIL], phones.ID[phones.BREATH]]
EMPTY = REST + [phones.ID[p] for p in phones.SYMBOLS if p[-1] == "|"]  # rests and closures: only the room is heard
VOWEL = [phones.ID[p] for p in phones.SYLLABIC]
HUM = [phones.ID[p] for p in phones.SYMBOLS if "voiced" in _has(p) and _has(p) & {"nasal", "lateral", "trill", "tap"}]
MURMUR = HUM + [phones.ID[p] for p in phones.SYMBOLS if "glide" in _has(p) or "approximant" in _has(p)]
# These languages tell b, d, g from p, t, k by a hum before they open, not by a breath afterwards. The Russian singer
# does it. The Italian, French and Spanish ones leave the hum out at the beginning of a phrase, so that a d is a t
# there, and the sopranos inside one too; "je" begins like "chez"; and those of Italian breathe after p, t, k.
HUMMED = ("it", "la", "fr", "es", "ru")
SHUT = [phones.ID[p] for p in phones.SYMBOLS if "shut" in _has(p)]
VOICED = [k for k in SHUT if "voiced" in _has(phones.SYMBOLS[k])]
RUSTLE = [phones.ID[p] for p in phones.SYMBOLS if {"voiced", "fricative"} <= _has(p)]  # v z ʒ ʁ; German has them too
MUTE = [phones.ID[p] for p in phones.SYMBOLS if "consonant" in _has(p) and "voiced" not in _has(p)]
DRY = {phones.ID[phones._nfc(p)]: t for p, t in dict(  # seconds from the opening to the vowel, at most
    p=0.035, t̪=0.04, k=0.06, b=0.02, d̪=0.025, ɡ=0.035).items()}
# The French tenor's "un" lies between his "an" and his "in" (second formant 1190, 1060 and 1450 Hz). The voice has it
# there too, on the notes where it learnt it, but the lower it is sung, the nearer it falls to "an": "dans un sommeil"
# became "dans en". So it leans towards "in": from which note to which, and how far. He sings it open in "un chant" and
# closed in "qu'un jour", so the voice is told that ʃ follows. That makes 650 and 1190 Hz on note 60, his are 673, 1209
LEAN = {phones.ID[phones._nfc("œ̃")]: (phones.ID[phones._nfc("ɛ̃")], (50, 55, 60, 66), (1, 0.65, 0.45, 0),
                                      phones.ID["ʃ"])}
# The voice learnt these English vowels from pop singers, who sing low. High up, and with the timbre of a singer who
# never sang them, some come out as another vowel, "know" as "knee". So they are also tried as a classical singer holds
# them: as one plain vowel, which it has from many, and the second half of a double one at the very end
HOLD = {phones.ID[p]: [phones.ID[q] for q in way.split()] for p, way in {
    "ʌ": "a", "ɑ": "a", "ə": "a", "æ": "a", "ɔ": "o", "ʊ": "u",
    "aɪ": "a ɪ", "aʊ": "a ʊ", "eɪ": "e ɪ", "oʊ": "o ʊ", "ɔɪ": "o ɪ"}.items()}
# seconds of a voiced sound that begins a phrase, at most. There the labels are least exact, and the timing has learnt
# from them that the r of "reviens" lasts half a second
FIRST = {phones.ID[p]: 0.2 if _has(p) & {"nasal", "lateral", "trill", "tap"} else 0.16 for p in phones.SYMBOLS
         if {"voiced", "consonant"} <= _has(p) and "shut" not in _has(p) and p[-1] != "|"}
# seconds of a rolled r, from two touches of the tongue to four. The Italians' r before a consonant has 0.12 in the
# middle, the one between two vowels, a tap, 0.05
ROLL = (0.06, 0.14)
# s, ʃ and their kind, after their closure if they have one
SHARP = [phones.ID[p] for p in phones.SYMBOLS
         if p.startswith(("s", "ʃ", "ʂ", "ɕ", "ts", "tʃ", "ʈʂ", "tɕ")) and p[-1] != "|"]
# the hum, as in the closures between vowels: ms before the opening, level and noise under the vowel, semitones
ENTER = np.array([[100, 80, 60, 40, 20, 5], [-26, -16, -13, -12.5, -12, -9], [-40, -32, -29, -28, -25, -20],
                  [-3, -2.8, -2.5, -2.2, -1.8, -1.3]])


def _held(ph: list[str]) -> np.ndarray:
    """Which of these sounds can be held: a closure, m, l, r, s; not what opens after a closure, not a glide."""
    return np.array([p[-1] == "|" or not (q == p + "|" or _has(p) & {"glide", "approximant", "shut"})
                     for p, q in zip(ph, ["", *ph])], bool)


def _most(room: float, sole: bool) -> float:
    """How much of the last note of a syllable, or of its only one, the consonants before the next vowel may take. In
    recordings they keep their time, 100 ms for one and 150 to 200 for two, until 0.85 of a quick note are gone. A
    little vowel has to be left, and more where it is the only note."""
    left = max(0.55, 1 - (0.07 if sole else 0.03) / max(room, 1e-3))
    return min(float(np.interp(room, [0.2, 0.35, 0.7], [0.85, 0.7, 0.55])), left)


def _over(off: list[str], on: list[str], lang: str) -> bool:
    """Whether the last sound written into a syllable goes over to the next vowel and closes nothing: per amor, not at,
    el alma, glo-ria. Singers of Italian, English and Spanish give it about the time of the same sound inside a word,
    those of German hold it; French has it in the next syllable anyway. Latin is taken for Italian here."""
    on = phones.spoken(on)
    return bool(off) and (not on and lang in ("it", "la", "en", "es") or
                          len(on) == 1 and on[0] in ("j", "w") and lang in ("it", "la", "es"))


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
        if not rest[i - 1] and len(ph[i - 1]) > _core(ph[i - 1]) + 1 and _core(ph[i]) and ph[i - 1][-1] == ph[i][0]:
            ph[i - 1].pop()
            long[i] = True
    # and so is one that is double at the end of a syllable, dell' or guer-rie: no recording has it as two
    twice: list[set[str]] = [set() for _ in range(n)]
    for i, x in enumerate(ph):
        c = _core(x)
        twice[i] = {p for p, q in zip(x[c + 1:], x[c + 2:]) if p == q}
        ph[i] = x[:c + 2] + [p for p, q in zip(x[c + 2:], x[c + 1:]) if p != q]
    ph = [phones.states(x) for x in ph]  # a stop is its closure and its release
    core = [_core(x) for x in ph]
    # sounds alone do not tell which syllable carries a word
    firm = declaim.firm(song, st.firm, st.stress) if song.words else np.ones(n)
    # the string of sounds with breaths in the rests, for the timing model
    ids, is_core, room, edge, double, who = [], [], [], [], [], []

    def add(p: str, c: bool, g: float, e: bool, i: int, role: str, lg: bool = False) -> None:
        ids.append(phones.ID[p]), is_core.append(c), room.append(g), edge.append(e), double.append(lg)
        who.append((i, role))

    for i, x in enumerate(s):
        new = i == 0 or s[i - 1].word != x.word
        before = gap[i - 1] if i else 1.5
        if i == 0 or rest[i - 1]:
            add(phones.BREATH, False, before, True, i, "breath")
        for k, p in enumerate(ph[i][:core[i]]):
            add(p, False, before, new and k == 0, i, "onset", long[i] and k <= int(ph[i][0][-1] == "|"))
        add(ph[i][core[i]], True, gap[i], new and core[i] == 0, i, "core")
        for p in ph[i][core[i] + 1:]:
            add(p, False, gap[i], False, i, "coda", p.rstrip("|") in twice[i])
    f = timing.features(np.array(ids), np.array(is_core), np.array(room), np.array(edge), np.array(double))
    w = singers.index(whose(st)) if whose(st) in singers else len(singers)
    with torch.inference_mode():
        m, sd = model(torch.tensor(ids)[None], torch.from_numpy(f)[None], torch.tensor([w]),
                      torch.tensor([LANGS.index(song.lang)]), torch.tensor([st.bel]))
    z = np.clip(rng.normal(size=len(ids)), -1.6, 1.6) * 0.7 * st.life
    dur = np.exp(m[0].numpy() + sd[0].numpy() * z)
    air = np.array(ids) == phones.ID[phones.BREATH]
    dur = np.where(air, dur, np.minimum(dur, model.most.numpy()[ids, np.array(double, int)]))
    dur = np.where(np.r_[False, air[:-1]], np.minimum(dur, [FIRST.get(k, 9.0) for k in ids]), dur)
    if "r" not in ear.inventory(song.lang):  # say.py has put it there, and the timing gives it any length, even 10 ms
        dur = np.where(np.array(ids) == phones.ID["r"], np.clip(dur, *ROLL), dur)
    if song.lang in HUMMED:
        most = np.array([DRY.get(k, 9.0) for k in ids])
        breathed = dur - np.where(most < 1, most * (1 - np.exp(-dur / most)), dur)
        dur += 0.5 * np.append(breathed[1:], 0) - breathed  # half goes to the closure; all of it would double the stop
        dur = np.where(np.isin(ids, VOICED) & np.r_[False, air[:-1]], 0.09 * np.exp(0.2 * z), dur)
    # start, sound, word, and what the sound does at the end of a syllable: 1 closes it, 2 is a double one
    ev: list[tuple[float, str, int, int]] = []
    begins = [i for i in range(n) if i == 0 or rest[i - 1]]
    sung = {i: end[k - 1] - beat[i] for i, k in zip(begins, [*begins[1:], n])}  # seconds of the phrase that begins here

    def vary(share: float) -> float:
        return float(np.exp(share * st.life * np.clip(rng.normal(), -1.5, 1.5)))

    def squeeze(d: np.ndarray, k: float) -> np.ndarray:
        """Shorter, if there is no room, but no release under 12 ms: what the shortest keep, the longer ones give."""
        low = np.minimum(d, 0.012)
        new = np.maximum(d * min(1, k), low)
        over = new.sum() - d.sum() * min(1, k)
        return new - (new - low) * min(1, over / max(1e-9, (new - low).sum()))

    def block(i: int, role: str) -> tuple[list[str], np.ndarray]:
        k = [j for j, (a, r) in enumerate(who) if a == i and r == role]
        return [phones.SYMBOLS[ids[j]] for j in k], np.array([dur[j] for j in k])

    def close(a: float, i: int, off: list[str], off_d: np.ndarray, over: bool) -> float:
        """What ends syllable i, from a on. over: its last sound closes nothing, or stands before a rest."""
        for p, d, after in zip(off, off_d, [*off[1:], ""]):
            closes = after not in phones.SYLLABIC if after else not over  # a note may have two vowels
            ev.append((a, p, s[i].word, 2 if p.rstrip("|") in twice[i] else int(closes)))
            a += d
        return a

    ev.append((0.0, phones.SIL, -1, 0))
    for i, x in enumerate(s):
        on, on_d = block(i, "onset")
        usual, on_d = on_d.sum(), on_d * firm[i]  # what is more comes from the vowel before or from the breath
        prev_end = 0.0
        if i:  # the end of the syllable before
            off, off_d = block(i - 1, "coda")
            v0, own = beat[i - 1], s[i - 1].notes
            last = v0 + own[-1][0] - own[0][0]  # its end has to fit into its last note: "spie-e-el", not "spi-l-l"
            if rest[i - 1]:
                # without a rest, or with one too short to breathe in, the time comes from the note before. Singers
                # take 0.36 s after a short note and 0.7 s after a very long one
                room_ = beat[i] - v0
                take = min(0.45 * room_, 0.22 + 0.4 * (1 - np.exp(-room_ / 1.3))) * vary(0.2)
                stop = max(min(end[i - 1], beat[i] - usual - max(0.2, take)), last + 0.12)
                off_d = squeeze(off_d, _most(stop - last, len(own) < 2) * (stop - last) / max(1e-6, off_d.sum()))
                prev_end = close(stop - 0.6 * off_d.sum(), i - 1, off, off_d, True)
            else:
                room_ = beat[i] - last
                most = _most(room_, len(own) < 2)
                over = _over(off, on, song.lang)
                alone = over and len(phones.spoken(off)) == 1
                if st.closed and (long[i] or twice[i - 1] or off and not alone):  # they close the syllable before
                    d, most = declaim.closing(np.append(off_d, on_d), _held(off + on), room_, most, st.closed)
                    off_d, on_d = d[:len(off)], d[len(off):]
                k = most * room_ / max(1e-6, off_d.sum() + on_d.sum())
                d = squeeze(np.append(off_d, on_d), k)
                off_d, on_d = d[:len(off)], d[len(off):]
                if st.closed and "r" in twice[i - 1]:  # two strokes of the tongue, even if the next vowel comes late
                    more = np.clip(declaim.STROKES - off_d[off.index("r")], 0, declaim.LATE) * min(1.0, st.closed)
                    off_d[off.index("r")] += more
                    beat[i] += more
                close(beat[i] - on_d.sum() - off_d.sum(), i - 1, off, off_d, over)
        if i == 0 or rest[i - 1]:
            on_d = squeeze(on_d, 0.8 * (beat[i] - prev_end) / max(1e-6, on_d.sum()))
            a = beat[i] - on_d.sum()
            # between breath and voice singers are still for a fifth of the pause, less before what needs no voice. If
            # that is left out, the voice, which has heard no other beginning, makes the pause inside the first vowel
            p = (on or ph[i][core[i]:])[0]
            share = 0.16 if p[-1] == "|" else 0.2 if "voiced" in _has(p) else 0.13
            still = share * min(0.8, a - prev_end) * vary(0.35)
            # they breathe in for 0.4 to 0.5 s if there is time. The labels, and what has learnt from them, say half of
            # that: they leave out how a breath swells and dies away
            b = min((0.4 + 0.02 * min(sung[i] - 3, 6)) * vary(0.25), 0.95 * (a - still - prev_end))
            breathe = b > 0.12
            if i and a - breathe * (still + b) - prev_end > 0.02:
                ev.append((prev_end, phones.SIL, -1, 0))
            if breathe:
                ev += [(a - still - b, phones.BREATH, -1, 0), (a - still, phones.SIL, -1, 0)]
        a = beat[i] - on_d.sum()
        for k, (p, d) in enumerate(zip(on, on_d)):
            ev.append((a, p, x.word, 2 * (long[i] and k == 0)))
            a += d
        ev.append((beat[i], ph[i][core[i]], x.word, 0))
    off, off_d = block(n - 1, "coda")
    last = beat[-1] + s[-1].notes[-1][0] - s[-1].notes[0][0]
    off_d = squeeze(off_d, _most(end[-1] - last, len(s[-1].notes) < 2) * (end[-1] - last) / max(1e-6, off_d.sum()))
    a = close(end[-1] - 0.6 * off_d.sum(), n - 1, off, off_d, True)
    ev.append((a, phones.SIL, -1, 0))
    total = a + tail
    # notes: a word's first note starts with its first sound, a later one between vowel and vowel
    marks: list[tuple[float, int]] = []
    first_of: dict[int, float] = {}
    for t, _, wd, _ in ev:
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
            else:  # inside a word it is marked, as in the recordings, from the vowel or, one time in three, before it
                on_d = block(i, "onset")[1]
                j = starts[round(beat[i], 6)]
                at = ev[j - len(on_d)][0] if len(on_d) and rng.random() < 1 / 3 else beat[i]
            marks.append((at, midi))
        seen.add(x.word)
    cuts = sorted({round(t, 4) for t, *_ in ev} | {round(t, 4) for t, _ in marks})
    et, mt = np.array([round(t, 4) for t, *_ in ev]), np.array([round(t, 4) for t, _ in marks])
    rec: dict = dict(id="plan", ph=[], t0=[], word=[], pitch=[], closes=[])
    for t in cuts:
        _, p, wd, closes = ev[int(np.searchsorted(et, t, "right")) - 1]
        k = int(np.searchsorted(mt, t, "right")) - 1
        rec["ph"].append(p), rec["t0"].append(max(0.0, t)), rec["word"].append(wd), rec["closes"].append(closes)
        rec["pitch"].append(marks[k][1] if wd >= 0 and k >= 0 else 0)
    m = len(cuts)
    # as the recordings are marked: nothing in rests, and "glissando" on every word with more than one pitch
    pitches: dict[int, set[int]] = {}
    for w, midi in zip(rec["word"], rec["pitch"]):
        pitches.setdefault(w, set()).add(midi)
    asked = {x.word: x.tech for x in reversed(s)}  # by the first syllable of a word
    tech = [0 if w < 0 else max(0, st.tech) | asked[w] | GLISSANDO * (len(pitches[w]) > 1) for w in rec["word"]]
    # one number per sung note, so that repeated pitches inside a word stay one note
    rec |= dict(kind=[2 if w >= 0 else 1 for w in rec["word"]], notedur=[0] * m, tech=tech, guess=[0] * m,
                n=int(total * FPS))
    # for whoever wants to talk about notes, see chain.py: when each one begins, and how many sounds follow its vowel
    each = [(i, k, k + 1 == len(x.notes)) for i, x in enumerate(s) for k in range(len(x.notes))]
    return rec | dict(starts=[(round(t if k else beat[i], 4), midi) for (i, k, _), (t, midi) in zip(each, marks)],
                      codas=[len(ph[i]) - core[i] - 1 if last else -1 for i, _, last in each])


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


def _hush(ph: np.ndarray, n: int, more: np.ndarray | float = 0.0) -> np.ndarray:
    """Gain that lets rests die away into silence: the voice has learnt the noise of the studios too. And a breath is
    over before a stop closes; some singers grunt there. more: other gains, dB per frame."""
    g = np.zeros(len(ph))
    for a, c in _runs(ph == phones.ID[phones.SIL]):
        since, until = np.arange(c - a) if a else np.full(c - a, 99), np.arange(c - a, 0, -1) if c < len(ph) else 99
        g[a:c] = np.maximum(-90, np.maximum(-2.5 * since, -10.0 * (until - 1)))  # 0.2 dB a millisecond, then back
    for a, c in _runs(np.isin(ph, SHUT)):
        if a > 5 and ph[a - 1] in REST:
            g[a - 5:a] = np.minimum(g[a - 5:a], np.arange(-6, -36, -6))
            if ph[a] not in VOICED:
                g[a:c - 1] = -40
    g += more
    return 10 ** (np.interp((np.arange(n) + 0.5) / HOP - 0.5, np.arange(len(ph)), g) / 20)


def _breaths(ph: np.ndarray, y: np.ndarray, seed: int, ask: np.ndarray | None = None) -> np.ndarray:
    """dB for breaths softer than singers take them. At its loudest a breath lies 24 dB under a vowel of -22 dB, a
    little less after a short pause, give or take 5 dB; the voice makes all of them soft. ask: the level a breath is to
    have at its loudest, in its frames, where a take says it."""
    rng, n = np.random.default_rng(seed + 2), len(ph)
    x = np.pad(y.astype(float), (0, max(0, n * HOP - len(y))))[: n * HOP].reshape(n, HOP)
    level, up = 10 * np.log10(np.convolve((x ** 2).mean(1), np.ones(3) / 3, "same") + 1e-9), np.zeros(n)
    for a, c in _runs(np.isin(ph, REST)):
        vary, air = float(np.clip(rng.normal(), -1.5, 1.5)), np.flatnonzero(ph[a:c] == phones.ID[phones.BREATH]) + a
        vowel = np.flatnonzero(np.isin(ph[c:c + 50], VOWEL)) + c
        if len(air) > 8 and len(vowel):
            least = 0.3 * np.median(level[vowel[2:14]]) - 40 - 3.5 * np.log((c - a) / FPS / 0.55) + 4 * vary
            edge = np.minimum(np.arange(len(air)) + 1, np.arange(len(air), 0, -1)) / 5
            up[air] = np.clip(least - np.percentile(level[air], 95), 0, 10) * np.minimum(1, edge)
            if ask is not None and np.isfinite(ask[air]).any():
                up[air] = (np.nanmax(ask[air]) - np.percentile(level[air], 95)) * np.minimum(1, edge)
    return up


def _blur(x: np.ndarray, sigma: float, reach: int) -> np.ndarray:
    k = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, reach, mode="edge"), k / k.sum(), "valid")


def _smooth(off: np.ndarray, note: np.ndarray) -> np.ndarray:
    """Without what trembles from frame to frame. Up to 20 Hz a voice flutters by a few cents, and that has to stay. It
    is the pitch that is smoothed, not its distance from the written note: the distance has to jump where a slurred note
    begins, and the pitch must not."""
    out = off.copy()
    for a, c in _runs(note > 0):
        y = np.pad(note[a:c] + off[a:c], 2, mode="edge")
        out[a:c] = np.convolve(y, np.array([-1, 4, 10, 4, -1]) / 16, "valid") - note[a:c]
    return out


def _steady(off: np.ndarray, first: np.ndarray, note: np.ndarray, tune: float, room: float = 0.25,
            widest: float = 0.8, quick: float = 0.4) -> np.ndarray:
    """Keep a note where it is written: part of its mean error goes, and slow wandering inside it is
    held to `room` semitones, as a singer may well leave a long note for a while but should not.
    Vibrato keeps its shape but no more than `widest` semitones either side. The way into a note and
    the way to the next one stay as they are. Quick notes are kept within `quick` semitones.
    """
    out = off.copy()
    for a, e in zip(first, np.append(first[1:], len(off))):
        n = e - a
        if not note[a] or n < 5:
            continue
        x, t = off[a:e], np.arange(n)
        near = np.clip(np.minimum((t + 1) / 4, (n - t) / 4), 0, 1)
        if n < 15:  # a quick note may lean on its neighbours, but it is the one that is written
            mid = float(np.median(x[n // 4:n - n // 4]))
            out[a:e] = x - near * (mid - quick * np.tanh(mid / quick))
            continue
        last = e == len(off) or not note[e]  # before a breath there is nothing to slide to
        inside = slice(min(8, n // 4), n - min(4, n // 6))
        slow = _blur(x, 9, min(27, n // 2)) if n > 34 else _blur(x, 5, n // 3)
        mid = float(np.median(slow[inside]))
        away = (n + 1 - t) / 3 if last else (n - min(4, n // 6) - t) / min(12, n // 4)
        ease = np.sin(0.5 * np.pi * np.clip(np.minimum((t - min(6, n // 5)) / min(14, n // 3), away), 0, 1)) ** 2
        wave = x - _blur(x, 6, min(18, n // 2))
        size = np.sqrt(2 * _blur((wave * ease) ** 2, 8, min(24, n // 2)) + 1e-9)
        x = x - ease * wave * (1 - np.minimum(1, widest / size))
        drift = slow - mid
        give = room if n > 34 else 2.5 * room
        out[a:e] = x - tune * mid * near - ease * (drift - give * np.tanh(drift / give)) - (1 - tune) * ease * (
            mid - room * np.tanh(mid / room))
    return out


def _true(off: np.ndarray, vowel: np.ndarray, note: np.ndarray, most: float = 0.4) -> np.ndarray:
    """No vowel further than `most` semitones from its note. A light syllable between two high notes may be on its way
    to the second one from the beginning; with its consonants it is right on average, but it is the vowel that is heard.
    It still slides, only around the note that is written."""
    out = off.copy()
    cut = np.flatnonzero(np.r_[True, (note[1:] != note[:-1]) | (vowel[1:] != vowel[:-1]), True])
    for a, e in zip(cut[:-1], cut[1:]):
        n = e - a
        if vowel[a] and note[a] and n > 5:
            mid = float(np.median(off[a + n // 4:e - n // 4]))
            if abs(mid) > most:
                t = np.arange(n)
                out[a:e] -= np.clip(np.minimum((t + 1) / 4, (n - t) / 4), 0, 1) * (mid - most * np.tanh(mid / most))
    return out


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


# Beside a consonant a vowel is almost at once as loud as further in: nine in ten recorded ones lie above this, dB
BESIDE = -np.array([10, 8, 6.5, 5.5, 4.8, 4.3, 3.8, 3.4, 3, 2.7, 2.4, 2.2, 2])


def edges(ph: np.ndarray, loud: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Where a vowel meets a consonant: its frames from there inwards, and how loud it is a little further in."""
    out = []
    cut = np.flatnonzero(np.r_[True, ph[1:] != ph[:-1], True])
    for a, b in zip(cut[:-1], cut[1:]):
        if ph[a] in VOWEL and b - a > 20:
            for beside, t in (a - 1, np.arange(a, min(b, a + 28))), (b, np.arange(b - 1, max(a, b - 28) - 1, -1)):
                if 0 <= beside < len(ph) and ph[beside] not in VOWEL + REST:
                    out.append((t[:len(BESIDE)], float(np.median(loud[t[10:]]))))
    return out


def seams(ph: np.ndarray, word: np.ndarray, loud: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where two vowels meet inside a word, as in "mia": the frames beside the seam, and how loud they are at least.
    There the level falls by less than 4 dB in nineteen of twenty recorded ones."""
    out = []
    cut = np.flatnonzero(np.r_[True, (ph[1:] != ph[:-1]) | (word[1:] != word[:-1]), True])
    vowel = np.isin(ph, VOWEL)
    for a, i, b in zip(cut[:-2], cut[1:-1], cut[2:]):
        if vowel[a] and vowel[i] and word[a] == word[i] and min(i - a, b - i) > 3:
            u, v = max(a, i - 16), min(b, i + 16)
            left, right = np.percentile(loud[u:i], 60), np.percentile(loud[i:v], 60)
            t = np.arange(max(u, (a + i) // 2), min(v, (i + b + 1) // 2))  # how they begin and end is another matter
            out.append((t, np.interp(t, [i - 4, i + 4], [left, right]) - 3))
    return out


def accidents(ph: np.ndarray, turn: np.ndarray, off: np.ndarray, loud: np.ndarray,
              word: np.ndarray | None = None) -> np.ndarray:
    """What nobody wants to hear in a take, as a price per frame (roughly dB)."""
    vowel = np.isin(ph, VOWEL)
    cost = 0.4 * np.maximum(0, np.abs(_blur(off, 5, 15)) - 0.9) * vowel  # far from the note
    for t, least in seams(ph, word, loud) if word is not None else ():
        cost[t[len(t) // 2]] += max(0, (least - loud[t]).max())
    for _, i, _, depth in sags(vowel, ph, turn, loud):
        cost[i] += depth
    for t, level in edges(ph, loud):  # a vowel that is swallowed after a consonant, or before one
        lack = level - loud[t[2:9]].mean()
        cost[t[5]] += lack if lack > 5 else 0
    return cost


def mend(ph: np.ndarray, turn: np.ndarray, loud: np.ndarray, noise: np.ndarray, word: np.ndarray | None = None) -> None:
    """Fill what level holes are left inside vowels, at their edges and between two of a word; in place."""
    vowel = np.isin(ph, VOWEL)

    def lift(here: np.ndarray, least: np.ndarray) -> None:
        up = np.maximum(loud[here], least) - loud[here]
        loud[here] += up
        noise[here] += np.minimum(up, 3)

    for wide in (16, 24, 40):
        for left, _, right, _ in sags(vowel, ph, turn, loud, wide=wide):
            here = np.arange(left, right + 1)
            lift(here, np.interp(here, [left, right], [loud[left], loud[right]]) - 1.5)
    for t, level in edges(ph, loud):
        lift(t, level + BESIDE[:len(t)])
    for t, least in seams(ph, word, loud) if word is not None else ():
        lift(t, least)


def _near(ph: np.ndarray, loud: np.ndarray, a: int, c: int) -> tuple[float, int]:
    """How loud the vowel after frames a to c is, or else the one before, and where it begins or ends."""
    v = np.flatnonzero(np.isin(ph[c:c + 40], VOWEL))
    if len(v) and c + v[0] + 9 < len(ph) and not np.isin(ph[c:c + v[0]], REST).any():
        return float(np.median(loud[c + v[0] + 3:c + v[0] + 9])), c + int(v[0])
    v = np.flatnonzero(np.isin(ph[max(0, a - 40):a], VOWEL))
    if len(v) and a > 48:
        e = max(0, a - 40) + int(v[-1])
        return float(np.median(loud[e - 8:e - 2])), e
    return -99.0, a


def _hum(ph: np.ndarray, f0: np.ndarray, loud: np.ndarray, noise: np.ndarray, stops: bool = True) -> np.ndarray:
    """b, d, g hum before they open, v, z, ʒ all through; in place. Gives the level of the hum, -99 where is none."""
    level = np.full(len(ph), -99.0)
    rest = np.isin(ph, REST)
    for a, c in _runs(np.isin(ph, RUSTLE)):  # beside a p, t, k, f or s they do lose their voice
        if not (a and ph[a - 1] in MUTE or c < len(ph) and ph[c] in MUTE):
            level[a:c] = max(-99, _near(ph, loud, a, c)[0] - 14)
    for a, c in _runs(np.isin(ph, VOICED)) if stops else ():
        top, v = _near(ph, loud, a, c)
        if not a or top < -90 or v < c:
            continue
        t = np.arange(a, c)
        level[t] = top - 13
        if rest[a - 1]:
            ms, up, air, below = ENTER[:, ::-1]
            until = (c - t - 0.5) / FPS * 1000
            loud[t], noise[t] = top + np.interp(until, ms, up), top + np.interp(until, ms, air)
            f0[t] = f0[v] * 2 ** (np.interp(until, ms, below) / 12)
        else:  # the vowels on both sides still sound in the first and the last frames
            loud[t] = top - 12.5 + 7 * np.exp((a - t) / 2) + 4 * np.exp((t - c + 1) / 1.5)
            noise[t] = top - 25.5 + 5 * np.exp((a - t) / 2) + 6 * np.exp((t - c + 1) / 1.5)
    return level


def _draw(m: torch.Tensor, ph: np.ndarray, f0: np.ndarray, level: np.ndarray) -> torch.Tensor:
    """The hum drawn into the picture, for the voices that have learnt to leave it out even when they are asked for it.
    level: dB in the frames that hum, -99 elsewhere. The overtones are those of the closures in the recordings."""
    n = len(ph)
    gain = np.zeros(n * HOP)
    for a, c in _runs(level > -90):
        t = np.arange(a * HOP, c * HOP)
        rise = (0.025 if not a or ph[a - 1] in REST else 0.008) * SR
        fall = (0.05 if c == n or ph[c] in REST else 0.005) * SR
        gain[t] = 10 ** (level[a:c].mean() / 20) * np.clip(np.minimum((t - a * HOP) / rise, (c * HOP - t) / fall), 0, 1)
    if not gain.any():
        return m
    hz = np.interp((np.arange(n * HOP) + 0.5) / HOP - 0.5, np.arange(n), f0)
    slope = np.interp(hz, [100, 150, 200], [8, 13, 19])  # dB an octave
    phase = 2 * np.pi * np.cumsum(hz) / SR
    x = sum(10 ** (-slope * np.log2(k) / 20) * np.sin(k * phase) * (k * hz < 2500) for k in range(1, 9))
    h = mel(torch.from_numpy((x * gain * np.sqrt(2)).astype(np.float32))[None].to(m.device))
    return torch.where(torch.from_numpy(level > -90).to(m.device)[None, :, None], torch.maximum(m, h.to(m.dtype)), m)


def _aside(m: torch.Tensor, ph: np.ndarray, closes: np.ndarray, much: float) -> torch.Tensor:
    """An l or n before a consonant of the next syllable steps back behind its vowel, and a double one twice as far; the
    voice sings it nearly as loud, and the words run together. closes: for every frame 1 where a sound closes a
    syllable, 2 where it is a double one. The length does not say it: a single l is mostly as long."""
    down = np.zeros(len(ph))
    for p, deep in declaim.ASIDE.items():
        for a, c in _runs((ph == phones.ID[p]) & (closes > 0)):
            t, ramp = np.arange(a, c), min(3, (c - a + 1) / 2)
            down[t] = min(declaim.DEEP, much * deep * closes[a]) * np.minimum(1, np.minimum(t - a + 1, c - t) / ramp)
    return m - torch.from_numpy(down * np.log(10) / 20).to(m)[None, :, None] if down.any() else m


def _rolled(m: torch.Tensor, ph: np.ndarray, closes: np.ndarray, much: float) -> torch.Tensor:
    """A long r gets the strokes of the tongue it has time for, up to three, if it is double or closes a syllable; a
    single one before a vowel has one. The voice makes one of each, however long it is; it gets another as deep before
    it and after it, where there is room. closes: as in _aside."""
    level, down = m[0, :, (BANDS > 700) & (BANDS < 5000)].mean(1).float().cpu().numpy(), np.zeros(len(ph))
    for a, c in _runs((ph == phones.ID["r"]) & (closes > 0)):
        if c - a < declaim.STROKES * FPS - 1:
            continue
        own = a + 1 + int(np.argmin(level[a + 1:c - 1]))
        for k in own - declaim.STROKE, own + declaim.STROKE:
            if a < k < c - 1:
                down[k] = np.clip(level[k] - level[own], 0, declaim.DEEP * np.log(10) / 20)
    low = np.interp(BANDS, [300, 900], [0.4, 1])  # the voice itself goes on humming
    return m - torch.from_numpy(much * down[:, None] * low).to(m)[None] if down.any() else m


def moved(ph: torch.Tensor, sounds: dict | None) -> dict[str, torch.Tensor]:
    """The vowels that are to be sung as others, see say.py: which one each frame moves towards, and how far."""
    rows = say.table(sounds)[0]
    if not rows:
        return {}
    to, much = torch.full_like(ph, -1), torch.zeros(ph.shape, device=ph.device)
    for p, (q, far) in rows.items():
        to[ph == p], much[ph == p] = q, far
    return dict(to=to, much=much)


def lean(b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """For every frame the sound it leans towards, how far, and the sound it is to be told that follows. What a take
    says, `to` and `much`, goes first."""
    other, after, far = b["ph"].clone(), b["ph_next"].clone(), torch.zeros(b["ph"].shape, device=b["ph"].device)
    for p, (q, notes, much, then) in LEAN.items():
        on = b["ph"] == p
        other[on], after[on] = q, then
        far[on] = torch.from_numpy(np.interp(b["note"][on].cpu().numpy(), notes, much)).to(far)
    if "to" in b:
        on = b["to"] >= 0
        to = torch.from_numpy(say.learnt(b["to"].cpu().numpy())).to(other)
        other[on], far[on], after[on] = to[on], b["much"][on].to(far), b["ph_next"][on]
    return dict(other=other, far=far, ph_next=after)


def hold(b: dict[str, torch.Tensor], spots: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
    """The frames with the vowels at these places written in the other way of HOLD. What leans already stays."""
    out = {k: b[k].clone() for k in ("ph", "ph_prev", "ph_next", "since", "until")}
    for a, c in spots:
        way = HOLD.get(int(b["ph"][0, a]))
        if way is None or "far" in b and b["far"][:, a:c].any():
            continue
        turn = c - round(min(0.18 * FPS, 0.3 * (c - a))) if len(way) > 1 else c
        out["ph"][:, a:turn], out["ph"][:, turn:c] = way[0], way[-1]
        if turn < c:
            t = torch.arange(a, c, device=out["ph"].device)
            out["ph_next"][:, a:turn], out["ph_prev"][:, turn:c] = way[1], way[0]
            out["until"][:, a:turn] = (turn - t[: turn - a]).clamp(max=SIGHT).to(out["until"])
            out["since"][:, turn:c] = (t[turn - a:] - turn).to(out["since"])
    return b | out


def _sharpen(m: torch.Tensor, ph: np.ndarray, loud: np.ndarray, diction: float) -> torch.Tensor:
    """No s or ʃ weaker than singers have it, nor with the hum of a z. How strong one gets is otherwise left to chance,
    and two of the singers are 5 dB below the others. At diction 0.7 the least is what twelve singers have on average:
    31 dB for a vowel of -20 dB, going only half way with louder and softer ones. An s may fade, but not begin weakly.
    The hum is an accident, one in thirty between vowels; it goes down to 36 dB below them, where Italian singers have
    it."""
    level, up, down = bright(m[0]), np.zeros(len(ph)), np.zeros((len(ph), len(BANDS)))
    hum = 10 * m[0, :, (BANDS > 100) & (BANDS < 1000)].double().mul(2).exp().sum(1).log10().cpu().numpy()
    for a, c in _runs(np.isin(ph, SHARP)):
        beside, v = _near(ph, loud, a, c)
        if c - a > 3 and beside > -60:
            least = beside + 31 - 0.47 * (beside + 20) + 10 * (diction - 0.7)
            t, k = np.arange(a, c), (a + c) // 2
            one, two = (np.clip(least - np.percentile(level[i:j], 75), 0, 14) for i, j in ((a, k), (k, c)))
            up[t] = np.interp(t, [(a + k) / 2, (k + c) / 2], [one, min(one, two)])
            up[t] *= np.clip(np.minimum(t - a + 1, c - t) / 3, 0, 1)
            much = np.median(hum[a + 2:c - 1]) - np.median(hum[v + 3:v + 9] if v >= c else hum[v - 8:v - 2])
            if much > -14:
                top = (3500, 5000) if phones.SYMBOLS[ph[a]].startswith(("s", "ts")) else (1500, 2500)
                inside = np.clip(np.minimum(t - a, c - 1 - t) / 3, 0, 1)
                down[t] = (much + 36) * inside[:, None] * np.interp(BANDS, top, (1, 0))
    treble = np.interp(BANDS, [1500, 3000], [0, 1])
    return m + torch.from_numpy((up[:, None] * treble - down) * np.log(10) / 20).to(m)[None]


def phrases(ph: np.ndarray) -> list[tuple[int, int]]:
    """From breath to breath."""
    rest, edge = np.isin(ph, REST), [0]
    for a, c in _runs(rest):
        if 0 < a and c < len(ph):
            air = np.flatnonzero(ph[a:c] == phones.ID[phones.BREATH])
            edge.append(a + int(air[0]) if len(air) else (a + c) // 2)
    return list(zip(edge, [*edge[1:], len(ph)]))


def best(ph: np.ndarray, first: np.ndarray, takes: tuple[np.ndarray, np.ndarray, np.ndarray],
         note: np.ndarray | None = None, wave: float | None = None, word: np.ndarray | None = None) -> list[np.ndarray]:
    """The cleanest take of every phrase. takes: pitch offset, loudness and noise, one row per take. word: whose word
    every frame belongs to.

    The straightest take has the fewest accidents. So, if the notes are given, only that half of the takes is asked
    whose vibrato is nearest to what is usual among them in this phrase, or as much wider or narrower as it takes to
    make it `wave` in the whole song. A long note that has hardly any is an accident too, where the others have it.
    """
    turn = np.zeros(len(ph), bool)
    turn[first] = True
    since = np.arange(len(ph)) - first[np.cumsum(turn) - 1]
    cost = np.array([accidents(ph, turn, off, loud, word) for off, loud, _ in zip(*takes)])
    out = [np.zeros(len(ph)) for _ in takes]
    much = 1.0
    if note is not None and wave is not None:
        size = [perform.swing(note + x, np.isin(ph, VOWEL) & (note > 0), note, since, perform.STEADY) for x in takes[0]]
        if None not in size:
            much = float(np.clip(wave / max(0.02, np.median(size)), 0.6, 1.6)) if wave else 0.0
    for a, c in phrases(ph):
        some, price = np.arange(len(cost)), cost[:, a:c].sum(1)
        if note is not None:
            here = np.isin(ph[a:c], VOWEL) & (note[a:c] > 0), note[a:c], since[a:c]
            semis = [note[a:c] + x[a:c] for x in takes[0]]
            size = [perform.swing(x, *here) for x in semis]
            if None not in size:
                usual = much * float(np.median(size))
                far = np.abs(np.array(size) - usual)
                if usual > 0.2:
                    still = [[max(0, 1 - w / (0.5 * usual)) for _, w in perform.swings(x, *here, perform.STEADY)]
                             for x in semis]
                    far += [0.5 * usual * sum(x) / max(1, len(x)) for x in still]
                    price += [12 * sum(x) for x in still]
                some = np.argsort(far)[: (len(far) + 1) // 2]
        k = some[price[some].argmin()]
        for y, x in zip(out, takes):
            y[a:c] = x[k, a:c]
    mend(ph, turn, out[1], out[2], word)
    return out


def holes(y: np.ndarray, ph: np.ndarray, loud: np.ndarray, least: float = 8.0) -> list[tuple[int, int, float]]:
    """Places inside vowels where the sound y drops out though nothing of the kind was asked for: from, to, by how many
    dB. A hundredth of a second of it is heard as a hiccup."""
    n = min(len(ph), len(y) // HOP)
    level = 10 * np.log10((y[: n * HOP].reshape(n, HOP).astype(float) ** 2).mean(1) + 1e-9) - loud[:n]
    out = []
    for a, c in _runs(np.isin(ph[:n], VOWEL) & (loud[:n] > -45)):
        if c - a < 14:
            continue
        x = level[a:c]
        lack = median_filter(x, min(41, (c - a) // 2 * 2 - 1), mode="nearest") - x
        for i, j in _runs(lack > least / 2):
            if i > 2 and j < c - a - 2 and lack[i:j].max() > least:
                out.append((a + i, a + j, float(lack[i:j].max())))
    return out


def places(held: np.ndarray, size: int = 1024, most: int = 4) -> np.ndarray:
    """The frames of a few windows with the most of `held` in them: one place does not show how a whole song goes."""
    starts = np.arange(0, len(held), size)
    much = np.array([held[a:a + size].sum() for a in starts])
    return np.concatenate([np.arange(a, min(a + size, len(held))) for a in np.sort(starts[np.argsort(-much)[:most]])])


def aim(answer: Callable[[float], float | None], wish: float, most: float = 2.0, rounds: int = 5) -> float:
    """What to tell the performer so that its vibrato gets as wide as wished: what it is told is not what it sings."""
    seen: dict[float, float] = {}
    told = min(wish, most)
    for _ in range(rounds):
        got = answer(told)
        if got is None:
            return told
        seen[told] = got
        if abs(got - wish) < 0.05 * wish + 0.02:
            break
        less, more = ([(t, g) for t, g in seen.items() if (g > wish) == side] for side in (False, True))
        if less and more:
            (a, u), (c, v) = max(less), min(more)
            told = a + (c - a) * float(np.clip((wish - u) / (v - u), 0.2, 0.8))
        else:
            told = min(most, told * float(np.clip(wish / max(0.05, got), 0.4, 2.5)))
        if told in seen:
            break
    return min(seen, key=lambda t: abs(seen[t] - wish))


class Singer:
    """The three models and the vocoder together. Without a graphics card a minute of music takes a quarter of an hour
    of processor time, spread over the cores."""

    def __init__(self, voice_name: str = "voice2", perform_name: str = "perf2", timing_name: str = "time2",
                 device: str = "cpu") -> None:
        self.dev = device
        self.voice, self.meta = voice.load(MODELS / f"{voice_name}.pt", device)
        # the cards of the singers it learnt from, if it goes by cards, see hue.py
        self.cards = hue.Palette.of_voice(self.meta) if self.voice.shape.hues else None
        self.perf, self.pmeta = perform.load(perform_name, device)
        self.habits = perform.SINGERS | self.pmeta.get("habits", {})
        self.timing, self.tsingers = timing.load(timing_name)
        self.voc = vocoder.load(device=device)
        self.ear: torch.nn.Module | None = None

    def who(self, net: torch.nn.Module, mix: dict[str, float]) -> torch.Tensor:
        """The vector of a singer, a mix or, if none is named, of nobody in particular."""
        table, names = net.ctx.singer.weight, (self.meta if net is self.voice else self.pmeta)["singers"]
        if not mix:
            return table[-1][None, None]
        w = sum(mix.values())
        return sum(table[names.index(k)] * v / w for k, v in mix.items())[None, None]

    def card(self, st: Style) -> hue.Flat | None:
        """The colour that a voice is told which goes by cards: the singers' own, from there on the way to st.colour, as
        far as its amount says, and what is turned by hand. None if nobody is named and nothing is asked for."""
        own, c = self.cards.mixed(st.voice) if st.voice else None, st.colour
        if c and c.measured and c.amount:
            goal = replace(c, amount=1.0, hand={})
            own = (own or hue.anybody()).towards(hue.flat(goal, hue.bodies([goal])[0]), c.amount)
        return (own or hue.anybody()).turned(c.hand) if c and c.hand else own

    def unknown(self, st: Style) -> str:
        """The first name in it that the voice does not know."""
        return next((k for k in (*st.voice, whose(st), st.accent) if k and k not in self.meta["singers"]), "")

    def frames(self, rec: dict, lang: str, st: Style) -> dict[str, torch.Tensor]:
        lab = label_frames(rec, rec["n"])
        # deep inside a long note the ends are out of sight: in the recordings, whatever is labelled as
        # one note of six seconds is mostly several, and the models have learnt to wander there
        b = {k: torch.from_numpy(np.asarray(v).astype(np.float32 if k in ("since", "until") else np.int64))[None].to(
            self.dev) for k, v in lab.items() if k != "ok"}
        b |= {k: b[k].clamp(max=SIGHT) for k in ("since", "until", "n_since", "n_until")}
        b["clear"] = torch.where(torch.isin(b["ph"], torch.tensor(VOWEL + REST, device=self.dev)), 0,
                                 plainness(st.diction))
        if st.closed and "closes" in rec:
            b["closes"] = torch.tensor(rec["closes"], device=self.dev)[rows(rec, rec["n"])][None]
        one = torch.ones(1, rec["n"], dtype=torch.long, device=self.dev)
        return b | dict(lang=one * LANGS.index(lang), bel=one * st.bel) | moved(b["ph"], st.say)

    @torch.inference_mode()
    def performance(self, song: Song, rec: dict, st: Style, steps: int = 20, like: Example | None = None,
                    hand: Hand | None = None) -> dict[str, torch.Tensor]:
        """Adds pitch, loudness and breath noise to the frames. hand: what is asked of single notes."""
        b = self.frames(rec, song.lang, st)
        n = rec["n"]
        manner, own = whose(st), np.full(len(traits.TRAITS), np.nan)
        said, more, name = own.copy(), self.facts(rec, song, st), manner in self.pmeta["singers"]
        if isinstance(st.manner, dict):  # then the numbers say it all
            if self.perf.traits is None:
                raise ValueError("this performer knows singers by name only; train one with vox.perform for numbers")
            (own, said), name = traits.by_hand(st.manner, self.pmeta["traits"]), False
        b["who"] = self.who(self.perf, {manner: 1.0} if name else {})
        shown: list[dict | None] = [None]
        if like and not manner:  # half of the takes after one part of the example, half after another
            shown = [like.frames(u, v, self.dev) for u, v in like.pieces(2)]
            for x in shown:  # the example may be tuned higher or lower than the piece
                x["f0"] = x["f0"] * 2 ** (-like.tuning / 12)
                x["who"] = b["who"]
            b["bel"] = torch.full_like(b["bel"], 2)
            own = traits.of_example(like)
        if hand and hand.habit:
            own = traits.of_habit(hand.habit, own, np.array(self.pmeta.get("traits", {}).get(manner, own)))
        true = min(1.0, st.tune / 0.75)
        note = b["note"][0].cpu().numpy()
        first = np.flatnonzero(np.r_[True, (b["n_since"][0].cpu().numpy()[1:] == 0)])
        which = np.repeat(np.arange(len(first)), np.diff(np.append(first, n)))
        wave = st.vibrato
        if wave is None and np.isfinite(said[0]):
            wave = st.manner["vibrato width"] / 100
        if wave is None:
            wave = like.swing() if shown[0] else self.habits.get(manner, [None])[-1]
        said[0] = np.nan
        # what somebody wants of the manner, not the usual wishes; `aim` sees to the width, `wished` to "beside"
        asked = np.isfinite(said) | np.isfinite(own) & [k not in ("vibrato width", "beside") for k in traits.TRAITS]

        def wishes(own: np.ndarray) -> dict[str, torch.Tensor]:
            return self.manner(np.where(np.isfinite(said), said, traits.wished(own, true)), asked, n)

        zeros = torch.zeros(1, n, device=self.dev)
        marked = st.tech >= 0 or bool((b["tech"].long() & ~GLISSANDO).any())  # said for all of it, or for single notes
        flags = dict(know_tech=torch.full((1,), float(marked and shown[0] is None), device=self.dev))
        # in the recordings only longer notes have a width of vibrato (perform.summarise), it is hardly ever above 1.6,
        # and it varies from note to note by a third; the performer adds a part of that itself
        long, most = np.diff(np.append(first, n)) >= perform.STEADY, 1.6 if st.vibrato is None else 2.0
        vary = np.exp(0.28 * np.random.default_rng(st.seed).normal(size=len(first)))

        def told(x: float | None) -> torch.Tensor:
            row = np.where(long, -1.0 if x is None else np.minimum(most, x * vary), -1.0)[which]
            return torch.from_numpy(row.astype(np.float32))[None].to(self.dev)

        plan_ = dict(n_loud=zeros, n_vib=zeros - 1, know_level=torch.zeros(1, device=self.dev),
                     know_vib=torch.ones(1, device=self.dev)) | wishes(own)

        def ask(x: float | None) -> None:
            """For a vibrato of this width. A performer that knows what a manner is, chooses the notes itself."""
            if self.perf.traits is not None and x is not None:
                plan_.update(wishes(np.r_[traits.width(x), own[1:]]))
            if self.perf.traits is None or not x:
                plan_["n_vib"] = told(x)

        def sung(takes: int = st.takes, part: torch.Tensor | slice = slice(None)) -> list[np.ndarray]:
            score = {k: v[:, part] if v.ndim > 1 and v.shape[1] == n else v
                     for k, v in (b | more | plan_ | flags).items()}
            with torch.autocast(torch.device(self.dev).type, torch.bfloat16, enabled=self.dev != "cpu"):
                xs = [self.perf.sing(score, steps=steps, seed=st.seed + 50 * k, heat=st.life, example=ex,
                                     takes=-(-takes // len(shown))) for k, ex in enumerate(shown)]
            return [torch.cat(y).float().cpu().numpy().astype(float) for y in zip(*xs)]

        on, vowel = note > 0, np.isin(b["ph"][0].cpu().numpy(), VOWEL)
        if wave:
            held = vowel & on & long[which]
            at = places(held)
            part = torch.from_numpy(at).to(self.dev)
            here = held[at], note[at], b["n_since"][0].cpu().numpy()[at]

            def swing(x: float) -> float | None:
                ask(x)
                got = [perform.swing(_smooth(y, here[1]), *here, perform.STEADY) for y in sung(4, part)[0]]
                return None if None in got else float(np.median(got))

            ask(aim(swing, wave, most))
        else:
            ask(wave)
        off, loud, noise = sung()
        level = np.zeros(n)
        for y in song.syllables:
            level[max(0, int((y.notes[0][0] + rec["lead"] - 0.25) * FPS)):] = y.level
        words = bool(st.accents and song.words)
        # what is said of a note is said of the written one: of every syllable, also where a word stays on one pitch
        row = hand.row if hand else chain.links(rec, rec["starts"], rec["codas"])
        begins, owner = chain.stretches(row, first)
        some = begins if words else first
        each = np.repeat(np.arange(len(some)), np.diff(np.append(some, n)))
        climb, lift = np.zeros(len(some)), np.zeros(len(some))
        if st.climb and on.any():
            climb = st.climb * np.where(note[some] > 0, note[some] - np.median(note[first][note[first] > 0]), 0)
        if words:
            heavy = declaim.accents(song, st.accents, st.stress)
            lift = np.repeat(heavy, [len(y.notes) for y in song.syllables])[owner]
        if np.abs(level).max() > 0.5 or words or climb.any():  # again, with what is asked laid over the singer's own
            goal, lv = np.zeros(len(some)), loud.mean(0)
            for k in range(len(some)):
                q = (each == k) & on
                if q.any():
                    goal[k] = lv[q].mean() + level[q].mean() + lift[k] + climb[k]
            plan_ |= dict(n_loud=torch.from_numpy(goal[each].astype(np.float32))[None].to(self.dev),
                          know_level=torch.ones(1, device=self.dev))
            off, loud, noise = sung()
        word = np.repeat(rec["word"], np.diff(np.round(np.append(rec["t0"], n / FPS) * FPS).astype(int)))
        off, loud, noise = best(b["ph"][0].cpu().numpy(), first, (off, loud, noise), note, wave, word)
        if words or climb.any():  # what is asked of a note it gets, the shape inside it stays
            far = 9 + np.abs(climb)
            miss = [goal[k] - loud[q].mean() if (q := (each == k) & on).any() else 0.0 for k in range(len(some))]
            miss = _blur(np.clip(miss, -far, far)[each] * on, 2.5, 8)
            loud, noise = loud + miss, noise + miss
        off = _steady(_smooth(off, note), first, note, st.tune, widest=max(0.8, st.vibrato or 0))
        off = _true(off, vowel, note)
        how, ways = school.of(st.school), declaim.ways(song, st.stress) if st.approach else {}
        hum = np.isin(b["ph"][0].cpu().numpy(), MURMUR)
        off, loud, noise = school.lines(off, loud, noise, note, begins, vowel, hum,
                                        hand.schools(begins, how) if hand else [how] * len(begins), st.seed,
                                        {i: ways[k] for i, k in enumerate(owner) if k in ways})
        sound, spans = b["ph"][0].cpu().numpy(), [(round(x.at * FPS), min(n, round(x.end * FPS)))
                                                  for x in row if x.end is not None]
        lift = declaim.detached(sound, vowel, note, begins, st.detach)
        lift = lift + declaim.stayed(loud, vowel, spans, st.stay)
        loud, noise = loud + lift, noise + lift
        off = off + unison.beside(first, n, st.apart, st.seed)
        f0 = np.where(note > 0, 440 * 2 ** ((note + off - 69) / 12), 0).astype(np.float32)
        ph = b["ph"][0].cpu().numpy()
        loud = np.where(ph == phones.ID[phones.SIL], np.minimum(loud, -58), loud)
        air = ph == phones.ID[phones.BREATH]  # some labels call a sung sound a breath; a breath is only noise
        loud = np.where(air, np.minimum(loud, np.median(loud[on]) - 18), loud)
        noise = np.where(air, np.maximum(noise, loud - 1), np.minimum(noise, loud))
        how, signs = ornament.style(st.ornaments, song.lang), [x for y in song.syllables for x in y.signs]
        trims = row, hand.ornaments(how, signs, st.seed) if hand else ornament.asked(
            [x.midi for x in row], signs, None, how, seed=st.seed)
        return b | self.told(song.lang, b, f0, loud, noise, hand, trims, st.seed, st.above) | flags

    def facts(self, rec: dict, song: Song, st: Style) -> dict[str, torch.Tensor]:
        """What a performer is told that has learnt from the notes as they were sung: where they really begin and end,
        and which syllables carry the words."""
        out = {}
        if self.perf.shape.line:
            lab = label_frames(rec, rec["n"])
            out = {k: np.minimum(lab[k], FAR).astype(np.float32) for k in ("since", "until", "n_since", "n_until")}
        if self.perf.stress is not None:
            out["stress"] = perform.carried(rec, song.words, song.lang, st.stress)[rows(rec, rec["n"])]
        return {k: torch.from_numpy(v)[None].to(self.dev) for k, v in out.items()}

    def manner(self, x: np.ndarray, asked: np.ndarray, n: int) -> dict[str, torch.Tensor]:
        """The numbers of traits.TRAITS for n frames, as a performer is told them; nan is left to it. asked: which of
        them count for more, see Performer.sing."""
        if self.perf.traits is None:
            return {}
        y, more = (torch.from_numpy(v).to(self.dev).expand(1, n, -1) for v in (x.astype(np.float32), asked))
        return dict(traits=y.nan_to_num(), know_traits=y.isfinite(), asked=more)

    def told(self, lang: str, b: dict[str, torch.Tensor], f0: np.ndarray, loud: np.ndarray, noise: np.ndarray,
             hand: Hand | None = None, trims: tuple[list[chain.Link], list[dict]] | None = None, seed: int = 0,
             above: float = 0.0) -> dict[str, torch.Tensor]:
        """What the voice is told of a performance, and what a take says of it. trims: the notes with the ornament of
        each, which goes over everything else. above: cents, of which a take knows nothing."""
        ph, more = b["ph"][0].cpu().numpy(), {}
        if hand:
            f0, loud, noise = hand.lay(ph, f0, loud, noise)
            f0, more = f0.astype(np.float32), {k: torch.from_numpy(v)[None].to(self.dev) for k, v in hand.also(
                ph, *(b[k][0].cpu().numpy() if k in b else None for k in ("clear", "to", "much"))).items()}
        if trims and any(trims[1]):
            f0, loud, noise = ornament.lay(*trims, f0, loud, noise, seed)
            f0 = f0.astype(np.float32)
        if above:
            f0 = (f0 * 2 ** (above / 1200)).astype(np.float32)

        def t(x: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.asarray(x, np.float32))[None].to(self.dev)

        # the level is the performer's inside the vowels; how a consonant sounds the voice knows better
        core = np.isin(ph, VOWEL) & (b["since"][0].cpu().numpy() >= 2) & (b["until"][0].cpu().numpy() > 2)
        hum = np.full(len(ph), -99.0)
        if lang in (*HUMMED, "de"):
            f0 = fill(f0)
            hum = _hum(ph, f0, loud, noise, lang in HUMMED)
            core |= np.isin(ph, VOICED) & (hum > -90)
        return more | dict(hum=t(hum), f0=t(fill(f0)), loud=t(loud), noise=t(noise), know_loud=t(core),
                           know_noise=t(core))

    @torch.inference_mode()
    def sound(self, b: dict[str, torch.Tensor], st: Style, steps: int = 8, like: Example | None = None,
              whole: tint.Whole | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Waveform and mel of a performance. The mel is without st.colour, which is laid over it at the very end: so
        what is sung again is painted into what the voice made. whole: the rendering of which this is a part."""
        card = self.card(tone.apart(st)[0]) if self.voice.shape.hues else None
        seen = tint.frames(b) if st.colour or card else {}
        if st.colour:
            b = b | dict(noise=torch.from_numpy(tint.breathe(st.colour, seen, whole)).float()[None].to(self.dev))
        ph, f0, hum, loud = (b[k][0].cpu().numpy() for k in ("ph", "f0", "hum", "loud"))
        english, french = (int(b["lang"][0, 0]) == LANGS.index(k) for k in ("en", "fr"))
        ask, way = b["breath"][0].cpu().numpy() if "breath" in b else None, lean(b)
        aim = tuple(b[k][0].cpu().numpy() for k in ("to", "much")) if "to" in b else ()
        meant = say.heard(ph, *aim) if aim else ph
        note = b["note"][0].cpu().numpy()
        old = (b["known"], b["heard"]) if "known" in b else None  # a rendering of which only a part is sung again
        closes = b["closes"][0].cpu().numpy() if "closes" in b else np.zeros(len(ph), int)
        b = {k: v for k, v in b.items() if k not in ("who", "hum", "to", "much", "breath", "closes")}
        b |= way | dict(
            who=self.who(self.voice, {st.accent: 1.0} if st.accent else st.voice),
            shift=torch.full((1,), st.body, device=self.dev))
        if st.accent:
            b["timbre"] = self.who(self.voice, st.voice)
        fit = st.fit
        if card and fit and self.voice.shape.wash:  # its colours lie beside the network, so they are moved apart there
            card, fit = hue.anybody().towards(card, 1 + fit), 0.0
        if self.voice.shape.hues:
            if card:
                b |= {k: v.to(self.dev) for k, v in hue.asks(card, seen, st.body).items()}
            if not st.voice:
                b["shift"] = torch.zeros(1, device=self.dev)  # the card says it, where no name does
        shown = []
        for u, v in like.pieces() if like else []:
            x = like.frames(u, v, self.dev)
            shown.append(x | dict(who=self.who(self.voice, {}).expand(1, v - u, -1)))
        if shown and not st.voice:
            # nor is the language said: it stands for the two or three singers who sang it, and sounds like them
            b |= dict(who=b["who"].expand(1, b["ph"].shape[1], -1), bel=torch.full_like(b["bel"], 2),
                      lang=torch.full_like(b["lang"], len(LANGS)), know_tech=torch.zeros(1, device=self.dev))
            shown = [x | dict(lang=torch.full_like(x["lang"], len(LANGS))) for x in shown]
            # a colour that is told is that of a dry voice, not of what an old recording made of it
            b["air"] = torch.full((1,), int(not st.clean and not card), device=self.dev)
            if fit:  # where nobody sings it would only make the recording's noise louder, off a disc by 5 to 9 dB
                there = _blur(1.0 - np.isin(ph, EMPTY), 1.6, 3).astype(np.float32)
                fit = fit * torch.from_numpy(there)[None].to(self.dev)

        def paint(b: dict[str, torch.Tensor], seed: int, push: float | None = None) -> torch.Tensor:
            m = self.voice.paint(b, steps=steps, seed=seed, push=push or st.push, examples=shown,
                                 size=640 if shown else 768, fit=fit)
            if aim:
                more = say.bend(m[0].float().cpu().numpy(), f0, note, *aim) / 8.686
                m = m + torch.from_numpy(more.astype(np.float32))[None].to(m)
            m = _draw(m, ph, f0, hum)
            if st.diction is not None and (st.clean or not shown):  # an old record may have no treble to raise
                m = _sharpen(m, ph, loud, st.diction)
            if st.closed:
                m = _rolled(_aside(m, ph, closes, st.closed), ph, closes, min(1.0, st.closed))
            return m if old is None else torch.where(old[0][..., None] > 0, old[1], m)

        ms = [paint(b, st.seed + 100 * k) for k in range(st.tries)]
        m = ms[0]
        if st.tries > 1:
            if self.ear is None:
                self.ear = ear.load(self.dev)
            heard = [(x, self.voc.long(x, b["f0"])[0].float().cpu().numpy()) for x in ms]
            m, _ = diction.clearest(self.ear, heard, meant, b["note"][0].cpu().numpy() > 0)
            if st.again:
                m = self.again(b, ms, m, lambda b, k, push: paint(b, st.seed + 1000 + k, push), st.again, english,
                               plainness(st.diction) or 255, meant)
        y = self.voc.long(m, b["f0"])[0].float().cpu().numpy()
        y = (y - buzz(y.astype(float))).astype(np.float32)
        if card or st.colour:
            y = tint.sifted(y, self.over(m, seen, st, card, whole))
        if french:  # these voices have no r of the tongue
            y = say.touched(y, ph)
        return y * _hush(ph, len(y), _breaths(ph, y, st.seed, ask)), m[0].float().cpu().numpy()

    @staticmethod
    def over(m: torch.Tensor, f: tint.Frames, st: Style, card: hue.Flat | None = None,
             whole: tint.Whole | None = None) -> np.ndarray:
        """(T, 128) dB: all that is laid over a picture at the very end, what it lacks of the colour, then of the tone,
        and on top of a tone what is turned by hand. card: what the voice was told, if it goes by cards."""
        st, hand = tone.apart(st)

        def lacks(m: np.ndarray, f: tint.Frames, whole: tint.Whole | None = None) -> np.ndarray:
            if card:  # it is painted in already, but for a rest
                return hue.lacking(hue.shade(card, f, st.body), m, f, whole)
            return tint.gain(st.colour, m, f, whole)

        x = m[0].float().cpu().numpy()
        more = lacks(x, f, whole)
        if st.colour and st.colour.tone:
            big, g = whole or (x, f)
            big = big + (lacks(big, g) if whole else more) / 8.686
            dials = tone.found(st.colour.tone, big, g, st.voice, st.seed)
            more = more + tone.laid(dials, x + more / 8.686, f)
            more = more + tint.gain(hand, x + more / 8.686, f, (big, g))
        return more

    def again(self, b: dict[str, torch.Tensor], ms: list[torch.Tensor], m: torch.Tensor,
              paint: Callable[..., torch.Tensor], tries: int = 6, english: bool = False, usual: int = 1,
              meant: np.ndarray | None = None) -> torch.Tensor:
        """The picture m with the places sung again, into what is there, that did not come off: consonants that the ear
        hardly knows, vowels that are not as in the other renderings ms or are taken for another vowel, and vowels that
        break off for a moment. english: every other time its vowels are tried as a classical singer holds them.
        usual: how plain the consonants are to be; where a take asks for weaker ones they are left alone. meant: the
        sounds as they should be heard, if some are to be sung as others.

        Singers have weak consonants too, one in three by this measure, and are misheard as often as this voice. But
        here a k may have lost its burst, or an open vowel come out closed, and one such place in a minute is what a
        listener remembers."""
        ph, voiced, n = b["ph"][0].cpu().numpy(), b["note"][0].cpu().numpy() > 0, m.shape[1]
        ph = ph if meant is None else meant
        open_ = b["known"][0].cpu().numpy() == 0 if "known" in b else np.ones(n, bool)  # the rest stays as it was
        m, alike = m.clone(), diction.ALIKE if english else None
        weaker = (b["clear"] > 0) & (b["clear"] < usual)

        def plain(y: torch.Tensor, lo: int, a: int, c: int) -> float:
            """How plain the consonants from a to c and their neighbours are in y, which begins at frame lo."""
            hi = min(n, lo + len(y) // HOP)
            got = diction.heard(self.ear, y, voiced[lo:hi], ph[lo:hi])
            return sum(min(r, 50) for i, _, r, _ in got
                       if r == r and ph[lo + i] not in VOWEL + REST and a - 12 <= lo + i < c + 12)

        def redo(spots: list[tuple[int, int]], size: int, push: float | None,
                 choose: Callable[[int, torch.Tensor, torch.Tensor, int, np.ndarray], int],
                 other: bool = False) -> None:
            part = b | dict(known=torch.ones(1, n, device=m.device), heard=m.clone(),
                            clear=torch.where((b["clear"] > 0) & ~weaker, 255, b["clear"]))
            for a, c in spots:
                part["known"][:, a:c] = 0
            ways = [part, hold(part, spots)] if other else [part]
            xs = torch.cat([paint(ways[k % len(ways)], k, push if k >= tries / 2 else None) for k in range(tries)])
            size, now = min(n, size), self.voc.long(m, b["f0"]).float()
            f0, sine = b["f0"].expand(tries + 1, -1), self.voc.source(b["f0"]).expand(tries + 1, -1, -1)
            for i, (a, c) in enumerate(spots):
                lo = max(0, min((a + c - size) // 2, n - size))
                x = m.repeat(tries + 1, 1, 1)  # the first is what there is
                x[1:, a:c] = xs[:, a:c]
                u, v = max(lo, a - EDGE), min(lo + size, c + EDGE)  # elsewhere all of them sound the same
                ys = now[:, lo * HOP:(lo + size) * HOP].repeat(tries + 1, 1)
                ys[:, (u - lo) * HOP:(v - lo) * HOP] = self.voc.part(x, f0, sine, u, v).float()
                k = choose(i, x[:, lo:lo + size], ys, lo, np.array([plain(y, lo, a, c) for y in ys]))
                m[:, a:c] = x[k, a:c]
                now[:, u * HOP:v * HOP] = ys[k, (u - lo) * HOP:(v - lo) * HOP]

        y = self.voc.long(m, b["f0"])[0].float()
        weak = [i + a for i, j in diction.phrases(ph) for a, _, r, _ in diction.heard(
            self.ear, y[i * HOP:j * HOP], voiced[i:j], ph[i:j]) if r < diction.WEAK and ph[i + a] not in VOWEL + REST]
        spots = [(max(0, a - 3), min(n, c + 4)) for a, c in _runs(~np.isin(ph, VOWEL + REST))
                 if any(a <= k < c for k in weak) and not weaker[0, a:c].any() and open_[a:c].any()]

        def plainest(i: int, x: torch.Tensor, ys: torch.Tensor, lo: int, clear: np.ndarray) -> int:
            """A consonant that is plainer, but not by hitting harder than it does in the other renderings."""
            a, c = spots[i]
            usual = torch.cat([diction.burst(y, a, c) for y in ms]).median()
            hard = (diction.burst(x, a - lo, c - lo) - usual - 3).clamp(min=0).cpu().numpy()
            much = clear - 5 * hard
            return int(much.argmax()) if much.max() > much[0] + 8 else 0

        if spots:  # asked for more plainly, half of the times with emphasis
            redo(spots, 256, 2.2, plainest)
            y = self.voc.long(m, b["f0"])[0].float()
        them = {(a, c): torch.cat([diction.colour(x, a, c) for x in ms])
                for a, c in diction.vowels(ph) if len(ms) > 2 and c - a < 300}
        far = {k for k, x in them.items() if diction.astray(diction.colour(m, *k), x) > diction.STRANGE}
        wrong = {(i + a, i + c) for i, j in diction.phrases(ph) for a, c, gap, _ in diction.mistaken(
            self.ear, y[i * HOP:j * HOP], voiced[i:j], ph[i:j], alike=alike) if gap > diction.TAKEN and c - a < 300}
        held = sorted((a, c) for a, c in far | wrong if open_[a:c].any())

        def truest(i: int, x: torch.Tensor, ys: torch.Tensor, lo: int, clear: np.ndarray) -> int:
            """A vowel that is heard as itself, or at least one as in the other renderings."""
            a, c = held[i]
            hurt = clear < clear[0] - 8
            if held[i] in wrong:
                gap = np.array([next((g for u, _, g, _ in diction.mistaken(
                    self.ear, y, voiced[lo:lo + x.shape[1]], ph[lo:lo + x.shape[1]], alike=alike) if lo + u == a), 9.0)
                    for y in ys])
                right = np.flatnonzero((gap < 0) & ~hurt)
                gap[hurt] = 9
                return int(right[0]) if len(right) else int(gap.argmin()) if gap.min() < gap[0] - 0.3 else 0
            now = diction.colour(x, a - lo, c - lo)
            off = diction.astray(now, torch.cat((them[held[i]], now[1:])))
            off[hurt] = 99
            return int(off.argmin()) if off.min() < 0.7 * off[0] else 0

        if held:
            redo(held, 384, None, truest, english)
        loud = b["loud"][0].cpu().numpy()
        torn = [(a, c) for a, c, _ in holes(self.voc.long(m, b["f0"])[0].float().cpu().numpy(), ph, loud)
                if open_[a:c].any()]

        def whole(i: int, x: torch.Tensor, ys: torch.Tensor, lo: int, clear: np.ndarray) -> int:
            """The rendering that goes on through the place where the others stop."""
            a, c = torn[i]
            gap = [max((d for u, v, d in holes(y, ph[lo:lo + x.shape[1]], loud[lo:lo + x.shape[1]], 2.0)
                        if u + lo < c + 6 and v + lo > a - 6), default=0.0) for y in ys.cpu().numpy()]
            gap = np.array(gap) + 9 * (clear < clear[0] - 8)
            return int(gap.argmin()) if gap.min() < gap[0] - 3 else 0

        if torn:
            redo([(max(0, a - 6), min(n, c + 6)) for a, c in torn], 256, None, whole)
        return m

    def sing(self, song: Song | None, st: Style, lead: float = 0.8, tail: float = 1.2, steps: int = 8,
             like: Example | None = None, take: Take | None = None, habit: Habit | None = None,
             tell: bool = False) -> tuple[np.ndarray, dict]:
        """The sound, and for every frame what was meant: ph, word, note, f0, loud ...

        take: what is asked of single notes, see take.py; without a song it has to have all notes, words and times.
        habit: a manner, see manner.py. With one of them, or with tell, "take" in the second result is the full
        description of what was sung, and "kept" what edit.again needs to change it."""
        hand = Hand(take or Take(), [], habit=habit, seed=st.seed) if take or habit or tell else None
        beats = None if song is None else [(a + lead, b + lead) for x in song.syllables
                                           for (a, _), b in zip(x.notes, [*(t for t, _ in x.notes[1:]), x.end])]
        if song is None:
            song, cuts, lead = *fold(as_song(take)), 0.0
        else:
            song = respell(song, take, st.say)
            song = rubato.free(song, st.rubato, st.seed, st.against, st.words, st.stress)
            song, cuts = fold(unison.loose(song, st.loose, st.seed))
        rec = plan(song, self.timing, self.tsingers, st, lead, tail)
        rec["lead"] = lead
        if hand:
            rec, song = hand.take_up(rec, song, cuts, beats)
            cuts = hand.cuts
        b = self.performance(song, rec, st, like=like, hand=hand)
        y, m = self.sound(b, st, steps, like)
        f = {k: v[0].cpu().numpy() for k, v in b.items() if v.ndim > 1 and v.shape[1] == rec["n"]}
        kept = {}
        if hand:
            from .edit import Kept
            full = hand.full(song.lang, len(y) / SR + sum(n for _, n in cuts) / FPS)
            kept = dict(take=full, kept=Kept(
                song.lang, lead, cuts, hand.gone, hand.row, hand.said, full, hand.usual, rec, hand.laid_down,
                {k: v for k, v in f.items() if v.ndim == 1} | dict(know_tech=b["know_tech"].cpu().numpy()), m, y, st,
                dict(like=None) if like else {}))
        y, f = self.unfold(y, f, rec, cuts, lead)
        return y, f | kept

    @staticmethod
    def unfold(y: np.ndarray, f: dict, rec: dict, cuts: list[tuple[float, int]], lead: float
               ) -> tuple[np.ndarray, dict]:
        """Sound and frames with the word of every frame, and with the long rests that were left out."""
        at = np.round(np.append(rec["t0"], rec["n"] / FPS) * FPS).astype(int)
        f = f | dict(word=np.repeat(rec["word"], np.diff(at)))
        idle = dict(ph=phones.ID[phones.SIL], word=-1, loud=-60, noise=-60)
        for t, n in reversed(cuts):  # give the long rests back
            i = round((t + lead) * FPS)
            y = np.insert(y, i * HOP, np.zeros(n * HOP, y.dtype))
            f = {k: np.insert(v, i, np.full(n, idle.get(k, 0), v.dtype)) for k, v in f.items()}
        return y, f


__all__ = ["Singer", "Style", "plan", "SR", "HOP"]

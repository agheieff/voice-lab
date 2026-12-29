"""What a score says of its tempo when nobody has said anything: how fast a section goes, and what is a recitative.

The beginning of a tempo plan for untouched scores. Nothing uses it yet but the test of the second half (like_time.py),
where it is what one would expect without having heard the performance. The numbers come from recordings of Atys,
Winterreise and The Mikado. In pieces that they were not read from the tempo is off by 21 % in the middle; performers
of the same piece differ by 6 %, and a fixed 90 is off by 37 %.
"""

from __future__ import annotations

import re

import numpy as np

from . import phrases

KINDS = ("early", "lied", "operetta")
# all: quarters a minute of an uneventful piece; the others: by how much faster, in %, for each fact of `facts`
PACE = {"all": 111.0, "short": 18.5, "usual": 12.8, "chords": 24.8, "three": 5.3, "eighths": 3.0, "half": -2.3,
        "three_two": 17.9, "word": 48.4, "unit": 17.3, "recit": -7.5, "choir": 2.8, "dance": 3.5, "early": 12.3,
        "lied": -13.1, "operetta": 2.4}
LEAST, MOST = 40.0, 250.0  # quarters a minute
SHORT = 0.11  # seconds of the shortest notes, one in ten: faster than that nobody sings
WORDS = [(-2.0, r"\bgrave\b|\blargo\b|\badagio\b|\blento\b|sehr langsam|tr[eè]s lent"),
         (-1.2, r"larghetto|langsam|\blent\b|\bslow"), (-0.6, r"andante|\baffettuoso\b|ruhig"),
         (0.0, r"moderato|m[äa](ß|ss)ig|mod[ée]r[ée]|commodo|andantino|maestoso"),
         (0.4, r"allegretto|\bgay\b|gaiement|bewegt|grazioso"),
         (1.0, r"allegro|geschwind|schnell|anim[ée]|con brio|agitato|furios|\bvite\b|lively|quick|marziale"),
         (1.5, r"vivace|presto|\bviv[oa]\b|tr[eè]s vite|sehr (schnell|geschwind)|galop")]


def word(mark: str | None) -> float | None:
    """What a tempo word says, from -2, very slow, to 1.5, very fast; None if it says nothing."""
    text = (mark or "").lower()
    said = [v for v, w in WORDS if re.search(w, text)]
    if not said:
        return None
    v = said[0] if said[0] <= -1.2 and "sehr" in text else float(np.mean(said))
    if re.search(r"non tropp|nicht zu|etwas|poco|moderato|ziemlich|pas trop|commodo", text):
        v -= 0.4 * np.sign(v)
    return float(v)


def kind(year: int | None, lang: str = "", parts: int = 2) -> str:
    """early before 1760; a song with a piano after that; everything else with an orchestra."""
    if year and year < 1760:
        return "early"
    return "lied" if parts <= 2 else "operetta"


def facts(notes: list[dict], bars: list[tuple], mark: str | None = None, of: str = "", what: str = "",
          chords: float | None = None) -> dict[str, float]:
    """What of a section says how fast it goes. notes: its melody; bars: with metre and, if known, the sign as printed;
    of: one of KINDS; what: recit, choir, dance or ""; chords: how often in a quarter the players begin a note."""
    d = np.array([x["dur"] for x in notes if x["dur"] > 0], float)
    if len(d) < 4:
        d = np.ones(4)
    metre, sign = bars[0][2], str(bars[0][3] if len(bars[0]) > 3 else bars[0][2])
    top, low = (int(x) for x in metre.split("/"))
    half = sign in ("2", "C|", "¢") or (top, low) == (2, 2)
    return dict(short=float(np.log2(np.percentile(d, 20))), usual=float(np.log2(np.median(d))),
                chords=float(np.log2(max(0.25, chords))) if chords else 0.0, three=float(top % 3 == 0 and low == 4),
                eighths=float(low == 8), half=float(half), three_two=float((top, low) == (3, 2)),
                word=word(mark) or 0.0, unit=float(np.log2(phrases.beat(metre))),
                **{w: float(what == w) for w in ("recit", "choir", "dance")}, **{k: float(of == k) for k in KINDS})


def tempo(f: dict[str, float], notes: list[dict] = (), pace: dict[str, float] | None = None) -> float:
    """Quarters a minute."""
    pace = pace or PACE
    v = pace["all"] * np.exp(sum(np.log1p(pace[k] / 100) * x for k, x in f.items()))
    d = [n["dur"] for n in notes if n["dur"] > 0]
    if len(d) > 9:
        v = min(v, 60 * float(np.percentile(d, 10)) / SHORT)
    return float(np.clip(v, LEAST, MOST))


def spoken(bars: list[tuple], sung: list[dict], others: list[float], new: set[float] = frozenset(),
           several: list[tuple[float, float]] = ()) -> list[tuple[float, float]]:
    """Which bars are a recitative: few chords under many syllables, one singer alone, hardly a run.

    sung: the notes of the singer (q, dur; lyric where a syllable begins); others: where the players begin a note;
    new: where something new may begin, as at a double bar; several: where others sing too. In Atys there are 0.34 of
    their notes for each syllable in recitatives and 0.85 elsewhere, and that is weighed bar by bar."""
    at = np.array(sorted({round(float(q), 3) for q in others}))
    say = np.array([n["q"] for n in sung if n.get("lyric")])
    run = np.array([n["q"] for n in sung if not n.get("lyric") and not n.get("tie")])
    first = np.array([b[0] for b in bars])
    likes = np.zeros(len(bars))
    for k, (q, n, *_) in enumerate(bars):
        inside = [int(((x >= q - 1e-3) & (x < q + n - 1e-3)).sum()) for x in (at, say, run)]
        likes[k] = 0.6 * (0.51 * inside[1] - 0.92 * inside[0]) - 0.5 * inside[2] if inside[1] else -0.15 * inside[0]
        likes[k] -= 3.0 * any(a < q + n - 1e-3 and b > q + 1e-3 for a, b in several)
        likes[k] += 0.4 * (k > 0 and bars[k][2] != bars[k - 1][2])  # the metre changes with the words
    # the likeliest way through: each bar one or the other, and a price for going over
    best, back = np.array([0.0, -1.0]), []
    for k, v in enumerate(likes):
        price = 2.0 if any(abs(first[k] - q) < 1e-3 for q in new) else 5.0
        came = np.array([[0.0, -price], [-price, 0.0]]) + best
        back.append(came.argmax(1))
        best = came.max(1) + np.array([0.0, v])
    state, out = int(best.argmax()), []
    for k in range(len(bars) - 1, -1, -1):
        out.append(state)
        state = int(back[k][state])
    out.reverse()
    rows: list[tuple[float, float]] = []
    for (q, n, *_), yes in zip(bars, out):
        if yes:
            rows = [*rows[:-1], (rows[-1][0], q + n)] if rows and abs(rows[-1][1] - q) < 1e-3 else [*rows, (q, q + n)]
    return [(float(a), float(b)) for a, b in rows if ((say >= a) & (say < b)).sum() >= 8]

"""The section "time" of like.json: how fast, how free, where it gives, how the voice lies against it. See like.py."""

from __future__ import annotations

import numpy as np

from . import declaim, plan, score, stress, tempo_score
from .like import Case

NUMBERS = {
    "tempo": ("quarters a minute", "ratio"),
    "uneven": ("%", "plain"),  # bars longer and shorter than their neighbours: the spread of the tempo from bar to bar
    "phrase end": ("%", "plain"),  # by how much the last beat of a phrase is longer than its others
    "long": ("%", "plain"),  # by how much a beat is longer on which a long note begins
    "words": ("times", "plain"),  # how much of what declaim.py says of the syllables: 1 is usual
    "written": ("power", "plain"),  # how much of its written length a syllable keeps beside its neighbours
    "free": ("ms", "plain"),  # how far the voice is from the beat, its own habit of being early or late taken off
    "late": ("ms", "plain"),  # that habit: + the vowels come after the beat
}
RESULTS = {"beats": "%", "after 10 s": "s", "syllables": "%"}
# there is little to win by the others, see SECOND.md: longer beats under long notes, for one, differ by 4 % from one
# recording to another, and thirty seconds tell them within 9
USED = ("tempo", "late")
USUAL = {"late": 0.0}
DIFFER = {"late": 60.0}
RUBATO = 0.5  # what stage.py gives a soloist, and in which rubato.VOICE is counted
SURE = 0.8


def line(c: Case) -> list[dict]:
    """The melody: as it is given, or who sings first, and else the highest of those who play."""
    if m := c.data.get("melody"):
        return [dict(q=q, dur=d, midi=p) for q, d, p in m]
    by: dict[str, list[dict]] = {}
    for r in c.sung:
        n = dict(q=r["q"], dur=r["to"] - r["q"], midi=r["midi"][0] if r["midi"] else 60)
        by.setdefault(r["part"], []).append(n)
    sung = sorted(by.values(), key=len, reverse=True)
    top: dict[float, dict] = {}
    for q, d, m, _ in c.data.get("played", []):
        if m > top.get(q, dict(midi=0))["midi"]:
            top[q] = dict(q=q, dur=d, midi=m)
    out = tempo_score.melody([*sung, [top[q] for q in sorted(top)]], [b[:3] for b in c.bars])
    return [n for k, n in enumerate(out) if not k or n["q"] > out[k - 1]["q"] + 1e-3]


def scored(c: Case) -> tempo_score.Piece:
    if "_scored" not in c.data:
        tempi = [(q, float(tempo(c, *c.second([q, q + 40])))) for q in sorted({c.bars[0][0], *c.data.get("tempi", [])})]
        c.data["_scored"] = tempo_score.piece(line(c), [b[:3] for b in c.bars], tempi, holds=[
            tuple(h) for h in c.data.get("holds", [])], slower=[tuple(s) for s in c.data.get("slower", [])])
    return c.data["_scored"]


def tempo(c: Case, a: float, b: float) -> float:
    return 60 * float(np.diff(c.quarter([a, b]))[0]) / max(b - a, 1e-3)


def _bars(c: Case, a: float, b: float) -> np.ndarray:
    """Rows of quarter and log tempo of the whole bars between two seconds."""
    rows = [(q, np.log(60 * n / (c.second(q + n) - c.second(q)))) for q, n, *_ in c.bars
            if c.second(q) >= a - 0.05 and c.second(q + n) <= b + 0.05 and c.second(q + n) - c.second(q) > 0.05]
    return np.array(rows).reshape(-1, 2)


def _recit(c: Case, q: float) -> bool:
    return any(k == "recit" and u <= q < v for u, v, k in c.data.get("sections", []))


def syllables(c: Case) -> list[tuple[score.Song, list[dict]]]:
    """The phrases that are sung alone, as declaim takes them."""
    if "_phrases" not in c.data:
        out, by = [], {}
        for r in c.sung:
            if not r.get("many"):
                by.setdefault(r["part"], []).append(r)
        for rows in by.values():
            rows.sort(key=lambda r: r["q"])
            now: list[dict] = []
            for r in [*rows, None]:
                if now and (r is None or r["q"] - now[-1]["to"] > 0.05 or r["on"] <= now[-1]["on"]):
                    if len(now) > 3:
                        out.append(_song(now, c.data["lang"]))
                    now = []
                if r is not None:
                    now.append(r)
        c.data["_phrases"] = out
    return c.data["_phrases"]


def _song(rows: list[dict], lang: str) -> tuple[score.Song, list[dict]]:
    from . import words
    texts, ys, k = [], [], 0
    while k < len(rows):
        j = k + 1
        while j < len(rows) and rows[j]["w"] == rows[k]["w"]:
            j += 1
        w = rows[k:j]
        try:
            ph = [r["ph"] for r in w] if "ph" in w[0] else words.share(
                list(words.text([r["text"] for r in w], lang)), len(w))
        except (ValueError, KeyError, IndexError):
            ph = [["a"] for _ in w]
        for r, p in zip(w, ph):
            notes = [(r["q"], m) for m in r["midi"] or [60]]
            ys.append(score.Syllable(list(p), len(texts), notes, r["to"], at=[r["q"]]))
        texts.append(w[0]["word"])
        k = j
    return score.Song(ys, lang, 0, texts), rows


def _lengths(c: Case, a: float, b: float) -> list[np.ndarray]:
    """Of every phrase rows of: sung, what it lasts by the beat (or as written), what the words want, sure."""
    out: list[np.ndarray] = []
    if c.data.get("joint"):
        return out
    for s, rows in syllables(c):
        if rows[-1]["on"] < a or rows[0]["on"] >= b:
            continue
        spoken = _recit(c, rows[0]["q"])
        habit = declaim.habits(declaim.SPOKEN if spoken else declaim.SUNG, s.lang)
        q, on = np.array([r["q"] for r in rows]), np.array([r["on"] for r in rows])
        base = np.diff(q) if spoken else np.diff(c.second(q))
        x = declaim.reasons(s.syllables, s.words, stress.syllables(s))
        wish = sum(np.log1p(v / 100) * x[k][:-1] for k, v in habit.items() if k not in ("written", "phrase"))
        sure = np.array([r["sure"] for r in rows]) >= SURE
        d = np.diff(on)
        ok = sure[1:] & sure[:-1] & (d > 0.04) & (base > 0.04) & (on[:-1] >= a) & (on[1:] < b)
        if ok.sum() > 2:
            rows_ = np.stack([np.log(d[ok]), np.log(base[ok]), wish[ok]], 1)
            out.append(rows_ - rows_.mean(0))
    return out


def _slope(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = x.T @ x + 1e-9 * np.eye(x.shape[1])
    b = np.linalg.solve(a, x.T @ y)
    left = y - x @ b
    return b, np.sqrt(np.diag(np.linalg.inv(a)) * (left @ left) / max(1, len(y) - x.shape[1] - 1))


def read(c: Case, a: float, b: float) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    a, b = max(a, float(c.clock[0, 1])), min(b, float(c.clock[-1, 1]))  # beyond them nothing is known
    bars = _bars(c, a, b)
    if len(bars) < 4:
        return out
    v = bars[:, 1]
    spread = float(1.4826 * np.median(np.abs(v - np.median(v)))) + 1e-3
    out["tempo"] = (m := tempo(c, float(c.second(bars[0, 0])), b)), m * float(v.std()) / np.sqrt(len(v) / 2)
    out["uneven"] = 100 * spread, 100 * spread / np.sqrt(len(v))
    beats = scored(c).beats()
    at, till = c.second(beats[:, 0]), c.second(beats[:, 0] + beats[:, 1])
    ok = (at >= a) & (till <= b) & (till - at > 0.05)
    y = np.full(len(beats), np.nan)
    y[ok] = np.log((till - at)[ok] / beats[ok, 1])
    last, long = np.zeros(len(beats), bool), np.zeros(len(beats), bool)
    ends = [g[1] for g in scored(c).groups.get("phrase", [])]
    last[[int(np.abs(beats[:, 0] + beats[:, 1] - q).argmin()) for q in ends]] = True
    for n in scored(c).notes:
        k = int(np.searchsorted(beats[:, 0], n["q"] + 1e-6)) - 1
        long[max(k, 0)] |= n["dur"] >= 1.9 * beats[max(k, 0), 1]
    for name, which in (("phrase end", last), ("long", long & ~last)):
        i, j = ok & which, ok & ~last & ~long
        if i.sum() > 1 and j.sum() > 4:
            out[name] = (100 * float(np.nanmean(y[i]) - np.nanmean(y[j])),
                         100 * float(np.nanstd(y[j]) * np.sqrt(1 / i.sum() + 1 / j.sum())))
    if rows := _lengths(c, a, b):
        z = np.concatenate(rows)
        if len(z) > 12:
            w, e = _slope(z[:, 1:], z[:, 0])
            out["written"], out["words"] = (float(w[0]), float(e[0])), (float(w[1]), float(e[1]))
    off = np.array([] if c.data.get("joint") else [
        r["on"] - c.second(r["q"]) for r in c.sung
        if a <= r["on"] < b and r["sure"] >= SURE and not r.get("many") and not _recit(c, r["q"])])
    off = 1000 * off[np.abs(off) < 0.4] if len(off) else off
    if len(off) > 9:
        out["late"] = float(np.median(off)), 1.25 * float(off.std()) / np.sqrt(len(off))
        size = float(1.4826 * np.median(np.abs(off - np.median(off))))
        out["free"] = size, size / np.sqrt(len(off))
    return out


def where(c: Case, a: float, b: float) -> list[float]:
    """The quarters between which `read` has taken the tempo."""
    return [round(float(q), 2) for q in (_bars(c, a, b)[0, 0], c.quarter(b))]


def says(x: dict, file: str = "") -> dict:
    """quarters: where in the score the sample lies, if like.read knew it."""
    out: dict = {"tempo": {"is": round(x["tempo"], 1), **({"quarters": x["quarters"]} if "quarters" in x else {})}
                 } if "tempo" in x else {}
    return out | ({"style": {"against": {"behind": round(x["late"] / RUBATO)}}} if "late" in x else {})


# ---- the tempo, from the score alone --------------------------------------------------------------------------------

def section(c: Case, a: float, b: float) -> tuple[list[dict], list[tuple], dict[str, float]]:
    """Melody, bars and facts of the section in which these seconds lie: what the score shows, no matter what is
    heard."""
    q = float(c.quarter((a + b) / 2))
    cuts = sorted({c.bars[0][0], c.bars[-1][0] + c.bars[-1][1], *(x for s in c.data.get("sections", []) for x in s[:2]),
                   *c.data.get("tempi", [])})
    lo, hi = max([x for x in cuts if x <= q], default=cuts[0]), min([x for x in cuts if x > q], default=cuts[-1])
    bars = [b_ for b_ in c.bars if lo - 1e-6 <= b_[0] < hi - 1e-6] or c.bars
    notes = [n for n in line(c) if lo - 1e-6 <= n["q"] < hi]
    what = next((k for u, v, k in c.data.get("sections", []) if u - 1e-6 <= lo < v), "")
    mark = next((t for x, t in reversed(c.data.get("marks", [])) if x < lo + 0.5 * bars[0][1] and plan.word(t)), None)
    at = {p[0] for p in c.data.get("played", []) if lo <= p[0] < hi}
    return notes, bars, plan.facts(notes, bars, mark, c.kind, dict(instrumental="dance").get(what, what),
                                   len(at) / (hi - lo) if at else None)


def learn(cases: list[Case], stiff: float = 4.0) -> dict[str, float]:
    """plan.PACE from the facts, over all pieces; performers of one piece count as one."""
    rows: dict[tuple, list] = {}
    for c in cases:
        for a, _, b in c.halves(12):
            _, bars, f = section(c, a, b)
            rows.setdefault((c.piece, bars[0][0]), []).append((f, np.log(tempo(c, a, b))))
    names = list(next(iter(rows.values()))[0][0])
    x = np.array([[1.0, *(r[0][0][k] for k in names)] for r in rows.values()])
    y = np.array([np.mean([t for _, t in r]) for r in rows.values()]) - np.log(90)
    b = np.linalg.solve(x.T @ x + np.diag([1e-3, *[stiff] * len(names)]), x.T @ y)
    return dict(all=float(90 * np.exp(b[0]))) | {k: float(100 * np.expm1(v)) for k, v in zip(names, b[1:])}


def guess(usual: dict[str, float], c: Case, a: float, b: float) -> dict[str, float]:
    notes, _, f = section(c, a, b)
    return dict(tempo=plan.tempo(f, notes, usual), words=1.0)


# ---- what is made of it ----------------------------------------------------------------------------------------------

def results(c: Case, x: dict[str, float], a: float, b: float) -> dict[str, float]:
    """beats: how far their lengths are off, the middle one; after 10 s: seconds beside; syllables: lengths beside their
    phrase."""
    p = scored(c)
    beats = p.beats()
    at, till = c.second(beats[:, 0]), c.second(beats[:, 0] + beats[:, 1])
    ok = (at >= a - 0.02) & (till <= b + 0.02) & (till - at > 0.05)
    beats, d = beats[ok], (till - at)[ok]
    out: dict[str, float] = {}
    if len(beats) > 4:
        ends = np.array([g[1] for g in p.groups.get("phrase", [])])
        last = np.abs((beats[:, 0] + beats[:, 1])[:, None] - ends).min(1) < 0.3 if len(ends) else np.zeros(len(beats))
        want = np.log(60 * beats[:, 1] / x["tempo"]) + last * x.get("phrase end", 0) / 100
        out["beats"] = 100 * float(np.median(np.abs(np.log(d) - want)))
        k = np.searchsorted(np.cumsum(d), 10)
        if k < len(d):
            out["after 10 s"] = abs(float(np.exp(want[:k + 1]).sum() - d[:k + 1].sum()))
    if rows := _lengths(c, a, b):
        z = np.concatenate(rows)
        want = x.get("written", 1) * z[:, 1] + x.get("words", 0) * z[:, 2]
        out["syllables"] = 100 * float(np.median(np.abs(z[:, 0] - want)))
    return out

"""When every beat comes: tempo and rubato as a manner of playing.

A manner is a small table of habits with units a conductor would use (HABITS). It is read from recordings
(vox/tempo_read.py), or written by hand, and turned here into a clock for a piece it was never heard in. Over it lie
what a recording says about single beats and what is asked for by hand (vox/tempo_hand.py). How the soloist lies
against that clock is a habit too, "voice", but lives in vox/rubato.py.

    manner = asked("vox/tempi/operetta-1926.json")
    when = clock(piece(notes, bars, [(0, 96)]), manner, amount={"phrase": 1.5}, seed=3)      # a score.Clock

Inside, everything is added up as logarithms of the tempo, so the order does not matter; a percent is a hundredth of it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import phrases, score
from .tempo_score import Piece, figures, melody, piece, scored  # noqa: F401

FINE = 48  # steps of a quarter

# every habit and its neutral value. %: of the tempo, or of a beat for lilt and inside
HABITS: dict[str, dict] = {
    # a group of bars sets out `start` % under its fastest place, which lies at `crest` (0 first, 1 last note), and
    # ends `end` % under it; both curves are parabolas. whole: the same over the piece from first to last bar
    "whole": dict(start=0.0, end=0.0, crest=0.5),
    "section": dict(start=0.0, end=0.0, crest=0.5),
    "phrase": dict(start=0.0, end=0.0, crest=0.5),
    "half": dict(start=0.0, end=0.0, crest=0.5),
    # the last ritard: down to this share of the tempo, over so many beats; shape 1 slows evenly, 3 mostly at the end.
    # A ritard written in the score goes down to `marked`, and the beat it arrives on is still as slow
    "ritard": dict(to=1.0, beats=6.0, shape=3.0, marked=1.0),
    # seconds that a fermata adds, whatever the note under it (written 0.2 or 2 s: performers add much the same); the
    # beat before it goes down to this share of the tempo, the one before that a third of the way
    "hold": dict(seconds=0.0, before=1.0),
    # seconds between two phrases that belong to neither, and the share of it that the next two beats give back
    "breath": dict(seconds=0.0, back=0.0),
    # % slower on a long note, for each octave above the middle of the phrase, before a leap up, and on many quick notes
    "weight": dict(long=0.0, high=0.0, leap=0.0, busy=0.0),
    # % by which the beats of a bar are longer (+) or shorter, by how many there are in it
    "lilt": {"2": [0.0] * 2, "3": [0.0] * 3, "4": [0.0] * 4},
    # % of a beat that the first note gets on top of what is written: long-short 3 to 1, two equal ones, 2 to 1
    "inside": dict(dotted=0.0, pairs=0.0, triple=0.0),
    # what follows no rule: slow wandering (size in %, remembered for so many beats) and beats beside their place in ms
    "wander": dict(size=0.0, beats=4.0, loose=0.0),
    # the whole tempo against what others take: % faster, and by which power fast is faster and slow slower
    "pace": dict(faster=0.0, contrast=1.0),
}
LEVELS = ("whole", "section", "phrase", "half")
MIDDLE = 100.0  # beats a minute that are neither fast nor slow


def arc(x: np.ndarray, crest: float) -> tuple[np.ndarray, np.ndarray]:
    """How far under its crest a group is at x (0 to 1), on the way up and on the way down, 1 at its ends."""
    crest = min(max(crest, 0.02), 0.98)
    return np.where(x < crest, (1 - x / crest) ** 2, 0), np.where(x >= crest, ((x - crest) / (1 - crest)) ** 2, 0)


def slowing(x: np.ndarray, to: float, shape: float) -> np.ndarray:
    """Tempo during a ritard, x from 0 to 1, as Friberg and Sundberg found it in runners who stop, and in music."""
    return (1 + (to ** shape - 1) * np.clip(x, 0, 1)) ** (1 / shape)


def arcs(p: Piece, q: np.ndarray, level: str, crest: float) -> dict[tuple[str, str], np.ndarray]:
    """What the start and the end of the groups of one level do at the places q (rising), for one unit (100 %) each."""
    up, down = np.zeros(len(q)), np.zeros(len(q))
    for a, b, share in p.groups.get(level, []) if level != "whole" else [(p.bars[0][0], p.end, 1.0)]:
        on = slice(*np.searchsorted(q, (a, b)))
        u, v = arc((q[on] - a) / (b - a), crest)
        up[on], down[on] = -share * u, -share * v
    return {(level, "start"): up, (level, "end"): down}


def columns(p: Piece, q: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """The same for every other size of a habit that changes the tempo."""
    out: dict[tuple[str, str], np.ndarray] = {("weight", k): v for k, v in _notes(p, q).items()}
    rows = p.beats()
    i = np.clip(np.searchsorted(rows[:, 0], q + 1e-9, "right") - 1, 0, len(rows) - 1)
    for many in HABITS["lilt"]:
        for k in range(int(many)):
            out["lilt", f"{many}.{k + 1}"] = -((rows[i, 3] == int(many)) & (rows[i, 2] == k)).astype(float)
    before = np.zeros(len(rows))
    for a, _ in p.held():
        j = int(np.searchsorted(rows[:, 0], a - 1e-3))  # beats that begin before it
        before[max(0, j - 1):j] = -1
        before[max(0, j - 2):max(0, j - 1)] = np.minimum(before[max(0, j - 2):max(0, j - 1)], -1 / 3)
    out["hold", "before"] = before[i]
    return out


def _notes(p: Piece, q: np.ndarray) -> dict[str, np.ndarray]:
    out = {k: np.zeros(len(q)) for k in HABITS["weight"]}
    if not p.notes:
        return out
    at, d, m = (np.array([n[k] for n in p.notes], float) for k in ("q", "dur", "midi"))
    many = np.array([phrases.beat(b[2]) for b in p.bars])
    unit = many[np.clip(np.searchsorted([b[0] for b in p.bars], at + 1e-9, "right") - 1, 0, None)]
    usual = np.median(d)
    mid = m.copy()
    for a, b, _ in p.groups.get("phrase", []):
        inside = (at >= a - 1e-6) & (at < b)
        if inside.any():
            mid[inside] = np.average(m[inside], weights=d[inside])
    for i in range(len(at)):
        on = slice(*np.searchsorted(q, (at[i], at[i] + d[i])))
        out["long"][on] -= min(1.0, max(0.0, np.log2(d[i] / usual)) / 2) * (d[i] >= unit[i])
        out["high"][on] -= (m[i] - mid[i]) / 12
        if i + 1 < len(at) and m[i + 1] - m[i] > 4 and at[i + 1] - at[i] - d[i] < 0.1:
            last = slice(*np.searchsorted(q, (max(at[i], at[i + 1] - unit[i]), at[i + 1])))
            out["leap"][last] -= min(1.0, (m[i + 1] - m[i]) / 12)
        if d[i] <= 0.26 * unit[i]:
            out["busy"][on] -= 1.0
    return out


def share(amount: float | dict, name: str) -> float:
    """How much of a habit is wanted: one number for all, or by name, with "all" for the others. Nobody gets the whole
    tempo of a performer (pace) without asking for it by name."""
    if isinstance(amount, dict):
        if strange := set(amount) - set(HABITS) - {"all", "voice"}:
            raise ValueError(f"no habit {sorted(strange)[0]!r}; there are: {', '.join(HABITS)}, voice")
        return float(amount.get(name, 0.0 if name == "pace" else amount.get("all", 1.0)))
    return 0.0 if name == "pace" else float(amount)


def mixed(manners: list[dict], shares: list[float] | None = None) -> dict:
    """The habits between several performers, in equal or given shares."""
    rows = [{k: v | m["habits"].get(k, {}) for k, v in HABITS.items()} for m in manners]
    w = np.array(shares or [1.0] * len(rows)) / sum(shares or [1.0] * len(rows))

    def mean(v: list) -> float | list[float] | dict:
        if isinstance(v[0], list):
            return [mean(list(x)) for x in zip(*v)]
        if isinstance(v[0], dict):
            return {k: mean([x[k] for x in v]) for k in v[0]}
        return round(float(w @ np.array(v, float)), 3)

    return dict(habits=mean(rows))


def _wander(n: int, size: float, beats: float, rng: np.random.Generator) -> np.ndarray:
    keep = np.exp(-1 / max(beats, 0.1))
    x, z = np.zeros(n), rng.normal(size=n)
    x[0] = z[0]
    for i in range(1, n):
        x[i] = keep * x[i - 1] + np.sqrt(1 - keep ** 2) * z[i]
    return size * np.clip(x, -2.5, 2.5)


def seconds(p: Piece, manner: dict, amount: float | dict = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """What the habits make of a piece: seconds that every step of 1 / FINE quarter lasts, and the pause before it."""
    h = {k: v | manner.get("habits", {}).get(k, {}) for k, v in HABITS.items()}
    on = {k: share(amount, k) for k in HABITS}
    n = int(round(p.end * FINE))
    q = (np.arange(n) + 0.5) / FINE
    base = p.bpm(q)
    log = np.zeros(n)
    if on["pace"]:
        unit = np.array([phrases.beat(b[2]) for b in p.bars])[np.searchsorted([b[0] for b in p.bars], q, "right") - 1]
        log += on["pace"] * (h["pace"]["faster"] / 100 + (h["pace"]["contrast"] - 1) * np.log(base / unit / MIDDLE))
    terms = columns(p, q)
    for k in LEVELS:
        terms |= arcs(p, q, k, h[k]["crest"])
    for (name, key), v in terms.items():
        many, _, k = key.partition(".")
        if name != "hold":
            log += on[name] * (h[name][many][int(k) - 1] if name == "lilt" else h[name][key]) / 100 * v
    rows, r = p.beats(), h["ritard"]
    begins = np.round(rows[:, 0] * FINE).astype(int)
    last = [(_back(rows, e, r["beats"]), e, e, r["to"], r["shape"]) for e in p.ends]
    slow = np.zeros(n)
    for a, b, over, to, shape in [*((*s, r["marked"], 1.0) for s in p.ritards()), *last]:
        inside = (q >= a) & (q < over)
        slow[inside] += on["ritard"] * np.log(slowing((q[inside] - a) / (b - a), to, shape))
    before = -on["hold"] * np.log(h["hold"]["before"]) * terms["hold", "before"]
    log += np.where(before < 0, np.minimum(before, slow), slow)  # a hold in a ritard is prepared by it
    rng = np.random.default_rng(seed + 11)
    w = h["wander"]
    drift = _wander(len(rows), on["wander"] * w["size"] / 100, w["beats"], rng)
    log += np.interp(q, rows[:, 0] + rows[:, 1] / 2, drift)
    out = 60 / base / FINE * np.exp(-np.clip(log, -1.4, 1.4))
    for a, b in p.held():
        under = slice(int(round(a * FINE)), int(round(b * FINE)))
        out[under] *= 1 + on["hold"] * max(0.0, h["hold"]["seconds"]) / out[under].sum()
    _inside(p, rows, out, {k: on["inside"] * v / 100 for k, v in h["inside"].items()})
    pause = np.zeros(n + 1)
    beside = np.clip(rng.normal(size=len(begins)), -2, 2) * on["wander"] * w["loose"] / 1000
    sums = np.append(0, np.cumsum(out))
    for i in range(1, len(begins)):  # a beat that comes late has taken from the next one what it gives to this one
        a, b, c = begins[i - 1], begins[i], begins[i + 1] if i + 1 < len(begins) else n
        left, right = sums[b] - sums[a], sums[c] - sums[b]
        by = float(np.clip(beside[i], -0.15 * left, 0.15 * right))
        out[a:b] *= 1 + by / left
        out[b:c] *= 1 - by / right
    seconds_, back = on["breath"] * h["breath"]["seconds"], np.clip(h["breath"]["back"], 0, 1)
    for a, _, share_ in p.groups.get("phrase", [])[1:]:
        i, k = int(round(a * FINE)), int(np.searchsorted(begins, round(a * FINE) + 1))
        j = begins[k + 1] if k + 1 < len(begins) else n
        pause[i] += seconds_ * share_
        out[i:j] *= max(0.7, 1 - back * seconds_ * share_ / max(out[i:j].sum(), 1e-6))
    return out, np.maximum(pause, 0)


def _back(rows: np.ndarray, end: float, beats: float) -> float:
    """The quarter that lies so many beats before `end`."""
    i = int(np.searchsorted(rows[:, 0], end - 1e-6)) - int(round(beats))
    return float(rows[max(0, i), 0]) if i < len(rows) else end


def _inside(p: Piece, rows: np.ndarray, out: np.ndarray, more: dict[str, float]) -> None:
    for name, places in figures(p, rows).items():
        for a, m, b in places if more[name] else []:
            i, j, k = (int(round(v * FINE)) for v in (a, m, b))
            x = (m - a) / (b - a)
            y = min(max(x + more[name], 0.1), 0.95)
            out[i:j] *= y / x
            out[j:k] *= (1 - y) / (1 - x)


def clock(p: Piece, manner: dict | None = None, amount: float | dict | None = None, seed: int = 0, lead: float = 0.0
          ) -> score.Clock:
    """The clock of a piece: habits, under what a recording says of it, under what is asked for by hand."""
    from . import tempo_hand

    manner = manner or {}
    amount = amount if amount is not None else manner.get("amount", 1.0)
    plan = manner.get("plan") or {}
    p = tempo_hand.grouped(p, plan)
    each, pause = seconds(p, manner, amount, seed)
    each, pause = tempo_hand.over(p, plan, each, pause)
    return score.Clock.of(np.arange(len(each) + 1) / FINE, each, pause, lead)


def played(p: Piece, notes: list[dict], manner: dict, amount: float | dict | None = None, seed: int = 0,
           lead: float = 0.0) -> tuple[score.Clock, list[dict]]:
    """The clock, and the soloist's notes (as score.build takes them) with what the plan says of single ones."""
    from . import tempo_hand

    late = tempo_hand.late(p, manner.get("plan") or {})
    if lost := [q for q in late if not any(abs(q - n["q"]) < 0.02 for n in notes)]:
        raise ValueError(f"the soloist has no note at quarter {lost[0]:g}")
    moved = [n | dict(late=by) if (by := next((v for q, v in late.items() if abs(q - n["q"]) < 0.02), 0)) else n
             for n in notes]
    return clock(p, manner, amount, seed, lead), moved


def soloist(manner: dict, amount: float | dict | None = None) -> dict:
    """What a manner says about the soloist against the beat, for vox.sing.Style: rubato and against."""
    amount = amount if amount is not None else manner.get("amount", 1.0)
    habits = manner.get("habits", {}).get("voice")
    return dict(rubato=share(amount, "voice"), against=habits) if habits else {}


def asked(text: str | Path) -> dict:
    """The manner in a file, FILE.json, or so much of it: FILE.json:0.5. The amounts in the file are multiplied."""
    path, _, times = str(text).rpartition(":")
    try:
        k = float(times) if path else 1.0
    except ValueError:
        path = ""
    m = load(path or str(text))
    if not path or k == 1:
        return m
    a = m.get("amount", 1.0)
    return m | dict(amount={n: k * v for n, v in ({"all": 1.0} | a).items()} if isinstance(a, dict) else k * a)


def load(source: str | Path | dict) -> dict:
    """A manner from a JSON file, or the same as a dictionary. Names that do not exist are an error, not ignored."""
    m = source if isinstance(source, dict) else json.loads(Path(source).read_text("utf-8"))
    from .rubato import VOICE

    known = HABITS | {"voice": VOICE}
    if strange := set(m) - {"about", "habits", "amount", "plan", "measured"}:
        raise ValueError(f"a tempo file has about, habits, amount, plan and measured, not {sorted(strange)[0]!r}")
    for name, values in m.get("habits", {}).items():
        if name not in known:
            raise ValueError(f"no habit {name!r}; there are: {', '.join(known)}")
        if strange := set(values) - set(known[name]):
            raise ValueError(f"{name} has {', '.join(known[name])}, not {sorted(strange)[0]!r}")
    share(m.get("amount", 1.0), "phrase")  # finds a wrong name
    return m

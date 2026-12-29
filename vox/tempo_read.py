"""Read the habits of a performer out of clocks: when the beats of pieces came, by vox.beats, by hand, or published.

What the habits add to the logarithm of the tempo is a sum, so nearly all of them are found at once, by least squares
in which beats far off count little and every size is held back a little towards what one expects of it (nothing, or
the habits of others: `toward`). Holds and ritards are measured afterwards, on what is left. A clock is rows of
quarter, second and, if known, how sure it is (0 to 1).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from . import phrases
from .tempo import FINE, HABITS, LEVELS, MIDDLE, _back, arcs, clock, columns, slowing
from .tempo_score import Piece, figures

# sizes up to which a habit is easily believed, in % (breath: hundredths of a second)
USUAL = dict(whole=10.0, section=8.0, phrase=8.0, half=5.0, weight=6.0, lilt=6.0, hold=25.0, breath=3.0)
SURE = 0.25
ERROR = 0.02  # seconds by which a beat of vox.beats is usually beside the truth
FAR = 2.5  # times the usual miss, beyond which a beat counts less and less
TIED = 3.0  # beats one after the other that miss together count as one
OWN = 0.2  # by about how much the tempo of a stretch differs from its usual one

Played = tuple[Piece, np.ndarray]  # a piece, and the clock of a performance


def steps(p: Piece, rows: np.ndarray, places: np.ndarray | None = None) -> np.ndarray:
    """Rows of first quarter, last quarter and seconds between places (the beats) one after the other that are heard."""
    r = np.asarray(rows, float)
    sure = r[:, 2] >= SURE if r.shape[1] > 2 else np.ones(len(r), bool)
    q, s = r[sure, 0], r[sure, 1]
    at = p.beats()[:, 0] if places is None else places
    k = np.abs(q[:, None] - at[None]).argmin(1) if len(q) < 3000 else np.array([np.abs(at - v).argmin() for v in q])
    ok = np.abs(q - at[k]) < 0.03
    q, s = q[ok], s[ok]
    return np.stack([q[:-1], q[1:], np.diff(s)], 1)[(np.diff(q) > 1e-6) & (np.diff(s) > 0.03)]


def bars(p: Piece, rows: np.ndarray) -> np.ndarray:
    """The same from bar line to bar line."""
    return steps(p, rows, np.array([b[0] for b in p.bars] + [p.end]))


def settle(p: Piece, rows: np.ndarray) -> Piece:
    """The piece with the tempi that were taken: for every stretch between two tempi of the score its usual one."""
    s = steps(p, rows)
    at = [t[0] for t in p.tempi]
    out = []
    for a, b in zip(at, [*at[1:], p.end]):
        on = (s[:, 0] >= a - 1e-6) & (s[:, 1] <= b + 1e-6)
        v = 60 * (s[on, 1] - s[on, 0]) / s[on, 2]
        out.append((a, float(np.exp(np.median(np.log(v)))) if on.any() else (out[-1][1] if out else 100.0)))
    return replace(p, tempi=out)


def _free(p: Piece, s: np.ndarray, beats: float) -> tuple[np.ndarray, np.ndarray]:
    """Which steps hold no fermata and lie in no ritard; and which hold a fermata."""
    held = np.zeros(len(s), bool)
    for a, b in p.held():
        held |= (s[:, 0] < b - 1e-6) & (s[:, 1] > a + 1e-6)
    rows, slow = p.beats(), np.zeros(len(s), bool)
    for a, b in [*((a, over) for a, _, over in p.ritards()), *((_back(rows, e, beats), e) for e in p.ends)]:
        slow |= (s[:, 0] < b - 1e-6) & (s[:, 1] > a + 1e-6)
    return ~held & ~slow & (s[:, 1] - s[:, 0] < 8.01 * rows[0, 1]), held  # nor is longer than eight beats


def _over(p: Piece, s: np.ndarray, made: Callable[[np.ndarray], dict]) -> tuple[list[tuple[str, str]], np.ndarray]:
    """Columns of vox.tempo, each the mean over a step: their names, and a row for every step."""
    k = FINE // 4
    c = made((np.arange(int(round(p.end * k))) + 0.5) / k)
    a, b = (np.clip(np.round(s[:, j] * k).astype(int), 0, int(round(p.end * k))) for j in (0, 1))
    sums = np.concatenate([np.zeros((len(c), 1)), np.cumsum(np.stack(list(c.values())), 1)], 1)
    return list(c), ((sums[:, b] - sums[:, a]) / np.maximum(b - a, 1)).T


def _table(p: Piece, s: np.ndarray) -> tuple[list[tuple[str, str]], np.ndarray]:
    """All columns but the arcs, and two for breaths."""
    names, x = _over(p, s, lambda q: columns(p, q))
    each = np.diff(s[:, :2])[:, 0] * 60 / p.bpm(s[:, 0])  # seconds, by the usual tempo
    out, back = np.zeros(len(s)), np.zeros(len(s))
    rows = p.beats()
    for a, *_, w in p.groups.get("phrase", [])[1:]:
        on = (s[:, 0] < a - 1e-6) & (s[:, 1] >= a - 1e-6)
        out[on] -= w / each[on]
        i = int(np.searchsorted(rows[:, 0], a + 1e-6))
        two = rows[min(i + 1, len(rows) - 1), 0]
        on = (s[:, 0] >= a - 1e-6) & (s[:, 0] < two - 1e-6)
        back[on] += w / max(each[on].sum(), 1e-6) if on.any() else 0
    return [*names, ("breath", "seconds"), ("breath", "back")], np.column_stack([x, out, back])


def _solve(x: np.ndarray, y: np.ndarray, noise: np.ndarray, wide: np.ndarray, aim: np.ndarray, part: np.ndarray
           ) -> tuple[np.ndarray, float]:
    """Least squares with Huber's weights and every coefficient near `aim`, give or take `wide`; every stretch (`part`,
    numbers from 0) has a tempo of its own besides, about the usual one. What is usual among the misses is estimated on
    the way: rubato is no error, and a beat is far off only against the others."""
    w, usual, many = 1 / noise ** 2, 0.1, int(part.max()) + 1
    for _ in range(12):
        # the stretches are taken out of the equations by hand: there are hundreds, and each meets only its own steps
        own = np.bincount(part, w, many) + 1 / OWN ** 2
        cross = np.stack([np.bincount(part, w * v, many) for v in x.T])
        right = np.bincount(part, w * y, many)
        a = (x * w[:, None]).T @ x + np.diag(1 / wide ** 2) - (cross / own) @ cross.T
        b = np.linalg.solve(a, x.T @ (w * y) + aim / wide ** 2 - cross @ (right / own))
        level = (right - b @ cross) / own
        miss = np.abs(y - x @ b - level[part])
        usual = max(0.03, 1.48 * float(np.median(miss)))
        r = miss / np.hypot(noise, usual)
        w = np.minimum(1, FAR / np.maximum(r, 1e-9)) / (TIED * np.hypot(noise, usual) ** 2)
    r = miss / np.hypot(noise, 0.1)
    cost = np.where(r < FAR, 0.5 * r ** 2, FAR * r - FAR ** 2 / 2).sum() / TIED
    return b, float(cost + 0.5 * (((b - aim) / wide) ** 2).sum() + 0.5 * ((level / OWN) ** 2).sum())


def read(played: list[Played], toward: dict | None = None, about: str = "",
         levels: tuple[str, ...] = LEVELS, strict: float = 1.0, error: float = ERROR) -> dict:
    """The habits behind some performances: rows of piece and clock. toward: habits to stay near where little is heard,
    `strict` times as near as usual; error: seconds by which single beats of these clocks may be beside the truth."""
    aim_ = {k: v | (toward or {}).get("habits", {}).get(k, {}) for k, v in HABITS.items()}
    played = [(settle(p, r), r) for p, r in played]
    data = []
    for p, r in played:
        s = steps(p, r)
        free, _ = _free(p, s, aim_["ritard"]["beats"])
        data.append((p, r, s, free))
    crest = {k: float(aim_[k]["crest"]) for k in LEVELS}
    fixed = [_table(p, s[free]) for p, _, s, free in data]
    others = fixed[0][0]
    rest = np.concatenate([x for _, x in fixed])
    y = np.concatenate([np.log(60 * (s[:, 1] - s[:, 0]) / s[:, 2] / p.bpm(s[:, 0]))[free] for p, _, s, free in data])
    noise = np.concatenate([1.4 * error / s[free, 2] for *_, s, free in data])
    part = [np.searchsorted([v[0] for v in p.tempi], s[free, 0] + 1e-6, "right") - 1 for p, _, s, free in data]
    before = np.cumsum([0] + [len(p.tempi) for p, *_ in data])
    stretch = np.concatenate([i + n for i, n in zip(part, before)])
    drawn: dict[tuple[str, float], np.ndarray] = {}

    def level(k: str, at: float) -> np.ndarray:
        if (k, at) not in drawn:
            drawn[k, at] = np.concatenate([_over(p, s[free], lambda q: arcs(p, q, k, at))[1] for p, _, s, free in data])
        return drawn[k, at] if k in levels else 0 * drawn[k, at]

    def fit(crest: dict[str, float], leave: str = "") -> tuple[list, np.ndarray, float]:
        names = [(k, e) for k in LEVELS for e in ("start", "end")] + others
        x = np.column_stack([*(level(k, crest[k]) for k in LEVELS), rest])
        x[:, [i for i, (n, _) in enumerate(names) if n == leave]] = 0
        wide = [USUAL[n] / 100 / strict for n, _ in names]
        return names, *_solve(x, y, noise, np.array(wide), np.array([_value(aim_, n, k) for n, k in names]), stretch)

    for _ in range(2):
        for k in levels:
            crest[k] = min((fit(crest | {k: c})[2], c) for c in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8))[1]
    names, b, _ = fit(crest)
    if b[names.index(("breath", "seconds"))] < 0:  # no time is taken out between phrases
        names, b, _ = fit(crest, "breath")
    h: dict = {k: dict(crest=crest[k]) for k in LEVELS} | dict(weight={}, lilt={}, breath={}, hold={})
    for (n, k), v in zip(names, b):
        if n == "lilt":
            many = k.split(".")[0]
            h["lilt"].setdefault(many, []).append(100 * v)
        else:
            h[n][k] = float(v if n == "breath" else np.exp(-max(0.0, v)) if n == "hold" else 100 * v)
    h["lilt"] = {k: [round(float(x - np.mean(v)), 2) for x in v] for k, v in h["lilt"].items()}
    given = h["breath"]["back"] / h["breath"]["seconds"] if h["breath"]["seconds"] > 0.01 else 0.0
    h["breath"] = dict(seconds=max(0.0, h["breath"]["seconds"]), back=float(np.clip(given, 0, 1)))
    manner = dict(about=about, habits=h)
    h["hold"]["seconds"] = _holds(data, manner, aim_["hold"]["seconds"])
    h["ritard"] = _ritard(data, manner, aim_["ritard"])
    h["inside"] = _figures(data)
    h["wander"] = _rest(data, manner, error)
    manner["habits"] = {k: _short(h[k]) for k in HABITS if k in h}
    manner["measured"] = dict(pieces=len(data), beats=int(sum(d[3].sum() for d in data)), **explained(played, manner))
    return manner


def _value(h: dict, name: str, key: str) -> float:
    if name == "lilt":
        many, k = key.split(".")
        return h[name][many][int(k) - 1] / 100
    if name == "breath":
        return h[name]["seconds"] * (h[name]["back"] if key == "back" else 1)
    if name == "hold":
        return -float(np.log(h[name]["before"]))
    return h[name][key] / 100


def _short(v: dict) -> dict:
    return {k: x if isinstance(x, list) else round(float(x), 3) for k, x in v.items()}


def _told(p: Piece, manner: dict, s: np.ndarray, **amount: float) -> np.ndarray:
    """Seconds that the habits give to the same steps."""
    c = clock(p, dict(habits=manner["habits"]), dict(amount) | dict(wander=0.0), 0)
    return np.array([c(b) - c(a) for a, b in s[:, :2]])


def _holds(data: list, manner: dict, usual: float) -> float:
    """Seconds that a fermata usually adds."""
    more = []
    for p, _, s, _ in data:
        told = _told(p, manner, s, hold=0.0)
        for a, b in p.held():
            on = (s[:, 0] < b - 1e-6) & (s[:, 1] > a + 1e-6)
            if on.any() and s[on, 1].max() - s[on, 0].min() < b - a + 2.5:
                more.append(float((s[on, 2] - told[on]).sum()))
    return max(0.0, float(np.median(more))) if len(more) > 2 else usual


def _ritard(data: list, manner: dict, usual: dict) -> dict:
    """How far, over how many beats and in which shape the last ritards go; and how far those marked in the score."""
    def left(p: Piece, s: np.ndarray) -> np.ndarray:
        return np.log(_told(p, manner, s, ritard=0.0) / s[:, 2])

    ends, marked = [], []
    for p, _, s, _ in data:
        y, rows, (_, held) = left(p, s), p.beats(), _free(p, s, 0)
        for e in p.ends:
            i = int(np.searchsorted(rows[:, 0], e - 1e-6))
            where = i - np.searchsorted(rows[:, 0], (s[:, 0] + s[:, 1]) / 2 - 1e-6) + 0.5  # beats before the end
            on = (where > 0) & (where < 14) & (s[:, 1] <= e + 1e-6) & ~held
            ends.append((where[on], y[on]))
        for a, b, over in p.ritards():
            on = (s[:, 0] >= a - 1e-6) & (s[:, 1] <= over + 1e-6) & ~held
            marked += [((x - a) / (b - a), v) for x, v in zip(s[on, :2].mean(1), y[on])]
    out = dict(usual)
    if sum(len(w) for w, _ in ends) > 12:
        best = np.inf
        for many in (2, 3, 4, 6, 8, 12):
            for shape in (1.0, 2.0, 3.0, 5.0):
                for to in np.arange(0.3, 1.01, 0.05):
                    t = [np.where(w < many, np.log(slowing(1 - w / many, to, shape)), 0) - y for w, y in ends]
                    c = np.minimum(np.abs(np.concatenate(t)), 0.5).sum() + 0.3 * abs(np.log(to))
                    if c < best - 1e-9:
                        best, out = c, dict(to=float(to), beats=many, shape=shape, marked=usual["marked"])
        if out["to"] > 0.99:
            out = dict(usual, to=1.0)
    if len(marked) > 6:
        x, v = np.array(marked).T
        c = [np.minimum(np.abs(np.log(slowing(x, to, 1.0)) - v), 0.5).sum() for to in np.arange(0.3, 1.01, 0.05)]
        out["marked"] = float(np.arange(0.3, 1.01, 0.05)[int(np.argmin(c))])
    return out


def _figures(data: list) -> dict:
    """% of a beat that the first of two notes in it gets beyond what is written."""
    more: dict[str, list[float]] = dict(dotted=[], pairs=[], triple=[])
    for p, r, *_ in data:
        r = np.asarray(r, float)
        sure = r[:, 2] >= SURE if r.shape[1] > 2 else np.ones(len(r), bool)
        q, s = r[sure, 0], r[sure, 1]
        for name, places in figures(p, p.beats()).items():
            for abc in places:
                i = [int(np.abs(q - v).argmin()) for v in abc]
                if all(abs(q[k] - v) < 0.02 for k, v in zip(i, abc)):
                    t = s[i]
                    more[name].append((t[1] - t[0]) / (t[2] - t[0]) - (abc[1] - abc[0]) / (abc[2] - abc[0]))
    return {k: 100 * float(np.median(v)) if len(v) >= 8 else 0.0 for k, v in more.items()}


def _rest(data: list, manner: dict, error: float, far: int = 12) -> dict:
    """What no rule explains, taken apart by how it hangs together from beat to beat: slow wandering, and single beats
    beside their place, which make one step longer and the next one shorter; `error` of these is the clock's."""
    sums, count, each = np.zeros(far), np.zeros(far), []
    for p, _, s, free in data:
        y = np.log(_told(p, manner, s) / s[:, 2])
        part = np.searchsorted([v[0] for v in p.tempi], s[:, 0] + 1e-6, "right")
        for k in np.unique(part):
            y[part == k] -= np.median(y[part == k])
        y = np.clip(y, -0.4, 0.4)
        ok = free & (np.append(s[1:, 0], np.inf) - s[:, 1] < 1e-3)
        each.append(s[free, 2])
        for d in range(min(far, len(ok))):
            i = np.flatnonzero(ok[:len(ok) - d] & ok[d:]) if d else np.flatnonzero(ok)
            i = i[np.abs(s[i + d, 0] - s[i, 0] - d * np.median(s[:, 1] - s[:, 0])) < 0.5] if d else i
            sums[d] += (y[i] * y[i + d]).sum()
            count[d] += len(i)
    c = sums / np.maximum(count, 1)
    best, out = np.inf, dict(size=0.0, beats=4.0, loose=0.0)
    lag = np.arange(1, far)
    for beats in (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24):
        x = np.column_stack([np.exp(-lag / beats), -(lag == 1).astype(float)])
        x = np.vstack([[1, 2], x])
        b = np.linalg.lstsq(x, c, rcond=None)[0]
        b = np.maximum(b, 0)
        e = float(((c - x @ b) ** 2).sum())
        if e < best:
            best, out = e, dict(size=100 * float(np.sqrt(b[0])), beats=float(beats),
                                loose=float(np.sqrt(b[1]) * np.median(np.concatenate(each))))
    return out | dict(loose=1000 * max(0.0, out["loose"] ** 2 - error ** 2) ** 0.5)


def whole(mine: list[Played], usual: list[list[Played]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every stretch between two tempi of the scores: the logarithm of the tempo against MIDDLE, as taken and as the
    others take it on the average, and in how many beats it was heard (16 at least)."""
    x, y, w = [], [], []
    for (p, rows), others in zip(mine, usual):
        a, s = settle(p, rows), steps(p, rows)
        base = [settle(q, r) for q, r in others]
        for i, (q, v) in enumerate(a.tempi):
            end = a.tempi[i + 1][0] if i + 1 < len(a.tempi) else a.end
            many = int(((s[:, 0] >= q - 1e-6) & (s[:, 1] <= end + 1e-6)).sum())
            unit = next(phrases.beat(b[2]) for b in reversed(p.bars) if b[0] <= q + 1e-6)
            if many >= 16 and base:
                x.append(np.mean([np.log(b.tempi[i][1] / unit / MIDDLE) for b in base]))
                y.append(np.log(v / unit / MIDDLE))
                w.append(min(many, 100))
    return np.array(y), np.array(x), np.array(w, float)


def pace(mine: list[Played], usual: list[list[Played]]) -> dict[str, float]:
    """The whole tempo against others who play the same pieces: % faster, and by which power fast is faster."""
    y, x, w = whole(mine, usual)
    table = np.column_stack([np.ones(len(x)), x])
    a, near = (table * w[:, None]).T, 0.01 * w.sum()
    b = np.linalg.solve(a @ table + np.diag([0.0, near]), a @ y + np.array([0.0, near]))
    return dict(faster=round(100 * float(b[0]), 2), contrast=round(float(b[1]), 3))


def compare(p: Piece, rows: np.ndarray, manner: dict | None, places: str = "beats") -> tuple[np.ndarray, np.ndarray]:
    """Logarithm of the tempo from step to step, as played and as the habits tell it, both about the usual tempo of
    every stretch between two tempi of the score."""
    p = settle(p, rows)
    s = steps(p, rows) if places == "beats" else bars(p, rows)
    one = np.array([r[1] for r in (p.beats() if places == "beats" else p.bars)])
    at = np.array([r[0] for r in (p.beats() if places == "beats" else p.bars)])
    s = s[s[:, 1] - s[:, 0] < 1.01 * one[np.searchsorted(at, s[:, 0] + 1e-3) - 1]]  # not over a place nobody heard
    played = np.log(60 * (s[:, 1] - s[:, 0]) / s[:, 2])
    told = np.log(60 * (s[:, 1] - s[:, 0]) / _told(p, manner or dict(habits={}), s))
    part = np.searchsorted([v[0] for v in p.tempi], s[:, 0] + 1e-6, "right")
    for k in np.unique(part):
        on = part == k
        played[on] -= played[on].mean()
        told[on] -= told[on].mean()
    return played, told


def explained(played: list[Played], manner: dict) -> dict[str, float]:
    """Share of the variation of the tempo that the habits explain, from beat to beat and from bar to bar."""
    out = {}
    for places in ("beats", "bars"):
        a, b = (np.concatenate(v) for v in zip(*(compare(p, r, manner, places) for p, r in played)))
        out[f"explained_{places}"] = round(float(1 - ((a - b) ** 2).sum() / (a ** 2).sum()), 3)
    return out


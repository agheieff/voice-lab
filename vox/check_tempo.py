"""Do habits of tempo say something about a performer? Read from some of the pieces, tried on the others.

    t = tried(pieces, played)
    held_out(list(played), t)       # what is explained of pieces left out, by whose habits
    whose(t, list(played))          # a clock nobody has seen: whose habits fit it best?
    lively(steps)                   # how a clock moves, to be compared with played ones

pieces: {name: Piece}; played: {performer: {name of the piece: rows of a clock}}.
"""

from __future__ import annotations

import numpy as np

from .tempo import Piece, mixed
from .tempo_read import compare, pace, read, whole

Played = dict[str, dict[str, np.ndarray]]


def parts(names: list[str], many: int = 4) -> list[list[str]]:
    """The pieces dealt out to so many hands."""
    return [sorted(names)[i::many] for i in range(many)]


def share(a: np.ndarray, b: np.ndarray) -> float:
    """How much of the variation in a is explained by b."""
    return float(1 - ((a - b) ** 2).sum() / (a ** 2).sum())


def habits(pieces: dict[str, Piece], played: Played, leave: list[str], strict: float = 1.0) -> dict[str, dict]:
    """The habits of everybody without the pieces in `leave`, each read as a departure from the average of the others,
    and under "others of NAME" those averages."""
    rows = {w: [(pieces[k], r) for k, r in x.items() if k not in leave] for w, x in played.items()}
    alone = {w: read(x) for w, x in rows.items()}
    out = {}
    for who in played:
        out["others of " + who] = mixed([m for w, m in alone.items() if w != who])
        out[who] = read(rows[who], toward=out["others of " + who], strict=strict)
    return out


def tried(pieces: dict[str, Piece], played: Played, many: int = 4, strict: float = 2.0, places: str = "beats") -> dict:
    """{(piece, performer, habits): (as played, as told)} for pieces those habits were not read from."""
    out = {}
    for leave in parts(sorted(pieces), many):
        h = habits(pieces, played, leave, strict)
        for who in played:
            for k in leave:
                if k in played[who]:
                    for name in [*played, "others of " + who]:
                        out[k, who, name] = compare(pieces[k], played[who][k], h[name], places)
    return out


def tried_whole(pieces: dict[str, Piece], played: Played, many: int = 4) -> dict:
    """The same for the whole tempo: as taken, and as the habit called pace tells it, in the logarithm, one value for
    every stretch between two tempi of the score. The usual tempo is the average of all, the one in question too."""
    out = {}
    for leave in parts(sorted(pieces), many):
        def rows(who: str, ks: list[str]) -> tuple[list, list]:
            ks = [k for k in ks if k in played[who]]
            return ([(pieces[k], played[who][k]) for k in ks],
                    [[(pieces[k], x[k]) for x in played.values() if k in x] for k in ks])

        rest = [k for k in pieces if k not in leave]
        h = {w: pace(*rows(w, rest)) for w in played}
        for who in played:
            for k in leave:
                if k in played[who]:
                    y, usual, _ = whole(*rows(who, [k]))
                    for w in played:
                        out[k, who, w] = (y, h[w]["faster"] / 100 + h[w]["contrast"] * usual)
    return {key: v for key, v in out.items() if len(v[0])}


def held_out(performers: list[str], tried: dict) -> dict[str, dict[str, float]]:
    """Share explained of the pieces left out: by the performer's own habits, by the average of the others, and by
    another performer's (the mean over all of them). No rubato at all explains 0."""
    out = {}
    for who in performers:
        def by(name: str) -> float:
            a, b = zip(*(v for (_, w, n), v in tried.items() if w == who and n == name))
            return share(np.concatenate(a), np.concatenate(b))

        out[who] = dict(own=by(who), average=by("others of " + who),
                        another=float(np.mean([by(w) for w in performers if w != who])))
    return out


def whose(tried: dict, performers: list[str], together: int = 1, seed: int = 0) -> tuple[float, float, int]:
    """Share of clocks (or of `together` clocks of one performer) whose own habits fit best; by chance; how many."""
    rng, right, count = np.random.default_rng(seed), 0, 0
    miss = {key: float(((a - b) ** 2).sum()) for key, (a, b) in tried.items()}
    for who in performers:
        ks = sorted({k for k, w, _ in tried if w == who})
        rng.shuffle(ks)
        for i in range(0, len(ks) - together + 1, together):
            costs = [sum(miss[k, who, n] for k in ks[i:i + together]) for n in performers]
            right += performers[int(np.argmin(costs))] == who
            count += 1
    return right / max(count, 1), 1 / len(performers), count


def lively(s: np.ndarray) -> dict[str, float]:
    """How the tempo of a clock moves, from its steps (vox.tempo_read.steps): spread in %, how alike two beats in a row
    are, and the change from one beat to the next that only one in twenty exceeds, in %."""
    y = np.log((s[:, 1] - s[:, 0]) / s[:, 2])
    y = y - np.median(y)
    on = np.abs(s[1:, 0] - s[:-1, 1]) < 1e-3
    d = np.diff(y)[on]
    return dict(spread=100 * float(y.std()), alike=float(np.corrcoef(y[:-1][on], y[1:][on])[0, 1]),
                change=100 * float(np.quantile(np.abs(d), 0.95)), largest=100 * float(np.abs(d).max()))

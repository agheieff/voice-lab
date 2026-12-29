"""The second half: thirty seconds of a recording are read; how well do they foretell the next thirty?

    python -m vox.second time CASES...          CASES: files or a folder, see SECOND.md

For every number of a section four misses, the middle over all recordings:
    usual    what one expects without having heard anything, from other pieces
    read     what the first half said, taken at its word
    filled   the first half as far as it is sure, the rest as usual (like.fill): this is what one would use
    itself   how far the second half would be from itself, because it is short and measured with errors. Nobody can do
             better than that
    won      how much of the way from usual to itself is gone by listening: 0 % nothing, 100 % all there is
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import numpy as np

from .like import Case, case, fill


def gap(x: float, y: float, how: str) -> float:
    """How far two values are apart: a ratio in %, everything else as it is."""
    return 100 * float(np.log(x / y)) if how == "ratio" else float(x - y)


def _mean(rows: Sequence[tuple[float, float]], how: str) -> tuple[float, float]:
    """What the performances have in common, and by how much they really differ, their errors taken out."""
    x, e = np.array(rows, float).T
    if how == "ratio":
        x, e = np.log(x), e / x
    much = max(np.var(x) - np.median(e) ** 2, 0.0)
    w = 1 / (much + e ** 2 + 1e-9)
    m = float((w * x).sum() / w.sum())
    return (float(np.exp(m)) if how == "ratio" else m), float(np.sqrt(much))


def usual(section: ModuleType, others: list[tuple[Case, float, float, dict]], c: Case, a: float, b: float,
          state=None) -> tuple[dict, dict]:
    """What to expect of a recording nobody has heard, and by how much one would be wrong."""
    same = [r for r in others if r[0].kind == c.kind] or others
    want, differ = {}, {}
    guessed = section.guess(state, c, a, b) if hasattr(section, "guess") else {}
    for k, (_, how) in section.NUMBERS.items():
        rows = [r[3][k] for r in same if k in r[3]]
        if len(rows) > 3:
            want[k], differ[k] = _mean(rows, how)
        if k in guessed:
            want[k] = guessed[k]
            far = [(gap(r[3][k][0], g, how) / (100 if how == "ratio" else 1), r[3][k][1] / (
                r[3][k][0] if how == "ratio" else 1)) for r in same if k in r[3]
                   and (g := r[4].get(k)) is not None] if len(same[0]) > 4 else []
            if far:
                x, e = np.array(far).T
                differ[k] = float(np.sqrt(max(np.median(np.abs(x)) ** 2 * 2.2 - np.median(e) ** 2, 1e-6)))
    return want, differ


def table(section: ModuleType, cases: list[Case], long: float = 30.0) -> tuple[dict, dict]:
    """{number: rows of misses usual, read, filled, itself}, and the same for what is made of them."""
    pairs = [(c, *w, section.read(c, w[0], w[1]), section.read(c, w[1], w[2])) for c in cases for w in c.halves(long)]
    out: dict[str, list] = {k: [] for k in section.NUMBERS}
    made: dict[str, list] = {}
    pieces = sorted({p[0].piece for p in pairs})
    fold = {p: k % 5 for k, p in enumerate(pieces)}  # what is usual is learnt from other pieces
    for f in range(5):
        rest = [p for p in pairs if fold[p[0].piece] != f]
        state = section.learn([c for c in cases if fold.get(c.piece, -1) != f]) if hasattr(section, "learn") else None
        known = [(c, a, b, x, section.guess(state, c, a, b) if hasattr(section, "guess") else {})
                 for c, a, b, _, x, _ in rest]
        for c, a, b, e, one, two in pairs:
            if fold[c.piece] != f:
                continue
            want, differ = usual(section, known, c, b, e, state)
            full = fill(want, one, differ, section.NUMBERS)
            for k, (_, how) in section.NUMBERS.items():
                if k in one and k in two and k in want:
                    y, err = two[k]
                    noise = 100 * err / y if how == "ratio" else err
                    out[k].append([abs(gap(want[k], y, how)), abs(gap(one[k][0], y, how)), abs(gap(full[k], y, how)),
                                   0.6745 * noise])
            if hasattr(section, "results"):
                own = want | {k: v[0] for k, v in two.items()}  # as if the second half itself had been read
                plain = want | {k: v[0] for k, v in one.items()}
                every = [section.results(c, x, b, e) for x in (want, plain, full, own)]
                for k in every[0]:
                    made.setdefault(k, []).append([x[k] for x in every])
    return {k: np.array(v) for k, v in out.items() if v}, {k: np.array(v) for k, v in made.items()}


def show(rows: dict[str, np.ndarray], units: dict[str, str]) -> str:
    lines = [f"{'':24}{'unit':>8}{'n':>6}{'usual':>9}{'read':>9}{'filled':>9}{'itself':>9}{'won':>7}"]
    for k, x in rows.items():
        u, r, f, i = np.median(x, 0)
        won = f"{100 * (u - f) / (u - i):.0f} %" if u > i else "-"
        lines.append(f"{k:24}{units.get(k, ''):>8}{len(x):6}{u:9.3g}{r:9.3g}{f:9.3g}{i:9.3g}{won:>7}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("section", help="time, pitch ...: vox/like_SECTION.py")
    p.add_argument("cases", nargs="+", type=Path)
    p.add_argument("--long", type=float, default=30.0, help="seconds that are read, and that are foretold")
    o = p.parse_args()
    section = importlib.import_module(f"{__package__}.like_{o.section}")
    files = [f for x in o.cases for f in (sorted(x.glob("*.json")) if x.is_dir() else [x])]
    cases = [case(f) for f in files]
    units = {k: "%" if how == "ratio" else u for k, (u, how) in section.NUMBERS.items()}
    for kind in ([None] if len({c.kind for c in cases}) == 1 else [None, *sorted({c.kind for c in cases})]):
        some = [c for c in cases if kind in (None, c.kind)]
        a, b = table(section, some, o.long)
        print(f"\n{kind or 'all'}: {len(some)} recordings of {len({c.piece for c in some})} pieces")
        print(show(a, units))
        if b:
            print("what is made with these numbers, against what was played")
            print(show(b, getattr(section, "RESULTS", {})))


if __name__ == "__main__":
    main()

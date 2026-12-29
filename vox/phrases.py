"""Where a melody divides: sections, phrases, half-phrases.

A new phrase begins where the melody rests, stays or takes breath, where the words have a stop, and where the last one
has lasted long enough. How long that is follows from the tempo: two, four or eight bars, whatever is nearest to seven
seconds. A guess, to be corrected by hand where it is wrong (see "phrases" in vox/tempo_hand.py).
"""

from __future__ import annotations

import numpy as np

Bar = tuple[float, float, str]  # first quarter, length in quarters, time signature
Group = tuple[float, float, float]  # first quarter, last quarter, how much it takes part (1)
SECONDS = 7.0


def _two(sign: str) -> tuple[int, int]:
    top, under = sign.split("/")
    return sum(map(int, top.split("+"))), int(under)  # 3+2/8


def beat(sign: str) -> float:
    """Quarters in one beat of a time signature: a dotted quarter in 6/8, a half in 2/2."""
    top, under = _two(sign)
    return 4 / under * (3 if under >= 8 and top % 3 == 0 else 1)


def full(sign: str) -> float:
    """Quarters in a full bar."""
    top, under = _two(sign)
    return 4 * top / under


def _divide(at: np.ndarray, strong: np.ndarray, end: float, usual: float, firm: float) -> list[int]:
    """Indices into `at` (rising, the first one fixed) where groups of about `usual` quarters begin."""
    n = len(at)
    edge = np.append(at, end)
    best, came = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = 0.0
    for j in range(1, n + 1):
        size = np.maximum(edge[j] - edge[:j], 1e-3) / usual
        price = best[:j] + firm * np.log2(size) ** 2 - (strong[j] if j < n else 0.0)
        came[j] = int(price.argmin())
        best[j] = price[came[j]]
    out, j = [], n
    while j > 0:
        j = int(came[j])
        out.append(j)
    return out[::-1]


def strength(notes: list[dict]) -> np.ndarray:
    """How much every note sounds like the beginning of something new, 0 to about 4."""
    q, d = (np.array([n[k] for n in notes], float) for k in ("q", "dur"))
    gap = np.diff(q, prepend=q[0] - 1)
    rest = np.maximum(0, np.append(0, q[1:] - q[:-1] - d[:-1]))
    out = np.zeros(len(q))
    for i in range(1, len(q)):
        around = np.median(gap[max(1, i - 8):i + 9])
        out[i] = min(1.5, 0.6 * max(0.0, np.log2(gap[i] / max(around, 0.05)))) + min(1.5, 1.5 * rest[i])
        before = notes[i - 1]
        out[i] += 1.0 * bool(before.get("stop")) + 1.5 * bool(before.get("breath"))
        if before.get("join") or (notes[i].get("lyric") is None and any("lyric" in n for n in notes[max(0, i - 4):i])
                                  and rest[i] < 0.1):
            out[i] -= 2.0  # not inside a word or a melisma
    return out


def guess(notes: list[dict], bars: list[Bar], quarter: float = 1.0, known: list[Group] | None = None
          ) -> dict[str, list[Group]]:
    """section, phrase and half: rows of first and last quarter and 1. notes as score.build takes them, the melody;
    bars: every bar in order; quarter: how long a quarter lasts in seconds, roughly; known: the phrases, if they are."""
    notes = [n for n in notes if not n.get("rest")]
    start, end = bars[0][0], bars[-1][0] + bars[-1][1]
    length = float(np.median([b[1] for b in bars]))
    many = 2.0 ** np.clip(np.round(np.log2(SECONDS / (length * quarter))), 0, 3)  # bars in a phrase
    first = np.array([b[0] for b in bars])
    # where nothing is sung a phrase may begin with any bar
    at = {float(start): 0.0}
    s = strength(notes) if notes else np.zeros(0)
    for n, v in zip(notes, s):
        near = first[np.abs(first - n["q"]).argmin()]
        near = max(near, start)
        shift = abs(n["q"] - near) / length  # an upbeat is as good as the bar line, the middle of a bar is not
        if n["q"] > start + 1e-6:
            at[float(n["q"])] = float(v) - 1.2 * max(0.0, shift - 0.3) + 0.3 * (shift < 0.01)
    spans = np.array([[n["q"], n["q"] + n["dur"]] for n in notes]) if notes else np.zeros((0, 2))
    for q in first[1:]:
        if not ((spans[:, 0] < q + 1.5 * length) & (spans[:, 1] > q - 1.5 * length)).any():
            at.setdefault(float(q), 0.3)
    q = np.array(sorted(at))
    v = np.array([at[x] for x in q])
    out = {}
    if known:
        cut = [int(np.abs(q - a).argmin()) for a, *_ in known]
        out["phrase"] = list(known)
    else:
        cut = _divide(q, v, end, many * length, 1.5)
        out["phrase"] = [(float(a), float(b), 1.0) for a, b in zip(q[cut], np.append(q[cut], end)[1:])]
    edge = np.array([a for a, *_ in out["phrase"]] + [end])
    half = []
    for a, b, w in out["phrase"]:
        inside = np.flatnonzero((q > a + 0.25 * (b - a)) & (q < b - 0.25 * (b - a)))
        if len(inside):
            m = q[inside[(v[inside] - 6 * np.abs((q[inside] - a) / (b - a) - 0.5)).argmax()]]
            half += [(float(a), float(m), w), (float(m), float(b), w)]
        else:
            half.append((float(a), float(b), 0.0))  # nothing to divide
    out["half"] = half
    big = _divide(edge[:-1], v[cut], end, 4 * many * length, 0.8)
    edge = np.append(edge[big], end)
    out["section"] = [(float(a), float(b), 1.0) for a, b in zip(edge, edge[1:])]
    return out


def square(bars: list[Bar], many: int = 4, start: int = 0) -> dict[str, list[Group]]:
    """The same for music of which only the bars are known: `many` bars a phrase, four phrases a section."""
    q = np.array([b[0] for b in bars] + [bars[-1][0] + bars[-1][1]])

    def every(k: int) -> list[Group]:
        i = sorted({0, *range(start % k, len(q) - 1, k), len(q) - 1})
        return [(float(q[a]), float(q[b]), 1.0) for a, b in zip(i, i[1:])]

    return dict(section=every(4 * many), phrase=every(many), half=every(max(1, many // 2)))

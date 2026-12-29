"""Ornaments of a recording, as the numbers of ornament.py.

    python -m vox.ornament_read RECORDING --lang fr --words "ah ! que mon sort est doux" [--key -1]

prints every note on which something is heard. From inside: note(), of a pitch line over one note whose place, pitch
and next steps are known.

A shake is found by its turns: the places where the line goes up and down in quick succession, by more than a singer's
vibrato and not around the written note but above it. Whether a wide swing just over the note is a trill or a vibrato
no line can tell for certain; `sure` says how much speaks for a trill.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import find_peaks

from .audio import FPS
from .ornament import KINDS

if TYPE_CHECKING:
    from .chain import Link

QUICK = (0.035, 0.17)  # seconds from the top of a swing to its bottom
SWING = 90  # cents, the least a turn goes up or down
FAR = 550  # cents beside the note; what is farther is a slip of the tracker or another voice
NEAR = 0.5  # share of a step up to which a pitch counts as the lower note


def clean(y: np.ndarray, far: float = FAR) -> tuple[np.ndarray, float]:
    """The line without its holes, and the share of it that was there."""
    y = np.asarray(y, float)
    ok = np.isfinite(y) & (np.abs(y) < far)
    if ok.sum() < 5:
        return np.zeros(len(y)), 0.0
    i = np.arange(len(y))
    return np.interp(i, i[ok], y[ok]), float(ok.mean())


def _top(t: np.ndarray, y: np.ndarray, i: int) -> tuple[float, float]:
    """An extreme between the frames, by the parabola through three of them."""
    if not 0 < i < len(y) - 1:
        return float(t[i]), float(y[i])
    a, b, c = y[i - 1:i + 2]
    k = a - 2 * b + c
    d = 0.5 * (a - c) / k if abs(k) > 1e-9 else 0.0
    d = float(np.clip(d, -0.5, 0.5))
    return float(t[i] + d * (t[1] - t[0])), float(b - 0.25 * (a - c) * d)


def turns(t: np.ndarray, y: np.ndarray, least: float = SWING) -> list[tuple[float, float, int]]:
    """Seconds, cents and 1 or -1 of the tops and bottoms, one after the other."""
    up, down = (find_peaks(np.pad(s * y, 1, constant_values=-1e4), prominence=0.6 * least)[0] - 1 for s in (1, -1))
    rows = sorted([(int(i), 1) for i in up] + [(int(i), -1) for i in down])
    out: list[tuple[int, int]] = []
    for i, s in rows:
        if out and out[-1][1] == s:  # of two tops the higher
            if s * y[i] > s * y[out[-1][0]]:
                out[-1] = (i, s)
        else:
            out.append((i, s))
    return [(*_top(t, y, i), s) for i, s in out]


def shake(rows: list[tuple[float, float, int]], up: float = 200, least: float = SWING) -> tuple[int, int]:
    """From which to which of the turns it goes quickly and widely up and down, the longest such stretch. A turn comes
    down past the middle of the step; what stays above it is a vibrato on the upper note."""
    best, a = (0, 0), 0
    for i in range(1, len(rows) + 1):
        good = i < len(rows) and QUICK[0] <= rows[i][0] - rows[i - 1][0] <= QUICK[1] \
            and abs(rows[i][1] - rows[i - 1][1]) >= least and min(rows[i][1], rows[i - 1][1]) < NEAR * up
        if not good:
            if i - a > best[1] - best[0]:
                best = (a, i)
            a = i
    return best


def note(y: np.ndarray, long: float, up: float = 200, down: float = -200, after: float | None = None,
         before: float | None = None, loud: np.ndarray | None = None, t: np.ndarray | None = None
         ) -> tuple[dict[str, dict], dict]:
    """What is heard on one note, as ornament.py takes it, and facts about it.

    y: cents beside the written note, a frame each, nan where there is no pitch; t: their seconds after the vowel
    begins, from 0 on if not given; long: seconds of the note; up, down: cents to the next steps of the key; after,
    before: cents to the notes beside it, if they are joined; loud: dB."""
    t = (np.arange(len(y)) + 0.5) / FPS if t is None else t
    y, there = clean(y)
    q = (t >= -0.02) & (t <= long + 0.02)
    if q.sum() < 8 or there < 0.7:
        return {}, dict(there=round(there, 2))
    if t[1] - t[0] < 0.009:  # finer than the frames of the voice
        y = np.convolve(np.pad(y, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    t, y = t[q], y[q]
    lv = None if loud is None else np.asarray(loud, float)[q]
    facts: dict = dict(there=round(there, 2))
    rows = turns(t, y)
    a, b = shake(rows, up)
    part = rows[a:b]
    if len(part) >= 4:  # a top or bottom at the very edge is only where the line was cut
        if part[0][0] < 0.02:
            part = part[1:]
        if part[-1][0] > long - 0.01:
            part = part[:-1]
    if len(part) >= 3:
        tops = np.array([v for _, v, s in part if s > 0])
        lows = np.array([v for _, v, s in part if s < 0])
        top, low = float(np.median(tops)), float(np.median(lows))
        at = np.array([x for x, *_ in part])
        rate = 0.5 * (len(at) - 1) / (at[-1] - at[0])
        held = float(np.median(y[(t > min(0.05, 0.3 * at[0])) & (t < max(at[0] - 0.6 / rate, 0.08))])) \
            if at[0] - 0.6 / rate > 0.1 else None
        above = held is not None and held > NEAR * up
        facts |= dict(top=round(top), low=round(low), turns=round(0.5 * (len(at) - 1), 1), rate=round(rate, 2),
                      held=None if held is None else round(held), above=above)
        # a vibrato lies evenly around its note, a trill above it; and a held upper note speaks for one
        lies = float(np.clip((0.5 * (top + low) / up - 0.08) / 0.25, 0, 1))
        wide = float(np.clip((top - low - 180) / 120, 0, 1))
        facts["sure"] = round(min(1.0, 0.6 * lies + 0.4 * above + 0.2 * wide), 2)
        if facts["sure"] >= (0.3 if above else 0.5) and top > 0.45 * up:
            return dict(trill=_trill(t, y, lv, long, up, down, after, part, rate, top, low, held, above)), facts
    return _leans(t, y, lv, long, up, down, before, facts)


def _pace(at: np.ndarray) -> tuple[float, float]:
    """Turns a second at the first of these tops and bottoms, and by what factor it changes up to the last."""
    u, k = (at - at[0]) / (at[-1] - at[0]), np.arange(len(at)) / 2
    best = (np.inf, 0.0, 0.0)
    for bend in np.linspace(-0.7, 0.7, 57) if len(at) >= 6 else (0.0,):
        g = (np.exp(bend * u) - 1) / bend if abs(bend) > 1e-6 else u
        c, *_ = np.linalg.lstsq(np.stack([np.ones(len(u)), g], 1), k, rcond=None)
        far = float(np.sum((c[0] + c[1] * g - k) ** 2)) + 6e-4 * len(at) * bend ** 2 + 1e-9
        best = min(best, (far, float(c[1]), float(bend)))
    return best[1] / (at[-1] - at[0]), float(np.exp(best[2]))


def _opens(small: list, part: list, half: float) -> tuple[list, float]:
    """A trill from the main note that opens little by little: its small first turns, half a turn apart, put before
    those found, and the seconds until it is as wide as it gets."""
    for x in reversed([q for q in small if q[0] < part[0][0] - 0.02]):
        if x[2] == part[0][2] or not 0.6 * half < part[0][0] - x[0] < 1.45 * half or abs(x[1] - part[0][1]) < 55:
            break
        part = [x, *part]
    far = np.array([[x, abs(v - w)] for (x, v, _), (_, w, _) in zip(part[1:], part)])
    if len(far) < 6:
        return part, 0.0
    wide = far[:, 1] / np.median(far[len(far) // 2:, 1])
    if np.median(wide[:2]) > 0.8:
        return part, 0.0
    return part, float(far[np.flatnonzero(wide > 0.85)[0], 0] - part[0][0]) + 0.5 * half


def _ending(t, y, long, from_, low, down, after) -> tuple[str, float, float]:
    """How it ends, from when on, and for how long the voice stays there."""
    q = (t > from_) & (t < long)
    x, w = t[q], y[q]
    if len(w) < 3:
        return "plain", long, 0.0
    end = float(np.median(w[-max(3, int(0.04 * FPS)):]))
    if after and abs(after) > 80 and abs(end - after) < 0.4 * abs(after):
        k = np.flatnonzero(np.abs(w - after) > 0.5 * abs(after))
        begin = x[k[-1]] if len(k) else x[0]
        if long - begin > 0.05:
            return "anticipate", begin, long - begin
    under = np.flatnonzero(w < min(0.55 * down, low - 50))
    if len(under) > 1 and end > 0.5 * down:
        begin = x[under[0]] - 0.01
        return "turn", begin, 2 * min((under[-1] - under[0] + 3) / FPS, long - begin)
    left = long - from_
    return ("stop", from_, left) if left > 0.08 else ("plain", long, 0.0)


def _trill(t, y, lv, long, up, down, after, part, rate, top, low, held, above) -> dict:
    deep = [k for k, (_, v, s) in enumerate(part) if s < 0 and v < min(0.55 * down, low - 60) and k > 2]
    part = part[:deep[0]] if deep else part  # the note under it, of a turn or of the next note
    above = above or held is None and y[0] > NEAR * up and part[0][2] < 0
    if len(part) > 3 and part[0][2] == (1 if above else -1):  # the highest place of the held note is no turn
        part = part[1:]
    if len(part) > 3 and part[-1][0] - part[-2][0] > 1.35 * np.median(np.diff([x for x, *_ in part])):
        part = part[:-1]
    part, grow = (part, 0.0) if above else _opens(turns(t, y, 60), part, 0.5 / rate)
    at = np.array([x for x, *_ in part])
    first, quicken = _pace(at)

    def phase(z: float) -> float:
        return float(np.arccos(np.clip((z - 0.5 * (top + low)) / (0.5 * (top - low)), -1, 1))) / (2 * np.pi)

    s0 = max(0.0, at[0] - ((0.5 - phase(up)) if above else phase(0.0)) / first)
    end, s1, last = _ending(t, y, long, at[-1] + 0.2 / rate, low, down, after)
    rate = first
    d = dict(begin="above" if above else "main", hold=round(s0 / long, 3) if s0 > 0.06 else 0.0,
             most=round(1000 * s0) if s0 > 0.06 else 0, rate=round(rate, 2), quicken=round(quicken, 2),
             to=round(up), over=round(top - up), under=round(-low), grow=round(1000 * grow),
             end=end, last=round(1000 * last))
    if lv is not None:
        inside, hold = (t > s0) & (t < s1), (t > 0.05) & (t < s0 - 0.05)
        rest = t > s1 + 0.03
        usual = lv[rest] if rest.sum() > 5 else lv[inside]
        d["level"] = round(float(np.median(lv[inside]) - np.median(usual)), 1)
        if hold.sum() > 4:
            d["weight"] = round(float(np.median(lv[hold]) - np.median(lv[inside])) + d["level"], 1)
        x, w = y[inside] - y[inside].mean(), lv[inside] - np.convolve(
            np.pad(lv[inside], 6, mode="edge"), np.ones(13) / 13, "valid")
        d["swing"] = round(float((x * w).sum() / max(1e-9, (x * x).sum())) * 0.5 * (top - low), 1)
    if held is not None and above:
        q = (t > 0.05) & (t < s0 - 0.05)
        if q.sum() > 12:
            d["still"] = round(float(np.clip(1 - 2.8 * np.std(y[q] - np.polyval(np.polyfit(t[q], y[q], 1), t[q]))
                                             / 110, 0, 1)), 2)  # against the vibrato of a soloist
    return d


def _leans(t, y, lv, long, up, down, before, facts) -> tuple[dict, dict]:
    """No shake: a first note that is held above or below, or a quick touch of the next step."""
    s = np.convolve(np.pad(y, 3, mode="edge"), np.ones(7) / 7, "valid")
    i = np.flatnonzero(t > 0.02)[0]
    for step, side in ((up, "above"), (down, "below")):
        rel = s / step  # 1 on the other note, 0 on the written one
        on = rel > NEAR
        first = next((k for k in range(i, min(len(s), i + int(0.07 * FPS))) if on[k]), None)
        if first is None:
            continue
        end = next((k for k in range(first, len(s)) if not on[k]), len(s))
        lasts, rest = t[min(end, len(t) - 1)], s[end:]
        level = float(np.median(rel[first:end]))
        # it has to stand there, not only pass on its way from the note before, and the written note has to come
        touched = lasts < 0.18 and abs(y[0]) < 0.35 * abs(step)  # it comes from the written note: a mordent
        if touched or lasts < 0.09 or lasts > long - 0.06 or not 0.6 < level < 1.7 or len(rest) < 4 \
                or np.median(np.abs(rest)) > 0.5 * abs(step):
            continue
        d = dict(side=side, to=round(step), hold=round(lasts / long, 3), most=round(1000 * lasts))
        a, b = (np.flatnonzero(v)[0] if (v := rel[first:] < x).any() else None for x in (0.8, 0.2))
        if a is not None and b is not None and b > a:
            d["slide"] = round(1000 * (b - a) / FPS / 0.59)
        if lv is not None and end - first > 4 and len(rest) > 6:
            d["weight"] = round(float(np.median(lv[first:end]) - np.median(lv[end + 3:])), 1)
        return dict(appoggiatura=d), facts | dict(level=round(level, 2))
    rows = [(x, v, w) for x, v, w in turns(t, y, 110) if 0.02 < x < long - 0.05]
    dips = [k for k, (x, v, w) in enumerate(rows) if w < 0 and v < 0.6 * down
            and all(abs(rows[j][1]) < 0.35 * abs(down) for j in (k - 1, k + 1) if 0 <= j < len(rows))]
    if dips and len(dips) <= 3:
        x, v, _ = rows[dips[0]]
        low = np.flatnonzero((y < 0.5 * v) & (np.abs(t - x) < 0.15))
        one = 2 * len(low) / FPS
        if one > 0.05:
            return dict(mordent=dict(to=round(v), times=len(dips), ms=round(1000 * one),
                                     at=round(max(0.0, x - one / 2) / long, 3))), facts
    return {}, facts


def trillo(loud: np.ndarray, long: float, t: np.ndarray | None = None, y: np.ndarray | None = None) -> dict:
    """The repeated note, from the level: how often it closes, and how deeply. {} if it does not."""
    t = (np.arange(len(loud)) + 0.5) / FPS if t is None else t
    lv = np.asarray(loud, float)
    lows = find_peaks(-lv, prominence=3, distance=max(2, int(0.06 * FPS)))[0]
    lows = [i for i in lows if 0.03 < t[i] < long - 0.02]
    if len(lows) < 3:
        return {}
    at, gaps = t[lows], np.diff(t[lows])
    if np.median(gaps) > 0.4:
        return {}
    pace = 1 / gaps
    k = np.polyfit(np.linspace(0, 1, len(pace)), np.log(pace), 1)[0] if len(pace) > 3 else 0.0
    q = float(np.exp(np.clip(k, -1.2, 1.2)))
    tops = [lv[a:b].max() for a, b in zip([max(0, lows[0] - 8), *lows], [*lows, len(lv)]) if b > a]
    d = dict(hold=round(max(0.0, at[0] - 0.5 * gaps[0]) / long, 3), rate=round(float(np.median(pace)) / q ** 0.5, 2),
             quicken=round(q, 2), deep=round(float(np.median(tops) - np.median(lv[lows])), 1),
             last=round(1000 * max(0.0, long - at[-1] - 0.5 * gaps[-1])))
    if y is not None:
        base = np.nanmedian(y)
        d["dip"] = round(float(np.nanmedian([y[i] for i in lows]) - base))
    return d


def heard(row: list[Link], t: np.ndarray, x: np.ndarray, loud: np.ndarray, key: int | None = None
          ) -> list[tuple[Link, dict[str, dict], dict]]:
    """Every note of a recording with what is heard on it, see note(). x: cents above MIDI 0 at the seconds t. A trill
    that rests on its upper note first looks like two notes on one vowel: the two are then read as one."""
    from . import chain, score
    ends, out, k = chain.vowel_ends(row), [], 0

    def at(i: int, begin: float, up: int, down: int) -> tuple[dict[str, dict], dict]:
        n, off, more = row[i], ends[i], i + 1 < len(row) and row[i].end is None
        q = (t > begin - 0.03) & (t < off + 0.03)
        after = 100 * (row[i + 1].midi - n.midi) if more else None
        return note(x[q] - 100 * n.midi, off - begin, 100 * up, -100 * down, after, loud=loud[q], t=t[q] - begin)

    while k < len(row):
        n, m = row[k], row[k + 1] if k + 1 < len(row) else None
        if m and not m.ph and 1 <= n.midi - m.midi <= 2:
            got = at(k + 1, n.at, n.midi - m.midi, score.steps(m.midi, key)[1] if key is not None else 2)
            if "trill" in got[0]:
                out.append((replace(m, at=n.at), *got))
                k += 2
                continue
        out.append((n, *at(k, n.at, *(score.steps(n.midi, key) if key is not None else (2, 2)))))
        k += 1
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("recording", type=Path)
    a.add_argument("--lang", default="")
    a.add_argument("--words", default="")
    a.add_argument("--key", type=int, help="sharps, or flats as a negative number; without it a step is a whole tone")
    o = a.parse_args()
    from . import chain, example, take
    from .pack import label_frames
    e = example.listen(o.recording, o.lang, o.words, "cpu")
    ph = label_frames(e.clip, e.n)["ph"]
    t = (np.arange(e.n) + 0.5) / FPS
    x = 6900 + 1200 * np.log2(np.maximum(e.f0, 20) / 440) - 100 * e.tuning
    x = np.where((e.f0 > 0) & take.VOWEL[ph], x, np.nan)
    said = False
    for n, got, facts in heard(chain.links(e.clip), t, x, e.loud, o.key):
        for kind, d in got.items():
            said = True
            print(f"{n.at:7.2f} s  {take.name(n.midi):4s} {kind} "
                  + ", ".join(f"{p} {v}" for p, v in d.items() if v != KINDS[kind].get(p))
                  + (f"  (sure {facts['sure']})" if "sure" in facts else ""))
    if not said:
        print("no ornament was heard")


if __name__ == "__main__":
    main()

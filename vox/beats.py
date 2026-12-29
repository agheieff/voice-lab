"""When a recording comes to every beat of a score.

The score is turned into what should be heard (which pitches sound, which begin), the recording into what is heard,
and the two are laid on each other three times: roughly over the whole length, by harmony; then more finely, by harmony
and beginnings; and at last every beginning is put where exactly its own pitches rise, while the tempo from one to the
next stays near the tempo around it. The clock that comes out is what vox.tempo_read takes habits from.

notes: rows of first quarter, length in quarters, MIDI pitch and weight. Whoever leads the beat should weigh more than a
soloist, who is often beside it. Ties are to be joined, small notes left out.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import get_window

SR, HOP = 22050, 110  # about 5 ms
FPS = SR / HOP
LOW, HIGH = 36, 100  # semitones looked at
PARTIALS = ((0, 1.0), (12, 0.7), (19, 0.5), (24, 0.35), (28, 0.25))
CELL = 0.125  # quarters: the grid of the score in the first two rounds


def tuning(x: np.ndarray) -> float:
    """Semitones by which a recording lies above A = 440, between -0.5 and 0.5."""
    n = 8192
    at = np.linspace(0, max(0, len(x) - n), min(400, max(1, len(x) // n))).astype(int)
    s = np.abs(np.fft.rfft(np.stack([np.pad(x[a:a + n], (0, max(0, n - len(x) + a))) for a in at]) * np.hanning(n)))
    f = np.arange(s.shape[1]) * SR / n
    top = (s[:, 1:-1] > s[:, :-2]) & (s[:, 1:-1] > s[:, 2:]) & (f[1:-1] > 200) & (f[1:-1] < 1800)
    top &= s[:, 1:-1] > np.percentile(s, 97, axis=1, keepdims=True)
    i, k = np.nonzero(top)
    a, b, c = (np.log(s[i, k + d] + 1e-9) for d in (0, 1, 2))
    peak = (k + 1 + 0.5 * (a - c) / (a - 2 * b + c - 1e-12)) * SR / n
    z = (np.exp(0.5 * b) * np.exp(2j * np.pi * 12 * np.log2(peak / 440))).sum()
    return float(np.angle(z) / 2 / np.pi)


def semitones(x: np.ndarray, tune: float, size: int) -> np.ndarray:
    """(frames, LOW..HIGH) how strong every semitone is, HOP samples from one frame to the next."""
    n = len(x) // HOP + 1
    y = np.pad(x, (size // 2, size))
    f = np.arange(size // 2 + 1) * SR / size
    m = 69 + 12 * np.log2(np.maximum(f, 1) / 440) - tune
    want = np.arange(LOW, HIGH)
    wide = np.maximum(0.5, 0.8 * SR / size / (440 * 2 ** ((want - 69) / 12) * 0.0595))  # a bin is wider than a semitone
    g = np.maximum(0, 1 - np.abs(m[:, None] - want) / wide)
    g /= g.sum(0) + 1e-9
    w = get_window("hann", size)
    out = [np.abs(np.fft.rfft(np.stack([y[i * HOP:i * HOP + size] for i in range(a, min(n, a + 1024))]) * w)) ** 2 @ g
           for a in range(0, n, 1024)]
    return np.sqrt(np.concatenate(out)).astype("f4")


def _unit(v: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + floor)


def _fold(v: np.ndarray) -> np.ndarray:
    """Pitches to chroma, those below and above middle C apart, without their mean, at length 1."""
    pc, low = np.arange(LOW, HIGH) % 12, np.arange(LOW, HIGH) < 60
    out = np.stack([v[:, (pc == k) & half].sum(1) for half in (low, ~low) for k in range(12)], 1)
    out[:, :12] -= out[:, :12].mean(1, keepdims=True)
    out[:, 12:] -= out[:, 12:].mean(1, keepdims=True)
    return _unit(out)


def heard(x: np.ndarray, tune: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Of a recording at SR: harmony (frames, 24) and how much every semitone rises (frames, HIGH - LOW)."""
    tune = tuning(x) if tune is None else tune
    s = semitones(x, tune, 4096)
    usual = gaussian_filter1d(np.median(s, 1), 8 * FPS, mode="nearest")[:, None]
    harmony = _fold(uniform_filter1d(np.log1p(s / (usual + 1e-7)), 15, axis=0))
    q = semitones(x, tune, 1024)
    q = np.log1p(4 * q / (gaussian_filter1d(q, 8 * FPS, axis=0, mode="nearest") + 1e-7))
    k = 10  # the 50 ms after a moment against the 50 ms before it
    total = np.cumsum(np.pad(q, ((k + 1, k), (0, 0)), mode="edge"), 0)
    rise = np.maximum(total[2 * k:] - 2 * total[k:-k] + total[:-2 * k], 0) / k
    size = np.linalg.norm(rise, axis=1, keepdims=True)
    return harmony, rise / (0.3 * maximum_filter1d(size, int(1.5 * FPS), axis=0) + size + 1e-6)


def written(notes: np.ndarray, end: float) -> tuple[np.ndarray, np.ndarray]:
    """Of a score, for every CELL: harmony, and what begins in it (at length 1, or less where hardly anything does)."""
    n = int(np.ceil(end / CELL))
    sound, new = np.zeros((n, HIGH - LOW)), np.zeros((n, HIGH - LOW))
    for q, d, m, w in notes:
        a, b = int(round(q / CELL)), max(int(round(q / CELL)) + 1, int(round((q + d) / CELL)))
        if a >= n:
            continue
        for up, share in PARTIALS:
            k = int(m) + up - LOW
            if 0 <= k < HIGH - LOW:
                sound[a:b, k] += w * share * np.maximum(0.4, 0.93 ** np.arange(min(b, n) - a))
                new[a, k] += w * share
    return _fold(np.log1p(sound)), _unit(np.log1p(new), 0.7)


def rough(price: np.ndarray, pace: float, edge: float = 0.75) -> np.ndarray:
    """price (cells, frames): the frame at which every cell begins, and the end. A frame before the music or after it
    costs `edge`; the tempo may be anything from a fifth to about three times `pace` (frames a cell)."""
    n, m = price.shape
    stay = 0.12 * min(1.0, 1 / pace)
    d = np.full(n, 1e9)
    d[0] = price[0, 0]
    back = np.zeros((m, n), np.int8)
    ends = np.full(m, 1e9)
    for t in range(1, m):
        steps = np.stack([d + stay, np.r_[1e9, d[:-1]] + 0.01, np.r_[1e9, 1e9, d[:-2]] + 0.15,
                          np.r_[1e9, 1e9, 1e9, d[:-3]] + 0.35])
        back[t] = steps.argmin(0)
        d = steps[back[t], np.arange(n)]
        if edge * t < d[0]:
            d[0], back[t, 0] = edge * t, 0
        d += price[:, t]
        ends[t] = d[-1] + edge * (m - 1 - t)
    s, last = n - 1, int(ends.argmin())
    on = np.full(n + 1, last + 1)
    for t in range(last, -1, -1):
        on[s] = t
        k = int(back[t, s])
        for j in range(1, k):
            on[s - j] = t
        s -= k
    return on


class Near:
    """Rows of want @ heard, each only for the `wide` frames either side of where it is expected."""

    def __init__(self, want: np.ndarray, sound: np.ndarray, base: np.ndarray, wide: int) -> None:
        self.start, self.frames = np.round(base).astype(int) - wide, len(sound)
        i = np.clip(self.start[:, None] + np.arange(2 * wide + 1), 0, len(sound) - 1)
        self.v = np.stack([sound[k] @ w for k, w in zip(i, want.astype("f4"))])

    def at(self, row: int, t: np.ndarray) -> np.ndarray:
        return self.v[row][np.clip(t - self.start[row], 0, self.v.shape[1] - 1)]


def _steady(units: np.ndarray, base: np.ndarray, q: np.ndarray, gain: Near, total: Near, first: np.ndarray,
            reach: float = 2.0, hop: int = 4, loose: float = 0.1, most: float = 5.0) -> np.ndarray:
    """The frame of every beat in `units` (quarters), near `base`, so that the tempo changes little from beat to beat.

    That is what tells one bar from another where the same chord is struck again and again. Kept is, for every moment a
    beat may come at, the best way there for every length of the beat before. q, gain (events): what a beginning is
    worth; total (cells): how alike a cell and the sound are, summed up along the frames; first: the cell at every unit.
    loose: a change of tempo by this share costs half a point, a break `most`.
    """
    wide = int(reach * FPS / hop)
    start = np.round(base / hop).astype(int) - wide  # in hops
    size = 2 * wide + 1
    pace = np.log(_pace(units, base, 4 * float(np.median(np.diff(units)))))
    off = np.arange(-1.2, 1.2001, 0.05)
    v = np.exp(pace[0] + off)  # frames a quarter
    big = np.float32(1e6)
    on = np.searchsorted(q, units - 1e-6)
    here = np.abs(q[np.minimum(on, len(q) - 1)] - units) < 1e-3
    times = start[0] + np.arange(size)
    d = np.repeat((-(gain.at(on[0], times * hop) if here[0] else 0)
                   + big * ((times < 0) | (times * hop >= gain.frames)))[:, None], len(v), 1).astype("f4")
    back: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, len(units)):
        last, v = v, np.exp(pace[k - 1] + off)
        leap = np.minimum(0.5 * (np.log(last[:, None] / v[None]) / loose) ** 2, most).astype("f4")
        best = d[:, :, None] + leap[None]  # time, tempo before, tempo now
        of = best.argmin(1)
        ready = np.take_along_axis(best, of[:, None], 1)[:, 0]
        gap = units[k] - units[k - 1]
        length = np.maximum(1, np.round(v * gap / hop)).astype(int)
        now = start[k] + np.arange(size)
        before = now[:, None] - length[None]
        i = before - start[k - 1]
        ok = (i >= 0) & (i < size) & (before >= 0) & (now[:, None] * hop < gain.frames)
        c = np.where(ok, ready[np.clip(i, 0, size - 1), np.arange(len(v))], big)
        for e in range(on[k - 1] + here[k - 1], on[k]):  # what begins between the two beats
            c -= gain.at(e, (before + np.round((q[e] - units[k - 1]) / gap * length).astype(int)) * hop)
        if here[k]:
            c -= gain.at(on[k], now * hop)[:, None]
        cells = np.arange(first[k - 1], max(first[k], first[k - 1] + 1))
        for j, cell in enumerate(cells):
            a, b = ((before + np.round((j + u) / len(cells) * length).astype(int)) * hop for u in (0, 1))
            c -= 0.05 * (total.at(cell, b) - total.at(cell, a))
        back.append((of.astype(np.int16), length))
        d = c.astype("f4")
    t, j = np.unravel_index(int(d.argmin()), d.shape)
    out = np.zeros(len(units))
    out[-1] = (start[-1] + t) * hop
    for k in range(len(units) - 1, 0, -1):
        of, length = back[k - 1]
        t = int(np.clip(start[k] + t - length[j] - start[k - 1], 0, size - 1))
        j = of[t, j]
        out[k - 1] = (start[k - 1] + t) * hop
    return out


def _pace(q: np.ndarray, at: np.ndarray, wide: float = 1.0) -> np.ndarray:
    """Frames a quarter usually lasts around every place q, from the time of `wide` quarters either side."""
    grid = np.arange(q[0], q[-1] + 0.25, 0.25)
    t = np.interp(grid, q, at)
    k = max(1, round(4 * wide))
    t = np.r_[2 * t[0] - t[k:0:-1], t, 2 * t[-1] - t[-2:-k - 2:-1]] if len(t) > k + 1 else np.pad(t, k, mode="edge")
    v = median_filter(np.maximum((t[2 * k:] - t[:-2 * k]) / (k / 2), 2.0), 2 * k + 1, mode="nearest")
    v = np.exp(gaussian_filter1d(np.log(v), k / 2, mode="nearest"))
    mid = (q + np.append(q[1:], q[-1])) / 2
    return np.interp(mid, grid, v[:len(grid)])


def _lags(gain: np.ndarray, base: np.ndarray, usual: np.ndarray, loose: float, lag: np.ndarray, most: float
          ) -> np.ndarray:
    """For every event the lag (frames) with the best sum of gains. The time from one event to the next may leave
    `usual` by 4 frames and the share `loose` of it; more has a price, `most` or so at the most. gain (events, lags)."""
    n, wide = gain.shape
    d, back = -gain[0].astype(float), np.zeros((n, wide), np.int32)
    diff = lag[None] - lag[:, None]  # from (row) to (column)
    for i in range(1, n):
        length = base[i] - base[i - 1] + diff
        z = (length - usual[i - 1]) ** 2 / (16 + (loose * usual[i - 1]) ** 2)
        c = np.minimum(0.5 * z, most + 0.1 * np.sqrt(z)) + 1e3 * (length < 1)
        total = d[:, None] + c
        back[i] = total.argmin(0)
        d = total[back[i], np.arange(wide)] - gain[i]
    k = int(d.argmin())
    out = np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        out[i] = lag[k]
        k = back[i, k]
    return out


def clock(notes: np.ndarray, end: float, x: np.ndarray, tune: float | None = None, beat: float = 1.0,
          near: np.ndarray | None = None, trace: dict | None = None) -> np.ndarray:
    """Rows of quarter, second and how sure (0 to 1), one for every place in the score where notes begin, and the end.

    x: the recording at SR with nothing but this music in it, silence or noise at both ends. beat: quarters from one
    beat to the next. near: rows of quarter and second where the music is already known to be, give or take a second.
    A place is sure if its own pitches rise there and nowhere else nearby. trace, if given, receives how alike score and
    sound are (`alike`, for every CELL) and the frames after every round (`stages`).
    """
    notes = np.asarray(notes, float)
    harmony, rise = heard(x, tune)
    want, new = written(notes, end)
    n, m = len(want), len(harmony)
    if near is None:
        c, k = 1, 6
        while n // c * (m // k) > 1.2e8:  # 11 minutes in quick notes would not fit into the memory
            c, k = 2 * c, 2 * k
        few = _unit(harmony[:m // k * k].reshape(-1, k, 24).mean(1))
        loud = maximum_filter1d(rise, k, axis=0)[k // 2::k][:len(few)]
        size = int(np.ceil(n / c))
        w, b = (np.pad(v, ((0, size * c - n), (0, 0))).reshape(size, c, -1).sum(1) for v in (want, new))
        price = 1 - _unit(w).astype("f4") @ few.T.astype("f4")
        price += 0.5 * (1 - _unit(b, 0.7).astype("f4") @ loud.T.astype("f4")) * b.any(1)[:, None]
        on = np.interp(np.arange(n + 1), np.arange(size + 1) * c, rough(price, len(few) / size) * float(k))
    else:
        on = np.interp(np.arange(n + 1) * CELL, near[:, 0], near[:, 1]) * FPS
    q = np.unique(np.round(notes[:, 0], 3))
    q = q[np.append(True, np.diff(q) > 0.06)]
    mask = np.zeros((len(q), HIGH - LOW))
    for i, v in enumerate(q):
        for _, _, p, w in notes[np.abs(notes[:, 0] - v) < 0.06]:
            for up, share in PARTIALS:
                if 0 <= int(p) + up - LOW < HIGH - LOW:
                    mask[i, int(p) + up - LOW] += w * share
    weight = np.minimum(1, np.sqrt(mask.sum(1) / (np.median(mask.sum(1)) + 1e-9)))
    mask = _unit(np.log1p(mask))
    at = np.interp(q, np.arange(n + 1) * CELL, on)
    units = np.append(np.arange(q[0], end - 0.5 * beat, beat), end)
    base, wide = np.interp(units, np.arange(n + 1) * CELL, on), int(2.6 * FPS)
    first = np.minimum(np.round(units / CELL).astype(int), n - 1)
    total = Near(want, harmony, on[:-1], wide)
    total.v = np.cumsum(total.v, 1)
    gain = Near(mask, rise, at, wide)
    raw = gain.v
    gain.v = 6 * weight[:, None] * gaussian_filter1d(raw, 5.0, axis=1)
    stages = [(q, at)]
    at = np.interp(q, units, _steady(units, base, q, gain, total, first))
    stages.append((q, at))
    apart, rows = np.diff(np.append(q, end)), np.arange(len(q))[:, None]
    cell = np.minimum((q / CELL + 1e-6).astype(int), n - 1)
    for reach, loose, most, soft in ((60, 0.12, 4, 3.0), (40, 0.1, 3, 1.5), (30, 0.1, 3, 1.0)):
        speed, at, lag = _pace(q, at), np.round(at), np.arange(-reach, reach + 1)
        gain.v = 6 * weight[:, None] * gaussian_filter1d(raw, soft, axis=1)
        where = at.astype(int)[:, None] + lag
        g = np.stack([gain.at(i, t) for i, t in enumerate(where)])
        for i, t in enumerate(where):  # what sounds until here is the cell before, from here on this one
            a, b = total.at(max(0, cell[i] - 1), t), total.at(cell[i], t)
            g[i] += 0.05 * ((a - a[0]) - (b - b[0]))
        at = at + _lags(g, at, speed * apart, loose, lag, most)
        stages.append((q, at))
    lag = np.arange(-30, 31)
    gain.v = gaussian_filter1d(raw, 1.0, axis=1)
    close = np.stack([gain.at(i, int(t) + lag) for i, t in enumerate(at)])
    sure = np.clip((close[:, 27:34].max(1) - np.median(close, 1)) / 0.35, 0, 1) * weight
    top = 26 + np.clip(close[:, 26:35].argmax(1), 1, 7)[:, None]  # between frames, by a parabola
    a, b, c = (close[rows, top + d][:, 0] for d in (-1, 0, 1))
    part = np.where(sure > 0.2, np.clip(0.5 * (a - c) / (a - 2 * b + c - 1e-9), -0.5, 0.5) + top[:, 0] - 30, 0)
    second = (at + part) * HOP / SR
    last = second[-1] + apart[-1] * _pace(q, at)[-1] / FPS
    if trace is not None:
        frame = np.interp((np.arange(n) + 0.5) * CELL, np.append(q, end), np.append(at, last * FPS))
        trace |= dict(alike=np.einsum("ij,ij->i", want, harmony[np.clip(frame.astype(int), 0, m - 1)]), stages=stages)
    out = np.stack([np.append(q, end), np.append(second, last), np.append(sure, 0)], 1)
    step = np.arange(len(out)) * 1e-4  # no two places at once; whatever is in order already stays where it was found
    out[:, 1] = np.maximum.accumulate(out[:, 1] - step) + step
    return out


def beats(rows: np.ndarray, at: np.ndarray, least: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Seconds of the beats `at` (quarters) by a clock, and whether something begins there by which it can be heard."""
    q, s, sure = np.asarray(rows, float).T
    good = sure >= least
    good[[0, -1]] = True
    near = np.abs(q[good][:, None] - at[None]).min(0) < 0.02
    return np.interp(at, q[good], s[good]), near

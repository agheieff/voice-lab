"""The other way round from shape.py: from the curves of a recording or a rendering to what every note says.

A note is described as simply as it can be: a number where a number is enough, a few points where it is not. How near
the description has to come is said by TOL; the finest one has a point for about every turn of the vibrato.
"""

from __future__ import annotations

import numpy as np

from .audio import FPS
from .shape import SLIDE, Note, alone, ease, pitch, points, spread, turns, way

TOL = dict(pitch=7.0, loud=0.45, air=1.6)  # cents and dB: what is nearer than this needs no further point
# seconds between the points of a course and of a vibrato
LADDER = ((9.0, 9.0), (0.8, 1.2), (0.45, 0.6), (0.28, 0.35), (0.18, 0.2), (0.11, 0.17))


def _solve(a: np.ndarray, y: np.ndarray, w: np.ndarray, hold: np.ndarray | float = 1e-3,
           now: np.ndarray | None = None) -> np.ndarray:
    """Weighted least squares. hold, a number, one for each value or a matrix, pulls the values towards 0; now: what
    they are, if it is a change of them that is asked for."""
    aw = a * w[:, None]
    m, b = aw.T @ a, aw.T @ y
    hold = hold if np.ndim(hold) == 2 else np.diag(np.broadcast_to(hold * max(w.sum(), 1e-6), len(m)))
    return np.linalg.solve(m + hold + 1e-9 * np.eye(len(m)) * max(1e-9, np.trace(m)), b if now is None else
                           b - hold @ now)


def _alike(m: int, usual: float) -> np.ndarray:
    """Holds m values near each other: `usual` is how far one of them is usually from the others."""
    return (np.eye(m) - 1 / m) * (2 * TOL["pitch"] / usual) ** 2


def _join(*blocks: np.ndarray) -> np.ndarray:
    n = np.cumsum([0, *(len(b) for b in blocks)])
    out = np.zeros((n[-1], n[-1]))
    for a, b, x in zip(n, n[1:], blocks):
        out[a:b, a:b] = x
    return out


def _rms(r: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt((w * r * r).sum() / max(w.sum(), 1e-9)))


def swinging(x: np.ndarray, w: np.ndarray, t: np.ndarray, half: float = 0.12
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The line under a vibrato, the vibrato's width and its angle, for every frame, from a good turn around it."""
    k = int(round(half * FPS))
    n, rate = len(x), 5.5
    pad = np.pad(x, k, mode="edge"), np.pad(w, k)
    near, much = (np.lib.stride_tricks.sliding_window_view(v, 2 * k + 1) for v in pad)
    tau = np.arange(-k, k + 1) / FPS
    much = much * np.hanning(2 * k + 3)[1:-1] + 1e-9
    for _ in range(3):
        a = np.stack([np.ones_like(tau), tau / half, np.cos(2 * np.pi * rate * tau), np.sin(2 * np.pi * rate * tau)], 1)
        m = np.einsum("nk,ki,kj->nij", much, a, a) + np.diag([1e-6, 2e-2, 2e-2, 2e-2]) * much.sum(1)[:, None, None]
        c = np.linalg.solve(m, np.einsum("nk,ki,nk->ni", much, a, near)[..., None])[..., 0]
        size, angle = np.hypot(c[:, 2], c[:, 3]), np.unwrap(np.arctan2(c[:, 2], c[:, 3]))
        v = w * size ** 2 + 1e-12
        at = t - (v * t).sum() / v.sum()
        now = float((v * at * angle).sum() / (v * at * at).sum() / (2 * np.pi)) if n > 3 else rate
        if not 3.5 < now < 8.5:
            break
        rate = now
    return c[:, 0], size, angle


def _knots(seconds: float, gap: float) -> np.ndarray:
    m = 1 + int(round(seconds / gap))
    return np.linspace(0, 1, m) if m > 1 else np.array([0.5])


class _Line:
    """The pitch line of one note while it is being found: which points there are, and their values."""

    def __init__(self, n: Note, y: np.ndarray, w: np.ndarray, t: np.ndarray, vib: dict | None, extra: list) -> None:
        self.n, self.y, self.w, self.t, self.u, self.vib, self.extra = n, y, w, t, (t - n.at) / n.long, vib, extra
        if vib:
            self.begin = n.at + vib["from"]
            self.shade = ease((t - self.begin) / vib["grow"]) * ease((n.off - t) / vib["fade"])

    def lay(self, ks: np.ndarray, kw: np.ndarray, kr: np.ndarray) -> None:
        self.ks, self.kw, self.kr = ks, kw, kr
        self.slow = np.column_stack([spread(ks, self.u), *self.extra])
        self.calm = _join(_alike(len(ks), 40.0), np.eye(len(self.extra)) * (2 * TOL["pitch"] / 150) ** 2)
        if self.vib:
            self.wide = spread(kw, self.u) * self.shade[:, None]
            r = spread(kr, self.u)
            turn = np.cumsum(r, 0) / FPS
            self.turn = turn - np.array([np.interp(self.begin, self.t, c) for c in turn.T])

    def start(self) -> None:
        """First values, from what can be seen frame by frame."""
        v = self.vib
        if v:
            a = np.column_stack([np.ones(len(self.t)), self.turn])
            seen = (2 * np.pi * v["size"] * self.shade) ** 2
            usual = np.r_[0, np.full(self.turn.shape[1], v["pace"])]
            self.angle = usual + _solve(a, v["angle"] / (2 * np.pi) - a @ usual, self.w * seen, self.pace())
            self.size = np.maximum(0, _solve(self.wide, v["size"], self.w, self.even(v["size"])))
            rest = self.y - self.wide @ self.size * np.sin(2 * np.pi * (a @ self.angle))
        else:
            rest = self.y
        self.low = _solve(self.slow, rest, self.w, self.calm)
        self.better(6)

    def pace(self) -> np.ndarray:
        """What is known of angle and pace before one has looked: the turns of a singer are nearly equally long."""
        m = len(self.kr)
        return _join(np.zeros((1, 1)), _alike(m, 0.5) + np.eye(m) / m * (2 * TOL["pitch"] / 1.0) ** 2)

    def even(self, size: np.ndarray) -> np.ndarray:
        """The same for the width."""
        return _alike(len(self.kw), 5 + 0.35 * float(np.average(np.abs(size), weights=self.w + 1e-9)))

    def cost(self) -> float:
        """How far it is off, and how unlikely that is."""
        r, x = self.y - self.made(), self.low
        total = float((self.w * r * r).sum() + x @ self.calm @ x)
        if self.vib:
            a = self.angle - np.r_[0, np.full(len(self.kr), self.vib["pace"])]
            total += float(a @ self.pace() @ a + self.size @ self.even(self.vib["size"]) @ self.size)
        self.miss = _rms(r, self.w)
        return total

    def made(self) -> np.ndarray:
        y = self.slow @ self.low
        if self.vib:
            y = y + self.wide @ self.size * np.sin(2 * np.pi * (self.angle[0] + self.turn @ self.angle[1:]))
        return y

    def better(self, rounds: int) -> None:
        """Gauss-Newton for all values together."""
        if not self.vib:
            self.low = _solve(self.slow, self.y, self.w, self.calm)
            self.cost()
            return
        best, damp = self.cost(), 1e-3
        hold = _join(self.calm, self.even(self.vib["size"]), self.pace())
        usual = np.r_[np.zeros(len(self.low) + len(self.size) + 1), np.full(len(self.kr), self.vib["pace"])]
        cut = np.cumsum([len(self.low), len(self.size)])
        for _ in range(rounds):
            phase = 2 * np.pi * (self.angle[0] + self.turn @ self.angle[1:])
            side = 2 * np.pi * (self.wide @ self.size) * np.cos(phase)
            j = np.column_stack([self.slow, self.wide * np.sin(phase)[:, None], side, side[:, None] * self.turn])
            old = self.low, self.size, self.angle
            values = np.concatenate(old)
            jw = j * self.w[:, None]
            m = jw.T @ j + hold
            b = jw.T @ (self.y - self.made()) - hold @ (values - usual)
            step = np.linalg.solve(m + damp * np.diag(np.diag(m) + 1e-6), b)
            self.low, self.size, self.angle = np.split(values + step, cut)
            self.size = np.maximum(0, self.size)
            now = self.cost()
            if now > best:
                self.low, self.size, self.angle = old
                self.cost()
                damp *= 10
            else:
                done, best, damp = now > 0.998 * best, now, damp * 0.3
                if done:
                    break

    def thin(self, most: float) -> None:
        """Without the points that hardly count."""
        for which in ("ks", "kw", "kr") if self.vib else ("ks",):
            while len(getattr(self, which)) > 1:
                keep = {k: v for k, v in self.__dict__.items()}
                have, best = getattr(self, which), None
                for i in range(len(have)):
                    if len(have) > 2 and i in (0, len(have) - 1):
                        continue
                    knots = dict(ks=keep["ks"], kw=keep["kw"], kr=keep["kr"])
                    knots[which] = np.delete(have, i) if len(have) > 2 else np.array([0.5])
                    self.lay(**knots)
                    self.fill(keep)
                    self.better(2)
                    if best is None or self.miss < best["miss"]:
                        best = dict(self.__dict__)
                    if len(have) == 2:
                        break
                if best is None or best["miss"] > most:
                    self.__dict__.update(keep)
                    break
                self.__dict__.update(best)

    def fill(self, old: dict) -> None:
        """Values for new points from those of the old ones."""
        extra = old["low"][len(old["ks"]):]
        self.low = np.r_[spread(old["ks"], self.ks) @ old["low"][:len(old["ks"])], extra]
        if self.vib:
            self.size = spread(old["kw"], self.kw) @ old["size"]
            self.angle = np.r_[old["angle"][0], spread(old["kr"], self.kr) @ old["angle"][1:]]


def _share(x: np.ndarray, long: float) -> np.ndarray:
    return np.round(x, 3 if long > 0.8 else 2)


def said(at: np.ndarray, values: np.ndarray, long: float, digits: int) -> float | list:
    """Points as they are written down."""
    v = [round(float(x), digits) for x in values]
    if digits <= 0:
        v = [int(x) for x in v]
    return v[0] if len(v) == 1 else [[float(a), b] for a, b in zip(_share(at, long), v)]


def _envelope(size: np.ndarray, w: np.ndarray, t: np.ndarray, n: Note) -> tuple[float, float, float]:
    """When a vibrato begins, how long it grows and how long it dies."""
    w = w * 1.0
    plain, best = None, None
    for start in np.linspace(0, 0.75 * n.long, 16):
        for grow in (0.1, 0.2, 0.35, 0.6, 1.0):
            if start + 0.5 * grow > 0.85 * n.long:
                continue
            for fade in (0.08, 0.2, 0.4):
                e = ease((t - n.at - start) / grow) * ease((n.off - t) / fade)
                c = (w * e * size).sum() / max(1e-9, (w * e * e).sum())
                far = (w * (size - c * e) ** 2).sum()
                if plain is None:
                    plain = far
                if best is None or far < best[0]:
                    best = far, start, grow, fade
    return best[1:] if best and best[0] < 0.8 * plain else (0.0, 0.1, 0.08)


def _note(n: Note, y: np.ndarray, w: np.ndarray, t: np.ndarray, tol: float, detail: float) -> dict:
    """What one note says about its pitch. y: cents above the written note, the slides taken out."""
    seen = w > 0.2 * w.max() if len(w) else w > 0
    sung = seen.sum() / FPS
    if sung < 0.03:
        return {}
    out: dict = {}
    vib, line, extra = None, y, []
    if sung > 0.33 and n.long > 0.38:
        line, size, angle = swinging(y, w, t)
        v = w * size ** 2 + 1e-9
        mid = (v * t).sum() / v.sum()
        pace = float((v * (t - mid) * angle).sum() / (v * (t - mid) ** 2).sum() / 2 / np.pi)
        if np.average(size, weights=w) > 5 and 3.5 < pace < 8.5:
            start, grow, fade = _envelope(size, w, t, n)
            vib = {"from": start, "grow": grow, "fade": fade, "size": size, "angle": angle, "pace": pace}
        else:
            line = y
    # from below into the note, and off it at the end of a phrase
    u = (t - n.at) / n.long
    base = spread(_knots(n.long, 0.5), u)
    flat = _rms(line - base @ _solve(base, line, w, 1e-6), w)
    for key, there, sizes in (("scoop", n.first or not n.slur and "slide" not in n.say, (50, 80, 120, 180, 260, 380)),
                              ("fall", n.last, (50, 80, 120, 180, 260))):
        best = None
        for ms in sizes if there else ():
            if ms / 1000 > 0.6 * n.long:
                continue
            x = (t - n.at) / (ms / 1000) if key == "scoop" else (t - n.off) / (ms / 1000) + 1
            col = 1 - ease(x) if key == "scoop" else ease(x)
            a = np.column_stack([base, *extra, col])
            c = _solve(a, line, w, 1e-6)
            far = _rms(line - a @ c, w)
            if abs(c[-1]) > 25 and (best is None or far < best[0]):
                best = far, ms, col
        if best and best[0] < 0.88 * flat and best[0] < flat - 1.5:
            out[key], flat = dict(ms=best[1]), best[0]
            extra.append(best[2])
    f = _Line(n, y, w, t, vib, extra)
    rungs = LADDER[:max(1, int(round(1 + detail * (len(LADDER) - 1))))]
    kept = None
    for gap, turn in rungs:
        if kept is not None and gap > 2 * n.long:
            continue
        f.lay(_knots(n.long, gap), _knots(n.long, turn), _knots(n.long, turn))
        f.start()
        if kept is None or f.miss < kept["miss"]:
            kept = dict(f.__dict__)
        if f.miss < tol:
            break
    f.__dict__.update(kept)
    f.thin(max(tol, 1.04 * f.miss))
    low, some = f.low[:len(f.ks)], f.low[len(f.ks):]
    tune = float(low[0]) if len(low) == 1 else float((spread(f.ks, np.linspace(0, 1, 50)) @ low).mean())
    out["tune"] = round(tune)
    if len(low) > 1:
        out["course"] = said(f.ks, low - out["tune"], n.long, 0)
    for key, v in zip([k for k in ("scoop", "fall") if k in out], some):
        out[key] = {"from" if key == "scoop" else "to": round(float(v)), "ms": out[key]["ms"]}
    if vib and np.max(np.abs(f.size)) > 3:
        out["vibrato"] = {"from": round(vib["from"], 2), "grow": vib["grow"], "fade": vib["fade"],
                          "width": said(f.kw, f.size, n.long, 0), "rate": said(f.kr, f.angle[1:], n.long, 2),
                          "phase": round(float(f.angle[0] % 1), 2)}
    elif sung > 0.33 and n.long > 0.38:
        out["vibrato"] = dict(width=0)
    return out


def _slide(n: Note, x: np.ndarray, w: np.ndarray, t: np.ndarray, before: np.ndarray, now: np.ndarray, fine: bool
           ) -> None:
    """When the voice goes over to this note, how long it takes and in what shape."""
    c = SLIDE | n.say.get("slide", {})
    q = (t > n.onset - 0.45) & (t < min(n.off, n.at + 0.5))
    if q.sum() < 8:
        return
    x, w, t, before, now = (v[q] for v in (x, w, t, before, now))
    if fine:
        begins = n.at + c["at"] / 1000 + np.array([-40, -25, -12, -5, 0, 5, 12, 25, 40]) / 1000
        sizes = c["ms"] * np.array([0.6, 0.75, 0.88, 0.95, 1, 1.06, 1.14, 1.33, 1.6])
        shapes = np.clip(c["shape"] + np.array([-0.6, -0.3, -0.1, 0, 0.1, 0.3, 0.6]), -1.5, 1.5)
    else:
        begins = np.arange(min(n.onset, n.at - 0.02) - 0.3, n.at + 0.16, 0.015)
        sizes, shapes = np.array([30, 45, 65, 90, 130, 180, 260, 360]), np.zeros(1)
    b, m, s = (v.ravel() for v in np.meshgrid(begins, np.clip(sizes, 23, 600), shapes, indexing="ij"))
    way_ = 0.5 - 0.5 * np.cos(np.pi * np.clip((t[None] - b[:, None]) / (m[:, None] / 1000), 0, 1) ** 2.0 ** s[:, None])
    far = (w * (before + way_ * (now - before) - x) ** 2).sum(1) / max(w.sum(), 1e-6)
    middle_ = b + m / 2000 - 0.5 * (n.onset + n.at)
    price = far + 4.0 * (middle_ / 0.1) ** 2 + 2.0 * np.log(m / 90) ** 2 + 2.0 * s ** 2
    k = int(price.argmin())
    n.say["slide"] = dict(at=round(1000 * (b[k] - n.at)), ms=round(float(m[k])), shape=round(float(s[k]), 1))


def _shares(notes: list[Note], t: np.ndarray) -> np.ndarray:
    """(notes, frames): how much of the pitch is each note's own."""
    out = np.zeros((len(notes), len(t)))
    out[0] = 1
    for k, n in enumerate(notes[1:], 1):
        w = way(n, t)
        out[:k] *= 1 - w
        out[k] = w
    return out


def read_pitch(notes: list[Note], x: np.ndarray, w: np.ndarray, t: np.ndarray, tol: float = TOL["pitch"],
               detail: float = 1.0) -> None:
    """Writes tune, course, scoop, slide, fall and vibrato into the notes of a phrase. x: cents above MIDI 0; w: how
    much every frame can be trusted."""
    guess = []
    for n in notes:  # first the levels, to find the slides between them
        q = (t > n.at + min(0.08, 0.3 * n.long)) & (t < n.off - min(0.03, 0.1 * n.long)) & (w > 0.3)
        guess.append(float(np.median(x[q])) if q.any() else 100.0 * n.midi)
    lines = np.array(guess)[:, None] * np.ones(len(t))
    for k in range(1, len(notes)):
        n = notes[k]
        if n.slur or abs(guess[k] - guess[k - 1]) > 60:
            n.say["slide"] = dict(at=round(1000 * (0.5 * (n.onset + n.at) - n.at) - 45), ms=90, shape=0.0)
            _slide(n, x, w, t, lines[k - 1], lines[k], False)
    for sweep in range(3):
        own = _shares(notes, t)
        fine = sweep == 2
        for k, n in enumerate(notes):
            mine = own[k]
            q = (mine > 0.08) & (w > 0) & (t > n.at - 0.4) & (t < n.off + 0.4)
            if (w[q] > 0.3).sum() < 3:
                lines[k] = alone(n, t)
                continue
            y = (x - (own * lines).sum(0) + mine * lines[k])[q] / mine[q] - 100.0 * n.midi
            a, b = np.flatnonzero(q)[[0, -1]]
            part = slice(a, b + 1)
            whole, much = np.zeros(b + 1 - a), np.zeros(b + 1 - a)
            whole[q[part]], much[q[part]] = y, (w * mine ** 2)[q]
            whole = np.interp(np.arange(len(whole)), np.flatnonzero(q[part]), y)
            for key in ("tune", "course", "scoop", "fall", "vibrato"):
                n.say.pop(key, None)
            n.say |= _note(n, whole, much, t[part], tol, detail if fine else min(detail, 0.75))
            lines[k] = alone(n, t)
        if sweep < 2:
            for k in range(1, len(notes)):
                if "slide" in notes[k].say:
                    y = pitch(notes[:k], t)
                    _slide(notes[k], x, w, t, y, lines[k], True)


def read_level(notes: list[Note], x: np.ndarray, w: np.ndarray, t: np.ndarray, tol: float = TOL["loud"],
               detail: float = 1.0) -> None:
    """Writes level, attack, swell, swing and release into the notes. x: dB against the usual level of the line."""
    for n in notes:
        q = (t > n.at - 0.03) & (t < n.off + 0.01) & (w > 0)
        if q.sum() < 3:
            continue
        y, much, s = x[q], w[q], t[q]
        u, extra, keys = (s - n.at) / n.long, [], []
        if v := n.say.get("vibrato"):
            if (top := float(np.max(points(v["width"])[1]))) > 8:
                size, turn = (z[q] for z in turns(v, n, t))
                extra += [size / top * np.sin(2 * np.pi * turn), -size / top * np.cos(2 * np.pi * turn)]
        base = spread(_knots(n.long, 0.4), u)
        rest = np.column_stack([base, *extra])
        flat = _rms(y - rest @ _solve(rest, y, much, 1e-5), much)
        for key, there, sizes in (("attack", not n.slur, (25, 40, 60, 90, 140, 200, 280)),
                                  ("release", n.last, (60, 90, 140, 200, 300, 450))):
            best = None
            for ms in sizes if there else ():
                if ms / 1000 > 0.6 * n.long:
                    continue
                col = 1 - ease((s - n.at) / (ms / 1000)) if key == "attack" else ease((s - n.off) / (ms / 1000) + 1)
                a = np.column_stack([rest, col])
                far = _rms(y - a @ _solve(a, y, much, 1e-5), much)
                if best is None or far < best[0]:
                    best = far, ms, col
            if best and best[0] < 0.92 * flat:
                keys.append((key, best[1]))
                rest, flat = np.column_stack([rest, best[2]]), best[0]
        more = rest[:, base.shape[1]:]

        def fit(at: np.ndarray) -> tuple[float, np.ndarray]:
            a = np.column_stack([spread(at, u), more])
            c = _solve(a, y, much, np.r_[np.full(len(at), 1e-6), np.full(more.shape[1], 1e-3)])
            return _rms(y - a @ c, much), c

        rungs = LADDER[:max(1, int(round(1 + detail * (len(LADDER) - 1))))]
        for gap, _ in rungs:
            at = _knots(n.long, gap)
            miss, c = fit(at)
            if miss < tol:
                break
        most = max(tol, 1.04 * miss)
        while len(at) > 1:
            some = [np.delete(at, i) for i in range(1, len(at) - 1)] if len(at) > 2 else [np.array([0.5])]
            tried = [(*fit(z), z) for z in some]
            k = int(np.argmin([z[0] for z in tried]))
            if tried[k][0] > most:
                break
            miss, c, at = tried[k]
        low, some = c[:len(at)], c[len(at):]
        mid = float(low[0]) if len(low) == 1 else float((spread(at, np.linspace(0, 1, 50)) @ low).mean())
        n.say["level"] = round(mid, 1)
        if len(low) > 1:
            n.say["swell"] = said(at, low - n.say["level"], n.long, 1)
        if extra:
            db = float(np.hypot(*some[:2]))
            n.say["swing"] = dict(db=round(db, 1), lag=round(float(np.arctan2(some[1], some[0]) / 2 / np.pi) % 1, 2))
        for (key, ms), v in zip(keys, some[len(extra):]):
            n.say[key] = {"from" if key == "attack" else "to": round(float(v), 1), "ms": ms}


def read_air(notes: list[Note], x: np.ndarray, w: np.ndarray, t: np.ndarray, tol: float = TOL["air"],
             detail: float = 1.0) -> None:
    """Writes air into the notes. x: dB of the breath's noise against the voice."""
    for n in notes:
        q = (t > n.at) & (t < n.off) & (w > 0)
        if q.sum() < 3:
            continue
        u, best = (t[q] - n.at) / n.long, None
        for gap, _ in LADDER[:max(1, int(round(1 + detail * (len(LADDER) - 1))))]:
            at = _knots(n.long, gap)
            a = spread(at, u)
            c = _solve(a, x[q], w[q], 1e-6)
            best = at, c
            if _rms(x[q] - a @ c, w[q]) < tol:
                break
        n.say["air"] = said(*best, n.long, 0)

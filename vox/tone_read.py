"""How trained.json was made: what trained singers do, from VocalSet and from four opera singers of GTSinger.

    python -m vox.tone_read        reads the packed sets vs, it, de and fr, and writes vox/trained.json

women, tenors, basses   how they differ from singers in general (timbre.General) who sing the same vowel as high and as
                        loud, in songs. In exercises that are sung forte the same women have 4 to 8 dB more of the first
                        overtone, and a voice brought there was lighter than they are in songs. The basses of VocalSet
                        sang few songs, so their loud exercises are heard too. Those of GTSinger are left out: their
                        first overtone is stronger than that of any man of VocalSet, and so nothing would be left of a
                        bass. The four of GTSinger were heard for hours, the others in three songs each: they count two
                        or three times (WHO). "numbers" are what vox.tone reads from the same recordings, to compare
                        with; nothing is made of them
chest                   what changes in a voice with less of the first overtone, at eight notes: over all singers of
                        VocalSet but the countertenor and all their ways of singing, softly, breathily, straight,
                        loudly, belted, on the same vowel and note. A step is as far as one of them goes from one way to
                        the next, a standard deviation

Who is a tenor: VocalSet's readme calls VS-m2 a tenor and VS-m6 a baritone, here they are the other way round. By the
places of their formants its men fall into two groups, and VS-m2 stands with the basses (3.7 semitones below singers in
general, they 3.0 to 4.0), VS-m6 with the tenors (0.6, they 1.1 to 1.7). VS-m9 is a countertenor and in neither.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import phones, timbre, tone
from .audio import mel
from .colour import _note
from .data import Timeline
from .paths import given
from .rmvpe import fill
from .timbre import General, louder, short

TENORS, BASSES = ({f"VS-m{i}": 1 for i in k} for k in ((3, 6, 7, 11), (1, 2, 4, 5, 8, 10)))
WHO = dict(women={f"VS-f{i}": 1 for i in range(1, 10)} | {"IT-Soprano-1": 3, "DE-Soprano-1": 3},
           tenors=TENORS | {"DE-Tenor-1": 2, "FR-Tenor-1": 2}, basses=BASSES)  # and how much each counts
SONG = "song"
WAYS = ("messa", "pp", "forte", "piano", "belt", "breathy", "straight", "vibrato")  # in the names of the exercises
FROM = dict(women=(SONG,), tenors=(SONG,), basses=(SONG, "forte", "vibrato", "belt"))
NOTES = np.arange(43, 79, 5)  # MIDI, at which "chest" is written down
EVERY, FEW = 3, 25  # frames; so many of these show what somebody does with a vowel on a note
KEYS = "ph since until f0 loud noise voiced".split()
Heard = dict[str, np.ndarray]


def way(clip: dict) -> str:
    """In which way VocalSet has it sung; whoever is not of VocalSet sings songs."""
    name = re.sub(r"^[fm]\d+_", "", Path(clip["id"]).name)
    if clip["set"] != "vs" or name.startswith(("caro", "dona", "row")):
        return SONG
    return next((k for k in WAYS if k in name), "")


def heard(tl: Timeline, clips: list[dict]) -> Heard:
    """The held vowels of one singer: how, which vowel, how high, how loud, dB against singers in general at
    timbre.POINTS, of the first overtone and of the breath; and the three numbers of a tone."""
    out = defaultdict(list)
    for k, c in enumerate(clips):
        z = slice(c["at"], c["at"] + c["n"])
        f = {q: np.asarray(tl.f[q][z]) for q in KEYS}
        f |= dict(ph=f["ph"].astype(int), f0=fill(f["f0"]))
        m = mel(torch.from_numpy(tl.wave(z.start, c["n"]).astype(np.float32) / 32768)[None])[0].numpy()
        x, on = timbre.seen(m, f), timbre.held(f, min(len(m), c["n"]))
        for q, v in dict(way=np.full(len(x), way(c)), ph=x.ph, h=x.h, loud=x.loud,
                         y=np.column_stack([x.d, x.first, x.air]).astype(np.float32),
                         numbers=tone.marks(m[:len(on)][on], f["f0"][on]) - tone.of_sound(x.ph, x.h, x.loud)).items():
            out[q].append(v[k % EVERY::EVERY])
    return {q: np.concatenate(v) for q, v in out.items()}


def usual(singers: dict[str, Heard], much: dict[str, float], ways: tuple[str, ...]) -> dict:
    """What singers have in common, for trained.json: one fit over all of them, each counting so much."""
    rows = []
    for s, w in much.items():
        q = np.isin(singers[s]["way"], ways)
        x = {k: v[q] for k, v in singers[s].items()}
        x = {k: v[louder(x["h"], x["loud"])] for k, v in x.items()}
        rows.append(x | dict(w=np.full(len(x["h"]), w / sum(much.values()) / len(x["h"]))))
    x = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    kinds, many = np.unique(x["ph"], return_counts=True)
    vowels = [phones.SYMBOLS[k] for k, n in zip(kinds, many) if n >= 4 * FEW]
    g = General(vowels, *np.zeros((3, 5 + 2 * len(vowels), 1)), heard=[
        [float(v) for v in np.percentile(x[k], (3, 97)).round(2)] for k in ("h", "loud")])
    a, hold = g.rows(x["ph"], x["h"], x["loud"]), np.diag([1e-6] + [2e-3] * (len(g.way) - 1))
    fit = np.zeros((len(g.way), x["y"].shape[1]))
    for j, y in enumerate(x["y"].T.astype(float)):
        q = np.isfinite(y)  # a high voice says nothing of the lowest points
        b = a[q].T * x["w"][q]
        fit[:, j] = np.linalg.solve(b @ a[q] + hold, b @ y[q])
    return dict(vowels=vowels, heard=g.heard, way=short(fit[:, :-2], 3), first=short(fit[:, -2], 3),
                air=short(fit[:, -1], 3), numbers=numbers(singers, much, ways, *g.heard[0]))


def numbers(singers: dict[str, Heard], much: dict[str, float], ways: tuple[str, ...], low: float, high: float
            ) -> dict[str, dict[str, float]]:
    """What vox.tone reads from them a fourth from note to note, on average over those who sing there."""
    at, rows = tone.fourths(low, high), []
    for h in at:
        got = []
        for s, w in much.items():
            x = singers[s]
            q = np.isin(x["way"], ways) & (np.abs(x["h"] - h) < (at[1] - at[0]) / 2)
            if q.sum() >= 4 * FEW:
                got.append((w, tone.middle(x["numbers"][q & (x["loud"] >= np.median(x["loud"][q]))])))
        rows.append(np.average([v for _, v in got], axis=0, weights=[w for w, _ in got]) if got else np.full(3, np.nan))
    return tone.written(at, np.array(rows))


def cells(singers: dict[str, Heard]) -> list[tuple[str, tuple, np.ndarray]]:
    """What everybody has on average with each vowel, every two semitones, in each way of singing."""
    out = []
    for s, x in singers.items():
        note = np.floor(6 * x["h"]).astype(int)
        for w, k, n in sorted({*zip(x["way"], x["ph"], note)}):
            q = (x["way"] == w) & (x["ph"] == k) & (note == n)
            if w in WAYS and q.sum() >= FEW:
                out.append((s, (s[:4], int(k), int(n)), np.nan_to_num(np.nanmean(x["y"][q], 0).astype(float))))
    return out


def apart(rows: list[tuple[str, tuple, np.ndarray]], alone: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Who, at which MIDI note, and by how much it differs from the mean of the same vowel and note: of the same singer
    alone, or of all of the same sex."""
    by = defaultdict(list)
    for s, place, y in rows:
        by[(s, *place) if alone else place].append((s, place[-1], y))
    out = []
    for v in by.values():
        who, note, y = (np.array(x) for x in zip(*v))
        if (len(v) if alone else len({*who})) > 2:
            out.append((who, 61 + 2 * note, y - np.mean([y[who == s].mean(0) for s in {*who}], 0)))
    return tuple(np.concatenate(x) for x in zip(*out))


def chest(singers: dict[str, Heard]) -> dict:
    """One step more of it at NOTES: dB at timbre.POINTS and of the first overtone."""
    def near(who: np.ndarray, note: np.ndarray, at: int) -> np.ndarray:
        w = np.exp(-0.5 * ((note - at) / 3) ** 2)
        return np.sum([(who == s) * w / max(w[who == s].sum(), 5) for s in np.unique(who)], 0)  # who hardly sings there
        # counts less

    rows, out = cells(singers), []
    one, every = apart(rows, True), apart(rows, False)
    for n in NOTES:
        w, first = near(*one[:2], n), one[2][:, -2]
        step = np.sqrt((w * first ** 2).sum() / w.sum())
        w, y = near(*every[:2], n), every[2]
        goes = (w * y[:, -2]) @ y / (w @ y[:, -2] ** 2)
        out.append(-step * goes[:-1])
        print(f"{_note((n - 60) / 12)}: a step is {step:.1f} dB, breath {-step * goes[-1]:+.1f} dB")
    return dict(notes=[_note((n - 60) / 12) for n in NOTES], way=np.round(out, 1).tolist())


def table(tl: Timeline) -> dict[str, dict]:
    """What stands in trained.json."""
    by = defaultdict(list)
    for c in tl.clips:
        if any(c["singer"] in much for much in WHO.values()) and c["n"] >= 60:
            by[c["singer"]].append(c)
    singers = {}
    for s, clips in sorted(by.items()):
        singers[s] = heard(tl, clips)
        print(f"{s}: {len(clips)} clips, {len(singers[s]['h'])} frames", flush=True)
    return {kind: usual(singers, much, FROM[kind]) for kind, much in WHO.items()} | dict(
        chest=chest({s: x for s, x in singers.items() if s.startswith("VS-")}))


def main() -> None:
    if more := given(__doc__):
        raise SystemExit(f"{' '.join(more)}: vox.tone_read knows no options")
    rows = [f'"{k}": {json.dumps(d, ensure_ascii=False)}' for k, d in table(Timeline(["vs", "it", "de", "fr"])).items()]
    (Path(__file__).parent / "trained.json").write_text("{" + ",\n".join(rows) + "}\n", "utf-8")


if __name__ == "__main__":
    main()

"""like.json: what a sample says about a performance, section by section, and how sure it is.

    python -m vox.like FOLDER RECORDING FROM TO [--voice STEM --rest STEM] [--clock CASE] [--lang fr] [--words "..."]

listens to these seconds of a recording and writes FOLDER/like.json, and two files beside it, the colour and the habits
of the voice. With "like": "like.json" in its piece.json the piece is then sung so; whatever piece.json says itself
counts more. STEM: the voice alone and the players alone, from a program that separates them, as long as the recording;
a voice without players is its own --voice. CASE: the score with its clock, see SECOND.md; tempo needs it. Only with
the consent of who is heard there.

    {"from": "who, when, which seconds", "time": {"tempo": [72.4, 1.1], "late": [20, 9]}, "pitch": {}}

Every number has a name, a unit (the section's NUMBERS) and beside it its standard error, in the same unit. What the
sample does not show is left out. A number without an error is written by hand and is taken as it is. "file" in a
section is the file beside it.

A section is a module with
    NUMBERS   {name: (unit, "ratio" or "plain")}: a ratio is compared by its logarithm, and its misses are in %
    read      (case, a, b) -> {name: (value, error)}: what seconds a to b of a recording say
    learn     (cases) -> anything: what is usual, from other recordings; may be missing
    guess     (usual, case, a, b) -> {name: value}: what one would expect from the score alone; may be missing, then it
              is the mean of the other recordings of the same kind
    USUAL, DIFFER   {name: value}: what is usual, and by how much performances differ from it, see fill
    says      ({name: value}, file) -> what a piece.json would say to sound like it, see stage.py
    card      (case, a, b) -> what goes into the file beside it, with a method save; may be missing
    USED      the names worth writing down, if not all of NUMBERS
    results   (case, {name: value}, a, b) -> {name: miss}: how far off is what is made with these; may be missing
vox/second.py tries it out.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from .audio import SR, load
from .paths import plainly, table

if TYPE_CHECKING:
    from .example import Example

Pair = tuple[float, float]
WHOLE = ("room", "balance", "pitch", "time", "breath")  # sections about the whole piece
ONE = ("colour", "manner", "ornaments")  # and about one singer
LEAST = 5  # seconds that say anything


@dataclass
class Case:
    """A performance whose clock is known, with its score."""
    name: str
    who: str
    piece: str
    kind: str  # early, lied, operetta ...: what is usual is asked of the same kind
    data: dict  # everything in the file, see SECOND.md

    def __post_init__(self) -> None:
        self.clock = np.array(self.data["clock"], float)[:, :2]  # quarter, second
        self.clock = self.clock[np.r_[True, np.diff(self.clock[:, 1]) > 0]]
        self.bars = [tuple(b) for b in self.data["bars"]]  # first quarter, quarters, metre, sign as printed
        self.sung = self.data.get("sung", [])

    def second(self, q) -> np.ndarray:
        return np.interp(q, self.clock[:, 0], self.clock[:, 1])

    def quarter(self, t) -> np.ndarray:
        return np.interp(t, self.clock[:, 1], self.clock[:, 0])

    def sound(self, a: float, b: float, which: str = "audio") -> np.ndarray | None:
        """(2, n): seconds a to b of the recording, or of its "voice" or its "rest" alone, if it is here."""
        if which not in self.data or not Path(self.data[which][0]).expanduser().is_file():
            return None
        path, zero = self.data[which]
        return load(Path(path).expanduser(), mono=False, span=(max(0.0, zero + a), max(0.0, zero + b)))

    def listen(self, a: float, b: float) -> Example | None:
        """The same seconds of the voice alone, with sounds and notes."""
        if self.data.get("_heard", [None])[0] != (a, b):
            from . import example
            x = self.sound(a, b, "voice")
            self.data["_heard"] = (a, b), None if x is None else example.listen(
                x.mean(0), self.data.get("lang", ""), self.data.get("words", "") or self.words(a, b))
        return self.data["_heard"][1]

    def words(self, a: float, b: float) -> str:
        """What is sung there and when its vowels begin, for vox.example: "When@1.0 I@2.1", if one singer sings."""
        rows = [r for r in self.sung if a <= r["on"] and r["off"] <= b]
        if len({r["part"] for r in rows}) != 1 or any(r.get("many") for r in rows):
            return ""
        by: dict[int, list[dict]] = {}
        for r in rows:
            by.setdefault(r["w"], []).append(r)
        return " ".join(x[0]["word"] + "@" + ",".join(f"{r['on'] - a:.2f}" for r in x) for x in by.values())

    def halves(self, long: float = 30.0) -> list[tuple[float, float, float]]:
        """Seconds a, b, c: a to b is read, b to c is what comes next. Both lie in one section of the piece."""
        lo, hi = self.clock[0, 0], self.clock[-1, 0]
        cuts = sorted({lo, hi, *(q for x in self.data.get("sections", []) for q in x[:2] if lo < q < hi),
                       *(q for q in self.data.get("tempi", []) if lo < q < hi)})
        out = []
        for u, v in zip(cuts, cuts[1:]):
            a, end = float(self.second(u)), float(self.second(v))
            while end - a >= 1.6 * long:  # the last one may be shorter
                out.append((a, a + long, min(end, a + 2 * long)))
                a += 2 * long
        return out


def case(path: str | Path) -> Case:
    d = json.loads(Path(path).read_text("utf-8"))
    return Case(Path(path).stem, d["who"], d["piece"], d["kind"], d)


def fill(usual: dict[str, float], seen: dict[str, Pair | float], differ: dict[str, float], numbers: dict) -> dict:
    """What is usual, moved towards what was seen, as far as that is sure. differ: by how much performances really
    differ from what is usual (for a ratio: of its logarithm)."""
    out = dict(usual)
    for k, v in seen.items():
        if not isinstance(v, tuple | list):
            out[k] = float(v)
            continue
        x, e = v
        if k not in usual:
            out[k] = float(x)
            continue
        ratio = numbers[k][1] == "ratio"
        e = e / x if ratio else e
        share = differ.get(k, np.inf) ** 2
        share = 1.0 if share == np.inf else share / (share + e ** 2 + 1e-12)
        out[k] = float(np.exp(np.log(usual[k]) + share * np.log(x / usual[k])) if ratio else
                       usual[k] + share * (x - usual[k]))
    return out


# ---- the file --------------------------------------------------------------------------------------------------------

def section(name: str) -> ModuleType:
    return import_module(f"{__package__}.like_{name}")


def read(c: Case, a: float, b: float, folder: Path, name: str = "like") -> dict:
    """What seconds a to b say, section by section. The files beside it are written."""
    out: dict = {}
    for k in (*WHOLE, *ONE):
        m = section(k)
        got: dict = {n: [float(f"{x:.4g}") for x in v] for n, v in m.read(c, a, b).items()
                     if n in getattr(m, "USED", m.NUMBERS)}
        if got and c.bars and hasattr(m, "where"):  # with a clock
            got["quarters"] = m.where(c, a, b)
        if hasattr(m, "card") and (card := m.card(c, a, b)):
            got["file"] = f"{name}-{k}.json"
            card.save(folder / got["file"])
        if got:
            out[k] = got
    return out


def opened(path: Path) -> dict:
    d = table(path)
    for k, v in d.items():
        if k == "from":
            continue
        if k not in (*WHOLE, *ONE):
            raise ValueError(f"{path} has a section {k!r}; there are {', '.join((*WHOLE, *ONE))}")
        if odd := set(v) - {*section(k).NUMBERS, "file", "quarters"}:
            raise ValueError(f"{path}: {k} has no {sorted(odd)[0]!r}; it has "
                             f"{', '.join([*section(k).NUMBERS, 'file'])}")
    return d


def says(path: Path, names: tuple[str, ...], at: Path) -> dict:
    """What some sections of a like.json would say in a piece.json of the folder `at`."""
    d, out = opened(path), {}
    for k in names:
        if seen := dict(d.get(k) or {}):
            m, file, place = section(k), seen.pop("file", ""), seen.pop("quarters", None)
            if file:  # it lies beside like.json, and piece.json looks for it from its own folder
                file = os.path.relpath(path.parent / file, at)
            x = fill({n: v for n, v in m.USUAL.items() if n in seen}, seen, m.DIFFER, m.NUMBERS)
            out |= m.says(x | ({"quarters": place} if place else {}), file)
    return out


def use(want: dict, at: Path) -> dict:
    """A piece.json with what samples say, where it says nothing itself. What is one singer's goes to the rows with one
    voice, and to those that name a sample themselves."""
    common, style = want.get("like"), want.get("style", {})
    whole = says(at / common, WHOLE, at) if common else {}
    out = whole | want | (dict(style=whole["style"] | style) if "style" in whole else {})
    if isinstance(want.get("tempo"), dict):  # only proportions
        out["tempo"] = whole.get("tempo", {}) | want["tempo"]
    rows = []
    for r in want.get("singers", []):
        file = r.get("like") or (common if len(r.get("voices", [])) == 1 else None)
        mine = says(at / file, ONE, at) if file else {}
        if "colour" in style or "colour" in r.get("style", {}):
            mine.pop("colour", None)
        if r.get("take") and table(at / r["take"]).get("complete"):
            mine.pop("habits", None)
        if "style" in mine:
            mine["style"] = {k: v for k, v in mine["style"].items() if k not in style} | r.get("style", {})
        rows.append(mine | r | {k: mine[k] for k in ("style",) if k in mine})
    return out | (dict(singers=rows) if rows else {})


@plainly
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("recording", type=Path)
    p.add_argument("start", type=float, metavar="FROM", help="seconds of the recording")
    p.add_argument("end", type=float, metavar="TO")
    p.add_argument("--voice", type=Path, metavar="STEM")
    p.add_argument("--rest", type=Path, metavar="STEM")
    p.add_argument("--clock", type=Path, metavar="CASE")
    p.add_argument("--lang", default="", help="of what is sung there")
    p.add_argument("--words", default="", help="what is sung there, as for vox.take")
    p.add_argument("--name", default="like", help="NAME.json, for a second singer")
    p.add_argument("--fresh", action="store_true", help="write over what is there")
    o = p.parse_args()
    files = [o.folder / f"{o.name}{k}.json" for k in ("", *(f"-{k}" for k in ONE))]
    if (there := [f for f in files if f.exists()]) and not o.fresh:
        raise ValueError(f"{there[0]} is there already; --fresh writes over it, --name takes another name")
    if not o.folder.is_dir():
        raise ValueError(f"no folder {o.folder}")
    if o.end - o.start < LEAST:
        raise ValueError("less than five seconds say hardly anything")
    c = case(o.clock) if o.clock else Case(o.recording.stem, o.recording.stem, "", "",
                                           dict(clock=[[0, 0], [1, 1]], bars=[]))
    zero = c.data.get("audio", ["", 0.0])[1]  # the second at which the clock of a case is 0
    c.data |= {k: [str(f.resolve()), zero] for k, f in dict(audio=o.recording, voice=o.voice, rest=o.rest).items() if f}
    c.data |= {k: v for k, v in (("lang", o.lang), ("words", o.words)) if v}
    for k in ("audio", "voice", "rest"):
        if k in c.data and not Path(c.data[k][0]).is_file():
            raise ValueError(f"no {c.data[k][0]}")
        if k in c.data and c.sound(o.start - zero, o.end - zero, k).shape[1] < 0.99 * LEAST * SR:
            raise ValueError(f"{c.data[k][0]} has less than five seconds between {o.start:g} and {o.end:g}")
    got = read(c, o.start - zero, o.end - zero, o.folder, o.name)
    files[0].write_text(json.dumps({"from": f"{o.recording.name}, seconds {o.start:g} to {o.end:g}"} | got,
                                   ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"wrote {files[0]}: {', '.join(got) or 'nothing was heard'}")
    for k in (*WHOLE, *ONE):
        if k in got:
            print(f"  {k}: " + ", ".join(f"{n} {v[0]:g} ± {v[1]:g} {section(k).NUMBERS[n][0]}"
                                         if n in section(k).NUMBERS else f"{n} {v}" for n, v in got[k].items()))


if __name__ == "__main__":
    main()

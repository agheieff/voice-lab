"""A colour: whose voice it is, as a file of numbers.

    python -m vox.colour OUT.json RECORDING... --lang it [--name anna]
    python -m vox.colour OUT.json VS-f1 VS-f3 [--name soprano]     what singers whom the voices know have in common

Every number says how the singer differs from singers in general who sing the same vowel as high and as loud. A card
of zeros is nobody in particular. It is read from recordings, a few seconds or many minutes, changed by hand, and laid
over any voice: vox.render --colour FILE, --colour FILE:1.5 for one and a half times as much of it, :0 for none. Instead
of a file it may be the name of a singer the voices learnt from, and in a piece (vox.stage) or a Style also a few words:
{"like": "VS-f8", "amount": 0.8, "ring": 4}, so much of that card, and by hand the dials below. {"like": ["VS-f1",
"VS-f3"]} is in the middle between them, {"like": {"VS-f1": 1, "VS-f3": 2}} nearer to the second.

  usual    brightness   dB an octave between 200 Hz and 8 kHz
           ring         dB more at 2.4 to 3.6 kHz, the singer's formant, than the brightness makes of it
           fundamental  dB more of the first overtone against the second, wherever the note is
           eq           the rest, dB at the middles of the third-octave bands
           breath       dB of breath in the tone
  vowels   what a vowel does beyond that; the more it was heard, the more it counts
  if       higher, louder: how these numbers change with an octave more, and with 10 dB more
  s, ʃ     where the middle of a hiss lies, in Hz, and dB over the vowel beside it
  heard    between which notes and levels the singer was heard, and the middle, where "if" adds nothing. Beyond them
           the card says what it says at the end
  amount   how much counts of all this, which was measured
  by hand  the same turned by hand, on top of what was measured. Without a recording a file may have nothing else:
           {"by hand": {"ring": 4, "fundamental": 6, "formants": -3, "vowels": {"a": {"ring": 2}}}}
           chest is how heavily the voice sings, in steps: 1 is as much heavier as trained singers go from one way of
           singing to the next, -1 as much lighter. It moves the fundamental, with all that goes with it in them.
           formants moves all of them, in %; low formants those below 1 kHz (higher is a more open vowel), high
           formants those above (lower is darker); s, in %, how much higher all hisses lie; hiss, dB more of them

COLOUR.md has examples and what was measured. Only with the singer's consent.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field, replace
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import phones, timbre
from .audio import FPS
from .paths import new, plainly
from .timbre import AT, HISS, POINTS, Seen, at, mean

if TYPE_CHECKING:
    from .example import Example

SLOPE = np.clip(np.log2(POINTS / 800), -2, np.log2(10))  # octaves over 800 Hz, flat outside 200 Hz to 8 kHz
RING = np.interp(AT, np.log2([1900, 2400, 3600, 4600]), [0, 1, 1, 0])
HOLD = 100  # frames of a vowel at which what is heard of it counts half
FEW = 3  # hisses that tell as much of a singer as all singers together
AIR = 5.0  # dB of breath over what is usual; of the sixty singers in cards.npz one has more
NUMBERS = ("brightness", "ring", "fundamental", "eq")
BANDS = tuple(f"{p:g}" for p in POINTS)  # as an eq names them
IFS = ("higher", "louder")
Reach = tuple[tuple[float, float, float], tuple[float, float, float]]  # height and level: lowest, middle, highest


def split(y: np.ndarray) -> dict:
    """A curve at POINTS as brightness, ring and the rest. How high the whole lies says nothing of a colour."""
    q = np.isfinite(y)
    a = np.column_stack([np.ones(q.sum()), SLOPE[q], RING[q]])
    c = np.linalg.lstsq(a, y[q], rcond=None)[0]
    return dict(brightness=float(c[1]), ring=float(c[2]),
                eq=np.where(q, y - c[0] - c[1] * SLOPE - c[2] * RING, 0.0))


def curve(d: dict) -> np.ndarray:
    """What a part of a card says, at POINTS."""
    eq = d.get("eq", {})
    if isinstance(eq, dict):  # a band that is not named is left as it is
        eq = np.array([eq.get(k, 0.0) for k in BANDS])
    return eq + d.get("brightness", 0) * SLOPE + d.get("ring", 0) * RING


def told(usual: dict, vowels: dict, ifs: dict, heard: Reach, ph: np.ndarray, h: np.ndarray, loud: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray]:
    """What the numbers say of every frame: (frames, POINTS) dB, and dB of the first overtone."""
    eq, first = np.tile(curve(usual), (len(ph), 1)), np.full(len(ph), float(usual.get("fundamental", 0)))
    for p, d in vowels.items():
        q = ph == phones.ID[p]
        eq[q] += curve(d)
        first[q] += d.get("fundamental", 0)
    for k, x, (low, middle, high), one in zip(IFS, (h, loud), heard, (1, 10)):
        x = (np.clip(x, low, high) - middle) / one
        eq += np.outer(x, curve(ifs.get(k, {})))
        first += x * ifs.get(k, {}).get("fundamental", 0)
    return eq, first


def chest(h: np.ndarray) -> np.ndarray:
    """(T, POINTS + 1) dB, the last of the first overtone: what a voice gets that sings one step heavier at heights h.
    A pulse of the vocal folds that closes harder (Fant's Rd) does about the same up to 1.6 kHz. Above 3 kHz it would
    give 0.5 to 1.1 dB for every dB that the first overtone loses, and singers get 0.4 at most."""
    d = timbre.trained()["chest"]
    there = [_height(k) for k in d["notes"]]
    y = np.column_stack([np.interp(h, there, v) for v in np.transpose(d["way"])])
    y[:, -1] = timbre.beyond(y, h)
    return y


@dataclass
class Colour:
    name: str = ""
    about: str = ""
    amount: float = 1.0
    usual: dict = field(default_factory=dict)
    vowels: dict[str, dict] = field(default_factory=dict)
    ifs: dict[str, dict] = field(default_factory=dict)
    hiss: dict[str, dict] = field(default_factory=dict)
    heard: Reach | None = None
    hand: dict = field(default_factory=dict)
    tone: str | dict | float | None = None  # see tone.py

    KEYS = ("name", "about", "amount", "usual", "vowels", "if", *HISS, "heard", "by hand", "tone")
    DIALS = (*NUMBERS, "vowels", "if", "chest", "breath", "formants", "low formants", "high formants", "s", "hiss")

    @property
    def measured(self) -> bool:
        return self.heard is not None

    def times(self, much: float) -> Colour:
        """So many times as much of everything, of what is set by hand too."""
        def more(v: float | dict | list) -> float | dict | list:
            return ({k: more(x) for k, x in v.items()} if isinstance(v, dict) else
                    [more(x) for x in v] if isinstance(v, list) else much * v)
        return replace(self, amount=much * self.amount, hand=more(self.hand))

    def says(self, ph: np.ndarray, h: np.ndarray, loud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How the singer differs from singers in general there."""
        return told(self.usual, self.vowels, self.ifs, self.heard, ph, h, loud)

    # -- the file --

    def save(self, path: str | Path) -> None:
        d = dict(name=self.name, about=self.about, amount=self.amount)
        if self.measured:
            d |= dict(usual=self.usual, vowels=self.vowels) | {"if": self.ifs} | self.hiss | dict(
                heard=dict(notes=[_note(h) for h in self.heard[0]], level=[round(v, 1) for v in self.heard[1]]))
        d |= {"by hand": self.hand} | ({} if self.tone is None else dict(tone=self.tone))
        text = json.dumps(d, ensure_ascii=False, indent=1)
        Path(path).write_text(re.sub(r"[{\[][^{}\[\]]*[}\]]", _one_line, text) + "\n", "utf-8")

    @staticmethod
    def load(path: str | Path) -> Colour:
        from . import tone
        try:
            d = json.loads(Path(path).read_text("utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is no card: {e}") from None
        hand = d.get("by hand", {})
        _named(d, Colour.KEYS, "part of a colour", path)
        _named(d.get("heard", {}), ("notes", "level"), "part of 'heard'", path)
        _numbers(d.get("usual", {}), (*NUMBERS, "breath"), "number of 'usual'", path)
        for k in HISS:
            _numbers(d.get(k, {}), ("middle", "level"), f"number of {k}", path)
        _parts(d, path)
        _dials(hand, path)
        if ("usual" in d) != ("heard" in d):
            raise ValueError(f"{path}: 'usual' and 'heard' belong together; what is set by hand goes under 'by hand'")
        heard = (tuple(map(_height, d["heard"]["notes"])), tuple(map(float, d["heard"]["level"]))
                 ) if "heard" in d else None
        amount = number(d.get("amount", 1.0), "amount", path)
        return Colour(d.get("name", ""), d.get("about", ""), amount, d.get("usual", {}),
                      d.get("vowels", {}), d.get("if", {}), {k: d[k] for k in HISS if k in d}, heard, hand,
                      tone.said(d.get("tone"), Path(path).parent))

    def __str__(self) -> str:
        def one(d: dict) -> str:
            d = d | {k: v for k, v in split(curve(d)).items() if k != "eq"}
            return ", ".join(f"{k} {d[k]:+.1f}" for k in ("brightness", "ring", "fundamental", "breath") if k in d)

        rows = [f"{self.name or 'colour'}: {one(self.usual)}"] + [f"  {p}: {one(d)}" for p, d in self.vowels.items()]
        return "\n".join(rows + [f"  {k}: {v['middle']:.0f} Hz, {v['level']:+.0f} dB" for k, v in self.hiss.items()])


def number(v: object, what: str, where: str | Path) -> float:
    """It, if it is one. One in quotes would be missed only when everything has been sung."""
    if isinstance(v, bool) or not isinstance(v, Real):
        raise ValueError(f"{what} in {where} has to be a number, not {v!r}")
    return float(v)


def _named(part: dict, names: tuple[str, ...], what: str, where: str | Path) -> None:
    if not isinstance(part, dict):
        raise ValueError(f"{part!r} in {where} does not say which {what}, as {{{names[0]!r}: ...}} does")
    for k in part:
        if k not in names:
            raise ValueError(f"no {what} is called {k!r} in {where}; there are: {', '.join(names)}")


def _numbers(part: dict, names: tuple[str, ...], what: str, where: str | Path) -> None:
    """The same for a part that is made of numbers, some of them in the parts "vowels", "if" and "eq"."""
    _named(part, names, what, where)
    for k, v in part.items():
        if k == "eq":
            _numbers(v, BANDS, "band", where)
        elif k not in ("vowels", "if"):
            number(v, k, where)


def _parts(d: dict, where: str | Path) -> None:
    """Finds what is misspelt in the parts "vowels" and "if"."""
    _named(d.get("if", {}), IFS, "'if'", where)
    _named(d.get("vowels", {}), tuple(phones.SYLLABIC), "vowel", where)
    for k in ("if", "vowels"):
        for x in d.get(k, {}).values():
            _numbers(x, NUMBERS, "number", where)


def _dials(d: dict, where: str | Path) -> None:
    _numbers(d, Colour.DIALS, "dial", where)
    _parts(d, where)


def _one_line(part: re.Match) -> str:
    return part[0][0] + " ".join(part[0][1:-1].split()) + part[0][-1]


def _note(h: float) -> str:
    """Octaves above C4 as the nearest note."""
    k = round(60 + 12 * h)
    return f"{'C C# D D# E F F# G G# A A# B'.split()[k % 12]}{k // 12 - 1}"


def _height(note: str) -> float:
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", str(note))
    if not m:
        raise ValueError(f"{note!r} is no note like A3 or F#4")
    k = "C D EF G A B".index(m[1]) + {"#": 1, "b": -1, "": 0}[m[2]]
    return (12 * (int(m[3]) + 1) + k - 60) / 12


# -- reading it --

def read(x: Seen, name: str = "", about: str = "", own: bool = False) -> Colour:
    """The colour of what was seen. own: of a rendering, which is measured only to be corrected: it is taken as it is,
    and what is hardly heard in it is not made up from what singers in general do."""
    if len(x) < 30:
        raise ValueError("too little is sung on held vowels to read a colour from it")
    general, n = timbre.General.load(), len(x)
    many = len(np.unique(x.part))
    # from clip to clip of one song a singer differs almost as much as singers do: seconds do not say much
    trust = np.ones(len(POINTS) + 1) if own else many / (many + general.sure)
    y = mean(x.d) * trust[:-1]
    usual, vowels, rest = split(y), {}, x.d - y
    for k in np.unique(x.ph):
        q = x.ph == k
        y = mean(rest[q]) * q.sum() / (q.sum() + HOLD)
        rest[q] -= y
        vowels[phones.SYMBOLS[k]] = split(y)
    # what is left of brightness and ring in every frame, against height and level
    left = np.linalg.lstsq(np.column_stack([np.ones(len(POINTS)), SLOPE, RING]), np.nan_to_num(rest).T, rcond=None)[0]
    heard = tuple((float(lo), float(np.median(v)), float(hi)) for v in (x.h, x.loud)
                  for lo, hi in [(v.min(), v.max()) if own else np.percentile(v, (3, 97))])
    a = np.column_stack([x.h - heard[0][1], (x.loud - heard[1][1]) / 10])
    a = a - a.mean(0)

    def slopes(y: np.ndarray) -> np.ndarray:
        return np.linalg.solve(a.T @ a + np.diag([n * 0.05, n * 0.15]), a.T @ y)

    ifs = {k: dict(brightness=float(v[0]), ring=float(v[1])) for k, v in zip(IFS, slopes(left[1:].T))}
    # and what these resonances leave open of the first overtone, which goes with the note
    eq, f0 = told(usual, vowels, ifs, heard, x.ph, x.h, x.loud)[0], 440 * 2 ** (x.h - 0.75)
    first = x.first - at(eq, f0) + at(eq, 2 * f0)
    usual["fundamental"] = float(first.mean() * trust[-1])
    for p, d in vowels.items():
        q = x.ph == phones.ID[p]
        d["fundamental"] = float((first[q].mean() - first.mean()) * q.sum() / (q.sum() + HOLD))
        first[q] -= d["fundamental"]
    for k, v in zip(IFS, slopes(first - first.mean())):
        ifs[k]["fundamental"] = float(v)
    usual["breath"], hiss = float(x.air.mean()), {}
    for i, k in enumerate(HISS):
        y = x.hiss[x.hiss[:, 0] == i, 1:]
        if len(y) > (0 if own else 2):
            much = 1.0 if own else len(y) / (len(y) + FEW)
            hz, lv = np.array(general.hiss[k]) + much * (np.median(y, 0) - general.hiss[k])
            hiss[k] = dict(middle=float(2 ** hz), level=float(lv))
    if own:
        return Colour(usual=usual, vowels=vowels, ifs=ifs, hiss=hiss, heard=heard)
    return Colour(name, about, 1.0, short(usual), {k: v for k, d in vowels.items() if (v := short(d))},
                  {k: v for k, d in ifs.items() if (v := short(d))},
                  {k: dict(middle=round(v["middle"], -1), level=round(v["level"], 1)) for k, v in hiss.items()}, heard)


def short(d: dict) -> dict:
    """The numbers of a part as a person would write them, without those that say nothing."""
    out = {k: round(v, 2) for k, v in d.items() if k != "eq" and abs(v) >= 0.05}
    eq = {k: round(float(v), 1) for k, v in zip(BANDS, d.get("eq", [])) if abs(v) >= 0.05}
    return out | ({"eq": eq} if eq else {})


def between(cards: list[Colour], weights: list[float]) -> Colour:
    """The card in the middle of several: what a kind of voice or a school has in common. A vowel that was not heard
    from one of them is there as usual."""
    if not all(c.measured for c in cards):
        raise ValueError("what is only set by hand has nothing to mix; name singers, or files read from recordings")
    row = [(w / sum(weights), c) for w, c in zip(weights, cards)]
    hiss = {}
    for k, usual in timbre.General.load().hiss.items():
        if some := [(w, c.amount, c.hiss[k]) for w, c in row if k in c.hiss]:
            more = sum(w * much * (np.array([np.log2(d["middle"]), d["level"]]) - usual) for w, much, d in some)
            hz, lv = usual + more / sum(w for w, *_ in some)
            hiss[k] = dict(middle=round(float(2 ** hz), -1), level=round(float(lv), 1))
    heard = tuple((min(c.heard[i][0] for c in cards), float(sum(w * c.heard[i][1] for w, c in row)),
                   max(c.heard[i][2] for c in cards)) for i in (0, 1))
    name = " and ".join(c.name for c in cards)
    parts = [_added([(w * c.amount, getattr(c, k)) for w, c in row]) for k in ("usual", "vowels", "ifs")]
    return Colour(name, f"between {name}", 1.0, *parts, hiss, heard, _added([(w, c.hand) for w, c in row]))


def _added(parts: list[tuple[float, dict]]) -> dict:
    """So much of each of these parts of cards, one on top of the other."""
    out = {}
    for k in dict.fromkeys(k for _, d in parts for k in d):
        some = [(w, d[k]) for w, d in parts if k in d]
        if k == "eq":
            y = sum(w * curve(dict(eq=v)) for w, v in some)
            out[k] = {b: round(float(v), 1) for b, v in zip(BANDS, y)}
        else:
            out[k] = _added(some) if isinstance(some[0][1], dict) else round(sum(w * v for w, v in some), 2)
    return out


def _words(what: str | dict) -> str | dict:
    """On a command line {"like": ...} is a text."""
    return json.loads(what) if isinstance(what, str) and what.startswith("{") else what


def is_own(what: str | dict) -> bool:
    """Whether the colour of a recording is asked for, which has to be there."""
    what = _words(what)
    if isinstance(what, dict):
        what = what.get("like") or ""
    return any(re.fullmatch(r"own(:[\d.]+)?", x) for x in ([what] if isinstance(what, str) else what))


def asked(what: str | dict, heard: Example | None = None, at: str | Path = ".") -> Colour:
    """FILE.json, looked for in the folder `at`; the name of a singer; own, of the recording itself; each with :1.5 for
    one and a half times as much of it. Or {"like": one of these, "amount": of what was measured, and dials by hand};
    or several, as a list, or with weights as {name: weight}."""
    what = _words(what)
    if isinstance(what, dict):
        from . import tone
        hand = {k: v for k, v in what.items() if k not in ("like", "amount", "tone")}
        _dials(hand, "a colour")
        like = what.get("like") or []
        if isinstance(like, str):
            c = asked(like, heard, at)
        else:
            w = like if isinstance(like, dict) else dict.fromkeys(like, 1)
            c = between([asked(k, heard, at) for k in w], [number(v, k, "a colour") for k, v in w.items()]
                        ) if w else Colour()
        return replace(c, amount=c.amount * number(what.get("amount", 1), "amount", "a colour"), hand=c.hand | hand,
                       tone=tone.said(what["tone"], at) if "tone" in what else c.tone)
    name, _, much = what.rpartition(":") if re.search(r":[\d.]+$", what) else (what, "", "")
    if name.endswith(".json"):
        c = Colour.load(Path(at) / name)
    elif name != "own":
        from .hue import Palette
        c = Palette.load().colour(name)
    elif heard:
        c = read(of_example(heard), "own")
    else:
        raise ValueError("'own' is the colour of a recording, and there is none")
    return c.times(float(much)) if much else c


def frames_of(e: Example) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The picture of a recording that vox.example has listened to, and its frames as vox.timbre wants them."""
    from .pack import label_frames
    from .rmvpe import fill
    f = {k: v for k, v in label_frames(e.clip, e.n).items() if k in ("ph", "since", "until", "ok")}
    return e.mel, f | dict(f0=fill(e.f0), loud=e.loud, noise=e.noise, voiced=e.voiced)


def of_example(e: Example) -> Seen:
    """What is seen of its singer."""
    return timbre.seen(*frames_of(e))


def believed(c: Colour) -> Colour:
    """A card that was read from a recording, with no more breath than AIR. What never stops there Example.quiet leaves
    out. But in voices that had been separated from an orchestra, where the noise comes and goes with the voice, 10 to
    18 dB were read."""
    if (much := c.usual.get("breath", 0.0)) <= AIR:
        return c
    print(f"{much:.0f} dB more breath than usual was heard. More than {AIR:g} is taken for the recording's noise")
    return replace(c, usual=c.usual | dict(breath=AIR))


def listened(file: Path, lang: str = "", device: str = "cpu") -> Example:
    """What vox.example hears in a recording. Its words may lie beside it, .txt."""
    from . import example
    if not file.is_file():
        raise FileNotFoundError(f"there is no recording {file}")
    words = file.with_suffix(".txt")
    return example.listen(file, lang, words.read_text("utf-8") if words.exists() else "", device)


@plainly
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=new(".json"))
    a.add_argument("recordings", nargs="+", type=Path, help="""of one singer alone; the words may lie beside one, .txt.
        Or names of singers the voices learnt from""")
    a.add_argument("--lang", default="", help="of the recordings, for reading them")
    a.add_argument("--name", default="")
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.device != "cpu":
        from . import polite
        polite.claim()
    if not any(f.suffix for f in o.recordings):  # names
        c = asked(str(o.recordings[0]) if len(o.recordings) == 1 else {"like": [str(f) for f in o.recordings]})
        c = replace(c, name=o.name or c.name)
        c.save(o.out)
        print(c)
        return
    seen, sung = [], 0.0
    for f in o.recordings:
        e = listened(f, o.lang, o.device)
        x = of_example(e.quiet())
        seen.append(x)
        sung += e.n / FPS
        print(f"{f.name}: {e.n / FPS:.0f} s, {len(x) / FPS:.0f} s of it on held vowels")
    x = seen[0]
    for y in seen[1:]:
        x = x + y
    c = believed(read(x, o.name or o.out.stem, f"{len(seen)} recording{'s' * (len(seen) > 1)}, {sung:.0f} s, "
                      f"{len(x) / FPS:.0f} s on held vowels"))
    c.save(o.out)
    print(c)


if __name__ == "__main__":
    main()

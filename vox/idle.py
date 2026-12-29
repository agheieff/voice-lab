"""What a piece.json says without any effect, for `python -m vox.stage look`."""

from __future__ import annotations

from collections import defaultdict

from . import words
from .tempo_hand import late

NEAR = 1e-3  # quarters


def spans(notes: list[dict]) -> list[tuple[float, float]]:
    """From which quarter to which every note lasts; tied ones are one, as score.build has it."""
    out: list[tuple[float, float]] = []
    for x, n in zip([{}, *notes], notes):
        tied = n.get("tie") and x.get("midi") == n["midi"] and not (n.get("lyric") or n.get("ph"))
        out.append((out.pop()[0] if tied else n["q"], n["q"] + n["dur"]))
    return out


def places(p, key: str, wrong) -> list[str]:
    """The places of a table, lean or breaths, at which nobody of those who are meant can do it. wrong: of a quarter and
    the notes of all of them what is wrong there, or nothing."""
    out, meant = [], defaultdict(list)  # by the name under which piece.json has something for them
    for line in p.lines(p.parts):
        meant[p.whose(key, line)].append(line)
    for who, lines in meant.items():
        notes = [x for line in lines for x in spans(p.notes(**line))]
        of = f"{key} for {who}" if who not in (None, "*") else key
        for row in p.own(key, lines[0]) or []:
            at = row if isinstance(row, (str, int)) else row[0]
            if why := wrong(p.at(at), notes, lines):
                out.append(f"{of} at {at}: {why}")
    return out


def of(p) -> list[str]:
    """p: a vox.stage.Piece."""
    from .stage import TABLES, _name

    want, lines = p.want, p.lines(p.parts)
    sung = {name for line in lines for name in (_name(**line), line["part"], "*")}
    out = [f"{key} for {part}: nobody sings this" for key in TABLES if key != "loud" and isinstance(want.get(key), dict)
           for part in want[key] if part not in sung]

    def leaning(q: float, notes: list, lines: list[dict]) -> str:
        if not any(abs(a - q) < NEAR for a, _ in notes):
            return "no note begins there"
        spoken = all(any(a - NEAR < q < b - NEAR and w for a, b, w in p.recit(line)) for line in lines)
        return "in a recitative the words say how long a note is" if spoken else ""

    def breathing(q: float, notes: list, _: list[dict]) -> str:
        free = any(min(abs(a - q), abs(b - q)) < NEAR for a, b in notes)
        return "" if free or not any(a < q < b for a, b in notes) else "everybody is in the middle of a note"

    out += places(p, "lean", leaning) + places(p, "breaths", breathing)
    begins = [a for line in lines for a, _ in spans(p.notes(**line))]
    out += [f"timing, early or late at {p.named(q)}: no note begins there"
            for q in late(p.map, p.manner.get("plan") or {}) if not any(abs(a - q) < NEAR for a in begins)]
    if want.get("sway") and p.manner:
        out.append("sway: timing takes its place")
    elif want.get("sway") and not want.get("phrases"):
        out.append("sway: it goes with phrases, and there are none")
    elif want.get("phrases") and not want.get("sway") and not p.manner:
        out.append("phrases: they need sway or timing")
    said = {words._clean(x) for line in lines for w in p.song(**line).words for x in (w, *w.split("~"))}
    return out + [f"stress for {w!r}: nobody sings this word" for w in want.get("stress") or {}
                  if words._clean(w) not in said]

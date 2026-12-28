"""The pages that stand still: the list of pieces, the title before each, the sources at the end."""

from __future__ import annotations

from collections.abc import Iterator

from pen import Colour, Planes, letters
from roll import Look, write

LANGUAGES = dict(it="Italian", de="German", fr="French", es="Spanish", en="English", ru="Russian", la="Latin",
                 ja="Japanese", ko="Korean", zh="Chinese")
ROOM = 0.76  # of the width, for the longest line; it begins at a sixth


def sung(about: dict) -> str:
    """Voice and language. The language is added where the voice's own words do not name it."""
    voice = about.get("voice", "")
    lang = about.get("lang", "")
    language = about.get("language") or (LANGUAGES.get(lang, "") if isinstance(lang, str) else "")
    named = any(name.lower() in voice.lower() for name in (language, *LANGUAGES.values()) if name)
    return voice if named else ", ".join(filter(None, (voice, language)))


def clock(seconds: float) -> str:
    whole = int(seconds + 1e-6)
    minutes, seconds = divmod(whole, 60)
    return f"{minutes // 60}:{minutes % 60:02}:{seconds:02}" if whole >= 3600 else f"{minutes}:{seconds:02}"


class Page:
    """Lines of text on paper, measured for a height of 1080."""

    def __init__(self, look: Look) -> None:
        self.look, self.out = look, Planes.plain(look.width, look.height, look.paper)

    def line(self, text: str, x: float, y: float, size: float, colour: Colour | None = None, style: str = "roman",
             anchor: float = 0.0) -> float:
        """Returns where the line ends."""
        u = self.look.unit
        ink = colour or self.look.ink
        return x + write(self.out, text, style, x * u, y * u, size * u, ink, self.look.paper, anchor) / u


def fitted(text: str, size: float, room: float, style: str = "roman") -> float:
    return min(size, room / max(letters(text, style)[1], 1e-6))


def wrapped(text: str, size: float, room: float, style: str = "roman") -> Iterator[str]:
    line = ""
    for word in text.split():
        if line and letters(f"{line} {word}", style)[1] * size > room:
            yield line
            line = word
        else:
            line = f"{line} {word}".strip()
    yield line


def balanced(text: str, size: float, room: float) -> list[str]:
    """As few lines as possible, about equally long."""
    lines = list(wrapped(text, size, room))
    while room > size and len(narrow := list(wrapped(text, size, room - size))) == len(lines):
        lines, room = narrow, room - size
    return lines


def title(about: dict, look: Look) -> Planes:
    """Composer, title, work and year, voice and language."""
    page = Page(look)
    wide = look.width / look.unit
    x, room = wide / 6, wide * ROOM
    text = about.get("title", "")
    size = max(66.0, fitted(text, 92, room))
    lines = balanced(text, size, room)
    y = 540 - 0.6 * size * (len(lines) - 1)
    page.line(about.get("by", ""), x, y - 1.35 * size, fitted(about.get("by", "") or " ", 48, room), look.quiet)
    for line in lines:
        page.line(line, x, y, size)
        y += 1.2 * size
    y += 72 - 0.4 * size
    for line, colour in ((about.get("from", ""), look.quiet), (sung(about), look.ink)):
        if line:
            page.line(line, x, y, fitted(line, 40, room), colour)
            y += 60
    return page.out


def contents(name: str, rows: list[tuple[float, dict]], look: Look) -> Planes:
    """When every piece begins, its title, its composer."""
    page = Page(look)
    wide = look.width / look.unit
    x = wide / 6
    step = min(66.0, 780 / max(1, len(rows)))
    size = min(40.0, 0.62 * step)
    y = 540 - (len(rows) - 1) * step / 2 + 0.35 * size + (0.9 * step if name else 0)
    if name:
        page.line(name, x, y - 1.8 * step, fitted(name, min(64.0, 1.6 * size), wide * ROOM))
    at = max(letters(clock(t))[1] for t, _ in rows) * size
    for t, about in rows:
        page.line(clock(t), x + at, y, size, look.quiet, anchor=1.0)
        texts = about.get("title", ""), about.get("by", "")
        room = wide * ROOM + 60 - at - 2.1 * size
        small = min(size, size * room / max(sum(letters(s)[1] for s in texts) * size, 1.0))
        end = page.line(texts[0], x + at + 1.2 * size, y, small)
        page.line(texts[1], end + 0.9 * size, y, small, look.quiet)
        y += step
    return page.out


def sources(text: str, look: Look) -> list[Planes]:
    """A text file as pages: an empty line parts paragraphs, "# " begins a heading."""
    wide = look.width / look.unit
    x, room = wide / 6, wide * ROOM
    for size in range(34, 23, -1):  # one page, if it can be read; or several
        rows = []
        for paragraph in text.strip().splitlines():
            if not paragraph.strip():
                rows.append(("", False, 0.65))
            elif paragraph.startswith("#"):
                rows.append((paragraph.lstrip("# "), True, 1.6))
            else:
                rows += [(line, False, 1.42) for line in wrapped(paragraph, size, room)]
        pages: list[list[tuple[str, bool, float]]] = [[]]
        for row in rows:
            if (sum(r[2] for r in pages[-1]) + row[2]) * size > 920:
                pages.append([])
            pages[-1].append(row)
        if len(pages) == 1:
            break
    out = []
    for rows in pages:
        page = Page(look)
        y = 540 - sum(r[2] for r in rows) * size / 2 + 1.1 * size
        for line, heading, step in rows:
            if line:
                page.line(line, x, y, size, look.ink if heading else look.quiet)
            y += step * size
        out.append(page.out)
    return out

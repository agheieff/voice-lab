"""Claudio Monteverdi, Cruda Amarilli, for five voices (Fifth Book of Madrigals, 1605).

Notes: pitches and lengths from the music21 corpus, madrigal.5.1, which goes back to the edition Ut Orpheus ODH 19A,
bars counted by number because its full-bar rests are stored at double length. The words were damaged there; they are
laid under the notes anew, after Guarini's text: - the word goes on, _ the syllable goes on, ~ two vowels on one note,
' after a syllable: a breath; '~ a breath in the middle of the note, between the two.
"""

from __future__ import annotations

import json
from pathlib import Path

from vox.phones import _nfc
from vox.score import Clock, Song, build
from vox.words import DOUBLES  # noqa: F401  (the same convention: doubled sounds are sung long)

HERE = Path(__file__).parent
BARS = 67
TEXT = {
    "Canto": """Cru- _ da~A- ma- ril- li' cru- _ _ da~A- ma- ril- li' che col no- me~an- co- ra d'a- mar _
        ahi las- so A- ma- ril- li' A- _ _ _ _ ma- ril- li _ del can- di- do li- gu- stro' più can- di-
        da~e più bel- la ma _ de l'a- spi- do sor- do e più sor- da' e più fe- ra e più fu- ga-
        ce~e più fu- ga- ce poi che col dir t'of- fen- do i' mi mor- rò _ ta- cen- do' poi che
        col dir t'of- fen- do _ poi _ che col dir t'of- fen- do i' mi mor- rò' i' mi mor- rò ta-
        cen- do""",
    "Alto": """Cru- _ da~A- ma- ril- li' cru- _ da~A- ma- ril- li' che col no- me~an- co- ra d'a- mar
        ahi las- so A~ma- ril- li' A- ma- ril- _ _ li _ del can- di- do li- gu- stro' più can- di-
        da~e più bel- la' ma de l'a- spi- do sor- do e più sor- da e _ più fe- ra e più fu- ga-
        ce~e più fu- ga- ce poi che col dir t'of- fen- do i' mi mor- rò i' mi mor- rò i' mi mor-
        rò ta- cen- _ do' poi _ che col dir t'of- fen- _ _ do' i' mi mor- rò' poi che col dir t'of-
        fen- _ _ _ do i' mi mor- rò _ ta- cen- _ _ _ _ do""",
    "Tenor": """Cru- da~A- ma- ril- li' cru- da~A- ma- ril- li' che col no- me~an- co- ra d'a- mar'
        ahi _ _ _ _ _ las- _ so' che col no- me~an- co- ra d'a- mar _' ahi _ _ _ _ _ las- so'~a- ma- ra-
        men- te~a- _ ma- ra- _ men- te~in- se- _ _ _ gni' A- ma- _ _ ril- li' A- ma- ril- li _ del can-
        di- do li- gu- stro' più can- di- da~e più bel- la _' ma _ de l'a- spi- do sor- _ _ do' e più
        sor- da' e più fe- ra e più fu- ga- ce~e più fu- ga- ce poi _ che col dir t'of- fen- do'
        poi _ che col dir t'of- fen- _ _ do poi che col dir t'of- fen- do i' mi mor- rò i' mi mor-
        rò i' mi mor- rò _' i' mi mor- rò ta- cen- do""",
    "Quinto": """Cru- _ da~A- ma- ril- li' cru- _ da~A- ma- ril- li' che col no- me~an- co- ra d'a- mar'
        ahi _ _ _ _ _ _ _ _ las- so' che col no- me~an- co- ra d'a- mar _' ahi _ _ _ _ _ las- _ so'~a- _
        ma- ra- men- te~a- _ ma- ra- _ men- te~in- se- _ _ _ gni' A- _ _ ma- ril- li' A- ma- ril- li _
        del can- di- do li- gu- stro' più can- di- da~e più bel- la' ma _ de l'a- spi- do sor- _ _ _
        _ _ do e più sor- da' e più fe- ra e più fu- ga- ce~e più fu- ga- ce poi _ che col dir t'of-
        fen- do i' mi mor- rò poi _ che col dir t'of- fen- do i' mi mor- rò ta- cen- do' poi _ che
        col dir t'of- fen- do _ i' mi mor- rò _ i' mi mor- rò ta- cen- do""",
    "Basso": """Cru- da~A- ma- ril- li' cru- da~A- ma- ril- li' che col no- me~an- co- ra d'a- mar'
        ahi _ _ _ _ _ _ las- so' che col no- me~an- co- ra d'a- mar' ahi _ _ _ _ _ _ _ _ _ _ _ _ _ _
        las- _ so a- ma- ra- men- te~in- se- gni' A- ma- ril- li ma de l'a- spi- do sor- _ do' e più
        sor- da' e più fe- ra e più fu- ga- ce~e più fu- ga- ce poi _ che col dir t'of- fen- _ _ do'
        i' mi mor- rò ta- cen- do i' mi mor- rò ta- cen- do _ i' mi mor- rò _ i' mi mor- rò' i' mi
        mor- rò _ ta- cen- do""",
}
SOUND = {k: _nfc(v).split() for k, v in dict(
    cru="k r u", da="d̪ a", a="a", ma="m a", ril="r i l", li="l i", che="k e", col="k o l", no="n o",
    me="m e", an="a ŋ", co="k o", ra="r a", mar="m a r", ahi="a i", las="l a s", so="s o",
    men="m e n", te="t̪ e", se="s e", gni="ɲ i", can="k a n", di="d̪ i", do="d̪ o", gu="ɡ u",
    stro="s t̪ r o", più="p j u", e="e", bel="b ɛ l", la="l a", de="d̪ e", spi="s p i",
    sor="s o r", fe="f ɛ", fu="f u", ga="ɡ a", ce="tʃ e", poi="p ɔ i", dir="d̪ i r", fen="f ɛ n",
    mi="m i", mor="m o r", rò="r ɔ", ta="t̪ a", cen="tʃ ɛ n", i="i").items()}
SOUND |= {"del": _nfc("d̪ e l").split(), "in": ["i", "n"], "d'a": _nfc("d̪ a").split(),
          "l'a": ["l", "a"], "t'of": _nfc("t̪ o f").split(), "i'": ["i"]}
# bar: quarter notes per minute; the words decide
TEMPO = {1: 84, 8: 84, 9: 88, 12: 80, 14: 72, 16: 74, 20: 82, 25: 70, 26: 76, 28: 92, 33: 96, 37: 92, 38: 84,
         42: 92, 43: 108, 46: 112, 47: 104, 48: 92, 52: 86, 56: 84, 62: 80, 64: 74, 66: 60, 67: 48, 68: 48}


def clock(lead: float = 0.0) -> Clock:
    return Clock([(4.0 * (b - 1), t) for b, t in TEMPO.items()], lead, ramp=True)


def notes(voice: str) -> list[dict]:
    rows = json.loads((HERE / "cruda-amarilli.notes.json").read_text("utf-8"))[voice]
    tokens = TEXT[voice].split()
    assert len(rows) == len(tokens), (voice, len(rows), len(tokens))
    out: list[dict] = []
    cut = []
    for r, t in zip(rows, tokens):
        if "'~" in t:
            a, b = t.split("'~")
            half = r["dur"] / 2
            cut += [(r | dict(dur=half), a + "'"), (r | dict(q=r["q"] + half, dur=half, tie=False), b)]
        else:
            cut.append((r, t))
    for r, t in cut:
        n = dict(q=r["q"], dur=r["dur"], midi=r["midi"], tie=r["tie"])
        breath = t.endswith("'") and t != "i'"
        t = t[:-1] if breath else t
        if t != "_":
            ph: list[str] = []
            for piece in t.rstrip("-").lower().split("~"):
                s = SOUND[piece]
                ph += s[1:] if ph and ph[-1] == s[0] else s  # da~A: one a
            n |= dict(ph=ph, lyric=t.rstrip("-"), join=t.endswith("-") or None)
        if breath:
            n["breath"] = True
        out.append(n)
    return out


def song(voice: str, lead: float = 0.0, transpose: int = 0) -> Song:
    """The clefs are high ones, which singers of the time read about a fourth lower: transpose -5."""
    return build(notes(voice), "it", clock(lead), transpose)


if __name__ == "__main__":
    for v in TEXT:
        s = song(v)
        print(v, len(s.syllables), "syllables", round(s.length, 1), "s", sum(y.breath for y in s.syllables),
              "breaths;", " ".join(s.words)[:110])

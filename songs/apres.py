"""Gabriel Fauré, Après un rêve, op. 7 no. 1 (1877, words by Romain Bussine).

Score: OpenScore Lieder Corpus, lc6810863, CC0. The sung French is written out by hand, with the
liaisons and the mute e that a singer makes: one group of sounds per syllable. | parts words.

    python -m songs.apres OUT_DIR     the piano, played by MuseSounds at the singer's tempo
"""

from __future__ import annotations

import sys
from pathlib import Path

from vox import tempo
from vox.phones import _nfc
from vox.rubato import sway
from vox.score import Clock, Song, build, musicxml

HERE = Path(__file__).parent
IPA = """
d̪ ɑ̃ | z œ̃ | s ɔ , m ɛ j | k ə | ʃ a ʁ , m ɛ | t̪ ɔ̃ | n i , m a , ʒ ə |
ʒ ə | ʁ ɛ , v ɛ | l ə | b ɔ , n œ ʁ | a ʁ , d̪ ɑ̃ | m i , ʁ a , ʒ ə |
t̪ e | z j ø | z e , t̪ ɛ | p l y | d̪ u | t̪ a | v w a | p y | ʁ e | s ɔ , n ɔ , ʁ ə |
t̪ y | ʁ ɛ , j ɔ , n ɛ | k ɔ | m œ̃ | s j ɛ | l e , k l ɛ , ʁ e | p a ʁ | l o , ʁ ɔ , ʁ ə |
t̪ y | m a , p ə , l ɛ | z e | ʒ ə | c i , t̪ ɛ | l a | t̪ ɛ , ʁ ə |
p u ʁ | m ɑ̃ , f ɥ i | ʁ a , v ɛ k | t̪ w a | v ɛ ʁ | l a | l y , mʲ ɛ , ʁ ə |
l e | s j ø | p u ʁ | n u | z ɑ̃ , t̪ ʁ u , v ʁ ɛ | l œ ʁ | n y , ə |
s p l ɑ̃ , d̪ œ ʁ | z ɛ̃ , k ɔ , n y , ə | l y , œ ʁ | d̪ i , v i , n ə | z ɑ̃ , t̪ ʁ ə , v y , ə |
e , l ɑ s | e , l ɑ s | t̪ ʁ i s , t̪ ə | ʁ e , v ɛ j | d̪ e | s ɔ̃ , ʒ ə |
ʒ ə | t̪ a , p ɛ | l o | n ɥ i | ʁ ɑ̃ | m w a | t̪ e | m ɑ̃ , s ɔ̃ , ʒ ə |
ʁ ə , v j ɛ̃ | ʁ ə , v j ɛ̃ | ʁ a , d̪ i , j ø , z ə |
ʁ ə , v j ɛ̃ | o | n ɥ i | m i s , t̪ e , ʁ i , j ø , z ə
"""
# quarter notes at which a singer breathes although no rest is written
BREATHS = (12.0, 24.0, 33.0, 57.0, 69.0, 77.0, 83.0, 89.0, 92.0, 94.0, 101.0, 106.667, 113.0, 116.0, 119.0, 125.0,
           128.0)
# quarter: tempo; the triplets flow, the ends of lines and the great climax give way
TEMPO = [(0, 58), (9, 60), (11.5, 54), (13, 60), (19, 62), (21, 58), (24, 60), (31, 58), (33, 62), (40, 64), (42.5, 58),
         (44, 60), (48, 60), (56, 62), (62, 58), (64, 60), (67, 57), (69, 61), (75, 60), (77, 60), (82, 62), (87, 58),
         (89, 62), (90, 56), (92, 54), (94, 58), (96, 60), (99, 56), (101, 57), (105, 58), (110, 56), (113, 58),
         (116, 62), (119, 62), (120, 58), (123, 56), (125, 60), (126, 57), (129, 54), (131, 50), (133, 52),
         (135, 46), (138, 44), (144, 40)]
PULSE = 60  # and without all that
LOUD = [(0, "p"), (12, "mp"), (24, "p"), (33, "mp"), (40, "mf"), (44, "mp"), (48, "mp"), (57, "mf"), (67, "mp"),
        (69, "mp"), (77, "mf"), (87, "mf"), (89, "f"), (92, "mf"), (94, "mp"), (101, "mf"), (111, "mp"), (113, "mf"),
        (116, "f"), (123, "f"), (125, "mp"), (128, "p"), (133, "p"), (138, "pp")]


# notes the singer leans on, by how many beats at full freedom
LEAN = {3: .1, 6: .35, 8.667: .1, 9: .15, 13: .35, 15: .2, 18: .15, 20.667: .15, 25: .1, 27: .3, 30: .15, 34: .3,
        38: .1, 39: .1, 41.667: .1, 42: .25, 49: .1, 51: .4, 53.667: .1, 54: .15, 58: .35, 60: .2, 63: .2, 65.667: .15,
        72: .3, 75: .15, 78: .05, 81: .1, 83: .1, 84: -.05, 84.667: -.05, 85: -.05, 86: .1, 87: .25, 90: .6, 93: .1,
        95: .15, 96: .2, 97.667: .2, 101.75: .05, 102: .4, 104: .15, 108: .2, 110: .1, 114: .2, 117: .25, 120: .5,
        123: .1, 126: .2, 129: .3, 130.5: .1, 131: .1, 132: .2, 133.667: .15, 135: .15}


def clock(lead: float = 0.0, breathe: float = 0.4, timing: dict | None = None, seed: int = 0) -> Clock:
    """breathe: how much the beat gives and takes with the phrases; 0 is what the tempi say. timing: habits of tempo
    or a plan by hand (vox/tempo.py), in the place of all that."""
    edge = sorted([0, 3, 45, 48, *BREATHS, 138, 147])
    if timing:
        rows, info = musicxml(HERE / "apres-un-reve.musicxml", "Voice")
        parts = [(float(a), float(b), 1.0) for a, b in zip(edge, edge[1:])]
        return tempo.clock(tempo.scored(rows, info, [(0, PULSE)], groups=dict(phrase=parts)), timing, None, seed, lead)
    return Clock(TEMPO, lead, ramp=True, sway=sway(list(zip(edge, edge[1:])), breathe))


def notes() -> list[dict]:
    rows, _ = musicxml(HERE / "apres-un-reve.musicxml", "Voice")
    words = [[s.split() for s in w.split(",")] for w in _nfc(IPA).replace("\n", " ").split("|")]
    flat = [(s, i + 1 < len(w)) for w in words for i, s in enumerate(w)]
    at = [n for n in rows if n.get("lyric")]
    assert len(at) == len(flat), (len(at), len(flat))
    for n, (ph, join) in zip(at, flat):
        n |= dict(ph=ph, join=join)
    for a, b in zip(rows, rows[1:]):
        if any(abs(b["q"] - x) < 0.01 for x in BREATHS):
            a["breath"] = True
    for n in rows:
        n["lean"] = next((v for q, v in LEAN.items() if abs(q - n["q"]) < 0.01), 0.0)
        n["dyn"] = [v for q, v in LOUD if q <= n["q"] + 1e-6][-1]
    return rows


def song(lead: float = 0.0, transpose: int = 0, breathe: float = 0.4, timing: dict | None = None) -> Song:
    return build(notes(), "fr", clock(lead, breathe, timing), transpose)


def piano(out: Path, timing: dict | None = None) -> None:
    from vox.accompany import export, follow

    softer = dict(f="mf", mf="mp", mp="p", p="pp", pp="pp")
    loud: list[tuple[float, str]] = []
    for q, v in LOUD:
        if not loud or loud[-1][1] != softer[v]:
            loud.append((q, softer[v]))
    out.mkdir(parents=True, exist_ok=True)
    follow(HERE / "apres-un-reve.musicxml", out / "apres.musicxml", "Piano", clock(timing=timing), loud=loud)
    export(out / "apres.musicxml", out / "apres.wav")


if __name__ == "__main__":
    piano(Path(sys.argv[1]) / "piano", tempo.asked(sys.argv[2]) if len(sys.argv) > 2 else None)

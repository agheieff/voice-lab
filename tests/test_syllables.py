"""A word that stays on one pitch: the performer is told of it as one note, but it is as many as it has syllables. What
is asked of one of them it gets, and no other. Nothing is sung here: the performer is made up."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vox import chain, declaim, perform, phones, score, sing, take
from vox.audio import FPS

LATIN = "Do-mi-ne De-us rex coe-les-tis"
HANDEL = "quest'al-ma guer-rie-ra ven-det-ta fa-rà"


class Clock:
    """Every consonant takes 70 ms."""
    most = torch.full((len(phones.SYMBOLS), 2), 0.2)

    def __call__(self, ids: torch.Tensor, *_) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full(ids.shape, float(np.log(0.07))), torch.full(ids.shape, 0.01)


def line(text: str, lang: str, pitches: tuple[int, ...] = (67,), dur: float = 1.0) -> score.Song:
    rows = [(s, k + 1 < len(w.split("-"))) for w in text.split() for k, s in enumerate(w.split("-"))]
    return score.build([dict(q=k * dur, dur=dur, midi=pitches[k % len(pitches)], lyric=s, join=more)
                        for k, (s, more) in enumerate(rows)], lang, score.Clock([(0, 80)]))


def performed(song: score.Song, hand: take.Hand | None = None, **style) -> tuple[list[chain.Link], dict]:
    """The notes, and what the voice is told of a performer who comes to every vowel from above, always equally loud."""
    one = sing.Singer.__new__(sing.Singer)
    one.dev, one.voice, one.pmeta, one.habits = "cpu", None, dict(singers=["IT-Bass-1"]), perform.SINGERS

    def curves(b: dict, **_) -> tuple[torch.Tensor, ...]:
        flat = torch.ones(2, b["ph"].shape[1])
        return 2 * torch.exp(-b["since"] / 4) * flat, -20 * flat, -45 * flat

    one.perf = SimpleNamespace(sing=curves, ctx=SimpleNamespace(singer=SimpleNamespace(weight=torch.zeros(2, 8))),
                               shape=perform.Shape(1), traits=None, stress=None)
    st = sing.Style(voice={"IT-Bass-1": 1.0}, vibrato=0.0, **style)
    rec = sing.plan(song, Clock(), [], st, lead=0.8) | dict(lead=0.8)
    if hand:
        rec, song = hand.take_up(rec, song, [], None)
    row = hand.row if hand else chain.links(rec, rec["starts"], rec["codas"])
    return row, {k: v[0].numpy() for k, v in one.performance(song, rec, st, hand=hand).items() if v.ndim > 1}


def vowels(row: list[chain.Link]) -> list[slice]:
    return [slice(int(np.ceil(n.at * FPS)), int(off * FPS)) for n, off in zip(row, chain.vowel_ends(row))]


@pytest.mark.parametrize("school", [None, "opera", "early"])
@pytest.mark.parametrize("text, lang, pitches", [
    (LATIN, "la", (67,)), (LATIN, "la", (67, 69, 65)), (LATIN, "la", (67, 67, 67, 69, 65, 72)), (HANDEL, "it", (62,))])
def test_a_strong_syllable_is_louder_than_a_weak_one_on_the_same_pitch_too(text, lang, pitches, school):
    song = line(text, lang, pitches)
    row, b = performed(song, accents=6.0, school=school)
    loud = np.array([b["loud"][q].mean() for q in vowels(row)])
    want = declaim.accents(song, 6.0)
    assert set(want) == {-3.0, 3.0}
    assert loud[want > 0].mean() - loud[want < 0].mean() == pytest.approx(6, abs=0.5)
    assert loud - loud.mean() == pytest.approx(want - want.mean(), abs=1.0)


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("text, lang", [(LATIN, "la"), (HANDEL, "it")])
def test_in_a_recitative_the_weak_syllables_go_straight_to_their_note(text, lang, moved):
    song = line(text, lang, (67, 67, 67, 67, 69))
    for y in song.syllables:
        y.spoken = True
    hand = take.Hand(take.Take(notes=[dict(n=4, late=250)]), []) if moved else None
    ways = declaim.ways(song)
    row, b = performed(song, hand, school="opera", approach=True)
    high = 12 * np.log2(b["f0"] / 440) + 69 - b["note"]
    begin = np.array([high[q.start:q.start + 2].mean() for q in vowels(row)])
    assert 0 < len(ways) < len(row)
    assert {k for k, x in enumerate(begin) if x < 0.1} == set(ways)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_a_school_for_one_syllable_of_a_word_on_one_pitch(n):
    song = line(LATIN, "la")
    row, was = performed(song, take.Hand(take.Take(), []), school="early", accents=3.0)
    _, now = performed(song, take.Hand(take.Take(notes=[dict(n=n, school=dict(width=2.0))]), []), school="early",
                       accents=3.0)
    changed = [np.abs(12 * np.log2(now["f0"][q] / was["f0"][q]))[2:-2].max() > 0.05 for q in vowels(row)]
    assert changed == [k == n - 1 for k in range(len(row))]

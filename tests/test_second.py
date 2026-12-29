"""The test of the second half finds out what a sample tells: here the truth is known."""
import types

import numpy as np
import pytest

from vox import like, like_time, second


def case(name, bpm, piece="a", wander=0.0, seed=0, late=0.0, sections=None):
    rng, bars = np.random.default_rng(seed), [[4 * k, 4, "4/4", "C"] for k in range(40)]
    d = 60 / bpm * np.exp(wander * rng.normal(size=160))
    clock = [[q, t] for q, t in zip(range(161), np.append(0, np.cumsum(d)))]
    words = ["la", "le", "li", "lo"]
    sung = [dict(part="v", q=q, to=q + 1, midi=[60 + q % 5], word=words[q % 4], w=q, k=0, text=words[q % 4],
                 on=clock[q][1] + late + 0.01 * rng.normal(), off=clock[q][1] + 0.3, sure=1.0) for q in range(160)]
    data = dict(bars=bars, clock=clock, sung=sung, lang="it", sections=sections or [])
    return like.Case(name, name, piece, "early", data)


def test_what_was_played_is_read():
    x = like_time.read(case("a", 96, wander=0.02, late=0.05), 0, 30)
    assert x["tempo"][0] == pytest.approx(96, rel=0.03) and x["tempo"][1] < 3
    assert x["late"][0] == pytest.approx(50, abs=8) and x["uneven"][0] < 5
    assert "words" in x and "tempo" not in like_time.read(case("a", 96), 0, 3)  # too short to say anything


def test_halves_lie_in_one_section():
    c = case("a", 120, sections=[[0, 80, "recit"], [80, 160, "air"]])  # 40 seconds each, too short for two halves
    assert c.halves() == [] and c.halves(20) == [(0, 20, 40), (40, 60, 80)]


def test_what_is_seen_counts_as_far_as_it_is_sure():
    numbers = dict(x=("", "plain"), y=("", "ratio"), z=("", "plain"))
    out = like.fill(dict(x=0.0, y=100.0), dict(x=(10.0, 1.0), y=(200.0, 0.01), z=3), dict(x=1.0, y=0.5),
                    numbers)
    assert out == dict(x=pytest.approx(5), y=pytest.approx(200, rel=0.01), z=3.0)  # by hand it is as it is


def test_listening_wins_what_there_is_to_win():
    """Tempi that differ from piece to piece by a third: thirty seconds tell it. A chance number tells nothing."""
    rng = np.random.default_rng(1)
    cases = [case(str(k), 90 * np.exp(0.3 * rng.normal()), f"p{k}", 0.03, k) for k in range(80)]
    numbers = dict(tempo=("", "ratio"), dice=("", "plain"))

    def read(c, a, b):
        return dict(tempo=like_time.read(c, a, b)["tempo"], dice=(float(rng.normal()), 1.0))

    rows, made = second.table(types.SimpleNamespace(NUMBERS=numbers, read=read), cases)
    u, r, f, i = np.median(rows["tempo"], 0)
    assert u > 10 and f < 3 and made == {}
    u, r, f, i = np.median(rows["dice"], 0)
    assert f < r and f == pytest.approx(u, rel=0.3)  # an unsure number is not believed
    assert "tempo" in second.show(rows, {})

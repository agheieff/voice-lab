import pytest

from vox import plan


def test_tempo_words():
    assert plan.word("Sehr langsam") < plan.word("Etwas langsam") < plan.word("Mässig") < plan.word("Allegro vivace")
    assert plan.word("Allegro non troppo") < plan.word("Allegro") and plan.word("dolce") is None is plan.word(None)


def test_long_notes_go_faster_by_the_quarter_and_a_word_counts():
    def fast(dur, mark=None):
        notes = [dict(q=dur * k, dur=dur, midi=60) for k in range(int(32 / dur))]
        return plan.tempo(plan.facts(notes, [(4.0 * k, 4.0, "4/4") for k in range(8)], mark), notes)

    assert fast(0.5) < fast(1) < fast(2) and fast(1, "Adagio") < fast(1) < fast(1, "Allegro")
    assert fast(1 / 8, "Presto") * 8 / 60 <= 1 / plan.SHORT + 1e-6  # nobody sings faster


def test_a_recitative_is_seen_and_so_is_where_it_ends():
    bars = [(4.0 * k, 4.0, "4/4") for k in range(16)]
    sung = [dict(q=k / 2, dur=0.5, midi=60, lyric="la") for k in range(64)]  # eight bars of syllables
    sung += [dict(q=32.0 + k, dur=1.0, midi=60, lyric="la") for k in range(32)]
    others = [2.0 * k for k in range(16)] + [32 + k / 2 for k in range(64)]  # then the players move
    (a, b), = plan.spoken(bars, sung, others, {32.0})
    assert a == 0 and b == pytest.approx(32, abs=4)
    assert plan.spoken(bars, sung, others, several=[(0, 64)]) == []

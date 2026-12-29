"""A word that stays on one pitch: the performer is told of it as one note, but it is as many as it has syllables. What
is asked of one of them it gets, and no other. Nothing is sung here: the performer is made up."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vox import chain, declaim, perform, phones, score, sing, take
from vox.audio import FPS, HOP

LATIN = "Do-mi-ne De-us rex coe-les-tis"
HANDEL = "quest'al-ma guer-rie-ra ven-det-ta fa-rà"
# Latin and Italian are spelled by rules, the others by dictionaries, which a clone does not have before vox.fetch
SAID = {"fr": "lui=l ɥ i, luit=l ɥ i, la=l a, nuit=n ɥ i",
        "en": "new=n j u, lily=l ɪ l i, not=n ɑ tʰ, at=æ tʰ, all=ɑ l, i=aɪ, an=æ n, apple=æ pʰ ə l",
        "es": "el=e l, alma=a l m a, los=l o s, ojos=o x o s",
        "de": "soll=z ɔ l, ich=ɪ ç, kampf=kʰ a m pf, herbst=h ɛ ʁ p s t, springt=ʃ p ʁ ɪ ŋ t, schnell=ʃ n ɛ l"}


class Clock:
    """Every consonant takes 70 ms."""
    most = torch.full((len(phones.SYMBOLS), 2), 0.2)

    def __call__(self, ids: torch.Tensor, *_) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full(ids.shape, float(np.log(0.07))), torch.full(ids.shape, 0.01)


def line(text: str, lang: str, pitches: tuple[int, ...] = (67,), dur: float = 1.0) -> score.Song:
    rows = [(s, k + 1 < len(w.split("-"))) for w in text.split() for k, s in enumerate(w.split("-"))]
    said = SAID[lang].split(", ") if lang in SAID else []
    return score.build([dict(q=k * dur, dur=dur, midi=pitches[k % len(pitches)], lyric=s, join=more)
                        for k, (s, more) in enumerate(rows)], lang, score.Clock([(0, 80)]),
                       sounds={w: phones._nfc(x).split() for w, _, x in (y.partition("=") for y in said)})


def performed(song: score.Song, hand: take.Hand | None = None, fade: float = 0.0, **style
              ) -> tuple[list[chain.Link], dict]:
    """The notes, and what the voice is told of a performer who comes to every vowel from above, always equally loud, or
    fading by so many dB in a second of every note."""
    one = sing.Singer.__new__(sing.Singer)
    one.dev, one.voice, one.pmeta, one.habits = "cpu", None, dict(singers=["IT-Bass-1"]), perform.SINGERS

    def curves(b: dict, **_) -> tuple[torch.Tensor, ...]:
        flat = torch.ones(2, b["ph"].shape[1])
        return 2 * torch.exp(-b["since"] / 4) * flat, (-20 - fade * b["n_since"] / FPS) * flat, -45 * flat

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


def between(song: score.Song, **style) -> list[tuple[float, float, dict[str, float]]]:
    """Of every two vowels: seconds from one to the next, those of the consonants, and each consonant's."""
    rec = sing.plan(song, Clock(), [], sing.Style(voice={"IT-Bass-1": 1.0}, life=0.0, **style), lead=0.8)
    row = chain.links(rec, rec["starts"], rec["codas"])
    parts = [[*a.tail, *b.onset] for a, b in zip(row, row[1:])]
    return [(b.at - a.at, sum(d for _, d in p), dict(p)) for a, b, p in zip(row, row[1:], parts)]


@pytest.mark.parametrize("dur", [0.25, 0.5, 1.0])
def test_consonants_that_close_a_syllable_take_their_time(dur):
    """ven-det-ta al-ma fa-rà at 80 beats a minute: nd, tt and lm close a syllable, the others do not."""
    song = line("ven-det-ta al-ma fa-rà", "it", dur=dur)
    was, half, now = (between(song, closed=c) for c in (0.0, 0.5, 1.0))
    share, most = declaim.SHUT
    for k, (a, b, c) in enumerate(zip(was, half, now)):
        if k in (0, 1, 3):
            assert c[1] >= min(share * c[0], most, c[0] - declaim.VOWEL) - 0.002 and a[1] - 1e-6 <= b[1] <= c[1] + 1e-6
            assert c[1] <= max(share * c[0], a[1]) + 0.002  # the vowel before keeps the rest
        else:
            assert c == a
    double = now[1][2]
    assert double["t̪|"] > 2 * double["t̪"]  # the closure is held, not the opening


def test_the_notes_of_a_run_are_parted_and_the_words_are_not():
    song = score.build([dict(q=k / 4, dur=0.25, midi=67 + k % 3) | (dict(lyric="ar", join=True) if not k else {})
                        for k in range(8)] + [dict(q=2, dur=2, midi=67, lyric="mi")], "it", score.Clock([(0, 90)]))
    row, was = performed(song)
    _, now = performed(song, detach=5.0)
    fall = now["loud"] - was["loud"]
    at = [round(n.at * FPS) for n in row]
    assert [round(float(fall[i - 2:i + 3].min())) for i in at] == [0, *[-5] * 7, 0]
    assert all(fall[(a + b) // 2] > -0.5 for a, b in zip(at, at[1:]))


def test_a_last_syllable_keeps_its_voice_until_it_ends():
    n = int(FPS)
    vowel, loud = np.arange(n) < 0.5 * FPS, -20 - 30 * np.arange(n) / n
    lift = declaim.stayed(loud, vowel, [(0, n)], 1.0)
    new = loud + lift
    e = int(vowel.sum())
    assert new[int(0.05 * FPS):e - int(0.07 * FPS)].min() > new[int(0.05 * FPS)] - 6
    assert (lift >= 0).all() and lift[e - 1] < 0.8 * lift.max() and np.array_equal(new[e:], loud[e:])
    assert not declaim.stayed(loud, vowel, [(0, n)], 0.0).any()
    assert not declaim.stayed(loud, np.arange(n) < 0.2 * FPS, [(0, n)], 1.0).any()  # a short one is let go


def test_a_double_consonant_is_one_long_sound_wherever_the_syllables_part():
    """guer-rie and dell'or-to have both halves in the first syllable, ter-ra one in each. No recording has two."""
    song = line("guer-rie-ra dell'or-to ter-ra", "it", dur=0.25)
    for style in {}, dict(way="declaimed"):
        rec = sing.plan(song, Clock(), [], sing.Style(voice={"IT-Bass-1": 1.0}, life=0.0, **style), lead=0.8)
        assert not [p for p, q, a, b in zip(rec["ph"], rec["ph"][1:], rec["pitch"], rec["pitch"][1:])
                    if p == q and p not in phones.SYLLABIC and a == b]
    was, now = (between(song, closed=c)[0][2]["r"] for c in (0.0, 1.0))
    assert was < 0.075 and now == pytest.approx(declaim.STROKES, abs=0.012)  # time for two strokes of the tongue


def lowered(sounds: list[tuple[str, int, int]]) -> list[float]:
    """dB by which each sound steps back at most: its name, how many frames it lasts, and what it closes."""
    of = np.repeat(np.arange(len(sounds)), [n for _, n, _ in sounds])
    ph, closes = (np.array([x[k] if k else phones.ID[x[0]] for x in sounds])[of] for k in (0, 2))
    down = -sing._aside(torch.zeros(1, len(ph), 128), ph, closes, 1.0)[0, :, 5].numpy() * 20 / np.log(10)
    return [float(down[of == k].max()) for k in range(len(sounds))]


@pytest.mark.parametrize("n", [4, 8, 13, 20])
def test_an_l_that_closes_a_syllable_steps_back_and_one_that_begins_it_does_not(n):
    deep = lowered([(p, n, c) for p, c in zip("almalansalja", [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])])
    want = np.array([0, declaim.ASIDE["l"], 0, 0, 0, 0, declaim.ASIDE["n"], 0, 0, 0, 0, 0])
    assert (deep <= want + 1e-3).all() and (deep >= 0.75 * want).all()  # one of 50 ms has no time for all of it


def test_a_double_l_steps_back_twice_as_far():
    deep = lowered([("a", 10, 0), ("l", 14, 2), ("a", 10, 0), ("l", 5, 0), ("a", 10, 0), ("l", 5, 2), ("a", 10, 0)])
    assert deep == pytest.approx([0, 2 * declaim.ASIDE["l"], 0, 0, 0, 2 * declaim.ASIDE["l"], 0], abs=1e-3)


@pytest.mark.parametrize("dur", [0.25, 0.5, 1.5])
@pytest.mark.parametrize("text, lang, want", [
    ("la lu-na nuo-vo lie-to ca-ra", "it", ""), ("lui luit la nuit", "fr", ""), ("new li-ly", "en", ""),
    ("dell'or-to", "it", "l2 r1"), ("nell' o-ra", "it", "l2"), ("an-no bel-lo", "it", "n2 l2"),
    ("al lem-bo", "it", "l2 m1"), ("al-ma ven-de", "it", "l1 n1"), ("ter-ra guer-rie-ra", "it", "r2 r2"),
    ("per a-mo-re non è", "it", ""), ("per me", "it", "r1"), ("glo-ria", "it", ""), ("not at all I", "en", ""),
    ("el al-ma", "es", "l1"), ("soll ich", "de", "l1")])
def test_the_plan_says_which_sounds_close_a_syllable(text, lang, want, dur):
    """However long they are: 2 is a double one, 1 stands before a consonant, or closes where nothing goes over."""
    b = performed(line(text, lang, dur=dur), way="declaimed")[1]
    ph = [phones.SYMBOLS[int(p)] for p in b["ph"]]
    begins = [a for a, (p, q) in enumerate(zip(["", *ph], ph)) if p != q and q in ("l", "m", "n", "r")]
    assert [f"{ph[a]}{b['closes'][a]:.0f}" for a in begins if b["closes"][a]] == want.split()


def test_an_l_made_longer_by_hand_stays_what_it_is():
    song = line("la lu-na al-ma", "it", dur=0.5)
    row, was = performed(song, take.Hand(take.Take(), []), way="declaimed")
    longer = {p: [(q, 0.16 if q == "l" else d) for q, d in x] for p, x in (("lu", row[1].onset), ("al", row[3].tail))}
    hand = take.Hand(take.Take(notes=[dict(n=2, sounds=f"l={longer['lu'][0][1] * 1000:.0f} u"),
                                      dict(n=4, sounds=f"a l={longer['al'][0][1] * 1000:.0f}")]), [])
    now = performed(song, hand, way="declaimed")[1]
    length = [[c - a for a, c in sing._runs(b["ph"] == phones.ID["l"])] for b in (was, now)]
    marks = [[int(b["closes"][a:c].max()) for a, c in sing._runs(b["ph"] == phones.ID["l"])] for b in (was, now)]
    assert marks == [[0, 0, 1]] * 2 and length[1][1] > length[0][1] + 3 and length[1][2] > length[0][2] + 3


@pytest.mark.parametrize("scored", [True, False])
def test_a_written_take_still_says_what_is_double(scored):
    song = line("al lem-bo dell' or-to vit-to-ria guer-rie-ra an-no al-ma", "it", dur=0.5)
    st = sing.Style(voice={"IT-Bass-1": 1.0}, life=0.0, way="declaimed")
    rec = sing.plan(song, Clock(), [], st, lead=0.8) | dict(lead=0.8)
    hand = take.Hand(take.Take(), [])
    hand.take_up(rec, song, [], None)
    hand.said = [{}] * len(hand.row)
    written = hand.full("it", rec["n"] / FPS)
    said = [d["sounds"] for d in written.notes]
    assert [x.split("=")[0] for x in said[1:2]] == ["lː"] and "lː" in said[3].split()[-1] and "rː" in said[9]
    again = take.respell(song, written) if scored else take.song(written)
    now = sing.plan(again, Clock(), [], st, lead=0.8)
    assert list(zip(now["ph"], now["closes"])) == list(zip(rec["ph"], rec["closes"]))


def test_a_long_r_gets_another_stroke_on_either_side_and_a_short_or_a_single_one_none():
    ph = np.repeat([phones.ID[p] for p in ("a", "r", "a", "r", "a", "r", "a")], [10, 10, 10, 4, 10, 10, 10])
    closes = np.repeat([0, 2, 0, 2, 0, 0, 0], [10, 10, 10, 4, 10, 10, 10])
    m = torch.zeros(1, len(ph), 128)
    m[0, 14] = m[0, 31] = m[0, 48] = -1.0  # the one stroke that the voice makes of each
    now = sing._rolled(m, ph, closes, 1.0)[0, :, 70].numpy()
    assert np.flatnonzero(now < -0.9).tolist() == [11, 14, 17, 31, 48]
    assert torch.equal(sing._rolled(m, ph, closes, 0.0), m)


def test_the_picture_is_lowered_where_the_way_asks_for_it():
    """As in test_colour.test_without_a_colour_the_picture_is_what_the_voice_painted: a voice that paints all alike."""
    size = [10, 8, 6, 10, 10, 10]
    ph, closes = np.repeat([phones.ID[p] for p in "almara"], size), np.repeat([0, 1, 0, 0, 2, 0], size)
    n, given, s = len(ph), {}, object.__new__(sing.Singer)
    none, flat = torch.zeros(1, n, dtype=torch.long), torch.ones(1, n)
    painted = torch.zeros(1, n, 128) - 1.0 * (torch.arange(n) == 39)[None, :, None]
    s.dev, s.meta = "cpu", dict(singers=[])
    s.voice = SimpleNamespace(shape=SimpleNamespace(hues=0), paint=lambda b, **_: painted,
                              ctx=SimpleNamespace(singer=SimpleNamespace(weight=torch.zeros(1, 4))))
    s.voc = SimpleNamespace(long=lambda x, f0: given.update(m=x[0].numpy()) or torch.zeros(1, n * HOP))
    b = dict(ph=torch.from_numpy(ph)[None], closes=torch.from_numpy(closes)[None], f0=220 * flat, loud=-20 * flat,
             noise=-45 * flat, hum=-99 * flat, note=flat, clear=0 * flat, n_since=0 * flat, lang=none, tech=none,
             ph_prev=none, ph_next=none)
    s.sound(b, sing.Style(diction=None, closed=1.0))
    assert given["m"][14, 5] < -0.5 and np.sum(given["m"][34:44, 70] < -0.9) == 3


def test_a_last_syllable_is_held_in_a_performance_too():
    song = line("ven-det-ta fa-rà", "it", dur=0.8)
    (row, was), (_, now), (_, more) = (performed(song, fade=20, stay=x) for x in (0.0, 1.0, 3.0))
    e = round(row[-1].end * FPS) - 9
    assert now["loud"][e] > was["loud"][e] + 2 and np.array_equal(now["loud"], more["loud"])  # it does not swell


def test_a_double_r_makes_the_next_vowel_30_ms_late_at_most():
    song = line("guer-rie-ra", "it", dur=0.12)
    was, now = (between(song, closed=c)[0][0] for c in (0.0, 1.0))
    assert 0.001 < now - was < declaim.LATE + 0.001


@pytest.mark.parametrize("text, lang", [("per a-mor", "it"), ("non è", "it"), ("glo-ria", "it"), ("not at", "en"),
                                        ("an ap-ple", "en"), ("el al-ma", "es"), ("los o-jos", "es")])
def test_a_consonant_that_goes_over_to_the_next_vowel_keeps_its_time(text, lang):
    was, now = (between(line(text, lang, dur=0.4), closed=c)[0][1] for c in (0.0, 1.0))
    assert now == pytest.approx(was, abs=0.002)


def test_a_consonant_that_closes_a_word_in_german_takes_its_time():
    was, now = (between(line("soll ich", "de", dur=0.4), closed=c)[0][1] for c in (0.0, 1.0))
    assert now > was + 0.05


@pytest.mark.parametrize("closed", [1.0, 1.5, 2.0, 4.0])
def test_the_vowel_keeps_its_time_however_much_is_asked(closed):
    left = [a - b for a, b, _ in between(line("ter-ra al-ma", "it", dur=0.3), closed=closed)]
    assert min(left) > declaim.VOWEL - 0.002


@pytest.mark.parametrize("closed", [0.0, 1.0])
def test_a_cluster_leaves_the_vowel_its_time_too(closed, monkeypatch):
    """What opens after a closure takes 15 ms and cannot get much shorter, everything else 110."""
    def uneven(_, ids: torch.Tensor, *__) -> tuple[torch.Tensor, torch.Tensor]:
        p = [phones.SYMBOLS[int(k)] for k in ids[0]]
        d = [0.015 if a == b + "|" else 0.11 for a, b in zip(["", *p], p)]
        return torch.tensor(d).log()[None], torch.full(ids.shape, 0.01)
    monkeypatch.setattr(Clock, "__call__", uneven)
    left = [a - b for a, b, _ in between(line("Kampf Herbst springt schnell", "de", dur=0.3), closed=closed)]
    assert min(left) > 0.068


@pytest.mark.parametrize("room, keeps", [(0.24, 0.084), (0.17, 0.07), (0.12, 0.066), (0.6, 0.43)])
def test_consonants_that_close_a_syllable_leave_the_vowel_its_time(room, keeps):
    d, most = declaim.closing(np.array([0.05, 0.03]), np.array([True, False]), room, 0.45, 1.0)
    assert room - min(d.sum(), most * room) == pytest.approx(keeps, abs=1e-3) and d[1] == 0.03

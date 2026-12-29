"""Tempo as a manner of playing: every rule, what is asked for by hand, and reading back what was applied."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vox import beats, check_tempo, phrases, render, rubato, rubato_read, score, stage, tempo, tempo_learn, tempo_read
from vox.audio import save
from vox.tempo_score import Piece

HERE = Path(tempo.__file__).parent
SONGS = HERE.parent / "songs"
FAURE = SONGS / "apres/score.musicxml"


def cara(timing: str | dict = "") -> stage.Piece:
    """Handel's aria, with a timing on a steady pulse."""
    p = stage.Piece(SONGS / "cara")
    if timing:
        p.want |= dict(timing=timing, tempo=[["1", 60]], waits={})
    return p


def line(bars: int = 16, sign: str = "4/4", tune: tuple = (60, 62, 64, 65), dur: float = 1.0, **more) -> Piece:
    """Quarters one after the other, in phrases of four bars."""
    top = int(sign.split("/")[0])
    rows = [(float(top * i), float(top), sign) for i in range(bars)]
    n = int(bars * top / dur)
    notes = [dict(q=dur * i, dur=dur, midi=tune[i % len(tune)]) for i in range(n)]
    p = Piece(rows, [(0.0, 60.0)], notes, **more)
    p.groups = p.groups or dict(phrase=[(4.0 * top * i, 4.0 * top * (i + 1), 1.0) for i in range(bars // 4)])
    return p


def each(p: Piece, amount: float | dict = 1.0, seed: int = 0, plan: dict | None = None, **habits) -> np.ndarray:
    """Seconds of every quarter."""
    c = tempo.clock(p, dict(habits=habits, plan=plan or {}), amount, seed)
    return np.diff([c(q) for q in range(int(p.end) + 1)])


def test_without_habits_the_clock_is_the_plain_one() -> None:
    p = line()
    p.tempi = [(0.0, 60.0), (32.0, 90.0)]
    c, plain = tempo.clock(p), score.Clock(p.tempi)
    assert max(abs(c(q) - plain(q)) for q in np.arange(0, 64, 0.25)) < 1e-6
    assert tempo.clock(p, lead=1.5)(0) == 1.5


def test_a_phrase_sets_out_moves_on_and_gives_way() -> None:
    e = each(line(), phrase=dict(start=10, end=20, crest=0.5))[:16]
    assert e[0] > e[4] > e[7] and e[15] > e[12] > e[8]
    assert e[15] > e[0] > 1.05 and e.min() == pytest.approx(1, abs=0.01)
    half = each(line(), 0.5, phrase=dict(start=10, end=20, crest=0.5))[:16]
    assert np.log(half) == pytest.approx(np.log(e) / 2, abs=0.002)
    assert each(line(), 0, phrase=dict(start=10, end=20, crest=0.5)) == pytest.approx(np.ones(64))
    late = each(line(), phrase=dict(start=10, end=20, crest=0.8))[:16]
    assert late.argmin() > e.argmin()


def test_the_whole_piece_and_its_sections_have_an_arch_too() -> None:
    assert each(line(), whole=dict(end=20))[-1] == pytest.approx(np.exp(0.2), abs=0.01)
    p = line(groups=dict(section=[(0.0, 32.0, 1.0), (32.0, 64.0, 0.5)]))
    e = each(p, section=dict(end=20))
    assert np.log(e[31]) == pytest.approx(2 * np.log(e[63]), rel=0.02)  # the second takes half a part


def test_the_last_ritard_goes_as_far_as_it_says() -> None:
    e = each(line(ends=[64.0]), ritard=dict(to=0.5, beats=4, shape=1))
    assert e[:60] == pytest.approx(np.ones(60)) and np.all(np.diff(e[59:]) > 0)
    late = each(line(ends=[64.0]), ritard=dict(to=0.5, beats=4, shape=5))
    assert late[60] < e[60] and late[63] / late[62] > e[63] / e[62]  # nearly all of it at the end


def test_a_ritard_of_the_score_ends_with_the_note_it_arrives_on() -> None:
    e = each(line(slower=[(12.0, 16.0)]), ritard=dict(marked=0.5))
    assert e[11] == pytest.approx(1) and e[16] == pytest.approx(2) and e[17] == pytest.approx(1)
    p = line(slower=[(12.0, 16.0)])
    p.tempi = [(0.0, 60.0), (16.0, 60.0)]  # a new tempo is a new tempo at once
    assert each(p, ritard=dict(marked=0.5))[16] == pytest.approx(1)


def test_a_fermata_adds_seconds_and_is_prepared() -> None:
    p = line(holds=[(20.0, 1.0), (20.0, 1.0), (40.0, 4.0)])  # the first one in two voices
    e = each(p, hold=dict(seconds=1.5))
    assert e[20] == pytest.approx(2.5) and e[40:44].sum() == pytest.approx(5.5) and e.sum() == pytest.approx(67)
    e = each(p, hold=dict(before=0.5))
    assert e[19] == pytest.approx(2) and e[18] == pytest.approx(2 ** (1 / 3)) and e[20] == pytest.approx(1)


def test_a_hold_in_a_ritard_is_prepared_by_it() -> None:
    e = each(line(slower=[(12.0, 20.0)], holds=[(19.0, 1.0)]), ritard=dict(marked=0.5), hold=dict(before=0.7))
    assert e[18] == pytest.approx(1 / (1 - 0.5 * 6.5 / 8), rel=0.01) and e[17] < e[18]


def test_a_breath_is_time_between_two_notes() -> None:
    c = tempo.clock(line(), dict(habits=dict(breath=dict(seconds=0.4))))
    assert c(16) == pytest.approx(16.4) and c.end(16) == pytest.approx(16.0) and c(15) == pytest.approx(15)
    c = tempo.clock(line(), dict(habits=dict(breath=dict(seconds=0.4, back=1.0))))
    assert c(16) == pytest.approx(16.4) and c(18) == pytest.approx(18.0, abs=1e-3)  # two beats later all is made good


@pytest.mark.parametrize("name, tune, slow", [("high", (60, 60, 72, 60), 2), ("leap", (60, 60, 60, 72), 2)])
def test_notes_have_weight(name: str, tune: tuple, slow: int) -> None:
    e = each(line(tune=tune), weight={name: 20})
    assert e[:4].argmax() == slow and e[slow] > 1.05


def test_long_and_quick_notes_have_weight() -> None:
    p = line()
    p.notes = [dict(q=q, dur=d, midi=60) for q, d in ((0, 1), (1, 1), (2, 2), (4, .25), (4.25, .25), (4.5, .25),
                                                      (4.75, .25), (5, 1), (6, 1), (7, 1), (8, 1))]
    e = each(p, weight=dict(long=20))
    assert e[2] > 1.05 and e[2] == pytest.approx(e[3]) and np.delete(e, [2, 3]) == pytest.approx(np.ones(62))
    e = each(p, weight=dict(busy=-10))
    assert e[4] == pytest.approx(np.exp(-0.1)) and e[5] == pytest.approx(1)


def test_a_waltz_has_a_lilt_and_an_upbeat_is_a_last_beat() -> None:
    e = each(line(sign="3/4"), lilt={"3": [-10, 10, 0]})
    assert e[:3] == pytest.approx(np.exp([-0.1, 0.1, 0]))
    p = Piece([(0.0, 1.0, "3/4"), (1.0, 3.0, "3/4")], [(0.0, 60.0)])
    assert p.beats()[:, 2].tolist() == [2, 0, 1, 2]


def test_dotted_notes_are_sharpened_inside_their_beat() -> None:
    p = line()
    p.notes = [dict(q=float(i) + x, dur=d, midi=60) for i in range(64) for x, d in ((0, .75), (.75, .25))]
    c = tempo.clock(p, dict(habits=dict(inside=dict(dotted=5))))
    assert c(3.75) == pytest.approx(3.80, abs=0.005) and c(4) == pytest.approx(4)


def test_wandering_is_as_large_as_it_says_and_the_same_for_the_same_seed() -> None:
    p, h = line(400), dict(wander=dict(size=8, beats=4))
    a, b = each(p, seed=1, **h), each(p, seed=2, **h)
    assert np.array_equal(a, each(p, seed=1, **h)) and not np.allclose(a, b)
    y = np.log(a)
    assert 0.06 < y.std() < 0.09 and 0.6 < np.corrcoef(y[1:], y[:-1])[0, 1] < 0.9
    loose = each(p, wander=dict(loose=30))
    assert loose.sum() == pytest.approx(1600, abs=0.2) and np.corrcoef(loose[1:], loose[:-1])[0, 1] < -0.3


def test_the_whole_tempo_changes_only_if_asked() -> None:
    p, h = line(), dict(pace=dict(faster=10, contrast=1.5))
    assert each(p, **h) == pytest.approx(np.ones(64))
    assert each(p, dict(pace=1), **h)[0] == pytest.approx(np.exp(-0.1 - 0.5 * np.log(0.6)))


def test_by_hand_one_line_after_the_other() -> None:
    p = line()

    def hand(*lines: dict) -> np.ndarray:
        return each(p, plan={"by hand": list(lines)})

    e = hand({"at": "3:2", "times": 1.4})
    assert e[9] == pytest.approx(1.4) and e.sum() == pytest.approx(64.4)
    e = hand({"from": 3, "to": 4, "tempo": 0.8})
    assert e[8:16] == pytest.approx(np.full(8, 1.25)) and e[16] == pytest.approx(1) and e[7] == pytest.approx(1)
    e = hand({"from": 15, "to": "end", "down to": 0.6})
    assert e[55] == pytest.approx(1) and 1.35 < e[63] < 1 / 0.6 and np.all(np.diff(e[56:]) > 0)
    assert hand({"from": 1, "to": 2, "bpm": 120})[:9] == pytest.approx([0.5] * 8 + [1])
    c = tempo.clock(p, dict(plan={"by hand": [{"before": 9, "breath": 0.3}]}))
    assert c(32) == pytest.approx(32.3) and c.end(32) == pytest.approx(32)
    c = tempo.clock(p, dict(plan={"by hand": [{"at": 5, "seconds": 20}, {"at": 9, "seconds": 30}]}))
    assert (c(16), c(32), c(33)) == pytest.approx((20, 30, 31))


def test_by_hand_goes_over_the_recording_and_the_recording_over_the_habits() -> None:
    habit = dict(phrase=dict(end=30))
    plan = {"clock": [["1:1", 0.0], ["2:1", 5.0], ["3:1", 7.0]]}
    c = tempo.clock(line(), dict(habits=habit, plan=plan))
    assert (c(0), c(4), c(8)) == pytest.approx((0, 5, 7)) and c(16) - c(15) > 1.2
    c = tempo.clock(line(), dict(habits=habit, plan=plan | {"by hand": [{"at": "1:1", "times": 2}]}))
    assert c(1) == pytest.approx(2.5) and c(8) == pytest.approx(8.25)


def test_the_phrases_of_a_piece_can_be_given() -> None:
    e = each(line(), plan={"phrases": [[1, 3], ["3", "4:3", 0], ["4:3", "end"]]}, phrase=dict(end=20))
    assert e[7] > 1.1 and e[8:14] == pytest.approx(np.ones(6)) and e[14] == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("what", [
    dict(habits=dict(swing=dict(a=1))), dict(habits=dict(phrase=dict(top=1))), dict(tempo=3),
    dict(amount=dict(swing=1))])
def test_a_wrong_name_in_a_file_is_an_error(what: dict) -> None:
    with pytest.raises(ValueError):
        tempo.load(what)


@pytest.mark.parametrize("say", [{"at": 99, "times": 2}, {"at": "2:7", "times": 2}, {"at": 2, "tempo": 2},
                                 {"at": 1, "seconds": -1}])
def test_a_wrong_line_by_hand_is_an_error(say: dict) -> None:
    with pytest.raises(ValueError):
        each(line(), plan={"by hand": [say]})


def test_a_file_is_a_plain_dictionary_and_half_of_it_can_be_had(tmp_path: Path) -> None:
    f = tmp_path / "x.json"
    f.write_text(json.dumps(dict(habits=dict(phrase=dict(end=20)), amount=dict(phrase=0.8))), "utf-8")
    assert tempo.asked(f)["amount"] == dict(phrase=0.8)
    assert tempo.asked(f"{f}:0.5")["amount"] == dict(all=0.5, phrase=0.4)
    a, b = (tempo.clock(line(), m) for m in (tempo.asked(f), json.loads(json.dumps(tempo.asked(f)))))
    assert a(64) == b(64)


def test_the_files_of_the_performers_can_be_read_and_used() -> None:
    files = sorted((HERE / "tempi").glob("*.json"))
    assert len(files) >= 4
    for f in files:
        c = tempo.clock(line(), tempo.asked(f))
        e = np.diff([c(q) for q in range(65)])
        assert 0.4 < e.min() and e.max() < 2.5, f.name


def test_between_two_performers() -> None:
    a, b = (dict(habits=dict(phrase=dict(end=v), lilt={"3": [v, 0, -v]})) for v in (10, 20))
    h = tempo.mixed([a, b])["habits"]
    assert h["phrase"]["end"] == 15 and h["lilt"]["3"] == [15, 0, -15]
    assert tempo.mixed([a, b], [3, 1])["habits"]["phrase"]["end"] == 12.5


# reading back what was applied

GIVEN = dict(phrase=dict(start=8.0, end=16.0, crest=0.6), hold=dict(seconds=1.2, before=0.7),
             lilt={"3": [-6.0, 6.0, 0.0]}, ritard=dict(to=0.6, beats=6, shape=3.0, marked=0.7),
             weight=dict(long=8.0), wander=dict(size=3.0, beats=4.0))


def music(seed: int) -> Piece:
    rng = np.random.default_rng(seed)
    notes, q = [], 0.0
    while q < 48 * 3:
        d = float(rng.choice([0.5, 1, 1, 2]))
        notes.append(dict(q=q, dur=d, midi=int(60 + rng.integers(0, 12))))
        q += d
    p = line(48, "3/4", holds=[(3.0 * int(k), 1.0) for k in rng.choice(40, 3, False)],
             slower=[(3.0 * int(k), 3.0 * int(k) + 6) for k in rng.choice(40, 2, False)], ends=[144.0])
    p.notes = notes
    return p


def play(p: Piece, habits: dict, seed: int) -> np.ndarray:
    c = tempo.clock(p, dict(habits=habits), 1.0, seed)
    q = np.unique([n["q"] for n in p.notes if n["q"] % 1 == 0] + [p.end])
    return np.column_stack([q, [c(x) for x in q]])


def test_habits_are_read_back() -> None:
    pieces = [music(i) for i in range(6)]
    m = tempo_read.read([(p, play(p, GIVEN, i)) for i, p in enumerate(pieces)])
    h = m["habits"]
    assert h["phrase"]["start"] == pytest.approx(8, abs=3) and h["phrase"]["end"] == pytest.approx(16, abs=4)
    assert h["hold"]["seconds"] == pytest.approx(1.2, abs=0.25) and h["hold"]["before"] == pytest.approx(0.7, abs=0.12)
    assert h["lilt"]["3"] == pytest.approx([-6, 6, 0], abs=1.5) and h["weight"]["long"] == pytest.approx(8, abs=3)
    assert h["ritard"]["to"] == pytest.approx(0.6, abs=0.15) and h["ritard"]["marked"] == pytest.approx(0.7, abs=0.11)
    assert h["wander"]["size"] == pytest.approx(3, abs=1.5)
    assert m["measured"]["explained_beats"] > 0.7
    # and what was read plays like what it was read from
    new = music(99)
    a, b = play(new, GIVEN | dict(wander={}), 0), play(new, h | dict(wander={}), 0)
    assert np.abs(np.diff(a[:, 1]) - np.diff(b[:, 1])).mean() < 0.05


def test_a_few_bars_are_enough_for_a_clock() -> None:
    p = line(2)
    rows = play(p, dict(wander=dict(size=5.0, beats=4.0)), 1)
    manner = tempo_learn.learnt([(p, np.column_stack([rows, np.ones(len(rows))]))])
    assert [t for _, t in manner["plan"]["clock"]] == pytest.approx(rows[:-1, 1], abs=0.01)


def test_the_whole_tempo_is_read_against_others() -> None:
    pieces = [line() for _ in range(4)]
    for p, t in zip(pieces, (60, 90, 120, 160)):
        p.tempi = [(0.0, t)]
    usual = [[(p, play(p, {}, 0))] for p in pieces]
    mine = [(p, np.column_stack([r[:, 0], r[:, 1] / 1.1])) for ((p, r),) in usual]
    h = tempo_read.pace(mine, usual)
    assert h["faster"] == pytest.approx(9.5, abs=0.5) and h["contrast"] == pytest.approx(1, abs=0.03)


def test_performers_with_habits_are_told_apart() -> None:
    pieces = {str(i): music(i) for i in range(8)}
    rest = dict(wander=dict(size=6.0, beats=3.0))
    who = {"a": rest | dict(phrase=dict(end=25.0)), "b": rest | dict(lilt={"3": [-9.0, 9.0, 0.0]}),
           "c": rest | dict(phrase=dict(start=25.0))}
    played = {w: {k: play(p, h, 10 * j + i) for i, (k, p) in enumerate(pieces.items())}
              for j, (w, h) in enumerate(who.items())}
    tried = check_tempo.tried(pieces, played, 2)
    shares = check_tempo.held_out(list(played), tried)
    assert all(v["own"] > v["another"] and v["own"] > 0.1 for v in shares.values())
    right, chance, many = check_tempo.whose(tried, list(played))
    assert right > 0.8 and chance == pytest.approx(1 / 3) and many == 24


# the soloist

def test_the_dial_for_rubato_does_what_it_did() -> None:
    was = [34.3835, 38.9782, 39.4211, 40.3855, 42.388, 43.4822]  # before the habits had names
    p = cara()
    p.want["lean"] = []
    s = p.song("Rinaldo")
    f = rubato.free(s, 0.7, seed=7)
    t = [y.notes[0][0] for y in f.syllables[:6]]
    assert t == pytest.approx(was, abs=1e-3)
    same = rubato.free(s, 0.7, seed=7, voice=dict(rubato.VOICE))
    assert [y.notes for y in same.syllables] == [y.notes for y in f.syllables]


def test_a_singer_may_come_early_and_a_note_be_moved_by_hand() -> None:
    notes = [dict(q=float(i), dur=1.0, midi=60, lyric="a", late=-0.06 * (i == 2)) for i in range(8)]
    s = score.build(notes, "la", score.Clock([(0, 60)]))
    assert [round(y.notes[0][0], 3) for y in rubato.free(s, 0).syllables][:4] == [0, 1, 1.94, 3]
    early = rubato.free(s, 1, voice=dict(behind=-80, late=0, spread=0, drift=0, last=0))
    assert early.syllables[5].notes[0][0] == pytest.approx(4.92, abs=0.02)
    with pytest.raises(ValueError):
        rubato.free(s, 1, voice=dict(sleepy=1))


def test_the_habits_of_a_soloist_are_read_back() -> None:
    given = rubato.VOICE | dict(behind=-60.0, late=100.0, settle=2.0, long=25.0, spread=0.0, drift=5.0)
    rng, sung = np.random.default_rng(3), []
    for _ in range(6):
        notes = [dict(q=float(q), dur=1.0 + (rng.random() < 0.3), midi=int(rng.integers(60, 72)), lyric="a",
                      breath=q % 12 == 10) for q in range(0, 48, 2)]
        clock = score.Clock([(0, 80)])
        s = rubato_read.plain(notes, clock)
        on = np.array([t for y in rubato.free(s, 1.0, 5, given).syllables for t, _ in y.notes])
        sung.append((notes, clock, on))
    h, m = rubato_read.read(sung)
    assert h["behind"] == pytest.approx(-60, abs=25) and h["behind"] + h["late"] == pytest.approx(40, abs=25)
    assert m["explained"] > 0.95 > rubato_read.explained(sung, rubato.VOICE) + 0.05


# scores, songs and sound

XML = """<score-partwise><part-list><score-part id="P1"><part-name>V</part-name></score-part></part-list><part id="P1">
{}</part></score-partwise>"""


def test_marks_of_a_score_are_read(tmp_path: Path) -> None:
    def bar(i: int, more: str = "", last: str = "") -> str:
        head = "<attributes><divisions>1</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>"
        note = "<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice>{}" \
               "<lyric><text>a</text></lyric></note>"
        return f'<measure number="{i}">{head if i == 5 else ""}{more}{note.format("") * 2}{note.format(last)}</measure>'

    say = "<direction><direction-type><words>{}</words></direction-type></direction>"
    f = tmp_path / "x.musicxml"
    f.write_text(XML.format(bar(5) + bar(6, say.format("poco rit.")) + bar(7) + bar(8, say.format("a tempo")) + bar(
        9, last="<notations><fermata/></notations>")), "utf-8")
    notes, info = score.musicxml(f, "V")
    p = tempo.scored(notes, info, [(0.0, 60.0)])
    assert p.slower == [(3.0, 9.0)] and p.holds == [(14.0, 1.0)] and p.names == ["5", "6", "7", "8", "9"]
    plain, _ = render.song(f, "la")
    habits = dict(ritard=dict(marked=0.5), hold=dict(seconds=1.0))
    s, _ = render.song(f, "la", timing=dict(habits=habits, plan={"by hand": [{"note": "9:3", "late": 100}]}))
    a, b = ([y.notes[0][0] for y in x.syllables] for x in (plain, s))
    assert a[:4] == pytest.approx(b[:4]) and b[9] > a[9] + 1
    assert s.syllables[-1].late == [0.1] and s.syllables[-1].end - s.syllables[-1].notes[0][0] == pytest.approx(
        60 / 72 + 1, abs=0.01)
    with pytest.raises(ValueError):
        render.song(f, "la", timing=dict(plan={"by hand": [{"note": "9:1.5", "early": 60}]}))


def test_a_piece_follows_a_timing() -> None:
    slow = cara(dict(plan={"by hand": [{"from": 1, "to": "end", "bpm": 30}, {"note": "12:2", "late": 70}]},
                     habits=dict(voice=dict(behind=9))))
    assert slow.clock()(30) == pytest.approx(60)
    s = slow.song("Rinaldo")
    assert s.length > 1.9 * cara().song("Rinaldo").length and [v for y in s.syllables for v in y.late if v] == [0.07]
    assert slow.style(slow.want["singers"][0], 0).against == dict(behind=9)
    half = cara("operetta-1926.json:0.5").manner
    assert half["amount"] == 0.5 and half["habits"] == tempo.load(HERE / "tempi/operetta-1926.json")["habits"]
    assert tempo.soloist({}) == {} and tempo.soloist(dict(habits=dict(voice=dict(behind=9)), amount=0.5)) == dict(
        rubato=0.5, against=dict(behind=9))


def struck(notes: list[tuple[float, float, float]], when: score.Clock, end: float) -> np.ndarray:
    """Notes (quarter, length, pitch) played on a kind of bells, with a little noise."""
    x = np.zeros(int((when(end) + 1) * beats.SR), "f4")
    for q, d, midi in notes:
        a, b = int(when(q) * beats.SR), int(when(q + d) * beats.SR)
        t = np.arange(b - a) / beats.SR
        tone = sum(np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * k * t) / k for k in (1, 2, 3))
        x[a:b] += (0.1 * tone * np.exp(-2 * t) * np.minimum(1, t / 0.005)).astype("f4")
    return x + np.random.default_rng(0).normal(0, 0.003, len(x)).astype("f4")


def test_beats_are_found_in_a_recording() -> None:
    p = line(8, tune=(60, 64, 67, 72, 65, 69), dur=0.5)
    when = tempo.clock(p, dict(habits=dict(phrase=dict(start=15, end=25), wander=dict(size=5))), 1.0, 4, lead=0.7)
    x = struck([(n["q"], n["dur"], n["midi"]) for n in p.notes], when, 32)
    rows = beats.clock([(n["q"], n["dur"], n["midi"], 1.0) for n in p.notes], p.end, x, tune=0.0)
    off = np.array([s - when(q) for q, s, _ in rows[:-1]])
    assert np.median(np.abs(off)) < 0.012 and np.quantile(np.abs(off), 0.9) < 0.04


def test_the_clock_of_a_long_recording_does_not_drift() -> None:
    """Rows were kept apart by a tenth of a millisecond each, one after the other: 60 ms here, 0.14 s in an aria."""
    p = line(75, tune=(60, 64, 67, 72, 65, 69), dur=0.5)
    when = score.Clock([(0, 150)], 0.7)
    x = struck([(n["q"], n["dur"], n["midi"]) for n in p.notes], when, p.end)
    rows = beats.clock([(n["q"], n["dur"], n["midi"], 1.0) for n in p.notes], p.end, x, tune=0.0)
    off = np.array([s - when(q) for q, s, _ in rows[:-1]])
    assert len(off) == 600 and abs(np.median(off[-200:]) - np.median(off[:200])) < 0.004
    assert (np.diff(rows[:, 1]) > 0).all()


def test_all_notes_of_a_score_are_read_as_they_sound() -> None:
    rows, end = tempo_learn.sounding(FAURE)
    assert end == 144 and set(rows[:, 3]) == {tempo_learn.SUNG, 1.0}
    assert (rows[rows[:, 0] == 0, 2] == [60, 63, 67]).all()  # the piano's first chord; ties make one long note
    piano, _ = tempo_learn.sounding(FAURE, ("Voice",))
    assert set(piano[:, 3]) == {1.0} and rows[:, 1].max() >= 3
    with pytest.raises(ValueError, match="there are: Voice, Piano"):
        tempo_learn.sounding(FAURE, ("Flute",))


def test_a_recording_becomes_a_file_that_plays_like_it(tmp_path: Path) -> None:
    played = stage.Piece(SONGS / "apres")
    played.want |= dict(tempo=[["1", 60]], timing=dict(habits=dict(phrase=dict(start=8, end=14), wander=dict(size=5))))
    when = played.clock()
    rows, end = tempo_learn.sounding(FAURE, ("Voice",))
    save(tmp_path / "a.wav", struck([tuple(n[:3]) for n in rows], when, end), beats.SR)
    p, heard = tempo_learn.heard(FAURE, tmp_path / "a.wav", without=("Voice",))
    manner = tempo.load(tempo_learn.learnt([(p, heard)], "bells"))
    again = tempo.clock(p, manner)
    off = np.array([again(q) - when(q) for q in p.beats()[:-3, 0]])
    assert np.abs(off).max() < 0.08 and manner["about"] == "bells"


def test_the_example_of_a_plan_by_hand_does_what_it_says() -> None:
    p = cara("by-hand.json")
    c = p.clock()
    beat = np.diff([c(q) for q in np.arange(p.at(18), p.at(23))])
    assert beat[0] > 1.15 * beat[1]  # bar 18 begins with a long beat
    assert beat[8] < beat[9] < beat[11] and beat[11] > 1.3 * beat[12]  # and the phrase ends slowly in bar 21
    assert c(p.at("21:3.5")) - c.end(p.at("21:3.5")) > 0.15  # with a breath


# what a review found

def test_a_lean_is_as_long_as_it_says_whatever_the_freedom() -> None:
    def longer(lean: float, amount: float, seed: int = 1, many: int = 16) -> float:
        """By how much more the seventh note of 1 s lasts than without a lean."""
        notes = [dict(q=float(i), dur=1.0, midi=60 + i % 4, lyric="la") for i in range(many)]
        s = [score.build([n | dict(lean=x * (n["q"] == 6)) for n in notes], "la", score.Clock([(0, 60)]))
             for x in (0, lean)]
        a, b = (np.array(score.placed(rubato.free(x, amount, seed)))[:, 1:] for x in s)
        assert b[-1, 1] == pytest.approx(a[-1, 1], abs=0.15) and (np.diff(b[:, 0]) > 0.3).all()  # it is given back
        return float(np.diff(b[6])[0] - np.diff(a[6])[0])

    for amount in (0, 0.5, 1):
        for lean in (0.3, 1.0):
            assert np.mean([longer(lean, amount, seed) for seed in range(8)]) == pytest.approx(lean, abs=0.06), amount
    assert longer(-0.3, 0) == pytest.approx(-0.3, abs=0.04)


def test_a_gradual_tempo_stays_gradual_under_a_timing(tmp_path: Path) -> None:
    def bars(timing: dict) -> list[float]:
        p = cara()
        p.want |= dict(tempo=[["1", 60], ["5", 120], ["7", 80, "step"]], waits={}, phrases=[], timing=timing)
        c = p.clock()
        return [p.map.bars[k][1] * 60 / (c(p.map.bars[k + 1][0]) - c(p.map.bars[k][0])) for k in range(8)]

    plain = bars({})
    assert plain[0] < plain[1] < plain[2] < plain[3] < 120 == pytest.approx(plain[5]) and plain[6] == pytest.approx(80)
    assert bars(dict(habits=dict(hold=dict(seconds=1.0)))) == pytest.approx(plain, rel=0.003)


def test_the_whole_tempo_does_not_change_with_all_the_other_habits() -> None:
    assert tempo.share({"all": 1, "phrase": 1.5}, "pace") == 0 == tempo.share(1.0, "pace")
    assert tempo.share({"all": 0.5}, "phrase") == 0.5 and tempo.share({"all": 0, "pace": 0.7}, "pace") == 0.7


def test_bars_may_be_added_up_and_have_the_same_number(tmp_path: Path) -> None:
    assert (phrases.beat("3+2/8"), phrases.full("3+2/8"), phrases.beat("3+3/8")) == (0.5, 2.5, 1.5)
    head = "<attributes><divisions>2</divisions><time><beats>3+2</beats><beat-type>8</beat-type></time></attributes>"
    note = ("<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice>"
            "<lyric><text>la</text></lyric></note>")
    bars = "".join(f"<measure number='{n}'>{head * (not i)}{note * 5}</measure>" for i, n in enumerate((1, 2, 2, 3, 2)))
    f = tmp_path / "score.musicxml"
    f.write_text("<score-partwise><part-list><score-part id='P'><part-name>V</part-name></score-part></part-list>"
                 f"<part id='P'>{bars}</part></score-partwise>", "utf-8")
    s, info = render.song(f, "la", timing=dict(habits=dict(phrase=dict(end=5))))
    assert info["numbers"] == ["1", "2", "2b", "3", "2c"] and len(s.syllables) == 25
    p = stage.Piece(tmp_path)
    assert [p.at(x) for x in ("2", "2b", "2c:2")] == [2.5, 5, 10.5] and p.named(5.5) == "2b:2"


def test_a_clock_goes_on_after_a_thousand_bars() -> None:
    c = score.Clock([(0, 60), (4100, 120)], end=4200)
    assert (c(4000), c(4100), c(4200), c(5000)) == pytest.approx((4000, 4100, 4150, 4550))
    assert score.Clock([(0, 60)])(9000) == pytest.approx(9000) and score.Clock([(0, 60)]).quarter(9000) == 9000


def test_what_is_typed_goes_before_what_the_timing_says() -> None:
    timing = dict(habits=dict(voice=dict(behind=9)), amount=0.8)
    assert render.free({"timing"}, 0.35, timing) == dict(rubato=0.8, against=dict(behind=9))
    assert render.free({"timing", "rubato"}, 0.0, timing) == dict(rubato=0.0, against=dict(behind=9))
    assert render.free(set(), 0.35, {}) == dict(rubato=0.35)

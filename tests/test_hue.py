"""What the voice is told of a card, and clips painted over with other cards. No model is needed."""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_colour import sung  # noqa: E402
from test_old import SMALL, batch  # noqa: E402

from vox import check, colour, hue, perform, phones, sing, timbre, tint, train_voice  # noqa: E402
from vox.audio import HOP, MELS, SR, WINDOWS, loudness, mel  # noqa: E402
from vox.feed import pack, shapes, unpack  # noqa: E402
from vox.hue import CARD, EITHER, HUES, NAMES, SCALE, Palette  # noqa: E402
from vox.voice import Shape, Voice, broad, even  # noqa: E402

SPOKEN = dict(a={}, b=dict(ring=6, bright=-1), c=dict(first=-5, bright=1))


@cache
def palette(names: str = "ab") -> Palette:
    """The cards of made-up singers, two of each."""
    cards = [colour.read(timbre.seen(*sung(**SPOKEN[k])), own=True) for k in names]
    for c in cards:
        c.hiss = {"s": dict(middle=7000 + 500 * len(c.usual), level=30.0), "ʃ": dict(middle=4000.0, level=28.0)}
    flats = [[hue.flat(c, 1.0)] * 2 for c in cards]
    d = {k: np.stack([np.stack([getattr(c, k) for c in row]) for row in flats]) for k in ("way", "heard", "facts",
                                                                                         "known")}
    return Palette(d | dict(names=np.array(list(names)), shape=np.tile(-20 * np.abs(hue.X), (2, 1))))


def tones(**how) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """The sound of test_colour.sung, made again from its overtones."""
    m, f = sung(**how)
    x = 0
    turn = 2 * np.pi * np.cumsum(np.repeat(f["f0"], HOP)) / SR
    from test_colour import throat
    for k in range(1, 90):
        hz = k * f["f0"]
        db = np.array([throat(q, phones.SYMBOLS[p]) for q, p in zip(hz, f["ph"])])
        x = x + np.repeat(np.where(hz < 15000, 10 ** (db / 20), 0), HOP) * np.sin(k * turn + k * k)
    return torch.from_numpy((x / np.abs(x).max() * 0.5).astype(np.float32)), f


def lay(w: torch.Tensor, f: dict, more: np.ndarray, hiss: np.ndarray | None = None) -> torch.Tensor:
    on = torch.from_numpy(hue.KINDS[:, f["ph"]].astype(np.float32))
    hiss = np.zeros((2, len(hue.BINS)), np.float32) if hiss is None else hiss
    return hue.lay(w, torch.from_numpy(more).float(), torch.from_numpy(f["f0"]), torch.from_numpy(hiss), on)


def test_a_singer_the_voices_learnt_from_can_be_named(monkeypatch: pytest.MonkeyPatch) -> None:
    p = palette()
    monkeypatch.setattr(Palette, "load", staticmethod(lambda name="cards": p))
    c, was = colour.asked("b:0.5"), p.card(1)
    assert c.name == "b" and c.amount == 0.5 and c.measured
    now = hue.flat(c.times(2), 1.0)
    assert np.abs(now.way - was.way - (now.way - was.way).mean(1, keepdims=True)).max() < 0.2  # written with one digit
    assert np.abs(now.facts - was.facts).max() < 0.05 and (now.known == was.known).all()
    assert np.allclose(now.heard, was.heard)
    with pytest.raises(ValueError, match="nor one of a, b"):
        colour.asked("c")


def test_a_singers_card_is_read_from_plain_singing(monkeypatch: pytest.MonkeyPatch) -> None:
    plain, f = tones()
    bright = plain - 0.9 * torch.roll(plain, 1)
    n = len(f["ph"])

    def read(*clips: tuple[str, torch.Tensor, int]) -> np.ndarray:
        """The usual numbers of a singer with these recordings: name, sound, techniques."""
        x = np.concatenate([(32767 * w.numpy()).astype("<i2") for _, w, _ in clips])
        facts = {k: np.tile(v, len(clips)) for k, v in f.items()} | dict(ok=np.ones(n * len(clips)))
        tl = SimpleNamespace(singers=["a"], f=facts | dict(tech=np.repeat([t for *_, t in clips], n)),
                             clips=[dict(id=f"set/{k}.wav", song="scales", singer="a", at=i * n, n=n)
                                    for i, (k, *_) in enumerate(clips)],
                             wave=lambda a, n: x[a * HOP:(a + n) * HOP])
        monkeypatch.setattr("vox.data.Timeline", lambda names: tl)
        return hue.gather(["set"], 5, 1).way[0, 0, 0]

    alone = read(("vibrato", plain, 16))
    left_out = read(("vibrato", plain, 16), ("breathy", bright, 4), ("a_belt_a", bright, 0))
    assert np.abs(alone - left_out).max() < 0.2  # other frames of the same
    assert np.abs(alone - read(("vibrato", plain, 16), ("forte", bright, 0))).max() > 2


def test_a_new_singer_joins_the_others(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(hue, "MODELS", tmp_path)
    old, new = palette("ab"), palette("cb")
    all_ = old.joined(new)
    assert all_.names == ["a", "c", "b"] and len(all_.way) == 3
    assert np.array_equal(all_.card(1).way, new.card(0).way) and np.array_equal(all_.card(0).way, old.card(0).way)
    all_.save("cards-c")
    again = Palette.of_voice(dict(cards="cards-c"))
    assert again.names == all_.names and np.abs(again.way - all_.way).max() < 0.02
    with pytest.raises(FileNotFoundError):
        Palette.of_voice(dict(cards="cards-d"))


def test_nobody_is_lost_when_a_singer_joins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The file of the sixty has one card of each, and whoever reads one more singer has many of that one."""
    monkeypatch.setattr(hue, "MODELS", tmp_path)
    monkeypatch.setattr(hue, "gather", lambda sets, minutes, cards: palette("c"))
    monkeypatch.setattr("sys.argv", ["hue", "anna"])
    hue._beside.cache_clear()
    sixty = Palette.at(hue.WHOLE)
    for _ in range(2):  # reading again adds nobody
        hue.main()
        now = Palette.load()
        assert now.names == [*sixty.names, "c"] and now.way.shape[:2] == (61, 2)
        assert np.array_equal(now.way[:-1, 1], sixty.way[:, 0]) and np.array_equal(now.known[:-1, 0], sixty.known[:, 0])


def test_a_card_in_a_file_says_what_the_singers_does() -> None:
    p = Palette.at(hue.WHOLE)
    for i, s in enumerate(p.names):
        c, (usual, _, _, *vowels, _) = p.colour(s), p.card(i).way[:, :-1]
        said = [c.usual, *(c.vowels.get(phones.SYMBOLS[v], {}) for v in hue.VOWELS)]
        off = np.array([colour.curve(d) for d in said]) - np.array([usual, *vowels])
        assert np.abs(off - off.mean(1, keepdims=True)).max() < 0.25, s


def test_whoever_has_read_no_cards_has_one_of_every_singer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                           capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(hue, "MODELS", tmp_path)
    hue._beside.cache_clear()
    p = Palette.of_voice(dict(cards=""))
    assert "vox/cards.npz" in capsys.readouterr().out
    assert len(p.names) == 60 and p.way.shape[:2] == (60, 1) and set(perform.SINGERS) <= set(p.names)
    c = colour.asked("VS-f8:0.5")
    assert c.name == "VS-f8" and c.amount == 0.5 and all(np.isfinite(v).all() for v in vars(p.card(0)).values()
                                                         if v is not None)


def test_a_card_as_arrays_says_the_same() -> None:
    c = colour.read(timbre.seen(*sung(ring=4)), own=True)
    _, f = sung()
    h, loud = timbre.height(f["f0"]), f["loud"].astype(float)
    eq, first = c.says(f["ph"], h, loud)
    assert np.abs(hue.flat(c).says(f["ph"], h, loud) - np.column_stack([eq, first])).max() < 1e-3
    c.hand = dict(ring=3)
    more = hue.flat(c).says(f["ph"], h, loud)[:, :-1] - eq
    assert np.abs(more - 3 * colour.RING).max() < 1e-3


def test_what_singers_do_in_general_is_the_same_as_in_timbre() -> None:
    _, f = sung(notes=(45, 60, 74))
    h, loud = timbre.height(f["f0"]), f["loud"].astype(float)
    g = timbre.General.load()
    rows = g.rows(f["ph"], h, loud)
    assert np.abs(hue.usual(f["ph"], h, loud) - np.column_stack([rows @ g.way, rows @ g.first])).max() < 1e-3


def test_the_sound_has_the_colour_that_was_laid_over_it() -> None:
    w, f = tones()
    more = np.tile(np.r_[4 * colour.RING - colour.SLOPE, 0], (len(f["ph"]), 1))
    out = lay(w, f, more)
    before, after = (timbre.seen(mel(x[None])[0].numpy()[:len(f["ph"])], f) for x in (w, out))
    d = after.d - before.d
    d = d - np.nanmean(d - more[0, :-1], 1, keepdims=True)  # the level is kept, so the whole lies a little elsewhere
    assert np.nanmean(np.abs(d - more[0, :-1])) < 0.35
    assert (loudness(out[None]) - loudness(w[None]))[0, 4:-4].abs().max() < 0.6
    assert torch.equal(out.isfinite(), torch.ones(len(w), dtype=bool))


def test_a_wash_does_to_the_picture_what_the_colour_does_to_the_sound() -> None:
    w, f = tones()
    h, loud = timbre.height(f["f0"]), f["loud"].astype(float)
    more = (palette().card(1).says(f["ph"], h, loud) - palette().card(0).says(f["ph"], h, loud))
    x, y = (mel(v[None])[0].numpy()[:len(f["ph"])] for v in (w, lay(w, f, more)))
    q = timbre.held(f, len(x))
    told = np.pad(more, ((0, 0), (0, HUES - CARD)))
    z = x + hue.wash(*(v[None] for v in (told, f["ph"], f["f0"], loud)))[0]
    before, sound, picture = (timbre.look(m, f).d for m in (x, y, z))
    assert np.nanmean(np.abs(sound - before)) > 1.5 and np.nanmean(np.abs(picture - sound)) < 0.1
    assert np.abs(timbre.level(z) - timbre.level(x))[q].mean() < 0.5


def test_what_a_picture_lacks_of_what_it_was_told_is_laid_over_it() -> None:
    w, f = tones()
    x = mel(w[None])[0].numpy()[:len(f["ph"])]
    f = f | dict(loud=timbre.level(x) - tint.LOUD)
    one, two = (hue.shade(palette().card(k), f) for k in (0, 1))
    much = len(timbre.look(x, f)) / (len(timbre.look(x, f)) + hue.FEW)
    was, now = (timbre.look(m, f).d for m in (x, x + hue.lacking(two, x, f) / 8.686))
    want = (two[0] - one[0])[timbre.held(f, len(x)), :-1]
    far = [np.nanmean(np.abs(d - np.nanmean(d, 1, keepdims=True))) for d in (much * want, now - was - much * want)]
    assert far[0] > 1.5 and far[1] < 0.35
    assert np.abs(hue.lacking(one, x, f)).mean() < 0.15  # it has that already
    part = hue.lacking((two[0][:300], *two[1:]), x[:300], f, (x, f))  # of a part as much as of the whole
    assert np.abs(part - hue.lacking(two, x, f)[:300])[:290].max() < 1e-6
    few = {k: v[:20] for k, v in f.items()}
    assert np.abs(hue.lacking((two[0][:20], *two[1:]), x[:20], few)).max() < 1e-3  # too little to tell
    soft = hue.lacking(one, x - 3 / 8.686, f)  # 3 dB too soft
    assert np.median(soft[timbre.held(f, len(x))]) == pytest.approx(3, abs=0.1)


def test_the_tools_judge_the_picture_that_is_heard() -> None:
    w, f = tones()
    x = mel(w[None])[0][:len(f["ph"])]
    f = f | dict(loud=timbre.level(x.numpy()) - tint.LOUD)
    b = {k: torch.from_numpy(np.asarray(v))[None] for k, v in f.items()}
    held, one = timbre.held(f, len(x)), palette().names[0]
    soft = check.finished(palette(), [one], [(x - 3 / 8.686)[None]], [b])[0][0]  # 3 dB less than was asked for
    assert float((soft - x)[held].mean(-1).median()) * 8.686 == pytest.approx(0, abs=0.5)


@pytest.mark.parametrize("told", [True, False])
def test_the_clips_of_a_singer_are_judged_as_one_piece(told: bool) -> None:
    """What sets one clip apart from the other stays, and only what they have in common goes to the card."""
    w, f = tones()
    x = mel(w[None])[0][:len(f["ph"])]
    f = f | dict(loud=timbre.level(x.numpy()) - tint.LOUD)
    b = {k: torch.from_numpy(np.asarray(v))[None] for k, v in f.items()}
    held, (one, two) = timbre.held(f, len(x)), palette().names[:2]
    ring = torch.from_numpy(3 / 8.686 * (np.abs(np.log2(timbre.BANDS / 3000)) < 0.3)).float()

    def apart(ms: list[torch.Tensor]) -> float:
        d = [timbre.seen(m[0].numpy(), f).d for m in ms]
        return float(np.abs(timbre.mean(d[0] - d[1])).mean())

    clips = [(x + ring)[None], (x - ring)[None], x[None]]
    a, c, other = check.finished(palette(), [one, one, two], clips, [b] * 3, told)
    assert apart([a, c]) == pytest.approx(apart(clips[:2]), rel=0.1) and apart(clips[:2]) > 0.4
    alone = [check.finished(palette(), [one], [m], [b], told)[0] for m in clips[:2]]
    assert apart(alone) < 0.6 * apart(clips[:2])
    assert float((other[0] - x)[held].abs().mean()) > 2 * float((0.5 * (a + c)[0] - x)[held].abs().mean())


def test_the_s_goes_where_the_card_has_it() -> None:
    m, f = sung(times=2)
    m, ph = m.copy(), f["ph"].copy()
    at, high = np.arange(len(ph)) % 100, np.clip(1 - np.abs(np.log2(timbre.BANDS / 7000)), 0, 1)
    hiss = (at > 90) & (np.arange(len(ph)) > 100)
    ph[hiss], m[hiss] = phones.ID["s"], -7 + 5 * high
    f = f | dict(ph=ph, loud=timbre.level(m) - tint.LOUD)
    card = palette().card(0)
    rest = hue.lacking(hue.shade(card.turned(dict(s=20)), f), m, f)
    was, now = (timbre.look(x, f).hiss for x in (m, m + rest / 8.686))
    goal = timbre.General.load().hiss["s"][0] + card.facts[k := NAMES.index("s middle")] * SCALE[k] + np.log2(1.2)
    assert len(was) > 3 and abs(was[:, 1].mean() - goal) > 0.2 and abs(now[:, 1].mean() - goal) < 0.12


def test_a_washed_voice_cannot_but_go_by_the_card() -> None:
    torch.manual_seed(0)
    net = Voice(Shape(**SMALL, holes=True, hues=HUES, facts=len(NAMES), wash=True)).eval()
    for q in net.parameters():
        torch.nn.init.normal_(q, std=0.02)
    for q in (net.hue, net.tint, net.facts[2]):  # it has not learnt anything yet of what it is told
        torch.nn.init.zeros_(q.weight)
    f = sung()[1]
    n = len(f["ph"]) // 2 * 2
    f = {k: v[:n] for k, v in f.items()}
    b = {k: torch.from_numpy(np.asarray(f[k])[None]) for k in ("ph", "f0", "loud", "noise", "since", "until")}
    b |= {k: b["ph"] for k in ("ph_prev", "ph_next")} | {k: 0 * b["ph"] for k in ("tech", "lang", "singer")}
    b |= dict(bel=0 * b["ph"], shift=torch.zeros(1), clear=0 * b["ph"], know_tech=torch.zeros(1))
    told = [hue.asks(palette().card(i), f) for i in (0, 1)]
    one, two = (net.paint(b | t, steps=2, size=512) for t in told)
    assert torch.allclose(two - one, told[1]["wash"] - told[0]["wash"], atol=1e-3)
    known = torch.zeros(1, n)
    known[:, :50] = 1
    heard = torch.randn(1, n, MELS)
    kept = net.paint(b | told[1] | dict(known=known, heard=heard), steps=2, size=512)
    assert torch.equal(kept[:, :50], heard[:, :50]) and not torch.equal(kept[:, 50:], heard[:, 50:])
    assert net.paint(b, steps=1, size=512).isfinite().all()  # told nothing
    net.shape.even = True  # in any colour it is as loud
    three, four = (net.paint(b | t, steps=2, size=512)[0].numpy() for t in told)
    assert np.abs(timbre.level(three) - timbre.level(four)).max() < 0.01 < np.abs(three - four).max()
    kept = net.paint(b | told[1] | dict(known=known, heard=heard), steps=2, size=512)
    assert torch.equal(kept[:, :50], heard[:, :50])


def test_a_picture_is_as_loud_without_its_wash() -> None:
    m, f = sung(**SPOKEN["b"])
    f = {k: v[:len(m)] for k, v in f.items()}
    told = {k: v for k, v in hue.asks(palette().card(1), f).items()}
    m = torch.from_numpy(m[None].astype(np.float32))
    b = dict(ph=torch.from_numpy(f["ph"])[None], loud=torch.from_numpy(f["loud"])[None])
    colour = dict(hue=torch.from_numpy(np.pad(palette().card(1).says(f["ph"], timbre.height(f["f0"]), f["loud"]), (
        (0, 0), (0, HUES - CARD))))[None].float(), know_hue=torch.ones(1, len(f["ph"]), HUES),
        facts=torch.zeros(1, 1, len(NAMES)), know_facts=torch.zeros(1, 1, len(NAMES)))
    wash = train_voice.washed(colour, b, torch.from_numpy(f["f0"])[None].float(), m)["wash"]
    was, now, rule = (torch.from_numpy(timbre.level(x[0].numpy())) for x in (m, m - wash, m - told["wash"]))
    assert (now - was).abs().max() < 0.01 < 0.5 < (rule - was).abs().max()
    # when it sings, the voice only has what is without the wash, and the rule; it comes to the same
    bare = m - wash
    assert torch.allclose(bare + even(told["wash"], bare, bare + told["wash"]), m, atol=1e-3)
    held = even(told["wash"], bare, m, torch.zeros(1, len(f["ph"]), 1))
    assert torch.equal(held, told["wash"])  # nothing is there to go by


def test_the_error_in_broad_strokes() -> None:
    on = torch.ones(1, 64, dtype=torch.bool)
    grain = 0.5 * (-1.0) ** torch.arange(64)[None, :, None].expand(1, 64, MELS)
    assert broad(grain, on) < 1e-6 and broad(torch.full((1, 64, MELS), 0.5), on) == pytest.approx(0.25, rel=0.1)
    assert broad(torch.full((1, 64, MELS), 0.5), ~on) == 0


def test_the_first_overtone_goes_with_the_note() -> None:
    w, f = tones()
    more = np.zeros((len(f["ph"]), CARD))
    more[:, -1] = 6
    before, after = (timbre.look(mel(x[None])[0].numpy()[:len(f["ph"])], f).first for x in (w, lay(w, f, more)))
    assert np.median(after - before) == pytest.approx(6, abs=0.7)


def test_nothing_laid_over_a_sound_leaves_it_and_nothing_is_late() -> None:
    w, f = tones()
    out = lay(w, f, np.zeros((len(f["ph"]), CARD)))
    assert (out - w)[1024:-1024].abs().max() < 1e-5


@pytest.mark.parametrize("n_fft", [WINDOWS[0], WINDOWS[-1]])
def test_another_body_has_another_hue(n_fft: int) -> None:
    """The picture is stretched, and what is told of it is what is seen in it."""
    w, f = tones()
    by = 12 * np.log2(n_fft / 2048)
    m, h, loud = mel(w[None], by)[0].numpy()[:len(f["ph"])], timbre.height(f["f0"]), f["loud"].astype(float)
    own = hue.flat(colour.read(timbre.seen(*sung()), own=True), 0.0)
    c = hue.Coat(f["ph"], h, loud, own.says(f["ph"], h, loud), own.facts, own.known)
    told, facts, known = c.shifted(by)
    x = timbre.seen(m, f | dict(f0=f["f0"] * 2 ** (by / 12)))
    held = timbre.held(f, len(f["ph"]))
    inside = (timbre.POINTS > 190) & (timbre.POINTS < 9000)  # above there the made-up voice is silent

    def far(x: timbre.Seen, says: np.ndarray) -> float:
        return float(np.nanmean(np.abs(x.d - says[held, :-1])[:, inside]))

    itself = far(timbre.seen(mel(w[None])[0].numpy()[:len(f["ph"])], f), c.hue)
    assert far(x, told) < 1.5 * itself < far(x, c.shifted(-by)[0])
    assert facts[NAMES.index("body")] * hue.FACTS["body"] == pytest.approx(by, abs=1e-3)
    assert not known[hue.EQ].any() and known[NAMES.index("body")]


def test_a_clip_painted_over_is_told_exactly_what_was_painted() -> None:
    d, (_, f) = dict(vars(palette()), names=np.array(["a", "b"])), sung()
    off = np.r_[0.0, np.ones(d["way"].shape[1] - 1)][None, :, None, None]
    cards = Palette(d | dict(way=d["way"] + 3 * off))  # all that was read from less is off
    rng, seen = np.random.default_rng(0), set()
    for _ in range(40):
        c = hue.coat(f, 0, cards, rng, over=True)
        assert c.more is not None and np.isfinite(c.hue).all() and np.abs(c.hue).max() < 60
        own = cards.card(0).says(c.ph, c.h, c.loud)
        q = timbre.VOWEL[c.ph]
        assert np.abs(c.hue - own - c.more)[q].max() < 1e-3
        assert not c.known[NAMES.index("breath")]
        seen.add(round(float(c.hue.sum()), 3))
    assert len(seen) > 20
    c = hue.coat(f, 1, cards, rng, over=False)
    assert c.more is None and np.array_equal(c.hue, cards.card(1).says(c.ph, c.h, c.loud))


def test_the_lesson_is_the_same_whatever_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without its wash a painted clip is what the clip was without its own, however far apart the two cards are."""
    w, f = tones()
    d = dict(vars(palette()), names=np.array(["a", "b"]))
    d["way"] = d["way"].copy()
    d["way"][1, :, 0] += np.r_[18 * colour.RING - 2 * colour.SLOPE, -6].astype(np.float32)
    cards, f = Palette(d), f | dict(loud=f["loud"].astype(np.float32))
    monkeypatch.setattr(cards, "others", np.array([1]))

    def bare(c: hue.Coat) -> np.ndarray:
        x = mel(hue.paint(w[None], [c], torch.from_numpy(f["f0"])[None]))[0].numpy()[:len(f["ph"])]
        told = np.pad(c.hue, ((0, 0), (0, HUES - CARD)))
        return timbre.look(x - hue.wash(*(v[None] for v in (told, f["ph"], f["f0"], f["loud"])))[0], f).d

    rng, far = np.random.default_rng(0), []
    was = bare(hue.coat(f, 0, cards, rng, over=False))
    for _ in range(6):
        c = hue.coat(f, 0, cards, rng, over=True)
        x = bare(c) - was
        far.append(np.abs(cards.card(1).says(c.ph, c.h, c.loud) - cards.card(0).says(c.ph, c.h, c.loud)).max())
        assert np.nanmean(np.abs(x - np.nanmean(x, 1, keepdims=True))) < 0.4
    assert max(far) > 1.3 * hue.MOST


def test_strangers_are_nobody_s_colour_and_every_singer_needs_a_card() -> None:
    p = Palette(dict(vars(palette("abc")), names=np.array(list("abc"))))
    assert list(p.of(["c", "a", "b"], ["a"]).others) == [0, 2] and p.names == ["c", "a", "b"]
    with pytest.raises(ValueError, match="no card of d"):
        p.of(["a", "d"], [])


def test_what_is_not_known_is_said_to_be_unknown() -> None:
    cards, (_, f) = palette(), sung()
    rng = np.random.default_rng(1)
    coats = [hue.coat(f, 0, cards, rng, over=False) for _ in range(60)]
    b = hue.tell(coats, np.zeros(60), np.arange(60) != 7, rng, np.ones((60, len(f["ph"]))), np.arange(60) == 7)
    assert b["hue"].shape == (60, len(f["ph"]), HUES) and b["facts"].shape == (60, 1, len(NAMES))
    assert not b["know_hue"][7, :, :CARD].any() and not b["know_facts"][7].any()
    assert not b["know_hue"][..., -1].any()  # there are only vowels in it
    for v, k in (("hue", "know_hue"), ("facts", "know_facts")):
        assert not b[v][b[k] == 0].any()
    assert b["know_hue"][torch.arange(60) != 7][..., :CARD].all()  # of a card always the whole curve
    facts = b["know_facts"][:, 0].bool()
    assert 0.5 < facts.float().mean() < 0.95 and not facts.all(1).all() and facts.all(1).any()


def test_a_voice_sees_that_it_is_told_a_colour_and_not_which() -> None:
    f = sung()[1]
    one, two = (hue.asks(palette().card(k), f) for k in (0, 1))
    assert not one["hue"].any() and torch.equal(one["know_hue"], two["know_hue"]) and one["know_hue"][..., :CARD].any()
    assert (one["wash"] - two["wash"]).abs().max() > 0.2
    other = [NAMES[k] for k in torch.nonzero((one["facts"] != two["facts"])[0, 0])[:, 0]]
    assert not {k.split()[-1] for k in other} & {"brightness", "ring", "fundamental"}
    assert "body" in {NAMES[k] for k in torch.nonzero(one["know_facts"][0, 0])[:, 0]}
    b, *_ = train_voice.prepare(batch(8), np.random.default_rng(0), 2, torch.Generator().manual_seed(0), palette())
    assert not b["hue"][..., :CARD].any() and not b["know_facts"][..., hue.WASHED].any()
    told = b["know_hue"][..., :CARD].any(-1).any(-1)
    assert told.any() and b["wash"][told].abs().amax((1, 2)).min() > 0 and not b["wash"][~told].any()


def test_it_may_be_said_which_consonants_are_voiced() -> None:
    assert {phones.SYMBOLS[k] for k in np.flatnonzero(EITHER)} >= {"b|", "d", "ɡ|", "z", "s", "p|", "ts", "h"}
    assert not EITHER[[phones.ID[p] for p in ("m", "l", "r", "j", "w", "a", phones.SIL, phones.BREATH)]].any()
    _, f = sung()
    f = f | dict(ph=np.full_like(f["ph"], phones.ID["b|"]))
    c = hue.coat(f, 0, palette(), np.random.default_rng(0), over=False)
    on = (np.arange(len(f["ph"])) % 9 < 5)[None]
    b = hue.tell([c], np.zeros(1), np.zeros(1), np.random.default_rng(0), on, np.ones(1))
    assert np.array_equal(b["hue"][0, :, -1].numpy() > 0, on[0]) and b["know_hue"][0, :, -1].all()


def test_a_hiss_moves_to_where_it_is_asked() -> None:
    hz, shape = np.linspace(10, 14, 400), -12 * np.square(hue.X)
    was = np.interp(hz - 12.6, hue.X, shape)
    out = was + hue.hiss_gain(shape, (12.6, 30.0), (13.0, 34.0), hz)
    assert hz[out.argmax()] == pytest.approx(13.0, abs=0.05) and out.max() == pytest.approx(4, abs=0.3)


@pytest.mark.parametrize("n", [20, 8])
def test_batches_with_cards_have_one_form_and_come_back_from_the_feed(n: int) -> None:
    b = batch(n)
    p, dice = palette(), torch.Generator().manual_seed(0)
    first = None
    for seed in range(3):
        x, m, use = train_voice.prepare(dict(b), np.random.default_rng(seed), 2, dice, p)
        form = {k: (v.shape, v.dtype) for k, v in x.items()}
        assert first in (None, form) and m.shape == (n, 256, MELS)
        first = form
        a = pack(x | dict(true=b["ph"]), m, use)
        assert {k: v.shape for k, v in a.items()} == {k: s for k, (s, _) in shapes(n, 256, cards=True).items()}
        y, *_ = unpack(a)
        for k in ("hue", "know_hue", "facts", "know_facts"):
            assert np.abs(np.asarray(y[k], np.float32) - x[k].numpy()).max() < 0.02
        assert not x["hue"][x["air"] == 1][..., :CARD].any()  # what stays as it was heard has the colour of its horn


def voices() -> tuple[Voice, Voice]:
    torch.manual_seed(0)
    old = Voice(Shape(**SMALL, holes=True)).eval()
    new = Voice(Shape(**SMALL, holes=True, hues=HUES, facts=len(NAMES), wash=True)).eval()
    for q in old.parameters():
        torch.nn.init.normal_(q, std=0.05)
    new.adopt(old.state_dict(), ["a", "b"], ["a", "b"])
    return old, new


def test_a_voice_that_begins_to_be_told_cards_sings_as_before() -> None:
    old, new = voices()
    b, *_ = train_voice.prepare(batch(8), np.random.default_rng(0), 2, torch.Generator().manual_seed(0), palette())
    for one, two in zip(old.listen({k: v for k, v in b.items() if k not in ("hue", "facts")}), new.listen(b)):
        assert torch.allclose(one, two, atol=1e-6)


def test_who_is_told_nothing_paints_under_the_wash_all_the_same() -> None:
    _, net = voices()
    for q in (net.hue, net.tint, net.facts[2]):
        torch.nn.init.normal_(q.weight, std=0.1)
    b, *_ = train_voice.prepare(batch(8), np.random.default_rng(0), 2, torch.Generator().manual_seed(0), palette())
    b |= dict(told=torch.zeros(8))
    for one, two in zip(net.listen(b), net.listen(b | dict(facts=9 + b["facts"]))):
        assert torch.equal(one, two)  # nothing is said of the singer
    assert not torch.equal(net.listen(b)[0], net.listen(b | dict(know_hue=0 * b["know_hue"]))[0])


def test_a_performance_is_painted_with_a_card_in_windows() -> None:
    _, net = voices()
    for q in (net.hue, net.tint, net.facts[2], net.head):
        torch.nn.init.normal_(q.weight, std=0.1)
    n = 900
    one = torch.ones(1, n)
    b = {k: (0 * one).long() for k in ("ph", "ph_prev", "ph_next", "clear", "tech", "singer", "lang")} | dict(
        since=torch.arange(n)[None] % 60, until=60 - torch.arange(n)[None] % 60, bel=one, f0=220 * one, loud=-20 * one,
        noise=-40 * one, shift=torch.zeros(1), hue=torch.randn(1, n, HUES), know_hue=torch.ones(1, n, HUES),
        facts=torch.randn(1, 1, len(NAMES)), know_facts=torch.ones(1, 1, len(NAMES)))
    a = net.paint(b, steps=2, fit=0.5)
    assert a.shape == (1, n, MELS)
    assert not torch.allclose(a, net.paint(b | dict(hue=-b["hue"]), steps=2, fit=0.5), atol=1e-2)


def test_dials_are_read_back() -> None:
    a = hue.twisted(palette().card(0), np.random.default_rng(3))
    way, facts = a.way, a.facts
    for row, name in enumerate(("", "higher ", "louder ")):
        want = np.r_[hue.dials(way[row, :-1]), way[row, -1]]
        got = [facts[NAMES.index(name + k)] * SCALE[NAMES.index(name + k)] for k in ("brightness", "ring",
                                                                                   "fundamental")]
        assert np.allclose(want, got, atol=1e-3)


def test_formants_moved_by_hand_are_moved_in_what_is_told() -> None:
    a, (_, f) = palette().card(0), sung(times=1)
    ph, h, loud = f["ph"], timbre.height(f["f0"]), f["loud"]
    b = a.turned(dict(formants=6))
    want = hue.slid((hue.usual(ph, h, loud) + a.says(ph, h, loud))[:, :-1], np.log2(1.06))
    assert np.abs((hue.usual(ph, h, loud) + b.says(ph, h, loud))[:, :-1] - want).max() < 1e-3
    k = NAMES.index("body")
    assert (b.facts - a.facts)[k] * SCALE[k] == pytest.approx(12 * np.log2(1.06)) and not b.known[hue.EQ].any()
    low = (a.turned({"low formants": 6}).says(ph, h, loud) - a.says(ph, h, loud))[:, :-1]
    assert np.abs(low[:, timbre.POINTS > 1500]).max() < 0.05 < 0.5 < np.abs(low[:, timbre.POINTS < 900]).max()


def test_from_one_card_to_another() -> None:
    a, b = (palette().card(k) for k in (0, 1))
    assert np.allclose(a.towards(b, 1).way, b.way) and np.allclose(a.towards(b, 0).facts, a.facts)
    assert np.allclose(a.towards(b, 1.5).way - a.way, 1.5 * (b.way - a.way), atol=1e-4)
    by_hand = b.turned(dict(chest=2, formants=6))
    beyond = hue.anybody().towards(by_hand, 1.5)
    assert beyond.chest == 3 and np.array_equal(beyond.move, by_hand.move)  # what is turned by hand goes with it
    both = palette().mixed(dict(a=1, b=3))
    assert np.allclose(both.way, 0.25 * a.way + 0.75 * b.way, atol=1e-4)
    with pytest.raises(ValueError, match="no card of c"):
        palette().mixed(dict(c=1))


def test_such_a_voice_is_told_the_singers_own_card_or_another(monkeypatch: pytest.MonkeyPatch) -> None:
    p, given = palette(), {}
    monkeypatch.setattr(Palette, "load", staticmethod(lambda name="cards": p))
    m, f = sung(times=1)
    s, n = object.__new__(sing.Singer), len(m)
    s.dev, s.cards, s.meta = "cpu", p, dict(singers=["a", "b"])
    s.voice = Voice(Shape(2, 16, 2, 1, 1, hues=HUES, facts=len(NAMES)))

    def paint(b: dict, **_: object) -> torch.Tensor:
        given.clear()
        given.update(b, over=0 * m)
        return torch.from_numpy(m)[None]

    def sifted(y: np.ndarray, more: np.ndarray) -> np.ndarray:
        given["over"] = more
        return y

    monkeypatch.setattr(s.voice, "paint", paint)
    monkeypatch.setattr(tint, "sifted", sifted)
    s.voc = SimpleNamespace(long=lambda x, f0: torch.zeros(1, n * HOP))
    zero = torch.zeros(1, n, dtype=torch.long)
    b = {k: torch.from_numpy(np.asarray(v))[None] for k, v in f.items()} | dict(
        lang=zero, hum=torch.full((1, n), -99.0), note=torch.ones(1, n), ph_prev=zero, ph_next=zero,
        clear=torch.zeros(1, n), tech=zero, n_since=torch.zeros(1, n))

    def told(**style: object) -> dict:
        s.sound(b, sing.Style(diction=None, **style))
        card = s.card(sing.Style(**style))
        rest = hue.lacking(hue.shade(card, f, style.get("body", 0)), m, f) if card else 0 * m
        assert np.abs(given["over"] - rest).max() < 1e-3  # what it lacks, and nothing else
        return dict(given)

    ph, h, loud = f["ph"], timbre.height(f["f0"]), f["loud"].astype(np.float64)
    says = [p.card(k).says(ph, h, loud) for k in (0, 1)]

    def off(b: dict, x: np.ndarray) -> float:
        """dB at most between what is painted over the picture and the colour x."""
        x = hue.wash(*(v[None] for v in (np.pad(x, ((0, 0), (0, HUES - CARD))), ph, f["f0"], loud)))
        return 8.686 * float(np.abs(b["wash"].numpy() - x).max())

    own = told(voice={"a": 1})
    assert off(own, says[0]) < 1e-3 < 1 < off(own, says[1]) and own["know_hue"][..., :-1].all()
    assert not own["know_hue"][..., -1].any() and own["facts"].shape == (1, 1, len(NAMES))
    other = told(voice={"a": 1}, colour="b")
    assert off(other, says[1]) < 0.3
    half = told(voice={"a": 1}, colour={"like": "b", "amount": 0.5, "ring": 4})
    ring = 0.5 * (says[0] + says[1]) + np.r_[colour.curve(dict(ring=4)), 0]
    assert off(half, ring) < 0.3
    assert not (told()["know_hue"].any() if "know_hue" in told() else False)  # nobody is named: nothing is said
    lower = told(voice={"a": 1}, body=-2.0)
    k = NAMES.index("body")
    assert (lower["facts"] - own["facts"])[0, 0, k] * SCALE[k] == pytest.approx(-2) and lower["shift"].item() == -2
    assert told(colour="b", body=-2.0)["shift"].item() == 0

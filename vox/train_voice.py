"""Teach the voice. Resumable.

    python -m vox.train_voice NAME --hours 6 --sets it de fr es en ... [--start voice1]

Some rows of every batch are sung from nothing, by a singer named or unnamed. In the others part of the sound is there
already: something else by the same singer goes before, or a gap is missing, or the treble, or all of it is heard, but
off an old disc, through a telephone or in a church, and is to be sung as in a studio. Filling in, mending and copying a
singer are one task to the voice: hear what there is, and paint the rest so that it fits.

Where something is heard the labels lie a little, as they do when they are read from a worn recording. There the voice
is to go by its ears.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import apart, phones, polite, reader
from .audio import BANDS, NFFT, SR, WINDOWS, loudness, mel
from .data import LANGS, Timeline
from .hue import HUES, NAMES, Palette, coat, paint, tell, veiled, wash
from .mislabel import USUAL, mislabel, wander
from .muon import Muon
from .paths import MODELS, need
from .voice import Shape, Voice, even
from .wear import draw, rooms, wear

SIZE = 1024
KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "clear", "f0", "voiced", "loud", "noise", "tech", "tech_said",
        "singer", "lang", "bel", "ok")
CLASSICAL = {"IT-Bass-1": 2.5, "IT-Bass-2": 2.5, "IT-Soprano-1": 3.0, "DE-Tenor-1": 2.0,
             "DE-Soprano-1": 2.0, "FR-Tenor-1": 2.0, "ZH-Alto-1": 0.6, "ZH-Tenor-1": 0.6}
RUNS = 8.0  # so much more often a recording with fast runs is drawn: they make up 12 minutes of a hundred hours
# What is there already, as shares of a batch, in this order: the singer goes before, there are gaps, bands are missing,
# all of it is heard. The rest is sung from nothing. And in how many rows of each it is worn
TASKS = (0.25, 0.15, 0.15, 0.2)
TOLD = (0.2, 0.1, 0.1, 0.15)  # the same where cards are told: nothing but the card says then whose voice to sing with
WORN = (0.6, 0.5, 0.5, 1.0)
VOWEL = torch.tensor([p in phones.SYLLABIC for p in phones.SYMBOLS])
REST = torch.tensor([p in (phones.SIL, phones.BREATH) for p in phones.SYMBOLS])


def ends(n: int, tasks: tuple[float, ...] = TASKS) -> list[int]:
    """Behind which row of a batch of n each of the tasks ends."""
    return [round(n * float(x)) for x in np.cumsum(tasks)]


def gaps(rng: np.random.Generator, n: int, size: int) -> torch.Tensor:
    """1 where the sound is there, 0 in one or two gaps of a fifth of a second up to most of the row."""
    k = np.ones((n, size), np.float32)
    for row in k:
        for _ in range(1 + (rng.random() < 0.3)):
            m = int(np.exp(rng.uniform(np.log(16), np.log(0.85 * size))))
            a = int(rng.integers(0, size - m + 1))
            row[a:a + m] = 0
    return torch.from_numpy(k)


def bands(m: torch.Tensor, dice: torch.Generator) -> torch.Tensor:
    """Like the mel m, 1 where a band is there. Mostly the treble is missing from somewhere between 2 and 11 kHz on, now
    and then the bass too, and the edge may wander; or whatever is so weak that a noise would cover it."""
    n, t, _ = m.shape

    def rnd(lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand((n, 1), device=m.device, generator=dice)

    octave = torch.log2(torch.from_numpy(BANDS / 1000).float()).to(m.device)
    slow = 0.35 * rnd() * (rnd() < 0.35) * wander(n, torch.arange(t, device=m.device).expand(n, t), 60, dice)
    top, low = rnd(1.0, math.log2(11)) + slow, torch.where(rnd() < 0.2, rnd(math.log2(0.1), math.log2(0.6)), -99.0)
    only = rnd() < 0.06  # only the bass
    top, low = torch.where(only, 99.0, top), torch.where(only, rnd(-2.0, 0.0), low)
    loud = m[:, ::4].flatten(1).quantile(0.98, 1)[:, None]
    floor = loud - rnd(2.5, 6.0) - rnd(0.0, 0.5) * octave[None]  # natural logarithm: 22 to 52 dB under what is loud
    strong = torch.nn.functional.avg_pool2d(m[:, None], (5, 3), 1, (2, 1))[:, 0] > floor[:, None]
    there = (octave < top[..., None]) & (octave > low[..., None])
    return (there & (strong | (rnd() > 0.2)[..., None])).float()


def inside(ph: torch.Tensor, since: torch.Tensor, until: torch.Tensor, a: torch.Tensor, b: torch.Tensor
           ) -> torch.Tensor:
    """Frames well inside a vowel: a after its beginning, b before its end."""
    return VOWEL.to(ph.device)[ph.long()] & (since >= a) & (until > b)


OVER = 0.5  # the share of the clips that are painted over with another card, see vox/hue.py


def washed(colour: dict, b: dict, f0: torch.Tensor, m: torch.Tensor) -> dict:
    """What rows are told of a colour, as the voice sees it, and what that colour does to their pictures m, without
    which they are as loud as with it. No rule knows how much louder a colour makes a picture: the best was 2 dB off,
    as if the voice had been told every loudness wrong by so much."""
    out = torch.from_numpy(wash(*(x.float().cpu().numpy() for x in (
        colour["hue"] * colour["know_hue"], b["ph"], f0, b["loud"])))).to(m)
    return veiled(colour) | dict(wash=even(out, m - out, m))


def prepare(b: dict, rng: np.random.Generator, singers: int, dice: torch.Generator, cards: Palette | None = None
            ) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Augment a batch and withhold facts, so that the voice can do without them. cards: tell it these.

    Gives what the voice is told, the mel it should paint and how much every band of every frame counts. Where the sound
    is given and stays, the mel is what is heard: so it is on its way there when the voice is asked to paint, too.
    Everything has the same shape and kind every time, and it runs wherever b and dice are.
    """
    n, t = b["ph"].shape
    w = b["wave"].float() / 32768
    dev = w.device
    pairs, gapped, banded, some = ends(n, TOLD if cards else TASKS)
    row, frame = torch.arange(n, device=dev), torch.arange(t, device=dev)

    def rnd(*s: int) -> torch.Tensor:
        return torch.rand(s, device=dev, generator=dice)

    def known(p: float) -> torch.Tensor:
        return (rnd(n) < p).float()

    def rows(on: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(on).to(dev)

    # what is heard: as the singer sang it, or worn; what is painted is then clean, or belongs to what is heard
    task = np.searchsorted((pairs, gapped, banded, some), np.arange(n), "right")
    worn = np.zeros(n, bool)
    for k, share in enumerate(WORN):
        mine = np.flatnonzero(task == k)
        worn[rng.permutation(mine)[: round(share * len(mine))]] = True
    lot = rng.random(n)
    both = worn & np.isin(task, (0, 1)) & (lot < np.where(task == 0, 0.3, 0.5))
    anew = worn & ~both & (lot > np.array([0.65, 0.75, 0.5, -1, 1])[task])  # what is worn does not stay either
    alone = (task == 0) & (b["cut"].cpu().numpy() == 0)  # no second piece was found
    real = np.zeros(n, bool)  # what is heard was taken out of a real orchestra, see vox/apart.py
    if "apart" in b:
        real[banded:some] = b["apart_top"].cpu().numpy() > 0
    over = np.zeros(n, bool)
    if cards:  # another colour, before anything happens to the recording
        over = ~both & (rng.random(n) < OVER) & ~real
        raw = {k: b[k].cpu().numpy() for k in ("ph", "f0", "loud")}
        coats = [coat({k: v[i] for k, v in raw.items()}, int(s), cards, rng, bool(over[i]))
                 for i, s in enumerate(b["singer"][:, -1].tolist())]
        w = paint(w, coats, b["f0"])
    heard = w.clone()
    medium = draw(dice, int(worn.sum()))
    mine = rows(~real[worn])
    heard[rows(worn & ~real)] = wear(w[rows(worn & ~real)], dice, medium.some(mine))
    if real.any():
        heard[rows(real)] = b["apart"][b["apart_top"] > 0].float() / 32768
    w = torch.where(rows(both)[:, None], heard, w)
    # other bodies: half of the rows analysed with a longer or a shorter window
    k = n // 2 // 4 * 4
    sizes = np.r_[np.full(n - k, NFFT), np.repeat(rng.choice(WINDOWS, k // 4), 4)]
    order = rng.permutation(n)
    shift = torch.zeros(n, device=dev)
    m, h = (torch.empty((n, t, 128), device=dev) for _ in range(2))
    i = 0
    while i < n:
        j = i
        while j < n and sizes[j] == sizes[i]:
            j += 1
        by = 12 * math.log2(sizes[i] / NFFT)
        here = order[i:j]
        m[rows(here)], shift[rows(here)] = mel(w[rows(here)], by), by
        if len(other := here[worn[here] & ~both[here]]):
            h[rows(other)] = mel(heard[rows(other)], by)
        i = j
    h = torch.where(rows(worn & ~both)[:, None, None], h, m)
    f0 = b["f0"] * 2 ** (shift[:, None] / 12)
    told = known(0.9)

    # what is there already
    second = frame[None] >= b["cut"][:, None]
    there = torch.ones((n, t, 128), device=dev)
    again = (task == 0) & anew  # the singer went before, and yet something is heard
    on = (task == 1) | alone | (task == 2) & (lot < 0.15) | (task == 3) & (lot < 0.2) | again & (lot > 0.95)
    there[rows(on)] *= gaps(rng, int(on.sum()), t).to(dev)[..., None]
    on = (task == 2) | (task == 1) & (lot > 0.9) | again & (lot > 0.8) & (lot < 0.95)
    there[rows(on)] *= bands(h[rows(on)], dice)
    # of half of the old recordings it is said where they end: above, the gap would be taken for the singer's tone
    end = torch.full((n, 1), SR / 2, device=dev)
    edge = torch.minimum(medium.top, medium.cut)
    if real.any():
        edge[~mine] = b["apart_top"][b["apart_top"] > 0][:, None]
    end[rows(worn)] = edge * 2 ** (0.9 * rnd(len(edge), 1) - 0.5)
    on = (task == 3) & worn & (rng.random(n) < 0.5)
    there = there * (torch.from_numpy(BANDS).to(dev) < torch.where(rows(on)[:, None], end, SR / 2))[:, None]
    pair = rows((task == 0) & ~alone)
    there = torch.where((pair & ~rows(anew))[:, None, None] & second[..., None], 0.0, there)
    there = torch.where(pair[:, None, None] & ~second[..., None], 1.0, there)
    there = there * (row < some)[:, None, None]
    stays = there * told[:, None, None]
    stays = stays * ~(rows(anew)[:, None] & (second | ~pair[:, None]))[..., None]
    sound = there.amax(2) > 0

    # labels: exact where nothing is heard
    lies = USUAL * torch.exp(0.5 * torch.randn(n, device=dev, generator=dice)) * (rnd(n) > 0.25)
    lies = lies * torch.where(rnd(n) < 0.15, 2 + 4 * rnd(n), 1)  # words that were laid there by the clock of a score
    wrong = (0.02 + 0.13 * rnd(n)) * (rnd(n) > 0.65)
    said = mislabel(b, sound, lies, wrong, dice)
    ph, since, until = said["ph"], said["since"], said["until"]
    know_words = 1 - (sound & (rnd(n, 1) < 0.12)).float()
    cents = (8 + 22 * rnd(n, 1)) * (rnd(n, 1) < 0.35) * sound
    f0 = f0 * 2 ** (cents * wander(n, frame.expand(n, t), 25, dice) / 1200)

    # who sings: hidden mostly where it can be heard, and with it that the body is another one
    name = torch.tensor([0.35, 0.5, 0.35, 0.3, 0.5 if cards else 0.96], device=dev)[rows(task)]
    colour = {}
    if cards:  # what stays as it was heard through a horn has the horn's colour; another one that cannot be heard
        # is always said
        says = ~both & (rng.random(n) < np.where(over & (worn | (task == 4)), 1.0, np.where(task < 4, 0.65, 0.9)))
        hums = rng.random(n) < np.where(task < 4, 0.25, 0.5)
        colour = {k: v.to(dev) for k, v in tell(coats, shift.cpu().numpy(), says, rng, b["voiced"].cpu().numpy() > 0,
                                                hums).items()}
        colour["know_hue"] *= torch.where(rows(says & (rng.random(n) < 0.5))[:, None] | second, 1.0, 0.0)[..., None]
        colour = washed(colour, b, f0, m)
        name = torch.where(rows(over), 0.5 * name * rows(says), name)  # the name is what no card says
    named = rnd(n) < name
    singer = torch.where(named[:, None], b["singer"].long(), singers)
    shift = torch.where(named | (row >= some) & (not cards), shift, 0.0)
    # level and breath: everywhere, only inside the vowels, or not at all. A worn recording tells its own level
    how = rnd(n, 1)
    core = inside(ph, since, until, 5 * rnd(n, 1), 5 * rnd(n, 1))
    know = torch.where(how < 0.3, torch.ones_like(core), core & (how < 0.75)).float()
    by_ear = rows(both)[:, None] | rows(worn)[:, None] & sound & (rnd(n, 1) < 0.85)
    loud = torch.where(by_ear, loudness(heard), b["loud"].float())
    air = known(0.75)[:, None] * ~by_ear
    # how plainly a sound is heard: for all, for the consonants, or left open
    c, how = said["clear"], rnd(n, 1)
    c = torch.where((how < 0.35) | (how < 0.75) & ~VOWEL.to(dev)[ph], c, 0)
    c = torch.where(sound & (rnd(n, 1) < 0.5), 0, c)
    hears = row < some  # a recording does not say how it was sung, nor in which of our languages
    lang = torch.where(rnd(n, 1) < torch.where(hears, 0.6, 0.5 if cards else 0.35)[:, None], len(LANGS),
                       b["lang"].long())
    bel = torch.where(rnd(n, 1) < torch.where(hears, 0.5, 0.3 if cards else 0.05)[:, None], 2, b["bel"].long())
    out = dict(
        said, tech=b["tech"], bel=bel, clear=c, f0=f0, loud=loud, noise=b["noise"].float(), shift=shift, singer=singer,
        lang=lang, know_loud=know, know_noise=know * air, know_words=know_words,
        know_tech=known(0.85) * b["tech_said"][:, -1].float(), told=told, air=rows(both).long(), known=there, heard=h,
        **colour)
    true = b["ph"].long()
    use = (((b["ok"] > 0) | sound) & b["use"]).float()  # where it is heard, wrong labels do no harm
    use = use * (1 + 1.0 * ~(VOWEL.to(dev)[true] | REST.to(dev)[true]) - 0.5 * REST.to(dev)[true])
    return out, torch.where(stays > 0, h, m), use[..., None] * (1 - stays)


def exam(tl: Timeline, held: set[str], strangers: list[int], rows: int = 40, device: str = "cuda",
         cards: Palette | None = None) -> dict[str, list[tuple]]:
    """Fixed windows of clips the voice never learns from: sung from nothing; by nobody in particular with a gap, or
    without the treble above 4 kHz; and off an old recording, with labels that lie. With cards also from nothing by a
    singer of whom only the card is known, in the singer's own colour and in another one.

    Strangers are singers it has never met: their names would mean nothing to it."""
    nobody = len(tl.singers)
    c = [c for c in tl.clips if c["id"] in held and c["n"] > SIZE * 0.5 and c["at"] + SIZE <= tl.end(c)]
    c = [c[i] for i in np.linspace(0, len(c) - 1, min(rows, len(c))).astype(int)]
    out: dict[str, list[tuple]] = dict(plain=[], gap=[], treble=[], worn=[])
    dice, rng = torch.Generator(device).manual_seed(0), np.random.default_rng(0)
    for i in range(0, len(c) // 10 * 10, 10):
        part = c[i:i + 10]
        b = {k: v.to(device) for k, v in tl.window([x["at"] for x in part], SIZE, KEYS).items()}
        end = torch.tensor([x["n"] for x in part], device=device)[:, None]
        frame = torch.arange(SIZE, device=device)[None]
        w = b.pop("wave").float() / 32768
        m = mel(w)
        core = inside(b["ph"], b["since"].float(), b["until"].float(), 2, 2).float()
        b["singer"] = b["singer"].long()
        b["singer"][torch.isin(b["singer"], torch.tensor(strangers, device=device, dtype=torch.long))] = nobody
        b |= dict(loud=b["loud"].float(), noise=b["noise"].float(), shift=torch.zeros(len(part), device=device),
                  know_loud=core, know_noise=core, know_tech=b["tech_said"][:, 0].float(),
                  clear=torch.zeros_like(b["clear"]))
        use = ((b["ok"] > 0) & (frame < end)).float()
        out["plain"].append((b, m, use))
        anon = b | dict(singer=torch.full_like(b["singer"], nobody))
        gap = (frame - end / 2).abs() < 80  # 1.9 s
        out["gap"].append((anon | dict(known=(~gap).float(), heard=m), m, use * gap))
        low = torch.from_numpy(BANDS < 4000).to(device).expand(m.shape).float()
        out["treble"].append((anon | dict(known=low, heard=m), m, use[..., None] * (1 - low)))
        x = wear(w, dice)
        lie = mislabel(b, frame < end, torch.full((len(part),), USUAL, device=device),
                       torch.full((len(part),), 0.03, device=device), dice)
        core = inside(lie["ph"], lie["since"], lie["until"], 2, 2).float()
        out["worn"].append((anon | lie | dict(
            known=torch.ones_like(low), heard=mel(x), loud=loudness(x), know_loud=core, know_noise=0 * core,
            clear=torch.zeros_like(b["clear"])), m, use))
        for name in ("card", "over") if cards else ():
            raw = {k: b[k].cpu().numpy() for k in ("ph", "f0", "loud")}
            coats = [coat({k: v[j] for k, v in raw.items()}, tl.singers.index(x["singer"]), cards, rng, name == "over")
                     for j, x in enumerate(part)]
            told = {k: v.to(device) for k, v in tell(coats, np.zeros(len(part)), np.ones(len(part), bool), rng,
                                                     np.zeros(b["ph"].shape), np.zeros(len(part))).items()}
            x = mel(paint(w, coats, b["f0"]))
            told = washed(told, b, b["f0"], x)
            out.setdefault(name, []).append((anon | told, x, use))
        if cards:  # every paper has the same shape
            blank = {k: torch.zeros_like(v) for k, v in told.items()}
            for name in ("plain", "gap", "treble", "worn"):
                out[name][-1] = (out[name][-1][0] | blank, *out[name][-1][1:])
    return out


@torch.no_grad()
def mark(net: Voice, papers: list[tuple]) -> float:
    """Loss on the exam with the same noise every time."""
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(0)
    total = 0.0
    with torch.autocast("cuda", torch.bfloat16):
        for b, m, use in papers:
            total += net.loss(b, m, use)[0].item()
    torch.set_rng_state(state[0]), torch.cuda.set_rng_state(state[1])
    return total / max(1, len(papers))


def saying(run: list[float], cards: object, eye: object) -> str:
    """The parts of the loss, by name."""
    names = ["flow", "rough", *(["broad"] if cards else []), *(["slips"] if eye else [])]
    return " ".join(f"{k} {v:.4f}" for k, v in zip(names, run))


def plan(o: argparse.Namespace) -> tuple[Timeline, set[str], dict[str, float]]:
    """What to learn from: the recordings, the clips that are kept out, and how often each singer and clip is drawn.
    And the rooms are made, if they are not there yet, before many processes want them at once."""
    rooms()
    tl = Timeline(o.sets)
    held = {c["id"] for i, c in enumerate(tl.clips) if i % 150 == 7 or c["singer"] in o.keep}
    weight = CLASSICAL | tl.weight | {c["id"]: RUNS for c, n in zip(tl.clips, tl.runs()) if n}
    if (apart.FOLDER / "table.npz").exists():
        tl.apart = apart.Apart(tl, held)
    return tl, held, tl.half(o.new, weight) if o.new else weight


def keep(d: dict, path: Path) -> None:
    """Never half a file under the name."""
    part = path.with_name(path.name + ".part")
    torch.save(d, part)
    part.replace(path)


def begun(o: argparse.Namespace, singers: list[str]) -> Shape | None:
    """The shape of the voice that --resume goes on with; a new voice has none yet. Its file also says with whom it has
    learnt. It knows them by number and is told cards or not, so with others it would be spoilt without a word."""
    if not o.resume:
        return None
    voice, state = (MODELS / f"{o.name}{end}.pt" for end in ("", ".train"))
    if o.name == "voice2":  # the published one
        need(voice), need(state, "resume")
    if not (voice.exists() and state.exists()):
        raise SystemExit(f"--resume needs both {voice} and {state}")
    d = torch.load(voice, weights_only=True, map_location="cpu", mmap=True)
    if singers != d["singers"]:
        raise SystemExit(f"{o.name} can only go on with the singers it knows: --sets {' '.join(d['sets'])}")
    if o.cards != (had := d.get("cards", "")):
        raise SystemExit(f"{o.name} can only go on " + (f"with --cards {had}" if had else "without --cards"))
    return Shape(**d["shape"])


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--sets", nargs="+", required=True)
    a.add_argument("--hours", type=float, default=6)
    a.add_argument("--steps", type=int, default=0)
    a.add_argument("--batch", type=int, default=20)
    a.add_argument("--lr", type=float, default=4e-4)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--start", default="", help="begin with the weights of this voice")
    a.add_argument("--keep", nargs="*", default=[], help="singers never to learn from")
    a.add_argument("--reader", type=float, default=0.0, help="weight of the reader's verdict on the sounds")
    a.add_argument("--new", nargs="*", default=[], help="singers who get half of the time")
    a.add_argument("--cards", default="", help="tell it these cards of the singers (vox.hue) instead of their names")
    o = a.parse_args()
    polite.claim()
    torch.backends.cuda.matmul.allow_tf32 = True
    tl, held, weight = plan(o)
    cards = Palette.load(o.cards).of(tl.singers, o.keep) if o.cards else None
    net = Voice(begun(o, tl.singers) or Shape(
        len(tl.singers), holes=True, hues=HUES if cards else 0, facts=len(NAMES) if cards else 0, wash=bool(cards),
        even=bool(cards))).cuda()
    rng = np.random.default_rng(int(time.time()))
    tasks = ends(o.batch, TOLD if o.cards else TASKS)
    feed = tl.batches(SIZE, o.batch, int(time.time()), KEYS, weight=weight, held=held, pairs=tasks[0],
                      apart=range(*tasks[2:]))
    opt = Muon(net, o.lr)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    for block in (*net.enc, *net.dec):
        block.compile()
    i0, spent = 0, 0.0
    if o.resume:
        d = torch.load(MODELS / f"{o.name}.train.pt", weights_only=True)
        net.load_state_dict(d["net"])
        ema.load_state_dict(d["ema"])
        opt.restore(d["opt"])
        i0, spent = d["step"], d["spent"]
    elif o.start:
        d = torch.load(need(MODELS / f"{o.start}.pt", "train" if o.start == "voice1" else ""), weights_only=True)
        net.adopt(d["net"], d["singers"], tl.singers)
        ema.load_state_dict(net.state_dict())
    else:
        ms = torch.cat([mel(next(feed)["wave"].float() / 32768) for _ in range(20)]).flatten(0, 1)
        net.mean.copy_(ms.mean(0))
        net.std.copy_(ms.std(0))
        ema.mean.copy_(net.mean)
        ema.std.copy_(net.std)
    eye, same = (reader.load(), reader.alike()) if o.reader else (None, None)
    papers = exam(tl, held, [tl.singers.index(s) for s in o.keep], cards=cards)
    dice = torch.Generator("cuda").manual_seed(int(time.time()))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, {tl.n / 86.13 / 3600:.1f}"
          f" h, {len(tl.singers)} singers", flush=True)
    t0, last, total, run = time.time(), time.time(), o.hours * 3600, [0.0, 0.0, 0.0]
    i, best = i0, math.inf

    def write(whole: bool, name: str = o.name) -> None:
        keep(dict(shape=asdict(net.shape), net=ema.state_dict(), singers=tl.singers, sets=o.sets, step=i,
                  held=sorted(held), cards=o.cards), MODELS / f"{name}.pt")
        if whole:
            keep(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state(), step=i, spent=el),
                 MODELS / f"{name}.train.pt")

    def marks() -> float:
        got = {k: mark(ema, v) for k, v in papers.items()}
        print(f"{i} held-out " + " ".join(f"{k} {v:.4f}" for k, v in got.items()), flush=True)
        return sum(got.values())

    while True:
        el = spent + time.time() - t0
        frac = i / o.steps if o.steps else el / total
        if frac >= 1:
            break
        rise = min(1, (i + 1) / (min(1000, max(1, o.steps // 8)) if o.steps else 1000))
        lr = o.lr * rise * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.set_lr(lr)
        raw = next(feed)
        b, m, use = prepare(raw, rng, len(tl.singers), dice, cards)
        with torch.autocast("cuda", torch.bfloat16):  # the reader goes by what was sung, not by what the labels say
            parts = net.loss(b | dict(true=raw["ph"]), m, use,
                             eye and reader.slips(eye, same, b | dict(ph=raw["ph"]), m, use))
            loss = sum(a * p for a, p in zip((*net.weights, o.reader), parts))
        opt.zero()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            k = min(0.9997, (i + 1) / (i + 20))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - k)
        if i % 100 == 0:
            t0 += polite.wait()
        if i % 20 == 0:
            q = [x.item() for x in parts]
            run = q if i == i0 else [0.95 * r + 0.05 * x for r, x in zip(run, q)]
        if i % 500 == 0:
            now = time.time()
            print(f"{i} {saying(run, cards, eye)} |g| {gn:.2f} lr {lr:.1e} "
                  f"{el / 3600:.2f}h {(now - last) / 500 * 1000:.0f} ms/step "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if i % 2500 == 0:
                score = marks()
                if i >= 20000 and score < best:
                    best = score
                    write(False, f"{o.name}.best")
            last = time.time()
        if i % 5000 == 0 and i > i0:
            write(True)
            last = time.time()
        i += 1
    write(True)
    marks()
    print("done", i)


if __name__ == "__main__":
    main()

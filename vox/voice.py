"""The voice: what a singer's sound looks like, given what is sung and how.

Frame by frame it is told the sound being made and its neighbours, the pitch, how loud and how
breathy, the technique, and who sings. It answers with a mel picture, by flow matching: it starts
from noise and moves towards sound, so two takes with different seeds differ as two takes do.

Part of the sound may be there already. Then the voice fills in what is missing so that it belongs to the rest: a
gap in a recording, or, after a few seconds of a singer it has never met, a new line in that singer's voice.
A voice with holes is told band by band what is there: the treble alone may be missing, as on an old disc.

Who sings may be said by a name, or by a card (vox/hue.py): the colour that is asked for in every frame, and a few
numbers for all of them. The name then only stands for what the numbers do not catch.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import cache

import torch
from torch import Tensor, nn

from . import phones
from .audio import MELS
from .nets import Block, PhoneEmbedding, mixed, sinusoid
from .paths import need
from .timbre import VOWEL, WIDE, spread

N_TECH, N_LANG = 6, 10
# The stretch of the way from noise to sound on which a push works. Before and after it, it only coarsens the picture:
# a network that has learnt to tell it from real ones is then right on 70 clips of 100 instead of 60
PUSH = (0.1, 0.6)
# The colour of the whole is settled at the beginning of that way, where a voice seldom learns, and a wrong one costs
# little among all that chance does to a picture. So one that is told a colour learns so often from so much of the
# beginning alone, and the error of the mean over stretches of vowels and thirds of an octave counts once more
EARLY, SOON, BROAD, STRETCH = 0.2, 0.25, 3.0, 32


@dataclass
class Shape:
    singers: int
    dim: int = 512
    heads: int = 8
    enc: int = 4
    dec: int = 10
    fold: int = 2  # frames per token
    holes: bool = False  # what is there already is said for every band, not only for every frame
    hues: int = 0  # numbers by which every frame is told its colour (hue.HUES); 0: such a voice only knows names
    facts: int = 0  # and those that are said once for all (hue.FACTS)
    wash: bool = False  # the colour it is told is laid over what it paints (hue.wash), so that it only paints the rest
    even: bool = False  # and that is as loud as the whole, frame by frame


def even(wash: Tensor, bare: Tensor, whole: Tensor, there: Tensor | float = 1.0) -> Tensor:
    """The wash, so that a picture is as loud with it, whole, as without it, bare. All are (B, T, MELS) in nepers;
    there: which bands to go by, and where there are none the wash stays as it is."""
    a, b = ((torch.exp(2 * x) * there) @ torch.from_numpy(WIDE).to(x) + 1e-9 for x in (bare, whole))
    return wash + 0.5 * torch.log(a / b)[..., None]


def broad(e: Tensor, on: Tensor) -> Tensor:
    """What is left of the error e, (B, T, MELS), in the mean over STRETCH frames and a third of an octave. on: (B, T),
    which frames count."""
    n, _, m = e.shape
    on = on.float().view(n, -1, STRETCH)
    many = on.sum(2)
    y = (e.view(n, -1, STRETCH, m) * on[..., None]).sum(2) / (many + 1)[..., None]
    return ((y @ thirds(e.device)).square().mean(-1) * many).sum() / (many.sum() + 1e-6)


@cache
def thirds(device: torch.device | str = "cpu") -> Tensor:
    """(MELS, points): the mean over the bands around every third of an octave."""
    s = torch.from_numpy(spread().T).float().to(device)
    return s / s.sum(0)


class Context(nn.Module):
    """Everything known about each frame, as one vector per frame."""

    def __init__(self, dim: int, singers: int) -> None:
        super().__init__()
        self.phone = PhoneEmbedding(dim)
        self.roles = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.place = nn.Sequential(nn.Linear(7, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.singer = nn.Embedding(singers + 1, dim)  # the last one is "somebody"
        self.lang = nn.Embedding(N_LANG + 1, dim)
        self.tech = nn.Linear(N_TECH + 3, dim, bias=False)
        self.clear = nn.Linear(2, dim, bias=False)
        nn.init.zeros_(self.clear.weight)
        for e in (self.singer, self.lang):
            nn.init.normal_(e.weight, std=0.02)

    @staticmethod
    def position(since: Tensor, until: Tensor) -> Tensor:
        a, b = since.float(), until.float()
        return torch.stack((torch.log1p(a) / 4, torch.log1p(b) / 4, a / (a + b),
                            torch.exp(-a / 3), torch.exp(-b / 3), torch.exp(-a / 12),
                            torch.exp(-b / 12)), -1)

    @staticmethod
    def bits(tech: Tensor, bel: Tensor, known: Tensor) -> Tensor:
        t = tech.long()
        b = torch.stack([(t >> i) & 1 for i in range(N_TECH)], -1).float()
        k = known[:, None, None].float().expand(-1, t.shape[1], 1)
        yes, no = (bel == 1)[..., None].float(), (bel == 0)[..., None].float()
        return torch.cat((b * k, yes * k, no * k, k), -1)

    def frames(self, b: dict[str, Tensor]) -> Tensor:
        x = sum(r(self.phone(b[k].long()))
                for r, k in zip(self.roles, ("ph", "ph_prev", "ph_next")))
        if "far" in b:  # how far a sound leans towards another one, 0 to 1
            x = x + self.roles[0](b["far"][..., None] * (self.phone(b["other"].long()) - self.phone(b["ph"].long())))
        if "clear" in b:  # how plainly the sound is to be heard, 1 to 255; 0 leaves it open
            c = b["clear"].float()
            k = (c > 0).float()
            x = x + self.clear(torch.stack(((c / 128 - 1) * k, k), -1))
        return x + self.place(self.position(b["since"], b["until"]))


class Voice(nn.Module):
    def __init__(self, shape: Shape) -> None:
        super().__init__()
        d = shape.dim
        self.shape = shape
        self.ctx = Context(d, shape.singers)
        self.pitch = nn.Linear(64, d)
        self.dyn = nn.Linear(4, d)
        self.shift = nn.Linear(1, d, bias=False)
        self.blank = nn.Parameter(torch.zeros(d))  # stands in when nobody says what is sung
        k = shape.fold
        see = MELS + (MELS if shape.holes else 1)  # a mel, and where it is known
        self.heard = nn.Linear(see, d, bias=False)  # sound that is there already
        self.again = nn.Linear(k * see, d, bias=False)  # the same, past the encoder
        self.air = nn.Embedding(2, d)  # 0: the dry sound of a studio, 1: as in the recording that is heard
        for m in (self.heard, self.again, self.air):
            nn.init.zeros_(m.weight)
        if shape.hues:
            self.hue = nn.Linear(2 * shape.hues, d, bias=False)  # the colour of a frame, and what of it is known
            self.tint = nn.Linear(2 * k * shape.hues, d, bias=False)  # the same, past the encoder
            self.facts = nn.Sequential(nn.Linear(2 * shape.facts, d), nn.SiLU(), nn.Linear(d, d, bias=False))
            for m in (self.hue, self.tint, self.facts[2]):
                nn.init.zeros_(m.weight)
        self.fold = nn.Linear(k * d, d, bias=False)
        self.enc = nn.ModuleList(Block(d, shape.heads, drop=0.05) for _ in range(shape.enc))
        self.enc_norm = nn.RMSNorm(d)
        self.rough = nn.Linear(d, k * MELS)
        self.inp = nn.Linear(k * MELS, d)
        self.time = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.dec = nn.ModuleList(Block(d, shape.heads, cond=d, drop=0.05) for _ in range(shape.dec))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, k * MELS)
        nn.init.zeros_(self.head.weight)
        self.register_buffer("mean", torch.zeros(MELS))
        self.register_buffer("std", torch.ones(MELS))

    def listen(self, b: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Context per frame, and a vector for who sings. Optional facts carry a known-flag, per clip or per frame."""
        n = len(b["ph"])
        yes = torch.ones(n, device=b["f0"].device)

        def flag(k: str) -> Tensor:
            v = b.get(k, yes)
            return (v[:, None] if v.ndim == 1 else v).expand_as(b["loud"])

        told = b.get("told", yes)[:, None, None]
        who = b["who"] if "who" in b else self.ctx.singer(b["singer"].long())
        who = who * told + self.ctx.singer.weight[-1] * (1 - told)
        who = who + self.air(b.get("air", yes.long() * 0).long())[:, None]
        if "facts" in b:
            k = b["know_facts"] * told
            who = who + self.facts(torch.cat((b["facts"] * k, k), -1))
        x = self.ctx.frames(b)
        if "know_words" in b:  # where nobody says what is sung, it can only be heard
            k = flag("know_words")[..., None]
            x = x * k + self.blank * (1 - k)
        x = x + self.ctx.lang(b["lang"].long())
        x = x + self.ctx.tech(self.ctx.bits(b["tech"], b["bel"], b.get("know_tech", yes)))
        if "known" in b:
            k = bandwise(b["known"]).float() * told
            if not self.shape.holes:  # such a voice only knows of frames that are there as a whole
                k = k.amin(-1, keepdim=True)
            elif k.shape[-1] == 1:
                k = k.expand(-1, -1, MELS)
            q = torch.cat(((b["heard"] - self.mean) / self.std * k, k), -1)
            x = x + self.heard(q)
        x = x * told + self.blank * (1 - told) + who
        if "hue" in b:
            k = b["know_hue"]  # even who is told nothing paints under the wash
            hue = torch.cat((b["hue"] / 6 * k, k), -1)
            x = x + self.hue(hue)
        x = x + self.pitch(sinusoid(torch.log2(b["f0"] / 220), 64, 24.0))
        kl, kn = flag("know_loud"), flag("know_noise")
        x = x + self.dyn(torch.stack(((b["loud"] + 25) / 12 * kl, kl, (b["noise"] - b["loud"] + 18) / 8 * kn, kn), -1))
        x = x + self.shift(b["shift"][:, None, None] / 4)
        x = self.fold(x.reshape(n, -1, self.shape.fold * x.shape[-1]))
        for blk in self.enc:
            x = blk(x)
        x = self.enc_norm(x)
        if "known" in b:
            x = x + self.again(q.reshape(n, -1, self.shape.fold * q.shape[-1]))
        if "hue" in b:
            x = x + self.tint(hue.reshape(n, -1, self.shape.fold * hue.shape[-1]))
        return x, who

    def velocity(self, xt: Tensor, t: Tensor, h: Tensor, who: Tensor) -> Tensor:
        c = self.time(sinusoid(t, 256))[:, None] + who.mean(1, keepdim=True)
        n, t_, m = xt.shape
        x = self.inp(xt.reshape(n, -1, self.shape.fold * m)) + h
        for blk in self.dec:
            x = blk(x, c)
        return self.head(self.norm(x)).view(n, t_, m)

    def under(self, m: Tensor, b: dict[str, Tensor]) -> Tensor:
        """A mel as the network has it before it: without the colour that is told."""
        return (m - (b["wash"] if self.shape.wash else 0) - self.mean) / self.std

    def over(self, x: Tensor, b: dict[str, Tensor]) -> Tensor:
        return x * self.std + self.mean + (b["wash"] if self.shape.wash else 0)

    def guess(self, h: Tensor) -> Tensor:
        """The encoder's own blurred idea of the picture."""
        return self.rough(h).view(len(h), -1, MELS).float()

    def loss(self, b: dict[str, Tensor], mel: Tensor, use: Tensor, look: Callable[..., Tensor] | None = None
             ) -> tuple[Tensor, ...]:
        """How far it is from the way, and its first guess from the picture; if it lays colours over them, also the
        error in broad strokes; and what look says, a verdict on the picture on its way, (mel, time) -> loss.

        use: how much every frame counts, (B, T), or every band of it, (B, T, 128)."""
        x1 = self.under(mel, b)
        h, who = self.listen(b)
        t = torch.sigmoid(torch.randn(len(x1), device=x1.device))
        flat = torch.rand(len(t), device=t.device)
        t = torch.where(flat < 0.15, flat / 0.15, t)
        if self.shape.wash:
            t = torch.where(flat > 1 - EARLY, (1 - flat) / EARLY * SOON, t)
        x0 = torch.randn_like(x1)
        s = t[:, None, None]
        v = self.velocity(s * x1 + (1 - s) * x0, t, h, who)
        k = bandwise(use).float()
        k = k / (k.sum() * (MELS // k.shape[-1]) + 1e-6)
        e = v.float() - (x1 - x0)
        out = (e.square() * k).sum(), ((self.guess(h) - x1).abs() * k).sum()
        if self.shape.wash:
            on = torch.from_numpy(VOWEL).to(k.device)[b.get("true", b["ph"]).long()] & (k.amax(-1) > 0)
            out = *out, broad(e * (k > 0), on)
        if look is None:
            return out
        end = s * x1 + (1 - s) * x0 + (1 - s) * v.float()  # where it would arrive from here in a straight line
        # What is given stays as it was given. Nothing holds the voice's own idea of it, and a verdict on that drives it
        # farther and farther off, until nothing can be read any more
        return *out, look(self.over(torch.where(k > 0, end, x1), b), t)

    @property
    def weights(self) -> tuple[float, ...]:
        """How much each of these counts, but for the verdict."""
        return (1, 0.3, BROAD) if self.shape.wash else (1, 0.3)

    @torch.inference_mode()
    def paint(self, b: dict[str, Tensor], steps: int = 8, seed: int = 0, heat: float = 0.9, push: float = 1.0,
              size: int = 768, lap: int = 256, examples: list[dict[str, Tensor]] = (), anew: bool = False,
              fit: float | Tensor = 0.0) -> Tensor:
        """Mel (1, T, 128) for one performance of any length.

        push > 1 exaggerates what the sounds and the singer add over a voice that was told neither,
        which sharpens the articulation. Long pieces are painted in overlapping windows that agree on every step.
        heat < 1 takes some of the chance out of it; the treble is a little restless otherwise.
        fit > 0 goes further from what nobody in particular would do with the same words and curves, towards the
        singer that is asked for; (1, T): so far in every frame.

        Frames where b["known"] is 1 are taken from b["heard"], a mel, and the rest is made to fit them. known may also
        say it band by band, (1, T, 128), if only the treble is to be painted. anew: what is heard is only listened to,
        and all of it is painted, for instance without its noise.
        examples: frames of other performances with their mels under "heard"; the voice sings on as whoever is
        heard there. Each of them goes before every window, and what comes of it is averaged: one phrase does not
        show a whole voice.
        """
        n = b["ph"].shape[1]
        k = self.shape.fold
        full = max(size, -(-n // k) * k)
        dev = b["f0"].device
        b = {q: _stretch(v, full) if v.ndim >= 2 else v for q, v in b.items()}
        further = bool(fit.any()) if isinstance(fit, Tensor) else bool(fit)
        if isinstance(fit, Tensor):
            fit = _stretch(fit.to(b["f0"]), full)[..., None]
        if self.shape.wash:
            b.setdefault("wash", torch.zeros(1, full, MELS, device=dev))
        if examples:
            b.setdefault("known", torch.zeros(1, full, device=dev))
            b.setdefault("heard", torch.zeros(1, full, MELS, device=dev))
            b = {q: _flat(b, q, v, full) for q, v in b.items()}
        if "known" in b:
            b["known"] = bandwise(b["known"]).float() * (torch.arange(full, device=dev) < n)[None, :, None]
            if self.shape.even:
                b["wash"] = even(b["wash"], b["heard"] - b["wash"], b["heard"], b["known"])
        at = sorted({*range(0, full - size, size - lap), full - size})
        g = torch.Generator(dev).manual_seed(seed)
        x0 = torch.randn((1, full, MELS), device=dev, generator=g)
        x = x0 * heat
        ramp = torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).clamp(max=lap)
        w = (ramp / lap).to(x)[None, :, None]
        views = []  # what is heard before every window, and all that follows from it
        for ex in examples or [None]:
            p = ex["ph"].shape[1] // k * k if ex else 0
            old = {q: _flat(ex, q, v, p) for q, v in b.items()} | dict(
                known=torch.ones((1, p, b["known"].shape[2]), device=dev)) if ex else {}
            rows = {q: torch.cat([torch.cat((old[q], v[:, a:a + size]), 1) if p else v[:, a:a + size] for a in at])
                    if v.ndim >= 2 else v.expand(len(at)) for q, v in b.items()}
            with mixed(dev):
                hs = [self.listen(rows)]
                if "timbre" in rows:  # one singer says the words, another lends the throat
                    hs = [(hs[0][0], rows["timbre"])]
                if push != 1:
                    hs.append(self.listen(rows | dict(told=torch.zeros(len(at), device=dev))))
                if further:  # the same words and curves, by nobody in particular, and by the singer without any accent
                    bare = {q: v[:, p:] if v.ndim >= 2 and v.shape[1] == p + size else v for q, v in rows.items()}
                    own = bare.pop("timbre", None)
                    blind = {q: torch.zeros_like(bare[q]) for q in ("know_hue", "know_facts") if q in bare}
                    apart = [self.listen(bare | blind | dict(who=self.ctx.singer.weight[-1].expand(len(at), 1, -1)))]
                    if own is not None:
                        apart.append(self.listen(bare | dict(who=own)))
            given = None
            if "known" in rows and not (anew and not ex):
                first = torch.randn((1, p, MELS), device=dev, generator=g)
                there = rows["known"] > 0
                if anew:  # only the example is there to stay
                    there = there & (torch.arange(there.shape[1], device=dev) < p)[None, :, None]
                given = (self.under(rows["heard"], rows), there,
                         torch.cat([torch.cat((first, x0[:, a:a + size]), 1) for a in at]))
            views.append((p, hs, given))

        def join(parts: Tensor) -> Tensor:
            y, z = torch.zeros_like(x), torch.zeros_like(x)
            for a, part in zip(at, parts):
                y[:, a:a + size] += part[None].float() * w
                z[:, a:a + size] += w
            return y / z

        def velocity(x: Tensor, t: Tensor) -> Tensor:
            total = 0.0
            much = push if PUSH[0] <= t < PUSH[1] else 1.0
            for p, hs, given in views:
                xs = torch.nn.functional.pad(torch.cat([x[:, a:a + size] for a in at]), (0, 0, p, 0))
                if given:  # what is known is where it would be on its own way
                    mel, known, noise = given
                    xs = torch.where(known, t * mel + (1 - t) * noise, xs)
                with mixed(dev):
                    v = [self.velocity(xs, t.expand(len(at)), h, who).float()[:, p:] for h, who in hs[:1 + (much != 1)]]
                total = total + join(v[0] if much == 1 else v[1] + much * (v[0] - v[1]))
            total = total / len(views)
            if further:
                xs = torch.cat([x[:, a:a + size] for a in at])
                if "known" in b and not anew:
                    k = torch.cat([b["known"][:, a:a + size] for a in at]) > 0
                    m = torch.cat([self.under(b["heard"], b)[:, a:a + size] for a in at])
                    xs = torch.where(k, t * m + (1 - t) * torch.cat([x0[:, a:a + size] for a in at]), xs)
                with mixed(dev):
                    nobody, *own = [join(self.velocity(xs, t.expand(len(at)), *q).float()) for q in apart]
                total = total + fit * ((own[0] if own else total) - nobody)
            return total

        ts = torch.linspace(0, 1, steps + 1, device=dev)
        for a, c in zip(ts[:-1], ts[1:]):  # midpoint rule
            m = (a + c) / 2
            x = x + (c - a) * velocity(x + (m - a) * velocity(x, a), m)
        y = self.over(x, b)
        if self.shape.even:
            y = y - b["wash"] + even(b["wash"], y - b["wash"], y)
        if "known" in b and not anew:
            y = torch.where(b["known"] > 0, b["heard"], y)
        return y[:, :n]

    @torch.no_grad()
    def adopt(self, old: dict[str, Tensor], had: list[str], have: list[str]) -> None:
        """Begin with the weights of another voice. A singer it did not know begins as nobody in particular.

        The first voice did not tell the closure of a stop from its release. A voice with holes that begins with one
        without them hears a frame as before if all of it is there: every band has its share of the old flag. One that
        begins to be told cards does not mind them at first."""
        new = self.state_dict()
        before = [s for s in phones.SYMBOLS if s[-1] != "|" and s != phones._nfc("œ̃")]
        own = old["ctx.phone.own.weight"]
        first = len(own) == len(before)
        assert first or len(own) == len(phones.SYMBOLS), (len(own), len(before))
        for k, v in old.items():
            if first and k == "ctx.phone.own.weight":
                row = dict(zip(before, own))
                row[phones._nfc("œ̃")] = (row["œ"] + row[phones._nfc("ɛ̃")]) / 2
                v = torch.stack([row[s.removesuffix("|")] for s in phones.SYMBOLS])
            elif first and k == "ctx.phone.made.weight":
                v = torch.cat((v, v.new_zeros(len(v), new[k].shape[1] - v.shape[1])), 1)
            elif k == "ctx.singer.weight":
                v = torch.stack([v[had.index(s)] if s in had else v[-1] for s in have] + [v[-1]])
            elif k in ("heard.weight", "again.weight") and v.shape != new[k].shape:
                v = v.view(len(v), -1, MELS + 1)  # frame by frame: the mel and the flag
                v = torch.cat((v[..., :MELS], v[..., MELS:].expand(-1, -1, MELS) / MELS), -1).flatten(1)
            new[k].copy_(v)


def bandwise(v: Tensor) -> Tensor:
    """A fact about every frame, (B, T), or about every band of it, as (B, T, 1 or 128)."""
    return v[..., None] if v.ndim == 2 else v


def _flat(b: dict[str, Tensor], key: str, like: Tensor, n: int) -> Tensor:
    """The fact as one value per frame, so that an example and what follows can be laid end to end."""
    v = b.get(key)
    if v is None:
        said = float(key == "know_words")  # the words of an example are known unless it says something else
        v = torch.full((1, n, *like.shape[2:]), said, dtype=like.dtype, device=like.device)
    elif v.ndim == 1 and key.startswith("know_") and key != "know_tech":
        v = v[:, None].expand(1, n)
    if v.ndim >= 2 and v.shape[1] == 1 < n:
        v = v.expand(-1, n, *v.shape[2:])
    return v[:, :n].to(like.device) if v.ndim >= 2 else v


def _stretch(v: Tensor, n: int) -> Tensor:
    """Hold the last frame until there are n of them (one frame may stand for all)."""
    return torch.cat((v, v[:, -1:].expand(-1, n - v.shape[1], *v.shape[2:])), 1) if v.shape[1] > 1 \
        else v.expand(-1, n, *v.shape[2:])


def save(path, net: Voice, ema: dict, extra: dict) -> None:
    torch.save(dict(shape=asdict(net.shape), net=ema, **extra), path)


def load(path, device: str = "cuda") -> tuple[Voice, dict]:
    d = torch.load(need(path), map_location="cpu", weights_only=True)
    v = Voice(Shape(**d.pop("shape")))
    v.load_state_dict(d.pop("net"))
    return v.to(device).eval(), d

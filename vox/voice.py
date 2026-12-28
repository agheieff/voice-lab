"""The voice: what a singer's sound looks like, given what is sung and how.

Frame by frame it is told the sound being made and its neighbours, the pitch, how loud and how
breathy, the technique, and who sings. It answers with a mel picture, by flow matching: it starts
from noise and moves towards sound, so two takes with different seeds differ as two takes do.

Part of the sound may be there already. Then the voice fills in what is missing so that it belongs to the rest: a
gap in a recording, or, after a few seconds of a singer it has never met, a new line in that singer's voice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from . import phones
from .audio import MELS
from .nets import Block, PhoneEmbedding, mixed, sinusoid
from .paths import need

N_TECH, N_LANG = 6, 10
# The stretch of the way from noise to sound on which a push works. Before and after it, it only coarsens the picture:
# a network that has learnt to tell it from real ones is then right on 70 clips of 100 instead of 60
PUSH = (0.1, 0.6)


@dataclass
class Shape:
    singers: int
    dim: int = 512
    heads: int = 8
    enc: int = 4
    dec: int = 10
    fold: int = 2  # frames per token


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
        self.heard = nn.Linear(MELS + 1, d, bias=False)  # sound that is there already
        self.again = nn.Linear(k * (MELS + 1), d, bias=False)  # the same, past the encoder
        self.air = nn.Embedding(2, d)  # 0: the dry sound of a studio, 1: as in the recording that is heard
        for m in (self.heard, self.again, self.air):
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
        x = self.ctx.frames(b) + self.ctx.lang(b["lang"].long())
        x = x + self.ctx.tech(self.ctx.bits(b["tech"], b["bel"], b.get("know_tech", yes)))
        if "known" in b:
            k = (b["known"] * told[..., 0]).float()[..., None]
            q = torch.cat(((b["heard"] - self.mean) / self.std * k, k), -1)
            x = x + self.heard(q)
        x = x * told + self.blank * (1 - told) + who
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
        return x, who

    def velocity(self, xt: Tensor, t: Tensor, h: Tensor, who: Tensor) -> Tensor:
        c = self.time(sinusoid(t, 256))[:, None] + who.mean(1, keepdim=True)
        n, t_, m = xt.shape
        x = self.inp(xt.reshape(n, -1, self.shape.fold * m)) + h
        for blk in self.dec:
            x = blk(x, c)
        return self.head(self.norm(x)).view(n, t_, m)

    def guess(self, h: Tensor) -> Tensor:
        """The encoder's own blurred idea of the picture."""
        return self.rough(h).view(len(h), -1, MELS).float()

    def loss(self, b: dict[str, Tensor], mel: Tensor, use: Tensor, look: Callable[..., Tensor] | None = None
             ) -> tuple[Tensor, ...]:
        """use: how much every frame counts, (B, T). look: a verdict on the picture on its way, (mel, time) -> loss."""
        x1 = (mel - self.mean) / self.std
        h, who = self.listen(b)
        t = torch.sigmoid(torch.randn(len(x1), device=x1.device))
        flat = torch.rand(len(t), device=t.device)
        t = torch.where(flat < 0.15, flat / 0.15, t)
        x0 = torch.randn_like(x1)
        s = t[:, None, None]
        v = self.velocity(s * x1 + (1 - s) * x0, t, h, who)
        k = use[..., None].float() / (use.sum() * MELS + 1e-6)
        out = ((v.float() - (x1 - x0)).square() * k).sum(), ((self.guess(h) - x1).abs() * k).sum()
        if look is None:
            return out
        end = s * x1 + (1 - s) * x0 + (1 - s) * v.float()  # where it would arrive from here in a straight line
        return *out, look(end * self.std + self.mean, t)

    @torch.inference_mode()
    def paint(self, b: dict[str, Tensor], steps: int = 8, seed: int = 0, heat: float = 0.9, push: float = 1.0,
              size: int = 768, lap: int = 256, examples: list[dict[str, Tensor]] = (), anew: bool = False,
              fit: float = 0.0) -> Tensor:
        """Mel (1, T, 128) for one performance of any length.

        push > 1 exaggerates what the sounds and the singer add over a voice that was told neither,
        which sharpens the articulation. Long pieces are painted in overlapping windows that agree on every step.
        heat < 1 takes some of the chance out of it; the treble is a little restless otherwise.
        fit > 0 goes further from what nobody in particular would do with the same words and curves, towards the
        singer that is asked for.

        Frames where b["known"] is 1 are taken from b["heard"], a mel, and the rest is made to fit them. anew: what is
        heard is only listened to, and all of it is painted, for instance without its noise.
        examples: frames of other performances with their mels under "heard"; the voice sings on as whoever is
        heard there. Each of them goes before every window, and what comes of it is averaged: one phrase does not
        show a whole voice.
        """
        n = b["ph"].shape[1]
        k = self.shape.fold
        full = max(size, -(-n // k) * k)
        dev = b["f0"].device
        b = {q: _stretch(v, full) if v.ndim >= 2 else v for q, v in b.items()}
        if examples:
            b.setdefault("known", torch.zeros(1, full, device=dev))
            b.setdefault("heard", torch.zeros(1, full, MELS, device=dev))
            b = {q: _flat(b, q, v, full) for q, v in b.items()}
        if "known" in b:
            b["known"] = b["known"].float() * (torch.arange(full, device=dev) < n)
        at = sorted({*range(0, full - size, size - lap), full - size})
        g = torch.Generator(dev).manual_seed(seed)
        x0 = torch.randn((1, full, MELS), device=dev, generator=g)
        x = x0 * heat
        ramp = torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).clamp(max=lap)
        w = (ramp / lap).to(x)[None, :, None]
        views = []  # what is heard before every window, and all that follows from it
        for ex in examples or [None]:
            p = ex["ph"].shape[1] // k * k if ex else 0
            old = {q: _flat(ex, q, v, p) for q, v in b.items()} | dict(known=torch.ones(1, p, device=dev)) if ex else {}
            rows = {q: torch.cat([torch.cat((old[q], v[:, a:a + size]), 1) if p else v[:, a:a + size] for a in at])
                    if v.ndim >= 2 else v.expand(len(at)) for q, v in b.items()}
            with mixed(dev):
                hs = [self.listen(rows)]
                if "timbre" in rows:  # one singer says the words, another lends the throat
                    hs = [(hs[0][0], rows["timbre"])]
                if push != 1:
                    hs.append(self.listen(rows | dict(told=torch.zeros(len(at), device=dev))))
                if fit:  # the same words and curves, sung by nobody in particular, and by the singer without any accent
                    bare = {q: v[:, p:] if v.ndim >= 2 and v.shape[1] == p + size else v for q, v in rows.items()}
                    own = bare.pop("timbre", None)
                    apart = [self.listen(bare | dict(who=self.ctx.singer.weight[-1].expand(len(at), 1, -1)))]
                    if own is not None:
                        apart.append(self.listen(bare | dict(who=own)))
            given = None
            if "known" in rows and not (anew and not ex):
                first = torch.randn((1, p, MELS), device=dev, generator=g)
                given = ((rows["heard"] - self.mean) / self.std, rows["known"][..., None] > 0,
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
            if fit:
                xs = torch.cat([x[:, a:a + size] for a in at])
                if "known" in b:
                    k = torch.cat([b["known"][:, a:a + size] for a in at])[..., None] > 0
                    m = torch.cat([(b["heard"][:, a:a + size] - self.mean) / self.std for a in at])
                    xs = torch.where(k, t * m + (1 - t) * torch.cat([x0[:, a:a + size] for a in at]), xs)
                with mixed(dev):
                    nobody, *own = [join(self.velocity(xs, t.expand(len(at)), *q).float()) for q in apart]
                total = total + fit * ((own[0] if own else total) - nobody)
            return total

        ts = torch.linspace(0, 1, steps + 1, device=dev)
        for a, c in zip(ts[:-1], ts[1:]):  # midpoint rule
            m = (a + c) / 2
            x = x + (c - a) * velocity(x + (m - a) * velocity(x, a), m)
        y = x * self.std + self.mean
        if "known" in b and not anew:
            y = torch.where(b["known"][..., None] > 0, b["heard"], y)
        return y[:, :n]

    @torch.no_grad()
    def adopt(self, old: dict[str, Tensor], had: list[str], have: list[str]) -> None:
        """Begin with the weights of another voice. A singer it did not know begins as nobody in particular.

        The first voice did not tell the closure of a stop from its release."""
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
            new[k].copy_(v)


def _flat(b: dict[str, Tensor], key: str, like: Tensor, n: int) -> Tensor:
    """The fact as one value per frame, so that an example and what follows can be laid end to end."""
    v = b.get(key)
    if v is None:
        v = torch.zeros((1, n, *like.shape[2:]), dtype=like.dtype, device=like.device)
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

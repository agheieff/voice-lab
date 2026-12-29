"""Labels as they come from a worn recording: a little early or late, and now and then wrong.

Where the voice can hear what was sung, it should go by its ears and take from the labels only what the ears leave open.
It learns that when the labels are not always to be trusted. The recording it is to paint stays the true one.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from . import phones
from .audio import FPS

USUAL, MOST = 0.025 * FPS, 0.25 * FPS  # frames by which a sound is misplaced
KEYS = ("ph", "ph_prev", "ph_next", "since", "until", "clear")


@lru_cache(4)
def _others(device: str, many: int = 6) -> tuple[Tensor, Tensor]:
    """(symbols, many): what every sound is most easily taken for, by what it is made of. A closure stays a closure, and
    a rest can only be taken for a breath. And which of the sounds are closures."""
    v = torch.tensor(phones.VECTORS)
    kind = v[:, [phones.FEATURES.index(f) for f in ("silence", "breath", "consonant", "vowel", "shut")]]
    far = torch.cdist(v, v) + 99.0 * torch.eye(len(v)) + 9.0 * (kind[:, None] != kind[None]).any(-1)
    out = far.topk(many, largest=False).indices
    rest, breath = phones.ID[phones.SIL], phones.ID[phones.BREATH]
    out[rest], out[breath] = breath, rest
    return out.to(device), torch.tensor([p[-1] == "|" for p in phones.SYMBOLS], device=device)


def wander(n: int, at: Tensor, every: float, dice: torch.Generator) -> Tensor:
    """A smooth random curve for each of n rows, about 1 in size, read at the frames `at`, (n, k); it turns every so
    many frames."""
    x = at.clamp(min=0) / every
    i = x.long()
    u = 0.5 - 0.5 * torch.cos(torch.pi * (x - i))
    knots = torch.randn((n, int(i.max()) + 2), device=at.device, generator=dice)
    return knots.gather(1, i) * (1 - u) + knots.gather(1, i + 1) * u


def mislabel(b: dict[str, Tensor], heard: Tensor, much: Tensor, wrong: Tensor, dice: torch.Generator
             ) -> dict[str, Tensor]:
    """The frames of KEYS with other beginnings of sounds, in rows of labels as pack.label_frames makes them.

    heard: (B, T), where something is heard; elsewhere the labels stay as they are. much: (B,) frames by which the
    beginnings are off, as a rule. wrong: (B,) the share of the sounds that are missing or are another one.
    """
    n, t = b["ph"].shape
    dev = b["ph"].device
    frame = torch.arange(t, device=dev)
    ph, since, until = b["ph"].long(), b["since"].float(), b["until"].float()
    # the sounds one by one; a second recording laid behind the first begins a new one too
    new = torch.ones((n, t), dtype=torch.bool, device=dev)
    new[:, 1:] = ((since[:, 1:] - since[:, :-1] - 1).abs() > 0.4) | (ph[:, 1:] != ph[:, :-1])
    first = torch.where(new, frame, t).sort(1).values[:, : int(new.sum(1).max())]
    here, a = first < t, first.clamp(max=t - 1)
    then = torch.cat((first[:, 1:], first.new_full((n, 1), t)), 1)
    began, ends = a - since.gather(1, a), then - 1 + until.gather(1, then - 1)
    edge = torch.maximum(began, a - 0.49)  # where the row cuts into a sound, or a join does, it begins there,
    before = edge - began  # but has been going on for so long,
    after = torch.where(ends > then + 0.5, ends - then + 0.49, 0.0)  # and here goes on for so long
    sound, left, right, clear = (b[k].long().gather(1, a) for k in ("ph", "ph_prev", "ph_next", "clear"))

    # some are missing, some are another one; a stop goes with its closure
    table, shut = _others(str(dev))
    draw = torch.rand(first.shape, device=dev, generator=dice)
    draw[:, 1:] = torch.where(shut[sound[:, :-1]], draw[:, :-1], draw[:, 1:])
    draw = torch.where(heard.gather(1, a) & here, draw, 1.0)
    draw[:, 0] = 1
    bad, gone = draw < wrong[:, None], draw < 0.35 * wrong[:, None]
    other = table[sound, torch.randint(table.shape[1], (n, 1), device=dev, generator=dice).expand_as(sound)]
    sound = torch.where(bad, other, sound)

    # the others move, together with their neighbours: a passage, a word, a single sound; this one never far
    off = (0.65 * wander(n, edge, 130, dice) + 0.65 * wander(n, edge, 35, dice)) * much[:, None]
    off = off + 0.4 * wander(n, edge, 6, dice) * much[:, None].clamp(max=2 * USUAL)
    off = off.clamp(-MOST, MOST) * heard.gather(1, a)
    off[:, 0] = 0
    edge = torch.where(here & ~gone, (edge + off).cummax(1).values, torch.inf)
    order = edge.argsort(dim=1, stable=True)
    edge, sound, left, right, clear, before, after, bad = (
        v.gather(1, order) for v in (edge, sound, left, right, clear, before, after, bad))
    many = (here & ~gone).sum(1, keepdim=True)
    # a neighbour is the one that is written now
    same = (order[:, 1:] - order[:, :-1] == 1) & ~bad[:, :-1]
    left[:, 1:] = torch.where(same, left[:, 1:], sound[:, :-1])
    same = (order[:, 1:] - order[:, :-1] == 1) & ~bad[:, 1:] | ~torch.isfinite(edge[:, 1:])
    right[:, :-1] = torch.where(same, right[:, :-1], sound[:, 1:])

    k = (torch.searchsorted(edge, (frame + 0.5).expand(n, t).contiguous(), right=True) - 1).clamp(min=0)
    stop = torch.where(k + 1 < many, edge.gather(1, torch.minimum(k + 1, many - 1)), t + 0.01)
    return dict(ph=sound.gather(1, k), ph_prev=left.gather(1, k), ph_next=right.gather(1, k), clear=clear.gather(1, k),
                since=frame - edge.gather(1, k) + before.gather(1, k), until=stop - frame + after.gather(1, k))

"""NSF-HiFiGAN: mel and pitch to waveform. A compact port of openvpi/SingingVocoders
(MIT, licenses/SingingVocoders.txt).

The pitch enters as an explicit sine, so the notes sung are the notes asked for.
Weights: OpenVPI PC-NSF-HiFiGAN 2025.02, CC BY-NC-SA 4.0.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .audio import MELS, SR
from .mmconv import conv1d, upconv1d
from .paths import RAW, need

RATES, KERNELS = (8, 8, 2, 2, 2), (16, 16, 4, 4, 4)
EDGE = 16  # further than this many frames the net does not hear
BASE = RAW / "vocoder/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt"


class Conv(nn.Module):
    """Weight-normalised convolution, computed as a matrix product on a graphics card."""

    def __init__(self, i: int, o: int, k: int, dilation: int = 1, up: int = 0) -> None:
        super().__init__()
        shape = (i, o, k) if up else (o, i, k)
        self.weight_v = nn.Parameter(torch.randn(shape) * 0.01)
        self.weight_g = nn.Parameter(self.weight_v.detach().norm(dim=(1, 2), keepdim=True))
        self.bias = nn.Parameter(torch.zeros(o))
        self.up, self.dilation, self.k = up, dilation, k
        self.fused: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        w = self.fused
        if w is None:
            w = self.weight_v * (self.weight_g / self.weight_v.norm(dim=(1, 2), keepdim=True))
        pad = (self.k - self.up) // 2 if self.up else (self.k - 1) * self.dilation // 2
        if x.device.type == "cpu":  # the same, four times as fast there
            return (F.conv_transpose1d(x, w, self.bias, self.up, pad) if self.up else
                    F.conv1d(x, w, self.bias, 1, pad, self.dilation))
        return upconv1d(x, w, self.bias, self.up, pad) if self.up else conv1d(x, w, self.bias, self.dilation, pad)


class _Res(nn.Module):
    def __init__(self, ch: int, k: int) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(Conv(ch, ch, k, d) for d in (1, 3, 5))
        self.convs2 = nn.ModuleList(Conv(ch, ch, k) for _ in range(3))

    def forward(self, x: Tensor) -> Tensor:
        for a, b in zip(self.convs1, self.convs2):
            x = x + b(F.leaky_relu(a(F.leaky_relu(x, 0.1)), 0.1))
        return x


class Vocoder(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.conv_pre = Conv(MELS, width, 7)
        self.ups, self.resblocks = nn.ModuleList(), nn.ModuleList()
        ch = width
        for i, (u, k) in enumerate(zip(RATES, KERNELS)):
            ch //= 2
            self.ups.append(Conv(2 * ch, ch, k, up=u))
            self.resblocks.extend(_Res(ch, r) for r in (3, 7, 11))
            if i == 1:
                self.source_conv = nn.Conv1d(1, ch, 1)
        self.conv_post = Conv(ch, 1, 7)

    @staticmethod
    def source(f0: Tensor, ahead: Tensor | None = None) -> Tensor:
        """A sine at the pitch, sampled at SR / 8. ahead: by how much of a period it is early, frame by frame.

        The pitch of a frame is that of its middle. Taken as that of its beginning every vibrato came 7 ms early: 19
        recordings lay 8.0 cents from themselves after the vocoder, and 3.9 since."""
        with torch.autocast(f0.device.type, enabled=False):
            left, right = F.pad(f0.float(), (1, 0), mode="replicate")[:, :-1], f0.float()
            f0 = torch.where(left * right > 0, 0.5 * (left + right), torch.maximum(left, right))
            n = torch.arange(1, 65, device=f0.device)
            s = f0[..., None] / (SR / 8)
            ds = F.pad(s[:, 1:] - s[:, :-1], (0, 0, 0, 1))
            rad = s * n + 0.5 * ds * n * (n - 1) / 64
            step = torch.fmod(rad[..., -1:].double() + 0.5, 1.0) - 0.5
            acc = step.cumsum(1).fmod(1.0).float()
            rad = (rad + F.pad(acc[:, :-1], (0, 0, 1, 0))).reshape(f0.shape[0], 1, -1)
            if ahead is not None:
                rad = rad + F.interpolate(ahead[:, None].float(), scale_factor=64, mode="linear")
            return torch.sin(2 * torch.pi * rad)

    def forward(self, mel: Tensor, f0: Tensor, source: Tensor | None = None) -> Tensor:
        """mel (B, T, 128), f0 Hz (B, T) with 0 for unvoiced -> (B, T * 512)."""
        x = self.conv_pre(mel.transpose(1, 2))
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, 0.1))
            if i == 1:
                x = x + conv1d(self.source(f0) if source is None else source, self.source_conv.weight,
                               self.source_conv.bias)
            x = sum(r(x) for r in self.resblocks[3 * i:3 * i + 3]) / 3
        return torch.tanh(self.conv_post(F.leaky_relu(x)))[:, 0]

    @torch.inference_mode()
    def long(self, mel: Tensor, f0: Tensor, size: int = 1024, ahead: Tensor | None = None) -> Tensor:
        """The same for songs of any length, piece by piece."""
        source, n = self.source(f0, ahead), mel.shape[1]
        return torch.cat([self.part(mel, f0, source, a, min(n, a + size)) for a in range(0, n, size)], 1)

    @torch.inference_mode()
    def part(self, mel: Tensor, f0: Tensor, source: Tensor, a: int, c: int) -> Tensor:
        """The frames a to c of the sound of a whole song, whose sine is `source`."""
        i, j = max(0, a - EDGE), min(mel.shape[1], c + EDGE)
        y = self(mel[:, i:j], f0[:, i:j], source[..., i * 64:j * 64])
        return y[:, (a - i) * 512:(c - i) * 512]


def load(path: Path | None = None, device: str = "cuda", train: bool = False) -> Vocoder:
    v = Vocoder()
    sd = torch.load(need(path or BASE), map_location="cpu", weights_only=True)
    v.load_state_dict(sd.get("generator", sd))
    if not train:
        v.eval()
    v.to(device)
    if not train:
        with torch.no_grad():
            for m in v.modules():
                if isinstance(m, Conv):
                    m.fused = m.weight_v * (m.weight_g / m.weight_v.norm(dim=(1, 2), keepdim=True))
    return v

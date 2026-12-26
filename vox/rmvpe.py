"""RMVPE pitch tracking (Wei et al. 2023).

A compact rewriting of Dream-High/RMVPE (Apache-2.0, licenses/RMVPE.txt) for the weights that yxlllc/RMVPE
released: same network, shorter code, clips cut into overlapping chunks. Needed to measure and to train, not to
sing.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .audio import FPS
from .paths import RAW, need

RATE, HOP16, WIN = 16000, 160, 1024


class _Conv(nn.Module):
    def __init__(self, i: int, o: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        if i != o:
            self.shortcut = nn.Conv2d(i, o, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x) + (self.shortcut(x) if hasattr(self, "shortcut") else x)


class _Enc(nn.Module):
    def __init__(self, i: int, o: int, pool: bool) -> None:
        super().__init__()
        self.conv = nn.ModuleList([_Conv(i, o), *(_Conv(o, o) for _ in range(3))])
        self.pool = nn.AvgPool2d(2) if pool else None

    def forward(self, x: Tensor):
        for c in self.conv:
            x = c(x)
        return (x, self.pool(x)) if self.pool else x


class _Dec(nn.Module):
    def __init__(self, i: int, o: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(i, o, 3, 2, 1, output_padding=1, bias=False), nn.BatchNorm2d(o),
            nn.ReLU())
        self.conv2 = nn.ModuleList([_Conv(2 * o, o), *(_Conv(o, o) for _ in range(3))])

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = torch.cat((self.conv1(x), skip), 1)
        for c in self.conv2:
            x = c(x)
        return x


class _Stack(nn.Module):
    def __init__(self, **layers: nn.Module) -> None:
        super().__init__()
        for k, v in layers.items():
            setattr(self, k, v)


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        ch = [1, 16, 32, 64, 128, 256]
        self.unet = _Stack(
            encoder=_Stack(bn=nn.BatchNorm2d(1), layers=nn.ModuleList(
                _Enc(a, b, True) for a, b in zip(ch, ch[1:]))),
            intermediate=_Stack(layers=nn.ModuleList(
                _Enc(a, 512, False) for a in (256, 512, 512, 512))),
            decoder=_Stack(layers=nn.ModuleList(
                _Dec(a, b) for a, b in ((512, 256), (256, 128), (128, 64), (64, 32), (32, 16)))))
        self.cnn = nn.Conv2d(16, 3, 3, padding=1)
        self.fc = nn.Sequential(_Stack(gru=nn.GRU(384, 256, batch_first=True, bidirectional=True)),
                                nn.Linear(512, 360))

    def forward(self, m: Tensor) -> Tensor:
        x = self.unet.encoder.bn(m[:, None])
        skips = []
        for e in self.unet.encoder.layers:
            s, x = e(x)
            skips.append(s)
        for e in self.unet.intermediate.layers:
            x = e(x)
        for d, s in zip(self.unet.decoder.layers, reversed(skips)):
            x = d(x, s)
        x = self.cnn(x).transpose(1, 2).flatten(-2)
        return torch.sigmoid(self.fc[1](self.fc[0].gru(x)[0]))


def _htk_bank() -> np.ndarray:
    freqs = np.linspace(0, RATE / 2, WIN // 2 + 1)
    m = np.linspace(2595 * np.log10(1 + 30 / 700), 2595 * np.log10(1 + 8000 / 700), 130)
    e = 700 * (10 ** (m / 2595) - 1)
    d = np.diff(e)
    r = e[:, None] - freqs[None]
    w = np.maximum(0, np.minimum(-r[:-2] / d[:-1, None], r[2:] / d[1:, None]))
    return (w * (2 / (e[2:] - e[:-2]))[:, None]).astype(np.float32)


class Tracker:
    def __init__(self, device: str = "cuda") -> None:
        sd = torch.load(need(RAW / "rmvpe/model.pt", "tracker"), map_location="cpu", weights_only=True)["model"]
        self.net = _Net()
        # the release also carries a filter block its own forward pass never uses
        self.net.load_state_dict({k: v for k, v in sd.items() if not k.startswith("unet.tf.")})
        self.net.to(device).eval()
        self.bank = torch.from_numpy(_htk_bank()).to(device)
        self.win = torch.hann_window(WIN, device=device)
        self.device = device

    def _mel(self, x16: np.ndarray) -> Tensor:
        x = torch.from_numpy(np.asarray(x16, np.float32)).to(self.device)[None]
        s = torch.stft(x, WIN, HOP16, WIN, self.win, center=True, return_complex=True).abs()
        return torch.log(torch.clamp(self.bank @ s, min=1e-5))[0].T

    @torch.inference_mode()
    def many(self, clips: list[np.ndarray], n_frames: list[int], thresh: float = 0.03
             ) -> list[np.ndarray]:
        """Pitch in Hz at the mel frame centres of each clip; 0 where there is none.

        Clips are cut into overlapping 10.24 s chunks and always run eight at a time:
        some cards compile their convolutions for every input shape.
        """
        size, edge = 1024, 64
        mels = [self._mel(x) for x in clips]
        chunks, where = [], []
        for i, m in enumerate(mels):
            for a in range(0, max(1, len(m) - edge), size - 2 * edge):
                c = m[a:a + size]
                where.append((i, a, len(c)))
                chunks.append(F.pad(c, (0, 0, 0, size - len(c)), value=float(np.log(1e-5))))
        sal = [torch.zeros(len(m), 360, device=self.device) for m in mels]
        for k in range(0, len(chunks), 8):
            b = chunks[k:k + 8]
            h = self.net(torch.stack(b + [torch.zeros_like(b[0])] * (8 - len(b))))
            for (i, a, n), y in zip(where[k:k + 8], h):
                lo = edge if a else 0
                sal[i][a + lo:a + n] = y[lo:n]
        return [self._decode(h, n, thresh) for h, n in zip(sal, n_frames)]

    def _decode(self, h: Tensor, n_frames: int, thresh: float) -> np.ndarray:
        t = len(h)
        peak, c = h.max(1)
        idx = torch.arange(360, device=h.device)
        w = h * ((idx >= c[:, None] - 4) & (idx < c[:, None] + 5))
        cents = (w * (idx * 20 + 1997.3794084376191)).sum(1) / w.sum(1).clamp(min=1e-9)
        f = torch.where(peak < thresh, 0.0, 10 * 2 ** (cents / 1200)).cpu().numpy()
        src = np.arange(t) * HOP16 / RATE
        at = (np.arange(n_frames) + 0.5) / FPS
        near = np.clip(np.round(at * RATE / HOP16).astype(int), 0, t - 1)
        lf = np.interp(at, src[f > 0], np.log(f[f > 0])) if (f > 0).any() else np.zeros(n_frames)
        return np.where(f[near] > 0, np.exp(lf), 0).astype(np.float32)

    def __call__(self, x16: np.ndarray, n_frames: int, thresh: float = 0.03) -> np.ndarray:
        return self.many([x16], [n_frames], thresh)[0]


def fill(f0: np.ndarray) -> np.ndarray:
    """Join pitch across unvoiced gaps, in log frequency."""
    v = f0 > 0
    if not v.any():
        return np.full_like(f0, 200.0)
    i = np.arange(len(f0))
    return np.exp(np.interp(i, i[v], np.log(f0[v]))).astype(np.float32)

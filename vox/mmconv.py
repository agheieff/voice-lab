"""1-D convolutions written as matrix products.

ROCm's convolution library runs long 1-D signals 20-50 times slower than this GPU's matmul, and
recompiles for every new input length. These do neither, and differentiate like any other product.

One trap: with this library and card (RX 9060 XT) every row of a product from 2**19 on is noise,
without a warning. Hence ROWS.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

ROWS = 2 ** 18


def product(x: Tensor, w: Tensor) -> Tensor:
    """x (B, N, C) @ w (C, O), never with more than ROWS rows at once."""
    if x.shape[0] * x.shape[1] <= ROWS:
        return x @ w
    return torch.cat([p @ w for p in x.split(max(1, ROWS // x.shape[0]), 1)], 1)


def conv1d(x: Tensor, w: Tensor, bias: Tensor | None, dilation: int = 1, padding: int = 0,
           stride: int = 1) -> Tensor:
    """x (B, C, T), w (O, C, K) -> (B, O, T')."""
    o, c, k = w.shape
    if padding:
        x = F.pad(x, (padding, padding))
    x = x.transpose(1, 2)
    n = (x.shape[1] - dilation * (k - 1) - 1) // stride + 1
    if k == 1:
        y = product(x[:, ::stride], w[:, :, 0].T)
    else:
        taps = [x[:, j * dilation:j * dilation + (n - 1) * stride + 1:stride] for j in range(k)]
        y = product(torch.cat(taps, 2), w.permute(2, 1, 0).reshape(k * c, o))
    if bias is not None:
        y = y + bias
    return y.transpose(1, 2)


def upconv1d(x: Tensor, w: Tensor, bias: Tensor | None, stride: int, padding: int) -> Tensor:
    """Transposed convolution with kernel = m * stride. x (B, C, T), w (C, O, K)."""
    c, o, k = w.shape
    m = k // stride
    b, _, t = x.shape
    x = F.pad(x, (m - 1, m - 1)).transpose(1, 2)
    n = t + m - 1  # blocks of `stride` samples in the full output
    taps = [x[:, m - 1 - j:m - 1 - j + n] for j in range(m)]
    # output block i takes tap j from input i - j, through kernel samples j*stride .. (j+1)*stride
    ww = w.reshape(c, o, m, stride).permute(2, 0, 3, 1).reshape(m * c, stride * o)
    y = product(torch.cat(taps, 2), ww).reshape(b, n * stride, o)
    if bias is not None:
        y = y + bias
    return y.transpose(1, 2)[:, :, padding:n * stride - padding]


if __name__ == "__main__":
    x = torch.randn(2, 6, 50, dtype=torch.float64)
    for k, d, s in ((7, 1, 1), (11, 5, 1), (5, 1, 3), (1, 1, 1)):
        w, b = torch.randn(4, 6, k, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
        p = (k - 1) * d // 2
        assert torch.allclose(conv1d(x, w, b, d, p, s), F.conv1d(x, w, b, s, p, d))
    for k, s in ((16, 8), (4, 2), (12, 4)):
        w, b = torch.randn(6, 4, k, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
        p = (k - s) // 2
        assert torch.allclose(upconv1d(x, w, b, s, p), F.conv_transpose1d(x, w, b, s, p))
    print("matches torch.nn.functional")

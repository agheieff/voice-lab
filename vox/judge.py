"""An outside opinion: predicted listener score (1 to 5) for the naturalness of singing.

SingMOS-Pro (Tang et al. 2025), a wav2vec 2.0 model trained on listeners' ratings of real and
synthetic singing, mostly Mandarin and Japanese pop. Its weights run in torchaudio's own wav2vec
here. It can rank versions of the same phrase; it does not replace ears, and opera is far from
what it has heard.

    python -m vox.judge FILE.wav ...
"""

from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from .audio import load
from .paths import RAW, given, need

RENAME = [
    (r"^ssl_model\.ssl_model\.upstream\.model\.", ""),
    (r"^feature_extractor\.conv_layers\.(\d+)\.0\.", r"feature_extractor.conv_layers.\1.conv."),
    (r"^feature_extractor\.conv_layers\.(\d+)\.2\.1\.", r"feature_extractor.conv_layers.\1.layer_norm."),
    (r"^post_extract_proj\.", "encoder.feature_projection.projection."),
    (r"^layer_norm\.", "encoder.feature_projection.layer_norm."),
    (r"^encoder\.pos_conv\.0\.weight_g", "encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original0"),
    (r"^encoder\.pos_conv\.0\.weight_v", "encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original1"),
    (r"^encoder\.pos_conv\.0\.bias", "encoder.transformer.pos_conv_embed.conv.bias"),
    (r"^encoder\.layer_norm\.", "encoder.transformer.layer_norm."),
    (r"^encoder\.layers\.(\d+)\.self_attn\.", r"encoder.transformer.layers.\1.attention."),
    (r"^encoder\.layers\.(\d+)\.self_attn_layer_norm\.", r"encoder.transformer.layers.\1.layer_norm."),
    (r"^encoder\.layers\.(\d+)\.fc1\.", r"encoder.transformer.layers.\1.feed_forward.intermediate_dense."),
    (r"^encoder\.layers\.(\d+)\.fc2\.", r"encoder.transformer.layers.\1.feed_forward.output_dense."),
    (r"^encoder\.layers\.(\d+)\.final_layer_norm\.", r"encoder.transformer.layers.\1.final_layer_norm."),
]


class Judge:
    def __init__(self) -> None:
        sd = torch.load(need(RAW / "singmos/pro.pth", "judge"), map_location="cpu", weights_only=True)
        self.head = [sd.pop(f"decoder.net.{i}.{k}") for i in (0, 3) for k in ("weight", "bias")]
        self.domain = sd.pop("domain_emb.weight")
        own = {}
        for k, v in sd.items():
            if re.search(r"mask_emb|quantizer|project_q|final_proj", k):
                continue
            for a, b in RENAME:
                k = re.sub(a, b, k)
            own[k] = v
        self.net = torchaudio.models.wav2vec2_large_lv60k().eval()
        self.net.load_state_dict(own)

    @torch.inference_mode()
    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Score of a 16 kHz clip, and the score per 20 ms."""
        w = torch.from_numpy(np.asarray(x, np.float32))[None]
        h, _ = self.net(F.layer_norm(w, w.shape))
        h = torch.cat((h, self.domain[1].expand(*h.shape[:2], -1)), -1)
        w0, b0, w1, b1 = self.head
        y = torch.tanh(F.linear(F.relu(F.linear(h, w0, b0)), w1, b1))[0, :, 0] * 2 + 3
        return float(y.mean()), y.numpy()


if __name__ == "__main__":
    files = given(__doc__, 1)
    torch.set_num_threads(8)
    j = Judge()
    for f in files:
        print(f"{j(load(f, 16000))[0]:.2f}  {f}", flush=True)

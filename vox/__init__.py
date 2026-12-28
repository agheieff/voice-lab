"""A singing voice learnt from recorded singers."""

import os

# On AMD cards PyTorch uses its fast attention only if told to. What torch.compile keeps on the disk does not say
# whether it was, so without a mark of its own a slow version compiled earlier would go on being used.
if os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1") == "1":
    os.environ.setdefault("TORCH_COMPILE_CACHE_KEY_TAG", "fast-attention")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "1")  # or a flood of harmless messages

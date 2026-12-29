"""Takes the singers out of the mixtures of vox.apart, on a rented card or any other: mix-NN.flac to voice-NN.flac.

    pip install audio-separator
    python separate.py FOLDER [--files 1] [--batch 4]

With the BS-RoFormer that viperx taught (it is fetched once, 0.6 GB, and compared by its hash). It takes the files in
their order, leaves out what is done, and waits for more until there is a file FOLDER/last.
"""

import argparse
import hashlib
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer

SR, CHUNK = 44100, 352800  # samples: eight seconds at a time
NAME = "model_bs_roformer_ep_317_sdr_12.9755"
FROM = {
    f"{NAME}.ckpt": ("https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/",
                     "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa"),
    f"{NAME}.yaml": ("https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/mdx_c_configs/",
                     "2bfdd16c656bd9519aba757cc4f8834b7ede675eb1e00ec4772d74ae1c41af7f")}


class Plain(yaml.SafeLoader):
    """Its description has tuples."""


Plain.add_constructor("tag:yaml.org,2002:python/tuple", lambda load, node: tuple(load.construct_sequence(node)))


def get(name: str, folder: Path) -> Path:
    path, (where, want) = folder / name, FROM[name]
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(where + name, part)
        part.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{path} is not the file that this program was tried with")
    return path


@torch.inference_mode()
def voice(net: torch.nn.Module, x: np.ndarray, batch: int, dev: str) -> np.ndarray:
    """(n, 2) -> (n,). Every moment is heard twice, in two chunks that lie half over each other."""
    hop, n = CHUNK // 2, len(x)
    window = torch.hann_window(CHUNK, periodic=True, device=dev) + 1e-4
    x = torch.from_numpy(np.pad(x.T, ((0, 0), (hop, hop + -n % hop)))).unfold(1, CHUNK, hop).transpose(0, 1)
    y, w = torch.zeros((len(x) + 1) * hop, device=dev), torch.zeros((len(x) + 1) * hop, device=dev)
    kind = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported(False) else torch.float16
    for i in range(0, len(x), batch):
        with torch.autocast(dev, kind, dev == "cuda"):
            out = net(x[i:i + batch].to(dev))
        for k, one in enumerate(out.float().reshape(len(out), 2, -1).mean(1), i):
            y[k * hop:k * hop + len(one)] += one * window[:len(one)]
            w[k * hop:k * hop + len(one)] += window[:len(one)]
    return (y / w)[hop:hop + n].cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--files", type=int, default=0, help="end after so many")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--models", type=Path, default=Path.home() / ".cache/separate")
    o = p.parse_args()
    o.models.mkdir(parents=True, exist_ok=True)
    net = BSRoformer(**yaml.load(get(f"{NAME}.yaml", o.models).read_text(), Plain)["model"])
    net.load_state_dict(torch.load(get(f"{NAME}.ckpt", o.models), map_location="cpu", weights_only=True))
    net.eval().to(o.device)
    done = 0
    while not o.files or done < o.files:
        last = (o.folder / "last").exists()
        todo = [(m, to) for m in sorted(o.folder.glob("mix-*.flac"))
                if not (to := m.with_name(m.name.replace("mix", "voice"))).exists()]
        if not todo:
            if last:
                break
            time.sleep(5)
            continue
        t, (mix, to) = time.time(), todo[0]
        x, sr = sf.read(mix, dtype="float32", always_2d=True)
        assert sr == SR and x.shape[1] == 2, mix
        part = to.with_suffix(".part")
        sf.write(part, voice(net, x, o.batch, o.device).clip(-1, 1), SR, format="FLAC", subtype="PCM_16")
        part.replace(to)
        done += 1
        print(f"{to.name} {len(x) / SR:.0f} s of sound in {time.time() - t:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

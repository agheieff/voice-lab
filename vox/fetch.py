"""Fetch what is not in this repository.

    python -m vox.fetch                          the models, the vocoder and the dictionaries: all that singing
                                                 needs (0.5 GB)
    python -m vox.fetch tracker                  RMVPE, to measure renders and to train (0.4 GB)
    python -m vox.fetch judge                    SingMOS-Pro, for vox.judge, vox.realness and vox.tune (1.3 GB)
    python -m vox.fetch resume                   the state from which the training of voice1 goes on (0.8 GB)
    python -m vox.fetch vocalset                 recordings of 20 classical singers (2.1 GB, 2.6 unpacked)
    python -m vox.fetch gtsinger [Italian ...]   recordings of 20 singers in nine languages, or some of them (42 GB)

Everything comes from its publisher under the publisher's terms, see MODELS.md. Files are compared with the
SHA-256 they had in December 2026; of GTSinger that is the lists of recordings, not each recording, and those
are asked for in the version of February 2025. What is there already is not fetched again.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .paths import DATA, RAW


@dataclass
class File:
    url: str
    to: str  # under data/
    sha: str
    holds: str = ""  # an archive is unpacked beside itself; this file is there afterwards


HERE = "https://github.com/agheieff/voice-lab/releases/download/s01"
OPENVPI = "https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02"
VOCODER = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
MFA = "https://raw.githubusercontent.com/MontrealCorpusTools/mfa-models/9cbc4c96af41b8a0acbd98eb75888839af9f1e17"
SINGMOS = "https://github.com/South-Twilight/SingMOS/releases/download/ckpt_v3"
GTSINGER = "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/4426c862beed558b7e1cb8a4dce7e8c0c83bb208"

GROUPS = {
    "": [
        File(f"{HERE}/voice1.pt", "models/voice1.pt",
             "314fcb3679c73ac5357ab643c601fee4a29c0d6a78ecd04e85660bf2f260bb7d"),
        File(f"{HERE}/perf1.pt", "models/perf1.pt",
             "c90cdf34dc648a2738389eb3eba6a899e704acbc412d46b5a37688fb0407d8b0"),
        File(f"{HERE}/time1.pt", "models/time1.pt",
             "add60dbf56ba79e6fa839bf49a01df91e803362dc737b80545ca916c49a1411a"),
        File(f"{HERE}/aligner.pt", "models/aligner.pt",
             "5abb6e423e738c0a434b5f3d25801cc6f5f278adc5d9084162d6633878ede21b"),
        File(f"{HERE}/diction.json", "models/diction.json",
             "2f1706895e95dff1ff5fb233e0955bc581cf985874316e7235b77806de2a422d"),
        File(f"{OPENVPI}/{VOCODER}.zip", "raw/vocoder/vocoder.zip",
             "9d98ba73727f2abb75172cf8249d75182237e8472fc3b6ed09c721ae8b0e83c6", f"{VOCODER}/model.ckpt"),
        File(f"{MFA}/dictionary/french/mfa/french_mfa.dict", "raw/lexicon/french_mfa.dict",
             "d065a976f5b33be134749d07789af2359f5e1d6404f9d58d1de33893500d9433"),
        File(f"{MFA}/dictionary/german/mfa/german_mfa.dict", "raw/lexicon/german_mfa.dict",
             "ec61b25d777b3b633c5c29c66fa16bd43d89cf86185f8df6b30acdce41392afc"),
        File(f"{MFA}/dictionary/english/us_arpa/english_us_arpa.dict", "raw/lexicon/english_us_arpa.dict",
             "46a65feb1bcb0c77a60ca4ff86be5d5889d352054e2985547f8c575e12ae10a9"),
        File(f"{MFA}/dictionary/spanish/spain_mfa/spanish_spain_mfa.dict", "raw/lexicon/spanish_spain_mfa.dict",
             "16d5bfc4eabcb96af142e9b369663072da36412ef5c6c7f7f3847e7b92d24668"),
        File(f"{MFA}/dictionary/russian/mfa/russian_mfa.dict", "raw/lexicon/russian_mfa.dict",
             "8e18a2cd32a7ea216681d6299c28f02872ca0b507ef4daee073b571e87372917"),
    ],
    "tracker": [
        File("https://github.com/yxlllc/RMVPE/releases/download/230917/rmvpe.zip", "raw/rmvpe/rmvpe.zip",
             "54ae40d9c066d998b94574f6ef0deea19ed1565bd655b3f0d9b1ad612fb5309c", "model.pt"),
    ],
    "judge": [
        File(f"{SINGMOS}/ft_wav2vec2_large_ll60k_mdf_p1_200epochs_all_192epochs.pth", "raw/singmos/pro.pth",
             "85be234135b95d0264269d5f5ce00a361ae8fbd5ed4e6551f13cc6ce3b198f6a"),
    ],
    "resume": [
        File(f"{HERE}/voice1.train.pt", "models/voice1.train.pt",
             "a4ed88182a57ec58997475f9ac4b02156970c809d1d2f5087e8b464a0d19ac48"),
    ],
    "vocalset": [
        File("https://zenodo.org/records/1442513/files/VocalSet11.zip?download=1", "raw/vocalset/VocalSet11.zip",
             "df3dbe37b3dd840dce4bf7a4d2545d36daf38abc63a368f0e2003764aa7fa124", "train_singers_technique.txt"),
    ],
}
LABELS = dict(
    Chinese="11a6ca849787ae8f45082607060905b46a673f7d20460dabd479c1642f2f926b",
    English="847b2f52aa3a464c2ec11ed2bc40dd4a54a4de778ea43736c3078c003d06ad6d",
    French="9b35562ea46132101a799ceca656c44a8082352d689be4ae51a620eca9ca755a",
    German="0d8f20bbc3c37579f8dbd66cda672003fcc8ec888c415590b6e9a56a669bd7c7",
    Italian="c7fdb4c2586144a7e5294d56b79b667621efcf30d053f0b041dd18bbdd398a98",
    Japanese="64db297f97281a90560e9b804dccdbc8cad38134c5ef7f3340173f3d6968e0f3",
    Korean="b36b34509d5e4430b687c72a062d564d60ecbbbf41db03213a739a534dce9aa6",
    Russian="d875fd7b86875b3b30394cddc111f16202660bd2f17b0424b3687fb951e6a5d4",
    Spanish="bf7d624ad74e86ec9a9c0aa7c06f6852ca4e2ffdf4ad3b8ed98e1e88b7af88ba")


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-client"}), timeout=60)


def get(f: File) -> None:
    out = DATA / f.to
    if (out.parent / f.holds if f.holds else out).exists():
        print(f"{f.to}: already there")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    part, digest, got, said = out.with_name(out.name + ".part"), hashlib.sha256(), 0, 0.0
    try:
        with _open(f.url) as r, open(part, "wb") as w:
            size = int(r.headers.get("Content-Length") or 0)
            while b := r.read(1 << 20):
                w.write(b), digest.update(b)
                got += len(b)
                if time.time() - said > 1:
                    said = time.time()
                    print(f"\r{f.to}: {got / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
    except OSError as e:
        raise SystemExit(f"\r{f.to}: {e}. From {f.url}") from None
    if got < size:
        raise SystemExit(f"\r{f.to}: broke off after {got / 1e6:.0f} of {size / 1e6:.0f} MB; run it again")
    if digest.hexdigest() != f.sha:
        part.unlink()
        raise SystemExit(f"\r{f.to}: not the file it was (SHA-256 {digest.hexdigest()}); thrown away. From {f.url}")
    part.replace(out)
    if f.holds:
        with zipfile.ZipFile(out) as z:
            z.extractall(out.parent, [n for n in z.namelist() if "__MACOSX" not in n and ".DS_Store" not in n])
        out.unlink()
    print(f"\r{f.to}: {got / 1e6:.1f} MB, checked          ")


def gtsinger(languages: list[str], threads: int = 32) -> None:
    """The labelled recordings one by one, slowing down when the server asks for it."""
    names = []
    for lang in languages or list(LABELS):
        to = f"raw/gtsinger/processed/{lang}/metadata.json"
        get(File(f"{GTSINGER}/processed/{lang}/metadata.json", to, LABELS[lang]))
        names += [x["wav_fn"].removesuffix(".wav") + ".wav" for x in json.loads((DATA / to).read_text("utf-8"))]
    names = [n for n in dict.fromkeys(names) if not (RAW / "gtsinger/wav" / n).exists()]
    lock, count, rest = threading.Lock(), dict(done=0, failed=0, bytes=0), [0.0]

    def one(name: str) -> None:
        out = RAW / "gtsinger/wav" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        for turn in range(12):
            time.sleep(max(0.0, rest[0] - time.time()))
            try:
                with _open(f"{GTSINGER}/{urllib.parse.quote(name)}") as r:
                    b = r.read()
                part = out.with_name(out.name + ".part")
                part.write_bytes(b)
                part.replace(out)
                with lock:
                    count["done"] += 1
                    count["bytes"] += len(b)
                return
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    rest[0] = max(rest[0], time.time() + float(e.headers.get("Retry-After") or 20))
                else:
                    time.sleep(2 + turn)
            except OSError:
                time.sleep(1 + turn)
        with lock:
            count["failed"] += 1

    with ThreadPoolExecutor(threads) as pool:
        jobs = [pool.submit(one, n) for n in names]
        while any(not j.done() for j in jobs):
            time.sleep(2)
            print(f"\rgtsinger: {count['done']} of {len(names)} recordings, {count['bytes'] / 1e9:.1f} GB", end="",
                  flush=True)
    print(f"\rgtsinger: {count['done']} recordings fetched, {count['failed']} failed"
          + ("; run it again for those" if count["failed"] else "") + "          ")


def main() -> None:
    group, *rest = sys.argv[1:] or [""]
    if group == "gtsinger" and set(rest) <= set(LABELS):
        return gtsinger(rest)
    if group not in GROUPS or rest:
        raise SystemExit(__doc__)
    for f in GROUPS[group]:
        get(f)


if __name__ == "__main__":
    main()

"""The sound of packed sets, made once more from the published recordings, byte for byte as vox.pack wrote it.

A set is up to 9 GB of sound and some MB of labels. A machine with a fast line needs only the labels: clips.json says
which recording every clip was, in which order they lie, and how loud each was, and with that its song.

    python -m vox.waves it de fr es en ru ja ko zh vs m4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

from .audio import HOP, load
from .pack import full, gains, level
from .paths import RAW, SETS

SHA256 = dict(
    it="5ef1175c7e96b17024d66a0e7ca0dfd17e71032feed63e14e3830ed0dc9449a4",
    de="a992580ec328510bcd8d990781b9d92449fe0904c93006bff6397afe6be0bc6f",
    fr="9a79fc345f7f36fd2f94e15733a223136131d5fb020a93258bdc2dbbcd044c96",
    es="588b3863eeb4f6ed30c5b766f9bab5a582c4546bfe439398cfa41d6828b91f23",
    en="b5efb03435a833523e72d80a223b936bec8670a691f618c27d2ddb04143cb1a4",
    ru="bcaf8dc456af4751d750010969dd3eba88a911acebc7a2492e2b58820fceb92c",
    ja="937fb6566b0672ed99cf04869f000c36baa3ec407d10c35514ac916d2d44b62a",
    ko="33560facd3982f49bd9ef4b157bdd9fa748a7880deea66f4077de18bbfd85d48",
    zh="c9c8470a5884e69f74aaa9e38f9dc04cea117a2492c5550641a0be53b9fe597a",
    vs="b7c65ea0e875d0d1750d2dc917ef409a444d34fcc4c134f5135343997fe74454",
    m4="84539678574a2dd33513cd78f7d7bfad766357e577a2e91f72a7ac8256e43463",
)
ONCE = {"it"}  # the first set that was packed: the sound was not yet rounded to int16 in between
LEFT = dict(es=[dict(singer="ES-Soprano-1", song="ES-Soprano-1/Mixed_Voice_and_Falsetto/ya es muy tarde", p95=x)
                for x in (-15.143072128295898, -14.74161148071289, -15.2188138961792, -16.725481033325195)]
            )  # clips that were measured with their song, but are not in the set


def recording(path: str) -> str:
    """Where it lies here: a set may come from another machine."""
    return next(str(RAW / k / path.split(f"/{k}/", 1)[1]) for k in ("gtsinger", "vocalset", "m4singer")
                if f"/{k}/" in path)


def clip(job: tuple[str, int, float, bool]) -> bytes:
    path, n, gain, once = job
    x = load(path)[: n * HOP]
    y, g = level(*full(x), gain)
    return ((x * g if once else y) * 32767).round().astype("<i2").tobytes()


def make(name: str, ex: ProcessPoolExecutor) -> None:
    t, out = time.time(), SETS / name / "wave.i16"
    clips = json.loads((SETS / name / "clips.json").read_text("utf-8"))
    gain, sha, part = gains(clips + LEFT.get(name, [])), hashlib.sha256(), out.with_suffix(".part")
    jobs = [(recording(c["wav"]), c["n"], gain[c["singer"], c["song"]], name in ONCE) for c in clips]
    with open(part, "wb") as f:
        for i in range(0, len(jobs), 2000):  # not more at once than fits into memory
            for x in ex.map(clip, jobs[i:i + 2000], chunksize=8):
                f.write(x)
                sha.update(x)
    if sha.hexdigest() != SHA256[name]:
        raise SystemExit(f"{part} is not what vox.pack made: {sha.hexdigest()}")
    part.replace(out)
    print(f"{name}: {len(clips)} clips, the same as vox.pack made, {time.time() - t:.0f} s", flush=True)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("sets", nargs="+", choices=list(SHA256))
    a.add_argument("--workers", type=int, default=os.cpu_count())
    o = a.parse_args()
    with ProcessPoolExecutor(o.workers) as ex:
        for name in o.sets:
            if (SETS / name / "wave.i16").exists():
                print(f"{name}: is there")
            else:
                make(name, ex)


if __name__ == "__main__":
    main()

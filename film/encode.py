"""Pictures to H.264, sounds to one track, both to an MP4.

Every stretch of the film is encoded by itself, always with the same settings, and joined without encoding again.
"""

from __future__ import annotations

import multiprocessing as mp
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from pen import Planes
from roll import Look

RATE = 48000
KEY = 4  # seconds from one key picture to the next
CHUNK = 4  # key pictures that one process encodes in one go
# Four pictures to refer to: one of them mostly stands at the same place between two pixels. That does more for a
# rolling score than all the searching of the slower presets.
X264 = ["-c:v", "libx264", "-profile:v", "high", "-preset", "superfast", "-crf", "18", "-threads", "1", "-bf", "0",
        "-x264-params", "ref=4:open-gop=0:scenecut=0:colorprim=bt709:transfer=bt709:colormatrix=bt709"]


def encode(picture: Callable[[int], Planes], count: int, out: Path, look: Look, workers: int) -> None:
    """Pictures 0 to count, several stretches at a time, into one stream of H.264."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not installed here")
    size = KEY * look.fps * min(CHUNK, max(1, count // (3 * workers * KEY * look.fps)))
    chunks = [(a, min(a + size, count)) for a in range(0, count, size)]
    out.parent.mkdir(parents=True, exist_ok=True)
    fork = mp.get_context("fork")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.stem}-") as place:
        following, failed = fork.Value("i", 0), fork.Value("i", 0)

        def work() -> None:
            while not failed.value:
                with following.get_lock():
                    k = following.value
                    following.value += 1
                if k >= len(chunks):
                    return
                try:
                    stretch(picture, *chunks[k], Path(place) / f"{k:05}.h264", look)
                except BaseException:
                    failed.value = 1
                    raise

        crew = [fork.Process(target=work) for _ in range(min(workers, len(chunks)))]
        for p in crew:
            p.start()
        for p in crew:
            p.join()
        if failed.value or any(p.exitcode for p in crew):
            raise SystemExit(f"{out.name}: encoding failed")
        whole = Path(place) / "whole"
        with whole.open("wb") as f:
            for k in range(len(chunks)):
                f.write((Path(place) / f"{k:05}.h264").read_bytes())
        whole.replace(out)


def stretch(picture: Callable[[int], Planes], first: int, last: int, out: Path, look: Look) -> None:
    gop = KEY * look.fps
    command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{look.width}x{look.height}",
               "-r", str(look.fps), "-i", "-", *X264, "-g", str(gop), "-keyint_min", str(gop), "-pix_fmt", "yuv420p",
               "-color_range", "tv", "-f", "h264", "-y", str(out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as p:
        for n in range(first, last):
            picture(n).write(p.stdin)
    if p.returncode:
        raise SystemExit(f"ffmpeg stopped with {p.returncode}")


def sound(path: Path) -> np.ndarray:
    """Two channels at 48 kHz."""
    y, rate = sf.read(path, dtype="float32", always_2d=True)
    y = np.repeat(y, 2, 1) if y.shape[1] == 1 else y[:, :2]
    return y if rate == RATE else soxr.resample(y, rate, RATE, quality="VHQ")


def audible(y: np.ndarray, floor: float = -60.0) -> float:
    """Second at which a sound has died away."""
    step = RATE // 20
    n = len(y) // step
    level = np.sqrt((y[:n * step] ** 2).reshape(n, -1).mean(1))
    loud = np.flatnonzero(level > 10 ** (floor / 20))
    return (int(loud[-1]) + 1) * step / RATE if len(loud) else 0.0


def join(streams: list[Path], track: np.ndarray, chapters: list[tuple[float, float, str]], name: str, out: Path,
         look: Look) -> None:
    """Pictures as they are, sound as AAC, chapters, the index at the beginning."""
    if len({header(s) for s in streams}) > 1:
        raise SystemExit("the stretches of the film were not encoded alike")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.stem}-") as place:
        wav, about, made = Path(place) / "sound.wav", Path(place) / "about", Path(place) / "film.mp4"
        sf.write(wav, track, RATE, "PCM_24")
        about.write_text(";FFMETADATA1\n" + (f"title={escaped(name)}\n" if name else "") + "".join(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(a * 1000)}\nEND={round(b * 1000)}\ntitle={escaped(text)}\n"
            for a, b, text in chapters), "utf-8")
        command = ["ffmpeg", "-v", "error", "-f", "h264", "-framerate", str(look.fps), "-i", "-", "-i", str(wav),
                   "-i", str(about), "-map", "0:v", "-map", "1:a", "-map_metadata", "2", "-map_chapters", "2",
                   "-c:v", "copy",
                   "-bsf:v", "setts=ts=N/FRAME_RATE/TB:duration=1/FRAME_RATE/TB".replace("FRAME_RATE", str(look.fps)),
                   "-c:a", "aac", "-b:a", "320k", "-video_track_timescale", "90000", "-movflags", "+faststart",
                   "-y", str(made)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as p:
            for s in streams:
                with s.open("rb") as f:
                    while block := f.read(1 << 22):
                        p.stdin.write(block)
        if p.returncode:
            raise SystemExit(f"ffmpeg stopped with {p.returncode}")
        made.replace(out)


def header(stream: Path) -> bytes:
    """What the encoder says of itself before the first picture: size, profile, colours."""
    with stream.open("rb") as f:
        start = f.read(4096)
    units = start.replace(b"\0\0\0\1", b"\0\0\1").split(b"\0\0\1")
    return b"|".join(u for u in units if u and u[0] & 31 in (7, 8))


def escaped(text: str) -> str:
    return "".join("\\" + c if c in "=;#\\\n" else c for c in text)

"""Looks at a finished film as a player would, and compares it with the clocks and sounds it was made from.

When a note is to light up it reads in the clock by itself; it asks the drawing only where the note is.
"""

from __future__ import annotations

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import encode
from card import clock
from pen import yuv
from roll import Look, Roll

SAMPLES = 16  # notes looked at in every piece
SMALL = 480, 270  # the size at which every picture is looked at


def verify(film: Path) -> None:
    if not (told := film.with_suffix(".plan.json")).exists():
        raise SystemExit(f"{told.name}, which film.py writes beside every film, is missing")
    plan = json.loads(told.read_text("utf-8"))
    look = Look(width=plan["height"] * 16 // 9, height=plan["height"], fps=plan["fps"])
    bad = [*container(film, look, plan["parts"]), *watched(film, look, plan["parts"])]
    for p in plan["parts"]:
        if p["kind"] == "piece":
            bad += [*lights(film, look, p), *listened(film, look, p)]
    print("\n".join(f"WRONG: {b}" for b in bad) or "nothing wrong")
    if bad:
        raise SystemExit(1)


def container(film: Path, look: Look, parts: list[dict]) -> list[str]:
    """Codecs, sizes, lengths, chapters, key pictures, the place of the index."""
    told = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_format", "-show_chapters", "-of", "json",
                          str(film)))
    video, audio = (next(s for s in told["streams"] if s["codec_type"] == k) for k in ("video", "audio"))
    count = sum(p["count"] for p in parts)
    want = {"profile": "High", "pix_fmt": "yuv420p", "width": look.width, "height": look.height,
            "nb_frames": str(count), "r_frame_rate": f"{look.fps}/1", "color_space": "bt709"}
    bad = [f"video {k} is {video.get(k)}, not {v}" for k, v in want.items() if video.get(k) != v]
    if audio["codec_name"] != "aac" or audio["sample_rate"] != "48000" or audio["channels"] != 2:
        bad.append(f"audio is {audio['codec_name']} {audio['sample_rate']} {audio['channels']}")
    lengths = float(video["duration"]), float(audio["duration"])
    if max(abs(x - count / look.fps) for x in lengths) > 0.03:
        bad.append(f"picture {lengths[0]:.3f} s, sound {lengths[1]:.3f} s, planned {count / look.fps:.3f} s")
    keys = run("ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time,flags",
               "-of", "csv=p=0", str(film))
    times = [float(row.split(",")[0]) for row in keys.splitlines() if ",K" in row]
    apart = max(np.diff([*times, lengths[0]]), default=0.0)
    if apart > 5:
        bad.append(f"{apart:.1f} s without a key picture")
    with film.open("rb") as f:
        head = f.read(64)
    if b"moov" not in head:
        bad.append("the index is not at the beginning")
    print(f"{film.name}: {clock(lengths[0])}, {video['width']} x {video['height']}, {look.fps} pictures a second, "
          f"{int(video['bit_rate']) / 1e6:.1f} + {int(audio['bit_rate']) / 1e6:.2f} Mbit/s, "
          f"picture and sound differ by {(lengths[0] - lengths[1]) * 1000:+.0f} ms, "
          f"key pictures at most {apart:.1f} s apart, {len(told['chapters'])} chapters")
    return bad


def watched(film: Path, look: Look, parts: list[dict]) -> list[str]:
    """Every picture, small: is one black, does the score ever stand still?"""
    w, h = SMALL
    command = ["ffmpeg", "-v", "error", "-threads", "3", "-i", str(film), "-an",
               "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"]
    light, moved, before = [], [], None
    with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=1 << 22) as p:
        while len(block := p.stdout.read(w * h)) == w * h:
            a = np.frombuffer(block, np.uint8).reshape(h, w).astype(np.int16)
            light.append(float(a.mean()))
            moved.append(1.0 if before is None else float(np.abs(a - before).mean()))
            before = a
    light, moved = np.array(light), np.array(moved)
    bad = []
    if (dark := np.flatnonzero(light < 100)).size:
        bad.append(f"{dark.size} dark pictures, the first at {clock(dark[0] / look.fps)}")
    for p in parts:
        if p["kind"] != "piece":
            continue
        last = json.loads(Path(p["clock"]).read_text())["clock"][-1][1]  # there it comes to rest
        a, b = p["first"] + max(0, p["zero"]), p["first"] + min(p["count"], p["zero"] + int(last * look.fps))
        still = moved[a:b] < 0.02
        edges = np.flatnonzero(np.diff(np.r_[False, still, False].astype(int)))
        runs = [(x, y) for x, y in zip(edges[::2], edges[1::2], strict=True)]
        x, y = max(runs, key=lambda r: r[1] - r[0], default=(0, 0))
        if (y - x) / look.fps > 0.25:
            long, since = (y - x) / look.fps, clock((a + x) / look.fps)
            bad.append(f"{p['name']}: the score stands still for {long:.2f} s from {since}")
        if y - x:
            print(f"{p['name']}: {int(still.sum())} pictures like the one before, at most {y - x} in a row, "
                  f"at {clock((a + x) / look.fps)}")
    print(f"looked at {len(light)} pictures; darkest {light.min():.0f}, lightest {light.max():.0f} of 255")
    return bad


def lights(film: Path, look: Look, part: dict) -> list[str]:
    """Notes, evenly spread: when does the head turn red in the film, and where is it then?"""
    times = json.loads(Path(part["clock"]).read_text())
    roll = Roll(Path(part["score"]), look, part["about"], times, part["length"])
    rate, zero = look.fps, (part["first"] + part["zero"]) / look.fps
    since, to = -part["zero"] / rate + 1.0, (part["count"] - part["zero"]) / rate - 1.0
    begins = due(times, roll)
    notes = [n for n in roll.score.notes.values() if since < begins.get(n.id, -1e9) < to]
    if not notes:
        return [f"{part['name']}: no notes to look at"]
    chosen = [notes[i] for i in np.unique(np.linspace(0, len(notes) - 1, SAMPLES).astype(int))]
    late, beside, red = [], [], yuv(look.lit)[2] - 128
    firsts = [round((zero + begins[n.id]) * rate) - 6 for n in chosen]
    with ThreadPoolExecutor(3) as crew:
        films = list(crew.map(lambda first: decoded(film, look, first, 14), firsts))
    for n, first, pictures in zip(chosen, firsts, films, strict=True):
        begin, shares = begins[n.id], []
        for k, (_, _, v) in enumerate(pictures):
            x, y, wide, high = head(roll, n.id, (first + k + 0.5) / rate - zero)
            wide, high = 0.6 * wide, 0.7 * high  # the heart of the head: the line of the note before only grazes that
            top, left = round((y - high / 2) / 2), max(0, round((x - wide / 2) / 2))
            area = v[top:round((y + high / 2) / 2) + 1, left:round((x + wide / 2) / 2) + 1]
            shares.append(float((area.astype(float) - 128).mean() / red) if area.size else 0.0)
        k = next((k for k, s in enumerate(shares) if s > 0.5 * max(shares)), 0)
        if k and max(shares) > 0.4:
            late.append((first + k) / rate - zero - begin)
            beside.append(head(roll, n.id, begin)[0] - roll.fixed)
    if len(late) < len(chosen) / 3:
        return [f"{part['name']}: only {len(late)} of {len(chosen)} notes could be followed"]
    ms = np.array(late) * 1000
    print(f"{part['name']}: {len(late)} of {len(chosen)} notes seen to light up {ms.mean():+.0f} ms after their second "
          f"({ms.min():+.0f} to {ms.max():+.0f}; a picture lasts {1000 / rate:.0f}); their heads then stood "
          f"{np.mean(beside):+.0f} pixels beside the fixed place ({min(beside):+.0f} to {max(beside):+.0f})")
    worst = ms[np.argmax(np.abs(ms))]
    return [f"{part['name']}: a note lights up {worst:+.0f} ms beside its second"] if abs(worst) > 40 else []


def due(times: dict, roll: Roll) -> dict[str, float]:
    """At which second of the piece every note begins, from the clock alone."""
    points, sung = times["clock"], times.get("sung", {})
    starts = {(who, round(q * 48)): begin for who, rows in sung.items() for q, begin, _ in reversed(rows)}
    out = {}
    for n in roll.score.notes.values():
        if n.rest or n.grace or n.before:
            continue
        if who := {roll.score.ids[n.part], roll.score.parts[n.part]} & set(sung):
            if (begin := starts.get((who.pop(), round(n.q * 48)))) is not None:
                out[n.id] = begin
            continue
        k = max(i for i, (q, _) in enumerate(points) if q <= n.q + 1e-6)
        q0, s0 = points[k]
        q1, s1 = points[min(k + 1, len(points) - 1)]
        out[n.id] = s0 + (s1 - s0) * (float(n.q) - q0) / (q1 - q0) if q1 > q0 else s0
    return out


def head(roll: Roll, note: str, t: float) -> tuple[float, float, float, float]:
    """Middle, width and height of a note's head in the picture."""
    sign = next(s for s in roll.owned()[note] if s.kind == "head")
    b = sign.path.getBounds()
    return ((b.left() + b.right()) / 2 * roll.scale - roll.at(t),
            roll.mids[sign.staff] + (b.top() + b.bottom()) / 2 * roll.scale,
            b.width() * roll.scale, b.height() * roll.scale)


def decoded(film: Path, look: Look, first: int, count: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Some pictures as a player shows them after a jump."""
    raw = run("ffmpeg", "-v", "error", "-ss", f"{(first - 0.25) / look.fps:.6f}", "-i", str(film),
              "-frames:v", str(count), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-", text=False)
    w, h = look.width, look.height
    size, out = w * h * 3 // 2, []
    for k in range(len(raw) // size):
        a = np.frombuffer(raw, np.uint8, size, k * size)
        y, u, v = np.split(a, [w * h, w * h * 5 // 4])
        out.append((y.reshape(h, w), u.reshape(h // 2, w // 2), v.reshape(h // 2, w // 2)))
    return out


def listened(film: Path, look: Look, part: dict) -> list[str]:
    """Is the sound of the film where the piece's own sound is?"""
    own, rate = encode.sound(Path(part["sound"])).mean(1), encode.RATE
    zero = (part["first"] + part["zero"]) / look.fps
    a = max(0.0, -part["zero"] / look.fps) + 0.6
    b = min(len(own) / rate, (part["count"] - part["zero"]) / look.fps) - 0.6
    long, found = min(4.0, b - a), []
    if long < 1:
        print(f"{part['name']}: too short to compare its sound")
        return []
    for s in np.linspace(a, b - long, 3):
        mine = own[int(s * rate):int((s + long) * rate)]
        if np.sqrt((mine**2).mean()) < 1e-3:
            continue
        raw = run("ffmpeg", "-v", "error", "-ss", f"{zero + int(s * rate) / rate - 0.5:.6f}", "-i", str(film),
                  "-t", f"{long + 1}", "-vn", "-ac", "2", "-ar", str(rate), "-f", "f32le", "-", text=False)
        film_sound = np.frombuffer(raw, np.float32).reshape(-1, 2).mean(1)
        n = 1 << int(np.ceil(np.log2(len(film_sound) + len(mine))))
        c = np.fft.irfft(np.fft.rfft(film_sound, n) * np.conj(np.fft.rfft(mine, n)))
        k = int(np.argmax(c[:rate]))
        alike = c[k] / np.sqrt((mine**2).sum() * (film_sound[k:k + len(mine)] ** 2).sum())
        found.append((k / rate - 0.5, alike))
    if not found:
        return [f"{part['name']}: silent where it was listened to"]
    ms = [1000 * f[0] for f in found]
    alike, worst = min(f[1] for f in found), max(ms, key=abs)
    print(f"{part['name']}: the sound stands {min(ms):+.1f} to {max(ms):+.1f} ms beside its own, alike to {alike:.4f}")
    return [f"{part['name']}: sound {worst:+.1f} ms beside its own"] if abs(worst) > 5 or alike < 0.98 else []


def run(*command: str, text: bool = True):
    done = subprocess.run(command, capture_output=True, check=False)
    if done.returncode:
        raise SystemExit(f"{command[0]}: {re.sub(r'\s+', ' ', done.stderr.decode())[:500]}")
    return done.stdout.decode() if text else done.stdout

"""One program at a time on the graphics card.

Several programs that compute on an AMD card at once can hang its driver and take the whole machine with
it. So every tool here waits for a lock before it touches the card, whatever the card is. With ROCm it also
waits for compute programs of others, and training pauses for them and for games started from Steam.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from .paths import DATA

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

_held = None


def _line(pid: int) -> set[int]:
    """A process and its ancestors."""
    out: set[int] = set()
    while pid > 1 and pid not in out:
        out.add(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            break
    return out


def _name(pid: int) -> str:
    try:
        return f"{pid} " + Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()[:120]
    except OSError:
        return f"{pid} (gone)"


def _computes(entry: Path) -> bool:
    """Has queues or memory on the card. Merely loading torch opens the driver without either."""
    try:
        return any((entry / "queues").iterdir()) or any(int(v.read_text()) for v in entry.glob("vram_*"))
    except (OSError, ValueError):
        return False


def others() -> list[int]:
    """Other people's processes that compute on an AMD card. The helpers that torch.compile starts are ours."""
    root = Path("/sys/class/kfd/kfd/proc")
    me = os.getpid()
    pids = [int(p.name) for p in root.iterdir() if p.name.isdigit() and _computes(p)] if root.exists() else []
    return sorted(p for p in pids if Path(f"/proc/{p}").exists() and me not in _line(p) and p not in _line(me))


def playing() -> bool:
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if b"SteamLaunch\0AppId=" in p.read_bytes():
                return True
        except OSError:
            pass
    return False


def claim() -> None:
    """Take the card for this process; wait until it is free. Call before touching the card."""
    global _held
    if fcntl:
        DATA.mkdir(parents=True, exist_ok=True)
        _held = open(DATA / "gpu.lock", "w")
        fcntl.flock(_held, fcntl.LOCK_EX)
    told = False
    while (o := others()) or playing():
        if not told:
            print("waiting for the graphics card, in use by", o or "a game", flush=True)
            told = True
        time.sleep(10)


def wait() -> float:
    """Between steps: stand still while somebody else needs the card. Gives the seconds waited."""
    t, who = time.time(), ""
    while (o := others()) or playing():
        if not who:
            who = ", ".join(_name(p) for p in o) or "a game"
            print(f"paused for {who}", flush=True)
        time.sleep(10)
    if who:
        print(f"resumed after {time.time() - t:.0f} s", flush=True)
    return time.time() - t

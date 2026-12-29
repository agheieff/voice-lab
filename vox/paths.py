"""Where everything lives that is not code: the folder data/ of this repository, or the one $VOX_DATA names. And what
the commands say when a file is not what it should be."""

import argparse
import functools
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

DATA = Path(os.environ.get("VOX_DATA") or Path(__file__).resolve().parents[1] / "data")
MODELS = DATA / "models"  # trained here
RAW = DATA / "raw"  # published by others: vocoder, dictionaries, recordings
SETS = DATA / "sets"  # recordings packed for training


def need(path: Path, group: str = "") -> Path:
    """The same path, or an error that says how to get the file. group: what to ask vox.fetch for."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; get it with: python -m vox.fetch {group}".rstrip())
    return path


def new(*ends: str) -> Callable[[str], Path]:
    """For argparse, a file that will be written. A recording that was named in its place is not written over, and a
    wrong ending is seen before the singing and not after it."""
    def file(name: str) -> Path:
        if Path(name).suffix.lower() not in ends:
            raise argparse.ArgumentTypeError(f"{name} will be written, so it has to end in {' or '.join(ends)}")
        return Path(name)
    return file


def fresh(folder: Path, *names: str) -> None:
    """An error if such files are there already: what comes after would take them for those of this run."""
    if old := sorted(f for k in names for f in folder.glob(k)):
        raise ValueError(f"{old[0]} is from an earlier run; take a new folder, or empty this one")


def table(path: str | Path) -> dict:
    """The dictionary in a JSON file, or which file is wrong and where."""
    try:
        d = json.loads(Path(path).read_text("utf-8"))
    except ValueError as e:
        raise ValueError(f"{path} is not JSON: {e}") from None
    if not isinstance(d, dict):
        raise ValueError(f"{path} has to begin with {{")
    return d


def given(about: str | None, least: int = 0) -> list[str]:
    """For a command without options: what stands behind it. Asked for --help, or given fewer words than it needs, it
    says what it is and does nothing."""
    words = sys.argv[1:]
    if {"-h", "--help"} & set(words):
        print(about)
        raise SystemExit
    if len(words) < least:
        raise SystemExit(about)
    return words


def plainly(run: Callable[[], None]) -> Callable[[], None]:
    """For commands: what is wrong with a file, a word or a number is said in a line, without a traceback."""
    @functools.wraps(run)
    def main() -> None:
        try:
            run()
        except (KeyError, ValueError) as e:
            raise SystemExit(e.args[0] if e.args else repr(e)) from None
        except OSError as e:
            raise SystemExit(str(e)) from None
    return main

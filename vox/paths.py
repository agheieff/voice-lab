"""Where everything lives that is not code: the folder data/ of this repository, or the one $VOX_DATA names."""

import os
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

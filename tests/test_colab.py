"""The scripts for a rented machine, without one: ssh works in a folder of the test, colab only notes the call."""

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
STANDS_FOR = {
    "colab": 'echo "$@" >> "$TMP/colab"',
    # ssh -F CONFIG NAME COMMAND. What $BREAK is a part of loses the line after 10 bytes, the first time
    "ssh": '''said=${*:4}
[ -z "$DEAD" ] || exit 255
if [ -n "$BREAK" ] && [[ $said == *"$BREAK"* ]] && [ ! -e "$TMP/broken" ]; then
  touch "$TMP/broken"; head -c 10 | bash -c "${said//\\/content/$TMP/machine}" | head -c 10; exit 255
fi
bash -c "${said//\\/content/$TMP/machine}"''',
    "sleep": '''echo "$1" >> "$TMP/slept"
[ "$1" != 900 ] || [ "$(grep -c 900 "$TMP/slept")" -lt 2 ] || kill "$PPID"''',  # the second time home is to rest
    "python3": '''echo "$*" >> "$TMP/python"
[[ $* != *"$BAD"* ]] || [ -z "$BAD" ]''',
}


@pytest.fixture
def run(tmp_path: Path):
    """What tpu.sh needs at home, a way to call it, and the folder in which all happens."""
    for name, does in STANDS_FOR.items():
        file = tmp_path / "bin" / name
        file.parent.mkdir(exist_ok=True)
        file.write_text(f"#!/bin/bash\n{does}\n")
        file.chmod(0o755)
    for name in ("models/voice2.pt", "models/reader.pt", "sets/it/clips.json", "sets/it/ph.bin", "sets/de/clips.json",
                 "sets/de/ph.bin", "sets/it/wave.i16", "sets/de/wave.i16"):
        (tmp_path / "data" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "data" / name).write_text(f"what is in {name}\n")
    for name in ("own", "machine/data/sets/it", "machine/data/sets/de", "machine/data/models", "machine/logs"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "own/key").touch()

    def call(*args: str, script: Path = REPO / "colab/tpu.sh", **env: str) -> subprocess.CompletedProcess:
        env = dict(PATH=f"{tmp_path}/bin:{os.environ['PATH']}", TMP=str(tmp_path), HOME=str(tmp_path), BREAK="",
                   DEAD="", BAD="", VOX_DATA=str(tmp_path / "data"), VOX_COLAB=str(tmp_path / "own")) | env
        return subprocess.run(["bash", str(script), *args], env=env, text=True, timeout=60, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    call.at = tmp_path
    return call


@pytest.mark.parametrize("name", ["models/reader.pt", "models/mine.train.pt", "sets/de/clips.json", "sets/de/ph.bin"])
def test_no_machine_is_paid_for_when_a_file_is_missing(run, name: str) -> None:
    (run.at / "data" / name).unlink(missing_ok=True)
    out = run("up", "box", "V6E1", "it", "de", START="mine.train" if "mine" in name else "")
    assert out.returncode and "is missing" in out.stdout and Path(name).parts[-2] in out.stdout
    assert not (run.at / "colab").exists()


def test_whoever_pays_for_a_machine_is_told(run) -> None:
    out = run("up", "box", "V6E1", "it", DEAD="1")
    assert out.returncode and "colab/tpu.sh down box" in out.stdout
    out = run("up", "box", "V6E1", "it")
    assert not out.returncode and "colab/tpu.sh down box" not in out.stdout
    for name in ("models/reader.pt", "sets/it/clips.json", "sets/it/ph.bin"):
        assert (run.at / "machine/data" / name).read_bytes() == (run.at / "data" / name).read_bytes()


def test_sound_that_arrives_damaged_is_not_taken(run) -> None:
    out = run("waves", "box", "it", "de", BREAK="sets/it/wave.sent")
    assert out.returncode and "it arrived damaged" in out.stdout and "de is there" in out.stdout
    assert not (run.at / "machine/data/sets/it/wave.i16").exists()
    out = run("waves", "box", "it", "de")
    assert not out.returncode and "damaged" not in out.stdout
    for name in ("sets/it/wave.i16", "sets/de/wave.i16"):
        assert (run.at / "machine/data" / name).read_bytes() == (run.at / "data" / name).read_bytes()


def test_a_broken_line_does_not_end_the_bringing_home(run) -> None:
    for name in ("mine.pt", "mine.train.pt"):
        (run.at / "machine/data/models" / name).write_text(f"many weights of {name}\n")
    run("home", "box", "mine", BREAK="cat /content/snap/mine.train.pt")
    assert (run.at / "slept").read_text().split() == ["900", "900"] and (run.at / "broken").exists()
    for name in ("mine.pt", "mine.train.pt"):
        assert (run.at / "data/models" / name).read_text() == f"many weights of {name}\n"


def test_it_is_not_ready_when_a_set_is_missing(run) -> None:
    script = run.at / "setup.sh"
    (run.at / "machine/voice").mkdir()
    script.write_text((REPO / "colab/setup.sh").read_text().replace("/content", str(run.at / "machine")))
    out = run("it", "de", "fr", script=script, BAD="vox.waves de")
    assert out.returncode and "ready" not in out.stdout.splitlines() and "in vain: de." in out.stdout
    assert "vox.waves fr" in (run.at / "python").read_text()  # what can be made is made
    out = run("it", "fr", script=script)
    assert not out.returncode and out.stdout.splitlines()[-1] == "ready"


def test_the_sums_are_those_of_the_files(run) -> None:
    """The stand-in for ssh does carry out what it is told, or nothing above would mean much."""
    assert not run("waves", "box", "it").returncode
    got = subprocess.run(["sha256sum", run.at / "machine/data/sets/it/wave.i16"], capture_output=True, text=True).stdout
    assert got.split()[0] == hashlib.sha256((run.at / "data/sets/it/wave.i16").read_bytes()).hexdigest()

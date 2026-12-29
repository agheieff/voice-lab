"""A few rooms of the tests' own: the bank of vox.wear takes a minute to make and belongs into data/."""

from importlib.util import find_spec

import pytest


@pytest.fixture(autouse=True, scope="session")
def rooms(tmp_path_factory: pytest.TempPathFactory) -> None:
    if find_spec("torch"):  # the tests of the film run without it
        from vox import wear
        wear.ROOMS, wear.MANY = tmp_path_factory.mktemp("rooms") / "rooms.npy", 40

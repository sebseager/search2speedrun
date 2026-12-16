import os
from pathlib import Path

import pytest

from sml import emu as E
from sml import scorer as S

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).resolve().parents[1]
# Level start states built from your ROM (tools/build_states.py); SML_STATES overrides the folder.
STATES = Path(os.environ.get("SML_STATES", REPO / "states"))


def _rom_or_none():
    try:
        rom = E.find_rom()
    except FileNotFoundError:
        return None
    return rom if rom.is_file() else None


ROM = _rom_or_none()
requires_rom = pytest.mark.skipif(ROM is None, reason="Super Mario Land ROM not found (set SML_ROM)")


@pytest.fixture(scope="session")
def emu():
    if ROM is None:
        pytest.skip("Super Mario Land ROM not found (set SML_ROM)")
    e = E.Emu(ROM)
    yield e
    e.close()


@pytest.fixture(scope="session")
def first_clear():
    return S.load_trace(DATA / "first_clear.json")


@pytest.fixture(scope="session")
def upper_door():
    return S.load_trace(DATA / "upper_door.json")

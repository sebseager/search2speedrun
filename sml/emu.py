"""Thin, deterministic wrapper around PyBoy for Super Mario Land.

No memory is ever written. The start state S0 is reached from power-on by a fixed boot
macro (wait for the title menu, press Start once), so every run is one input sequence
from power-on. RAM addresses come from the kaspermeerts/supermarioland disassembly.
"""
from __future__ import annotations

import hashlib
import io
import os
import warnings
from pathlib import Path

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from pyboy import PyBoy

# Button bit masks. A trace is a sequence of these masks, one per frame.
A, B, SELECT, START, RIGHT, LEFT, UP, DOWN = (1 << i for i in range(8))
BUTTON_NAMES = ("a", "b", "select", "start", "right", "left", "up", "down")

# Known-good ROM dumps (SHA-1). Rev 0 is "Super Mario Land (World)"; Rev A is "(World) (Rev 1)".
ROM_SHA1 = {
    "3a4ddb39b234a67ffb361ee7abc3d23e0a8b1c89": "v1.0",
    "418203621b887caa090215d97e3f509b79affd3e": "v1.1",
}

# RAM addresses.
GAME_STATE = 0xFFB3  # hGameState
WORLD_LEVEL = 0xFFB4  # hWorldAndLevel, $11 = 1-1
SCROLL_X = 0xFFA4  # hScrollX
LEVEL_BLOCK = 0xC0AB  # 16-pixel column index of the screen's left edge
MARIO_Y = 0xC201  # on-screen Y
MARIO_X = 0xC202  # on-screen X
TIMER_SUB = 0xDA00  # frames left in the current timer unit (40 per unit)
TIMER_LO = 0xDA01  # BCD tens and ones
TIMER_HI = 0xDA02  # BCD hundreds
LIVES = 0xDA15  # BCD

# hGameState values.
ST_PLAY = 0x00
ST_DEATH = (0x01, 0x03, 0x04)
ST_GOAL = 0x07  # "End of level gate, music": set on the frame Mario touches the goal door
ST_TITLE = 0x0F
ST_GAME_OVER = (0x39, 0x3A)
ST_TIME_UP = (0x3B, 0x3C)

LEVEL_1_1 = 0x11
LEVEL_1_2 = 0x12


def next_level(lv: int) -> int:
    """hWorldAndLevel after `lv` (world in the high nibble, levels 1 to 3)."""
    return lv + 1 if lv & 0xF < 3 else (lv & 0xF0) + 0x11

# Frames to idle on the title menu before pressing Start. 3 matches PyBoy's own
# game wrapper (`start_game`).
TITLE_WAIT = 3


def find_rom() -> Path:
    """Locate the ROM: $SML_ROM, else the first *.gb in the repository's `roms/` folder."""
    env = os.environ.get("SML_ROM")
    if env:
        return Path(env)
    roms = Path(__file__).resolve().parents[1] / "roms"
    for p in sorted(roms.glob("*.gb")):
        return p
    raise FileNotFoundError("Super Mario Land ROM not found: set SML_ROM or put the ROM in roms/")


def _bcd(b: int) -> int:
    return (b >> 4) * 10 + (b & 0xF)


class Emu:
    """One PyBoy instance positioned at S0, the first gameplay frame of 1-1."""

    def __init__(self, rom: str | os.PathLike | None = None, title_wait: int = TITLE_WAIT):
        rom = Path(rom) if rom else find_rom()
        sha1 = hashlib.sha1(rom.read_bytes()).hexdigest()
        if sha1 not in ROM_SHA1:
            raise ValueError(f"Unknown ROM (SHA-1 {sha1}); expected one of {list(ROM_SHA1)}")
        self.rom_sha1 = sha1
        self.rom_version = ROM_SHA1[sha1]
        self.pb = PyBoy(str(rom), window="null", sound_emulated=False, log_level="ERROR")
        self.pb.set_emulation_speed(0)
        self.mem = self.pb.memory
        self._held = 0
        self.power_on = self.save()  # snapshot before the first frame (for tape replay)
        self.boot_frames = self._boot(title_wait)
        self.s0 = self.save()

    def _boot(self, title_wait: int) -> int:
        """Power-on to S0 with one Start press. Returns the number of frames it took."""
        pb, mem = self.pb, self.mem
        n = 0
        while mem[GAME_STATE] != ST_TITLE:
            pb.tick(1, False)
            n += 1
            if n > 2000:
                raise RuntimeError("Title menu never appeared")
        pb.tick(title_wait, False)
        pb.button_press("start")
        pb.tick(1, False)
        pb.button_release("start")
        n += title_wait + 1
        while not (mem[GAME_STATE] == ST_PLAY and mem[WORLD_LEVEL] == LEVEL_1_1):
            pb.tick(1, False)
            n += 1
            if n > 4000:
                raise RuntimeError("Level 1-1 never started")
        return n

    # -- stepping ---------------------------------------------------------
    def step(self, mask: int) -> None:
        """Hold exactly the buttons in `mask` for one frame."""
        changed = mask ^ self._held
        if changed:
            pb = self.pb
            for i, name in enumerate(BUTTON_NAMES):
                bit = 1 << i
                if changed & bit:
                    (pb.button_press if mask & bit else pb.button_release)(name)
            self._held = mask
        self.pb.tick(1, False)

    # -- save states --------------------------------------------------------
    def save(self) -> tuple[bytes, int]:
        """Snapshot = (emulator state, held-button mask)."""
        buf = io.BytesIO()
        self.pb.save_state(buf)
        return buf.getvalue(), self._held

    def load(self, snap: tuple[bytes, int]) -> None:
        state, held = snap
        self.pb.load_state(io.BytesIO(state))
        # PyBoy restores the joypad lines with the state; keep our mirror in step.
        self._held = held

    def reset(self) -> None:
        self.load(self.s0)

    # -- RAM views ----------------------------------------------------------
    @property
    def state(self) -> int:
        return self.mem[GAME_STATE]

    @property
    def level(self) -> int:
        return self.mem[WORLD_LEVEL]

    @property
    def progress(self) -> int:
        """Mario's level x in pixels (same formula as PyBoy's `level_progress`)."""
        mem = self.mem
        return mem[LEVEL_BLOCK] * 16 + (mem[SCROLL_X] - 7) % 16 + mem[MARIO_X]

    @property
    def mario_y(self) -> int:
        return self.mem[MARIO_Y]

    @property
    def time_left(self) -> int:
        return _bcd(self.mem[TIMER_HI]) * 100 + _bcd(self.mem[TIMER_LO])

    @property
    def lives(self) -> int:
        return _bcd(self.mem[LIVES])

    def ram_hash(self) -> str:
        """Hash of work RAM and high RAM: a fingerprint of the full game state."""
        mem = self.mem
        return hashlib.sha1(bytes(mem[0xC000:0xE000]) + bytes(mem[0xFF80:0xFFFF])).hexdigest()[:16]

    def close(self) -> None:
        self.pb.stop(save=False)

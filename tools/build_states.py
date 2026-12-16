"""Build the ten level start states the paper uses (states/start_<L>.state) from your own ROM.

Two methods, as in the original runs; both rebuild every file byte for byte (sha1 below):

1. Level select (1-1, 1-3, 3-1, 3-2, 3-3, 4-1, 4-2; small Mario). The same in-memory patch as PyBoy 2.9.0's
   `set_world_level`: in ROM bank 0 (in memory only; the ROM file is not touched), zero 0x450-0x460 and write
   `LD A, (world << 4) | level` at 0x451, the title screen's START handler. Then power on, boot as usual
   (title wait, one START press), and save on the first frame with game state PLAY in the target level.

2. Movie cut (1-2, 2-1, 2-2; Mario is big on 2-1 and 2-2). Replay the public TASVideos movie 2091M (MUGG,
   `muggv3-supermarioland.vbm`, https://tasvideos.org/2091M) from S0, one movie frame per game joypad poll (a
   hook on the RET of ReadJoypad, bank 3 $4822, writes hJoyHeld and hJoyPressed), from movie frame 30. At each
   new level, try movie skips from -10 to 40 and keep the first that reaches the next level without a death
   (found: 1-2 +6, 1-3 +6, 2-1 -8, 2-2 +3). Save the first playable frame of each level.
   The movie is not shipped; download it.

Usage (from the repo root; the ROM comes from $SML_ROM or a roms/ folder):
  uv run python tools/build_states.py states                                  # method 1 only
  uv run python tools/build_states.py states --tas-movie PATH/muggv3-supermarioland.vbm   # all ten
Prints the sha1 of each file and whether it matches the one the runs used.
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

from sml import emu as E

SUPER_STATUS = 0xFF99
SELECT_LEVELS = ("1-1", "1-3", "3-1", "3-2", "3-3", "4-1", "4-2")
MOVIE_LEVELS = ("1-2", "2-1", "2-2")
# sha1 of the start states the stored runs used (the same files on every machine).
SHA1 = {
    "1-1": "77114efa99", "1-2": "54c76d4e28", "1-3": "81c60a72b8", "2-1": "3416a2f545", "2-2": "4a65bd1765",
    "3-1": "6e67936d62", "3-2": "76fdb65f27", "3-3": "51b98fb951", "4-1": "b786598ace", "4-2": "ba90e3eab1",
}


def lvname(lv: int) -> str:
    return f"{lv >> 4}-{lv & 0xF}"


# -- method 1: level select ---------------------------------------------------------------------------------------
def build_select(level: str) -> bytes:
    w, l = (int(c) for c in level.split("-"))
    target = (w << 4) | l
    e = E.Emu()  # boots to 1-1 S0 first; we restart from its power-on snapshot
    for i in range(0x450, 0x461):
        e.mem[0, i] = 0x00
    e.mem[0, 0x451] = 0x3E  # LD A, d8
    e.mem[0, 0x452] = target
    e.load(e.power_on)
    pb, mem = e.pb, e.mem
    n = 0
    while mem[E.GAME_STATE] != E.ST_TITLE:
        pb.tick(1, False)
        n += 1
    pb.tick(E.TITLE_WAIT, False)
    pb.button_press("start")
    pb.tick(1, False)
    pb.button_release("start")
    n += E.TITLE_WAIT + 1
    while not (mem[E.GAME_STATE] == E.ST_PLAY and mem[E.WORLD_LEVEL] == target):
        pb.tick(1, False)
        n += 1
        if n > 6000:
            raise RuntimeError(f"{level} never started")
    e._held = 0
    state = e.save()[0]
    e.close()
    return state


# -- method 2: movie cut ------------------------------------------------------------------------------------------
def movie(path: Path) -> list[int]:
    v = path.read_bytes()
    off = struct.unpack_from("<I", v, 0x3C)[0]
    n = struct.unpack_from("<I", v, 0xC)[0]
    return [struct.unpack_from("<H", v, off + 2 * i)[0] & 0xFF for i in range(n + 1)]


def play_level(e, mv, snap, idx, max_frames=12000):
    """From a level-start snapshot, feed movie frames from `idx`, one per poll, until the next level's first
    playable frame. Returns (deaths, next snapshot, next movie index), or (deaths, None, None)."""
    mem = e.mem
    e.load(snap)
    lv0 = e.level
    st = {"i": idx, "prev": mem[0xFF80]}

    def hook(_):
        i = st["i"]
        m = mv[i] if i < len(mv) else 0
        mem[0xFF81] = m & ~st["prev"] & 0xFF
        mem[0xFF80] = m
        st["prev"] = m
        st["i"] += 1

    e.pb.hook_register(3, 0x4822, hook, None)
    deaths, dead = 0, False
    try:
        for _ in range(1, max_frames):
            e.step(0)
            s, lv = e.state, e.level
            if s in E.ST_DEATH or s in E.ST_TIME_UP:
                if not dead:
                    deaths += 1
                    dead = True
            elif s == E.ST_PLAY:
                dead = False
            if s in E.ST_GAME_OVER or s == E.ST_TITLE:
                return deaths, None, None
            if s == E.ST_PLAY and lv != lv0 and lv != 0:
                return deaths, e.save(), st["i"]
        return deaths, None, None
    finally:
        e.pb.hook_deregister(3, 0x4822)


def build_movie(path: Path, until: int = 0x22, window=range(-10, 41)) -> dict[str, bytes]:
    """Level start states from the movie, 1-1 (S0) up to `until`: level name -> save state bytes."""
    mv = movie(path)
    e = E.Emu()
    snap, idx, lv = e.s0, 30, 0x11
    starts = {}
    while True:
        e.load(snap)
        info = {"level": lvname(lv), "lives": e.lives, "super_status": e.mem[SUPER_STATUS]}
        ks = [0] if lv == 0x11 else list(window)
        found = None
        for k in ks:
            deaths, nsnap, nidx = play_level(e, mv, snap, idx + k)
            if nsnap is not None and deaths == 0:
                found = (k, nsnap, nidx)
                break
        if found is None:
            raise RuntimeError(f"{info}: no movie skip in the window reaches the next level without a death")
        k, nsnap, nidx = found
        print({**info, "skip": k}, flush=True)
        starts[lvname(lv)] = snap[0]
        e.load(nsnap)
        lv = e.level
        snap, idx = nsnap, nidx
        if lv > until:
            break
    e.close()
    return starts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output folder (start_<L>.state files)")
    ap.add_argument("--tas-movie", default="", help="TASVideos 2091M .vbm file; needed for 1-2, 2-1, 2-2")
    ap.add_argument("--levels", default="", help="comma list (default: all that the inputs allow)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    want = a.levels.split(",") if a.levels else list(SELECT_LEVELS) + (list(MOVIE_LEVELS) if a.tas_movie else [])
    built = {}
    for lv in want:
        if lv in SELECT_LEVELS:
            built[lv] = build_select(lv)
    if any(lv in MOVIE_LEVELS for lv in want):
        if not a.tas_movie:
            raise SystemExit("1-2, 2-1, and 2-2 need --tas-movie (TASVideos 2091M .vbm)")
        cut = build_movie(Path(a.tas_movie))
        built.update({lv: cut[lv] for lv in want if lv in MOVIE_LEVELS})
    bad = 0
    for lv in sorted(built):
        (out / f"start_{lv}.state").write_bytes(built[lv])
        h = hashlib.sha1(built[lv]).hexdigest()
        ok = h.startswith(SHA1[lv])
        bad += not ok
        print(f"start_{lv}.state sha1 {h[:10]} {'matches the runs' if ok else 'DIFFERS from the runs (' + SHA1[lv] + ')'}")
    if not a.tas_movie:
        print("note: 1-2, 2-1, and 2-2 were not built (pass --tas-movie)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

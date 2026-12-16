"""Scorer for "finish a Super Mario Land level in as few frames as possible" (1-1 unless a start is given).

Protocol:
  * Start: S0, the first frame with hGameState == 0 in 1-1, reached from power-on by a
    fixed boot macro. Trace frame 1 is the first frame emulated from S0.
  * Trace: one button mask per frame. Buttons in the mask are held during that frame.
  * Primary metric `goal`: frames until hGameState first becomes $07 in the level (Mario
    touches a goal door). This is the earliest frame at which the outcome is fixed.
    A touch of either door counts as a clear (`reached`); `exit` says which door.
  * Secondary metrics (after the goal the game ignores input when the lower door is used):
      `level` = first frame hWorldAndLevel reads the next level,
      `control` = first gameplay frame of the next level.
    Both include the score tally, which lasts one frame per timer unit left. They are
    comparable across traces only for the lower door: the upper door adds the bonus game,
    whose length depends on the input after the goal (here: none).
  * Deaths are not terminal. They are counted, and the lost frames count.
  * A trace that ends before the goal fails; `max_progress` is the feedback.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np

from . import emu as E

TRACE_FORMAT = "sml-trace-v1"
MAX_FRAMES = 20_000

# Lower-door constants, measured: level = goal + time_left + LEVEL_PAD,
# control = level + CONTROL_PAD. SpeedrunBench's score = level + SB_OFFSET, assuming the
# tape presses START on its frame 0 (S0 then comes 16 tape frames later) and their
# count of "frames until 1-2" minus 1.
LEVEL_PAD = 342
CONTROL_PAD = 9
SB_OFFSET = 15


def post_goal(goal: int, time_left: int) -> tuple[int, int, int]:
    """(level, control, sb_score) of a lower-door clear, without emulation.

    Input after the goal touch cannot change these (tested), so they follow from
    `goal` and `time_left` alone. Not valid for the upper door (bonus game).
    """
    level = goal + time_left + LEVEL_PAD
    return level, level + CONTROL_PAD, level + SB_OFFSET


@dataclass
class Result:
    reached: bool  # goal door touched in the scored level
    goal: int | None  # primary metric: frames from S0 to the goal touch
    exit: str | None  # "lower" (straight to the next level) or "upper" (bonus game first)
    time_left: int | None  # in-game timer at the goal
    level: int | None  # frames until the level counter reads the next level (full=True only)
    control: int | None  # frames until first gameplay frame of the next level (full=True only)
    deaths: int
    max_progress: int  # furthest x reached, in pixels
    frames_run: int  # frames emulated for this score
    state_hash: str  # RAM fingerprint at the last emulated frame
    sb_score: int | None = None  # SpeedrunBench units, = level + SB_OFFSET (full=True only)

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def score(emu: E.Emu, trace: Sequence[int] | np.ndarray, full: bool = False,
          start: tuple[bytes, int] | None = None, stop_on_death: bool = False) -> Result:
    """Replay `trace` from S0 (or `start`) and score it.

    full: keep emulating with no input after the goal to measure `level` and `control`.
    stop_on_death: stop at the first death (a speed-up for optimizers; a trace with a
        death is then reported as not reached).
    """
    if len(trace) > MAX_FRAMES:
        raise ValueError(f"Trace longer than {MAX_FRAMES} frames")
    emu.load(start if start is not None else emu.s0)
    mem, step = emu.mem, emu.step
    lv = mem[E.WORLD_LEVEL]  # the level being scored: 1-1 from S0, else the start's level
    deaths, max_prog, n = 0, emu.progress, 0
    dead = False
    goal = exit_ = time_left = None
    for mask in trace:
        step(int(mask))
        n += 1
        st = mem[E.GAME_STATE]
        if st == E.ST_PLAY:
            dead = False
            p = emu.progress
            if p > max_prog and mem[E.WORLD_LEVEL] == lv:
                max_prog = p
        elif st == E.ST_GOAL and mem[E.WORLD_LEVEL] == lv:
            goal = n
            y = mem[E.MARIO_Y]
            exit_ = "lower" if 0x60 <= y < 0xA0 else "upper"
            time_left = emu.time_left
            break
        elif st in E.ST_DEATH or st in E.ST_TIME_UP:
            if not dead:
                deaths += 1
                dead = True
                if stop_on_death:
                    break
        elif st in E.ST_GAME_OVER:
            break
    level = control = None
    if goal is not None and full:
        level, control, n = _finish(emu, n, E.next_level(lv))
    sb = level + SB_OFFSET if level is not None else None
    return Result(goal is not None, goal, exit_, time_left, level, control, deaths,
                  max_prog, n, emu.ram_hash(), sb)


def _finish(emu: E.Emu, n: int, nxt: int = E.LEVEL_1_2,
            limit: int = 6000) -> tuple[int | None, int | None, int]:
    """After the goal touch, idle until level `nxt` is playable. Returns (level, control, frames)."""
    mem = emu.mem
    level = control = None
    for _ in range(limit):
        emu.step(0)
        n += 1
        if mem[E.WORLD_LEVEL] == nxt:
            if level is None:
                level = n
            if mem[E.GAME_STATE] == E.ST_PLAY:
                control = n
                break
    return level, control, n


# -- trace I/O ------------------------------------------------------------------
def to_segments(trace: Iterable[int]) -> list[list[int]]:
    """Run-length encode a per-frame trace as [[mask, frames], ...]."""
    segs: list[list[int]] = []
    for m in trace:
        m = int(m)
        if segs and segs[-1][0] == m:
            segs[-1][1] += 1
        else:
            segs.append([m, 1])
    return segs


def from_segments(segs: Iterable[Sequence[int]]) -> np.ndarray:
    out: list[int] = []
    for mask, n in segs:
        out.extend([int(mask)] * int(n))
    return np.asarray(out, dtype=np.uint8)


def save_trace(path, trace, emu: E.Emu | None = None, **meta) -> None:
    doc = {"format": TRACE_FORMAT,
           "buttons": {name: 1 << i for i, name in enumerate(E.BUTTON_NAMES)},
           "segments": to_segments(trace), **meta}
    if emu is not None:
        doc["rom_sha1"] = emu.rom_sha1
    with open(path, "w") as f:
        json.dump(doc, f)


def load_trace(path) -> np.ndarray:
    with open(path) as f:
        doc = json.load(f)
    if isinstance(doc, list):  # bare per-frame list
        return np.asarray(doc, dtype=np.uint8)
    if doc.get("format") != TRACE_FORMAT:
        raise ValueError(f"Not a {TRACE_FORMAT} file: {path}")
    return from_segments(doc["segments"])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Score a Super Mario Land 1-1 trace")
    ap.add_argument("trace")
    ap.add_argument("--goal-only", action="store_true", help="skip the post-goal metrics")
    args = ap.parse_args()
    emu = E.Emu()
    print(score(emu, load_trace(args.trace), full=not args.goal_only).to_json())


if __name__ == "__main__":
    main()

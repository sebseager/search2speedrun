"""Correctness tests for the emulator wrapper and the scorer. They need the ROM."""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import DATA, ROM, requires_rom
from sml import emu as E
from sml import scorer as S

RB = E.RIGHT | E.B
PKG = Path(__file__).resolve().parents[1]


def test_trace_io_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    trace = rng.choice([0, 16, 18, 19, 1], size=500).astype(np.uint8)
    S.save_trace(tmp_path / "t.json", trace, note="x")
    assert np.array_equal(S.load_trace(tmp_path / "t.json"), trace)
    with open(tmp_path / "bare.json", "w") as f:
        json.dump([int(x) for x in trace], f)
    assert np.array_equal(S.load_trace(tmp_path / "bare.json"), trace)


def test_post_goal_helper_constants():
    assert S.post_goal(2601, 335) == (3278, 3287, 3293)


# -- known clear and determinism ---------------------------------------------------
@requires_rom
def test_known_clear(emu, first_clear):
    r = S.score(emu, first_clear, full=True)
    assert (r.reached, r.goal, r.exit, r.time_left) == (True, 2601, "lower", 335)
    assert (r.level, r.control, r.sb_score, r.deaths) == (3278, 3287, 3293, 0)
    assert r.max_progress == 2599


@requires_rom
def test_boot(emu):
    assert emu.rom_version == "v1.0"
    assert emu.boot_frames == 99
    emu.reset()
    assert (emu.state, emu.level, emu.progress, emu.time_left, emu.lives) == (0, 0x11, 251, 400, 2)


@requires_rom
def test_same_result_across_instances(emu, first_clear):
    other = E.Emu(ROM)
    try:
        assert S.score(other, first_clear, full=True) == S.score(emu, first_clear, full=True)
        # Scoring twice on one instance gives the same answer too.
        assert S.score(emu, first_clear) == S.score(emu, first_clear)
    finally:
        other.close()


@requires_rom
def test_same_result_across_processes(emu, first_clear):
    here = S.score(emu, first_clear, full=True).to_json()
    cmd = [sys.executable, "-m", "sml.scorer", str(DATA / "first_clear.json")]
    outs = [subprocess.run(cmd, cwd=PKG, capture_output=True, text=True, check=True).stdout.strip()
            for _ in range(2)]
    assert outs[0] == outs[1] == here


# -- save states ----------------------------------------------------------------
CUTS = [("first_clear", c) for c in (1, 2, 3, 36, 37, 51, 52, 120, 131, 700, 1450, 2100, 2600)] + \
       [("tas_perframe", c) for c in (9, 120, 192, 193, 194, 356, 719, 720, 1121, 1500, 1576)]


@requires_rom
@pytest.mark.parametrize("name,cut", CUTS)
def test_resume_from_snapshot_matches_full_replay(emu, name, cut):
    trace = S.load_trace(DATA / f"{name}.json")
    full = S.score(emu, trace)
    emu.reset()
    for m in trace[:cut]:
        emu.step(int(m))
    snap = emu.save()
    assert snap[1] == trace[cut - 1]  # the mirror holds the last mask
    # Dirty the emulator (different buttons held) before loading, so that a stale
    # joypad state would show up.
    for _ in range(5):
        emu.step(E.LEFT | E.A | E.DOWN)
    part = S.score(emu, trace[cut:], start=snap)
    assert part.goal + cut == full.goal
    assert (part.state_hash, part.deaths, part.exit, part.time_left) == \
        (full.state_hash, full.deaths, full.exit, full.time_left)


@requires_rom
def test_tas_derived_trace(emu):
    """TASVideos 2091M converted to per-frame input (see its note): a tight, varied trace."""
    r = S.score(emu, S.load_trace(DATA / "tas_perframe.json"), full=True)
    assert (r.goal, r.time_left, r.exit, r.deaths, r.level, r.control, r.sb_score) == \
        (1577, 361, "lower", 0, 2280, 2289, 2295)


@requires_rom
def test_snapshot_restores_held_buttons(emu):
    """Holding A across a snapshot must not create a new press after load."""
    emu.reset()
    emu.step(0)
    for _ in range(3):
        emu.step(E.A)  # jump starts
    snap = emu.save()
    ref = []
    for _ in range(40):
        emu.step(E.A)
        ref.append(emu.mario_y)
    emu.load(snap)
    got = []
    for _ in range(40):
        emu.step(E.A)
        got.append(emu.mario_y)
    assert got == ref


# -- deaths -------------------------------------------------------------------------
@requires_rom
def test_enemy_death_counted_and_respawn(emu):
    r = S.score(emu, [RB] * 310)  # runs into the first goomba at frame 89, back at 303
    assert (r.reached, r.deaths, r.max_progress) == (False, 1, 380)
    assert emu.lives == 1 and emu.state == E.ST_PLAY and emu.progress < 270


@requires_rom
def test_game_over_ends_run(emu):
    r = S.score(emu, [RB] * 1500)
    assert (r.reached, r.deaths, r.frames_run) == (False, 3, 906)
    assert emu.state in E.ST_GAME_OVER


@requires_rom
def test_pit_death_respawns_at_checkpoint(emu, first_clear):
    trace = list(first_clear[:999]) + [E.RIGHT] * 260  # walks into the pit at x ~1,331
    r = S.score(emu, trace)
    assert (r.reached, r.deaths, r.max_progress) == (False, 1, 1330)
    assert emu.state == E.ST_PLAY and 884 <= emu.progress < 940  # midpoint checkpoint


@requires_rom
def test_die_once_then_clear(emu, first_clear):
    prefix = [RB] * 89 + [0] * 215  # dies at frame 89, respawns by frame 303
    trace = prefix + list(first_clear)
    r = S.score(emu, trace, full=True)
    assert (r.reached, r.deaths, r.exit) == (True, 1, "lower")
    # Independent check: replay the prefix, then score the rest from there.
    emu.reset()
    for m in prefix:
        emu.step(m)
    assert emu.state == E.ST_PLAY and emu.lives == 1
    rest = S.score(emu, first_clear, start=emu.save())
    assert r.goal == len(prefix) + rest.goal
    assert (r.level, r.control) == S.post_goal(r.goal, r.time_left)[:2]


# -- goal --------------------------------------------------------------------------
@requires_rom
def test_upper_door(emu, upper_door):
    r = S.score(emu, upper_door)
    assert (r.reached, r.goal, r.exit, r.time_left) == (True, 2719, "upper", 333)


@requires_rom
def test_post_goal_formula_and_input_after_goal(emu, first_clear):
    rng = random.Random(0)
    for n in (0, 1, 40, 100):
        trace = [0] * n + list(first_clear)
        r = S.score(emu, trace, full=True)
        assert r.goal == 2601 + n
        assert (r.level, r.control, r.sb_score) == S.post_goal(r.goal, r.time_left)
        tail = [rng.randrange(256) for _ in range(900)]  # any buttons, START included
        r2 = S.score(emu, trace[:r.goal] + tail, full=True)
        assert (r2.goal, r2.level, r2.control) == (r.goal, r.level, r.control)


# -- first frames ------------------------------------------------------------------
@requires_rom
def test_first_tick(emu):
    def ys(trace):
        emu.reset()
        out = []
        for m in trace:
            emu.step(m)
            out.append((emu.progress, emu.mario_y))
        return out

    idle = ys([0] * 20)
    right = ys([E.RIGHT] + [0] * 19)
    assert right[1][0] > idle[1][0]  # RIGHT on frame 1 moves Mario
    held_from_1 = ys([E.A] * 20)
    assert [y for _, y in held_from_1] == [y for _, y in idle]  # A from frame 1: no jump
    from_2 = ys([0] + [E.A] * 19)
    assert from_2[3][1] < idle[3][1]  # A from frame 2 jumps


@requires_rom
def test_timer_starts_at_s0(emu):
    emu.reset()
    assert emu.mem[E.TIMER_SUB] == 40
    times = []
    for _ in range(41):
        emu.step(0)
        times.append(emu.time_left)
    assert times[39] == 400 and times[40] == 399  # 399 after frame 41


# -- start-state robustness ----------------------------------------------------------
@requires_rom
@pytest.mark.parametrize("title_wait", [0, 1, 17, 60])
def test_title_wait_does_not_change_clears(first_clear, title_wait):
    e = E.Emu(ROM, title_wait=title_wait)
    try:
        r = S.score(e, first_clear)
        assert (r.goal, r.time_left, r.deaths) == (2601, 335, 0)
        r = S.score(e, S.load_trace(DATA / "tas_perframe.json"))
        assert (r.goal, r.deaths) == (1577, 0)
    finally:
        e.close()


@requires_rom
def test_idle_prefix_breaks_open_loop_tas(emu):
    """Idle frames at S0 shift the timer phase; the open-loop TAS trace dies for some N."""
    trace = list(S.load_trace(DATA / "tas_perframe.json"))
    goals = {n: S.score(emu, [0] * n + trace).goal for n in (1, 3, 4)}
    assert goals == {1: None, 3: 1580, 4: None}

"""Level starts in the RL env (`start_state`): 1-1 unchanged, and other levels end as the scorer says.

Needs the level start states (states/, built by tools/build_states.py, or $SML_STATES); the tests skip
without them.
"""
import json

import numpy as np
import pytest

from sml import emu as E
from sml.rl.env import ACTIONS, SmlEnv

from conftest import STATES

S11 = STATES / "start_1-1.state"
needs_states = pytest.mark.skipif(not S11.exists(), reason="level start states not found")
# The episode cap each level gets from the 1-1 cap of 4,000 frames (round(4000 * (x_goal - 251) / 2350)).
CAPS = {"1-1": 4000, "1-2": 3726, "2-1": 4271, "2-2": 3726, "3-1": 6177, "3-2": 4271, "4-1": 6177, "4-2": 5360}


@pytest.fixture(scope="module")
def emu():
    e = E.Emu()
    yield e
    e.close()


def lv_name(env: SmlEnv) -> str:
    return f"{env.level >> 4}-{env.level & 0xF}"


def rollout(env: SmlEnv, seed: int, episodes: int) -> list:
    """Seeded random-policy episodes; everything the trainer sees, per step."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(episodes):
        o = env.reset()
        out.append(("reset", o["grid"].tobytes(), o["vec"].tobytes(), env.restart_from))
        done = False
        while not done:
            o, r, done, info = env.step(int(rng.choice(len(ACTIONS), p=[.05, .3, .3, .1, .15, .04, .03, .03])))
            out.append((o["grid"].tobytes(), o["vec"].tobytes(), r, done))
        out.append(json.dumps(env.result, sort_keys=True))
    return out


@needs_states
def test_1_1_state_file_is_s0(emu):
    assert S11.read_bytes() == emu.s0[0] and emu.s0[1] == 0
    for kw in ({}, {"start_state": str(S11)}):
        env = SmlEnv(emu, **kw)
        assert (lv_name(env), env.x0, env.x_goal, env.n_bins, env.max_frames) == ("1-1", 251, 2601, 47, 4000)


@needs_states
@pytest.mark.parametrize("mode", ["state", "replay"])
def test_1_1_start_state_same_as_default(emu, mode):
    """Focused restarts, restart noise, and idle start delays: identical steps with and without the file."""
    kw = dict(frame_skip=2, max_frames=1500, pre_frames=13, restart_prob=0.5, focus=True,
              restart_noise=0.15, restart_mode=mode, seed=3)
    a = rollout(SmlEnv(emu, **kw), 7, 25)
    b = rollout(SmlEnv(emu, start_state=str(S11), **kw), 7, 25)
    assert sum(x[0] == "reset" and x[3] > 0 for x in a if isinstance(x, tuple)) > 0  # restarts happened
    assert a == b


@pytest.mark.skipif(not (STATES / "start_2-2.state").exists(), reason="level start states not found")
def test_shrinking_hit_is_not_a_death(emu):
    """2-2 starts with big Mario: a hit that shrinks him (hSuperStatus 2 -> 3) does not end the episode."""
    from sml.rl.env import SUPER_STATUS
    env = SmlEnv(emu, frame_skip=1, start_state=str(STATES / "start_2-2.state"), max_frames=3000)
    env.reset(pre_n=0)
    assert emu.mem[SUPER_STATUS] == 2
    rng = np.random.default_rng(4)  # this seed's random walk is hit and shrinks at frame 118
    a, shrunk_at = int(rng.integers(len(ACTIONS))), None
    while not env.done:
        if rng.random() < 0.1:
            a = int(rng.choice(len(ACTIONS), p=[.05, .3, .3, .1, .15, .04, .03, .03]))
        env.step(a)
        if shrunk_at is None and emu.mem[SUPER_STATUS] == 3:
            shrunk_at = env.frames
            assert not env.done and emu.state == E.ST_PLAY
    assert shrunk_at == 118 and env.frames > shrunk_at + 50

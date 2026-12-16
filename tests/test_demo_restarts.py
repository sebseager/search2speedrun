"""Restarts from a demonstration (env.py `demo`, ppo.py --demo-restart-prob)."""
from pathlib import Path

import pytest

from sml import scorer
from sml.rl.env import SmlEnv
from sml.rl.ppo import split_trace

from conftest import requires_rom

pytestmark = requires_rom  # every test here runs the emulator

DEMO = Path(__file__).parent / "data" / "clear_1-1_skip2.json"  # a 1-1 clear at frame skip 2


def demo():
    trace = [int(m) for m in scorer.load_trace(DEMO)]
    pre_n, acts = split_trace(trace, 2, 0)
    return (pre_n, acts, trace), trace


@pytest.mark.parametrize("mode", ["state", "replay"])
def test_episodes_start_from_demo_states_and_can_finish_the_demo(mode):
    d, trace = demo()
    env = SmlEnv(frame_skip=2, demo=d, demo_every=50, demo_restart_prob=1.0, restart_mode=mode)
    n_steps = len(d[1])
    assert len(env.demo_pool) == (n_steps - 1) // 50
    assert env.emulated == 0 and env.demo_frames == len(trace)  # building the pool is not training
    env.reset()
    k = env.restart_from
    assert k > 0 and k % 100 == 0 and env.trace == trace[:k]  # a state on the demonstration
    for a in d[1][k // 2:]:  # finishing with the demonstration's own actions clears in its frame count
        _, _, done, info = env.step(a)
    assert done and info["cleared"] and info["goal"] == len(trace) and info["restart_frame"] == k
    assert env.emulated == len(trace) - k


def test_no_demo_restart_without_probability_and_bad_demo_is_refused():
    d, trace = demo()
    env = SmlEnv(frame_skip=2, demo=d, demo_every=50)  # probability 0: the pool exists but is never used
    env.reset()
    assert env.restart_from == 0
    with pytest.raises(ValueError, match="does not clear"):
        SmlEnv(frame_skip=2, demo=(0, d[1][:200], trace[:400]))

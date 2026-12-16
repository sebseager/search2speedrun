"""Tests for the PPO environment: determinism, scorer agreement, and perturbation plumbing."""
from pathlib import Path

import numpy as np
import pytest

from sml import scorer
from sml.emu import Emu
from sml.rl.env import ACTIONS, SmlEnv

from conftest import requires_rom

pytestmark = requires_rom  # every test here runs the emulator

FIRST_CLEAR = Path(__file__).parent / "data" / "first_clear.json"


@pytest.fixture(scope="module")
def emu():
    e = Emu()
    yield e
    e.close()


def run_random(env, seed, max_steps=10_000):
    rng = np.random.default_rng(seed)
    obs = [env.reset()]
    actions = []
    for _ in range(max_steps):
        a = int(rng.integers(len(ACTIONS)))
        o, r, d, info = env.step(a)
        obs.append(o)
        actions.append(info["action"])
        if d:
            return obs, actions, info
    raise AssertionError("episode did not end")


def test_determinism(emu):
    env = SmlEnv(emu, frame_skip=4, max_frames=1500, pre_frames=20, pre_mode="random", action_noise=0.1,
                 seed=3)
    o1, a1, i1 = run_random(env, seed=7)
    t1, h1 = list(env.trace), emu.ram_hash()
    env.rng = np.random.default_rng(3)
    o2, a2, i2 = run_random(env, seed=7)
    assert t1 == env.trace and a1 == a2 and h1 == emu.ram_hash()
    assert i1["outcome"] == i2["outcome"] and i1["frames"] == i2["frames"]
    for x, y in zip(o1, o2):
        assert np.array_equal(x["grid"], y["grid"]) and np.array_equal(x["vec"], y["vec"])


@pytest.mark.parametrize("skip", [1, 3, 4])
def test_episode_replays_in_scorer(emu, skip):
    """Any episode (here a random one that ends in death or at the cap) replays exactly in the scorer."""
    env = SmlEnv(emu, frame_skip=skip, max_frames=2000, pre_frames=15, pre_mode="idle", seed=skip)
    _, _, info = run_random(env, seed=skip)
    trace, h = list(env.trace), emu.ram_hash()
    assert len(trace) == info["frames"] == env.frames
    r = scorer.score(emu, trace)
    assert r.frames_run == len(trace) and r.state_hash == h
    assert r.max_progress == info["max_progress"]
    if info["outcome"] == "death":
        assert r.deaths == 1 and scorer.score(emu, trace[:-1]).deaths == 0  # ends on the death frame


@pytest.mark.skipif(not FIRST_CLEAR.exists(), reason="clear trace not available")
def test_clear_matches_scorer_goal(emu):
    """Drive the env with a known clearing trace; its frame count must equal the scorer's goal."""
    masks = scorer.load_trace(FIRST_CLEAR)
    env = SmlEnv(emu, frame_skip=1, max_frames=4000)
    env.reset()
    for m in masks:
        _, r, d, info = env.step(ACTIONS.index(int(m)))
        if d:
            break
    assert info["cleared"] and info["exit"] == "lower"
    trace = list(env.trace)
    res = scorer.score(emu, trace)
    assert res.reached and res.goal == info["goal"] == len(trace) == 2601
    assert info["time_left"] == res.time_left and info["sb_score"] == 2601 + res.time_left + 357
    assert r > 5  # the clear bonus was paid


def test_start_perturbations(emu):
    idle = SmlEnv(emu, pre_frames=40, pre_mode="idle", seed=0)
    lens = set()
    for _ in range(20):
        idle.reset()
        assert all(m == 0 for m in idle.trace)
        lens.add(idle.frames)
    assert len(lens) > 5 and max(lens) <= 40
    rnd = SmlEnv(emu, pre_frames=40, pre_mode="random", seed=0)
    rnd.reset()
    while rnd.frames == 0:
        rnd.reset()
    assert set(rnd.trace) <= set(ACTIONS) and any(rnd.trace)


def test_action_noise(emu):
    env = SmlEnv(emu, frame_skip=2, action_noise=1.0, seed=1)
    env.reset()
    executed = [env.step(0)[3]["action"] for _ in range(50)]
    assert len(set(executed)) > 3
    assert env.trace == [ACTIONS[a] for a in executed for _ in range(2)]
    quiet = SmlEnv(emu, frame_skip=2, action_noise=0.0, seed=1)
    quiet.reset()
    assert all(quiet.step(1)[3]["action"] == 1 for _ in range(20))


def test_sticky_actions(emu):
    env = SmlEnv(emu, frame_skip=1, sticky=1.0, seed=0)
    env.reset()
    for _ in range(20):
        env.step(2)
    assert env.trace == [0] * 20  # always repeats the initial no-input mask
    env = SmlEnv(emu, frame_skip=1, sticky=0.5, seed=0)
    env.reset()
    for a in [2, 5] * 50:
        env.step(a)
    t = env.trace
    assert t != [ACTIONS[a] for a in [2, 5] * 50] and all(m in (0, ACTIONS[2], ACTIONS[5]) for m in t)
    h = emu.ram_hash()
    assert scorer.score(emu, list(t)).state_hash == h  # the trace records the executed masks


def test_pre_frames_recorded(emu):
    env = SmlEnv(emu, frame_skip=4, max_frames=200, pre_frames=13, seed=5)
    env.reset()
    n = env.pre_n
    while not env.done:
        env.step(1)
    assert env.result["pre_frames"] == n and env.trace[:n] == [0] * n


def test_own_state_restart(emu):
    """A restart resumes exactly where a snapshot was taken, and its trace replays from S0."""
    env = SmlEnv(emu, frame_skip=2, restart_prob=1.0, pool_size=4, snap_every=1.0, seed=2)
    env.reset()  # empty pool: a real start
    assert env.restart_from == 0
    obs_at = []
    for _ in range(30):
        o, *_ = env.step(2)
        obs_at.append((len(env.trace), o))
    e0 = env.emulated
    o = env.reset()
    k = env.restart_from
    assert k > 0 and env.emulated == e0  # restoring emulates nothing
    ref = dict(obs_at)[k]
    assert np.array_equal(o["grid"], ref["grid"]) and np.array_equal(o["vec"], ref["vec"])
    for _ in range(20):
        env.step(4)
    assert env.emulated == e0 + 40 and env.frames == k + 40
    h = emu.ram_hash()
    assert scorer.score(emu, list(env.trace)).state_hash == h
    assert env.reset(pre_n=0) is not None and env.restart_from == 0  # evaluation starts are real


def test_focus_tracks_slow_bins(emu):
    """The env's own per-bin deficit grows where its episode stalls, and snapshots land there."""
    env = SmlEnv(emu, frame_skip=2, max_frames=600, restart_prob=0.5, focus=True, seed=0)
    for _ in range(3):
        env.reset(pre_n=0)
        for i in range(300):
            if env.done:
                break
            env.step(0 if 20 <= i < 60 else 2)  # stand still for 80 frames early on
        while not env.done:
            env.step(0)
    slow = int(np.argmax(env._bin_def))
    assert env._bin_def[slow] > 20 and slow <= 2
    assert env.pool  # focused snapshots were taken


def test_bad_pre_mode(emu):
    with pytest.raises(ValueError):
        SmlEnv(emu, pre_mode="noise")

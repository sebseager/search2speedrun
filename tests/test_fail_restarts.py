"""Failure restarts (env.py): a death adds the state from fail_back frames earlier, rebuilt exactly by replay."""
import numpy as np

from sml.rl.env import SmlEnv

from conftest import requires_rom

pytestmark = requires_rom  # every test here runs the emulator


def play_to_death(env, policy, max_eps=50):
    """Run episodes until one dies. Returns (info, {frames: (obs, emulator state)} of that episode)."""
    for _ in range(max_eps):
        obs = env.reset()
        seen = {env.frames: (obs, env.emu.save()[0])}
        done = False
        while not done:
            obs, _, done, info = env.step(policy())
            if not done:
                seen[env.frames] = (obs, env.emu.save()[0])
        if info["outcome"] == "death":
            return info, seen
    raise AssertionError("no death")


def test_off_by_default_changes_nothing():
    a, b = SmlEnv(seed=3, sticky=0.25), SmlEnv(seed=3, sticky=0.25, fail_restart_prob=0.0)
    for env in (a, b):
        env.reset()
    for _ in range(300):
        ra, rb = a.step(1), b.step(1)
        assert ra[1] == rb[1] and ra[2] == rb[2] and np.array_equal(ra[0]["vec"], rb[0]["vec"])
        if ra[2]:
            assert ra[3]["restart_kind"] == "start"
            break
    assert not a.fail_pool and a.rebuilt == 0


def check_snap(env, snap, info, seen):
    back = info["frames"] - len(snap["trace"])
    assert 30 <= back < 180 + env.frame_skip
    obs, state = seen[len(snap["trace"])]  # what the episode itself saw and was at that step end
    assert np.array_equal(snap["obs"]["grid"], obs["grid"]) and np.array_equal(snap["obs"]["vec"], obs["vec"])
    assert snap["emu"][0] == state
    assert snap["trace"] == tuple(env.trace[:len(snap["trace"])])


def test_death_adds_exact_earlier_state_and_restart_restores_it():
    env, i = SmlEnv(seed=0, fail_restart_prob=1.0, fail_keep=1.0), [0]

    def pol():  # run right with a jump every other 8 steps: dies at frame 528, well past the window
        i[0] += 1
        return 4 if ((i[0] - 1) // 8) % 2 == 0 else 2

    info, seen = play_to_death(env, pol)
    assert info["restart_kind"] == "start" and len(env.fail_pool) == 1
    snap = env.fail_pool[0]
    check_snap(env, snap, info, seen)
    assert env.done and env.frames == info["frames"] and env.result["outcome"] == "death"  # episode state is back
    e0 = env.emulated
    obs = env.reset()  # probability 1: starts from the failure state
    assert env.restart_kind == "fail" and env.frames == len(snap["trace"]) == env.restart_from
    assert np.array_equal(obs["grid"], snap["obs"]["grid"]) and np.array_equal(obs["vec"], snap["obs"]["vec"])
    done, k = False, len(snap["actions"])
    while not done:  # no noise: the same actions die at the same frame
        _, _, done, info2 = env.step(4 if (k // 8) % 2 == 0 else 2)
        k += 1
    assert info2["outcome"] == "death" and info2["frames"] == info["frames"] and info2["restart_kind"] == "fail"
    # frames replayed for rebuilds are inside `emulated`
    assert env.emulated - e0 >= info2["frames"] - len(snap["trace"]) and env.rebuilt > 0
    assert all(30 <= info2["frames"] - len(s["trace"]) < 184 for s in env.fail_pool)


def test_exact_under_sticky_actions_and_random_start_frames():
    env, pol = SmlEnv(seed=5, sticky=0.25, pre_frames=20, pre_mode="random", fail_restart_prob=0.5, fail_keep=1.0), \
        np.random.default_rng(0)
    for _ in range(6):
        n = len(env.fail_pool)
        info, seen = play_to_death(env, lambda: int(pol.integers(1, 5)))  # right, with and without jumps
        if len(env.fail_pool) > n and env.fail_pool[-1] is not env._origin:
            check_snap(env, env.fail_pool[-1], info, seen)
    assert env.fail_pool


def test_pool_is_first_in_first_out_and_forced_start_ignores_it():
    env, pol = SmlEnv(seed=1, sticky=0.25, fail_restart_prob=0.5, fail_pool_size=3, fail_keep=1.0), np.random.default_rng(0)
    for _ in range(8):
        play_to_death(env, lambda: int(pol.integers(2)))  # noop or right
    assert len(env.fail_pool) == 3
    env.reset(0)  # a fixed number of start frames forces a real start
    assert env.restart_kind == "start" and env.frames == 0 and env._origin is None


def test_cap_adds_nothing():
    env = SmlEnv(seed=0, fail_restart_prob=1.0, cap_frames=200)
    env.reset()
    done = False
    while not done:
        _, _, done, info = env.step(0)  # no input: stands still to the cap
    assert info["outcome"] == "cap" and not env.fail_pool


def test_needs_save_states():
    try:
        SmlEnv(fail_restart_prob=0.5, restart_mode="replay")
    except ValueError:
        return
    raise AssertionError("expected ValueError")

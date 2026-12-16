"""Own-state restarts by replay (restart_mode="replay") reach exactly the same state as save-state restarts."""
import json

import numpy as np
import pytest

from sml.emu import Emu
from sml.rl.env import ACTIONS, SmlEnv

from conftest import requires_rom

pytestmark = requires_rom  # every test here runs the emulator


@pytest.fixture(scope="module")
def emu():
    e = Emu()
    yield e
    e.close()


def collect_snapshots(emu, per_offset=80):
    """Snapshots after random steps, from episodes at every idle start offset 0..13 (state mode)."""
    env = SmlEnv(emu, frame_skip=2, max_frames=4000, pre_frames=13, restart_prob=1.0, pool_size=10**6,
                 snap_every=1.0, seed=0)
    rng = np.random.default_rng(1)
    snaps = []
    for n in range(14):
        got = []
        while len(got) < per_offset:  # several episodes per offset if the first ends early
            env.pool = []
            env.reset(pre_n=n)
            while not env.done:
                env.step(int(rng.choice(len(ACTIONS), p=[.05, .3, .3, .1, .15, .04, .03, .03])))
            got += env.pool[:-1][::3]  # the last snapshot is the terminal step
        snaps += got[:per_offset]
    return snaps


def test_replay_restore_matches_state_restore(emu):
    snaps = collect_snapshots(emu)
    assert len(snaps) >= 1000 and len({s["pre_n"] for s in snaps}) == 14
    assert len({s["trace"][:s["pre_n"] + 1] for s in snaps}) > 14  # several episodes per offset
    env = SmlEnv(emu, frame_skip=2, max_frames=4000)  # restart_prob 0: continuing takes no snapshots
    acts = np.random.default_rng(2).integers(len(ACTIONS), size=100)
    for snap in snaps:
        runs = []
        for mode in ("state", "replay"):
            env.restart_mode = mode
            r0 = env.replayed
            o = env._restore(snap)
            assert env.replayed - r0 == (len(snap["trace"]) if mode == "replay" else 0)
            st = emu.save()
            obs = [o]
            for a in acts:  # 100 steps x frame_skip 2 = 200 frames, the same actions in both modes
                if env.done:
                    break
                obs.append(env.step(int(a))[0])
            runs.append((st, obs, emu.save(), list(env.trace), env.frames, env.max_prog, env.result))
        (st_s, obs_s, end_s, tr_s, f_s, mp_s, res_s), (st_r, obs_r, end_r, tr_r, f_r, mp_r, res_r) = runs
        assert st_s == st_r  # full PyBoy save-state bytes plus the held-button mask
        assert end_s == end_r and tr_s == tr_r and f_s == f_r and mp_s == mp_r and res_s == res_r
        assert len(obs_s) == len(obs_r)
        for x, y in zip(obs_s, obs_r):
            assert np.array_equal(x["grid"], y["grid"]) and np.array_equal(x["vec"], y["vec"])


def test_replay_mode_takes_no_save_states(emu):
    env = SmlEnv(emu, frame_skip=2, restart_prob=1.0, pool_size=4, snap_every=1.0, seed=2,
                 restart_mode="replay")
    env.reset()
    for _ in range(30):
        env.step(2)
    assert env.pool and all(s["emu"] is None for s in env.pool)
    e0 = env.emulated
    env.reset()
    k = env.restart_from
    assert k > 0 and env.emulated == e0 and env.replayed == k  # replayed frames are counted apart
    grid = np.zeros((2, 16, 20), np.uint8)
    env._frame_grid(grid)
    assert np.array_equal(grid, env._grid[:2])  # the stored observation matches the replayed screen


def test_bad_restart_mode(emu):
    with pytest.raises(ValueError):
        SmlEnv(emu, restart_mode="load")


def _ppo_lines(tmp_path, mode):
    from sml.rl import ppo
    out = tmp_path / mode
    cfg = ppo.Config(out=str(out), seed=3, workers=2, num_envs=4, total_frames=4 * 128 * 2 * 6, frame_skip=2,
                     max_frames=600, num_steps=128, pre_frames=13, restart_prob=0.5, focus=False, snap_every=20.0,
                     restart_noise=0.15, sil_coef=1.0, eval_every=3, offset_eval_every=0, ckpt_every=100,
                     device="cpu", restart_mode=mode)
    ppo.train(cfg)
    return [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]


def test_ppo_state_and_replay_runs_match(tmp_path):
    """Same seed on CPU: training is identical in both modes except for replay_frames and timing."""
    skip = {"replay_frames", "wall_s", "fps_total", "rollout_s", "learn_s"}
    s, r = _ppo_lines(tmp_path, "state"), _ppo_lines(tmp_path, "replay")
    for x in s + r:
        if x["first_clear"]:
            del x["first_clear"]["wall_s"]
    assert len(s) == len(r) >= 5
    assert s[-1]["restart_evals"] > 0  # restarts happened
    assert all(x["replay_frames"] == 0 for x in s) and r[-1]["replay_frames"] > 0
    for x, y in zip(s, r):
        assert {k: v for k, v in x.items() if k not in skip} == {k: v for k, v in y.items() if k not in skip}

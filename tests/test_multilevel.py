"""Multi-level training (`--start-states`): env j plays level j % L; caps, doors, restarts, SIL, evaluations,
and logs are per level. Needs the level start states; skips without."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sml import emu as E
from sml.rl.env import ACTIONS, LEVEL_X_GOAL, SmlEnv
from sml.rl.ppo import Config, load_agent, train
from sml.rl.vecenv import VecEnv

from conftest import STATES

LV = {"1-1": STATES / "start_1-1.state", "1-2": STATES / "start_1-2.state", "2-1": STATES / "start_2-1.state",
      "3-1": STATES / "start_3-1.state"}
CAPS = {"1-1": 4000, "1-2": 3726, "2-1": 4271, "3-1": 6177}  # round(4000 * (x_goal - 251) / 2350)
pytestmark = pytest.mark.skipif(not all(p.exists() for p in LV.values()), reason="level start states not found")
LEVEL_KEYS = {"evals", "restart_evals", "frames", "replay_frames", "sil_goals", "sil_src", "best_goal",
              "best_lower_goal", "greedy_goal", "greedy_outcome", "greedy_max_progress", "best_greedy_goal",
              "first_clear", "greedy_net_by_n", "clear_rate", "mean_max_progress", "mean_ep_frames", "mean_return"}


def lv_name(level: int) -> str:
    return f"{level >> 4}-{level & 0xF}"


def starts(*names) -> str:
    return ",".join(str(LV[n]) for n in names)


def rows_of(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]


def test_envs_get_levels_round_robin_with_their_caps_and_doors():
    names = ["1-2", "2-1", "3-1"]
    per_env = [{"start_state": str(LV[names[j % 3]])} for j in range(6)]  # as ppo.train builds it
    envs = VecEnv(6, 2, seed=0, per_env=per_env, frame_skip=4, max_frames=4000)
    try:
        got = [lv_name(x) for x in envs.get_attr("level")]
        assert got == [names[j % 3] for j in range(6)]  # spans both workers
        assert envs.get_attr("max_frames") == [CAPS[n] for n in got]
        assert envs.get_attr("x_goal") == [LEVEL_X_GOAL[int(n[0]) << 4 | int(n[2])] for n in got]
        assert all(b == (LV[n].read_bytes(), 0) for b, n in zip(envs.get_attr("start"), got))
        envs.set_attr_each("pre_weights", list(range(6)))
        assert envs.get_attr("pre_weights") == list(range(6))
        g, v, _ = envs.reset()
        for _ in range(3):
            g, v, *_ = envs.step(np.full(6, 2))
        # the cap fraction in the observation uses each env's own cap
        assert np.allclose(v[:, 11] * np.array([CAPS[n] for n in got]), 12)
    finally:
        envs.close()


@pytest.mark.parametrize("mode", ["state", "replay"])
def test_restarts_return_to_a_state_of_the_same_level(mode):
    emu = E.Emu()
    rng = np.random.default_rng(0)
    try:
        for name in ("1-2", "3-1"):
            env = SmlEnv(emu, frame_skip=2, restart_prob=1.0, snap_every=1.0, restart_mode=mode,
                         start_state=str(LV[name]), seed=1)
            env.reset()
            while not env.done:
                env.step(int(rng.choice(len(ACTIONS), p=[.05, .3, .3, .1, .15, .04, .03, .03])))
            assert env.pool
            for _ in range(5):
                env.reset()
                assert env.restart_from > 0
                assert lv_name(emu.mem[E.WORLD_LEVEL]) == name and emu.state == E.ST_PLAY
                assert emu.progress >= env.x0
    finally:
        emu.close()


def test_errors():
    base = dict(out="/nonexistent", device="cpu", workers=1)
    with pytest.raises(ValueError, match="multiple"):
        train(Config(**base, num_envs=3, start_states=starts("1-1", "1-2")))
    with pytest.raises(ValueError, match="exclusive"):
        train(Config(**base, num_envs=2, start_states=starts("1-1", "1-2"), start_state=str(LV["1-2"])))
    with pytest.raises(ValueError, match="LEVEL=PATH"):
        train(Config(**base, num_envs=2, start_states=starts("1-1", "1-2"), sil_coef=1.0, sil_init="x.json"))
    with pytest.raises(ValueError, match="single-level"):
        train(Config(**base, num_envs=2, start_states=starts("1-1", "1-2"), sil_coef=1.0, elite_dir="x",
                     elite_every=1))


def test_three_stages(tmp_path):
    ss = starts("1-2", "2-1")
    common = dict(seed=4, workers=2, num_envs=4, num_steps=32, device="cpu", start_states=ss)
    a, b, c = tmp_path / "A", tmp_path / "B", tmp_path / "C"
    train(Config(**common, out=str(a), frame_skip=4, total_frames=3000))
    train(Config(**common, out=str(b), init=str(a / "ckpt.pt"), frame_skip=2, pre_frames=3, lr=1e-4,
                 ent_coef=0.005, total_frames=1500))
    train(Config(**common, out=str(c), init=str(b / "ckpt.pt"), frame_skip=2, pre_frames=3, restart_prob=0.5,
                 focus=True, restart_noise=0.15, sil_coef=1.0, lr=1e-4, anneal_lr=False, ent_coef=0.005,
                 offset_eval_every=1, restart_mode="replay", total_frames=1500))
    rows = rows_of(c)
    for lvl in ("1-2", "2-1"):
        assert len(rows[-1]["levels"][lvl]["greedy_net_by_n"]) == 4  # offsets 0..3 on every level
    assert rows[-1]["greedy_evals"] == len(rows) * 2 * 4 + 2  # offsets each update, one greedy run at the end
    assert rows[-1]["chain_frames"] > rows[-1]["frames"]
    ck = torch.load(c / "best_robust.pt", weights_only=True)
    assert set(ck["goal_net_by_n"]) == {"1-2", "2-1"}
    _, cfg = load_agent(c / "best_robust.pt")
    assert cfg["start_states"] == ss

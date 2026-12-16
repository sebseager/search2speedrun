"""--restart-gate-clear: the share of demonstration restarts that use a --restart-clears state follows the
level-start clear share (env.py `extra_share`)."""
import json
from pathlib import Path

import pytest

from sml import scorer
from sml.rl.env import SmlEnv
from sml.rl.ppo import Config, split_trace, start_clear_share, train

from conftest import requires_rom

DEMO = Path(__file__).parent / "data" / "clear_1-1_skip2.json"  # a 1-1 clear at frame skip 2


def picks(env, n=200):
    """Pool indices of n demonstration restarts."""
    index = {id(s): j for j, s in enumerate(env.demo_pool)}
    seen, restore = [], env._restore
    env._restore = lambda snap, kind: (seen.append(index[id(snap)]), restore(snap, kind))[1]
    for _ in range(n):
        env.reset()
    return seen


def test_clear_share():
    ep = lambda n_clear, n: [(True, 1000)] * n_clear + [(False, 500)] * (n - n_clear)
    assert start_clear_share([]) == 0.0 and start_clear_share(ep(19, 19)) == 0.0  # fewer than 20 episodes
    assert start_clear_share(ep(25, 100)) == pytest.approx(0.25)


@requires_rom
def test_extra_share_picks_the_pool():
    trace = [int(m) for m in scorer.load_trace(DEMO)]
    pre_n, acts = split_trace(trace, 2, 0)
    d = (pre_n, acts, trace)
    env = SmlEnv(frame_skip=2, demo=d, extra_demos=(d,), demo_every=50, demo_restart_prob=1.0, seed=1)
    n0, n = env.demo_primary, len(env.demo_pool)
    assert n0 > 1 and n == 2 * n0
    both = picks(env)  # default: one uniform draw over the whole set
    assert min(both) < n0 <= max(both)
    env.extra_share = 0.0
    assert max(picks(env)) < n0  # only the first demonstration's states
    env.extra_share = 1.0
    assert min(picks(env)) >= n0  # only the extra demonstration's states
    env.extra_share = 0.25
    share = sum(j >= n0 for j in picks(env, 800)) / 800
    assert 0.18 < share < 0.32


@requires_rom
def test_default_draw_is_unchanged():
    """Without the gate, the restart draws use the random stream in the same way as a run with no gate."""
    trace = [int(m) for m in scorer.load_trace(DEMO)]
    pre_n, acts = split_trace(trace, 2, 0)
    d = (pre_n, acts, trace)
    a = SmlEnv(frame_skip=2, demo=d, extra_demos=(d,), demo_every=50, demo_restart_prob=1.0, seed=5)
    b = SmlEnv(frame_skip=2, demo=d, extra_demos=(d,), demo_every=50, demo_restart_prob=1.0, seed=5)
    want = []
    for _ in range(50):  # the old rule: one draw for the restart, one uniform index over the whole set
        assert b.rng.random() < 1.0
        want.append(int(b.rng.integers(len(b.demo_pool))))
    assert picks(a, 50) == want


@requires_rom
def test_trainer_sets_the_share_from_level_start_clears(tmp_path):
    train(Config(out=str(tmp_path / "r"), seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=20000, sil_init=str(DEMO), sil_coef=0.1, sil_gate_clear=0.5,
                 restart_clears=str(DEMO), restart_gate_clear=0.5, demo_restart_prob=0.5, restart_mode="state"))
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    assert rows[0]["extra_share"] == 0.0  # nothing has cleared from the start yet
    for a, b in zip(rows, rows[1:]):  # a row's share was set from the clear share before its update
        c = a.get("full_clear_rate", 0.0) if a.get("full_n", 0) >= 20 else 0.0
        assert b["extra_share"] == pytest.approx(min(1.0, c / 0.5), abs=1e-3)
    assert "restart-gate-clear" in json.loads((tmp_path / "r/config.json").read_text())["disclosure_demo"]


def test_gate_needs_restart_clears(tmp_path):
    with pytest.raises(ValueError, match="restart-gate-clear"):
        train(Config(out=str(tmp_path / "x"), restart_gate_clear=0.5))


@requires_rom
def test_demo_restart_gate_follows_the_clear_share(tmp_path):
    train(Config(out=str(tmp_path / "r"), seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=20000, sil_init=str(DEMO), demo_restart_prob=0.5,
                 demo_restart_gate=0.5, restart_mode="state"))
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    assert rows[0]["demo_p"] == 0.5  # nothing has cleared from the start yet: the full share
    for a, b in zip(rows, rows[1:]):  # a row's share was set from the clear share before its update
        c = a.get("full_clear_rate", 0.0) if a.get("full_n", 0) >= 20 else 0.0
        assert b["demo_p"] == pytest.approx(0.5 * max(0.0, 1 - c / 0.5), abs=1e-3)
    assert "demo-restart-gate" in json.loads((tmp_path / "r/config.json").read_text())["disclosure_demo"]


@requires_rom
def test_env_follows_a_changed_restart_probability():
    trace = [int(m) for m in scorer.load_trace(DEMO)]
    pre_n, acts = split_trace(trace, 2, 0)
    env = SmlEnv(frame_skip=2, demo=(pre_n, acts, trace), demo_every=50, demo_restart_prob=1.0, seed=1)
    env.reset()
    assert env.restart_kind == "demo"
    env.demo_restart_prob = 0.0  # what the trainer sets once level-start episodes clear
    for _ in range(20):
        env.reset()
        assert env.restart_kind == "start" and env.restart_from == 0


def test_demo_restart_gate_needs_restarts(tmp_path):
    with pytest.raises(ValueError, match="demo-restart-gate"):
        train(Config(out=str(tmp_path / "x"), demo_restart_gate=0.5))

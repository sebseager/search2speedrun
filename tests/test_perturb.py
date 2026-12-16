"""Tests for the perturbation suite (sml.rl.perturb): seeds, no-op settings, and frame accounting."""
from pathlib import Path

import numpy as np
import pytest

from sml import scorer
from sml.rl import perturb as P

from conftest import STATES, requires_rom

DATA = Path(__file__).parent / "data"
# A final policy of the paper (ours, 1-2, network 0, learner seed 1), from the stored results.
CKPT = P.RESULTS / "train/1-2/ours/net0-s1/ckpt.pt"
START = STATES / "start_1-2.state"


@pytest.fixture(scope="module")
def tape(emu):
    tr = scorer.load_trace(DATA / "tas_perframe.json")
    env = P.PerturbEnv(emu, frame_skip=1, max_frames=P.MAX_FRAMES)
    env.configure()
    return env, tr


@pytest.fixture(scope="module")
def policy(emu):
    if not (CKPT.exists() and START.exists()):
        pytest.skip("paper policy or start state not available")
    torch = pytest.importorskip("torch")
    from sml.rl.ppo import load_agent
    torch.set_num_threads(1)
    agent, cfg = load_agent(CKPT)
    env = P.PerturbEnv(emu, frame_skip=cfg["frame_skip"], max_frames=cfg["max_frames"], start_state=str(START),
                       cap_frames=P.train_cap(cfg, str(START), emu))
    env.configure()
    return env, agent


def run(env, ctl, delay=0, **cfg):
    env.configure(**cfg)
    if isinstance(ctl, np.ndarray):
        rec = P.run_tape(env, ctl, delay)
    else:
        rec = P.run_policy(env, ctl, delay)
    return rec, list(env.trace), list(env.requested)


def test_tape_unperturbed_matches_scorer(emu, tape):
    env, tr = tape
    s = scorer.score(emu, tr)
    rec, trace, _ = run(env, tr)
    assert rec["cleared"] and rec["goal"] == s.goal == 1577 and rec["goal_net"] == 1577
    assert trace == [int(m) for m in tr[:s.goal]]


@pytest.mark.parametrize("which", ["tape", "policy"])
def test_seeded_runs_are_deterministic(which, request):
    env, ctl = request.getfixturevalue(which)
    for cfg in ({"sticky_p": 0.25, "seed": [7, 2, 250, 3]}, {"lag_at": 301, "lag_k": 8, "seed": 1}):
        assert run(env, ctl, **cfg) == run(env, ctl, **cfg)
    a, b = run(env, ctl, sticky_p=0.25, seed=1), run(env, ctl, sticky_p=0.25, seed=2)
    assert a[1] != b[1]  # different seeds do perturb differently


@pytest.mark.parametrize("which", ["tape", "policy"])
def test_zero_strength_is_unperturbed(which, request):
    env, ctl = request.getfixturevalue(which)
    base = run(env, ctl)
    assert base[0]["cleared"]
    assert run(env, ctl, sticky_p=0.0, seed=123) == base
    for t in (1, 2, 3, 500, 501):
        rec, trace, req = run(env, ctl, lag_at=t, lag_k=0, seed=0)
        assert (rec, trace, req) == base


def test_lag_inserts_idle_frames_into_a_tape(tape):
    env, tr = tape
    rec, trace, req = run(env, tr, lag_at=100, lag_k=4)
    assert trace[:100] == [int(m) for m in tr[:100]]
    assert trace[100:104] == [0] * 4
    assert trace[104:110] == [int(m) for m in tr[100:106]]  # the tape resumes where it paused
    assert rec["injected"] == 4


@pytest.mark.parametrize("delay,cfg", [
    (0, {}), (8, {}), (17, {}), (45, {}),
    (0, {"lag_at": 400, "lag_k": 4}),   # at a policy step boundary (frame_skip 2 or 4)
    (0, {"lag_at": 401, "lag_k": 8}),   # in the middle of a policy step
    (0, {"sticky_p": 0.1, "seed": [1, 2, 100, 0]}),
])
def test_policy_run_replayed_as_tape_has_the_same_accounting(policy, delay, cfg):
    """The controller's own masks, replayed open loop through the tape path under the same
    perturbation, give the same emulated frames, outcome, goal, and net goal."""
    env, agent = policy
    rec_p, trace_p, req = run(env, agent, delay, **cfg)
    rec_t, trace_t, _ = run(env, np.asarray(req, np.uint8), delay, **cfg)
    assert trace_t == trace_p
    assert rec_t == rec_p
    assert rec_p["injected"] == delay + cfg.get("lag_k", 0)
    if rec_p["cleared"]:
        assert rec_p["goal_net"] == rec_p["goal"] - rec_p["injected"]
        assert rec_p["controlled_frames"] == rec_p["goal"] - rec_p["injected"]


@requires_rom
def test_train_cap_uses_the_runs_own_cap_for_the_level():
    """A run trained with --caps LEVEL=N must be tested at that cap: it sets the policy's time input."""
    from sml.rl.perturb import train_cap
    assert train_cap({"caps": "1-1=5000,3-1=9600"}, None) == 5000  # no start state = 1-1
    assert train_cap({"caps": "3-1=9600"}, None) == 0  # level not listed: the scaled default
    assert train_cap({"caps": "", "cap_frames": 700}, None) == 700  # a checkpoint that records its own cap
    assert train_cap({}, None) == 0


def test_goal_none_lists_a_policy_that_does_not_clear_without_noise(tmp_path):
    """goal=none: the policy is known to die noise-free; the check is that it does, and it is still tested."""
    (tmp_path / "list.txt").write_text("g a/p.pt name=x goal=none\ng a/q.pt name=y goal=1500\n")
    x, y = P.parse_list(tmp_path / "list.txt", tmp_path)
    assert x["no_clear"] and x["goal"] is None and not y["no_clear"] and y["goal"] == 1500
    (tmp_path / "bad.txt").write_text("g a/t.json goal=none\n")
    with pytest.raises(ValueError):
        P.parse_list(tmp_path / "bad.txt", tmp_path)


def test_goal_none_is_refused_for_a_policy_that_clears(policy):
    with pytest.raises(AssertionError):
        P.load_artifact({"group": "g", "kind": "policy", "path": str(CKPT), "name": "x", "goal": None,
                         "start": str(START), "no_clear": True})

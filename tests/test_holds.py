"""Hold lengths (--holds): the env holds a mask for frame_skip * mult frames, traces replay exactly, GAE
discounts each step by its own frame count, and a short training run writes a checkpoint load_agent rebuilds."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sml import scorer
from sml.rl.env import ACTIONS, N_VEC, SmlEnv, parse_holds
from sml.rl.ppo import Config, gae, load_agent, replay_clear, split_trace, train

from conftest import STATES

DATA = Path(__file__).parent / "data"
S11 = STATES / "start_1-1.state"


def test_parse_holds():
    assert parse_holds("") is None
    assert parse_holds("1,4,16") == (1, 4, 16)
    for bad in ("0,4", "4,4", "1,-2"):
        with pytest.raises(ValueError):
            parse_holds(bad)


def test_env_holds_and_reports_frames(emu):
    env = SmlEnv(emu, frame_skip=4, holds=(1, 4, 16), start_state=str(S11))
    assert env.n_actions == 24
    env.reset(0)
    for a, n in ((1, 4), (8 + 2, 16), (16 + 0, 64), (6, 4)):
        f0 = len(env.trace)
        o, _, done, info = env.step(a)
        assert not done and info["n_frames"] == n and len(env.trace) - f0 == n
        assert set(env.trace[f0:]) == {ACTIONS[a % 8]}
        assert o["vec"].shape == (N_VEC,) and o["vec"][13:].tolist() == [float(i == a % 8) for i in range(8)]
    assert env.actions == [1, 10, 16, 6]


def test_default_env_unchanged(emu):
    env = SmlEnv(emu, frame_skip=4, start_state=str(S11))
    assert env.holds == (1,) and env.n_actions == len(ACTIONS)
    env.reset(0)
    assert env.step(3)[3]["n_frames"] == 4


def test_noisy_episode_replays_exactly(emu):
    """Action noise draws from all 24 actions; the recorded actions replay to the same trace."""
    kw = dict(frame_skip=4, holds=(1, 4, 16), start_state=str(S11), cap_frames=1500)
    env = SmlEnv(emu, action_noise=0.5, seed=7, **kw)
    env.reset(0)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        _, _, done, _ = env.step(int(rng.choice(8, p=[.05, .3, .3, .1, .15, .04, .03, .03])))
    trace, acts, result = list(env.trace), list(env.actions), dict(env.result)
    assert max(acts) >= 8  # noise drew long holds the policy never asked for
    env2 = SmlEnv(emu, **kw)
    env2.reset(0)
    for a in acts:
        env2.step(a)
    assert env2.done and env2.trace == trace and env2.result == result


def test_replay_clear_with_holds(emu):
    """A clear in frame skip 2, rewritten with 4x holds where it can be, replays to the same trace and its SIL
    returns discount each step by gamma_frame ** (its frames)."""
    trace = [int(m) for m in scorer.load_trace(DATA / "clear_1-1_skip2.json")]
    pre_n, acts2 = split_trace(trace, 2, 0)
    acts, i = [], 0
    while i < len(acts2):
        if i + 4 <= len(acts2) and len(set(acts2[i:i + 4])) == 1:
            acts.append(acts2[i] + 8)
            i += 4
        else:
            acts.append(acts2[i])
            i += 1
    assert any(a >= 8 for a in acts)
    env = SmlEnv(emu, frame_skip=2, holds=(1, 4))
    gf = 0.999
    rep = replay_clear(env, pre_n, acts, gf ** 2, trace)
    assert rep is not None and rep[4] == len(trace) and len(rep[3]) == len(acts)
    env.reset(pre_n)
    rews, lens = [], []
    for a in acts:
        _, r, _, info = env.step(a)
        rews.append(r)
        lens.append(info["n_frames"])
    assert env.trace == trace
    g, want = 0.0, []
    for r, n in zip(reversed(rews), reversed(lens)):
        g = r + gf ** n * g
        want.append(g)
    np.testing.assert_allclose(rep[3], want[::-1], rtol=1e-5)


def test_gae_per_step_discount():
    # One env, three steps of 4, 16, and 64 frames; the episode ends after step 1 (done flag on step 2).
    gf, lam = 0.99, 0.9
    r = torch.tensor([[1.0], [2.0], [3.0]])
    v = torch.tensor([[0.5], [0.25], [0.125]])
    dones = torch.tensor([[0.0], [0.0], [1.0]])
    nv, nd = torch.tensor([4.0]), torch.tensor([0.0])
    g = torch.tensor([[gf ** 4], [gf ** 16], [gf ** 64]])
    adv = gae(r, v, dones, nv, nd, g, lam)
    d2 = 3.0 + gf ** 64 * 4.0 - 0.125
    d1 = 2.0 - 0.25  # next state is terminal
    d0 = 1.0 + gf ** 4 * 0.25 - 0.5
    a1 = d1
    a0 = d0 + gf ** 4 * lam * a1
    torch.testing.assert_close(adv[:, 0], torch.tensor([a0, a1, d2]))
    # a float gamma gives the fixed-step GAE
    adv_f = gae(r, v, dones, nv, nd, gf ** 4, lam)
    torch.testing.assert_close(adv_f[:, 0], torch.tensor([d0 + gf ** 4 * lam * d1, d1, 3.0 + gf ** 4 * 4.0 - 0.125]))


def test_training_minimal(tmp_path, emu):
    cfg = Config(out=str(tmp_path / "a"), seed=3, workers=2, num_envs=8, frame_skip=4, device="cpu",
                 eval_every=5, total_frames=60_000, holds="1,4,16", start_state=str(S11))
    train(cfg)
    rows = [json.loads(x) for x in (tmp_path / "a/progress.jsonl").read_text().splitlines()]
    assert rows[-1]["frames"] >= 60_000
    for row in rows:
        assert len(row["hold_decisions"]) == 3 and abs(sum(row["hold_decisions"]) - 1) < 1e-3
        assert len(row["hold_frames"]) == 3 and abs(sum(row["hold_frames"]) - 1) < 1e-3
    agent, c = load_agent(tmp_path / "a/ckpt.pt")
    assert c["holds"] == "1,4,16" and agent.actor.out_features == 24
    if (tmp_path / "a/best_greedy.pt").exists():
        assert load_agent(tmp_path / "a/best_greedy.pt")[0].actor.out_features == 24
    with pytest.raises(ValueError, match="--holds"):  # --init needs the same holds
        train(dataclasses.replace(cfg, out=str(tmp_path / "b"), holds="", init=str(tmp_path / "a/ckpt.pt")))
    with pytest.raises(ValueError, match="not supported with --holds"):
        train(dataclasses.replace(cfg, out=str(tmp_path / "c"), sil_coef=1.0, sil_init=str(DATA / "first_clear.json")))

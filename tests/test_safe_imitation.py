"""--safe-coef: imitation of the safe clear, weighted by where the policy's own training episodes fail."""
import json
from pathlib import Path

import numpy as np
import pytest

from sml import scorer
from sml.rl.env import SmlEnv
from sml.rl.ppo import Config, bin_hazards, demo_steps, safe_weights, split_trace, train

from conftest import requires_rom

DEMO = Path(__file__).parent / "data" / "clear_1-1_skip2.json"  # a 1-1 clear at frame skip 2


def test_bin_hazards():
    assert bin_hazards([], 100, 1).tolist() == [0.0]
    # 10 level-start episodes: 6 clear at x 950, 3 die at x 430, 1 dies at x 120
    eps = [(50, 950, False)] * 6 + [(50, 430, True)] * 3 + [(50, 120, True)]
    h = bin_hazards(eps, 100, 1)
    assert len(h) == 10
    assert h[0] == 0.0 and h[1] == pytest.approx(1 / 10)  # all 10 reached bins 0 and 1; one failed in bin 1
    assert h[4] == pytest.approx(3 / 9) and h[2] == h[3] == 0.0  # 9 reached bin 4, 3 failed there
    assert h[5:].tolist() == [0.0] * 5
    # restart episodes that begin past a bin do not count as having reached it
    eps += [(500, 950, False)] * 10
    h2 = bin_hazards(eps, 100, 1)
    assert h2[4] == pytest.approx(3 / 9) and h2[1] == pytest.approx(1 / 10)
    # a restart that begins inside a bin and fails in it counts there
    h3 = bin_hazards(eps + [(410, 440, True)], 100, 1)
    assert h3[4] == pytest.approx(4 / 10)
    # too few episodes reached the bin: 0
    assert bin_hazards(eps, 100, 10)[4] == 0.0 and bin_hazards(eps, 100, 9)[4] == pytest.approx(3 / 9)


def test_safe_weights():
    h = np.array([0.0, 0.05, 0.0, 0.0, 0.3])
    xs = np.array([10, 150, 260, 310, 399, 450, 520, 900])
    w = safe_weights(xs, h, 100, 0.1)
    # own bin or the next bin: x 10 sees bin 1 (0.05); x 310 and 399 see bin 4 (0.3, capped at 1)
    assert w.tolist() == pytest.approx([0.5, 0.5, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert safe_weights(xs, np.zeros(1), 100, 0.1).tolist() == [0.0] * 8  # no hazard yet: no imitation


@requires_rom
def test_demo_steps_and_start_progress():
    trace = [int(m) for m in scorer.load_trace(DEMO)]
    pre_n, acts = split_trace(trace, 2, 0)
    env = SmlEnv(frame_skip=2)
    g, v, a, x = demo_steps(env, trace, 0)
    assert len(g) == len(v) == len(a) == len(x) == len(acts) and a.tolist() == list(acts)
    assert x[0] == env.x0 and x[-1] > x[0] and (np.diff(x) > -40).all()  # x before each step, from the start
    assert env.result["cleared"] and env.result["start_progress"] == env.x0
    with pytest.raises(ValueError):
        demo_steps(env, trace[:400], 0)
    d = (pre_n, acts, trace)
    env = SmlEnv(frame_skip=2, demo=d, demo_every=50, demo_restart_prob=1.0, seed=2)
    env.reset()
    k = env.restart_from
    for a_ in acts[k // 2:]:
        _, _, done, info = env.step(a_)
    assert done and info["cleared"] and info["start_progress"] == x[k // 2]  # a restart reports where it began


@requires_rom
def test_trainer_runs_the_term_and_logs_it(tmp_path):
    train(Config(out=str(tmp_path / "r"), seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=30000, sil_init=str(DEMO), demo_restart_prob=0.5,
                 restart_mode="state", safe_coef=0.5, safe_min=3, safe_bin=128))
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    assert all({"safe_hot", "safe_wsum", "safe_loss", "safe_bins"} <= set(r) for r in rows)
    hot = [r for r in rows if r["safe_hot"] > 0]
    assert hot, "an untrained policy fails somewhere, so some steps of the clear get weight"
    assert all(r["safe_loss"] is not None and r["safe_loss"] > 0 and r["safe_bins"] for r in hot)
    assert all(r["safe_loss"] is None for r in rows if r["safe_hot"] == 0)
    assert "safe-coef" in json.loads((tmp_path / "r/config.json").read_text())["disclosure_safe"]


def test_safe_needs_a_clear(tmp_path):
    with pytest.raises(ValueError, match="safe-coef"):
        train(Config(out=str(tmp_path / "x"), safe_coef=0.5))

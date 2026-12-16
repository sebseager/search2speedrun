"""--sil-recent: the SIL buffer holds the policy's own steps of its most recent clearing episodes."""
import json
from pathlib import Path

import pytest

from sml.rl.ppo import Config, train

from conftest import requires_rom

DEMO = Path(__file__).parent / "data" / "clear_1-1_skip2.json"  # a 1-1 clear at frame skip 2


def rows_of(d):
    return [json.loads(x) for x in (d / "progress.jsonl").read_text().splitlines()]


@requires_rom
def test_recent_buffer_holds_own_steps_without_replay_and_the_demo_ages_out(tmp_path):
    base = dict(seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu", eval_every=10 ** 9,
                total_frames=40000, sil_init=str(DEMO), sil_coef=0.01, demo_restart_prob=0.9, restart_mode="state")
    train(Config(out=str(tmp_path / "r"), sil_recent=True, sil_recent_steps=60, **base))
    rows = rows_of(tmp_path / "r")
    first, last = rows[0], rows[-1]
    assert "init" in first["sil_src"] or first["sil_entries"] > 1  # the demo seeds the buffer
    assert set(last["sil_src"]) == {"own"} and last["sil_entries"] >= 1  # and ages out: only own clears are left
    # first in, first out by steps: under the cap plus one entry (the newest entry always stays)
    assert 1 <= last["sil_steps"] < 60 + 900  # an episode here is under 900 steps
    assert last["sil_replay_frames"] == 0  # own clears are taken from the rollout, not replayed
    assert "sil-recent" in json.loads((tmp_path / "r/config.json").read_text())["disclosure_sil"]
    # the default buffer keeps the fastest clears, sorted, and pays a replay for each own clear it takes
    train(Config(out=str(tmp_path / "t"), sil_top=3, **base))
    top = rows_of(tmp_path / "t")[-1]
    assert top["sil_goals"] == sorted(top["sil_goals"]) and "sil_steps" not in top


@requires_rom
@pytest.mark.parametrize("sticky", [0.0, 0.25])
def test_rollout_steps_equal_a_replay_of_the_episode(tmp_path, sticky):
    """Each clear taken from the rollout is replayed: observations, actions, and returns must match (the check
    raises inside train). Restarted episodes give their own steps only; sticky actions change the executed masks."""
    train(Config(out=str(tmp_path / "c"), seed=5, workers=2, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=30000, sil_init=str(DEMO), sil_coef=0.01, demo_restart_prob=0.9,
                 restart_mode="state", sticky=sticky, sil_recent=True, sil_recent_check=True))
    assert rows_of(tmp_path / "c")[-1]["sil_checked"] >= 3


def test_recent_buffer_needs_imitation_and_no_elite_dir(tmp_path):
    with pytest.raises(ValueError, match="--sil-recent"):
        train(Config(out=str(tmp_path / "a"), sil_recent=True))
    with pytest.raises(ValueError, match="--sil-recent"):
        train(Config(out=str(tmp_path / "b"), sil_recent=True, sil_coef=0.1, elite_dir=str(tmp_path / "e")))

"""--sil-gate-clear: the imitation weight is scaled by max(0, 1 - c / T), c = recent level-start clear share."""
import json
from pathlib import Path

import pytest

from sml.rl.ppo import Config, success_gate, train

from conftest import requires_rom

DEMO = Path(__file__).parent / "data" / "clear_1-1_skip2.json"  # a 1-1 clear at frame skip 2


def test_gate_factor():
    ep = lambda n_clear, n: [(True, 1000)] * n_clear + [(False, 500)] * (n - n_clear)
    assert success_gate([], 0.5) == 1.0
    assert success_gate(ep(19, 19), 0.5) == 1.0  # fewer than 20 level-start episodes: the share counts as 0
    assert success_gate(ep(0, 100), 0.5) == 1.0
    assert success_gate(ep(25, 100), 0.5) == pytest.approx(0.5)
    assert success_gate(ep(50, 100), 0.5) == 0.0
    assert success_gate(ep(90, 100), 0.5) == 0.0  # never negative
    assert success_gate(ep(10, 100), 0.2) == pytest.approx(0.5)


@requires_rom
def test_weight_stays_on_while_nothing_clears(tmp_path):
    train(Config(out=str(tmp_path / "r"), seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=20000, sil_init=str(DEMO), sil_coef=0.1, sil_gate_clear=0.5,
                 demo_restart_prob=0.5, restart_mode="state"))
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    for a, b in zip(rows, rows[1:]):  # each row's weight is the one its update used: set from the share before it
        c = a.get("full_clear_rate", 0.0) if a.get("full_n", 0) >= 20 else 0.0
        assert b["sil_w"] == pytest.approx(0.1 * max(0.0, 1 - c / 0.5), abs=1e-4)
    assert rows[0]["sil_w"] == pytest.approx(0.1)
    assert "sil-gate-clear" in json.loads((tmp_path / "r/config.json").read_text())["disclosure_sil"]


def test_gate_needs_imitation(tmp_path):
    with pytest.raises(ValueError, match="sil-gate-clear"):
        train(Config(out=str(tmp_path / "x"), sil_gate_clear=0.5))
    with pytest.raises(ValueError, match="sil-gate-clear"):
        train(Config(out=str(tmp_path / "y"), sil_coef=0.1, sil_gate_clear=-1))


@requires_rom
def test_gate_start_delays_imitation(tmp_path):
    train(Config(out=str(tmp_path / "r"), seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=24000, sil_init=str(DEMO), sil_coef=0.1, sil_gate_clear=0.5,
                 sil_gate_start=10000, demo_restart_prob=0.5, restart_mode="state"))
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    assert rows[0]["sil_w"] == 0 and rows[0]["sil_pos_frac"] is None  # no imitation step before the start
    for a, b in zip(rows, rows[1:]):  # a row's weight was set from the frames before its update
        assert (b["sil_w"] > 0) == (a["frames"] >= 10000)
    on = [r for r in rows if r["sil_w"] > 0]
    assert len(on) >= 2 and all(r["sil_pos_frac"] is not None for r in on)
    assert "sil-gate-start" in json.loads((tmp_path / "r/config.json").read_text())["disclosure_sil"]


def test_gate_start_needs_gate(tmp_path):
    with pytest.raises(ValueError, match="sil-gate-start"):
        train(Config(out=str(tmp_path / "z"), sil_coef=0.1, sil_gate_start=1000))

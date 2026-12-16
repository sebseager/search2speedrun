"""--sil-fade-frames: the imitation weight falls linearly to 0, then imitation and its replays stop."""
import json
from pathlib import Path

import pytest

from sml.rl.ppo import Config, train

from conftest import requires_rom

DEMO = Path(__file__).parent / "data" / "clear_1-1_skip2.json"  # a 1-1 clear at frame skip 2


@requires_rom
def test_weight_falls_to_zero_and_imitation_stops(tmp_path):
    train(Config(out=str(tmp_path / "r"), seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=40000, sil_init=str(DEMO), sil_coef=0.1, sil_fade_frames=20000,
                 demo_restart_prob=0.9, restart_mode="state"))
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    w = [r["sil_w"] for r in rows]
    assert w[0] == pytest.approx(0.1) and w == sorted(w, reverse=True) and w[-1] == 0  # linear from frame 0, then 0
    for a, b in zip(rows, rows[1:]):  # each row's weight is the one its update used: set from the frames before it
        assert b["sil_w"] == pytest.approx(0.1 * max(0.0, 1 - a["frames"] / 20000), abs=1e-6)
    on, off = [r for r in rows if r["sil_w"] > 0], [r for r in rows if r["sil_w"] == 0]
    assert len(on) >= 2 and len(off) >= 2
    assert all(r["sil_pos_frac"] is not None for r in on)  # the imitation step runs while the weight is positive
    assert all(r["sil_pos_frac"] is None for r in off)  # and not after
    assert len({r["sil_replay_frames"] for r in off}) == 1  # no own clear is replayed for the buffer after the fade
    assert "sil-fade-frames" in json.loads((tmp_path / "r/config.json").read_text())["disclosure_sil"]


def test_fade_needs_imitation(tmp_path):
    with pytest.raises(ValueError, match="sil-fade-frames"):
        train(Config(out=str(tmp_path / "x"), sil_fade_frames=1000))
    with pytest.raises(ValueError, match="sil-fade-frames"):
        train(Config(out=str(tmp_path / "y"), sil_coef=0.1, sil_fade_frames=-1))

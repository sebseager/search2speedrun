"""--ckpt-marks: a copy of the checkpoint is kept at the first update that reaches each frame mark."""
import torch

from sml.rl.ppo import Config, mark_name, parse_marks, train

from conftest import requires_rom


def test_mark_names_and_parsing():
    assert parse_marks("10e6, 5e6,") == [5e6, 10e6]
    assert mark_name(5e6) == "ckpt_5M.pt" and mark_name(2.5e6) == "ckpt_2.5M.pt"


@requires_rom
def test_marks_keep_checkpoints_at_their_frames(tmp_path):
    out = tmp_path / "r"
    # 4 envs x 64 steps x frame skip 2 = 512 frames per update; marks at 600 and 1,500 frames
    train(Config(out=str(out), seed=0, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=10 ** 9, total_frames=2048, ckpt_marks="600,1500"))
    a, b = torch.load(out / mark_name(600), weights_only=True), torch.load(out / mark_name(1500), weights_only=True)
    assert 600 <= a["frames"] < 600 + 512 and a["update"] == 2
    assert 1500 <= b["frames"] < 1500 + 512 and b["update"] == 3
    assert not torch.equal(a["model"]["actor.weight"], b["model"]["actor.weight"])
    assert (out / "ckpt.pt").exists()

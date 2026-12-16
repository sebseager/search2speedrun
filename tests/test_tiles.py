"""Tile classes (sml.rl.tiles) and the Agent's optional inputs (--obs-tiles, --no-obs-time)."""
import numpy as np
import pytest
import torch

from sml.rl import tiles
from sml.rl.ppo import N_VEC, V_TIME, Agent, agent_size, load_agent


def test_class_table():
    c = tiles.CLASS
    assert c.shape == (256,) and c.dtype == np.uint8
    assert set(np.unique(c)) == {tiles.EMPTY, tiles.SOLID, tiles.HAZARD}
    assert (c[:0x60] == tiles.EMPTY).all()
    assert c[0x2C] == tiles.EMPTY  # sky
    for i in (0x60, 0x61, 0x63, 0x64, 0x69, 0x7F, 0x81, 0x82):  # stood on in the development levels
        assert c[i] == tiles.SOLID
    assert c[0xF4] == tiles.EMPTY  # coin
    assert c[0xED] == tiles.HAZARD  # spikes
    assert np.flatnonzero((np.arange(256) >= 0x60) != (c != tiles.EMPTY)).tolist() == [0xF4]  # the only exception


def batch(n=3):
    g = torch.randint(0, 256, (n, 4, 16, 20), dtype=torch.uint8)
    return g, torch.rand(n, N_VEC)


def test_sem_hides_raw_background_ids():
    torch.manual_seed(0)
    a = Agent(obs_tiles="sem")
    assert not hasattr(a, "emb_bg")
    g, v = batch()
    g2 = g.clone()
    for k in (0, 2):  # swap each background id for another id of the same class
        bg = g2[:, k].long()
        g2[:, k] = torch.where(bg < 0x60, 0x2C, torch.where(bg == 0xED, 0xED, torch.where(bg == 0xF4, 0x2C, 0x60)))
    assert torch.equal(a.features(g, v), a.features(g2, v))
    g3 = g.clone()
    g3[:, 0] = 0x60  # every background tile solid: a different input
    assert not torch.equal(a.features(g, v), a.features(g3, v))


@pytest.mark.parametrize("mode", ["raw", "sem", "raw+sem"])
def test_no_obs_time(mode):
    torch.manual_seed(0)
    g, v = batch()
    v2 = v.clone()
    v2[:, V_TIME] += 0.5
    off, on = Agent(obs_tiles=mode, obs_time=False), Agent(obs_tiles=mode)
    assert torch.equal(off.features(g, v), off.features(g, v2))
    assert not torch.equal(on.features(g, v), on.features(g, v2))
    assert v[0, V_TIME] != 0  # the input is not changed in place


def test_mode_travels_with_checkpoint(tmp_path):
    a = Agent(obs_tiles="raw+sem", obs_time=False)
    cfg = {"emb": 8, "hidden": 256, "obs_tiles": "raw+sem", "obs_time": False, "frame_skip": 4}
    torch.save({"model": a.state_dict(), "config": cfg}, tmp_path / "m.pt")
    b, _ = load_agent(tmp_path / "m.pt")
    assert (b.obs_tiles, b.obs_time) == ("raw+sem", False)
    assert torch.equal(b.tile_class, torch.as_tensor(tiles.CLASS, dtype=torch.long))
    old = {"emb": 8, "hidden": 256}  # a checkpoint from before the input modes
    assert agent_size(old) == {"emb": 8, "hidden": 256, "obs_tiles": "raw", "obs_time": True, "holds": ""}
    torch.save({"model": Agent().state_dict(), "config": old}, tmp_path / "old.pt")
    c, _ = load_agent(tmp_path / "old.pt")
    assert (c.obs_tiles, c.obs_time) == ("raw", True)

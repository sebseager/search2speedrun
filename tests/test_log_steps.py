"""explore.py --log-steps: the step log does not change the search, holds every exploring step once, and replays
exactly from a segment's start."""
import json
from pathlib import Path

import numpy as np

from sml.rl import explore as X
from sml.rl.env import SmlEnv

from conftest import requires_rom
from test_togo import near_goal_state


def load_steps(folder: Path) -> list[dict]:
    """Every shard of a steps folder, as one dict of arrays per shard."""
    shards = []
    for f in sorted(folder.glob("w*.npz")):
        with np.load(f) as z:
            shards.append({k: z[k] for k in z.files})
    return shards


def segments(shards: list[dict]) -> list[tuple]:
    """Each segment as (actions, frames, progress, ends, rewards, first vec, final vec), as bytes to compare."""
    out = []
    for s in shards:
        b = np.flatnonzero(s["seg_start"]).tolist() + [len(s["action"])]
        for k, (i, j) in enumerate(zip(b[:-1], b[1:])):
            out.append(tuple(a.tobytes() for a in (s["action"][i:j], s["frames"][i:j], s["progress"][i:j],
                                                   s["end"][i:j], s["reward"][i:j], s["vec"][i],
                                                   s["final_vec"][k])))
    return sorted(out)


@requires_rom
def test_log_steps_does_not_change_the_search(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SHARD_ROWS", 300)  # several shards per worker
    start = near_goal_state(tmp_path / "near.state")

    def run(out, restore, **kw):
        a = X.parser().parse_args(["--start-state", start, "--out", str(tmp_path / out), "--restore", restore,
                                   "--iters", "96", "--round-size", "16", "--explore-steps", "32", "--seed", "3",
                                   "--cell-ground", "only", "--togo"])
        for k, v in kw.items():
            setattr(a, k, v)
        r = X.run(a)
        rows = [json.loads(x) for x in (tmp_path / out / "progress.jsonl").read_text().splitlines()]
        strip = {k: (e["actions"], e["frames"], e["chosen"]) for k, e in r["archive"].items()}
        return r, [{k: v for k, v in x.items() if k not in ("wall_s", "logged_steps")} for x in rows], strip

    for restore in ("state", "replay"):
        off = run(f"off-{restore}", restore)
        on = run(f"on-{restore}", restore, log_steps=True)
        on2 = run(f"on2-{restore}", restore, log_steps=True, workers=2)
        assert off[1] == on[1] == on2[1] and off[2] == on[2] == on2[2] and off[0]["summary"]["clears"] > 0
        assert not (tmp_path / f"off-{restore}/steps").exists()
        s = on[0]["summary"]
        one, two = load_steps(tmp_path / f"on-{restore}/steps"), load_steps(tmp_path / f"on2-{restore}/steps")
        assert len(one) > 1 and len(two) > 2  # several shards; workers write their own
        assert not [f for f in (tmp_path / f"on2-{restore}/steps").iterdir() if f.name.startswith(".")]
        n = sum(len(x["action"]) for x in one)
        assert n == s["logged_steps"] == on2[0]["summary"]["logged_steps"]
        assert sum(int(x["frames"].sum()) for x in one) == s["explored_frames"]  # every exploring step, once
        assert sum(int(x["seg_start"].sum()) for x in one) == s["iterations"]  # one segment per iteration
        assert sum(int((x["end"] == 1).sum()) for x in one) == s["clears"]
        assert segments(one) == segments(two)  # the same steps, whatever the worker count
        meta = json.loads((tmp_path / f"on-{restore}/steps/meta.json").read_text())
        assert meta["format"] == "sml-steps-v1" and meta["frame_skip"] == 4 and meta["shards_complete"] is True
        x = one[0]
        assert x["grid"].dtype == np.uint8 and x["action"].dtype == np.uint8 and x["seg_start"][0]
        assert x["final_grid"].shape[0] == x["seg_start"].sum()


@requires_rom
def test_a_logged_segment_replays_exactly(tmp_path):
    """Run --restore state with --log-steps. For each segment whose first observation is that of an archive
    entry (rebuilt by replaying the entry's actions in a fresh env), replay the segment's actions from there and
    compare every observation, frame count, progress, end code, reward, and the final observation."""
    start = near_goal_state(tmp_path / "near.state")
    a = X.parser().parse_args(["--start-state", start, "--out", str(tmp_path / "r"), "--restore", "state",
                               "--iters", "64", "--round-size", "16", "--explore-steps", "32", "--seed", "5",
                               "--log-steps"])
    r = X.run(a)
    env = SmlEnv(start_state=start, frame_skip=4)
    starts = {}  # first observation (bytes) -> the actions that reach it
    for e in r["archive"].values():
        o = env.reset(0)
        for act in e["actions"]:
            o = env.step(act)[0]
        starts.setdefault(o["grid"].tobytes() + o["vec"].tobytes(), e["actions"])
    checked = mid = 0
    for s in load_steps(tmp_path / "r/steps"):
        b = np.flatnonzero(s["seg_start"]).tolist() + [len(s["action"])]
        for k, (i, j) in enumerate(zip(b[:-1], b[1:])):
            prefix = starts.get(s["grid"][i].tobytes() + s["vec"][i].tobytes())
            if prefix is None:
                continue
            o = env.reset(0)
            for act in prefix:
                o = env.step(act)[0]
            for t in range(i, j):
                assert np.array_equal(o["grid"], s["grid"][t]) and np.array_equal(o["vec"], s["vec"][t])
                p0 = env.max_prog
                o, rew, done, info = env.step(int(s["action"][t]))
                code = 0 if not done else {"clear": 1, "death": 2, "cap": 3}[info["outcome"]]
                assert (info["n_frames"], env.max_prog - p0, code) == (s["frames"][t], s["progress"][t], s["end"][t])
                assert np.float32(rew) == s["reward"][t]
                assert done == (t == j - 1 and s["end"][t] != 0)
            assert np.array_equal(o["grid"], s["final_grid"][k]) and np.array_equal(o["vec"], s["final_vec"][k])
            checked += 1
            mid += len(prefix) > 0
    assert checked >= 16 and mid >= 5  # segments from the level start and from cells further on


def test_shard_files_appear_only_when_complete(tmp_path):
    """The writer renames a finished temp file; nothing else is ever under a shard's name."""
    X._LOG = {"dir": tmp_path, "wid": 7, "n": 0, "rows": [], "finals": []}
    try:
        obs = {"grid": np.ones((4, 16, 20), np.uint8), "vec": np.zeros(21, np.float32)}
        X._LOG["rows"] += [(obs, 1, 4, 3, 0, 0.01, True), (obs, 2, 4, 0, 2, -5.0, False)]
        X._LOG["finals"].append(obs)
        X.flush_steps()
        X.flush_steps()  # nothing left: no empty shard
        assert [f.name for f in tmp_path.iterdir()] == ["w7-00000.npz"]
        with np.load(tmp_path / "w7-00000.npz") as z:
            assert z["action"].tolist() == [1, 2] and z["end"].tolist() == [0, 2] and z["seg_start"].tolist() == [1, 0]
            assert z["reward"].dtype == np.float32 and z["final_grid"].shape == (1, 4, 16, 20)
    finally:
        X._LOG = None

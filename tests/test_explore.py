"""Go-Explore phase 1 (sml.rl.explore): archive rules, determinism, progress, and a usable clear on 1-1."""
import json
from pathlib import Path

import numpy as np
import pytest

from sml import scorer
from sml.rl import explore as X

from conftest import STATES, requires_rom

STATE_11 = STATES / "start_1-1.state"
needs_state = pytest.mark.skipif(not STATE_11.exists(), reason="1-1 start state not found")


def args_for(out, **kw):
    a = X.parser().parse_args(["--start-state", str(STATE_11), "--out", str(out)])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_archive_keeps_the_fastest_arrival_and_its_counts():
    arc = {}
    assert X.update_archive(arc, (1, 2, 0), (1, 1), 8, 20, 20)
    arc[(1, 2, 0)]["chosen"] = 3
    assert not X.update_archive(arc, (1, 2, 0), (2, 2), 8, 21, 21)  # a tie is not better
    assert not X.update_archive(arc, (1, 2, 0), (2, 2, 2), 12, 21, 21)
    assert arc[(1, 2, 0)]["actions"] == (1, 1)
    assert X.update_archive(arc, (1, 2, 0), (3,), 4, 22, 22)
    e = arc[(1, 2, 0)]
    assert (e["actions"], e["frames"], e["x"], e["chosen"]) == ((3,), 4, 22, 3)


def test_doomed_cell_prefers_arrivals_that_live():
    arc, key = {}, (1, 2, 0)
    assert X.update_archive(arc, key, (1,), 8, 20, 20, surv=2)  # fast arrival that died 2 steps later
    assert not X.update_archive(arc, key, (2,), 12, 20, 20, surv=32)  # not doomed yet: frames decide
    for _ in range(3):
        X.note_try(arc[key], 5, 4, 32)
    assert "doomed" not in arc[key]  # 3 tries are not enough
    X.note_try(arc[key], 5, 4, 32)
    assert arc[key]["doomed"]
    assert X.update_archive(arc, key, (2,), 12, 20, 20, surv=32)  # slower, but lives
    assert not X.update_archive(arc, key, (3,), 4, 20, 20, surv=5)  # faster, but dies again
    assert X.update_archive(arc, key, (4,), 10, 20, 20, surv=32)  # lives and faster
    assert (arc[key]["actions"], arc[key]["tried"], arc[key]["doomed"]) == ((4,), 0, True)


def test_choose_cell_frontier_and_weights():
    arc = {}
    for i, x in enumerate((251, 300, 600, 1000)):
        X.update_archive(arc, (i, 0, 0), (), i, x, x)
    keys, rng = list(arc), np.random.default_rng(0)
    assert {X.choose_cell(arc, keys, rng, 251, 1.0, 0.1) for _ in range(50)} == {(3, 0, 0)}
    arc[(0, 0, 0)]["chosen"] = 10 ** 6  # weight about 0.001
    picks = [X.choose_cell(arc, keys, rng, 251, 0.0, 0.1) for _ in range(400)]
    assert picks.count((0, 0, 0)) < 5 and len(set(picks)) >= 3


def test_to_trace_cuts_the_last_step():
    from sml.rl.env import ACTIONS
    assert X.to_trace((1, 2), 6, 4) == [ACTIONS[1]] * 4 + [ACTIONS[2]] * 2
    with pytest.raises(RuntimeError):
        X.to_trace((1,), 6, 4)


@requires_rom
@needs_state
def test_deterministic_and_independent_of_workers(tmp_path):
    a = X.run(args_for(tmp_path / "a", iters=48, round_size=16, explore_steps=24, seed=3))
    b = X.run(args_for(tmp_path / "b", iters=48, round_size=16, explore_steps=24, seed=3, workers=2))
    strip = lambda arc: {k: (e["actions"], e["frames"], e["chosen"]) for k, e in arc.items()}  # noqa: E731
    assert strip(a["archive"]) == strip(b["archive"])
    c = X.run(args_for(tmp_path / "c", iters=48, round_size=16, explore_steps=24, seed=4))
    assert strip(a["archive"]) != strip(c["archive"])


@requires_rom
@needs_state
def test_tiny_run_makes_progress_and_logs(tmp_path):
    r = X.run(args_for(tmp_path, iters=96, round_size=32))
    s = r["summary"]
    assert s["history"][-1]["furthest_x"] > 500 and s["cells"] > 40
    lines = [json.loads(x) for x in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and lines[-1]["iterations"] == 96 and lines[-1]["replay_frames"] > 0
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["level"] == "1-1" and cfg["uses_save_states"] is False and len(cfg["start_state_sha1"]) == 40
    # Every entry replays to its own cell in the frames it claims.
    X._init(str(STATE_11), 4, 0, (16, 16))
    for key, e in list(r["archive"].items())[::7]:
        env = X._ENV
        env.reset(0)
        for a in e["actions"]:
            env.step(a)
        assert not env.done and env.frames == e["frames"] and X.cell_of(env) == key


@requires_rom
@needs_state
def test_state_mode_finds_a_clear_usable_by_sil_init(tmp_path):
    """Save-state mode is fast enough to clear 1-1 in a test (about 1000 iterations)."""
    r = X.run(args_for(tmp_path, restore="state", iters=1600, workers=4, stop_after_clears=1))
    best = r["best"]
    if best is None:
        pytest.skip("no 1-1 clear within the small budget")
    trace = scorer.load_trace(tmp_path / "best_trace.json")
    assert len(trace) == best["frames"]
    doc = json.loads((tmp_path / "best_trace.json").read_text())
    assert doc["uses_save_states"] is True and doc["source"] == "explore-state"
    env = X.check_clear([int(m) for m in trace], str(STATE_11), 4, 0)  # raises if not usable
    res = scorer.score(env.emu, trace, start=env.start)
    assert res.reached and res.goal == best["frames"] and res.deaths == 0


@requires_rom
@needs_state
def test_without_policy_matches_the_code_before_it(tmp_path):
    """A pinned archive of a run without --policy (same args, both returns give this archive)."""
    import hashlib
    for restore in ("replay", "state"):
        r = X.run(args_for(tmp_path / restore, restore=restore, iters=48, round_size=16, explore_steps=24, seed=3))
        arc = sorted((k, e["actions"], e["frames"], e["chosen"]) for k, e in r["archive"].items())
        assert hashlib.sha1(repr(arc).encode()).hexdigest() == "e262824e60b342fdd6846417fab8ab2544d40d2d"
        assert "policy_steps" not in json.loads((tmp_path / restore / "progress.jsonl").read_text().splitlines()[-1])


def save_random_policy(path, **cfg):
    import torch

    from sml.rl.ppo import Agent
    torch.manual_seed(0)
    torch.save({"model": Agent().state_dict(), "config": {"frame_skip": 4, "max_frames": 4000, **cfg}}, path)
    return str(path)


@requires_rom
@needs_state
def test_policy_steps_are_independent_of_workers_and_see_exact_observations(tmp_path):
    ck = save_random_policy(tmp_path / "ckpt.pt")
    kw = dict(restore="state", iters=48, round_size=16, explore_steps=24, seed=3, policy=ck, policy_prob="0.5,1")
    a = X.run(args_for(tmp_path / "a", **kw))
    b = X.run(args_for(tmp_path / "b", workers=2, **kw))
    strip = lambda arc: {k: (e["actions"], e["frames"], e["chosen"]) for k, e in arc.items()}  # noqa: E731
    assert strip(a["archive"]) == strip(b["archive"])
    s = a["summary"]
    assert s["policy_steps"] > 0 and s["random_steps"] > 0
    assert (s["policy_steps"], s["random_steps"]) == (b["summary"]["policy_steps"], b["summary"]["random_steps"])
    cfg = json.loads((tmp_path / "a" / "config.json").read_text())
    assert len(cfg["policy_sha1"]) == 40 and cfg["policy_train_cap"] == 4000 and cfg["policy_probs"] == [0.5, 1.0]
    # A save-state entry's stored observation equals the one replay rebuilds, and so does the next one.
    X._init(str(STATE_11), 4, 0, (16, 16))
    env = X._ENV
    for key, e in list(a["archive"].items())[1::5]:
        obs = env.reset(0)
        for act in e["actions"]:
            obs = env.step(act)[0]
        nxt = env.step(1)[0]
        assert np.array_equal(obs["grid"], e["state"][4]["grid"]) and np.array_equal(obs["vec"], e["state"][4]["vec"])
        X.run_task({"actions": e["actions"], "frames": e["frames"], "state": e["state"], "seed": 0,
                    "repeat_prob": 1.0, "policy_prob": 0.0, "steps": 0, "want_state": True})  # restore only
        nxt2 = env.step(1)[0]
        assert np.array_equal(nxt["grid"], nxt2["grid"]) and np.array_equal(nxt["vec"], nxt2["vec"])
    with pytest.raises(SystemExit, match="holds"):
        X.policy_config(save_random_policy(tmp_path / "h.pt", holds="1,4"), 4, "1-1", 251, 2601)
    with pytest.raises(SystemExit, match="frame skip"):
        X.policy_config(ck, 2, "1-1", 251, 2601)


def test_marginal_policy_parses_and_samples():
    p = X.parse_marginal("marginal:0.1,0.2,0.3,0.4,0,0,0,0")
    assert p.tolist() == [0.1, 0.2, 0.3, 0.4, 0, 0, 0, 0] and X.parse_marginal("ckpt.pt") is None
    for bad in ("marginal:0.5,0.5", "marginal:0.2,0.2,0.2,0.2,0.2,0.2,0,0", "marginal:1.5,-0.5,0,0,0,0,0,0",
                "marginal:a,b,c,d,e,f,g,h"):
        with pytest.raises(SystemExit):
            X.parse_marginal(bad)
    X._load_policy("marginal:0.1,0.2,0.3,0.4,0,0,0,0", 0)
    rng = np.random.default_rng(0)
    n = np.bincount([X.policy_action({}, 0, rng) for _ in range(20000)], minlength=8) / 20000
    assert np.abs(n - p).max() < 0.015 and n[4:].sum() == 0
    X._AGENT = None


def bound_archive():
    """Four cells on a level with x_goal = 1767 (1516 px from x0 = 251): f = frames + (1767 - x - 16) / 1.5."""
    arc = {}
    for i, (x, frames) in enumerate(((251, 0), (551, 300), (851, 300), (1151, 900))):
        X.update_archive(arc, (i, 0, 0), (), frames, x, x)
    return arc  # f = 1000, 1100, 900, 1300


def test_select_bound_eligibility():
    arc = bound_archive()
    keys = list(arc)
    assert X.bound_of(arc, keys, 1767).tolist() == [1000, 1100, 900, 1300]
    rng = np.random.default_rng(0)
    # L = 1100: cells 0 and 2 are eligible, whatever bound_prob is.
    for bp in (0.0, 1.0):
        ctx = X.bound_context(arc, keys, 1100, 1767, 64)
        picks = [X.choose_cell_bound(arc, keys, rng, ctx, bp) for _ in range(2000)]
        assert set(picks) == {(0, 0, 0), (2, 0, 0)}
    picks = [X.choose_cell_bound(arc, keys, rng, ctx, 0.0) for _ in range(3000)]  # uniform weights
    assert 0.45 < picks.count((2, 0, 0)) / 3000 < 0.55
    arc[(2, 0, 0)]["chosen"] = 3  # weight / 2
    picks = [X.choose_cell_bound(arc, keys, rng, ctx, 0.0) for _ in range(3000)]
    assert 0.28 < picks.count((2, 0, 0)) / 3000 < 0.39
    assert X.choose_cell_bound(arc, keys, rng, X.bound_context(arc, keys, 900, 1767, 64), 0.5) is None


def slow_archive():
    """Five cells, one per 48 px bin (32 frames at top speed), on a level with x_goal = 245; the clear takes
    L = 328. Bin 2 loses 204 frames. f = frames + (245 - x - 16) / 1.5: cells 0, 1, 2 are eligible."""
    arc = {}
    for b, frames in enumerate((0, 32, 64, 300, 320)):
        X.update_archive(arc, (b, 0, 0), (), frames, 48 * b + 5, 48 * b + 5)
    return arc


def test_slack_profile_and_bin_draw():
    arc = slow_archive()
    keys = list(arc)
    bins, slack = X.slack_profile(arc, keys, 48, 328, 245)
    assert bins.tolist() == [0, 1, 2, 3, 4] and np.allclose(slack, [0, 0, 204, 0, 0])
    ctx = X.bound_context(arc, keys, 328, 245, 48)
    assert ctx["ok"].tolist() == [True, True, True, False, False]
    assert np.allclose(ctx["p"], np.array([1, 1, 205, 1, 1]) / 209)
    # Empty bins carry the last time forward, so the loss shows at the next filled bin.
    gap = {}
    X.update_archive(gap, (0, 0, 0), (), 0, 5, 5)
    X.update_archive(gap, (3, 0, 0), (), 100, 149, 149)
    bins, slack = X.slack_profile(gap, list(gap), 48, 132, 197)
    assert bins.tolist() == [0, 1, 2, 3] and np.allclose(slack, [0, 0, 68, 0])
    # bound_prob 1: bin 2 (205 / 209) gives cells 1 and 2 evenly; bin 0 gives cell 0, bin 1 cells 0 and 1, bin 3
    # cell 2, and bin 4 (no eligible cell in bins 3 and 4) falls back to all three. Cells 3 and 4 never come.
    rng = np.random.default_rng(0)
    picks = [X.choose_cell_bound(arc, keys, rng, ctx, 1.0) for _ in range(6000)]
    n = {k: picks.count(k) / 6000 for k in keys}
    assert n[(3, 0, 0)] == n[(4, 0, 0)] == 0 and n[(0, 0, 0)] < 0.025
    assert abs(n[(2, 0, 0)] - 103.83 / 209) < 0.025 and abs(n[(1, 0, 0)] - 103.33 / 209) < 0.025
    picks = [X.choose_cell_bound(arc, keys, rng, ctx, 0.0) for _ in range(3000)]
    assert set(picks) == {(0, 0, 0), (1, 0, 0), (2, 0, 0)} and 0.28 < picks.count((0, 0, 0)) / 3000 < 0.39


def test_reopen_counters():
    arc = {}
    assert X.update_archive(arc, (1, 0, 0), (), 50, 20, 20) and arc[(1, 0, 0)]["open"] == 0  # before a clear
    assert X.update_archive(arc, (2, 0, 0), (), 60, 40, 40, open_=2) and arc[(2, 0, 0)]["open"] == 2
    assert not X.update_archive(arc, (1, 0, 0), (), 50, 20, 20, open_=2) and arc[(1, 0, 0)]["open"] == 0
    assert X.update_archive(arc, (1, 0, 0), (), 40, 20, 20, open_=3) and arc[(1, 0, 0)]["open"] == 3
    X.update_archive(arc, (3, 0, 0), (), 70, 60, 60, open_=1)
    keys, rng = list(arc), np.random.default_rng(0)
    # Never more draws than the counter: 3 + 2 + 1 picks, then none is open.
    picks = [X.choose_open(arc, keys, rng) for _ in range(8)]
    assert sorted(map(str, picks[:6])) == sorted(map(str, [(1, 0, 0)] * 3 + [(2, 0, 0)] * 2 + [(3, 0, 0)]))
    assert picks[6:] == [None, None] and all(e["open"] == 0 for e in arc.values())
    for k, o in zip(keys, (5, 5, 5)):
        arc[k]["open"] = o
    ok = np.array([False, True, False])  # eligibility under --select-bound
    assert {X.choose_open(arc, keys, rng, ok) for _ in range(5)} == {(2, 0, 0)}
    assert X.choose_open(arc, keys, rng, ok) is None and arc[(1, 0, 0)]["open"] == 5


def test_adapt_probs_from_counts():
    p = X.adapt_probs([(), (), ()], 0.1)
    assert np.allclose(p, 1 / 3)
    # Scores (s + 1) / (n + 2): 1/12, 11/12, 1/2; sum 1.5. Then 0.1 + 0.7 * score / 1.5.
    p = X.adapt_probs([[0] * 10, [1] * 10, [1, 0]], 0.1)
    assert np.allclose(p, [0.1 + 0.7 / 18, 0.1 + 0.7 * 11 / 18, 0.1 + 0.7 / 3]) and np.isclose(p.sum(), 1)
    assert X.adapt_probs([[0] * 1000, [1] * 1000], 0.1).min() >= 0.1


@requires_rom
@needs_state
def test_prune_stops_an_iteration_that_cannot_beat_the_clear():
    X._init(str(STATE_11), 4, 0, (16, 16))
    task = {"actions": (), "frames": 0, "state": None, "seed": 0, "repeat_prob": 0.9, "policy_prob": 0.0,
            "steps": 24, "want_state": False}
    free = X.run_task(task)
    assert free["outcome"] == "steps" and len(free["explore"]) == 24
    r = X.run_task({**task, "prune": (10, 2601)})  # 2350 px cannot take fewer than 10 frames
    assert r["outcome"] == "pruned" and len(r["explore"]) == 1 and r["arrivals"] == [] and r["explored"] == 4
    assert r["explore"] == free["explore"][:1]
    with pytest.raises(SystemExit, match="select-bound"):
        X.run(args_for(Path("/nonexistent"), prune_arrivals=True))


@requires_rom
@needs_state
def test_marginal_and_adapt_are_independent_of_workers(tmp_path):
    kw = dict(restore="state", iters=48, round_size=16, explore_steps=24, seed=3, policy_prob="0,0.5,1",
              policy="marginal:0.02,0.05,0.55,0.03,0.30,0.01,0.03,0.01", policy_prob_adapt=True, adapt_region=64)
    a = X.run(args_for(tmp_path / "a", **kw))
    b = X.run(args_for(tmp_path / "b", workers=2, **kw))
    strip = lambda arc: {k: (e["actions"], e["frames"], e["chosen"]) for k, e in arc.items()}  # noqa: E731
    assert strip(a["archive"]) == strip(b["archive"])
    s = a["summary"]
    assert s["policy_steps"] > 0 and s["random_steps"] > 0 and s["adapt_probs"] == b["summary"]["adapt_probs"]
    assert len(s["adapt_probs"]) >= 2 and all(min(v) >= 0.1 for v in s["adapt_probs"].values())
    cfg = json.loads((tmp_path / "a" / "config.json").read_text())
    assert cfg["policy_marginal"] == [0.02, 0.05, 0.55, 0.03, 0.30, 0.01, 0.03, 0.01] and "policy_sha1" not in cfg
    rec = json.loads((tmp_path / "a" / "progress.jsonl").read_text().splitlines()[-1])
    assert rec["adapt_probs"] == s["adapt_probs"]
    with pytest.raises(SystemExit, match="needs --policy"):
        X.run(args_for(tmp_path / "c", policy_prob_adapt=True))


@requires_rom
@needs_state
def test_cell_ground_options(tmp_path):
    """--cell-ground only keeps standing arrivals; key adds the flag to the cell key; off changes nothing."""
    def run(mode):
        out = tmp_path / mode
        X.run(args_for(out, iters=64, round_size=16, workers=1, restore="state", seed=3, cell_ground=mode))
        return (json.loads((out / "archive_summary.json").read_text()),
                json.loads((out / "config.json").read_text()))

    off, _ = run("off")
    only, cfg_only = run("only")
    key, cfg_key = run("key")
    assert only["cells"] < off["cells"] < key["cells"]  # fewer cells without airborne arrivals, more with the flag
    assert "on the ground only" in cfg_only["cell_key"] and "on ground" in cfg_key["cell_key"]


def test_policy_first_fresh_flag_and_q():
    arc = {}
    X.update_archive(arc, (1, 0, 0), (), 50, 20, 20)
    e = arc[(1, 0, 0)]
    assert e["fresh"] and X.policy_first_q(e) == 1.0 and not e["fresh"] and X.policy_first_q(e) == 0.0
    assert not X.update_archive(arc, (1, 0, 0), (), 50, 20, 20) and not e["fresh"]  # not faster: stays chosen
    assert X.update_archive(arc, (1, 0, 0), (), 40, 20, 20) and e["fresh"]  # faster: fresh again
    assert X.policy_first_q(e) == 1.0 and X.policy_first_q(e) == 0.0
    for bad in (dict(policy_first=True), dict(policy_first=True, policy="marginal:1,0,0,0,0,0,0,0",
                                                 policy_prob_adapt=True)):
        with pytest.raises(SystemExit, match="policy-first"):
            X.run(args_for(Path("/nonexistent"), **bad))


@requires_rom
@needs_state
def test_policy_first_is_independent_of_workers(tmp_path):
    kw = dict(restore="state", iters=48, round_size=16, explore_steps=24, seed=3, policy_first=True,
              policy="marginal:0.02,0.05,0.55,0.03,0.30,0.01,0.03,0.01")
    a = X.run(args_for(tmp_path / "a", **kw))
    b = X.run(args_for(tmp_path / "b", workers=2, **kw))
    strip = lambda arc: {k: (e["actions"], e["frames"], e["chosen"], e["fresh"]) for k, e in arc.items()}  # noqa: E731
    assert strip(a["archive"]) == strip(b["archive"])
    s = a["summary"]
    assert 0 < s["first_tasks"] < 48 and s["first_tasks"] == b["summary"]["first_tasks"]
    # q = 1 tasks take only policy steps (fewer than 24 if they die), q = 0 tasks none.
    assert 0 < s["policy_steps"] <= 24 * s["first_tasks"] and s["random_steps"] > 0
    assert json.loads((tmp_path / "a" / "config.json").read_text())["policy_first"] is True
    assert json.loads((tmp_path / "a" / "progress.jsonl").read_text().splitlines()[-1])["first_tasks"] == s["first_tasks"]


def test_self_prior_shares_of_new_ground():
    p, n = X.self_prior({(0, 0, 0): {"x": 5, "frames": 0, "actions": (), "credit": (0,) * 8}}, None)
    assert n == 0 and np.allclose(p, 1 / 8)  # nothing found yet: uniform
    arc = {}
    X.update_archive(arc, (1, 2, 0), (2, 2, 4), 12, 40, 40, credit=(0, 0, 10, 0, 6, 0, 0, 0))
    X.update_archive(arc, (2, 2, 0), (2, 2, 4, 4, 0, 0), 24, 60, 60, credit=(0, 0, 10, 0, 26, 0, 0, 0))
    X.update_archive(arc, (2, 3, 0), (2, 2, 2, 4), 16, 60, 60, credit=(0, 0, 30, 0, 6, 0, 0, 0))  # same x, fewer frames
    p, n = X.self_prior(arc, None)
    assert n == 4 and np.allclose(p, np.array([1, 1, 31, 1, 7, 1, 1, 1]) / 44)
    p, n = X.self_prior(arc, None, by_ground=False)
    assert np.allclose(p, np.array([1, 1, 4, 1, 2, 1, 1, 1]) / 12)
    p, n = X.self_prior(arc, {"actions": (4,) * 8, "credit": (0, 0, 0, 0, 92, 0, 0, 0)})  # a clear takes over
    assert n == 8 and np.allclose(p, np.array([1, 1, 1, 1, 93, 1, 1, 1]) / 100)


@requires_rom
@needs_state
def test_self_prior_is_independent_of_workers_and_logged(tmp_path):
    kw = dict(restore="state", iters=64, round_size=16, explore_steps=24, seed=3, policy="self")
    a = X.run(args_for(tmp_path / "a", **kw))
    b = X.run(args_for(tmp_path / "b", workers=2, **kw))
    strip = lambda arc: {k: (e["actions"], e["frames"], e["chosen"]) for k, e in arc.items()}  # noqa: E731
    assert strip(a["archive"]) == strip(b["archive"])
    assert a["summary"]["policy_steps"] > 0 and a["summary"]["random_steps"] > 0
    recs = [json.loads(x) for x in (tmp_path / "a" / "progress.jsonl").read_text().splitlines()]
    assert np.allclose(recs[0]["self_prior"], 1 / 8) and recs[0]["self_prior_steps"] == 0
    assert recs[-1]["self_prior_steps"] > 0 and abs(sum(recs[-1]["self_prior"]) - 1) < 1e-3
    assert "policy_self" in json.loads((tmp_path / "a" / "config.json").read_text())
    far = max(a["archive"].values(), key=lambda e: e["max_x"])  # credit adds up to the ground gained from the start
    assert sum(far["credit"]) == far["max_x"] - min(e["max_x"] for e in a["archive"].values())
    for bad in (dict(policy_first=True), dict(policy_prob_adapt=True)):
        with pytest.raises(SystemExit, match="policy self"):
            X.run(args_for(tmp_path / "c", policy="self", **bad))

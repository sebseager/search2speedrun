"""Time-to-goal table: explore.py --togo writes it without changing the search; env.py / ppo.py --togo use it as a
shaping potential whose discounted sum over an episode is -phi(s_0), or (--togo-mode hurl) as HuRL's heuristic."""
import json
from pathlib import Path

import numpy as np
import pytest

from sml import emu as E
from sml import scorer
from sml.rl import explore as X
from sml.rl.env import SmlEnv, TogoTable, hurl_heuristic, size_cell
from sml.rl.ppo import Config, hurl_gamma_at, split_trace, train

from conftest import STATES, requires_rom

DATA = Path(__file__).parent / "data"
DEMO = DATA / "clear_1-1_skip2.json"  # a 1-1 clear from S0 in the policy's actions at frame skip 2
S11 = STATES / "start_1-1.state"


def write_table(path, cells, x_bin=16, y_bin=16):
    path.write_text(json.dumps({"format": "sml-togo-v1", "x_bin": x_bin, "y_bin": y_bin, "cells": cells,
                                "clears": 1, "best_clear_frames": max(c[3] for c in cells)}))
    return str(path)


def test_table_lookup_nearest_y_and_unknown(tmp_path):
    t = TogoTable(write_table(tmp_path / "t.json", [[10, 5, 0, 300], [10, 8, 0, 280], [10, 2, 1, 250],
                                                   [11, 6, 0, 260], [11, 8, 0, 240], [12, 7, 0, 900]]))
    assert t.h_unknown == 900 and len(t.table) == 6 and len(t.sha1) == 40 and t.bins == (16, 16)
    assert t.h((10, 5, 0)) == 300 and t.h((10, 8, 0)) == 280  # in the table
    assert t.h((10, 4, 0)) == 300 and t.h((10, 9, 0)) == 280 and t.h((10, 7, 0)) == 280  # nearest y
    assert t.h((11, 7, 0)) == 240  # equally near: the smaller value
    assert t.h((10, 7, 1)) == 250  # same x bin and size only
    assert t.h((11, 7, 1)) == 900 and t.h((13, 7, 0)) == 900  # no cell of that x bin and size
    (tmp_path / "bad.json").write_text(json.dumps({"format": "other", "cells": [[1, 1, 0, 1]]}))
    with pytest.raises(ValueError, match="sml-togo-v1"):
        TogoTable(str(tmp_path / "bad.json"))


def test_note_togo_keeps_the_least_frames_to_the_goal():
    togo = {}
    X.note_togo(togo, ["a", "a", "b", "c"], 15, 4)  # frames 0, 4, 8, 12 of a 15-frame clear
    assert togo == {"a": 11, "b": 7, "c": 3}
    X.note_togo(togo, ["a", "c", "d"], 20, 4)  # slower clear: only d is new
    assert togo == {"a": 11, "b": 7, "c": 3, "d": 12}
    X.note_togo(togo, ["b", "a"], 9, 4)
    assert togo == {"a": 5, "b": 7, "c": 3, "d": 12}


def big_table(tmp_path):
    """Values on 1-1's start region; most cells Mario visits fall back to the nearest y or to h_unknown."""
    return write_table(tmp_path / "t.json", [[xb, yb, 0, 3000 - 10 * xb + 3 * yb] for xb in range(15, 60)
                                             for yb in (6, 8)] + [[20, 7, 1, 2500], [150, 1, 0, 5000]])


def shaped_episode(tmp_path, holds=None, restart=False, coef=0.5, gf=0.9995):
    """Run one random episode in a shaped and an unshaped env with the same actions. Returns the discounted sum
    of F (the reward difference), -phi(s_0) from the table, and the episode's outcome."""
    table = big_table(tmp_path)
    kw = dict(frame_skip=4, start_state=str(S11), cap_frames=600, holds=holds)
    a = SmlEnv(togo=table, togo_coef=coef, gamma_frame=gf, **kw)
    b = SmlEnv(**kw)
    rng = np.random.default_rng(1)
    acts = [int(rng.choice(a.n_actions)) for _ in range(400)]
    oa, ob = a.reset(0), b.reset(0)
    if restart:  # start from a mid-episode state, as a restart does
        for act in acts[:20]:
            oa, ob = a.step(act)[0], b.step(act)[0]
        sa, sb = a._make_snap(oa), b._make_snap(ob)
        a.reset(0)  # move away, then restore
        a._restore(sa)
        b._restore(sb)
        acts = acts[20:]
    t = TogoTable(table)
    phi0 = coef * (t.h_unknown - t.h(size_cell(a.emu, *t.bins))) / 100
    total, plain, disc = 0.0, 0.0, 1.0
    for act in acts:
        _, ra, da, ia = a.step(act)
        _, rb, db, ib = b.step(act)
        assert da == db and ia["n_frames"] == ib["n_frames"]
        total += disc * (ra - rb)
        plain += ra - rb
        disc *= gf ** ia["n_frames"]
        if da:
            break
    assert a.done, "episode did not end within the actions drawn"
    assert a.result["shaping"] == pytest.approx(plain, abs=1e-9)
    return total, -phi0, a.result["outcome"]


@requires_rom
@pytest.mark.skipif(not S11.exists(), reason="1-1 start state not found")
@pytest.mark.parametrize("holds,restart", [(None, False), (None, True), ((1, 4), False)])
def test_shaping_telescopes_to_minus_phi_s0(tmp_path, holds, restart):
    total, want, outcome = shaped_episode(tmp_path, holds, restart)
    assert outcome in ("death", "cap")
    assert want < 0 and total == pytest.approx(want, rel=0, abs=1e-9)  # phi(s_0) > 0: an ended episode pays -phi


@requires_rom
@pytest.mark.skipif(not S11.exists(), reason="1-1 start state not found")
def test_no_table_leaves_rewards_unchanged():
    kw = dict(frame_skip=4, start_state=str(S11), cap_frames=600)
    a, b = SmlEnv(**kw), SmlEnv(togo="", gamma_frame=0.9, **kw)
    a.reset(0)
    b.reset(0)
    rng = np.random.default_rng(2)
    while not a.done:
        act = int(rng.integers(8))
        ra, rb = a.step(act)[1], b.step(act)[1]
        assert ra == rb
    assert "shaping" not in a.result and a.result == b.result


def near_goal_state(path: Path) -> str:
    """A 1-1 state about 200 frames before the goal, so a short search clears often."""
    trace = [int(m) for m in scorer.load_trace(DEMO)]
    emu = E.Emu()
    emu.load(emu.s0)
    for m in trace[:len(trace) - 200]:
        emu.step(m)
    emu.step(0)  # no button held, as a start state's (bytes, 0) assumes
    path.write_bytes(emu.save()[0])
    emu.close()
    return str(path)


@requires_rom
def test_explore_togo_does_not_change_the_search_and_matches_replays(tmp_path):
    start = near_goal_state(tmp_path / "near.state")

    def run(out, **kw):
        a = X.parser().parse_args(["--start-state", start, "--out", str(tmp_path / out), "--restore", "state",
                                   "--iters", "96", "--round-size", "16", "--explore-steps", "32", "--seed", "3",
                                   "--cell-ground", "only", "--save-at", "0.008"])
        for k, v in kw.items():
            setattr(a, k, v)
        r = X.run(a)
        rows = [json.loads(x) for x in (tmp_path / out / "progress.jsonl").read_text().splitlines()]
        return r, [(x["best_clear_frames"], x["cells"], x["explored_frames"], x["clears"]) for x in rows]

    off, rows_off = run("off")
    on, rows_on = run("on", togo=True)
    on2, rows_on2 = run("on2", togo=True, workers=2)
    assert rows_off == rows_on == rows_on2 and on["summary"]["clears"] > 0
    strip = lambda arc: {k: (e["actions"], e["frames"], e["chosen"]) for k, e in arc.items()}  # noqa: E731
    assert strip(off["archive"]) == strip(on["archive"]) == strip(on2["archive"])
    assert all(e["path"] is None for e in off["archive"].values()) and not (tmp_path / "off/togo.json").exists()
    assert {k: e["path"] for k, e in on["archive"].items()} == {k: e["path"] for k, e in on2["archive"].items()}
    doc = json.loads((tmp_path / "on/togo.json").read_text())
    assert (tmp_path / "on/togo_0.008M.json").exists()
    assert doc["format"] == "sml-togo-v1" and doc["clears"] == on["summary"]["clears"]
    togo = {tuple(c[:3]): c[3] for c in doc["cells"]}
    assert doc == json.loads((tmp_path / "on2/togo.json").read_text()) and len(togo) == on["summary"]["togo_cells"]
    # Each entry's path is the cell after each of its actions, the start cell first (checked by replay).
    env = SmlEnv(start_state=start, frame_skip=4)
    for e in list(on["archive"].values())[::5]:
        env.reset(0)
        cells = [size_cell(env.emu, 16, 16)]
        for a in e["actions"]:
            env.step(a)
            cells.append(size_cell(env.emu, 16, 16))
        assert tuple(cells) == e["path"]
    # The best clear: every cell it passes has togo <= its frames to the goal; the start cell's is one of them.
    best = on["best"]
    env.reset(0)
    seen = [(size_cell(env.emu, 16, 16), 0)]
    for a in best["actions"][:-1]:
        env.step(a)
        seen.append((size_cell(env.emu, 16, 16), env.frames))
    assert all(togo[c] <= best["frames"] - f for c, f in seen)
    assert doc["best_clear_frames"] == best["frames"] and togo[seen[0][0]] <= best["frames"]
    assert all(0 < v <= env.max_frames for v in togo.values())
    assert set(togo) - set(on["archive"])  # airborne cells count too, though --cell-ground only keeps none


@requires_rom
@pytest.mark.skipif(not S11.exists(), reason="1-1 start state not found")
def test_ppo_togo_with_demo_restarts_and_no_imitation(tmp_path):
    table = big_table(tmp_path)
    cfg = Config(out=str(tmp_path / "r"), seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu",
                 eval_every=1000, total_frames=3000, sil_init=str(DEMO), sil_coef=0.0, demo_restart_prob=0.5,
                 togo=table)
    train(cfg)
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    assert rows[-1]["sil_goals"] == [] and rows[-1]["sil_init_frames"] == 0 and rows[-1]["sil_pos_frac"] is None
    assert any("mean_shaping" in r for r in rows)
    meta = json.loads((tmp_path / "r/config.json").read_text())
    tt = TogoTable(table)
    assert meta["togo_table"]["sha1"] == tt.sha1 and meta["togo_table"]["cells"] == len(tt.table)
    assert meta["togo_table"]["h_unknown"] == tt.h_unknown and meta["demo_frames"] > 0
    assert split_trace([int(m) for m in scorer.load_trace(DEMO)], 2, 0) is not None
    with pytest.raises(ValueError, match="single-level"):
        train(Config(out=str(tmp_path / "m"), togo=table, start_states=f"{S11},{S11}"))
    with pytest.raises(ValueError, match="--sil-init needs"):
        train(Config(out=str(tmp_path / "s"), sil_init=str(DEMO), sil_coef=0.0))


# -- HuRL (togo_mode="hurl") ---------------------------------------------------------------------------------
def test_hurl_heuristic_hand_cases():
    # 0.99 ** 100 = 0.366032; (2 - 0.5) / 100 * (1 - 0.366032) / 0.01 + 10 * 0.366032
    assert hurl_heuristic(100, 200, 0.5, 0.99) == pytest.approx(4.6112749, abs=1e-6)
    assert hurl_heuristic(400, 1000, 0.5, 0.9995) == pytest.approx(15.4393059, abs=1e-6)
    assert hurl_heuristic(0, 500, 0.5, 0.99) == 10.0 and hurl_heuristic(-3, 0, 0.5, 1.0) == 10.0  # T <= 0
    assert hurl_heuristic(100, 200, 0.5, 1.0) == pytest.approx(11.5)  # (200 - 50) / 100 + 10
    assert hurl_heuristic(100, 200, 0.5, 1 - 1e-9) == pytest.approx(11.5, abs=1e-5)  # the limit is continuous
    assert hurl_heuristic(100, 0, 1.5, 1.0) == pytest.approx(8.5)  # no progress left: only the time cost


def demo_steps():
    """The 1-1 demonstration as (action, frame masks) per step at frame skip 2, from S0."""
    trace = [int(m) for m in scorer.load_trace(DEMO)]
    pre_n, acts = split_trace(trace, 2, 0)
    assert pre_n == 0
    return [(a, trace[2 * i:2 * i + 2]) for i, a in enumerate(acts)]


def random_steps(n=400, seed=2):
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(8)), None) for _ in range(n)]


def hurl_pair(tmp_path, steps, gf, G, start=None):
    """Run the same steps in a hurl env and a plain env. Returns, per step, (hurl reward, plain reward, frames,
    the hurl env's h(s') computed here from its state, done)."""
    table = big_table(tmp_path)
    kw = dict(frame_skip=2, cap_frames=600 if start else 0, start_state=start)
    a = SmlEnv(togo=table, togo_mode="hurl", gamma_frame=gf, hurl_gamma_frame=G, **kw)
    b = SmlEnv(**kw)
    t = TogoTable(table)
    a.reset(0)
    b.reset(0)
    out = []
    for act, masks in steps:
        _, ra, da, ia = a.step(act, masks)
        _, rb, db, ib = b.step(act, masks)
        assert da == db and ia["n_frames"] == ib["n_frames"]
        h = 0.0 if da else hurl_heuristic_of(t, a, gf)
        out.append((ra, rb, ia["n_frames"], h, da))
        if da:
            break
    assert a.done
    return a, out


def hurl_heuristic_of(t, env, gf):
    """h(s) from the formula, written out here from the env's state (not env.heuristic)."""
    T = t.h(size_cell(env.emu, *t.bins))
    P = max(0, env.x_goal - env.max_prog)
    if T <= 0:
        return 10.0
    return (P / T - env.time_cost) / 100 * (1 - gf ** T) / (1 - gf) + 10.0 * gf ** T


@requires_rom
@pytest.mark.skipif(not S11.exists(), reason="1-1 start state not found")
@pytest.mark.parametrize("case", ["clear", "random"])
def test_hurl_same_discount_changes_nothing(tmp_path, case):
    steps, start = (demo_steps(), None) if case == "clear" else (random_steps(), str(S11))
    env, out = hurl_pair(tmp_path, steps, 0.9995, 0.9995, start)
    assert [ra for ra, *_ in out] == [rb for _, rb, *_ in out]  # exactly equal, step for step
    assert env.result["shaping"] == 0.0 and env.result["cleared"] == (case == "clear")


@requires_rom
@pytest.mark.skipif(not S11.exists(), reason="1-1 start state not found")
@pytest.mark.parametrize("case", ["clear", "random"])
def test_hurl_bonus_is_discount_gap_times_h(tmp_path, case):
    gf, G = 0.9995, 0.99
    steps, start = (demo_steps(), None) if case == "clear" else (random_steps(), str(S11))
    env, out = hurl_pair(tmp_path, steps, gf, G, start)
    for ra, rb, nf, h, done in out:
        assert ra == pytest.approx(rb + (gf ** nf - G ** nf) * h, rel=0, abs=1e-12)
    assert out[-1][4] and out[-1][0] == out[-1][1]  # the terminal step adds nothing
    assert len(out) > 10 and sum(ra != rb for ra, rb, *_ in out[:-1]) == len(out) - 1  # a bonus at every live step
    assert env.result["shaping"] == pytest.approx(sum(ra - rb for ra, rb, *_ in out), abs=1e-9)
    assert env.result["cleared"] == (case == "clear")
    assert env.heuristic() == 0.0  # 0 once the episode has ended


def test_hurl_anneal_schedule():
    assert hurl_gamma_at(0, 0.998, 0.9995, 1000) == 0.998
    assert hurl_gamma_at(500, 0.998, 0.9995, 1000) == pytest.approx(0.99875)
    assert hurl_gamma_at(1000, 0.998, 0.9995, 1000) == 0.9995
    assert hurl_gamma_at(5000, 0.998, 0.9995, 1000) == 0.9995
    assert hurl_gamma_at(5000, 0.998, 0.9995, 0) == 0.998  # N = 0: constant


@requires_rom
@pytest.mark.skipif(not S11.exists(), reason="1-1 start state not found")
def test_ppo_hurl_anneals_and_logs(tmp_path):
    table = big_table(tmp_path)
    kw = dict(seed=3, workers=1, num_envs=4, num_steps=64, frame_skip=2, device="cpu", eval_every=1000,
              total_frames=3500, gamma_frame=0.9995, togo=table, togo_mode="hurl", start_state=str(S11),
              max_frames=600)
    train(Config(out=str(tmp_path / "r"), hurl_gamma_frame=0.99, hurl_anneal_frames=2000, **kw))
    rows = [json.loads(x) for x in (tmp_path / "r/progress.jsonl").read_text().splitlines()]
    g = [r["hurl_gamma_frame"] for r in rows]
    assert g[0] == 0.99 and g[-1] == 0.9995 and all(x <= y for x, y in zip(g, g[1:])) and len(set(g)) > 2
    assert sum(0.99 < x < 0.9995 for x in g) >= 2  # strictly between while annealing
    assert any("mean_shaping" in r for r in rows)
    meta = json.loads((tmp_path / "r/config.json").read_text())
    assert meta["togo_mode"] == "hurl" and meta["hurl_gamma_frame"] == 0.99 and meta["hurl_anneal_frames"] == 2000
    assert meta["togo_table"]["mode"] == "hurl"
    for bad, msg in [(dict(togo=""), "needs --togo"), (dict(sil_coef=0.1), "sil-coef"),
                     (dict(hurl_gamma_frame=0.9999), "hurl-gamma-frame"), (dict(hurl_gamma_frame=0.0), "hurl-gamma-frame"),
                     (dict(togo_mode="shape"), "need --togo-mode hurl"), (dict(togo_mode="other"), "togo-mode")]:
        with pytest.raises(ValueError, match=msg):
            train(Config(out=str(tmp_path / "bad"), **{**kw, "hurl_gamma_frame": 0.99, **bad}))
    with pytest.raises(ValueError, match="single-level"):
        train(Config(out=str(tmp_path / "m"), togo=table, togo_mode="hurl", hurl_gamma_frame=0.99,
                     start_states=f"{S11},{S11}"))

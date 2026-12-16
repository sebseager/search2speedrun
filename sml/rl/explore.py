"""Go-Explore phase 1 for Super Mario Land: find a clearing trajectory in the policy's own action space.

"First return, then explore" (Ecoffet et al. 2021), without a learned policy. An archive maps cells to the
fastest known way to reach them. Each iteration picks a cell, returns to it, and explores from it with sticky
random actions. Phase 2 is PPO with self-imitation (`ppo.py --sil-init best_trace.json`).

Environment: one `SmlEnv` per worker with the level's start state, its 8 ACTIONS, `--frame-skip` frames per
action, and its end rules (the first death ends the episode, so every clear is deathless). Frame cap =
`--cap-frames`, or the env's default cap scaled by the level's length.

Cell key: (level x // x_bin, Mario's screen y // y_bin, big), with big = 1 if hSuperStatus is 1 (growing) or
2 (big). Size is in the key so that a fast small-Mario path cannot replace a big-Mario path that can take a
hit. An entry keeps the actions from the level start that reach the cell, the frame count at arrival, x at
arrival, the furthest x on the way, how often it was chosen, and how often its iterations found a new or
faster cell. A new arrival replaces the entry only if it reaches the cell in fewer frames. The counts stay.

Standing arrivals (optional): `--cell-ground only` keeps an arrival only if Mario stands on something at the
end of the step (the game's on-ground flag, the one the policy reads). An arrival in the air, such as a leap
over spikes, is then never kept, so it cannot replace a slower arrival that stands. `--cell-ground key` is the
milder form: the flag joins the cell key, so a standing and an airborne arrival at the same place are two
cells and both are kept. The clear itself is recorded either way.

Doomed cells (optional): `--doom-tries N` with `--doom-steps K`. A fast arrival can be doomed: Mario is
mid-jump over spikes and dies whatever he does. It then blocks every slower arrival that would live. With the
option on, each entry also counts the iterations run from it and the most steps any of them ran (a clear
counts as K). Once N iterations from a cell's entry have all ended within K steps, the cell is marked doomed
for the rest of the run. In a doomed cell an arrival is ranked first by the steps its own iteration ran after
it (capped at K), then by frames. In other cells the fastest arrival wins, as before. N = 0 (the default)
turns this off and changes nothing.

Cell choice: weight 1 / sqrt(times_chosen + 1). With probability `--frontier-prob`, only cells whose x is
within the furthest `--frontier-frac` of the reached x range (x0 to the furthest x) are eligible.

Exploration: `--explore-steps` env steps. Each step repeats the previous action with probability p, else
draws one of the 8 actions uniformly. p is drawn per iteration from `--repeat-prob` (a comma list), so long
runs of one action, such as about 35 noop steps to wait for a lift, are common in the p = 0.97 iterations.
The iteration stops at death, cap, or clear. A step that ends in death or the cap adds no cell.

Policy actions (optional): `--policy CKPT` is a ppo.py checkpoint. Each iteration also draws q from
`--policy-prob` (a comma list). Each exploration step then takes, with probability q, an action sampled from
the policy's action distribution at the current observation; otherwise it follows the sticky rule above. The
"previous action" of the sticky rule is the last executed action, whether it came from the policy or not. The
policy runs on CPU, one thread per worker, and samples with the iteration's own numpy RNG, so the result
still does not depend on `--workers`. Its time input is frames / the cap it trained with on this level
(`train_cap` below), whatever this run's cap is. The checkpoint must use this run's `--frame-skip` and no
`holds`. The observation is exact after either kind of return: replay rebuilds it, and save-state entries
store it with the state (as the env's own restart snapshots do). progress.jsonl and the summary then count
`policy_steps` and `random_steps`; config.json records the checkpoint's SHA-1. Without `--policy`, nothing
changes.

Marginal prior (optional): `--policy marginal:p0,...,p7` is a fixed distribution over the 8 ACTIONS (it must
sum to 1 within 1e-6) in place of a checkpoint. A policy step then samples from it and ignores the
observation. Everything else works as above; config.json records the vector as `policy_marginal`.
The paper's searches use such vectors (`pm5` on most levels; scripts/search.sh lists them).

Self prior (optional): `--policy self` needs no checkpoint and no vector. Every entry also keeps, per action,
the px of new ground (growth of the furthest x) gained while that action was held on the way to it. At the
start of each round the parent takes the archive's best trajectory: the fastest clear once there is one,
before that the entry with the furthest x (ties: fewest frames). The prior for that round is (px + 1) / (total
px + 8) per action, so it is uniform before anything is found, and an action that covers no ground (waiting,
going left) gets almost no weight. Policy steps sample from it, as with a marginal prior. `--policy selfcount`
is the ablation that counts steps instead of px: (steps + 1) / (total steps + 8).
The vector travels in the task, so the result still does not depend on `--workers`. progress.jsonl adds
`self_prior` (the round's vector) and `self_prior_steps` (the length of the trajectory it came from).

Time bound (optional): `--select-bound` changes cell choice once the archive has a clear of L frames. A cell
with arrival frames g at x has the bound f = g + (x_goal - x - 16) / 1.5 (1.5 px per frame is Mario's top
running speed; the 16 px slack covers x reading up to 16 px low for a frame or two at each block edge), so no
clear through it can be faster than f frames. Only cells with f < L are eligible. With probability
`--bound-prob` the choice aims at slow stretches of the level: the time profile t(b) is the least arrival
frames over cells whose x falls in x bin b (`--slack-bin` px wide; the clear itself is the last point, at
x_goal and L frames; an empty bin carries the last value forward). The slack s(b) = max(0, t(b+1) - t(b) -
slack_bin / 1.5) is the frames lost in bin b against top speed. A bin is drawn with probability proportional
to s(b) + 1 frame, then an eligible cell in bin b or b - 1 with weight 1 / sqrt(times_chosen + 1). Otherwise,
or if those bins have no eligible cell, the weight is 1 / sqrt(times_chosen + 1) over all eligible cells. The
frontier rule is not used then. Before the first clear, or if no cell is eligible, the rule above holds.
`--prune-arrivals` (needs `--select-bound`) also stops an iteration at the first step with frames +
(x_goal - x - 16) / 1.5 >= L; its frames up to that step still count. progress.jsonl adds `bound_L` and
`bound_eligible`, `slack_top` (the three bins with the most slack: [first x of the bin, slack]), and `pruned`
(the number of stopped iterations).

Re-open (optional): `--reopen K` carries a faster arrival on toward the goal, as label-correcting shortest-path
search re-opens a node whose cost improved. Once the archive has a clear, each cell that is inserted or gets a
faster arrival at the merge has its `open` counter set to K (cells improved before the first clear keep 0).
For each task, with probability `--reopen-prob`, a cell with open > 0 (and eligible, with `--select-bound`) is
chosen uniformly and its counter goes down by 1 at once, so a round never draws it more than `open` times. If
there is no such cell, or otherwise, the rules above hold. progress.jsonl adds `reopen_open` (cells with open
> 0) and `reopen_tasks` (tasks chosen by this rule so far).

Adaptive q (optional): with `--policy-prob-adapt` (needs `--policy`) the parent draws q per task from the
`--policy-prob` list by recent success instead of uniformly. Region = (x of the chosen cell - x0) //
`--adapt-region`. For each (region, q) it keeps the last `--adapt-window` finished tasks: n of them, s with at
least one archive gain (a new or faster cell, or a faster clear). q is drawn with probability proportional to
(s + 1) / (n + 2), mixed with the uniform so that each q keeps at least `--adapt-floor`. The counts update at
the merge, in task order, so the result still does not depend on `--workers`. progress.jsonl and
archive_summary.json add `adapt_probs` (region -> probability per q, for the regions seen so far).

Policy first (optional): `--policy-first` (needs `--policy`; not with `--policy-prob-adapt`) is the mixing rule
of GE-PS (Majercik et al. 2026). `--policy-prob` is then not used: a task takes q = 1 (every
step from the policy) if its cell is fresh, else q = 0 (the sticky rule only). A cell is fresh from its insert
or any faster arrival until it is next chosen; the parent clears the flag at choice time, so two tasks of one
round never both get q = 1 from one fresh cell. This holds from the start of the run and does not touch the
`--reopen` counter. progress.jsonl and the summary add `first_tasks`, the number of tasks with q = 1.

Time-to-goal table (optional): `--togo` keeps, for every cell (x // x_bin, y // y_bin, big) that any clear
passed through, the fewest known frames from it to the goal: a clear of T frames that is in the cell at frame t
gives T - t. The cell is taken after every step, standing or in the air, whatever `--cell-ground` is, and every
clear counts, not only faster ones. There is no extra emulation: each task also returns its steps' cells, and
each entry keeps its path (the cell after each step from the start, as `actions` keeps the actions; paths share
one object per cell). A step before the last is always `--frame-skip` frames, so path[j] is at frame
j * frame_skip. The flag does not change the search (no RNG draws, same archive). Output: togo.json
({"format": "sml-togo-v1", "x_bin", "y_bin", "cells": [[xb, yb, big, frames], ...], "clears", "best_clear_frames"}),
written with best_trace.json and at the end, and togo_<M>M.json at each `--save-at` mark (the table at that
mark). progress.jsonl and the summary add `togo_cells`. `ppo.py --togo` uses it as a shaping potential.

Step log (optional): `--log-steps` writes every policy step of every exploration segment (not the return to the
cell) under <out>/steps/. Format sml-steps-v1:
  * meta.json: {"format": "sml-steps-v1", "start_state", "start_state_sha1", "level", "frame_skip", "cap", "x0",
    "x_goal", "time_cost", "fail_penalty", "clear_bonus", "actions", "restore", "shard_rows", "shards_complete",
    "rows", "segments"}. It is written at the start and again at the end, with shards_complete true and the
    totals; a run that was killed keeps its finished shards and false.
  * w<worker>-<n>.npz (compressed; worker 0 is the parent when --workers 1, pool workers are 1, 2, ...): one
    shard holds whole segments, and a worker starts a new shard once it holds SHARD_ROWS rows. A shard is
    written to a hidden temp name and renamed, so a shard name never holds a half-written file. Row t is one
    step, with arrays
      grid uint8 [R, 4, 16, 20], vec float32 [R, N_VEC]: the observation the step's action was chosen on, as
        the PPO network gets it (env.py; the time input is frames / this run's cap);
      action uint8 [R] (index into ACTIONS); frames uint8 [R] (frames the step emulated; fewer than
        --frame-skip only at a clear, death, or cap); progress int16 [R] (px of new progress, the growth of the
        running maximum of x); end uint8 [R] (0 = the episode went on, 1 = clear, 2 = death, 3 = frame cap);
      reward float32 [R]: the env's reward with its default settings, (progress - time_cost * frames) / 100 +
        clear_bonus * clear - fail_penalty * (death or cap), with the values in meta.json;
      seg_start bool [R]: the row starts a segment. A segment is one iteration's exploration: a contiguous
        piece of one episode that starts where the return left off. Segment k of a shard is the k-th row with
        seg_start; it runs to the next one;
      final_grid uint8 [S, 4, 16, 20], final_vec float32 [S, N_VEC]: per segment, the observation after its
        last step. A learner bootstraps from it when the segment stopped without ending the episode (end 0 at
        its last row: the step limit or --prune-arrivals); after a clear, death, or cap it is not needed.
  Workers write their own shards, so the steps never pass through the parent. The flag draws no random numbers
  and does not touch the archive, so the search is the same with or without it. The summary and progress rows
  add `logged_steps`.

Return: `--restore replay` (default) resets the env and replays the entry's actions through `env.step`. Those
frames are `replay_frames`; frames spent exploring are `explored_frames`. `--restore state` keeps a zlib
compressed emulator save state per entry instead (faster, uses save states; every output says so).

Parallelism: rounds over forked workers. The parent picks `--round-size` cells (and a seed and p for each), the workers run them,
and the parent merges the results in task order. The result does not depend on `--workers` for a fixed seed
and round size.

Outputs in --out: config.json, progress.jsonl (one line per round), archive_summary.json, and best_trace.json
(the fastest clear, saved with `scorer.save_trace` like ppo.py; checked first to rebuild under `--sil-init`).
With `--save-at 25,50,100` the fastest clear is also kept as it stood at the end of the round of the first clear
(best_trace_first.json) and at the end of the first round past each mark of total frames, in M
(best_trace_25M.json, ...). A mark passed before any clear gets no file.

Run from the repo root (scripts/search.sh has the paper's options):
  uv run --extra rl python -m sml.rl.explore --start-state states/start_4-1.state \\
      --out results/search/4-1/s0 --workers 4 --max-seconds 1200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import time
import zlib
from collections import deque
from pathlib import Path

import numpy as np

from .. import scorer
from .env import ACTIONS, CLEAR_BONUS, ON_GROUND, SmlEnv, level_cap, size_cell


# -- worker side --------------------------------------------------------------------------------------
_ENV: SmlEnv | None = None
_BINS = (16, 16)
_GROUND = "off"  # --cell-ground: "off", "only", or "key"
_AGENT = None  # (agent, the cap it trained with on this level) with --policy, else None
_LOG = None  # --log-steps: {"dir", "wid", "n", "rows", "finals"} of this process's unwritten shard, else None
SHARD_ROWS = 32768  # --log-steps: a worker starts a new shard once its current one holds this many rows
END_CODE = {"clear": 1, "death": 2, "cap": 3}  # sml-steps-v1 `end`; 0 = the episode went on


def _init(start_state: str, frame_skip: int, cap: int, bins: tuple[int, int], policy: str = "",
          train_cap: int = 0, ground: str = "off", log_dir: str = "") -> None:
    global _ENV, _BINS, _GROUND, _LOG
    _GROUND = ground
    _ENV = SmlEnv(start_state=start_state, frame_skip=frame_skip, cap_frames=cap)
    _BINS = bins
    if policy:
        _load_policy(policy, train_cap)
    _LOG = None
    if log_dir:
        ident = mp.current_process()._identity  # (k,) in the k-th pool worker; () in the parent
        _LOG = {"dir": Path(log_dir), "wid": ident[0] if ident else 0, "n": 0, "rows": [], "finals": []}
        if ident:  # a pool worker writes its last shard when it exits (pool.close and join)
            from multiprocessing import util
            util.Finalize(None, flush_steps, exitpriority=10)


def flush_steps() -> None:
    """--log-steps: write this process's buffered rows as the next shard (temp name, then rename)."""
    log = _LOG
    if log is None or not log["rows"]:
        return
    obs, act, nfr, prog, end, rew, first = zip(*log["rows"])
    arrays = {"grid": np.stack([o["grid"] for o in obs]), "vec": np.stack([o["vec"] for o in obs]),
              "action": np.array(act, np.uint8), "frames": np.array(nfr, np.uint8),
              "progress": np.array(prog, np.int16), "end": np.array(end, np.uint8),
              "reward": np.array(rew, np.float32), "seg_start": np.array(first, bool),
              "final_grid": np.stack([o["grid"] for o in log["finals"]]),
              "final_vec": np.stack([o["vec"] for o in log["finals"]])}
    name = f"w{log['wid']}-{log['n']:05d}.npz"
    tmp = log["dir"] / f".{name}.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, log["dir"] / name)
    log["n"] += 1
    log["rows"], log["finals"] = [], []


def parse_marginal(spec: str) -> np.ndarray | None:
    """The probability vector of `--policy marginal:p0,...,p7`, or None if `spec` is not of that form."""
    if not spec.startswith("marginal:"):
        return None
    try:
        p = np.array([float(v) for v in spec[len("marginal:"):].split(",")])
    except ValueError:
        raise SystemExit(f"--policy {spec}: the probabilities must be numbers") from None
    if len(p) != len(ACTIONS) or (p < 0).any() or abs(p.sum() - 1.0) > 1e-6:
        raise SystemExit(f"--policy {spec}: need {len(ACTIONS)} probabilities >= 0 that sum to 1 within 1e-6")
    return p


def _load_policy(path: str, train_cap: int) -> None:
    global _AGENT
    p = parse_marginal(path)
    if p is not None:  # a fixed action distribution; no network
        _AGENT = (p, train_cap)
        return
    import torch

    from .ppo import load_agent
    torch.set_num_threads(1)
    _AGENT = (load_agent(path, "cpu")[0], train_cap)


def policy_action(obs: dict, frames: int, rng: np.random.Generator) -> int:
    """Sample an action from the policy's distribution at `obs`, with the task's numpy RNG. The time input is
    frames / the cap the policy trained with, as in its training. A marginal policy ignores `obs`."""
    agent, tcap = _AGENT
    if isinstance(agent, np.ndarray):
        c = np.cumsum(agent)
        return int(np.searchsorted(c, rng.random() * c[-1], side="right"))
    import torch

    from .ppo import V_TIME
    vec = obs["vec"].copy()
    vec[V_TIME] = frames / tcap
    with torch.no_grad():
        logits = agent.actor(agent.features(torch.as_tensor(obs["grid"][None]), torch.as_tensor(vec[None])))
    logits = logits[0].double().numpy()
    c = np.cumsum(np.exp(logits - logits.max()))
    return int(np.searchsorted(c, rng.random() * c[-1], side="right"))


def self_prior(archive: dict, best: dict | None, by_ground: bool = True) -> tuple[np.ndarray, int]:
    """`--policy self`: the share of new ground (px of furthest x) gained under each action along the best
    trajectory (the fastest clear, else the entry with the furthest x, ties to the fewest frames), with 1 px
    added per action; and that trajectory's length in steps. `by_ground=False` counts steps instead of px."""
    e = best if best is not None else min(archive.values(), key=lambda e: (-e["x"], e["frames"]))
    if by_ground:
        c = np.asarray(e["credit"], dtype=float) + 1.0
    else:
        c = np.bincount(np.asarray(e["actions"], dtype=np.int64), minlength=len(ACTIONS)) + 1.0
    return c / c.sum(), len(e["actions"])


def cell_of(env: SmlEnv) -> tuple:
    key = size_cell(env.emu, *_BINS)
    return key + (int(env.emu.mem[ON_GROUND] == 1),) if _GROUND == "key" else key


def _save(env: SmlEnv, obs: dict) -> tuple:
    """Save state plus what the next observation depends on (as the env's own restart snapshots keep)."""
    state, held = env.emu.save()
    return zlib.compress(state, 1), held, env.max_prog, (env._last_prog, env._last_y, env._last_action), obs


def run_task(task: dict) -> dict:
    """Return to a cell, explore from it, and report the first arrival at each cell seen this iteration. With
    task["togo"], also report `path`: the (x, y, big) cell after each step that did not end the iteration."""
    env = _ENV
    rng = np.random.default_rng(task["seed"])
    obs = env.reset(0)
    if task["state"] is None:  # return by replay
        for a in task["actions"]:
            obs = env.step(a)[0]
        if env.done or env.frames != task["frames"]:
            raise RuntimeError(f"replay diverged: {env.frames} frames, done={env.done}, expected {task['frames']}")
        replayed = env.frames
    else:  # return by save state; restore the observation state too (exact, as in SmlEnv._restore)
        st, held, max_prog, last, obs = task["state"]
        env.emu.load((zlib.decompress(st), held))
        env.frames, env.max_prog = task["frames"], max_prog
        env._last_prog, env._last_y, env._last_action = last
        env._grid[:] = obs["grid"]
        env.actions = list(task["actions"])
        replayed = 0
    f0, p, q, a = env.frames, task["repeat_prob"], task["policy_prob"], int(rng.integers(len(ACTIONS)))
    prune = task.get("prune")  # (L, x_goal) with --prune-arrivals after the first clear, else None
    prior = task.get("prior")  # --policy self: this round's cumulative action distribution, else None
    explore, arrivals, seen, clear, n_policy, outcome = [], [], set(), None, 0, "steps"
    path = [] if task.get("togo") else None
    cred, far = [0] * len(ACTIONS), env.max_prog  # px of new ground gained under each action, this iteration
    rows = [] if _LOG is not None else None  # --log-steps: (obs, action, frames, progress, end, reward, first)
    for i in range(task["steps"]):
        if q and rng.random() < q:
            a = int(np.searchsorted(prior, rng.random() * prior[-1], side="right")) if prior is not None \
                else policy_action(obs, env.frames, rng)
            n_policy += 1
        elif i and rng.random() >= p:
            a = int(rng.integers(len(ACTIONS)))
        before, p0 = obs, env.max_prog
        obs, rew, _, info = env.step(a)
        if rows is not None:
            rows.append((before, a, info["n_frames"], env.max_prog - p0,
                         END_CODE[env.result["outcome"]] if env.done else 0, rew, i == 0))
        explore.append(a)
        cred[a] += max(0, env.max_prog - far)
        far = max(far, env.max_prog)
        if env.done:
            if env.result["cleared"]:
                clear = {"step": i, "frames": env.frames, "exit": env.result["exit"],
                         "sb_score": env.result["sb_score"], "credit": tuple(cred)}
            outcome = env.result["outcome"]
            break
        if prune and bound(env.frames, env.emu.progress, prune[1]) >= prune[0]:
            outcome = "pruned"  # no clear through here can beat L
            break
        if path is not None:  # every step, standing or in the air, whatever --cell-ground is
            path.append(size_cell(env.emu, *_BINS))
        if _GROUND == "only" and env.emu.mem[ON_GROUND] != 1:
            continue  # --cell-ground only: an arrival in the air is never kept
        key = cell_of(env)
        if key not in seen:
            seen.add(key)
            arrivals.append({"key": key, "step": i, "frames": env.frames, "x": env.emu.progress,
                             "max_x": env.max_prog, "credit": tuple(cred),
                             "state": _save(env, obs) if task["want_state"] else None})
    if rows:
        _LOG["rows"] += rows
        _LOG["finals"].append(obs)
        if len(_LOG["rows"]) >= SHARD_ROWS:
            flush_steps()
    return {"explore": explore, "arrivals": arrivals, "clear": clear, "replayed": replayed,
            "explored": env.frames - f0, "outcome": outcome, "policy_steps": n_policy, "path": path}


# -- parent side --------------------------------------------------------------------------------------
def update_archive(archive: dict, key, actions: tuple, frames: int, x: int, max_x: int, state=None,
                   surv: int | None = None, open_: int = 0, credit: tuple = (0,) * len(ACTIONS),
                   path: tuple | None = None) -> bool:
    """Insert or improve a cell. Returns True if the cell is new or now better: reached in fewer frames, or, in a
    cell marked doomed (only with --doom-tries; then `surv` = steps run after the arrival, capped), more steps
    run after the arrival, then fewer frames. A new or better arrival sets the entry's `--reopen` counter to
    `open_` and marks it fresh (`--policy-first`). `path` (with --togo) is the arrival's cell after each step,
    the start cell first."""
    e = archive.get(key)
    if e is not None:
        if e.get("doomed"):
            if (surv, -frames) <= (max(e["surv"], e["tried_best"]), -e["frames"]):
                return False
        elif frames >= e["frames"]:
            return False
    else:
        archive[key] = e = {"chosen": 0, "improved": 0}
    e.update(actions=actions, frames=frames, x=x, max_x=max_x, state=state, open=open_, fresh=True, credit=credit,
             path=path)
    if surv is not None:
        e.update(surv=surv, tried=0, tried_best=0)  # evidence about this entry's own state starts over
    return True


def note_try(e: dict, ran: int, tries: int, steps: int) -> None:
    """--doom-tries: record an iteration from entry `e` that ran `ran` steps (capped); mark the cell doomed once
    `tries` iterations from this entry all ended within `steps` steps."""
    e["tried"] += 1
    e["tried_best"] = max(e["tried_best"], ran)
    if e["tried"] >= tries and e["tried_best"] < steps:
        e["doomed"] = True


def choose_cell(archive: dict, keys: list, rng: np.random.Generator, x0: int, frontier_prob: float,
                frontier_frac: float):
    """Weight 1 / sqrt(chosen + 1); with probability frontier_prob only cells near the furthest x."""
    xs = np.array([archive[k]["x"] for k in keys])
    w = 1.0 / np.sqrt(np.array([archive[k]["chosen"] for k in keys]) + 1.0)
    if rng.random() < frontier_prob:
        top = xs.max()
        w = w * (xs >= top - frontier_frac * (top - x0))
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]


BOUND_SLACK = 16  # px; x (emu.progress) reads up to 16 px low for a frame or two at each 16 px block edge


def bound(frames: int, x: int, x_goal: int) -> float:
    """Fewest frames a clear through (frames, x) can take: frames + (x_goal - x - BOUND_SLACK) / 1.5, as 1.5 px
    per frame is Mario's top running speed. The slack covers the low readings of x."""
    return frames + (x_goal - x - BOUND_SLACK) / 1.5


def bound_of(archive: dict, keys: list, x_goal: int) -> np.ndarray:
    """f(c) of each cell: no clear through c can take fewer frames."""
    return np.array([bound(archive[k]["frames"], archive[k]["x"], x_goal) for k in keys])


def slack_profile(archive: dict, keys: list, slack_bin: int, best_frames: int, x_goal: int):
    """Time profile t(b) = the least arrival frames over cells with x // slack_bin = b, with the clear (x_goal,
    L) as the last point; an empty bin carries the last value forward. Returns the bins b that have a next bin
    and their slack s(b) = max(0, t(b+1) - t(b) - slack_bin / 1.5), the frames lost there against top speed."""
    bins = np.array([archive[k]["x"] // slack_bin for k in keys] + [x_goal // slack_bin])
    lo, hi = int(bins.min()), int(bins.max())
    t = np.full(hi - lo + 1, np.inf)
    np.minimum.at(t, bins - lo, np.array([archive[k]["frames"] for k in keys] + [best_frames], dtype=float))
    for i in range(1, len(t)):
        if np.isinf(t[i]):
            t[i] = t[i - 1]
    return np.arange(lo, hi), np.maximum(0.0, t[1:] - t[:-1] - slack_bin / 1.5)


def bound_context(archive: dict, keys: list, best_frames: int, x_goal: int, slack_bin: int) -> dict:
    """What `--select-bound` needs for one round (the archive does not change within a round): the eligible
    cells (f(c) < L), each cell's x bin, and the bins to draw with their probabilities, (s(b) + 1) / sum."""
    bins, slack = slack_profile(archive, keys, slack_bin, best_frames, x_goal)
    return {"ok": bound_of(archive, keys, x_goal) < best_frames, "bins": bins, "slack": slack,
            "p": (slack + 1.0) / (slack + 1.0).sum(), "cell_bin": np.array([archive[k]["x"] // slack_bin for k in keys])}


def choose_cell_bound(archive: dict, keys: list, rng: np.random.Generator, ctx: dict, bound_prob: float):
    """`--select-bound`: only eligible cells (ctx from bound_context). With probability bound_prob a bin b is
    drawn by its slack and the cell comes from bins b - 1 and b; else, or if those have no eligible cell, from
    all eligible cells. The weight is 1 / sqrt(chosen + 1). None if no cell is eligible."""
    ok = ctx["ok"]
    if not ok.any():
        return None
    w = 1.0 / np.sqrt(np.array([archive[k]["chosen"] for k in keys]) + 1.0) * ok
    if rng.random() < bound_prob and len(ctx["bins"]):
        b = ctx["bins"][int(rng.choice(len(ctx["bins"]), p=ctx["p"]))]
        near = w * ((ctx["cell_bin"] == b) | (ctx["cell_bin"] == b - 1))
        if near.any():
            w = near
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]


def policy_first_q(e: dict) -> float:
    """`--policy-first`: q = 1 if the chosen entry is fresh (not chosen since its last insert or faster
    arrival), else 0. Clears the flag."""
    q = 1.0 if e["fresh"] else 0.0
    e["fresh"] = False
    return q


def choose_open(archive: dict, keys: list, rng: np.random.Generator, ok=None):
    """`--reopen`: a cell with open > 0 (and ok, if given), uniformly; its counter goes down by 1. None if
    there is no such cell."""
    cand = [i for i, k in enumerate(keys) if archive[k]["open"] > 0 and (ok is None or ok[i])]
    if not cand:
        return None
    k = keys[cand[int(rng.integers(len(cand)))]]
    archive[k]["open"] -= 1
    return k


def adapt_probs(counts: list, floor: float) -> np.ndarray:
    """`--policy-prob-adapt` draw probabilities of one region: proportional to (s + 1) / (n + 2) per q, then
    mixed with the uniform so that every q keeps at least `floor`. counts[j] = the recent successes (0 or 1)
    of tasks with the j-th q."""
    score = np.array([(sum(c) + 1) / (len(c) + 2) for c in counts])
    return floor + (1 - floor * len(score)) * score / score.sum()


def to_trace(actions, frames: int, frame_skip: int) -> list[int]:
    """Per-frame masks of a clear: each action held frame_skip frames, cut at the goal frame."""
    trace = [ACTIONS[a] for a in actions for _ in range(frame_skip)][:frames]
    if len(trace) != frames:
        raise RuntimeError(f"actions give {len(trace)} frames, clear has {frames}")
    return trace


def check_clear(trace: list[int], start_state: str, frame_skip: int, cap: int) -> SmlEnv:
    """Fail loudly unless the trace re-scores as a clear and rebuilds for `ppo.py --sil-init`."""
    from . import ppo  # imports torch; only needed here
    env = SmlEnv(start_state=start_state, frame_skip=frame_skip, cap_frames=cap)
    res = scorer.score(env.emu, trace, start=env.start, stop_on_death=True)
    if not res.reached or res.goal != len(trace) or res.deaths:
        raise RuntimeError(f"clear does not re-score: {res}")
    if ppo.split_trace(trace, frame_skip, 0) is None:
        raise RuntimeError("clear is not expressible in ACTIONS at this frame skip")
    rep = ppo.rebuild_trace(env, trace, 0.99, 0)
    if rep[4] != len(trace):
        raise RuntimeError(f"rebuild gives {rep[4]} frames, trace has {len(trace)}")
    return env


def note_togo(togo: dict, path, frames: int, frame_skip: int) -> None:
    """--togo: a clear of `frames` frames is at cell path[j] at frame j * frame_skip (every step before the last
    is frame_skip frames). Keep, per cell, the fewest frames from it to the goal."""
    for j, cell in enumerate(path):
        t = frames - j * frame_skip
        if t < togo.get(cell, frames + 1):
            togo[cell] = t


def write_togo(path, togo: dict, bins: tuple, clears: int, best_frames) -> None:
    """The time-to-goal table, format sml-togo-v1 (ppo.py --togo reads it)."""
    Path(path).write_text(json.dumps({
        "format": "sml-togo-v1", "x_bin": bins[0], "y_bin": bins[1],
        "cells": [[int(v) for v in k] + [int(f)] for k, f in sorted(togo.items())],
        "clears": clears, "best_clear_frames": best_frames}))


def file_sha1(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def train_cap(cfg: dict, level: str, x0: int, x_goal: int) -> int:
    """The cap a checkpoint's training used (or would have used) on `level`: its --caps entry, else its
    max_frames scaled by the level's length (env.level_cap)."""
    caps = {k: int(v) for k, v in (kv.split("=") for kv in filter(None, (cfg.get("caps") or "").split(",")))}
    return caps.get(level) or level_cap(cfg.get("max_frames", 4000), x0, x_goal)  # 4000: ppo.py's default max_frames


def policy_config(path: str, frame_skip: int, level: str, x0: int, x_goal: int) -> dict:
    """Check that a ppo checkpoint fits this explorer and return its provenance for config.json."""
    import torch

    from .ppo import agent_size
    ck = torch.load(path, map_location="cpu", weights_only=True)["config"]
    if ck.get("holds"):
        raise SystemExit(f"{path} uses holds {ck['holds']!r}; the explorer has only the 8 frame_skip actions")
    if ck["frame_skip"] != frame_skip:
        raise SystemExit(f"{path} was trained with frame skip {ck['frame_skip']}; pass --frame-skip that")
    return {"policy_sha1": file_sha1(path), "policy_agent": agent_size(ck), "policy_frame_skip": ck["frame_skip"],
            "policy_train_cap": train_cap(ck, level, x0, x_goal)}


def run(args) -> dict:
    if args.prune_arrivals and not args.select_bound:
        raise SystemExit("--prune-arrivals needs --select-bound")
    if args.policy_prob_adapt and not args.policy:
        raise SystemExit("--policy-prob-adapt needs --policy")
    if args.policy_first and (not args.policy or args.policy_prob_adapt):
        raise SystemExit("--policy-first needs --policy and does not go with --policy-prob-adapt")
    if args.reopen < 0 or args.slack_bin < 1:
        raise SystemExit("--reopen must be >= 0 and --slack-bin >= 1")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    probs = [float(p) for p in str(args.repeat_prob).split(",")]
    bins = (args.x_bin, args.y_bin)
    want_state = args.restore == "state"
    steps_dir = out / "steps" if args.log_steps else None
    if steps_dir is not None:
        if steps_dir.exists() and any(steps_dir.iterdir()):
            raise SystemExit(f"{steps_dir} is not empty; --log-steps needs a fresh folder")
        steps_dir.mkdir(exist_ok=True)
    _init(args.start_state, args.frame_skip, args.cap_frames, bins, ground=args.cell_ground,
          log_dir=str(steps_dir or ""))  # parent env: start cell and metadata (and the step log with --workers 1)
    env = _ENV
    cap, level, x0 = env.max_frames, env.level, env.x0
    level_name = f"{level >> 4}-{level & 0xF}"
    qs, pol, self_p = [0.0], {}, args.policy in ("self", "selfcount")
    if self_p and (args.policy_first or args.policy_prob_adapt):
        raise SystemExit("--policy self does not go with --policy-first or --policy-prob-adapt")
    if args.policy:
        qs = [float(q) for q in str(args.policy_prob).split(",")]
        marg = parse_marginal(args.policy)
        pol = {"policy_self": "share of new ground gained under each action along the archive's best trajectory, "
                              "1 px added per action, per round"} if self_p \
            else {"policy_marginal": marg.tolist()} if marg is not None else \
            policy_config(args.policy, args.frame_skip, level_name, x0, env.x_goal)
    if args.policy_prob_adapt and args.adapt_floor * len(qs) > 1:
        raise SystemExit(f"--adapt-floor {args.adapt_floor} is too large for {len(qs)} values of q")
    try:
        from . import ppo
        git, code = ppo.git_state(), ppo.code_sha1()
    except Exception as e:  # noqa: BLE001 - provenance only
        git, code = f"unavailable: {e}", {}
    code["explore.py"] = file_sha1(__file__)[:10]
    cfg = {**vars(args), "start_state_name": Path(args.start_state).name,
           "start_state_sha1": file_sha1(args.start_state), "level": level_name,
           "cap": cap, "x0": x0, "x_goal": env.x_goal, "uses_save_states": want_state,
           "cell_key": f"(x // {bins[0]}, y // {bins[1]}, big" + (", on ground)" if args.cell_ground == "key" else ")") +
                       (", arrivals on the ground only" if args.cell_ground == "only" else ""), "repeat_probs": probs,
           "actions": ACTIONS, "git": git, "code_sha1": code}
    if args.policy:
        cfg.update(policy_probs=qs, **pol)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    steps_meta = {"format": "sml-steps-v1", "start_state": args.start_state, "start_state_sha1": cfg["start_state_sha1"],
                  "level": level_name, "frame_skip": args.frame_skip, "cap": cap, "x0": x0, "x_goal": env.x_goal,
                  "time_cost": env.time_cost, "fail_penalty": env.fail_penalty, "clear_bonus": CLEAR_BONUS,
                  "actions": ACTIONS, "restore": args.restore, "shard_rows": SHARD_ROWS, "shards_complete": False,
                  "rows": None, "segments": None}
    if steps_dir is not None:
        (steps_dir / "meta.json").write_text(json.dumps(steps_meta, indent=1))

    if args.policy and not self_p and args.workers == 1:  # tasks run here; with workers > 1 only the workers load it
        _load_policy(args.policy, pol.get("policy_train_cap", 0))
    rng = np.random.default_rng(args.seed)
    archive: dict = {}
    togo = {} if args.togo else None  # --togo: cell -> fewest frames from it to the goal over all clears
    interned: dict = {}  # --togo: one object per cell, so paths that share steps share their cells
    obs = env.reset(0)
    update_archive(archive, cell_of(env), (), 0, env.emu.progress, env.max_prog,
                   _save(env, obs) if want_state else None, 0 if args.doom_tries else None,
                   path=(size_cell(env.emu, *bins),) if args.togo else None)
    best = None  # fastest clear: {"actions", "frames", "exit", ...}
    iters = explored = replayed = clears = rounds = n_policy = n_random = n_pruned = n_reopen = n_first = n_logged = 0
    history = []
    wins: dict = {}  # --policy-prob-adapt: (region, index of q) -> recent successes (0 or 1)

    def region_probs(region: int) -> np.ndarray:
        return adapt_probs([wins.get((region, j), ()) for j in range(len(qs))], args.adapt_floor)

    def all_probs() -> dict:
        return {str(g): [round(float(v), 3) for v in region_probs(g)] for g in sorted({g for g, _ in wins})}

    marks = sorted(float(m) for m in args.save_at.split(",")) if args.save_at else None
    t0 = time.time()
    pool = mp.get_context("fork").Pool(args.workers, _init, (args.start_state, args.frame_skip, args.cap_frames,
                                                             bins, "" if self_p else args.policy,
                                                             pol.get("policy_train_cap", 0), args.cell_ground,
                                                             str(steps_dir or ""))) \
        if args.workers > 1 else None
    prog = open(out / "progress.jsonl", "a")
    finished = False  # set once the search loop ends normally; an exception leaves the step log marked incomplete
    try:
        while True:
            if (args.iters and iters >= args.iters) or (args.max_frames_total and explored + replayed >= args.max_frames_total) \
                    or (args.max_seconds and time.time() - t0 >= args.max_seconds) \
                    or (args.stop_after_clears and clears >= args.stop_after_clears):
                break
            n = args.round_size if not args.iters else min(args.round_size, args.iters - iters)
            keys, chosen, tasks, tags = list(archive), [], [], []
            prune = (best["frames"], env.x_goal) if args.prune_arrivals and best else None
            ctx = bound_context(archive, keys, best["frames"], env.x_goal, args.slack_bin) \
                if args.select_bound and best else None
            prior, prior_n = self_prior(archive, best, args.policy == "self") if self_p else (None, 0)
            prior_c = np.cumsum(prior) if self_p else None
            for _ in range(n):
                k = None
                if args.reopen and best and rng.random() < args.reopen_prob:
                    k = choose_open(archive, keys, rng, ctx["ok"] if ctx else None)
                    n_reopen += k is not None
                if k is None and ctx is not None:
                    k = choose_cell_bound(archive, keys, rng, ctx, args.bound_prob)
                if k is None:
                    k = choose_cell(archive, keys, rng, x0, args.frontier_prob, args.frontier_frac)
                e = archive[k]
                e["chosen"] += 1
                chosen.append((k, e["actions"], e["credit"], e["path"]))
                seed, rp = int(rng.integers(2**63)), probs[int(rng.integers(len(probs)))]
                if args.policy_prob_adapt:
                    region = (e["x"] - x0) // args.adapt_region
                    j = int(rng.choice(len(qs), p=region_probs(region)))
                    tags.append((region, j))
                    q = qs[j]
                elif args.policy_first:  # no draw: q comes from the cell
                    q = policy_first_q(e)
                    n_first += q == 1.0
                else:
                    q = qs[int(rng.integers(len(qs)))] if args.policy else 0.0
                tasks.append({"actions": e["actions"], "frames": e["frames"], "state": e["state"],
                              "seed": seed, "repeat_prob": rp, "policy_prob": q,
                              "steps": args.explore_steps, "want_state": want_state, "prune": prune,
                              "prior": prior_c, "togo": args.togo})
            res = pool.map(run_task, tasks, chunksize=math.ceil(n / args.workers)) if pool else map(run_task, tasks)
            new_best = False
            add = lambda u, v: tuple(i + j for i, j in zip(u, v))  # noqa: E731
            for t, ((k, base, cbase, pbase), r) in enumerate(zip(chosen, res)):
                iters += 1
                explored += r["explored"]
                replayed += r["replayed"]
                n_policy += r["policy_steps"]
                n_random += len(r["explore"]) - r["policy_steps"]
                n_logged += len(r["explore"])
                n_pruned += r["outcome"] == "pruned"
                gain = False
                last = len(r["explore"]) - 1  # the iteration's last step: death, cap, clear, or step limit
                if args.doom_tries and archive[k]["actions"] == base:  # still the entry this iteration ran from
                    note_try(archive[k], args.doom_steps if r["clear"] else min(last + 1, args.doom_steps),
                             args.doom_tries, args.doom_steps)
                seg = [interned.setdefault(c, c) for c in r["path"]] if togo is not None else None
                for a in r["arrivals"]:
                    gain |= update_archive(archive, a["key"], base + tuple(r["explore"][:a["step"] + 1]),
                                           a["frames"], a["x"], a["max_x"], a["state"],
                                           surv=min(last - a["step"], args.doom_steps) if args.doom_tries else None,
                                           open_=args.reopen if best else 0, credit=add(cbase, a["credit"]),
                                           path=pbase + tuple(seg[:a["step"] + 1]) if seg is not None else None)
                c = r["clear"]
                if c is not None:
                    clears += 1
                    if togo is not None:  # every clear, faster or not; its last step has no cell
                        note_togo(togo, pbase + tuple(seg[:c["step"]]), c["frames"], args.frame_skip)
                    if best is None or c["frames"] < best["frames"]:
                        best = {**c, "credit": add(cbase, c["credit"]),
                                "actions": base + tuple(r["explore"][:c["step"] + 1]), "iteration": iters,
                                "explored_frames_at": explored, "replay_frames_at": replayed}
                        new_best = gain = True
                archive[k]["improved"] += gain
                if args.policy_prob_adapt:  # in task order, so the draws do not depend on --workers
                    wins.setdefault(tags[t], deque(maxlen=args.adapt_window)).append(int(gain))
            rounds += 1
            if new_best:
                trace = to_trace(best["actions"], best["frames"], args.frame_skip)
                chk = check_clear(trace, args.start_state, args.frame_skip, args.cap_frames)
                scorer.save_trace(out / "best_trace.json", trace, emu=chk.emu, goal=best["frames"], exit=best["exit"],
                                  sb_score=best["sb_score"], source="explore-state" if want_state else "explore-replay",
                                  uses_save_states=want_state, iteration=best["iteration"],
                                  explored_frames_at=best["explored_frames_at"],
                                  replay_frames_at=best["replay_frames_at"],
                                  **({"policy": args.policy, "policy_sha1": pol.get("policy_sha1")} if pol else {}))
                chk.emu.close()
                if togo is not None:
                    write_togo(out / "togo.json", togo, bins, clears, best["frames"])
            furthest = env.x_goal if best else max(e["max_x"] for e in archive.values())
            rec = {"round": rounds, "iterations": iters, "explored_frames": explored, "replay_frames": replayed,
                   "cells": len(archive), "furthest_x": furthest, "clears": clears,
                   "best_clear_frames": best["frames"] if best else None,
                   "wall_s": round(time.time() - t0, 2), "uses_save_states": want_state}
            if args.policy:
                rec.update(policy_steps=n_policy, random_steps=n_random)
            if self_p:
                rec.update(self_prior=[round(float(v), 4) for v in prior], self_prior_steps=prior_n)
            if args.select_bound:
                rec.update(bound_L=best["frames"] if best else None, bound_eligible=int(
                    (bound_of(archive, list(archive), env.x_goal) < best["frames"]).sum()) if best else None)
                if best:
                    b, sl = slack_profile(archive, list(archive), args.slack_bin, best["frames"], env.x_goal)
                    rec.update(slack_top=[[int(b[i]) * args.slack_bin, round(float(sl[i]), 1)]
                                          for i in np.argsort(-sl, kind="stable")[:3]])
            if args.policy_first:
                rec.update(first_tasks=n_first)
            if args.reopen:
                rec.update(reopen_open=sum(e["open"] > 0 for e in archive.values()), reopen_tasks=n_reopen)
            if args.prune_arrivals:
                rec.update(pruned=n_pruned)
            if args.policy_prob_adapt:
                rec.update(adapt_probs=all_probs())
            if togo is not None:
                rec.update(togo_cells=len(togo))
            if steps_dir is not None:
                rec.update(logged_steps=n_logged)
            prog.write(json.dumps(rec) + "\n")
            prog.flush()
            if marks is not None and best:  # --save-at: keep the best clear as it stood at the first clear and at each mark
                if not (out / "best_trace_first.json").exists():
                    shutil.copyfile(out / "best_trace.json", out / "best_trace_first.json")
                while marks and explored + replayed >= marks[0] * 1e6:
                    if togo is not None:  # the table as it stands now
                        write_togo(out / f"togo_{marks[0]:g}M.json", togo, bins, clears, best["frames"])
                    shutil.copyfile(out / "best_trace.json", out / f"best_trace_{marks.pop(0):g}M.json")
            elif marks:  # no clear yet: a passed mark gets no file
                while marks and explored + replayed >= marks[0] * 1e6:
                    marks.pop(0)
            history.append({k: rec[k] for k in ("iterations", "explored_frames", "replay_frames", "wall_s",
                                                 "furthest_x", "cells")})
            if args.verbose and rounds % args.verbose == 0:
                print(json.dumps(rec), flush=True)
        finished = True
    finally:
        prog.close()
        if pool:
            pool.close()
            pool.join()  # each worker writes its last shard as it exits
        if steps_dir is not None:
            flush_steps()  # the parent's own rows (--workers 1)
            steps_meta.update(shards_complete=finished, rows=n_logged, segments=iters)
            (steps_dir / "meta.json").write_text(json.dumps(steps_meta, indent=1))
        by_x: dict[int, int] = {}
        for k in archive:
            by_x[k[0]] = by_x.get(k[0], 0) + 1
        summary = {"uses_save_states": want_state, "iterations": iters, "explored_frames": explored,
                   "replay_frames": replayed, "cells": len(archive), "clears": clears,
                   "best_clear": {k: v for k, v in best.items() if k != "actions"} if best else None,
                   "history": history, "cells_per_x_bin": dict(sorted(by_x.items()))}
        if args.policy:
            summary.update(policy_steps=n_policy, random_steps=n_random)
        if args.prune_arrivals:
            summary.update(pruned=n_pruned)
        if args.policy_prob_adapt:
            summary.update(adapt_probs=all_probs())
        if args.reopen:
            summary.update(reopen_tasks=n_reopen)
        if args.policy_first:
            summary.update(first_tasks=n_first)
        if steps_dir is not None:
            summary.update(logged_steps=n_logged)
        if togo is not None:
            summary.update(togo_cells=len(togo))
            write_togo(out / "togo.json", togo, bins, clears, best["frames"] if best else None)
        (out / "archive_summary.json").write_text(json.dumps(summary))
    return {"archive": archive, "best": best, "summary": summary}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Go-Explore phase 1: find a clearing trajectory")
    ap.add_argument("--start-state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-frames", type=int, default=0, help="0 = the env's scaled default")
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--iters", type=int, default=0, help="total iterations; 0 = no limit")
    ap.add_argument("--max-frames-total", type=int, default=0, help="explored + replay frames; 0 = no limit")
    ap.add_argument("--max-seconds", type=float, default=0, help="wall time; 0 = no limit")
    ap.add_argument("--stop-after-clears", type=int, default=0, help="stop after this many clearing iterations")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--round-size", type=int, default=32, help="iterations per round (merge point)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--explore-steps", type=int, default=64)
    ap.add_argument("--repeat-prob", default="0.8,0.9,0.97", help="comma list; one is drawn per iteration")
    ap.add_argument("--policy", default="", help="ppo checkpoint, or marginal:p0,...,p7 (a fixed distribution over "
                    "the 8 ACTIONS), or self (share of new ground gained under each action along the archive's best "
                    "trajectory; selfcount = share of steps), for some "
                    "exploration actions; \"\" = off")
    ap.add_argument("--policy-prob", default="0,0.5,0.9",
                    help="comma list; one q is drawn per iteration (only with --policy)")
    ap.add_argument("--policy-prob-adapt", action="store_true",
                    help="draw q by recent success per x region instead of uniformly (needs --policy)")
    ap.add_argument("--policy-first", action="store_true",
                    help="q = 1 for a cell not chosen since its last insert or faster arrival, else 0 (GE-PS; needs "
                    "--policy; --policy-prob is not used)")
    ap.add_argument("--adapt-region", type=int, default=256, help="region width in px for --policy-prob-adapt")
    ap.add_argument("--adapt-window", type=int, default=200,
                    help="recent tasks kept per (region, q) for --policy-prob-adapt")
    ap.add_argument("--adapt-floor", type=float, default=0.1, help="least draw probability of each q")
    ap.add_argument("--select-bound", action="store_true",
                    help="after the first clear, choose only cells that could still lead to a faster clear")
    ap.add_argument("--bound-prob", type=float, default=0.5,
                    help="with --select-bound: share of choices aimed at the bins with the most slack")
    ap.add_argument("--slack-bin", type=int, default=64, help="x bin width in px of the --select-bound time profile")
    ap.add_argument("--prune-arrivals", action="store_true",
                    help="with --select-bound: stop an iteration once it cannot beat the fastest clear")
    ap.add_argument("--reopen", type=int, default=0,
                    help="after the first clear, re-open each new or faster cell this many times; 0 = off")
    ap.add_argument("--reopen-prob", type=float, default=0.5, help="with --reopen: share of choices by re-open")
    ap.add_argument("--save-at", default="", help="comma list of total frames in M, e.g. 25,50,100: copy best_trace.json "
                    "to best_trace_first.json at the first clear and to best_trace_<M>M.json at each mark; \"\" = off")
    ap.add_argument("--togo", action="store_true",
                    help="keep a time-to-goal table: for each (x, y, big) cell any clear passed through, the fewest "
                         "frames from it to the goal; written to togo.json with best_trace.json, at the end, and "
                         "as togo_<M>M.json at each --save-at mark (ppo.py --togo reads it)")
    ap.add_argument("--log-steps", action="store_true",
                    help="write every exploring step (observation, action, frames, progress, end, reward) to "
                         "<out>/steps/ in format sml-steps-v1")
    ap.add_argument("--restore", choices=("replay", "state"), default="replay")
    ap.add_argument("--x-bin", type=int, default=16)
    ap.add_argument("--y-bin", type=int, default=16)
    ap.add_argument("--cell-ground", choices=("off", "only", "key"), default="off",
                    help="only: keep an arrival only if Mario stands on something; key: add the on-ground flag to the "
                         "cell key; off: neither")
    ap.add_argument("--doom-tries", type=int, default=0,
                    help="mark a cell doomed once this many iterations from its entry all ended within --doom-steps "
                         "steps; doomed cells rank arrivals by steps alive, then frames; 0 = off")
    ap.add_argument("--doom-steps", type=int, default=32)
    ap.add_argument("--frontier-prob", type=float, default=0.5)
    ap.add_argument("--frontier-frac", type=float, default=0.1)
    ap.add_argument("--verbose", type=int, default=0, help="print every this many rounds; 0 = quiet")
    return ap


def main() -> None:
    args = parser().parse_args()
    if not 1 <= args.workers <= 64:
        raise SystemExit("--workers must be 1 to 64")
    r = run(args)["summary"]
    print(json.dumps({k: v for k, v in r.items() if k not in ("history", "cells_per_x_bin")}))


if __name__ == "__main__":
    main()

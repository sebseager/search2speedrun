"""PPO for Super Mario Land 1-1 frame minimization (single file, CleanRL style).

Other levels: `--start-state PATH` (a level's first playable frame, see env.py). Episodes then start
there, a clear is a goal touch in that level, and the frame cap scales with the level's length.

Multi-level (off by default): `--start-states A,B,C` (L level starts). Env j always plays level j % L, so
each env's cap, door, restart pool, and focus bins stay those of one level; num_envs must be a multiple of L.
The policy is not told the level. Per level: a SIL buffer of the best `--sil-top` clears, greedy and offset
evaluations (every level each time), best_trace_<lv>.json, best_lower_trace_<lv>.json, best_greedy_trace_<lv>.json, and a `levels` entry in progress.jsonl with that
level's fields (its `frames` are its training envs' emulated frames; SIL replay frames are global). The
top-level per-level fields (best_goal, greedy_goal, sil_goals, ...) are None. Checkpoints over all levels:
best_greedy.pt = fewest levels not cleared greedily, then the lowest sum of greedy goals; best_robust.pt =
fewest failing or slow offsets summed over levels, then the lowest sum of per-level worst net goals;
best_fast.pt = lowest sum of per-level worst, then of per-level mean, among evaluations clearing every offset
of every level. best_deploy.pt (the policy to deploy) = fewest failed start offsets summed over levels, then
the lowest sum of per-level worst net goals, then of per-level means; unlike
best_robust.pt it never ranks a checkpoint that fails a start above one that clears every start. With one level these are the single-level rules. --elite-dir is single-level; --sil-init takes LEVEL=PATH
entries with several levels. --demo-restart-prob starts that share of training episodes from states along the
--sil-init clear of the env's level (env.py), so the policy practices every part of a level it cannot reach yet.

Input modes (off by default): --obs-tiles sem or raw+sem gives the network world-independent background tile
classes (tiles.py), and --no-obs-time hides the frame-cap fraction. Both act inside Agent (env and rollouts
unchanged), are stored in the checkpoint config, and must match the --init checkpoint.

Hold lengths (off by default): --holds 1,4,16 lets each decision also pick how long to hold its buttons, as
multipliers of --frame-skip (env.py: action a holds ACTIONS[a % 8] for frame_skip * mult[a // 8] frames). It is
a semi-MDP: a step's discount is gamma_frame ** (frames it emulated), in GAE and in the SIL returns. The
setting is stored in the checkpoint config and must match the --init checkpoint. Not supported with it yet:
--sil-init, --elite-dir (their clears are split into fixed frame_skip blocks), and so --demo-restart-prob.
Progress rows then add `hold_decisions` and `hold_frames`: the share of the last rollout's decisions and
emulated frames at each hold length.

Time-to-goal shaping (off by default): --togo PATH takes the table of `explore.py --togo` and adds potential
shaping to the training rewards (env.py), phi = togo_coef * (h_max - h(cell)) / 100 (>= 0, so a death never
pays), discounted per step exactly as GAE
discounts (gamma_frame ** the step's frames). Single-level only. Greedy evaluation, SIL replays, and all logged
times are not shaped, and `mean_return` stays the unshaped return; progress rows add `mean_shaping` (the mean
undiscounted sum of F per recent episode), and config.json records the table as `togo_table`. --sil-init
with --sil-coef 0 and --demo-restart-prob > 0 uses the clear only for restart states (no imitation loss).

Heuristic-guided RL (HuRL, off by default): --togo PATH --togo-mode hurl --hurl-gamma-frame G0 uses the same
table as a heuristic value h (env.py) instead of a potential. The learner discounts every step with the shorter
G = G_t ** (the step's frames) in place of gamma_frame (GAE and its bootstrap), and the envs add (g - G) * h(s')
to the training reward, g = gamma_frame ** (the step's frames). With --hurl-anneal-frames N > 0, G_t rises
linearly from G0 at training frame 0 to --gamma-frame at frame N and stays there; it is set at the start of each
rollout and logged as `hurl_gamma_frame` in each progress row. `mean_shaping` is then the mean undiscounted sum
of the added reward per recent episode; `mean_return` stays unshaped. Not with --sil-coef > 0 or --start-states.

Failure restarts (off by default): --fail-restart-prob Q starts that share of the training episodes from the
state shortly before one of the env's own recent deaths (env.py: on a death, the state --fail-back LO,HI frames
earlier is rebuilt by replaying the episode's recorded frames, for a share --fail-keep of the deaths, and joins
a first-in-first-out set of --fail-pool-size). The draw comes first, so --demo-restart-prob and --restart-prob apply to the remaining
episodes. The replayed frames count in `frames` and the --total-frames budget; progress rows add
`fail_replay_frames` (their running total) and `fail_restart_frac`. --restart-clears P1,P2 adds the states of more clears to the --sil-init restart set (never
imitated). Every progress row has `full_clear_rate`, `full_n`, and `full_clear_frames`: the clear share and mean
clear time of the last (up to 100) training episodes that began at the level start, which compare across
restart settings (`clear_rate` pools restart episodes).

Success-gated imitation (off by default): --sil-gate-clear T scales the SIL weight by max(0, 1 - c / T), c =
`full_clear_rate` (0 until 20 level-start episodes have ended). While the weight is 0 there is no imitation
step and no replay of own clears for the buffer; both resume if c falls below T. Rows add `sil_w`.
--sil-gate-start N keeps the weight at 0 for the first N frames (imitation only as a fallback).

Run from the repo root (scripts/train.sh has the paper's options):
  uv run --extra rl python -m sml.rl.ppo --out results/<run> --workers 3 --num-envs 24

Budget accounting (progress.jsonl, one line per update):
  * `evals` / `frames`: training episodes finished and frames emulated for training in this run (start
    perturbation frames included). Greedy evaluation is NOT included; it is logged separately as
    `greedy_evals` / `greedy_frames`. With own-state restarts (`--restart-prob`), a restart episode is one
    eval (`restart_evals` counts them) and only its newly emulated frames count. With
    `--restart-mode replay`, the frames replayed from S0 to reach a restart state are not in `frames` (or in
    the `--total-frames` budget); `replay_frames` logs their cumulative total. With self-imitation
    (`--sil-coef`), the frames spent replaying the run's own clears to rebuild observations are included in
    `frames` and also logged as `sil_replay_frames`.
  * `chain_evals` / `chain_frames`: the same, summed over the whole `--init` chain (parent totals are read
    from the parent checkpoint and also recorded in config.json as `init_chain`).
  * `best_goal`, `best_exit`, `best_sb`: best clearing training episode of this run (exploration noise
    included); `chain_best_goal` / `chain_best_sb` include the parents. `greedy_goal`, `greedy_exit`,
    `greedy_sb`: the latest greedy evaluation (deterministic start, N = 0), repeated on every line.
  * `goal` is the scorer's `goal`; `sb` is SpeedrunBench's score `goal + time_left + 357` (lower door).
  * `best_fast_key`: with offset evaluations on, the best [worst, mean] net goal over the offsets among
    evaluations where every offset cleared; `best_fast.pt` holds that policy. `best_robust.pt` is unchanged.
  * `clear_rate`, `cap_rate`, `death_rate`: share of the last 100 finished training episodes that cleared,
    hit the frame cap, or ended in a death.
  * `sil_src`: where each SIL buffer entry came from (own, init, elite), in the order of `sil_goals`.
    `sil_init_frames` (`--sil-init`) and `elite_frames` (`--elite-dir`) count the frames replayed to rebuild
    clears from other runs; they are not in `frames`. `elite_in` counts buffer entries from other runs.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .. import scorer
from . import tiles
from .env import ACTIONS, GRID_H, GRID_W, N_VEC, SmlEnv, TogoTable, parse_holds
from .vecenv import VecEnv


@dataclass
class Config:
    out: str = "results/run"
    variant: str = "ppo-baseline"  # method label for reporting
    seed: int = 1
    workers: int = 3  # emulator processes
    num_envs: int = 24  # total environments, split evenly over workers
    total_frames: int = 20_000_000  # budget in emulated frames
    frame_skip: int = 4
    max_frames: int = 4000  # episode frame cap at 1-1's length; other levels scale it (env.py)
    num_steps: int = 128  # rollout length per env
    gamma_frame: float = 0.998  # discount per emulated frame; per step it is gamma_frame ** frame_skip
    gae_lambda: float = 0.95
    lr: float = 2.5e-4
    anneal_lr: bool = True
    update_epochs: int = 4
    num_minibatches: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    pre_frames: int = 0  # start perturbation: up to this many frames before the policy acts
    pre_mode: str = "idle"  # idle or random
    action_noise: float = 0.0  # per-step probability of a random action
    sticky: float = 0.0  # per-frame probability of repeating the previous mask
    require_lower: bool = False  # only lower-door touches count as clears
    restart_prob: float = 0.0  # own-state restarts (env.py); 0 = plain PPO
    pool_size: int = 16  # snapshots kept per env for restarts
    snap_every: float = 200.0  # mean steps between snapshots
    focus: bool = False  # snapshot where the env's own episodes are slow (env.py)
    time_cost: float = 0.5  # reward per frame in px of progress (env.py); 0.5 = baseline
    restart_noise: float = 0.0  # random-action rate in restart episodes only (env.py)
    restart_mode: str = "state"  # how restarts reach a snapshot: state (save state) or replay (from S0)
    start_state: str = ""  # saved level start (env.py); "" = S0 of 1-1
    start_states: str = ""  # multi-level: comma-separated level starts; env j plays level j % L. "" = off
    sil_coef: float = 0.0  # self-imitation learning weight; 0 = off
    sil_top: int = 8  # keep the best this many of the run's own clears
    sil_fade_frames: int = 0  # > 0: the SIL weight falls linearly from --sil-coef at frame 0 to 0 at this many
    # frames and stays 0: after that there is no imitation step and no replay of own clears for the buffer.
    # Imitation teaches the level quickly; under noise, imitating fast clears then keeps the policy brittle.
    sil_gate_clear: float = 0.0  # > 0: the SIL weight is --sil-coef * max(0, 1 - c / this), with c the clear share
    # of the last (up to 100) training episodes that began at the level start (`full_clear_rate`; taken as 0
    # until 20 such episodes have ended). Imitation is on while the policy cannot yet clear from the start
    # under the training noise, fades as it learns to, and comes back if the share falls again.
    sil_gate_start: int = 0  # with --sil-gate-clear: the SIL weight is 0 before this many training frames, so
    # the policy first learns without imitation and the clear is imitated only if it still fails to clear.
    sil_recent: bool = False  # the SIL buffer holds the policy's own steps of its most recent clearing training
    # episodes (first in, first out, about --sil-recent-steps steps), not the fastest clears. A restarted
    # episode gives only the steps played after the restart, so a clear's prefix is never imitated. The steps
    # come from the rollout itself: no replay. The --sil-init clear seeds the buffer and ages out. Under noise
    # the fastest clears are the lucky ones; the recent ones are what the current policy can repeat.
    sil_recent_steps: int = 16384
    sil_recent_check: bool = False  # tests: replay each clear taken by --sil-recent and compare it with the rollout
    sil_batch: int = 512
    sil_steps: int = 4  # SIL minibatch steps per update
    sil_vcoef: float = 0.01
    eval_every: int = 10  # updates between greedy evaluations
    offset_eval_every: int = 0  # updates between greedy runs at every N = 0..pre_frames; 0 = off.
    # When on, real starts oversample the offsets the greedy policy fails or is slow on (weight 5 vs 1).
    ckpt_every: int = 50  # updates between checkpoints
    ckpt_marks: str = ""  # comma-separated frame counts (e.g. 5e6,10e6,20e6): keep a copy of the checkpoint at the
    # first update whose `frames` reaches each mark, as ckpt_<mark in M>M.pt (fpc against frames as a curve)
    init: str = ""  # checkpoint to initialize weights from (a pretrained network)
    device: str = "cuda"
    torch_threads: int = 1  # learner CPU threads; raise for --device cpu
    emb: int = 8  # tile embedding size
    hidden: int = 256  # width of the two fully connected layers
    sil_init: str = ""  # comma-separated clears to seed the SIL buffer with (needs --sil-coef): PATH, or
    # LEVEL=PATH with --start-states (for example 4-1=runs/explore/4-1/best_trace.json)
    elite_dir: str = ""  # shared folder for trading SIL clears with other runs (needs --sil-coef, --elite-every)
    elite_every: int = 0  # updates between elite-dir exchanges; 0 = off
    fail_penalty: float = 5.0  # reward subtracted on a death or at the frame cap (env.py)
    caps: str = ""  # per-level frame caps, "3-1=9600,4-1=7000"; levels not listed keep the scaled cap
    demo_restart_prob: float = 0.0  # share of training episodes that start from a state of a --sil-init clear
    demo_every: int = 8  # policy steps between the demonstration snapshots (env.py)
    restart_clears: str = ""  # more clears (comma-separated paths) whose states join the demonstration restart
    # set; never imitated. Single-level; needs --demo-restart-prob.
    restart_gate_clear: float = 0.0  # > 0, with --restart-clears: a demonstration restart takes a state of the
    # --restart-clears clears with probability min(1, c / this) and a state of the --sil-init clear otherwise,
    # with c the level-start clear share as in --sil-gate-clear. The policy practices the other clears' route
    # in proportion to how reliably it already clears from the start, and goes back to the --sil-init clear's
    # states if that share falls.
    demo_restart_gate: float = 0.0  # > 0: the share of training episodes that start from a demonstration
    # state is --demo-restart-prob * max(0, 1 - c / this), with c the level-start clear share as in
    # --sil-gate-clear. Demonstration starts teach the level; they also show its later parts only as the
    # demonstration arrives there (its timing, made without noise). As the policy comes to clear from the
    # start under the training noise, training moves to whole episodes from the start, which is what the test
    # measures, and comes back to demonstration starts if the share falls.
    safe_coef: float = 0.0  # > 0: failure-localized imitation of the first --sil-init clear (the "safe" clear).
    # The level is cut into --safe-bin px bins. A bin's hazard is the share of recent training episodes that
    # reached it and then failed (death or frame cap) with their furthest x in it. A step of the clear whose
    # x lies in a bin, or in the bin before it, gets the weight min(1, hazard / --safe-hazard). Each update
    # adds --sil-steps minibatch steps of this weight times -log pi(clear's action | clear's observation) over
    # the weighted steps: plain behavior cloning, not clipped by the critic. Where the policy does not fail
    # there is no imitation; where it fails, it is pulled to what the clear does there.
    safe_hazard: float = 0.1  # the hazard at which a bin's weight reaches 1
    safe_bin: int = 128  # bin width in px
    safe_window: int = 2000  # training episodes the hazards are measured on (the most recent ones)
    safe_min: int = 30  # a bin's hazard counts as 0 until this many of those episodes reached it
    fail_restart_prob: float = 0.0  # share of training episodes that start just before one of the env's own
    # recent deaths (env.py). Drawn first; the other restart shares apply to the rest.
    fail_pool_size: int = 16  # failure states kept per env, first in first out
    fail_keep: float = 0.5  # share of deaths whose earlier state is rebuilt by replay (env.py)
    fail_back: str = "30,180"  # a failure snapshot is taken between this many frames before the death
    obs_tiles: str = "raw"  # background input: raw (tile id embedding), sem (tile class only, tiles.py), or
    # raw+sem (both). sem and raw+sem also give a sprite-present plane. Computed in the network; env unchanged.
    obs_time: bool = True  # False: the network sees 0 in place of the frame-cap fraction (vec[11])
    holds: str = ""  # hold length multipliers of frame_skip, "1,4,16" (8 actions per length); "" = frame_skip only
    novelty_coef: float = 0.0  # visit-count exploration bonus per new (x, y) cell of an episode (env.py); 0 = off
    novelty_bin: int = 16  # cell size in px for the bonus
    togo: str = ""  # time-to-goal table from explore.py --togo, used as a shaping potential (env.py); "" = off
    togo_coef: float = 0.5  # reward per frame of known time to the goal, in px like time_cost
    togo_mode: str = "shape"  # how --togo is used: shape (potential shaping) or hurl (HuRL, env.py)
    hurl_gamma_frame: float = 0.0  # hurl: the shorter discount per frame at frame 0 (required, <= gamma_frame)
    hurl_anneal_frames: int = 0  # hurl: raise it linearly to gamma_frame by this many training frames; 0 = constant


# -- network ------------------------------------------------------------------------------------------
def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


OBS_TILES = ("raw", "sem", "raw+sem")
V_TIME = 11  # index of the frame-cap fraction in `vec` (env.py)


class Trunk(nn.Module):
    """The observation trunk: tile embeddings, three convolutions, and two fully connected layers of `hidden`
    units."""

    def __init__(self, emb: int = 8, hidden: int = 256, obs_tiles: str = "raw", obs_time: bool = True):
        super().__init__()
        if obs_tiles not in OBS_TILES:
            raise ValueError(f"obs_tiles must be one of {OBS_TILES}, not {obs_tiles!r}")
        self.obs_tiles, self.obs_time = obs_tiles, obs_time
        if obs_tiles != "sem":
            self.emb_bg = nn.Embedding(256, emb)
        self.emb_spr = nn.Embedding(256, emb)
        if obs_tiles == "raw":
            c = 4 * emb  # two stacked frames, background and sprite layers
        else:  # per frame: [raw bg embedding], sprite embedding, class one-hot, sprite present
            self.register_buffer("tile_class", torch.as_tensor(tiles.CLASS, dtype=torch.long))
            c = 2 * ((obs_tiles == "raw+sem") * emb + emb + tiles.N_CLASSES + 1)
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, 3, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 3, stride=2, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=2, padding=1)), nn.ReLU(),
            nn.Flatten())
        n_conv = 64 * ((GRID_H + 3) // 4) * ((GRID_W + 3) // 4)
        self.body = nn.Sequential(layer_init(nn.Linear(n_conv + N_VEC, hidden)), nn.ReLU(),
                                  layer_init(nn.Linear(hidden, hidden)), nn.ReLU())

    def features(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        g = grid.long()  # [B, 4, H, W]: bg_t, spr_t, bg_t-1, spr_t-1
        if self.obs_tiles == "raw":
            x = torch.cat([self.emb_bg(g[:, 0]), self.emb_spr(g[:, 1]),
                           self.emb_bg(g[:, 2]), self.emb_spr(g[:, 3])], dim=-1)
        else:
            parts = []
            for bg, spr in ((g[:, 0], g[:, 1]), (g[:, 2], g[:, 3])):
                if self.obs_tiles == "raw+sem":
                    parts.append(self.emb_bg(bg))
                parts += [self.emb_spr(spr), nn.functional.one_hot(self.tile_class[bg], tiles.N_CLASSES).float(),
                          (spr > 0).float()[..., None]]
            x = torch.cat(parts, dim=-1)
        if not self.obs_time:
            vec = vec.clone()
            vec[:, V_TIME] = 0
        x = self.conv(x.permute(0, 3, 1, 2))
        return self.body(torch.cat([x, vec], dim=1))


class Agent(Trunk):
    def __init__(self, emb: int = 8, hidden: int = 256, obs_tiles: str = "raw", obs_time: bool = True,
                 holds: str = ""):
        super().__init__(emb, hidden, obs_tiles, obs_time)
        self.holds = holds
        self.actor = layer_init(nn.Linear(hidden, len(ACTIONS) * len(parse_holds(holds) or (1,))), std=0.01)
        self.critic = layer_init(nn.Linear(hidden, 1), std=1.0)

    def value(self, grid, vec):
        return self.critic(self.features(grid, vec)).squeeze(-1)

    def act(self, grid, vec, action=None):
        h = self.features(grid, vec)
        dist = torch.distributions.Categorical(logits=self.actor(h))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def greedy(self, grid: np.ndarray, vec: np.ndarray, device) -> int:
        g = torch.as_tensor(grid[None], device=device)
        v = torch.as_tensor(vec[None], device=device)
        return int(self.actor(self.features(g, v)).argmax())


def agent_size(cfg: dict) -> dict:
    """Agent arguments stored in a checkpoint's config (sizes and input modes); checkpoints older than a field
    have its default."""
    return {k: cfg.get(k, getattr(Config, k)) for k in ("emb", "hidden", "obs_tiles", "obs_time", "holds")}


def parse_marks(spec: str) -> list[float]:
    """--ckpt-marks: comma-separated frame counts, ascending."""
    return sorted(float(x) for x in spec.split(",") if x.strip())


def mark_name(m: float) -> str:
    """File name of the checkpoint kept at frame mark `m`: ckpt_5M.pt, ckpt_2.5M.pt."""
    return f"ckpt_{m / 1e6:g}M.pt"


def load_agent(path, device="cpu") -> tuple[Agent, dict]:
    ck = torch.load(path, map_location=device, weights_only=True)
    agent = Agent(**agent_size(ck["config"])).to(device)
    agent.load_state_dict(ck["model"])
    agent.eval()
    return agent, ck["config"]


def run_episode(agent: Agent, env: SmlEnv, device, greedy: bool = True, pre_n: int | None = None) -> dict:
    """Run one episode with the policy; returns the env's end-of-episode result."""
    o = env.reset(pre_n)
    done = False
    while not done:
        with torch.no_grad():
            if greedy:
                a = agent.greedy(o["grid"], o["vec"], device)
            else:
                a = int(agent.act(torch.as_tensor(o["grid"][None], device=device),
                                  torch.as_tensor(o["vec"][None], device=device))[0])
        o, _, done, _ = env.step(a)
    return dict(env.result)


def replay_clear(env: SmlEnv, pre_n: int, acts: list[int], gamma: float, trace: list[int]):
    """Replay the policy's own clearing episode from the start state to recover (obs, action, discounted return).
    Each step replays the episode's executed masks (`trace`, which differ from ACTIONS[a] under sticky
    actions), so the observations are the ones the policy saw. `env` must not be sticky or noisy.
    `gamma` is the discount per frame_skip frames; a step of n frames (holds) is discounted gamma ** (n / k).
    Returns None if the replay does not reproduce a clear."""
    o = env.reset(pre_n)
    if env.trace != list(trace[:pre_n]):  # start frames differ (pre_mode="random"): cannot rebuild
        return None
    grids, vecs, rews, lens = [], [], [], []
    k, pos = env.frame_skip, pre_n
    for a in acts:
        grids.append(o["grid"])
        vecs.append(o["vec"])
        n = k * env.holds[a // len(ACTIONS)]
        o, r, d, _ = env.step(a, trace[pos:pos + n])
        pos += n
        rews.append(r)
        lens.append(n)
        if d:
            break
    if not (env.done and env.result["cleared"]) or len(rews) != len(acts) or env.trace != list(trace):
        return None
    ret = np.zeros(len(rews), np.float32)
    g = 0.0
    for t in reversed(range(len(rews))):
        g = rews[t] + gamma ** (lens[t] / k) * g  # gamma ** 1.0 == gamma without holds
        ret[t] = g
    return np.stack(grids), np.stack(vecs), np.array(acts), ret, env.result["goal"]


def split_trace(trace, frame_skip: int, max_pre: int) -> tuple[int, list[int]] | None:
    """Recover (idle start offset, action per step) from a clear's frame trace, or None if it is not
    `max_pre` or fewer idle frames followed by masks from ACTIONS held for `frame_skip` frames each (the
    last step may be cut short by the goal). A best_trace.json does not record its offset: its idle
    frames are leading 0 masks, which look the same as leading noop steps. The largest valid offset is
    used; any valid split replays the same frames, so it is a trajectory this env could have produced."""
    trace = [int(m) for m in trace]
    lead = next((i for i, m in enumerate(trace) if m), len(trace))
    for pre_n in range(min(lead, max_pre), -1, -1):
        acts = []
        for s in range(pre_n, len(trace), frame_skip):
            blk = trace[s:s + frame_skip]
            if blk.count(blk[0]) != len(blk) or blk[0] not in ACTIONS:
                break
            acts.append(ACTIONS.index(blk[0]))
        else:
            return pre_n, acts
    return None


def rebuild_trace(env: SmlEnv, trace, gamma: float, max_pre: int):
    """SIL data (as `replay_clear`) from a clear's frame trace made by another run. Raises ValueError if the
    trace cannot be expressed in this env's actions and frame skip or does not clear on replay."""
    split = split_trace(trace, env.frame_skip, max_pre)
    if split is None:
        raise ValueError(f"not expressible as <= {max_pre} idle frames and ACTIONS at frame skip {env.frame_skip}")
    rep = replay_clear(env, split[0], split[1], gamma, trace)
    if rep is None:
        raise ValueError("does not reproduce a clear on replay from this run's start state")
    return rep


def hurl_gamma_at(frames: int, g0: float, g_end: float, n: int) -> float:
    """HuRL's shorter discount per frame after `frames` training frames: linear from g0 at 0 to g_end at n,
    then g_end. n = 0 keeps g0."""
    if n <= 0:
        return g0
    return g0 + (g_end - g0) * min(1.0, frames / n)


def gae(rewards, values, dones, next_value, next_done, gamma, lam):
    """Advantages [T, N]. `gamma`: the discount of each step, a float or a [T, N] tensor (with holds,
    gamma_frame ** frames of that step). Lambda is applied per decision, not per frame."""
    T = len(rewards)
    adv = torch.zeros_like(rewards)
    last = 0
    for t in reversed(range(T)):
        nonterm = 1.0 - (next_done if t == T - 1 else dones[t + 1])
        nv = next_value if t == T - 1 else values[t + 1]
        g = gamma[t] if torch.is_tensor(gamma) else gamma
        delta = rewards[t] + g * nv * nonterm - values[t]
        adv[t] = last = delta + g * lam * nonterm * last
    return adv


# -- training -------------------------------------------------------------------------------------------
def git_state() -> str:
    """Commit of the code that runs ("" outside a git checkout)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        out = ""
    return out


def code_sha1() -> dict:
    """SHA-1 (first 10 hex digits) of the trainer and env sources, so a run names the code that made it."""
    d = Path(__file__).parent
    return {n: hashlib.sha1((d / n).read_bytes()).hexdigest()[:10] for n in ("ppo.py", "env.py", "vecenv.py")}


def demo_steps(env: SmlEnv, trace, max_pre: int):
    """Replay a clear's frame trace without noise and return, per policy step, the observation the action was
    chosen on, the action, and Mario's x (level progress) before the step: (grids, vecs, actions, xs).
    Raises ValueError if the trace is not expressible in this env's actions or does not clear."""
    split = split_trace(trace, env.frame_skip, max_pre)
    if split is None:
        raise ValueError(f"not expressible as <= {max_pre} idle frames and ACTIONS at frame skip {env.frame_skip}")
    pre_n, acts = split
    o = env.reset(pre_n)
    grids, vecs, xs = [], [], []
    k, pos = env.frame_skip, pre_n
    for a in acts:
        grids.append(o["grid"])
        vecs.append(o["vec"])
        xs.append(env.emu.progress)
        o, _, d, _ = env.step(a, trace[pos:pos + k])
        pos += k
        if d:
            break
    if not (env.done and env.result["cleared"]) or len(xs) != len(acts):
        raise ValueError("does not reproduce a clear on replay from this run's start state")
    return np.stack(grids), np.stack(vecs), np.array(acts), np.array(xs)


def bin_hazards(episodes, bin_px: int, min_n: int) -> np.ndarray:
    """Per-bin failure hazard from `episodes`, rows of (start x, furthest x, failed). Bin b covers x in
    [b * bin_px, (b + 1) * bin_px). An episode reached bin b if it started at or before the bin's end and its
    furthest x is at or past the bin's start; it failed there if it failed with its furthest x in the bin.
    hazard = failed there / reached, and 0 where fewer than min_n episodes reached the bin."""
    if not len(episodes):
        return np.zeros(1)
    ep = np.asarray(episodes, dtype=np.float64)
    sb, eb = (ep[:, 0] // bin_px).astype(int), (ep[:, 1] // bin_px).astype(int)
    n = int(eb.max()) + 1
    reached, failed = np.zeros(n), np.zeros(n)
    for s0, e0, f in zip(sb, eb, ep[:, 2]):
        reached[s0:e0 + 1] += 1
        failed[e0] += f
    return np.where(reached >= min_n, failed / np.maximum(reached, 1), 0.0)


def safe_weights(xs: np.ndarray, hazards: np.ndarray, bin_px: int, h0: float) -> np.ndarray:
    """Weight of each step of the safe clear: min(1, hazard / h0), with the hazard the larger of its own bin's
    and the next bin's (a fall is counted where it ends, the jump that caused it comes before)."""
    h = np.concatenate([hazards, [0.0, 0.0]])
    b = np.minimum(xs // bin_px, len(hazards)).astype(int)
    return np.minimum(1.0, np.maximum(h[b], h[b + 1]) / h0).astype(np.float32)


def start_clear_share(full_recent, min_n: int = 20) -> float:
    """Clear share of `full_recent`, the (cleared, frames) pairs of recent level-start episodes; 0 while fewer
    than min_n have ended."""
    return float(np.mean([e[0] for e in full_recent])) if len(full_recent) >= min_n else 0.0


def success_gate(full_recent, threshold: float, min_n: int = 20) -> float:
    """--sil-gate-clear: the factor on the SIL weight, max(0, 1 - c / threshold). c is the clear share of
    `full_recent`, the (cleared, frames) pairs of recent level-start episodes; 0 while fewer than min_n."""
    return max(0.0, 1.0 - start_clear_share(full_recent, min_n) / threshold)


def train(cfg: Config) -> None:
    if cfg.elite_dir and not cfg.sil_coef:
        raise ValueError("--elite-dir needs --sil-coef > 0")
    if cfg.sil_init and not (cfg.sil_coef or cfg.demo_restart_prob):
        raise ValueError("--sil-init needs --sil-coef > 0 or --demo-restart-prob > 0")
    if cfg.sil_recent and (not cfg.sil_coef or cfg.elite_dir):
        raise ValueError("--sil-recent needs --sil-coef > 0 and does not go with --elite-dir")
    if cfg.sil_fade_frames < 0 or (cfg.sil_fade_frames and (not cfg.sil_coef or cfg.elite_dir)):
        raise ValueError("--sil-fade-frames must be >= 0, needs --sil-coef > 0, and does not go with --elite-dir")
    if cfg.sil_gate_clear < 0 or (cfg.sil_gate_clear and (not cfg.sil_coef or cfg.elite_dir or cfg.start_states)):
        raise ValueError("--sil-gate-clear must be >= 0, needs --sil-coef > 0, and does not go with --elite-dir "
                         "or --start-states")
    if cfg.sil_gate_start < 0 or (cfg.sil_gate_start and not cfg.sil_gate_clear):
        raise ValueError("--sil-gate-start must be >= 0 and needs --sil-gate-clear")
    if cfg.safe_coef < 0 or (cfg.safe_coef and (not cfg.sil_init or cfg.start_states or cfg.safe_hazard <= 0
                                                or cfg.safe_bin < 1 or cfg.safe_window < 1)):
        raise ValueError("--safe-coef must be >= 0, needs a --sil-init clear, a single level, and positive "
                         "--safe-hazard, --safe-bin, and --safe-window")
    if cfg.demo_restart_gate < 0 or (cfg.demo_restart_gate and (not cfg.demo_restart_prob or cfg.start_states)):
        raise ValueError("--demo-restart-gate must be >= 0, needs --demo-restart-prob, and is single-level")
    if cfg.restart_gate_clear < 0 or (cfg.restart_gate_clear and not cfg.restart_clears):
        raise ValueError("--restart-gate-clear must be >= 0 and needs --restart-clears")
    if cfg.togo and cfg.start_states:
        raise ValueError("--togo is single-level; not with --start-states")
    hurl = cfg.togo_mode == "hurl"
    if cfg.togo_mode not in ("shape", "hurl"):
        raise ValueError(f"--togo-mode must be shape or hurl, not {cfg.togo_mode!r}")
    if hurl and not cfg.togo:
        raise ValueError("--togo-mode hurl needs --togo")
    if hurl and cfg.sil_coef:
        raise ValueError("--togo-mode hurl is not supported with --sil-coef > 0 (its returns would mix discounts)")
    if hurl and not 0 < cfg.hurl_gamma_frame <= cfg.gamma_frame:
        raise ValueError("--togo-mode hurl needs 0 < --hurl-gamma-frame <= --gamma-frame")
    if not hurl and (cfg.hurl_gamma_frame or cfg.hurl_anneal_frames):
        raise ValueError("--hurl-gamma-frame and --hurl-anneal-frames need --togo-mode hurl")
    if bool(cfg.elite_dir) != (cfg.elite_every > 0):
        raise ValueError("--elite-dir and --elite-every > 0 go together")
    holds = parse_holds(cfg.holds)
    if holds and (cfg.sil_init or cfg.elite_dir or cfg.demo_restart_prob):
        raise ValueError("--sil-init, --elite-dir, and --demo-restart-prob are not supported with --holds yet")
    multi = bool(cfg.start_states)
    starts = cfg.start_states.split(",") if multi else [cfg.start_state]
    L = len(starts)
    if multi:
        if cfg.start_state:
            raise ValueError("--start-state and --start-states are exclusive")
        if cfg.elite_dir:
            raise ValueError("--elite-dir is single-level; not with --start-states")
        if any("=" not in x for x in filter(None, cfg.sil_init.split(","))):
            raise ValueError("--sil-init needs LEVEL=PATH entries with --start-states")
        if not all(starts) or cfg.num_envs % L:
            raise ValueError(f"--start-states needs non-empty paths and num_envs a multiple of {L} levels")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    env_kwargs = dict(frame_skip=cfg.frame_skip, max_frames=cfg.max_frames, pre_frames=cfg.pre_frames,
                      pre_mode=cfg.pre_mode, action_noise=cfg.action_noise,
                      sticky=cfg.sticky, require_lower=cfg.require_lower,
                      restart_prob=cfg.restart_prob, pool_size=cfg.pool_size, snap_every=cfg.snap_every,
                      focus=cfg.focus, time_cost=cfg.time_cost, restart_noise=cfg.restart_noise,
                      restart_mode=cfg.restart_mode, start_state=cfg.start_state,
                      fail_penalty=cfg.fail_penalty, holds=holds,
                      novelty_coef=cfg.novelty_coef, novelty_bin=cfg.novelty_bin,
                      togo=cfg.togo, togo_coef=cfg.togo_coef, gamma_frame=cfg.gamma_frame,
                      togo_mode=cfg.togo_mode, hurl_gamma_frame=cfg.hurl_gamma_frame if hurl else None,
                      fail_restart_prob=cfg.fail_restart_prob, fail_pool_size=cfg.fail_pool_size,
                      fail_keep=cfg.fail_keep,
                      fail_back=tuple(int(x) for x in cfg.fail_back.split(",")))
    if not 0 <= cfg.fail_restart_prob <= 1 or len(env_kwargs["fail_back"]) != 2 or not (
            0 < env_kwargs["fail_back"][0] <= env_kwargs["fail_back"][1]):
        raise ValueError("--fail-restart-prob must be in [0, 1] and --fail-back must be LO,HI with 0 < LO <= HI")
    if cfg.fail_restart_prob and cfg.restart_mode != "state":
        raise ValueError("--fail-restart-prob needs --restart-mode state")
    caps = {k: int(v) for k, v in (kv.split("=") for kv in filter(None, cfg.caps.split(",")))}
    probe = [SmlEnv(start_state=s) for s in starts]  # only to read each start's level
    names = [f"{e.level >> 4}-{e.level & 0xF}" for e in probe]
    del probe
    if set(caps) - set(names):
        raise ValueError(f"--caps names levels that are not trained: {sorted(set(caps) - set(names))}")
    cap_of = [caps.get(n, 0) for n in names]
    # Demonstrations (--sil-init): (level index, path, frame trace). With several levels each entry names its level.
    demos = []
    for item in filter(None, cfg.sil_init.split(",")):
        lvl, sep, path = item.partition("=")
        if multi != bool(sep) or (sep and lvl not in names):
            raise ValueError(f"--sil-init {item}: use LEVEL=PATH with --start-states (levels {names}), PATH without")
        demos.append((names.index(lvl) if sep else 0, path if sep else item,
                      [int(m) for m in scorer.load_trace(path if sep else item)]))
    demo_of = [None] * L  # first demonstration of each level, as the env's `demo` argument
    if cfg.demo_restart_prob:
        if not demos:
            raise ValueError("--demo-restart-prob needs --sil-init clears to restart from")
        for k, path, trace in demos:
            split = split_trace(trace, cfg.frame_skip, cfg.pre_frames)
            if split is None:
                raise ValueError(f"--sil-init {path}: not expressible at frame skip {cfg.frame_skip}")
            if demo_of[k] is None:
                demo_of[k] = (split[0], split[1], trace)
    extra = []  # --restart-clears: restart states only
    if cfg.restart_clears:
        if multi or not cfg.demo_restart_prob or demo_of[0] is None:
            raise ValueError("--restart-clears is single-level and needs --sil-init and --demo-restart-prob")
        for path in filter(None, cfg.restart_clears.split(",")):
            trace = [int(m) for m in scorer.load_trace(path)]
            split = split_trace(trace, cfg.frame_skip, cfg.pre_frames)
            if split is None:
                raise ValueError(f"--restart-clears {path}: not expressible at frame skip {cfg.frame_skip}")
            extra.append((split[0], split[1], trace))
    demo_kw = [{"demo": demo_of[k], "demo_every": cfg.demo_every, "demo_restart_prob": cfg.demo_restart_prob,
                "extra_demos": tuple(extra)}
               if demo_of[k] is not None else {} for k in range(L)]
    (out / "config.json").write_text(json.dumps(
        {**dataclasses.asdict(cfg), "git": git_state(), "code_sha1": code_sha1(), "actions": ACTIONS,
         "torch": torch.__version__, "device_name": str(device)}, indent=1))

    # Fork the workers before anything touches CUDA (see vecenv.py).
    envs = VecEnv(cfg.num_envs, cfg.workers, cfg.seed,
                  per_env=[{"start_state": starts[j % L], "cap_frames": cap_of[j % L], **demo_kw[j % L]}
                           for j in range(cfg.num_envs)] if multi else None,
                  **{**env_kwargs, **({} if multi else {"cap_frames": cap_of[0], **demo_kw[0]})})
    eval_envs = [SmlEnv(frame_skip=cfg.frame_skip, max_frames=cfg.max_frames, require_lower=cfg.require_lower,
                        time_cost=cfg.time_cost, start_state=s, fail_penalty=cfg.fail_penalty, cap_frames=c,
                        holds=holds)
                 for s, c in zip(starts, cap_of)]  # one per level, in order
    eval_env = eval_envs[0]
    if len(set(names)) < L:
        raise ValueError(f"--start-states lists a level twice: {names}")
    fname = (lambda base, k: f"{base}.json") if not multi else (lambda base, k: f"{base}_{names[k]}.json")
    agent = Agent(**agent_size(dataclasses.asdict(cfg))).to(device)
    parent = {"chain_evals": 0, "chain_frames": 0, "chain_best_goal": None, "chain_best_sb": None}
    if cfg.init:
        ck = torch.load(cfg.init, map_location=device, weights_only=True)
        if agent_size(ck["config"]) != agent_size(dataclasses.asdict(cfg)):
            raise ValueError(f"{cfg.init} has network size, inputs, and holds {agent_size(ck['config'])}, but this "
                             f"run has {agent_size(dataclasses.asdict(cfg))} (--emb, --hidden, --obs-tiles, --obs-time, "
                             "--holds)")
        agent.load_state_dict(ck["model"])
        if "chain" not in ck:
            raise ValueError(f"{cfg.init} has no chain totals")
        parent = ck["chain"]
    with open(out / "config.json") as f:
        meta = json.load(f)
    meta["init_chain"] = parent
    meta["eval_env"] = {"sticky": eval_env.sticky, "action_noise": eval_env.action_noise,
                        "note": "greedy and offset evaluations (best_greedy.pt, best_robust.pt) and SIL replays"}
    start_meta = [{"level": names[k], "file": starts[k] or "S0",
                   "sha1": hashlib.sha1(e.start[0]).hexdigest(), "x0": e.x0,
                   "x_goal": e.x_goal, "max_frames_level": e.max_frames} for k, e in enumerate(eval_envs)]
    meta["start"] = start_meta if multi else start_meta[0]
    if cfg.togo:
        tt = TogoTable(cfg.togo)
        meta["togo_table"] = {"path": cfg.togo, "sha1": tt.sha1, "cells": len(tt.table), "h_unknown": tt.h_unknown,
                              "mode": cfg.togo_mode,
                              "note": "training rewards add F = gamma_step * phi(s') - phi(s), phi = togo_coef * "
                                      "(h_unknown - h(cell)) / 100, phi = 0 at episode end; greedy evaluation and "
                                      "SIL replays are not shaped" if not hurl else
                                      "HuRL: training rewards add (g - G) * h(s'), g = gamma_frame ** f, G = "
                                      "hurl_gamma_frame ** f (f = the step's frames), h = env.hurl_heuristic of the "
                                      "table, 0 at episode end; the learner discounts with G (GAE and bootstrap); G "
                                      "rises linearly from --hurl-gamma-frame to --gamma-frame over "
                                      "--hurl-anneal-frames training frames (0 = constant); greedy evaluation is "
                                      "not shaped"}
    if cfg.restart_prob and cfg.restart_mode == "state":
        meta["disclosure"] = ("Own-state restarts: training episodes may start from emulator save states of "
                              "states this policy itself visited earlier in training (with the trace from "
                              "S0 to them).")
    elif cfg.restart_prob:
        meta["disclosure"] = ("Own-state restarts by replay: training episodes may start from states this "
                              "policy itself visited earlier, reached by resetting to S0 and replaying the "
                              "recorded inputs. No save states are used. The replayed frames are not in "
                              "`frames`; they are logged as `replay_frames`.")
    if cfg.sil_coef and not (cfg.sil_init or cfg.elite_dir):
        meta["disclosure_sil"] = "Self-imitation uses only this run's own clearing episodes."
    elif cfg.sil_coef:
        meta["disclosure_sil"] = ("Self-imitation also uses clears made by other runs (--sil-init traces "
                                  "and/or clears shared through --elite-dir); see `sil_src` in progress.jsonl.")
    if cfg.sil_fade_frames:
        meta["disclosure_sil"] += (f" --sil-fade-frames: the imitation weight falls linearly to 0 at "
                                   f"{cfg.sil_fade_frames} frames; no imitation after that.")
    if cfg.sil_gate_clear:
        meta["disclosure_sil"] += (f" --sil-gate-clear: the imitation weight is scaled by max(0, 1 - c / "
                                   f"{cfg.sil_gate_clear}), c = the clear share of recent level-start episodes.")
        if cfg.sil_gate_start:
            meta["disclosure_sil"] += f" --sil-gate-start: no imitation before {cfg.sil_gate_start} frames."
    if cfg.sil_recent:
        meta["disclosure_sil"] += (" --sil-recent: the buffer holds the policy's own steps of its most recent "
                                   "clearing training episodes (first in, first out), not the fastest clears.")
    (out / "config.json").write_text(json.dumps(meta, indent=1))
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    gamma = cfg.gamma_frame ** cfg.frame_skip  # per frame_skip frames; steps of other lengths use gamma_frame ** n

    N, T = cfg.num_envs, cfg.num_steps
    grids = torch.zeros((T, N, 4, GRID_H, GRID_W), dtype=torch.uint8, device=device)
    vecs = torch.zeros((T, N, N_VEC), device=device)
    actions = torch.zeros((T, N), dtype=torch.long, device=device)
    logprobs = torch.zeros((T, N), device=device)
    rewards = torch.zeros((T, N), device=device)
    dones = torch.zeros((T, N), device=device)
    values = torch.zeros((T, N), device=device)
    nframes = torch.zeros((T, N), dtype=torch.long, device=device)  # frames each step emulated

    t0 = time.monotonic()
    g_np, v_np, frames = envs.reset()
    next_grid = torch.as_tensor(g_np, device=device)
    next_vec = torch.as_tensor(v_np, device=device)
    next_done = torch.zeros(N, device=device)
    evals = greedy_evals = greedy_frames = restart_evals = 0
    marks = parse_marks(cfg.ckpt_marks)  # frame marks whose checkpoint copy is still to be kept
    # Per-level bookkeeping, level k = env index % L (one entry when single-level).
    lv = [{"best": {"goal": None}, "best_lower": {"goal": None}, "best_greedy": None,
           "greedy": {"goal": None, "exit": None, "sb_score": None, "outcome": None, "at_frames": None},
           "by_n": None, "by_n_at": None, "recent": deque(maxlen=100), "first_clear": None,
           "evals": 0, "restart_evals": 0,
           "sil": []}  # own best clears of this level, sorted by goal
          for _ in range(L)]
    best_robust = best_gkey = best_deploy = None
    recent = deque(maxlen=100)  # all levels pooled
    full_recent = deque(maxlen=100)  # (cleared, frames) of the last episodes that began at the level start
    ep_return = np.zeros(N)
    update = 0
    log = open(out / "progress.jsonl", "a")
    t_roll = t_learn = 0.0
    sil_data, sil_dirty = None, False
    sil_frames = 0
    # --sil-recent: the rollout's own steps, kept while an episode that began in them is still running
    hist, hist_base, gstep, ep_start = [], 0, 0, [0] * cfg.num_envs
    sil_checked = 0
    best_fast = None  # (worst, mean) net goal over the offsets, among evaluations that clear every offset
    sil_init_frames = elite_frames = 0
    elite_tag = f"{cfg.variant}-s{cfg.seed}"
    elite_published: set[int] = set()  # goals of own clears written to elite_dir
    elite_seen: set[str] = set()  # elite_dir files already considered

    def chain_min(key, own):
        vals = [v for v in (parent[key], own) if v is not None]
        return min(vals) if vals else None

    def chain_state():  # chain bests are single-level only (None from a multi-level run)
        return {"chain_evals": parent["chain_evals"] + evals, "chain_frames": parent["chain_frames"] + frames,
                "chain_best_goal": chain_min("chain_best_goal", None if multi else lv[0]["best"]["goal"]),
                "chain_best_sb": chain_min("chain_best_sb", None if multi else lv[0]["best_lower"].get("sb_score"))}

    def sil_wanted(goal, k=0):
        buf = lv[k]["sil"]
        if cfg.sil_recent:  # own clears come from the rollout (below); only the --sil-init clear passes here
            return True
        return (len(buf) < cfg.sil_top or goal < buf[-1]["goal"]) and all(b["goal"] != goal for b in buf)

    def sil_insert(rep, src, trace, k=0):
        nonlocal sil_dirty
        entry = {"goal": rep[4], "data": rep[:4], "src": src, "trace": trace, "n": len(rep[2])}
        if cfg.sil_recent:  # first in, first out, by steps; the newest entry always stays
            buf = lv[k]["sil"]
            buf.append(entry)
            lv[k]["sil_steps"] = lv[k].get("sil_steps", 0) + entry["n"]
            while len(buf) > 1 and lv[k]["sil_steps"] - buf[0]["n"] >= cfg.sil_recent_steps:
                lv[k]["sil_steps"] -= buf.pop(0)["n"]
        else:
            lv[k]["sil"] = sorted(lv[k]["sil"] + [entry], key=lambda b: b["goal"])[:cfg.sil_top]
        sil_dirty = True

    def sil_tensors():
        """The SIL buffers of every level as tensors, rebuilt only after an insert."""
        nonlocal sil_data, sil_dirty
        if sil_dirty:
            allb = [b for e in lv for b in e["sil"]]  # every level's buffer, level order
            sil_data = [torch.as_tensor(np.concatenate([b["data"][j] for b in allb]), device=device)
                        for j in range(4)]
            sil_dirty = False
        return sil_data

    def elite_exchange():
        """Publish own SIL clears to elite_dir; take in better clears other runs published there."""
        nonlocal elite_frames
        d = Path(cfg.elite_dir)
        for b in lv[0]["sil"]:
            if b["src"] == "own" and b["goal"] not in elite_published:
                name = f"g{b['goal']:05d}_{elite_tag}.json"
                tmp = d / f".{name}.{os.getpid()}.tmp"  # hidden temp name, then an atomic rename
                scorer.save_trace(tmp, b["trace"], emu=eval_env.emu, goal=b["goal"], variant=cfg.variant,
                                  seed=cfg.seed, frame_skip=cfg.frame_skip, source="elite")
                os.replace(tmp, d / name)
                elite_published.add(b["goal"])
        for f in sorted(d.glob("g*_*.json")):  # ascending goal (zero-padded)
            if f.name in elite_seen or f.name.endswith(f"_{elite_tag}.json"):
                continue
            try:
                goal = int(f.name[1:].split("_", 1)[0])
            except ValueError:
                elite_seen.add(f.name)
                continue
            if not sil_wanted(goal):  # the buffer only gets better, so it never will be wanted
                elite_seen.add(f.name)
                continue
            try:
                trace = [int(m) for m in scorer.load_trace(f)]
            except (OSError, ValueError, KeyError, TypeError):  # unreadable now; try again next exchange
                continue
            elite_seen.add(f.name)
            f_before = eval_env.emulated
            try:
                rep = rebuild_trace(eval_env, trace, gamma, cfg.pre_frames)
            except ValueError as e:
                print(f"elite: skipping {f.name}: {e}", flush=True)
                rep = None
            elite_frames += eval_env.emulated - f_before
            if rep is not None and sil_wanted(rep[4]):
                sil_insert(rep, "elite", trace)

    if cfg.elite_dir:
        Path(cfg.elite_dir).mkdir(parents=True, exist_ok=True)
    for k, p, trace in demos if cfg.sil_coef else ():  # with --sil-coef 0 the clears only give restart states
        ev = eval_envs[k]
        f_before = ev.emulated
        try:
            rep = rebuild_trace(ev, trace, gamma, cfg.pre_frames)
        except ValueError as e:
            raise ValueError(f"--sil-init {p}: {e}") from None
        sil_init_frames += ev.emulated - f_before
        if sil_wanted(rep[4], k):
            sil_insert(rep, "init", trace, k)
        print(f"sil-init: {names[k]} {p} clears in {rep[4]} frames; buffer {[b['goal'] for b in lv[k]['sil']]}",
              flush=True)
    safe, safe_eps, safe_w, safe_loss = None, deque(maxlen=max(1, cfg.safe_window)), None, None
    if cfg.safe_coef:
        ev = eval_envs[0]
        f_before = ev.emulated
        try:
            sg_, sv_, sa_, safe_x = demo_steps(ev, demos[0][2], cfg.pre_frames)
        except ValueError as e:
            raise ValueError(f"--safe-coef: --sil-init {demos[0][1]}: {e}") from None
        sil_init_frames += ev.emulated - f_before
        safe = [torch.as_tensor(x, device=device) for x in (sg_, sv_, sa_)]
        meta["disclosure_safe"] = (f"--safe-coef {cfg.safe_coef}: behavior cloning of the first --sil-init clear "
                                   f"({len(safe_x)} steps), weighted per step by min(1, hazard / {cfg.safe_hazard}) "
                                   f"of its {cfg.safe_bin} px bin (the share of the last {cfg.safe_window} training "
                                   f"episodes that reached the bin and failed there).")
        (out / "config.json").write_text(json.dumps(meta, indent=1))
    if cfg.demo_restart_prob:
        meta["disclosure_demo"] = ("Restarts from demonstrations: training episodes may start from states of the "
                                   "--sil-init clears (made by another method), reached as in `restart_mode`. "
                                   "The frames to build those states are `demo_frames`, outside `frames`.")
        meta["demo_frames"] = envs.sum_attr("demo_frames")
        if cfg.restart_clears:
            meta["disclosure_demo"] += " The --restart-clears clears add their states to the same restart set."
        if cfg.demo_restart_gate:
            meta["disclosure_demo"] += (f" --demo-restart-gate: the share of episodes that start from a "
                                        f"demonstration state is --demo-restart-prob * max(0, 1 - c / "
                                        f"{cfg.demo_restart_gate}), c = the clear share of recent level-start "
                                        f"episodes.")
        if cfg.restart_gate_clear:
            meta["disclosure_demo"] += (f" --restart-gate-clear: a demonstration restart uses a --restart-clears "
                                        f"state with probability min(1, c / {cfg.restart_gate_clear}), c = the "
                                        f"clear share of recent level-start episodes.")
        (out / "config.json").write_text(json.dumps(meta, indent=1))

    if cfg.fail_restart_prob:
        meta["disclosure_fail"] = ("Failure restarts: training episodes may start from the state "
                                   f"{cfg.fail_back} frames before one of this policy's own recent training deaths. "
                                   "The frames replayed to rebuild those states are inside `frames`.")
        (out / "config.json").write_text(json.dumps(meta, indent=1))

    def save_best(rec, path, k):
        scorer.save_trace(out / path, rec["trace"], emu=eval_envs[k].emu, goal=rec["goal"], exit=rec["exit"],
                          sb_score=rec["sb_score"], source=rec["source"], evals_at=rec["evals"], frames_at=rec["frames_at"])

    def level_fields(k):
        e = lv[k]
        best, best_lower, greedy, buf = e["best"], e["best_lower"], e["greedy"], e["sil"]
        if cfg.sil_recent:  # the buffer can hold thousands of short entries: log the newest 16 and the step count
            buf = buf[-16:]
        f = {"sil_goals": [b["goal"] for b in buf], "sil_src": [b["src"] for b in buf],
             **({"sil_steps": e.get("sil_steps", 0), "sil_entries": len(e["sil"])} if cfg.sil_recent else {}),
             "best_goal": best["goal"], "best_exit": best.get("exit"), "best_sb": best.get("sb_score"),
             "best_lower_goal": best_lower["goal"], "best_lower_sb": best_lower.get("sb_score"),
             "greedy_goal": greedy["goal"], "greedy_exit": greedy["exit"], "greedy_sb": greedy["sb_score"],
             "greedy_outcome": greedy["outcome"], "greedy_at_frames": greedy["at_frames"],
             "best_greedy_goal": e["best_greedy"], "first_clear": e["first_clear"],
             "greedy_net_by_n": e["by_n"], "greedy_by_n_at_frames": e["by_n_at"]}
        return f

    def recent_fields(rec):
        if not rec:
            return {}
        rc = np.array(list(rec), dtype=np.float64)
        return dict(restart_frac=round(rc[:, 4].mean(), 3), clear_rate=round(rc[:, 0].mean(), 3),
                    mean_max_progress=round(rc[:, 1].mean(), 1), mean_return=round(rc[:, 2].mean(), 3),
                    mean_ep_frames=round(rc[:, 3].mean(), 1), cap_rate=round(rc[:, 5].mean(), 3),
                    death_rate=round(rc[:, 7].mean(), 3),
                    **({"fail_restart_frac": round(rc[:, 8].mean(), 3)} if cfg.fail_restart_prob else {}),
                    **({"mean_shaping": round(rc[:, 6].mean(), 4)} if cfg.togo else {}))

    while frames < cfg.total_frames:
        update += 1
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * max(0.0, 1.0 - frames / cfg.total_frames)
        sil_w = cfg.sil_coef * (max(0.0, 1.0 - frames / cfg.sil_fade_frames) if cfg.sil_fade_frames else 1.0)
        if cfg.sil_gate_clear:  # success gate: imitate only while level-start episodes do not clear
            sil_w *= success_gate(full_recent, cfg.sil_gate_clear) if frames >= cfg.sil_gate_start else 0.0
        if cfg.demo_restart_gate:  # demonstration starts only while level-start episodes do not clear
            demo_p = cfg.demo_restart_prob * success_gate(full_recent, cfg.demo_restart_gate)
            envs.set_attr("demo_restart_prob", demo_p)
        if cfg.restart_gate_clear:  # the other clears' restart states come in as level-start episodes clear
            extra_share = min(1.0, start_clear_share(full_recent) / cfg.restart_gate_clear)
            envs.set_attr("extra_share", extra_share)
        learn_gf = cfg.gamma_frame  # the discount per frame this rollout's learner uses
        if hurl:  # shorter discount for this rollout: the envs' bonus and GAE use the same value
            learn_gf = hurl_gamma_at(frames, cfg.hurl_gamma_frame, cfg.gamma_frame, cfg.hurl_anneal_frames)
            envs.set_attr("hurl_gamma_frame", learn_gf)
        ts = time.monotonic()
        for step in range(T):
            grids[step], vecs[step], dones[step] = next_grid, next_vec, next_done
            with torch.no_grad():
                a, lp, _, val = agent.act(next_grid, next_vec)
            actions[step], logprobs[step], values[step] = a, lp, val
            a_np = a.cpu().numpy()
            seen_g, seen_v = g_np, v_np  # what the policy acted on
            g_np, v_np, r, d, ends, f, nf = envs.step(a_np)
            if cfg.sil_recent:
                hist.append((seen_g, seen_v, a_np, r, nf))
            nframes[step] = torch.as_tensor(nf, device=device)
            frames += f
            ep_return += r
            rewards[step] = torch.as_tensor(r, device=device)
            next_grid = torch.as_tensor(g_np, device=device)
            next_vec = torch.as_tensor(v_np, device=device)
            next_done = torch.as_tensor(d, dtype=torch.float32, device=device)
            for i, info in ends:
                k = i % L
                st = lv[k]
                ev = eval_envs[k]
                evals += 1
                st["evals"] += 1
                restart_evals += info["restart_frame"] > 0
                st["restart_evals"] += info["restart_frame"] > 0
                shaping = info.get("shaping", 0.0)  # --togo; mean_return stays the unshaped return
                ep = (info["cleared"], info["max_progress"], ep_return[i] - shaping, info["frames"],
                      info["restart_frame"] > 0, info["outcome"] == "cap", shaping, info["outcome"] == "death",
                      info["restart_kind"] == "fail")
                if not info["restart_frame"]:
                    full_recent.append((info["cleared"], info["frames"]))
                if cfg.safe_coef:
                    safe_eps.append((info["start_progress"], info["max_progress"], not info["cleared"]))
                recent.append(ep)
                st["recent"].append(ep)
                ep_return[i] = 0
                if info["cleared"] and cfg.sil_recent:  # the episode's own steps, straight from the rollout
                    eh = hist[ep_start[i] - hist_base:]
                    sret, acc = np.zeros(len(eh), np.float32), 0.0
                    for j in reversed(range(len(eh))):
                        acc = eh[j][3][i] + gamma ** (eh[j][4][i] / cfg.frame_skip) * acc
                        sret[j] = acc
                    own = (np.stack([x[0][i] for x in eh]), np.stack([x[1][i] for x in eh]),
                           np.array([x[2][i] for x in eh]), sret, info["goal"])
                    if cfg.sil_recent_check:  # the rollout's steps must equal the end of a replay of the episode
                        full = replay_clear(ev, info["pre_frames"], info["actions"], gamma, info["trace"])
                        assert full is not None and full[4] == info["goal"], "clear does not replay"
                        assert all(np.array_equal(full[j][-len(eh):], own[j]) for j in range(3)), "steps differ"
                        assert np.allclose(full[3][-len(eh):], sret, atol=1e-4), "returns differ"
                        sil_checked += 1
                    sil_insert(own, "own", None, k)
                elif info["cleared"] and sil_w > 0 and sil_wanted(info["goal"], k):
                    f_before = ev.emulated
                    rep = replay_clear(ev, info["pre_frames"], info["actions"], gamma, info["trace"])
                    sil_frames += ev.emulated - f_before
                    frames += ev.emulated - f_before
                    if rep is not None and rep[4] == info["goal"]:
                        sil_insert(rep, "own", info["trace"], k)
                if info["cleared"]:
                    if st["first_clear"] is None:  # frames: all levels' training frames so far
                        st["first_clear"] = {"evals": evals, "frames": frames, "goal": info["goal"],
                                            "wall_s": round(time.monotonic() - t0, 1)}
                        if multi:  # this level's own training frames and episodes at its first clear
                            st["first_clear"].update(level_frames=sum(envs.get_attr("emulated")[k::L]),
                                                     level_evals=st["evals"])
                    rec = {"goal": info["goal"], "exit": info["exit"], "sb_score": info["sb_score"], "trace": info["trace"],
                           "source": "train", "evals": evals, "frames_at": frames}
                    if st["best"]["goal"] is None or info["goal"] < st["best"]["goal"]:
                        st["best"] = rec
                        save_best(rec, fname("best_trace", k), k)
                    if info["exit"] == "lower" and (st["best_lower"]["goal"] is None
                                                    or info["goal"] < st["best_lower"]["goal"]):
                        st["best_lower"] = rec
                        save_best(rec, fname("best_lower_trace", k), k)
            if cfg.sil_recent:  # the next episode of an env that ended begins at the next step; drop older steps
                for i, _ in ends:
                    ep_start[i] = gstep + 1
                gstep += 1
                keep = min(ep_start)
                del hist[:keep - hist_base]
                hist_base = keep
        t_roll += time.monotonic() - ts

        # GAE
        ts = time.monotonic()
        with torch.no_grad():
            next_value = agent.value(next_grid, next_vec)
            # Semi-MDP with holds: discount each step by its own frame count (float64, then float32).
            step_gamma = (torch.pow(learn_gf, nframes.double()).float() if holds else learn_gf ** cfg.frame_skip)
            adv = gae(rewards, values, dones, next_value, next_done, step_gamma, cfg.gae_lambda)
            ret = adv + values

        b_grid, b_vec = grids.reshape(-1, 4, GRID_H, GRID_W), vecs.reshape(-1, N_VEC)
        b_act, b_lp = actions.reshape(-1), logprobs.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        bs = N * T
        mbs = bs // cfg.num_minibatches
        clipfracs = []
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(bs, device=device)
            for s in range(0, bs, mbs):
                mb = perm[s:s + mbs]
                _, nlp, ent, nv = agent.act(b_grid[mb], b_vec[mb], b_act[mb])
                ratio = (nlp - b_lp[mb]).exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (nlp - b_lp[mb])).mean()
                    clipfracs.append(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
                a_mb = b_adv[mb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg_loss = torch.max(-a_mb * ratio,
                                    -a_mb * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                v_loss = 0.5 * ((nv - b_ret[mb]) ** 2).mean()
                ent_loss = ent.mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
        sil_pos = None
        if sil_w > 0 and sil_tensors() is not None:
            sg, sv, sa, sr = sil_data
            for _ in range(cfg.sil_steps):
                idx = torch.randint(len(sa), (cfg.sil_batch,), device=device)
                _, lp, _, v = agent.act(sg[idx], sv[idx], sa[idx])
                sadv = (sr[idx] - v).clamp(min=0)
                loss = sil_w * (-(lp * sadv.detach()).mean() + 0.5 * cfg.sil_vcoef * (sadv ** 2).mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
            sil_pos = round((sadv > 0).float().mean().item(), 3)
        if cfg.safe_coef:  # failure-localized imitation of the safe clear
            safe_h = bin_hazards(safe_eps, cfg.safe_bin, cfg.safe_min)
            safe_w = safe_weights(safe_x, safe_h, cfg.safe_bin, cfg.safe_hazard)
            hot = np.flatnonzero(safe_w > 0)
            safe_loss = None
            if len(hot):
                hot_t, w_t = torch.as_tensor(hot, device=device), torch.as_tensor(safe_w, device=device)
                for _ in range(cfg.sil_steps):
                    idx = hot_t[torch.randint(len(hot_t), (cfg.sil_batch,), device=device)]
                    _, lp, _, _ = agent.act(safe[0][idx], safe[1][idx], safe[2][idx])
                    loss = cfg.safe_coef * -(w_t[idx] * lp).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    opt.step()
                safe_loss = round(loss.item() / cfg.safe_coef, 4)
        t_learn += time.monotonic() - ts
        if cfg.elite_dir and update % cfg.elite_every == 0:
            elite_exchange()

        if cfg.offset_eval_every and cfg.pre_frames and (update % cfg.offset_eval_every == 0
                                                          or frames >= cfg.total_frames):
            agent.eval()
            n_bad = n_worst = n_fail = 0
            d_worst, d_mean = 0, 0.0
            all_clear, fkey, w_lv = True, (0, 0.0), []
            for k, ev in enumerate(eval_envs):  # every level, every start offset
                by_n = []
                for n in range(cfg.pre_frames + 1):
                    res = run_episode(agent, ev, device, greedy=True, pre_n=n)
                    greedy_evals += 1
                    greedy_frames += res["frames"]
                    by_n.append(res["goal"] - n if res["goal"] is not None else None)
                lv[k]["by_n"], lv[k]["by_n_at"] = by_n, frames
                ok = [g for g in by_n if g is not None]
                target = min(ok) + 3 if ok else None
                bad = np.array([g is None or g > target for g in by_n], np.float64)
                w = 1 + 4 * bad
                w_lv.append(w / w.sum())
                n_bad += int(bad.sum()) if ok else 99
                n_fail += len(by_n) - len(ok)
                d_worst += max(ok) if ok else 0
                d_mean += float(np.mean(ok)) if ok else 0.0
                if len(ok) == len(by_n):
                    n_worst += max(ok)
                    fkey = (fkey[0] + max(ok), fkey[1] + float(np.mean(ok)))
                else:
                    all_clear = False
            agent.train()
            if multi:  # each env oversamples the offsets its own level fails on
                envs.set_attr_each("pre_weights", [w_lv[j % L] for j in range(N)])
            else:
                envs.set_attr("pre_weights", w_lv[0])
            by_n_ck = {names[k]: lv[k]["by_n"] for k in range(L)} if multi else lv[0]["by_n"]
            key = (n_bad, n_worst if all_clear else 99999)
            if best_robust is None or key < best_robust:
                best_robust = key
                torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg),
                            "goal_net_by_n": by_n_ck}, out / "best_robust.pt")
            dkey = (n_fail, d_worst, d_mean)  # fewest failed starts, then worst clear time, then mean
            if best_deploy is None or dkey < best_deploy:
                best_deploy = dkey
                torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg),
                            "goal_net_by_n": by_n_ck, "deploy_key": list(dkey)}, out / "best_deploy.pt")
            if all_clear:
                if best_fast is None or fkey < best_fast:
                    best_fast = fkey
                    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg),
                                "goal_net_by_n": by_n_ck}, out / "best_fast.pt")
        if update % cfg.eval_every == 0 or frames >= cfg.total_frames:
            agent.eval()
            for k, ev in enumerate(eval_envs):
                res = run_episode(agent, ev, device, greedy=True)
                greedy_evals += 1
                greedy_frames += res["frames"]
                lv[k]["greedy"] = {"goal": res["goal"], "exit": res["exit"], "sb_score": res["sb_score"],
                                   "outcome": res["outcome"], "max_progress": res["max_progress"], "at_frames": frames}
                if res["goal"] is not None and (lv[k]["best_greedy"] is None or res["goal"] < lv[k]["best_greedy"]):
                    lv[k]["best_greedy"] = res["goal"]
                    scorer.save_trace(out / fname("best_greedy_trace", k), ev.trace, emu=ev.emu,
                                      goal=res["goal"], exit=res["exit"], sb_score=res["sb_score"],
                                      source="greedy", frames_at=frames)
            agent.train()
            gs = [lv[k]["greedy"]["goal"] for k in range(L)]
            gkey = (sum(g is None for g in gs), sum(g for g in gs if g is not None))
            if gkey[0] < L and (best_gkey is None or gkey < best_gkey):
                best_gkey = gkey
                torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg),
                            "greedy_goal": dict(zip(names, gs)) if multi else gs[0]}, out / "best_greedy.pt")

        row = {"update": update, "variant": cfg.variant, "evals": evals, "restart_evals": restart_evals,
               "frames": frames, "sil_replay_frames": sil_frames,
               "replay_frames": envs.sum_attr("replayed"),  # restart_mode="replay"; not in frames
               "sil_pos_frac": sil_pos, "sil_init_frames": sil_init_frames,
               **({"sil_w": round(sil_w, 6)} if cfg.sil_fade_frames or cfg.sil_gate_clear else {}),
               **({"extra_share": round(extra_share, 4)} if cfg.restart_gate_clear else {}),
               **({"demo_p": round(demo_p, 4)} if cfg.demo_restart_gate else {}),
               **({"safe_hot": int((safe_w > 0).sum()), "safe_wsum": round(float(safe_w.sum()), 2),
                   "safe_loss": safe_loss,
                   "safe_bins": [[int(b * cfg.safe_bin), round(float(h), 3)] for b, h in enumerate(safe_h)
                                 if h >= 0.02][:12]} if cfg.safe_coef else {}), **({"sil_checked": sil_checked} if cfg.sil_recent_check else {}),
               "elite_in": sum(b["src"] == "elite" for b in lv[0]["sil"]), "elite_frames": elite_frames,
               "greedy_evals": greedy_evals, "greedy_frames": greedy_frames,
               **chain_state(), "wall_s": round(time.monotonic() - t0, 1),
               **({k: None for k in level_fields(0)} if multi else level_fields(0)),
               "best_fast_key": list(best_fast) if best_fast else None,
               "best_deploy_key": list(best_deploy) if best_deploy else None}
        row.update(recent_fields(recent))  # all levels pooled when multi-level
        if cfg.fail_restart_prob:  # frames replayed to rebuild failure states; they are inside `frames`
            row["fail_replay_frames"] = envs.sum_attr("rebuilt")
        if full_recent:  # episodes from the level start only: comparable across restart settings
            fr = np.array(full_recent, dtype=np.float64)
            row.update(full_clear_rate=round(fr[:, 0].mean(), 3), full_n=len(fr),
                       full_clear_frames=round(fr[fr[:, 0] > 0, 1].mean(), 1) if fr[:, 0].any() else None)
        if hurl:
            row["hurl_gamma_frame"] = learn_gf
        if holds:  # share of the last rollout's decisions and emulated frames at each hold length
            hi = actions // len(ACTIONS)
            row["hold_decisions"] = [round((hi == h).float().mean().item(), 4) for h in range(len(holds))]
            row["hold_frames"] = [round((nframes * (hi == h)).sum().item() / max(1, nframes.sum().item()), 4)
                                  for h in range(len(holds))]
        if multi:  # per level: its fields as in a single-level run, plus its own counters
            em, rp = envs.get_attr("emulated"), envs.get_attr("replayed")
            row["levels"] = {names[k]: {"evals": lv[k]["evals"], "restart_evals": lv[k]["restart_evals"],
                                        "frames": sum(em[k::L]), "replay_frames": sum(rp[k::L]),
                                        **level_fields(k), "greedy_max_progress": lv[k]["greedy"].get("max_progress"),
                                        **recent_fields(lv[k]["recent"])} for k in range(L)}
        row.update(entropy=round(ent_loss.item(), 4), v_loss=round(v_loss.item(), 4),
                   approx_kl=round(approx_kl.item(), 5), clipfrac=round(float(np.mean(clipfracs)), 4),
                   lr=opt.param_groups[0]["lr"],
                   fps_total=round((frames + greedy_frames) / (time.monotonic() - t0)),
                   rollout_s=round(t_roll, 1), learn_s=round(t_learn, 1))
        log.write(json.dumps(row) + "\n")
        log.flush()
        due = [m for m in marks if frames >= m]
        if update % cfg.ckpt_every == 0 or frames >= cfg.total_frames or due:
            ck = {"model": agent.state_dict(), "optimizer": opt.state_dict(),
                  "config": dataclasses.asdict(cfg), "update": update, "frames": frames,
                  "evals": evals, "chain": chain_state()}
            if update % cfg.ckpt_every == 0 or frames >= cfg.total_frames:
                torch.save(ck, out / "ckpt.pt")
            for m in due:
                torch.save(ck, out / mark_name(m))
                marks.remove(m)
        bg = [lv[k]["best"]["goal"] for k in range(L)]
        gg = [lv[k]["greedy"]["goal"] for k in range(L)]
        print(f"u{update} f{frames} ev{evals} best={bg if multi else bg[0]} greedy={gg if multi else gg[0]}"
              f" clear={row.get('clear_rate')} prog={row.get('mean_max_progress')}"
              f" fps={row['fps_total']} roll={t_roll:.0f}s learn={t_learn:.0f}s", flush=True)
    envs.close()
    log.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        name = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            ap.add_argument(name, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            ap.add_argument(name, type={"int": int, "float": float, "str": str}[f.type], default=f.default)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run atexit cleanup of the workers
    train(Config(**vars(ap.parse_args())))


if __name__ == "__main__":
    main()

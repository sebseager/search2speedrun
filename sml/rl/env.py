"""Gym-style environment for Super Mario Land (1-1 by default) on top of `Emu`.

Episode protocol (matches `sml.scorer`):
  * Every episode starts by loading the start state: S0 (1-1) by default, or a saved level start
    (`start_state`, raw PyBoy state bytes of a level's first playable frame). Trace frame 1 is the first
    frame emulated after it.
  * Optional start perturbation: `pre_frames` idle or random-input frames run before the policy acts.
    They are part of the trace and count toward the frame total.
  * Each policy step holds one mask from ACTIONS for `frame_skip` frames. The step stops early on the
    frame where the episode ends, so the trace length is exact.
  * Optional hold lengths (`holds`, multipliers of `frame_skip`, for example (1, 4, 16)): with K of them
    there are 8 * K actions, and action a holds ACTIONS[a % 8] for frame_skip * holds[a // 8] frames.
    `info["n_frames"]` is the number of frames a step emulated (the trainer discounts per frame).
  * The episode ends at the first goal-door touch (hGameState == $07 in the start state's level, the
    scorer's rule), at the first death, time-up, or game over (the first death is terminal here; the
    scorer would let play continue), or at the frame cap. A hit that only shrinks Mario is not a death.
  * Frame cap: `max_frames` is the cap for a level of 1-1's length; other levels scale it by their
    length, cap = round(max_frames * (x_goal - x0) / (2601 - 251)). On 1-1 the cap is `max_frames`.
  * A clear's frame count equals `len(trace)`, which equals the scorer's `goal` for that trace.

Observation (all read from RAM and VRAM; nothing a player could not see or infer from the screen):
  * `grid`: uint8 [4, 16, 20]. The 16 x 20 tiles of the visible level (HUD rows dropped), as raw
    background tile ids from the tilemap, plus a sprite layer with the OAM tile id + 1 of any sprite in
    that cell (0 = none). Two frames are stacked: the current step and the previous step.
  * `vec`: float32 [N_VEC]. Mario's screen x and y, the fine scroll offset, jump state, jump speed
    index, jump-held counter, on-ground flag, size status, his x and y motion over the last step
    (scaled by the step's nominal length), the fraction of the frame cap used, and the previous action's
    mask (one-hot over ACTIONS, so a % 8 with holds).

Reward (per step, summed over its frames):
  r = (d_maxprog_px - time_cost * d_frames) / 100 + CLEAR_BONUS * clear - fail_penalty * (death or cap)
where `maxprog` is the running maximum of `Emu.progress` (it dips for one frame at 16-pixel block
boundaries, so the running maximum removes that noise). Undiscounted, a clear at frame T earns
(x_goal - x_0 - time_cost * T) / 100 + CLEAR_BONUS, so the best return is the fewest frames to a door
for any time_cost > 0. The default 0.5 is the baseline; time_cost = 1.5 (the top speed) makes the per-step
reward exactly minus the step's speed deficit / 100.

Time-to-goal shaping (optional, `togo`): a table from `explore.py --togo` gives h(cell), the fewest known
frames from a cell (x // x_bin, Mario's screen y // y_bin, big) to the goal, and h_max, its largest value.
The potential is phi(s) = togo_coef * (h_max - h(cell(s))) / 100 (the same px / 100 scale as `time_cost`),
and phi = 0 once the episode has ended (clear, death, or cap). The zero is at h_max, where an unknown cell
also falls, so phi >= 0 everywhere and a death or the cap pays -phi(s) <= 0: dying is never paid. A clear pays
-phi of its last state at its final step, about -togo_coef * h_max / 100 near the goal, against CLEAR_BONUS = 10. Each step adds F = gamma_frame ** (frames of the step) * phi(s') - phi(s),
the discount the trainer applies between s and s'. Every episode ends in a terminal state here (the trainer
does not bootstrap at the cap), so the discounted sum of F over an episode is -phi(s_0), with s_0 the state
where the policy first acts (after start frames, or a restart state).

Heuristic-guided RL (`togo_mode="hurl"`, HuRL, Cheng, Kolobov, and Swaminathan 2021): the same table gives a
heuristic value h(s), an estimate of the return-to-go under the reward above. With T = the table's frames to the
goal for the cell of s, P = max(0, x_goal - maxprog) the progress left in px, tc = time_cost, B = CLEAR_BONUS,
and gam = gamma_frame, it assumes the progress left is gained at a uniform rate over the T frames:
  h(s) = (P / T - tc) / 100 * (1 - gam ** T) / (1 - gam) + B * gam ** T   (gam = 1: (P - tc * T) / 100 + B)
with h = B if T <= 0 and h = 0 once the episode has ended (clear, death, or cap). The learner discounts with a
shorter G = hurl_gamma_frame ** f per step of f frames instead of g = gamma_frame ** f, and each step adds
(g - G) * h(s'), the tail that the shorter discount cuts off. The potential shaping is off in this mode.
"""
from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np

from .. import emu as E

A, B, RIGHT, LEFT = E.A, E.B, E.RIGHT, E.LEFT
ACTIONS = (0, RIGHT, RIGHT | B, RIGHT | A, RIGHT | B | A, A, LEFT, LEFT | A)

TIME_COST = 0.5  # default: pixels of progress one frame is worth
CLEAR_BONUS = 10.0
FAIL_PENALTY = 5.0

GRID_H, GRID_W = 16, 20
X0, X_GOAL, BIN = 251, 2601, 50  # 1-1 start x, door x, bin width for the speed-deficit bookkeeping
# Door x (Emu.progress at a goal touch) per level, hWorldAndLevel -> x. 1-1 as above; the others are the
# furthest x of clears of that level (lower door, every clear of a level gave the same value).
# Every start state has x0 = 251. Boss levels 1-3 and 3-3: the game's goal state fires at x 2588 as Mario passes
# the boss and reaches the exit. 2-3 and 4-3 (auto-scrolling shooter levels) are not supported.
LEVEL_X_GOAL = {0x11: X_GOAL, 0x12: 2440, 0x13: 2588, 0x21: 2760, 0x22: 2440, 0x31: 3880, 0x32: 2760,
                0x33: 2588, 0x41: 3880, 0x42: 3400}
N_VEC = 13 + len(ACTIONS)

# RAM addresses.
JUMP_STATE, JUMP_SPEED, JUMP_HELD, ON_GROUND, SUPER_STATUS = 0xC207, 0xC208, 0xC209, 0xC20A, 0xFF99


def parse_holds(spec: str) -> tuple[int, ...] | None:
    """"1,4,16" -> (1, 4, 16); "" -> None (one hold length, frame_skip)."""
    if not spec:
        return None
    holds = tuple(int(x) for x in spec.split(","))
    if min(holds) < 1 or len(set(holds)) < len(holds):
        raise ValueError(f"holds must be distinct positive integers, not {spec!r}")
    return holds


def size_cell(emu: E.Emu, x_bin: int, y_bin: int) -> tuple[int, int, int]:
    """(level x // x_bin, Mario's screen y // y_bin, big), big = 1 if hSuperStatus is 1 (growing) or 2 (big).
    The explorer's cell key and the time-to-goal table both use it."""
    mem = emu.mem
    return emu.progress // x_bin, mem[E.MARIO_Y] // y_bin, int(mem[SUPER_STATUS] in (1, 2))


class TogoTable:
    """A time-to-goal table written by `explore.py --togo` (format sml-togo-v1). h(cell) is the cell's value;
    for a cell not in the table, the value of the nearest cell in y with the same x bin and size (a tie goes to
    the smaller value); with no such cell, `h_unknown` = h_max, the largest value in the table."""

    def __init__(self, path: str):
        raw = Path(path).read_bytes()
        doc = json.loads(raw)
        if doc.get("format") != "sml-togo-v1" or not doc["cells"]:
            raise ValueError(f"{path}: not a non-empty sml-togo-v1 table")
        self.sha1 = hashlib.sha1(raw).hexdigest()
        self.bins = (int(doc["x_bin"]), int(doc["y_bin"]))
        self.table = {(xb, yb, big): f for xb, yb, big, f in doc["cells"]}
        self.h_unknown = max(self.table.values())
        self._cols: dict = {}  # (x bin, big) -> [(y bin, value)]
        for (xb, yb, big), f in self.table.items():
            self._cols.setdefault((xb, big), []).append((yb, f))
        self._memo: dict = {}

    def h(self, cell: tuple) -> int:
        v = self.table.get(cell)
        if v is None:
            v = self._memo.get(cell)
        if v is None:
            col = self._cols.get((cell[0], cell[2]))
            v = min(col, key=lambda c: (abs(c[0] - cell[1]), c[1]))[1] if col else self.h_unknown
            self._memo[cell] = v
        return v


def hurl_heuristic(T: float, P: float, tc: float, gam: float) -> float:
    """Estimated discounted return-to-go of a live state: `T` frames to the goal, `P` px of progress left,
    `time_cost` tc, discount `gam` per frame. Progress comes at the uniform rate P / T per frame, so each frame
    pays (P / T - tc) / 100, and the clear pays CLEAR_BONUS after T frames:
      h = (P / T - tc) / 100 * (1 - gam ** T) / (1 - gam) + CLEAR_BONUS * gam ** T
    With gam = 1 the sum is (P - tc * T) / 100 + CLEAR_BONUS. With T <= 0 it is CLEAR_BONUS."""
    if T <= 0:
        return CLEAR_BONUS
    if gam == 1.0:
        return (P - tc * T) / 100 + CLEAR_BONUS
    gT = gam ** T
    return (P / T - tc) / 100 * (1 - gT) / (1 - gam) + CLEAR_BONUS * gT


def level_cap(max_frames: int, x0: int, x_goal: int) -> int:
    """Episode frame cap for a level: `max_frames` (the cap at 1-1's length) scaled by level length."""
    return round(max_frames * (x_goal - x0) / (X_GOAL - X0))


class SmlEnv:
    def __init__(self, emu: E.Emu | None = None, frame_skip: int = 4, max_frames: int = 4000,
                 pre_frames: int = 0, pre_mode: str = "idle", action_noise: float = 0.0,
                 sticky: float = 0.0, require_lower: bool = False, seed: int = 0,
                 restart_prob: float = 0.0, pool_size: int = 16, snap_every: float = 200.0,
                 focus: bool = False, time_cost: float = TIME_COST, restart_noise: float = 0.0,
                 restart_mode: str = "state", start_state: str | None = None,
                 fail_penalty: float = FAIL_PENALTY, cap_frames: int = 0,
                 demo: tuple | None = None, demo_every: int = 8, demo_restart_prob: float = 0.0,
                 holds: tuple | None = None, novelty_coef: float = 0.0, novelty_bin: int = 16,
                 togo: str = "", togo_coef: float = 0.5, gamma_frame: float = 1.0, togo_mode: str = "shape",
                 hurl_gamma_frame: float | None = None,
                 fail_restart_prob: float = 0.0, fail_pool_size: int = 16, fail_back: tuple = (30, 180),
                 fail_keep: float = 0.5,
                 extra_demos: tuple = ()):
        """pre_frames: before the policy acts, run U{0..pre_frames} frames of either no input
        (pre_mode="idle") or a random mask from ACTIONS per frame (pre_mode="random").
        action_noise: per step, replace the policy's action with a uniform random one with this
        probability. The executed action is what the trace records.
        sticky: per frame, repeat the previous frame's mask instead with this probability (ALE-style
        sticky actions).
        require_lower: only a lower-door touch is a clear; an upper-door touch ends the episode as a
        failure.
        restart_prob: own-state restarts. With this probability a (training) episode starts from a state
        this env's own policy visited earlier instead of S0. Snapshots are taken on average every
        `snap_every` steps and kept in a pool of `pool_size` (random replacement). A snapshot carries the
        trace from S0 to it, so an episode that clears from a restart still yields a full trace from S0
        that the scorer replays exactly. Only frames emulated in this episode count (`emulated`).
        focus: take restart snapshots where this env's own episodes are slow instead of uniformly. The env
        keeps a running average, per 50 px bin, of frames spent minus the 1.5 px/frame ideal (from its own
        episodes only). On entering bin b it snapshots with probability clip(max(d[b], d[b+1]) / 10,
        0.01, 1), so restarts start just before the slow stretches.
        restart_noise: extra per-step random-action probability, only in episodes that began from a
        restart (exploration where it is needed; the trace and `actions` record the executed actions).
        start_state: path of a saved level start (first playable frame); None or "" = S0. Episodes,
        and restarts by replay, start there; a clear is a goal touch in its level.
        fail_penalty: subtracted from the reward on a death or at the frame cap.
        cap_frames: this level's frame cap; 0 = `max_frames` scaled by the level's length.
        demo, demo_every, demo_restart_prob: restarts from a demonstration. `demo` = (pre_n, actions, frame
        masks) of a clear of this level in this env's actions and frame skip (ppo.split_trace). The env
        replays it once at construction and keeps a snapshot every `demo_every` steps. With probability
        `demo_restart_prob` a training episode starts from one of them (uniform), reached like any other
        restart (`restart_mode`). These snapshots are never replaced. The construction replay is not counted
        in `emulated`; it is `demo_frames`.
        extra_demos: more demonstrations, each like `demo`; their snapshots join the same restart set. The
        attribute `extra_share` (default None: one uniform draw over the whole set) can be set to the
        probability that a demonstration restart uses an extra demonstration's state, not one of `demo`'s.
        fail_restart_prob, fail_pool_size, fail_back, fail_keep: restarts from just before this env's own deaths
        ("practice where you fail"). When a training episode ends in a death (not the frame cap), the env
        picks a point U{fail_back[0]..fail_back[1]} frames before the death, moved back to the end of a
        policy step, and puts the state there into a first-in-first-out set of `fail_pool_size`. It gets
        that state by loading the state the episode began from and replaying the episode's recorded frames
        (exact: the trace holds the executed masks, so sticky draws are not repeated). Those replayed frames
        count in `emulated`, so they are inside a trainer's frame budget; `rebuilt` is their running total.
        If the point is not after the episode's own beginning, the state the episode restarted from is
        used instead when it lies in the window, and nothing is added otherwise (so a start-of-level episode
        that dies at once adds nothing). A rebuild by replay is done only with probability `fail_keep`
        (it costs up to the episode's length in frames; reusing the restart state is free and always
        done). With probability `fail_restart_prob` a training episode starts
        from one of the set (uniform). This draw comes first; the other restart probabilities apply to the
        remaining episodes. A spot the policy keeps dying at keeps refilling the set, and a spot it has
        learned drops out as newer deaths replace it. Needs no demonstration, and save states
        (`restart_mode="state"`). `result["restart_kind"]` says how each episode began: start, demo, fail,
        or own.
        holds: hold length multipliers of `frame_skip` (see the module notes); None = (1,), 8 actions.
        novelty_coef, novelty_bin: a visit-count bonus for exploration. Cells are (level x, Mario's screen
        y) in `novelty_bin` px bins. The first frame of an episode in a cell adds novelty_coef / sqrt(n)
        to the reward, n = the number of this env's episodes that have entered the cell so far (this one
        included). Counts are per env and last for its lifetime. 0 = off (the default).
        togo, togo_coef, gamma_frame: time-to-goal shaping (see the module notes). `togo` is the path of an
        `explore.py --togo` table ("" = off, the default); gamma_frame is the trainer's discount per frame.
        The undiscounted sum of F over an episode is `result["shaping"]`.
        togo_mode, hurl_gamma_frame: "shape" (the default) adds the potential shaping F; "hurl" adds
        (g - G) * h(s') instead (see the module notes), G = hurl_gamma_frame ** frames (None = gamma_frame, which
        adds nothing). The trainer may change `hurl_gamma_frame` between steps. The undiscounted sum of the
        added amount over an episode is `result["shaping"]` in both modes."""
        if togo_mode not in ("shape", "hurl"):
            raise ValueError(f"togo_mode must be shape or hurl, not {togo_mode!r}")
        if pre_mode not in ("idle", "random"):
            raise ValueError(f"pre_mode must be idle or random, not {pre_mode!r}")
        if restart_mode not in ("state", "replay"):
            raise ValueError(f"restart_mode must be state or replay, not {restart_mode!r}")
        self.emu = emu if emu is not None else E.Emu()
        self.start = self.emu.s0
        if start_state:
            from pathlib import Path
            self.start = (Path(start_state).read_bytes(), 0)
        self.emu.load(self.start)
        if self.emu.state != E.ST_PLAY or self.emu.level not in LEVEL_X_GOAL:
            raise ValueError(f"{start_state}: not a playable frame of a supported level "
                             f"(state {self.emu.state:#x}, level {self.emu.level:#x})")
        self.level, self.x0 = self.emu.level, self.emu.progress
        self.novelty_coef, self.novelty_bin = novelty_coef, novelty_bin
        self._cell_n: dict = {}  # cell -> episodes of this env that entered it
        self._cells: set = set()  # cells entered in the current episode
        self._bonus = 0.0  # novelty bonus earned since the last step's reward was formed
        self.x_goal = LEVEL_X_GOAL[self.level]
        self.n_bins = (self.x_goal - self.x0 + BIN - 1) // BIN
        self.frame_skip = frame_skip
        self.holds = tuple(holds) if holds else (1,)
        self.n_actions = len(ACTIONS) * len(self.holds)
        self._last_len = frame_skip  # nominal frames of the last step, to scale the motion inputs
        self.max_frames = cap_frames or level_cap(max_frames, self.x0, self.x_goal)
        self.fail_penalty = fail_penalty
        self.pre_frames, self.pre_mode = pre_frames, pre_mode
        self.action_noise, self.sticky, self.require_lower = action_noise, sticky, require_lower
        self.rng = np.random.default_rng(seed)
        self.restart_prob, self.pool_size, self.snap_every = restart_prob, pool_size, snap_every
        self.pool: list[dict] = []
        self.emulated = 0  # frames actually emulated by this env, over all episodes
        self.restart_mode = restart_mode
        self.replayed = 0  # frames emulated only to return to a snapshot by replay (restart_mode="replay")
        self.restart_from = 0
        self.focus = focus
        self.time_cost = time_cost
        self.pre_weights = None  # optional sampling weights over N = 0..pre_frames
        self.restart_noise = restart_noise
        self._bin_def = np.zeros(self.n_bins)  # running average deficit per bin (own episodes)
        self._edge_t = np.full(self.n_bins + 1, -1)  # frame at which each bin edge was first reached
        self._bin = 0
        self._grid = np.zeros((4, GRID_H, GRID_W), np.uint8)
        self._vec = np.zeros(N_VEC, np.float32)
        self.demo_pool: list[dict] = []
        self.demo_restart_prob = demo_restart_prob
        self.demo_primary = 0  # the first this many of demo_pool come from `demo`, the rest from extra_demos
        self.extra_share = None  # None: a demonstration restart draws uniformly from the whole set. A number
        # (set by the trainer, --restart-gate-clear): it draws from the extra_demos' states with this
        # probability and from `demo`'s states otherwise.
        self.fail_restart_prob, self.fail_back, self.fail_keep = fail_restart_prob, tuple(fail_back), fail_keep
        self.fail_pool: deque = deque(maxlen=fail_pool_size)
        if fail_restart_prob and restart_mode != "state":
            raise ValueError("failure restarts need restart_mode='state'")
        self.restart_kind = "start"
        self.rebuilt = 0  # frames replayed to rebuild failure states (included in `emulated`)
        self._origin: dict | None = None  # the snapshot this episode restarted from (None: the level start)
        self._ends: list[int] = [0]  # frame count at the episode's beginning and after each of its steps
        self.demo_frames = 0
        self.togo = TogoTable(togo) if togo else None
        self.togo_coef, self.gamma_frame, self.togo_mode = togo_coef, gamma_frame, togo_mode
        self.hurl_gamma_frame = gamma_frame if hurl_gamma_frame is None else hurl_gamma_frame
        self._phi = self._shaping = 0.0  # potential of the current state; sum of the added reward this episode
        if demo is not None:
            if self.holds != (1,):
                raise ValueError("demonstration restarts are not supported with holds yet")
            self._seed_demo(*demo, every=demo_every)
            self.demo_primary = len(self.demo_pool)
        for d in extra_demos:
            if self.holds != (1,):
                raise ValueError("demonstration restarts are not supported with holds yet")
            self._seed_demo(*d, every=demo_every)

    def _seed_demo(self, pre_n: int, actions, masks, every: int) -> None:
        """Replay a demonstration and keep a snapshot every `every` steps (not the start, not the end)."""
        sticky, rp, fp, e0 = self.sticky, self.restart_prob, self.fail_restart_prob, self.emulated
        self.sticky, self.restart_prob, self.fail_restart_prob = 0.0, 0.0, 0.0  # exact replay; no own snapshots
        obs = self.reset(pre_n)
        k = self.frame_skip
        for i, a in enumerate(actions):
            if i and i % every == 0:
                self.demo_pool.append(self._make_snap(obs))
            obs, _, done, _ = self.step(int(a), masks[pre_n + i * k:pre_n + (i + 1) * k])
            if done:
                break
        if not (self.done and self.result["cleared"]):
            raise ValueError("the demonstration does not clear this level in this env")
        self.demo_frames += self.emulated - e0
        self.sticky, self.restart_prob, self.fail_restart_prob, self.emulated = sticky, rp, fp, e0

    def potential(self) -> float:
        """phi of the current state: togo_coef * (h_max - h(cell)) / 100, or 0 once the episode has ended."""
        if self.done:
            return 0.0
        return self.togo_coef * (self.togo.h_unknown - self.togo.h(size_cell(self.emu, *self.togo.bins))) / 100

    def heuristic(self) -> float:
        """HuRL's h of the current state (see `hurl_heuristic`), or 0 once the episode has ended."""
        if self.done:
            return 0.0
        T = self.togo.h(size_cell(self.emu, *self.togo.bins))
        return hurl_heuristic(T, max(0, self.x_goal - self.max_prog), self.time_cost, self.gamma_frame)

    def _start_shaping(self) -> None:
        if self.togo is not None:
            self._phi = self.potential() if self.togo_mode == "shape" else 0.0
            self._shaping = 0.0

    # -- observation --------------------------------------------------------
    def _frame_grid(self, out: np.ndarray) -> None:
        mem = self.emu.mem
        scx = mem[E.SCROLL_X]
        bg = np.frombuffer(bytes(mem[0x9800:0x9C00]), np.uint8).reshape(32, 32)
        cols = (scx // 8 + np.arange(GRID_W)) % 32
        out[0] = bg[2:2 + GRID_H][:, cols]
        spr = out[1]
        spr[:] = 0
        oam = mem[0xFE00:0xFEA0]
        for i in range(0, 160, 4):
            y, x = oam[i] - 16, oam[i + 1] - 8
            if -8 < y < 144 and -8 < x < 160:
                r, c = (y + 4) // 8 - 2, (x + 4) // 8
                if 0 <= r < GRID_H and 0 <= c < GRID_W:
                    spr[r, c] = oam[i + 2] + 1 if oam[i + 2] < 255 else 255

    def _observe(self) -> dict:
        mem = self.emu.mem
        g = self._grid
        g[2:] = g[:2]
        self._frame_grid(g[:2])
        v = self._vec
        x, y = mem[E.MARIO_X], mem[E.MARIO_Y]
        v[0] = x / 160
        v[1] = y / 160
        v[2] = (mem[E.SCROLL_X] % 8) / 8
        js = mem[JUMP_STATE]
        v[3] = js == 1
        v[4] = js == 2
        v[5] = mem[JUMP_SPEED] / 32
        v[6] = mem[JUMP_HELD] / 16
        v[7] = mem[ON_GROUND] == 1
        v[8] = mem[SUPER_STATUS] / 4
        prog = self.emu.progress
        v[9] = np.clip((prog - self._last_prog) / (2 * self._last_len), -1, 1)
        v[10] = np.clip((int(y) - self._last_y) / (4 * self._last_len), -1, 1)
        v[11] = self.frames / self.max_frames
        v[12] = 1.0
        v[13:] = 0
        v[13 + self._last_action] = 1
        self._last_prog, self._last_y = prog, int(y)
        return {"grid": g.copy(), "vec": v.copy()}

    # -- episode ------------------------------------------------------------
    def reset(self, pre_n: int | None = None) -> dict:
        """Start an episode at the start state. `pre_n` fixes the number of start frames (default: random) and
        forces a real start (no own-state restart)."""
        if (pre_n is None and self.fail_restart_prob and self.fail_pool
                and self.rng.random() < self.fail_restart_prob):
            return self._restore(self.fail_pool[self.rng.integers(len(self.fail_pool))], "fail")
        if pre_n is None and self.demo_pool and self.rng.random() < self.demo_restart_prob:
            n0, n = self.demo_primary, len(self.demo_pool)
            if self.extra_share is None or n0 in (0, n):
                j = self.rng.integers(n)
            elif self.rng.random() < self.extra_share:
                j = n0 + self.rng.integers(n - n0)
            else:
                j = self.rng.integers(n0)
            return self._restore(self.demo_pool[j], "demo")
        if pre_n is None and self.pool and self.rng.random() < self.restart_prob:
            return self._restore(self.pool[self.rng.integers(len(self.pool))], "own")
        self.restart_from = 0
        self.restart_kind = "start"
        self._origin = None
        emu = self.emu
        emu.load(self.start)
        self.trace: list[int] = []
        self.actions: list[int] = []  # executed action per policy step
        self.frames = 0
        self._cells, self._bonus = set(), 0.0
        self.max_prog = self.start_prog = emu.progress
        self._last_prog, self._last_y = emu.progress, emu.mario_y
        self._last_action = 0
        self._last_len = self.frame_skip
        self.done = False
        self.result = None
        self._prev_mask = 0
        if pre_n is None:
            if not self.pre_frames:
                pre_n = 0
            elif self.pre_weights is not None:  # set by the trainer to oversample failing offsets
                pre_n = int(self.rng.choice(len(self.pre_weights), p=self.pre_weights))
            else:
                pre_n = int(self.rng.integers(0, self.pre_frames + 1))
        self.pre_n = n = pre_n
        for _ in range(n):
            mask = 0 if self.pre_mode == "idle" else ACTIONS[self.rng.integers(len(ACTIONS))]
            self.emulate(mask)
            if self.done:  # cannot happen within a short prefix, but keep the protocol exact
                break
        self._grid[:] = 0
        obs = self._observe()
        self._grid[2:] = self._grid[:2]
        self._start_bins()
        self._start_shaping()
        self._ends = [self.frames]
        return obs

    def _start_bins(self) -> None:
        self._edge_t[:] = -1
        self._bin = min(max(0, (self.max_prog - self.x0) // BIN), self.n_bins - 1)

    def _update_bins(self) -> bool:
        """Record bin edges reached this step. Returns True if a new bin was entered."""
        b = min(max(0, (self.max_prog - self.x0) // BIN), self.n_bins)
        if b <= self._bin:
            return False
        self._edge_t[self._bin + 1:b + 1] = self.frames
        self._bin = b
        return True

    def _finish_bins(self) -> None:
        t = self._edge_t
        ok = (t[:-1] >= 0) & (t[1:] >= 0)
        d = (t[1:] - t[:-1]) - BIN / 1.5
        self._bin_def[ok] += 0.1 * (d[ok] - self._bin_def[ok])

    def _make_snap(self, obs: dict) -> dict:
        return {"emu": self.emu.save() if self.restart_mode == "state" else None,  # replay takes no save state
                "trace": tuple(self.trace), "actions": tuple(self.actions),
                "max_prog": self.max_prog,
                "last": (self._last_prog, self._last_y, self._last_action, self._prev_mask),
                "pre_n": self.pre_n, "grid": self._grid.copy(), "obs": obs}

    def _snapshot(self, obs: dict) -> None:
        snap = self._make_snap(obs)
        if len(self.pool) < self.pool_size:
            self.pool.append(snap)
        else:
            self.pool[self.rng.integers(self.pool_size)] = snap

    def _restore(self, snap: dict, kind: str = "own") -> dict:
        self.restart_kind = kind
        self._origin = snap
        self._ends = [len(snap["trace"])]
        if self.restart_mode == "state":
            self.emu.load(snap["emu"])
        else:  # return by replay: raw frames only (no sticky, noise, reward, or episode bookkeeping)
            self.emu.load(self.start)
            for mask in snap["trace"]:
                self.emu.step(mask)
            self.replayed += len(snap["trace"])
        self.trace = list(snap["trace"])
        self.actions = list(snap["actions"])
        self.frames = self.restart_from = len(self.trace)
        self.max_prog = self.start_prog = snap["max_prog"]
        self._cells, self._bonus = set(), 0.0
        self._last_prog, self._last_y, self._last_action, self._prev_mask = snap["last"]
        self.pre_n = snap["pre_n"]
        self._grid[:] = snap["grid"]
        self.done = False
        self.result = None
        self._start_bins()
        self._start_shaping()
        return {"grid": snap["obs"]["grid"].copy(), "vec": snap["obs"]["vec"].copy()}

    def _keep_failure(self) -> None:
        """After a death: add the state from fail_back frames earlier to the failure set (see __init__)."""
        lo, hi = self.fail_back
        ends, t_death = self._ends, self.frames
        t = t_death - int(self.rng.integers(lo, hi + 1))
        j = int(np.searchsorted(ends, t, side="right")) - 1  # last step end at or before t; 0 = the beginning
        if j <= 0:
            if self._origin is not None and lo <= t_death - ends[0] <= hi:
                self.fail_pool.append(self._origin)
            return
        if self.rng.random() >= self.fail_keep:
            return
        # Rebuild the state after step j of this episode: load its beginning, replay the recorded frames.
        trace, actions, n0 = self.trace, self.actions, len(self.actions) - (len(ends) - 1)
        keep = (self.sticky, self.restart_prob, self.fail_restart_prob, self.novelty_coef, self.frames, self.max_prog,
                self.result, self._last_prog, self._last_y, self._last_action, self._last_len, self._prev_mask)
        self.sticky = self.restart_prob = self.fail_restart_prob = self.novelty_coef = 0.0
        e0 = self.emulated
        if self._origin is None:
            self.emu.load(self.start)
            self.frames, self.max_prog, self._prev_mask = 0, self.emu.progress, 0
        else:
            self.emu.load(self._origin["emu"])
            self.frames, self.max_prog = ends[0], self._origin["max_prog"]
            self._prev_mask = self._origin["last"][3]
        self.trace, self.actions = list(trace[:self.frames]), list(actions[:n0 + j - 1])
        self.done, self.result = False, None
        for mask in trace[self.frames:ends[j - 1]]:
            self.emulate(mask)
        self._frame_grid(self._grid[:2])  # the grid one step before; step() shifts it and adds the new one
        self._last_prog, self._last_y = self.emu.progress, self.emu.mario_y
        obs, _, done, _ = self.step(actions[n0 + j - 1], trace[ends[j - 1]:ends[j]])
        if done:
            raise RuntimeError("failure-state rebuild ended the episode; the replay is not exact")
        self.fail_pool.append(self._make_snap(obs))
        self.rebuilt += self.emulated - e0
        (self.sticky, self.restart_prob, self.fail_restart_prob, self.novelty_coef, self.frames, self.max_prog,
         self.result, self._last_prog, self._last_y, self._last_action, self._last_len, self._prev_mask) = keep
        self.trace, self.actions, self.done = trace, actions, True

    def emulate(self, mask: int) -> None:
        """Emulate one frame and update the end-of-episode state."""
        emu, mem = self.emu, self.emu.mem
        if self.sticky and self.rng.random() < self.sticky:
            mask = self._prev_mask
        self._prev_mask = mask
        emu.step(mask)
        self.trace.append(mask)
        self.frames += 1
        self.emulated += 1
        st = mem[E.GAME_STATE]
        if st == E.ST_PLAY:
            p = emu.progress
            if p > self.max_prog:
                self.max_prog = p
            if self.novelty_coef:
                cell = (p // self.novelty_bin, mem[E.MARIO_Y] // self.novelty_bin)
                if cell not in self._cells:
                    self._cells.add(cell)
                    n = self._cell_n[cell] = self._cell_n.get(cell, 0) + 1
                    self._bonus += self.novelty_coef / n ** 0.5
        elif st == E.ST_GOAL and mem[E.WORLD_LEVEL] == self.level:
            exit_ = "lower" if 0x60 <= mem[E.MARIO_Y] < 0xA0 else "upper"
            self._end("clear" if exit_ == "lower" or not self.require_lower else "upper", exit_)
        elif st in E.ST_DEATH or st in E.ST_TIME_UP or st in E.ST_GAME_OVER:
            self._end("death")
        if not self.done and self.frames >= self.max_frames:
            self._end("cap")

    def _end(self, outcome: str, exit_: str | None = None) -> None:
        self.done = True
        clear = outcome == "clear"
        tl = self.emu.time_left if clear else None
        # SpeedrunBench's own score for this trace; defined for the lower door of 1-1 only.
        sb = self.frames + tl + 357 if clear and exit_ == "lower" and self.level == E.LEVEL_1_1 else None
        self.result = {"outcome": outcome, "cleared": clear, "exit": exit_, "frames": self.frames,
                       "goal": self.frames if clear else None, "time_left": tl, "sb_score": sb,
                       "max_progress": self.max_prog, "start_progress": self.start_prog, "pre_frames": self.pre_n,
                       "restart_frame": self.restart_from, "restart_kind": self.restart_kind}

    def step(self, action: int, masks=None) -> tuple[dict, float, bool, dict]:
        """One policy step. `masks`: replay these executed masks (one per frame) instead of holding
        ACTIONS[action % 8] for frame_skip * holds[action // 8] frames, with no noise draw; `action` is still
        recorded and observed as the step's action (used to rebuild a sticky-action episode exactly)."""
        if self.done:
            raise RuntimeError("step() after episode end; call reset()")
        noise = 0.0 if masks is not None else self.action_noise + (self.restart_noise if self.restart_from else 0.0)
        if noise and self.rng.random() < noise:
            action = int(self.rng.integers(self.n_actions))
        mask = ACTIONS[action % len(ACTIONS)]
        n = self.frame_skip * self.holds[action // len(ACTIONS)]
        p0, f0 = self.max_prog, self.frames
        for j in range(n if masks is None else len(masks)):
            self.emulate(mask if masks is None else int(masks[j]))
            if self.done:
                break
        r = (self.max_prog - p0 - self.time_cost * (self.frames - f0)) / 100 + self._bonus
        self._bonus = 0.0
        if self.togo is not None:
            nf = self.frames - f0
            if self.togo_mode == "shape":  # F = gamma_step * phi(s') - phi(s); phi = 0 after the end
                phi = self.potential()
                f = self.gamma_frame ** nf * phi - self._phi
                self._phi = phi
            else:  # HuRL: (g - G) * h(s'); h = 0 after the end
                f = (self.gamma_frame ** nf - self.hurl_gamma_frame ** nf) * self.heuristic()
            self._shaping += f
            r += f
            if self.done:
                self.result["shaping"] = self._shaping
        info = {"action": action, "n_frames": self.frames - f0}
        if self.done:
            r += CLEAR_BONUS if self.result["cleared"] else -self.fail_penalty
            info.update(self.result)
        self._last_action, self._last_len = action % len(ACTIONS), n
        self.actions.append(action)
        obs = self._observe()
        if self.fail_restart_prob:
            self._ends.append(self.frames)
            if self.done and self.result["outcome"] == "death":
                self._keep_failure()
        if self.restart_prob:
            entered = self._update_bins()
            if self.done:
                self._finish_bins()
            elif self.focus:
                if entered and self._bin < self.n_bins:
                    d = max(self._bin_def[self._bin], self._bin_def[min(self._bin + 1, self.n_bins - 1)])
                    if self.rng.random() < min(1.0, max(0.01, d / 10)):
                        self._snapshot(obs)
            elif self.rng.random() < 1.0 / self.snap_every:
                self._snapshot(obs)
        return obs, float(r), self.done, info

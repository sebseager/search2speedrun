"""Perturbation suite: the same post-start perturbations for fixed tapes and for PPO policies.

Run (from the repo root):
  uv run --extra rl python -m sml.rl.perturb run ARTIFACTS.txt OUT_DIR --workers 8
  uv run --extra rl python -m sml.rl.perturb summarize OUT_DIR
The paper's test is `--episodes 100 --conditions sticky-p0.25` (and the other sticky levels); see
scripts/test.sh.

Artifact list: one artifact per line, `GROUP SPEC [name=NAME] [goal=GOAL] [start=STATE]`; `#` starts a
comment. `start=` is a saved level start (env.py), a path relative to `--root` or absolute; tapes are
then replayed from it, and it overrides a checkpoint's own start state (which policies use by default).
SPEC is a path relative to `--root` (default results/) or absolute:
  *.pt          a PPO checkpoint, run closed loop and greedy at its own frame_skip;
  *.json        a scorer trace (sml-trace-v1), replayed open loop from S0;
`goal=` gives the known unperturbed goal when the file does not record one or when the
recorded one does not reproduce on CPU (say why in a comment).

Conditions (all act only after S0, the level's first controllable frame):
  delay       N idle frames before control, N = 0 .. 59 (one run each; deterministic).
  sticky-pP   per controlled frame, with probability P the previous frame's executed mask is
              repeated instead (Machado et al. 2018). E episodes, fixed seeds.
  lag-kK      after controlled frame t, K idle frames are emulated that the controller is not
              told about; t is uniform in 1 .. T0-1, T0 = the artifact's own unperturbed end
              frame. A tape pauses and resumes; a policy's held step resumes, and its next
              observation comes after the lag. E episodes, fixed seeds.
One JSON per artifact and condition: OUT_DIR/NAME/CONDITION.json. Existing files are skipped.

Both paths run through the same `SmlEnv.emulate`, so the end-of-episode rule is the same: an
episode is a clear only if a goal door is touched in the start's level (1-1 from S0) before any death (the env ends at the
first death): a deathless clear. `goal` counts every emulated frame from S0 (injected
idle frames included); `goal_net = goal - injected`.

Before each artifact's condition, the unperturbed run is checked against its known score: a
trace's recorded goal (plain scorer; for a trace that records `delays` > 1, the worst case over them),
and a policy's greedy goal at delay 0 (`goal=` in the list, or the goal saved in the checkpoint).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .. import emu as E
from .. import scorer
from .env import SmlEnv, parse_holds

REPO = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("SML_RESULTS", REPO / "results"))  # as in scripts/config.sh

RB = E.RIGHT | E.B
PAD = 600  # frames of RIGHT+B after a tape ends
MAX_FRAMES = 4000  # episode cap in emulated frames at 1-1's length (scaled per level, env.py), as for policies
TRAINED_DELAYS = 14  # the summary splits the delay conditions at this N (0 .. 13, and 14 or more)
STICKY_P = (0.01, 0.05, 0.1, 0.25)
LAG_K = (1, 2, 4, 8)
COND_CODE = {"delay": 1, "sticky": 2, "lag": 3}


# -- environment ---------------------------------------------------------------------------------
class PerturbEnv(SmlEnv):
    """SmlEnv with sticky actions and mid-level lag applied per controlled frame.

    Controlled frames are the frames emulated after `reset` (the start delay is the env's own
    idle prefix). Sticky uses this class's own generator, not the env's, so the draws are one per
    controlled frame for tapes and policies alike. `requested` records the controller's masks
    before sticky, so a run can be replayed exactly as a tape.
    """

    def configure(self, sticky_p: float = 0.0, lag_at: int | None = None, lag_k: int = 0,
                  seed: int | list[int] = 0) -> None:
        self.p_sticky, self.lag_at, self.lag_k = sticky_p, lag_at, lag_k
        self.prng = np.random.default_rng(seed)

    def reset(self, pre_n: int | None = None) -> dict:
        self._ctl = None  # the base reset emulates the delay frames through emulate()
        obs = super().reset(pre_n)
        self._ctl, self._pm = 0, 0
        self.injected, self.lag_done, self.requested = self.pre_n, False, []
        return obs

    def emulate(self, mask: int) -> None:
        if getattr(self, "_ctl", None) is None:
            return super().emulate(mask)
        self.requested.append(mask)
        if self.p_sticky and self.prng.random() < self.p_sticky:
            mask = self._pm
        self._pm = mask
        super().emulate(mask)
        self._ctl += 1
        if self._ctl == self.lag_at and not self.done:
            self.lag_done = True
            for _ in range(self.lag_k):
                super().emulate(0)
                self.injected += 1
                if self.done:
                    break


def episode_record(env: PerturbEnv) -> dict:
    r = env.result or {"outcome": "trace_ended", "cleared": False, "exit": None, "frames": env.frames,
                       "goal": None, "max_progress": env.max_prog}
    goal = r["goal"]
    return {"outcome": r["outcome"], "cleared": bool(r["cleared"]), "exit": r["exit"], "goal": goal,
            "goal_net": goal - env.injected if goal is not None else None, "injected": env.injected,
            "frames": r["frames"], "max_progress": int(r["max_progress"]),
            "controlled_frames": env._ctl}


def run_tape(env: PerturbEnv, trace: np.ndarray, delay: int = 0) -> dict:
    env.reset(delay)
    if not env.done:
        for m in np.concatenate([trace, np.full(PAD, RB, np.uint8)]):
            env.emulate(int(m))
            if env.done:
                break
    return episode_record(env)


def run_policy(env: PerturbEnv, agent, delay: int = 0) -> dict:
    from .ppo import run_episode
    run_episode(agent, env, "cpu", greedy=True, pre_n=delay)
    return episode_record(env)


# -- artifacts -----------------------------------------------------------------------------------
def parse_list(path: Path, root: Path) -> list[dict]:
    arts = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].split()
        if not line:
            continue
        group, spec, opts = line[0], line[1], dict(o.split("=", 1) for o in line[2:])
        p = Path(spec) if Path(spec).is_absolute() else root / spec
        kind = "policy" if p.suffix == ".pt" else "tape"
        rel = os.path.relpath(p, root)
        name = rel.removesuffix(p.suffix).replace("/", "__").replace("..", "up")
        p = str(p)
        start = opts.get("start")
        if start is not None and not Path(start).is_absolute():
            start = str(root / start)
        # goal=none: a policy known not to clear without noise (it is still tested under noise)
        no_clear = opts.get("goal") == "none"
        if no_clear and kind != "policy":
            raise ValueError(f"{spec}: goal=none applies to policies only")
        arts.append({"group": group, "kind": kind, "path": p, "name": opts.get("name", name),
                     "goal": int(opts["goal"]) if "goal" in opts and not no_clear else None, "start": start,
                     "no_clear": no_clear})
    names = [a["name"] for a in arts]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names in the list")
    return arts


_EMU = None


def _emu() -> E.Emu:
    global _EMU
    if _EMU is None:
        _EMU = E.Emu()
    return _EMU


def _known_policy_goal(path: Path, ck: dict) -> tuple[int, str]:
    if ck.get("greedy_goal") is not None:
        return int(ck["greedy_goal"]), "checkpoint greedy_goal"
    if ck.get("goal_net_by_n") and ck["goal_net_by_n"][0] is not None:
        return int(ck["goal_net_by_n"][0]), "checkpoint goal_net_by_n[0]"
    raise ValueError(f"no known delay-0 goal for {path}")


def train_cap(cfg: dict, start_state, emu=None) -> int:
    """The frame cap a checkpoint trained with on the level of `start_state`: its `--caps` entry for that
    level (ppo.py), else its own `cap_frames`, else 0 (the cap scaled by level length). The cap sets
    the policy's time input (frames / cap), so a test must use the training cap."""
    caps = dict(kv.split("=") for kv in filter(None, str(cfg.get("caps") or "").split(",")))
    if caps:
        lv = SmlEnv(emu, start_state=start_state or None).level
        if f"{lv >> 4}-{lv & 0xF}" in caps:
            return int(caps[f"{lv >> 4}-{lv & 0xF}"])
    return int(cfg.get("cap_frames", 0) or 0)


def load_artifact(art: dict) -> dict:
    """Load an artifact and check its unperturbed run against its known score.

    Returns the loaded controller plus `check` (what was compared) and `t0` (the unperturbed
    episode's end frame, the range for the lag time)."""
    emu = _emu()
    kind, path = art["kind"], Path(art["path"])
    if kind == "policy":
        import torch
        from .ppo import load_agent
        torch.set_num_threads(1)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        agent, cfg = load_agent(path)
        if cfg.get("start_states") and not art.get("start"):
            raise ValueError(f"{art['name']}: trained on several levels ({cfg['start_states']}); "
                             "the artifact list must give an explicit start state")
        start = art.get("start") or cfg.get("start_state") or None
        env = PerturbEnv(emu, frame_skip=cfg["frame_skip"], max_frames=cfg["max_frames"], start_state=start,
                         holds=parse_holds(cfg.get("holds", "")), cap_frames=train_cap(cfg, start, emu))
        env.configure()
        if art.get("no_clear"):
            want, source = None, "artifact list: does not clear without noise"
        else:
            want, source = ((art["goal"], "artifact list") if art["goal"] is not None
                            else _known_policy_goal(path, ck))
        r = run_policy(env, agent)
        ok = (not r["cleared"]) if art.get("no_clear") else (r["cleared"] and r["goal"] == want)
        check = {"known_goal": want, "source": source, "got": r["goal"], "outcome": r["outcome"],
                 "level": f"{env.level >> 4}-{env.level & 0xF}"}
        if not ok:
            raise AssertionError(f"{art['name']}: unperturbed policy run does not reproduce {check}")
        return {"agent": agent, "env": env, "check": check, "t0": r["frames"], "frame_skip": cfg["frame_skip"]}

    env = PerturbEnv(emu, frame_skip=1, max_frames=MAX_FRAMES, start_state=art.get("start"))
    env.configure()
    meta = json.loads(path.read_text())
    trace = scorer.load_trace(path)
    d = int(meta.get("delays", 1))
    want = art["goal"] if art["goal"] is not None else meta.get("goal")
    if want is None:
        raise ValueError(f"{art['name']}: no known goal; give goal= in the artifact list")
    start = env.start if art.get("start") else None
    s = scorer.score(emu, trace, start=start)
    if d > 1:  # a trace with `delays` = d records its worst case over delays 0 .. d-1
        rs = [scorer.score(emu, np.concatenate([np.zeros(n, np.uint8), trace]), start=start) for n in range(d)]
        reached = all(q.reached for q in rs)
        got = max(q.goal - n for n, q in enumerate(rs)) if reached else None
        deaths = sum(q.deaths for q in rs)
    else:
        got, deaths = s.goal, s.deaths
    r = run_tape(env, trace)
    same_rule = (r["cleared"] == (s.reached and s.deaths == 0)
                 and (not r["cleared"] or (r["goal"] == s.goal and r["exit"] == s.exit)))
    ok = got == want and deaths == meta.get("deaths", deaths) and same_rule
    check = {"known_goal": want, "scorer_goal": got, "scorer_deaths": deaths, "delays_in_record": d,
             "scorer_delay0": {"goal": s.goal, "deaths": s.deaths, "exit": s.exit},
             "env_delay0": {"goal": r["goal"], "outcome": r["outcome"]}}
    if not ok:
        raise AssertionError(f"{art['name']}: tape does not reproduce {check}")
    return {"trace": trace, "env": env, "check": check, "t0": r["frames"]}


# -- conditions ----------------------------------------------------------------------------------
def all_conditions() -> list[str]:
    return ["delay"] + [f"sticky-p{p:g}" for p in STICKY_P] + [f"lag-k{k}" for k in LAG_K]


def episode_seed(base: int, cond: str, value: float, ep: int) -> list[int]:
    return [base, COND_CODE[cond], int(round(value * 1000)), ep]


def run_condition(loaded: dict, cond: str, episodes: int, delays: int, base_seed: int) -> list[dict]:
    env = loaded["env"]
    one = ((lambda n: run_policy(env, loaded["agent"], n)) if "agent" in loaded
           else (lambda n: run_tape(env, loaded["trace"], n)))
    out = []
    if cond == "delay":
        for n in range(delays):
            env.configure()
            out.append({"delay": n, **one(n)})
        return out
    kind, val = cond.split("-")
    val = float(val[1:])
    t0 = loaded["t0"]
    for ep in range(episodes):
        seed = episode_seed(base_seed, kind, val, ep)
        if kind == "sticky":
            env.configure(sticky_p=val, seed=seed)
            out.append({"p": val, "seed": seed, **one(0)})
        else:
            u = np.random.default_rng(seed).random()
            t = 1 + int(u * (t0 - 1))  # after controlled frame t, t in 1 .. t0-1
            env.configure(lag_at=t, lag_k=int(val), seed=seed)
            rec = one(0)
            out.append({"k": int(val), "t": t, "seed": seed, "lag_applied": env.lag_done, **rec})
    return out


def task(art: dict, cond: str, out_file: str, episodes: int, delays: int, base_seed: int) -> str:
    t_start = time.perf_counter()
    loaded = load_artifact(art)
    t_check = time.perf_counter() - t_start
    t1 = time.perf_counter()
    eps = run_condition(loaded, cond, episodes, delays, base_seed)
    wall = time.perf_counter() - t1
    doc = {"artifact": {**{k: art[k] for k in ("name", "group", "kind", "path")}, "start": art.get("start")},
           "condition": cond, "check": loaded["check"], "t0": loaded["t0"],
           "frame_skip": loaded.get("frame_skip"), "settings": {
               "episodes": episodes, "delays": delays, "seed": base_seed, "pad_frames_rb": PAD,
               "max_frames": loaded["env"].max_frames},
           "wall_s": round(wall, 2), "check_wall_s": round(t_check, 2),
           "sec_per_episode": round(wall / max(1, len(eps)), 3), "episodes": eps}
    tmp = out_file + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f)
    os.replace(tmp, out_file)
    n = sum(e["cleared"] for e in eps)
    return f"{art['name']} {cond}: {n}/{len(eps)} deathless clears, {doc['sec_per_episode']} s/episode"


def _init_worker() -> None:
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def cmd_run(a) -> int:
    arts = parse_list(a.artifacts, Path(a.root))
    conds = a.conditions.split(",") if a.conditions else all_conditions()
    out = Path(a.out)
    jobs = []
    for art in arts:
        if not (Path(art["path"]).exists()):
            print(f"MISSING {art['name']}: {art['path']}", file=sys.stderr)
            continue
        (out / art["name"]).mkdir(parents=True, exist_ok=True)
        for c in conds:
            f = out / art["name"] / f"{c}.json"
            if not f.exists():
                jobs.append((art, c, str(f), a.episodes, a.delays, a.seed))
    print(f"{len(jobs)} tasks to run ({len(arts)} artifacts x {len(conds)} conditions, existing skipped)", flush=True)
    bad = 0
    with ProcessPoolExecutor(a.workers, initializer=_init_worker) as ex:
        futs = {ex.submit(task, *j): j for j in jobs}
        for fu in as_completed(futs):
            try:
                print(fu.result(), flush=True)
            except Exception:
                bad += 1
                j = futs[fu]
                print(f"FAILED {j[0]['name']} {j[1]}:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
    print(f"done; {bad} failed")
    return 1 if bad else 0


# -- summary -------------------------------------------------------------------------------------
def summarize(out: Path) -> dict:
    rows = {}
    for f in sorted(out.glob("*/*.json")):
        d = json.loads(f.read_text())
        a = d["artifact"]
        row = rows.setdefault(a["name"], {"name": a["name"], "group": a["group"], "kind": a["kind"],
                                          "rates": {}, "n": {}, "_nets": []})
        eps = d["episodes"]
        if d["condition"] == "delay":
            parts = {f"delay 0-{TRAINED_DELAYS - 1}": [e for e in eps if e["delay"] < TRAINED_DELAYS],
                     f"delay {TRAINED_DELAYS}+": [e for e in eps if e["delay"] >= TRAINED_DELAYS]}
        else:
            parts = {d["condition"]: eps}
        for c, es in parts.items():
            if es:
                row["rates"][c] = sum(e["cleared"] for e in es) / len(es)
                row["n"][c] = len(es)
        row["_nets"] += [e["goal_net"] for e in eps if e["cleared"]]
    cols = sorted({c for r in rows.values() for c in r["rates"]}, key=_col_key)
    table = []
    for r in sorted(rows.values(), key=lambda r: (r["group"], r["name"])):
        nets = r.pop("_nets")
        r["worst_condition_rate"] = min(r["rates"].values()) if r["rates"] else None
        r["worst_condition"] = min(r["rates"], key=r["rates"].get) if r["rates"] else None
        r["goal_net_worst"] = max(nets) if nets else None
        r["goal_net_median"] = float(np.median(nets)) if nets else None
        r["complete"] = set(r["rates"]) == set(cols)
        table.append(r)
    return {"columns": cols, "rows": table}


def _col_key(c: str) -> tuple:
    canon = [f"delay 0-{TRAINED_DELAYS - 1}", f"delay {TRAINED_DELAYS}+"] + all_conditions()[1:]
    return (canon.index(c), c) if c in canon else (len(canon), c)


def to_markdown(s: dict) -> str:
    cols = s["columns"]
    head = ["Group", "Artifact"] + cols + ["Worst condition", "Net goal: worst", "median"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in s["rows"]:
        cells = [r["group"], r["name"] + ("" if r["complete"] else " (incomplete)")]
        cells += [f"{r['rates'][c]:.2f}" if c in r["rates"] else "-" for c in cols]
        cells.append(f"{r['worst_condition_rate']:.2f} ({r['worst_condition']})" if r["rates"] else "-")
        cells.append(str(r["goal_net_worst"]) if r["goal_net_worst"] is not None else "-")
        cells.append(f"{r['goal_net_median']:g}" if r["goal_net_median"] is not None else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def cmd_summarize(a) -> int:
    out = Path(a.out)
    s = summarize(out)
    md = to_markdown(s)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "summary.md").write_text(md)
    print(md)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the suite")
    r.add_argument("artifacts", help="artifact list file")
    r.add_argument("out", help="output folder")
    r.add_argument("--root", default=str(RESULTS), help="base for relative artifact paths")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--episodes", type=int, default=50, help="E: episodes per sticky and lag setting")
    r.add_argument("--delays", type=int, default=60, help="delay condition: N = 0 .. delays-1")
    r.add_argument("--seed", type=int, default=20261210, help="base seed for sticky draws and lag times")
    r.add_argument("--conditions", default=None,
                   help="comma list, e.g. delay,sticky-p0.25,lag-k8 (default: all nine)")
    s = sub.add_parser("summarize", help="write summary.md and summary.json in the output folder")
    s.add_argument("out")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

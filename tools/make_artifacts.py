"""Write the artifact list for the noise test of phase 2 policies (input of `python -m sml.rl.perturb run`).

For each run folder results/train/<level>/<arm>/<run>/ the policy is ckpt.pt (or policy.pt if the run has no
ckpt.pt), or ckpt_<M>M.pt with --mark M. The policy plays once, greedy and
without noise, from states/start_<level>.state at the cap it trained with. If it clears, its goal frame is
listed as the known score (`goal=`); if not, it is listed with goal=none and is still tested under noise.
The artifact name is <level>/<arm>/<run>[@<M>M], so `perturb run LIST results/test` writes
results/test/<level>/<arm>/<run>[@<M>M]/<condition>.json.

Usage: uv run --extra rl python tools/make_artifacts.py OUT_LIST RUN_DIR [RUN_DIR ...] [--mark M] [--states DIR]
"""
import argparse
import os
import sys
from pathlib import Path

import torch

from sml.rl import perturb as P
from sml.rl.ppo import load_agent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--mark", type=int, default=None, help="test the checkpoint copy at M million frames")
    ap.add_argument("--states", default=os.environ.get("SML_STATES", str(Path(__file__).resolve().parents[1] / "states")))
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    emu = P._emu()
    lines = ["# noise test of phase 2 policies, greedy (tools/make_artifacts.py)"]
    for r in map(Path, a.runs):
        r = r.resolve()
        level, arm, run = r.parts[-3], r.parts[-2], r.name
        if a.mark is not None:
            pol, name = r / f"ckpt_{a.mark}M.pt", f"{level}/{arm}/{run}@{a.mark}M"
        else:
            pol = r / "ckpt.pt" if (r / "ckpt.pt").exists() else r / "policy.pt"
            name = f"{level}/{arm}/{run}"
        if not pol.exists():
            print(f"skip {r}: no {pol.name}", file=sys.stderr)
            continue
        st = Path(a.states) / f"start_{level}.state"
        agent, cfg = load_agent(pol)
        env = P.PerturbEnv(emu, frame_skip=cfg["frame_skip"], max_frames=cfg["max_frames"], start_state=str(st),
                           holds=P.parse_holds(cfg.get("holds", "")), cap_frames=P.train_cap(cfg, str(st), emu))
        env.configure()
        res = P.run_policy(env, agent)
        goal = res["goal"] if res["cleared"] else "none"
        lines.append(f"{arm}-{level} {pol} name={name} start={st} goal={goal}")
        print(f"{name}: noise-free {res['outcome']} {res['goal']}", flush=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The search's fastest clears replayed as fixed button sequences under sticky actions.

For every search of every level (results/search/<level>/s<seed>/), the fastest clear at 100 M frames is replayed
open loop through the test harness (sml.rl.perturb) for 100 episodes at a sticky rate of 25%, with the seeds the
policies are tested with. The harness first checks that the sequence clears without noise in its recorded time.
Writes analysis/tables/tape_noise.csv and paper/tables/numbers_tape.tex (\\val{tape-...} macros).

This script runs the emulator, so it needs the ROM and the start states (see the README):
    uv run python analysis/tape_noise.py [--workers 8]
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

from common import LEVELS, REPO, RESULTS, STATES, TABLES, need_results

EPISODES, STICKY, BASE_SEED = 100, 0.25, 20261210


def fastest_clear(folder):
    for name in ("best_trace_100M.json", "best_trace.json"):
        if (folder / name).exists():
            return folder / name
    return None


def test(job):
    from sml.rl import perturb as P
    level, seed, path = job
    loaded = P.load_artifact({"kind": "tape", "path": path, "name": f"{level}-s{seed}", "goal": None,
                              "start": str(STATES / f"start_{level}.state")})
    eps = P.run_condition(loaded, f"sticky-p{STICKY:g}", EPISODES, 0, BASE_SEED)
    return {"level": level, "search_seed": seed, "file": str(path.relative_to(RESULTS)),
            "clear_frames_no_noise": loaded["check"]["known_goal"],
            "clears": sum(bool(e["cleared"]) for e in eps), "episodes": len(eps)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    need_results("search")
    jobs = []
    for level in LEVELS:
        for d in sorted((RESULTS / "search" / level).glob("s*")):
            path = fastest_clear(d)
            if path:
                jobs.append((level, int(d.name[1:]), path))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(test, jobs))
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / "tape_noise.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    V = {"tape-sequences": len(rows), "tape-levels": len({r["level"] for r in rows}),
         "tape-episodes": f"{sum(r['episodes'] for r in rows):,}", "tape-clears": sum(r["clears"] for r in rows),
         "tape-sticky-pct": f"{100 * STICKY:g}",
         "tape-levels-with-clears": len({r["level"] for r in rows if r["clears"]})}
    for level in LEVELS:
        mine = [r for r in rows if r["level"] == level]
        V[f"tape-clears-{level}"] = sum(r["clears"] for r in mine)
        V[f"tape-episodes-{level}"] = sum(r["episodes"] for r in mine)
    lines = ["% Written by analysis/tape_noise.py (emulator replays of the searches' fastest clears). "
             "Do not edit by hand.", r"\makeatletter"]
    lines += [rf"\@namedef{{val@{k}}}{{{v}}}" for k, v in sorted(V.items())]
    lines.append(r"\makeatother")
    (REPO / "paper" / "tables" / "numbers_tape.tex").write_text("\n".join(lines) + "\n")
    for level in LEVELS:
        print(f"{level}: {V[f'tape-clears-{level}']} of {V[f'tape-episodes-{level}']} replays cleared "
              f"({sum(r['level'] == level for r in rows)} searches)")
    print(f"all: {V['tape-clears']} of {V['tape-episodes']}")


if __name__ == "__main__":
    main()

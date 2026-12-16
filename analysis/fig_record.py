"""Figure: what the search leaves on one level. The time-to-goal table as a map (each cell colored by the fewest
frames to the goal over the search's clears), with the first and the fastest clear drawn over it, and the
clears' time against position. The time panel also shows a third clear: the plain search's
(results/search_plain/, same seed).

  uv run --extra plots python analysis/fig_record.py [LEVEL] [SEED]     (default 4-1, seed 0)

The clears' paths come from replaying them in the emulator (needs the ROM and states/). They are cached in
analysis/tables/record_<level>_s<seed>.json, so the figure can be redrawn without the ROM.
"""
import json
import sys

import numpy as np

from common import FIG, RESULTS, STATES, TABLES, need_results, setup_rc

# Levels whose search ran for 100 M frames: the final files are the snapshot at 100 M frames.
FAST = {"1-2": "best_trace.json", "2-1": "best_trace.json", "4-1": "best_trace.json", "1-1": "best_trace.json"}


def paths(level, seed):
    """Mario's (level x, screen y) on every frame of the first and the fastest clear, and of the plain
    search's clear ("plain")."""
    cache = TABLES / f"record_{level}_s{seed}.json"
    out = json.loads(cache.read_text()) if cache.exists() else {}
    run, plain = RESULTS / "search" / level / f"s{seed}", RESULTS / "search_plain" / level / f"s{seed}"
    todo = [(k, p) for k, p in (("first", run / "best_trace_first.json"),
                                ("fast", run / FAST.get(level, "best_trace_100M.json")),
                                ("plain", plain / "best_trace.json")) if k not in out]
    if not todo:
        return out
    from sml import emu as E
    from sml.rl.env import SmlEnv
    for name, f in todo:
        d = json.loads(f.read_text())
        env = SmlEnv(start_state=str(STATES / f"start_{level}.state"), frame_skip=4)
        env.reset()
        xs, ys = [], []
        for mask, n in d["segments"]:
            for _ in range(n):
                env.emu.step(mask)
                xs.append(int(env.emu.progress))
                ys.append(int(env.emu.mem[E.MARIO_Y]))
        if len(xs) != d["goal"]:
            raise RuntimeError(f"{f}: {len(xs)} frames replayed, clear has {d['goal']}")
        out[name] = {"frames": d["goal"], "x": xs, "y": ys}
    cache.write_text(json.dumps(out))
    return out


def main():
    need_results("search")
    level = sys.argv[1] if len(sys.argv) > 1 else "4-1"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    plt = setup_rc()
    P = paths(level, seed)
    table = "togo.json" if level in FAST else "togo_100M.json"
    togo = json.loads((RESULTS / "search" / level / f"s{seed}" / table).read_text())
    xb, yb = togo["x_bin"], togo["y_bin"]
    c = np.array(togo["cells"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 1.5), gridspec_kw={"width_ratios": [3.6, 1], "wspace": 0.55})
    sc = a.scatter(c[:, 0] * xb + xb / 2, c[:, 1] * yb + yb / 2, c=c[:, 3] / 60, s=7, marker="s",
                   cmap="viridis_r", linewidths=0, zorder=1)
    style = {"first": dict(ls=(0, (3, 1.5)), color="#D55E00", label="First clear"),
             "fast": dict(ls="-", color="#111111", label="Fastest clear")}
    for k, st in style.items():
        a.plot(P[k]["x"], P[k]["y"], lw=0.7, zorder=2, ls=st["ls"], color=st["color"],
               label=f'{st["label"]} ({P[k]["frames"] / 60:.1f} s)')
        x = np.maximum.accumulate(P[k]["x"])
        b.plot(x, np.arange(len(x)) / 60, lw=0.9, ls=st["ls"], color=st["color"])
    x = np.maximum.accumulate(P["plain"]["x"])  # the plain search's clear: time panel only, legend on the map
    b.plot(x, np.arange(len(x)) / 60, lw=0.9, ls=(0, (1, 1)), color="#0072B2")
    a.plot([], [], lw=0.9, ls=(0, (1, 1)), color="#0072B2", label=f'Plain search ({P["plain"]["frames"] / 60:.1f} s)')
    ys = np.concatenate([P["first"]["y"], P["fast"]["y"]])
    a.set_ylim(ys.max() + 14, ys.min() - 14)  # screen y grows downward
    a.set_yticks([])
    a.set_ylabel("Height on screen (pixels)")
    a.set_xlabel("Level position (pixels)")
    a.legend(frameon=False, loc="lower left", ncol=3, handlelength=2.2, bbox_to_anchor=(0, 0.98), borderaxespad=0)
    cb = fig.colorbar(sc, ax=a, pad=0.012, fraction=0.025, aspect=14)
    cb.set_label("Time to goal (s)")
    cb.outline.set_linewidth(0.4)
    b.set_xlabel("Level position (pixels)")
    b.set_ylabel("Time elapsed (s)")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"record_{level}.pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote", FIG / f"record_{level}.pdf")


if __name__ == "__main__":
    main()

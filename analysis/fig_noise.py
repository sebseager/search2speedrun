"""Ratio of median frames per clear, ours / a baseline, against the test-time sticky-action probability.

Run from the repo root (after collect.py):
    uv run --extra plots python analysis/fig_noise.py [slow|fast]     (default slow: the slow-clear baseline)
Reads analysis/tables/summary.csv. Writes paper/figures/noise_curve.pdf (slow) or noise_curve_fast.pdf (fast).

All policies were trained at 25% sticky actions (40 M frames). Pooled over the pretrained networks both arms
have; the script prints the policy counts. Error bars: 95% bootstrap interval of the ratio (seeds, then episodes, resampled; as
boot.py). Below 1: ours needs fewer frames per finished run. Open markers: the group was tested with only 30
episodes per policy at that probability (100 otherwise).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG, LEVELS, SPLIT, TABLES, read_csv, setup_rc

TAG = sys.argv[1] if len(sys.argv) > 1 else "slow"
BASE = {"slow": "slow-clear baseline", "fast": "fast-clear baseline"}[TAG]
plt = setup_rc()
S = [r for r in read_csv(TABLES / "summary.csv")
     if r["run_set"] == "main" and r["train_frames_M"] == 40 and r["network"] == "pooled" and r["arm"] == "ours"
     and r[f"fpc_ratio_vs_{TAG}"] is not None]
base_eps = {(r["level"], r["sticky"]): r["episodes_min"] for r in read_csv(TABLES / "summary.csv")
            if r["run_set"] == "main" and r["train_frames_M"] == 40 and r["network"] == "pooled"
            and r["arm"] == BASE}
for r in sorted(S, key=lambda r: (LEVELS.index(r["level"]), r["sticky"])):
    if r[f"n_ours_vs_{TAG}"] != r[f"n_base_vs_{TAG}"]:
        print(f"note: unequal policy counts at {r['level']} {r['sticky']}: {r[f'n_ours_vs_{TAG}']} v "
              f"{r[f'n_base_vs_{TAG}']}")
print("policies per arm (ours v baseline), by level:",
      {lv: sorted({(r[f"n_ours_vs_{TAG}"], r[f"n_base_vs_{TAG}"]) for r in S if r["level"] == lv}) for lv in LEVELS})

LSTYLE = [dict(color="#000000", marker="o", ls="-"), dict(color="#D55E00", marker="s", ls="--"),
          dict(color="#56B4E9", marker="D", ls="-."), dict(color="#009E73", marker="^", ls=":"),
          dict(color="#CC79A7", marker="v", ls=(0, (5, 1)))]
splits = ["development", "held-out", "boss"]
TOP = 1.6  # y axis top; an interval reaching beyond it is cut and its end printed
fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.95), sharey=True, constrained_layout=True)
ys = []
for ax, split in zip(axes, splits):
    levels = [lv for lv in LEVELS if SPLIT[lv] == split]
    handles = []
    for i, (lv, st) in enumerate(zip(levels, LSTYLE)):
        # A level where ours' median policy never clears has an infinite ratio and is not drawn (3-1).
        R = sorted((r for r in S if r["level"] == lv and np.isfinite(r[f"fpc_ratio_vs_{TAG}"])),
                   key=lambda r: r["sticky"])
        if not R:
            if any(r["level"] == lv for r in S):
                print(f"note: {lv} not drawn (no finite ratio)")
            continue
        dx = (i - (len(levels) - 1) / 2) * 0.6  # small sideways dodge, in percentage points
        x = np.array([100 * r["sticky"] for r in R]) + dx
        y = np.array([r[f"fpc_ratio_vs_{TAG}"] for r in R])
        lo = np.array([r[f"fpc_ratio_lo_vs_{TAG}"] for r in R])
        hi = np.array([r[f"fpc_ratio_hi_vs_{TAG}"] for r in R])
        ys += list(lo) + list(np.minimum(hi, TOP))
        full = np.array([min(r["episodes_min"], base_eps.get((lv, r["sticky"]), 0)) >= 100 for r in R])
        ax.plot(x, y, color=st["color"], ls=st["ls"], lw=0.8)
        hic = np.minimum(hi, TOP)
        ax.errorbar(x, y, yerr=[y - lo, hic - y], fmt="none", ecolor=st["color"], elinewidth=0.6, capsize=1.2)
        for xi, h in zip(x, hi):
            if h > TOP:
                ax.annotate(f"{h:.1f}" if np.isfinite(h) else "inf", (xi, TOP), fontsize=4.8, color=st["color"],
                            ha="center", va="bottom", xytext=(0, 0.5), textcoords="offset points",
                            annotation_clip=False)
        ax.scatter(x[full], y[full], marker=st["marker"], s=10, color=st["color"], zorder=3)
        ax.scatter(x[~full], y[~full], marker=st["marker"], s=10, facecolor="white", edgecolor=st["color"],
                   lw=0.7, zorder=3)
        handles.append(plt.Line2D([], [], color=st["color"], ls=st["ls"], lw=0.8, marker=st["marker"], ms=3,
                                  label=lv))
    ax.axhline(1, color="0.4", lw=0.6, zorder=0)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.set_xlim(-1, 27)
    ax.tick_params(axis="x", labelsize=5.5)
    leg = ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
                    frameon=False, fontsize=5.5, handlelength=1.2, handletextpad=0.25, columnspacing=0.5,
                    borderaxespad=0.1, title=split, title_fontsize=6.5)
axes[0].set_yscale("log")
axes[0].set_ylim(min(0.7, min(ys) / 1.03), TOP)
ticks = [t for t in (0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6) if axes[0].get_ylim()[0] <= t <= TOP]
axes[0].yaxis.set_major_locator(plt.FixedLocator(ticks))
axes[0].yaxis.set_minor_locator(plt.NullLocator())
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
axes[0].set_ylabel(f"Frames per clear,\nours / {BASE}")
axes[1].set_xlabel("Test-time sticky actions (%)")
FIG.mkdir(parents=True, exist_ok=True)
out = FIG / ("noise_curve.pdf" if TAG == "slow" else "noise_curve_fast.pdf")
fig.savefig(out)
print(out)

"""Training curves per level: full-clear rate and full-clear time against training frames, per arm.

Run from the repo root:
    uv run --extra plots python analysis/fig_training.py
Reads results/train/<level>/<arm>/<net>-s<seed>[-80M]/progress.jsonl (one line per PPO update) for the arms
ours, slow_clear, and fast_clear and the networks net0 and net1. Writes paper/figures/training_curves.pdf (all levels) and
training_curves_body.pdf (2-2, 3-2, and 4-2, one column wide).

full_clear_rate: share of the recent training episodes that start at the level start and clear (sampled
actions, 25% sticky). full_clear_frames: their mean clear time, shown in seconds (frames / 60).
Each run is read as a step function on a 0.2 M-frame grid and smoothed with a centered 1 M-frame moving mean.
Line: median over the runs of an arm (5 to 20); band: interquartile range. The clear time is
drawn only where at least half of the arm's runs have a clear in their recent window.
The 80 M runs (named ...-80M) are drawn as separate, thinner dotted curves when their logs exist.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARM, ARMS, FIG, LEVELS, MAIN_NETS, RESULTS, SPLIT, STYLE, need_results, parse_run, setup_rc

STEP, SMOOTH = 0.2, 1.0  # M frames
BODY = ["2-2", "3-2", "4-2"]  # the levels of the single-column figure in the paper's body


def load_runs():
    runs, unfinished = collections.defaultdict(list), []
    for f in sorted(RESULTS.glob("train/*/*/*/progress.jsonl")):
        level, armdir, run = f.parts[-4], f.parts[-3], f.parts[-2]
        p = parse_run(run)
        if level not in SPLIT or armdir not in ARM or ARM[armdir] not in ARMS or not p or p[0] not in MAIN_NETS:
            continue
        L = [json.loads(x) for x in open(f) if x.strip()]
        fr = np.array([r["frames"] for r in L], float) / 1e6
        total = json.load(open(f.with_name("config.json")))["total_frames"] / 1e6
        if not len(fr) or fr[-1] < total:  # an unfinished run
            unfinished.append(f"{level}/{armdir}/{run} ({fr[-1] if len(fr) else 0:.0f} of {total:.0f} M)")
            continue
        rate = np.array([r["full_clear_rate"] if r.get("full_clear_rate") is not None else np.nan for r in L])
        t = np.array([r["full_clear_frames"] if r.get("full_clear_frames") is not None else np.nan for r in L]) / 60
        probe = p[2] == 80
        runs[(level, ARM[armdir], probe)].append((fr, rate, t))
    if unfinished:
        print(f"note: {len(unfinished)} unfinished runs left out: " + ", ".join(unfinished[:6])
              + (" ..." if len(unfinished) > 6 else ""))
    return runs


def on_grid(fr, v, grid):
    """Step function (value of the last update at or before each grid point), nan past the run's end,
    then a centered moving mean over SMOOTH M frames (nan-aware)."""
    i = np.searchsorted(fr, grid, side="right") - 1
    out = np.where((i >= 0) & (grid <= fr[-1]), v[np.clip(i, 0, None)], np.nan)
    w = int(round(SMOOTH / STEP)) | 1
    pad = np.pad(out, w // 2, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, w)
    ok = np.isfinite(win)
    with np.errstate(invalid="ignore"):
        sm = np.where(ok, win, 0).sum(1) / ok.sum(1)
    return np.where(np.isfinite(out), sm, np.nan)


def band(M, need):
    """Median and quartiles over rows (runs), where at least `need` rows have a value."""
    n = np.isfinite(M).sum(0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.nanpercentile(M, [25, 50, 75], axis=0)
    q[:, n < need] = np.nan
    return q


def main():
    need_results("train")
    plt = setup_rc()
    runs = load_runs()
    counts = collections.Counter({k: len(v) for k, v in runs.items()})
    for k in sorted(counts, key=lambda k: (LEVELS.index(k[0]), k[1], k[2])):
        print(f"runs: {k[0]} {k[1]}{' (80 M probe)' if k[2] else ''}: {counts[k]}")
    grid = np.arange(0, max(v[0][-1] for rs in runs.values() for v in rs) + STEP / 2, STEP)
    levels = [lv for lv in LEVELS if any(k[0] == lv for k in runs)]
    draw(plt, runs, grid, levels, 2, (6.75, 4.6), "training_curves.pdf")
    draw(plt, runs, grid, [lv for lv in BODY if lv in levels], 1, (3.25, 2.25), "training_curves_body.pdf")


def draw(plt, runs, grid, levels, nrow, figsize, name):
    """One column per level in `nrow` rows of levels; per level, clear share over clear time."""
    arms = [a for a in ARMS if any(k[1] == a for k in runs)]
    ncol = (len(levels) + nrow - 1) // nrow
    small = figsize[0] < 4  # the single-column figure
    fig, axes = plt.subplots(2 * nrow, ncol, figsize=figsize, constrained_layout=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[1, 0.8] * nrow))
    for ax in axes[:, ncol - (nrow * ncol - len(levels)):][2 * (nrow - 1):].flat if nrow * ncol > len(levels) else []:
        ax.set_axis_off()
    for j, level in enumerate(levels):
        ax_r, ax_t = axes[2 * (j // ncol), j % ncol], axes[2 * (j // ncol) + 1, j % ncol]
        xend = max([v[0][-1] for k, rs in runs.items() if k[0] == level for v in rs], default=40)
        for arm in arms:
            st = STYLE[arm]
            for probe in (False, True):
                rs = runs.get((level, arm, probe))
                if not rs:
                    continue
                R = np.stack([on_grid(fr, rate, grid) for fr, rate, _ in rs])
                T = np.stack([on_grid(fr, t, grid) for fr, _, t in rs])
                need = max(1, (len(rs) + 1) // 2)
                for ax, M in ((ax_r, R), (ax_t, T)):
                    q = band(M, need if ax is ax_t else 1)
                    if probe:
                        ax.plot(grid, q[1], color=st["color"], ls=":", lw=0.7)
                    else:
                        ax.fill_between(grid, q[0], q[2], color=st["color"], alpha=0.2, lw=0)
                        ax.plot(grid, q[1], color=st["color"], ls=st["ls"], lw=0.9, label=st["label"])
        ax_r.set_title(level if small else f"{level} ({SPLIT[level]})", pad=2, fontsize=7)
        ax_r.set_ylim(0, 1)
        ax_r.set_yticks([0, 0.5, 1])
        for ax in (ax_r, ax_t):
            ax.tick_params(axis="both", length=2, pad=1.5)
            ax.grid(axis="y", lw=0.3, alpha=0.4)
            ax.set_xlim(0, xend)
        ax_r.tick_params(labelbottom=False)
        ax_t.yaxis.set_major_locator(plt.MaxNLocator(3))
    for r in range(0, 2 * nrow, 2):
        axes[r, 0].set_ylabel("Clear share")
        axes[r + 1, 0].set_ylabel("Clear time (s)")
    for ax in axes[-1]:
        ax.set_xlabel("Frames (M)" if small else "Training frames (M)")
    h = [plt.Line2D([], [], color=STYLE[a]["color"], ls=STYLE[a]["ls"], lw=0.9) for a in arms]
    l = [STYLE[a]["label"] for a in arms]
    if any(k[2] for k in runs if k[0] in levels):
        h.append(plt.Line2D([], [], color="0.3", ls=":", lw=0.7))
        l.append("80 M runs (median)")
    fig.legend(h, l, loc="outside upper center", ncol=2 if small else len(h), frameon=False,
               columnspacing=1.0, handlelength=1.8)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print(FIG / name)


if __name__ == "__main__":
    main()

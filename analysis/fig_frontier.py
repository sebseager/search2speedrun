"""Speed-reliability plane: one marker per policy, per level (40 M training frames, 25% sticky, 100 episodes).

Run from the repo root (after collect.py):
    uv run --extra plots python analysis/fig_frontier.py
Reads analysis/tables/policies.csv. Writes paper/figures/frontier.pdf.

x: clear share over the 100 test episodes. y: the policy's median clear time in seconds (frames / 60).
Gray lines: iso frames-per-clear contours, fpc = t + (1 - p) / p * d, with t the clear time, p the clear share,
and d the level's mean length of a failed attempt, pooled over all failed episodes of all arms on that level.
These lines are approximate: a policy's own failed attempts are shorter or longer than the pooled mean, and
y is a median, not a mean, clear time. Against each policy's exact fpc the contour value is off by a median of
0.3 to 3% per level and at most about 14% (3-3, 4-2, 3-2, 4-1, low-share policies).
Policies with no clear (3-1) are drawn on the x axis at share 0 with an open marker.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, FIG, LEVELS, SPLIT, STYLE, TABLES, read_csv, setup_rc

TRAIN, STICKY = 40, 0.25
plt = setup_rc()

P = [r for r in read_csv(TABLES / "policies.csv")
     if r["run_set"] == "main" and r["train_frames_M"] == TRAIN and r["sticky"] == STICKY and r["arm"] in ARMS]
arms = [a for a in ARMS if any(r["arm"] == a for r in P)]

levels = [lv for lv in LEVELS if any(r["level"] == lv for r in P)]
ncol = (len(levels) + 1) // 2
fig, axes = plt.subplots(2, ncol, figsize=(6.75, 2.55), constrained_layout=True)
for ax in axes.flat[len(levels):]:
    ax.set_axis_off()
for ax, level in zip(axes.flat, levels):
    R = [r for r in P if r["level"] == level]
    share = np.array([r["clear_share"] for r in R])
    ct = np.array([r["median_clear_time"] if r["median_clear_time"] is not None else np.nan for r in R]) / 60
    x0 = max(0.0, np.floor((share.min() - 0.04) * 20) / 20)
    yv = ct[np.isfinite(ct)]
    y0, y1 = yv.min() - 0.08 * np.ptp(yv) - 0.5, yv.max() + 0.08 * np.ptp(yv) + 0.5

    # iso-fpc contours
    nf = sum(r["episodes"] - r["clears"] for r in R)
    if nf:
        d = sum((r["episodes"] - r["clears"]) * r["mean_death_frame"] for r in R if r["mean_death_frame"]) / nf / 60
        p = np.linspace(max(x0, 0.02), 1.0, 400)
        f = np.array([r["fpc"] for r in R]) / 60  # contours span the policies' own fpc range
        f = f[np.isfinite(f)]  # a policy that never clears has no fpc
        lo_f, hi_f = f.min(), f.max()
        step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50) if (hi_f - lo_f) / s <= 5)
        placed = []  # label anchors already used, in axes fractions; a label too near one is left out
        for F in np.arange(np.floor(lo_f / step) * step, hi_f + step, step):
            y = F - (1 - p) / p * d
            ok = (y >= y0) & (y <= y1)
            if ok.sum() < 2:
                continue
            ax.plot(p[ok], y[ok], color="0.78", lw=0.5, zorder=0)
            j = np.nonzero(ok)[0][-1]  # label at the right end of the visible part
            at = ((p[j] - x0) / (1.005 - x0), (y[j] - y0) / (y1 - y0))
            if any(abs(at[0] - a) < 0.13 and abs(at[1] - b) < 0.12 for a, b in placed):
                continue
            placed.append(at)
            if j == len(p) - 1:  # reaches the right edge: label just outside the axes
                ax.annotate(f"{F:g}", (1.005, y[j]), fontsize=4.8, color="0.5", ha="left", va="center", xytext=(1.5, 0),
                            textcoords="offset points", annotation_clip=False)
            else:  # leaves through the top: label inside, below the top edge
                ax.annotate(f"{F:g}", (p[j], y[j]), fontsize=4.8, color="0.5", ha="right", va="top",
                            xytext=(-1, -1), textcoords="offset points")

    n_open = 0  # policies with no clear drawn so far in this panel
    for arm in arms:
        st = STYLE[arm]
        A = [(s, c) for r, s, c in zip(R, share, ct) if r["arm"] == arm]
        if not A:
            continue
        s, c = np.array(A).T
        ok = np.isfinite(c)
        ax.scatter(s[ok], c[ok], s=11, marker=st["marker"], facecolor=st["color"], edgecolor="white", lw=0.3,
                   alpha=0.9, label=st["label"], zorder=3)
        if (~ok).any():  # no clear: no clear time; open markers on the bottom edge, side by side from share 0
            k = int((~ok).sum())
            ax.scatter(x0 + (n_open + np.arange(k)) * 0.045 * (1.005 - x0), np.full(k, y0), s=9,
                       marker=st["marker"], facecolor="white", edgecolor=st["color"], lw=0.6, clip_on=False,
                       zorder=4)
            n_open += k
    ax.set_xlim(x0, 1.005)
    ax.set_ylim(y0, y1)
    ax.set_title(f"{level} ({SPLIT[level]})", pad=2, fontsize=7)
    ax.tick_params(axis="both", which="both", length=2, pad=1.5)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
for ax in axes[1]:
    ax.set_xlabel("Clear share (25% sticky)")
for ax in axes[:, 0]:
    ax.set_ylabel("Median clear time (s)")
h = [plt.Line2D([], [], ls="none", marker=STYLE[a]["marker"], color=STYLE[a]["color"], ms=4) for a in arms]
l = [STYLE[a]["label"] for a in arms]
h.append(plt.Line2D([], [], color="0.75", lw=0.5))
l.append("Iso frames per clear (s, approx.)")
fig.legend(h, l, loc="outside upper center", ncol=len(h), frameon=False, handletextpad=0.3, columnspacing=1.2)
FIG.mkdir(parents=True, exist_ok=True)
out = FIG / "frontier.pdf"
fig.savefig(out)
print(out)

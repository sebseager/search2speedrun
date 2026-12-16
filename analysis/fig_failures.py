"""Where test episodes fail: per level, the share of all test episodes that end at each place, per arm.

  uv run --extra plots python analysis/fig_failures.py

Reads the stored tests (results/test/<level>/<arm>/<net>-s<seed>/sticky-p0.25.json; 40 M policies of the two main
networks). Writes paper/figures/failures.pdf (3-2 and 4-2, one column), paper/figures/failures_all.pdf (the four
levels with the lowest clear shares), analysis/tables/failures.csv (64-pixel bins of the furthest
position a failed episode reached), and paper/tables/numbers_failures.tex (the numbers the text quotes, as
\\val{fail-...} macros). The bars of an arm sum to that arm's share of failed episodes.
"""
import collections
import csv
import json

import numpy as np

from common import ARM, ARMS, FIG, LEVELS, MAIN_NETS, REPO, RESULTS, SPLIT, STYLE, TABLES, need_results, parse_run, setup_rc

BIN, STICKY = 64, "sticky-p0.25.json"


def load(level):
    """arm label -> (episodes, policies, Counter of failure bins)."""
    out = {}
    for armdir, arm in ARM.items():
        if arm not in ARMS:
            continue
        n, pols, c = 0, 0, collections.Counter()
        for f in sorted((RESULTS / "test" / level / armdir).glob(f"*/{STICKY}")):
            p = parse_run(f.parent.name)
            if not p or p[0] not in MAIN_NETS or p[2] != 40 or p[3] != 40:
                continue
            eps = json.loads(f.read_text())["episodes"]
            pols += 1
            n += len(eps)
            c.update(e["max_progress"] // BIN * BIN for e in eps if not e["cleared"])
        if n:
            out[arm] = (n, pols, c)
    return out


SHORT = {"ours": "ours", "slow-clear baseline": "slow", "fast-clear baseline": "fast"}


def cap_share():
    """Over all levels and the three arms: (failed test episodes, those that ended at the frame cap)."""
    fails = caps = 0
    for level in LEVELS:
        for armdir, arm in ARM.items():
            if arm not in ARMS:
                continue
            for f in sorted((RESULTS / "test" / level / armdir).glob(f"*/{STICKY}")):
                p = parse_run(f.parent.name)
                if not p or p[0] not in MAIN_NETS or p[2] != 40 or p[3] != 40:
                    continue
                out = [e["outcome"] for e in json.loads(f.read_text())["episodes"] if not e["cleared"]]
                fails += len(out)
                caps += out.count("cap")
    return fails, caps


def draw(plt, levels, width, name):
    """One panel per level; returns the csv rows and the numbers for the text."""
    fig, axes = plt.subplots(1, len(levels), figsize=(width, 1.45), constrained_layout=True, squeeze=False)
    rows, V = [], {}
    for ax, level in zip(axes[0], levels):
        D = load(level)
        hi = max((b for _, _, c in D.values() for b in c), default=BIN) + BIN
        for arm in ARMS:
            if arm not in D:
                continue
            n, pols, c = D[arm]
            x = np.arange(0, hi + BIN, BIN)
            y = np.array([c.get(int(b), 0) / n for b in x])
            st = STYLE[arm]
            # one step line per arm over the 64-pixel bins, lightly filled; bars this narrow do not print
            ls = {"ours": "-", "slow-clear baseline": "-", "fast-clear baseline": (0, (2, 1))}[arm]
            ax.fill_between(x, y, step="post", color=st["color"], alpha=0.15, lw=0)
            ax.step(x, y, where="post", color=st["color"], lw=0.9, ls=ls, label=st["label"],
                    zorder=3 if arm == "ours" else 2)
            top = c.most_common(1)[0] if c else (None, 0)
            a = SHORT[arm]
            V[f"fail-share-{a}-{level}"] = f"{100 * sum(c.values()) / n:.0f}"  # % of test episodes that fail
            V[f"fail-x-{a}-{level}"] = f"{top[0]:,}" if c else "none"  # left edge of the commonest 64-px bin
            V[f"fail-top-{a}-{level}"] = f"{100 * top[1] / max(1, sum(c.values())):.0f}"  # its % of the failures
            print(f"{level} {arm}: {pols} policies, {n} episodes, {sum(c.values()) / n:.1%} failed; "
                  f"most at x {top[0]} ({top[1] / max(1, sum(c.values())):.0%} of failures)")
            rows += [dict(level=level, arm=arm, policies=pols, episodes=n, x_bin=int(b), failed=c.get(int(b), 0))
                     for b in x if c.get(int(b), 0)]
        ax.set_title(f"{level} ({SPLIT[level]})", pad=2, fontsize=7)
        ax.set_xlabel("Level position (pixels)")
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="both", length=2, pad=1.5)
    axes[0][0].set_ylabel("Share of test episodes\nthat fail there")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=len(h), frameon=False, handlelength=1.6, columnspacing=1.0)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    print(FIG / name)
    return rows, V


def main():
    need_results("test")
    plt = setup_rc()
    draw(plt, ["3-2", "4-2"], 3.25, "failures.pdf")  # main text, one column
    rows, V = draw(plt, ["4-1", "3-2", "4-2", "3-3"], 6.75, "failures_all.pdf")  # appendix
    with open(TABLES / "failures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fails, caps = cap_share()
    V["fail-cap-pct"] = f"{100 * caps / max(1, fails):.0f}"  # % of all failed test episodes that hit the frame cap
    print(f"all levels: {fails} failed test episodes, {caps} at the frame cap")
    lines = ["% Written by analysis/fig_failures.py from the stored tests. Do not edit by hand.", r"\makeatletter"]
    lines += [rf"\@namedef{{val@{k}}}{{{v}}}" for k, v in sorted(V.items())]
    lines.append(r"\makeatother")
    (REPO / "paper" / "tables" / "numbers_failures.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

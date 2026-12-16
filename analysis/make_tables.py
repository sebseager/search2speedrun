"""Paper tables from analysis/tables/summary.csv (written by collect.py).

  uv run python analysis/make_tables.py            -> paper/tables/main.tex and analysis/tables/main.md

Main table: per level, the three arms at the main test (25% sticky actions, 40 M training frames, policies of
both pretrained networks pooled): median clear time, mean clear share, median frames per clear; then the ratio of
median frames per clear, ours over each baseline, with the 95% bootstrap interval (boot.CI).

A level whose arms do not have the same number of policies is marked: its row is printed in red in the LaTeX
table and flagged in the Markdown copy, so an unbalanced comparison cannot reach the paper unnoticed.
"""
import math
import sys

from boot import CI
from common import LEVELS, REPO, SPLIT, TABLES, checkpoint_final, finite, read_csv, words

STICKY, TRAIN, RUN_SET = 0.25, 40, "main"
BEST_NEAR_PCT = 2  # "close to the search": a best clear at most this many percent above the search's
SHORT = {"ours": "Ours", "slow-clear baseline": "Slow-clear", "fast-clear baseline": "Fast-clear"}
ORDER = ["slow-clear baseline", "fast-clear baseline", "ours"]


def num(v):
    return f"{v:,.0f}" if finite(v) else (r"$\infty$" if v == math.inf else "--")


def num_md(v):  # main.md keeps "never": site/build.py checks its cells
    return f"{v:,.0f}" if finite(v) else "never"


def known(v):
    """A ratio that exists: a number, which may be infinite (ours' median policy never clears, the baseline's does)."""
    return isinstance(v, (int, float)) and not math.isnan(v)


def r2(v):
    return r"$\infty$" if math.isinf(v) else f"{v:.2f}"


def end2(v):
    """An interval end: two decimals, or three where two would print 1.00 for a value that is not 1 (the
    reading 'ahead' or 'behind' depends on which side of 1 the end lies)."""
    return f"{v:.3f}" if not math.isinf(v) and v != 1 and f"{v:.2f}" == "1.00" else r2(v)


def ratio(r, tag):
    """(ratio, low, high, policies of ours, policies of the baseline); the ratio is None if neither median clears."""
    v, lo, hi = (r.get(f"fpc_ratio{k}_vs_{tag}") for k in ("", "_lo", "_hi"))
    return (v if known(v) else None), lo, hi, r.get(f"n_ours_vs_{tag}"), r.get(f"n_base_vs_{tag}")


def write_numbers(by, levels, path, marks, noise):
    r"""Every number the paper's text quotes from the main table, as \val{key} macros, so the text follows the tables.

    ci-level: the level of every interval, in percent.
    Per level and arm (slow, fast, ours): n-, ct- (median clear time, frames), share- (mean clear share), fpc-.
    Per level and baseline: ratio-<slow|fast>-<level>, with -lo and -hi; ctratio- likewise.
    rest-count and apart-list: the levels where the median policy of ours clears, and the others.
    Clear share of ours against the slow-clear baseline over the rest-count levels: shlow-* and shsame-* (see the code).
    Over levels, per baseline: ahead- and behind- (levels whose whole interval is below or above 1), their lists,
    and the range of the gain in percent on the levels ahead (gainmin-, gainmax-).
    Per test rate of sticky actions p (percent) and baseline: nz-ratio-<tag>-<level>-<p> with -lo and -hi, and
    nz-ahead-<tag>-<p>, nz-behind-<tag>-<p> (levels whose whole interval is below or above 1 at that rate).
    """
    short = {"slow-clear baseline": "slow", "fast-clear baseline": "fast", "ours": "ours"}
    V = {"levels": str(len(levels)), "ci-level": f"{100 * CI:.0f}"}
    for lv in levels:
        for arm, a in short.items():
            r = by.get((lv, arm))
            if r is None:
                continue
            V[f"n-{a}-{lv}"] = str(r["n_policies"])
            V[f"ct-{a}-{lv}"] = num(r["median_clear_time_med"])
            V[f"share-{a}-{lv}"] = f'{r["mean_clear_share"]:.2f}'
            V[f"fpc-{a}-{lv}"] = num(r["median_fpc"])
    # Mean clear share of ours against the slow-clear baseline, from the two-decimal shares the table prints.
    # shlow-*: the levels where ours is lower by 0.10 or more (count, list, and the range of each arm's share there,
    # the fast-clear baseline's included);
    # shsame-*: the other levels (count, and the largest difference in either direction).
    # A level where the median policy of ours never clears is reported apart (apart-list), and the counts and
    # ranges over levels in the paper's text are over the others (rest-count).
    rest = [lv for lv in levels if (lv, "ours") in by and finite(by[(lv, "ours")]["median_fpc"])]
    V.update({"rest-count": str(len(rest)), "apart-list": words([lv for lv in levels if lv not in rest]) or "no level"})
    sh = {lv: (float(V[f"share-slow-{lv}"]), float(V[f"share-ours-{lv}"])) for lv in rest
          if f"share-slow-{lv}" in V and f"share-ours-{lv}" in V}
    low = [lv for lv in sh if sh[lv][0] - sh[lv][1] >= 0.095]
    same = [lv for lv in sh if lv not in low]
    if low and same:
        V.update({"shlow-count": str(len(low)), "shlow-list": ", ".join(low[:-1]) + (", and " if len(low) > 2 else " and ") + low[-1],
                  "shlow-ours-min": f"{min(sh[lv][1] for lv in low):.2f}", "shlow-ours-max": f"{max(sh[lv][1] for lv in low):.2f}",
                  "shlow-slow-min": f"{min(sh[lv][0] for lv in low):.2f}", "shlow-slow-max": f"{max(sh[lv][0] for lv in low):.2f}",
                  "shsame-count": str(len(same)), "shsame-gap-max": f"{max(abs(sh[lv][0] - sh[lv][1]) for lv in same):.2f}"})
        fast = [float(V[f"share-fast-{lv}"]) for lv in low if f"share-fast-{lv}" in V]  # the fast-clear baseline there
        if fast:
            V.update({"shlow-fast-min": f"{min(fast):.2f}", "shlow-fast-max": f"{max(fast):.2f}"})
    for tag in ("slow", "fast"):
        ahead, behind, gains, ctg = [], [], [], []
        for lv in levels:
            r = by[(lv, "ours")]
            v, lo, hi = (r.get(f"fpc_ratio{k}_vs_{tag}") for k in ("", "_lo", "_hi"))
            if not known(v):
                continue
            V[f"ratio-{tag}-{lv}"], V[f"ratio-{tag}-lo-{lv}"], V[f"ratio-{tag}-hi-{lv}"] = r2(v), r2(lo), r2(hi)
            c = r.get(f"ct_ratio_vs_{tag}")
            if finite(c):
                V[f"ctratio-{tag}-{lv}"] = f"{c:.2f}"
                if finite(v):  # the range of clear-time gains leaves out a level where ours' median policy never clears
                    ctg.append(((1 - c) * 100, lv))
            if finite(hi) and hi < 1:
                ahead.append(lv)
                gains.append((1 - v) * 100)
            elif finite(lo) and lo > 1:
                behind.append(lv)
        V[f"compared-{tag}"] = str(sum(f"ratio-{tag}-{lv}" in V for lv in levels))
        V[f"ahead-{tag}"], V[f"behind-{tag}"] = str(len(ahead)), str(len(behind))
        V[f"ahead-{tag}-list"], V[f"behind-{tag}-list"] = ", ".join(ahead) or "none", ", ".join(behind) or "none"
        V[f"ahead-{tag}-heldout"] = str(sum(SPLIT[lv] != "development" for lv in ahead))  # held-out levels among them
        if gains:
            V[f"gainmin-{tag}"], V[f"gainmax-{tag}"] = f"{min(gains):.0f}", f"{max(gains):.0f}"
        if ctg:
            ctg.sort()
            V[f"ctgainmin-{tag}"], V[f"ctgainmax-{tag}"] = f"{ctg[0][0]:.0f}", f"{ctg[-1][0]:.0f}"
            # the level with the smallest gain is reported by itself: ctgain-low-<tag> on ctgain-low-level-<tag>,
            # and ctgain-restmin-<tag> to ctgainmax-<tag> on the other ctgain-rest-count-<tag> levels
            if len(ctg) > 1:
                V.update({f"ctgain-low-{tag}": f"{ctg[0][0]:.0f}", f"ctgain-low-level-{tag}": ctg[0][1],
                          f"ctgain-restmin-{tag}": f"{ctg[1][0]:.0f}", f"ctgain-rest-count-{tag}": str(len(ctg) - 1)})
    # pass-<level>: the first checkpoint (M frames) at which ours' median fpc is at or below the slow-clear
    # baseline's median fpc at 40 M; "never" if none is. On levels with checkpoint copies only, and at 40 M
    # over the runs that have them.
    final = checkpoint_final([r for r in read_csv(TABLES / "policies.csv")
                              if (r["run_set"], r["sticky"]) == (RUN_SET, STICKY)])
    for lv in levels:
        if (lv, "ours") not in final or not finite(final.get((lv, "slow-clear baseline"), (None,))[0]):
            continue
        target = final[(lv, "slow-clear baseline")][0]
        fpc = [marks.get((lv, "ours", m), {}).get("median_fpc") for m in (5, 10, 20, 30)] + [final[(lv, "ours")][0]]
        hit = [m for m, v in zip((5, 10, 20, 30, 40), fpc) if finite(v) and v <= target]
        V[f"pass-{lv}"] = str(hit[0]) if hit else "never"
    # pass-ahead-min/max: the range of pass-<level> over the levels where ours is ahead of the slow-clear baseline
    hits = [int(V[f"pass-{lv}"]) for lv in V["ahead-slow-list"].split(", ") if V.get(f"pass-{lv}", "never") != "never"]
    if hits and len(hits) == int(V["ahead-slow"]):
        V["pass-ahead-min"], V["pass-ahead-max"] = str(min(hits)), str(max(hits))
    for tag in ("slow", "fast"):
        for p in sorted({k[1] for k in noise}):
            pc, ahead, behind = f"{100 * p:.0f}", 0, 0
            for lv in levels:
                v, lo, hi = ratio(noise.get((lv, p), {}), tag)[:3]
                if v is None:
                    continue
                V[f"nz-ratio-{tag}-{lv}-{pc}"] = r2(v)
                V[f"nz-ratio-{tag}-lo-{lv}-{pc}"], V[f"nz-ratio-{tag}-hi-{lv}-{pc}"] = r2(lo), r2(hi)
                ahead += finite(hi) and hi < 1
                behind += finite(lo) and lo > 1
            V[f"nz-ahead-{tag}-{pc}"], V[f"nz-behind-{tag}-{pc}"] = str(ahead), str(behind)
    V.update(speedrun_numbers(by, levels))
    V.update(pooled_numbers())
    lines = ["% Written by analysis/make_tables.py from analysis/tables/summary.csv. Do not edit by hand.",
             r"\makeatletter", r"\providecommand{\val}[1]{\@ifundefined{val@#1}{\textcolor{red}{[#1?]}}{\@nameuse{val@#1}}}"]
    lines += [rf"\@namedef{{val@{k}}}{{{v}}}" for k, v in sorted(V.items())]
    lines.append(r"\makeatother")
    path.write_text("\n".join(lines) + "\n")


def pooled_numbers():
    """Ratios pooled over levels (analysis/tables/pooled.csv): pool-<key>, with -lo and -hi, and pool-<key>-levels;
    key fast (ours over the fast-clear baseline), abl-<table|restarts|gate|...> (an ablation over ours), or
    abl-fcrestarts (the fast-clear baseline without restarts over the fast-clear baseline).
    pool-fast-gainmax: the largest gain over the fast-clear baseline that the interval allows, in percent."""
    V = {}
    for r in read_csv(TABLES / "pooled.csv"):
        k = ("fast" if r["arm"] == "ours" else "abl-fcrestarts" if r["arm"].startswith("fast-clear baseline")
             else "abl-" + r["arm"].split()[-1])
        for s, x in (("", r["fpc_ratio"]), ("-lo", r["fpc_ratio_lo"]), ("-hi", r["fpc_ratio_hi"])):
            V[f"pool-{k}{s}"] = r2(x)
        V[f"pool-{k}-levels"] = str(r["n_levels"])
        if k == "fast":
            V["pool-fast-gainmax"] = f'{100 * (1 - r["fpc_ratio_lo"]):.0f}'
    return V


def speedrun_numbers(by, levels):
    """The speedrun reading of the main test: over the levels where the median policy of ours clears, pol-levels
    (their count), pol-total (policies of ours), pol-zero (those that never cleared), pol-share-min (the lowest
    clear share of a policy, percent), and near-<ours|slow>-<min|max>: by how many percent the arm's median clear
    time under noise exceeds the level's median fastest clear of the search, which is played without noise
    (tape_noise.csv), smallest and largest over those levels."""
    import statistics
    pols = [r for r in read_csv(TABLES / "policies.csv")
            if (r["run_set"], r["sticky"], r["train_frames_M"], r["arm"]) == (RUN_SET, STICKY, TRAIN, "ours")]
    search = {}
    for r in read_csv(TABLES / "tape_noise.csv"):
        search.setdefault(r["level"], []).append(r["clear_frames_no_noise"])
    lvs = [lv for lv in levels if finite(by[(lv, "ours")]["median_fpc"])]
    mine = [r for r in pols if r["level"] in lvs]
    assert all(r["episodes"] >= 100 for r in mine) and len(mine) == sum(by[(lv, "ours")]["n_policies"] for lv in lvs)
    V = {"pol-levels": str(len(lvs)), "pol-total": str(len(mine)),
         "pol-zero": str(sum(r["clears"] == 0 for r in mine)),
         "pol-share-min": f'{100 * min(r["clear_share"] for r in mine):.0f}'}
    for arm, a in (("ours", "ours"), ("slow-clear baseline", "slow")):
        over = [100 * (by[(lv, arm)]["median_clear_time_med"] / statistics.median(search[lv]) - 1) for lv in lvs]
        V[f"near-{a}-min"], V[f"near-{a}-max"] = f"{min(over):.0f}", f"{max(over):.0f}"
    # The same over the unseen levels alone (held-out and boss): un-levels, un-total, un-zero, un-near-min/max,
    # un-ctgain-min/max (clear time of ours below the slow-clear baseline's, percent), un-share-min/max (mean clear
    # share of ours per level, percent), un-pol-share-min and un-pol-share-min-level (the lowest clear share of
    # any policy of ours, percent, and its level), un-ahead/un-behind (levels whose fpc interval against the slow-clear
    # baseline is wholly below or above 1). dev-total and dev-clearing: policies of ours on the development
    # levels, and those that cleared at least once.
    un = [lv for lv in levels if SPLIT[lv] != "development"]
    assert all(lv in lvs for lv in un)
    mine = [r for r in pols if r["level"] in un]
    over = [100 * (by[(lv, "ours")]["median_clear_time_med"] / statistics.median(search[lv]) - 1) for lv in un]
    gain = [100 * (1 - by[(lv, "ours")]["ct_ratio_vs_slow"]) for lv in un]
    share = [100 * by[(lv, "ours")]["mean_clear_share"] for lv in un]
    V.update({"un-levels": str(len(un)), "un-total": str(len(mine)), "un-zero": str(sum(r["clears"] == 0 for r in mine)),
              "un-near-min": f"{min(over):.0f}", "un-near-max": f"{max(over):.0f}",
              "un-ctgain-min": f"{min(gain):.0f}", "un-ctgain-max": f"{max(gain):.0f}",
              "un-share-min": f"{min(share):.0f}", "un-share-max": f"{max(share):.0f}",
              "un-pol-share-min": f'{100 * min(r["clear_share"] for r in mine):.0f}',
              "un-pol-share-min-level": min(mine, key=lambda r: r["clear_share"])["level"],
              "un-ahead": str(sum(by[(lv, "ours")]["fpc_ratio_hi_vs_slow"] < 1 for lv in un)),
              "un-behind": str(sum(by[(lv, "ours")]["fpc_ratio_lo_vs_slow"] > 1 for lv in un))})
    dev = [r for r in pols if SPLIT[r["level"]] == "development"]
    V.update({"dev-total": str(len(dev)), "dev-clearing": str(sum(r["clears"] > 0 for r in dev))})
    # The best single clear. bestgap-min/max: by how many percent a policy's shortest clear is below its median
    # clear (level medians over policies of ours, smallest and largest over all levels). best-near-levels: the
    # number of levels where the shortest clear of any policy of ours is at most best-near-pct percent above the
    # shortest noise-free clear of any search on the level; best-below-levels: the levels where it is shorter.
    cleared = [r for r in pols if r["clears"] > 0]
    gaps, near, below = [], 0, []
    for lv in levels:
        mine = [r for r in cleared if r["level"] == lv]
        gaps.append(100 * statistics.median(1 - r["best_clear_time"] / r["median_clear_time"] for r in mine))
        over = 100 * (min(r["best_clear_time"] for r in mine) / min(search[lv]) - 1)
        near += over <= BEST_NEAR_PCT
        if over < 0:
            below.append(lv)
    V.update({"bestgap-min": f"{min(gaps):.1f}", "bestgap-max": f"{max(gaps):.1f}",
              "best-near-pct": str(BEST_NEAR_PCT), "best-near-levels": str(near),
              "best-below-count": str(len(below)), "best-below-levels": words(below)})
    return V


def main():
    S = [r for r in read_csv(TABLES / "summary.csv") if (r["run_set"], r["network"]) == (RUN_SET, "pooled")]
    pooled = [r for r in S if r["sticky"] == STICKY]
    noise = {(r["level"], r["sticky"]): r for r in S if r["train_frames_M"] == TRAIN and r["arm"] == "ours"}
    marks = {(r["level"], r["arm"], r["train_frames_M"]): r for r in pooled}
    rows = [r for r in pooled if r["train_frames_M"] == TRAIN]
    by = {(r["level"], r["arm"]): r for r in rows}
    # The protocol is 100 test episodes per policy. Warn about a row with a policy tested on fewer.
    short = [f"{r['level']} {r['arm']}" for r in rows if int(r["episodes_min"]) < 100]
    if short:
        print("WARNING: main-table rows with a policy tested on fewer than 100 episodes: " + "; ".join(short),
              file=sys.stderr)
    levels = [lv for lv in LEVELS if (lv, "ours") in by]
    tex, md, flagged = [], [], []
    md.append("| Level | " + " | ".join(f"{SHORT[a]}: n, clear time, share, fpc" for a in ORDER)
              + " | Ours / slow-clear | Ours / fast-clear |")
    md.append("|---|" + "---|" * (len(ORDER) + 2))
    last_split = None
    for lv in levels:
        arms = [by.get((lv, a)) for a in ORDER]
        ns = [a["n_policies"] if a else 0 for a in arms]
        cells_tex, cells_md = [], []
        for a in arms:
            if a is None:
                cells_tex += ["--", "--", "--"]
                cells_md.append("missing")
                continue
            sh = f'{a["mean_clear_share"]:.2f}'
            cells_tex += [num(a["median_clear_time_med"]), sh, num(a["median_fpc"])]
            cells_md.append(f'{a["n_policies"]}, {num_md(a["median_clear_time_med"])}, {sh}, {num_md(a["median_fpc"])}')
        rt_tex, rt_md, counts = [], [], []
        for tag in ("slow", "fast"):
            v, lo, hi, no, nb = ratio(by[(lv, "ours")], tag)
            if not finite(no) or not finite(nb):
                rt_tex.append("--")
                rt_md.append("missing")
                continue
            counts.append((no, nb))
            if v is None:  # neither arm's median policy clears
                rt_tex.append("--")
                rt_md.append(f"neither median clears, {no} v {nb}")
                continue
            bold = finite(hi) and hi < 1
            body = f"{r2(v)} ({end2(lo)}--{end2(hi)})"
            rt_tex.append(f"\\textbf{{{body}}}" if bold else body)
            rt_md.append(f"{v:.3f} ({lo:.3f} to {hi:.3f}), {no} v {nb}")
        balanced = len(set(ns)) == 1 and all(no == nb == ns[0] for no, nb in counts) and len(counts) == 2
        n_txt = str(ns[0]) if len(set(ns)) == 1 else "/".join(map(str, ns))  # policies per arm (slow/fast/ours)
        line = " & ".join([lv, n_txt] + cells_tex + rt_tex) + r" \\"
        if not balanced:
            flagged.append((lv, ns, counts))
            line = r"\rowcolor{red!15} " + line + f"  % UNBALANCED: policies per arm {ns}, ratio counts {counts}"
        if last_split and SPLIT[lv] != last_split:
            tex.append(r"\addlinespace[2pt]")
        last_split = SPLIT[lv]
        tex.append(line)
        md.append(f"| {lv} ({SPLIT[lv]}) | " + " | ".join(cells_md + rt_md) + " |"
                  + ("" if balanced else f" UNBALANCED {ns}"))
    head = (r"\begin{tabular}{@{}lr rrr rrr rrr cc@{}}" "\n" r"\toprule" "\n"
            r" & & \multicolumn{3}{c}{Slow-clear baseline} & \multicolumn{3}{c}{Fast-clear baseline} & "
            r"\multicolumn{3}{c}{Ours} & \multicolumn{2}{c}{fpc ratio (" f"{100 * CI:.0f}" r"\% interval)} \\" "\n"
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(l){12-13}" "\n"
            r"Level & $n$ & time & share & fpc & time & share & fpc & time & share & fpc & ours / slow & ours / fast \\"
            "\n" r"\midrule")
    out = REPO / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    write_numbers(by, levels, out / "numbers.tex", marks, noise)
    (out / "main.tex").write_text(
        "% Written by analysis/make_tables.py from analysis/tables/summary.csv. Do not edit by hand.\n"
        + head + "\n" + "\n".join(tex) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    (TABLES / "main.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if flagged:
        print(f"\nUNBALANCED levels ({len(flagged)}): the arms do not have the same number of policies.", file=sys.stderr)
        for lv, ns, counts in flagged:
            print(f"  {lv}: policies per arm (slow, fast, ours) {ns}; ratio counts {counts}", file=sys.stderr)
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())

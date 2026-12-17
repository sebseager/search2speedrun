"""The appendix tables, from analysis/tables/summary.csv.

  uv run python analysis/make_appendix_tables.py

Writes to paper/tables/:
  ablations.tex                    arms with one part removed, against their reference arm (first pretrained network)
  probe80.tex                      runs of 80 M frames at their saved policies
  blank.tex                        the three arms from a blank network against the first pretrained network
  nosearch.tex                     PPO without a search, the slow-clear baseline, and ours (first pretrained network)
  search.tex                       clear lengths of the searches: ours at its first clear, 10 M, and 100 M frames,
                                   and the plain search at 200 M frames (from results/search*)
  numbers_appendix.tex             the numbers that the text quotes from these tables, from the intervals with
                                   whole searches resampled, and from the runs with other pretrained networks
Every ratio carries the policy counts of both sides. A table with no data is written as one line that says so,
so the paper still compiles.
"""
import collections
import json
import math
import statistics

from common import ABLATIONS, ARM, LEVELS, REFERENCE, REPO, RESULTS, SPLIT, TABLES, read_csv, words

OUT = REPO / "paper" / "tables"
HEAD = "% Written by analysis/make_appendix_tables.py. Do not edit by hand.\n"
RECIPES = [("appendix-lo0", "noise-free, first network"), ("appendix-lo1", "noise-free, second network"),
           ("appendix-nn0", "main recipe without sticky actions")]


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def cell(r, tag):
    """'0.87 (0.84--0.91)' for the ratio columns `tag` of row r, bold when the interval is below 1; None if absent.

    A ratio of 0 means the other side's median policy never cleared (its fpc is infinite); it is shown as absent.
    An infinite ratio means this side's median policy never cleared while the other side's did; it is shown.
    """
    v = None if r is None else r.get(f"fpc_ratio_vs_{tag}")
    if not isinstance(v, (int, float)) or math.isnan(v) or v == 0:
        return None
    lo, hi = (r[f"fpc_ratio{k}_vs_{tag}"] for k in ("_lo", "_hi"))
    f2 = lambda x: f"{x:.2f}" if finite(x) else r"$\infty$"  # noqa: E731
    # an interval end that would print as 1.00 without being 1 keeps a third decimal (as in make_tables.py)
    e2 = lambda x: f"{x:.3f}" if finite(x) and x != 1 and f"{x:.2f}" == "1.00" else f2(x)  # noqa: E731
    body = f"{f2(v)} ({e2(lo)}--{e2(hi)})"
    return rf"\textbf{{{body}}}" if finite(hi) and hi < 1 else body


def num(v):
    return f"{v:,.0f}" if finite(v) else (r"$\infty$" if v == math.inf else "--")


def write(name, colspec, header, lines):
    if not lines:
        text = HEAD + r"\emph{No data yet.}" + "\n"
    else:
        text = (HEAD + rf"\begin{{tabular}}{{{colspec}}}" + "\n" + r"\toprule" + "\n" + header + r" \\" + "\n"
                + r"\midrule" + "\n" + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    (OUT / name).write_text(text)
    print(f"{name}: {sum(1 for x in lines if '&' in x)} rows")


def spaced(lines, level, last):
    """Add a small gap when the level's split changes."""
    if last and SPLIT[level] != last:
        lines.append(r"\addlinespace[2pt]")
    return SPLIT[level]


def ablations(S):
    # The ablations ran from the first pretrained network only, so every row of this table (the two reference
    # arms included) is that network's policies: the numbers shown are the ones the ratios use.
    rows = {(r["level"], r["arm"]): r for r in S
            if (r["run_set"], r["network"], r["train_frames_M"], r["sticky"]) == ("main", 0, 40, 0.25)}
    lines, last = [], None
    for lv in LEVELS:
        if not any((lv, a) in rows for a in ABLATIONS):
            continue
        if last:
            lines.append(r"\addlinespace[2pt]")
        last = lv
        for ref in ("ours", "fast-clear baseline"):
            r = rows.get((lv, ref))
            parts = [a for a in ABLATIONS if REFERENCE[a] == ref and (lv, a) in rows]
            if r is not None:
                lines.append(" & ".join([lv, ref.capitalize(), f'{r["n_policies"]:.0f}', num(r["median_clear_time_med"]),
                                         f'{r["mean_clear_share"]:.2f}', num(r["median_fpc"]),
                                         "1 (reference)" if parts else "--"]) + r" \\")
            for arm in parts:
                r = rows[(lv, arm)]
                n = f'{r["n_arm_vs_ref"]:.0f} vs.\\ {r["n_ref_vs_arm"]:.0f}' if r["n_arm_vs_ref"] != "" else f'{r["n_policies"]:.0f}'
                lines.append(" & ".join([lv, r"\quad " + arm.replace(ref + " ", ""), n, num(r["median_clear_time_med"]),
                                         f'{r["mean_clear_share"]:.2f}', num(r["median_fpc"]), cell(r, "ref") or "--"]) + r" \\")
    write("ablations.tex", "@{}llrrrrc@{}", "Level & Arm & $n$ & Clear time & Clear share & fpc & fpc ratio to reference", lines)
    # Numbers the text quotes. Per removal <key> and level: abl-fpc[-lo|-hi]-<key>-<level> (fpc ratio to the
    # reference arm), abl-ctpct-<key>-<level> (clear time against the reference, in percent; positive is longer),
    # abl-sharepct-<key|ours|fast>-<level> (mean clear share in percent), and abl-zero-<key>-<level> of
    # abl-n-<key>-<level> policies with no clear. Over a removal's levels: abl-zero-<key> of abl-n-<key> policies
    # with no clear, and abl-zero-<key>-levels (the levels where every policy has no clear). abl-rows and abl-within
    # count the level and removal pairs of the three components (table, restarts, gate) and those whose fpc
    # interval includes 1; abl-levels lists their levels.
    V, n_rows, n_within, lvs = {}, 0, 0, []
    key = {ARM[k]: v for k, v in (("no_table", "table"), ("no_fast_restarts", "restarts"), ("no_gate", "gate"),
                                  ("no_imitation", "imitation"), ("fast_clear_no_restarts", "fcrestarts"))}
    zero = collections.defaultdict(lambda: [0, 0, []])
    for (lv, arm), r in rows.items():
        if arm not in key:
            continue
        k, ref = key[arm], rows.get((lv, REFERENCE[arm]))
        z = zero[k]
        z[0] += r["n_policies_no_clear"]
        z[1] += r["n_policies"]
        z[2] += [lv] if r["n_policies_no_clear"] == r["n_policies"] else []
        V[f"abl-zero-{k}-{lv}"], V[f"abl-n-{k}-{lv}"] = f'{r["n_policies_no_clear"]:.0f}', f'{r["n_policies"]:.0f}'
        V[f"abl-sharepct-{k}-{lv}"] = f'{100 * r["mean_clear_share"]:.0f}'
        if ref is not None:
            V[f'abl-sharepct-{"ours" if REFERENCE[arm] == "ours" else "fast"}-{lv}'] = f'{100 * ref["mean_clear_share"]:.0f}'
        if finite(r.get("ct_ratio_vs_ref")):
            V[f"abl-ctpct-{k}-{lv}"] = str(int(round(100 * (r["ct_ratio_vs_ref"] - 1))))
        if not isinstance(r.get("fpc_ratio_vs_ref"), (int, float)):
            continue
        lo, hi = r["fpc_ratio_lo_vs_ref"], r["fpc_ratio_hi_vs_ref"]
        for sfx, v in (("", r["fpc_ratio_vs_ref"]), ("-lo", lo), ("-hi", hi)):
            V[f"abl-fpc{sfx}-{k}-{lv}"] = f"{v:.2f}" if finite(v) else r"$\infty$"
        if k in ("table", "restarts", "gate"):
            n_rows += 1
            lvs.append(lv)
            n_within += lo <= 1 <= hi
    for k, (z, n, all_zero) in zero.items():
        V.update({f"abl-zero-{k}": str(int(z)), f"abl-n-{k}": str(int(n)),
                  f"abl-zero-{k}-levels": words([lv for lv in LEVELS if lv in all_zero]) or "no level"})
    # clear time without fast-clear restarts, over the levels with that ablation where ours clears at the
    # median (3-1 is left out: most policies of both arms never clear there): smallest and largest change in
    # percent, and the levels where the clear-time interval is above 1
    ct = [(lv, r) for (lv, arm), r in rows.items() if key.get(arm) == "restarts"
          and finite(r.get("ct_ratio_vs_ref")) and finite(rows[(lv, "ours")]["median_fpc"])]
    if ct:
        pct = [int(round(100 * (r["ct_ratio_vs_ref"] - 1))) for _, r in ct]
        sig = [lv for lv in LEVELS if any(l == lv and r["ct_ratio_lo_vs_ref"] > 1 for l, r in ct)]
        V.update({"abl-ctpct-restarts-min": str(min(pct)), "abl-ctpct-restarts-max": str(max(pct)),
                  "abl-ct-restarts-sig": ", ".join(sig) or "no level"})
    V.update({"abl-rows": str(n_rows), "abl-within": str(n_within),
              "abl-levels": ", ".join(lv for lv in LEVELS if lv in lvs)})
    return V


def probe80(S, V):
    rows = {(r["level"], r["train_frames_M"], r["arm"]): r for r in S
            if (r["run_set"], r["network"], r["sticky"]) == ("probe80", "pooled", 0.25)}
    lines, last = [], None
    for lv in LEVELS:
        marks = sorted({k[1] for k in rows if k[0] == lv})
        if not marks:
            continue
        if last:
            lines.append(r"\addlinespace[2pt]")
        last = lv
        for m in marks:
            o, b = rows.get((lv, m, "ours")), rows.get((lv, m, "slow-clear baseline"))
            c = []
            for r in (b, o):
                c += [num(r["median_clear_time_med"]), f'{r["mean_clear_share"]:.2f}', num(r["median_fpc"])] if r else ["--"] * 3
            n = f'{o["n_ours_vs_slow"]:.0f} vs.\\ {o["n_base_vs_slow"]:.0f}' if o and finite(o.get("n_ours_vs_slow")) else "--"
            lines.append(" & ".join([lv, f"{m:.0f}~M", n] + c + [cell(o, "slow") or "--"]) + r" \\")
    header = (r" & & & \multicolumn{3}{c}{Slow-clear baseline} & \multicolumn{3}{c}{Ours} & \\" "\n"
              r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}" "\n"
              "Level & Trained & $n$ & time & share & fpc & time & share & fpc & fpc ratio, ours / slow")
    write("probe80.tex", "@{}llr rrr rrr c@{}", header, lines)
    # numbers the text quotes: p80-ratio[-lo|-hi]-<level>-<M>, p80-share-<ours|slow>-<level>-<M>, p80-ct-<level>-<M>
    for (lv, m, arm), r in rows.items():
        a = {"ours": "ours", "slow-clear baseline": "slow", "fast-clear baseline": "fast"}[arm]
        V[f"p80-share-{a}-{lv}-{m:.0f}"] = f'{r["mean_clear_share"]:.2f}'
        if arm == "ours" and finite(r.get("fpc_ratio_vs_slow")) and r["fpc_ratio_vs_slow"] > 0:
            for k in ("", "_lo", "_hi"):
                V[f"p80-ratio{k.replace('_', '-')}-{lv}-{m:.0f}"] = f'{r[f"fpc_ratio{k}_vs_slow"]:.2f}'
            V[f"p80-n-{lv}-{m:.0f}"] = f'{r["n_ours_vs_slow"]:.0f}'
            if finite(r.get("ct_ratio_vs_slow")):
                V[f"p80-ctgain-{lv}-{m:.0f}"] = f'{100 * (1 - r["ct_ratio_vs_slow"]):.0f}'
    # p80-sharegap-<level>-<40|80>: mean clear share, slow-clear baseline minus ours, from the shares the table prints
    for (lv, m, arm), r in rows.items():
        b = rows.get((lv, m, "slow-clear baseline"))
        if arm == "ours" and b and m in (40, 80):
            V[f"p80-sharegap-{lv}-{m:.0f}"] = f'{round(b["mean_clear_share"], 2) - round(r["mean_clear_share"], 2):.2f}'
    # clear-time gain at 80 M over the levels other than 3-1: p80-ctgain-80-min/max, and p80-ctgain-80-big (levels
    # with a gain of at least 10 percent) with p80-ctgain-80-big-min (the smallest of those gains)
    gain = [int(V[f"p80-ctgain-{lv}-80"]) for lv in LEVELS if lv != "3-1" and f"p80-ctgain-{lv}-80" in V]
    if gain:
        big = [g for g in gain if g >= 10]
        V.update({"p80-ctgain-80-min": str(min(gain)), "p80-ctgain-80-max": str(max(gain)),
                  "p80-ctgain-80-big": str(len(big))})
        if big:
            V["p80-ctgain-80-big-min"] = str(min(big))
    # p80-ctgain-drop-min/max: by how many points the clear-time gain fell from 40 M to 80 M, over the same levels
    drop = [int(V[f"p80-ctgain-{lv}-40"]) - int(V[f"p80-ctgain-{lv}-80"]) for lv in LEVELS
            if lv != "3-1" and f"p80-ctgain-{lv}-40" in V and f"p80-ctgain-{lv}-80" in V]
    if drop:
        V.update({"p80-ctgain-drop-min": str(min(drop)), "p80-ctgain-drop-max": str(max(drop)), "p80-ctgain-drop-levels": str(len(drop))})
    # the count at 80 M: p80-levels, p80-ahead and p80-behind (interval below and above 1) with their lists, and
    # p80-level-list (the interval includes 1 and the median policy of ours clears)
    end = {lv: r for (lv, m, arm), r in rows.items() if m == 80 and arm == "ours"}
    has = lambda r: finite(r.get("fpc_ratio_hi_vs_slow")) or finite(r.get("fpc_ratio_lo_vs_slow"))  # noqa: E731
    ahead = [lv for lv in LEVELS if lv in end and has(end[lv]) and end[lv]["fpc_ratio_hi_vs_slow"] < 1]
    behind = [lv for lv in LEVELS if lv in end and has(end[lv]) and end[lv]["fpc_ratio_lo_vs_slow"] > 1]
    level = [lv for lv in LEVELS if lv in end and lv not in ahead + behind and finite(end[lv]["median_fpc"])]
    if end:
        V.update({"p80-levels": str(len(end)), "p80-ahead": str(len(ahead)), "p80-ahead-list": words(ahead) or "no level",
                  "p80-behind": str(len(behind)), "p80-behind-list": words(behind) or "no level",
                  "p80-level-list": words(level) or "no level"})
    # p80-low-list: the levels other than 3-1 where the mean clear share of ours at 80 M is at least 0.10 below the
    # baseline's, with the range of both shares there (p80-low-<ours|slow>-<min|max>)
    low = [lv for lv in LEVELS if lv != "3-1" and float(V.get(f"p80-sharegap-{lv}-80", 0)) >= 0.10]
    if low:
        V["p80-low-list"] = words(low)
        for a in ("ours", "slow"):
            sh = [V[f"p80-share-{a}-{lv}-80"] for lv in low]
            V[f"p80-low-{a}-min"], V[f"p80-low-{a}-max"] = min(sh), max(sh)
    lines = [HEAD.rstrip(), r"\makeatletter"] + [rf"\@namedef{{val@{k}}}{{{v}}}" for k, v in sorted(V.items())]
    (OUT / "numbers_appendix.tex").write_text("\n".join(lines + [r"\makeatother"]) + "\n")


def blank(S, V):
    """The three arms trained from a blank network, beside the same arm from the first pretrained network."""
    key = lambda r: (r["level"], r["arm"])  # noqa: E731
    sel = lambda rs, net: {key(r): r for r in S  # noqa: E731
                           if (r["run_set"], r["network"], r["train_frames_M"], r["sticky"]) == (rs, net, 40, 0.25)}
    pre, bl = sel("main", 0), sel("appendix-none", "pooled")
    arms = [("slow-clear baseline", "slow"), ("fast-clear baseline", "fast"), ("ours", "ours")]
    lines, last = [], None
    for lv in LEVELS:
        if (lv, "ours") not in bl:  # levels where the blank-network set has ours (one more level has a baseline only)
            continue
        if last:
            lines.append(r"\addlinespace[2pt]")
        last = lv
        for arm, tag in arms:
            b, p = bl.get((lv, arm)), pre.get((lv, arm))
            if b is None or p is None:
                continue
            n = f'{b["n_arm_vs_pre"]:.0f} vs.\\ {b["n_pre_vs_arm"]:.0f}'
            c = [x for r in (p, b) for x in (f'{r["mean_clear_share"]:.2f}', num(r["median_fpc"]))]
            lines.append(" & ".join([lv, arm.capitalize(), n] + c + [cell(b, "pre") or "--"]) + r" \\")
            V[f"np-share-{tag}-{lv}"] = f'{b["mean_clear_share"]:.2f}'
            if finite(b.get("fpc_ratio_vs_pre")) and b["fpc_ratio_vs_pre"] > 0:
                for k in ("", "_lo", "_hi"):
                    v = b[f"fpc_ratio{k}_vs_pre"]
                    V[f"np-ratio{k.replace('_', '-')}-{tag}-{lv}"] = f"{v:.2f}" if finite(v) else r"$\infty$"
    # np-levels (the levels of the table), and over them: np-ratio-<tag>-min/max and np-share-<tag>-min/max
    for _, tag in arms:
        for what in ("ratio", "share"):
            vals = [float(v) for k, v in V.items() if k.startswith(f"np-{what}-{tag}-") and v[0].isdigit()]
            if vals:
                V[f"np-{what}-{tag}-min"], V[f"np-{what}-{tag}-max"] = f"{min(vals):.2f}", f"{max(vals):.2f}"
    V["np-levels"] = words([lv for lv in LEVELS if f"np-share-ours-{lv}" in V])
    header = (r" & & & \multicolumn{2}{c}{Pretrained} & \multicolumn{2}{c}{Blank} & \\" "\n"
              r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
              "Level & Arm & $n$ & share & fpc & share & fpc & fpc ratio, blank / pretrained")
    write("blank.tex", "@{}llr rr rr c@{}", header, lines)
    return V


def controls(V):
    """Numbers for the control without training on the level: the pretrained networks tested as they are
    (zs-pairs network-level pairs, zs-episodes test episodes at 25% sticky actions, zs-clears clears)."""
    P = [r for r in read_csv(TABLES / "policies.csv")
         if (r["arm"], r["run_set"], r["train_frames_M"], r["sticky"]) == ("pretrained network alone", "main", 0, 0.25)]
    if P:
        assert min(r["episodes"] for r in P) == 100, "a zero-shot test has fewer than 100 episodes"
        V["zs-pairs"] = str(len(P))
        V["zs-levels"] = str(len({r["level"] for r in P}))
        V["zs-episodes"] = f'{sum(r["episodes"] for r in P):,.0f}'
        V["zs-clears"] = f'{sum(r["clears"] for r in P):.0f}'
    return V


def no_search(S, V):
    """The control without a search (PPO alone from the first pretrained network), beside the slow-clear baseline
    and ours from the same network, at 25% sticky actions after 40 M frames. Macros: ns-fpc-<level> and
    ns-fpc-slow-<level> (median fpc of the control and of the baseline); ns-policies and ns-levels;
    ns-clear-levels (levels where every policy cleared), ns-ctpct-min/max (its median clear time above ours'
    there, percent), and ns-fpcpct-min/max (the same for its median fpc); ns-fail-levels (the other levels), ns-fail-policies, ns-fail-zero (those that cleared no
    test episode), and ns-fail-share-max (the largest mean clear share there, percent)."""
    sel = lambda arm: {r["level"]: r for r in S  # noqa: E731
                       if (r["arm"], r["run_set"], r["network"], r["train_frames_M"], r["sticky"])
                       == (arm, "main", 0, 40, 0.25)}
    ns, ours, slow = sel("PPO without a search"), sel("ours"), sel("slow-clear baseline")
    lines, clear, fail, pct, fpct = [], [], [], [], []
    for lv in LEVELS:
        if lv not in ns:
            continue
        r, o = ns[lv], ours[lv]
        assert r["episodes_min"] == 100, "a no-search test has fewer than 100 episodes"
        n, zero = int(r["n_policies"]), int(r["n_policies_no_clear"])
        ct = r["median_clear_time_med"]
        lines.append(" & ".join([lv, f"{n - zero} of {n}", f'{r["mean_clear_share"]:.2f}', num(ct), num(r["median_fpc"]),
                                 num(slow[lv]["median_fpc"]), f'{o["mean_clear_share"]:.2f}',
                                 num(o["median_clear_time_med"]), num(o["median_fpc"])]) + r" \\")
        V[f"ns-fpc-{lv}"], V[f"ns-fpc-slow-{lv}"] = num(r["median_fpc"]), num(slow[lv]["median_fpc"])
        if zero == 0:
            clear.append(lv)
            pct.append(100 * (ct / o["median_clear_time_med"] - 1))
            fpct.append(100 * (r["median_fpc"] / o["median_fpc"] - 1))
        else:
            fail.append(lv)
    if lines:
        V.update({"ns-policies": str(sum(int(ns[lv]["n_policies"]) for lv in ns)), "ns-levels": str(len(ns)),
                  "ns-clear-levels": words(clear), "ns-ctpct-min": f"{min(pct):.0f}", "ns-ctpct-max": f"{max(pct):.0f}",
                  "ns-fpcpct-min": f"{min(fpct):.0f}", "ns-fpcpct-max": f"{max(fpct):.0f}",
                  "ns-fail-levels": words(fail),
                  "ns-fail-policies": str(sum(int(ns[lv]["n_policies"]) for lv in fail)),
                  "ns-fail-zero": str(sum(int(ns[lv]["n_policies_no_clear"]) for lv in fail)),
                  "ns-fail-share-max": f'{100 * max(ns[lv]["mean_clear_share"] for lv in fail):.0f}'})
    header = (r" & \multicolumn{4}{c}{PPO without a search} & Slow-clear & \multicolumn{3}{c}{Ours} \\" "\n"
              r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}\cmidrule(lr){7-9}" "\n"
              "Level & policies that cleared & share & time & fpc & fpc & share & time & fpc")
    write("nosearch.tex", "@{}lc rrr r rrr@{}", header, lines)
    return V


def search_lengths(S, V):
    """Clear length (frames) of the searches' records, median and range over a level's searches: ours at its first
    clear, at 10 M and 100 M frames, and the plain search at 200 M frames. Macros: srch-10m-levels (levels
    with a 10 M record), srch-10m-shorter and srch-first-shorter (levels where that median is below the plain
    search's), srch-first-overlap and srch-10m-overlap (levels where the range overlaps the plain search's), and
    srch-<10m|100m>-pct-<min|max> (how much shorter that median is than the plain search's, percent, over
    levels). On the TAS levels, tas-* compare the 100 M median with the TAS, and tas-pol-* compare the main
    table's clear time of ours (median over policies, 40 M frames, 25% sticky actions) with the TAS."""
    cols = [("search", "best_trace_first.json"), ("search", "best_trace_10M.json"), ("search", "best_trace_100M.json"),
            ("search_plain", "best_trace.json")]
    # In-level frames of the TAS (TASVideos movie 2091M) on the levels whose start state is cut from it. Measured
    # from the movie, which is not in the repository. The movie is a full-game run.
    tas = {"1-2": 1508, "2-1": 1693, "2-2": 1468}
    lines, last, got = [], None, {}
    for lv in LEVELS:
        cells = []
        for i, (d, f) in enumerate(cols):
            g = [json.loads(p.read_text())["goal"] for p in sorted((RESULTS / d / lv).glob(f"s*/{f}"))]
            if g:
                got[(lv, i)] = (statistics.median(g), min(g), max(g))
                cells.append(f"{num(got[(lv, i)][0])} ({num(min(g))}--{num(max(g))})")
            else:
                cells.append("--")
        if all(c == "--" for c in cells):
            continue
        last = spaced(lines, lv, last)
        lines.append(" & ".join([lv] + cells + [num(tas[lv]) if lv in tas else "--"]) + r" \\")
    header = (r" & \multicolumn{3}{c}{Ours} & Plain & \\" "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}" "\n"
              r"Level & first clear & 10~M & 100~M & 200~M & TAS")
    write("search.tex", "@{}l cccc r@{}", header, lines)
    # per-level medians for the website's charts: srch-ours-<level> (100 M), srch-plain-<level>, tas-frames-<level>
    for lv in LEVELS:
        for i, tag in ((2, "ours"), (3, "plain")):
            if (lv, i) in got:
                V[f"srch-{tag}-{lv}"] = f"{got[(lv, i)][0]:g}"
        if lv in tas and (lv, 2) in got:
            V[f"tas-frames-{lv}"] = str(tas[lv])
    if lines:
        lvs = [lv for lv in LEVELS if (lv, 3) in got]
        ten = [lv for lv in lvs if (lv, 1) in got]
        shorter = lambda i, ls: sum(got[(lv, i)][0] < got[(lv, 3)][0] for lv in ls if (lv, i) in got)  # noqa: E731
        overlap = lambda i: [lv for lv in lvs if (lv, i) in got  # noqa: E731
                             and got[(lv, i)][1] <= got[(lv, 3)][2] and got[(lv, 3)][1] <= got[(lv, i)][2]]
        V.update({"srch-10m-levels": str(len(ten)), "srch-10m-shorter": str(shorter(1, ten)),
                  "srch-first-shorter": str(shorter(0, lvs)), "srch-first-overlap": words(overlap(0)) or "no level",
                  "srch-10m-overlap": words(overlap(1)) or "no level"})
        for i, tag in ((1, "10m"), (2, "100m")):
            gain = [int(round(100 * (1 - got[(lv, i)][0] / got[(lv, 3)][0]))) for lv in lvs if (lv, i) in got]
            if gain:
                V.update({f"srch-{tag}-pct-min": str(min(gain)), f"srch-{tag}-pct-max": str(max(gain))})
        pct = {lv: 100 * (got[(lv, 2)][0] / t - 1) for lv, t in tas.items() if (lv, 2) in got}  # median at 100 M vs. TAS
        if pct:
            below, above = [lv for lv in pct if pct[lv] < 0], [lv for lv in pct if pct[lv] >= 0]
            V.update({"tas-levels": words(list(pct)), "tas-count": str(len(pct)),
                      "tas-within-pct": str(math.ceil(max(abs(v) for v in pct.values()))),
                      "tas-below-levels": words(below) or "no level", "tas-above-levels": words(above) or "no level"})
            if below:
                V["tas-below-pct-max"] = f"{max(-pct[lv] for lv in below):.1f}"
            if above:
                V["tas-above-pct-max"] = f"{max(pct[lv] for lv in above):.1f}"
        ours = {r["level"]: r["median_clear_time_med"] for r in S if (r["run_set"], r["network"], r["train_frames_M"],
                r["sticky"], r["arm"]) == ("main", "pooled", 40, 0.25, "ours")}
        pct = {lv: 100 * (ours[lv] / t - 1) for lv, t in tas.items() if finite(ours.get(lv))}  # policies vs. TAS
        if pct:
            below, above = [lv for lv in pct if pct[lv] < 0], [lv for lv in pct if pct[lv] >= 0]
            V.update({"tas-pol-within-pct": str(math.ceil(max(abs(v) for v in pct.values()))),
                      "tas-pol-below-levels": words(below) or "no level", "tas-pol-above-levels": words(above) or "no level"})
            if below:
                V["tas-pol-below-pct-max"] = f"{max(-pct[lv] for lv in below):.0f}"
            if above:
                V["tas-pol-above-pct-max"] = f"{max(pct[lv] for lv in above):.0f}"
        slow = {r["level"]: r["median_clear_time_med"] for r in S if (r["run_set"], r["network"], r["train_frames_M"],
                r["sticky"], r["arm"]) == ("main", "pooled", 40, 0.25, "slow-clear baseline")}
        pct = [100 * (slow[lv] / t - 1) for lv, t in tas.items() if finite(slow.get(lv))]  # baseline policies vs. TAS
        if pct:
            V.update({"tas-slow-pct-min": f"{min(pct):.0f}", "tas-slow-pct-max": f"{max(pct):.0f}"})
        # the slow-clear baseline's clear time against the median length of its demonstrations (percent shorter),
        # over the slow-own-levels levels where its median policy clears (all ten, 3-1 included)
        own = [100 * (1 - slow[lv] / got[(lv, 3)][0]) for lv in lvs if finite(slow.get(lv))]
        if own:
            V.update({"slow-own-pct-min": f"{min(own):.0f}", "slow-own-pct-max": f"{max(own):.0f}",
                      "slow-own-levels": str(len(own))})
        # fast-within-pct: the largest gap between the clear times of ours and of the fast-clear baseline, over
        # the levels other than 3-1 (percent, rounded up)
        fast = {r["level"]: r["median_clear_time_med"] for r in S if (r["run_set"], r["network"], r["train_frames_M"],
                r["sticky"], r["arm"]) == ("main", "pooled", 40, 0.25, "fast-clear baseline")}
        gap = [abs(100 * (ours[lv] / fast[lv] - 1)) for lv in lvs
               if lv != "3-1" and finite(ours.get(lv)) and finite(fast.get(lv))]
        if gap:
            V["fast-within-pct"] = str(math.ceil(max(gap)))
        # Level 1-1 in the units of SpeedrunBench (the traces' sb_score, lower door): sb-search-min/max (our searches
        # at 100 M frames), sb-plain-min/max (the plain searches), and sb-pol-ours (the main table's clear time
        # of ours). A clear's score is its length plus a term that only falls as the in-game timer runs down, so
        # the policies' score is exact when that term is the same for a shorter and a longer search clear.
        sb = lambda d, f: sorted((t["goal"], t["sb_score"]) for t in  # noqa: E731
                                 (json.loads(p.read_text()) for p in (RESULTS / d / "1-1").glob(f"s*/{f}"))
                                 if t.get("sb_score"))
        mine, plain = sb("search", "best_trace*.json"), sb("search_plain", "best_trace.json")
        final = sb("search", "best_trace_100M.json")
        if final and plain:
            V.update({"sb-search-min": num(min(v for _, v in final)), "sb-search-max": num(max(v for _, v in final)),
                      "sb-plain-min": num(min(v for _, v in plain)), "sb-plain-max": num(max(v for _, v in plain))})
            lo = [v - g for g, v in mine if g <= ours.get("1-1", 0)]  # sorted by length: the last is the nearest
            hi = [v - g for g, v in mine if g >= ours.get("1-1", math.inf)]
            if lo and hi and lo[-1] == hi[0]:
                V["sb-pol-ours"] = num(ours["1-1"] + lo[-1])
    return V


def searchboot(S, V):
    """The main ratios' intervals with whole searches resampled, against the paper's intervals (policies
    resampled). sb-changed: the levels where the call (below 1, above 1, includes 1) differs, or 'no level'.
    sbw-*: the ratio whose interval widens the most (level, baseline, and both intervals)."""
    rows = {r["level"]: r for r in S
            if (r["run_set"], r["network"], r["train_frames_M"], r["sticky"], r["arm"]) == ("main", "pooled", 40, 0.25, "ours")}
    call = lambda lo, hi: "below" if hi < 1 else ("above" if lo > 1 else "includes")  # noqa: E731
    changed, widest = [], None
    for lv in LEVELS:
        r = rows.get(lv)
        for tag in ("slow", "fast") if r else ():
            lo, hi, ls, hs = (r.get(k) for k in (f"fpc_ratio_lo_vs_{tag}", f"fpc_ratio_hi_vs_{tag}",
                                                 f"fpc_ratio_lo_search_vs_{tag}", f"fpc_ratio_hi_search_vs_{tag}"))
            if not all(finite(x) for x in (lo, hi, ls, hs)):
                continue
            if call(lo, hi) != call(ls, hs):
                changed.append(f"{lv} (against the {tag}-clear baseline)")
            grow = (hs - ls) - (hi - lo)
            if widest is None or grow > widest[0]:
                widest = (grow, lv, tag, lo, hi, ls, hs)
    V["sb-changed"] = ", ".join(changed) or "no level"
    if widest:
        _, lv, tag, lo, hi, ls, hs = widest
        V.update({"sbw-level": lv, "sbw-base": f"{tag}-clear", "sbw-lo": f"{lo:.2f}", "sbw-hi": f"{hi:.2f}",
                  "sbw-slo": f"{ls:.2f}", "sbw-shi": f"{hs:.2f}"})
    return V


def recipes(S, V):
    """Ours against the slow-clear baseline from the other pretrained networks (RECIPES; five policies against
    five). rc-nets: the networks; rc-below-list: the levels where the fpc ratio's interval is below 1 with every
    network run there; rc-incl-count and rc-incl-list: the levels where it includes 1 with every network run
    there; rc-mixed-list: any other level."""
    rows = {(r["run_set"], r["level"]): r for r in S
            if (r["network"], r["train_frames_M"], r["sticky"], r["arm"]) == ("pooled", 40, 0.25, "ours")}
    below, incl, mixed = [], [], []
    for lv in LEVELS:
        got = [(r["fpc_ratio_lo_vs_slow"], r["fpc_ratio_hi_vs_slow"]) for rs, _ in RECIPES
               if (r := rows.get((rs, lv))) and finite(r.get("fpc_ratio_vs_slow")) and r["fpc_ratio_vs_slow"] > 0]
        if got:
            (below if all(hi < 1 for _, hi in got) else incl if all(lo <= 1 <= hi for lo, hi in got) else mixed).append(lv)
    V.update({"rc-nets": str(len(RECIPES)), "rc-below-list": words(below) or "no level",
              "rc-incl-count": str(len(incl)), "rc-incl-list": words(incl) or "no level",
              "rc-mixed-list": words(mixed) or "no level"})
    return V


def main():
    S = read_csv(TABLES / "summary.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    probe80(S, search_lengths(S, no_search(S, controls(recipes(S, searchboot(S, blank(S, ablations(S))))))))


if __name__ == "__main__":
    main()

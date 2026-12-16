"""Collect every per-policy noise test into one table, and summarize it per level, arm, and condition.

Run from the repo root (after unpacking the stored results, or after your own scripts/test.sh runs):
    uv run --extra plots python analysis/collect.py

Reads results/test/<level>/<arm>/<run>/sticky-p<p>.json (layout in README.md).
Writes analysis/tables/policies.csv, analysis/tables/summary.csv, and analysis/tables/pooled.csv.

policies.csv: one row per policy x sticky probability x checkpoint.
  fpc = all frames played / clears (inf if no clear); median_clear_time = median frames of cleared episodes;
  best_clear_time = frames of the shortest cleared episode;
  median_death_frame = median frames of failed episodes (deaths and time-outs).

summary.csv: one row per run set x level x arm x sticky x train_frames_M x network (pooled, 0, 1):
  n_policies, episodes_min (fewest test episodes of any policy in the group: 30 or 100), n_policies_no_clear,
  median_fpc (median over policies) with its 95% interval (seeds and episodes resampled; boot.py),
  mean_clear_share, median_clear_time_med (median over policies of the per-policy median clear time; policies
  with no clear left out), and for "ours" rows, against each baseline present: the ratio of median fpc
  ours / baseline with its 95% interval (two independent bootstraps, seeds then episodes), and the ratio of
  median clear times with a 95% interval (seeds resampled, per-policy medians fixed). Rows of an ablation carry
  the same ratios against its reference arm (common.REFERENCE) in the *_vs_ref columns. For the final policies
  of the main runs, fpc_ratio_lo_search/hi_search give the fpc ratio's interval with whole searches
  resampled first (boot.boot_search), as a check on the policies of an arm sharing three or five searches.
run_set is "main" for the 40 M runs of the two pretrained networks (net0, net1) and their checkpoints,
"probe80" for the 80 M training-length probe (runs named ...-80M), so the probe's 20 M and 40 M checkpoints do
not mix with the main runs, and "appendix-<net>" for the appendix networks (lo0, lo1, nn0, ...; one network
each, so only the pooled scope).

pooled.csv: ratios pooled over levels (main runs, 40 M, 25% sticky, networks pooled): the geometric mean over
levels of the per-level ratio of median fpc, with an interval from the same per-level bootstrap draws as the
summary's ratios (levels independent). Ours over the fast-clear baseline on every level but 3-1, and each
ablation over its reference arm on the levels of the ablations (left out while any of those levels has no runs).
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boot import B, PCT, boot_group, boot_policy, boot_search, interval, ratio_interval, rng_for  # noqa: E402
from common import (ABLATION_LEVELS, ARM, BASELINES, LEVELS, MAIN_NETS, REFERENCE, RESULTS, SPLIT, TABLES,  # noqa: E402
                    need_results, parse_run, search_seed)

POOLED = [("ours", "fast-clear baseline", [lv for lv in LEVELS if lv != "3-1"])] + [
    (a, ref, ABLATION_LEVELS) for a, ref in REFERENCE.items()]
RATIO_KEYS = ("fpc_ratio", "fpc_ratio_lo", "fpc_ratio_hi", "ct_ratio", "ct_ratio_lo", "ct_ratio_hi")

COND = re.compile(r"^sticky-p([0-9.]+)\.json$")


def load():
    """Episodes of every (policy, checkpoint, sticky) under results/test: list of records."""
    recs, notes = [], []
    root = RESULTS / "test"
    if not root.is_dir():
        sys.exit(f"{root} not found: unpack the stored results or run scripts/test.sh first")
    for level in LEVELS:
        for armdir in sorted((root / level).glob("*")):
            if armdir.name not in ARM:
                notes.append(f"unknown arm folder skipped: {armdir}")
                continue
            for rd in sorted(armdir.iterdir()):
                p = parse_run(rd.name)
                if p is None:
                    notes.append(f"unknown run folder skipped: {rd}")
                    continue
                net, seed, total, train = p
                if net in MAIN_NETS:
                    run_set = "probe80" if total == 80 else "main"
                else:
                    run_set = f"appendix-{net}" + ("-80M" if total == 80 else "")
                for f in sorted(rd.glob("sticky-p*.json")):
                    E = json.loads(f.read_text())["episodes"]
                    recs.append(dict(name=f"{level}/{armdir.name}/{rd.name}", level=level, arm=ARM[armdir.name],
                                     net=net, network=MAIN_NETS.get(net, net), seed=seed, train=train,
                                     run_set=run_set, sticky=float(COND.match(f.name).group(1)),
                                     fr=np.array([e["frames"] for e in E], float),
                                     cl=np.array([e["cleared"] for e in E], float),
                                     goal=np.array([e["goal"] if e["cleared"] else np.nan for e in E], float)))
    return recs, notes


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def fmt(v, nd=1):
    if v is None:
        return ""
    if isinstance(v, float):
        if np.isnan(v):
            return ""
        if np.isinf(v):
            return "inf"
        return f"{v:.{nd}f}"
    return v


def main():
    need_results("test")
    recs, notes = load()
    TABLES.mkdir(parents=True, exist_ok=True)
    order = list(ARM.values())
    rows = []
    for r in sorted(recs, key=lambda r: (LEVELS.index(r["level"]), order.index(r["arm"]), r["run_set"],
                                         str(r["network"]), r["seed"], r["train"], r["sticky"])):
        fr, cl, goal = r["fr"], r["cl"], r["goal"]
        n, k = len(fr), int(cl.sum())
        r["fpc"] = float(fr.sum() / k) if k else float("inf")
        r["ct"] = med(goal)
        rows.append(dict(
            level=r["level"], split=SPLIT[r["level"]], arm=r["arm"], network=r["network"], seed=r["seed"],
            train_frames_M=r["train"], run_set=r["run_set"], sticky=r["sticky"], episodes=n, clears=k,
            total_frames=int(fr.sum()), fpc=fmt(r["fpc"]), clear_share=fmt(k / n, 3),
            median_clear_time=fmt(r["ct"]), mean_clear_time=fmt(float(goal[cl > 0].mean()) if k else None),
            best_clear_time=fmt(float(goal[cl > 0].min()) if k else None),
            median_death_frame=fmt(med(fr[cl == 0])),
            mean_death_frame=fmt(float(fr[cl == 0].mean()) if k < n else None), policy=r["name"]))
    with open(TABLES / "policies.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # summary
    G = collections.defaultdict(list)
    for r in recs:
        scopes = ("pooled", 0, 1) if r["run_set"] in ("main", "probe80") else ("pooled",)
        for scope in scopes:
            if scope == "pooled" or scope == r["network"]:
                G[(r["run_set"], r["level"], r["arm"], r["sticky"], r["train"], scope)].append(r)
    def sub_boot(rs, key):
        """(median fpc draws, median clear time draws) of a list of policies; `key` seeds the random streams."""
        P = np.stack([boot_policy(r["fr"], r["cl"], (r["name"], r["train"], r["sticky"])) for r in rs])
        C = np.array([[r["ct"]] for r in rs])
        return boot_group(P, ("fpc",) + key), boot_group(C, ("ct",) + key, stat=np.nanmedian)

    boots = {}  # group -> (median fpc draws, median clear time draws)
    draws = {}  # (ga, gb) -> fpc draws of both sides and their medians, as ratio() compared them
    for g, rs in G.items():
        rs.sort(key=lambda r: (str(r["network"]), r["seed"]))
        boots[g] = sub_boot(rs, g)
    def ratio(ga, gb, tag, matched=True):
        """Ratio of group ga's medians to group gb's, with intervals: (values, policies of ga, policies of gb).

        The two groups are compared on the pretrained networks that both have. When one group lacks a
        network, a pooled ratio would otherwise set policies from two networks against policies from one. Both
        sides' policy counts are written next to the ratio. With matched=False the groups are compared whole
        (for runs from a blank network against runs from a pretrained one).
        """
        ra, rb = G[ga], G.get(gb, [])
        common = {r["network"] for r in ra} & {r["network"] for r in rb}
        if not rb or (matched and not common):
            return {}, "", ""
        sa = [r for r in ra if not matched or r["network"] in common]
        sb = [r for r in rb if not matched or r["network"] in common]
        if len(sa) == len(ra) and len(sb) == len(rb):
            ba, bb = boots[ga], boots[gb]
        else:
            ba, bb = (sub_boot(x, k + ("matched", tag)) for x, k in ((sa, ga), (sb, gb)))
        ma, mb = (float(np.median([r["fpc"] for r in x])) for x in (sa, sb))
        draws[(ga, gb)] = (ba[0], bb[0], ma, mb)
        vals = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            vals["fpc_ratio"] = ma / mb
        vals["fpc_ratio_lo"], vals["fpc_ratio_hi"] = ratio_interval(ba[0], bb[0])
        vals["ct_ratio"] = med([r["ct"] for r in sa]) / med([r["ct"] for r in sb])
        vals["ct_ratio_lo"], vals["ct_ratio_hi"] = ratio_interval(ba[1], bb[1])
        return vals, len(sa), len(sb)

    def search_interval(ga, gb, tag):
        """95% interval of the fpc ratio ga / gb with whole searches resampled (boot.boot_search), on the networks
        both groups have. The fast-clear baseline learned from the same searches as ours, so the two are given
        the same drawn searches; the slow-clear baseline's searches are separate and drawn independently."""
        ra, rb = G[ga], G.get(gb, [])
        common = {r["network"] for r in ra} & {r["network"] for r in rb}
        if not common:
            return None, None
        level, k = ga[1], (3 if SPLIT[ga[1]] == "development" else 5)
        lab = [rng_for("srchlab", level, ga[3], tag, i).integers(0, k, (B, k)) for i in (0, 1)]
        side = []
        for i, (rs, g) in enumerate(((ra, ga), (rb, gb))):
            pols = [(search_seed(level, r["seed"]), boot_policy(r["fr"], r["cl"], (r["name"], r["train"], r["sticky"])))
                    for r in rs if r["network"] in common]
            side.append(boot_search(pols, lab[0] if tag == "fast" else lab[i], g + (tag,)))
        return ratio_interval(*side)

    out = []
    for g in sorted(G, key=lambda g: (g[0], LEVELS.index(g[1]), g[4], g[3], str(g[5]), order.index(g[2]))):
        run_set, level, arm, sticky, train, scope = g
        rs = G[g]
        mf = float(np.median([r["fpc"] for r in rs]))
        lo, hi = interval(boots[g][0])
        row = dict(run_set=run_set, level=level, split=SPLIT[level], arm=arm, sticky=sticky, train_frames_M=train,
                   network=scope, n_policies=len(rs), episodes_min=min(len(r["fr"]) for r in rs),
                   median_fpc=fmt(mf), median_fpc_lo=fmt(lo), median_fpc_hi=fmt(hi),
                   mean_clear_share=fmt(float(np.mean([r["cl"].mean() for r in rs])), 3),
                   n_policies_no_clear=sum(r["cl"].sum() == 0 for r in rs),
                   median_clear_time_med=fmt(med([r["ct"] for r in rs])))
        for base in BASELINES:  # ours over each baseline, on the row of ours
            tag = "slow" if base.startswith("slow") else "fast"
            vals, n_o, n_b = ratio(g, (run_set, level, base, sticky, train, scope), tag) if arm == "ours" else ({}, "", "")
            row[f"n_ours_vs_{tag}"], row[f"n_base_vs_{tag}"] = n_o, n_b
            for k in RATIO_KEYS:
                row[f"{k}_vs_{tag}"] = fmt(vals.get(k), 3)
            # the same ratio's interval with whole searches resampled (final policies of the main runs)
            lo_s, hi_s = (search_interval(g, (run_set, level, base, sticky, train, scope), tag)
                          if vals and (run_set, train, scope) == ("main", 40, "pooled") else (None, None))
            row[f"fpc_ratio_lo_search_vs_{tag}"], row[f"fpc_ratio_hi_search_vs_{tag}"] = fmt(lo_s, 3), fmt(hi_s, 3)
        # an ablation over its reference arm, on the row of the ablation
        ref = REFERENCE.get(arm)
        vals, n_a, n_o = (ratio(g, (run_set, level, ref, sticky, train, scope), "ours" if ref == "ours" else "ref")
                          if ref else ({}, "", ""))
        row["n_arm_vs_ref"], row["n_ref_vs_arm"] = n_a, n_o
        for k in RATIO_KEYS:
            row[f"{k}_vs_ref"] = fmt(vals.get(k), 3)
        # a blank-network arm over the same arm from the first pretrained network, on the row of the blank arm
        vals, n_a, n_p = (ratio(g, ("main", level, arm, sticky, train, 0), "pre", matched=False)
                          if run_set == "appendix-none" else ({}, "", ""))
        row["n_arm_vs_pre"], row["n_pre_vs_arm"] = n_a, n_p
        for k in RATIO_KEYS:
            row[f"{k}_vs_pre"] = fmt(vals.get(k), 3)
        out.append(row)
    with open(TABLES / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    pooled = []
    for a, b, lvs in POOLED:
        if any((("main", lv, a, 0.25, 40, "pooled"), ("main", lv, b, 0.25, 40, "pooled")) not in draws for lv in lvs):
            continue
        logs, pts = [], []
        for lv in lvs:
            da, db, ma, mb = draws[(("main", lv, a, 0.25, 40, "pooled"), ("main", lv, b, 0.25, 40, "pooled"))]
            with np.errstate(invalid="ignore", divide="ignore"):
                rb = da / db
            logs.append(np.log(np.where(np.isnan(rb), np.inf, rb)))
            pts.append(np.log(ma / mb))
        lo, hi = interval(np.exp(np.mean(logs, axis=0)))
        pooled.append(dict(arm=a, over=b, n_levels=len(lvs), levels=" ".join(lvs),
                           fpc_ratio=fmt(float(np.exp(np.mean(pts))), 4), fpc_ratio_lo=fmt(lo, 4), fpc_ratio_hi=fmt(hi, 4)))
    with open(TABLES / "pooled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pooled[0]))
        w.writeheader()
        w.writerows(pooled)

    for n in notes:
        print("note:", n)
    print(f"{len(rows)} policy rows -> {TABLES / 'policies.csv'}")
    print(f"{len(out)} summary rows -> {TABLES / 'summary.csv'}")
    for r in pooled:
        print(f"pooled {r['arm']} / {r['over']} over {r['n_levels']} levels: {r['fpc_ratio']} "
              f"({r['fpc_ratio_lo']} to {r['fpc_ratio_hi']})")
    # regression check: main runs, 40 M, 25% sticky, pooled, ours vs slow-clear baseline
    print(f"check (40 M, sticky 0.25, pooled): level, n ours/base, fpc ratio vs slow-clear baseline, {PCT} interval")
    for r in out:
        if (r["run_set"], r["train_frames_M"], r["sticky"], r["network"], r["arm"]) == ("main", 40, 0.25, "pooled", "ours"):
            print(f"  {r['level']}  {r['n_ours_vs_slow']}/{r['n_base_vs_slow']}  {r['fpc_ratio_vs_slow']}  "
                  f"({r['fpc_ratio_lo_vs_slow']} to {r['fpc_ratio_hi_vs_slow']})")


if __name__ == "__main__":
    main()

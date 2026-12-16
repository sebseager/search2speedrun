"""Read the analysis tables and the per-episode test files. Standard library only; paths relative to the repo root.

The per-policy and pooled numbers come from analysis/tables (policies.csv, summary.csv), the same tables the paper
uses. The per-episode files in results/test are read only where the site needs single attempts: clips, races.
"""
import csv
import hashlib
import importlib.util
import json
import math
import re

import config as C


def _common():
    spec = importlib.util.spec_from_file_location("analysis_common", C.ANALYSIS / "common.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


COMMON = _common()
LABEL_TO_KEY = {COMMON.ARM[d]: k for d, k in C.ARM_DIRS.items()}   # "slow-clear baseline" -> "slow"
KEY_TO_DIR = {k: d for d, k in C.ARM_DIRS.items()}


def ci_percent():
    """The level of every reported interval, in percent: `CI` in analysis/boot.py, read as text because that
    module needs numpy."""
    m = re.search(r"^CI = (0\.\d+)", (C.ANALYSIS / "boot.py").read_text(), re.M)
    return round(100 * float(m.group(1)))


def num(v):
    if v in ("", None):
        return None
    try:
        return float(v)
    except ValueError:
        return v


def split(level):
    return COMMON.SPLIT.get(level, "")


def order_levels(levels):
    known = [lv for lv in COMMON.LEVELS if lv in levels]
    return known + sorted(lv for lv in levels if lv not in known)


def _rows(name):
    with open(C.TABLES / name, newline="") as f:
        return list(csv.DictReader(f))


def read_summary():
    """Pooled rows of the shown run set: (level, arm key, sticky) -> dict of numbers."""
    out = {}
    for r in _rows("summary.csv"):
        if (r["run_set"], int(float(r["train_frames_M"]))) != C.SHOW or r["network"] != "pooled":
            continue
        k = LABEL_TO_KEY.get(r["arm"])
        if k is None:
            continue
        out[(r["level"], k, float(r["sticky"]))] = {key: num(v) for key, v in r.items()
                                                    if key not in ("run_set", "level", "split", "arm", "network")}
    return out


def read_policies():
    """Per-policy rows of the shown run set and the two main networks: (level, arm key, sticky) -> rows."""
    out = {}
    for r in _rows("policies.csv"):
        if (r["run_set"], int(float(r["train_frames_M"]))) != C.SHOW or r["network"] not in ("0", "1"):
            continue
        k = LABEL_TO_KEY.get(r["arm"])
        if k is None:
            continue
        row = {key: num(v) for key, v in r.items()}
        row["policy"] = r["policy"]
        out.setdefault((r["level"], k, float(r["sticky"])), []).append(row)
    for v in out.values():
        v.sort(key=lambda r: r["policy"])
    return out


def read_failures():
    """failures.csv: level -> arm key -> (policies, episodes, {x bin: failed episodes})."""
    out = {}
    f = C.TABLES / "failures.csv"
    if not f.exists():
        return out
    for r in _rows("failures.csv"):
        k = LABEL_TO_KEY.get(r["arm"])
        if k is None:
            continue
        d = out.setdefault(r["level"], {}).setdefault(k, {"policies": int(r["policies"]),
                                                           "episodes": int(r["episodes"]), "bins": {}})
        d["bins"][int(r["x_bin"])] = int(r["failed"])
    return out


def read_tape_noise():
    """tape_noise.csv: every search's fastest clear, its noise-free length, and its replays under the main noise.
    Returns {"goal": {level: median noise-free frames over the level's searches}, "searches", "clears",
    "episodes"}, the numbers the paper uses for "the search's noise-free time" and the open-loop tape test."""
    import statistics
    f = C.TABLES / "tape_noise.csv"
    if not f.exists():
        return {}
    rows = _rows("tape_noise.csv")
    by = {}
    for r in rows:
        by.setdefault(r["level"], []).append(float(r["clear_frames_no_noise"]))
    return {"goal": {lv: statistics.median(v) for lv, v in by.items()}, "searches": len(rows),
            "clears": sum(int(r["clears"]) for r in rows), "episodes": sum(int(r["episodes"]) for r in rows)}


def read_zero_shot():
    """policies.csv: the pretrained networks tested with no training on the level (the paper's control), at the
    main noise. Returns {"pairs": network-level pairs, "levels", "episodes", "clears"}, or {} if not stored."""
    rows = [r for r in _rows("policies.csv")
            if r["arm"] == "pretrained network alone" and r["run_set"] == "main"
            and float(r["train_frames_M"]) == 0 and float(r["sticky"]) == 0.25]
    if not rows:
        return {}
    return {"pairs": len(rows), "levels": len({r["level"] for r in rows}),
            "episodes": sum(int(float(r["episodes"])) for r in rows), "clears": sum(int(float(r["clears"])) for r in rows)}


def read_no_search():
    """summary.csv: PPO without a search (the paper's second control) beside ours from the same pretrained
    network, at the main noise and length. Returns {"clear": levels that every policy cleared, "pct": (lowest,
    highest) percent by which its median clear time exceeds ours' there, "fail": the other levels, "fail_n":
    policies there, "fail_zero": those that cleared no test episode}, or {} if not stored."""
    def sel(arm):
        return {r["level"]: r for r in _rows("summary.csv")
                if r["arm"] == arm and r["run_set"] == "main" and r["network"] == "0"
                and float(r["train_frames_M"]) == 40 and float(r["sticky"]) == 0.25}
    ns, ours = sel("PPO without a search"), sel("ours")
    if not ns:
        return {}
    clear = [lv for lv in ns if int(ns[lv]["n_policies_no_clear"]) == 0]
    fail = [lv for lv in ns if lv not in clear]
    pct = [100 * (float(ns[lv]["median_clear_time_med"]) / float(ours[lv]["median_clear_time_med"]) - 1) for lv in clear]
    return {"clear": clear, "pct": (min(pct), max(pct)), "fail": fail,
            "fail_n": sum(int(ns[lv]["n_policies"]) for lv in fail),
            "fail_zero": sum(int(ns[lv]["n_policies_no_clear"]) for lv in fail)}


def read_paper_numbers():
    """The numbers the paper's text quotes, as written by the analysis into paper/tables/numbers*.tex:
    {key: text}. The site uses them for results outside its own run set (the searches against their reference
    points, the runs of 80 M frames, and the ablations), so that the site and the paper state the same values."""
    out = {}
    for f in sorted(C.PAPER_TABLES.glob("numbers*.tex")):
        for k, v in re.findall(r"^\\@namedef\{val@([^}]+)\}\{(.*)\}$", f.read_text(), re.M):
            out[k] = v.replace(r"$\infty$", "∞")
    return out


def test_file(policy, sticky):
    """results/test/<level>/<arm>/<run>/sticky-p<p>.json of a policies.csv `policy` id."""
    return C.TEST / policy / f"sticky-p{sticky:g}.json"


def episodes(policy, sticky):
    return json.loads(test_file(policy, sticky).read_text())


def train_dir(policy):
    return C.TRAIN / policy


def checkpoint(policy):
    d = train_dir(policy)
    for name in ("ckpt.pt", "policy.pt"):
        if (d / name).exists():
            return d / name
    return None


SEARCH_REF = re.compile(r"(\d-\d)-s(\d+)/(best_trace[^/]*\.json)$")


def fast_tape(policy):
    """The search clear a run restarted along (`restart_clears` in its config), as a path under results/search."""
    cfg = json.loads((train_dir(policy) / "config.json").read_text())
    m = SEARCH_REF.search(str(cfg.get("restart_clears") or "").split(",")[0])
    if not m:
        return None
    level, seed, name = m.groups()
    d = C.SEARCH / level / f"s{seed}"
    for n in (name, "best_trace_100M.json", "best_trace.json"):
        if (d / n).exists():
            return d / n
    return None


def lower_median_index(vals):
    """Index (into vals) of the lower median, ties broken by position."""
    order = sorted(range(len(vals)), key=lambda i: (vals[i], i))
    return order[(len(order) - 1) // 2] if order else None


def read_main_md():
    """analysis/tables/main.md as {level: {"slow"|"fast"|"ours": (n, ct, share, fpc), "r_slow"/"r_fast": (...)}}."""
    f = C.TABLES / "main.md"
    out = {}
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        m = re.match(r"^(\d-\d) \(", cells[0]) if cells else None
        if not m or len(cells) < 6:
            continue
        row = {}
        for k, c in zip(C.ARM_ORDER, cells[1:4]):
            if c != "missing":
                n, ct, sh, fpc = [x.strip() for x in c.split(", ", 3)]
                row[k] = (int(n), ct, sh, fpc)
        for k, c in zip(("r_slow", "r_fast"), cells[4:6]):
            mm = re.match(r"([\d.]+) \(([\d.]+) to ([\d.]+)\), (\d+) v (\d+)", c)
            if mm:
                row[k] = tuple(mm.groups())
        out[m.group(1)] = row
    return out


def read_controls():
    """The paper's two controls on the held-out levels, at the main noise: the pretrained networks tested with
    no training on the level (policies.csv), and PPO without a search beside ours, both after the main training
    length from the first pretrained network (summary.csv). Returns {level: {"zero": (clears, attempts),
    "nosearch": share, "nosearch_n": policies, "ours": share, "ours_n": policies}}."""
    out = {}
    for r in _rows("policies.csv"):
        if (r["arm"] == "pretrained network alone" and r["run_set"] == "main" and float(r["train_frames_M"]) == 0
                and float(r["sticky"]) == C.CLIP_STICKY and split(r["level"]) != "development"):
            d = out.setdefault(r["level"], {"zero": [0, 0]})
            d["zero"][0] += int(float(r["clears"]))
            d["zero"][1] += int(float(r["episodes"]))
    for r in _rows("summary.csv"):
        if (r["run_set"] == "main" and r["network"] == "0" and float(r["train_frames_M"]) == C.SHOW[1]
                and float(r["sticky"]) == C.CLIP_STICKY and r["level"] in out):
            k = {"PPO without a search": "nosearch", "ours": "ours"}.get(r["arm"])
            if k:
                out[r["level"]][k] = float(r["mean_clear_share"])
                out[r["level"]][k + "_n"] = int(r["n_policies"])
    return {lv: d for lv, d in out.items() if "nosearch" in d and "ours" in d}


def read_record():
    """The search record that the paper's figure shows (analysis/fig_record.py): Mario's path on the first
    clear, the fastest clear, and the plain search's clear, cached by that script in
    analysis/tables/record_<level>_s<seed>.json, with the time-to-goal table of the same search. Returns
    {"level", "seed", "paths": {name: {"frames", "x", "y"}}, "togo"}, or {} if nothing is cached."""
    for f in sorted(C.TABLES.glob("record_*_s*.json")):
        m = re.match(r"record_(\d-\d)_s(\d+)\.json$", f.name)
        if not m:
            continue
        level, seed = m.group(1), int(m.group(2))
        paths = json.loads(f.read_text())
        if not {"first", "fast", "plain"} <= set(paths):
            continue
        for t in sorted((C.SEARCH / level / f"s{seed}").glob("togo*.json")):
            togo = json.loads(t.read_text())
            if togo.get("best_clear_frames") == paths["fast"]["frames"]:  # the table of the fastest clear's search
                return {"level": level, "seed": seed, "paths": paths, "togo": togo}
    return {}


# -- training curves (the paper's figure of analysis/fig_training.py, without numpy) --------------------------
CURVE_STEP, CURVE_SMOOTH = 0.2, 1.0   # M frames: grid spacing and width of the centered moving mean


def _on_grid(fr, v, n):
    """A run as a step function on the grid (the last update at or before each point; None before the first
    update and past the run's end), then a centered moving mean that skips missing points."""
    out, j = [], -1
    for i in range(n):
        g = i * CURVE_STEP
        while j + 1 < len(fr) and fr[j + 1] <= g + 1e-9:
            j += 1
        out.append(v[j] if j >= 0 and g <= fr[-1] + 1e-9 else None)
    h = (int(round(CURVE_SMOOTH / CURVE_STEP)) | 1) // 2
    sm = []
    for i, x in enumerate(out):
        win = [y for y in out[max(0, i - h):i + h + 1] if y is not None]
        sm.append(sum(win) / len(win) if x is not None and win else None)
    return sm


def _quantile(vals, q):
    vals = sorted(vals)
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (pos - lo) * (vals[hi] - vals[lo])


def _bands(rows, need, qs, nd):
    """Per grid point, the quantiles `qs` over the runs that have a value there; None where fewer than `need`."""
    out = []
    for i in range(max(len(r) for r in rows)):
        vals = [r[i] for r in rows if i < len(r) and r[i] is not None]
        out.append([round(_quantile(vals, q), nd) for q in qs] if len(vals) >= max(1, need) else None)
    return out


def read_curves():
    """Training curves per level and arm, as analysis/fig_training.py draws them: of the training episodes that
    begin at the level start, the share that clear and their mean clear time (seconds), each as the median and
    quartiles over the runs of the two main networks. The clear time is given only where at least half of the
    runs have a clear in their recent window. The separate runs of 80 M frames are returned as medians.
    Returns {level: {"step": M frames per point, "arms": {arm key: {"n", "rate", "time"}}, "long": {...}}}.
    The result is cached in site/cache/, keyed by the names, sizes, and times of the logs."""
    files = []
    for f in sorted(C.TRAIN.glob("*/*/*/progress.jsonl")):
        level, armdir, run = f.parts[-4], f.parts[-3], f.parts[-2]
        p = COMMON.parse_run(run)
        if armdir in C.ARM_DIRS and p and p[0] in COMMON.MAIN_NETS and level in COMMON.SPLIT:
            files.append((f, level, C.ARM_DIRS[armdir], p[2] == 80))
    if not files:
        return {}
    st = [(str(f), f.stat().st_size, int(f.stat().st_mtime)) for f, *_ in files]
    key = hashlib.sha1(json.dumps([st, CURVE_STEP, CURVE_SMOOTH]).encode()).hexdigest()[:10]
    cache = C.CACHE / f"curves_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    runs = {}
    for f, level, arm, long in files:
        fr, rate, t = [], [], []
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                fr.append(r["frames"] / 1e6)
                rate.append(r.get("full_clear_rate"))
                t.append(None if r.get("full_clear_frames") is None else r["full_clear_frames"] / C.FPS)
        total = json.loads(f.with_name("config.json").read_text())["total_frames"] / 1e6
        if not fr or fr[-1] < total:   # an unfinished run
            continue
        n = int(round(total / CURVE_STEP)) + 1
        runs.setdefault((level, arm, long), []).append((_on_grid(fr, rate, n), _on_grid(fr, t, n)))
    out = {}
    for (level, arm, long), rs in sorted(runs.items()):
        R, T = [r[0] for r in rs], [r[1] for r in rs]
        qs = (0.5,) if long else (0.25, 0.5, 0.75)
        d = out.setdefault(level, {"step": CURVE_STEP, "arms": {}, "long": {}})
        d["long" if long else "arms"][arm] = {"n": len(rs), "rate": _bands(R, 1, qs, 3),
                                              "time": _bands(T, (len(rs) + 1) // 2, qs, 2)}
    C.CACHE.mkdir(parents=True, exist_ok=True)
    for old in C.CACHE.glob("curves_*.json"):
        old.unlink()
    cache.write_text(json.dumps(out, separators=(",", ":")))
    return out

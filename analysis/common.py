"""Shared settings for the tables and figures: levels, arms and their styles, paths, and run names.

Paths (environment overrides for sandbox tests):
  SML_RESULTS  the results folder (default results/), laid out as README.md describes
  SML_STATES   the start states (default states/)
  SML_TABLES   derived tables (default analysis/tables/)
  SML_FIG      figures (default paper/figures/)
"""
import csv
import math
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("SML_RESULTS", REPO / "results"))
STATES = Path(os.environ.get("SML_STATES", REPO / "states"))
TABLES = Path(os.environ.get("SML_TABLES", REPO / "analysis" / "tables"))
FIG = Path(os.environ.get("SML_FIG", REPO / "paper" / "figures"))

LEVELS = ["1-1", "1-2", "2-1", "3-1", "4-1", "2-2", "3-2", "4-2", "1-3", "3-3"]
SPLIT = {"1-1": "development", "1-2": "development", "2-1": "development", "3-1": "development",
         "4-1": "development",
         "2-2": "held-out", "3-2": "held-out", "4-2": "held-out",
         "1-3": "boss", "3-3": "boss"}
# arm folder name -> label used in the tables
ARM = {"ours": "ours", "slow_clear": "slow-clear baseline", "fast_clear": "fast-clear baseline",
       "no_table": "ours without table", "no_fast_restarts": "ours without fast-clear restarts",
       "no_gate": "ours without gate", "no_imitation": "ours without self-imitation",
       "fast_clear_no_restarts": "fast-clear baseline without restarts",
       # controls: PPO from the pretrained network with nothing from a search, and the pretrained network
       # tested with no training on the level (its rows have train_frames_M = 0)
       "no_search": "PPO without a search", "pretrained_only": "pretrained network alone"}
ARMS = ["ours", "slow-clear baseline", "fast-clear baseline"]
BASELINES = ARMS[1:]
# An arm with one part removed, and the arm it is compared with. Restarts are removed from the fast-clear
# baseline, not from ours: in ours, the fastest clear enters only through its restart states.
REFERENCE = {ARM["no_table"]: "ours", ARM["no_fast_restarts"]: "ours", ARM["no_gate"]: "ours",
             ARM["no_imitation"]: "ours", ARM["fast_clear_no_restarts"]: "fast-clear baseline"}
ABLATIONS = list(REFERENCE)
ABLATION_LEVELS = ["1-2", "2-1", "4-1", "3-2", "4-2"]
MAIN_NETS = {"net0": 0, "net1": 1}  # the paper's two pretrained networks; other labels are appendix rows

# A run folder: <net>-s<seed>[-80M]; a test folder adds [@<M>M] for a checkpoint copy.
RUN = re.compile(r"^([a-z]+\d*[a-z]*)-s(\d+)(-80M)?(?:@(\d+)M)?$")

# Okabe-Ito colors (colorblind-safe) with redundant marker shapes and line styles.
STYLE = {
    "ours": dict(color="#0072B2", marker="o", ls="-", label="Ours"),
    "slow-clear baseline": dict(color="#E69F00", marker="s", ls="--", label="Slow-clear baseline"),
    "fast-clear baseline": dict(color="#009E73", marker="^", ls="-.", label="Fast-clear baseline"),
}


def parse_run(name):
    """(net, seed, run frames M, tested checkpoint M) of a run or test folder name, or None."""
    m = RUN.match(name)
    if not m:
        return None
    net, seed, x80, mark = m.groups()
    total = 80 if x80 else 40
    return net, int(seed), total, int(mark) if mark else total


def need_results(*parts):
    """Stop with a plain message if a folder of the stored results is missing (results/ is not in the repository)."""
    for part in parts:
        if not (RESULTS / part).is_dir():
            sys.exit(f"missing {RESULTS / part}: this script reads the stored results (see the README, 'Reproducing the tables and figures')")


def setup_rc():
    # A fixed creation date in the PDFs, so a rerun on the same data writes the same bytes.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1797206400")  # 2026-12-14 00:00 UTC
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # STIX is a Times design, to match the paper body (the ICML style loads the times package). It ships with
    # matplotlib as TrueType, so figures look the same on any machine and embed cleanly.
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "font.family": "serif",
                         "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "xtick.major.size": 2,
                         "ytick.major.size": 2, "xtick.minor.size": 1, "ytick.minor.size": 1,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.fontsize": 6.5, "pdf.fonttype": 42})
    return plt


def _parse(v):
    if v == "":
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def read_csv(path):
    """Rows of a CSV written by collect.py, with numbers parsed ("inf" -> inf, empty -> None)."""
    with open(path, newline="") as f:
        return [{k: _parse(v) for k, v in r.items()} for r in csv.DictReader(f)]


def finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def words(items):
    """"a", "a and b", or "a, b, and c"."""
    items = list(items)
    return ", ".join(items[:-1]) + (", and " if len(items) > 2 else " and ") + items[-1] if len(items) > 1 else "".join(items)


def checkpoint_final(pols):
    """{(level, arm): (median fpc at 40 M, policies)} over only the policies that have checkpoint copies, from
    rows of policies.csv (main runs, one sticky rate), so a learning curve's 40 M point covers its earlier points' policies."""
    import statistics
    keep = {(r["level"], r["arm"], r["network"], r["seed"]) for r in pols if r["train_frames_M"] < 40}
    out = {}
    for r in pols:
        if r["train_frames_M"] == 40 and (r["level"], r["arm"], r["network"], r["seed"]) in keep:
            out.setdefault((r["level"], r["arm"]), []).append(r["fpc"])
    return {k: (statistics.median(v), len(v)) for k, v in out.items()}


def search_seed(level, seed):
    """The search whose record learner seed `seed` used: seed mod 3 on development levels (three searches a
    level), seed mod 5 on held-out and boss levels (five). As in scripts/train.sh."""
    return seed % (3 if SPLIT[level] == "development" else 5)

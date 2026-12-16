"""Site configuration: paths and settings the build reads. Every path is relative to the repository root.

Levels, learners, seeds, and networks are not listed here: the build takes them from the analysis tables and
from results/test, so new levels and seeds appear when the tables are rebuilt (analysis/collect.py, then
analysis/make_tables.py).
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                   # the repository root; the build runs with this as its cwd

# The project with the `sml` package; emulator steps run as `uv run --project PROJECT --extra rl python ...`.
PROJECT = Path(".")
DOCS = Path("docs")                  # the served site (GitHub Pages: deploy from the branch, folder /docs)
CACHE = Path("site/cache")           # tape tests and clip check records (not served; git-ignored)

RESULTS = Path(os.environ.get("SML_RESULTS", "results"))   # as scripts/config.sh
TEST = RESULTS / "test"              # test/<level>/<arm>/<net>-s<seed>[-80M][@<M>M]/sticky-p<p>.json
TRAIN = RESULTS / "train"            # train/<level>/<arm>/<run>/{config.json, ckpt.pt or policy.pt}
SEARCH = RESULTS / "search"          # search/<level>/s<seed>/{best_trace_100M.json or best_trace.json, togo...}
STATES = Path(os.environ.get("SML_STATES", "states"))  # states/start_<level>.state
ANALYSIS = Path("analysis")          # common.py (levels, splits, arm names), tables/
TABLES = ANALYSIS / "tables"         # summary.csv, policies.csv, failures.csv, main.md
PAPER_TABLES = Path("paper/tables")  # numbers*.tex: the numbers that the paper's text quotes

# Footer links. After a change, rebuild with `--no-clips` (fast).
PAPER_URL = "https://github.com/sebseager/search2speedrun/releases/download/v1.0/paper.pdf"
REPO_URL = "https://github.com/sebseager/search2speedrun"

# Which runs the site shows: (run set, training frames in millions), as in the tables.
SHOW = ("main", 40)

# Arm folder name in results/ -> site key. The table labels come from analysis/common.py (ARM).
ARM_DIRS = {"slow_clear": "slow", "fast_clear": "fast", "ours": "ours"}
ARM_ORDER = ["slow", "fast", "ours"]   # the paper's table order
# Okabe-Ito colors, as in the paper's figures; the dark-mode steps keep the three hues apart on the dark surface.
ARMS = {
    "ours": dict(label="Ours", color="#0072B2", dark="#4595DA", marker="circle"),
    "slow": dict(label="Slow-clear baseline", color="#E69F00", dark="#CC8B00", marker="square"),
    "fast": dict(label="Fast-clear baseline", color="#009E73", dark="#22A27C", marker="triangle"),
}
# The search's fastest clear, replayed as a fixed button sequence under the same noise (not a learner; gray).
TAPE = dict(label="Search clear, replayed", color="#6B6F76", dark="#A3A7AE", marker="diamond")

# Clips: noise level, harness seed (sml.rl.perturb default), and the tape test size.
CLIP_STICKY = 0.25
HARNESS_SEED = 20261210
TAPE_EPISODES = 100
TAIL_FRAMES = 90      # frames shown after an episode ends (the death or goal animation); not counted in its time
WORKERS = 2           # emulator processes at once
FPS = 60              # emulator frames per second (the game runs at about 59.73; the site uses 60, as the paper)

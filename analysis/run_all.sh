#!/bin/bash
# Every table and figure of the paper from results/, then the paper itself.
#   bash analysis/run_all.sh          (PAPER=0 skips the paper)
# Each step prints its name, and a step that fails prints its exit status; the rest still run. make_tables.py
# exits 1 while a level's arms have unequal policy counts (it shades those rows). The script exits 1 if any
# step failed.
set -u
cd "$(dirname "$0")/.."
failed=0
run() { echo "== $*"; uv run --extra plots python "$@" || { echo "   (exit $?: $1)"; failed=1; }; }
quiet() { echo "== $* (stdout hidden)"; uv run --extra plots python "$@" > /dev/null || { echo "   (exit $?: $1)"; failed=1; }; }
run analysis/collect.py
if [ -n "${SML_ROM:-}" ] || ls roms/*.gb > /dev/null 2>&1; then
  run analysis/tape_noise.py   # emulator replays, about one minute; make_tables.py reads its table
else
  echo "== analysis/tape_noise.py skipped (no ROM): analysis/tables/tape_noise.csv and paper/tables/numbers_tape.tex are kept as they are"
fi
quiet analysis/make_tables.py   # its stdout is the Markdown table, also written to analysis/tables/main.md
run analysis/make_appendix_tables.py
run analysis/fig_frontier.py
run analysis/fig_failures.py
run analysis/fig_noise.py slow
run analysis/fig_training.py
run analysis/fig_record.py
if [ "${PAPER:-1}" != 0 ]; then
  echo "== latexmk (paper/main.tex)"
  (cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null 2>&1) \
    || { echo "   (exit $?: latexmk; see paper/main.log)"; failed=1; }
fi
exit $failed

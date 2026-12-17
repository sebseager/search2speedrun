#!/bin/bash
# Test: each final policy plays 100 greedy episodes per sticky-action level; the score is frames per clear
# (all frames played / clears; analysis/collect.py).
# Usage: scripts/test.sh RUN_DIR [RUN_DIR ...]          e.g. scripts/test.sh results/train/1-2/*/net*-s?
#   Env: STICKY (default 0.01,0.05,0.1,0.15,0.2,0.25), EPISODES (default 100), MARK=M to test the checkpoint
#   copies ckpt_<M>M.pt instead of the final policies, DRY=1 (print the commands and run nothing).
#   Output: $SML_RESULTS/test/<level>/<arm>/<run>[@<M>M]/sticky-p<p>.json (existing files are skipped).
# Seeds: episode i at sticky level p uses the seed [20261210, 2, round(1000 p), i], whatever the episode count,
#   so a shorter test plays the first episodes of a longer one. Before the noise test, each policy plays once
#   without noise (tools/make_artifacts.py); a policy that does not clear then is still tested.
# Compute: about 1 to 3 s per episode on one core.
set -eu
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || { echo "usage: scripts/test.sh RUN_DIR [RUN_DIR ...]" >&2; exit 2; }
conds=$(echo "${STICKY:-0.01,0.05,0.1,0.15,0.2,0.25}" | tr , '\n' | sed 's/^/sticky-p/' | paste -sd,)
if [ "${DRY:-0}" = 1 ]; then
  echo "command: $PY tools/make_artifacts.py LIST $* ${MARK:+--mark $MARK}"
  echo "command: $PY -m sml.rl.perturb run LIST $SML_RESULTS/test --workers $SML_TEST_WORKERS" \
    "--episodes ${EPISODES:-100} --conditions $conds"
  exit 0
fi
list=$(mktemp "${TMPDIR:-/tmp}/sml-artifacts.XXXXXX")
trap 'rm -f "$list"' EXIT
$PY tools/make_artifacts.py "$list" "$@" ${MARK:+--mark $MARK}
$PY -m sml.rl.perturb run "$list" "$SML_RESULTS/test" --workers "$SML_TEST_WORKERS" \
  --episodes ${EPISODES:-100} --conditions "$conds"

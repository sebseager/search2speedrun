#!/bin/bash
# Phase 1, the method's search on one level: Go-Explore-style archive search on the noise-free emulator with
# the fixed action prior pm5, standing arrivals only, re-opening, the time bound, and the time-to-goal table.
# Usage: scripts/search.sh LEVEL SEED [more explore.py flags]
#   Output: $SML_RESULTS/search/LEVEL/sSEED/. Phase 2 reads best_trace_first.json (the first clear),
#   best_trace_100M.json (the fastest clear at 100 M frames), and togo_100M.json (the table at 100 M).
#   Env: SEARCH_FRAMES (total frames), SEARCH_WORKERS (default 16), DRY=1 (print the command and run nothing),
#   REPLACE=1 (move an existing output folder aside instead of stopping).
# Budgets of the stored searches (16 workers, round size 32):
#   1-1, 1-2, 2-1, 4-1: 100 M frames, snapshots at 10, 20, 35, 50, and 100 M.
#   3-1: 200 M frames, the same snapshots, frame cap 9,600.
#   Held-out and boss levels: 200 M frames, snapshots at 10, 35, and 100 M; frame caps 6,638 on 3-2 and 6,182
#   on 3-3. Phase 2 uses only the 100 M snapshot, so SEARCH_FRAMES=100000000
#   gives the same inputs. The search does not depend on --workers for a fixed seed and round size.
# Action prior: pm5, a fixed vector (the mean action frequencies of three earlier policies in greedy play on
#   the development levels; the tool that measured it is not included). Exception: the stored searches on 2-1,
#   3-1, and 4-1 (seeds 0-2) reused the priors of earlier searches of the same level and seed. Those vectors are
#   listed below, so this script reproduces them; set PRIOR to use another one (PRIOR=pm5 for pm5 everywhere).
# Compute: 200 M emulator frames (mostly replay); about 2.5 h on 16 CPU cores (100 M: about 1.2 h).
set -eu
. "$(dirname "$0")/config.sh"
[ $# -ge 2 ] || { echo "usage: scripts/search.sh LEVEL SEED [explore.py flags]" >&2; exit 2; }
L=$1; s=$2; shift 2
PM5=marginal:0.000713,0.016183,0.469251,0.012418,0.496465,0.004946,0.000024,0.000000
case $L-$s in
  2-1-0) prior=marginal:0.011382,0.065730,0.387818,0.001846,0.532301,0.000923,0.000000,0.000000;;
  2-1-1) prior=marginal:0.000219,0.088250,0.367078,0.001459,0.540879,0.001094,0.000000,0.001021;;
  2-1-2) prior=marginal:0.000837,0.009205,0.429184,0.007741,0.552092,0.000941,0.000000,0.000000;;
  3-1-0) prior=marginal:0.000000,0.094173,0.370075,0.000195,0.530304,0.005253,0.000000,0.000000;;
  3-1-1) prior=marginal:0.023806,0.033861,0.374390,0.000000,0.567943,0.000000,0.000000,0.000000;;
  3-1-2) prior=marginal:0.003875,0.078931,0.313380,0.013869,0.588823,0.000918,0.000000,0.000204;;
  4-1-0) prior=marginal:0.000000,0.000000,0.506146,0.000000,0.493854,0.000000,0.000000,0.000000;;
  4-1-1) prior=marginal:0.000000,0.000000,0.551771,0.000000,0.448229,0.000000,0.000000,0.000000;;
  4-1-2) prior=marginal:0.000000,0.015925,0.434972,0.000000,0.549103,0.000000,0.000000,0.000000;;
  *) prior=$PM5;;
esac
case ${PRIOR:-} in "") ;; pm5) prior=$PM5;; *) prior=$PRIOR;; esac
case $L in
  1-1|1-2|2-1|4-1) total=100000000; marks=10,20,35,50,100; cap=();;
  3-1) total=200000000; marks=10,20,35,50,100; cap=(--cap-frames 9600);;
  3-2) total=200000000; marks=10,35,100; cap=(--cap-frames 6638);;
  3-3) total=200000000; marks=10,35,100; cap=(--cap-frames 6182);;
  *)   total=200000000; marks=10,35,100; cap=();;
esac
out=$SML_RESULTS/search/$L/s$s
cmd=($PY -m sml.rl.explore --start-state "$SML_STATES/start_$L.state" --out "$out" --seed "$s"
  --workers "${SEARCH_WORKERS:-16}" --round-size 32 --max-frames-total "${SEARCH_FRAMES:-$total}"
  --policy "$prior" --policy-prob 0,0.5,0.9 --cell-ground only --reopen 2 --select-bound --prune-arrivals
  --togo --save-at $marks --verbose 50 ${cap[@]+"${cap[@]}"} "$@")
if [ "${DRY:-0}" = 1 ]; then echo "command: ${cmd[*]}"; exit 0; fi
need "$SML_STATES/start_$L.state"
fresh_out "$out"
"${cmd[@]}"

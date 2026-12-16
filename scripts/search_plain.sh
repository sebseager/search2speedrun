#!/bin/bash
# Phase 1, the plain search: the same explorer with no action prior and default options. Its final clear
# (best_trace.json) is the slow, safe clear that the slow-clear baseline imitates.
# Usage: scripts/search_plain.sh LEVEL SEED [more explore.py flags]
#   Output: $SML_RESULTS/search_plain/LEVEL/sSEED/best_trace.json
#   Env: SEARCH_FRAMES (default 200 M), SEARCH_WORKERS (default 16), DRY=1 (print the command and run nothing),
#   REPLACE=1 (move an existing output folder aside instead of stopping).
# The stored plain searches: 16 workers, round size 32, 200 M frames, frame caps 9,600 on 3-1, 6,638 on 3-2,
#   and 6,182 on 3-3.
set -eu
. "$(dirname "$0")/config.sh"
[ $# -ge 2 ] || { echo "usage: scripts/search_plain.sh LEVEL SEED [explore.py flags]" >&2; exit 2; }
L=$1; s=$2; shift 2
case $L in 3-1) cap=(--cap-frames 9600);; 3-2) cap=(--cap-frames 6638);; 3-3) cap=(--cap-frames 6182);; *) cap=();; esac
out=$SML_RESULTS/search_plain/$L/s$s
cmd=($PY -m sml.rl.explore --start-state "$SML_STATES/start_$L.state" --out "$out" --seed "$s"
  --workers "${SEARCH_WORKERS:-16}" --round-size 32 --max-frames-total "${SEARCH_FRAMES:-200000000}" --verbose 50
  ${cap[@]+"${cap[@]}"} "$@")
if [ "${DRY:-0}" = 1 ]; then echo "command: ${cmd[*]}"; exit 0; fi
need "$SML_STATES/start_$L.state"
fresh_out "$out"
"${cmd[@]}"

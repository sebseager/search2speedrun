#!/bin/bash
# Pretraining: one network trained for 160 M frames under 25% sticky actions on the development levels 1-1, 1-2,
# 2-1, 3-1, and 4-1, minus the left-out one. Imitation (weight 0.01) of one fast search clear per level, and
# half of the training episodes start from states along that clear. 80 envs (16 per level) on 5 workers.
# Usage: scripts/pretrain.sh FOLD SEED [more ppo.py flags]
#   FOLD: no1-1, no1-2, no2-1, no3-1, or no4-1 (leave that level out; used when phase 2 runs on it), or all (no
#   level left out; used for the held-out and boss levels). The paper's networks are SEED 0 and 1 of each fold
#   (seed 0 only for no1-1 and no3-1).
#   Output: $SML_RESULTS/pretrain/pfast-FOLD-sSEED/ (ckpt.pt is the network phase 2 loads).
#   Env: PRETRAIN_DEVICE (default cuda), SNAP (search snapshot, default 100M), DRY=1 (print the command and
#   run nothing), REPLACE=1 (move an unfinished output folder aside instead of stopping).
#   RECIPE picks the recipe and the output name (default pfast, the paper's main recipe). The appendix compares
#   two others on the folds all, no1-2, no2-1, and no4-1:
#     pfnn     pfast without sticky actions (seed 0). Output: pretrain/pfnn-FOLD-sSEED/.
#     loodemo  noise-free: no sticky actions, 120 M frames, imitation weight 1.0, and clears of 2-1, 3-1, and 4-1
#              from earlier searches (shipped in data/pretrain_clears/loodemo/; no clear on 1-1 and 1-2).
#              Output: pretrain/loodemo-FOLD-sSEED/.
# The clears imitated: on 1-2, 2-1, and 4-1 the fastest clear of search seed 0 (search/<L>/s0/best_trace_100M.json);
#   on 1-1 the same file of its search, and on 3-1 the 200 M clear (search/3-1/s0/best_trace.json); these two
#   are shipped in data/pretrain_clears/.
# Compute: 160 M frames; about 4 h per network on one GPU with 5 CPU workers.
set -eu
. "$(dirname "$0")/config.sh"
[ $# -ge 2 ] || { echo "usage: scripts/pretrain.sh FOLD SEED [ppo.py flags]" >&2; exit 2; }
fold=$1; s=$2; shift 2
case $fold in all|no1-1|no1-2|no2-1|no3-1|no4-1) ;; *) echo "unknown fold $fold" >&2; exit 2;; esac
recipe=${RECIPE:-pfast}
frames=160000000; sticky=0.25; coef=0.01; marks=10e6,20e6,40e6,80e6,120e6
case $recipe in
  pfast) ;;
  pfnn) sticky=0;;
  loodemo) sticky=0; coef=1.0; frames=120000000; marks=10e6,20e6,40e6,80e6;;
  *) echo "unknown RECIPE $recipe (pfast, pfnn, or loodemo)" >&2; exit 2;;
esac
out=$SML_RESULTS/pretrain/$recipe-$fold-s$s
starts=""; sil=""; caps=(); in=()
for L in 1-1 1-2 2-1 3-1 4-1; do
  [ "$fold" = "no$L" ] && continue
  [ "$L" = 3-1 ] && caps=(--caps 3-1=9600)
  in+=("$SML_STATES/start_$L.state")
  starts="$starts,$SML_STATES/start_$L.state"
  if [ "$recipe" = loodemo ]; then
    case $L in 1-1|1-2) continue;; esac
    c=$REPO/data/pretrain_clears/loodemo/$L.json
  else
    case $L in
      1-1|3-1) c=$REPO/data/pretrain_clears/$L.json;;
      *) c=$SML_RESULTS/search/$L/s0/best_trace_${SNAP:-100M}.json;;
    esac
  fi
  in+=("$c"); sil="$sil,$L=$c"
done
cmd=($PY -m sml.rl.ppo --seed "$s" --workers 5 --num-envs 80 --frame-skip 4 --total-frames $frames
  --variant "ml2-$recipe-$fold" --out "$out" --start-states "${starts#,}" --device "${PRETRAIN_DEVICE:-cuda}"
  --gamma-frame 0.9995 ${caps[@]+"${caps[@]}"} --sil-coef $coef --demo-restart-prob 0.5 --restart-mode state
  --sticky $sticky --fail-penalty 5 --sil-init "${sil#,}" --ckpt-marks $marks "$@")
if [ "${DRY:-0}" = 1 ]; then
  for f in "${in[@]}"; do if [ -f "$f" ]; then echo "input: $f"; else echo "input (missing): $f"; fi; done
  echo "command: ${cmd[*]}"; exit 0
fi
need "${in[@]}"
[ -f "$out/done" ] && { echo "$out is done" >&2; exit 0; }
fresh_out "$out"
"${cmd[@]}" && touch "$out/done"

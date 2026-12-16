#!/bin/bash
# Phase 2, the learner: PPO for 40 M frames under 25% sticky actions on one level, from a pretrained network.
# Usage: scripts/train.sh ARM LEVEL NETWORK SEED [--frames 80M] [more ppo.py flags]
#   ARM      ours | slow_clear | fast_clear | no_table | no_fast_restarts | no_gate | no_imitation |
#            fast_clear_no_restarts | no_search
#   NETWORK  0 or 1. On a development level L: the leave-one-out network pfast-noL-s<NETWORK> (1-1 and 3-1
#            have only network 0). On a held-out or boss level: pfast-all-s<NETWORK>.
#            The appendix also uses: none (an untrained network), nn0 (pfnn-<fold>-s0, pretrained without
#            sticky actions), and lo0 or lo1 (loodemo-<fold>-s0 or -s1, the noise-free recipe); see
#            scripts/pretrain.sh for these recipes.
#   SEED     learner seed (0-9). Search seed: SEED mod 3 on development levels (three searches each), SEED mod 5
#            on held-out and boss levels (five searches each).
#   Output: $SML_RESULTS/train/LEVEL/ARM/<net>-s<SEED>[-80M]/, where <net> is net0, net1, none, nn0, lo0, or
#   lo1 (ckpt.pt = the final policy; checkpoint
#   copies ckpt_5M.pt ... ckpt_30M.pt, or ckpt_20M.pt ... ckpt_60M.pt with --frames 80M).
#   Env: SNAP=100M picks the search snapshot (best_trace_<SNAP>.json, togo_<SNAP>.json); the paper used 100M.
#        DRY=1 prints the resolved inputs and the command, and runs nothing.
#        REPLACE=1 moves an unfinished run folder aside instead of stopping. A finished run (done) is skipped.
# Arms (the flags that define them; inputs from search.sh and search_plain.sh with the same search seed):
#   ours              --sil-init <first clear> --sil-coef 0.01 --sil-gate-clear 0.2
#                     --restart-clears <fastest clear at SNAP> --togo <table at SNAP>
#   slow_clear        --sil-init <plain search's clear> --sil-coef 0.01
#   fast_clear        --sil-init <fastest clear at SNAP> --sil-coef 0.01
#   no_table          ours without --togo
#   no_fast_restarts  ours without --restart-clears
#   no_gate           ours without --sil-gate-clear
#   no_imitation      ours with --sil-coef 0 and no gate: the first clear gives restart states only
#   fast_clear_no_restarts  fast_clear without restarts: the fastest clear is used by self-imitation only
#   no_search         control: PPO alone from the pretrained network (no demonstration, self-imitation, or
#                     restarts; needs no search)
#   Every arm: --gamma-frame 0.9995 --sticky 0.25 --fail-penalty 5, and, except no_search and
#   fast_clear_no_restarts, --demo-restart-prob 0.5 --restart-mode state;
#   80 envs on 5 workers, frame skip 4. Frame cap: the level's default, except 3-1 (9,600 frames).
# Compute: about 3 h on 14 CPU cores (--device cpu --torch-threads 4) or about 1 h on one GPU.
set -eu
. "$(dirname "$0")/config.sh"
[ $# -ge 4 ] || { echo "usage: scripts/train.sh ARM LEVEL NETWORK SEED [--frames 80M] [ppo.py flags]" >&2; exit 2; }
arm=$1; L=$2; net=${3#net}; s=$4; shift 4
frames=40000000; marks=5e6,10e6,20e6,30e6; sfx=""
if [ "${1:-}" = "--frames" ]; then
  case ${2:-} in 40M) ;; 80M) frames=80000000; marks=20e6,40e6,60e6; sfx=-80M;; *) echo "--frames 40M or 80M" >&2; exit 2;; esac
  shift 2
fi
case $net in
  0|1)     pre=pfast-; k=$net; tag=net$net;;
  nn0)     pre=pfnn-; k=0; tag=nn0;;
  lo0|lo1) pre=loodemo-; k=${net#lo}; tag=$net;;
  none)    pre=""; k=""; tag=none;;
  *) echo "unknown network $net (0, 1, none, nn0, lo0, or lo1)" >&2; exit 2;;
esac
if is_development "$L"; then fold=no$L; c=$((s % 3)); else fold=all; c=$((s % 5)); fi
init=(); [ -n "$pre" ] && init=(--init "$SML_RESULTS/pretrain/$pre$fold-s$k/ckpt.pt")
snap=${SNAP:-100M}
A=$SML_RESULTS/search/$L/s$c
first=$A/best_trace_first.json; fast=$A/best_trace_$snap.json; togo=$A/togo_$snap.json
plain=$SML_RESULTS/search_plain/$L/s$c/best_trace.json
case $arm in
  ours)             in=("$first" "$fast" "$togo"); fl=(--sil-init "$first" --sil-coef 0.01 --sil-gate-clear 0.2 --restart-clears "$fast" --togo "$togo");;
  slow_clear)       in=("$plain");                 fl=(--sil-init "$plain" --sil-coef 0.01);;
  fast_clear)       in=("$fast");                  fl=(--sil-init "$fast" --sil-coef 0.01);;
  no_table)         in=("$first" "$fast");         fl=(--sil-init "$first" --sil-coef 0.01 --sil-gate-clear 0.2 --restart-clears "$fast");;
  no_fast_restarts) in=("$first" "$togo");         fl=(--sil-init "$first" --sil-coef 0.01 --sil-gate-clear 0.2 --togo "$togo");;
  no_gate)          in=("$first" "$fast" "$togo"); fl=(--sil-init "$first" --sil-coef 0.01 --restart-clears "$fast" --togo "$togo");;
  no_imitation)     in=("$first" "$fast" "$togo"); fl=(--sil-init "$first" --sil-coef 0 --restart-clears "$fast" --togo "$togo");;
  fast_clear_no_restarts) in=("$fast");            fl=(--sil-init "$fast" --sil-coef 0.01);;
  no_search)        in=();                         fl=();;
  *) echo "unknown arm $arm" >&2; exit 2;;
esac
in+=(${init[1]+"${init[1]}"} "$SML_STATES/start_$L.state")
caps=(); [ "$L" = 3-1 ] && caps=(--caps 3-1=9600)
rs=(--demo-restart-prob 0.5 --restart-mode state)
case $arm in no_search|fast_clear_no_restarts) rs=();; esac
out=$SML_RESULTS/train/$L/$arm/$tag-s$s$sfx
cmd=($PY -m sml.rl.ppo --seed "$s" --workers 5 --num-envs 80 --frame-skip 4 --total-frames $frames
  --variant "train-$arm" --out "$out" --start-state "$SML_STATES/start_$L.state" ${init[@]+"${init[@]}"} ${fl[@]+"${fl[@]}"} ${caps[@]+"${caps[@]}"}
  --gamma-frame 0.9995 ${rs[@]+"${rs[@]}"} --sticky 0.25 --fail-penalty 5
  --ckpt-marks $marks --device "$SML_DEVICE" --torch-threads "$SML_THREADS" "$@")
if [ "${DRY:-0}" = 1 ]; then
  echo "search seed: $c"
  for f in "${in[@]}"; do if [ -f "$f" ]; then echo "input: $f"; else echo "input (missing): $f"; fi; done
  echo "command: ${cmd[*]}"; exit 0
fi
need "${in[@]}"
[ -f "$out/done" ] && { echo "$out is done" >&2; exit 0; }
fresh_out "$out"
"${cmd[@]}" && touch "$out/done"

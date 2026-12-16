# Settings for every launcher in scripts/. Sourced, not run. Set a variable in your shell to override it, or
# put overrides in scripts/config.local.sh (git-ignored), which is read last.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export SML_ROM=${SML_ROM:-}                      # your Super Mario Land ROM; empty: the first *.gb in roms/
export SML_RESULTS=${SML_RESULTS:-$REPO/results} # all outputs (layout: README.md)
export SML_STATES=${SML_STATES:-$REPO/states}    # start_<level>.state files (tools/build_states.py)
# Phase 2 device. The stored runs used both: CPU runs with 4 learner threads, and GPU runs.
export SML_DEVICE=${SML_DEVICE:-cpu}
export SML_THREADS=${SML_THREADS:-4}
export SML_TEST_WORKERS=${SML_TEST_WORKERS:-8}   # parallel test episodes (processes)
[ -f "$REPO/scripts/config.local.sh" ] && . "$REPO/scripts/config.local.sh"
[ -z "$SML_ROM" ] && unset SML_ROM               # let sml.emu look in roms/
cd "$REPO"
PY="uv run --extra rl python"

# Level splits. Development levels have leave-one-out pretrained networks (pfast-no<L>-s<k>).
DEVELOPMENT="1-1 1-2 2-1 3-1 4-1"; HELDOUT="2-2 3-2 4-2"; BOSS="1-3 3-3"
is_development() { case " $DEVELOPMENT " in *" $1 "*) return 0;; esac; return 1; }
need() { for f in "$@"; do [ -f "$f" ] || { echo "missing input: $f" >&2; exit 1; }; done; }
# An output folder that already exists stops the launcher, unless REPLACE=1 (then it is moved aside to
# <out>.attempt-<date>, which is what a requeued cluster job needs).
fresh_out() {
  [ -e "$1" ] || return 0
  if [ "${REPLACE:-0}" = 1 ]; then mv "$1" "$1.attempt-$(date +%m%d-%H%M%S)"; echo "moved the old $1 aside" >&2
  else echo "$1 exists; remove it, or set REPLACE=1 to move it aside" >&2; exit 1; fi
}

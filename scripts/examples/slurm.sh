#!/bin/bash
# Example: run any launcher as a Slurm job (optional; adapt the account, partition, and limits to your cluster).
# Usage (from the repository root; Slurm writes the log to logs/, which must exist before the job starts):
#   mkdir -p logs
#   REPLACE=1 sbatch -c 14 -J NAME scripts/examples/slurm.sh scripts/train.sh ours 2-2 0 3
#   REPLACE=1 sbatch -c 16 -J NAME scripts/examples/slurm.sh scripts/search.sh 2-2 3
# A requeued (preempted) job starts the launcher again. With REPLACE=1 (sbatch passes the environment on),
# the launcher moves the stopped attempt's folder aside as <out>.attempt-<date> and starts over.
#SBATCH --requeue -t 12:00:00 --mem-per-cpu=1G --open-mode=append
#SBATCH -o logs/%x_%j.log
set -eu
cd "${SLURM_SUBMIT_DIR:-.}"
export UV_NO_SYNC=1  # install once with `uv sync --extra rl` before submitting
echo "$(date '+%F %T') $(hostname) job ${SLURM_JOB_ID:-} cpus ${SLURM_CPUS_PER_TASK:-} restart ${SLURM_RESTART_COUNT:-0}: $*"
exec bash "$@"

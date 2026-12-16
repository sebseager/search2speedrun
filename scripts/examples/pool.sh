#!/usr/bin/env bash
# Example (optional): run the shell commands in JOBFILE (one per line, e.g. scripts/train.sh ...) on one
# machine, at most N at a time, under nice 19. N is read from SLOTSFILE before each launch, so it can be
# changed while the pool runs. Each job's output goes to LOGDIR/job_<i>.log.
# Usage: pool.sh JOBFILE SLOTSFILE LOGDIR     (one shell command per line in JOBFILE)
set -u
jobs_file=$1; slots_file=$2; log_dir=$3
mkdir -p "$log_dir"
i=0
while IFS= read -r cmd || [ -n "$cmd" ]; do
  [ -z "$cmd" ] && continue
  i=$((i + 1))
  while [ "$(jobs -rp | wc -l)" -ge "$(cat "$slots_file")" ]; do sleep 20; done
  echo "$(date '+%F %T') start job $i: $cmd" >> "$log_dir/pool.log"
  nice -n 19 bash -c "$cmd" > "$log_dir/job_$i.log" 2>&1 &
done < "$jobs_file"
wait
echo "$(date '+%F %T') all jobs done" >> "$log_dir/pool.log"

#!/usr/bin/env bash
# Run the agent jobs of a job file, a few at a time.
#
# Usage: run_queue.sh <jobs file> [max parallel (3)] [seconds between starts (300)]
#   Each line: <env config> <label> <k> <budget> <seed> [hydra override ...]
#   (the arguments of run_agent.sh). Lines that start with # are skipped.
#   Each start also waits for free GPU and host memory (see common.sh).
#   The "done" lines go to $STATE/<jobs file name>.progress (driver.sh reads them).
#
# Never edit a job file, or any script, while a queue runs it: bash reads scripts
# from a byte offset, and an edit in place breaks the running instances.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
jobs_file="$(realpath "$1")"; max="${2:-3}"; stagger="${3:-300}"
progress="$STATE/$(basename "$jobs_file" .txt).progress"
touch "$progress"
while read -r -a job; do
  [ ${#job[@]} -eq 0 ] && continue
  [[ "${job[0]}" == \#* ]] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$max" ]; do sleep 60; done
  wait_for_agent_resources
  "$SCRIPTS/run_agent.sh" "${job[@]}" >> "$progress" 2>&1 &
  sleep "$stagger"
done < "$jobs_file"
wait
echo "$(date +%H:%M) queue $(basename "$jobs_file") finished" >> "$progress"

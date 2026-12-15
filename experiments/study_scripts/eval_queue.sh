#!/usr/bin/env bash
# Run the full evaluations appended to a queue file, a few at a time.
#
# Usage: eval_queue.sh <queue file> [max parallel (2)]
#   Each line: <run> <env config> <k> <seed> (the arguments of full_eval.sh).
#   The line END makes the queue stop after the jobs before it. Each start waits
#   for MIN_EVAL_FREE_GB of free host memory. The "done" lines go to stdout.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
queue="$1"; max="${2:-2}"
touch "$queue"
taken=0
while true; do
  if [ "$taken" -lt "$(wc -l < "$queue")" ]; then
    taken=$((taken + 1))
    line="$(sed -n "${taken}p" "$queue")"
    if [ "$line" = "END" ]; then
      wait
      echo "$(date +%H:%M) eval queue finished"
      exit 0
    fi
    [ -z "$line" ] && continue
    while [ "$(jobs -rp | wc -l)" -ge "$max" ]; do sleep 30; done
    wait_for_eval_resources
    read -r -a job <<< "$line"
    "$SCRIPTS/full_eval.sh" "${job[@]}" &
    sleep 60
  else
    sleep 60
  fi
done

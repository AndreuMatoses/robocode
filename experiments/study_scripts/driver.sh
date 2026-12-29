#!/usr/bin/env bash
# Post-process the runs of a job file as they finish, scenario by scenario, and
# run their full evaluations.
#
# Usage: driver.sh <jobs file>
#   Start it next to run_queue.sh with the same jobs file. When all jobs of one
#   scenario are done, it runs post_runs.sh for them, which queues their full
#   evaluations in $STATE/<jobs file name>.evalq. An eval_queue.sh started here
#   runs that queue. When every scenario is post-processed, it ends the queue
#   (END) and waits for the evaluations.
#
#   A run that crashed (no results.json) blocks its scenario: post_runs.sh warns,
#   and the run must be repeated by hand (see README.md).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
jobs_file="$(realpath "$1")"
name="$(basename "$jobs_file" .txt)"
progress="$STATE/$name.progress"
marks="$STATE/$name.marks"; mkdir -p "$marks"
export EVALQ="$STATE/$name.evalq"
touch "$progress" "$EVALQ"
"$SCRIPTS/eval_queue.sh" "$EVALQ" >> "$STATE/$name.evallog" 2>&1 &

# scenario label -> its jobs ("run:method:k:seed" items)
declare -A items
while read -r -a job; do
  [ ${#job[@]} -eq 0 ] && continue
  [[ "${job[0]}" == \#* ]] && continue
  label="${job[1]}"; k="${job[2]}"; seed="${job[4]}"
  scen="${label%-single}"; scen="${scen%-diverse*}"
  if [ "$k" -gt 1 ]; then method="${STUDY_MODEL}-div${label##*-diverse}"; else method="$STUDY_MODEL"; fi
  items[$scen]="${items[$scen]:-} ${label}-${STUDY_MODEL}-r${seed}:${method}:${k}:${seed}"
done < "$jobs_file"

while true; do
  left=0
  for scen in "${!items[@]}"; do
    [ -f "$marks/$scen" ] && continue
    all=1
    for item in ${items[$scen]}; do
      run="${item%%:*}"
      grep -qF "done $run " "$progress" || { all=0; break; }
    done
    if [ "$all" -eq 0 ]; then left=$((left + 1)); continue; fi
    row="$(grep -E "^${scen}:" "$SCRIPTS/scenarios.txt" | head -1)"
    if [ -z "$row" ]; then
      echo "$(date +%H:%M) no row for $scen in scenarios.txt"; touch "$marks/$scen"; continue
    fi
    IFS=: read -r _ cfg short count <<< "$row"
    touch "$marks/$scen"
    until [ "$(host_free_gb)" -ge 15 ]; do sleep 60; done
    # shellcheck disable=SC2086
    bash "$SCRIPTS/post_runs.sh" "$cfg" "$short" "$count" ${items[$scen]} 2>&1 | quiet \
      >> "$STATE/$name.postlog"
    tail -1 "$STATE/$name.postlog"
  done
  if [ "$left" -eq 0 ]; then
    echo "END" >> "$EVALQ"
    echo "$(date +%H:%M) all scenarios post-processed; waiting for the evaluations"
    wait
    echo "$(date +%H:%M) driver finished"
    exit 0
  fi
  sleep 120
done

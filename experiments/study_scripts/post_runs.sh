#!/usr/bin/env bash
# Register finished runs, record the trace of each final policy (record.py uses
# the batch timestep, 0.002 s, for batch runs), make grid videos, and queue the
# full evaluations.
#
# Usage: post_runs.sh <env config> <env short> <count|none> <run>:<method>:<k>:<seed> ...
#   env short: the scenario name of the registry, for example scooppour3d.
#   count: the object count of the traces (the first design count), or none for a
#     fixed-count task.
#   method: <model> for single runs, <model>-div<K> for diverse runs, for example
#     opus55-div3 (the registry makes K methods opus55-div3-p1 ... -p3).
#   EVALQ (environment): the evaluation queue file (default: $STATE/evals.queue).
#   TRACE_JOBS (environment): policies to record at the same time (default: 8).
# Example:
#   post_runs.sh scooppour3d_generalized scooppour3d 10 \
#       scooppour-diverse5-opus55-r42:opus55-div5:5:42 \
#       scooppour-single-opus55-r444:opus55:1:444
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
L=outputs/local_runs_data
T=outputs/strategy_traces_local
V=outputs/videos_diversity
EVALQ="${EVALQ:-$STATE/evals.queue}"
envcfg="$1"; short="$2"; count="$3"; shift 3
countargs=(); suffix=""
if [ "$count" != none ]; then countargs=(--count "$count"); suffix="_count$count"; fi
patterns=()
for item in "$@"; do
  IFS=: read -r run method k seed <<< "$item"
  "$PY" - "$run" <<'EOF'
import json, sys
run = sys.argv[1]
try:
    d = json.load(open(f"outputs/{run}/results.json"))
except FileNotFoundError:
    print(f"WARNING {run}: no results.json (the run failed after its session?)")
    sys.exit(0)
if d.get("gen_interrupted_background_tasks"):
    print(f"WARNING {run}: ended with {d['gen_interrupted_background_tasks']} stopped tasks")
print(f"{run}: cost ${d.get('agent_cost_usd') or 0:.2f}, resumes {d.get('gen_subagent_resumes')}")
EOF
  "$PY" -m experiments.strategy_traces.local_runs add "outputs/$run" --method "$method" | tail -1
  if [ "$k" -gt 1 ]; then patterns+=("$method-p*/$short/seed$seed"); else patterns+=("$method/$short/seed$seed"); fi
  echo "$run $envcfg $k $seed" >> "$EVALQ"
done
nice -n 5 "$PY" -m experiments.strategy_traces.record "${patterns[@]}" \
  --data $L --out $T --instances $(seq 0 49) "${countargs[@]}" --no-video --timeout 7200 --jobs "${TRACE_JOBS:-8}" 2>&1 \
  | grep -E "instance 0|Error|Traceback" | sed -E 's/\{.*solved.: ([A-Za-z]+).*-> /solved=\1 -> /'

trace() { ls -d "$T/$1/$short/seed$2"/commit*/inst0$suffix 2>/dev/null | sort -V | tail -1; }
grid() {  # title out item... (item = method:seed:label)
  local title="$1" out="$2"; shift 2
  local tile=(--tile-width 640 --tile-height 480) args=() labels=()
  [ $# -gt 3 ] && tile=(--tile-width 480 --tile-height 360)
  for item in "$@"; do
    IFS=: read -r method seed text <<< "$item"
    args+=("$(trace "$method" "$seed")"); labels+=("$text")
  done
  "$PY" -m experiments.strategy_traces.ghost_annotated --layout grid "${tile[@]}" \
    "${args[@]}" -o "$V/$out" --labels "${labels[@]}" --title "$title" 2>&1 \
    | grep -E "video ->|Error|Traceback"
}
# the videos of the Opus runs have no model in their names
of_model=""; [ "$STUDY_MODEL" != opus55 ] && of_model="_$STUDY_MODEL"
objs=""; [ "$count" != none ] && objs=" ($count objects)"
for item in "$@"; do
  IFS=: read -r run method k seed <<< "$item"
  if [ "$k" -gt 1 ]; then
    items=(); for i in $(seq 1 "$k"); do items+=("$method-p$i:$seed:approach_$i"); done
    tag="${method#"$STUDY_MODEL"-div}"
    grid "$short: one run asked for $k different strategies$objs" \
      "${short}_diverse${tag}${of_model}_grid.mp4" "${items[@]}"
  fi
done
# Grids of the first 3, 5, 7 and 10 single runs, once they all exist.
SEEDS=(42 424 4422 444 4242 222 24 2424 4224 2244)
for n in 3 5 7 10; do
  singles=()
  for s in "${SEEDS[@]:0:$n}"; do
    [ -d "$L/runs/$STUDY_MODEL/$short/seed$s" ] && singles+=("$STUDY_MODEL:$s:seed $s")
  done
  if [ ${#singles[@]} -eq "$n" ] && [ ! -f "$V/${short}_single${n}${of_model}_grid.mp4" ]; then
    grid "$short: $n independent single-policy runs$objs" "${short}_single${n}${of_model}_grid.mp4" "${singles[@]}"
  fi
done
echo "$(date +%H:%M) post-processed $short: $*"

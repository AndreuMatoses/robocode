#!/usr/bin/env bash
# A small comparison of another model with the Opus 5.5 study runs: K=1 runs with
# the study settings except the backend and the image, then the full evaluation.
#
# Usage: model_test.sh <backend> <image> <tag> <parallel> <env config>:<label>:<seed> ...
#   backend: a file of experiments/conf/approach/backend (claude_opus56)
#   tag: the model part of the run folder, outputs/<label>-<tag>-r<seed>
#   CLAUDE_TOKEN_FILE (environment): the Claude account.
#   TEST_FREE_GB (environment): free host memory to start an agent (default 16).
# Example:
#   model_test.sh claude_opus56 robocode-strict-blackbox-cc355 opus56 3 \
#       scooppour3d_generalized:scooppour-single:42
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
backend="$1"; image="$2"; tag="$3"; parallel="$4"; shift 4
cd "$REPO"
one() {
  IFS=: read -r env label seed <<< "$1"
  local name="${label}-${tag}-r${seed}"
  [ -f "outputs/${name}/results.json" ] || {
    MIN_HOST_FREE_GB="${TEST_FREE_GB:-16}" wait_for_agent_resources
    echo "$(date '+%F %T') start ${name} (host free $(host_free_gb) GB)"
    CLAUDE_CODE_OAUTH_TOKEN="$(cat "$CLAUDE_TOKEN_FILE")" ROBOCODE_CONTAINER_MEMORY=16g \
    "$PY" experiments/run_experiment.py \
      approach=agentic approach/backend="${backend}" approach.num_policies=1 \
      approach.max_budget_usd=15 \
      environment="${env}" primitive_level=none \
      approach.container_backend=docker \
      approach.blackbox=true approach.blackbox_strict=true strict_image="${image}" \
      batch_env.agent=true batch_env.eval=true batch_env.max_worlds=512 \
      replicate_seed="${seed}" eval_seed="$(cat "$EVAL_SEED_FILE")" \
      num_eval_tasks=10 eval_timeout=60 determinism_check_num_episodes=0 \
      hydra.run.dir="outputs/${name}" > "outputs/${name}.log" 2>&1
    echo "$(date '+%F %T') agent done ${name} exit=$?"
  }
  [ -f "outputs/${name}/results.json" ] || { echo "FAILED ${name}: no results.json"; return; }
  [ -f "outputs/${name}-fulleval/results.json" ] || \
    "$SCRIPTS/full_eval_worlds.sh" "${name}" "${env}" 1 "${seed}"
}
running=0
for job in "$@"; do
  one "$job" &
  running=$((running + 1))
  if [ "$running" -ge "$parallel" ]; then wait -n; running=$((running - 1)); fi
  sleep 120
done
wait
echo "$(date '+%F %T') MODEL_TEST_FINISHED"

#!/usr/bin/env bash
# Continue the agent session of an earlier run with a new budget, in a copy of its
# sandbox (outputs/<run>-cont). The harness already resumes sessions that end while
# background tasks run; use this for other cases, with a neutral note only.
#
# Usage: run_continue.sh <run> <env config> <k> <budget> <seed> [note file] [override ...]
#   note file: default experiments/continue_notes/interrupted_subagents.md
#   The earlier run needs at least one policy file.
#   PRELIM_EPISODES (environment): as in run_agent.sh
#   CONT_NAME: the folder of the new session (default: <run>-cont)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run="$1"; env="$2"; k="$3"; budget="$4"; seed="$5"; shift 5
note="${1:-experiments/continue_notes/interrupted_subagents.md}"; [ $# -gt 0 ] && shift
cd "$REPO"
wait_for_agent_resources
name="${CONT_NAME:-${run}-cont}"
login_agent
"$PY" experiments/run_experiment.py \
  approach=agentic approach/backend="${BACKEND}" approach.num_policies="${k}" \
  approach.continue_from="outputs/${run}" approach.continue_note_file="${note}" \
  approach.max_budget_usd="${budget}" \
  environment="${env}" primitive_level=none \
  approach.container_backend=docker \
  approach.blackbox=true approach.blackbox_strict=true \
  batch_env.agent=true batch_env.eval=true batch_env.max_worlds=512 \
  replicate_seed="${seed}" eval_seed="$(cat "$EVAL_SEED_FILE")" \
  num_eval_tasks="${PRELIM_EPISODES:-10}" eval_timeout=60 determinism_check_num_episodes=0 \
  ${IMAGE_ARGS[@]+"${IMAGE_ARGS[@]}"} "$@" \
  hydra.run.dir="outputs/${name}" > "outputs/${name}.log" 2>&1
logout_agent
nice -n 10 "$PY" experiments/render_policy_history.py "outputs/${name}" --seed 0 \
  > "outputs/${name}-history.log" 2>&1
echo "$(date +%H:%M) done ${name} (k=${k})"

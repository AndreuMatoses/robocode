#!/usr/bin/env bash
# One agent run (Opus 5.5, strict black box, GPU batch), a short preliminary
# evaluation, then its per-commit videos.
#
# Usage: run_agent.sh <env config> <label> <k> <budget> <seed> [hydra override ...]
#   k = 1: one approach.py; k > 1: approach_1.py ... approach_k.py with
#   "different strategies". The run folder is outputs/<label>-opus55-r<seed>.
# Examples:
#   run_agent.sh scooppour3d_generalized scooppour-single 1 15 42
#   run_agent.sh tossing3d_generalized tossing-diverse10sem 10 50 42 \
#       'approach.diversity_qualifier="semantically different"'
#   run_agent.sh sprout_shelf3d sprout-shelf-single 1 50 42 'strict_extra_packages=[torch]' \
#       strict_image=robocode-strict-blackbox-torch max_steps=3000
# Prints "<time> done <run>" at the end (run_queue.sh and driver.sh read it).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
env="$1"; label="$2"; k="$3"; budget="$4"; seed="$5"; shift 5
cd "$REPO"
wait_for_agent_resources
name="${label}-opus55-r${seed}"
CLAUDE_CODE_OAUTH_TOKEN="$(cat "$CLAUDE_TOKEN_FILE")"
export CLAUDE_CODE_OAUTH_TOKEN
"$PY" experiments/run_experiment.py \
  approach=agentic approach/backend=claude_opus55 approach.num_policies="${k}" \
  approach.max_budget_usd="${budget}" \
  environment="${env}" primitive_level=none \
  approach.container_backend=docker \
  approach.blackbox=true approach.blackbox_strict=true \
  batch_env.agent=true batch_env.eval=true batch_env.max_worlds=512 \
  replicate_seed="${seed}" eval_seed="$(cat "$EVAL_SEED_FILE")" \
  num_eval_tasks=10 eval_timeout=60 determinism_check_num_episodes=0 \
  "$@" \
  hydra.run.dir="outputs/${name}" > "outputs/${name}.log" 2>&1
unset CLAUDE_CODE_OAUTH_TOKEN
nice -n 10 "$PY" experiments/render_policy_history.py "outputs/${name}" --seed 0 \
  > "outputs/${name}-history.log" 2>&1
echo "$(date +%H:%M) done ${name} (k=${k})"

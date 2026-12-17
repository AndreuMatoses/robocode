#!/usr/bin/env bash
# Full held-out evaluation of a finished run (no agent): 100 episodes on the GPU
# batch, 5 worlds per batch (so 20 fixture layouts per count), a contact buffer of
# 512 per world (Rearrange3D overflows the default), and no determinism check.
#
# Like full_eval.sh, but one unstable world does not lose its whole batch
# (eval_worlds.py). REDO_FROM=<results.json> runs only the batches that were lost.
#
# Usage: full_eval_worlds.sh <run> <env config> <k> <seed> [hydra override ...]
#   Writes outputs/<run>-fulleval/results.json.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run="$1"; env="$2"; k="$3"; seed="$4"; shift 4
cd "$REPO"
name="${run}-fulleval"
"$PY" experiments/study_scripts/eval_worlds.py \
  approach=agentic approach/backend=claude_opus55 approach.num_policies="${k}" \
  approach.load_dir="outputs/${run}" \
  environment="${env}" primitive_level=none \
  approach.blackbox=true approach.blackbox_strict=true \
  batch_env.agent=false batch_env.eval=true batch_env.max_worlds=512 \
  batch_env.worlds_per_batch=5 batch_env.nconmax=512 \
  replicate_seed="${seed}" eval_seed="$(cat "$EVAL_SEED_FILE")" \
  num_eval_tasks=100 eval_timeout=60 determinism_check_num_episodes=0 \
  "$@" \
  hydra.run.dir="outputs/${name}" > "outputs/${name}.log" 2>&1
code=$?
echo "$(date +%H:%M) done ${name} exit=${code}"

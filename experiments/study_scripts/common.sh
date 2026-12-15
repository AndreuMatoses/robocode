#!/usr/bin/env bash
# Shared settings of the study scripts. Each script sources this file.
#
# Override with environment variables:
#   STUDY_STATE        queue and progress files (default: <repo>/outputs/study_state)
#   EVAL_SEED_FILE     the private eval seed (default: ~/.config/robocode/eval_seed)
#   CLAUDE_TOKEN_FILE  the Claude OAuth token (default: ~/.config/claude-lab/token)
#   MIN_GPU_FREE_MB    free GPU memory needed to start an agent run (default: 12000)
#   MIN_HOST_FREE_GB   free host memory needed to start an agent run (default: 28)
#   MIN_EVAL_FREE_GB   free host memory needed to start an evaluation (default: 30)

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPTS/../.." && pwd)"
PY="$REPO/.venv/bin/python"
STATE="${STUDY_STATE:-$REPO/outputs/study_state}"
mkdir -p "$STATE"
EVAL_SEED_FILE="${EVAL_SEED_FILE:-$HOME/.config/robocode/eval_seed}"
CLAUDE_TOKEN_FILE="${CLAUDE_TOKEN_FILE:-$HOME/.config/claude-lab/token}"
MIN_GPU_FREE_MB="${MIN_GPU_FREE_MB:-12000}"
MIN_HOST_FREE_GB="${MIN_HOST_FREE_GB:-28}"
MIN_EVAL_FREE_GB="${MIN_EVAL_FREE_GB:-30}"

host_free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

# Wait until an agent run can start without exhausting GPU or host memory. An env
# server that cannot allocate GPU memory crashes the run (SIGSEGV).
wait_for_agent_resources() {
  until [ "$(gpu_free_mb)" -ge "$MIN_GPU_FREE_MB" ] \
    && [ "$(host_free_gb)" -ge "$MIN_HOST_FREE_GB" ]; do
    sleep 60
  done
}

wait_for_eval_resources() {
  until [ "$(host_free_gb)" -ge "$MIN_EVAL_FREE_GB" ]; do sleep 60; done
}

# Filter the noisy lines of Warp, MuJoCo and Filament out of a log stream.
quiet() {
  grep -vE "Module |Warp|^\s*$|FEngine|Vulkan|Backend|physical|CircularBuffer"
}

#!/usr/bin/env bash
# Shared settings of the study scripts. Each script sources this file.
#
# Override with environment variables:
#   STUDY_MODEL        the model, a tag of models.txt (default: opus55)
#   STUDY_STATE        queue and progress files (default: <repo>/outputs/study_state,
#                      and study_state_<model> for another model than opus55)
#   EVAL_SEED_FILE     the private eval seed (default: ~/.config/robocode/eval_seed)
#   CLAUDE_TOKEN_FILE  the Claude OAuth token (default: ~/.config/claude-lab/token)
#   CODEX_ACCOUNT_FILE the Codex account of a codex model (default: models.txt)
#   MIN_GPU_FREE_MB    free GPU memory needed to start an agent run (default: 12000)
#   MIN_HOST_FREE_GB   free host memory needed to start an agent run (default: 28)
#   MIN_EVAL_FREE_GB   free host memory needed to start an evaluation (default: 30)

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPTS/../.." && pwd)"
PY="$REPO/.venv/bin/python"
STUDY_MODEL="${STUDY_MODEL:-opus55}"
export STUDY_MODEL
model_row="$(grep "^${STUDY_MODEL}:" "$SCRIPTS/models.txt")" \
  || { echo "STUDY_MODEL=$STUDY_MODEL is not in models.txt" >&2; exit 1; }
IFS=: read -r _ BACKEND PROVIDER MODEL_IMAGE MODEL_ACCOUNT <<< "$model_row"
IMAGE_ARGS=()
[ -n "$MODEL_IMAGE" ] && IMAGE_ARGS=("strict_image=$MODEL_IMAGE")
if [ "$STUDY_MODEL" = opus55 ]; then
  STATE="${STUDY_STATE:-$REPO/outputs/study_state}"
else
  STATE="${STUDY_STATE:-$REPO/outputs/study_state_$STUDY_MODEL}"
fi
mkdir -p "$STATE"
EVAL_SEED_FILE="${EVAL_SEED_FILE:-$HOME/.config/robocode/eval_seed}"
CLAUDE_TOKEN_FILE="${CLAUDE_TOKEN_FILE:-$HOME/.config/claude-lab/token}"
MIN_GPU_FREE_MB="${MIN_GPU_FREE_MB:-12000}"
MIN_HOST_FREE_GB="${MIN_HOST_FREE_GB:-28}"
MIN_EVAL_FREE_GB="${MIN_EVAL_FREE_GB:-30}"

# Give the account of the model to the next agent run, and take it away again. The
# Codex login file stays where it is; the harness copies it without its refresh token.
login_agent() {
  if [ "$PROVIDER" = claude ]; then
    CLAUDE_CODE_OAUTH_TOKEN="$(cat "$CLAUDE_TOKEN_FILE")"
    export CLAUDE_CODE_OAUTH_TOKEN
    return
  fi
  local account="${CODEX_ACCOUNT_FILE:-${MODEL_ACCOUNT/#\~/$HOME}}"
  unset CODEX_API_KEY OPENAI_API_KEY
  [ -s "$account" ] || { echo "no Codex account in $account (codex_login.sh)" >&2; exit 1; }
  if [ "$(basename "$account")" = auth.json ]; then
    CODEX_HOME="$(dirname "$account")"
    export CODEX_HOME
  else
    CODEX_API_KEY="$(cat "$account")"
    export CODEX_API_KEY
  fi
}
logout_agent() { unset CLAUDE_CODE_OAUTH_TOKEN CODEX_API_KEY CODEX_HOME; }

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

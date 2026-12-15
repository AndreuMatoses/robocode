#!/usr/bin/env bash
# Build the strict-blackbox image. With --torch, build the variant
# robocode-strict-blackbox-torch (CPU PyTorch); with --torch-cuda, the variant
# robocode-strict-blackbox-torch-cuda (CUDA PyTorch, for agent_gpu=true runs).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TAG="robocode-strict-blackbox"
EXTRA_PIP=""
# PyTorch 2.7.1: the first version with wheels for Blackwell GPUs (CUDA 12.8).
# The host needs the same version (CPU wheel) for the evaluation workers.
if [ "${1:-}" = "--torch" ]; then
    # CPU wheel, for runs whose agent container has no GPU.
    TAG="robocode-strict-blackbox-torch"
    EXTRA_PIP="torch==2.7.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu"
elif [ "${1:-}" = "--torch-cuda" ]; then
    # CUDA wheel, for runs with agent_gpu=true (docker run --gpus all).
    TAG="robocode-strict-blackbox-torch-cuda"
    EXTRA_PIP="torch==2.7.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128"
fi

echo "Building ${TAG} from ${REPO_ROOT} ..."
docker build \
    --tag "${TAG}" \
    --file "${REPO_ROOT}/docker/Dockerfile.strict-blackbox" \
    --build-arg "USER_UID=$(id -u)" \
    --build-arg "USER_GID=$(id -g)" \
    --build-arg "STRICT_EXTRA_PIP=${EXTRA_PIP}" \
    "${REPO_ROOT}"
echo "Done. Image tagged: ${TAG}"

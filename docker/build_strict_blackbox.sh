#!/usr/bin/env bash
# Build the strict-blackbox image. With --torch, build the variant
# robocode-strict-blackbox-torch, which adds CPU PyTorch to the sandbox Python.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TAG="robocode-strict-blackbox"
EXTRA_PIP=""
if [ "${1:-}" = "--torch" ]; then
    TAG="robocode-strict-blackbox-torch"
    # The CPU wheel: the sandbox container has no GPU. The version matches the
    # host, where the evaluation workers load the policy.
    EXTRA_PIP="torch==2.5.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu"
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

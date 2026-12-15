#!/usr/bin/env bash
# Log free host memory, free GPU memory and the number of agent containers every
# 2 minutes (to $STATE/memlog.txt). Stop it with kill.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
while true; do
  echo "$(date +%m-%d_%H:%M) host_free_gb=$(host_free_gb) gpu_free_mb=$(gpu_free_mb)" \
    "containers=$(docker ps -q --filter name=robocode-sandbox | wc -l)" >> "$STATE/memlog.txt"
  sleep 120
done

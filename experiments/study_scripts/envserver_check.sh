#!/usr/bin/env bash
# Print each agent run whose session is still open but whose env server is gone.
# (Since the watchdog fix, such a run stops within seconds; this is a cross-check.)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
servers=$(ps -eo args | grep "[e]nv_server_runtime")
for dir in $(ps -eo args | grep "[r]un_experiment.py" | grep "max_budget_usd" \
    | grep -oE "hydra.run.dir=\S+" | cut -d= -f2); do
  log="$dir.log"
  [ -f "$log" ] || continue
  grep -q "Starting Docker sandbox" "$log" || continue
  grep -q "Docker session done" "$log" && continue
  echo "$servers" | grep -qF "$(basename "$dir")/" || echo "ENV SERVER GONE: $dir"
done

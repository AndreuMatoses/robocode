#!/usr/bin/env bash
# Log in to the Codex account of the study, in a folder of its own, so that it stays
# apart from a personal login in ~/.codex. The CLI comes from the agent image; the host
# needs no Codex. Prints no token.
# Without Docker (a cluster), set CODEX_SIF to the Apptainer image of the agents.
#
# Usage: codex_login.sh login     with a code: open the printed page on any device
#        codex_login.sh browser   with a browser; from another computer, first open
#                                 ssh -L 1455:localhost:1455 <this computer>
#        codex_login.sh status    the kind of login, and how long it is valid
#   STUDY_MODEL (environment): a codex model of models.txt (default: astra63)
#   CODEX_ACCOUNT_FILE (environment): the login file (default: models.txt). For a
#                                 second account: ~/.config/codex-<name>/auth.json
#
# Log in on each computer. Do not copy auth.json to another one: a login has a refresh
# token that works once, so two copies make each other invalid. "share" makes a copy
# that is safe: it has no refresh token and ends with the access token (about 10 days).
#        codex_login.sh share <ssh host>   put such a copy in the same file there
set -eu
STUDY_MODEL="${STUDY_MODEL:-astra63}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ "$PROVIDER" = codex ] || { echo "$STUDY_MODEL is not a codex model"; exit 1; }
account="${CODEX_ACCOUNT_FILE:-${MODEL_ACCOUNT/#\~/$HOME}}"
home="$(dirname "$account")"
# A checkout without its environment (a cluster login node) uses the system Python:
# codex_auth.py needs only the standard library, so it is loaded as a file.
[ -x "$PY" ] || PY=python3
AUTH_PY="$REPO/src/robocode/utils/codex_auth.py"
codex() {
  mkdir -p "$home"; chmod 700 "$home"
  if [ -n "${CODEX_SIF:-}" ]; then
    apptainer exec --cleanenv --no-home --env CODEX_HOME=/codex-home \
      --bind "$home:/codex-home" --pwd /tmp "$CODEX_SIF" codex "$@"
    chmod 600 "$home/auth.json"
    return
  fi
  docker run --rm -it --network host --user "$(id -u):$(id -g)" --entrypoint codex \
    -e HOME=/tmp -e CODEX_HOME=/codex-home -v "$home:/codex-home" -w /tmp "$MODEL_IMAGE" "$@"
  chmod 600 "$home/auth.json"
}
case "${1:-}" in
  login) codex login --device-auth ;;
  browser) codex login ;;
  status) ;;
  share)
    host="${2:?the ssh host}"; there="${account/#$HOME\//}"
    copy="$(mktemp -d)"; trap 'rm -rf "$copy"' EXIT
    "$PY" -c 'import runpy, sys; from pathlib import Path
runpy.run_path(sys.argv[1])["copy_auth"](Path(sys.argv[2]), Path(sys.argv[3]))' \
      "$AUTH_PY" "$account" "$copy/auth.json"
    ssh "$host" "umask 077; mkdir -p '$(dirname "$there")'; cat > '$there.part'; mv '$there.part' '$there'" \
      < "$copy/auth.json"
    echo "copied to $host:$there (without the refresh token)"
    ;;
  *) sed -n '2,21p' "$0"; exit 1 ;;
esac
"$PY" - "$AUTH_PY" "$home/auth.json" <<'EOF'
import json, runpy, sys
from pathlib import Path
login_hours_left = runpy.run_path(sys.argv[1])["login_hours_left"]
path = Path(sys.argv[2])
if not path.exists():
    sys.exit(f"no login in {path}")
auth = json.loads(path.read_text())
left = login_hours_left(path)
print(f"{path}: login with {auth.get('auth_mode') or 'an API key'}")
if left is not None:
    print(f"valid for {left:.0f} hours; log in again before it ends")
EOF

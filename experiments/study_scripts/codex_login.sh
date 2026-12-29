#!/usr/bin/env bash
# Log in to the Codex account of the study, in a folder of its own, so that it stays
# apart from a personal login in ~/.codex. The CLI comes from the agent image; the host
# needs no Codex. Prints no token.
#
# Usage: codex_login.sh login     with a code: open the printed page on any device
#        codex_login.sh browser   with a browser; from another computer, first open
#                                 ssh -L 1455:localhost:1455 <this computer>
#        codex_login.sh status    the kind of login, and how long it is valid
#   STUDY_MODEL (environment): a codex model of models.txt (default: astra63)
#   CODEX_ACCOUNT_FILE (environment): the login file (default: models.txt)
#
# Log in on each computer. Do not copy auth.json to another one: a login has a refresh
# token that works once, so two copies make each other invalid.
set -eu
STUDY_MODEL="${STUDY_MODEL:-astra63}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ "$PROVIDER" = codex ] || { echo "$STUDY_MODEL is not a codex model"; exit 1; }
account="${CODEX_ACCOUNT_FILE:-${MODEL_ACCOUNT/#\~/$HOME}}"
home="$(dirname "$account")"
codex() {
  mkdir -p "$home"; chmod 700 "$home"
  docker run --rm -it --network host --user "$(id -u):$(id -g)" --entrypoint codex \
    -e HOME=/tmp -e CODEX_HOME=/codex-home -v "$home:/codex-home" -w /tmp "$MODEL_IMAGE" "$@"
  chmod 600 "$home/auth.json"
}
case "${1:-}" in
  login) codex login --device-auth ;;
  browser) codex login ;;
  status) ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac
PYTHONPATH="$REPO/src" "$PY" - "$home/auth.json" <<'EOF'
import json, sys
from pathlib import Path
from robocode.utils.codex_auth import login_hours_left
path = Path(sys.argv[1])
if not path.exists():
    sys.exit(f"no login in {path}")
auth = json.loads(path.read_text())
left = login_hours_left(path)
print(f"{path}: login with {auth.get('auth_mode') or 'an API key'}")
if left is not None:
    print(f"valid for {left:.0f} hours; log in again before it ends")
EOF

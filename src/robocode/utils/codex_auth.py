"""Isolated Codex authentication used by experiment CLI processes."""

from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def host_codex_home() -> Path:
    """Return the operator's Codex home."""
    return Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))).expanduser()


# In place of the refresh token in the copies of a ChatGPT login.
WITHHELD = "withheld"


def login_hours_left(auth_file: Path) -> float | None:
    """How long the access token of a ChatGPT login is valid (None: not such a login).

    Agents get a copy without the refresh token (``copy_auth``), so this must be longer
    than a run."""
    auth = json.loads(auth_file.read_text(encoding="utf-8"))
    token = (auth.get("tokens") or {}).get("access_token")
    if auth.get("OPENAI_API_KEY") or not token:
        return None
    try:
        body = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        return (float(claims["exp"]) - time.time()) / 3600
    except (IndexError, KeyError, TypeError, ValueError, binascii.Error):
        return None


def copy_auth(source: Path, target: Path) -> None:
    """Copy a login without its refresh token.

    A refresh token works once: the first CLI that uses it makes the token of every
    other copy, and of the login on the host, invalid. Only the host refreshes."""
    auth = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(auth.get("tokens"), dict) and auth["tokens"].get("refresh_token"):
        auth["tokens"]["refresh_token"] = WITHHELD
    target.touch(mode=0o600)
    target.write_text(json.dumps(auth), encoding="utf-8")
    target.chmod(0o600)


def sandbox_codex_sessions(sandbox_dir: Path) -> Path:
    """Return the persistent session directory for one experiment sandbox."""
    sessions = sandbox_dir / ".agent_sessions" / "codex"
    sessions.mkdir(parents=True, exist_ok=True)
    return sessions


@contextmanager
def throwaway_codex_home() -> Iterator[Path]:
    """Yield a writable Codex home containing only copied authentication."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="robocode-codex-"))
    try:
        auth = host_codex_home() / "auth.json"
        if not auth.is_file():
            raise RuntimeError(
                f"No Codex credentials at {auth}. Run `codex login` on the host, "
                "or set CODEX_API_KEY."
            )
        copy_auth(auth, tmp_dir / "auth.json")
        yield tmp_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@contextmanager
def sandbox_codex_home(sandbox_dir: Path) -> Iterator[Path]:
    """Yield a resumable local Codex home without retaining credentials."""
    codex_home = sandbox_dir / ".agent_home" / "codex"
    codex_home.mkdir(parents=True, exist_ok=True)
    sessions = codex_home / "sessions"
    if not sessions.exists():
        sessions.symlink_to(
            sandbox_codex_sessions(sandbox_dir), target_is_directory=True
        )
    if os.environ.get("CODEX_API_KEY"):
        yield codex_home
        return
    auth = codex_home / "auth.json"
    source = host_codex_home() / "auth.json"
    if not source.is_file():
        raise RuntimeError(
            f"No Codex credentials at {source}. Run `codex login` on the host, "
            "or set CODEX_API_KEY."
        )
    copy_auth(source, auth)
    try:
        yield codex_home
    finally:
        auth.unlink(missing_ok=True)

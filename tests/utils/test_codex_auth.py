"""Tests for isolated Codex credentials and sessions."""

import base64
import json
import time
from pathlib import Path

from robocode.utils.codex_auth import (
    WITHHELD,
    login_hours_left,
    sandbox_codex_home,
    throwaway_codex_home,
)


def test_throwaway_codex_home_copies_only_auth(tmp_path: Path, monkeypatch) -> None:
    """Copy credentials without exposing host configuration or sessions."""
    host_home = tmp_path / "host"
    host_home.mkdir()
    (host_home / "auth.json").write_text(json.dumps({"tokens": {}}))
    (host_home / "config.toml").write_text("model = 'private'")
    (host_home / "sessions").mkdir()
    monkeypatch.setenv("CODEX_HOME", str(host_home))

    with throwaway_codex_home() as staged:
        assert {path.name for path in staged.iterdir()} == {"auth.json"}


def test_local_codex_home_retains_sessions_not_auth(
    tmp_path: Path, monkeypatch
) -> None:
    """Keep sandbox sessions while removing temporary credentials."""
    host_home = tmp_path / "host"
    host_home.mkdir()
    (host_home / "auth.json").write_text(json.dumps({"tokens": {}}))
    monkeypatch.setenv("CODEX_HOME", str(host_home))
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()

    with sandbox_codex_home(sandbox) as codex_home:
        assert (codex_home / "auth.json").is_file()
        assert (codex_home / "sessions").is_symlink()

    assert not (codex_home / "auth.json").exists()
    assert (sandbox / ".agent_sessions" / "codex").is_dir()


def _jwt(exp: float) -> str:
    body = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode()
    return f"e30.{body.rstrip('=')}.sig"


def test_copies_have_no_refresh_token(tmp_path: Path, monkeypatch) -> None:
    """A refresh in a container would make the login on the host invalid."""
    auth = {"tokens": {"access_token": "access", "refresh_token": "once-only"}}
    (tmp_path / "auth.json").write_text(json.dumps(auth))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    with throwaway_codex_home() as staged:
        copied = json.loads((staged / "auth.json").read_text())["tokens"]
        assert (staged / "auth.json").stat().st_mode & 0o777 == 0o600
    assert copied == {"access_token": "access", "refresh_token": WITHHELD}
    assert json.loads((tmp_path / "auth.json").read_text()) == auth


def test_login_hours_left(tmp_path: Path) -> None:
    """The access token says how long a login is valid; an API key has no end."""
    file = tmp_path / "auth.json"
    file.write_text(json.dumps({"tokens": {"access_token": _jwt(time.time() + 7200)}}))
    left = login_hours_left(file)
    assert left is not None and 1.9 < left <= 2.0
    file.write_text(json.dumps({"OPENAI_API_KEY": "key", "tokens": None}))
    assert login_hours_left(file) is None

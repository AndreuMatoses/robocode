"""A Codex session that too many requests (429) or a server error stops: the broker
waits it out, the harness resumes the session, and no unfinished run is accepted."""

import http.client
import json
import socket
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from robocode.utils import model_broker as mb
from robocode.utils.backends.codex import CodexBackend, last_turn_failed

ERROR = (
    "exceeded retry limit, last status: 429 Too Many Requests. Try again later. "
    "If this keeps happening, check your provider's rate limits."
)
FAILED: list[dict] = [
    {"type": "turn.started"},
    {"type": "error", "message": ERROR},
    {"type": "turn.failed", "error": {"message": ERROR}},
]
RESUMED: list[dict] = [
    {"type": "turn.started"},
    {"type": "turn.completed", "usage": {}},
]


def _lines(events: list[dict]) -> list[str]:
    return [json.dumps(event) + "\n" for event in events]


@pytest.mark.parametrize(
    "events, expected",
    [
        (FAILED, True),
        (FAILED + RESUMED, False),
        ([{"type": "error", "message": "last status: 503 Unavailable"}], True),
        ([{"type": "error", "message": "Reconnecting... 1/5 (429)"}], False),
        ([{"type": "error", "message": "last status: 400 Bad Request"}], False),
    ],
)
def test_backend_reports_a_transient_error(events, expected) -> None:
    """Only such an error leads to a pause and a resume of the session."""
    backend = CodexBackend(OmegaConf.create({"model": "gpt-5.6-sol"}))
    proc = MagicMock(returncode=0)
    proc.stdout = iter(_lines(events))
    proc.stderr.read.return_value = ""
    assert backend.parse_stream(proc).api_error_hit is expected


def test_last_turn_failed(tmp_path: Path) -> None:
    """A later turn that completed makes the session good again."""
    stream = tmp_path / "stream.jsonl"
    assert last_turn_failed(stream) is None
    stream.write_text("Firewall\n" + "".join(_lines(FAILED)))
    assert last_turn_failed(stream) == ERROR
    stream.write_text("".join(_lines(FAILED + RESUMED)))
    assert last_turn_failed(stream) is None


class _Answer:
    def __init__(self, status: int, body: bytes, headers: dict[str, str]):
        self.status, self._body, self._headers = status, body, headers

    def getheader(self, name, default=None):
        """One response header."""
        return self._headers.get(name, default)

    def getheaders(self):
        """All response headers."""
        return list(self._headers.items())

    def read(self, _size):
        """The rest of the body."""
        body, self._body = self._body, b""
        return body

    read1 = read


def _ask(tmp_path: Path, monkeypatch: Any, answers: list[Any]) -> Any:
    """The answer that an agent gets, the waits, and the audit log of the broker."""
    waits: list[float] = []
    left = iter(answers)

    class Connection:
        """A provider that gives the *answers* in turn."""

        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            """Nothing is sent."""

        def getresponse(self):
            """The next answer."""
            return _Answer(*next(left))

        def close(self):
            """Nothing to close."""

    class Agent(http.client.HTTPConnection):
        """A client on the Unix socket of the broker."""

        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(5)
            self.sock.connect(self.host)

    monkeypatch.setattr(mb.time, "sleep", waits.append)
    provider = mb.BrokerUpstream("responses", "api.openai.com", "/v1", {})
    with mb.model_broker(tmp_path, provider, tmp_path / "audit.jsonl") as path:
        agent = Agent(str(path))
        with monkeypatch.context() as patch:
            patch.setattr(mb.http.client, "HTTPSConnection", Connection)
            body = json.dumps({"model": "m", "input": "hi", "stream": True})
            agent.request("POST", "/v1/responses", body=body)
            response = agent.getresponse()
            got = (response.status, response.read())
    log = [json.loads(x) for x in (tmp_path / "audit.jsonl").read_text().splitlines()]
    return got, waits, [(x["status"], x["reason"]) for x in log]


BUSY = (429, b'{"error":{"type":"rate_limit_exceeded"}}', {"Retry-After": "7"})


def test_broker_waits_out_too_many_requests(tmp_path, monkeypatch) -> None:
    """The agent sees only the good answer; the wait is what the server asked for."""
    good: Any = (200, b"data: ok\n\n", {})
    got, waits, log = _ask(tmp_path, monkeypatch, [BUSY, (503, b"", {}), good])
    assert got == (200, b"data: ok\n\n")
    assert len(waits) == 2 and waits[0] >= 7 and waits[1] >= 8
    assert log == [(429, "retried"), (503, "retried"), (200, "forwarded")]


def test_broker_passes_a_usage_limit_on(tmp_path, monkeypatch) -> None:
    """An account at its usage limit does not recover in minutes: no wait."""
    body = b'{"error":{"type":"usage_limit_reached","resets_at":1}}'
    got, waits, _ = _ask(tmp_path, monkeypatch, [(429, body, {})])
    assert got == (429, body) and not waits


def test_broker_gives_up_in_time(tmp_path, monkeypatch) -> None:
    """The harness takes over when the provider stays busy."""
    got, waits, log = _ask(tmp_path, monkeypatch, [BUSY] * 50)
    assert got[0] == 429 and sum(waits) <= mb.RETRY_WAIT_S
    assert log[-1] == (429, "forwarded") and len(waits) >= 4

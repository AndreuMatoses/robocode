"""The time of a Codex session: model wait, experiments and other tools."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from robocode.utils.backends.codex import time_split

T0 = 1_800_000_000


def _event(second: float, payload: dict) -> str:
    stamp = datetime.fromtimestamp(T0 + second, timezone.utc).isoformat()
    return json.dumps({"timestamp": stamp, "type": "x", "payload": payload}) + "\n"


def _call(name: str, call_id: str, start: float, end: float) -> str:
    return _event(
        start, {"type": "custom_tool_call", "name": name, "call_id": call_id}
    ) + _event(end, {"type": "custom_tool_call_output", "call_id": call_id})


def _command(text: str, start: float, end: float) -> str:
    item = {"type": "CommandExecution", "command": ["/bin/bash", "-lc", text]}
    return _event(
        end,
        {
            "type": "item_completed",
            "item": item,
            "started_at_ms": (T0 + start) * 1000,
            "completed_at_ms": (T0 + end) * 1000,
        },
    )


def _split(root: Path, since: float = 0.0) -> tuple[float, float, float]:
    found = time_split(root, since)
    assert found is not None
    return (
        found["model_wait_time_s"],
        found["experiment_time_s"],
        found["other_tool_time_s"],
    )


def test_time_split(tmp_path) -> None:
    """The three parts add up to the time from the first to the last event."""
    (tmp_path / "main.jsonl").write_text(
        _event(0, {"type": "task_started"})
        + _call("exec", "a", 10, 30)
        + _command("py=/opt/bin/python; ls; $py -u test_approach.py", 10, 25)
        + _call("spawn_agent", "b", 40, 45)
        + _call("exec", "c", 50, 54)
        + _command("ls -la", 50, 54)
        + _event(100, {"type": "task_complete"}),
        encoding="utf-8",
    )
    assert _split(tmp_path) == pytest.approx((76, 15, 9))
    assert _split(tmp_path, since=T0 + 35) == pytest.approx((56, 0, 4))
    # a tool of a subagent at the same time counts once
    (tmp_path / "sub.jsonl").write_text(
        _call("exec", "d", 20, 35) + _command("for i in 1; do python t.py", 20, 35)
    )
    assert _split(tmp_path) == pytest.approx((71, 25, 4))


def test_time_split_background_and_no_events(tmp_path) -> None:
    """A command that goes on after its tool call is not tool time."""
    assert time_split(tmp_path) is None
    (tmp_path / "main.jsonl").write_text(
        _event(0, {"type": "task_started"})
        + _call("exec", "a", 10, 12)
        + _command("A=1 python test.py > log", 10, 60)
        + _event(100, {"type": "task_complete"})
    )
    assert _split(tmp_path) == pytest.approx((98, 2, 0))

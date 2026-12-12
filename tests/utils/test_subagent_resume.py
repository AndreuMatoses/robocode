"""The harness resumes a session that ended while background tasks ran."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from robocode.utils import rate_limit
from robocode.utils.backends import DEFAULT_BACKEND_CFG
from robocode.utils.backends.claude import ClaudeBackend
from robocode.utils.rate_limit import SUBAGENT_RESUME_PROMPT, run_with_rate_limit_retry
from robocode.utils.sandbox_types import GenerationMetrics, SandboxConfig, SandboxResult

REPO = Path(__file__).resolve().parents[2]


def _assistant(text: str) -> dict:
    return {
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": text}]},
    }


def _killed(task_id: str) -> dict:
    return {
        "type": "system",
        "subtype": "task_updated",
        "task_id": task_id,
        "patch": {"status": "killed"},
    }


def _result(cost: float) -> dict:
    return {"type": "result", "subtype": "success", "total_cost_usd": cost}


def _parse(events: list[dict]) -> int:
    proc = MagicMock(spec=subprocess.Popen)
    proc.stdout = iter(json.dumps(event) + "\n" for event in events)
    proc.stderr = MagicMock()
    proc.stderr.read.return_value = ""
    proc.returncode = 0
    return (
        ClaudeBackend(DEFAULT_BACKEND_CFG)
        .parse_stream(proc)
        .interrupted_background_tasks
    )


def test_stream_with_tasks_stopped_after_the_last_message_is_interrupted() -> None:
    """The pattern of the interrupted runs: final message, stopped tasks, result."""
    events = [
        _assistant(
            "The calibration agent is still running. I'll continue once it "
            "reports back."
        ),
        _result(1.8),
        _killed("agent-1"),
        _killed("shell-1"),
    ]
    assert _parse(events) == 2


def test_task_stopped_before_the_final_result_is_also_detected() -> None:
    """A run where the CLI stopped the subagent just before its final result."""
    events = [
        _assistant(
            "The subagent is still running. I'll pick back up when it finishes."
        ),
        _killed("agent-1"),
        _result(7.6),
    ]
    assert _parse(events) == 1


def test_task_that_the_agent_stops_itself_is_not_an_interruption() -> None:
    """The agent stops a task and goes on working: a normal session."""
    events = [
        _assistant("Stopping the old sweep."),
        _killed("shell-1"),
        _assistant("All policies are committed."),
        _result(12.0),
    ]
    assert _parse(events) == 0


def _interrupted(cost: float, turns: int, tasks: int = 1) -> SandboxResult:
    return SandboxResult(
        success=False,
        output_file=None,
        error="Output file not found: approach.py",
        total_cost_usd=cost,
        interrupted_background_tasks=tasks,
        generation_metrics=GenerationMetrics(
            num_turns=turns, num_tool_calls=turns, wall_time_s=60.0
        ),
    )


def _done(cost: float, turns: int, path: Path) -> SandboxResult:
    return SandboxResult(
        success=True,
        output_file=path,
        error=None,
        total_cost_usd=cost,
        generation_metrics=GenerationMetrics(
            num_turns=turns, num_tool_calls=turns, wall_time_s=100.0
        ),
    )


def _run(results: list[SandboxResult], tmp_path: Path, monkeypatch, **cfg):
    queue = iter(results)
    captured: list[SandboxConfig] = []

    async def fake_run(config: SandboxConfig, _backend) -> SandboxResult:
        captured.append(config)
        return next(queue)

    monkeypatch.setattr(rate_limit, "run_agent_in_sandbox", fake_run)
    monkeypatch.setattr(
        rate_limit.time,
        "sleep",
        lambda _s: (_ for _ in ()).throw(AssertionError("must not sleep")),
    )
    config = SandboxConfig(sandbox_dir=tmp_path, prompt="the task", **cfg)
    backend = None
    final = run_with_rate_limit_retry(None, config, backend=backend)  # type: ignore
    return final, captured


def test_interrupted_session_resumes_with_the_remaining_budget(
    tmp_path: Path, monkeypatch
) -> None:
    """Claude's cost is cumulative, so the remaining budget is max - latest total."""
    approach = tmp_path / "approach.py"
    approach.write_text("x = 1\n")
    final, captured = _run(
        [
            _interrupted(1.8, turns=18),
            _interrupted(9.0, turns=40),
            _done(30.0, 90, approach),
        ],
        tmp_path,
        monkeypatch,
        max_budget_usd=50.0,
    )
    assert len(captured) == 3
    assert not captured[0].resume_previous_session
    for resumed in captured[1:]:
        assert resumed.resume_previous_session
        assert resumed.prompt == SUBAGENT_RESUME_PROMPT
    assert captured[1].max_budget_usd == pytest.approx(48.2)
    assert captured[2].max_budget_usd == pytest.approx(41.0)
    assert final.success
    assert final.total_cost_usd == pytest.approx(30.0)
    metrics = final.generation_metrics
    assert metrics is not None
    assert metrics.subagent_resumes == 2
    assert metrics.interrupted_background_tasks == 0
    assert metrics.num_turns == 18 + 40 + 90
    assert metrics.num_tool_calls == 18 + 40 + 90
    assert metrics.wall_time_s == pytest.approx(220.0)
    assert metrics.aborted_cost_usd == 0.0


def test_no_resume_when_too_little_budget_is_left(tmp_path: Path, monkeypatch) -> None:
    """The budget ran out with tasks running: keep the result as it is."""
    final, captured = _run(
        [_interrupted(49.8, turns=300)], tmp_path, monkeypatch, max_budget_usd=50.0
    )
    assert len(captured) == 1
    assert final.generation_metrics is not None
    assert final.generation_metrics.subagent_resumes == 0
    assert final.generation_metrics.interrupted_background_tasks == 1


def test_no_resume_after_a_budget_error(tmp_path: Path, monkeypatch) -> None:
    """A session that the CLI ended for its budget is not resumed."""
    ended = _interrupted(10.0, turns=50)
    assert ended.generation_metrics is not None
    ended = SandboxResult(
        success=False,
        output_file=None,
        error="budget",
        total_cost_usd=10.0,
        interrupted_background_tasks=1,
        generation_metrics=GenerationMetrics(
            num_turns=50, stop_reason="error_max_budget_usd"
        ),
    )
    final, captured = _run([ended], tmp_path, monkeypatch, max_budget_usd=50.0)
    assert len(captured) == 1
    assert final.generation_metrics is not None
    assert final.generation_metrics.subagent_resumes == 0


def test_resumes_are_bounded(tmp_path: Path, monkeypatch) -> None:
    """An agent that keeps waiting for subagents is resumed a bounded number of times."""
    limit = rate_limit._MAX_SUBAGENT_RESUMES  # pylint: disable=protected-access
    results = [_interrupted(1.0 + i, turns=5) for i in range(limit + 1)]
    final, captured = _run(results, tmp_path, monkeypatch, max_budget_usd=50.0)
    assert len(captured) == limit + 1
    assert final.generation_metrics is not None
    assert final.generation_metrics.subagent_resumes == limit
    assert final.generation_metrics.interrupted_background_tasks == 1


def test_turn_budget_is_carried(tmp_path: Path, monkeypatch) -> None:
    """A finite turn limit shrinks by the turns of the interrupted segment."""
    approach = tmp_path / "approach.py"
    approach.write_text("x = 1\n")
    _, captured = _run(
        [_interrupted(2.0, turns=30), _done(5.0, 10, approach)],
        tmp_path,
        monkeypatch,
        max_budget_usd=50.0,
        max_turns=100,
    )
    assert captured[1].max_turns == 70


def test_manual_continuation_note_matches_the_resume_prompt() -> None:
    """Manual and automatic continuations give the agent the same message."""
    note = REPO / "experiments" / "continue_notes" / "interrupted_subagents.md"
    assert note.read_text(encoding="utf-8").strip() == SUBAGENT_RESUME_PROMPT

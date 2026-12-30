"""The study scripts for another model than Opus 5.5."""

import base64
import importlib
import json
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "experiments" / "study_scripts"


@pytest.fixture(name="load")
def _load(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.setenv("STUDY_STATE", str(tmp_path / "state"))

    def load(model: str | None):
        if model is None:
            monkeypatch.delenv("STUDY_MODEL", raising=False)
        else:
            monkeypatch.setenv("STUDY_MODEL", model)
        for name in ("study_models", "scheduler"):
            sys.modules.pop(name, None)
        return importlib.import_module("scheduler")

    yield load
    for name in ("study_models", "scheduler"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("model, tag", [(None, "opus55"), ("astra63", "astra63")])
def test_run_names(load, model, tag) -> None:
    """The model is in the run folder and in the method name."""
    sched = load(model)
    single = sched.Run("p", ["env", "tossing-single", "1", "15", "42"])
    diverse = sched.Run("p", ["env", "tossing-diverse10sem", "10", "50", "42"])
    assert (single.name, single.method) == (f"tossing-single-{tag}-r42", tag)
    assert diverse.name == f"tossing-diverse10sem-{tag}-r42"
    assert diverse.method == f"{tag}-div10sem"
    assert diverse.scenario == "tossing"


def test_unknown_model_stops(load) -> None:
    """A wrong STUDY_MODEL must not run as Opus."""
    with pytest.raises(SystemExit, match="models.txt has"):
        load("gpt")


def test_codex_limits(load, tmp_path) -> None:
    """The fullest window counts, under the names of the Claude events."""
    sched = load("astra63")
    limits = {
        "primary": {"used_percent": 20.0, "window_minutes": 300, "resets_at": 5},
        "secondary": {"used_percent": 80.0, "window_minutes": 10080, "resets_at": 9},
    }
    payload = {"type": "token_count", "rate_limits": limits}
    line = json.dumps({"timestamp": "2", "type": "event_msg", "payload": payload})
    (tmp_path / "a.jsonl").write_text(line + "\n")
    assert sched.codex_limit_event(tmp_path) == {
        "utilization": 0.8,
        "rateLimitType": "seven_day",
        "resetsAt": 9,
        "status": "allowed",
    }


@pytest.mark.parametrize(
    "credit, status",
    [
        ({"has_credits": True, "unlimited": False, "balance": "16823.24"}, "allowed"),
        ({"has_credits": True, "unlimited": False, "balance": "0"}, "rejected"),
        ({"has_credits": False, "unlimited": False, "balance": None}, "rejected"),
        (None, "rejected"),
    ],
)
def test_paid_credits_carry_a_full_limit(load, tmp_path, credit, status) -> None:
    """A full weekly limit stops new runs only when no paid credits are left."""
    sched = load("astra63")
    window = {"used_percent": 100.0, "window_minutes": 10080, "resets_at": 9}
    limits = {"primary": window, "secondary": None, "credits": credit}
    payload = {"type": "token_count", "rate_limits": limits}
    line = json.dumps({"timestamp": "2", "type": "event_msg", "payload": payload})
    (tmp_path / "a.jsonl").write_text(line + "\n")
    assert sched.codex_limit_event(tmp_path)["status"] == status


def test_short_preliminary_evaluation(load) -> None:
    """limits.json shortens it for the named scenarios only."""
    sched = load("astra63")
    scheduler = sched.Scheduler([])
    scheduler.limits["prelim_episodes"] = {"scooppour": 1}
    for label, env in (
        ("scooppour-single", {"PRELIM_EPISODES": "1"}),
        ("scooppour-diverse3", {"PRELIM_EPISODES": "1"}),
        ("sortcluttered-single", {}),
    ):
        run = sched.Run("p", ["env", label, "1", "15", "42"])
        assert scheduler.prelim_env(run) == env


def test_usage_stop(load, tmp_path) -> None:
    """No new run starts from a share of the weekly limit until the limit resets."""
    sched = load("opus56")
    scheduler = sched.Scheduler([])
    file = tmp_path / "claude-personal" / "token"
    file.parent.mkdir()
    file.write_text("x")
    account = str(file)
    scheduler.limits["accounts"] = [account]
    scheduler.limits["usage_stop"] = {account: 0.8}
    run = sched.Run("p", ["env", "dynamo-single", "1", "15", "42"], account=account)
    reset = time.time() + 3600
    events = []
    scheduler.event = events.append
    scheduler.running = lambda stage: [run] if stage == "agent" else []
    for share, resets, expected in (
        (0.79, reset, account),
        (0.8, reset, None),
        (0.75, reset, None),  # an older event of another agent
        (0.02, reset + 9, account),  # the next week
    ):
        week = {"utilization": share, "resetsAt": resets}
        info = {"status": "allowed", "unifiedWindows": {"seven_day": week}}
        sched.last_limit_event = lambda _, info=info: info
        scheduler.watch_usage()
        assert scheduler.pick_account() == expected
    assert sum("no new agent runs" in e for e in events) == 1


def test_no_run_with_a_login_that_ends_soon(load, tmp_path) -> None:
    """Agents cannot refresh their login, so it must last for the whole run."""
    sched = load("astra63")
    scheduler = sched.Scheduler([])
    file = tmp_path / "codex-lab" / "auth.json"
    file.parent.mkdir()
    scheduler.limits["accounts"] = [str(file)]
    for hours, account in ((100, str(file)), (5, None)):
        claims = json.dumps({"exp": time.time() + hours * 3600}).encode()
        body = base64.urlsafe_b64encode(claims).decode().rstrip("=")
        file.write_text(json.dumps({"tokens": {"access_token": f"e30.{body}.s"}}))
        assert scheduler.pick_account() == account


def test_data_set_names_and_keys(load) -> None:
    """The data set takes the runs of every study model, and finds OpenAI keys."""
    load(None)
    hf = importlib.import_module("hf_dataset")
    for method in ("opus55", "opus55-div3-p1", "astra63", "astra63-div10sem-p2"):
        assert hf.REGISTRY_METHOD.match(method)
    assert hf.REGISTRY_METHOD.match("opus56-div10")
    assert not hf.REGISTRY_METHOD.match("opus57")
    secrets = hf.Secrets.__new__(hf.Secrets)
    secrets.tokens, secrets.eval_seed = {"x-token"}, "8675309"
    secrets.batch_seeds, secrets._cache = set(), None
    assert secrets.find(b"key sk-proj-" + b"a" * 48) == "token"
    assert secrets.find(b"no key") is None

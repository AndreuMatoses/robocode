"""Finish an agent run whose session ended well but whose evaluation crashed.

    finish_run.py <run> <env config> <k> <seed> [hydra override ...]

The harness puts the sandbox on ``sys.path`` before it starts its policy workers, so
a scratch file of the agent with the name of a standard module (``timeit.py``) is
imported by the workers and stops them. The policies are complete then, so the run
does not need a new agent session. This script

1. renames such files in the sandbox to ``<name>.py.renamed`` (the git history keeps
   them; it stops if a policy imports one of them),
2. makes the preliminary evaluation again, with the settings of ``run_agent.sh``,
3. writes the ``results.json`` of the run: that evaluation, plus the cost and the
   ``gen_*`` metrics of the session, read from ``stream.jsonl``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf
from study_models import current_model  # type: ignore[import-not-found]

from robocode.utils.backends.claude import ClaudeBackend
from robocode.utils.backends.codex import CodexBackend
from robocode.utils.sandbox import _stream_result_to_sandbox_result

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"
SESSION_END = "Training complete; starting"


def policy_modules(sandbox: Path) -> set[str]:
    """The names that the policies import, through the modules of the sandbox."""
    names: set[str] = set()
    todo = sorted(sandbox.glob("approach*.py"))
    while todo:
        for node in ast.walk(ast.parse(todo.pop().read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                found = {node.module.split(".")[0]}
            else:
                continue
            todo += [
                sandbox / f"{name}.py"
                for name in sorted(found - names)
                if (sandbox / f"{name}.py").exists()
            ]
            names |= found
    return names


def rename_shadowing_files(sandbox: Path) -> list[str]:
    """Rename the scratch files that hide a standard module."""
    files = [p for p in sandbox.glob("*.py") if p.stem in sys.stdlib_module_names]
    used = sorted({p.stem for p in files} & policy_modules(sandbox))
    if used:
        sys.exit(f"a policy imports {used}, which the sandbox hides: not changed")
    for path in files:
        path.rename(path.with_name(path.name + ".renamed"))
    return sorted(p.name for p in files)


def session_seconds(log: str) -> float | None:
    """The time from the first line of the run log to the end of the session."""
    stamp = r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+\]"
    first = re.search(stamp, log, re.MULTILINE)
    ends = re.findall(stamp + r"[^\n]*session done", log, re.MULTILINE)
    if first is None or not ends:
        return None
    start, end = (datetime.fromisoformat(t) for t in (first.group(1), ends[-1]))
    return (end - start).total_seconds()


def main() -> None:
    """Finish one run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("run")
    parser.add_argument("env")
    parser.add_argument("k", type=int)
    parser.add_argument("seed")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    run_dir = OUTPUTS / args.run
    log = (OUTPUTS / f"{args.run}.log").read_text(encoding="utf-8", errors="replace")
    if (run_dir / "results.json").exists():
        sys.exit(f"{args.run} has its results.json")
    if SESSION_END not in log:
        sys.exit(f"the agent session of {args.run} did not end")
    renamed = rename_shadowing_files(run_dir / "sandbox")
    print(f"renamed: {renamed or 'nothing'}", flush=True)

    state = Path(os.environ.get("STUDY_STATE", OUTPUTS / "study_state"))
    work = state / "finish" / args.run
    work.mkdir(parents=True, exist_ok=True)
    seed_file = os.environ.get(
        "EVAL_SEED_FILE", str(Path.home() / ".config" / "robocode" / "eval_seed")
    )
    command = [sys.executable, "experiments/run_experiment.py", "approach=agentic"]
    model = current_model()
    command += [f"approach/backend={model.backend}", f"approach.num_policies={args.k}"]
    command += [f"approach.load_dir={run_dir}", f"environment={args.env}"]
    command += ["primitive_level=none", "approach.blackbox=true"]
    command += ["approach.blackbox_strict=true", "batch_env.agent=false"]
    command += ["batch_env.eval=true", "batch_env.max_worlds=512"]
    command += [f"replicate_seed={args.seed}"]
    command += [f"eval_seed={Path(seed_file).read_text(encoding='utf-8').strip()}"]
    episodes = os.environ.get("PRELIM_EPISODES", "10")
    command += [f"num_eval_tasks={episodes}", "eval_timeout=60"]
    command += ["determinism_check_num_episodes=0", *args.overrides]
    command += [f"hydra.run.dir={work}"]
    if not (work / "results.json").exists():  # else from an earlier attempt
        with open(work.with_suffix(".log"), "w", encoding="utf-8") as out:
            code = subprocess.run(
                command, cwd=REPO, stdout=out, stderr=subprocess.STDOUT, check=False
            ).returncode
        if code:
            sys.exit(f"the preliminary evaluation failed (exit {code}): {work}.log")

    replay = work / "stream_replay.jsonl"  # the parser writes a copy of its input
    with subprocess.Popen(
        ["cat", str(run_dir / "stream.jsonl")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        if model.provider == "codex":  # its usage is in the session files
            config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
            codex = CodexBackend(config.approach.backend)
            codex.attach_sessions(run_dir / "sandbox")
            stream = codex.parse_stream(proc, replay)
        else:
            stream = ClaudeBackend(OmegaConf.create({})).parse_stream(proc, replay)
    replay.unlink(missing_ok=True)
    session = _stream_result_to_sandbox_result(
        stream, run_dir / "sandbox", "approach.py", session_seconds(log)
    )
    assert session.generation_metrics is not None
    results = json.loads((work / "results.json").read_text(encoding="utf-8"))
    results["agent_cost_usd"] = session.total_cost_usd
    results.update(session.generation_metrics.to_dict())
    for key in ("model_wait_time_s", "experiment_time_s", "other_tool_time_s"):
        results[f"gen_{key}"] = None  # the parser measures them during the session
    results["finished_by"] = "finish_run.py"
    results["renamed_sandbox_files"] = renamed
    part = run_dir / "results.json.part"
    part.write_text(json.dumps(results, indent=2), encoding="utf-8")
    part.rename(run_dir / "results.json")
    print(f"cost ${session.total_cost_usd:.2f}, solve rate {results['solve_rate']}")


if __name__ == "__main__":
    main()

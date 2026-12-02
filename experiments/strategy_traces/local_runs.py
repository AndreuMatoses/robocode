"""Register local runs so that ``record.py`` can trace them like dataset runs.

``record.py`` reads runs from the tables of the dataset: ``data/runs/<method>.parquet``
(one row per run) and ``data/commits/<method>.parquet`` (one row per commit). This
script writes the same tables for runs in ``outputs/``, and links each run folder at
``runs/<method>/<env>/seed<N>`` of a local data root. Then:

    python -m experiments.strategy_traces.local_runs add outputs/<run> --method opus55
    uv run python -m experiments.strategy_traces.record 'opus55/*/*' \\
        --data outputs/local_runs_data --instances 0

A run with several policies (``approach.num_policies`` = K) becomes K methods,
``<method>-p1`` ... ``<method>-pK``, one for each policy file. So the K policies of
one run have the same trace layout as K independent runs.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_DATA = REPO / "outputs" / "local_runs_data"
METHOD = re.compile(r"^[a-z0-9-]+$")
_SEP = "\x1f"


def _commits(sandbox: Path) -> list[tuple[str, str, str]]:
    """(sha, author time, subject) of each commit, oldest first."""
    out = subprocess.run(
        ["git", "log", "--reverse", f"--format=%H{_SEP}%aI{_SEP}%s"],
        cwd=str(sandbox),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    commits: list[tuple[str, str, str]] = []
    for line in out.splitlines():
        if line:
            sha, time, subject = line.split(_SEP, 2)
            commits.append((sha, time, subject))
    return commits


def _upsert(path: Path, frame: pd.DataFrame, run_id: str) -> None:
    """Replace the rows of *run_id* in the table at *path* with *frame*."""
    if path.exists():
        old = pd.read_parquet(path)
        frame = pd.concat([old[old.run_id != run_id], frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def register(run_dir: Path, method: str, data: Path) -> list[str]:
    """Register *run_dir*; return its run ids (one per policy file)."""
    run_dir = run_dir.resolve()
    sandbox = run_dir / "sandbox"
    if not (sandbox / ".git").exists():
        raise SystemExit(f"{run_dir}: no sandbox git history")
    if not METHOD.fullmatch(method):
        raise SystemExit("--method must use only a-z, 0-9, and '-'")
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    choices = OmegaConf.load(run_dir / ".hydra" / "hydra.yaml").hydra.runtime.choices
    env_short = str(choices.environment).removesuffix("_generalized").replace("_", "")
    seed = int(cfg.replicate_seed)
    blackbox = bool(cfg.approach.get("blackbox", False))
    strict = bool(cfg.approach.get("blackbox_strict", False))
    num_policies = int(cfg.approach.get("num_policies", 1))
    model = str(cfg.approach.backend.model)
    results_path = run_dir / "results.json"
    results: dict[str, Any] = (
        json.loads(results_path.read_text()) if results_path.exists() else {}
    )
    commits = _commits(sandbox)

    if num_policies > 1:
        files = [f"approach_{i}.py" for i in range(1, num_policies + 1)]
        methods = [f"{method}-p{i}" for i in range(1, num_policies + 1)]
    else:
        files, methods = ["approach.py"], [method]
    per_policy = {p.get("policy_file"): p for p in results.get("policies", [])}

    run_ids = []
    for policy_file, policy_method in zip(files, methods, strict=True):
        run_id = f"{policy_method}/{env_short}/seed{seed}"
        link = data / "runs" / policy_method / env_short / f"seed{seed}"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(run_dir, target_is_directory=True)
        if num_policies > 1:
            solve_rate = per_policy.get(policy_file, {}).get("solve_rate")
        else:
            solve_rate = results.get("solve_rate")
        flags = ("__blackbox__" if blackbox else "") + ("__strict" if strict else "")
        row = {
            "run_id": run_id,
            "archive_path": f"runs/{policy_method}/{env_short}/seed{seed}.tar.gz",
            "experiment_id": f"{policy_method}__{env_short}{flags}",
            "model": model,
            "solve_rate": float("nan") if solve_rate is None else float(solve_rate),
            "policy_file": policy_file if num_policies > 1 else None,
            "num_policies": num_policies,
            "local_run_dir": str(run_dir),
        }
        _upsert(
            data / "data" / "runs" / f"{policy_method}.parquet",
            pd.DataFrame([row]),
            run_id,
        )
        commit_rows = [
            {
                "run_id": run_id,
                "commit_index": i,
                "sha": sha,
                "subject": subject,
                "time": time,
                "reeval_solve_rate": float("nan"),
                "reeval_status": None,
            }
            for i, (sha, time, subject) in enumerate(commits)
        ]
        _upsert(
            data / "data" / "commits" / f"{policy_method}.parquet",
            pd.DataFrame(commit_rows),
            run_id,
        )
        run_ids.append(run_id)
    return run_ids


def main() -> None:
    """Register runs from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="register a run folder")
    add.add_argument("run_dir", type=Path)
    add.add_argument("--method", required=True, help="method name, e.g. opus55-div3")
    add.add_argument("--data", type=Path, default=DEFAULT_LOCAL_DATA)
    args = parser.parse_args()
    for run_id in register(args.run_dir, args.method, args.data):
        print(f"registered {run_id} in {args.data}")


if __name__ == "__main__":
    main()

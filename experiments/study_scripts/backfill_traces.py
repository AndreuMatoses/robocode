"""Record the missing trace instances of finished runs, then their motion files.

The study first recorded instances 0..9 of each policy; it now records 0..49. This
script records, for each run of the scheduler state in the given stages, the
instances below ``--upto`` that its policies lack (last commit, the study count,
``--no-video``, timestep ``auto``), and writes ``motion.npz`` for every new trace
folder. It changes no run state: set the runs to upload again afterwards.

Usage:
    .venv/bin/python experiments/study_scripts/backfill_traces.py \
        [--stages done later] [--upto 50] [--jobs 16] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scheduler as S  # noqa: E402  pylint: disable=wrong-import-position

PY = str(S.REPO / ".venv" / "bin" / "python")


def missing(run: S.Run, upto: int) -> dict[str, list[int]]:
    """Registry pattern of each policy -> the instances it lacks."""
    short, count = S.scenario_row(run.scenario)
    suffix = "" if count == "none" else f"_count{count}"
    out = {}
    for index in range(1, run.k + 1):
        method = run.method if run.k == 1 else f"{run.method}-p{index}"
        seed_dir = S.TRACES / method / short / f"seed{run.seed}"
        commits = sorted(
            seed_dir.glob("commit*"),
            key=lambda p: int("".join(c for c in p.name if c.isdigit()) or -1),
        )
        if not commits:
            continue  # never recorded: post_runs.sh records it
        lack = [
            i
            for i in range(upto)
            if not (commits[-1] / f"inst{i}{suffix}" / "meta.json").exists()
        ]
        if lack:
            out[f"{method}/{short}/seed{run.seed}"] = lack
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stages", nargs="+", default=["done", "later"])
    parser.add_argument("--upto", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    state = json.loads((S.SCHED / "state.json").read_text("utf-8"))
    groups: dict[tuple[str, tuple[int, ...]], list[str]] = defaultdict(list)
    for row in state["runs"].values():
        run = S.Run(**row)
        if run.stage not in args.stages:
            continue
        count = S.scenario_row(run.scenario)[1]
        for pattern, lack in missing(run, args.upto).items():
            groups[(count, tuple(lack))].append(pattern)
    total = sum(len(p) * len(k[1]) for k, p in groups.items())
    print(f"{sum(len(p) for p in groups.values())} policies, {total} traces to record")
    if args.dry_run:
        return
    start = time.time()
    for (count, lack), patterns in groups.items():
        cmd = [PY, "-m", "experiments.strategy_traces.record", *patterns]
        cmd += ["--data", "outputs/local_runs_data", "--out", str(S.TRACES)]
        cmd += ["--instances", *map(str, lack), "--no-video"]
        cmd += ["--jobs", str(args.jobs), "--timeout", str(args.timeout)]
        if count != "none":
            cmd += ["--count", count]
        print(f"record {len(patterns)} policies, {len(lack)} instances", flush=True)
        subprocess.run(["nice", "-n", "5", *cmd], cwd=S.REPO, check=False)
    print(f"recorded in {(time.time() - start) / 60:.0f} min", flush=True)
    new = sorted(
        str(p.parent)
        for p in S.TRACES.glob("*/*/seed*/commit*/inst*/meta.json")
        if not (p.parent / "motion.npz").exists()
    )
    print(f"motion for {len(new)} trace folders", flush=True)
    for i in range(0, len(new), 200):
        subprocess.run(
            [PY, "-m", "experiments.strategy_traces.motion", *new[i : i + 200]],
            cwd=S.REPO,
            check=False,
        )
    print(f"done in {(time.time() - start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()

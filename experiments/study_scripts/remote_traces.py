"""Record the missing traces of runs that are on the Hub only, and upload them.

    H='uv run --no-sync --with huggingface_hub python'
    S=experiments/study_scripts
    $H $S/remote_traces.py record --envs tossing3d scooppour3d --jobs 6
    $H $S/remote_traces.py stage --envs tossing3d scooppour3d --batch <name>
    $H $S/hf_dataset.py upload --batch <name>

Runs of other computers are on the Hub with fewer traces than the study now records
(for example 10 instead of 50 start layouts). ``record`` lists the trace files of the
Hub, downloads the archive of each run that has a policy with fewer traces, registers
it in a registry of its own (``outputs/remote_traces/``), and records the missing
instances with the settings of ``post_runs.sh``: the last commit, ``--no-video``,
physics timestep ``auto``, the count of ``scenarios.txt``. It then writes
``motion.npz`` for each new trace folder. ``stage`` copies the new trace folders to
``outputs/hf_dataset/<batch>/traces/<policy_id>/...``, checks that their commit is the
commit of the traces on the Hub, and removes the seeds; ``hf_dataset.py upload`` then
sends them in one commit (the files of the Hub stay).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

# pylint: disable-next=import-error
from hf_dataset import (  # type: ignore[import-not-found]
    HF_REPO,
    OUT,
    REPO,
    TRACE_INSTANCES,
    Secrets,
    policy_id,
    scrub_tree,
    study_counts,
    verify_tree,
)

WORK = REPO / "outputs" / "remote_traces"
PYTHON = str(REPO / ".venv" / "bin" / "python")
TRACE_FILE = re.compile(r"traces/(?P<pid>.+)/(?P<commit>commit\d+)/inst(?P<k>\d+)[^/]*/trace\.npz$")


def hub_state() -> tuple[dict[str, set[int]], dict[str, set[str]], list[dict]]:
    """The instances and commits of the traces of each policy on the Hub, and the
    rows of the ``runs`` tables."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]
    import pandas as pd  # pylint: disable=import-outside-toplevel

    api = HfApi()
    sha = api.dataset_info(HF_REPO).sha
    files = api.list_repo_files(HF_REPO, repo_type="dataset", revision=sha)
    if any(f.startswith("traces/") and f.endswith(".zip") for f in files):
        raise SystemExit(
            "the data set now has one trace archive per run (traces/<run_id>.zip); "
            "this script knows only the loose trace files from before Dec 26 2026"
        )
    insts: dict[str, set[int]] = defaultdict(set)
    commits: dict[str, set[str]] = defaultdict(set)
    for name in files:
        found = TRACE_FILE.match(name)
        if found and not name.startswith("traces/_scenarios/"):
            insts[found["pid"]].add(int(found["k"]))
            commits[found["pid"]].add(found["commit"])
    tables = [f for f in files if f.startswith("data/runs/") and f.endswith(".parquet")]
    rows: list[dict] = []
    for name in sorted(tables):
        path = hf_hub_download(HF_REPO, name, repo_type="dataset", revision=sha)
        rows += pd.read_parquet(path).to_dict("records")
    print(f"hub {sha[:10]}: {len(insts)} policies with traces, {len(rows)} runs")
    return insts, commits, rows


def wanted(envs: list[str], only: list[str] | None = None) -> list[tuple[dict, list[str], list[int]]]:
    """The runs of *envs* with a policy that misses traces: (run row, policy ids,
    missing instances)."""
    insts, _commits, rows = hub_state()
    out = []
    for row in rows:
        if row["environment"] not in envs or (only and row["run_id"] not in only):
            continue
        k = int(row["num_policies"])
        pids = [policy_id(row["run_id"], k, i) for i in range(1, k + 1)]
        missing = sorted(
            {i for pid in pids for i in TRACE_INSTANCES if i not in insts.get(pid, ())}
        )
        if missing:
            out.append((row, pids, missing))
    return out


def run_folder(row: dict) -> Path:
    return WORK / "runs" / row["run_id"].replace("/", "__")


def fetch(row: dict) -> None:
    """Download and register the run of *row* (once)."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    folder = run_folder(row)
    if not folder.exists():
        archive = hf_hub_download(HF_REPO, row["archive_path"], repo_type="dataset")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            (inner,) = list(Path(tmp).iterdir())
            if not (inner / "sandbox" / ".git").exists() and (inner / "sandbox.bundle").exists():
                subprocess.run(
                    ["git", "clone", "-q", str(inner / "sandbox.bundle"), str(inner / "sandbox.tmp")],
                    check=True,
                )
                (inner / "sandbox.tmp" / ".git").rename(inner / "sandbox" / ".git")
                shutil.rmtree(inner / "sandbox.tmp")
            inner.rename(folder)
    subprocess.run(
        [PYTHON, "-m", "experiments.strategy_traces.local_runs", "add", str(folder),
         "--method", row["method_id"], "--data", str(WORK / "registry")],
        cwd=REPO, check=True, capture_output=True,
    )


def record(envs: list[str], jobs: int, only: list[str] | None = None) -> None:
    todo = wanted(envs, only)
    print(f"{len(todo)} runs, {sum(len(p) for _r, p, _m in todo)} policies to record")
    counts = study_counts()
    groups: dict[tuple, list[str]] = defaultdict(list)
    for row, _pids, missing in todo:
        fetch(row)
        method, env, seed = row["method_id"], row["environment"], row["run_id"].split("/")[-1]
        k = int(row["num_policies"])
        pattern = f"{method}-p*/{env}/{seed}" if k > 1 else f"{method}/{env}/{seed}"
        groups[(counts.get(env), tuple(missing))].append(pattern)
    for (count, missing), patterns in groups.items():
        cmd = [PYTHON, "-m", "experiments.strategy_traces.record", *patterns,
               "--data", str(WORK / "registry"), "--out", str(WORK / "traces"),
               "--instances", *map(str, missing), "--no-video",
               "--timeout", "7200", "--jobs", str(jobs)]
        if count is not None:
            cmd += ["--count", str(count)]
        print(f"record {len(patterns)} runs, count {count}, instances {missing[0]}..{missing[-1]}", flush=True)
        subprocess.run(["nice", "-n", "5", *cmd], cwd=REPO, check=False)
    folders = [str(p.parent) for p in sorted(WORK.glob("traces/*/*/seed*/commit*/inst*/meta.json"))
               if not (p.parent / "motion.npz").exists()]
    for i in range(0, len(folders), 200):
        subprocess.run([PYTHON, "-m", "experiments.strategy_traces.motion", *folders[i:i + 200]],
                       cwd=REPO, check=False, capture_output=True)
    print(f"motion for {len(folders)} trace folders", flush=True)


def stage(envs: list[str], batch: str) -> None:
    insts, commits, rows = hub_state()
    counts = study_counts()
    out = OUT / batch
    if out.exists():
        raise SystemExit(f"{out} exists")
    added, problems = 0, []
    for row in rows:
        env = row["environment"]
        if env not in envs:
            continue
        k = int(row["num_policies"])
        suffix = "" if counts.get(env) is None else f"_count{counts[env]}"
        method, seed = row["method_id"], row["run_id"].split("/")[-1]
        for i in range(1, k + 1):
            pid = policy_id(row["run_id"], k, i)
            need = [n for n in TRACE_INSTANCES if n not in insts.get(pid, ())]
            if not need:
                continue
            rec = WORK / "traces" / (method if k == 1 else f"{method}-p{i}") / env / seed
            got = sorted(rec.glob("commit*"), key=lambda d: int(d.name[6:]))
            hub_commit = sorted(commits.get(pid, ()))
            if not got or (hub_commit and hub_commit != [got[-1].name]):
                problems.append(f"{pid}: commit {got[-1].name if got else None} vs hub {hub_commit}")
                continue
            for n in need:
                src = got[-1] / f"inst{n}{suffix}"
                if not ((src / "meta.json").exists() and (src / "motion.npz").exists()):
                    problems.append(f"{pid}: inst{n} missing")
                    continue
                dst = out / "traces" / pid / src.parent.name / src.name
                shutil.copytree(src, dst, symlinks=False)
                added += 1
    if problems:
        print("PROBLEMS (not staged for upload):", *problems[:40], sep="\n  ")
        raise SystemExit(1)
    if not added:
        raise SystemExit("nothing to stage")
    secrets = Secrets()
    scrub_tree(out / "traces", secrets)
    bad = verify_tree(out, secrets)
    if bad:
        print("SECRETS FOUND; do not upload:", *bad[:20], sep="\n  ")
        raise SystemExit(1)
    (out / "batch.json").write_text(json.dumps({"batch": batch, "traces": added}, indent=2))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"staged {out}: {added} trace folders, {size / 1e9:.2f} GB, {len(problems)} problems; no secrets found")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("record")
    r.add_argument("--envs", nargs="+", required=True)
    r.add_argument("--jobs", type=int, default=6)
    r.add_argument("--runs", nargs="*", help="only these run ids (method/env/seedN)")
    s = sub.add_parser("stage")
    s.add_argument("--envs", nargs="+", required=True)
    s.add_argument("--batch", required=True)
    args = parser.parse_args()
    if args.command == "record":
        record(args.envs, args.jobs, args.runs)
    else:
        stage(args.envs, args.batch)


if __name__ == "__main__":
    main()

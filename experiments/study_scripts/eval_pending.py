"""Full evaluations on other computers, with the Hugging Face data set as the queue.

    H='uv run --no-sync --with huggingface_hub python'
    E=experiments/study_scripts/eval_pending.py

On a computer that evaluates (one process runs one evaluation at a time):

    $H $E seed-code                          # compare with the main computer
    $H $E check                              # evaluate 3 finished runs again
    $H $E run --computer <label> [--max N]   # evaluate pending runs until none is left

On any computer:

    $H $E list                               # the pending runs, and who has them
    $H $E release <run_id>                   # give a claimed run back

On the main computer (``scheduler.py`` does this every 30 minutes):

    $H $E fetch                              # get the results that came back

A pending run is in the data set with empty results (``hf_dataset.py build
--pending``). ``run`` claims one (``claims/<run_id>.json``), downloads its archive,
evaluates it with ``full_eval_worlds.sh`` and uploads the evaluation folder without
its seeds (``evals/<run_id>.tar.gz``). A claim is a commit on top of the commit that
was read, so two computers cannot claim the same run. ``fetch`` puts the evaluation
next to the run folder; the main computer then replaces the pending entry of the
tables (``build --replace``), and the next ``fetch`` removes the claim and the
evaluation archive.

The evaluating computer needs the private eval seed (``~/.config/robocode/eval_seed``,
copied by hand, never through the data set). ``seed-code`` prints 4 characters of a
hash of it, for a comparison by eye.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
# pylint: disable=wrong-import-position
from hf_dataset import (  # type: ignore[import-not-found]  # noqa: E402
    EVAL_SEED_FILE,
    HF_REPO,
    PENDING_NOTE,
    REPO,
    SCENARIOS,
    SKIP_NAMES,
    TOKEN_FILES,
    Secrets,
    _copy_tree,
    _read_secret,
    cached_download,
    codex_tokens,
    collect_batch_seeds,
    eval_finished,
    hub_files,
    scrub_tree,
    verify_tree,
)
from study_models import model_of_method  # type: ignore[import-not-found]  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
OUTPUTS = REPO / "outputs"
REFERENCES = (
    "opus55/sweepintodrawer3d/seed42",
    "opus55/tossing3d/seed42",
    "opus55-div3/scooppour3d/seed42",
)
LOST = re.compile(r"Batch eval of count=.* failed$", re.MULTILINE)
LABEL = re.compile(r"[A-Za-z0-9_-]{1,40}")


class EvalSecrets(Secrets):
    """The secrets of a computer that may have no Claude token."""

    def __init__(self) -> None:  # pylint: disable=super-init-not-called
        self.eval_seed = _read_secret(EVAL_SEED_FILE)
        # without a token, search for the prefix of every Claude token
        self.tokens = {
            _read_secret(p) for p in TOKEN_FILES if p.expanduser().exists()
        } or {"sk-ant-"}
        self.tokens |= codex_tokens()
        self.batch_seeds: set[str] = set()
        self._cache = None


# --- the data set --------------------------------------------------------------


class Hub:
    """The data set at one commit."""

    def __init__(self) -> None:
        # pylint: disable-next=import-outside-toplevel,import-error
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        self.api = HfApi()
        self.sha = ""
        self.files: dict[str, str] = {}
        self.runs = pd.DataFrame()
        self.refresh()

    def refresh(self) -> None:
        """Read the newest commit (``files``: only the folders that the queue needs)."""
        self.sha = self.api.dataset_info(HF_REPO).sha
        self.files = hub_files(("claims", "evals", "data"), self.sha)
        tables = [f for f in self.files if f.startswith("data/runs/")]
        self.runs = pd.concat(
            [pd.read_parquet(self.download(f)) for f in sorted(tables)],
            ignore_index=True,
        ).set_index("run_id", drop=False)

    def download(self, name: str) -> Path:
        """The local copy of a file of this commit."""
        if name in self.files and name.startswith(("claims/", "data/")):
            return cached_download(name, self.files[name], self.sha)
        # pylint: disable-next=import-outside-toplevel,import-error
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(HF_REPO, name, repo_type="dataset", revision=self.sha)
        )

    def pending(self) -> list[str]:
        """The run ids without a full evaluation."""
        notes = self.runs.note.astype("object").where(self.runs.note.notna(), "")
        return [str(r) for r, n in notes.items() if str(n).startswith(PENDING_NOTE)]

    def claim(self, run_id: str) -> dict[str, Any] | None:
        """Who evaluates *run_id*, or None."""
        name = claim_name(run_id)
        if name not in self.files:
            return None
        return dict(json.loads(self.download(name).read_text("utf-8")))

    def commit(
        self,
        message: str,
        add: dict[str, bytes | str] | None = None,
        delete: list[str] | None = None,
        *,
        exclusive: bool = False,
    ) -> bool:
        """Make one commit. With *exclusive*, only if nobody made a commit since
        ``refresh``; returns False otherwise."""
        # pylint: disable=import-outside-toplevel,import-error
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        from huggingface_hub.errors import (  # type: ignore[import-not-found]
            HfHubHTTPError,
        )

        operations: list[Any] = [
            CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
            for k, v in (add or {}).items()
        ]
        operations += [CommitOperationDelete(path_in_repo=n) for n in delete or []]
        try:
            self.api.create_commit(
                HF_REPO,
                operations,
                commit_message=message,
                repo_type="dataset",
                parent_commit=self.sha if exclusive else None,
            )
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if exclusive and status in (409, 412):
                return False
            raise
        return True


def claim_name(run_id: str) -> str:
    """The claim file of a run in the data set."""
    return f"claims/{run_id}.json"


def eval_name(run_id: str) -> str:
    """The evaluation archive of a run in the data set."""
    return f"evals/{run_id}.tar.gz"


# --- one evaluation ------------------------------------------------------------


def eval_args(row: Any, folder: str) -> list[str]:
    """The arguments of ``full_eval_worlds.sh`` for a row of the ``runs`` table."""
    configs = {
        parts[2]: parts[1]
        for line in SCENARIOS.read_text("utf-8").splitlines()
        if not line.startswith("#") and len(parts := line.split(":")) == 4
    }
    extra: list[str] = []
    for jobs in sorted((SCRIPTS / "jobs").glob("*.txt")):
        for line in jobs.read_text("utf-8").splitlines():
            job = line.split()
            model = model_of_method(str(row.method_id))
            if len(job) > 5 and f"{job[1]}-{model}-r{job[4]}" == row.source_run_folder:
                extra = job[5:]
    k, seed = str(int(row.num_policies)), str(int(row.seed))
    return [folder, configs[row.environment], k, seed, *extra]


def get_run(hub: Hub, run_id: str, folder: Path) -> None:
    """Unpack the archive of a run to *folder*."""
    if folder.exists():
        return
    archive = hub.download(str(hub.runs.loc[run_id].archive_path))
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        (found,) = Path(tmp).iterdir()
        shutil.rmtree(found / "fulleval", ignore_errors=True)  # of a finished run
        found.rename(folder)


def read_results(folder: Path) -> dict[str, Any] | None:
    """The results of a finished evaluation folder, or None."""
    try:
        results = json.loads((folder / "results.json").read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return results if eval_finished(results) else None


def evaluate(args: list[str], model: str) -> dict[str, Any]:
    """Run the full evaluation, and lost batches once more. Returns what to record
    about it."""
    folder = OUTPUTS / f"{args[0]}-fulleval"
    log = OUTPUTS / f"{args[0]}-fulleval.log"
    old = OUTPUTS / "crashed" / f"{folder.name}.lost"
    start = time.time()

    def lost() -> int:
        text = log.read_text("utf-8", errors="replace") if log.exists() else ""
        return len(LOST.findall(text))

    def run() -> None:
        redo = {"REDO_FROM": str(old / "results.json") if old.exists() else ""}
        subprocess.run(
            [str(SCRIPTS / "full_eval_worlds.sh"), *args],
            cwd=REPO,
            env={**os.environ, "STUDY_MODEL": model, **redo},
            check=False,
        )
        if read_results(folder) is None:
            raise SystemExit(f"The evaluation failed; see {log}")

    if read_results(folder) is None:
        run()
    if lost() and not old.exists():
        old.parent.mkdir(exist_ok=True)
        folder.rename(old)
        run()
    if lost():
        raise SystemExit(f"The evaluation lost batches twice; see {log}")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    return {
        "gpu": gpu[0] if gpu else None,
        "cpu_cores": os.cpu_count(),
        "hours": round((time.time() - start) / 3600, 2),
        "redone_batches": old.exists(),
    }


def pack(folder: Path, info: dict[str, Any], out: Path) -> None:
    """Write the evaluation *folder* without its seeds to the archive *out*."""
    secrets = EvalSecrets()
    collect_batch_seeds(
        json.loads((folder / "results.json").read_text("utf-8")), secrets.batch_seeds
    )
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "fulleval"
        _copy_tree(folder, stage, skip=SKIP_NAMES)
        (stage / "eval_info.json").write_text(json.dumps(info, indent=2))
        scrub_tree(stage, secrets)
        bad = verify_tree(stage, secrets)
        if bad:
            raise SystemExit(f"SECRETS FOUND; not uploaded: {bad[:10]}")
        with tarfile.open(out, "w:gz") as tar:
            tar.add(stage, arcname="fulleval")


# --- commands ------------------------------------------------------------------


def take(hub: Hub, computer: str, only: list[str]) -> str | None:
    """Claim a pending run for *computer*: first one that it has already (after a
    restart), then a free one."""
    while True:
        hub.refresh()
        todo = [r for r in hub.pending() if eval_name(r) not in hub.files]
        todo = [r for r in todo if not only or r in only]
        claims = {r: hub.claim(r) for r in todo}
        for run_id, claim in claims.items():
            if claim and claim["computer"] == computer:
                return run_id
        free = [r for r, claim in claims.items() if claim is None]
        if not free:
            return None
        text = json.dumps(
            {"computer": computer, "time": time.strftime("%FT%TZ", time.gmtime())}
        )
        if hub.commit(
            f"Claim {free[0]} for {computer}",
            {claim_name(free[0]): text.encode()},
            exclusive=True,
        ):
            return free[0]
        time.sleep(5)  # somebody else made a commit: read the data set again


def cmd_run(computer: str, only: list[str], limit: int | None) -> None:
    """Evaluate pending runs until none is left."""
    if not LABEL.fullmatch(computer):
        raise SystemExit("--computer: letters, digits, '_' and '-' only")
    EvalSecrets()  # stop early without the eval seed
    hub, done = Hub(), 0
    while limit is None or done < limit:
        run_id = take(hub, computer, only)
        if run_id is None:
            print("no pending run is left")
            return
        folder = str(hub.runs.loc[run_id].source_run_folder)
        print(f"{time.strftime('%F %T')} {run_id} -> outputs/{folder}", flush=True)
        get_run(hub, run_id, OUTPUTS / folder)
        row = hub.runs.loc[run_id]
        info = evaluate(eval_args(row, folder), model_of_method(str(row.method_id)))
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "fulleval.tar.gz"
            pack(
                OUTPUTS / f"{folder}-fulleval", {"computer": computer, **info}, archive
            )
            hub.commit(f"Evaluation of {run_id}", {eval_name(run_id): str(archive)})
        print(f"{time.strftime('%F %T')} uploaded the evaluation of {run_id}")
        done += 1


def cmd_list() -> None:
    """Print the pending runs."""
    hub = Hub()
    for run_id in hub.pending():
        claim = hub.claim(run_id)
        state = (
            f"claimed by {claim['computer']} at {claim['time']}" if claim else "free"
        )
        if eval_name(run_id) in hub.files:
            state = "evaluated, waits for the main computer"
        print(f"{run_id:44} {state}")
    print(f"{len(hub.pending())} pending runs")


def cmd_release(run_id: str) -> None:
    """Remove the claim of a run."""
    hub = Hub()
    if claim_name(run_id) not in hub.files:
        raise SystemExit(f"{run_id} is not claimed")
    hub.commit(f"Release {run_id}", delete=[claim_name(run_id)])


def cmd_fetch() -> None:
    """Get the evaluations that came back, and remove what is not needed any more."""
    hub = Hub()
    pending = set(hub.pending())
    waste = []
    for prefix, suffix in (("claims/", ".json"), ("evals/", ".tar.gz")):
        for name in sorted(hub.files):
            if name.startswith(prefix) and name.endswith(suffix):
                if name.removeprefix(prefix).removesuffix(suffix) not in pending:
                    waste.append(name)
    if waste:
        hub.commit("Remove finished claims and evaluation archives", delete=waste)
    for run_id in sorted(r for r in pending if eval_name(r) in hub.files):
        run = OUTPUTS / str(hub.runs.loc[run_id].source_run_folder)
        target = run.with_name(run.name + "-fulleval")
        if not run.is_dir() or target.exists():
            print(f"skip {run_id}: no run folder here, or it has an evaluation")
            continue
        with tempfile.TemporaryDirectory(dir=OUTPUTS) as tmp:
            with tarfile.open(hub.download(eval_name(run_id))) as tar:
                tar.extractall(tmp, filter="data")
            results = read_results(Path(tmp) / "fulleval")
            count = len(results.get("policies", [results])) if results else 0
            if count != int(hub.runs.loc[run_id].num_policies):
                print(f"BAD evaluation of {run_id}: {count} policies")
                continue
            (Path(tmp) / "fulleval").rename(target)
        print(f"fetched {run_id} -> {target.name}")


def cmd_check() -> None:
    """Evaluate finished runs of the data set again, and compare the results."""
    EvalSecrets()
    hub = Hub()
    policies = pd.concat(
        pd.read_parquet(hub.download(f))
        for f in hub.files
        if f.startswith("data/policies/")
    )
    episodes = pd.concat(
        pd.read_parquet(hub.download(f))
        for f in hub.files
        if f.startswith("data/episodes/")
    )
    lines = []
    for run_id in REFERENCES:
        folder = f"evalcheck-{run_id.replace('/', '-')}"
        get_run(hub, run_id, OUTPUTS / folder)
        row = hub.runs.loc[run_id]
        info = evaluate(eval_args(row, folder), model_of_method(str(row.method_id)))
        results = read_results(OUTPUTS / f"{folder}-fulleval") or {}
        lines.append(f"{run_id} ({info['hours']} h)")
        for pol in results.get("policies", [{"policy_file": "approach.py", **results}]):
            mine = policies[
                (policies.run_id == run_id)
                & (policies.policy_file == pol["policy_file"])
            ].iloc[0]
            old = episodes[episodes.policy_id == mine.policy_id]
            new = [
                e["policy_time_s"] for e in pol["per_episode"] if "policy_time_s" in e
            ]
            lines.append(
                f"  {pol['policy_file']:15} solve rate {pol['solve_rate']:.2f} here, "
                f"{mine.solve_rate:.2f} in the data set; mean policy time "
                f"{sum(new) / max(1, len(new)):.2f} s here, "
                f"{old.policy_time_s.mean():.2f} s there (limit 60 s)"
            )
    print("\n".join(lines))


def cmd_seed_code() -> None:
    """Print 4 characters of a slow hash of the eval seed."""
    seed = _read_secret(EVAL_SEED_FILE).encode()
    print(hashlib.scrypt(seed, salt=b"robocode", n=2**14, r=8, p=1).hex()[:4])


def main() -> None:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="evaluate pending runs")
    run.add_argument("--computer", required=True, help="a label for the claims")
    run.add_argument("--max", type=int, help="stop after this number of runs")
    run.add_argument("--runs", nargs="*", default=[], help="only these run ids")
    release = sub.add_parser("release", help="give a claimed run back")
    release.add_argument("run_id")
    sub.add_parser("list", help="list the pending runs")
    sub.add_parser("fetch", help="get the finished evaluations (main computer)")
    sub.add_parser("check", help="evaluate 3 finished runs again and compare")
    sub.add_parser("seed-code", help="a short code to compare the eval seed")
    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args.computer, args.runs, args.max)
    elif args.command == "release":
        cmd_release(args.run_id)
    elif args.command == "list":
        cmd_list()
    elif args.command == "fetch":
        cmd_fetch()
    elif args.command == "check":
        cmd_check()
    else:
        cmd_seed_code()


if __name__ == "__main__":
    main()

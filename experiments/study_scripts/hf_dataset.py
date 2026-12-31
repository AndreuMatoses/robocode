"""Build and upload the Hugging Face data set of the diverse-policies study.

    H='uv run --no-sync --with huggingface_hub python'
    S=experiments/study_scripts
    $H $S/hf_dataset.py build --batch <name>
    $H $S/hf_dataset.py upload --batch <name>

``build`` reads the run registry of ``post_runs.sh`` (``outputs/local_runs_data``) and
writes a batch to ``outputs/hf_dataset/<name>/``, in the layout of the data set:

    README.md                                   the data set card (all batches)
    data/<table>/<batch>.parquet                the tables (runs, policies, ...)
    runs/<method_id>/<env>/seed<N>.tar.gz       the run folder (see the card)
    traces/<run_id>.zip                         the recorded traces of the run's policies
    traces/_scenarios/<env>/...                 the start layouts of the traces

A batch has only the runs that are not in the data set yet and that have a complete
full evaluation (``<run folder>-fulleval/results.json``). Each batch writes new table
files, so two computers can add batches and never write over the files of the other.

With ``--pending``, runs without a full evaluation are in the batch too. Their results
are empty and their ``note`` starts with ``PENDING_NOTE``. After the evaluation,
``build --replace`` with the same batch name adds the results.

The private eval seed and the batch seeds that come from it are removed from every
file (see ``scrub``). ``build`` then searches the whole batch for these values and
for the Claude token, and it stops if it finds one. ``upload`` makes the same check
again before it sends the batch.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
# pylint: disable-next=wrong-import-position
from study_models import (  # type: ignore[import-not-found]  # noqa: E402
    model_of_method,
    study_models,
)

from robocode.utils.backends.codex import (  # noqa: E402
    last_turn_failed,
    time_split,
)

# pylint: disable=wrong-import-position
from robocode.utils.codex_auth import WITHHELD as LOGIN_WITHHELD  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REGISTRY = REPO / "outputs" / "local_runs_data" / "data"
TRACES = REPO / "outputs" / "strategy_traces_local"
OUT = REPO / "outputs" / "hf_dataset"
HF_REPO = "andreu-collabs/diverse-strategies-gentamp"
# copies of small files of the data set, by blob id
BLOB_CACHE = Path("~/.cache/robocode-hf-blobs").expanduser()
EVAL_SEED_FILE = Path(os.environ.get("EVAL_SEED_FILE", "~/.config/robocode/eval_seed"))
TOKEN_FILE = Path(os.environ.get("CLAUDE_TOKEN_FILE", "~/.config/claude-lab/token"))
# Every Claude account that agent runs may use: no upload may contain any of them.
TOKEN_FILES = (
    TOKEN_FILE,
    Path("~/.config/claude-lab/token"),
    Path("~/.config/claude-personal/token"),
)
# The same for Codex: the tokens of a login (auth.json) or an API key.
CODEX_FILES = tuple(
    sorted(
        {
            Path(model.account).with_name(name)
            for model in study_models().values()
            if model.provider == "codex"
            for name in ("auth.json", "api_key")
        }
        | {Path("~/.codex/auth.json")}
        # further accounts of codex_login.sh (CODEX_ACCOUNT_FILE)
        | set(Path("~/.config").expanduser().glob("codex-*/auth.json"))
        | set(Path("~/.config").expanduser().glob("codex-*/api_key"))
    )
)
# OpenAI keys and login tokens of any account (a login gets new tokens over time)
OPENAI_TOKEN = re.compile(
    rb"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}"
    rb"|eyJ[A-Za-z0-9_-]{20,}\.eyJ[A-Za-z0-9_-]{100,}\.[A-Za-z0-9_-]{40,}"
)
TABLES = ("runs", "policies", "episodes", "commits", "programs")
SCENARIOS = Path(__file__).resolve().parent / "scenarios.txt"
TRACE_INSTANCES = range(50)  # start layouts 0..49 of each policy (the analysis)

# registry method: <model> (single runs) or <model>-div<K>[suffix]-p<i>, for the
# models of models.txt, for example opus55 and opus55-div3-p1
_MODEL_TAGS = "|".join(study_models())
REGISTRY_METHOD = re.compile(
    rf"^(?P<method>(?:{_MODEL_TAGS})(?:-div\d+[a-z]*)?)(?:-p(?P<policy>\d+))?$"
)
POLICY_FILE = re.compile(r"^approach(?:_(\d+))?\.py$")
# seeds that the evaluation writes in its log lines (a batch seed is 64-bit)
LOGGED_SEED = re.compile(r"(batch seed |seed=)\d{10,}")
WITHHELD = "WITHHELD"
SECRET_KEYS = {"eval_seed", "batch_seed", "mean_batch_seed"}
PATCH_LIMIT = 1_000_000
SKIP_NAMES = {"env_server_port", "__pycache__"}
# data files of a sandbox that `leave_out_dumps` removes when git does not track them
DUMP_SUFFIXES = {".npz", ".npy", ".pkl", ".pickle"}
MAX_UNTRACKED_BYTES = 20_000_000

# numeric columns of ``runs`` and ``policies`` that a pending run leaves empty
RESULT_COLUMNS = {
    "solve_rate",
    "best_policy_solve_rate",
    "design_count_solve_rate",
    "held_out_count_solve_rate",
    "num_crashed_episodes",
    "mean_eval_steps",
    "mean_eval_reward",
    "eval_num_tasks",
    "eval_timeout_s",
    "eval_worlds_per_batch",
}
PENDING_NOTE = "Full evaluation pending (TBD)"

LOST_NOTE = (
    "The first full evaluation lost whole batches, because the simulation of one world "
    "became unstable. Only these batches ran again, with the same seeds; there, an "
    "unstable world counts as one crashed episode (error UnstableWorld). robocode: "
    "experiments/study_scripts/eval_worlds.py."
)

# Runs whose history needs a word (key: the run folder).
NOTES = {
    "scooppour-diverse9-opus55-r42": (
        'Policy files of this run called __import__("os"), which the import rule of '
        "the strict black box rejects. Before the full evaluation, a commit of the "
        "harness (author 'robocode harness') replaced the call with a static "
        "`import os`. The agent did not make this change. robocode: "
        "experiments/study_scripts/patch_dynamic_os_import.py."
    ),
    "scooppour-diverse10sem2-opus55-r42": (
        "The second attempt of this condition, from the start. The first attempt "
        "ended without a result and is not in the data set."
    ),
}


# --- secrets -------------------------------------------------------------------


def _read_secret(path: Path) -> str:
    value = path.expanduser().read_text().strip()
    if not value:
        raise SystemExit(f"{path}: empty")
    return value


def codex_tokens(paths: Iterable[Path] = CODEX_FILES) -> set[str]:
    """The Codex tokens and keys on this computer."""
    out: set[str] = set()
    for path in (p.expanduser() for p in paths):
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if path.name == "auth.json":
            auth = json.loads(text)
            tokens = auth.get("tokens") or {}
            values = [auth.get("OPENAI_API_KEY")]
            values += [
                tokens.get(k) for k in ("id_token", "access_token", "refresh_token")
            ]
            # a shared copy of a login has a placeholder in place of its refresh token
            out |= {v for v in values if v and v != LOGIN_WITHHELD}
        elif text:
            out.add(text)
    return out


class Secrets:
    """The values that must not leave this computer, and the checks for them."""

    def __init__(self) -> None:
        self.eval_seed = _read_secret(EVAL_SEED_FILE)
        self.token = _read_secret(TOKEN_FILE)
        self.tokens = {self.token} | {
            _read_secret(p) for p in TOKEN_FILES if p.expanduser().exists()
        }
        self.tokens |= codex_tokens()
        self.batch_seeds: set[str] = set()

        self._cache: tuple[int, re.Pattern[str], re.Pattern[bytes]] | None = None

    def _patterns(self) -> tuple[re.Pattern[str], re.Pattern[bytes]]:
        """The seed values as whole numbers, for text and for bytes."""
        if self._cache is None or self._cache[0] != len(self.batch_seeds):
            values: Iterable[str] = {self.eval_seed, *self.batch_seeds}
            alts = "|".join(
                sorted((re.escape(v) for v in values), key=len, reverse=True)
            )
            source = rf"(?<![0-9])(?:{alts})(?![0-9])"
            self._cache = (
                len(self.batch_seeds),
                re.compile(source),
                re.compile(source.encode()),
            )
        return self._cache[1], self._cache[2]

    def scrub_text(self, text: str, *, log: bool) -> str:
        """*text* with the seed values replaced (and, in a log, logged seeds)."""
        text = self._patterns()[0].sub(WITHHELD, text)
        if log:
            text = LOGGED_SEED.sub(rf"\g<1>{WITHHELD}", text)
        return text

    def find(self, data: bytes) -> str | None:
        """The kind of secret in *data*, or None."""
        if any(token.encode() in data for token in self.tokens):
            return "token"
        if OPENAI_TOKEN.search(data):
            return "token"
        if self._patterns()[1].search(data):
            return "seed"
        return None


def collect_batch_seeds(results: Any, out: set[str]) -> None:
    """Add each ``batch_seed`` value in *results* to *out*."""
    if isinstance(results, dict):
        for key, value in results.items():
            if key == "batch_seed" and value is not None:
                out.add(str(value))
            else:
                collect_batch_seeds(value, out)
    elif isinstance(results, list):
        for item in results:
            collect_batch_seeds(item, out)


def clean_results(results: Any) -> Any:
    """*results* without seeds. Each episode gets ``batch_index`` (the order of its
    batch in the evaluation) in place of its batch seed, so the episodes that share a
    start layout of the fixtures stay visible."""
    order: dict[Any, int] = {}

    def walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            new = {}
            for key, value in obj.items():
                if key == "batch_seed":
                    new["batch_index"] = order.setdefault(value, len(order))
                elif key not in SECRET_KEYS:
                    new[key] = walk(value)
            return new
        if isinstance(obj, list):
            return [walk(item) for item in obj]
        return obj

    return walk(results)


# --- run folders ---------------------------------------------------------------


def _git(sandbox: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=sandbox,
        capture_output=True,
        text=True,
        check=True,
        errors="replace",
    ).stdout


def _config(folder: Path) -> Any:
    return OmegaConf.load(folder / ".hydra" / "config.yaml")


def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _sessions(run_dir: Path) -> list[Path]:
    """The earlier session folders of a continued run, oldest first."""
    chain: list[Path] = []
    folder = run_dir
    while True:
        prev = _config(folder).approach.get("continue_from")
        if not prev:
            return list(reversed(chain))
        folder = (REPO / str(prev)).resolve()
        chain.append(folder)


def _other_evals(run_dir: Path) -> list[Path]:
    return sorted(
        p for p in run_dir.parent.glob(run_dir.name + "-fulleval_*") if p.is_dir()
    )


def _stream_cost(stream: Path) -> float | None:
    cost = None
    if stream.exists():
        for line in stream.open(errors="replace"):
            if '"type":"result"' in line:
                try:
                    cost = json.loads(line).get("total_cost_usd", cost)
                except json.JSONDecodeError:
                    pass
    return cost


def _copy_tree(src: Path, dst: Path, *, skip: set[str]) -> None:
    shutil.copytree(
        src,
        dst,
        symlinks=True,
        ignore=lambda _d, names: [n for n in names if n in skip or n.endswith(".pyc")],
    )


def leave_out_dumps(sandbox: Path, staged: Path) -> None:
    """Remove the large files that the agent never committed (dumps of simulation
    states) from *staged*, a copy of *sandbox*. ``left_out_files.txt`` lists them."""
    tracked = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=sandbox,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.split("\0")
    lines = []
    for path in sorted(staged.rglob("*")):
        name = str(path.relative_to(staged))
        if path.is_symlink() or not path.is_file() or name in tracked:
            continue
        if path.suffix not in DUMP_SUFFIXES:
            continue
        size = path.stat().st_size
        if size > MAX_UNTRACKED_BYTES:
            lines.append(f"{size} {name}\n")
            path.unlink()
    if lines:
        head = "# Large files that the agent did not commit (bytes, name)\n"
        (staged / "left_out_files.txt").write_text(head + "".join(lines))


def stage_run(run_dir: Path, stage: Path, secrets: Secrets) -> None:
    """Copy a run to *stage* without its seeds: the run folder (with the sandbox git
    history as ``sandbox.bundle``), ``fulleval/``, ``other_evals/<setting>/`` and
    ``previous_sessions/<n>/``. See also `leave_out_dumps`."""
    _copy_tree(run_dir, stage, skip=SKIP_NAMES)
    leave_out_dumps(run_dir / "sandbox", stage / "sandbox")
    shutil.rmtree(stage / "sandbox" / ".git", ignore_errors=True)
    subprocess.run(
        ["git", "bundle", "create", str(stage / "sandbox.bundle"), "--all"],
        cwd=run_dir / "sandbox",
        capture_output=True,
        check=True,
    )
    eval_dir = run_dir.with_name(run_dir.name + "-fulleval")
    if eval_finished(_json(eval_dir / "results.json")):  # not for a pending run
        _copy_tree(eval_dir, stage / "fulleval", skip=SKIP_NAMES)
    for other in _other_evals(run_dir):
        suffix = other.name.removeprefix(run_dir.name + "-fulleval_")
        _copy_tree(other, stage / "other_evals" / suffix, skip=SKIP_NAMES)
    keep = {
        "stream.jsonl",
        "run_experiment.log",
        "env_server.log",
        "results.json",
        ".hydra",
    }
    for n, prev in enumerate(_sessions(run_dir), start=1):
        dst = stage / "previous_sessions" / str(n)
        dst.mkdir(parents=True)
        for name in keep:
            src = prev / name
            if src.is_dir():
                shutil.copytree(src, dst / name)
            elif src.exists():
                shutil.copy2(src, dst / name)
    scrub_tree(stage, secrets)


def scrub_tree(root: Path, secrets: Secrets) -> None:
    """Remove the seeds from the files under *root*. ``results.json`` files lose
    their seed keys; text files lose the seed values; binary files stay (``verify``
    checks them)."""
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if path.name == "results.json":
            try:
                text = json.dumps(clean_results(json.loads(text)), indent=2)
            except json.JSONDecodeError:
                pass
        in_sandbox = "sandbox" in path.relative_to(root).parts
        new = secrets.scrub_text(text, log=path.suffix == ".log" and not in_sandbox)
        if new.encode("utf-8") != raw:
            path.write_text(new)


def verify_tree(root: Path, secrets: Secrets) -> list[str]:
    """Files under *root* that hold a secret (tar and zip files are opened)."""
    bad: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if path.name.endswith(".tar.gz"):
            with tarfile.open(path) as tar:
                for member in tar:
                    if member.isfile():
                        data = tar.extractfile(member)
                        kind = secrets.find(data.read()) if data else None
                        if kind:
                            bad.append(f"{path}:{member.name} ({kind})")
        elif path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    kind = secrets.find(archive.read(name))
                    if kind:
                        bad.append(f"{path}:{name} ({kind})")
        else:
            kind = secrets.find(path.read_bytes())
            if kind:
                bad.append(f"{path} ({kind})")
    return bad


# --- tables --------------------------------------------------------------------


def study_counts() -> dict[str, int | None]:
    """The object count of the traces of each scenario (``scenarios.txt``)."""
    counts: dict[str, int | None] = {}
    for line in SCENARIOS.read_text().splitlines():
        if line and not line.startswith("#"):
            _label, _cfg, short, count = line.split(":")
            counts[short] = None if count == "none" else int(count)
    return counts


def trace_dirs(seed_dir: Path, count: int | None) -> list[Path]:
    """The trace folders of the study in a recorded policy folder: the last commit,
    instances 0..49, the study count. Missing instances are left out."""
    commits = sorted(
        (d for d in seed_dir.glob("commit*") if d.name[6:].isdigit()),
        key=lambda d: int(d.name[6:]),
    )
    if not commits:
        return []
    suffix = "" if count is None else f"_count{count}"
    found = [commits[-1] / f"inst{k}{suffix}" for k in TRACE_INSTANCES]
    return [d for d in found if (d / "meta.json").exists()]


def write_trace_zip(target: Path, files: Iterable[tuple[str, bytes]]) -> None:
    """Write the traces of one run. The names in the archive start with the policy id
    (``<policy_id>/commit<n>/inst<k>.../trace.npz``), so all archives unpack into one
    folder. ``.npz`` files are compressed already and are stored as they are. The same
    files always give the same archive."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with zipfile.ZipFile(part, "w") as archive:
        for name, data in sorted(files):
            info = zipfile.ZipInfo(name)  # a fixed date: 1980-01-01
            info.external_attr = 0o644 << 16
            stored = name.endswith(".npz")
            info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    part.replace(target)


def pack_traces(root: Path, policies: dict[str, list[str]]) -> None:
    """Replace the trace folders ``<root>/<policy_id>/`` by one ``<root>/<run_id>.zip``
    for each run. *policies* has the policy ids of each run."""
    for run_id, pids in policies.items():
        folders = [root / pid for pid in pids if (root / pid).is_dir()]
        if not folders:
            continue
        paths = [p for d in folders for p in d.rglob("*") if p.is_file()]
        write_trace_zip(
            root / f"{run_id}.zip",
            ((p.relative_to(root).as_posix(), p.read_bytes()) for p in paths),
        )
        for folder in folders:
            shutil.rmtree(folder)


def eval_finished(results: dict[str, Any] | None) -> bool:
    """Every episode of every policy has a result. An episode where the policy
    crashed counts (as unsolved); the harness then sets ``eval_complete`` false."""
    if not results:
        return False
    for pol in _policies_of(results):
        want = pol.get("num_eval_tasks") or results.get("num_eval_tasks")
        if not want or len(pol.get("per_episode", [])) != want:
            return False
    return True


def policy_index(policy_file: str) -> int:
    """1 for ``approach.py``, i for ``approach_<i>.py``."""
    found = POLICY_FILE.match(policy_file)
    if not found:
        raise ValueError(f"unexpected policy file {policy_file}")
    return int(found.group(1) or 1)


def policy_id(run_id: str, k: int, index: int) -> str:
    """``<run_id>`` for a run with one policy, ``<run_id>-p<i>`` for K policies (the
    run ids of the analysis project)."""
    return run_id if k == 1 else f"{run_id}-p{index}"


def _policies_of(results: dict[str, Any]) -> list[dict[str, Any]]:
    if "policies" in results:
        return list(results["policies"])
    return [{"policy_file": "approach.py", **results}]


def _policy_files(run_dir: Path) -> list[str]:
    """The policy files in the sandbox of a run, in the order of their index."""
    names = [p.name for p in (run_dir / "sandbox").glob("approach*.py")]
    return sorted(filter(POLICY_FILE.match, names), key=policy_index)


def _by_count_mean(results: dict[str, Any]) -> dict[str, Any] | None:
    """The mean solve rate of the policies for each object count."""
    if "by_count_mean_solve_rate" in results:
        return results["by_count_mean_solve_rate"]
    by_count = results.get("by_count") or {}
    return {count: entry.get("solve_rate") for count, entry in by_count.items()} or None


def verify_tables(
    tables: dict[str, list[dict[str, Any]]], secrets: Secrets
) -> list[str]:
    """Table cells that hold a secret (parquet compresses text, so ``verify_tree``
    cannot see into the table files)."""
    bad = []
    for table, rows in tables.items():
        for row in rows:
            for key, value in row.items():
                if isinstance(value, str) and secrets.find(value.encode()):
                    bad.append(
                        f"{table}: {row.get('policy_id') or row.get('run_id')} {key}"
                    )
    return bad


def commit_rows(run_id: str, sandbox: Path) -> list[dict[str, Any]]:
    """One row for each commit of the sandbox, oldest first, with its patch."""
    log = _git(
        sandbox, "log", "--reverse", "--numstat", "--format=%x1e%H%x1f%an%x1f%aI%x1f%s"
    )
    rows = []
    for index, block in enumerate(b for b in log.split("\x1e") if b.strip()):
        head, *stat_lines = block.strip("\n").split("\n")
        sha, author, time, subject = head.split("\x1f", 3)
        added = deleted = files = 0
        for line in stat_lines:
            parts = line.split("\t")
            if len(parts) == 3:
                files += 1
                added += int(parts[0]) if parts[0].isdigit() else 0
                deleted += int(parts[1]) if parts[1].isdigit() else 0
        patch = _git(sandbox, "show", "--format=", "--patch", sha)
        rows.append(
            {
                "run_id": run_id,
                "commit_index": index,
                "sha": sha,
                "author": author,
                "time": time,
                "subject": subject,
                "files_changed": files,
                "insertions": added,
                "deletions": deleted,
                "patch": patch[:PATCH_LIMIT],
                "diff_truncated": len(patch) > PATCH_LIMIT,
            }
        )
    return rows


def program_rows(run_id: str, sandbox: Path) -> list[dict[str, Any]]:
    """Each ``.py`` file of the sandbox at its last commit."""
    rows = []
    for path in _git(sandbox, "ls-tree", "-r", "--name-only", "HEAD").splitlines():
        if path.endswith(".py"):
            rows.append(
                {
                    "run_id": run_id,
                    "path": path,
                    "content": _git(sandbox, "show", f"HEAD:{path}"),
                }
            )
    return rows


def run_tables(
    run_dir: Path, method_id: str, env: str, seed: int, secrets: Secrets
) -> dict[str, list[dict[str, Any]]]:
    """The table rows of one run. Adds the batch seeds of its evaluations to
    *secrets*."""
    run_id = f"{method_id}/{env}/seed{seed}"
    cfg = _config(run_dir)
    eval_dir = run_dir.with_name(run_dir.name + "-fulleval")
    raw = _json(eval_dir / "results.json")
    pending = not eval_finished(raw)
    if pending:
        raw = {"policies": [{"policy_file": f} for f in _policy_files(run_dir)]}
    eval_cfg = None if pending else _config(eval_dir)
    collect_batch_seeds(raw, secrets.batch_seeds)
    results = clean_results(raw)
    agent = _json(run_dir / "results.json") or {}
    for folder in [run_dir, *_other_evals(run_dir), *_sessions(run_dir)]:
        collect_batch_seeds(_json(folder / "results.json"), secrets.batch_seeds)
    k = int(cfg.approach.get("num_policies", 1))
    sandbox = run_dir / "sandbox"
    sessions = _sessions(run_dir)

    policies, episodes = [], []
    for pol in _policies_of(results):
        index = policy_index(pol["policy_file"])
        pid = policy_id(run_id, k, index)
        policies.append(
            {
                "policy_id": pid,
                "run_id": run_id,
                "method_id": method_id,
                "environment": env,
                "seed": seed,
                "policy_index": index,
                "policy_file": pol["policy_file"],
                "solve_rate": pol.get("solve_rate"),
                "design_count_solve_rate": pol.get("design_count_solve_rate"),
                "held_out_count_solve_rate": pol.get("held_out_count_solve_rate"),
                "num_crashed_episodes": pol.get("num_crashed_episodes"),
                "mean_eval_steps": pol.get("mean_eval_steps"),
                "mean_eval_reward": pol.get("mean_eval_reward"),
                "largest_count_all_solved": pol.get("largest_count_all_solved"),
                "largest_count_any_solved": pol.get("largest_count_any_solved"),
                "eval_complete": pol.get("eval_complete"),
                "by_count": None if pending else json.dumps(pol.get("by_count")),
            }
        )
        for i, ep in enumerate(pol.get("per_episode", [])):
            episodes.append({"policy_id": pid, "run_id": run_id, "episode": i, **ep})

    rates = [p["solve_rate"] for p in policies if p["solve_rate"] is not None]
    notes = [NOTES[run_dir.name]] if run_dir.name in NOTES else []
    if pending:
        notes.insert(0, f"{PENDING_NOTE}: the result columns are empty.")
    if sessions:
        note_file = cfg.approach.get("continue_note_file")
        notes.append(
            f"Continued {len(sessions)} time(s) in a new session with the rest of "
            f"its budget and a neutral note ({note_file})."
            " previous_sessions/ in the archive has the earlier sessions;"
            " agent_cost_usd counts all sessions."
        )
    if (run_dir.parent / "crashed" / f"{run_dir.name}-fulleval.lost").is_dir():
        notes.append(LOST_NOTE)
    remote_eval = _json(eval_dir / "eval_info.json")
    if remote_eval and not pending:
        notes.append(
            f"The full evaluation ran on another computer ({remote_eval.get('gpu')}; "
            "fulleval/eval_info.json in the archive)."
        )
        if remote_eval.get("redone_batches"):
            notes.append(LOST_NOTE)
    if _other_evals(run_dir):
        names = ", ".join(p.name.split("-fulleval_")[1] for p in _other_evals(run_dir))
        notes.append(
            f"other_evals/ in the archive has an earlier full evaluation with another "
            f"setting of the simulator ({names}). The tables use fulleval/."
        )
    gen = {
        k_: v
        for k_, v in agent.items()
        if k_.startswith("gen_") and not isinstance(v, (dict, list))
    }
    codex_sessions = sandbox / ".agent_sessions" / "codex"
    if (
        cfg.approach.backend.get("backend") == "codex"
        and not sessions
        and gen.get("gen_model_wait_time_s") is None
    ):  # a run from before the Codex backend measured these times
        gen |= {f"gen_{k_}": v for k_, v in (time_split(codex_sessions) or {}).items()}
    run = {
        "run_id": run_id,
        "method_id": method_id,
        "environment": env,
        "seed": seed,
        "model": str(cfg.approach.backend.model),
        "reasoning_effort": str(
            cfg.approach.backend.get("effort")
            or cfg.approach.backend.get("reasoning_effort", "")
        ),
        "num_policies": k,
        "diversity_qualifier": (
            str(cfg.approach.get("diversity_qualifier", "different")) if k > 1 else None
        ),
        # the budget of the run: a continuation gets what the first session left
        "max_budget_usd": float(
            _config(([*sessions, run_dir])[0]).approach.max_budget_usd
        ),
        "num_sessions": 1 + len(sessions),
        "solve_rate": float(sum(rates) / len(rates)) if rates else None,
        "best_policy_solve_rate": max(rates) if rates else None,
        "by_count_mean_solve_rate": (
            None if pending else json.dumps(_by_count_mean(results))
        ),
        "num_crashed_episodes": (
            None
            if pending
            else int(sum(p["num_crashed_episodes"] or 0 for p in policies))
        ),
        "agent_cost_usd": agent.get(
            "agent_cost_usd", _stream_cost(run_dir / "stream.jsonl")
        ),
        "num_commits": int(_git(sandbox, "rev-list", "--count", "HEAD").strip()),
        "eval_num_tasks": int(eval_cfg.num_eval_tasks) if eval_cfg else None,
        "eval_timeout_s": float(eval_cfg.eval_timeout) if eval_cfg else None,
        "eval_worlds_per_batch": (
            int(eval_cfg.batch_env.worlds_per_batch) if eval_cfg else None
        ),
        "eval_nconmax": eval_cfg.batch_env.get("nconmax") if eval_cfg else None,
        "agent_batch_env": bool(cfg.batch_env.agent),
        "max_steps": int(cfg.max_steps),
        "source_run_folder": run_dir.name,
        "note": " ".join(notes) or None,
        "archive_path": f"runs/{run_id}.tar.gz",
        **gen,
    }
    for pol in policies:
        pol.update(
            num_policies=k,
            diversity_qualifier=run["diversity_qualifier"],
            agent_cost_usd=run["agent_cost_usd"],
            gen_wall_time_s=run.get("gen_wall_time_s"),
        )
    return {
        "runs": [run],
        "policies": policies,
        "episodes": episodes,
        "commits": commit_rows(run_id, sandbox),
        "programs": program_rows(run_id, sandbox),
    }


# --- registry and remote -------------------------------------------------------


def registry_runs() -> list[tuple[Path, str, str, int]]:
    """(run folder, method id, environment, seed) of each run in the registry."""
    frame = pd.concat(
        pd.read_parquet(p) for p in sorted((REGISTRY / "runs").glob("*.parquet"))
    )
    seen: dict[Path, tuple[Path, str, str, int]] = {}
    for row in frame.itertuples():
        method, env, seed = str(row.run_id).split("/")
        found = REGISTRY_METHOD.match(method)
        if not found:
            continue
        folder = Path(str(row.local_run_dir))
        seen.setdefault(
            folder, (folder, found["method"], env, int(seed.removeprefix("seed")))
        )
    return sorted(seen.values(), key=lambda r: (r[2], r[1], r[3]))


def hub_files(folders: tuple[str, ...], revision: str | None = None) -> dict[str, str]:
    """The files of some folders of the data set, with their blob ids.

    A list of the whole data set needs one request for each 1000 files, and almost all
    files are traces. A folder that does not exist has no files."""
    # not a dependency of robocode: run with `uv run --with huggingface_hub`
    # pylint: disable=import-outside-toplevel,import-error
    from huggingface_hub import HfApi, RepoFile  # type: ignore[import-not-found]
    from huggingface_hub.errors import (  # type: ignore[import-not-found]
        EntryNotFoundError,
    )

    api, out = HfApi(), {}
    for folder in folders:
        try:
            for item in api.list_repo_tree(
                HF_REPO, folder, recursive=True, revision=revision, repo_type="dataset"
            ):
                if isinstance(item, RepoFile):
                    out[item.path] = item.blob_id
        except EntryNotFoundError:
            continue
    return out


def cached_download(name: str, blob_id: str, revision: str | None = None) -> Path:
    """A local copy of a file of the data set, by its content: a file that did not
    change since an earlier commit needs no request."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    path = BLOB_CACHE / f"{blob_id}{Path(name).suffix}"
    if not path.exists():
        got = hf_hub_download(HF_REPO, name, repo_type="dataset", revision=revision)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}")
        shutil.copyfile(got, part)
        part.replace(path)  # several processes may do this at the same time
    return path


def remote_tables() -> dict[str, pd.DataFrame]:
    """The ``runs`` and ``policies`` tables of the data set on the Hub.

    The Hub calls a private data set "not found" when the login is missing. That must
    not look like an empty data set, so this stops, except with ``HF_NEW_DATASET=1``
    (the first upload of a new data set)."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub.errors import (  # type: ignore[import-not-found]
        RepositoryNotFoundError,
    )

    try:
        sha = HfApi().dataset_info(HF_REPO).sha
    except RepositoryNotFoundError as err:
        if os.environ.get("HF_NEW_DATASET") == "1":
            return {}
        raise SystemExit(
            f"{HF_REPO} not found: is this computer logged in to Hugging Face with "
            "access to it? (HF_NEW_DATASET=1 for a data set that does not exist yet)"
        ) from err
    files = hub_files(("data/runs", "data/policies"), sha)
    out: dict[str, pd.DataFrame] = {}
    for table in ("runs", "policies"):
        parts = [
            pd.read_parquet(cached_download(f, blob, sha))
            for f, blob in sorted(files.items())
            if f.startswith(f"data/{table}/") and f.endswith(".parquet")
        ]
        if parts:
            out[table] = pd.concat(parts, ignore_index=True)
    return out


def published_schemas() -> dict[str, pa.Schema]:
    """The columns and types of each table on the Hub (from its first file)."""
    files = hub_files(tuple(f"data/{table}" for table in TABLES))
    out: dict[str, pa.Schema] = {}
    for name, blob in sorted(files.items()):
        table = name.split("/")[1]
        if name.endswith(".parquet") and table not in out:
            out[table] = pq.read_schema(cached_download(name, blob))
    return out


def as_published(frame: pd.DataFrame, schema: pa.Schema, table: str) -> pa.Table:
    """*frame* with the columns and types of *schema*; missing columns are empty.

    The files of one table must have the same columns and types: the ``datasets``
    library takes them from the first file and cannot read another file that differs.
    """
    schema = schema.remove_metadata()
    extra = sorted(set(frame.columns) - set(schema.names))
    if extra:
        raise SystemExit(f"{table}: columns that the Hub does not have: {extra}")
    columns = []
    for field in schema:
        if field.name not in frame or frame[field.name].isna().all():
            columns.append(pa.nulls(len(frame), field.type))
        else:
            values = pa.Array.from_pandas(frame[field.name])
            columns.append(values.cast(field.type))
    return pa.Table.from_arrays(columns, schema=schema)


# --- card ----------------------------------------------------------------------

CARD_HEAD = """---
license: cc-by-4.0
pretty_name: Diverse strategies from one coding agent (AgenticGenTAMP)
language:
  - en
tags:
  - robotics
  - task-and-motion-planning
  - coding-agents
  - program-synthesis
  - agent-trajectories
  - diversity
configs:
  - config_name: runs
    default: true
    data_files: data/runs/*.parquet
  - config_name: policies
    data_files: data/policies/*.parquet
  - config_name: episodes
    data_files: data/episodes/*.parquet
  - config_name: commits
    data_files: data/commits/*.parquet
  - config_name: programs
    data_files: data/programs/*.parquet
---

# Diverse strategies from one coding agent

A coding agent writes Python policies for robot tasks of
[KinDER](https://github.com/Princeton-Robot-Planning-and-Learning/kindergarden), in
the strict black box of [robocode](https://github.com/tomsilver/robocode): it sees
the task only through a simulator server (GPU batches, MuJoCo Warp), and its policy
may import only the standard library, numpy and scipy. The agent is Claude Code with
Opus 5.5 (`opus55`) or Opus 5.6 (`opus56`), or Codex with GPT-6.3 Astra (`astra63`);
the column `model` of `runs` has the exact model.

The study compares K independent runs of the default agent (`opus55`, one policy
each) with one run that must write K policies with "different strategies"
(`opus55-div<K>`; `opus55-div<K>sem`: "semantically different strategies").
Budget: USD 15 for one policy, USD 10 x K (at most USD 50) for K policies.

## Contents

"""

CARD_TAIL = """
## Tables

`run_id` is `<method_id>/<environment>/seed<N>` (N: the agent seed). `policy_id` is
the run ID for one policy, and `<run_id>-p<i>` for `approach_<i>.py` of K policies.

- `runs`: condition, mean and best solve rate of the policies, cost and usage
  (`agent_cost_usd`, `gen_*`), evaluation settings (`eval_*`), `note`.
- `policies`: the held-out results of each policy file.
- `episodes`: each held-out episode of each policy. `crashed`, `error`, `timed_out`
  and `wall_capped` are empty for an episode without a crash or a time-out.
- `commits`: each commit of the sandbox, with its patch (cut at 1 MB).
- `programs`: each `.py` file of the sandbox at the last commit.

## Files

- `runs/<run_id>.tar.gz`: the run folder: `stream.jsonl` (the agent stream),
  `sandbox/` and `sandbox.bundle` (its git history), `policy_history/` (a video of
  each commit), logs, `.hydra/`, `fulleval/` (the full evaluation), and when
  present `other_evals/` and `previous_sessions/` (a continued run).
- `traces/<run_id>.zip`: the recorded episodes of all policies of the run. In it,
  `<policy_id>/commit<n>/inst<k>[_count<c>]/` is an episode of the final policy
  (commit n) on start layout k (0 to 49) with c objects: `trace.npz` (states, actions,
  contacts), `motion.npz` (positions of the bodies) and `meta.json`. Time step 0.002 s,
  as in the agent runs. `traces/_scenarios/` has the start layouts.

All trace archives unpack into one folder, for example:

```python
from pathlib import Path
from zipfile import ZipFile
from huggingface_hub import snapshot_download

root = Path(snapshot_download("andreu-collabs/diverse-strategies-gentamp",
                              repo_type="dataset", allow_patterns="traces/*"))
for file in root.glob("traces/*/*/*.zip"):
    ZipFile(file).extractall("traces")  # traces/<policy_id>/commit<n>/inst<k>/...
```

## Evaluation

100 held-out episodes for each policy, a 60 s policy-time limit for each episode,
GPU batches of 5 worlds that share one fixture layout (`batch_index`). The seeds of
the held-out suite are withheld (`WITHHELD` in the files).

License: CC BY 4.0. Code from other projects in the files keeps its own license.
"""


def card(runs: pd.DataFrame, policies: pd.DataFrame) -> str:
    """The data set card for all runs (the Hub and this batch)."""
    lines = [
        "| `method_id` | policies per run | runs | environments "
        "| mean solve rate | mean best-policy solve rate |",
        "|---|---|---|---|---|---|",
    ]

    tags = list(study_models())

    def order(m: str) -> tuple[int, int, str]:
        model = model_of_method(m)
        found = re.search(r"-div(\d+)", m)
        return (
            tags.index(model) if model in tags else len(tags),
            int(found.group(1)) if found else 1,
            m,
        )

    for method in sorted(runs.method_id.unique(), key=order):
        sub = runs[runs.method_id == method]
        lines.append(
            f"| `{method}` | {int(sub.num_policies.iloc[0])} | {len(sub)} | "
            f"{sub.environment.nunique()} | {pd.to_numeric(sub.solve_rate).mean():.2f} | "
            f"{pd.to_numeric(sub.best_policy_solve_rate).mean():.2f} |"
        )
    others = runs[runs.method_id.map(model_of_method) != "opus55"]
    if len(others):
        names = others.model.groupby(others.method_id.map(model_of_method)).first()
        lines += ["", "Other models, with the same method names (compare the same "]
        lines[-1] += "environments and seeds: they may have fewer runs):"
        lines += [f"- `{tag}`: {model}" for tag, model in names.items()]
    envs = ", ".join(f"`{e}`" for e in sorted(runs.environment.unique()))
    body = "\n".join(lines)
    pending = runs[runs.note.fillna("").str.startswith(PENDING_NOTE)]
    if len(pending):
        ids = ", ".join(f"`{r}`" for r in sorted(pending.run_id))
        body += (
            f"\n\n{PENDING_NOTE} for {len(pending)} runs: their result columns are "
            f"empty, and the solve rates above leave them out. {ids}"
        )
    return (
        CARD_HEAD + body + f"\n\nEnvironments: {envs}. {len(runs)} runs and "
        f"{len(policies)} policies.\n" + CARD_TAIL
    )


# --- commands ------------------------------------------------------------------


def remote_batch_runs(batch: str) -> set[str]:
    """The run ids of *batch* on the Hub (empty if the Hub does not have it)."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]

    name = f"data/runs/{batch}.parquet"
    if not HfApi().file_exists(HF_REPO, name, repo_type="dataset"):
        return set()
    frame = pd.read_parquet(hf_hub_download(HF_REPO, name, repo_type="dataset"))
    return set(frame.run_id)


def build(
    batch: str,
    only: list[str] | None,
    with_traces: bool,
    replace: bool = False,
    pending: bool = False,
) -> None:
    """Write the runs that are not on the Hub yet to ``outputs/hf_dataset/<batch>``.

    With *replace*, build the runs of this batch on the Hub again; its upload then
    overwrites the files of the batch. With *pending*, also build the runs that have no
    finished full evaluation.
    """
    secrets = Secrets()
    out = OUT / batch
    if out.exists():
        raise SystemExit(f"{out} exists; remove it or choose another batch name")
    remote = remote_tables()
    old_runs = remote_batch_runs(batch) if replace else set()
    remote = {t: f[~f.run_id.isin(old_runs)] for t, f in remote.items()}
    done = set(remote["runs"].run_id) if "runs" in remote else set()
    tables: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLES}
    staged: list[tuple[str, Path, str, int]] = []
    counts = study_counts()
    for run_dir, method_id, env, seed in registry_runs():
        run_id = f"{method_id}/{env}/seed{seed}"
        if only and run_dir.name not in only:
            continue
        if run_id in done:
            continue
        results = _json(run_dir.with_name(run_dir.name + "-fulleval") / "results.json")
        if not eval_finished(results) and not pending:
            print(f"skip {run_dir.name}: no finished full evaluation", flush=True)
            continue
        cut = last_turn_failed(run_dir / "stream.jsonl")
        if cut is not None:
            print(f"skip {run_dir.name}: its session was cut off ({cut[:150]})")
            continue
        if with_traces:
            files = (
                [p["policy_file"] for p in _policies_of(results)]
                if eval_finished(results)
                else _policy_files(run_dir)
            )
            k = int(_config(run_dir).approach.get("num_policies", 1))
            missing = []
            for file in files:
                i = policy_index(file)
                rec = TRACES / (method_id if k == 1 else f"{method_id}-p{i}")
                got = trace_dirs(rec / env / f"seed{seed}", counts.get(env))
                if len(got) < len(TRACE_INSTANCES):
                    missing.append(f"p{i}: {len(got)}/{len(TRACE_INSTANCES)}")
            if missing:
                print(f"skip {run_dir.name}: traces missing ({', '.join(missing)})")
                continue
        print(f"run {run_id} <- {run_dir.name}", flush=True)
        for table, rows in run_tables(run_dir, method_id, env, seed, secrets).items():
            tables[table].extend(rows)
        staged.append((run_id, run_dir, env, seed))
    if not staged:
        raise SystemExit("no new runs")
    if old_runs - {run_id for run_id, *_ in staged}:
        raise SystemExit("--replace must build every run of the batch on the Hub")
    bad = verify_tables(tables, secrets)
    if bad:
        print("SECRETS FOUND in the tables; nothing written:", *bad[:20], sep="\n  ")
        raise SystemExit(1)

    with tempfile.TemporaryDirectory(
        dir=OUT.parent if OUT.parent.exists() else None
    ) as tmp:
        for run_id, run_dir, _env, seed in staged:
            stage = Path(tmp) / f"seed{seed}"
            stage_run(run_dir, stage, secrets)
            target = out / f"runs/{run_id}.tar.gz"
            target.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(target, "w:gz") as tar:
                tar.add(stage, arcname=stage.name)
            shutil.rmtree(stage)

    if with_traces:
        policy_ids = {p["policy_id"]: p for p in tables["policies"]}
        k_of = {r["run_id"]: r["num_policies"] for r in tables["runs"]}
        for method_dir in sorted(p for p in TRACES.iterdir() if p.is_dir()):
            found = REGISTRY_METHOD.match(method_dir.name)
            if not found:
                continue
            for seed_dir in sorted(method_dir.glob("*/seed*")):
                run_id = f"{found['method']}/{seed_dir.parent.name}/{seed_dir.name}"
                if run_id not in k_of:
                    continue
                pid = policy_id(run_id, k_of[run_id], int(found["policy"] or 1))
                if pid not in policy_ids:
                    continue
                for src in trace_dirs(seed_dir, counts.get(seed_dir.parent.name)):
                    dst = out / "traces" / pid / src.parent.name / src.name
                    shutil.copytree(src, dst, symlinks=False)
        envs = {r["environment"] for r in tables["runs"]}
        for env in sorted(envs):
            suffix = "" if counts.get(env) is None else f"_count{counts[env]}"
            src = TRACES / "_scenarios" / env / f"inst0{suffix}"
            dst = out / "traces" / "_scenarios" / env / src.name
            if src.is_dir() and not dst.exists():
                shutil.copytree(src, dst)
        scrub_tree(out / "traces", secrets)
        of_run: dict[str, list[str]] = {}
        for pid, row in policy_ids.items():
            of_run.setdefault(row["run_id"], []).append(pid)
        pack_traces(out / "traces", of_run)

    schemas = published_schemas() if remote else {}
    for table, rows in tables.items():
        if not rows:
            continue  # no episodes: every run of the batch is pending
        frame = pd.DataFrame(rows)
        for column in RESULT_COLUMNS & set(frame.columns):  # empty: NaN, not objects
            if frame[column].isna().all():
                frame[column] = frame[column].astype("float64")
        path = out / "data" / table / f"{batch}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if table in schemas:
            pq.write_table(as_published(frame, schemas[table], table), path)
        else:
            frame.to_parquet(path, index=False)
    new_runs = pd.DataFrame(tables["runs"])
    new_policies = pd.DataFrame(tables["policies"])
    all_runs = pd.concat(
        [remote.get("runs", pd.DataFrame()), new_runs], ignore_index=True
    )
    all_policies = pd.concat(
        [remote.get("policies", pd.DataFrame()), new_policies], ignore_index=True
    )
    (out / "README.md").write_text(card(all_runs, all_policies))
    (out / "batch.json").write_text(
        json.dumps(
            {
                "batch": batch,
                "runs": [r[0] for r in staged],
            },
            indent=2,
        )
    )

    bad = verify_tree(out, secrets)
    if bad:
        print("SECRETS FOUND; do not upload:", *bad[:20], sep="\n  ")
        raise SystemExit(1)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(
        f"built {out}: {len(staged)} runs, {len(new_policies)} policies, "
        f"{size / 1e9:.2f} GB; no secrets found"
    )


def upload(batch: str) -> None:
    """Check a built batch for secrets again and upload it in one commit."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    out = OUT / batch
    if not (out / "batch.json").exists():
        raise SystemExit(f"{out}: no built batch")
    bad = verify_tree(out, Secrets())
    if bad:
        print("SECRETS FOUND; not uploaded:", *bad[:20], sep="\n  ")
        raise SystemExit(1)
    api = HfApi()
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    commit = api.upload_folder(
        repo_id=HF_REPO,
        repo_type="dataset",
        folder_path=str(out),
        ignore_patterns=["batch.json"],
        commit_message=f"Add batch {batch}",
    )
    print(f"uploaded {batch}: {commit.oid if hasattr(commit, 'oid') else commit}")


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run ``build`` or ``upload``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser(
        "build", help="build a batch of the runs that are not on the Hub"
    )
    b.add_argument(
        "--batch", required=True, help="batch name, for example m1-2026-12-16"
    )
    b.add_argument(
        "--runs", nargs="*", help="only these run folders (names in outputs/)"
    )
    b.add_argument("--no-traces", action="store_true", help="leave out the traces")
    b.add_argument(
        "--replace",
        action="store_true",
        help="build the runs of this batch again although the Hub has them",
    )
    b.add_argument(
        "--pending",
        action="store_true",
        help="also build runs without a full evaluation (with empty results)",
    )
    u = sub.add_parser("upload", help="upload a built batch to the Hub (private)")
    u.add_argument("--batch", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.batch):
        raise SystemExit("--batch must use only letters, digits, '.', '_' and '-'")
    if args.command == "build":
        build(args.batch, args.runs, not args.no_traces, args.replace, args.pending)
    else:
        upload(args.batch)


if __name__ == "__main__":
    main()

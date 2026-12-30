"""Run the phases of the study: agent runs, evaluations, traces and uploads.

    tmux new-session -d -s study \
        ".venv/bin/python experiments/study_scripts/scheduler.py jobs/phase_a.txt ..."

Each run of the job files goes through these stages:

    agent   run_agent.sh (agent session, preliminary evaluation, commit videos)
    eval    full_eval_worlds.sh (starts when the agent run has its results.json);
            batches that the harness lost run once more
    traces  post_runs.sh (registry, traces, grid videos), then motion.py
    upload  hf_dataset.py build and upload, one run for each batch (m2-<run folder>)

Long evaluations can wait for another computer. Each scenario first gets one
evaluation here. If it takes longer than ``defer_eval_min``, the other runs of the
scenario skip to their traces, go to the data set with empty results
(``hf_dataset.py build --pending``), and then stay in the stage ``later``. Other
computers evaluate them with ``eval_pending.py``; the scheduler fetches the results.
An evaluation replaces the upload. A scenario in ``eval_here`` (limits) is evaluated here in any case, and its runs in
``later`` come back.

Host memory is the limit, so new work is admitted on measured memory. The scheduler
measures the memory of each job (its processes, plus its agent container) and keeps
a reserve for the growth of the jobs that are below their expected size. The limits
are in ``sched/limits.json``; the scheduler reads the file again in each cycle, so
they can be tuned while it runs.

Jobs run in sessions of their own. They go on when the scheduler stops, and a new
scheduler finds them again (``sched/state.json``). A job that ends without its result
is run again: an agent run from the start (its folder moves to ``outputs/crashed/``),
the other stages as they are. If only the preliminary evaluation of an agent run
crashed, ``finish_run.py`` completes the run from its saved session.

Files in ``$STUDY_STATE`` (``outputs/study_state``): ``status.txt`` (each minute),
``sched/events.log`` (starts, ends, restarts, alerts), ``sched/usage.csv`` (the
memory of each job), ``sched/logs/`` (the output of each job).
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from study_models import (  # type: ignore[import-not-found]
    DEFAULT_MODEL,
    current_model,
)

from robocode.utils.backends.codex import last_rate_limits, last_turn_failed
from robocode.utils.codex_auth import login_hours_left

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
MODEL = current_model()  # STUDY_MODEL
OUTPUTS = REPO / "outputs"
_STATE_NAME = "study_state" + (
    "" if MODEL.tag == DEFAULT_MODEL else f"_{MODEL.tag}"  # one folder for each model
)
STATE = Path(os.environ.get("STUDY_STATE", OUTPUTS / _STATE_NAME))
SCHED = STATE / "sched"
LOGS = SCHED / "logs"
CRASHED = OUTPUTS / "crashed"
TRACES = OUTPUTS / "strategy_traces_local"
BATCHES = OUTPUTS / "hf_dataset"
PYTHON = str(REPO / ".venv" / "bin" / "python")
HF = ["uv", "run", "--no-sync", "--with", "huggingface_hub", "python"]
FETCH = [*HF, str(SCRIPTS / "eval_pending.py"), "fetch"]
HF += [str(SCRIPTS / "hf_dataset.py")]
# The batches of each computer have their own prefix (m1: the first computer).
BATCH_PREFIX = os.environ.get("STUDY_BATCH_PREFIX", "m2")
FETCH_S = 1800  # time between two looks for evaluations of other computers

TICK_S = 20
STAGES = ("agent", "eval", "traces", "upload")
NUM_TRACES = 50

# Earlier mean wall times of an agent run, in hours (K -> h), for the first ETAs.
PRIOR_HOURS = {1: 3.2, 3: 4.3, 5: 5.2, 10: 5.6}

DEFAULT_LIMITS: dict[str, Any] = {
    "pause": False,  # true: start no new agent runs
    "max_agents": 8,
    "agent_gb": 8.0,  # expected peak of one agent run (its processes + container)
    "floor_gb": 8.0,  # free memory to keep after all reserves
    "agent_gap_s": 240,  # time between two starts of agent runs
    # scenario -> episodes per policy of the preliminary evaluation (default: 10); 1 is
    # only a check that the policies run, for scenarios that fill the GPU for hours
    "prelim_episodes": {},
    "min_gpu_free_mb": 12000,  # free GPU memory to start an agent run
    "max_evals": 2,
    "eval_gb": 8.0,
    "max_eval_cpu_pressure": 20.0,  # /proc/pressure/cpu "some avg60", percent
    "defer_eval_min": 45,  # a longer evaluation defers the rest of its scenario
    "defer_evals": [],  # scenarios whose evaluations wait for another computer
    "eval_here": [],  # scenarios that are never deferred
    "max_traces": 1,
    "traces_gb": 10.0,
    "trace_jobs": 6,
    "upload_gb": 3.0,
    "evict_gb": 2.5,  # below this, stop the newest evaluation or trace job
    "max_attempts": 3,
    "cost_alert_usd": 30.0,  # alert when the mean cost of a run is above this
    # Account files (Claude token, Codex login or API key) that agent runs may use, in order: a run starts with the
    # first account that is not at a usage limit.
    "accounts": [MODEL.account],
    # Codex login: start no run when the login ends before this many hours, and alert
    # at twice this time ("codex_login.sh login" makes a new one).
    "min_login_h": 24.0,
    # alert when an account has used this much of a limit: one share for all, or
    # token file -> share (the stream reports the share only from 0.75 on)
    "usage_alert": 0.9,
    "account_until": {},  # token file -> epoch after which no new run uses it
    # token file -> share of the weekly limit from which no new run starts; the running
    # ones go on, so set it a little below the real cap (Claude Code 2.1.355 or later
    # reports the share all the time)
    "usage_stop": {},
    "agent_first": [],  # runs whose agent sessions start before all others
    # scenarios or run names that the scheduler of another computer runs: they do not
    # start here (a run that started here already stays here)
    "elsewhere": [],
    "container_memory": "16g",  # memory cap of an agent container ("" for none)
}


@dataclass
class Run:
    """One line of a job file, and its progress."""

    phase: str
    args: list[str]
    # the stage it waits for or runs; "later" (evaluation deferred), "done", "failed"
    stage: str = "agent"
    pid: int | None = None  # the leader of the session of the running job
    start_ticks: int | None = None
    boot: str | None = None
    started: float | None = None
    agent_pid: int | None = None  # run_agent.sh while the evaluation already runs
    agent_ticks: int | None = None
    agent_boot: str | None = None
    attempts: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    agent_s: float | None = None  # start of the agent run to its results.json
    cost: float | None = None
    solve_rate: float | None = None
    held: bool = False  # not uploaded: the harness lost batches of the evaluation
    redo: str = ""  # an evaluation with lost batches, which only run again
    replace: bool = False  # the data set has an earlier result of this run
    cont_from: str = ""  # an earlier session folder to continue (a usage limit)
    account: str = ""  # the token file of the agent session
    note: str = ""

    @property
    def env(self) -> str:
        """The environment config."""
        return self.args[0]

    @property
    def label(self) -> str:
        """The run label, ``<scenario>-single`` or ``<scenario>-diverse<K>``."""
        return self.args[1]

    @property
    def k(self) -> int:
        """The number of policies."""
        return int(self.args[2])

    @property
    def seed(self) -> str:
        """The replicate seed."""
        return self.args[4]

    @property
    def name(self) -> str:
        """The run folder."""
        return f"{self.label}-{MODEL.tag}-r{self.seed}"

    @property
    def scenario(self) -> str:
        """The scenario label of ``scenarios.txt``."""
        return re.sub(r"-(single|diverse\d+[a-z]*)$", "", self.label)

    @property
    def method(self) -> str:
        """The method name of the registry."""
        if self.k == 1:
            return MODEL.tag
        return f"{MODEL.tag}-div" + self.label.rsplit("-diverse", 1)[1]

    @property
    def folder(self) -> Path:
        """The output folder of the agent run."""
        return OUTPUTS / self.name


# --- measurements --------------------------------------------------------------


def boot_id() -> str:
    """The id of this boot (a PID of an earlier boot means nothing)."""
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def host_free_gb() -> float:
    """MemAvailable."""
    for line in open("/proc/meminfo", encoding="ascii"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("no MemAvailable")


def gpu_free_mb() -> int:
    """The free memory of the first GPU (0 if nvidia-smi fails)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0


def cpu_pressure() -> float:
    """The share of the last minute in which some task waited for a CPU (percent)."""
    found = re.search(
        r"some .*?avg60=([\d.]+)", Path("/proc/pressure/cpu").read_text("ascii")
    )
    return float(found.group(1)) if found else 0.0


def _stat(pid: int) -> tuple[int, int, str] | None:
    """(session, start time in ticks, state) of a process."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rest = text.rsplit(")", 1)[1].split()
    return int(rest[3]), int(rest[19]), rest[0]


def session_memory() -> dict[int, float]:
    """The memory (PSS, in GB) of the processes of this user, for each session."""
    total: dict[int, float] = defaultdict(float)
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        stat = _stat(int(entry))
        if stat is None:
            continue
        try:
            with open(f"/proc/{entry}/smaps_rollup", encoding="ascii") as rollup:
                for line in rollup:
                    if line.startswith("Pss:"):
                        total[stat[0]] += int(line.split()[1]) / 2**20
                        break
        except OSError:
            continue
    return total


def container_memory() -> dict[str, float]:
    """The memory (in GB, without the file cache) of the agent container of each run
    folder."""
    out: dict[str, float] = {}
    try:
        listing = subprocess.run(
            ["docker", "ps", "--no-trunc", "--filter", "label=robocode.run_dir"]
            + ["--format", '{{.ID}} {{.Label "robocode.run_dir"}}'],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return out
    for line in listing.splitlines():
        cid, run_dir = line.split(" ", 1)
        group = Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope")
        try:
            stat = dict(
                row.split()
                for row in (group / "memory.stat").read_text("ascii").splitlines()
            )
        except (OSError, ValueError):
            continue
        used = int(stat.get("anon", 0)) + int(stat.get("shmem", 0))
        out[Path(run_dir).name] = out.get(Path(run_dir).name, 0) + used / 2**30
    return out


# --- results of the stages -----------------------------------------------------


def read_json(path: Path) -> Any:
    """The JSON value of *path*, or None if it is missing or not complete."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def scenario_row(scenario: str) -> tuple[str, str]:
    """(registry name, trace count) of a scenario in ``scenarios.txt``."""
    for line in (SCRIPTS / "scenarios.txt").read_text("utf-8").splitlines():
        parts = line.split(":")
        if not line.startswith("#") and parts[0] == scenario:
            return parts[2], parts[3]
    raise SystemExit(f"scenarios.txt has no row for {scenario}")


def eval_problem(run: Run) -> str | None:
    """Why the full evaluation is not complete, or None."""
    results = read_json(OUTPUTS / f"{run.name}-fulleval" / "results.json")
    if results is None:
        return "no results.json"
    policies = results.get("policies", [results])
    if len(policies) != run.k:
        return f"{len(policies)} of {run.k} policies"
    for pol in policies:
        want = pol.get("num_eval_tasks") or results.get("num_eval_tasks") or 100
        if len(pol.get("per_episode", [])) != want:
            name = pol.get("policy_file", "approach.py")
            return (
                f"{name}: "
                + ("missing" if pol.get("missing") else pol.get("load_error", "short"))[
                    :200
                ]
            )
    return None


def lost_batches(run: Run) -> int:
    """How many whole batches of the full evaluation the harness lost.

    One world with an invalid state (NaN) ends its batch, and every episode of
    every policy in the batch then counts as crashed, so as not solved.
    """
    log = OUTPUTS / f"{run.name}-fulleval.log"
    pattern = re.compile(r"Batch eval of count=.* failed$")
    with open(log, encoding="utf-8", errors="replace") as lines:
        return sum(bool(pattern.search(line.rstrip())) for line in lines)


def trace_folders(run: Run) -> dict[int, list[Path]]:
    """The finished trace folders of each policy (1..K) at its last commit."""
    short, count = scenario_row(run.scenario)
    suffix = "" if count == "none" else f"_count{count}"
    out: dict[int, list[Path]] = {}
    for index in range(1, run.k + 1):
        method = run.method if run.k == 1 else f"{run.method}-p{index}"
        commits = sorted(
            (TRACES / method / short / f"seed{run.seed}").glob("commit*"),
            key=lambda p: int(re.sub(r"\D", "", p.name) or -1),
        )
        found = (
            [commits[-1] / f"inst{i}{suffix}" for i in range(NUM_TRACES)]
            if commits
            else []
        )
        out[index] = [p for p in found if (p / "meta.json").exists()]
    return out


def traces_problem(run: Run) -> str | None:
    """Which traces or motion files are missing, or None."""
    missing = []
    for index, folders in trace_folders(run).items():
        motion = sum((p / "motion.npz").exists() for p in folders)
        if len(folders) < NUM_TRACES or motion < NUM_TRACES:
            missing.append(f"p{index}: {len(folders)} traces, {motion} motion")
    return "; ".join(missing) or None


def crash_reason(run: Run) -> str:
    """The likely reason why an agent run ended without a result (from its logs)."""
    text = ""
    for path in (OUTPUTS / f"{run.name}.log", run.folder / "env_server.log"):
        try:
            text += path.read_text(encoding="utf-8", errors="replace")[-200_000:]
        except OSError:
            pass
    for pattern in (
        r"env server [^\n;]*during the run",
        r"env server (?:exited|did not)[^\n;]*",
        r"[^\n]*out of memory[^\n]*",
        r"[^\n]*Killed[^\n]*",
        r"\n\w*(?:Error|Exception|Exit)\b[^\n]*",
    ):
        found = re.findall(pattern, text, flags=re.IGNORECASE)
        if found:
            line = re.sub(r"\d{6,}", "#", found[-1].strip())  # no seeds in the log
            return line[:200]
    return "unknown"


def session_ended(run: Run) -> bool:
    """The agent session of this run ended, so its policies are complete."""
    try:
        text = (OUTPUTS / f"{run.name}.log").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return False
    return "Training complete; starting" in text


def run_args(run: Run) -> list[str]:
    """The arguments of ``full_eval.sh`` and ``finish_run.py``."""
    return [run.name, run.env, str(run.k), run.seed, *run.args[5:]]


def rate_limited(run: Run) -> bool:
    """The harness of this run sleeps until a usage limit resets."""
    try:
        text = (OUTPUTS / f"{run.name}.log").read_text(
            encoding="utf-8", errors="replace"
        )[-400_000:]
    except OSError:
        return False
    return text.rfind("Rate-limited (") > text.rfind("Woke up after rate-limit")


# A usage limit that the harness does not recognize as one (it names a date, as in
# "resets Dec 23, 12am (UTC)") ends the session, and the harness then evaluates the
# unfinished policies as if the run were complete.
_USAGE_STOP_RE = re.compile(r"Agent stopped[^(]*\(.*hit your [\w\s-]*limit")


def stopped_by_usage_limit(run: Run) -> bool:
    """The agent session of this run ended at a usage limit, not at its budget."""
    try:
        text = (run.folder / "run_experiment.log").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return False
    return _USAGE_STOP_RE.search(text) is not None


def has_session(run: Run) -> bool:
    """The run has what a continuation needs: a policy file and a stored session."""
    sandbox = run.folder / "sandbox"
    return any(sandbox.glob("approach*.py")) and any(
        (sandbox / ".agent_sessions").glob("**/*.jsonl")
    )


def last_limit_event(run: Run) -> dict[str, Any] | None:
    """The last ``rate_limit_info`` in the stream of the agent session."""
    if MODEL.provider == "codex":
        return codex_limit_event(run.folder / "sandbox" / ".agent_sessions" / "codex")
    path = run.folder / "stream.jsonl"
    try:
        with open(path, "rb") as stream:
            stream.seek(max(0, path.stat().st_size - 4_000_000))
            tail = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        if '"rate_limit_event"' in line:
            try:
                return json.loads(line).get("rate_limit_info")
            except ValueError:
                continue
    return None


def codex_limit_event(sessions: Path) -> dict[str, Any] | None:
    """The fullest limit of the account in the Codex session files, with the names of
    the Claude events.

    An account with paid credits can go on at a full limit, so it is not "rejected".
    """
    limits = last_rate_limits(sessions) or {}
    windows = [w for w in (limits.get("primary"), limits.get("secondary")) if w]
    windows = [w for w in windows if w.get("used_percent") is not None]
    if not windows:
        return None
    full = max(windows, key=lambda w: float(w["used_percent"]))
    minutes = int(full.get("window_minutes") or 0)
    used = float(full["used_percent"]) / 100
    credit = limits.get("credits") or {}
    paid = bool(credit.get("unlimited")) or (
        bool(credit.get("has_credits")) and float(credit.get("balance") or 0) > 0
    )
    return {
        "utilization": used,
        "rateLimitType": {300: "five_hour", 10080: "seven_day"}.get(
            minutes, f"{minutes}-minute"
        ),
        "resetsAt": full.get("resets_at") or 0,
        "status": "rejected" if used >= 1 and not paid else "allowed",
    }


def account_name(token_file: str) -> str:
    """A name for the account of a token file (its folder, as claude-lab)."""
    return Path(token_file).expanduser().parent.name


# --- scheduler -----------------------------------------------------------------


class Scheduler:
    """The state of all runs, and one cycle of work (:meth:`tick`)."""

    def __init__(self, job_files: list[Path]) -> None:
        LOGS.mkdir(parents=True, exist_ok=True)
        self.limits = dict(DEFAULT_LIMITS)
        self.boot = boot_id()
        self.runs: dict[str, Run] = {}
        self.last_agent_start = 0.0
        self.last_status = 0.0
        self.usage: dict[str, float] = {}
        self.history: list[tuple[float, int]] = []
        self.announced: set[str] = set()
        self.slow: set[str] = set()  # scenarios with a long evaluation
        self.last_fetch = 0.0
        self.fetch: subprocess.Popen[bytes] | None = None
        self.crashes: list[float] = []
        self.eval_wait: dict[str, float] = {}
        # token file -> (time when its usage limit resets, kind of limit)
        self.blocked: dict[str, list[Any]] = {}
        self.account_use: dict[str, str] = {}  # token file -> last use, for status
        # token file -> (share of the weekly limit, time when it resets)
        self.week_use: dict[str, list[float]] = {}
        self.load_state()
        for run in self.runs.values():
            if run.stage == "failed" and run.note.startswith("CUT"):
                self.block_account(run)
                self.continue_later(run)
        for path in job_files:
            self.add_jobs(path)
        self.save_state()

    # state

    def load_state(self) -> None:
        """Read ``state.json`` of an earlier scheduler."""
        state = read_json(SCHED / "state.json")
        if state:
            self.runs = {name: Run(**row) for name, row in state["runs"].items()}
            self.announced = set(state["announced"])
            self.slow = set(state.get("slow", []))
            self.last_agent_start = state["last_agent_start"]
            self.blocked = state.get("blocked", {})
            self.week_use = state.get("week_use", {})

    def save_state(self) -> None:
        """Write ``state.json`` in one step."""
        tmp = SCHED / "state.json.tmp"
        rows = {name: asdict(run) for name, run in self.runs.items()}
        tmp.write_text(
            json.dumps(
                {
                    "runs": rows,
                    "announced": sorted(self.announced),
                    "slow": sorted(self.slow),
                    "last_agent_start": self.last_agent_start,
                    "blocked": self.blocked,
                    "week_use": self.week_use,
                },
                indent=1,
            )
        )
        tmp.replace(SCHED / "state.json")

    def add_jobs(self, path: Path) -> None:
        """Add the runs of a job file that the state does not have yet."""
        for line in path.read_text().splitlines():
            args = line.split()
            if not args or args[0].startswith("#"):
                continue
            run = Run(phase=path.stem, args=args)
            scenario_row(run.scenario)
            if run.name in self.runs:
                continue
            if run.folder.exists():
                raise SystemExit(f"{run.folder} exists, and the state has no such run")
            self.runs[run.name] = run

    def read_limits(self) -> None:
        """Read ``limits.json`` (made with the defaults when it is missing)."""
        path = SCHED / "limits.json"
        if not path.exists():
            path.write_text(json.dumps(DEFAULT_LIMITS, indent=2) + "\n")
        found = read_json(path)
        if found is None:
            return  # an edit in progress: keep the last values
        new = {**DEFAULT_LIMITS, **found}
        if new != self.limits:
            changed = {k: v for k, v in new.items() if self.limits.get(k) != v}
            self.event(f"LIMITS {changed}")
            self.limits = new

    def event(self, text: str) -> None:
        """Write one line to ``events.log`` and to the terminal."""
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(SCHED / "events.log", "a", encoding="utf-8") as log:
            log.write(line + "\n")

    # processes

    def alive(self, pid: int | None, ticks: int | None, boot: str | None) -> bool:
        """The session leader *pid* still runs (and is the same process)."""
        if pid is None or boot != self.boot:
            return False
        try:  # reap it if it is a child of this scheduler
            os.waitpid(pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            pass
        stat = _stat(pid)
        return stat is not None and stat[1] == ticks and stat[2] != "Z"

    def start(
        self, run: Run, command: list[str], env: dict[str, str] | None = None
    ) -> None:
        """Start the job of the current stage of *run* in a session of its own."""
        stage = run.stage
        run.attempts[stage] = run.attempts.get(stage, 0) + 1
        log = LOGS / f"{run.name}.{stage}.log"
        with open(log, "a", encoding="utf-8") as out:
            out.write(f"--- {time.strftime('%F %T')} attempt {run.attempts[stage]}\n")
            out.flush()
            # pylint: disable-next=consider-using-with
            proc = subprocess.Popen(
                command,
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, **(env or {})},
            )
        run.pid, run.boot, run.started = proc.pid, self.boot, time.time()
        stat = _stat(proc.pid)
        run.start_ticks = stat[1] if stat else None
        if stage != "agent":
            # If memory runs out, the kernel stops these jobs before agent runs.
            try:
                Path(f"/proc/{proc.pid}/oom_score_adj").write_text("700")
            except OSError:
                pass
        self.event(
            f"START {stage} {run.name} (attempt {run.attempts[stage]}, "
            f"host free {host_free_gb():.1f} GB, gpu free {gpu_free_mb()} MB)"
        )
        self.save_state()

    def stop(self, run: Run) -> None:
        """Stop the job of *run* that this scheduler started (its whole session)."""
        if run.pid is None or not self.alive(run.pid, run.start_ticks, run.boot):
            return
        members = [
            int(entry)
            for entry in os.listdir("/proc")
            if entry.isdigit() and (_stat(int(entry)) or (0,))[0] == run.pid
        ]
        for pid in members:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    # stages

    def running(self, stage: str) -> list[Run]:
        """The runs with a running job of *stage*."""
        return [r for r in self.runs.values() if r.stage == stage and r.pid]

    def elsewhere(self, run: Run) -> bool:
        """True if another computer runs *run* (see the limit ``elsewhere``)."""
        listed = self.limits["elsewhere"]
        return (
            run.stage == "agent"
            and not run.pid
            and not run.attempts.get("agent")
            and not run.cont_from
            and (run.scenario in listed or run.name in listed)
        )

    def waiting(self, stage: str) -> list[Run]:
        """The runs that wait for a job of *stage*, in the order of the job files.

        Runs that were started before (a restart) come first.
        """
        found = [
            r
            for r in self.runs.values()
            if r.stage == stage and not r.pid and not self.elsewhere(r)
        ]
        first = self.limits["agent_first"] if stage == "agent" else []
        return sorted(
            found,
            key=lambda r: (
                0 if r.name in first else 1,
                0 if r.attempts.get(stage) else 1,
            ),
        )

    def end_stage(self, run: Run, next_stage: str) -> None:
        """Go to *next_stage* after the job of the current stage succeeded."""
        took = time.time() - (run.started or time.time())
        run.seconds[run.stage] = took
        self.event(f"DONE {run.stage} {run.name} ({took / 60:.0f} min)")
        run.stage, run.pid, run.start_ticks, run.started = next_stage, None, None, None

    def retry(self, run: Run, problem: str) -> None:
        """A job ended without its result: run it again, or give up."""
        stage = run.stage
        run.pid, run.start_ticks, run.started = None, None, None
        if run.attempts.get(stage, 0) >= int(self.limits["max_attempts"]):
            run.note = f"{stage}: {problem}"
            run.stage = "failed"
            self.event(f"ALERT {run.name} failed in {stage}: {problem}")
        else:
            self.event(f"RESTART {stage} {run.name}: {problem}")

    def check_agent(self, run: Run) -> None:
        """An agent run: its results.json ends the stage; its videos can go on."""
        results = read_json(run.folder / "results.json")
        alive = self.alive(run.pid, run.start_ticks, run.boot)
        cost = (results or {}).get("agent_cost_usd")
        if stopped_by_usage_limit(run):
            if alive:
                return  # run_agent.sh still renders the videos of the session
            self.block_account(run)
            run.pid, run.start_ticks, run.started = None, None, None
            run.attempts["agent"] = max(0, run.attempts.get("agent", 1) - 1)
            if results is not None and cost is not None and has_session(run):
                run.cost = cost
                self.event(
                    f"ALERT {run.name}: the agent session ended at a usage limit "
                    f"(cost ${cost:.2f}); it continues in a new session"
                )
                self.continue_later(run)
            else:  # nothing to continue: start it again
                moved = self.move_aside(run)
                self.event(
                    f"ALERT {run.name}: the agent session ended at a usage limit "
                    f"before any policy file (moved to {moved}); it starts again"
                )
            return
        cut = (
            last_turn_failed(run.folder / "stream.jsonl")
            if results is not None and MODEL.provider == "codex"
            else None
        )
        if cut is None and results is not None and cost is not None and cost >= 0.5:
            run.cost = cost
            run.agent_s = time.time() - (run.started or time.time())
            if alive:
                run.agent_pid, run.agent_ticks = run.pid, run.start_ticks
                run.agent_boot = run.boot
            self.event(
                f"RESULT {run.name}: cost ${cost:.2f}, preliminary solve rate "
                f"{results.get('solve_rate')}, resumes "
                f"{results.get('gen_subagent_resumes')}, rate-limit waits "
                f"{results.get('gen_rate_limit_retries')}"
            )
            if results.get("gen_interrupted_background_tasks"):
                self.event(
                    f"WARNING {run.name}: the session ended with "
                    f"{results['gen_interrupted_background_tasks']} stopped tasks"
                )
            if results.get("gen_api_error_hit"):
                self.event(f"ALERT {run.name}: the session ended with an API error")
            self.end_stage(run, "eval")
            self.check_costs()
            return
        if alive:
            return
        reason = crash_reason(run) if results is None else f"no session (cost {cost})"
        if cut is not None:  # the preliminary evaluation ran on unfinished policies
            reason = f"the session was cut off (cost {cost}): {cut[:150]}"
        if results is None and session_ended(run) and not run.attempts.get("finish"):
            self.event(f"CRASH evaluation of agent run {run.name}: {reason}")
            started = run.started
            run.attempts["finish"] = 1
            run.attempts["agent"] -= 1  # not a new session
            self.start(
                run,
                [PYTHON, str(SCRIPTS / "finish_run.py"), *run_args(run)],
                self.prelim_env(run),
            )
            run.started = started
            return
        if run.boot != self.boot:
            reason = "the computer restarted"
            run.attempts["agent"] -= 1
        moved = self.move_aside(run)
        self.crashes.append(time.time())
        self.event(f"CRASH agent {run.name}: {reason} (moved to {moved})")
        self.retry(run, reason)

    def prelim_env(self, run: Run) -> dict[str, str]:
        """The length of the preliminary evaluation, if limits.json sets it."""
        episodes = self.limits["prelim_episodes"].get(run.scenario)
        return {} if episodes is None else {"PRELIM_EPISODES": str(int(episodes))}

    def continue_later(self, run: Run) -> None:
        """Keep the cut session as ``<run>-s<n>``; the run continues it later."""
        n = 1
        while (OUTPUTS / f"{run.name}-s{n}").exists():
            n += 1
        earlier = f"{run.name}-s{n}"
        for suffix in ("", ".log", "-history.log"):
            if (OUTPUTS / f"{run.name}{suffix}").exists():
                shutil.move(
                    str(OUTPUTS / f"{run.name}{suffix}"),
                    str(OUTPUTS / f"{earlier}{suffix}"),
                )
        run.cont_from = earlier
        run.stage, run.note = "agent", f"continues {earlier} (usage limit)"
        self.event(f"CONTINUE {run.name}: a new session continues {earlier}")

    def block_account(self, run: Run) -> None:
        """Start no agent run with the account of *run* until its limit resets."""
        info = last_limit_event(run) or {}
        reset = float(info.get("resetsAt") or time.time() + 3600)
        account = run.account or self.limits["accounts"][0]
        if self.blocked.get(account, [0])[0] < reset:
            self.blocked[account] = [reset, info.get("rateLimitType")]
            self.event(
                f"ALERT account {account_name(account)} is at its "
                f"{info.get('rateLimitType')} usage limit until "
                f"{time.strftime('%a %b %d %H:%M', time.localtime(reset))}"
            )

    def pick_account(self) -> str | None:
        """The first account of ``accounts`` that is not at a usage limit."""
        for account in self.limits["accounts"]:
            if not Path(account).expanduser().exists():
                continue
            if self.blocked.get(account, [0])[0] > time.time():
                continue
            if not self.login_lasts(account) or self.at_usage_stop(account):
                continue
            until = self.limits["account_until"].get(account)
            if until is not None and time.time() > float(until):
                continue
            return account
        return None

    def at_usage_stop(self, account: str) -> bool:
        """The account has used the share of its weekly limit that the study may use."""
        stop = self.limits["usage_stop"].get(account)
        used, reset = self.week_use.get(account, (0.0, 0.0))
        if stop is None or used < float(stop) or time.time() > reset:
            return False
        key = f"stop {account} {stop} {reset}"
        if key not in self.announced:
            self.announced.add(key)
            self.event(
                f"ALERT account {account_name(account)} has used {used:.0%} of its "
                f"weekly limit (usage_stop {float(stop):.0%}): no new agent runs"
            )
        return True

    def login_lasts(self, account: str) -> bool:
        """A Codex login is valid for long enough to start a run with it."""
        path = Path(account).expanduser()
        if MODEL.provider != "codex" or path.name != "auth.json":
            return True
        left = login_hours_left(path)
        if left is None:
            return True
        need = float(self.limits["min_login_h"])
        for hours, text in ((need, "no new agent runs"), (2 * need, "log in again")):
            key = f"login {account} {hours}"
            if left >= hours:
                self.announced.discard(key)
            elif key not in self.announced:
                self.announced.add(key)
                self.event(
                    f"ALERT the login of {account_name(account)} ends in {left:.0f} h: "
                    f"{text} (codex_login.sh login)"
                )
        return left >= need

    def watch_usage(self) -> None:
        """Alert when an account nears a usage limit; block one that reached it."""
        shares: set[str] = set()  # accounts with a reported share in this tick
        for run in self.running("agent"):
            info = last_limit_event(run)
            if not info:
                continue
            account = run.account or self.limits["accounts"][0]
            used = info.get("utilization")
            kind = info.get("rateLimitType")
            reset = info.get("resetsAt") or 0
            week = (info.get("unifiedWindows") or {}).get("seven_day") or {}
            if week.get("utilization") is not None:
                new = [float(week["utilization"]), float(week.get("resetsAt") or 0)]
                old = self.week_use.get(account, [0.0, 0.0])
                # the newest window, and in it the highest share of all running agents
                self.week_use[account] = max(old, new, key=lambda u: (u[1], u[0]))
                if used is None:
                    used, reset = self.week_use[account]
                    kind = "seven_day"
            # Paid credits can carry a full limit; a run that sleeps shows they do not.
            refused = used is not None and used >= 1 and rate_limited(run)
            if info.get("status") == "rejected" or refused:
                if self.blocked.get(account, [0])[0] < float(reset):
                    self.block_account(run)
                continue
            if used is None:  # the stream reports a share only from 0.75 on
                if account not in shares:
                    self.account_use[account] = "under 75% of each limit"
                continue
            shares.add(account)
            self.account_use[account] = (
                f"{used:.0%} of its {kind} limit (resets "
                f"{time.strftime('%a %b %d %H:%M', time.localtime(reset))})"
            )
            key = f"usage {account} {kind} {reset}"
            alert = self.limits["usage_alert"]
            if isinstance(alert, dict):
                alert = alert.get(account, 0.9)
            if used >= float(alert) and key not in self.announced:
                self.announced.add(key)
                self.event(
                    f"ALERT account {account_name(account)} has used {used:.0%} of "
                    f"its {kind} usage limit (resets "
                    f"{time.strftime('%a %b %d %H:%M', time.localtime(reset))})"
                )

    def move_aside(self, run: Run) -> str:
        """Move the folder and the logs of a crashed agent run away."""
        n = 1
        while (CRASHED / f"{run.name}.{n}").exists():
            n += 1
        target = CRASHED / f"{run.name}.{n}"
        target.mkdir(parents=True)
        for name in (run.name, f"{run.name}.log", f"{run.name}-history.log"):
            if (OUTPUTS / name).exists():
                shutil.move(str(OUTPUTS / name), str(target / name))
        return str(target.relative_to(REPO))

    def redo_lost(self, run: Run, lost: int) -> None:
        """Run only the lost batches of the evaluation again (see eval_worlds.py)."""
        old = OUTPUTS / "crashed" / f"{run.name}-fulleval.lost"
        old.parent.mkdir(exist_ok=True)
        (OUTPUTS / f"{run.name}-fulleval").rename(old)
        (OUTPUTS / f"{run.name}-fulleval.log").rename(old.with_name(old.name + ".log"))
        run.redo = str(old / "results.json")
        run.pid, run.start_ticks, run.started = None, None, None
        run.solve_rate = None
        self.event(f"REDO {run.name}: {lost} lost batches of the evaluation")

    def check_jobs(self) -> None:
        """Look at each running job, and at the results of the jobs that ended."""
        for run in self.running("agent"):
            self.check_agent(run)
        for run in self.running("eval"):
            if self.alive(run.pid, run.start_ticks, run.boot):
                continue
            problem = eval_problem(run)
            if problem is None:
                results = read_json(OUTPUTS / f"{run.name}-fulleval" / "results.json")
                run.solve_rate = results.get("solve_rate")
                lost = lost_batches(run)
                if lost and not run.redo:
                    self.redo_lost(run, lost)
                    continue
                recorded = traces_problem(run) is None
                self.end_stage(run, "upload" if recorded else "traces")
                run.held = lost > 0
                if lost:
                    run.note = f"HELD: the evaluation lost {lost} batches"
                    self.event(f"ALERT {run.name} {run.note}, no upload")
            elif "results.json" in problem:
                self.retry(run, problem)
            else:  # a policy file that is missing or does not load: no retry helps
                run.attempts["eval"] = int(self.limits["max_attempts"])
                self.retry(run, problem)
        for run in self.running("traces"):
            if not self.alive(run.pid, run.start_ticks, run.boot):
                problem = traces_problem(run)
                if problem is None:
                    self.end_stage(run, "upload")
                else:
                    self.retry(run, problem)
        for run in self.running("upload"):
            if not self.alive(run.pid, run.start_ticks, run.boot):
                if (LOGS / f"{run.name}.uploaded").exists():
                    evaluated = eval_problem(run) is None
                    self.end_stage(run, "done" if evaluated else "later")
                    run.replace = not evaluated
                    run.note = ""
                else:
                    self.retry(run, "the build or the upload failed (see its log)")
        for run in self.runs.values():
            if run.agent_pid and not self.alive(
                run.agent_pid, run.agent_ticks, run.agent_boot
            ):
                run.agent_pid = run.agent_ticks = None

    def deferred(self, scenario: str) -> bool:
        """True if the evaluations of *scenario* wait for another computer."""
        return scenario not in self.limits["eval_here"] and (
            scenario in self.slow or scenario in self.limits["defer_evals"]
        )

    def fetch_evals(self) -> None:
        """Get the evaluations that other computers made (see eval_pending.py)."""
        if self.fetch is not None and self.fetch.poll() is not None:
            if self.fetch.returncode:
                self.event("WARNING the fetch of evaluations failed (logs/fetch.log)")
            self.fetch = None
        later = [r for r in self.waiting("later") if r.replace]
        for run in later:
            if eval_problem(run) is None:
                results = read_json(OUTPUTS / f"{run.name}-fulleval" / "results.json")
                run.solve_rate = results.get("solve_rate")
                run.stage = "upload"
                self.event(f"FETCHED eval {run.name}")
        if later and self.fetch is None and time.time() - self.last_fetch > FETCH_S:
            self.last_fetch = time.time()
            with open(LOGS / "fetch.log", "a", encoding="utf-8") as out:
                # pylint: disable-next=consider-using-with
                self.fetch = subprocess.Popen(
                    FETCH, cwd=REPO, stdout=out, stderr=subprocess.STDOUT
                )

    def defer_evals(self) -> None:
        """Find the scenarios with long evaluations, and move their waiting runs on."""
        for run in self.running("eval"):
            age = (time.time() - (run.started or time.time())) / 60
            if age > self.limits["defer_eval_min"] and run.scenario not in self.slow:
                self.slow.add(run.scenario)
                if self.deferred(run.scenario):
                    self.event(
                        f"DEFER the evaluations of {run.scenario}: {run.name} runs "
                        f"for {age:.0f} min"
                    )
        for run in self.waiting("eval"):
            if self.deferred(run.scenario) and not run.redo:
                run.stage = (
                    "traces"
                    if traces_problem(run)
                    else "later" if run.replace else "upload"
                )
                self.event(f"LATER eval {run.name}")
        for run in self.waiting("later"):
            if not self.deferred(run.scenario):
                run.stage = "eval"
            elif not run.replace:  # not in the data set yet
                run.stage = "upload"

    def check_costs(self) -> None:
        """Alert once when the mean cost of a run is much above the plan."""
        costs = [r.cost for r in self.runs.values() if r.cost]
        mean = sum(costs) / len(costs)
        if (
            len(costs) >= 5
            and mean > float(self.limits["cost_alert_usd"])
            and "cost" not in self.announced
        ):
            self.announced.add("cost")
            self.event(f"ALERT mean cost of {len(costs)} runs is ${mean:.2f}")

    def announce(self) -> None:
        """Report finished scenarios and phases once."""
        groups: dict[str, list[Run]] = defaultdict(list)
        for run in self.runs.values():
            if self.elsewhere(run):
                continue
            groups[f"{run.phase}/{run.scenario}"].append(run)
            groups[run.phase].append(run)
        for key, runs in groups.items():
            left = sum(r.stage == "later" for r in runs)
            key += f" ({left} evaluations left for later)" if left else ""
            if key in self.announced or any(
                r.stage not in ("done", "failed", "later") for r in runs
            ):
                continue
            self.announced.add(key)
            failed = [r.name for r in runs if r.stage == "failed"]
            kind = "SCENARIO_DONE" if "/" in key else "PHASE_DONE"
            self.event(f"{kind} {key}: {len(runs)} runs, failed: {failed or 'none'}")

    # admission

    def spare_gb(self, free: float) -> float:
        """Free memory after the floor and the growth reserve of the running jobs."""
        reserve = float(self.limits["floor_gb"])
        for stage, key in (
            ("agent", "agent_gb"),
            ("eval", "eval_gb"),
            ("traces", "traces_gb"),
            ("upload", "upload_gb"),
        ):
            for run in self.running(stage):
                used = self.usage.get(run.name, 0.0)
                reserve += max(0.0, float(self.limits[key]) - used)
        return free - reserve

    def start_jobs(self, free: float, gpu: int, pressure: float) -> None:
        """Start the jobs that the limits permit, the late stages first."""
        lim = self.limits
        spare = self.spare_gb(free)
        if not self.running("upload") and spare >= lim["upload_gb"]:
            for run in self.waiting("upload"):
                if run.agent_pid or run.held:
                    continue  # its commit videos are not finished, or no valid result
                self.start_upload(run)
                spare -= lim["upload_gb"]
                break
        if (
            len(self.running("traces")) < lim["max_traces"]
            and spare >= lim["traces_gb"]
        ):
            for run in self.waiting("traces")[:1]:
                self.start_traces(run)
                spare -= lim["traces_gb"]
        timed = {r.scenario for r in self.runs.values() if "eval" in r.seconds}
        for run in self.waiting("eval"):
            if len(self.running("eval")) >= lim["max_evals"]:
                break
            if run.scenario not in timed and any(
                r.scenario == run.scenario for r in self.running("eval")
            ):
                continue  # the first evaluation of a scenario shows how long it takes
            since = self.eval_wait.setdefault(run.name, time.time())
            # The policy-time limit of an episode is wall-clock time, so a busy CPU
            # can cost a slow policy its episodes. Wait for a quieter CPU.
            if pressure > lim["max_eval_cpu_pressure"] and time.time() - since < 3600:
                break
            if spare < lim["eval_gb"] or gpu < 6000:
                break
            self.eval_wait.pop(run.name, None)
            command = [str(SCRIPTS / "full_eval_worlds.sh"), run.name, run.env]
            self.start(
                run,
                [*command, str(run.k), run.seed, *run.args[5:]],
                {"REDO_FROM": run.redo},
            )
            spare -= lim["eval_gb"]
        waiting = self.waiting("agent")
        if (
            not waiting
            or lim["pause"]
            or len(self.running("agent")) >= lim["max_agents"]
            or time.time() - self.last_agent_start < lim["agent_gap_s"]
            or spare < lim["agent_gb"]
            or gpu < lim["min_gpu_free_mb"]
            or any(rate_limited(r) for r in self.running("agent"))
        ):
            return
        recent = [t for t in self.crashes if time.time() - t < 3600]
        if len(recent) >= 3:
            if "crashes" not in self.announced:
                self.announced.add("crashes")
                self.event("ALERT 3 crashes in one hour: no new agent runs for a while")
            return
        self.announced.discard("crashes")
        account = self.pick_account()
        if account is None:
            return  # every account is at a usage limit
        self.last_agent_start = time.time()
        run = waiting[0]
        run.account = account
        # The scheduler has checked the memory, so the guards of run_agent.sh are off.
        env = {
            **self.prelim_env(run),
            "MIN_HOST_FREE_GB": "0",
            "MIN_GPU_FREE_MB": "0",
            "ROBOCODE_CONTAINER_MEMORY": str(self.limits["container_memory"]),
            (
                "CODEX_ACCOUNT_FILE"
                if MODEL.provider == "codex"
                else "CLAUDE_TOKEN_FILE"
            ): str(Path(account).expanduser()),
        }
        if run.cont_from:
            spent = read_json(OUTPUTS / run.cont_from / "results.json") or {}
            left = float(run.args[3]) - float(spent.get("agent_cost_usd") or 0.0)
            command = [
                str(SCRIPTS / "run_continue.sh"),
                run.cont_from,
                run.env,
                str(run.k),
                f"{left:.2f}",
                run.seed,
                "experiments/continue_notes/usage_limit.md",
                *run.args[5:],
            ]
            self.start(run, command, {**env, "CONT_NAME": run.name})
        else:
            self.start(run, [str(SCRIPTS / "run_agent.sh"), *run.args], env)
        self.event(f"ACCOUNT {run.name}: {account_name(account)}")

    def start_traces(self, run: Run) -> None:
        """Register the run, record its traces and write the motion files."""
        short, count = scenario_row(run.scenario)
        item = f"{run.name}:{run.method}:{run.k}:{run.seed}"
        pattern = " ".join(
            f"outputs/strategy_traces_local/{m}/{short}/seed{run.seed}/commit*/inst*"
            for m in (
                [run.method]
                if run.k == 1
                else [f"{run.method}-p{i}" for i in range(1, run.k + 1)]
            )
        )
        script = (
            f"{SCRIPTS}/post_runs.sh {run.env} {short} {count} {item}; "
            f"{PYTHON} -m experiments.strategy_traces.motion $(ls -d {pattern})"
        )
        self.start(
            run,
            ["bash", "-c", script],
            {
                "EVALQ": str(SCHED / "unused.evalq"),  # full_eval.sh ran already
                "TRACE_JOBS": str(self.limits["trace_jobs"]),
            },
        )

    def start_upload(self, run: Run) -> None:
        """Build the batch of the run and upload it."""
        batch = f"{BATCH_PREFIX}-{run.name}"
        shutil.rmtree(BATCHES / batch, ignore_errors=True)  # of a failed attempt
        hf = " ".join(HF)
        mark = LOGS / f"{run.name}.uploaded"
        mark.unlink(missing_ok=True)
        # a failed upload can have reached the Hub in part: a second try replaces it
        again = run.replace or run.attempts.get("upload", 0) > 0
        replace = " --replace" if again else ""
        replace += " --pending" if eval_problem(run) else ""
        script = (
            f"set -e; {hf} build --batch {batch}{replace} --runs {run.name}; "
            # the Hub refuses a commit while another computer commits (409)
            f"for try in 1 2 3 4 5; do if {hf} upload --batch {batch}; "
            f"then touch {mark}; break; fi; sleep 60; done; test -e {mark}"
        )
        self.start(run, ["bash", "-c", script])

    def protect_memory(self, free: float) -> None:
        """Stop the newest job that can run again when memory is almost gone."""
        if free >= float(self.limits["evict_gb"]):
            return
        jobs = [r for s in ("traces", "eval") for r in self.running(s)]
        self.event(f"LOW MEMORY host free {free:.1f} GB, {len(jobs)} jobs can stop")
        if jobs:
            run = max(jobs, key=lambda r: r.started or 0)
            self.stop(run)
            run.attempts[run.stage] -= 1
            self.event(f"EVICT {run.stage} {run.name}")
            run.pid = run.start_ticks = run.started = None

    # reports

    def measure(self, free: float, gpu: int, pressure: float) -> None:
        """Measure the memory of each job and log it."""
        sessions, containers = session_memory(), container_memory()
        self.usage = {}
        path = SCHED / "usage.csv"
        new = not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            if new:
                writer.writerow(
                    ["time", "run", "stage", "age_min", "host_gb", "container_gb"]
                )
            now = time.strftime("%F %T")
            writer.writerow([now, "TOTAL", f"gpu_free={gpu}", pressure, f"{free:.2f}"])
            for run in self.runs.values():
                if not run.pid and not run.agent_pid:
                    continue
                host = sessions.get(run.pid or -1, 0.0)
                inside = containers.get(run.name, 0.0) if run.stage == "agent" else 0.0
                self.usage[run.name] = host + inside
                age = (time.time() - (run.started or time.time())) / 60
                writer.writerow(
                    [now, run.name, run.stage, f"{age:.0f}", f"{host:.2f}"]
                    + [f"{inside:.2f}"]
                )

    def mean_hours(self, k: int) -> float:
        """The expected time of an agent run: the earlier mean (with the weight of
        two runs) and the runs of this study with a similar K."""
        points = sorted(PRIOR_HOURS.items())
        prior = points[-1][1]
        for (k0, h0), (k1, h1) in zip(points, points[1:]):
            if k0 <= k <= k1:
                prior = h0 + (h1 - h0) * (k - k0) / (k1 - k0)
                break
        done = [
            r.agent_s / 3600
            for r in self.runs.values()
            if r.agent_s and abs(r.k - k) <= (0 if k == 1 else 1)
        ]
        return (2 * prior + sum(done)) / (2 + len(done))

    def eta(self, slots: int) -> dict[str, float]:
        """The expected end of each phase (seconds from now): the waiting agent runs
        go to *slots* parallel places in order, then each needs its later stages."""
        tails = [
            sum(r.seconds.get(s, 0) for s in STAGES[1:])
            for r in self.runs.values()
            if r.stage == "done"
        ]
        tail = sum(tails) / len(tails) if tails else 3600.0
        ends: dict[str, float] = defaultdict(float)
        places = []
        for run in self.running("agent"):
            age = time.time() - (run.started or time.time())
            left = max(0.15 * age, self.mean_hours(run.k) * 3600 - age, 600)
            places.append(left)
            ends[run.phase] = max(ends[run.phase], left + tail)
        places += [0.0] * max(0, slots - len(places))
        for run in self.waiting("agent"):
            places.sort()
            places[0] += self.mean_hours(run.k) * 3600
            ends[run.phase] = max(ends[run.phase], places[0] + tail)
        for run in self.runs.values():
            if run.stage in STAGES[1:]:
                ends[run.phase] = max(ends[run.phase], tail)
        return ends

    def write_status(self, free: float, gpu: int, pressure: float) -> None:
        """Write ``status.txt``."""
        now = time.time()
        self.history.append((now, len(self.running("agent"))))
        self.history = [(t, n) for t, n in self.history if now - t < 3 * 3600]
        mean = sum(n for _, n in self.history) / len(self.history)
        slots = max(1, round(max(mean, len(self.running("agent")))))
        ends = self.eta(slots)
        lines = [
            f"{time.strftime('%F %T')}  host free {free:.1f} GB (spare "
            f"{self.spare_gb(free):.1f})  gpu free {gpu / 1024:.0f} GB  "
            f"load {os.getloadavg()[0]:.0f}  cpu pressure {pressure:.0f}%"
        ]
        limited = [r.name for r in self.running("agent") if rate_limited(r)]
        if limited:
            lines.append(f"USAGE LIMIT: {len(limited)} runs wait for the reset")
        if self.limits["pause"]:
            lines.append("PAUSED (limits.json): no new agent runs")
        for account in self.limits["accounts"]:
            until = self.blocked.get(account, [0])[0]
            state = (
                f"at its limit until {time.strftime('%a %b %d %H:%M', time.localtime(until))}"
                if until > now
                else self.account_use.get(account, "no usage reported yet")
            )
            lines.append(f"account {account_name(account)}: {state}")
        if self.pick_account() is None:
            lines.append(
                "USAGE LIMIT: every account is at its limit; no new agent runs"
            )
        for phase in dict.fromkeys(r.phase for r in self.runs.values()):
            runs = [r for r in self.runs.values() if r.phase == phase]
            count = Counter(
                (
                    "on another computer"
                    if self.elsewhere(r)
                    else (
                        "eval later"
                        if r.stage == "later"
                        else r.stage
                        + ("" if r.pid or r.stage in ("done", "failed") else " (waits)")
                    )
                )
                for r in runs
            )
            costs = [r.cost for r in runs if r.cost]
            lines.append(
                f"{phase}: {count['done']}/{len(runs)} done; "
                + ", ".join(f"{n} {s}" for s, n in count.items() if s != "done")
            )
            if costs:
                lines.append(f"  mean cost ${sum(costs) / len(costs):.2f}")
            if phase in ends:
                when = time.strftime("%a %F %H:%M", time.localtime(now + ends[phase]))
                lines.append(
                    f"  ETA {when} (in {ends[phase] / 3600:.0f} h, {slots} agent "
                    "runs at a time)"
                )
        lines.append("")
        lines.append(f"{'run':40} {'state':18} {'elapsed':>8} {'GB':>5}  result")
        order = {"running": 0, "waits": 1}

        def state(run: Run) -> str:
            if run.stage in ("done", "failed"):
                return run.stage
            if run.stage == "later":
                return "eval later"
            return f"{run.stage} {'running' if run.pid else 'waits'}"

        started = [
            r
            for r in self.runs.values()
            if r.attempts.get("agent") or r.stage != "agent"
        ]
        for run in sorted(
            started, key=lambda r: (order.get(state(r).split()[-1], 2), r.phase)
        ):
            elapsed = f"{(now - run.started) / 3600:.1f} h" if run.started else ""
            if not elapsed and run.agent_s:
                elapsed = f"({run.agent_s / 3600:.1f} h)"
            used = f"{self.usage[run.name]:.1f}" if run.name in self.usage else ""
            result = []
            if run.cost:
                result.append(f"${run.cost:.2f}")
            if run.solve_rate is not None:
                result.append(f"solve rate {run.solve_rate:.2f}")
            tries = run.attempts.get("agent", 0)
            if tries > 1:
                result.append(f"agent attempt {tries}")
            if run.note:
                result.append(run.note)
            lines.append(
                f"{run.name:40} {state(run):18} {elapsed:>8} {used:>5}  "
                + ", ".join(result)
            )
        queued = [r.name for r in self.waiting("agent") if not r.attempts.get("agent")]
        lines.append("")
        lines.append(f"queued ({len(queued)}): {' '.join(queued[:12])}")
        tmp = STATE / "status.txt.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(STATE / "status.txt")

    def tick(self) -> bool:
        """One cycle. Returns False when every run is done or failed."""
        self.read_limits()
        free, gpu, pressure = host_free_gb(), gpu_free_mb(), cpu_pressure()
        self.protect_memory(free)
        self.check_jobs()
        self.watch_usage()
        self.fetch_evals()
        self.defer_evals()
        self.measure(free, gpu, pressure)
        self.start_jobs(host_free_gb(), gpu, pressure)
        self.announce()
        self.save_state()
        if time.time() - self.last_status >= 55:
            self.last_status = time.time()
            self.write_status(free, gpu, pressure)
        return any(
            r.stage not in ("done", "failed") and not self.elsewhere(r)
            for r in self.runs.values()
        )


def main() -> None:
    """Run the scheduler until every run of the job files is done."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("jobs", nargs="+", type=Path, help="job files, in order")
    args = parser.parse_args()
    SCHED.mkdir(parents=True, exist_ok=True)
    with open(SCHED / "lock", "w", encoding="ascii") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit("another scheduler runs")
        os.set_inheritable(lock.fileno(), False)
        sched = Scheduler(args.jobs)
        sched.event(f"SCHEDULER started, {len(sched.runs)} runs")
        errors = 0
        while True:
            try:
                if not sched.tick():
                    break
                errors = 0
            except Exception:  # pylint: disable=broad-exception-caught
                errors += 1
                traceback.print_exc()
                if errors in (1, 10):
                    last = traceback.format_exc().strip().splitlines()[-1]
                    sched.event(f"ALERT scheduler error ({errors}): {last}")
            time.sleep(TICK_S)
        sched.write_status(host_free_gb(), gpu_free_mb(), cpu_pressure())
        sched.event("SCHEDULER finished: no work left")


if __name__ == "__main__":
    main()

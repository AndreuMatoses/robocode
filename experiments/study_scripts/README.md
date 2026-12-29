# Study scripts: diverse policies vs independent runs

These scripts ran the strategy-diversity study (December 2026): one agent asked
for K policies with "different strategies" (`approach.num_policies`, see
`docs/diverse-policies.md`) against K independent single runs, on the KinDER
dynamic3d scenarios with the GPU batch environments (`docs/gpu-batch-envs.md`).

The runs of December 2026 use Opus 5.5 (another model: see "Another model"), the strict black box, and the GPU batch for the agent and
for the evaluation. Queues, progress and logs go to `outputs/study_state/`
(`STUDY_STATE`), which git ignores like the rest of `outputs/`.

## Setup on a new machine

- `uv sync --all-extras --no-extra libero`, then the packages that `uv sync`
  removes: `uv pip install 'pyarrow<18'` (trace tables), and for runs that allow
  PyTorch in the policy, CPU PyTorch on the host:
  `uv pip install torch==2.7.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu`.
- Docker images: `bash docker/build_strict_blackbox.sh`; for PyTorch runs,
  `--torch` (CPU PyTorch in the sandbox) or `--torch-cuda` (CUDA PyTorch, for
  `agent_gpu=true`). Both variants use PyTorch 2.7.1, the same version as the host.
- `agent_gpu=true` needs the NVIDIA container toolkit (`docker info` lists the
  `nvidia` runtime).
- The host firewall must let the containers reach the host env server (a ufw rule
  for `docker0`).
- `~/.config/robocode/eval_seed` (the private eval seed; never print it or give it
  to an agent) and the Claude token in `~/.config/claude-lab/token` (or set
  `CLAUDE_TOKEN_FILE`).
- Humanoid (Sprout) runs: the vendor model in
  `third-party/kindergarden/src/kinder/envs/dynamic3d/models/fauna_sprout/`
  (not distributed; see `third-party/kindergarden/docs/sprout.md`).
- Cupboard runs and evaluations: the `mimiclabs-lab2` scene. Its meshes and textures
  are not in git; `third-party/kindergarden/scripts/download_mimiclabs_assets.py` gets
  them. The other Phase B scenarios use the plain scene.
- A Slurm job sees all threads of the node in `os.cpu_count()`: for K > 1 set
  `batch_env.policy_workers=8`, or an evaluation starts 5 x K policy processes.
- `python experiments/study_scripts/batch_check.py <config> ...` makes a small batch
  for each evaluation count of a scenario: run it once before the first runs.

## Scripts

| Script | Use |
| --- | --- |
| `run_agent.sh` | One agent run, a preliminary evaluation (10 episodes), per-commit videos |
| `scheduler.py` | All stages of the job files (agent, evaluation, traces, upload), admitted on measured memory; replaces `run_queue.sh`, `driver.sh` and `eval_queue.sh` |
| `finish_run.py` | Completes a run whose session ended but whose preliminary evaluation crashed, for example because a scratch file of the agent (`timeit.py`) hides a standard module; `scheduler.py` calls it |
| `run_queue.sh` | Run the agent jobs of a job file, a few at a time |
| `driver.sh` | Post-process a job file's runs scenario by scenario, run their full evaluations |
| `post_runs.sh` | Register runs, record their traces, make grid videos, queue evaluations |
| `full_eval.sh` | Full evaluation of one finished run (100 episodes) |
| `backfill_traces.py` | Record the trace instances that finished runs lack (the study went from 10 to 50 traces per policy), then their motion files |
| `full_eval_worlds.sh`, `eval_worlds.py` | `full_eval.sh`, but an unstable world (NaN state) loses only its own episode, not its batch; `REDO_FROM=<results.json>` runs only the lost batches of an earlier evaluation. `scheduler.py` uses it |
| `eval_pending.py` | Full evaluations on other computers, with the data set as the queue (see "Evaluations on other computers") |
| `eval_queue.sh` | Run the evaluations of a queue file, a few at a time |
| `run_continue.sh` | Continue a run's agent session with a new budget (neutral note only) |
| `models.txt`, `study_models.py` | The models of the study; `STUDY_MODEL` chooses one |
| `codex_login.sh` | Log in to the Codex account of the study, and show how long the login is valid |
| `jobs/full_design.txt` | All 370 runs of the design, to repeat it with another model |
| `scenarios.txt` | Scenario label, config, registry name and trace count |
| `envserver_check.sh`, `memlog.sh` | Watch for crashed env servers and for memory |
| `interrupted_sessions.py` | Find sessions that ended while background tasks ran |
| `cpu_dt_check.py` | Run a registered policy on the CPU at a chosen physics timestep |
| `hf_dataset.py` | Build a batch of runs for the Hugging Face data set, and upload it |
| `repack_dataset.py` | Merge the table files of all batches on the Hub into one file for each table |
| `patch_dynamic_os_import.py` | The verified harness patch of `__import__("os")` (used once, ScoopPour3D K=9) |

## Another model

`STUDY_MODEL=<tag>` chooses a row of `models.txt` for every script. Without it, the
scripts run Opus 5.5 as before. The tag is in the run folders
(`tossing-single-astra63-r42`), the method names (`astra63-div3`) and the queue folder
(`outputs/study_state_astra63/`), so the models do not mix.

GPT-6.3 Astra (`astra63`) runs in the Codex CLI:

```bash
# 1. The agent image with a newer Codex CLI. The Opus image stays as it is.
CODEX_VERSION=0.180.0 CLAUDE_CODE_VERSION=2.1.348 \
    IMAGE_TAG=robocode-strict-blackbox-codex180 bash docker/build_strict_blackbox.sh
# 2. The account, on each computer (do not copy the login file), or an API key in
#    ~/.config/codex-lab/api_key with that file as the account.
experiments/study_scripts/codex_login.sh login
# 3. One run, or the whole design.
export STUDY_MODEL=astra63
experiments/study_scripts/run_agent.sh tossing3d_generalized tossing-single 1 15 42
.venv/bin/python experiments/study_scripts/scheduler.py \
    experiments/study_scripts/jobs/full_design.txt
```

- The preset `codex_gpt63` gives Codex the conditions of the Claude runs: the agent sees
  its budget, gets no advice on how to use it, and its session ends when it ends its
  turn. The older Codex presets ask the agent to confirm its confidence instead.
- A difference stays: `CLAUDE.md` tells Claude to use subagents; `AGENTS.md` has no such
  line, and the Codex CLI tells its model to use them only on request.
- Agents get the login without its refresh token, because parallel refreshes make each
  other invalid. The scheduler starts no run when the login ends within `min_login_h`.
- With a ChatGPT login the cost is not a charge: it is the usage at the API prices, and
  the budget cap uses it.

## A phase of runs

```bash
S=experiments/study_scripts
# 1. Agent runs, at most 3 at a time, 5 minutes apart, with memory guards.
nohup $S/run_queue.sh $S/jobs/phase_a.txt 3 300 &
# 2. Post-processing and full evaluations, scenario by scenario.
nohup $S/driver.sh $S/jobs/phase_a.txt > outputs/study_state/phase_a.driver 2>&1 &
```

PyTorch runs (for example the humanoid tasks) add overrides to the job line:

```
sprout_shelf3d sprout-shelf-single 1 50 42 strict_extra_packages=[torch] strict_image=robocode-strict-blackbox-torch max_steps=3000
sprout_shelf3d sprout-shelf-single 1 50 42 strict_extra_packages=[torch] strict_image=robocode-strict-blackbox-torch-cuda agent_gpu=true max_steps=3000
```

The second line gives the agent the GPU for its own training. The prompt then
says that the evaluation runs `approach.py` on the CPU. The agent's training
shares the GPU memory with the env servers, so run fewer such jobs at a time.

A job line holds the arguments of `run_agent.sh`:
`<env config> <label> <k> <budget> <seed> [hydra override ...]`. Labels are
`<scenario>-single` or `<scenario>-diverse<K>`; `driver.sh` uses them to group
runs by scenario (`scenarios.txt`). The override values must not contain spaces
(`read -a` splits them); run `run_agent.sh` directly for such a value, for
example `'approach.diversity_qualifier="semantically different"'`.

Conventions of the study: budget $15 for a single run and $10 x K (at most $50)
for a diverse run; seed 42 for diverse runs; single-run seeds in this order:
42, 424, 4422, 444, 4242, 222, 24, 2424, 4224, 2244.

## The data set on Hugging Face

The runs go to the private data set `andreu-collabs/diverse-strategies-gentamp`
with `hf_dataset.py` (`hf auth login` first). After a phase is post-processed and
evaluated:

```bash
H="uv run --no-sync --with huggingface_hub python experiments/study_scripts/hf_dataset.py"
$H build --batch m2-2026-12-20   # the runs of the registry that are not on the Hub yet
$H upload --batch m2-2026-12-20
```

- A batch name is `<computer>-<date>`: `m1` is the first computer, `m2` the new one.
  Each batch writes table files of its own (`data/<table>/<batch>.parquet`), so the
  computers never write over the files of each other.
- `build` takes only runs with a complete full evaluation, and it writes to
  `outputs/hf_dataset/<batch>/`. It removes the eval seed and the batch seeds that
  come from it. Then it searches the batch for them and for the Claude token, and
  it stops if it finds one. `upload` does the same check again.
- The Hub limits the number of requests, so the data set has few files: one archive of
  the run (`runs/<run_id>.tar.gz`) and one of its traces (`traces/<run_id>.zip`). All
  trace archives unpack into one folder: `traces/<policy_id>/commit<n>/inst<k>...`.
  When a study is complete, `repack_dataset.py` merges its table files. Revisions
  before Dec 26 2026 have each trace file on its own (261,000 files).
- The analysis project (`strategy_diversity`) downloads a pinned revision of the
  data set; after an upload, tell it the new commit.
- Special runs get a `note` in the `runs` table (`NOTES` in the script for a run
  with a history that the files do not show).

## Evaluations on other computers

Runs whose full evaluation is pending are in the data set with empty results. Another
computer with an NVIDIA GPU can evaluate them (about 3 GB of GPU memory and 4 GB of host
memory for each evaluation; no Docker and no Claude account). On that computer:

1. Clone the fork, check out `feat/diverse-policies`, and do the setup above without
   the Docker and Claude steps. `hf auth login` needs write access.
2. Copy `~/.config/robocode/eval_seed` from the main computer by hand (for example
   with `scp`), and `chmod 600` it. Never send it through the data set or git.

```bash
E="uv run --no-sync --with huggingface_hub python experiments/study_scripts/eval_pending.py"
$E seed-code                      # must print the same 4 characters as on the main computer
$E check                          # evaluates 3 finished runs again; compare the solve rates
$E list                           # the pending runs, and who has them
nohup $E run --computer lab2 > outputs/eval_pending.log 2>&1 &
```

- `run` claims a run, evaluates it and uploads the result, until no run is left. After a
  stop, the same command goes on with the run that it had claimed. For two evaluations
  at a time, start two processes with different labels (`lab2-a`, `lab2-b`).
- The limit of 60 s of policy time for an episode is real time. If `check` shows a mean
  policy time much above that of the data set, the CPU is too slow or too busy.
- The scheduler of the main computer gets the results every 30 minutes and replaces the
  pending entries. `$E release <run_id>` gives a claimed run back.

## Lessons (read before a large phase)

- **GPU memory:** an env server that cannot allocate GPU memory crashes with
  SIGSEGV. Each env server keeps about 2.5 GB of GPU memory after its batches close.
  The scripts start a run only with 12 GB of free GPU memory and 28 GB of free host
  memory (`MIN_GPU_FREE_MB`, `MIN_HOST_FREE_GB`); with a larger GPU, raise the
  number of parallel runs, not the guards.
- **Crashed runs:** the env server watchdog stops the agent within seconds of a
  crash. Move the run folder aside, run it again with `run_agent.sh`, and
  post-process it with `post_runs.sh`. `driver.sh` does not wait for a rerun: it
  sees the crashed run's "done" line, and `post_runs.sh` warns about the missing
  `results.json`.
- **Interrupted sessions:** the harness resumes a session that ended while
  background tasks ran, with the neutral note of
  `experiments/continue_notes/interrupted_subagents.md` and the remaining budget.
- **Usage limits and accounts:** the harness does not recognize a weekly limit
  ("resets Dec 23, 12am (UTC)"): the session ends and the unfinished policies are
  evaluated. `scheduler.py` sees this in `run_experiment.log`, keeps the session
  as `<run>-s<n>`, and later continues it in `outputs/<run>` (`run_continue.sh`
  with `CONT_NAME`, the note `experiments/continue_notes/usage_limit.md`, and the
  budget minus the cost so far). It blocks the account until the reset that the
  stream reports. `accounts` in `limits.json` lists the token files in order (the
  first one not at a limit is used); `account_until` ends the use of one;
  `usage_alert` (0.9, or a share per token file) raises an ALERT when an account
  has used that share of a limit; the stream reports the share only from 0.75 on. `hf_dataset.py` checks uploads for every token file.
- **Import rule:** a policy that imports outside the allowlist (including
  `__import__`) scores 0. With several policy files, the other files are still
  evaluated.
- **Evaluations on another computer:** `scheduler.py` times one full evaluation of
  each scenario. If it takes more than `defer_eval_min` (45 min), the other runs of
  the scenario get their traces, go to the data set with empty results and a note
  that starts with "Full evaluation pending (TBD)" (`hf_dataset.py build --pending`),
  and wait in the state "eval later". The preliminary evaluation is in the
  `results.json` of the archive. The full evaluation then replaces the upload
  (`--replace`). To evaluate them here after all, add the scenario to `eval_here` in
  `limits.json`.
- **Unstable worlds:** when a world of ScoopPour3D has more constraints than its
  buffer (`nefc overflow` in the log), its state can become NaN. The harness then
  scores every episode of the batch, of all policies, as crashed (`Batch eval of
  count=... failed`). `full_eval_worlds.sh` scores only the unstable world as
  crashed. A larger constraint buffer would change the physics, so it stays as it is.
  The preliminary evaluation of an agent run still loses the whole batch.
- **Agent runs on two computers:** both schedulers read the same job files. `elsewhere`
  in `limits.json` lists the scenarios (or run names) that the other computer runs:
  each run must be in the list of exactly one of the two. Set
  `STUDY_BATCH_PREFIX` (`m3` on the second computer) for the batch names.
- **No display:** without `DISPLAY`, `kinder` forces OSMesa, and the evaluation workers
  crash (`EOFError`) when it is not installed. Set `DISPLAY` to any value (for example
  `localhost:10.0`) for the scheduler and for `eval_pending.py`.
- **Replacing a result:** `hf_dataset.py build --replace --batch <same batch>` builds
  a run that the Hub has already; the upload overwrites the files of the batch. This
  does not work for a batch whose tables were merged (`repack_dataset.py`).
- **Contact buffer:** Rearrange3D needs `batch_env.nconmax=512`; `full_eval.sh`
  sets it for all scenarios (it does not change the physics).
- **Traces:** `record.py` uses the batch timestep (0.002 s) for batch runs; the
  CPU default (0.0005 s) breaks fast motions such as throws.
- **Container memory:** an agent container may use at most `container_memory`
  (limits, default 16g, no extra swap; `ROBOCODE_CONTAINER_MEMORY` of
  `docker_sandbox.py`). Without a cap, one runaway agent script took 50 GB of host
  memory (Dec 20).
- **50 traces:** from Dec 19 each policy has traces of instances 0..49 (before:
  0..9). `post_runs.sh` records 50, the scheduler and `hf_dataset.py build` wait
  for 50, and `backfill_traces.py` added 10..49 to the runs finished before.
- **Shell:** never edit a script or a job file while it runs (bash reads from a
  byte offset). In zsh, `set -- $var` does not split words: run such loops in
  `bash -c`. `pkill -f <text>` also matches the shell that runs it.

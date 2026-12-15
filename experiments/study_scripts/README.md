# Study scripts: diverse policies vs independent runs

These scripts ran the strategy-diversity study (December 2026): one agent asked
for K policies with "different strategies" (`approach.num_policies`, see
`docs/diverse-policies.md`) against K independent single runs, on the KinDER
dynamic3d scenarios with the GPU batch environments (`docs/gpu-batch-envs.md`).

All runs use Opus 5.5, the strict black box, and the GPU batch for the agent and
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
- `python experiments/study_scripts/batch_check.py <config> ...` makes a small batch
  for each evaluation count of a scenario: run it once before the first runs.

## Scripts

| Script | Use |
| --- | --- |
| `run_agent.sh` | One agent run, a preliminary evaluation (10 episodes), per-commit videos |
| `run_queue.sh` | Run the agent jobs of a job file, a few at a time |
| `driver.sh` | Post-process a job file's runs scenario by scenario, run their full evaluations |
| `post_runs.sh` | Register runs, record their traces, make grid videos, queue evaluations |
| `full_eval.sh` | Full evaluation of one finished run (100 episodes) |
| `eval_queue.sh` | Run the evaluations of a queue file, a few at a time |
| `run_continue.sh` | Continue a run's agent session with a new budget (neutral note only) |
| `scenarios.txt` | Scenario label, config, registry name and trace count |
| `envserver_check.sh`, `memlog.sh` | Watch for crashed env servers and for memory |
| `interrupted_sessions.py` | Find sessions that ended while background tasks ran |
| `cpu_dt_check.py` | Run a registered policy on the CPU at a chosen physics timestep |
| `patch_dynamic_os_import.py` | The verified harness patch of `__import__("os")` (used once, ScoopPour3D K=9) |

## A phase of runs

```bash
S=experiments/study_scripts
# 1. Agent runs, at most 3 at a time, 5 minutes apart, with memory guards.
nohup $S/run_queue.sh $S/jobs/phase4_k7.txt 3 300 &
# 2. Post-processing and full evaluations, scenario by scenario.
nohup $S/driver.sh $S/jobs/phase4_k7.txt > outputs/study_state/phase4_k7.driver 2>&1 &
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
- **Import rule:** a policy that imports outside the allowlist (including
  `__import__`) scores 0. With several policy files, the other files are still
  evaluated.
- **Contact buffer:** Rearrange3D needs `batch_env.nconmax=512`; `full_eval.sh`
  sets it for all scenarios (it does not change the physics).
- **Traces:** `record.py` uses the batch timestep (0.002 s) for batch runs; the
  CPU default (0.0005 s) breaks fast motions such as throws.
- **Shell:** never edit a script or a job file while it runs (bash reads from a
  byte offset). In zsh, `set -- $var` does not split words: run such loops in
  `bash -c`. `pkill -f <text>` also matches the shell that runs it.

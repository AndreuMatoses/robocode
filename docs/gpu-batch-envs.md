# GPU batch environments

KinDER can simulate many copies ("worlds") of one dynamic3d task at the same time on
an NVIDIA GPU, with MuJoCo Warp (`kinder.make_batch`). Robocode uses these batch
environments in two places:

- **Agent tests** (`batch_env.agent=true`). The env server gives the agent
  `make_batch_env()` in `env_client.py`. The agent can then test its policy on
  hundreds of start states in one script.
- **Evaluation** (`batch_env.eval=true`). The frozen program is scored in GPU
  batches instead of the sequential CPU loop.

The program interface does not change: `GeneratedApproach` still controls one world.
The KinDER page [`docs/batch_envs.md`](../third-party/kindergarden/docs/batch_envs.md)
gives the speed, the physics time step study, and the limits of the batch
environments.

## Requirements

- An NVIDIA GPU with CUDA on the host. The containers need no GPU, because the env
  server runs on the host.
- MuJoCo 4 and MuJoCo Warp. `pyproject.toml` replaces the `mujoco~=3.3.0` pin of
  KinDER with an override (`[tool.uv] override-dependencies`). The CPU dynamic3d
  trajectories are thus on MuJoCo 4 too. To go back to MuJoCo 3.3, remove the
  override and the two Warp dependencies.
- A dynamic3d environment with the TidyBot or the Sprout: the `_generalized`
  dynamic3d configs over a KinDER task family (for example
  `scooppour3d_generalized`), or a `KinderGeom3DEnv` config of a dynamic3d task.

## Configuration

All settings are in the `batch_env` group of `experiments/conf/config.yaml`:

| Key | Default | Meaning |
| --- | --- | --- |
| `agent` | `false` | Give the agent `make_batch_env()`. Needs `approach.blackbox=true`. |
| `eval` | `false` | Score the frozen program in GPU batches. |
| `physics_timestep` | `null` | Physics time step in seconds. `null` is the batch default of the robot (TidyBot 0.002 s; the CPU environment uses 0.0005 s). |
| `max_worlds` | `1024` | Maximum worlds in one batch of the agent. |
| `max_open_batches` | `2` | Maximum open batches of the agent, over all its scripts and subagents. |
| `worlds_per_batch` | `25` | Evaluation episodes in one batch. All worlds of a batch have one fixture layout, so smaller batches give more layouts. |
| `policy_workers` | `null` | Evaluation: worker processes for the policy calls. `null` is `min(worlds_per_batch, CPU cores / 2)`; `0` runs all policies in the main process. Runs with primitives always use the main process. |
| `device` | `null` | Warp device, for example `cuda:0`. |

## Example: ScoopPour3D in strict black box

```bash
export CLAUDE_CODE_OAUTH_TOKEN="$(cat ~/.config/claude-lab/token)"  # optional: another account
python experiments/run_experiment.py \
  approach=agentic approach/backend=claude_opus55 \
  environment=scooppour3d_generalized primitive_level=none \
  approach.container_backend=docker \
  approach.blackbox=true approach.blackbox_strict=true \
  approach.max_budget_usd=20.0 \
  batch_env.agent=true batch_env.eval=true \
  replicate_seed=42 eval_seed="$EVAL_SEED" \
  num_eval_tasks=100 eval_timeout=60 \
  hydra.run.dir=outputs/scooppour-batch-opus-r42
```

To score a frozen program again, add `approach.load_dir=<run dir>`. To score it on
the CPU, as in the paper, use `batch_env.eval=false`.

## How the evaluation works

- The episodes of one object count are split into batches of `worlds_per_batch`
  worlds. The seed of a batch is the eval seed of its first episode.
- Each world has its own `GeneratedApproach` instance. The policy calls run in
  worker processes (`policy_workers`). Each worker loads the program from its file,
  with the same strict import check, and holds the worlds `w` with
  `w % num_workers` equal to its index. The workers use the "spawn" start method,
  so a script that calls `run_batch_eval` needs an `if __name__ == "__main__":`
  guard.
- The policy-time budget (`eval_timeout`) applies to each world, as in the
  sequential evaluation. The 600 s wall-clock cap of one CPU episode does not apply;
  the horizon of the count stops each world.
- `results.json` has `eval_backend: gpu_batch` and the `batch_env` settings. Each
  per-episode record also has `batch_seed` and `batch_world`.
- The determinism check runs the first episodes twice in GPU batches. A
  disagreement can come from the policy or from the GPU physics.

The start states of a batch are a fixed function of the eval seed, but they are not
the start states of `env.reset(seed)`. Thus a GPU score and a CPU score of one
program use different instances. Compare their solve rates, not single episodes.

## Speed of ScoopPour3D

Measured on an RTX 5090 with MuJoCo 4.0.1 and the default time step (0.002 s), with
hold-still actions:

| Count | One CPU world | GPU batch |
| --- | --- | --- |
| 10 cubes | 66 steps/s | 8,094 world steps/s (256 worlds) |
| 100 cubes | 9.1 steps/s | 71 world steps/s (64 worlds) |

The 100-cube scene has about 480 contacts and 1,551 constraints in each world, so
its batch is slow. Its batch also takes about 45 s to build.
## Wire protocol

The batch commands (`batch_make`, `batch_reset`, `batch_step`,
`batch_default_action`, `batch_close`) are in the docstring of
`robocode/utils/env_server.py`. They are available in strict mode too, because they
give only observations, rewards, and episode flags. Arrays travel as base64 bytes
with a dtype and a shape; the host accepts only numeric dtypes and never unpickles.
One lock serializes all GPU work of the server, because Warp records a CUDA graph
when it builds a batch.

## Run-to-run variation on the GPU

MuJoCo Warp is not bitwise deterministic from run to run. Two GPU evaluations of
the same frozen program on the same batch seed can differ in step counts, and
sometimes in the solved flag. In the ScoopPour3D runs, all five 10-cube replays of
the determinism check changed their step count (by up to about 200 steps), while
the policy itself uses no clock and a fixed random seed. Thus in GPU mode the
determinism check measures mainly the physics, and a solve rate can change by a
few points between two evaluations.

## Continuing an agent session

`approach.continue_from=<run dir>` continues the agent conversation of an earlier
run with a new budget (`approach.max_budget_usd`). The new run copies the earlier
sandbox, with its git history and its stored session, and starts the agent with
`--continue`. The earlier run does not change. The first message gives no
evaluation result.

`approach.continue_note="..."` or `approach.continue_note_file=<file>` adds
guidance to that first message. Keep notes to requirements and measurements: a
note must not suggest a solution, because that changes what the experiment
measures. Reusable notes are in `experiments/continue_notes/`.

`results.json` records the earlier run under `continued_from` (its folder, its
`agent_cost_usd`, and the note). The `agent_cost_usd` that the CLI reports for a
continued session is the running total of the whole conversation, so the cost of
one continuation is the difference to the earlier run.

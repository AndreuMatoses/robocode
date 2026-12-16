# Task: run the diverse-policies study on this computer

Repo `~/repos/robocode`, branch `feat/diverse-policies`. First read
`experiments/study_scripts/README.md` (setup, scripts, lessons).

**Goal:** finish the runs of `experiments/study_scripts/jobs/phase_a.txt` (69 runs),
then of `phase_b.txt` (203 runs), as fast as this computer allows (RTX PRO 6000,
96 GB GPU; 60 GB RAM). Each run goes through: agent run (`run_agent.sh`), full
evaluation (`full_eval.sh`), registry and traces (`post_runs.sh`, see "Traces"),
upload to the Hugging Face data set (`hf_dataset.py build --runs <folder> --batch
m2-<folder>`, then `upload`; one upload at a time).

## 1. Setup and checks

1. Do the setup of the README. `hf auth login` needs write access to `andreu-collabs`.
2. Download 3 runs from the data set (`andreu-collabs/diverse-strategies-gentamp`):
   `opus55/tossing3d/seed42`, `opus55-div3/scooppour3d/seed42`,
   `opus55/sweepintodrawer3d/seed42`. Evaluate them again with `full_eval.sh` and
   compare the solve rates with the `policies` table. Also record their traces
   (see "Traces") and compare the first state of each `trace.npz` with the data set
   (the start layout of instance k comes from `reset(seed=k)`). Report the result to
   the user and wait for an answer: the data set mixes results of two computers.

## 2. A scheduler (your design)

- Get the most runs done per day. Host RAM is the limit, not the GPU: on the old
  computer (also 60 GB), 4 to 5 agent runs at a time sometimes left 1 to 2 GB free,
  because agents ask for batches of up to 512 worlds at unpredictable times. Admit
  new work on measured free memory, and tune the limits from your own measurements.
- Each env server keeps about 2.5 GB of GPU memory. A failed GPU allocation crashes
  the env server (SIGSEGV), and the watchdog then stops the agent.
- Keep evaluations, traces and uploads going while agents run.
- Start it in tmux or with nohup, not as a background shell of Claude Code: its
  reaper kills background jobs when memory is low.
- Recover without the user where you can: a crashed agent run (env server crash,
  no `results.json`): move its folder aside and run it again from the start; a
  crashed evaluation: run it again. The harness handles rate limits and sessions
  that end while subagents run. Log each restart.
- Keep `outputs/study_state/status.txt` up to date (each minute): the state of each
  run, its elapsed time, and the ETA of the phase. Earlier mean wall times of an
  agent run: K=1 3.2 h, K=3 4.3 h, K=5 5.2 h, K=10 5.6 h (max 13 h).
- Test it on 1 or 2 runs first. Never edit a script, a job file or harness code that
  a running job uses.

## 3. Traces

The analysis (project `strategy_diversity`, on another computer) reads the traces
from the data set and has no simulator for new runs. For each policy of a run, after
its full evaluation:

- `record.py` on the last commit, instances 0 to 9, `--no-video`, timestep `auto`,
  `--count` from `scenarios.txt` (none: no `--count`). `post_runs.sh` does this.
  Record all 10 instances also when the policy fails on some.
- `python -m experiments.strategy_traces.motion <trace folder> ...` for each new
  trace folder (it writes `motion.npz`; no policy runs).
- `hf_dataset.py build` skips a run until its evaluation and its 10 traces are there.

## 4. Rules

- Claude account: `export CLAUDE_CODE_OAUTH_TOKEN="$(cat ~/.config/claude-lab/token)"`
  (the lab account). Never print the token.
- The eval seed (`~/.config/robocode/eval_seed`): read it inline as `full_eval.sh`
  does. Never print it, never give it to an agent.
- Agent model: Opus 5.5 (`run_agent.sh` sets it).
- Do not change the study settings (budgets, seeds, prompt, evaluation settings)
  without the user.
- Prompts and notes to an agent state requirements only, never ideas for a solution.
  Do not add a prompt line about subagents.
- Push only to the fork (`origin`, AndreuMatoses). No pull requests upstream.
- Report to the user: when a scenario is done, at the end of Phase A, and at once
  when the same failure comes back or the mean cost of a run goes much above USD 25.

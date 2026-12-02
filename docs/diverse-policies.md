# Several policies with different strategies

`approach.num_policies=K` (K > 1) asks the coding agent for K policies instead of
one. It is a baseline for the study of solution diversity: one agent session that
is asked for different strategies, against K independent single-policy runs.

## What the agent gets

All prompts are the same as in a single-policy run, with two additions:

- The task prompt gets a paragraph before the interface section. It asks for K
  policies in `approach_1.py` ... `approach_K.py`, each with its own
  `GeneratedApproach` class, each solving the task on its own, and "different
  strategies". It says that everything about `approach.py` applies to each file,
  and that shared helper modules are allowed. It does not describe or define a
  strategy.
- The system prompt gets one sentence with the same mapping.

The render_policy MCP tool runs only a file named `approach.py`, so in a blackbox
run the paragraph also says how to render a policy file with
`make_env().render_policy(approach_path=...)`.

See `prompts.multi_policy_section` and `prompts.multi_policy_system_note`.

## Evaluation

Each policy file is loaded alone, with the strict import check, and scored on the
same evaluation suite as a single-policy run (sequential or GPU batch, with its own
determinism check). `results.json` has:

- `policies`: one result block for each file, with `policy_file`. A missing file
  has `missing: true` and a file that does not load has `load_error`; both score 0.
- `solve_rate`: the mean over the K policies; `best_policy_solve_rate`: the best.
- `by_count_mean_solve_rate` for a variable-count environment.

`approach.load_dir` and `approach.continue_from` work with several policies too.

## Example

```bash
export CLAUDE_CODE_OAUTH_TOKEN="$(cat ~/.config/claude-lab/token)"  # optional
python experiments/run_experiment.py \
  approach=agentic approach/backend=claude_opus55 approach.num_policies=3 \
  approach.max_budget_usd=30.0 \
  environment=scooppour3d_generalized primitive_level=none \
  approach.container_backend=docker \
  approach.blackbox=true approach.blackbox_strict=true \
  batch_env.agent=true batch_env.eval=true \
  replicate_seed=42 eval_seed="$EVAL_SEED" num_eval_tasks=100 eval_timeout=60 \
  hydra.run.dir=outputs/scooppour-diverse3-opus55-r42
```

## A video for each commit

After a run, render one grid video for each sandbox commit, with one tile for each
policy file, all from the same start state:

```bash
python experiments/render_policy_history.py outputs/scooppour-diverse3-opus55-r42 --seed 0
```

The videos and `summary.json` go to `<run>/policy_history/`. The script skips
commits that change no Python file, uses the CPU environment only, and reads the
sandbox through `git archive`, so it can run while other runs use the GPU.

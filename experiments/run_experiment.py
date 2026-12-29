"""Run an experiment with a given approach and environment.

See README.md for the paper's strict-black-box commands, five-replicate sweeps, planner
settings, and reevaluation. The runner rejects the legacy local transport for generated-
code experiments. Docker supports agentic and LLMGenPlan runs; isolated Apptainer
supports Claude/Codex agentic runs.
"""

import json
import logging
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from robocode.environments.variable_count import VariableCountEnv
from robocode.experiment_protocol import EXPERIMENT_ID_PATTERN, validate_eval_seed
from robocode.primitives import build_primitives
from robocode.utils.approach_history import get_snapshots, record_episodes
from robocode.utils.episode import (
    run_episode_with_timeout,
    run_per_instance_eval,
    save_video,
    summarize_by_count,
    summarize_count_regimes,
    summarize_determinism_replays,
    summarize_eval_episodes,
)
from robocode.utils.telemetry import require_registered

logger = logging.getLogger(__name__)


def resolve_experiment_id(cfg: DictConfig) -> str | None:
    """Return a tracker-generated condition ID and reject unsafe identifiers."""
    value = cfg.get("experiment_id")
    if value is None:
        return None
    if not isinstance(value, str) or EXPERIMENT_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "experiment_id must be null or a tracker-generated identifier, "
            f"got {value!r}"
        )
    return value


def resolve_eval_seed(cfg: DictConfig) -> int:
    """Return the required, experimenter-only evaluation-suite seed."""
    return validate_eval_seed(cfg.get("eval_seed"))


def generate_eval_seeds(eval_seed: int, num_eval_tasks: int) -> list[int]:
    """Derive the fixed episode suite from the protocol seed."""
    if num_eval_tasks <= 0:
        raise ValueError("num_eval_tasks must be positive")
    task_rng = np.random.default_rng(eval_seed)
    return [int(task_rng.integers(0, 2**63)) for _ in range(num_eval_tasks)]


def validate_eval_seed_isolation(cfg: DictConfig) -> None:
    """Reject a synthesis backend that can read experimenter-side files.

    Hydra writes ``eval_seed`` into the run directory before ``_main`` starts.
    The local coding-agent sandbox permits host filesystem reads, whereas Docker
    and Apptainer mount only the child synthesis directory and filtered source.
    """
    if cfg.approach.get("container_backend") == "local":
        raise ValueError(
            "container_backend=local cannot isolate eval_seed from generated-code "
            "methods; use docker or apptainer"
        )


def run_determinism_check(
    env: Any,
    approach: Any,
    eval_seeds: list[int],
    *,
    num_episodes: int,
    max_steps: int,
    timeout: float,
    eval_counts: list[int] | None = None,
) -> dict[str, Any]:
    """Replay the first eval episodes twice and report their agreement rate.

    A generated policy that budgets its own search on wall clock is a function of
    (state, seed, machine speed, current load) rather than of (state, seed): two
    replays of the same episode on the same host can disagree in step count without
    flipping solved. Replaying the first ``num_episodes`` eval seeds twice and
    comparing each pair's outcome surfaces that nondeterminism in the run's
    artifacts instead of leaving it to be discovered during analysis.

    The replays go through the exact eval path (``run_episode_with_timeout`` with
    the same timeout and per-count max steps), so a wall-clock-budgeted policy is
    measured the way it runs for real. The agreement rate is over replay-vs-replay:
    comparing to the recorded run would conflate host differences with policy
    nondeterminism, and two fresh local passes agreeing is the signal that rules
    the replay path out.

    Returns a results dict ready to merge into ``results.json``, with the headline
    as flat numeric fields (so analyze_results aggregates them across replicates)
    and the per-episode detail nested under ``determinism_check``.
    """
    replayed = min(num_episodes, len(eval_seeds))
    if replayed <= 0:
        return {
            "determinism_check_num_episodes": 0,
            "determinism_check_agreement_rate": float("nan"),
            "determinism_check": {
                "num_episodes": 0,
                "agreement_rate": float("nan"),
                "episodes": [],
            },
        }
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i in range(replayed):
        seed = eval_seeds[i]
        count = eval_counts[i] if eval_counts is not None else None
        episode_max_steps = (
            env.max_steps_for_count(count)
            if count is not None and isinstance(env, VariableCountEnv)
            else max_steps
        )
        first: dict[str, Any]
        second: dict[str, Any]
        for attempt in range(2):
            try:
                metrics, _, _ = run_episode_with_timeout(
                    env, approach, seed, episode_max_steps, timeout=timeout, count=count
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # A loaded policy can raise on a replayed seed. Record the crash as
                # that replay's outcome so the check never aborts the completed
                # evaluation before results.json is written.
                logger.exception(
                    "Determinism replay %d for seed %d crashed; recorded as failed",
                    attempt + 1,
                    seed,
                )
                metrics = {
                    "total_reward": None,
                    "num_steps": None,
                    "solved": False,
                    "crashed": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            if attempt == 0:
                first = metrics
            else:
                second = metrics
        pairs.append((first, second))
    summary = summarize_determinism_replays(pairs)
    return {
        "determinism_check_num_episodes": summary["num_episodes"],
        "determinism_check_agreement_rate": summary["agreement_rate"],
        "determinism_check": summary,
    }


def _evaluate_loaded_program(
    env: Any,
    approach: Any,
    cfg: DictConfig,
    eval_seeds: list[int],
    eval_counts: list[int] | None,
    batch_eval: bool,
    batch_cfg: Any,
    output_dir: Path,
    video_prefix: str = "",
    per_episode: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate the loaded program of a generalized approach on the eval suite.

    Runs the held-out episodes (in GPU batches or one by one), the determinism
    check, and the count summaries, and returns the results dict. With
    *per_episode* (episodes already scored, see ``run_batch_eval_policies``) the
    rollouts are skipped and only the summaries and the check run.
    """
    num_eval = len(eval_seeds)
    render = cfg.render_videos
    scored = per_episode is not None
    per_episode = list(per_episode) if per_episode is not None else []
    if batch_eval and not scored:
        # pylint: disable-next=import-outside-toplevel
        from robocode.utils.batch_eval import run_batch_eval

        if render:
            logger.warning("render_videos is ignored by the GPU batch evaluation")
        per_episode = run_batch_eval(
            env,
            approach,
            eval_seeds,
            eval_counts=eval_counts,
            max_steps=cfg.max_steps,
            timeout=cfg.eval_timeout,
            worlds_per_batch=int(batch_cfg.worlds_per_batch),
            physics_timestep=batch_cfg.physics_timestep,
            device=batch_cfg.device,
            policy_workers=batch_cfg.get("policy_workers"),
        )
    for i, s in enumerate([] if batch_eval or scored else eval_seeds):
        logger.info("Evaluating episode %d/%d", i + 1, num_eval)
        count = eval_counts[i] if eval_counts is not None else None
        episode_max_steps = (
            env.max_steps_for_count(count)
            if count is not None and isinstance(env, VariableCountEnv)
            else cfg.max_steps
        )
        try:
            episode_result, frames, _ = run_episode_with_timeout(
                env,
                approach,
                s,
                episode_max_steps,
                timeout=cfg.eval_timeout,
                render=render,
                count=count,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A loaded policy can raise on an unseen eval seed. It counts as
            # unsolved, but there is no per-env worst-case return to charge it
            # with, so it carries no reward or step count and is left out of
            # those means rather than given an invented score.
            logger.exception(
                "Eval episode (seed %d) crashed; scored unsolved, and left out "
                "of the reward and step means",
                s,
            )
            per_episode.append(
                {
                    "total_reward": None,
                    "num_steps": None,
                    "solved": False,
                    "crashed": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    **({"object_count": count} if count is not None else {}),
                }
            )
            continue
        per_episode.append(episode_result)
        logger.info(
            "Episode %d/%d: solved=%s, steps=%s",
            i + 1,
            num_eval,
            episode_result["solved"],
            episode_result["num_steps"],
        )
        if frames:
            video_dir = output_dir / "videos"
            video_dir.mkdir(exist_ok=True)
            save_video(frames, video_dir / f"{video_prefix}episode_{i}.gif")

    # Crashed episodes count as unsolved but carry no reward or step count, so
    # the summary reports the two on different denominators and flags the run
    # incomplete. See summarize_eval_episodes.
    results = {**summarize_eval_episodes(per_episode), "per_episode": per_episode}
    if batch_eval:
        results["eval_backend"] = "gpu_batch"
        results["batch_env"] = OmegaConf.to_container(batch_cfg, resolve=True)
    num_crashed = results["num_crashed_episodes"]
    if num_crashed:
        logger.warning(
            "%d/%d eval episodes crashed; they count as unsolved in solve_rate "
            "but are excluded from the reward and step means, and the run is "
            "marked eval_complete=false. See per_episode errors in results.json.",
            num_crashed,
            len(per_episode),
        )
    if eval_counts is not None:
        by_count, largest_all, largest_any = summarize_by_count(
            eval_counts, per_episode
        )
        results["by_count"] = by_count
        results["largest_count_all_solved"] = largest_all
        results["largest_count_any_solved"] = largest_any

    # A determinism check replays a few eval episodes twice and records the
    # agreement rate. Defaulted on because it is cheap (no LLM cost; only the
    # frozen policy is rolled out) and it is the only way a wall-clock-budgeted
    # policy becomes visible in the run rather than during analysis. Set
    # determinism_check_num_episodes=0 to disable. Per-instance approaches are
    # skipped: re-running them spends eval-time agent budget per seed, which is
    # a different (paid) measurement rather than a free replay.
    determinism_num = cfg.get("determinism_check_num_episodes", 10)
    if batch_eval and determinism_num > 0:
        # pylint: disable-next=import-outside-toplevel
        from robocode.utils.batch_eval import run_batch_determinism_check

        logger.info(
            "Running determinism check in GPU batches: %d eval episodes twice",
            min(determinism_num, num_eval),
        )
        results.update(
            run_batch_determinism_check(
                env,
                approach,
                eval_seeds,
                num_episodes=determinism_num,
                eval_counts=eval_counts,
                max_steps=cfg.max_steps,
                timeout=cfg.eval_timeout,
                worlds_per_batch=int(batch_cfg.worlds_per_batch),
                physics_timestep=batch_cfg.physics_timestep,
                device=batch_cfg.device,
                policy_workers=batch_cfg.get("policy_workers"),
            )
        )
        logger.info(
            "Determinism check: %.3f agreement over %d replayed episodes",
            results["determinism_check_agreement_rate"],
            results["determinism_check_num_episodes"],
        )
    elif determinism_num > 0:
        logger.info(
            "Running determinism check: replaying %d eval episodes twice",
            min(determinism_num, num_eval),
        )
        results.update(
            run_determinism_check(
                env,
                approach,
                eval_seeds,
                num_episodes=determinism_num,
                max_steps=cfg.max_steps,
                timeout=cfg.eval_timeout,
                eval_counts=eval_counts,
            )
        )
        logger.info(
            "Determinism check: %.3f agreement over %d replayed episodes",
            results["determinism_check_agreement_rate"],
            results["determinism_check_num_episodes"],
        )
    _add_count_regimes(env, results)
    return results


def _add_count_regimes(env: Any, results: dict[str, Any]) -> None:
    """Add the design and held-out count summaries of a variable-count env."""
    if isinstance(env, VariableCountEnv) and "by_count" in results:
        count_regimes = summarize_count_regimes(results["by_count"], env.design_counts)
        results["count_regimes"] = count_regimes
        results["design_count_solve_rate"] = count_regimes["design"]["solve_rate"]
        results["held_out_count_solve_rate"] = count_regimes["held_out"]["solve_rate"]


def _combined_policy_episodes(
    approach: Any,
    cfg: DictConfig,
    eval_seeds: list[int],
    eval_counts: list[int] | None,
    batch_eval: bool,
    batch_cfg: Any,
    env: Any,
) -> dict[str, list[dict[str, Any]]] | None:
    """Score all policy files in shared GPU batches, or None if that is not possible.

    It needs the GPU batch evaluation, policy worker processes, and programs that
    a worker can load (no primitives); otherwise each file is evaluated alone.
    """
    if not batch_eval or len(approach.available_policy_files()) < 2:
        return None
    if batch_cfg.get("policy_workers") == 0:
        return None
    # Only files that load can share a batch; the others score 0 in
    # _evaluate_policy_files, which reports their load error.
    available = []
    for name in approach.available_policy_files():
        try:
            approach.select_policy(name)
        except Exception:  # pylint: disable=broad-exception-caught
            continue
        available.append(name)
    if len(available) < 2:
        return None
    approach.select_policy(available[0])
    spec = approach.generated_program_spec()
    if spec is None:
        return None
    # pylint: disable-next=import-outside-toplevel
    from robocode.utils.batch_eval import run_batch_eval_policies

    sandbox = Path(spec["path"]).parent
    logger.info("Evaluating %d policy files in shared batches", len(available))
    return run_batch_eval_policies(
        env,
        {**spec, "paths": [str(sandbox / name) for name in available]},
        available,
        eval_seeds,
        eval_counts=eval_counts,
        max_steps=cfg.max_steps,
        timeout=cfg.eval_timeout,
        worlds_per_batch=int(batch_cfg.worlds_per_batch),
        physics_timestep=batch_cfg.physics_timestep,
        device=batch_cfg.device,
        policy_workers=batch_cfg.get("policy_workers"),
    )


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _evaluate_policy_files(
    env: Any,
    approach: Any,
    cfg: DictConfig,
    eval_seeds: list[int],
    eval_counts: list[int] | None,
    batch_eval: bool,
    batch_cfg: Any,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate each policy file of a run with several policies.

    Each file is loaded and evaluated on the same eval suite. A missing file, or a
    file that does not load, scores 0. The top-level numbers summarize the policies:
    ``solve_rate`` is their mean, ``best_policy_solve_rate`` their maximum.
    """
    available = set(approach.available_policy_files())
    combined = _combined_policy_episodes(
        approach, cfg, eval_seeds, eval_counts, batch_eval, batch_cfg, env
    )
    policies: list[dict[str, Any]] = []
    for name in approach.policy_files:
        if name not in available:
            logger.warning("Policy file %s is missing; it scores 0", name)
            policies.append({"policy_file": name, "missing": True, "solve_rate": 0.0})
            continue
        try:
            approach.select_policy(name)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.exception("Policy file %s does not load; it scores 0", name)
            policies.append(
                {
                    "policy_file": name,
                    "load_error": f"{type(exc).__name__}: {exc}",
                    "solve_rate": 0.0,
                }
            )
            continue
        logger.info("Evaluating policy file %s", name)
        policy_results = _evaluate_loaded_program(
            env,
            approach,
            cfg,
            eval_seeds,
            eval_counts,
            batch_eval,
            batch_cfg,
            output_dir,
            video_prefix=f"{name.removesuffix('.py')}_",
            per_episode=combined.get(name) if combined is not None else None,
        )
        policies.append({"policy_file": name, **policy_results})
        logger.info(
            "Policy file %s: solve rate %.2f", name, policy_results["solve_rate"]
        )
    rates = [float(p["solve_rate"]) for p in policies]
    scored = [p for p in policies if "mean_eval_reward" in p]
    results: dict[str, Any] = {
        "num_policies": len(policies),
        "num_policies_evaluated": len(scored),
        "solve_rate": _mean(rates),
        "best_policy_solve_rate": max(rates) if rates else float("nan"),
        "mean_eval_reward": _mean([p["mean_eval_reward"] for p in scored]),
        "mean_eval_steps": _mean([p["mean_eval_steps"] for p in scored]),
        "eval_complete": len(scored) == len(policies)
        and all(p.get("eval_complete", False) for p in scored),
        "policies": policies,
    }
    if eval_counts is not None:
        counts = sorted({int(c) for c in eval_counts})
        results["by_count_mean_solve_rate"] = {
            str(c): _mean(
                [
                    (float(p["by_count"][c]["solve_rate"]) if "by_count" in p else 0.0)
                    for p in policies
                ]
            )
            for c in counts
        }
    return results


@hydra.main(version_base=None, config_path="conf", config_name="config")
def _main(cfg: DictConfig) -> float:
    """Run a single experiment."""
    validate_eval_seed_isolation(cfg)
    replicate_seed = cfg.replicate_seed
    eval_seed = resolve_eval_seed(cfg)
    condition_id = resolve_experiment_id(cfg)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if condition_id is not None:
        logger.info("Experiment ID: %s", condition_id)

    if cfg.eval_timeout is None:
        raise ValueError(
            "eval_timeout must be set to a number of seconds; it bounds every "
            "evaluation rollout. Use a large value for an effectively unlimited budget."
        )

    # Per-run extensions of the strict black box: extra importable packages and the
    # agent image that installs them (empty and null keep the defaults).
    # pylint: disable-next=import-outside-toplevel
    from robocode.utils.strict_blackbox import (
        set_agent_gpu,
        set_strict_extra_packages,
        set_strict_image,
    )

    set_strict_extra_packages(list(cfg.get("strict_extra_packages") or []))
    set_strict_image(cfg.get("strict_image"))
    set_agent_gpu(bool(cfg.get("agent_gpu", False)))

    env = hydra.utils.instantiate(cfg.environment)

    # Whitebox telemetry instruments specific registered env classes, so an
    # unregistered env would silently log nothing -- fail loud instead. Blackbox
    # instruments generically at the env server, so it needs no registration.
    if cfg.approach.get("telemetry", False) and not cfg.approach.get("blackbox", False):
        require_registered(cfg.environment["_target_"])

    # If the environment provides a description (e.g. kinder envs), write it
    # to a file so the agentic approach can read it in its sandbox. In blackbox
    # mode, use the variant that omits source-code pointers and direct-import
    # examples, since the agent has access to neither.
    blackbox = bool(cfg.approach.get("blackbox", False))
    description = env.env_description_blackbox if blackbox else env.env_description
    env_description_path: str | None = None
    if description is not None:
        desc_path = output_dir / "env_description.md"
        desc_path.write_text(description)
        env_description_path = str(desc_path)

    primitives = build_primitives(env, cfg.primitives, blackbox=blackbox)

    # Write env config for MCP server (if mcp_tools are configured).
    mcp_tools = tuple(cfg.get("mcp_tools", []))
    if mcp_tools:
        env_config_path = output_dir / "env_config.json"
        env_config_path.write_text(
            json.dumps(OmegaConf.to_container(cfg.environment, resolve=True))
        )

    # The Hydra environment choice name (e.g. "obstruction2d_medium") is used
    # to locate pre-written helper files in src/robocode/primitives/<env_name>/.
    env_name = HydraConfig.get().runtime.choices.get("environment")

    # primitives can hold live runtime objects (e.g. the bilevel_models
    # SesameModels dataclass) that OmegaConf tries to structure, and rejects, when
    # merging kwargs into the approach config. Build the approach as a partial from
    # the config-safe arguments and pass primitives straight to the constructor.
    approach_ctor = hydra.utils.instantiate(
        cfg.approach,
        action_space=env.action_space,
        observation_space=env.observation_space,
        seed=replicate_seed,
        env_description_path=env_description_path,
        mcp_tools=mcp_tools,
        env_name=env_name,
        env=env,
        # JSON (not the DictConfig) so hydra.utils.instantiate doesn't recursively
        # instantiate it; the llm_genplan docker driver rebuilds the env from it.
        env_cfg=json.dumps(OmegaConf.to_container(cfg.environment, resolve=True)),
        max_steps=cfg.max_steps,
        eval_timeout=cfg.eval_timeout,
        _partial_=True,
    )
    approach = approach_ctor(primitives=primitives)

    # GPU batch evaluation of the frozen program (see robocode.utils.batch_eval).
    batch_cfg = cfg.get("batch_env")
    batch_eval = bool(batch_cfg is not None and batch_cfg.get("eval", False))
    if batch_cfg is not None and batch_cfg.get("nconmax") is not None:
        # pylint: disable-next=import-outside-toplevel
        from robocode.environments.batch_env import set_contact_buffer

        set_contact_buffer(int(batch_cfg.nconmax))
    if batch_eval:
        if approach.per_instance or not hasattr(approach, "new_generated_instance"):
            raise ValueError(
                "batch_env.eval=true needs a generalized agentic approach "
                "(one frozen GeneratedApproach program)"
            )
        # pylint: disable-next=import-outside-toplevel
        from robocode.environments.batch_env import supports_batch

        if not supports_batch(env):
            raise ValueError(
                f"batch_env.eval=true, but {type(env).__name__} has no GPU batch "
                "version"
            )

    num_eval = cfg.num_eval_tasks

    # A variable-count env sweeps its configured object counts evenly across the eval
    # set, so program and planner face the same (seed, count) instances and a
    # solve-rate-vs-count curve can be reported. Unpinned resets sample
    # design_counts; explicit reset options can request other counts during
    # synthesis too, so the configured split is not evidence of non-exposure.
    eval_counts: list[int] | None = None
    if isinstance(env, VariableCountEnv):
        count_pool = list(env.eval_counts)
        eval_counts = [count_pool[i % len(count_pool)] for i in range(num_eval)]

    # Two eval lifecycles, chosen explicitly. Per-instance approaches spend a
    # global agent budget seed by seed (no single train() step); generalized
    # approaches train once and are then rolled out for free over every seed.
    if approach.per_instance:
        eval_seeds = generate_eval_seeds(eval_seed, num_eval)
        if cfg.record_approach_history:
            raise ValueError(
                "record_approach_history is not supported for per-instance "
                "approaches (it replays a single sandbox's git history; "
                "per-instance approaches use a separate sandbox per seed)"
            )
        results: dict[str, Any] = run_per_instance_eval(
            env,
            approach,
            eval_seeds,
            max_budget_usd=cfg.approach.max_budget_usd,
            output_dir=output_dir,
            max_budget_per_instance_usd=cfg.approach.get(
                "max_budget_per_instance_usd", None
            ),
            render=cfg.render_videos,
            eval_counts=eval_counts,
        )
        # Surface the accumulated cross-seed cost via the shared reporting hook.
        approach.total_cost_usd = results.pop("total_cost_usd")
        mean_reward = results["mean_eval_reward"]
        mean_steps = results["mean_eval_steps"]
        solve_rate = results["solve_rate"]
    else:
        approach.train()

        # Derive the held-out episode suite only after synthesis has finished.
        # The fixed master seed remains in the experimenter process and is never
        # placed in the agent's prompt, environment, command line, or sandbox.
        eval_seeds = generate_eval_seeds(eval_seed, num_eval)

        # Record approach history: replay every sandbox snapshot.
        if cfg.record_approach_history:
            load_dir = cfg.approach.get("load_dir", None)
            sandbox_dir = (
                Path(load_dir) / "sandbox" if load_dir else output_dir / "sandbox"
            )
            snapshots = get_snapshots(sandbox_dir)
            record_episodes(
                snapshots,
                sandbox_dir,
                env,
                primitives,
                replicate_seed,
                max_steps=cfg.max_steps,
                output_dir=output_dir,
            )

        logger.info(
            "Training complete; starting %d held-out evaluation episodes", num_eval
        )
        if len(getattr(approach, "policy_files", [])) > 1:
            results = _evaluate_policy_files(
                env,
                approach,
                cfg,
                eval_seeds,
                eval_counts,
                batch_eval,
                batch_cfg,
                output_dir,
            )
        else:
            results = _evaluate_loaded_program(
                env,
                approach,
                cfg,
                eval_seeds,
                eval_counts,
                batch_eval,
                batch_cfg,
                output_dir,
            )
        mean_reward = results["mean_eval_reward"]
        mean_steps = results["mean_eval_steps"]
        solve_rate = results["solve_rate"]

    if approach.per_instance:
        # The generalized branch adds these in _evaluate_loaded_program.
        _add_count_regimes(env, results)
    agent_cost = getattr(approach, "total_cost_usd", None)
    if agent_cost is not None:
        results["agent_cost_usd"] = agent_cost
    continued_from = getattr(approach, "continued_from", None)
    if continued_from is not None:
        backend_cfg = cfg.approach.get("backend") or {}
        if backend_cfg.get("backend") == "codex" and agent_cost is not None:
            # The Codex backend reports the cost since the continuation only.
            earlier = continued_from.get("agent_cost_usd") or 0.0
            results["agent_cost_usd"] = agent_cost + earlier
        # The Claude CLI reports agent_cost_usd of a continued session as the running
        # total of the conversation; the earlier run's total is recorded here.
        results["continued_from"] = continued_from
    num_generations = getattr(approach, "num_generations", None)
    if num_generations is not None:
        results["num_generations"] = num_generations
    gen_metrics = getattr(approach, "generation_metrics", None)
    if gen_metrics is not None:
        results.update(gen_metrics.to_dict())
    results["eval_seed"] = eval_seed
    results["replicate_seed"] = replicate_seed
    if condition_id is not None:
        results["experiment_id"] = condition_id
    results_path = output_dir / "results.json"
    with open(results_path, "w", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2)

    logger.info(
        "Mean reward: %.1f, Mean steps: %.1f, Solve rate: %.2f",
        mean_reward,
        mean_steps,
        solve_rate,
    )
    return mean_reward


if __name__ == "__main__":
    _main()  # pylint: disable=no-value-for-parameter

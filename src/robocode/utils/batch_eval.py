"""Evaluation of a frozen generated program in GPU batch environments.

The sequential evaluation (``run_episode_with_timeout``) runs one episode at a time
on the CPU environment. This evaluation runs many episodes at the same time in a
KinDER batch environment on the GPU (MuJoCo Warp, see
``robocode.environments.batch_env``):

* Each world is one episode, with its own ``GeneratedApproach`` instance.
* At each step, the policy of each running world is called on the host, one world
  after the other. The policy-time budget (``eval_timeout``) applies to each world,
  as in the sequential evaluation.
* The episodes of one object count are split into batches of at most
  ``worlds_per_batch`` worlds. All worlds of one batch have the same fixture
  layout, so more batches give more layouts.
* The seed of a batch is the eval seed of its first episode. The start states are
  thus a fixed function of the eval seed, but they are not the start states of
  ``env.reset(seed)``.

The per-episode records have the keys of the sequential evaluation, plus
``batch_seed`` and ``batch_world``, so the same summaries apply.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any

import numpy as np

from robocode.environments.batch_env import (
    make_batch_env,
    repeat_start_states,
    row_state,
)
from robocode.environments.variable_count import VariableCountEnv
from robocode.utils.batch_policy_workers import PolicyWorkerPool, SerialPolicyRunner
from robocode.utils.episode import _timed_out_metrics, summarize_determinism_replays

PolicyRunner = PolicyWorkerPool | SerialPolicyRunner

logger = logging.getLogger(__name__)


def _crashed(exc: BaseException, count: int | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "total_reward": None,
        "num_steps": None,
        "solved": False,
        "crashed": True,
        "error": f"{type(exc).__name__}: {exc}",
    }
    if count is not None:
        record["object_count"] = count
    return record


def _run_one_batch(
    env: Any,
    runner: PolicyRunner,
    *,
    count: int | None,
    num_worlds: int,
    seed: int,
    max_steps: int,
    timeout: float,
    physics_timestep: float | None,
    device: str | None,
    programs: int = 1,
) -> list[dict[str, Any]]:
    """Run one batch of episodes; return one record per world.

    With *programs* = K > 1, the batch has K blocks of *num_worlds* worlds: block
    k runs program k (see ``PolicyWorkerPool``) from the same start states as the
    first block. The records are in world order, block after block.
    """
    object_centric = isinstance(env, VariableCountEnv)
    episodes = num_worlds
    num_worlds = episodes * programs
    batch = make_batch_env(
        env,
        num_worlds,
        object_count=count,
        seed=seed,
        horizon=max_steps,
        physics_timestep=physics_timestep,
        device=device,
    )
    try:
        if programs > 1:
            repeat_start_states(batch, episodes)
        info: dict[str, Any] = {} if count is None else {"object_count": count}

        def state_of(obs: np.ndarray, world: int) -> Any:
            row = obs[world]
            return row_state(batch, row) if object_centric else row.copy()

        records: list[dict[str, Any] | None] = [None] * num_worlds
        env_time = np.zeros(num_worlds)
        rewards = np.zeros(num_worlds)
        steps = np.zeros(num_worlds, dtype=np.int64)
        running = np.ones(num_worlds, dtype=bool)
        pending: dict[int, np.ndarray] = {}

        def stop(world: int, record: dict[str, Any]) -> None:
            record.setdefault("batch_seed", seed)
            record.setdefault("batch_world", world)
            records[world] = record
            running[world] = False

        def handle(world: int, result: tuple[str, Any], goal: bool = False) -> None:
            """Act on one result of the runner."""
            kind, value = result
            if kind == "action":
                pending[world] = value
            elif kind == "done":
                record = {
                    "total_reward": float(rewards[world]),
                    "num_steps": int(steps[world]),
                    "solved": goal,
                }
                if count is not None:
                    record["object_count"] = count
                stop(world, record)
            elif kind == "timeout":
                stop(world, _timed_out_metrics(count))
            else:
                logger.warning(
                    "Batch eval world %d (batch seed %d) crashed: %s",
                    world,
                    seed,
                    value,
                )
                record = {**_crashed(RuntimeError(), count), "error": value}
                stop(world, record)

        runner.begin(
            num_worlds,
            timeout,
            [w // episodes for w in range(num_worlds)] if programs > 1 else None,
        )
        obs = batch.reset().numpy()
        results = runner.reset_act(
            {w: (state_of(obs, w), dict(info)) for w in range(num_worlds)}
        )
        for world, result in results.items():
            handle(world, result)

        hold = batch.default_action().numpy()
        start = time.monotonic()
        for t in range(max_steps):
            if not running.any():
                break
            active = [int(w) for w in np.flatnonzero(running)]
            actions = hold.copy()
            for world in active:
                actions[world] = pending[world]
            env_start = time.monotonic()
            obs_wp, reward_wp, terminated_wp, _, _ = batch.step(actions)
            obs = obs_wp.numpy()
            reward = reward_wp.numpy()
            terminated = terminated_wp.numpy()
            env_time[active] += (time.monotonic() - env_start) / len(active)
            items: dict[int, Any] = {}
            for world in active:
                steps[world] += 1
                rewards[world] += float(reward[world])
                end = bool(terminated[world]) or steps[world] >= max_steps
                items[world] = (
                    state_of(obs, world),
                    float(reward[world]),
                    end,
                    dict(info),
                )
            results = runner.update_act(items)
            for world in active:
                handle(world, results[world], goal=bool(terminated[world]))
            if (t + 1) % 100 == 0:
                logger.info(
                    "Batch eval (count=%s, seed=%d): step %d/%d, %d running, %.0f s",
                    count,
                    seed,
                    t + 1,
                    max_steps,
                    int(running.sum()),
                    time.monotonic() - start,
                )
        policy_metrics = runner.metrics(list(range(num_worlds)))
        for world, record in enumerate(records):
            if record is not None and not record.get("crashed"):
                record.update(policy_metrics.get(world, {}))
                record["env_time_s"] = round(float(env_time[world]), 6)
        return [record for record in records if record is not None]
    finally:
        batch.close()


def _make_runner(
    approach: Any, policy_workers: int | None, worlds_per_batch: int
) -> PolicyRunner:
    """The serial runner, or a pool of worker processes when that is possible."""
    num_workers = (
        min(worlds_per_batch, max(1, (os.cpu_count() or 2) // 2))
        if policy_workers is None
        else int(policy_workers)
    )
    if num_workers > 0:
        spec_fn = getattr(approach, "generated_program_spec", None)
        spec = spec_fn() if spec_fn is not None else None
        if spec is not None:
            return PolicyWorkerPool(spec, num_workers)
        logger.warning(
            "The program cannot be loaded in worker processes (no program file, or "
            "the run gives primitives); the policies run in this process"
        )
    return SerialPolicyRunner(approach.new_generated_instance)


def run_batch_eval(
    env: Any,
    approach: Any,
    eval_seeds: list[int],
    *,
    eval_counts: list[int] | None,
    max_steps: int,
    timeout: float,
    worlds_per_batch: int,
    physics_timestep: float | None = None,
    device: str | None = None,
    policy_workers: int | None = 0,
) -> list[dict[str, Any]]:
    """Evaluate *approach* on the eval suite in GPU batches.

    Returns one record per eval seed, in the order of *eval_seeds*.
    *approach* must have ``new_generated_instance()`` (the agentic approaches).
    *policy_workers* is the number of worker processes for the policy calls: 0
    runs them in this process, and None selects ``min(worlds_per_batch, cores / 2)``.
    """
    if worlds_per_batch < 1:
        raise ValueError("worlds_per_batch must be at least 1")
    runner = _make_runner(approach, policy_workers, worlds_per_batch)
    try:
        return _run_batches(
            env,
            runner,
            eval_seeds,
            eval_counts=eval_counts,
            max_steps=max_steps,
            timeout=timeout,
            worlds_per_batch=worlds_per_batch,
            physics_timestep=physics_timestep,
            device=device,
        )
    finally:
        runner.close()


def _run_batches(
    env: Any,
    runner: PolicyRunner,
    eval_seeds: list[int],
    *,
    eval_counts: list[int] | None,
    max_steps: int,
    timeout: float,
    worlds_per_batch: int,
    physics_timestep: float | None,
    device: str | None,
) -> list[dict[str, Any]]:
    """Run the batches of the eval suite with one policy runner."""
    per_episode: list[dict[str, Any] | None] = [None] * len(eval_seeds)
    groups: dict[int | None, list[int]] = {}
    for i in range(len(eval_seeds)):
        count = eval_counts[i] if eval_counts is not None else None
        groups.setdefault(count, []).append(i)
    for count, indices in groups.items():
        episode_max_steps = (
            env.max_steps_for_count(count)
            if count is not None and isinstance(env, VariableCountEnv)
            else max_steps
        )
        for first in range(0, len(indices), worlds_per_batch):
            chunk = indices[first : first + worlds_per_batch]
            seed = int(eval_seeds[chunk[0]])
            logger.info(
                "Batch eval: %d episodes, count=%s, batch seed %d, %d steps",
                len(chunk),
                count,
                seed,
                episode_max_steps,
            )
            try:
                records = _run_one_batch(
                    env,
                    runner,
                    count=count,
                    num_worlds=len(chunk),
                    seed=seed,
                    max_steps=episode_max_steps,
                    timeout=timeout,
                    physics_timestep=physics_timestep,
                    device=device,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # A batch that cannot be built (for example a too-small contact
                # buffer) scores its episodes as crashed instead of stopping the
                # evaluation of the other batches.
                logger.exception("Batch eval of count=%s, seed %d failed", count, seed)
                records = [
                    {**_crashed(exc, count), "batch_seed": seed, "batch_world": w}
                    for w in range(len(chunk))
                ]
            for index, record in zip(chunk, records, strict=True):
                per_episode[index] = record
            solved = sum(1 for r in records if r.get("solved"))
            logger.info(
                "Batch eval: count=%s, batch seed %d: %d/%d solved",
                count,
                seed,
                solved,
                len(chunk),
            )
    assert all(record is not None for record in per_episode)
    return [record for record in per_episode if record is not None]


def run_batch_determinism_check(
    env: Any,
    approach: Any,
    eval_seeds: list[int],
    *,
    num_episodes: int,
    eval_counts: list[int] | None,
    max_steps: int,
    timeout: float,
    worlds_per_batch: int,
    physics_timestep: float | None = None,
    device: str | None = None,
    policy_workers: int | None = 0,
) -> dict[str, Any]:
    """Run the first eval episodes twice in GPU batches; report the agreement rate.

    The batch counterpart of ``run_determinism_check``. A disagreement can come
    from the policy (for example a wall-clock budget) or from the GPU physics,
    which is not guaranteed to be bitwise deterministic.
    """
    replayed = min(num_episodes, len(eval_seeds))
    if replayed <= 0:
        return {
            "determinism_check_num_episodes": 0,
            "determinism_check_agreement_rate": math.nan,
            "determinism_check": {
                "num_episodes": 0,
                "agreement_rate": math.nan,
                "episodes": [],
            },
        }
    seeds = list(eval_seeds[:replayed])
    counts = list(eval_counts[:replayed]) if eval_counts is not None else None
    runs = [
        run_batch_eval(
            env,
            approach,
            seeds,
            eval_counts=counts,
            max_steps=max_steps,
            timeout=timeout,
            worlds_per_batch=worlds_per_batch,
            physics_timestep=physics_timestep,
            device=device,
            policy_workers=policy_workers,
        )
        for _ in range(2)
    ]
    summary = summarize_determinism_replays(list(zip(runs[0], runs[1], strict=True)))
    summary["batch"] = True
    return {
        "determinism_check_num_episodes": summary["num_episodes"],
        "determinism_check_agreement_rate": summary["agreement_rate"],
        "determinism_check": summary,
    }


def run_batch_eval_policies(
    env: Any,
    spec: dict[str, Any],
    names: list[str],
    eval_seeds: list[int],
    *,
    eval_counts: list[int] | None,
    max_steps: int,
    timeout: float,
    worlds_per_batch: int,
    physics_timestep: float | None = None,
    device: str | None = None,
    policy_workers: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate several programs on the eval suite in shared GPU batches.

    *spec* is a ``generated_program_spec`` with ``paths``, one per name in
    *names*. The episodes are split into batches as in ``run_batch_eval`` (same
    chunks, same batch seeds), and each batch holds one block of worlds per
    program, all blocks from the same start states. So each program meets the
    same episodes, and K programs need one batch instead of K. Returns, for each
    name, one record per eval seed in the order of *eval_seeds*.
    """
    if worlds_per_batch < 1:
        raise ValueError("worlds_per_batch must be at least 1")
    programs = len(names)
    if len(spec["paths"]) != programs:
        raise ValueError("Give one path in the spec for each name")
    largest = max(worlds_per_batch, 1) * programs
    num_workers = (
        min(largest, max(1, (os.cpu_count() or 2) // 2))
        if policy_workers is None
        else max(1, int(policy_workers))
    )
    runner = PolicyWorkerPool(spec, num_workers)
    per_program: list[list[dict[str, Any] | None]] = [
        [None] * len(eval_seeds) for _ in names
    ]
    try:
        groups: dict[int | None, list[int]] = {}
        for i in range(len(eval_seeds)):
            count = eval_counts[i] if eval_counts is not None else None
            groups.setdefault(count, []).append(i)
        for count, indices in groups.items():
            episode_max_steps = (
                env.max_steps_for_count(count)
                if count is not None and isinstance(env, VariableCountEnv)
                else max_steps
            )
            for first in range(0, len(indices), worlds_per_batch):
                chunk = indices[first : first + worlds_per_batch]
                seed = int(eval_seeds[chunk[0]])
                logger.info(
                    "Batch eval: %d episodes x %d programs, count=%s, batch seed %d, "
                    "%d steps",
                    len(chunk),
                    programs,
                    count,
                    seed,
                    episode_max_steps,
                )
                try:
                    records = _run_one_batch(
                        env,
                        runner,
                        count=count,
                        num_worlds=len(chunk),
                        seed=seed,
                        max_steps=episode_max_steps,
                        timeout=timeout,
                        physics_timestep=physics_timestep,
                        device=device,
                        programs=programs,
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.exception(
                        "Batch eval of count=%s, seed %d failed", count, seed
                    )
                    records = [
                        {**_crashed(exc, count), "batch_seed": seed, "batch_world": w}
                        for w in range(len(chunk) * programs)
                    ]
                for k, name in enumerate(names):
                    block = records[k * len(chunk) : (k + 1) * len(chunk)]
                    for index, record in zip(chunk, block, strict=True):
                        per_program[k][index] = {**record, "batch_programs": programs}
                    logger.info(
                        "Batch eval: count=%s, batch seed %d, %s: %d/%d solved",
                        count,
                        seed,
                        name,
                        sum(1 for r in block if r.get("solved")),
                        len(chunk),
                    )
    finally:
        runner.close()
    out: dict[str, list[dict[str, Any]]] = {}
    for name, records_of in zip(names, per_program, strict=True):
        assert all(record is not None for record in records_of)
        out[name] = [record for record in records_of if record is not None]
    return out

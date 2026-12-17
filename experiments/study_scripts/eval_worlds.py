"""``run_experiment.py`` with a GPU batch evaluation that survives unstable worlds.

The simulation of one world can become unstable (a NaN state). The harness then
loses the whole batch: every episode of every policy in it counts as crashed. Here
only the episode of the unstable world counts as crashed (so as not solved), with the
error ``UnstableWorld``, and the other worlds of the batch go on. The physics, the
seeds and all other settings stay the same.

``REDO_FROM`` (environment): the ``results.json`` of an earlier evaluation of the
same run with the same settings. Only the batches that it lost run again; all other
episodes are taken from it.

``full_eval_worlds.sh`` calls this script; the arguments are those of
``run_experiment.py``.
"""

from __future__ import annotations

import json
import logging
import os
import runpy
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1]
UNSTABLE = object()  # in place of the state of a world that is not finite
ERROR = "UnstableWorld: the simulation state of this world is not finite"

logger = logging.getLogger("eval_worlds")


def isolate_worlds(batch_eval: Any, runners: list[Any]) -> None:
    """Report a world without a finite state as an error of that world only."""
    row_state = batch_eval.row_state

    def checked_row_state(batch: Any, row: np.ndarray) -> Any:
        return UNSTABLE if np.isnan(row).any() else row_state(batch, row)

    def checked(call: Any) -> Any:
        def method(self: Any, items: dict[int, Any]) -> dict[int, Any]:
            good = {w: item for w, item in items.items() if item[0] is not UNSTABLE}
            results = call(self, good)
            return {w: results[w] if w in good else ("error", ERROR) for w in items}

        return method

    batch_eval.row_state = checked_row_state
    for runner in runners:
        runner.reset_act = checked(runner.reset_act)
        runner.update_act = checked(runner.update_act)


def lost_episodes(
    old: list[list[dict[str, Any]]],
    seeds: list[int],
    counts: list[int] | None,
    size: int,
) -> list[int]:
    """The episodes of the batches that *old* (the records of each policy) lost.

    Checks that *old* has the same episodes, in the same batches.
    """
    groups: dict[int | None, list[int]] = {}
    for i in range(len(seeds)):
        groups.setdefault(counts[i] if counts else None, []).append(i)
    lost = []
    for count, indices in groups.items():
        for first in range(0, len(indices), size):
            chunk = indices[first : first + size]
            records = [episodes[i] for episodes in old for i in chunk]
            if any(
                r["batch_seed"] != int(seeds[chunk[0]])
                or r.get("object_count") != count
                for r in records
            ):
                raise SystemExit("REDO_FROM has other episodes than this evaluation")
            if all(r.get("crashed") for r in records):
                lost += chunk
    return sorted(lost)


def redo_lost(batch_eval: Any, results: dict[str, Any]) -> None:
    """Evaluate only the lost batches; take the other episodes from *results*."""
    run_one, run_many = batch_eval.run_batch_eval, batch_eval.run_batch_eval_policies

    def redo(old: list[list[dict[str, Any]]], seeds: list[int], kwargs: Any) -> Any:
        counts = kwargs["eval_counts"]
        if any(len(episodes) != len(seeds) for episodes in old):
            raise SystemExit("REDO_FROM has another number of episodes")
        lost = lost_episodes(old, seeds, counts, kwargs["worlds_per_batch"])
        if not lost:
            raise SystemExit("REDO_FROM has no lost batch")
        logger.info("Redo %d of %d episodes per policy", len(lost), len(seeds))
        picked = [counts[i] for i in lost] if counts is not None else None
        return lost, [seeds[i] for i in lost], {**kwargs, "eval_counts": picked}

    def merge(old: list[dict[str, Any]], lost: list[int], new: Any) -> Any:
        merged = list(old)
        for i, record in zip(lost, new, strict=True):
            assert record["batch_seed"] == old[i]["batch_seed"]
            merged[i] = record
        return merged

    def one(env: Any, approach: Any, seeds: list[int], **kwargs: Any) -> Any:
        old = results["per_episode"]
        lost, some, kwargs = redo([old], seeds, kwargs)
        return merge(old, lost, run_one(env, approach, some, **kwargs))

    def many(
        env: Any, spec: Any, names: list[str], seeds: list[int], **kwargs: Any
    ) -> Any:
        by_name = {p["policy_file"]: p.get("per_episode") for p in results["policies"]}
        old = {name: by_name[name] for name in names}
        lost, some, kwargs = redo(list(old.values()), seeds, kwargs)
        new = run_many(env, spec, names, some, **kwargs)
        return {name: merge(old[name], lost, new[name]) for name in names}

    batch_eval.run_batch_eval = one
    batch_eval.run_batch_eval_policies = many


def patch() -> None:
    """Change the batch evaluation of this process."""
    # pylint: disable=import-outside-toplevel
    from robocode.utils import batch_eval
    from robocode.utils.batch_policy_workers import PolicyWorkerPool, SerialPolicyRunner

    isolate_worlds(batch_eval, [PolicyWorkerPool, SerialPolicyRunner])
    redo_from = os.environ.get("REDO_FROM")
    if redo_from:
        redo_lost(batch_eval, json.loads(Path(redo_from).read_text("utf-8")))


if __name__ == "__main__":
    patch()
    sys.path.insert(0, str(EXPERIMENTS))
    runpy.run_path(str(EXPERIMENTS / "run_experiment.py"), run_name="__main__")

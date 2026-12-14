"""GPU batch versions of the robocode dynamic3d environments (MuJoCo Warp).

KinDER's ``kinder.make_batch`` runs many copies ("worlds") of one dynamic3d task on
the GPU. This module finds the batch version of a robocode environment:

* ``VariableObjectCountEnv`` over a KinDER task family (for example
  ``task_families:ScoopPour3DEnv``) gives one batch for each object count, made
  from the task file of that count.
* ``KinderGeom3DEnv`` gives the batch of its registered KinDER environment.

A batch has state observations only: one row of the observation array is the
observation vector of the CPU environment of that count. ``batch_state_layout``
gives the column of each object feature, so a row can be read as the same
``ObjectCentricState`` that the CPU environment gives.

All worlds of one batch have the same fixture poses. Each world has its own start
poses of the objects and the robot. A full reset puts world ``i`` into start state
``i``, so a batch made with the same seed always starts from the same states.

See third-party/kindergarden/docs/batch_envs.md for the speed and the limits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from robocode.environments.kinder_geom3d_env import KinderGeom3DEnv
from robocode.environments.variable_object_count_env import VariableObjectCountEnv
from robocode.utils.object_centric_codec import encode_object_centric_state


def _registered_env_id(task_path: Path) -> str:
    """Find the registered KinDER environment id of a dynamic3d task file."""
    import kinder  # pylint: disable=import-outside-toplevel

    kinder.register_all_environments()
    target = task_path.resolve()
    # make_batch keeps its (robot, task file) table private; read it to reuse its
    # selection of the robot class and the robot configuration.
    tasks = kinder._DYNAMIC3D_TASKS  # pylint: disable=protected-access
    for env_id, (_, path) in tasks.items():
        if Path(path).resolve() == target:
            return env_id
    raise ValueError(f"No registered KinDER environment uses the task file {target}")


def batch_env_id(env: Any, object_count: int | None = None) -> str:
    """The registered KinDER environment id of the batch for *env*.

    For a variable-count environment, *object_count* selects the task file. It must be
    given.
    """
    if isinstance(env, VariableObjectCountEnv):
        if object_count is None:
            raise ValueError("A variable-count environment needs an object_count")
        env_cls = env._env_cls  # pylint: disable=protected-access
        task_path = getattr(env_cls, "task_path", None)
        if task_path is None:
            raise ValueError(
                f"{env_cls.__name__} is not a KinDER task family; it has no batch "
                "version"
            )
        kwargs = env._constant_object_env_kwargs  # pylint: disable=protected-access
        path = task_path(int(object_count), kwargs.get("instruction"))
        try:
            return _registered_env_id(Path(path))
        except ValueError:
            # The agent of a blackbox run sees this message, so it must not name
            # host paths, task files, or the simulator package.
            raise ValueError(
                f"object_count={int(object_count)} has no batch version in this "
                "environment"
            ) from None
    if isinstance(env, KinderGeom3DEnv):
        if object_count is not None:
            raise ValueError("A fixed-count environment takes no object_count")
        return env._env_id  # pylint: disable=protected-access
    raise ValueError(f"{type(env).__name__} has no GPU batch version")


def supports_batch(env: Any) -> bool:
    """True if *env* is a dynamic3d environment that can have a GPU batch."""
    try:
        if isinstance(env, VariableObjectCountEnv):
            batch_env_id(env, env.design_counts[0])
        else:
            batch_env_id(env)
    except ValueError:
        return False
    return True


# Contact buffer size per world of the batches this process makes (None: the KinDER
# default, max(256, 2 x the contacts of the settled scene)). Too small a buffer
# makes a whole batch fail with "nconmax overflow"; a larger one does not change the
# physics. run_experiment.py sets it from batch_env.nconmax.
_CONTACT_BUFFER: dict[str, int | None] = {"nconmax": None}


def set_contact_buffer(nconmax: int | None) -> None:
    """Set the contact buffer size per world of later batches (None: default)."""
    _CONTACT_BUFFER["nconmax"] = None if nconmax is None else int(nconmax)


def make_batch_env(
    env: Any,
    num_worlds: int,
    *,
    object_count: int | None = None,
    seed: int | None = None,
    horizon: int | None = None,
    physics_timestep: float | None = None,
    device: str | None = None,
) -> Any:
    """Make the GPU batch of *env* (a ``kinder`` ``Dynamic3DBatchEnv``).

    Args:
        env: A ``VariableObjectCountEnv`` over a KinDER task family, or a
            ``KinderGeom3DEnv`` of a dynamic3d task.
        num_worlds: Number of parallel worlds.
        object_count: The object count, for a variable-count environment.
        seed: Seed of the fixture poses and of the start states.
        horizon: Steps after which a world is truncated. Default: the evaluation
            horizon of the count (variable-count) or 1000.
        physics_timestep: Time of one physics step, in seconds. Default: the
            default of the batch class of the robot (TidyBot: 0.002 s).
        device: Warp device, for example ``"cuda:0"``. Default: the Warp default.
    """
    import kinder  # pylint: disable=import-outside-toplevel

    env_id = batch_env_id(env, object_count)
    if horizon is None:
        horizon = (
            env.max_steps_for_count(int(object_count))
            if isinstance(env, VariableObjectCountEnv) and object_count is not None
            else 1000
        )
    kwargs: dict[str, Any] = {"seed": seed, "horizon": int(horizon)}
    if physics_timestep is not None:
        kwargs["physics_timestep"] = float(physics_timestep)
    if device is not None:
        kwargs["device"] = device
    if _CONTACT_BUFFER["nconmax"] is not None:
        kwargs["nconmax"] = _CONTACT_BUFFER["nconmax"]
    return kinder.make_batch(env_id, int(num_worlds), **kwargs)


def batch_state_layout(batch: Any) -> dict[str, Any]:
    """The column of each object feature in a row of the batch observation.

    Returns an object-centric codec payload (see ``object_centric_codec``) in
    which the feature values are column indices. ``env_client`` uses it to read a
    row as an object-centric state without a request to the host.
    """
    dim = int(batch.obs_dim)
    # float32 holds the integers up to 2**24 exactly.
    columns = np.arange(dim, dtype=np.float32)
    payload = encode_object_centric_state(batch.observation_space.devectorize(columns))
    seen = sorted(int(v) for obj in payload["objects"] for v in obj["features"])
    if seen != list(range(dim)):
        raise RuntimeError("The object features do not cover the observation vector")
    for obj in payload["objects"]:
        obj["features"] = [int(v) for v in obj["features"]]
    return payload


def row_state(batch: Any, row: np.ndarray) -> Any:
    """The ``ObjectCentricState`` of one row of the batch observation (host side)."""
    return batch.observation_space.devectorize(np.asarray(row, dtype=np.float32))


def repeat_start_states(batch: Any, block: int) -> None:
    """Give world ``i`` the start state of world ``i % block``.

    For K programs on the same episodes: a batch of ``K * block`` worlds in which
    each block of ``block`` worlds starts from the same states as the first block.
    A full ``reset()`` afterwards puts each world in its (repeated) start state.
    """
    total = int(batch.num_worlds)
    if block < 1 or total % block:
        raise ValueError(f"{total} worlds are not whole blocks of {block}")
    # The start states are device arrays of the KinDER batch environment.
    for name in ("_start_qpos", "_start_qvel"):
        array = getattr(batch, name)
        values = array.numpy()
        array.assign(np.tile(values[:block], (total // block, 1)))

"""The physics timestep of the CPU MuJoCo environments that the recorders roll out.

The agents of the batch runs develop and are evaluated in the GPU batch environment,
which steps the physics at ``TIDYBOT_BATCH_TIMESTEP`` (0.002 s). The CPU TidyBot
environment steps at ``mujoco_utils.SIMULATION_TIMESTEP`` (0.0005 s). Fast motions,
such as a throw, depend on the timestep: a policy tuned at 0.002 s can miss at
0.0005 s. So the recorders roll each policy out at the timestep its agent developed
in (``run_timestep``): 0.002 s for a batch run, 0.0005 s for the other runs.

``mujoco_utils`` reads ``SIMULATION_TIMESTEP`` when it builds the scene (the
``<option timestep>``) and in every step (physics steps per control step), so it must
be set before the environment is built. ``CONTROL_SCHEDULE_TIMESTEP`` (the row length
of a control schedule) must not be shorter than the timestep; single actions do not
use it.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CPU_TIMESTEP = 0.0005  # mujoco_utils.SIMULATION_TIMESTEP of KinDER
BATCH_TIMESTEP = 0.002  # kinder ... tidybot_batch_env.TIDYBOT_BATCH_TIMESTEP


AUTO = "auto"


def parse_timestep(text: str) -> float | str:
    """``"auto"``, ``"batch"``, ``"cpu"``, or a number of seconds."""
    key = text.strip().lower()
    if key == AUTO:
        return AUTO
    named = {"batch": BATCH_TIMESTEP, "cpu": CPU_TIMESTEP}
    value = named.get(key)
    if value is None:
        value = float(text)
    if value <= 0:
        raise ValueError(f"The physics timestep must be positive, got {text}")
    return value


def run_timestep(row: Any) -> float:
    """The timestep a run's agent developed in: the batch one for batch runs.

    *row* is the run's row in the runs table. A local run (``local_runs.py``) has a
    ``local_run_dir``; its agent used the GPU batch if its config has
    ``batch_env.agent: true``. Dataset runs predate the batch environments.
    """
    run_dir = row.get("local_run_dir") if hasattr(row, "get") else None
    if run_dir is None or (isinstance(run_dir, float) and math.isnan(run_dir)):
        return CPU_TIMESTEP
    config = Path(str(run_dir)) / ".hydra" / "config.yaml"
    if not config.exists():
        return CPU_TIMESTEP
    from omegaconf import OmegaConf  # pylint: disable=import-outside-toplevel

    batch = OmegaConf.load(config).get("batch_env") or {}
    return BATCH_TIMESTEP if bool(batch.get("agent", False)) else CPU_TIMESTEP


def set_cpu_timestep(dt: float) -> None:
    """Make the CPU MuJoCo environments built from now on step at *dt* seconds."""
    from kinder.envs.dynamic3d import (  # pylint: disable=import-outside-toplevel
        mujoco_utils,
    )

    control = 0.1  # s: the 10 Hz control period of the TidyBot environments
    ratio = control / dt
    if abs(ratio - round(ratio)) > 1e-6:
        raise ValueError(f"{dt} s does not divide the {control} s control period")
    mujoco_utils.SIMULATION_TIMESTEP = float(dt)
    mujoco_utils.CONTROL_SCHEDULE_TIMESTEP = max(_DEFAULT_SCHEDULE_TIMESTEP, float(dt))


@contextlib.contextmanager
def cpu_timestep(dt: float) -> Iterator[None]:
    """``set_cpu_timestep`` for the duration of the block."""
    from kinder.envs.dynamic3d import (  # pylint: disable=import-outside-toplevel
        mujoco_utils,
    )

    saved = (mujoco_utils.SIMULATION_TIMESTEP, mujoco_utils.CONTROL_SCHEDULE_TIMESTEP)
    set_cpu_timestep(dt)
    try:
        yield
    finally:
        mujoco_utils.SIMULATION_TIMESTEP, mujoco_utils.CONTROL_SCHEDULE_TIMESTEP = saved


_DEFAULT_SCHEDULE_TIMESTEP = 0.001  # mujoco_utils.CONTROL_SCHEDULE_TIMESTEP of KinDER

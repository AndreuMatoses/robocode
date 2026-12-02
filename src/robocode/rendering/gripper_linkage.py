"""Show the TidyBot gripper as commanded in renders of a set state.

The observation of a dynamic3d TidyBot task has the gripper *command*
(``pos_gripper``, the actuator target), not the finger positions. ``set_state``
writes only that command, so a render of a set state shows the fingers where they
were before, which is open after a reset, even when the fingers in the episode
were closed.

``gripper_linkage_matches_command`` sets the joints of the gripper linkage from
the command for the duration of a render, and restores them after. The rule comes
from a measurement of the gripper with no object between the fingers:

* driver = 0.8 * command, at most 0.787 (the fully closed driver angle);
* spring link = driver; follower = -0.96 * driver; coupler = 0.

With an object between the fingers, the real fingers stop earlier, so the render
is a little too closed. Robots without these joints (Sprout, Franka) are not
changed.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

# (joint name suffix, factor of the driver angle)
_LINKAGE = (
    ("_driver_joint", 1.0),
    ("_spring_link_joint", 1.0),
    ("_follower_joint", -0.96),
    ("_coupler_joint", 0.0),
)
_DRIVER_PER_COMMAND = 0.8
_DRIVER_CLOSED = 0.787

# Attribute paths from a robocode or KinDER env to its MuJoCo robot env.
_ROBOT_ENV_PATHS = (
    ("_current_backend", "_object_centric_env", "_robot_env"),  # variable count
    ("_kinder_env", "_object_centric_env", "_robot_env"),  # KinderGeom3DEnv
    ("_object_centric_env", "_robot_env"),  # ConstantObjectKinDEREnv
    ("_robot_env",),  # ObjectCentricRobotEnv
)


def _robot_env_of(env: Any) -> Any | None:
    for path in _ROBOT_ENV_PATHS:
        obj = env
        for name in path:
            obj = getattr(obj, name, None)
            if obj is None:
                break
        if obj is not None and getattr(obj, "sim", None) is not None:
            return obj
    return None


@contextmanager
def gripper_linkage_matches_command(env: Any) -> Iterator[None]:
    """Inside the block, the gripper fingers of *env* show its gripper command."""
    robot = _robot_env_of(env)
    ctrl = getattr(robot, "ctrl", None) if robot is not None else None
    if robot is None or not isinstance(ctrl, dict) or "gripper" not in ctrl:
        yield
        return
    import mujoco  # pylint: disable=import-outside-toplevel

    model = robot.sim.model.mj_model
    data = robot.sim.data.mj_data
    joints: list[tuple[int, int, float]] = []
    for j in range(model.njnt):
        name = model.joint(j).name
        for suffix, factor in _LINKAGE:
            if name.endswith(suffix):
                joints.append(
                    (int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j]), factor)
                )
    if not joints:
        yield
        return
    qpos_adr = [adr for adr, _, _ in joints]
    dof_adr = [dof for _, dof, _ in joints]
    saved_qpos = data.qpos[qpos_adr].copy()
    saved_qvel = data.qvel[dof_adr].copy()
    command = float(np.clip(np.asarray(ctrl["gripper"]).ravel()[0] / 255.0, 0.0, 1.0))
    driver = min(_DRIVER_PER_COMMAND * command, _DRIVER_CLOSED)
    for adr, dof, factor in joints:
        data.qpos[adr] = factor * driver
        data.qvel[dof] = 0.0
    mujoco.mj_forward(model, data)  # pylint: disable=no-member
    try:
        yield
    finally:
        data.qpos[qpos_adr] = saved_qpos
        data.qvel[dof_adr] = saved_qvel
        mujoco.mj_forward(model, data)  # pylint: disable=no-member

"""Renders of a set TidyBot state show the gripper as commanded."""

# pylint: disable=protected-access

from pathlib import Path

import numpy as np
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from robocode.rendering.gripper_linkage import gripper_linkage_matches_command
from robocode.rendering.render_state import render_state

_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "experiments/conf/environment/scooppour3d_generalized.yaml"
)


@pytest.fixture(name="env")
def _env():
    env = instantiate(OmegaConf.load(_CONFIG))
    yield env
    env.close()


def _drivers(env):
    robot = env._current_backend._object_centric_env._robot_env
    return np.array(robot.qpos["gripper"], dtype=float)


def test_set_state_render_shows_closed_gripper(env):
    """The fingers of a closed-gripper state are closed inside the block only."""
    env.reset(seed=0, options={"object_count": 10})
    action = np.zeros(11, dtype=np.float32)
    action[10] = 1.0
    for _ in range(15):
        closed_state, *_ = env.step(action)
    closed_drivers = _drivers(env)
    assert np.all(closed_drivers > 0.7)

    env.reset(seed=0, options={"object_count": 10})
    env.set_state(closed_state)
    before = _drivers(env)
    assert np.all(before < 0.05)  # set_state leaves the fingers open
    with gripper_linkage_matches_command(env):
        np.testing.assert_allclose(_drivers(env), closed_drivers, atol=0.03)
    np.testing.assert_allclose(_drivers(env), before)  # restored after the block


def test_render_state_differs_with_gripper_command(env):
    """render_state of a closed-gripper state shows closed fingers."""
    env.reset(seed=0, options={"object_count": 10})
    open_state = env.get_state()
    action = np.zeros(11, dtype=np.float32)
    action[10] = 1.0
    env.set_state(open_state)
    robot_obj = open_state.get_object_from_name("robot")
    closed_command = open_state.copy()
    closed_command.set(robot_obj, "pos_gripper", 1.0)
    open_frame = render_state(env, open_state)
    closed_frame = render_state(env, closed_command)
    assert not np.array_equal(open_frame, closed_frame)
    assert np.all(_drivers(env) < 0.05)  # the env is unchanged after the renders

"""The trace recorders can roll out at the physics timestep of the GPU batch."""

import pytest

from experiments.strategy_traces.physics import (
    BATCH_TIMESTEP,
    CPU_TIMESTEP,
    cpu_timestep,
    parse_timestep,
    run_timestep,
)


def test_parse_timestep() -> None:
    """Named timesteps and seconds; zero and negatives are refused."""
    assert parse_timestep("batch") == BATCH_TIMESTEP == 0.002
    assert parse_timestep("CPU") == CPU_TIMESTEP == 0.0005
    assert parse_timestep("0.001") == 0.001
    with pytest.raises(ValueError):
        parse_timestep("0")


def test_auto_timestep_follows_the_run(tmp_path) -> None:
    """Batch runs get the batch timestep; other and dataset runs the CPU one."""
    pd = pytest.importorskip("pandas")

    def local_run(agent: bool):
        run = tmp_path / f"agent_{agent}"
        (run / ".hydra").mkdir(parents=True)
        (run / ".hydra" / "config.yaml").write_text(
            f"batch_env:\n  agent: {str(agent).lower()}\n  eval: true\n"
        )
        return pd.Series({"run_id": "m/e/seed1", "local_run_dir": str(run)})

    assert parse_timestep("auto") == "auto"
    assert run_timestep(local_run(True)) == BATCH_TIMESTEP
    assert run_timestep(local_run(False)) == CPU_TIMESTEP
    assert run_timestep(pd.Series({"run_id": "m/e/seed1"})) == CPU_TIMESTEP
    assert run_timestep(pd.Series({"local_run_dir": float("nan")})) == CPU_TIMESTEP


def test_timestep_must_divide_the_control_period() -> None:
    """A timestep that does not divide the 0.1 s control period is refused."""
    with pytest.raises(ValueError), cpu_timestep(0.003):
        pass


def test_cpu_environment_steps_at_the_chosen_timestep() -> None:
    """The built scene uses the timestep; a control step stays 0.1 s."""
    kinder = pytest.importorskip("kinder")
    from kinder.envs.dynamic3d import (  # pylint: disable=import-outside-toplevel
        mujoco_utils,
    )

    kinder.register_all_environments()
    for dt in (CPU_TIMESTEP, BATCH_TIMESTEP):
        with cpu_timestep(dt):
            env = kinder.make("kinder/Tossing3D-o1-v0")
            try:
                env.reset(seed=0)
                # pylint: disable-next=protected-access
                robot = env.unwrapped._object_centric_env._robot_env
                start = float(robot.sim.data.mj_data.time)
                env.step(env.action_space.sample())
                assert robot.sim.model.mj_model.opt.timestep == pytest.approx(dt)
                elapsed = float(robot.sim.data.mj_data.time) - start
                assert elapsed == pytest.approx(0.1)
            finally:
                env.close()
    # The block restores the KinDER defaults.
    assert mujoco_utils.SIMULATION_TIMESTEP == CPU_TIMESTEP
    assert mujoco_utils.CONTROL_SCHEDULE_TIMESTEP == 0.001

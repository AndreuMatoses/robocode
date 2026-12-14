"""Tests for the GPU batch environments: wire format, prompt, evaluation loop.

The tests marked ``requires_gpu_batch`` build real MuJoCo Warp batches and need a
CUDA GPU; the cloud CI has none, so it skips them. The other tests use fakes.
"""

# The fakes implement only the methods the code under test calls, and the wire
# tests use the private codec helpers of env_client on purpose.
# pylint: disable=protected-access,missing-function-docstring,unused-argument

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robocode import prompts
from robocode.utils import batch_eval
from robocode.utils import env_client as client
from robocode.utils.env_server import (
    batch_limits,
    decode_b64_array,
    encode_b64_array,
)


def _has_cuda_warp() -> bool:
    if importlib.util.find_spec("mujoco_warp") is None:
        return False
    try:
        import warp as wp  # pylint: disable=import-outside-toplevel

        return bool(wp.is_cuda_available())
    except Exception:  # pylint: disable=broad-exception-caught
        return False


requires_gpu_batch = pytest.mark.skipif(
    not _has_cuda_warp(), reason="needs MuJoCo Warp and a CUDA GPU"
)


# --- wire format ------------------------------------------------------------


@pytest.mark.parametrize(
    "array",
    [
        np.arange(12, dtype=np.float32).reshape(3, 4),
        np.array([True, False, True]),
        np.zeros((0, 5), dtype=np.float64),
    ],
)
def test_b64_round_trip_server_and_client(array: np.ndarray) -> None:
    """Server and client encoders give the same array back on the other side."""
    np.testing.assert_array_equal(decode_b64_array(encode_b64_array(array)), array)
    np.testing.assert_array_equal(client._b64_decode(encode_b64_array(array)), array)
    np.testing.assert_array_equal(decode_b64_array(client._b64_encode(array)), array)


def test_b64_decode_rejects_object_dtype_and_bad_shape() -> None:
    """The host decoder accepts only numeric dtypes and a matching byte count."""
    payload = client._b64_encode(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        decode_b64_array({**payload, "dtype": "object"})
    with pytest.raises(ValueError, match="shape"):
        decode_b64_array({**payload, "shape": [5]})
    with pytest.raises(TypeError):
        encode_b64_array(np.array(["a"], dtype=object))


def test_batch_limits() -> None:
    """Limits exist only when the agent gets batches."""
    assert batch_limits(None) is None
    assert batch_limits({"agent": False, "eval": True}) is None
    limits = batch_limits({"agent": True, "max_worlds": 64, "physics_timestep": 0.001})
    assert limits == {
        "max_worlds": 64,
        "max_open_batches": 2,
        "physics_timestep": 0.001,
        "device": None,
    }


def test_client_batch_state_from_layout() -> None:
    """A row is read as an object-centric state through the column layout."""
    layout = {
        "types": [
            {"name": "base", "parent": None, "features": ["x", "y"]},
            {"name": "cube", "parent": "base", "features": ["x", "y", "z"]},
        ],
        "objects": [
            {"name": "robot", "type": "base", "features": [3, 4]},
            {"name": "cube_0", "type": "cube", "features": [0, 1, 2]},
        ],
    }

    class _Env:  # the parts of BlackboxEnv that BatchEnv reads
        action_space = None
        observation_space = None

    reply = {
        "num_worlds": 2,
        "obs_dim": 5,
        "action_dim": 1,
        "horizon": 10,
        "object_count": 1,
        "layout": layout,
    }
    batch = client.BatchEnv(_Env(), reply)  # type: ignore[arg-type]
    obs = np.arange(10, dtype=np.float32).reshape(2, 5)
    state = batch.state(obs, 1)
    cube = state.get_object_from_name("cube_0")
    robot = state.get_object_from_name("robot")
    assert state.get(cube, "z") == 7.0
    assert state.get(robot, "y") == 9.0
    base = next(t for t in state.type_features if t.name == "base")
    assert [o.name for o in state.get_objects(base)] == ["cube_0", "robot"]
    assert len(batch.states(obs)) == 2


def test_make_batch_env_needs_enabled_batch(tmp_path: Path) -> None:
    """Without a batch entry in env_spaces.json, the client refuses at once."""
    meta = tmp_path / "env_spaces.json"
    meta.write_text(json.dumps({"batch": None}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not enabled"):
        client.make_batch_env(4, metadata_path=meta)
    assert client.batch_limits(meta) is None


# --- prompt -----------------------------------------------------------------


def test_batch_env_spec_text() -> None:
    """The section names the client calls, the limits, and the evaluation mode."""
    gpu = prompts.batch_env_spec(
        max_worlds=512, max_open_batches=3, example_count=10, gpu_eval=True
    )
    assert "make_batch_env" in gpu
    assert "object_count=10" in gpu
    assert "512 worlds" in gpu and "3 open" in gpu
    assert "evaluate_approach" in gpu
    assert "GPU batch" in gpu.split("\n\n")[-1]
    cpu = prompts.batch_env_spec(
        max_worlds=512, max_open_batches=3, example_count=None, gpu_eval=False
    )
    assert "object_count" not in cpu
    assert "single-world" in cpu.split("\n\n")[-1]


def test_build_agentic_prompt_batch_section() -> None:
    """The section goes into the blackbox prompt only, and only when given."""
    common = {
        "interface_spec": "INTERFACE",
        "geometry": False,
        "modular_code": False,
        "env_description": None,
    }
    base = prompts.build_agentic_prompt(
        blackbox=True, **common  # type: ignore[arg-type]
    )
    with_batch = prompts.build_agentic_prompt(
        blackbox=True, batch_spec="BATCH SECTION", **common  # type: ignore[arg-type]
    )
    assert "BATCH SECTION" not in base
    assert "BATCH SECTION" in with_batch
    assert with_batch.replace("\nBATCH SECTION\n", "") == base
    with pytest.raises(ValueError, match="blackbox"):
        prompts.build_agentic_prompt(
            blackbox=False, batch_spec="BATCH", **common  # type: ignore[arg-type]
        )


def test_system_prompt_batch_render_note() -> None:
    """The render note is added only for blackbox runs with batches."""
    common = {
        "intro": "INTRO ",
        "backend_name": "claude",
        "timeout": 60,
        "mcp_tools": ("render_state", "render_policy"),
        "object_centric": True,
        "blackbox_strict": True,
    }
    base = prompts.build_system_prompt(blackbox=True, **common)  # type: ignore[arg-type]
    with_batch = prompts.build_system_prompt(
        blackbox=True, batch_env=True, **common  # type: ignore[arg-type]
    )
    assert with_batch == base + prompts.SYSTEM_BATCH_RENDER_NOTE
    assert "make_env().render_state(state=s)" in with_batch
    no_blackbox = prompts.build_system_prompt(
        blackbox=False, batch_env=True, **common  # type: ignore[arg-type]
    )
    assert prompts.SYSTEM_BATCH_RENDER_NOTE not in no_blackbox


# --- evaluation loop, with a fake batch -------------------------------------


class _Array:
    def __init__(self, value: np.ndarray) -> None:
        self._value = value

    def numpy(self) -> np.ndarray:
        return self._value.copy()


class _FakeBatch:
    """World ``i`` reaches its goal after ``goal_steps[i]`` steps of action 1."""

    def __init__(self, num_worlds: int, horizon: int, goal_steps: list[int]) -> None:
        self.num_worlds = num_worlds
        self.horizon = horizon
        self.goal_steps = np.asarray(goal_steps)
        self.progress = np.zeros(num_worlds)
        self.closed = False

    def reset(self) -> _Array:
        self.progress[:] = 0
        return _Array(self._obs())

    def _obs(self) -> np.ndarray:
        return np.stack([np.arange(self.num_worlds), self.progress], axis=1).astype(
            np.float32
        )

    def default_action(self) -> _Array:
        return _Array(np.zeros((self.num_worlds, 1), dtype=np.float32))

    def step(self, action: np.ndarray) -> tuple[Any, ...]:
        self.progress += action[:, 0]
        terminated = self.progress >= self.goal_steps
        return (
            _Array(self._obs()),
            _Array(-np.ones(self.num_worlds, dtype=np.float32)),
            _Array(terminated),
            _Array(np.zeros(self.num_worlds, dtype=bool)),
            {},
        )

    def close(self) -> None:
        self.closed = True


class _Policy:
    """Pushes forward; world 1 raises at its third step; world 2 is slow."""

    def __init__(self) -> None:
        self.world = -1
        self.calls = 0

    def reset(self, state: np.ndarray, info: dict[str, Any]) -> None:
        self.world = int(state[0])

    def get_action(self, state: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.world == 1 and self.calls == 3:
            raise RuntimeError("boom")
        if self.world == 2:
            time.sleep(0.05)
        return np.ones(1, dtype=np.float32)


class _Approach:
    per_instance = False

    def new_generated_instance(self) -> _Policy:
        return _Policy()


def test_run_batch_eval_scores_each_world(monkeypatch: pytest.MonkeyPatch) -> None:
    """Solved, crashed, timed-out, and horizon worlds get the sequential records."""
    made: list[_FakeBatch] = []

    def fake_make(env: Any, num_worlds: int, **kwargs: Any) -> _FakeBatch:
        batch = _FakeBatch(num_worlds, kwargs["horizon"], [4, 4, 4, 100][:num_worlds])
        made.append(batch)
        return batch

    monkeypatch.setattr(batch_eval, "make_batch_env", fake_make)
    records = batch_eval.run_batch_eval(
        object(),
        _Approach(),
        [11, 12, 13, 14, 15],
        eval_counts=None,
        max_steps=6,
        timeout=0.12,
        worlds_per_batch=4,
    )
    assert len(records) == 5
    assert records[0]["solved"] and records[0]["num_steps"] == 4
    assert records[0]["total_reward"] == -4.0
    assert records[1]["crashed"] and "boom" in records[1]["error"]
    assert records[2].get("timed_out") and not records[2]["solved"]
    assert not records[3]["solved"] and records[3]["num_steps"] == 6
    assert [r["batch_seed"] for r in records] == [11, 11, 11, 11, 15]
    assert [r["batch_world"] for r in records] == [0, 1, 2, 3, 0]
    assert len(made) == 2 and all(b.closed for b in made)
    json.dumps(records)  # results.json must accept the records


_POLICY_FILE = """\
import time

import numpy as np


class GeneratedApproach:
    def __init__(self, action_space, observation_space, primitives):
        self.world = -1
        self.calls = 0

    def reset(self, state, info):
        self.world = int(state[0])

    def get_action(self, state):
        self.calls += 1
        if self.world == 1 and self.calls == 3:
            raise RuntimeError("boom")
        if self.world == 2:
            time.sleep(0.05)
        return np.ones(1, dtype=np.float32)
"""


class _FileApproach:
    """An approach whose program is a file, as the worker pool needs."""

    per_instance = False

    def __init__(self, path: Path) -> None:
        # pylint: disable-next=import-outside-toplevel
        from gymnasium.spaces import Box

        self._spec = {
            "path": str(path),
            "strict_imports": True,
            "action_space": Box(-1, 1, (1,)),
            "observation_space": Box(-np.inf, np.inf, (2,)),
        }

    def generated_program_spec(self) -> dict[str, Any]:
        return self._spec

    def new_generated_instance(self) -> Any:
        raise AssertionError("the pool must not use the in-process instances")


def test_run_batch_eval_with_worker_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Worker processes give the same records as the serial runner."""

    def fake_make(env: Any, num_worlds: int, **kwargs: Any) -> _FakeBatch:
        return _FakeBatch(num_worlds, kwargs["horizon"], [4, 4, 4, 100][:num_worlds])

    monkeypatch.setattr(batch_eval, "make_batch_env", fake_make)
    program = tmp_path / "approach.py"
    program.write_text(_POLICY_FILE, encoding="utf-8")
    records = batch_eval.run_batch_eval(
        object(),
        _FileApproach(program),
        [11, 12, 13, 14, 15],
        eval_counts=None,
        max_steps=6,
        timeout=0.12,
        worlds_per_batch=4,
        policy_workers=3,
    )
    assert records[0]["solved"] and records[0]["num_steps"] == 4
    assert records[0]["policy_time_s"] >= 0 and records[0]["env_time_s"] >= 0
    assert records[1]["crashed"] and "boom" in records[1]["error"]
    assert records[2].get("timed_out") and not records[2]["solved"]
    assert not records[3]["solved"] and records[3]["num_steps"] == 6
    assert records[4]["solved"] and records[4]["batch_seed"] == 15
    json.dumps(records)


def test_worker_pool_rejects_bad_program(tmp_path: Path) -> None:
    """A program that fails the strict import check stops the pool at start."""
    # pylint: disable-next=import-outside-toplevel
    from robocode.utils.batch_policy_workers import PolicyWorkerPool

    program = tmp_path / "approach.py"
    program.write_text("import socket\nclass GeneratedApproach: pass\n")
    spec = _FileApproach(program).generated_program_spec()
    with pytest.raises(RuntimeError, match="could not load"):
        PolicyWorkerPool(spec, 2)


def test_run_batch_eval_marks_failed_batch_crashed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch that cannot be built scores its episodes as crashed."""

    def fail_make(env: Any, num_worlds: int, **kwargs: Any) -> Any:
        raise RuntimeError("no buffer")

    monkeypatch.setattr(batch_eval, "make_batch_env", fail_make)
    records = batch_eval.run_batch_eval(
        object(),
        _Approach(),
        [1, 2],
        eval_counts=None,
        max_steps=3,
        timeout=1.0,
        worlds_per_batch=8,
    )
    assert [r["crashed"] for r in records] == [True, True]
    assert "no buffer" in records[0]["error"]


# --- real GPU batches -------------------------------------------------------


@pytest.fixture(name="scooppour_env")
def _scooppour_env() -> Any:
    from hydra.utils import instantiate  # pylint: disable=import-outside-toplevel
    from omegaconf import OmegaConf  # pylint: disable=import-outside-toplevel

    root = Path(__file__).resolve().parents[2]
    cfg = OmegaConf.load(
        root / "experiments/conf/environment/scooppour3d_generalized.yaml"
    )
    env = instantiate(cfg)
    yield env
    env.close()


@requires_gpu_batch
def test_batch_rows_match_cpu_states(scooppour_env: Any) -> None:
    """A batch row reads as the object-centric state of the CPU environment."""
    # pylint: disable-next=import-outside-toplevel
    from robocode.environments.batch_env import (
        batch_state_layout,
        make_batch_env,
        row_state,
        supports_batch,
    )

    assert supports_batch(scooppour_env)
    # The agent sees this error: no host path or package name in it.
    with pytest.raises(ValueError) as excinfo:
        make_batch_env(scooppour_env, 2, object_count=1, seed=0)
    message = str(excinfo.value)
    assert message == "object_count=1 has no batch version in this environment"
    cpu_state, _ = scooppour_env.reset(seed=0, options={"object_count": 10})
    batch = make_batch_env(scooppour_env, 4, object_count=10, seed=0)
    try:
        assert batch.horizon == scooppour_env.max_steps_for_count(10)
        obs = batch.reset().numpy()
        state = row_state(batch, obs[0])
        assert state.get_object_names() == cpu_state.get_object_names()
        layout = batch_state_layout(batch)
        columns = sorted(c for o in layout["objects"] for c in o["features"])
        assert columns == list(range(batch.obs_dim))
    finally:
        batch.close()


@requires_gpu_batch
def test_env_server_batch_commands(scooppour_env: Any, tmp_path: Path) -> None:
    """The client drives a real batch through the strict env server."""
    # pylint: disable-next=import-outside-toplevel
    from omegaconf import OmegaConf

    # pylint: disable-next=import-outside-toplevel
    from robocode.utils.env_server import env_server_running, write_env_spaces

    root = Path(__file__).resolve().parents[2]
    cfg = OmegaConf.load(
        root / "experiments/conf/environment/scooppour3d_generalized.yaml"
    )
    limits = batch_limits({"agent": True, "max_worlds": 8, "max_open_batches": 1})
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    with env_server_running(
        json.dumps(OmegaConf.to_container(cfg)),
        sandbox,
        strict=True,
        batch_config=limits,
    ) as (port, token):
        write_env_spaces(
            sandbox,
            container_backend="local",
            port=port,
            token=token,
            observation_space=scooppour_env.observation_space,
            action_space=scooppour_env.action_space,
            max_steps=100,
            strict=True,
            batch=limits,
        )
        meta = sandbox / "env_spaces.json"
        with client.make_batch_env(4, object_count=10, seed=0, metadata_path=meta) as b:
            with pytest.raises(RuntimeError, match="maximum"):
                client.make_batch_env(2, object_count=10, metadata_path=meta)
            with pytest.raises(RuntimeError, match="num_worlds"):
                client.make_batch_env(9, object_count=10, metadata_path=meta)
            obs = b.reset()
            assert obs.shape == (4, b.obs_dim)
            obs, reward, terminated, truncated = b.step(b.default_action())
            assert reward.shape == (4,) and terminated.dtype == bool
            assert truncated.shape == (4,)
            obs = b.reset(mask=np.array([True, False, True, False]))
            state = b.state(obs, 0)
            assert any(n.startswith("cube_") for n in state.get_object_names())
            approach = sandbox / "approach.py"
            approach.write_text(
                "import numpy as np\n"
                "class GeneratedApproach:\n"
                "    def __init__(self, action_space, observation_space, primitives):\n"
                "        self.a = np.zeros(action_space.shape, dtype=np.float32)\n"
                "    def reset(self, state, info):\n"
                "        pass\n"
                "    def get_action(self, state):\n"
                "        return self.a\n",
                encoding="utf-8",
            )
            result = b.evaluate_approach(approach, max_steps=5)
            assert result["num_worlds"] == 4
            assert all(
                e["num_steps"] == 5 and e["error"] is None for e in result["episodes"]
            )
        sys.modules.pop("approach", None)


def _program(step: float) -> str:
    return (
        "import numpy as np\n"
        "class GeneratedApproach:\n"
        "    def __init__(self, action_space, observation_space, primitives):\n"
        "        pass\n"
        "    def reset(self, state, info):\n"
        "        pass\n"
        "    def get_action(self, state):\n"
        f"        return np.array([{step}], dtype=np.float32)\n"
    )


def test_run_batch_eval_policies_shares_batches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two programs share each batch: one block of worlds per program."""
    # pylint: disable-next=import-outside-toplevel
    from gymnasium.spaces import Box

    made: list[_FakeBatch] = []

    def fake_make(env: Any, num_worlds: int, **kwargs: Any) -> _FakeBatch:
        batch = _FakeBatch(num_worlds, kwargs["horizon"], [4] * num_worlds)
        made.append(batch)
        return batch

    monkeypatch.setattr(batch_eval, "make_batch_env", fake_make)
    monkeypatch.setattr(batch_eval, "repeat_start_states", lambda batch, block: None)
    (tmp_path / "approach_1.py").write_text(_program(1.0))
    (tmp_path / "approach_2.py").write_text(_program(0.5))
    spec = {
        "path": str(tmp_path / "approach_1.py"),
        "paths": [str(tmp_path / "approach_1.py"), str(tmp_path / "approach_2.py")],
        "strict_imports": True,
        "action_space": Box(-1, 1, (1,)),
        "observation_space": Box(-np.inf, np.inf, (2,)),
    }
    out = batch_eval.run_batch_eval_policies(
        object(),
        spec,
        ["approach_1.py", "approach_2.py"],
        [11, 12, 13],
        eval_counts=None,
        max_steps=10,
        timeout=5.0,
        worlds_per_batch=2,
        policy_workers=2,
    )
    # Chunks of 2 and 1 episodes; each batch has 2 blocks (one per program).
    assert [b.num_worlds for b in made] == [4, 2]
    assert [r["num_steps"] for r in out["approach_1.py"]] == [4, 4, 4]
    assert [r["num_steps"] for r in out["approach_2.py"]] == [8, 8, 8]
    assert all(r["solved"] for rs in out.values() for r in rs)
    assert [r["batch_seed"] for r in out["approach_2.py"]] == [11, 11, 13]
    json.dumps(out)


def test_contact_buffer_setting_reaches_make_batch(monkeypatch) -> None:
    """set_contact_buffer passes nconmax to kinder.make_batch; None keeps the default."""
    kinder = pytest.importorskip("kinder")
    # pylint: disable-next=import-outside-toplevel
    from robocode.environments import batch_env

    seen: list[dict] = []
    monkeypatch.setattr(
        kinder, "make_batch", lambda env_id, n, **kw: seen.append(kw) or object()
    )
    monkeypatch.setattr(batch_env, "batch_env_id", lambda env, count=None: "x")
    try:
        batch_env.make_batch_env(object(), 2, horizon=10)
        batch_env.set_contact_buffer(512)
        batch_env.make_batch_env(object(), 2, horizon=10)
    finally:
        batch_env.set_contact_buffer(None)
    assert "nconmax" not in seen[0]
    assert seen[1]["nconmax"] == 512

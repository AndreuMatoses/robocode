"""Policy runners of the GPU batch evaluation: in-process, or in worker processes.

In a GPU batch, one batch step advances all worlds, but each world has its own
``GeneratedApproach``, which is Python code that runs on the CPU. Called one world
after the other in one process, the policy calls of a large batch take longer than
the GPU step. ``PolicyWorkerPool`` runs them in parallel in worker processes: each
worker loads the program from its file (with the same strict import check), holds
the instances of its worlds, and keeps a policy clock for each of them.

Both runners have the same interface. Each call takes ``{world: arguments}`` and
returns ``{world: result}``, where a result is one of:

* ``("action", array)``: the next action of the world.
* ``("done", None)``: ``update`` ran on the last step of the episode.
* ``("timeout", None)``: the policy-time budget of the world is spent.
* ``("error", message)``: the policy raised.

The calls follow the order of the sequential evaluation: ``reset`` and
``get_action`` on the start state (``reset_act``), then after each step ``update``
and, if the episode continues, ``get_action`` on the new state (``update_act``).
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
from collections.abc import Callable
from contextlib import contextmanager
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from robocode.utils.episode import EpisodeTimeout, _PolicyClock, load_generated_approach

logger = logging.getLogger(__name__)

Result = tuple[str, Any]

# A worker gets one CPU core: a numpy BLAS pool in each worker would oversubscribe
# the machine and slow all policies.
_SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def _call(
    clock: _PolicyClock, fn: Callable[..., Any], *args: Any
) -> tuple[bool, Any, Result | None]:
    """Run one policy call on *clock*; return (ok, value, failure result)."""
    try:
        with clock.charge():
            value = fn(*args)
    except EpisodeTimeout:
        return False, None, ("timeout", None)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # pylint: disable=broad-exception-caught
        return False, None, ("error", f"{type(exc).__name__}: {exc}")
    return True, value, None


class _Worlds:
    """The policies and clocks of some worlds, and the two combined calls."""

    def __init__(self, make_policy: Callable[[int], Any], timeout: float) -> None:
        self._make_policy = make_policy
        self._timeout = timeout
        self.policies: dict[int, Any] = {}
        self.clocks: dict[int, _PolicyClock] = {}

    def reset_act(self, items: dict[int, tuple[Any, dict[str, Any]]]) -> dict:
        """Make a policy per world; call reset and get_action on the start state."""
        results: dict[int, Result] = {}
        for world, (state, info) in items.items():
            clock = _PolicyClock(self._timeout)
            self.clocks[world] = clock
            try:
                policy = self._make_policy(world)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                results[world] = ("error", f"{type(exc).__name__}: {exc}")
                continue
            self.policies[world] = policy
            ok, _, failure = _call(clock, policy.reset, state, info)
            if not ok:
                assert failure is not None
                results[world] = failure
                continue
            results[world] = self._act(world, state)
        return results

    def _act(self, world: int, state: Any) -> Result:
        ok, action, failure = _call(
            self.clocks[world], self.policies[world].get_action, state
        )
        if not ok:
            assert failure is not None
            return failure
        return ("action", np.asarray(action, dtype=np.float32))

    def update_act(
        self, items: dict[int, tuple[Any, float, bool, dict[str, Any]]]
    ) -> dict[int, Result]:
        """Call update; then get_action if the episode of the world continues."""
        results: dict[int, Result] = {}
        for world, (state, reward, end, info) in items.items():
            policy = self.policies[world]
            if hasattr(policy, "update"):
                ok, _, failure = _call(
                    self.clocks[world], policy.update, state, reward, end, info
                )
                if not ok:
                    assert failure is not None
                    results[world] = failure
                    continue
            results[world] = ("done", None) if end else self._act(world, state)
        return results

    def metrics(self, worlds: list[int]) -> dict[int, dict[str, Any]]:
        """The policy time of each world."""
        return {
            w: {"policy_time_s": round(self.clocks[w].used, 6)}
            for w in worlds
            if w in self.clocks
        }


class SerialPolicyRunner:
    """Runs the policies of all worlds in this process, one after the other."""

    def __init__(self, make_policy: Callable[[], Any]) -> None:
        self._make_policy = make_policy
        self._worlds: _Worlds | None = None

    def begin(
        self, num_worlds: int, timeout: float, policy_index: list[int] | None = None
    ) -> None:
        """Start a new batch of *num_worlds* episodes (one program only)."""
        del num_worlds
        if policy_index is not None and any(policy_index):
            raise ValueError("The in-process runner holds one program")
        make_policy = self._make_policy
        self._worlds = _Worlds(lambda world: make_policy(), timeout)

    def reset_act(self, items: dict[int, Any]) -> dict[int, Result]:
        """See ``_Worlds.reset_act``."""
        assert self._worlds is not None
        return self._worlds.reset_act(items)

    def update_act(self, items: dict[int, Any]) -> dict[int, Result]:
        """See ``_Worlds.update_act``."""
        assert self._worlds is not None
        return self._worlds.update_act(items)

    def metrics(self, worlds: list[int]) -> dict[int, dict[str, Any]]:
        """See ``_Worlds.metrics``."""
        assert self._worlds is not None
        return self._worlds.metrics(worlds)

    def close(self) -> None:
        """Nothing to free."""


def _worker_main(conn: Connection, spec: dict[str, Any]) -> None:
    """Serve the policy calls of the worlds that the parent gives this worker."""
    # Ctrl-C goes to the whole process group; the parent handles it and closes us.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # One program ("path"), or several ("paths") whose worlds share the batches.
    paths = [Path(p) for p in spec.get("paths") or [spec["path"]]]
    classes = []
    try:
        for path in paths:
            loaded = load_generated_approach(
                path,
                spec["action_space"],
                spec["observation_space"],
                {},
                strict_imports=bool(spec["strict_imports"]),
            )
            classes.append(type(loaded))
    except BaseException as exc:  # pylint: disable=broad-exception-caught
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        return
    index: list[int] = []

    def make_policy(world: int) -> Any:
        cls = classes[index[world]] if index else classes[0]
        return cls(spec["action_space"], spec["observation_space"], primitives={})

    conn.send(("ok", None))
    worlds = _Worlds(make_policy, float("inf"))
    while True:
        try:
            kind, payload = conn.recv()
        except EOFError:
            return
        if kind == "begin":
            timeout, policy_index = payload
            index[:] = policy_index or []
            worlds = _Worlds(make_policy, float(timeout))
            conn.send(("ok", None))
        elif kind == "reset_act":
            conn.send(("ok", worlds.reset_act(payload)))
        elif kind == "update_act":
            conn.send(("ok", worlds.update_act(payload)))
        elif kind == "metrics":
            conn.send(("ok", worlds.metrics(payload)))
        else:  # "close"
            return


@contextmanager
def _single_thread_env() -> Iterator[None]:
    """Set the thread variables for the spawned workers only."""
    previous = {key: os.environ.get(key) for key in _SINGLE_THREAD_ENV}
    os.environ.update(_SINGLE_THREAD_ENV)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class PolicyWorkerPool:
    """Runs the policies of the worlds in parallel in worker processes.

    World ``w`` goes to worker ``w % num_workers``. The workers use the "spawn"
    start method: the parent holds a CUDA context and MuJoCo render contexts, which
    a forked child must not inherit.
    """

    def __init__(self, spec: dict[str, Any], num_workers: int) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1")
        context = multiprocessing.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[Any] = []
        self._dead: set[int] = set()
        with _single_thread_env():
            for _ in range(num_workers):
                parent, child = context.Pipe()
                proc = context.Process(
                    target=_worker_main, args=(child, spec), daemon=True
                )
                proc.start()
                child.close()
                self._conns.append(parent)
                self._procs.append(proc)
        try:
            for conn in self._conns:
                status, message = conn.recv()
                if status != "ok":
                    raise RuntimeError(
                        f"A policy worker could not load the program: {message}"
                    )
        except BaseException:
            self.close()
            raise
        logger.info("Started %d policy worker processes", num_workers)

    @property
    def num_workers(self) -> int:
        """The number of worker processes."""
        return len(self._conns)

    def _exchange(self, kind: str, per_worker: dict[int, Any]) -> dict[int, Any]:
        """Send one request to each listed worker; collect the replies."""
        for index, payload in per_worker.items():
            if index not in self._dead:
                try:
                    self._conns[index].send((kind, payload))
                except (BrokenPipeError, OSError):
                    self._dead.add(index)
        replies: dict[int, Any] = {}
        for index in per_worker:
            if index in self._dead:
                continue
            try:
                status, reply = self._conns[index].recv()
            except (EOFError, OSError):
                logger.error("Policy worker %d died", index)
                self._dead.add(index)
                continue
            assert status == "ok"
            replies[index] = reply
        return replies

    def _split(self, items: dict[int, Any]) -> dict[int, dict[int, Any]]:
        per_worker: dict[int, dict[int, Any]] = {}
        for world, value in items.items():
            per_worker.setdefault(world % self.num_workers, {})[world] = value
        return per_worker

    def _calls(self, kind: str, items: dict[int, Any]) -> dict[int, Result]:
        per_worker = self._split(items)
        replies = self._exchange(kind, per_worker)
        results: dict[int, Result] = {}
        for index, worlds in per_worker.items():
            reply = replies.get(index)
            for world in worlds:
                if reply is None:
                    results[world] = ("error", "The policy worker process died")
                else:
                    results[world] = reply[world]
        return results

    def begin(
        self, num_worlds: int, timeout: float, policy_index: list[int] | None = None
    ) -> None:
        """Start a new batch: each worker drops its old policies and clocks.

        *policy_index* gives the program of each world (an index into the
        ``paths`` of the spec); None runs the single program in all worlds.
        """
        del num_worlds
        payload = (timeout, policy_index)
        self._exchange("begin", {i: payload for i in range(self.num_workers)})

    def reset_act(self, items: dict[int, Any]) -> dict[int, Result]:
        """See ``_Worlds.reset_act``."""
        return self._calls("reset_act", items)

    def update_act(self, items: dict[int, Any]) -> dict[int, Result]:
        """See ``_Worlds.update_act``."""
        return self._calls("update_act", items)

    def metrics(self, worlds: list[int]) -> dict[int, dict[str, Any]]:
        """The policy time of each world (absent for the worlds of a dead worker)."""
        per_worker: dict[int, list[int]] = {}
        for world in worlds:
            per_worker.setdefault(world % self.num_workers, []).append(world)
        merged: dict[int, dict[str, Any]] = {}
        for reply in self._exchange("metrics", per_worker).values():
            merged.update(reply)
        return merged

    def close(self) -> None:
        """Stop the workers."""
        for index, conn in enumerate(self._conns):
            if index not in self._dead:
                try:
                    conn.send(("close", None))
                except (BrokenPipeError, OSError):
                    pass
            conn.close()
        for proc in self._procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self._conns.clear()
        self._procs.clear()

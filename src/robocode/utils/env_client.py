"""Client for the black-box environment server.

This file is copied into the agent sandbox. Import it in test and
exploration scripts to interact with the environment without access to its
source code::

    from env_client import make_env

    env = make_env()
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)
    state = env.get_state()
    env.set_state(state)
    primitives = env.make_primitives()  # same dict the eval harness passes
    env.close()

Each call to ``make_env()`` creates a fresh, independent environment
instance on the server, so parallel test scripts are safe.

When ``env_spaces.json`` has a ``"batch"`` entry, ``make_batch_env(num_worlds)``
also gives many worlds of the task, simulated together on the host GPU (see
``BatchEnv``).

The list above is the legacy blackbox interface. When ``env_spaces.json`` has
``"strict": true``, only reset, step, rendering, close, and generic space metadata
are supported; the host server rejects every other helper command independently.

NOTE: ``approach.py`` must NOT import this module. It is evaluated by a
separate harness that calls it directly with real observations; this client
is only for test and exploration scripts.

This module must stay importable with only the standard library and numpy.
"""

from __future__ import annotations

import base64
import importlib
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_METADATA_PATH = Path(__file__).resolve().parent / "env_spaces.json"
_NDARRAY_TAG = "__ndarray__"
_HANDLE_TAG = "__handle__"
_MODULE_TAG = "__module__"
_SET_TAG = "__set__"
_OCS_TAG = "__ocs__"


# ---------------------------------------------------------------------------
# Local ObjectCentricState mirror
#
# A variable-count env hands the program an ObjectCentricState. This sandbox module
# must stay importable with only the standard library and numpy, so rather than import
# relational_structs it reconstructs a faithful local mirror from the self-contained
# codec payload (which embeds the type hierarchy). The mirror implements the subset of
# the ObjectCentricState API a generated program uses, with the same semantics -- most
# importantly `is_instance` over the ancestor chain and `get(obj, feature)` by name --
# so a program tested here behaves as it will at eval against the real state.
# ---------------------------------------------------------------------------


class _Type:
    """A local mirror of relational_structs.Type (name + optional parent)."""

    def __init__(self, name: str, parent: "_Type | None" = None) -> None:
        self.name = name
        self.parent = parent

    def get_ancestors(self) -> set["_Type"]:
        """Return this type and all of its ancestors (parents, grandparents, ...)."""
        ancestors: set[_Type] = set()
        cur: _Type | None = self
        while cur is not None:
            ancestors.add(cur)
            cur = cur.parent
        return ancestors

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, _Type) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        # Match relational_structs.Type's dataclass repr, including name quoting.
        # Policies must see the same strings during synthesis and evaluation.
        return f"Type(name={self.name!r})"


class _Object:
    """A local mirror of relational_structs.Object (name + type)."""

    def __init__(self, name: str, typ: _Type) -> None:
        self.name = name
        self.type = typ

    def is_instance(self, typ: _Type) -> bool:
        """True if this object's type is *typ* or a descendant of it."""
        return typ in self.type.get_ancestors()

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, _Object) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return f"{self.name}:{self.type.name}"


class _ObjectCentricState:
    """A local mirror of relational_structs.ObjectCentricState.

    Holds ``{Object: feature ndarray}`` as ``data`` plus ``{Type: [feature names]}`` as
    ``type_features`` (both public, matching the real state) and exposes the read/write
    API a program uses. Iteration yields the objects, sorted by name for determinism.
    """

    def __init__(
        self,
        data: dict[_Object, np.ndarray],
        type_features: dict[_Type, list[str]],
    ) -> None:
        self.data = data
        self.type_features = type_features

    def __iter__(self) -> Any:
        return iter(sorted(self.data, key=lambda o: o.name))

    def get_object_names(self) -> set[str]:
        """The set of object names in this state."""
        return {o.name for o in self.data}

    def get_object_from_name(self, name: str) -> _Object:
        """The object with the given name."""
        for obj in self.data:
            if obj.name == name:
                return obj
        raise ValueError(f"No object named {name!r}")

    def get_objects(self, typ: _Type) -> list[_Object]:
        """Objects that are instances of *typ* (its subtypes included), by name."""
        return sorted(
            (o for o in self.data if o.is_instance(typ)), key=lambda o: o.name
        )

    def _feature_index(self, obj: _Object, feature: str) -> int:
        return self.type_features[obj.type].index(feature)

    def get(self, obj: _Object, feature: str) -> float:
        """Read a named feature of an object."""
        return float(self.data[obj][self._feature_index(obj, feature)])

    def set(self, obj: _Object, feature: str, value: float) -> None:
        """Write a named feature of an object in place."""
        self.data[obj][self._feature_index(obj, feature)] = value

    def vec(self, objects: Any) -> np.ndarray:
        """Concatenate the feature vectors of the given objects."""
        return (
            np.concatenate([self.data[o] for o in objects]) if objects else np.array([])
        )

    def copy(self) -> "_ObjectCentricState":
        """A deep copy of this state."""
        return _ObjectCentricState(
            {o: arr.copy() for o, arr in self.data.items()},
            {t: list(f) for t, f in self.type_features.items()},
        )

    def allclose(self, other: "_ObjectCentricState") -> bool:
        """True if *other* has the same objects with numerically-close features."""
        if self.get_object_names() != other.get_object_names():
            return False
        return all(
            np.allclose(self.data[o], other.data[other.get_object_from_name(o.name)])
            for o in self.data
        )


def _build_local_types(
    types_payload: list[dict[str, Any]],
) -> tuple[dict[str, _Type], dict[_Type, list[str]]]:
    """Rebuild local {name: _Type} and {_Type: [features]} (parents-first payload)."""
    type_by_name: dict[str, _Type] = {}
    type_features: dict[_Type, list[str]] = {}
    for entry in types_payload:
        parent = type_by_name[entry["parent"]] if entry["parent"] is not None else None
        typ = _Type(entry["name"], parent)
        type_by_name[entry["name"]] = typ
        type_features[typ] = list(entry["features"])
    return type_by_name, type_features


def _ocs_from_payload(payload: dict[str, Any]) -> _ObjectCentricState:
    """Reconstruct a local ObjectCentricState from a self-contained codec payload."""
    type_by_name, type_features = _build_local_types(payload["types"])
    data: dict[_Object, np.ndarray] = {}
    for entry in payload["objects"]:
        obj = _Object(entry["name"], type_by_name[entry["type"]])
        data[obj] = np.array(entry["features"], dtype=np.float32)
    return _ObjectCentricState(data, type_features)


def _ocs_to_payload(state: _ObjectCentricState) -> dict[str, Any]:
    """Encode a local ObjectCentricState back to the self-contained codec payload."""

    def depth(t: _Type) -> int:
        n, p = 0, t.parent
        while p is not None:
            n, p = n + 1, p.parent
        return n

    types = sorted(state.type_features, key=lambda t: (depth(t), t.name))
    return {
        "types": [
            {
                "name": t.name,
                "parent": t.parent.name if t.parent is not None else None,
                "features": list(state.type_features[t]),
            }
            for t in types
        ],
        "objects": [
            {
                "name": o.name,
                "type": o.type.name,
                "features": [float(v) for v in state.data[o]],
            }
            for o in sorted(state.data, key=lambda o: o.name)
        ],
    }


def _encode(obj: Any) -> Any:
    """Encode values as tagged JSON (mirrors robocode.utils.env_server)."""
    if isinstance(obj, _ObjectCentricState):
        return {_OCS_TAG: _ocs_to_payload(obj)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return {_NDARRAY_TAG: obj.tolist(), "dtype": str(obj.dtype)}
    if isinstance(obj, dict):
        return {key: _encode(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(value) for value in obj]
    return obj


def _decode(obj: Any) -> Any:
    """Decode tagged JSON (mirrors robocode.utils.env_server)."""
    if isinstance(obj, dict):
        if _OCS_TAG in obj:
            return _ocs_from_payload(obj[_OCS_TAG])
        if _NDARRAY_TAG in obj:
            return np.array(obj[_NDARRAY_TAG], dtype=np.dtype(obj["dtype"]))
        return {key: _decode(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_decode(value) for value in obj]
    return obj


def _encode_ref(obj: Any) -> Any:
    """Encode args/targets for the remote-object proxy commands.

    Same as ``_encode`` but ``_RemoteHandle`` objects serialize to their
    ``{"__handle__": id}`` token so the host resolves them from its registry.
    Used only by devectorize/vectorize/getattr/call requests.
    """
    if isinstance(obj, _RemoteHandle):
        return {_HANDLE_TAG: obj._handle_id}  # pylint: disable=protected-access
    if isinstance(obj, _ObjectCentricState):
        return {_OCS_TAG: _ocs_to_payload(obj)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return {_NDARRAY_TAG: obj.tolist(), "dtype": str(obj.dtype)}
    if isinstance(obj, dict):
        return {key: _encode_ref(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_ref(value) for value in obj]
    if isinstance(obj, (set, frozenset)):
        return {_SET_TAG: [_encode_ref(value) for value in obj]}
    return obj


class SpaceInfo:
    """Metadata for a Box space: shape, low, high, dtype, and sample()."""

    def __init__(self, spec: dict[str, Any]) -> None:
        if spec["type"] != "Box":
            raise TypeError(
                f"Unsupported space type {spec['type']!r}; extend SpaceInfo "
                "alongside the server's serialize_space"
            )
        self.shape: tuple[int, ...] = tuple(spec["shape"])
        self.dtype: np.dtype[Any] = np.dtype(spec["dtype"])
        self.low: np.ndarray = np.array(spec["low"], dtype=self.dtype)
        self.high: np.ndarray = np.array(spec["high"], dtype=self.dtype)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample uniformly between low and high."""
        if rng is None:
            rng = np.random.default_rng()
        return rng.uniform(self.low, self.high).astype(self.dtype)


class _RemoteHandle:
    """A reference to a host-side object, used over the env server.

    Attribute access and calls are proxied to the host: ``handle.method(...)``
    issues a ``getattr`` (returning another handle for the bound method) then a
    ``call``. Returned values are decoded the same way as any response, so a
    scalar/ndarray comes back inline and another object comes back as a nested
    ``_RemoteHandle``. Private/dunder attributes are refused client-side, both
    to avoid surprise round-trips and to mirror the host security guard.
    """

    def __init__(self, client: "BlackboxEnv", handle_id: str) -> None:
        # Use object.__setattr__-free plain assignment; __getattr__ only fires
        # for names not found normally, and these two are set here.
        self._client = client
        self._handle_id = handle_id

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"refusing private/dunder attribute access on remote handle: "
                f"{name!r}"
            )
        response = self._client._request(  # pylint: disable=protected-access
            {
                "cmd": "getattr",
                "target": {_HANDLE_TAG: self._handle_id},
                "name": name,
            }
        )
        return self._client._decode_ref(  # pylint: disable=protected-access
            response["result"]
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        response = self._client._request(  # pylint: disable=protected-access
            {
                "cmd": "call",
                "target": {_HANDLE_TAG: self._handle_id},
                "args": _encode_ref(list(args)),
                "kwargs": _encode_ref(kwargs),
            }
        )
        return self._client._decode_ref(  # pylint: disable=protected-access
            response["result"]
        )


class _RemoteModule:
    """A reference to a whitelisted host module (e.g. crv_motion_planning).

    Attribute access proxies a ``getattr`` against the ``{"__module__": name}``
    target, so ``module.plan_crv_actions`` returns a callable handle the agent
    can invoke. Mirrors how a remote-module primitive is used at eval time,
    where ``primitives['crv_motion_planning']`` is the real module.
    """

    def __init__(self, client: "BlackboxEnv", short_name: str) -> None:
        self._client = client
        self._short_name = short_name

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"refusing private/dunder attribute access on remote module: "
                f"{name!r}"
            )
        response = self._client._request(  # pylint: disable=protected-access
            {
                "cmd": "getattr",
                "target": {_MODULE_TAG: self._short_name},
                "name": name,
            }
        )
        return self._client._decode_ref(  # pylint: disable=protected-access
            response["result"]
        )


class _BlackboxObservationSpace(SpaceInfo):
    """Box-space metadata plus client-backed devectorize/vectorize.

    Stands in for the eval-time ``ObjectCentricBoxSpace``: it keeps the
    shape/low/high/dtype/sample() of a plain ``SpaceInfo`` and adds
    ``devectorize(obs)`` / ``vectorize(ocs)`` that proxy to the host. The agent
    writes ``observation_space.devectorize(obs)`` exactly as it would at eval.
    """

    def __init__(self, spec: dict[str, Any], client: "BlackboxEnv") -> None:
        super().__init__(spec)
        self._client = client

    def devectorize(self, obs: Any) -> Any:
        """Return an object-centric view of *obs* as a remote handle."""
        return self._client.devectorize(obs)

    def vectorize(self, state: Any) -> np.ndarray:
        """Return the flat observation vector for an object-centric state."""
        return self._client.vectorize(state)


class _ObjectCentricObservationSpace:
    """Client-side view of a variable-count env's ObjectCentricStateSpace.

    The observation is already an object-centric state (reconstructed locally from the
    wire), so this space has no fixed shape/vector: it exposes the domain ``types`` and
    ``type_features`` the program needs to enumerate objects, matching the eval-time
    ``observation_space.types``. There is no ``devectorize`` -- the state is not a
    vector.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self._type_by_name, self._type_features = _build_local_types(spec["types"])

    @property
    def types(self) -> set[_Type]:
        """The domain object types (matches the eval-time observation_space.types)."""
        return set(self._type_features)

    @property
    def type_features(self) -> dict[_Type, list[str]]:
        """Feature names for each type."""
        return {t: list(f) for t, f in self._type_features.items()}

    def get_type(self, name: str) -> _Type:
        """The domain type with the given name (e.g. ``"rectangle"``)."""
        return self._type_by_name[name]


class BlackboxEnv:
    """A live environment instance, accessed over the wire."""

    def __init__(self, meta: dict[str, Any], sandbox_root: Any = None) -> None:
        obs_spec = meta["observation_space"]
        self._strict = bool(meta.get("strict", False))
        # A variable-count env sends object-centric states, reconstructed locally; a
        # fixed-count env sends Box vectors as before.
        self._object_centric = obs_spec.get("type") == "ObjectCentric"
        if self._object_centric:
            self.observation_space: Any = _ObjectCentricObservationSpace(obs_spec)
        elif self._strict:
            # Strict blackbox exposes only generic array metadata. In particular,
            # do not attach the host-backed devectorize/vectorize helpers that make
            # the legacy blackbox convenient but confound the isolation ablation.
            self.observation_space = SpaceInfo(obs_spec)
        else:
            self.observation_space = _BlackboxObservationSpace(obs_spec, self)
        self.action_space = SpaceInfo(meta["action_space"])
        self.max_steps: int | None = meta["max_steps"]
        # How make_primitives rebuilds the eval-time primitives dict (see
        # robocode.primitives.blackbox_primitive_manifest). Empty when the
        # run configures no primitives.
        self._primitive_manifest: list[dict[str, Any]] = meta.get("primitives", [])
        # Where render_policy looks for approach.py and make_primitives imports
        # generic primitive sources; the sandbox dir in real runs (set by
        # make_env), the current dir for ad-hoc construction.
        self._sandbox_root = (
            Path(sandbox_root) if sandbox_root is not None else Path.cwd()
        )
        self._token: str = meta["token"]
        self._sock = socket.create_connection((meta["host"], meta["port"]))
        self._file = self._sock.makefile("rwb")

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload["token"] = self._token
        self._file.write(json.dumps(payload).encode("utf-8") + b"\n")
        self._file.flush()
        line = self._file.readline()
        if not line:
            raise RuntimeError("Connection to the environment server was closed")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"Environment server error: {response['error']}")
        return _decode(response)

    def _decode_ref(self, obj: Any) -> Any:
        """Decode a remote-command result, mapping handles to _RemoteHandle.

        ``_request`` already ran ``_decode`` over the response (so ndarrays are
        arrays), but it leaves ``{"__handle__": id}`` dicts intact since it does
        not know the handle tag. Here we turn those into ``_RemoteHandle``
        objects and recurse through the remaining containers.
        """
        if isinstance(obj, dict):
            if _HANDLE_TAG in obj:
                return _RemoteHandle(self, obj[_HANDLE_TAG])
            if _SET_TAG in obj:
                return {self._decode_ref(value) for value in obj[_SET_TAG]}
            return {key: self._decode_ref(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [self._decode_ref(value) for value in obj]
        return obj

    def devectorize(self, obs: Any) -> _RemoteHandle:
        """Return an object-centric view of *obs* (a remote ObjectCentricState).

        Proxies ``observation_space.devectorize`` to the host. The returned
        handle exposes the public ObjectCentricState API (``get_object_names``,
        ``get_object_from_name``, ``get_objects``, ``get``, ``set``, ``copy``,
        ...) over the wire. Pass it straight to the CRV planners from
        ``make_primitives``.
        """
        response = self._request(
            {"cmd": "devectorize", "obs": _encode(np.asarray(obs))}
        )
        return self._decode_ref(response["result"])

    def vectorize(self, state: Any) -> np.ndarray:
        """Return the flat observation vector for an object-centric state handle."""
        response = self._request({"cmd": "vectorize", "state": _encode_ref(state)})
        return self._decode_ref(response["result"])

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment; returns (obs, info)."""
        response = self._request({"cmd": "reset", "seed": seed, "options": options})
        return response["obs"], response["info"]

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Step the environment; returns (obs, reward, terminated, truncated, info)."""
        action = np.asarray(action, dtype=self.action_space.dtype)
        response = self._request({"cmd": "step", "action": _encode(action)})
        return (
            response["obs"],
            response["reward"],
            response["terminated"],
            response["truncated"],
            response["info"],
        )

    def get_state(self) -> Any:
        """Return a snapshot of the full environment state.

        A Box vector for a fixed-count env; a local ObjectCentricState for a
        variable-count env (reconstructed by ``_decode``).
        """
        return self._request({"cmd": "get_state"})["state"]

    def _encode_state(self, state: Any) -> Any:
        """Encode a state for the wire: an object-centric state or a Box vector."""
        if isinstance(state, _ObjectCentricState):
            return _encode(state)
        return _encode(np.asarray(state))

    def render_state(
        self,
        seed: int = 42,
        state: Any = None,
        label: str = "",
        object_count: int | None = None,
    ) -> str:
        """Render a state on the host; returns a PNG path inside the sandbox.

        Either pass ``seed`` to render the initial state after a reset (with
        ``object_count`` to pin a variable-count env's object count), or ``state`` (a
        flat list of floats, as from ``get_state().tolist()``) to render an arbitrary
        state. The path is relative to the sandbox dir.
        """
        if isinstance(state, _ObjectCentricState):
            state = _encode(state)  # tagged object-centric payload, decoded host-side
        elif isinstance(state, np.ndarray):
            state = state.tolist()
        return self._request(
            {
                "cmd": "render_state",
                "seed": seed,
                "state": state,
                "label": label,
                "object_count": object_count,
            }
        )["path"]

    def render_policy(
        self,
        seed: int = 42,
        max_steps: int = 1000,
        max_frames: int = 100,
        approach_path: Any = None,
        object_count: int | None = None,
    ) -> list[str]:
        """Run an episode of approach.py here and render the visited states.

        The policy runs in this process: only ``get_action`` (which needs the
        observation alone) executes locally, while each visited state is
        rendered on the host via ``render_state``. No approach code runs on the
        host, so a black-box agent cannot reach the env source through rendering.
        ``object_count`` pins a variable-count env's object count on the rollout reset.
        Returns the PNG paths (relative to the sandbox dir).
        """
        path = (
            Path(approach_path)
            if approach_path is not None
            else self._sandbox_root / "approach.py"
        )
        approach = _load_generated_approach(
            path, self.action_space, self.observation_space, self.make_primitives()
        )
        options = {"object_count": object_count} if object_count is not None else None
        obs, info = self.reset(seed=seed, options=options)
        approach.reset(obs, info)
        # Strict mode deliberately withholds raw state snapshots. Its observations
        # are nevertheless renderable, so use them to visualize a policy without
        # opening the get_state channel to agent scripts.
        states = [obs if self._strict else self.get_state()]
        for _ in range(max_steps):
            obs, reward, terminated, truncated, info = self.step(
                approach.get_action(obs)
            )
            if hasattr(approach, "update"):
                approach.update(obs, reward, terminated or truncated, info)
            states.append(obs if self._strict else self.get_state())
            if terminated or truncated:
                break
        return [
            self.render_state(state=state, label=f"policy_seed{seed}_{i:04d}")
            for i, state in enumerate(states[:max_frames])
        ]

    def set_state(self, state: Any) -> None:
        """Restore a state snapshot previously returned by get_state()."""
        self._request({"cmd": "set_state", "state": self._encode_state(state)})

    def check_action_collision(self, state: Any, action: Any) -> bool:
        """Return True if taking *action* in *state* causes a collision.

        Runs the env-dependent collision primitive on the host (the sandbox
        lacks the env source), against this connection's env. Mirrors the
        eval-time ``primitives['check_action_collision']`` callable, so test
        scripts that get it from ``make_primitives`` call it the same way.
        """
        response = self._request(
            {
                "cmd": "check_action_collision",
                "state": self._encode_state(state),
                "action": _encode(np.asarray(action, dtype=self.action_space.dtype)),
            }
        )
        return response["collision"]

    def make_primitives(self) -> dict[str, Any]:
        """Build the eval-time primitives dict for this black-box env.

        Black-box counterpart of ``robocode.primitives.build_primitives``:
        env-dependent primitives proxy to the host, while generic ones are
        imported from their copies under ``primitives/`` in the sandbox. Use
        it in test scripts so they exercise exactly the primitives the harness
        passes to ``GeneratedApproach`` at evaluation time::

            from env_client import make_env

            env = make_env()
            primitives = env.make_primitives()
        """
        sandbox_dir = str(self._sandbox_root.resolve())
        if sandbox_dir not in sys.path:
            sys.path.insert(0, sandbox_dir)
        primitives: dict[str, Any] = {}
        for spec in self._primitive_manifest:
            if spec["kind"] == "host_proxy":
                primitives[spec["name"]] = getattr(self, spec["name"])
            elif spec["kind"] == "remote_module":
                # The module source is withheld from the sandbox; reach it on
                # the host via a remote-module proxy (e.g. crv_motion_planning).
                primitives[spec["name"]] = _RemoteModule(self, spec["module"])
            else:
                module = importlib.import_module(f"primitives.{spec['module']}")
                primitives[spec["name"]] = (
                    module if spec["attr"] is None else getattr(module, spec["attr"])
                )
        return primitives

    def close(self) -> None:
        """Close the connection (and the server-side environment)."""
        try:
            self._file.write(
                json.dumps({"cmd": "close", "token": self._token}).encode("utf-8")
                + b"\n"
            )
            self._file.flush()
        finally:
            # makefile() wraps a dup of the socket; close it too so the buffered
            # file object does not leak (ResourceWarning) when close() runs.
            self._file.close()
            self._sock.close()

    def __enter__(self) -> "BlackboxEnv":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _load_generated_class(path: Path) -> Any:
    """Exec ``approach.py`` and return its ``GeneratedApproach`` class.

    Mirrors ``robocode.utils.episode.load_generated_approach``; duplicated here
    (like the codec above) because this module must stay importable with only
    the standard library and numpy, since it is copied standalone into the
    sandbox. Used only by ``render_policy`` and ``BatchEnv.evaluate_approach``.
    """
    sandbox_dir = str(path.resolve().parent)
    added = sandbox_dir not in sys.path
    if added:
        sys.path.insert(0, sandbox_dir)
    try:
        namespace: dict[str, Any] = {"__file__": str(path)}
        exec(  # pylint: disable=exec-used
            compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace
        )
    finally:
        if added:
            sys.path.remove(sandbox_dir)
    return namespace["GeneratedApproach"]


def _load_generated_approach(
    path: Path, action_space: Any, observation_space: Any, primitives: dict[str, Any]
) -> Any:
    """Exec ``approach.py`` and instantiate its ``GeneratedApproach``."""
    return _load_generated_class(path)(
        action_space, observation_space, primitives=primitives
    )


# ---------------------------------------------------------------------------
# GPU batch environments
# ---------------------------------------------------------------------------

_B64_TAG = "__b64nd__"


def _b64_encode(array: Any) -> dict[str, Any]:
    """Encode a numeric array as base64 bytes (mirrors env_server.encode_b64_array)."""
    arr = np.ascontiguousarray(np.asarray(array))
    return {
        _B64_TAG: base64.b64encode(arr.tobytes()).decode("ascii"),
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
    }


def _b64_decode(obj: dict[str, Any]) -> np.ndarray:
    """Decode an array from the base64 format of the batch commands."""
    data = base64.b64decode(obj[_B64_TAG])
    arr = np.frombuffer(data, dtype=np.dtype(obj["dtype"]))
    return arr.reshape(tuple(obj["shape"])).copy()


class BatchEnv:
    """Many worlds of one task, simulated together on the host GPU.

    Make one with :func:`make_batch_env`. All arrays have one row per world:

    * ``reset(mask=None)`` gives the observation array, with shape
      ``(num_worlds, obs_dim)``.
    * ``step(actions)`` takes an array with shape ``(num_worlds, action_dim)`` and
      gives ``(obs, reward, terminated, truncated)``.
    * ``states(obs)`` gives one state for each world, of the same type as the
      observation of ``make_env()``.

    Worlds do not reset by themselves: a world continues after its goal or its
    horizon. ``reset()`` puts world ``i`` into start state ``i``, so a full reset
    always gives the same start states. ``reset(mask)`` puts each world in the mask
    into a random start state of the batch.
    """

    def __init__(self, env: BlackboxEnv, reply: dict[str, Any]) -> None:
        self._env = env
        self.num_worlds: int = int(reply["num_worlds"])
        self.obs_dim: int = int(reply["obs_dim"])
        self.action_dim: int = int(reply["action_dim"])
        self.horizon: int = int(reply["horizon"])
        self.object_count: int | None = reply["object_count"]
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self._layout: list[tuple[_Object, np.ndarray]] | None = None
        self._type_features: dict[_Type, list[str]] = {}
        layout = reply.get("layout")
        if layout is not None:
            type_by_name, self._type_features = _build_local_types(layout["types"])
            self._layout = [
                (
                    _Object(entry["name"], type_by_name[entry["type"]]),
                    np.asarray(entry["features"], dtype=np.int64),
                )
                for entry in layout["objects"]
            ]

    def reset(self, mask: Any = None) -> np.ndarray:
        """Reset all worlds (``mask=None``) or the worlds where *mask* is true."""
        request: dict[str, Any] = {"cmd": "batch_reset", "mask": None}
        if mask is not None:
            request["mask"] = _b64_encode(np.asarray(mask, dtype=bool))
        return _b64_decode(self._env._request(request)["obs"])

    def step(
        self, actions: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step all worlds; returns ``(obs, reward, terminated, truncated)``."""
        actions = np.asarray(actions, dtype=np.float32)
        reply = self._env._request(
            {"cmd": "batch_step", "action": _b64_encode(actions)}
        )
        return (
            _b64_decode(reply["obs"]),
            _b64_decode(reply["reward"]),
            _b64_decode(reply["terminated"]),
            _b64_decode(reply["truncated"]),
        )

    def default_action(self) -> np.ndarray:
        """The actions that hold the robot still, one row per world."""
        return _b64_decode(
            self._env._request({"cmd": "batch_default_action"})["action"]
        )

    def state(self, obs: np.ndarray, world: int) -> Any:
        """The state of one world, as ``make_env()`` gives it."""
        row = np.asarray(obs[world], dtype=np.float32)
        if self._layout is None:
            return row.copy()
        data = {obj: row[columns].copy() for obj, columns in self._layout}
        return _ObjectCentricState(
            data, {t: list(f) for t, f in self._type_features.items()}
        )

    def states(self, obs: np.ndarray) -> list[Any]:
        """The states of all worlds, as ``make_env()`` gives them."""
        return [self.state(obs, world) for world in range(self.num_worlds)]

    def evaluate_approach(
        self,
        approach_path: Any = None,
        max_steps: int | None = None,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Run ``approach.py`` in all worlds, one ``GeneratedApproach`` per world.

        Each world is one episode from a full reset. The policy calls run here, one
        world after the other at each step, as in the evaluation harness. Returns
        the solve rate and, for each world, ``solved``, ``num_steps``,
        ``policy_time_s`` (the time in ``reset``, ``get_action``, and ``update``),
        and ``error`` (the exception text if the policy raised, else None).
        """
        path = (
            Path(approach_path)
            if approach_path is not None
            else self._env._sandbox_root / "approach.py"
        )
        horizon = self.horizon if max_steps is None else int(max_steps)
        cls = _load_generated_class(path)
        primitives = self._env.make_primitives()
        info = {} if self.object_count is None else {"object_count": self.object_count}
        n = self.num_worlds
        policies: list[Any] = [None] * n
        policy_time = np.zeros(n)
        num_steps = np.zeros(n, dtype=np.int64)
        solved = np.zeros(n, dtype=bool)
        done = np.zeros(n, dtype=bool)
        errors: list[str | None] = [None] * n

        def call(world: int, fn: Any, *args: Any) -> Any:
            start = time.perf_counter()
            try:
                return fn(*args)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                errors[world] = f"{type(exc).__name__}: {exc}"
                done[world] = True
                return None
            finally:
                policy_time[world] += time.perf_counter() - start

        obs = self.reset()
        states = self.states(obs)
        for world in range(n):
            policy = call(
                world, cls, self.action_space, self.observation_space, primitives
            )
            policies[world] = policy
            if policy is not None:
                call(world, policy.reset, states[world], dict(info))
        hold = self.default_action()
        for t in range(horizon):
            if done.all():
                break
            actions = hold.copy()
            for world in np.flatnonzero(~done):
                action = call(world, policies[world].get_action, states[world])
                if action is not None:
                    actions[world] = np.asarray(action, dtype=np.float32)
            active = ~done
            obs, reward, terminated, _ = self.step(actions)
            states = self.states(obs)
            for world in np.flatnonzero(active):
                num_steps[world] += 1
                goal = bool(terminated[world])
                end = goal or num_steps[world] >= horizon
                if hasattr(policies[world], "update"):
                    call(
                        world,
                        policies[world].update,
                        states[world],
                        float(reward[world]),
                        end,
                        dict(info),
                    )
                if goal:
                    solved[world] = True
                if end:
                    done[world] = True
            if verbose and (t + 1) % 50 == 0:
                print(
                    f"step {t + 1}/{horizon}: {int(solved.sum())}/{n} solved, "
                    f"{int((~done).sum())} running",
                    flush=True,
                )
        return {
            "solve_rate": float(solved.mean()),
            "num_solved": int(solved.sum()),
            "num_worlds": n,
            "episodes": [
                {
                    "world": world,
                    "solved": bool(solved[world]),
                    "num_steps": int(num_steps[world]),
                    "policy_time_s": round(float(policy_time[world]), 4),
                    "error": errors[world],
                }
                for world in range(n)
            ],
        }

    def close(self) -> None:
        """Free the batch on the host GPU, and close the connection."""
        try:
            self._env._request({"cmd": "batch_close"})
        finally:
            self._env.close()

    def __enter__(self) -> "BatchEnv":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def make_batch_env(
    num_worlds: int,
    object_count: int | None = None,
    seed: int | None = None,
    horizon: int | None = None,
    metadata_path: Any = None,
) -> BatchEnv:
    """Make a batch of *num_worlds* worlds of the task on the host GPU.

    Args:
        num_worlds: Number of worlds (see ``batch_limits()`` for the maximum).
        object_count: The object count of all worlds, for a task with a variable
            number of objects. Default: the smallest count of the task.
        seed: Seed of the fixture poses and of the start states. All worlds of one
            batch have the same fixture poses; use different seeds for more layouts.
        horizon: Steps after which a world is truncated. Default: the evaluation
            step limit of the count.
    """
    path = Path(metadata_path) if metadata_path is not None else _METADATA_PATH
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not meta.get("batch"):
        raise RuntimeError("GPU batch environments are not enabled in this run")
    env = BlackboxEnv(meta, sandbox_root=path.parent)
    try:
        reply = env._request(
            {
                "cmd": "batch_make",
                "num_worlds": int(num_worlds),
                "object_count": object_count,
                "seed": seed,
                "horizon": horizon,
            }
        )
    except BaseException:
        env.close()
        raise
    return BatchEnv(env, reply)


def batch_limits(metadata_path: Any = None) -> dict[str, Any] | None:
    """The limits of the GPU batch environments, or None if they are not enabled."""
    path = Path(metadata_path) if metadata_path is not None else _METADATA_PATH
    return json.loads(path.read_text(encoding="utf-8")).get("batch")


def make_env(metadata_path: Any = None) -> BlackboxEnv:
    """Connect to the environment server; returns a fresh env instance.

    *metadata_path* defaults to ``env_spaces.json`` next to this module
    (the agent's sandbox copy); the MCP server passes an explicit path.
    """
    path = Path(metadata_path) if metadata_path is not None else _METADATA_PATH
    meta = json.loads(path.read_text(encoding="utf-8"))
    return BlackboxEnv(meta, sandbox_root=path.parent)

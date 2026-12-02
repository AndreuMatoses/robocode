"""Render one grid video per sandbox commit: one tile per policy file.

Run this after an agentic run, for example a run with several policies
(``approach.num_policies``):

    python experiments/render_policy_history.py outputs/<run> --seed 0

For each commit of ``<run>/sandbox`` that changes a policy file (``approach.py``,
or ``approach_1.py`` ... ``approach_K.py``), the script exports the tree to a
temporary folder, runs one episode of each policy file from the same start state
on the CPU environment of the run, and writes ``<out>/vNNN_<commit>.mp4``. The
tiles show the policy file, and at the end its result. ``<out>/summary.json``
lists the result of each policy at each commit.

The script reads the sandbox only through ``git archive``; it never changes it,
and it does not use the GPU, so it does not disturb a running agent.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from hydra.utils import instantiate
from numpy.typing import NDArray
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from robocode.environments.mujoco_gl import configure_gl_backend
from robocode.utils.approach_history import _export_snapshot
from robocode.utils.episode import (
    EpisodeTimeout,
    _PolicyClock,
    load_generated_approach,
    reset_for_episode,
)

logger = logging.getLogger("render_policy_history")

_SEP = "\x1f"


def _commits(sandbox: Path) -> list[tuple[str, str]]:
    """(hash, subject) of every commit of the sandbox, oldest first."""
    out = subprocess.run(
        ["git", "log", "--reverse", f"--format=%H{_SEP}%s"],
        cwd=str(sandbox),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    commits: list[tuple[str, str]] = []
    for line in out.splitlines():
        if line:
            commit, subject = line.split(_SEP, 1)
            commits.append((commit, subject))
    return commits


def _python_tree(sandbox: Path, commit: str) -> dict[str, str]:
    """{path: blob hash} of the Python files of a commit (policies and helpers)."""
    out = subprocess.run(
        ["git", "ls-tree", "-r", commit],
        cwd=str(sandbox),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tree: dict[str, str] = {}
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        if path.endswith(".py"):
            tree[path] = meta.split()[2]
    return tree


def _policy_files(tree: dict[str, str], num_policies: int) -> list[str]:
    if num_policies > 1:
        names = [f"approach_{i}.py" for i in range(1, num_policies + 1)]
    else:
        names = ["approach.py"]
    return [name for name in names if name in tree]


def _label(frame: NDArray[np.uint8], text: str) -> NDArray[np.uint8]:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 18], fill=(0, 0, 0))
    draw.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(image)


def _run_episode(
    env: Any,
    path: Path,
    *,
    strict: bool,
    seed: int,
    count: int | None,
    max_steps: int,
    timeout: float,
    frame_every: int,
    scale: int,
) -> tuple[list[NDArray[np.uint8]], dict[str, Any]]:
    """One episode of the policy in *path*; return its frames and its result."""
    frames: list[NDArray[np.uint8]] = []

    def capture() -> None:
        frame = np.asarray(env.render())
        frames.append(frame[::scale, ::scale].copy())

    clock = _PolicyClock(timeout)
    result: dict[str, Any] = {"solved": False, "num_steps": 0, "total_reward": 0.0}
    try:
        policy = load_generated_approach(
            path, env.action_space, env.observation_space, {}, strict_imports=strict
        )
        state, info = reset_for_episode(env, seed, count)
        capture()
        with clock.charge():
            policy.reset(state, info)
        for step in range(max_steps):
            with clock.charge():
                action = policy.get_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            result["num_steps"] = step + 1
            result["total_reward"] += float(reward)
            if hasattr(policy, "update"):
                with clock.charge():
                    policy.update(state, float(reward), terminated or truncated, info)
            if (step + 1) % frame_every == 0 or terminated or truncated:
                capture()
            if terminated:
                result["solved"] = True
            if terminated or truncated:
                break
    except EpisodeTimeout:
        result["error"] = "policy time budget spent"
    except Exception as exc:  # pylint: disable=broad-exception-caught
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["policy_time_s"] = round(clock.used, 3)
    if not frames:
        state, _ = reset_for_episode(env, seed, count)
        capture()
    return frames, result


def _grid_video(
    tiles: list[tuple[str, list[NDArray[np.uint8]], dict[str, Any]]],
    out: Path,
    fps: int,
    crf: int = 26,
) -> None:
    """Write the tiles side by side; a short tile holds its last frame."""
    length = max(len(frames) for _, frames, _ in tiles)
    writer = imageio.get_writer(
        out,
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=2,
        ffmpeg_params=["-crf", str(crf), "-preset", "slow"],
    )
    try:
        for i in range(length):
            row = []
            for name, frames, result in tiles:
                frame = frames[min(i, len(frames) - 1)]
                if i >= len(frames) - 1:
                    status = "solved" if result["solved"] else "not solved"
                    if "error" in result:
                        status = "error"
                    text = f"{name}: {status}, {result['num_steps']} steps"
                else:
                    text = name
                row.append(_label(frame, text))
            writer.append_data(np.concatenate(row, axis=1))
    finally:
        writer.close()


def main() -> None:
    """Parse the arguments and render the history of one run."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0, help="reset seed of the episode")
    parser.add_argument(
        "--count", type=int, default=None, help="object count (variable-count envs)"
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=60.0, help="policy seconds")
    parser.add_argument("--frame-every", type=int, default=4)
    parser.add_argument("--scale", type=int, default=2, help="keep every n-th pixel")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--crf", type=int, default=26, help="H.264 quality (lower = better)"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    run_dir: Path = args.run_dir
    sandbox = run_dir / "sandbox"
    config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    num_policies = int(config.approach.get("num_policies", 1))
    strict = bool(config.approach.get("blackbox_strict", False))
    out_dir: Path = args.out or run_dir / "policy_history"
    out_dir.mkdir(parents=True, exist_ok=True)

    configure_gl_backend()
    env = instantiate(config.environment)
    count = args.count
    if count is None and hasattr(env, "design_counts"):
        count = int(env.design_counts[0])
    if args.max_steps is not None:
        max_steps = args.max_steps
    elif count is not None and hasattr(env, "max_steps_for_count"):
        max_steps = int(env.max_steps_for_count(count))
    else:
        max_steps = int(config.max_steps)

    summary: list[dict[str, Any]] = []
    previous: dict[str, str] | None = None
    version = 0
    for commit, subject in _commits(sandbox):
        tree = _python_tree(sandbox, commit)
        names = _policy_files(tree, num_policies)
        if not names or tree == previous:
            continue
        previous = tree
        start = time.monotonic()
        tiles = []
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp) / "sandbox"
            _export_snapshot(sandbox, commit, export)
            for name in names:
                frames, result = _run_episode(
                    env,
                    export / name,
                    strict=strict,
                    seed=args.seed,
                    count=count,
                    max_steps=max_steps,
                    timeout=args.timeout,
                    frame_every=args.frame_every,
                    scale=args.scale,
                )
                tiles.append((name, frames, result))
        video = out_dir / f"v{version:03d}_{commit[:8]}.mp4"
        _grid_video(tiles, video, args.fps, args.crf)
        entry = {
            "version": version,
            "commit": commit,
            "message": subject,
            "video": video.name,
            "policies": {name: result for name, _, result in tiles},
        }
        summary.append(entry)
        logger.info(
            "v%03d %s (%.0f s): %s",
            version,
            commit[:8],
            time.monotonic() - start,
            ", ".join(
                f"{name}={'solved' if r['solved'] else 'no'}" for name, _, r in tiles
            ),
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        version += 1
    env.close()
    logger.info("Wrote %d videos to %s", version, out_dir)


if __name__ == "__main__":
    main()

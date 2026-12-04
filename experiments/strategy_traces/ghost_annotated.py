"""Annotated ghost video of several MuJoCo traces, with Filament or the classic renderer.

The traces must share one scene (scenario, instance seed, and object count). Each
trace gets a colour: its robot is tinted in that colour, and the frames of all traces
are drawn as one ghost image. The video has a title, a step counter, and a legend
with the label and the outcome of each trace (from its ``meta.json``).

    uv run python -m experiments.strategy_traces.ghost_annotated \\
        <trace dir> <trace dir> <trace dir> -o ghost.mp4 \\
        --labels "Pick-and-place" "Bin pouring" "Scoop" --title "One run, three policies"

Renderers:

* ``filament`` (default when MuJoCo 4 has it): the physically-based renderer of
  MuJoCo 4, with soft shadows. Each trace is rendered alone with its tinted robot;
  then, for each frame, the pixels where a trace differs from the per-pixel median of
  all traces are blended over that median, so each robot and each object that it
  moves is a translucent layer in its colour.
* ``classic``: the ghost frames of ``replay.ghost_frames`` (OpenGL), with the same
  annotations.

``--layout grid`` draws each trace in its own tile instead, in its natural colours,
with a header in its colour (label and outcome) and a title band above the tiles.

``--scene lab`` (default) uses the textured MimicLabs room.
"""

from __future__ import annotations

import argparse
import collections.abc
import json
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import typing_extensions
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from experiments.strategy_traces.entities import robot_env
from experiments.strategy_traces.replay import (
    ghost_frames,
    load_qpos,
    open_trace_env,
    replay_frames,
    set_qpos,
)

# MuJoCo 4's Filament module imports collections.abc.Buffer, new in Python 3.12, and
# checks render targets with isinstance. On 3.11 the typing_extensions ABC stands in.
if not hasattr(collections.abc, "Buffer"):
    typing_extensions.Buffer.register(np.ndarray)
    collections.abc.Buffer = typing_extensions.Buffer  # type: ignore[attr-defined]

# H.264 constant rate factor of the written videos: 26 keeps them small (a 3-tile
# grid of 800 steps is about 1 MiB) with no visible loss for these mostly static
# scenes. Lower is better quality; 10 is nearly lossless.
DEFAULT_CRF = 26


def write_compressed(
    frames: Iterable[NDArray[np.uint8]], path: Path, fps: int, crf: int
) -> None:
    """Write *frames* as an H.264 MP4 with the given constant rate factor."""
    part = path.with_name(path.name + ".part.mp4")
    writer = imageio.get_writer(
        part,
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=2,
        ffmpeg_params=["-crf", str(crf), "-preset", "slow"],
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    part.replace(path)


PALETTE = [
    "#e6550d",
    "#3182bd",
    "#31a354",
    "#756bb1",
    "#d6616b",
    "#636363",
    "#bcbd22",
    "#17becf",
    "#8c564b",
    "#e377c2",
    "#393b79",
    "#7f7f00",
]
_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _rgb(text: str) -> tuple[int, int, int]:
    value = text.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def _unit_rgb(text: str) -> tuple[float, float, float]:
    red, green, blue = _rgb(text)
    return (red / 255, green / 255, blue / 255)


def _font(path: str, size: int) -> Any:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


# ------------------------------------------------------------------ annotations


class Annotator:
    """Draws the title, the step counter, and the legend on each frame."""

    def __init__(
        self,
        title: str,
        labels: list[str],
        colours: list[str],
        metas: list[dict[str, Any]],
        width: int,
    ) -> None:
        self.title = title
        self.labels = labels
        self.colours = [_rgb(c) for c in colours]
        self.ends = [int(m["metrics"].get("num_steps", 0)) for m in metas]
        self.solved = [bool(m["metrics"].get("solved")) for m in metas]
        scale = width / 960
        self.size_title = max(14, int(26 * scale))
        self.size_text = max(11, int(18 * scale))
        self.pad = max(6, int(12 * scale))
        self.font_title = _font(_FONT_BOLD, self.size_title)
        self.font_text = _font(_FONT, self.size_text)
        self.font_bold = _font(_FONT_BOLD, self.size_text)
        self.total = max(self.ends) if self.ends else 0

    def _status(self, i: int, step: int) -> str:
        if step < self.ends[i]:
            return "running"
        if self.solved[i]:
            return f"solved at step {self.ends[i]}"
        return f"not solved ({self.ends[i]} steps)"

    def __call__(self, frame: NDArray[np.uint8], step: int) -> NDArray[np.uint8]:
        image = Image.fromarray(frame).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        pad, line = self.pad, self.size_text + self.pad // 2
        # Title (top left) and step counter (top right), on dark bands.
        if self.title:
            box = draw.textbbox((pad, pad), self.title, font=self.font_title)
            draw.rectangle(
                (
                    box[0] - pad // 2,
                    box[1] - pad // 2,
                    box[2] + pad // 2,
                    box[3] + pad // 2,
                ),
                fill=(0, 0, 0, 150),
            )
            draw.text((pad, pad), self.title, font=self.font_title, fill="white")
        counter = f"step {step} / {self.total}"
        box = draw.textbbox((0, 0), counter, font=self.font_text)
        x = image.width - (box[2] - box[0]) - pad
        draw.rectangle(
            (
                x - pad // 2,
                pad - pad // 2,
                image.width - pad // 2,
                pad + box[3] + pad // 2,
            ),
            fill=(0, 0, 0, 150),
        )
        draw.text((x, pad), counter, font=self.font_text, fill="white")
        # Legend (bottom left): colour swatch, label, status.
        rows = [
            (self.colours[i], self.labels[i], self._status(i, step))
            for i in range(len(self.labels))
        ]
        widths = [
            draw.textbbox((0, 0), f"{label}  {status}", font=self.font_text)[2]
            for _, label, status in rows
        ]
        height = line * len(rows) + pad
        top = image.height - height - pad
        draw.rectangle(
            (
                pad // 2,
                top - pad // 2,
                pad * 3 + self.size_text + max(widths),
                image.height - pad // 2,
            ),
            fill=(0, 0, 0, 150),
        )
        for k, (colour, label, status) in enumerate(rows):
            y = top + k * line
            draw.rectangle(
                (pad, y + 2, pad + self.size_text - 2, y + self.size_text), fill=colour
            )
            x = pad * 2 + self.size_text
            draw.text((x, y), label, font=self.font_bold, fill="white")
            x += draw.textbbox((0, 0), label + "  ", font=self.font_bold)[2]
            done = status.startswith("solved")
            fill = (140, 230, 140) if done else (235, 235, 235)
            draw.text((x, y), status, font=self.font_text, fill=fill)
        return np.asarray(Image.alpha_composite(image, overlay).convert("RGB"))


# -------------------------------------------------------------------- Filament


def _tinted_xml(xml: str, bodies: set[str], colour: str) -> str:
    """The scene XML with the geoms of *bodies* in *colour* (materials removed)."""
    red, green, blue = (c / 255 for c in _rgb(colour))
    root = ET.fromstring(xml)
    for body in root.iter("body"):
        if body.get("name") in bodies:
            for geom in body.findall("geom"):
                geom.set("rgba", f"{red:.3f} {green:.3f} {blue:.3f} 1")
                geom.attrib.pop("material", None)
    return ET.tostring(root, encoding="unicode")


def _robot_bodies(model: Any, emap: Any) -> set[str]:
    kinds = np.array([e.kind for e in emap.entities])[emap.geom_entity]
    return {
        model.body(model.geom_bodyid[g]).name
        for g in range(model.ngeom)
        if kinds[g] == "robot"
    }


def _capture_scene(directory: Path, scene: str | None) -> tuple[Any, Any, Any, str]:
    """Rebuild the scene of a trace; return (env, entity map, meta, scene XML)."""
    # pylint: disable=import-outside-toplevel
    from kinder.envs.dynamic3d import mujoco_utils

    captured: dict[str, str] = {}
    original = mujoco_utils.MujocoEnv._create_sim  # pylint: disable=protected-access

    def capture(self: Any, xml_string: str, **kwargs: Any) -> Any:
        captured["xml"] = xml_string
        return original(self, xml_string, **kwargs)

    # The TidyBot robot env does not keep its scene XML, which Filament needs; keep
    # the XML that the reset of the trace scene compiles.
    # pylint: disable=protected-access
    mujoco_utils.MujocoEnv._create_sim = capture  # type: ignore[method-assign]
    try:
        env, emap, meta = open_trace_env(directory, scene)
    finally:
        mujoco_utils.MujocoEnv._create_sim = original  # type: ignore[method-assign]
    # pylint: enable=protected-access
    return env, emap, meta, captured.get("xml", "")


def render_traces(
    directories: list[Path],
    renderer: str,
    tints: list[str] | None,
    width: int,
    height: int,
    scene: str | None,
    tmp: Path,
) -> list[Path]:
    """Render each trace alone into a video in *tmp*; return the video paths.

    All videos have the length of the longest trace: a trace that ended holds its
    last pose. With *tints*, the robot of trace i has the colour ``tints[i]``
    (Filament only).
    """
    # pylint: disable-next=import-outside-toplevel
    from kinder.envs.dynamic3d.sprout_render import SproutFilamentRenderer

    env, emap, meta, xml = _capture_scene(directories[0], scene)
    trajectories = [load_qpos(d) for d in directories]
    length = max(len(t) for t in trajectories)
    parts = []
    try:
        renv = robot_env(env)
        data = renv.sim.data.mj_data
        bodies = _robot_bodies(renv.sim.model.mj_model, emap)
        camera = meta["camera"]
        for i, trajectory in enumerate(trajectories):
            part = tmp / f"trace{i}.mp4"
            writer = imageio.get_writer(part, fps=10, codec="libx264", quality=9)
            try:
                if renderer == "filament":
                    set_qpos(renv, trajectory[0])
                    base = data.qpos[:2]
                    scene_xml = (
                        _tinted_xml(xml, bodies, tints[i]) if tints is not None else xml
                    )
                    filament = SproutFilamentRenderer(
                        scene_xml, light_target=(float(base[0]), float(base[1]), 0.0)
                    )
                    name = camera if isinstance(camera, str) else None
                    for step in range(length):
                        set_qpos(renv, trajectory[min(step, len(trajectory) - 1)])
                        writer.append_data(filament.render(data, name, width, height))
                    filament.close()
                else:
                    held = [
                        trajectory[min(s, len(trajectory) - 1)] for s in range(length)
                    ]
                    for frame in replay_frames(env, held, width, height, camera):
                        writer.append_data(frame)
            finally:
                writer.close()
            parts.append(part)
    finally:
        env.close()
    return parts


def ghost_blend(parts: list[Path], alpha: float) -> Iterator[NDArray[np.uint8]]:
    """Blend, over the per-pixel median, the pixels where a trace differs from it."""
    readers = [imageio.get_reader(p) for p in parts]
    try:
        for frames in zip(*readers):
            stack = np.stack(frames).astype(np.float32)
            median = np.median(stack, axis=0)
            out = median.copy()
            for image in stack:
                differs = np.abs(image - median).mean(axis=-1, keepdims=True) > 12
                out = np.where(differs, (1 - alpha) * out + alpha * image, out)
            yield np.clip(out, 0, 255).astype(np.uint8)
    finally:
        for reader in readers:
            reader.close()


class GridAnnotator:
    """Composes the tiles into a grid: a coloured header per tile, a title band."""

    def __init__(
        self,
        title: str,
        labels: list[str],
        colours: list[str],
        metas: list[dict[str, Any]],
        tile_width: int,
    ) -> None:
        self.status = Annotator("", labels, colours, metas, tile_width)
        self.title = title
        self.labels = labels
        self.colours = [_rgb(c) for c in colours]
        count = len(labels)
        self.cols = count if count <= 3 else (2 if count == 4 else 3)
        self.rows = -(-count // self.cols)
        scale = tile_width / 640
        self.size = max(12, int(18 * scale))
        self.band = self.size + max(10, int(14 * scale))
        self.font = _font(_FONT, self.size)
        self.font_bold = _font(_FONT_BOLD, self.size)
        self.font_title = _font(_FONT_BOLD, max(14, int(24 * scale)))
        self.title_band = max(30, int(40 * scale))

    def __call__(self, tiles: list[NDArray[np.uint8]], step: int) -> NDArray[np.uint8]:
        height, width = tiles[0].shape[:2]
        tile_h = height + self.band
        canvas = Image.new(
            "RGB",
            (width * self.cols, self.title_band + tile_h * self.rows),
            (20, 20, 20),
        )
        draw = ImageDraw.Draw(canvas)
        pad = self.band // 4
        draw.text((pad * 2, pad), self.title, font=self.font_title, fill="white")
        counter = f"step {step} / {self.status.total}"
        box = draw.textbbox((0, 0), counter, font=self.font)
        draw.text(
            (canvas.width - box[2] - pad * 2, pad + 4),
            counter,
            font=self.font,
            fill="white",
        )
        for i, tile in enumerate(tiles):
            x = (i % self.cols) * width
            y = self.title_band + (i // self.cols) * tile_h
            draw.rectangle(
                (x, y, x + width - 1, y + self.band - 1), fill=self.colours[i]
            )
            draw.text(
                (x + pad * 2, y + pad),
                self.labels[i],
                font=self.font_bold,
                fill="white",
            )
            status = self.status._status(i, step)  # pylint: disable=protected-access
            box = draw.textbbox((0, 0), status, font=self.font)
            draw.text(
                (x + width - box[2] - pad * 2, y + pad),
                status,
                font=self.font,
                fill="white",
            )
            canvas.paste(Image.fromarray(tile), (x, y + self.band))
        return np.asarray(canvas)


def grid_frames(
    parts: list[Path], annotate: GridAnnotator, stride: int
) -> Iterator[NDArray[np.uint8]]:
    """The annotated grid of the trace videos, keeping every *stride*-th step."""
    readers = [imageio.get_reader(p) for p in parts]
    try:
        for step, tiles in enumerate(zip(*readers)):
            if step % stride == 0:
                yield annotate(list(tiles), step)
    finally:
        for reader in readers:
            reader.close()


# ------------------------------------------------------------------------ main


def _annotated(
    frames: Iterable[NDArray[np.uint8]], annotate: Annotator, stride: int
) -> Iterator[NDArray[np.uint8]]:
    for step, frame in enumerate(frames):
        if step % stride == 0:
            yield annotate(frame, step)


def main() -> None:
    """Parse the arguments and write the video."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("traces", type=Path, nargs="+", help="trace directories")
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--labels", nargs="*", default=[], help="one per trace")
    parser.add_argument("--colours", nargs="*", default=[], help="hex, one per trace")
    parser.add_argument("--title", default="")
    parser.add_argument("--layout", choices=["ghost", "grid"], default="ghost")
    parser.add_argument("--renderer", choices=["filament", "classic"], default=None)
    parser.add_argument("--scene", choices=["plain", "lab"], default="lab")
    parser.add_argument("--alpha", type=float, default=0.6, help="Filament ghost blend")
    parser.add_argument("--speed", type=int, default=2, help="keep every n-th step")
    parser.add_argument(
        "--crf", type=int, default=DEFAULT_CRF, help="H.264 quality (lower = better)"
    )
    parser.add_argument("--width", type=int, default=960, help="ghost video width")
    parser.add_argument("--height", type=int, default=720, help="ghost video height")
    parser.add_argument("--tile-width", type=int, default=640, help="grid tile width")
    parser.add_argument("--tile-height", type=int, default=480, help="grid tile height")
    args = parser.parse_args()

    # pylint: disable-next=import-outside-toplevel
    from kinder.envs.dynamic3d.sprout_render import filament_available

    renderer = args.renderer or ("filament" if filament_available() else "classic")
    metas = [json.loads((d / "meta.json").read_text()) for d in args.traces]
    if any(m["signature"] != metas[0]["signature"] for m in metas[1:]):
        raise SystemExit("The traces are not of one scene")
    colours = args.colours or PALETTE[: len(args.traces)]
    labels = args.labels or [m["run_id"] for m in metas]
    if len(colours) != len(args.traces) or len(labels) != len(args.traces):
        raise SystemExit("Give one colour and one label for each trace")
    scene = None if args.scene == "plain" else args.scene
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if args.layout == "grid":
            parts = render_traces(
                args.traces,
                renderer,
                None,
                args.tile_width,
                args.tile_height,
                scene,
                Path(tmp),
            )
            grid = GridAnnotator(args.title, labels, colours, metas, args.tile_width)
            write_compressed(
                grid_frames(parts, grid, args.speed), args.out, 10, args.crf
            )
        else:
            if renderer == "filament":
                parts = render_traces(
                    args.traces,
                    renderer,
                    colours,
                    args.width,
                    args.height,
                    scene,
                    Path(tmp),
                )
                frames: Iterable[NDArray[np.uint8]] = ghost_blend(parts, args.alpha)
            else:
                env, emap, meta = open_trace_env(args.traces[0], scene)
                frames = ghost_frames(
                    env,
                    emap,
                    [load_qpos(d) for d in args.traces],
                    [_unit_rgb(colour) for colour in colours],
                    args.width,
                    args.height,
                    meta["camera"],
                    robot_only=False,
                    equal=True,
                )
            annotate = Annotator(args.title, labels, colours, metas, args.width)
            write_compressed(
                _annotated(frames, annotate, args.speed), args.out, 10, args.crf
            )
    print(f"{renderer} {args.layout} video -> {args.out}")


if __name__ == "__main__":
    main()

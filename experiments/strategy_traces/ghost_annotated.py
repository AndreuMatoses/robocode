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
    set_qpos,
    write_video,
)

# MuJoCo 4's Filament module imports collections.abc.Buffer, new in Python 3.12, and
# checks render targets with isinstance. On 3.11 the typing_extensions ABC stands in.
if not hasattr(collections.abc, "Buffer"):
    typing_extensions.Buffer.register(np.ndarray)
    collections.abc.Buffer = typing_extensions.Buffer  # type: ignore[attr-defined]

PALETTE = ["#e6550d", "#3182bd", "#31a354", "#756bb1", "#d6616b", "#636363"]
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


def filament_frames(
    directories: list[Path],
    colours: list[str],
    width: int,
    height: int,
    scene: str | None,
    alpha: float,
) -> Iterator[NDArray[np.uint8]]:
    """Ghost frames of the traces, rendered with Filament (see the module doc)."""
    # pylint: disable=import-outside-toplevel
    from kinder.envs.dynamic3d import mujoco_utils
    from kinder.envs.dynamic3d.sprout_render import SproutFilamentRenderer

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
        env, emap, meta = open_trace_env(directories[0], scene)
    finally:
        mujoco_utils.MujocoEnv._create_sim = original  # type: ignore[method-assign]
    # pylint: enable=protected-access
    trajectories = [load_qpos(d) for d in directories]
    length = max(len(t) for t in trajectories)
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        try:
            renv = robot_env(env)
            data = renv.sim.data.mj_data
            bodies = _robot_bodies(renv.sim.model.mj_model, emap)
            camera = meta["camera"] if isinstance(meta["camera"], str) else None
            for i, trajectory in enumerate(trajectories):
                set_qpos(renv, trajectory[0])
                base = data.qpos[:2]
                renderer = SproutFilamentRenderer(
                    _tinted_xml(captured["xml"], bodies, colours[i]),
                    light_target=(float(base[0]), float(base[1]), 0.0),
                )
                part = Path(tmp) / f"trace{i}.mp4"
                writer = imageio.get_writer(part, fps=10, codec="libx264", quality=9)
                try:
                    for step in range(length):
                        set_qpos(renv, trajectory[min(step, len(trajectory) - 1)])
                        writer.append_data(renderer.render(data, camera, width, height))
                finally:
                    writer.close()
                renderer.close()
                parts.append(part)
        finally:
            env.close()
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
    parser.add_argument("--renderer", choices=["filament", "classic"], default=None)
    parser.add_argument("--scene", choices=["plain", "lab"], default="lab")
    parser.add_argument("--alpha", type=float, default=0.6, help="Filament ghost blend")
    parser.add_argument("--speed", type=int, default=2, help="keep every n-th step")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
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
    if renderer == "filament":
        frames: Iterable[NDArray[np.uint8]] = filament_frames(
            args.traces, colours, args.width, args.height, scene, args.alpha
        )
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_video(_annotated(frames, annotate, args.speed), args.out, 10)
    print(f"{renderer} ghost video -> {args.out}")


if __name__ == "__main__":
    main()

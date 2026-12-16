"""A MuJoCo scene as an MJCF file, for the engines that load one (Newton, Genesis).

Neutral module: the engine backends under `physai.sim` must not import each other,
and both read the same export. It imports the `mujoco` library (the scene is a
MuJoCo spec) but no backend.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np


_SOLREF = (0.02, 1.0)
_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)


def _full_contact_params(xml: str) -> str:
    """The MJCF with every `solref` and `solimp` written out in full.

    MuJoCo's spec writes only the leading numbers that differ from the default
    (`solref="0.004"`, `solimp="0.99 0.999"`) and reads the rest as the default.
    Another parser need not: Newton's reads the missing ones as zero, a contact with no damping and
    an impedance with no width, which lets a held object creep out of the fingers.
    """

    def fill(defaults):
        def expand(match: re.Match) -> str:
            given = match.group(2).split()
            rest = [f"{value:g}" for value in defaults[len(given) :]]
            return f'{match.group(1)}="{" ".join(given + rest)}"'

        return expand

    xml = re.sub(r'(solref)="([^"]*)"', fill(_SOLREF), xml)
    return re.sub(r'(solimp)="([^"]*)"', fill(_SOLIMP), xml)


def _style_geoms(xml: str, styles: dict[str, dict]) -> str:
    """The MJCF with the attributes in `styles[name]` set on the geom of that name."""
    lines = []
    for line in xml.splitlines():
        match = re.search(r'<geom name="([^"]*)"', line)
        for key, value in styles.get(match.group(1) if match else "", {}).items():
            text = (
                " ".join(f"{v:g}" for v in value) if isinstance(value, list) else value
            )
            line = re.sub(rf' {key}="[^"]*"', "", line)
            line = line.replace("<geom ", f'<geom {key}="{text}" ', 1)
        lines.append(line)
    return chr(10).join(lines)


@contextmanager
def scene_mjcf(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    robot_dir: Path,
    geom_styles: dict[str, dict] | None = None,
) -> Iterator[str]:
    """The scene as an MJCF file beside the robot's meshes, for another engine's MJCF parser.

    Mesh paths in the MJCF are relative to the robot's own directory, so the
    file goes there, under a per-process name (sharded evaluations run several
    processes against the same assets) and is removed after the load. The
    compiled `model`'s actuator force limits are copied onto the spec first:
    envs set them after compiling (a servo's torque cap), and the spec alone
    would export the model as shipped.
    """
    for index, actuator in enumerate(spec.actuators):
        actuator.forcerange = model.actuator_forcerange[index]
        actuator.forcelimited = int(model.actuator_forcelimited[index])
    path = Path(robot_dir) / f"_scene_{os.getpid()}.xml"
    xml = _style_geoms(_full_contact_params(spec.to_xml()), geom_styles or {})
    path.write_text(xml, encoding="utf-8")
    try:
        yield str(path)
    finally:
        path.unlink(missing_ok=True)


@contextmanager
def drawable_scene_mjcf(
    spec: mujoco.MjSpec, model: mujoco.MjModel, robot_dir: Path
) -> Iterator[str]:
    """The scene as an MJCF file that another engine draws the way MuJoCo does.

    A renderer needs the scene only to draw it, and what Newton's and Genesis' MJCF parsers
    load differs from MuJoCo's drawing in two ways, both fixed on a reloaded copy of the exported scene (the
    robot's own files and the env's spec stay as they are):

    - MuJoCo does not draw geoms of group 3 and above, the convention for the collision-only
      copies of a robot's meshes and for contact pads. A parser that draws colliders (Newton
      needs to, for the table, cube and target, which are plain geoms) would show them. They
      are dropped.
    - MuJoCo multiplies a material's rgba by its texture; the parser reads only the rgba, so a
      textured material (the ViperX's black `interbotix_black`, rgba white) comes out white.
      Each 2d texture is replaced by its mean colour in the material's rgba.
    """
    with scene_mjcf(spec, model, robot_dir) as exported:
        drawable = mujoco.MjSpec.from_file(exported)
    rgb = mujoco.mjtTextureRole.mjTEXROLE_RGB
    for material in drawable.materials:
        name = material.textures[rgb]
        texture = (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, name) if name else -1
        )
        if texture < 0 or model.tex_type[texture] != mujoco.mjtTexture.mjTEXTURE_2D:
            continue
        pixels = model.tex_width[texture] * model.tex_height[texture]
        channels = model.tex_nchannel[texture]
        start = model.tex_adr[texture]
        colours = model.tex_data[start : start + pixels * channels]
        mean = colours.reshape(pixels, channels)[:, :3].mean(axis=0) / 255.0
        material.rgba = np.append(
            np.asarray(material.rgba)[:3] * mean, material.rgba[3]
        )
        textures = list(material.textures)
        textures[rgb] = ""
        material.textures = textures
    for geom in [g for g in drawable.geoms if g.group >= 3]:
        drawable.delete(geom)
    drawable.compile()
    path = Path(robot_dir) / f"_drawable_{os.getpid()}.xml"
    path.write_text(drawable.to_xml(), encoding="utf-8")
    try:
        yield str(path)
    finally:
        path.unlink(missing_ok=True)

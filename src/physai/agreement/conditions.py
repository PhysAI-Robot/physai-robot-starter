"""The named conditions of the report, and exactly what each one sets.

Three conditions are reported side by side (docs/DECISIONS.md, J):

- `engine_defaults`: what each engine does without the framework's matching, as far as the
  repository can still set it.
- `matched_by_model`: the repository defaults, values read from the shared description, nothing fitted.
- `calibrated`: parameters fitted to a physical probe. Reserved: nothing is fitted yet, so no run exists.

A condition changes nothing but the settings it names. It never changes a setting to make a number agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import load_manifest
from ..config.compat import with_overrides

# MuJoCo's own timestep (mujoco.MjOption's default), which Newton and Genesis follow in this repository.
MUJOCO_DEFAULT_TIMESTEP = 0.002
# What PhysX steps at when nothing sets it.
PHYSX_DEFAULT_HZ = 60.0
# Robots whose Isaac Sim env has the `apply_mjcf_collision` switch. The ViperX 300 S needs none: its base collides
# in the MJCF as well, so the importer's collider is the MJCF's.
MJCF_COLLISION_ROBOTS = ("so101",)


@dataclass(frozen=True)
class Condition:
    name: str
    title: str
    runnable: bool
    what: str


CONDITIONS: dict[str, Condition] = {
    "engine_defaults": Condition(
        "engine_defaults",
        "Engine defaults",
        True,
        "Each engine without the framework's matching, as far as the repository can still set it.",
    ),
    "matched_by_model": Condition(
        "matched_by_model",
        "Matched by model",
        True,
        "The repository defaults: values read from the shared description, nothing fitted.",
    ),
    "calibrated": Condition(
        "calibrated",
        "Calibrated",
        False,
        "Parameters fitted to a physical probe. Not run: nothing is fitted yet.",
    ),
}

# What a calibrated run has to record beside every number it reports.
CALIBRATED_RECORDS = ("parameter", "value", "probe it was fitted to")

# What the old engine-defaults runs set that can no longer be set from the repository, so the condition
# above is without it.
NOT_REPRODUCIBLE = (
    (
        "Isaac Sim: PhysX GPU dynamics and the GPU broadphase. The physics scene is always set to the CPU "
        "now, and the report shows the device each run used."
    ),
    (
        "Isaac Sim: the link velocities of the stage are zeroed at every reset. That has no switch, so the "
        "uninitialised start velocities of the old default are absent."
    ),
    (
        "Isaac Sim: the importer's own drive gains, effort caps and physics materials, and the jaw mesh in "
        "place of the box pads. The framework applies its own and has no switch for them."
    ),
    (
        "MuJoCo, Newton and Genesis: pad friction and pad contact softness at the engine's value, "
        "Newton's contact-parameter workaround and Genesis' own solver options (integrator, iterations, "
        "no-slip pass, torsional friction, MuJoCo compatibility). They come from the robot's description and "
        "the manifest cannot change them."
    ),
    (
        "Genesis: its own 10 ms step. Genesis follows the MuJoCo model's timestep here, so it runs at "
        "the timestep MuJoCo's default gives it."
    ),
    (
        "The gripper force cap stays at the repository value in both conditions: the grip force is measured "
        "apart from the settings (docs/DECISIONS.md, J)."
    ),
)


def meaning(condition: str, engine: str, robot: str) -> str:
    """What the condition sets for one engine, in words, for the report."""
    if condition == "matched_by_model":
        isaac_rate = (
            "a pinned 60 Hz (the one exception, docs/DECISIONS.md, D)"
            if robot == "viperx300s"
            else "the shared 1/600 s"
        )
        isaac_solver = (
            "TGS with 4 position and 0 velocity articulation iterations"
            if robot == "viperx300s"
            else "PhysX's own articulation solver counts (TGS, 32 position and 1 velocity)"
        )
        return {
            "mujoco": "Timestep: 1/600 s (shared), 20 substeps; CPU; the description's solver options.",
            "newton": "Timestep: 1/600 s (shared), 20 substeps; GPU; the description's solver options.",
            "genesis": "Timestep: 1/600 s (shared), 20 substeps; GPU; the description's solver options.",
            "isaac": f"Timestep: {isaac_rate}; PhysX on the CPU; the MJCF joint model applied; "
            f"{isaac_solver}; link velocities zeroed at reset"
            + (
                "; no collider on a mesh the MJCF never collides (the base)."
                if robot in MJCF_COLLISION_ROBOTS
                else "."
            ),
        }[engine]
    if condition == "engine_defaults":
        return {
            "mujoco": "Timestep: 2 ms (MuJoCo's default), 17 substeps of a 30 Hz control step; the rest as the repository.",
            "newton": "Timestep: 2 ms (MuJoCo's default, which Newton follows), 17 substeps; the rest as the repository.",
            "genesis": "Timestep: 2 ms (MuJoCo's default, which Genesis follows), 17 substeps; the rest as the repository.",
            "isaac": "60 Hz (PhysX's default step), the MJCF joint model off (armature, joint friction and damping 0), "
            "PhysX's own articulation solver counts (TGS, 32 position and 1 velocity); link velocities still zeroed at reset"
            + (
                "; the importer's colliders kept, base included."
                if robot in MJCF_COLLISION_ROBOTS
                else "."
            ),
        }[engine]
    return "Not run."


def overrides(
    condition: str, engine: str, robot: str = ""
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The robot config fields and scene overrides a runnable condition sets for `engine` (and `robot`)."""
    if condition == "matched_by_model":
        return {}, None
    if condition != "engine_defaults":
        raise ValueError(f"condition {condition!r} cannot be run")
    if engine == "isaac":
        return {
            "physics_hz": PHYSX_DEFAULT_HZ,
            "apply_mjcf_joint_model": False,
            "articulation_position_iterations": None,
            "articulation_velocity_iterations": None,
            **(
                {"apply_mjcf_collision": False}
                if robot in MJCF_COLLISION_ROBOTS
                else {}
            ),
        }, None
    return {}, {"timestep": MUJOCO_DEFAULT_TIMESTEP}


def build_manifest(manifest_path: str | Path, engine: str, condition: str):
    """The session manifest of one run: no cameras, no policy, `engine`, and what `condition` sets."""
    manifest = load_manifest(manifest_path)
    robot_config, scene_overrides = overrides(
        condition, engine, manifest.robots[0].robot
    )
    return with_overrides(
        manifest,
        policy="idle",
        simulator=engine,
        robot_config={"cameras": [], **robot_config},
        scene_overrides=scene_overrides,
    )

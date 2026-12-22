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
from ..sim.mujoco.scenes.common import DEFAULT_TIMESTEP

# MuJoCo's own timestep (mujoco.MjOption's default), which Newton and Genesis follow in this repository.
MUJOCO_DEFAULT_TIMESTEP = 0.002
# What PhysX steps at when nothing sets it, and the articulation solver counts it uses when none are authored.
PHYSX_DEFAULT_HZ = 60.0
PHYSX_DEFAULT_ITERATIONS = (32, 1)
# The control rate of every manifest in the repository.
CONTROL_HZ = 30.0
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
        "MuJoCo, Newton and Genesis: pad friction and pad contact softness at the engine's value, the "
        "no-slip pass of MuJoCo and Newton, and Genesis' own solver options (integrator, iterations, "
        "no-slip pass, torsional friction, MuJoCo compatibility). They come from the robot's description and "
        "scene, and the manifest cannot change them."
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


def _substeps(timestep: float) -> int:
    return round(1.0 / (CONTROL_HZ * timestep))


def _isaac_solver(config: Any) -> str:
    counts = (
        config.articulation_position_iterations,
        config.articulation_velocity_iterations,
    )
    if counts == (None, None):
        position, velocity = PHYSX_DEFAULT_ITERATIONS
        return f"PhysX's own articulation solver counts (TGS, {position} position and {velocity} velocity)"
    return f"TGS with {counts[0]} position and {counts[1]} velocity articulation iterations"


def meaning(condition: str, engine: str, robot: str) -> str:
    """What the condition sets for one engine, in words, for the report."""
    if condition == "matched_by_model":
        from ..robots.registry import create_env_config

        config = create_env_config(robot, simulator="isaac")
        shared = f"Timestep: 1/{round(1 / DEFAULT_TIMESTEP)} s (shared), {_substeps(DEFAULT_TIMESTEP)} substeps"
        isaac_rate = (
            f"{config.physics_hz:g} Hz, not the shared step"
            if config.physics_hz and config.physics_hz != 1 / DEFAULT_TIMESTEP
            else f"the shared 1/{round(1 / DEFAULT_TIMESTEP)} s"
        )
        return {
            "mujoco": f"{shared}; CPU; the description's solver options.",
            "newton": f"{shared}; GPU; the description's solver options.",
            "genesis": f"{shared}; GPU; the description's solver options.",
            "isaac": f"Timestep: {isaac_rate}; PhysX on the CPU; the MJCF joint model applied; "
            f"{_isaac_solver(config)}; link velocities zeroed at reset"
            + (
                "; no collider on a mesh the MJCF never collides (the base)"
                if robot in MJCF_COLLISION_ROBOTS
                else ""
            )
            + "; no contact between a body welded to the world and the scene's static colliders.",
        }[engine]
    if condition == "engine_defaults":
        from ..robots.registry import create_env_config

        step = f"{MUJOCO_DEFAULT_TIMESTEP * 1000:g} ms"
        substeps = _substeps(MUJOCO_DEFAULT_TIMESTEP)
        position, velocity = PHYSX_DEFAULT_ITERATIONS
        return {
            "mujoco": f"Timestep: {step} (MuJoCo's default), {substeps} substeps of a {CONTROL_HZ:g} Hz control step; the rest as the repository.",
            "newton": f"Timestep: {step} (MuJoCo's default, which Newton follows), {substeps} substeps; the rest as the repository.",
            "genesis": f"Timestep: {step} (MuJoCo's default, which Genesis follows), {substeps} substeps; the rest as the repository.",
            "isaac": f"{PHYSX_DEFAULT_HZ:g} Hz (PhysX's default step), the MJCF joint model off (armature, joint friction and damping 0), "
            f"PhysX's own articulation solver counts (TGS, {position} position and {velocity} velocity); link velocities still zeroed at reset"
            + (
                "; the importer's colliders kept, base included"
                if robot in MJCF_COLLISION_ROBOTS
                else ""
            )
            + "; every contact kept, a welded body's with the floor and table included.",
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
            "filter_world_welded_contacts": False,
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

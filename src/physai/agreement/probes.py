"""The probes: one physical measurement each, on one running engine, from a fresh reset.

Levels, in the order of docs/DECISIONS.md, J: the model, free motion, the first observation after
reset, a cube resting on the table, a cube held by the gripper, and the cost of a step. Each probe
takes the robot's raw env and returns a JSON-able result and, where samples matter, arrays.
A probe measures; it sets nothing. Setting seeds are 900-999 (the held-cube probe keeps the seeds
0-2 the earlier measurements used); the test seeds 10000-10099 are never used.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..contracts import Action, GripperCommand
from . import numerics, readback
from .trajectory import GRIPPER_STEP, STEP, build

TRAJECTORY_SEED = 900
MODEL_SEED = 900
FIRST_OBSERVATION_SEEDS = (900, 901, 902)
RESTING_SEEDS = (900, 901, 902)
RESTING_SECONDS = 10.0
HELD_SEEDS = (0, 1, 2)
HELD_SETTLE_SECONDS = 10.0
HELD_HOLD_SECONDS = 30.0
LIFTED_HEIGHT = 0.045  # m, the cube counts as lifted above this
MODEL_POSES = 10

# What the probes cover and what they do not, for the report.
NOT_COVERED = (
    (
        "Sliding contact (a pushed cube): no probe measures it, so a task that needs it is outside "
        "what this report says."
    ),
    "Grip force: the lowest cap that holds and the highest that still carries are measured apart.",
    "The task outcome and the rendered image: later levels (docs/DECISIONS.md, J).",
)


def _core(env: Any, engine: str) -> Any:
    return env.core if engine == "isaac" else env


def description(env: Any) -> Any:
    """The robot's shared description, wherever the env keeps it."""
    return env.description if hasattr(env, "description") else env.cfg.scene.description


def joint_units(env: Any) -> list[str]:
    """The unit of every entry of a joint-state vector: radians, except a prismatic gripper's metres."""
    n = len(env.robot_spec.joint_names)
    return ["rad"] * (n - 1) + [env.robot_spec.metadata.get("gripper_unit", "rad")]


def home_vector(env: Any) -> np.ndarray:
    """What `reset()` commands, as a joint-state vector: the arm's home pose and the open gripper."""
    arm = np.asarray(env._last_action.joint_position, float)
    return np.append(arm, env.gripper_to_joint(1.0))


def _action(arm: np.ndarray, gripper: float) -> Action:
    return Action(
        joint_position=np.asarray(arm, float).copy(),
        gripper=GripperCommand(position=float(gripper)),
    )


def _steps(env: Any, engine: str, seconds: float) -> int:
    """Control steps that make `seconds` of simulated time, whatever the control period is."""
    return round(seconds / _core(env, engine).control_dt)


def _timed(core: Any) -> list[float]:
    """Wrap the core's physics step so each control step's physics time (ms) is recorded."""
    times: list[float] = []
    step = core.step_simulation

    def timed() -> None:
        started = time.perf_counter()
        step()
        times.append((time.perf_counter() - started) * 1e3)

    core.step_simulation = timed
    return times


def model(env: Any, engine: str, *, quick: bool) -> tuple[dict, dict]:
    """Level 1. The engine's own forward kinematics, masses, inertias, joint limits, drive
    stiffness, joint terms and camera poses against MuJoCo's model, which is built from the
    same description."""
    poses = 3 if quick else MODEL_POSES
    values = readback.read_model(env, engine, poses=poses, seed=MODEL_SEED)
    reference = readback.mujoco_static(env.model)
    reference["fk"] = readback.reference_fk(env, poses=poses, seed=MODEL_SEED)
    reference["cameras"] = readback.reference_cameras(env)
    reference["base"] = readback.reference_base(env)
    stiffness = {a.joint: a.stiffness for a in description(env).actuators}
    result = numerics.compare_model(values, reference, stiffness)
    result["fk_frame"] = "robot base link"
    result["camera_source"] = (
        "the engine's own model"
        if values["cameras"]
        else "none held: the engine draws the MuJoCo model's cameras"
    )
    return result, {}


def free_motion(env: Any, engine: str, *, quick: bool) -> tuple[dict, dict]:
    """Level 2. The fixed trajectory of `trajectory`, every joint driven in ramps, sines and steps."""
    core = _core(env, engine)
    physics_ms = _timed(core)
    obs = env.reset(seed=TRAJECTORY_SEED)
    reset_steps = len(
        physics_ms
    )  # a reset may step physics too (Isaac does); not part of the motion
    home = home_vector(env)
    arm = len(home) - 1
    trajectory = build(
        home[:arm], np.asarray(description(env).probe_pose, float), quick=quick
    )
    t, pos = [float(obs.sim_time or 0.0)], [np.asarray(obs.joint_state.position, float)]
    step_ms = []
    for k in range(trajectory.steps_for(core.control_dt)):
        target = trajectory.at(k, core.control_dt)
        started = time.perf_counter()
        obs, *_ = env.step(_action(target[:arm], target[arm]))
        step_ms.append((time.perf_counter() - started) * 1e3)
        t.append(float(obs.sim_time or 0.0))
        pos.append(np.asarray(obs.joint_state.position, float))
    t, pos = np.array(t), np.array(pos)
    # the commanded step of every joint in its own unit; the gripper through the env's own mapping
    sizes = [STEP] * arm + [
        env.gripper_to_joint(1.0 - GRIPPER_STEP) - env.gripper_to_joint(1.0)
    ]
    overshoot = {}
    for segment in trajectory.step_segments():
        j = segment.joint
        overshoot[j] = numerics.step_overshoot(t, pos[:, j], segment.start, sizes[j])
    result = {
        "trajectory_nodes": len(trajectory.targets),
        "control_steps": int(len(t) - 1),
        "samples": len(t),
        "settling_samples_excluded": numerics.SETTLING_SAMPLES,
        "seed": TRAJECTORY_SEED,
        "joint_units": joint_units(env),
        "step_sizes": sizes,
        "step_overshoot": [overshoot[j] for j in sorted(overshoot)],
        "physics_ms_median": float(np.median(physics_ms[reset_steps:])),
        "physics_ms_mean": float(np.mean(physics_ms[reset_steps:])),
        "control_step_ms_median": float(np.median(step_ms)),
        "cost_note": "milliseconds of the engine's physics per control step in this run",
    }
    return result, {
        "t": t,
        "pos": pos,
        "physics_ms": np.array(physics_ms[reset_steps:]),
    }


def first_observation(env: Any, engine: str, *, quick: bool) -> tuple[dict, dict]:
    """Level 3. The joint state `reset()` returns, against the pose it commanded."""
    seeds = FIRST_OBSERVATION_SEEDS[:1] if quick else FIRST_OBSERVATION_SEEDS
    units = joint_units(env)
    rad = [j for j, u in enumerate(units) if u == "rad"]
    home = home_vector(env)
    per_reset = []
    for seed in seeds:
        obs = env.reset(seed=seed)
        d = np.abs(np.asarray(obs.joint_state.position, float) - home)
        per_reset.append(d[rad].max() * 1e3)
    return {
        "seeds": list(seeds),
        "max_distance_from_home_mrad_per_reset": [float(v) for v in per_reset],
        "first_reset_mrad": float(per_reset[0]),
        "largest_mrad": float(max(per_reset)),
        "joints_in_radians": rad,
    }, {}


def resting_cube(env: Any, engine: str, *, quick: bool) -> tuple[dict, dict]:
    """Level 4a. Where a cube that rests on the table for 10 s ends up (arm idle at HOME)."""
    seeds = RESTING_SEEDS[:1] if quick else RESTING_SEEDS
    home = home_vector(env)
    steps = _steps(env, engine, RESTING_SECONDS)
    final = {}
    for seed in seeds:
        env.reset(seed=seed)
        for _ in range(steps):
            env.step(_action(home[:-1], 1.0))
        final[str(seed)] = [float(v) for v in env.cube_pos]
    return {"seeds": list(seeds), "seconds": RESTING_SECONDS, "cube_xyz_m": final}, {}


def held_cube(env: Any, engine: str, *, quick: bool) -> tuple[dict, dict]:
    """Level 4b. The scripted pick lifts the cube, which then settles for 10 s and is held for 30 s.

    Creep is how far the cube moves against the pinch point during the hold; the lowest height is
    taken over the hold."""
    from ..planner import ScriptedPlanner
    from ..policy.plan_runner import PlanRunner

    seeds = HELD_SEEDS[:1] if quick else HELD_SEEDS
    hold_seconds = 5.0 if quick else HELD_HOLD_SECONDS
    hz = env.cfg.control_hz  # the planner's own step, 1 / hz
    out = {}
    for seed in seeds:
        obs = env.reset(seed=seed)
        profile = env.grasp_profile()
        plan = ScriptedPlanner(env.cube_pos, env.target_pos, profile).plan("", obs)
        runner = PlanRunner(
            env.kin,
            plan,
            dt=1.0 / hz,
            approach_dir=profile.approach_dir,
            ik_kwargs=profile.ik_kwargs,
        )
        runner.reset(obs)
        joints = len(env.kin.joint_names)
        grasped, lifted_at = False, None
        for k in range(env.cfg.max_steps):
            runner.note_progress(
                env.pinch_center(),
                env.joint_to_gripper(obs.joint_state.position[joints]),
            )
            obs, *_ = env.step(runner.act(obs))
            grasped = grasped or any(
                s.skill == "grasp" for s in plan.subgoals[: runner.index]
            )
            if grasped and env.cube_pos[2] > LIFTED_HEIGHT:
                lifted_at = k + 1
                break
        if lifted_at is None:
            out[str(seed)] = {"lifted": False, "steps_run": k + 1}
            continue
        hold = Action(
            joint_position=np.asarray(obs.joint_state.position[:joints], float),
            gripper=GripperCommand(profile.grip_hold),
        )
        for _ in range(_steps(env, engine, HELD_SETTLE_SECONDS)):
            env.step(hold)
        start = env.cube_pos - env.pinch_center()
        lowest = np.inf
        for _ in range(_steps(env, engine, hold_seconds)):
            env.step(hold)
            lowest = min(lowest, float(env.cube_pos[2]))
        moved = (env.cube_pos - env.pinch_center()) - start
        out[str(seed)] = {
            "lifted": True,
            "lifted_at_step": lifted_at,
            "creep_mm": float(np.linalg.norm(moved) * 1e3),
            "lowest_cube_height_mm": lowest * 1e3,
        }
    return {"seeds": list(seeds), "hold_seconds": hold_seconds, "per_seed": out}, {}


# Cost is not a probe of its own: it is read from the free-motion run (physics_ms_median).
PROBES: dict[str, Callable[..., tuple[dict, dict]]] = {
    "model": model,
    "free_motion": free_motion,
    "first_observation": first_observation,
    "resting_cube": resting_cube,
    "held_cube": held_cube,
}

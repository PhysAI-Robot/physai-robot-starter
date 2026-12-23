"""Cube pick-and-place task logic, independent of the SO-101 implementation."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .base import Task


class SingleCubePlaceBackend(Protocol):
    """Minimal geometry state required by pick-and-place evaluation."""

    cube_pos: np.ndarray
    cube_up: np.ndarray  # world direction of the cube's own up axis
    robot_cube_distance: float  # metres to the nearest robot geom, from MuJoCo geometry
    target_pos: np.ndarray
    ee_pos: np.ndarray
    table_top: float
    cube_half: float


# Horizontal cube-to-target distance, in metres, that counts as placed.
DEFAULT_SUCCESS_XY_TOL = 0.04
# A placed cube stands on the face it started on (a turn about the vertical does not count)
MAX_TILT_DEG = 15.0
# and has been let go: nothing of the robot is this close to it, in metres.
RELEASE_CLEARANCE = 0.0005


class SingleCubePlaceTask(Task):
    name = "single_cube_place"
    required_capabilities = ("arm_kinematics", "gripper")
    required_action_modes = ("joint_position",)

    def __init__(self, success_xy_tol: float = DEFAULT_SUCCESS_XY_TOL) -> None:
        self.success_xy_tol = success_xy_tol

    def evaluate(self, backend: SingleCubePlaceBackend) -> dict:
        cube = np.asarray(backend.cube_pos)
        target = np.asarray(backend.target_pos)
        ee = np.asarray(backend.ee_pos)
        table_top = backend.table_top
        cube_half = backend.cube_half
        up = np.asarray(backend.cube_up)
        tilt = float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))
        clearance = float(backend.robot_cube_distance)
        return {
            "cube_pos": cube,
            "cube_tilt_deg": tilt,
            "robot_cube_distance": clearance,
            "target_pos": target,
            "ee_pos": ee,
            "dist_ee_cube": float(np.linalg.norm(ee - cube)),
            "dist_cube_target": float(np.linalg.norm(cube[:2] - target[:2])),
            "cube_lifted": bool(cube[2] > table_top + 2.5 * cube_half),
            "cube_dropped": bool(cube[2] < table_top - 0.05),
            "at_target": bool(
                np.linalg.norm(cube[:2] - target[:2]) < self.success_xy_tol
                and abs(cube[2] - (table_top + cube_half)) < 0.02
                and tilt <= MAX_TILT_DEG
                and clearance > RELEASE_CLEARANCE
            ),
        }

    def reward(
        self, backend: SingleCubePlaceBackend, info: dict | None = None
    ) -> float:
        info = info or self.evaluate(backend)
        value = -0.02 * info["dist_ee_cube"] - 0.05 * info["dist_cube_target"]
        if info["cube_lifted"]:
            value += 0.2
        if info["at_target"]:
            value += 1.0
        if info["cube_dropped"]:
            value -= 1.0
        return float(value)

    def terminated(self, backend: SingleCubePlaceBackend, info: dict) -> bool:
        return bool(info.get("success") or info.get("cube_dropped"))

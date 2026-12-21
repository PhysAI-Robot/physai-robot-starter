"""The arithmetic of the agreement report. No simulator is imported here."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

# The first samples of the free-motion trajectory hold the move from HOME to the base pose and
# whatever start-up transient an engine has. They are left out of every gap. Counted in samples
# at the nominal 30 Hz and applied as a time, so a run with another control period drops the same
# stretch of simulated time.
SETTLING_SAMPLES = 125
NOMINAL_CONTROL_HZ = 30.0
SETTLING_SECONDS = SETTLING_SAMPLES / NOMINAL_CONTROL_HZ


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def settled(t: np.ndarray) -> np.ndarray:
    """Mask of the samples after the settling window."""
    return np.asarray(t) >= SETTLING_SECONDS - 1e-9


def align(
    ref_t: np.ndarray, t: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """`values` (samples x joints, taken at `t`) on the sample times of `ref_t`.

    Equal grids pass through untouched. Different grids (another control period) are linearly
    interpolated, over the stretch both runs cover, and that interpolation adds an error of its
    own. Returns `(values, keep, interpolated)`: `keep` marks the `ref_t` samples the rows stand for.
    """
    ref_t, t, values = (
        np.asarray(ref_t, float),
        np.asarray(t, float),
        np.asarray(values, float),
    )
    if len(ref_t) == len(t) and np.allclose(ref_t, t, atol=1e-9):
        return values, np.ones(len(t), bool), False
    keep = (ref_t >= t[0] - 1e-9) & (ref_t <= t[-1] + 1e-9)
    out = np.column_stack(
        [np.interp(ref_t[keep], t, values[:, j]) for j in range(values.shape[1])]
    )
    return out, keep, True


def joint_gap(
    ref_t: np.ndarray,
    ref_pos: np.ndarray,
    t: np.ndarray,
    pos: np.ndarray,
    pooled_columns: Sequence[int],
) -> dict:
    """Per joint RMS and largest difference of `pos` against `ref_pos` (radians, or metres for a
    prismatic joint) over the samples after the settling window, and the pooled RMS.

    `pooled_columns` are the joints of one unit (radians) that the single pooled RMS covers; a
    joint in metres has its own numbers and is left out of it.
    """
    ref_t = np.asarray(ref_t, float)
    values, keep, interpolated = align(ref_t, t, pos)
    after = settled(ref_t[keep])
    diff = (values - np.asarray(ref_pos, float)[keep])[after]
    return {
        "per_joint_rms": [rms(diff[:, j]) for j in range(diff.shape[1])],
        "per_joint_max": [
            float(np.abs(diff[:, j]).max()) for j in range(diff.shape[1])
        ],
        "pooled_rms": rms(diff[:, list(pooled_columns)]),
        "samples": len(diff),
        "interpolated": interpolated,
    }


def step_overshoot(
    t: np.ndarray,
    q: np.ndarray,
    start_step: int,
    step: float,
    hz: float = NOMINAL_CONTROL_HZ,
) -> dict:
    """Overshoot of one joint's step response.

    The command changes by `step` (joint units, signed) at control step `start_step` + 20 of
    the 30 Hz trajectory and is held for 60 steps. Baseline: the mean of the 10 samples before it. Overshoot: the largest
    excess of the response over the commanded step, in the step's direction, and that as a
    fraction of the step.
    """
    t, q = np.asarray(t, float), np.asarray(q, float)
    before = (t >= (start_step + 10) / hz - 1e-9) & (t < (start_step + 20) / hz - 1e-9)
    held = (t > (start_step + 20) / hz + 1e-9) & (t <= (start_step + 80) / hz + 1e-9)
    base = float(q[before].mean())
    excess = np.sign(step) * (q[held] - base) - abs(step)
    over = float(max(0.0, excess.max()))
    return {"overshoot": over, "fraction_of_step": over / abs(step)}


def timestep_text(seconds: float) -> str:
    """1/600 s as `1/600 s`, anything else in milliseconds."""
    hz = 1.0 / seconds
    return (
        f"1/{hz:.0f} s"
        if math.isclose(hz, round(hz), rel_tol=1e-9)
        else f"{seconds * 1e3:g} ms"
    )


def pair_flags(a: dict, b: dict) -> list[str]:
    """What stops two runs' numbers being read as one comparison.

    `a` and `b` hold the settings of each run (`timestep_s`, `control_dt_s`). An empty list means
    the pair shares both.
    """
    flags = []
    if not math.isclose(a["timestep_s"], b["timestep_s"], rel_tol=1e-9):
        flags.append(
            f"not at the same timestep ({timestep_text(a['timestep_s'])} against "
            f"{timestep_text(b['timestep_s'])})"
        )
    if not math.isclose(a["control_dt_s"], b["control_dt_s"], rel_tol=1e-9):
        flags.append(
            f"control periods differ ({a['control_dt_s'] * 1e3:.2f} ms against "
            f"{b['control_dt_s'] * 1e3:.2f} ms): samples matched in time by interpolation"
        )
    return flags


def difference(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [float(x) - float(y) for x, y in zip(a, b)]


def rotation_angle(a: Sequence[float], b: Sequence[float]) -> float:
    """The angle (rad) of the rotation between two unit quaternions (any sign)."""
    dot = abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b))
    return 2.0 * math.acos(min(1.0, dot))


def _max_abs(pairs: Sequence[tuple[Sequence[float], Sequence[float]]]) -> float:
    return max((float(np.abs(np.subtract(a, b)).max()) for a, b in pairs), default=0.0)


def compare_model(
    values: dict, reference: dict, description_kp: dict[str, float]
) -> dict:
    """How far one engine's model values are from MuJoCo's, quantity by quantity.

    `values` and `reference` are what `readback.read_model` returns for the engine and for MuJoCo's
    own model; `description_kp` is each actuated joint's stiffness in the shared description, which
    the drive gain is compared with. Each quantity reports the largest difference over the
    bodies or joints (relative where a unit-free number reads better than an absolute one).
    """
    bodies = [n for n in reference["mass"] if n in values["mass"]]
    joints = [n for n in reference["joints"] if n in values["joints"]]

    def joint(key):
        return [(values["joints"][n][key], reference["joints"][n][key]) for n in joints]

    def relative(pairs):
        return max((abs(a - b) / max(abs(b), 1e-12) for a, b in pairs), default=0.0)

    out = {
        "bodies_compared": len(bodies),
        "joints_compared": len(joints),
        "mass_max_abs_kg": _max_abs(
            [(values["mass"][n], reference["mass"][n]) for n in bodies]
        ),
        "centre_of_mass_max_abs_m": _max_abs(
            [(values["com"][n], reference["com"][n]) for n in bodies]
        ),
        "inertia_max_relative": max(
            (
                float(
                    np.abs(
                        np.subtract(values["inertia"][n], reference["inertia"][n])
                    ).max()
                )
                / max(reference["inertia"][n])
                for n in bodies
            ),
            default=0.0,
        ),
        "drive_stiffness_max_relative": relative(
            [
                (values["joints"][n]["kp"], description_kp[n])
                for n in joints
                if n in description_kp
            ]
        ),
        "velocity_damping_max_abs": _max_abs(joint("velocity_damping")),
        "armature_max_abs": _max_abs(joint("armature")),
        "joint_friction_max_abs": _max_abs(joint("friction")),
    }
    out["joint_limits_max_abs"] = max(
        _max_abs(joint("lower")), _max_abs(joint("upper"))
    )
    fk_position, fk_rotation = 0.0, 0.0
    for mine, ref in zip(values["fk"], reference["fk"]):
        for name in ref:
            fk_position = max(
                fk_position,
                float(
                    np.linalg.norm(
                        np.subtract(mine[name]["position"], ref[name]["position"])
                    )
                ),
            )
            fk_rotation = max(
                fk_rotation,
                rotation_angle(mine[name]["quaternion"], ref[name]["quaternion"]),
            )
    out["base_position_max_m"] = float(
        np.linalg.norm(
            np.subtract(values["base"]["position"], reference["base"]["position"])
        )
    )
    out["base_rotation_max_rad"] = rotation_angle(
        values["base"]["quaternion"], reference["base"]["quaternion"]
    )
    out["fk_poses"] = len(values["fk"])
    out["fk_position_max_m"], out["fk_rotation_max_rad"] = fk_position, fk_rotation
    cameras = [n for n in reference["cameras"] if n in values["cameras"]]
    out["cameras_compared"] = cameras
    out["camera_position_max_m"] = max(
        (
            float(
                np.linalg.norm(
                    np.subtract(
                        values["cameras"][n]["position"],
                        reference["cameras"][n]["position"],
                    )
                )
            )
            for n in cameras
        ),
        default=None,
    )
    out["camera_rotation_max_rad"] = max(
        (
            rotation_angle(
                values["cameras"][n]["quaternion"],
                reference["cameras"][n]["quaternion"],
            )
            for n in cameras
        ),
        default=None,
    )
    return out

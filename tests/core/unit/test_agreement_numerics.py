"""The arithmetic of the agreement report: pooled RMS, the settling window, pair flags, alignment."""

import numpy as np
import pytest

from physai.agreement import numerics
from physai.agreement.trajectory import GRIPPER_STEP, STEP, build


def _run(n=300, dt=1 / 30, joints=3):
    t = np.arange(n) * dt
    return t, np.column_stack([np.sin(t * (j + 1)) for j in range(joints)])


def test_the_pooled_rms_is_the_rms_of_all_joints_together():
    t, ref = _run()
    gap = numerics.joint_gap(t, ref, t, ref + 0.002, [0, 1, 2])
    assert gap["pooled_rms"] == pytest.approx(0.002)
    assert gap["per_joint_rms"] == pytest.approx([0.002] * 3)
    assert gap["per_joint_max"] == pytest.approx([0.002] * 3)


def test_the_settling_window_is_left_out_and_nothing_after_it():
    t, ref = _run()
    off = ref.copy()
    off[:125] += 1.0  # inside the window: must not count
    off[125] += 0.5  # the first sample after it: must count
    gap = numerics.joint_gap(t, ref, t, off, [0, 1, 2])
    assert gap["samples"] == 300 - 125
    assert gap["per_joint_max"] == pytest.approx([0.5] * 3)


def test_the_window_is_a_stretch_of_time_not_a_number_of_samples():
    # a control period of 34 ms: the same 4.17 s are left out, which is 123 samples
    t = np.arange(300) * 0.034
    assert (~numerics.settled(t)).sum() == 123


def test_a_pooled_rms_covers_only_the_joints_of_one_unit():
    t, ref = _run(joints=2)
    off = ref + np.array([0.001, 0.5])  # the second joint is in metres
    gap = numerics.joint_gap(t, ref, t, off, [0])
    assert gap["pooled_rms"] == pytest.approx(0.001)
    assert gap["per_joint_rms"][1] == pytest.approx(0.5)


def test_runs_on_another_control_period_are_matched_in_time():
    t_ref, ref = _run(n=400, dt=1 / 30)
    t = np.arange(400) * 0.034
    values = np.column_stack([np.sin(t * (j + 1)) for j in range(3)])
    gap = numerics.joint_gap(t_ref, ref, t, values, [0, 1, 2])
    assert gap["interpolated"]
    assert (
        gap["pooled_rms"] < 0.05
    )  # only the interpolation, the runs follow the same curve
    same = numerics.joint_gap(t_ref, ref, t_ref, ref, [0, 1, 2])
    assert not same["interpolated"] and same["pooled_rms"] == 0.0


def test_step_overshoot_is_the_excess_over_the_commanded_step():
    hz = 30.0
    t = np.arange(140) / hz
    q = np.zeros(140)
    q[21:81] = 0.3
    q[25] = 0.33  # 30 mrad over a 0.3 rad step
    over = numerics.step_overshoot(t, q, 0, 0.3)
    assert over["overshoot"] == pytest.approx(0.03)
    assert over["fraction_of_step"] == pytest.approx(0.1)
    assert numerics.step_overshoot(t, -q, 0, -0.3)["overshoot"] == pytest.approx(0.03)
    q[25] = 0.3
    assert numerics.step_overshoot(t, q, 0, 0.3)["overshoot"] == 0.0


def test_a_pair_is_flagged_when_the_timestep_or_the_control_period_differs():
    shared = {"timestep_s": 1 / 600, "control_dt_s": 1 / 30}
    assert numerics.pair_flags(shared, dict(shared)) == []
    slower = {"timestep_s": 1 / 60, "control_dt_s": 1 / 30}
    assert numerics.pair_flags(shared, slower) == [
        "not at the same timestep (1/600 s against 1/60 s)"
    ]
    assert numerics.pair_flags(slower, shared) == [
        "not at the same timestep (1/60 s against 1/600 s)"
    ]
    two_ms = {"timestep_s": 0.002, "control_dt_s": 0.034}
    flags = numerics.pair_flags(slower, two_ms)
    assert (
        len(flags) == 2
        and "1/500 s" in flags[0]
        and "control periods differ" in flags[1]
    )


def test_the_angle_between_quaternions_ignores_the_sign():
    q = [np.cos(0.1), np.sin(0.1), 0, 0]
    assert numerics.rotation_angle(q, [-v for v in q]) == pytest.approx(0, abs=1e-7)
    assert numerics.rotation_angle([1, 0, 0, 0], q) == pytest.approx(0.2)


def _model(scale=1.0):
    body = {
        "mass": {"a": 0.1 * scale},
        "com": {"a": [0.0, 0.0, 0.01]},
        "inertia": {"a": [1e-5, 2e-5, 3e-5]},
    }
    joint = {
        "j": {
            "lower": -1.0,
            "upper": 1.0,
            "kp": 100.0 * scale,
            "velocity_damping": 2.0,
            "armature": 0.0,
            "friction": 0.0,
        }
    }
    pose = {"a": {"position": [0.0, 0.0, 0.0], "quaternion": [1.0, 0, 0, 0]}}
    base = {"position": [0.0, 0.0, 0.0], "quaternion": [1.0, 0, 0, 0]}
    return {**body, "joints": joint, "fk": [pose], "cameras": {}, "base": base}


def test_the_model_comparison_reports_the_largest_difference_of_each_quantity():
    reference = _model()
    same = numerics.compare_model(_model(), reference, {"j": 100.0})
    assert same["mass_max_abs_kg"] == 0 and same["drive_stiffness_max_relative"] == 0
    assert same["fk_position_max_m"] == 0 and same["camera_position_max_m"] is None
    off = numerics.compare_model(_model(1.01), reference, {"j": 100.0})
    assert off["mass_max_abs_kg"] == pytest.approx(0.001)
    assert off["drive_stiffness_max_relative"] == pytest.approx(0.01)


def test_the_trajectory_is_the_one_of_the_first_measurement_in_length_and_shape():
    home, base = np.array([0, -1.05, 1.25, 0.75, 0]), np.array([0, -0.9, 0.7, -0.3, 0])
    t = build(home, base)
    assert t.targets.shape == (6360, 6) and len(t.segments) == 55
    assert t.steps_for(1 / 30) == 6359
    assert np.allclose(t.at(0, 1 / 30), np.append(home, 1.0))
    step_segment = t.step_segments()[0]
    assert t.targets[step_segment.start + 30, 0] - base[0] == pytest.approx(STEP)
    assert t.targets[t.step_segments()[-1].start + 30, 5] == pytest.approx(
        1 - GRIPPER_STEP
    )


def test_a_step_is_held_and_a_ramp_is_interpolated_when_the_control_period_changes():
    t = build(np.zeros(2), np.zeros(2))
    s = t.step_segments()[0]
    k = int((s.start + 20) / 30 / 0.034) + 1  # the first control step inside the step
    assert t.at(k, 0.034)[0] in (0.0, STEP)  # never a value between: steps are held
    assert len(build(np.zeros(2), np.zeros(2), quick=True).targets) < len(t.targets)

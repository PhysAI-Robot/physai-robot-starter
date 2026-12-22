"""The agreement report from stored runs: pairing with MuJoCo, flags, tables, the files. No simulator."""

import json

import numpy as np
import pytest

from physai.agreement import report, runner
from physai.agreement.conditions import CONDITIONS, overrides
from physai.agreement.report import Cell


def _settings(engine, dt=1 / 600, substeps=20):
    return {
        "engine": engine, "engine_version": "1", "timestep_s": dt, "substeps_per_control_step": substeps,
        "control_dt_s": dt * substeps, "control_hz": 30.0, "physics_device": "cpu",
        "render_device": "none", "joint_model": "m", "solver": {"integrator": "x"},
    }  # fmt: skip


def _free_motion(engine, offset=0.0, dt=1 / 600, substeps=20):
    control = dt * substeps
    t = np.arange(400) * control
    pos = np.column_stack([np.sin(t), np.cos(t)]) + offset
    result = {
        "joint_units": ["rad", "m"], "step_sizes": [0.3, -0.005],
        "step_overshoot": [{"overshoot": 0.01 + offset, "fraction_of_step": 0.03}] * 2,
        "physics_ms_median": 1.0 + 10 * offset,
    }  # fmt: skip
    return Cell(
        {"settings": _settings(engine, dt, substeps), "result": result},
        {"t": t, "pos": pos},
    )


def _cells(isaac_dt=1 / 600, isaac_substeps=20):
    runs = lambda engine, offset, **kw: [
        _free_motion(engine, offset, **kw),
        _free_motion(engine, offset, **kw),
    ]
    return {
        ("matched_by_model", "mujoco", "free_motion"): runs("mujoco", 0.0),
        ("matched_by_model", "isaac", "free_motion"): runs(
            "isaac", 0.001, dt=isaac_dt, substeps=isaac_substeps
        ),
    }


def _built(**kw):
    return report.build_report(
        _cells(**kw),
        robot="so101",
        quick=False,
        meta={"repo_version": "abc", "date": "d"},
    )


def test_each_engine_is_paired_with_mujoco_and_its_own_repeat_is_beside_the_gap():
    row = _built()["conditions"]["matched_by_model"]["levels"]["free_motion"]["isaac"]
    assert row["gap"]["pooled_rms"] == pytest.approx(0.001)
    assert (
        row["repeat"]["pooled_rms"] == 0.0
    )  # the two runs of the engine are identical
    assert row["flags"] == []
    assert _built()["conditions"]["matched_by_model"]["levels"]["free_motion"][
        "mujoco"
    ]["reference"]


def test_a_pair_that_is_not_at_the_same_timestep_is_flagged_and_marked_in_the_tables():
    built = _built(isaac_dt=1 / 60, isaac_substeps=2)
    row = built["conditions"]["matched_by_model"]["levels"]["free_motion"]["isaac"]
    assert row["flags"] == ["not at the same timestep (1/60 s against 1/600 s)"]
    text = report.render_markdown(built)
    assert "not at the same timestep (1/60 s against 1/600 s)" in text
    assert "(!)" in text
    assert report.render_markdown(_built()).count("(!)") == 1  # the legend only
    assert text.count("(!)") > 1


def test_the_calibrated_column_is_present_and_not_run():
    built = _built()
    cond = built["conditions"]["calibrated"]
    assert not cond["ran"] and cond["calibrated_records"] == [
        "parameter",
        "value",
        "probe it was fitted to",
    ]
    text = report.render_markdown(built)
    assert "Calibrated" in text and "not run" in text
    assert "Sliding contact" in text  # what the probes do not cover is listed


def test_the_report_is_json_with_the_settings_beside_every_number():
    built = _built()
    row = built["conditions"]["matched_by_model"]["levels"]["cost"]["isaac"]
    assert row["settings"]["timestep_s"] == 1 / 600 and row[
        "physics_ms"
    ] == pytest.approx(1.01)
    json.dumps(built, default=float)


def test_a_table_is_markdown_with_a_cell_for_every_header():
    text = report.table(["a", "b"], [[1, "x"], [2, None]])
    assert text.splitlines() == [
        "| a | b |",
        "| --- | --- |",
        "| 1 | x |",
        "| 2 | None |",
    ]


def test_a_stored_run_reads_back_with_its_samples(tmp_path):
    cell = _free_motion("mujoco")
    meta = {
        **cell.meta,
        "cell": {
            "robot": "so101",
            "condition": "matched_by_model",
            "engine": "mujoco",
            "probe": "free_motion",
            "repeat": 1,
        },
    }
    report.write_cell(tmp_path, meta, cell.arrays)
    back = report.read_cell(
        tmp_path, "so101", "matched_by_model", "mujoco", "free_motion", 1
    )
    assert (
        np.array_equal(back.arrays["pos"], cell.arrays["pos"])
        and back.settings == cell.settings
    )
    assert (
        report.read_cell(
            tmp_path, "so101", "matched_by_model", "mujoco", "free_motion", 2
        )
        is None
    )


def test_the_requested_runs_start_isaac_first_and_leave_out_a_condition_that_cannot_run():
    cells = runner.requested_cells(
        ["calibrated", "matched_by_model"], ["mujoco", "isaac"], ["model"], 2
    )
    assert [c[1] for c in cells] == ["isaac", "isaac", "mujoco", "mujoco"]
    assert {c[0] for c in cells} == {"matched_by_model"} and [c[3] for c in cells] == [
        1,
        2,
        1,
        2,
    ]


def test_engine_defaults_set_only_what_the_repository_can_set():
    assert overrides("matched_by_model", "isaac") == ({}, None)
    robot, scene = overrides("engine_defaults", "isaac")
    assert robot == {"physics_hz": 60.0, "apply_mjcf_joint_model": False,
                     "articulation_position_iterations": None, "articulation_velocity_iterations": None,
                     "filter_world_welded_contacts": False}  # fmt: skip
    assert scene is None
    # the SO-101's switch for the base collider is off in the defaults, the ViperX 300 S has none; the switch for the
    # contacts of world-welded bodies is off for both
    assert overrides("engine_defaults", "isaac", "so101")[0] == {
        **robot,
        "apply_mjcf_collision": False,
    }
    assert overrides("engine_defaults", "isaac", "viperx300s")[0] == robot
    assert overrides("engine_defaults", "genesis") == ({}, {"timestep": 0.002})
    with pytest.raises(ValueError):
        overrides("calibrated", "mujoco")
    assert not CONDITIONS["calibrated"].runnable

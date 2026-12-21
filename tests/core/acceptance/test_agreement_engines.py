"""The agreement report runs on every engine: its quick mode writes a valid report.

The command runs in a process of its own (a simulator's global state stays out of the test run) with
`--inline`, which keeps its runs in that one process, and the tests then read what it wrote.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.conftest import requires_assets, requires_viperx300s_assets

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "agreement_report.py"
MANIFESTS = {
    "so101": ROOT / "configs/manifests/so101_single_cube_fixed_place.yaml",
    "viperx300s": ROOT / "configs/manifests/viperx300s_single_cube_fixed_place.yaml",
}


def _engine_available(engine: str) -> bool:
    # find_spec, never an import: importing newton loads warp, and Isaac Sim must start before warp does.
    if engine == "mujoco":
        return True
    if engine in ("newton", "genesis"):
        return importlib.util.find_spec(engine) is not None
    isaacsim = importlib.util.find_spec("isaacsim")
    return isaacsim is not None and isaacsim.origin is not None


def _engines():
    for engine in ("isaac", "newton", "genesis", "mujoco"):
        marks = [requires_assets, pytest.mark.slow, pytest.mark.acceptance]
        if engine != "mujoco":
            marks.append(getattr(pytest.mark, engine))
        if not _engine_available(engine):
            marks.append(pytest.mark.skip(reason=f"{engine} is not installed"))
        yield pytest.param(engine, id=engine, marks=marks)


@pytest.mark.parametrize("engine", list(_engines()))
def test_the_quick_report_is_written_and_valid(engine, tmp_path):
    engines = [engine] if engine == "mujoco" else [engine, "mujoco"]
    done = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--quick", "--inline", "--conditions", "matched_by_model",
            "--engines", *engines, "--out", str(tmp_path),
        ],
        cwd=ROOT, capture_output=True, text=True, timeout=1800, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "FAILED" not in done.stdout, done.stdout[-2000:]
    built = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert built["schema"] == 1 and built["robot"] == "so101" and built["quick"]
    condition = built["conditions"]["matched_by_model"]
    assert condition["ran"] and not built["conditions"]["calibrated"]["ran"]
    for level in (
        "model",
        "free_motion",
        "first_observation",
        "resting_cube",
        "held_cube",
        "cost",
    ):
        row = condition["levels"][level][engine]
        assert row["settings"]["timestep_s"] == pytest.approx(1 / 600), level
        assert row["flags"] == [], (
            level
        )  # the SO-101 shares the timestep on every engine
    assert condition["levels"]["free_motion"][engine]["gap"]["pooled_rms"] < 0.01
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "quick run, not a full report" in text and "Not covered" in text


@pytest.mark.slow
@pytest.mark.acceptance
@pytest.mark.parametrize(
    "robot",
    [
        pytest.param("so101", marks=requires_assets),
        pytest.param("viperx300s", marks=requires_viperx300s_assets),
    ],
)
def test_the_probe_pose_keeps_the_arm_out_of_contact_on_mujoco(robot):
    """Free motion measures the joints, not a contact: the arm never touches anything on the trajectory."""
    from physai.agreement.trajectory import build
    from physai.config import load_manifest
    from physai.config.compat import with_overrides
    from physai.contracts import Action, GripperCommand
    from physai.runtime import create_session

    manifest = with_overrides(
        load_manifest(MANIFESTS[robot]),
        simulator="mujoco",
        policy="idle",
        robot_config={"cameras": []},
    )
    session = create_session(manifest, render=False)
    try:
        env = session.runtime.robot.robot._environment
        env.reset(seed=900)
        arm = len(env._last_action.joint_position)
        trajectory = build(
            env._last_action.joint_position, env.cfg.scene.description.probe_pose
        )
        model = env.model
        allowed = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("cube_geom", "table_top")
        }
        for k in range(trajectory.steps_for(1 / 30)):
            target = trajectory.at(k, 1 / 30)
            env.step(
                Action(
                    joint_position=target[:arm].copy(),
                    gripper=GripperCommand(position=float(target[arm])),
                )
            )
            pairs = {
                (int(c.geom1), int(c.geom2)) for c in env.data.contact[: env.data.ncon]
            }
            touching = {g for pair in pairs for g in pair}
            assert touching <= allowed, (
                f"step {k}: the arm touches {sorted(touching - allowed)}"
            )
        assert np.all(np.isfinite(env.data.qpos))
    finally:
        session.close()

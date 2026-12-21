"""ViperX 300 S on Isaac Sim. Skipped wherever `isaacsim` is not installed or `OMNI_KIT_ACCEPT_EULA=YES`
is not set; one `SimulationApp` per process, so this module has one env and runs in its own pytest process
(docs/DECISIONS.md, D)."""

from pathlib import Path

import pytest

from tests.conftest import requires_viperx300s_assets

_isaacsim = pytest.importorskip(
    "isaacsim", reason="uv sync --extra isaac installs isaacsim"
)
if not hasattr(_isaacsim, "SimulationApp"):
    pytest.skip("isaacsim package is present but empty", allow_module_level=True)

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.isaac,
    pytest.mark.slow,
    requires_viperx300s_assets,
]

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def env():
    """The env of the ViperX manifest (table, cube and target included: the contact with the table is what the
    solver settings are about), at 600 Hz, the shared timestep the env is pinned away from."""
    from physai.config import load_manifest
    from physai.config.compat import with_overrides
    from physai.runtime import create_session

    manifest = with_overrides(
        load_manifest(
            REPO_ROOT / "configs/manifests/viperx300s_single_cube_fixed_place.yaml"
        ),
        simulator="isaac",
        policy="idle",
        seed=0,
        robot_config={"cameras": [], "physics_hz": 600},
    )
    session = create_session(manifest, render=False)
    try:
        robot = session.runtime.robot
        yield (
            robot._environment
            if hasattr(robot, "_environment")
            else robot.robot._environment
        )
    finally:
        session.close()


def test_the_mjcf_joint_model_is_applied_to_every_joint(env):
    """The MJCF importer leaves armature and joint friction at 0 (0.004-0.251 kg.m^2 and up to 1.74 N.m
    in the MJCF); the env sets them, and the passive damping the drive already carries is not added twice."""
    from tests.core.support.isaac_joint_model import assert_joint_model_matches_mjcf

    assert_joint_model_matches_mjcf(env)


def test_the_articulation_solver_settings_reach_physx_and_the_waist_holds_home_at_600_hz(
    env,
):
    """At the shared 600 Hz (the env is pinned to 60 Hz by default). With PhysX's default solver (a velocity iteration) the waist settled
    0.12 rad off its command here; with 0 velocity iterations it holds within 5 mrad (docs/DECISIONS.md, D)."""
    import numpy as np

    from physai.contracts import Action, GripperCommand
    from tests.core.support.isaac_joint_model import (
        assert_articulation_solver_matches_config,
    )

    assert_articulation_solver_matches_config(env)
    assert env.cfg.physics_hz == 600
    home = np.array([0.0, -0.96, 1.16, 0.0, -0.3, 0.0])
    env.reset(seed=900)
    for _ in range(40):
        obs, *_ = env.step(
            Action(joint_position=home.copy(), gripper=GripperCommand(position=1.0))
        )
    assert np.abs(np.asarray(obs.joint_state.position[:6]) - home).max() < 0.005

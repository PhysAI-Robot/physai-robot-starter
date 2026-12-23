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


BASE = "/vx300s/Geometry/base_link"
MAX_OFFSET_MM = 0.01
MAX_TILT_MRAD = 0.01


@pytest.fixture(scope="module")
def env():
    """The env of the ViperX manifest (table, cube and target included: the base overlaps the table), at the shared
    600 Hz. Contact reports are authored on the base, the table and the floor so the tests can count their contacts;
    reporting changes no dynamics."""
    from physai.config import load_manifest
    from physai.config.compat import with_overrides
    from physai.runtime import create_session
    from physai.sim.isaac import core

    original = core.IsaacSimulationCore.reset_simulation

    def with_contact_reports(self):
        import omni.usd
        from pxr import PhysxSchema

        stage = omni.usd.get_context().get_stage()
        for path in (BASE, "/World_table", "/World_ground"):
            reports = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path))
            reports.CreateThresholdAttr(0.0)
        return original(self)

    core.IsaacSimulationCore.reset_simulation = with_contact_reports
    manifest = with_overrides(
        load_manifest(
            REPO_ROOT / "configs/manifests/viperx300s_single_cube_fixed_place.yaml"
        ),
        simulator="isaac",
        policy="idle",
        seed=0,
        robot_config={"cameras": []},
    )
    try:
        session = create_session(manifest, render=False)
    finally:
        core.IsaacSimulationCore.reset_simulation = original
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


def test_the_waist_holds_home_at_the_shared_600_hz_and_the_solver_settings_reach_physx(
    env,
):
    """At the shared 600 Hz the waist holds within 5 mrad of its command with PhysX's default solver counts
    (docs/DECISIONS.md, D)."""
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


def test_the_base_stays_on_its_pose_and_touches_neither_the_table_nor_the_floor(env):
    """The base mesh overlaps the table by 2 mm. MuJoCo forms no contact between bodies welded to the world, so
    neither does the env (`filter_world_welded_contacts`); otherwise the base is pushed back 2 mm along x under a
    force that grows as 1/dt^2 (docs/DECISIONS.md, D)."""
    import numpy as np

    assert ("/vx300s/Geometry/base_link", "/World_table") in env.welded_contact_filters
    env.reset(seed=900)
    sim = env.core._sim
    dt = float(sim.get_physics_dt())
    contacts = sim.get_physics_sim_view().create_rigid_contact_view(
        BASE,
        filter_patterns=["/World_ground", "/World_table"],
        max_contact_data_count=64,
    )
    done = 0
    for substeps in (10, 100):
        while done < substeps:
            sim.step()
            done += 1
        position, quat = env.articulation.get_world_poses()
        position, quat = np.asarray(position)[0], np.asarray(quat)[0]
        assert np.abs(position).max() * 1e3 < MAX_OFFSET_MM, (substeps, position)
        # arccos(w) cannot resolve a tilt this small in float32, the vector part can
        assert 2e3 * np.linalg.norm(quat[1:]) < MAX_TILT_MRAD, (substeps, quat)
        points = np.asarray(contacts.get_contact_data(dt)[4])[0]
        assert points.tolist() == [0, 0], (substeps, points)


def test_ee_pose_is_the_mujoco_envs_for_the_same_joints(env):
    """Same forward kinematics, frame and header as the MuJoCo env, and on the gripper link the stage holds."""
    import numpy as np

    from physai.robots.viperx300s.mujoco_env import EnvConfig, ViperX300SEnv
    from tests.core.support.isaac_ee_pose import assert_ee_pose_matches

    reference = ViperX300SEnv(EnvConfig(render=False))
    try:
        offsets = [np.zeros(6), np.array([0.4, 0.3, -0.3, 0.5, 0.3, 0.5])]
        offsets.append(np.array([-0.6, 0.2, -0.4, -0.5, -0.2, -1.0]))
        assert_ee_pose_matches(env, reference, offsets)
    finally:
        reference.close()


def test_the_cube_starts_where_it_does_on_mujoco(env):
    from tests.core.support.isaac_reset_pose import assert_cube_starts_as_on_mujoco

    assert_cube_starts_as_on_mujoco(
        env,
        str(REPO_ROOT / "configs/manifests/viperx300s_single_cube_fixed_place.yaml"),
        (0, 900),
    )

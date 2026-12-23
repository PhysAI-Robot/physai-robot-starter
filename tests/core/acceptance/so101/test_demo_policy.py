import pytest
from tests.conftest import requires_assets

pytestmark = [pytest.mark.acceptance, pytest.mark.assets, pytest.mark.slow]


@requires_assets
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_core_demo_policy_picks_and_places_the_cube(seed):
    from physai.config import load_manifest
    from physai.runtime import create_session, run_episode

    manifest = load_manifest("configs/manifests/so101_single_cube_fixed_place.yaml")
    session = create_session(
        manifest.__class__(**{**manifest.__dict__, "policy": "demo"})
    )
    try:
        assert run_episode(session.runtime, seed).success
    finally:
        session.close()


@requires_assets
def test_the_cube_geometry_reads_far_at_reset_and_touching_with_the_pinch_on_the_cube():
    from physai.config import load_manifest
    from physai.runtime import create_session

    session = create_session(
        load_manifest("configs/manifests/so101_single_cube_fixed_place.yaml"),
        render=False,
    )
    try:
        env = session.runtime.robot
        env.reset(seed=0)
        assert env.robot_cube_distance == 0.01  # further than it looks
        assert env.cube_up[2] > 0.999
        arm = env.kin.joint_names
        q = env.kin.ik_pinch(env.cube_pos, (0.0, 0.0, -1.0), q_init=None).qpos
        for name, value in zip(arm, q):
            env.data.qpos[env.model.joint(name).qposadr[0]] = value
        jaw = env.model.joint("gripper")  # closed, the jaws are into a 28 mm cube
        env.data.qpos[jaw.qposadr[0]] = jaw.range[0]
        assert env.robot_cube_distance < 0.0005
    finally:
        session.close()

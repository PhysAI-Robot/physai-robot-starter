"""The SO-101's base on Isaac Sim holds still on the floor: it has no collider, as in the MJCF.

The importer gives the base four colliders where the MJCF's base geoms are visual only. On Isaac Sim 6.2.0.0 they
pressed 2.5 mm into the floor, and the contact pushed the base up that far and tilted it by 2 mrad; on 6.3.0.0 the
articulation is fixed-base and the base holds either way. Skipped wherever `isaacsim` is not installed or `OMNI_KIT_ACCEPT_EULA=YES` is not set. The scene env of a
session is used, as every probe of the agreement report does; it runs in a process of its own (one `SimulationApp` per process).
"""

import numpy as np
import pytest

from tests.conftest import requires_assets

_isaacsim = pytest.importorskip(
    "isaacsim", reason="uv sync --extra isaac installs isaacsim"
)
if not hasattr(_isaacsim, "SimulationApp"):
    pytest.skip("isaacsim package is present but empty", allow_module_level=True)

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.isaac,
    pytest.mark.slow,
    requires_assets,
]

MANIFEST = "configs/manifests/so101_single_cube_fixed_place.yaml"
MAX_Z_MM = 0.01
MAX_TILT_MRAD = 0.01


@pytest.fixture(scope="module")
def env():
    from physai.config import load_manifest
    from physai.config.compat import with_overrides
    from physai.runtime import create_session

    session = create_session(
        with_overrides(
            load_manifest(MANIFEST),
            policy="idle",
            simulator="isaac",
            robot_config={"cameras": []},
        ),
        render=False,
    )
    try:
        yield session.runtime.robot.robot._environment
    finally:
        session.close()


def _collision_shapes_per_link(env):
    from pxr import Usd, UsdPhysics

    shapes = {}
    for prim in Usd.PrimRange(
        env.stage.GetPrimAtPath(env.robot_prim_path), Usd.TraverseInstanceProxies()
    ):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            owner = prim
            while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            shapes[owner.GetName()] = shapes.get(owner.GetName(), 0) + 1
    return shapes


def test_the_base_has_no_collider_and_the_other_links_keep_theirs(env):
    shapes = _collision_shapes_per_link(env)
    assert "base_link" not in shapes
    assert shapes["shoulder_link"] == 3 and shapes["lower_arm_link"] == 3


def test_the_base_stays_on_its_pose_10_and_100_substeps_after_a_reset(env):
    env.reset(seed=900)
    sim = env.core._sim
    done = 0
    for substeps in (10, 100):
        while done < substeps:
            sim.step()
            done += 1
        position, orientation = env.articulation.get_world_poses()
        z_mm = float(np.asarray(position)[0][2]) * 1e3
        # the vector part of the (w, x, y, z) quaternion: arccos(w) cannot resolve 0.01 mrad in float32
        tilt_mrad = 2e3 * float(np.linalg.norm(np.asarray(orientation)[0][1:]))
        assert abs(z_mm) < MAX_Z_MM, (substeps, z_mm)
        assert tilt_mrad < MAX_TILT_MRAD, (substeps, tilt_mrad)


def test_the_cube_starts_where_it_does_on_mujoco(env):
    """The cube is placed 2 mm above rest, and reset()'s settling step would let it fall before the first observation."""
    from tests.core.support.isaac_reset_pose import assert_cube_starts_as_on_mujoco

    assert_cube_starts_as_on_mujoco(env, MANIFEST, (0, 900))

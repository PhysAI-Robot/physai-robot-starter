"""physai.sim.isaac.description's pure functions: no isaacsim/omni/pxr import,
so these run in the normal test suite (see the import-linter contract
confining those to physai.sim.isaac and robots.so101.isaac_env)."""

import math

import pytest

from tests.conftest import requires_assets


def test_urdf_link_name_suffixes_the_mjcf_body_name():
    from physai.sim.isaac.description import urdf_link_name

    assert urdf_link_name("gripper") == "gripper_link"
    assert urdf_link_name("wrist_camera") == "wrist_camera_link"


def test_fovy_to_focal_length_matches_the_pinhole_relation():
    from physai.sim.isaac.description import fovy_to_focal_length

    # A 90-degree vertical FOV means half-FOV is 45 degrees, so the pinhole
    # relation (aperture = 2 * focal_length * tan(fovy / 2)) reduces to
    # focal_length == aperture / 2.
    aperture = 20.955
    assert fovy_to_focal_length(90.0, vertical_aperture_mm=aperture) == pytest.approx(
        aperture / 2.0
    )

    # A narrower FOV needs a longer focal length (more "zoomed in").
    narrow = fovy_to_focal_length(30.0, vertical_aperture_mm=aperture)
    wide = fovy_to_focal_length(90.0, vertical_aperture_mm=aperture)
    assert narrow > wide

    # Round-trips through the same relation the function solves.
    fovy_deg = 62.0
    focal_length = fovy_to_focal_length(fovy_deg, vertical_aperture_mm=aperture)
    recovered = 2.0 * math.degrees(math.atan(aperture / (2.0 * focal_length)))
    assert recovered == pytest.approx(fovy_deg)


def test_fovy_to_focal_length_rejects_a_degenerate_fov():
    from physai.sim.isaac.description import fovy_to_focal_length

    with pytest.raises(ValueError, match="fovy_deg"):
        fovy_to_focal_length(0.0)
    with pytest.raises(ValueError, match="fovy_deg"):
        fovy_to_focal_length(180.0)


@requires_assets
def test_wrist_calibration_follows_the_chosen_resolution():
    """A mounted camera's pixel size is the render resolution, not the
    description's own 320x240 default: using the latter at 640x480 halved
    cx/cy/fy and misplaced the triangulated cube by ~12 cm."""
    import mujoco

    from physai.robots.description import load_robot_description
    from physai.robots.so101.isaac_env import (
        _DESCRIPTION_PATH,
        REPO_ROOT,
        IsaacEnvConfig,
        SO101IsaacEnv,
    )
    from physai.robots.so101.kinematics import ArmKinematics

    description = load_robot_description(_DESCRIPTION_PATH)
    model = mujoco.MjModel.from_xml_path(
        str(REPO_ROOT / "assets" / "so101" / description.mjcf)
    )
    base = SO101IsaacEnv.__new__(SO101IsaacEnv)  # no SimulationApp needed
    base.description, base.model = description, model
    base.data = mujoco.MjData(model)
    base.kin = ArmKinematics(model)
    mujoco.mj_forward(model, base.data)
    base.cfg = IsaacEnvConfig()

    results = {}
    for resolution, (width, height) in {
        "320x240": (320, 240),
        "640x480": (640, 480),
        "1280x720": (1280, 720),
    }.items():
        base._render_size = (width, height)
        intrinsics, _ = base.camera_calibration("wrist")
        results[resolution] = intrinsics
        assert intrinsics.cx == (width - 1) / 2.0
        assert intrinsics.cy == (height - 1) / 2.0
        assert intrinsics.fx == intrinsics.fy  # square pixels at any aspect
    # Same field of view, so the focal length scales with the image height.
    assert results["640x480"].fy == 2 * results["320x240"].fy


def test_the_isaac_camera_orientation_matches_mujoco_for_the_front_camera():
    import mujoco
    import numpy as np

    from physai.sim.isaac.scene import xyaxes_to_quat_wxyz
    from physai.sim.mujoco import SingleCubePlaceSceneConfig

    xyaxes = SingleCubePlaceSceneConfig().front_cam_xyaxes
    x_axis, y_axis = np.asarray(xyaxes[:3]), np.asarray(xyaxes[3:])
    x_axis, y_axis = x_axis / np.linalg.norm(x_axis), y_axis / np.linalg.norm(y_axis)
    rotation = np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)], axis=1)
    expected = np.zeros(4)
    mujoco.mju_mat2Quat(expected, rotation.reshape(9))

    got = np.asarray(xyaxes_to_quat_wxyz(xyaxes))

    # q and -q are the same rotation
    assert min(np.abs(got - expected).max(), np.abs(got + expected).max()) < 1e-9


def test_isaac_config_rejects_what_it_cannot_build():
    import pytest

    from physai.robots.so101.isaac_env import IsaacEnvConfig
    from physai.sim.mujoco import (
        SingleCubePlaceSceneConfig,
        SortingMinimalSceneConfig,
    )

    with pytest.raises(ValueError, match="single-cube"):
        IsaacEnvConfig(scene=SortingMinimalSceneConfig())
    with pytest.raises(ValueError, match="camera_resolution"):
        IsaacEnvConfig(
            scene=SingleCubePlaceSceneConfig(camera_resolution="640x480"),
        )


@pytest.mark.parametrize(
    "manifest_path",
    ["configs/manifests/so101_single_cube_fixed_place.yaml"],
)
def test_single_cube_manifests_build_a_config_for_either_simulator(manifest_path):
    """One manifest describes the environment for both engines, so every robot
    config key it sets must be a field of each env config."""
    from dataclasses import fields

    from physai.config import load_manifest
    from physai.config.compat import with_overrides
    from physai.robots import create_env_config

    manifest = load_manifest(manifest_path)
    isaac = with_overrides(manifest, simulator="isaac")
    assert isaac.simulator == "isaac"
    accepted = {f.name for f in fields(create_env_config("so101", simulator="isaac"))}
    assert set(isaac.robots[0].config) <= accepted


def test_clear_stale_imports_removes_only_this_robots_output(tmp_path):
    """The importer never overwrites and gives up after 1000 copies, so a stale cache stops every Isaac start."""
    from physai.sim.isaac.description import _clear_stale_imports

    for name in (
        "so101",
        "so101_1",
        "so101_999",
        "so101_debug",
        "other",
    ):
        (tmp_path / name).mkdir()
    (tmp_path / "so101_2").write_text("a file, not an import", encoding="utf-8")
    _clear_stale_imports(tmp_path, "so101")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "other",
        "so101_2",
        "so101_debug",
    ]


def test_current_usd_follows_the_stamp_and_the_isaac_sim_version(tmp_path, monkeypatch):
    """Runs read the USD fetch_assets wrote; a missing file or another Isaac Sim version means fetch again."""
    import importlib.metadata
    import json

    from physai.robots.description import RobotDescription
    from physai.sim.isaac.description import current_usd, usd_dir

    desc = RobotDescription(urdf="robot.urdf", mjcf="robot.xml", ee_site="ee")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "6.2.0.0")
    assert current_usd(desc, tmp_path) is None
    folder = usd_dir(tmp_path)
    (folder / "robot").mkdir(parents=True)
    stamp = folder / "robot.json"
    stamp.write_text(
        json.dumps({"isaacsim": "6.2.0.0", "usd": "robot/robot.usda"}), encoding="utf-8"
    )
    assert current_usd(desc, tmp_path) is None  # the stamp is there, the file is not
    (folder / "robot" / "robot.usda").write_text("#usda 1.0", encoding="utf-8")
    assert current_usd(desc, tmp_path) == folder / "robot" / "robot.usda"
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "6.3.0.0")
    assert current_usd(desc, tmp_path) is None


_TWO_BODY_MJCF = """
<mujoco>
  <asset>
    <mesh name="plate" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
    <mesh name="motor" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
    <mesh name="cover" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
  </asset>
  <worldbody>
    <body name="base">
      <geom type="mesh" mesh="plate" contype="0" conaffinity="0" group="2"/>
      <geom type="mesh" mesh="motor" contype="0" conaffinity="0" group="2"/>
      <geom type="mesh" mesh="cover" contype="0" conaffinity="0" group="2"/>
      <geom type="mesh" mesh="cover" contype="1" conaffinity="1" group="3"/>
      <geom type="box" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
      <body name="arm">
        <joint type="hinge"/>
        <geom type="mesh" mesh="plate" contype="0" conaffinity="2" group="3"/>
        <geom type="mesh" mesh="motor" contype="1" conaffinity="0" group="3"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_a_mesh_none_of_whose_geoms_collide_is_listed_by_body():
    import mujoco

    from physai.sim.isaac.description import MJCF_MESH_GEOM, noncolliding_meshes

    assert MJCF_MESH_GEOM == mujoco.mjtGeom.mjGEOM_MESH
    model = mujoco.MjModel.from_xml_string(_TWO_BODY_MJCF)
    # `cover` has a visual geom and a colliding one on the base, so it is not listed; the box is no mesh;
    # on `arm` a geom collides when either of contype and conaffinity is set
    assert noncolliding_meshes(model) == {"base": {"plate", "motor"}}


def test_the_usd_collision_wrapper_of_a_mesh_the_mjcf_never_collides_is_switched_off():
    import mujoco

    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    from physai.sim.isaac.description import apply_mjcf_collision

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.Scope.Define(stage, "/robot/Geometry")
    UsdGeom.Xform.Define(stage, "/robot/Geometry/base_link")
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/robot/Geometry/base_link"))
    for name in ("plate", "motor", "cover"):
        UsdGeom.Xform.Define(stage, f"/robot/Geometry/base_link/{name}_1")
        mesh = UsdGeom.Mesh.Define(stage, f"/robot/Geometry/base_link/{name}_1/{name}")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        # the visual copy has no collision API and must stay as it is
        UsdGeom.Xform.Define(stage, f"/robot/Geometry/base_link/{name}")
    UsdGeom.Xform.Define(stage, "/robot/Geometry/base_link/arm_link")
    UsdPhysics.RigidBodyAPI.Apply(
        stage.GetPrimAtPath("/robot/Geometry/base_link/arm_link")
    )
    UsdGeom.Xform.Define(stage, "/robot/Geometry/base_link/arm_link/plate_1")
    UsdPhysics.CollisionAPI.Apply(
        UsdGeom.Mesh.Define(
            stage, "/robot/Geometry/base_link/arm_link/plate_1/plate"
        ).GetPrim()
    )

    off = apply_mjcf_collision(stage, mujoco.MjModel.from_xml_string(_TWO_BODY_MJCF))

    assert sorted(off) == [
        "/robot/Geometry/base_link/motor_1",
        "/robot/Geometry/base_link/plate_1",
    ]
    active = {
        str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
    }
    assert "/robot/Geometry/base_link/cover_1/cover" in active
    assert "/robot/Geometry/base_link/arm_link/plate_1/plate" in active
    assert stage.GetPrimAtPath("/robot/Geometry/base_link/plate").IsActive()


_WELDED_MJCF = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="base_link">
      <geom type="box" size="0.05 0.05 0.05" contype="0" conaffinity="0"/>
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="shoulder_link" pos="0 0 0.1">
        <joint name="shoulder" type="hinge" axis="0 0 1"/>
        <geom type="box" size="0.02 0.02 0.02"/>
      </body>
    </body>
    <body name="cover" pos="0.5 0 0">
      <geom type="box" size="0.05 0.05 0.05" contype="0" conaffinity="0"/>
    </body>
    <body name="table" pos="0.3 0 0">
      <geom type="box" size="0.1 0.1 0.01"/>
    </body>
    <body name="cube" pos="0.3 0 0.05">
      <freejoint/>
      <geom type="box" size="0.02 0.02 0.02"/>
    </body>
  </worldbody>
</mujoco>
"""


def _welded_stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.Scope.Define(stage, "/robot/Geometry")
    for path in (
        "/robot/Geometry/base_link",
        "/robot/Geometry/base_link/shoulder_link",
    ):
        UsdGeom.Xform.Define(stage, path)
        UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(path))
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/shape")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    for path in ("/World_ground", "/World_table"):  # static colliders of the scene
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, path).GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/World_cube").GetPrim()  # a body that moves
    UsdPhysics.CollisionAPI.Apply(cube)
    UsdPhysics.RigidBodyAPI.Apply(cube)
    UsdGeom.Mesh.Define(stage, "/World_visual")  # no collision: not a collider
    return stage


def test_the_bodies_welded_to_the_world_that_collide_are_listed():
    import mujoco

    from physai.sim.isaac.description import welded_collider_bodies

    model = mujoco.MjModel.from_xml_string(_WELDED_MJCF)
    # the shoulder moves, the cover and the cube's free joint make them no welded collider, the world body is left out
    assert welded_collider_bodies(model) == ["base_link", "table"]


def test_the_static_colliders_of_the_scene_are_the_colliders_of_no_rigid_body():
    from physai.sim.isaac.description import static_colliders

    stage = _welded_stage()

    assert static_colliders(stage, "/robot") == ["/World_ground", "/World_table"]


def test_a_welded_robot_link_is_filtered_against_the_static_colliders_only():
    import mujoco
    from pxr import UsdPhysics

    from physai.sim.isaac.description import filter_world_welded_contacts

    stage = _welded_stage()
    model = mujoco.MjModel.from_xml_string(_WELDED_MJCF)

    pairs = filter_world_welded_contacts(stage, model, "/robot")

    base = "/robot/Geometry/base_link"
    assert pairs == [(base, "/World_ground"), (base, "/World_table")]
    rel = UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(base)).GetFilteredPairsRel()
    assert [str(t) for t in rel.GetTargets()] == ["/World_ground", "/World_table"]
    # a link that moves, and the cube, are left alone; the table is no part of the robot
    for path in (f"{base}/shoulder_link", "/World_cube", "/World_table"):
        assert not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.FilteredPairsAPI)


def test_the_switch_is_on_by_default_for_both_arms():
    from physai.robots.so101.isaac_env import IsaacEnvConfig
    from physai.robots.viperx300s.isaac_env import ViperX300SIsaacEnvConfig

    assert IsaacEnvConfig().filter_world_welded_contacts is True
    assert ViperX300SIsaacEnvConfig().filter_world_welded_contacts is True

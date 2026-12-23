"""The Isaac env's `ee_pose` against the MuJoCo env's for the same joints, and against the gripper link the stage holds."""

import mujoco
import numpy as np

STAGE_MAX_MM = 0.1
STAGE_MAX_MRAD = 1.0


def _matrix(wxyz) -> np.ndarray:
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(wxyz, dtype=np.float64))
    return matrix.reshape(3, 3)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.sqrt(2.0))  # radians, for small angles


def assert_ee_pose_matches(env, mujoco_env, offsets) -> None:
    """Drive the arm to HOME plus each of `offsets` and compare the three poses there."""
    from isaacsim.core.experimental.prims import RigidPrim

    from physai.contracts import Action, GripperCommand
    from physai.sim.isaac.description import _geometry_subpath

    model, kin = env.model, env.kin
    body = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, model.site_bodyid[kin.site_id]
    )
    root = env.stage.GetDefaultPrim().GetName()
    link = RigidPrim(f"/{root}/Geometry/{_geometry_subpath(env.stage, body)}")

    observation = env.reset(seed=900)
    home = np.array(observation.joint_state.position[: len(kin.joint_names)])
    for offset in offsets:
        action = Action(
            joint_position=home + offset, gripper=GripperCommand(position=1.0)
        )
        for _ in range(30):
            observation, *_ = env.step(action)
        pose = observation.ee_pose

        mujoco_env.reset(seed=900)
        positions = observation.joint_state.position[: len(kin.joint_names)]
        for name, value in zip(kin.joint_names, positions):
            joint = mujoco.mj_name2id(mujoco_env.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            mujoco_env.data.qpos[mujoco_env.model.jnt_qposadr[joint]] = value
        mujoco.mj_forward(mujoco_env.model, mujoco_env.data)
        reference = mujoco_env.observe().ee_pose

        # `kin.fk` stamps the pose with the wall clock, on MuJoCo too, so only its kind can be compared
        assert pose.header.frame_id == reference.header.frame_id == "base"
        assert abs(pose.header.stamp - reference.header.stamp) < 60
        np.testing.assert_allclose(
            pose.pose.position.as_array(),
            reference.pose.position.as_array(),
            atol=1e-9,
        )
        rotation = pose.pose.orientation.to_matrix()
        assert _angle(rotation, reference.pose.orientation.to_matrix()) < 1e-9

        link_position, link_quat = (np.asarray(v)[0] for v in link.get_world_poses())
        link_rotation = _matrix(link_quat)
        site_position = link_position + link_rotation @ model.site_pos[kin.site_id]
        site_rotation = link_rotation @ _matrix(model.site_quat[kin.site_id])
        off_mm = 1e3 * np.linalg.norm(pose.pose.position.as_array() - site_position)
        off_mrad = 1e3 * _angle(rotation, site_rotation)
        print(
            f"ee_pose against the stage's {body}: {off_mm:.4f} mm, {off_mrad:.4f} mrad"
        )
        assert off_mm < STAGE_MAX_MM
        assert off_mrad < STAGE_MAX_MRAD

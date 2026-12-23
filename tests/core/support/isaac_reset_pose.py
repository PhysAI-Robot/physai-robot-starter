"""The cube an Isaac env's reset leaves is where the MuJoCo env's reset leaves it, so a planner reads the same pose;
and the task's geometry (`cube_up`, `robot_cube_distance`) reads the same from both for the same state."""

import numpy as np

MAX_OFFSET_MM = 0.1


def assert_cube_starts_as_on_mujoco(env, manifest_path: str, seeds) -> None:
    from physai.config import load_manifest
    from physai.config.compat import with_overrides
    from physai.runtime import create_session

    manifest = with_overrides(
        load_manifest(manifest_path), simulator="mujoco", policy="idle", seed=0
    )
    session = create_session(manifest, render=False)
    try:
        reference = session.runtime.robot
        for seed in seeds:
            reference.reset(seed=seed)
            env.reset(seed=seed)
            offset = 1e3 * np.linalg.norm(env.cube_pos - reference.cube_pos)
            assert offset < MAX_OFFSET_MM, (seed, env.cube_pos, reference.cube_pos)
            quat = np.asarray(env._cube_body.get_world_poses()[1])[0]
            np.testing.assert_allclose(np.abs(quat), [1, 0, 0, 0], atol=1e-6)
        _assert_same_cube_geometry(env, reference)
    finally:
        session.close()


def _assert_same_cube_geometry(env, reference) -> None:
    """The arm over, beside and on the cube: the same state in both models, the same two readings."""
    arm = [env.model.joint(name).qposadr[0] for name in env.kin.joint_names]
    home = reference.data.qpos[arm].copy()
    # Closed jaws: open, the ViperX 300 S's fingers straddle the cube without coming near it.
    for index in range(reference.model.njnt):
        joint = reference.model.joint(index)
        if joint.name not in env.kin.joint_names and joint.qpos0.size == 1:
            reference.data.qpos[joint.qposadr[0]] = min(joint.range, key=abs)
    distances = []
    for height in (0.1, 0.02, 0.0):
        above = reference.cube_pos + np.array([0.0, 0.0, height])
        q = env.kin.ik_pinch(above, (0.0, 0.0, -1.0), q_init=home).qpos
        for side in (env, reference):
            side.data.qpos[:] = reference.data.qpos
            side.data.qpos[arm] = q
        np.testing.assert_allclose(env.cube_up, reference.cube_up, atol=1e-9)
        distances.append(reference.robot_cube_distance)
        assert abs(env.robot_cube_distance - distances[-1]) < 1e-9, height
    assert distances[0] > 0.005 > distances[-1], distances

"""The cube an Isaac env's reset leaves is where the MuJoCo env's reset leaves it, so a planner reads the same pose."""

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
    finally:
        session.close()

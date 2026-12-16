"""ViperX 300 S on Genesis physics against MuJoCo. Skipped without `genesis` and a GPU."""

import importlib.util

import mujoco
import numpy as np
import pytest
from tests.conftest import requires_viperx300s_assets

if importlib.util.find_spec("genesis") is None:
    # Not importorskip: collection must not import an engine (docs/DECISIONS.md, I).
    pytest.skip(
        "uv sync --extra genesis installs genesis-world", allow_module_level=True
    )

from physai.contracts import Action  # noqa: E402
from physai.robots.viperx300s.genesis_env import ViperX300SGenesisEnv  # noqa: E402
from physai.robots.viperx300s.mujoco_env import (  # noqa: E402
    HOME_QPOS,
    EnvConfig,
    ViperX300SEnv,
)

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.genesis,
    pytest.mark.slow,
    requires_viperx300s_assets,
]


def _run(env, steps=40):
    env.reset(seed=3)
    action = Action(joint_position=HOME_QPOS + 0.2)
    for _ in range(steps):
        observation = env.step(action)[0]
    return observation.joint_state.position.copy(), env.cube_pos.copy()


@pytest.fixture(scope="module")
def env():
    env = ViperX300SGenesisEnv(EnvConfig(render=False))
    yield env
    env.close()


def test_genesis_physics_tracks_mujoco(env):
    reference = ViperX300SEnv(EnvConfig(render=False))
    expected, expected_cube = _run(reference)
    actual, cube = _run(env)
    reference.close()
    assert np.abs(actual - expected).max() < 0.02
    assert np.abs(cube - expected_cube).max() < 0.005
    assert env.robot_spec.metadata["simulator"] == "genesis"


def test_gravity_is_compensated_on_the_arm_and_not_on_the_cube(env):
    env.reset(seed=3)
    cube = env.model.jnt_qposadr[env.model.body("cube").jntadr[0]]
    env.data.qpos[cube + 2] += 0.3
    mujoco.mj_forward(env.model, env.data)
    start = env.cube_pos[2]
    # Push the lifted cube into Genesis: a reset pushes what MuJoCo's reset left in `data`.
    env._genesis_entities[1].set_qpos(
        env.data.qpos[cube : cube + 7].astype(np.float32), zero_velocity=True
    )
    for _ in range(4):
        env.step_simulation()
    assert start - env.cube_pos[2] > 0.05, "the cube did not fall"
    for _ in range(90):
        env.step_simulation()
    assert np.abs(env.data.qpos[env.arm_qadr] - HOME_QPOS).max() < 0.005, "the arm sags"


def test_the_coupled_finger_follows_the_driven_one(env):
    env.reset(seed=3)
    env.data.ctrl[env.grip_act_id] = env.gripper_to_joint(0.3)
    for _ in range(60):
        env.step_simulation()
    left, right = env.data.qpos[env.grip_qadr], env.data.qpos[env.right_grip_qadr]
    assert left < env.gripper_to_joint(0.5)
    assert abs(left + right) < 0.001


def test_an_episode_repeats_exactly_whatever_ran_before_it(env):
    joints, cube = _run(env)
    env.reset(seed=5)
    for _ in range(10):
        env.step(Action(joint_position=HOME_QPOS - 0.2))
    again, cube_again = _run(env)
    np.testing.assert_array_equal(again, joints)
    np.testing.assert_array_equal(cube_again, cube)


@pytest.mark.parametrize("simulator", ["mujoco", "genesis"])
def test_render_genesis_attaches_the_genesis_renderer(simulator):
    from physai.robots.registry import create_robot
    from physai.sim.genesis.render import GenesisRenderer

    robot = create_robot(
        "viperx300s", simulator=simulator, renderer="genesis", render=True
    )
    env = robot._environment
    try:
        assert type(env.renderer) is GenesisRenderer
        env.reset(seed=0)
        frame = env.renderer.render("wrist")
        assert frame.dtype == np.uint8 and frame.std() > 10
    finally:
        env.close()

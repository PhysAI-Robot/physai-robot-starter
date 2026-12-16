"""Genesis physics and rendering against MuJoCo, on the SO-101 scene.

Skipped without `genesis` (`uv sync --extra genesis` installs it) and a GPU.
"""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import requires_assets

if importlib.util.find_spec("genesis") is None:
    # Not importorskip: collection must not import an engine (docs/DECISIONS.md, I).
    pytest.skip(
        "uv sync --extra genesis installs genesis-world", allow_module_level=True
    )

from physai.contracts import Action, GripperCommand  # noqa: E402
from physai.robots.so101.genesis_env import SO101GenesisEnv  # noqa: E402
from physai.robots.so101.mujoco_env import HOME_QPOS, EnvConfig, SO101Env  # noqa: E402

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.genesis,
    pytest.mark.slow,
    requires_assets,
]


def _run(env, steps=40):
    env.reset(seed=3)
    action = Action(joint_position=HOME_QPOS + [0.1, 0.0, -0.1, 0.0, 0.0])
    for _ in range(steps):
        observation = env.step(action)[0]
    return observation.joint_state.position.copy(), env.cube_pos.copy()


@pytest.fixture(scope="module")
def env():
    env = SO101GenesisEnv(EnvConfig(render=False))
    yield env
    env.close()


def test_genesis_physics_tracks_mujoco(env):
    reference = SO101Env(EnvConfig(render=False))
    expected, expected_cube = _run(reference)
    actual, cube = _run(env)
    reference.close()
    assert np.abs(actual[:5] - expected[:5]).max() < 0.02
    assert np.abs(cube - expected_cube).max() < 0.005
    assert env.robot_spec.metadata["simulator"] == "genesis"


def test_genesis_physics_resets_to_the_seeded_layout(env):
    env.reset(seed=3)
    first = env.cube_pos.copy()
    env.step(Action(joint_position=HOME_QPOS, gripper=GripperCommand(position=1.0)))
    env.reset(seed=3)
    assert env.cube_pos == pytest.approx(first)


def test_an_episode_repeats_exactly_whatever_ran_before_it(env):
    joints, cube = _run(env)
    env.reset(seed=5)
    for _ in range(10):
        env.step(Action(joint_position=HOME_QPOS - 0.2))
    again, cube_again = _run(env)
    np.testing.assert_array_equal(again, joints)
    np.testing.assert_array_equal(cube_again, cube)


def test_genesis_rejects_domain_randomization():
    from physai.sim.mujoco import DomainRandomizationConfig

    with pytest.raises(ValueError, match="does not support domain_randomization"):
        SO101GenesisEnv(
            EnvConfig(
                render=False,
                domain_randomization=DomainRandomizationConfig(enabled=True),
            )
        )


def test_genesis_needs_its_solver_options():
    from physai.robots.so101.scene import scene_defaults

    description = scene_defaults()["description"]
    without = replace(description, sim_overrides={})
    cfg = EnvConfig(render=False)
    cfg = replace(cfg, scene=replace(cfg.scene, description=without))
    with pytest.raises(ValueError, match="sim_overrides.genesis"):
        SO101GenesisEnv(cfg)


def test_genesis_draws_the_robot_the_cube_and_a_moved_target():
    import mujoco

    from physai.sim.genesis.render import GenesisRenderer

    env = SO101Env(EnvConfig(render=False))
    env.reset(seed=3)
    scene = env.cfg.scene
    renderer = GenesisRenderer(
        env.spec,
        env.model,
        env.data,
        robot_dir=Path(scene.robot_xml).parent,
        width=scene.camera_width,
        height=scene.camera_height,
        view=scene.video_view,
    )
    try:
        frame = renderer.render("front")
        assert frame.shape == (scene.camera_height, scene.camera_width, 3)
        assert frame.dtype == np.uint8
        red, green, blue = (frame[..., i].astype(int) for i in range(3))
        assert ((red > 120) & (red > 2 * green)).sum() > 50, "no red cube"
        assert ((red > 150) & (green > 120) & (blue < 80)).sum() > 200, "no yellow arm"

        env.data.qpos[env.arm_qadr[0]] += 0.6
        mujoco.mj_forward(env.model, env.data)
        turned = renderer.render("front")
        assert (np.abs(turned.astype(int) - frame).sum(-1) > 60).sum() > 500

        pad = env.model.geom("target_pad").id
        env.model.geom_pos[pad][1] += 0.08
        moved = renderer.render("front")
        assert (np.abs(moved.astype(int) - turned).sum(-1) > 60).sum() > 100
    finally:
        renderer.close()
        env.close()


@pytest.mark.parametrize("simulator", ["mujoco", "genesis"])
def test_render_genesis_attaches_the_genesis_renderer(simulator):
    from physai.robots.registry import create_robot
    from physai.sim.genesis.render import GenesisRenderer

    robot = create_robot("so101", simulator=simulator, renderer="genesis", render=True)
    env = robot._environment
    try:
        assert type(env.renderer) is GenesisRenderer
    finally:
        env.close()

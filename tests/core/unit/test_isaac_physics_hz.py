"""Isaac's physics step comes from the scene's MuJoCo timestep unless a config sets one."""

from dataclasses import replace

import pytest

from physai.robots import create_env_config
from physai.robots.so101.isaac_env import IsaacEnvConfig
from physai.robots.so101.scene import scene_defaults
from physai.robots.viperx300s.isaac_env import ViperX300SIsaacEnvConfig
from physai.sim.mujoco.scenes import SingleCubePlaceSceneConfig
from tests.conftest import requires_assets


@requires_assets
def test_physics_hz_follows_the_scene_timestep_and_an_explicit_value_wins():
    scene = SingleCubePlaceSceneConfig(**scene_defaults())
    assert IsaacEnvConfig(scene=scene).physics_hz == 600  # the scene's default, 1/600 s
    assert IsaacEnvConfig(scene=replace(scene, timestep=0.002)).physics_hz == 500
    assert IsaacEnvConfig(scene=scene, physics_hz=120).physics_hz == 120
    assert IsaacEnvConfig().physics_hz == 600  # no scene: the default timestep


def test_the_default_timestep_gives_a_control_period_of_exactly_one_30th_of_a_second():
    from physai.sim.mujoco.scenes.common import DEFAULT_TIMESTEP

    substeps = round((1 / 30) / DEFAULT_TIMESTEP)
    assert substeps == 20
    assert substeps * DEFAULT_TIMESTEP == pytest.approx(1 / 30, abs=1e-15)
    assert substeps / IsaacEnvConfig().physics_hz == pytest.approx(1 / 30, abs=1e-15)


def test_the_viperx_isaac_env_is_pinned_to_60_hz_whatever_the_scene_timestep_is():
    """A documented exception (docs/DECISIONS.md, D): at 600 Hz test_held_cube[viperx300s-isaac] fails on seed 0
    and, with PhysX's default solver, the waist settles 0.12 rad off its command. Removing or changing the pin
    must be a decision."""
    scene = SingleCubePlaceSceneConfig(**scene_defaults())
    assert ViperX300SIsaacEnvConfig().physics_hz == 60
    assert ViperX300SIsaacEnvConfig(scene=scene).physics_hz == 60
    assert (
        ViperX300SIsaacEnvConfig(scene=replace(scene, timestep=0.002)).physics_hz == 60
    )
    assert create_env_config("viperx300s", simulator="isaac").physics_hz == 60


def test_the_isaac_articulation_solver_settings_are_the_documented_ones():
    """The SO-101 runs PhysX's default counts (None). The ViperX 300 S runs 4 position and 0 velocity iterations:
    with PhysX's default (32 and 1) its waist is left off its command by an offset that grows as 1/dt^2
    (docs/DECISIONS.md, D)."""
    assert IsaacEnvConfig().articulation_position_iterations is None
    assert IsaacEnvConfig().articulation_velocity_iterations is None
    config = ViperX300SIsaacEnvConfig()
    assert config.articulation_position_iterations == 4
    assert config.articulation_velocity_iterations == 0

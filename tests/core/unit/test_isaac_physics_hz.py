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


def test_the_viperx_isaac_env_takes_the_scene_timestep_like_the_other_engines():
    scene = SingleCubePlaceSceneConfig(**scene_defaults())
    assert ViperX300SIsaacEnvConfig(scene=scene).physics_hz == 600
    assert (
        ViperX300SIsaacEnvConfig(scene=replace(scene, timestep=0.002)).physics_hz == 500
    )
    assert create_env_config("viperx300s", simulator="isaac").physics_hz == 600


def test_the_isaac_articulation_solver_runs_physx_default_counts_for_both_arms():
    """None leaves the counts PhysX authors itself (docs/DECISIONS.md, D)."""
    for config in (IsaacEnvConfig(), ViperX300SIsaacEnvConfig()):
        assert config.articulation_position_iterations is None
        assert config.articulation_velocity_iterations is None

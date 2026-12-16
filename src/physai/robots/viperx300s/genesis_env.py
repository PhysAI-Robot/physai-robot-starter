"""ViperX 300 S on Genesis physics: the MuJoCo env, stepped by Genesis' rigid solver."""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property
from pathlib import Path

from ...sim.genesis.core import GenesisPhysics
from ..base import RobotSpec
from .mujoco_env import EnvConfig, ViperX300SEnv


class ViperX300SGenesisEnv(GenesisPhysics, ViperX300SEnv):
    def __init__(self, cfg: EnvConfig | None = None) -> None:
        super().__init__(cfg)
        self._start_genesis(Path(self.cfg.scene.robot_xml).parent)

    @cached_property
    def robot_spec(self) -> RobotSpec:
        spec = ViperX300SEnv.robot_spec.func(self)
        return replace(spec, metadata={**spec.metadata, "simulator": "genesis"})

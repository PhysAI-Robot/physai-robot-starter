"""Newton's solver runs the friction options of each robot's MuJoCo model.

No GPU and no engine import: `newton` and `warp` are stand-ins that record the solver's arguments.
"""

import importlib
import sys
from unittest.mock import MagicMock

import mujoco
import pytest

from tests.conftest import requires_assets, requires_viperx300s_assets

ROBOTS = [
    pytest.param("so101", "SO101", marks=requires_assets, id="so101"),
    pytest.param(
        "viperx300s", "ViperX300S", marks=requires_viperx300s_assets, id="viperx300s"
    ),
]


@pytest.mark.parametrize("robot,prefix", ROBOTS)
def test_newton_solver_runs_the_mujoco_models_options(robot, prefix, monkeypatch):
    package = f"physai.robots.{robot}"
    mujoco_env = importlib.import_module(f"{package}.mujoco_env")
    newton_env = importlib.import_module(f"{package}.newton_env")
    env_class = getattr(mujoco_env, f"{prefix}Env")
    config = importlib.import_module(package).EnvConfig
    reference = env_class(config(render=False))

    newton, warp = MagicMock(), MagicMock()
    builder = newton.ModelBuilder.return_value
    builder.finalize.return_value.joint_coord_count = reference.model.nq
    monkeypatch.setitem(sys.modules, "newton", newton)
    monkeypatch.setitem(sys.modules, "warp", warp)
    getattr(newton_env, f"{prefix}NewtonEnv")(config(render=False)).close()

    options = newton.solvers.SolverMuJoCo.call_args.kwargs
    opt = reference.model.opt
    assert mujoco.mjtCone(options["cone"]) == mujoco.mjtCone(opt.cone)
    assert options["impratio"] == opt.impratio
    assert options["noslip_iterations"] == opt.noslip_iterations
    reference.close()

"""The check both Isaac envs' acceptance tests share: PhysX holds the MJCF's joint model."""

import mujoco
import numpy as np
import pytest


def assert_joint_model_matches_mjcf(env) -> None:
    """Read armature, joint friction and viscous damping back from PhysX and compare each dof with the MJCF.

    The velocity damping PhysX applies is the drive damping plus the viscous coefficient; MuJoCo's is the
    joint's `damping` plus the position actuator's `kv`.
    """
    articulation, model = env.articulation, env.model
    armature = np.asarray(articulation.get_dof_armatures())[0]
    static, dynamic, viscous = (
        np.asarray(x)[0] for x in articulation.get_dof_friction_properties()
    )
    drive_damping = np.asarray(articulation.get_dof_gains()[1])[0]
    assert (
        armature.max() > 0 and static.max() > 0
    )  # a model with nothing to apply proves nothing
    for i, dof in enumerate(env.dof_names):
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, env._mujoco_joint_name(dof)
        )
        adr = model.jnt_dofadr[joint]
        kv = sum(
            -model.actuator_biasprm[a, 2]
            for a in range(model.nu)
            if model.actuator_trnid[a, 0] == joint
        )
        assert armature[i] == pytest.approx(model.dof_armature[adr], rel=1e-6), dof
        assert static[i] == pytest.approx(model.dof_frictionloss[adr], rel=1e-6), dof
        assert dynamic[i] == pytest.approx(model.dof_frictionloss[adr], rel=1e-6), dof
        assert drive_damping[i] + viscous[i] == pytest.approx(
            model.dof_damping[adr] + kv, rel=1e-6
        ), dof


def assert_articulation_solver_matches_config(env) -> None:
    """The per-articulation iteration counts PhysX holds are the config's."""
    env.reset(seed=900)
    position, velocity = (
        np.asarray(x).reshape(-1)
        for x in env.articulation.get_solver_iteration_counts()
    )
    cfg = env.cfg
    # None leaves PhysX's default counts, 32 position and 1 velocity.
    want_position = cfg.articulation_position_iterations
    want_velocity = cfg.articulation_velocity_iterations
    assert position[0] == (32 if want_position is None else want_position)
    assert velocity[0] == (1 if want_velocity is None else want_velocity)

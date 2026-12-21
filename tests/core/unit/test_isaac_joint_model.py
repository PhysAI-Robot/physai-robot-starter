"""`apply_joint_model` on a stand-in articulation (no Isaac Sim): what it sets and what it leaves."""

import numpy as np
import pytest

from physai.sim.isaac.description import apply_joint_model


class _Articulation:
    dof_names = ("a", "b", "c")

    def __init__(self):
        self.armature = np.zeros((1, 3))
        self.friction = [np.zeros((1, 3)) for _ in range(3)]
        self.drive_damping = np.array([[2.0, 0.0, 5.0]])

    def get_dof_armatures(self):
        return self.armature

    def get_dof_friction_properties(self):
        return tuple(self.friction)

    def get_dof_gains(self):
        return np.zeros((1, 3)), self.drive_damping

    def set_dof_armatures(self, value):
        self.armature = value

    def set_dof_friction_properties(self, static, dynamic, viscous):
        self.friction = [static, dynamic, viscous]


def test_armature_and_friction_are_set_and_the_drive_damping_is_not_counted_twice():
    art = _Articulation()
    # a: 2.6 of velocity damping, 2.0 already in the drive; b: 0.5, none in the drive;
    # c: 4.0, but the drive already has 5.0 (the viscous term never goes below 0)
    apply_joint_model(
        art, {"a": (0.1, 0.2, 2.6), "b": (0.0, 0.0, 0.5), "c": (0.3, 0.4, 4.0)}
    )
    static, dynamic, viscous = art.friction
    assert art.armature[0].tolist() == [0.1, 0.0, 0.3]
    assert static[0].tolist() == dynamic[0].tolist() == [0.2, 0.0, 0.4]
    assert viscous[0] == pytest.approx([0.6, 0.5, 0.0])


def test_a_joint_the_articulation_lacks_is_an_error_and_unnamed_joints_keep_their_values():
    art = _Articulation()
    art.armature[0, 2] = 7.0
    with pytest.raises(KeyError, match="nope"):
        apply_joint_model(art, {"nope": (1.0, 1.0, 1.0)})
    apply_joint_model(art, {"a": (0.1, 0.0, 0.0)})
    assert art.armature[0].tolist() == [0.1, 0.0, 7.0]

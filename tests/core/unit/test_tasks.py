from typing import ClassVar

import numpy as np


class FakeSingleCubePlaceBackend:
    cube_pos = np.array([0.2, 0.0, 0.034])
    target_pos = np.array([0.2, 0.0, 0.021])
    ee_pos = np.array([0.2, 0.0, 0.08])
    table_top = 0.02
    cube_half = 0.014
    cube_up = np.array([0.0, 0.0, 1.0])
    robot_cube_distance = 0.01


def _tipped(degrees):
    angle = np.radians(degrees)
    return np.array([np.sin(angle), 0.0, np.cos(angle)])


def test_a_placed_cube_stands_upright_and_has_been_let_go():
    from physai.tasks import SingleCubePlaceTask

    task = SingleCubePlaceTask()
    for up, distance, placed in (
        (_tipped(14.0), 0.01, True),
        (_tipped(16.0), 0.01, False),
        (_tipped(90.0), 0.01, False),
        (_tipped(0.0), 0.0006, True),
        (_tipped(0.0), 0.0004, False),  # the robot is still on it
        (_tipped(0.0), -0.001, False),
    ):
        backend = FakeSingleCubePlaceBackend()
        backend.cube_up, backend.robot_cube_distance = up, distance
        assert task.evaluate(backend)["at_target"] is placed, (up, distance)


def test_single_cube_place_task_owns_metrics_and_reward():
    from physai.tasks import SingleCubePlaceTask

    task = SingleCubePlaceTask(success_xy_tol=0.04)
    backend = FakeSingleCubePlaceBackend()
    info = task.evaluate(backend)

    assert info["at_target"]
    assert info["dist_ee_cube"] > 0
    assert task.reward(backend, info) > 0


class FakeSortingBackend(FakeSingleCubePlaceBackend):
    target_color = "blue"
    cube_positions: ClassVar = {
        "red": np.array([0.25, 0.10, 0.034]),
        "blue": np.array([0.2, 0.0, 0.034]),
        "yellow": np.array([0.18, -0.08, 0.034]),
    }


def test_sorting_task_targets_the_named_color_and_ignores_the_rest():
    from physai.tasks import create_task

    task = create_task("sorting", success_xy_tol=0.04)
    backend = FakeSortingBackend()
    info = task.evaluate(backend)

    assert info["target_color"] == "blue"
    np.testing.assert_allclose(info["cube_pos"], backend.cube_positions["blue"])
    assert info["at_target"]
    assert task.reward(backend, info) > 0

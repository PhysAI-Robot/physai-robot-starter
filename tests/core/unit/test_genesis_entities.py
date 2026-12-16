"""How a scene with gravity compensation is split into Genesis entities. No Genesis needed."""

import mujoco
import pytest

from physai.sim.genesis.core import _entity_mjcfs

ARM = """
  <body name="arm" gravcomp="1"><joint name="hinge"/><geom size=".05"/></body>
"""
CUBE = """
  <body name="cube"><freejoint/><geom type="box" size=".01 .01 .01"/></body>
"""


def _scene(tmp_path, bodies):
    path = tmp_path / "scene.xml"
    path.write_text(
        f"""<mujoco><worldbody>
          <geom name="floor" type="plane" size="1 1 .1"/>
          <light mode="targetbodycom" target="arm" pos="1 0 1"/>
          {bodies}
        </worldbody>
        <actuator><position joint="hinge"/></actuator></mujoco>"""
    )
    return str(path), mujoco.MjModel.from_xml_path(str(path))


def test_a_scene_without_gravity_compensation_stays_one_entity(tmp_path):
    path, model = _scene(tmp_path, ARM.replace(' gravcomp="1"', "") + CUBE)
    with _entity_mjcfs(path, model) as parts:
        assert parts == [(path, 0.0)]


def test_the_robot_is_compensated_and_the_free_bodies_are_not(tmp_path):
    path, model = _scene(tmp_path, ARM + CUBE)
    with _entity_mjcfs(path, model) as parts:
        assert [compensation for _, compensation in parts] == [1.0, 0.0]
        robot, free = (mujoco.MjModel.from_xml_path(file) for file, _ in parts)
        assert (robot.nq, robot.nu, free.nq, free.nu) == (1, 1, 7, 0)
        assert robot.geom("floor") and free.ngeom == 1
    assert list(tmp_path.iterdir()) == [tmp_path / "scene.xml"]


@pytest.mark.parametrize(
    "bodies, message",
    [
        (CUBE + ARM, "free bodies last"),
        (
            ARM
            + ARM.replace("arm", "other")
            .replace("hinge", "loose")
            .replace(' gravcomp="1"', "")
            + CUBE,
            "all of the robot's bodies",
        ),
    ],
)
def test_what_two_entities_cannot_express_is_refused(tmp_path, bodies, message):
    path, model = _scene(tmp_path, bodies)
    with pytest.raises(ValueError, match=message):
        with _entity_mjcfs(path, model):
            pass

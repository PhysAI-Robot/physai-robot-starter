"""Where a scene's objects start each episode, and how to read them back.

An env's `reset` places the arm; the object layout of the scene it was built
for is a separate strategy chosen by the scene's `layout_kind`. The SO-101 and the
ViperX 300 S share these layouts; each robot's `layout.py` keeps its own spawn defaults. Adding a scene
with a new arrangement (another object, several targets) means adding a layout
here and naming it on the scene, not editing the environment. The order of
random-number draws is part of the contract: a seed must keep producing the
same scene (see `tests/acceptance/so101/test_object_layout.py`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import mujoco
import numpy as np

from .cube_start import CubeStart

if TYPE_CHECKING:
    from ...sim.mujoco.scenes import ManipulationSceneConfig


class LayoutConfig(Protocol):
    """The spawn fields of a robot's env config that the layouts read."""

    randomize_cube: bool
    cube_x_range: tuple[float, float]
    cube_y_range: tuple[float, float]
    randomize_target: bool
    target_x_range: tuple[float, float]
    target_y_range: tuple[float, float]
    spawn_radius_range: tuple[float, float] | None
    min_cube_target_distance: float


XY = tuple[float, float]
_UPRIGHT = [1, 0, 0, 0]

# Rejection sampling gives up after this many draws: the region is empty.
_MAX_DRAWS = 1000


def draw_xy(
    rng: np.random.Generator,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    radius_range: tuple[float, float] | None = None,
    avoid: Sequence[XY] = (),
    min_distance: float = 0.0,
) -> XY:
    """One object's xy for one episode: x first, then y.

    The order of draws is what pins a seed to a layout, in every simulator
    (`tests/core/acceptance/so101/golden_layouts.json`). With `radius_range`
    (distance from the robot base) or `min_distance` (from every point in
    `avoid`), draws repeat until the point satisfies them; without them this
    is exactly one draw.
    """
    for _ in range(_MAX_DRAWS):
        x, y = float(rng.uniform(*x_range)), float(rng.uniform(*y_range))
        if radius_range is not None and not (
            radius_range[0] <= np.hypot(x, y) <= radius_range[1]
        ):
            continue
        if any(np.hypot(x - ax, y - ay) < min_distance for ax, ay in avoid):
            continue
        return x, y
    raise ValueError(
        f"no xy in x {x_range}, y {y_range}, radius {radius_range} at least "
        f"{min_distance} m from {list(avoid)} after {_MAX_DRAWS} draws"
    )


def draw_cube_xy(rng: np.random.Generator, cfg: LayoutConfig) -> XY:
    """The single cube's xy, from an env config of either simulator."""
    return draw_xy(rng, cfg.cube_x_range, cfg.cube_y_range, cfg.spawn_radius_range)


def draw_target_xy(
    rng: np.random.Generator, cfg: LayoutConfig, cubes: Sequence[XY]
) -> XY:
    """The target pad's xy, kept `min_cube_target_distance` from every cube."""
    return draw_xy(
        rng,
        cfg.target_x_range,
        cfg.target_y_range,
        cfg.spawn_radius_range,
        cubes,
        cfg.min_cube_target_distance,
    )


# `robot_cube_distance` stops looking here: everything further reads as this.
CUBE_DISTANCE_LIMIT = 0.01


class CubeGeometry:
    """How the task's cube lies and how near the robot is to it, for an env with a MuJoCo model.

    Worked out with MuJoCo's geometry from `data.qpos` alone, never from the contacts of the
    engine that steps, so every engine reports the same thing for the same state. The env
    provides `model`, `data`, `kin` and `cube_geom_id`.
    """

    _cube_scratch: tuple[mujoco.MjData, list[int]] | None = None

    def _cube_kinematics(self) -> tuple[mujoco.MjData, list[int]]:
        """A copy of the state with its geom poses brought up to date, and the robot's geoms."""
        model = self.model
        if self._cube_scratch is None:
            root = model.body_rootid[model.site_bodyid[self.kin.site_id]]
            robot = [
                g
                for g in range(model.ngeom)
                if model.body_rootid[model.geom_bodyid[g]] == root
                and (model.geom_contype[g] or model.geom_conaffinity[g])
            ]
            self._cube_scratch = (mujoco.MjData(model), robot)
        scratch, robot = self._cube_scratch
        scratch.qpos[:] = self.data.qpos
        mujoco.mj_kinematics(model, scratch)
        return scratch, robot

    @property
    def cube_up(self) -> np.ndarray:
        """The world direction of the cube's own up axis."""
        scratch, _ = self._cube_kinematics()
        return scratch.geom_xmat[self.cube_geom_id].reshape(3, 3)[:, 2].copy()

    @property
    def robot_cube_distance(self) -> float:
        """Metres from the cube to the nearest colliding geom of the robot, up to the limit."""
        scratch, robot = self._cube_kinematics()
        cube = self.cube_geom_id
        return min(
            mujoco.mj_geomDistance(
                self.model, scratch, geom, cube, CUBE_DISTANCE_LIMIT, None
            )
            for geom in robot
        )


class ObjectLayout(ABC):
    """Places a scene's cubes and target pad, and reports the cubes' state."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._target_site = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "target_site"
        )

    @property
    def target_color(self) -> str | None:
        """The color the current episode asks for, for layouts that have one."""
        return None

    @abstractmethod
    def cube_positions(self, data: mujoco.MjData) -> dict[str, np.ndarray]:
        """Every colored cube's position; empty for a single-cube layout."""

    @abstractmethod
    def cube_pos(self, data: mujoco.MjData) -> np.ndarray:
        """The position of the cube the task is asking for."""

    @abstractmethod
    def cube_geom_id(self) -> int:
        """The collision geom of the cube the task is asking for."""

    @abstractmethod
    def _place_cubes(
        self, data: mujoco.MjData, rng: np.random.Generator, cfg: LayoutConfig
    ) -> None: ...

    @abstractmethod
    def _cube_xy(self, data: mujoco.MjData) -> list[XY]: ...

    def move_cube_start(
        self,
        data: mujoco.MjData,
        protected_xy: tuple[XY, ...],
        start: CubeStart,
        seed: int | None,
    ) -> tuple[XY, ...]:
        """Move the cube to `start`'s xy for this seed, after `reset` drew it; return
        the xy that clutter must avoid (the target first, then the cube)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support a cube start from a file"
        )

    def reset(
        self, data: mujoco.MjData, rng: np.random.Generator, cfg: LayoutConfig
    ) -> tuple[XY, ...]:
        """Place cubes, then the target pad; return the xy that clutter must avoid."""
        self._place_cubes(data, rng, cfg)
        if cfg.randomize_target:
            self._randomize_target(rng, cfg, self._cube_xy(data))
        target_xy = tuple(float(v) for v in self._model.site_pos[self._target_site][:2])
        return (target_xy, *self._cube_xy(data))

    def _randomize_target(
        self, rng: np.random.Generator, cfg: LayoutConfig, cubes: list[XY]
    ) -> None:
        target_pos = self._model.site_pos[self._target_site].copy()
        target_pos[:2] = draw_target_xy(rng, cfg, cubes)
        self._model.site_pos[self._target_site] = target_pos

    def show_target(self) -> None:
        """Draw the target pad under the target site.

        Domain randomization restores every geom position when it applies, so
        this runs after it: moving the pad any earlier left it drawn at the
        scene's default while the task scored the site.
        """
        pad = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, "target_pad")
        self._model.geom_pos[pad] = self._model.site_pos[self._target_site]


class SingleCubeLayout(ObjectLayout):
    """One cube, randomized over a rectangle."""

    def __init__(self, model: mujoco.MjModel, scene: ManipulationSceneConfig) -> None:
        super().__init__(model)
        self._scene = scene
        self._body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self._qadr = int(model.jnt_qposadr[joint])

    def cube_positions(self, data: mujoco.MjData) -> dict[str, np.ndarray]:
        return {}

    def cube_pos(self, data: mujoco.MjData) -> np.ndarray:
        return data.xpos[self._body].copy()

    def cube_geom_id(self) -> int:
        return mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")

    def _place_cubes(self, data, rng, cfg) -> None:
        cube_pos = np.array(self._scene.cube_pos, dtype=np.float64)
        if cfg.randomize_cube:
            cube_pos[:2] = draw_cube_xy(rng, cfg)
        data.qpos[self._qadr : self._qadr + 3] = cube_pos
        data.qpos[self._qadr + 3 : self._qadr + 7] = _UPRIGHT

    def _cube_xy(self, data) -> list[XY]:
        return [tuple(float(v) for v in data.qpos[self._qadr : self._qadr + 2])]

    def move_cube_start(self, data, protected_xy, start, seed):
        drawn = self._cube_xy(data)[0]
        x, y = start.apply(seed, drawn)
        data.qpos[self._qadr : self._qadr + 2] = (x, y)
        return (protected_xy[0], (x, y))


class SortingLayout(ObjectLayout):
    """Colored cubes in shuffled lateral bands; one color is asked for per episode."""

    # The lateral (y) bands the cubes are shuffled into, 6 cm apart. Three
    # bands, so a scene with more cubes than this needs its own layout.
    Y_BANDS = ((0.00, 0.02), (0.06, 0.08), (0.12, 0.14))

    def __init__(self, model: mujoco.MjModel, scene: ManipulationSceneConfig) -> None:
        super().__init__(model)
        self._scene = scene
        self._cubes: dict[str, tuple[int, int]] = {}
        for name in scene.cube_names:
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
            self._cubes[name.removeprefix("cube_")] = (
                body,
                int(model.jnt_qposadr[joint]),
            )
        self._target_color: str | None = None

    @property
    def target_color(self) -> str | None:
        return self._target_color

    def cube_positions(self, data: mujoco.MjData) -> dict[str, np.ndarray]:
        return {
            color: data.xpos[body].copy() for color, (body, _) in self._cubes.items()
        }

    def cube_pos(self, data: mujoco.MjData) -> np.ndarray:
        body, _ = self._cubes[self._target_color]
        return data.xpos[body].copy()

    def cube_geom_id(self) -> int:
        return mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_GEOM, f"cube_{self._target_color}_geom"
        )

    def _place_cubes(self, data, rng, cfg) -> None:
        base_z = self._scene.cube_pos[2]
        colors = list(self._cubes)
        rng.shuffle(colors)
        for color, (y_lo, y_hi) in zip(colors, self.Y_BANDS):
            _, qadr = self._cubes[color]
            position = np.array([0.0, 0.0, base_z], dtype=np.float64)
            if cfg.randomize_cube:
                # x, then y: the same draws as before, one pair per cube, unless a
                # radius range makes it redraw a cube that lands out of the arm's reach.
                position[:2] = draw_xy(
                    rng, cfg.cube_x_range, (y_lo, y_hi), cfg.spawn_radius_range
                )
            else:
                position[0] = self._scene.cube_pos[0]
                position[1] = (y_lo + y_hi) / 2
            data.qpos[qadr : qadr + 3] = position
            data.qpos[qadr + 3 : qadr + 7] = _UPRIGHT
        self._target_color = rng.choice(list(self._cubes))

    def _cube_xy(self, data) -> list[XY]:
        return [
            tuple(float(v) for v in data.qpos[qadr : qadr + 2])
            for _, qadr in self._cubes.values()
        ]


_LAYOUTS = {"single_cube": SingleCubeLayout, "sorting": SortingLayout}


def create_layout(
    model: mujoco.MjModel, scene: ManipulationSceneConfig
) -> ObjectLayout:
    """The layout a scene names through its `layout_kind`."""
    try:
        layout = _LAYOUTS[scene.layout_kind]
    except KeyError:
        raise ValueError(
            f"scene {type(scene).__name__} has layout {scene.layout_kind!r}; "
            f"the robot supports: {', '.join(sorted(_LAYOUTS))}"
        ) from None
    return layout(model, scene)


__all__ = [
    "LayoutConfig",
    "ObjectLayout",
    "SingleCubeLayout",
    "SortingLayout",
    "create_layout",
]

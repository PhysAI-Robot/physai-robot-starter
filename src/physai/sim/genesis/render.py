"""Genesis camera renderer (the headless rasterizer) for a scene whose state lives in a MuJoCo `MjData`.

The renderer owns a Genesis scene built from the scene's MJCF, with the floor drawn as
the studio's checker. Each `render` copies the MuJoCo state in (joint positions, the
target pad, the camera pose), so any simulator that keeps `data` current, MuJoCo,
Newton, Genesis, or Isaac through its display mirror, can be drawn by it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..mjcf import drawable_scene_mjcf
from ..studio import FLOOR_TILE_M, STUDIO_FLOOR_RGB1, STUDIO_FLOOR_RGB2, STUDIO_SKY_RGB
from ..workspace import VIDEO_CAMERA, ViewCamera
from .core import load_genesis

# Fitted against MuJoCo's renders of the SO-101 single-cube scene (table, floor tiles, cube faces).
# The two directions are the scene's own lights in MuJoCo (one straight down, one from the side);
# Genesis has no headlight, so a high ambient term stands in for it.
AMBIENT_LIGHT = 0.4
LIGHTS = (((0.0, 0.0, -1.0), 2.6), ((-0.4, -0.4, -1.0), 1.2))
FLOOR_SIZE_M = 40.0


def _checker(pixels_per_tile: int = 128) -> np.ndarray:
    """Two by two studio floor tiles as an RGB image; the tile at the origin is the dark one."""
    light, dark = (
        np.round(np.array(rgb) * 255).astype(np.uint8)
        for rgb in (STUDIO_FLOOR_RGB1, STUDIO_FLOOR_RGB2)
    )
    index = np.arange(2 * pixels_per_tile) // pixels_per_tile
    is_dark = (index[:, None] + index[None, :]) % 2 == 1
    return np.where(is_dark[..., None], dark, light)


class GenesisRenderer:
    def __init__(
        self,
        spec: mujoco.MjSpec,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        robot_dir: Path,
        width: int,
        height: int,
        view: ViewCamera | None = None,
    ) -> None:
        gs = load_genesis()
        self.model, self.data = model, data
        self._view = view
        self._scene: Any = None
        scene = gs.Scene(
            rigid_options=gs.options.RigidOptions(enable_collision=False),
            vis_options=gs.options.VisOptions(
                background_color=STUDIO_SKY_RGB,
                ambient_light=(AMBIENT_LIGHT,) * 3,
                shadow=True,
                lights=[
                    {
                        "type": "directional",
                        "dir": direction,
                        "color": (1.0, 1.0, 1.0),
                        "intensity": intensity,
                    }
                    for direction, intensity in LIGHTS
                ],
            ),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=False,
        )
        with drawable_scene_mjcf(spec, model, robot_dir) as path:
            # The floor and the target pad are added below as entities of their own: the
            # floor to carry the checker texture, the pad because it moves between
            # episodes without being a joint.
            drawable = mujoco.MjSpec.from_file(path)
            for geom in [
                g for g in drawable.geoms if g.name in ("physai_floor", "target_pad")
            ]:
                drawable.delete(geom)
            drawable.compile()
            Path(path).write_text(drawable.to_xml(), encoding="utf-8")
            self._entity = scene.add_entity(
                gs.morphs.MJCF(file=path, collision=False),
                # Flat shading: smoothed normals round off the cube's faces.
                surface=gs.surfaces.Default(smooth=False),
            )
        if self._entity.n_qs != model.nq:
            raise RuntimeError(
                "Genesis and MuJoCo disagree on the scene's coordinates "
                f"({self._entity.n_qs} != {model.nq})"
            )
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "physai_floor")
        if floor >= 0:
            scene.add_entity(
                gs.morphs.Plane(
                    pos=tuple(model.geom_pos[floor]),
                    collision=False,
                    plane_size=(FLOOR_SIZE_M, FLOOR_SIZE_M),
                    tile_size=(2 * FLOOR_TILE_M, 2 * FLOOR_TILE_M),
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ImageTexture(image_array=_checker())
                ),
            )
        self._pad_geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "target_pad"
        )
        self._pad: Any = None
        self._pad_pos: np.ndarray | None = None
        if self._pad_geom >= 0:
            radius, half_height = model.geom_size[self._pad_geom][:2]
            material = model.geom_matid[self._pad_geom]
            rgba = (
                model.mat_rgba[material]
                if material >= 0
                else model.geom_rgba[self._pad_geom]
            )
            self._pad = scene.add_entity(
                gs.morphs.Cylinder(
                    radius=float(radius),
                    height=2 * float(half_height),
                    pos=tuple(model.geom_pos[self._pad_geom]),
                    fixed=True,
                    collision=False,
                ),
                surface=gs.surfaces.Rough(color=tuple(float(v) for v in rgba[:3])),
            )
        fovs = {
            model.camera(i).name: float(model.cam_fovy[i]) for i in range(model.ncam)
        }
        if view is not None:
            fovs[VIDEO_CAMERA] = view.fovy
        self._cameras = {
            name: scene.add_camera(
                res=(width, height), fov=fovy, GUI=False, near=0.005, far=50.0
            )
            for name, fovy in fovs.items()
        }
        scene.build()
        self._scene = scene

    def render(self, name: str) -> np.ndarray:
        mujoco.mj_camlight(self.model, self.data)  # cam_xpos/cam_xmat are current
        self._entity.set_qpos(self.data.qpos.astype(np.float32), zero_velocity=True)
        if self._pad is not None:
            position = self.model.geom_pos[self._pad_geom]
            if self._pad_pos is None or not np.allclose(position, self._pad_pos):
                self._pad.set_pos(position.astype(np.float32))
                self._pad_pos = position.copy()
        pose = np.eye(4)
        if name == VIDEO_CAMERA and self._view is not None:
            position, xyaxes = self._view.pose()
            x, y = np.asarray(xyaxes[:3]), np.asarray(xyaxes[3:])
            pose[:3, :3] = np.stack([x, y, np.cross(x, y)], axis=1)
            pose[:3, 3] = position
        else:
            camera = self.model.camera(name).id
            # Genesis and MuJoCo agree on camera axes: x right, y up, z backward.
            pose[:3, :3] = self.data.cam_xmat[camera].reshape(3, 3)
            pose[:3, 3] = self.data.cam_xpos[camera]
        view = self._cameras[name]
        view.set_pose(transform=pose)
        rgb = np.asarray(view.render()[0])
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)

    def close(self) -> None:
        if self._scene is not None:
            self._scene.destroy()
            self._scene = None

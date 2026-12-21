"""Genesis physics for an env that keeps its state in a MuJoCo `MjData`.

Genesis' rigid solver is of MuJoCo's family and loads the same MJCF the MuJoCo
backend simulates, so a Genesis env is its MuJoCo env with `mj_step` replaced:
every substep runs in Genesis, and the result is copied back into `data` so
sites, kinematics, contacts and cameras keep reading MuJoCo. Both order the
coordinates the same way, free-joint quaternions (wxyz) included.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..mjcf import scene_mjcf


def load_genesis() -> Any:
    """The `genesis` module, initialized. Genesis is initialized once per process."""
    try:
        import genesis as gs
    except ImportError as exc:
        raise RuntimeError(
            f"Genesis could not be imported ({exc}). It is an optional extra: "
            "run `uv sync --extra genesis` (keep `--extra isaac` if you use Isaac Sim)."
        ) from exc
    if not gs._initialized:
        # Not `gs.gpu`, which picks whichever GPU backend it finds.
        gs.init(backend=gs.cuda, precision="32", logging_level="warning")
    return gs


@contextmanager
def _entity_mjcfs(
    path: str, model: mujoco.MjModel
) -> Iterator[list[tuple[str, float]]]:
    """The scene at `path` as `(MJCF file, gravity compensation)`, one per Genesis entity.

    MuJoCo compensates gravity per body (`gravcomp`); Genesis does it per entity and does not
    read the attribute. A scene with compensated bodies is therefore loaded as two entities:
    the world with the robot, compensated, and the free bodies, which have to fall.
    """
    if not model.body_gravcomp.any():
        yield [(path, 0.0)]
        return
    free_joints = model.jnt_type == mujoco.mjtJoint.mjJNT_FREE
    free_bodies = model.jnt_bodyid[free_joints]
    moving = model.body_weldid != 0
    falls = np.isin(model.body_rootid, free_bodies)
    if (model.body_gravcomp[moving] != ~falls[moving]).any():
        raise ValueError(
            "Genesis physics supports gravity compensation on all of the robot's bodies "
            "or on none of them"
        )
    # Genesis concatenates its entities' coordinates, so the second one's must be last.
    first_free = model.nq - 7 * len(free_bodies)
    if (model.jnt_qposadr[free_joints] < first_free).any():
        raise ValueError(
            "Genesis physics with gravity compensation needs the free bodies last in qpos"
        )
    names = {model.body(int(body)).name for body in free_bodies}
    parts: list[tuple[str, float]] = []
    try:
        for part, compensation in (("robot", 1.0), ("free", 0.0)):
            spec = mujoco.MjSpec.from_file(path)
            free_part = part == "free"
            # Physics needs none of these, and each can refer to the other part.
            for element in [*spec.keys, *spec.lights, *spec.cameras]:
                spec.delete(element)
            for body in list(spec.worldbody.bodies):
                if (body.name in names) != free_part:
                    spec.delete(body)
            if free_part:  # the floor and whatever else is fixed stays with the robot
                for geom in [g for g in spec.geoms if g.parent.name == "world"]:
                    spec.delete(geom)
            spec.compile()
            file = Path(path).with_name(f"{Path(path).stem}_{part}.xml")
            parts.append((str(file), compensation))
            file.write_text(spec.to_xml(), encoding="utf-8")
        yield parts
    finally:
        for file_name, _ in parts:
            Path(file_name).unlink(missing_ok=True)


class GenesisPhysics:
    """Mixin for a MuJoCo env: step with Genesis, keep `self.data` current.

    Put it before the MuJoCo env in the bases and call `_start_genesis()` at the
    end of `__init__`, after the env has finished editing its model. `reset`
    pushes the freshly reset `data` into Genesis; `step_simulation` runs one
    control period there and copies the result back.
    """

    _genesis_scene: Any = None

    def _start_genesis(self, robot_dir: Path) -> None:
        # Domain randomization edits the MjModel after this point; Genesis would
        # not see it.
        if self.cfg.domain_randomization.enabled:
            raise ValueError(
                "Genesis physics does not support domain_randomization; "
                "use --sim mujoco for randomized physics"
            )
        options = self.cfg.scene.description.genesis_overrides()
        if not options:
            raise ValueError(
                "Genesis physics needs a `sim_overrides.genesis` block in the robot's "
                "description.yaml: Genesis' default solver options do not match MuJoCo's"
            )
        gs = load_genesis()
        with (
            scene_mjcf(self.spec, self.model, robot_dir) as path,
            _entity_mjcfs(path, self.model) as parts,
        ):
            scene = gs.Scene(
                # One `scene.step()` is one control period, with MuJoCo's timestep inside.
                sim_options=gs.options.SimOptions(
                    dt=self.control_dt,
                    substeps=self.n_substeps,
                    gravity=tuple(float(g) for g in self.model.opt.gravity),
                ),
                rigid_options=gs.options.RigidOptions(**options),
                show_viewer=False,
            )
            entities = [
                scene.add_entity(
                    gs.morphs.MJCF(file=file),
                    material=gs.materials.Rigid(gravity_compensation=compensation),
                )
                for file, compensation in parts
            ]
        scene.build()
        self._genesis_scene, self._genesis_entities = scene, entities
        sizes = (sum(e.n_qs for e in entities), sum(e.n_dofs for e in entities))
        if sizes != (self.model.nq, self.model.nv):
            raise RuntimeError(
                "Genesis and MuJoCo disagree on the scene's coordinates (nq, nv): "
                f"{sizes} != {(self.model.nq, self.model.nv)}"
            )
        # The Genesis dof each MuJoCo actuator drives, in actuator order, so `data.ctrl`
        # is the position target as it stands. Gains and force limits come with the MJCF.
        self._genesis_dofs = np.array(
            [
                entities[0]
                .get_joint(self.model.joint(int(joint)).name)
                .dofs_idx_local[0]
                for joint in self.model.actuator_trnid[:, 0]
            ]
        )

    def _send_genesis_ctrl(self) -> None:
        # The actuated joints are the robot's, which is always the first entity.
        self._genesis_entities[0].control_dofs_position(
            self.data.ctrl.astype(np.float32), self._genesis_dofs
        )

    def reset(self, seed: int | None = None):
        observation = super().reset(seed)
        # Clears what the last episode left in the solver (warm start, contacts).
        self._genesis_scene.reset()
        start = 0
        for entity in self._genesis_entities:
            qpos = self.data.qpos[start : start + entity.n_qs]
            entity.set_qpos(qpos.astype(np.float32), zero_velocity=True)
            start += entity.n_qs
        self._send_genesis_ctrl()
        return observation

    def step_simulation(self) -> None:
        self._send_genesis_ctrl()
        self._genesis_scene.step()
        entities = self._genesis_entities
        self.data.qpos[:] = np.concatenate(
            [e.get_qpos().cpu().numpy() for e in entities]
        )
        # ponytail: a free joint's qvel is Genesis' velocity as it stands, not converted
        # to MuJoCo's body frame; nothing reads the cube's velocity.
        self.data.qvel[:] = np.concatenate(
            [e.get_dofs_velocity().cpu().numpy() for e in entities]
        )
        self.data.time += self.control_dt
        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1

    def close(self) -> None:
        if self._genesis_scene is not None:
            self._genesis_scene.destroy()
            self._genesis_scene = None
        super().close()

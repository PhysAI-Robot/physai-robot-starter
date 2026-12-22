"""Apply a `RobotDescription` (`physai.robots.description`) to an Isaac Sim
USD stage: import the URDF, select a physics variant, and layer the
robot's own frames, cameras, contact-pad friction, and actuator gains on
top — the Isaac analogue of `sim.mujoco.scenes.common.apply_description`.

Findings this module encodes (there is no public spec for most of this, so treat
the version pin in pyproject.toml as load-bearing; a note names the release it was seen on):

- `isaacsim.asset.importer.urdf.{URDFImporter, URDFImporterConfig}` is the
  stable Python import API (`omni.kit.commands`' "URDFParseAndImportFile"
  does not exist in 6.1).
- The imported robot's physics representation is a USD variant set
  (`Physics`: "mujoco" | "physx" | "physics" | "none") with no default
  selection — traversal finds zero joints until one is selected.
- `isaacsim.core.experimental.prims.Articulation` is the current, supported
  joint-control API; `isaacsim.core.prims`/`isaacsim.core.api` (including
  `World`) are deprecated in 6.1 (they live under an `extsdeprecated`
  install path and fail once physics has not been separately initialized).
- `Articulation.set_dof_gains(stiffnesses, dampings)` and
  `.set_dof_max_efforts(max_efforts)` take **radians**, matching MuJoCo's
  and URDF's own convention directly — our SO-101 MJCF gains
  (stiffness=998.22, damping=2.731, force_limit=3.35) transferred with no
  unit conversion and settled a 0.3 rad step to within 2e-4 rad in 3 s.
- The URDF importer suffixes every link's Xform prim with "_link"
  (`"gripper"` -> `"gripper_link"`); `RobotDescription`'s `parent_link`
  values are MJCF body names, so this module normalizes them for the USD
  side instead of the description needing two names per part.
- A robot with no URDF (`urdf: ""`) is imported from its MJCF with Isaac's own
  `isaacsim.asset.importer.mjcf` (used for the ViperX 300 S). That
  importer names each link prim after its MJCF body (no "_link" suffix), leaves
  the same unselected `Physics` variant set and applies the MJCF joint limits, but not the armature, the
  joint friction (`frictionloss`) or the passive damping (read back 0 on 6.3.0.0, for the URDF import too),
  not the force limits (6.3.0.0 prints "Cannot convert MJCF actuator ... into a USD drive"; 6.2.0.0 wrote
  `maxForce`), and not the position actuator's `kp`, so drive gains and effort limits come from
  `desc.actuators` and the joint model from `apply_joint_model`. An MJCF `<equality joint>` becomes
  a Newton-only mimic API, so under PhysX a mimicked joint must be driven itself.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from ...robots.description import RobotDescription

DEFAULT_PHYSICS_VARIANT = "physx"
# `mujoco.mjtGeom.mjGEOM_MESH`: this package does not import mujoco (a test pins the value).
MJCF_MESH_GEOM = 7


def urdf_link_name(mjcf_body_name: str) -> str:
    """The URDF-imported Xform prim name for an MJCF body name.

    See this module's docstring: empirically verified against the SO-101
    import, not derived from a documented naming guarantee. A future robot
    whose importer output differs needs this updated, or overridden per
    robot rather than assumed generic.
    """
    return f"{mjcf_body_name}_link"


def _clear_stale_imports(usd_out_dir: Path, stem: str) -> None:
    """Remove this robot's earlier importer output (`<stem>` and the `<stem>_N` copies).

    The importer never overwrites (a second import lands in `<stem>_1`, and so on, and gives
    up after 1000), so without this a rebuilt import leaves its predecessors behind.
    """
    for old in Path(usd_out_dir).glob(f"{stem}*"):
        if old.is_dir() and re.fullmatch(rf"{re.escape(stem)}(_\d+)?", old.name):
            shutil.rmtree(old, ignore_errors=True)


def _run_importer(
    desc: RobotDescription, source: Path, out_dir: Path, fix_base: bool
) -> str:
    """Run Isaac's URDF importer (or the MJCF one when the robot has no URDF) into `out_dir`."""
    if desc.urdf:
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        config = URDFImporterConfig()
        config.urdf_path = str(source)
        config.usd_path = str(out_dir)
        config.fix_base = fix_base
        config.merge_fixed_joints = False
        config.collision_from_visuals = False
        return URDFImporter(config).import_urdf()
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

    return MJCFImporter(
        MJCFImporterConfig(
            mjcf_path=str(source),
            usd_path=str(out_dir),
            import_scene=False,
            fix_base=fix_base,
            collision_from_visuals=False,
            allow_self_collision=False,
        )
    ).import_mjcf()


def usd_dir(assets_root: Path) -> Path:
    """Where a robot's USD lives: next to its fetched description, in `assets/<robot>/usd/`."""
    return Path(assets_root) / "usd"


def current_usd(desc: RobotDescription, assets_root: Path) -> Path | None:
    """The USD `dump_robot_usd` wrote for this description, or None when it is missing or
    was written by another Isaac Sim version (the importers' output can change with it)."""
    import importlib.metadata
    import json

    stem = Path(desc.urdf or desc.mjcf).stem
    stamp = usd_dir(assets_root) / f"{stem}.json"
    if not stamp.exists():
        return None
    info = json.loads(stamp.read_text(encoding="utf-8"))
    usd = usd_dir(assets_root) / info["usd"]
    if info["isaacsim"] != importlib.metadata.version("isaacsim") or not usd.exists():
        return None
    return usd


def dump_robot_usd(
    desc: RobotDescription, assets_root: Path, *, fix_base: bool = True
) -> Path:
    """Import the robot's description to USD under `usd_dir(assets_root)` and return the file.

    This is the `fetch_assets.py` step for a robot that has an Isaac Sim env: it needs a
    running `SimulationApp` (the importers are Kit extensions), runs once per fetched
    description, and writes a stamp with the Isaac Sim version beside the USD, which
    `import_robot` reads back at every start instead of importing again.
    """
    import importlib.metadata
    import json

    import omni.usd

    source = Path(assets_root) / (desc.urdf or desc.mjcf)
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found — run `python scripts/fetch_assets.py` first."
        )
    out = usd_dir(assets_root)
    out.mkdir(parents=True, exist_ok=True)
    _clear_stale_imports(out, source.stem)
    usd_path = Path(_run_importer(desc, source, out, fix_base))
    ctx = omni.usd.get_context()
    ctx.open_stage(str(usd_path))
    stage = ctx.get_stage()
    if not desc.urdf:
        _strip_newton_mimic(stage)
    stage.GetRootLayer().Save()
    (out / f"{source.stem}.json").write_text(
        json.dumps(
            {
                "isaacsim": importlib.metadata.version("isaacsim"),
                "usd": usd_path.relative_to(out).as_posix(),
            }
        ),
        encoding="utf-8",
    )
    return usd_path


def import_robot(
    desc: RobotDescription,
    assets_root: Path,
    *,
    variant: str = DEFAULT_PHYSICS_VARIANT,
) -> tuple[str, str]:
    """Open the robot's USD, select a physics variant, and return
    `(usd_path, robot_prim_path)`. The stage is left open on the process's
    `omni.usd` context (`get_stage()` below returns it) — callers must not
    also open it via a bare `Usd.Stage.Open()`, which raced against this
    context's own edits and raised a USD "concurrent changes" error when
    tried during development.

    The USD is the one `scripts/fetch_assets.py` wrote under `assets/<robot>/usd/`
    (`dump_robot_usd`): nothing is imported at a run's start. A USD that is missing or was
    written by another Isaac Sim version stops the run with the command that rewrites it.
    """
    import omni.usd

    usd = current_usd(desc, assets_root)
    if usd is None:
        robot = Path(assets_root).name
        raise FileNotFoundError(
            f"No current Isaac Sim USD for {robot} in {usd_dir(assets_root)} (missing, or written by "
            f"another Isaac Sim version): run `python scripts/fetch_assets.py --robot {robot} --force` "
            "with isaacsim installed (uv sync --extra isaac)."
        )
    usd_path = str(usd)
    ctx = omni.usd.get_context()
    ctx.open_stage(usd_path)
    stage = ctx.get_stage()
    root = stage.GetDefaultPrim()
    ok = root.GetVariantSets().GetVariantSet("Physics").SetVariantSelection(variant)
    if not ok:
        raise ValueError(f"USD Physics variant {variant!r} not available in {usd_path}")
    return usd_path, f"/{root.GetName()}"


def _strip_newton_mimic(stage: Any) -> int:
    """Drop the MJCF importer's `NewtonMimicAPI` from every prim and return how many.

    The importer applies it for an `<equality joint>` but writes no `newton:mimicJoint`
    target, which PhysX reports as an error on every stage load ("must have exactly 1
    newton:mimicJoint relationship"). Only the Newton solver reads it, so a PhysX run
    loses nothing; the robot drives the mimicking joint itself.
    """
    count = 0
    for prim in stage.Traverse():
        if "NewtonMimicAPI" in prim.GetAppliedSchemas():
            prim.RemoveAppliedSchema("NewtonMimicAPI")
            count += 1
    return count


def get_stage() -> Any:
    """The USD stage `import_robot()` left open on the omni context."""
    import omni.usd

    return omni.usd.get_context().get_stage()


def apply_actuators(articulation: Any, desc: RobotDescription) -> None:
    """Set joint drive gains, effort limits, and control-range limits from
    `desc.actuators` onto an already-constructed experimental `Articulation`.

    Every joint keeps whatever the importer gave it (a generic default) if
    it has no matching entry in `desc.actuators`, rather than being zeroed:
    a partial description should not disable joints it does not mention.
    """
    import numpy as np

    dof_names = list(articulation.dof_names)
    stiffness, damping = articulation.get_dof_gains()
    stiffness, damping = np.asarray(stiffness).copy(), np.asarray(damping).copy()
    max_effort = np.asarray(articulation.get_dof_max_efforts()).copy()
    lower, upper = articulation.get_dof_limits()
    lower, upper = np.asarray(lower).copy(), np.asarray(upper).copy()

    missing = [a.joint for a in desc.actuators if a.joint not in dof_names]
    if missing:
        raise KeyError(
            f"description actuators name joints absent from the articulation: "
            f"{missing}; available: {dof_names}"
        )

    for actuator in desc.actuators:
        index = dof_names.index(actuator.joint)
        stiffness[0, index] = actuator.stiffness
        damping[0, index] = actuator.damping
        max_effort[0, index] = actuator.force_limit
        lower[0, index], upper[0, index] = actuator.ctrl_range

    articulation.set_dof_gains(stiffness, damping)
    articulation.set_dof_max_efforts(max_effort)
    articulation.set_dof_limits(lower, upper)


def apply_joint_model(
    articulation: Any, terms: dict[str, tuple[float, float, float]]
) -> None:
    """Give each named joint of a built `Articulation` the MJCF's joint model, which neither
    importer applies.

    `terms` maps a dof name to `(armature, friction, velocity_damping)`, read from the MJCF by the
    caller (this module never imports MuJoCo): `armature` in kg.m^2, `friction` in N.m (MuJoCo's
    `frictionloss`, applied as PhysX's static and dynamic joint friction effort, both equal), and
    `velocity_damping` the whole velocity-proportional torque MuJoCo applies, in N.m.s/rad (the
    joint's `damping` plus the position actuator's `kv`). What the drive damping set by
    `apply_actuators` already carries is not added a second time: the PhysX viscous coefficient is
    `velocity_damping` minus the drive damping, never below 0. So the SO-101 (drive damping = the
    actuator's `kv`, the passive 0.6 missing) gets the 0.6, and the ViperX 300 S (drive damping =
    the joint's `damping` already, no `kv`) gets none.
    """
    import numpy as np

    dof_names = list(articulation.dof_names)
    missing = [name for name in terms if name not in dof_names]
    if missing:
        raise KeyError(
            f"joint model names joints absent from the articulation: {missing}; "
            f"available: {dof_names}"
        )
    armature = np.asarray(articulation.get_dof_armatures()).copy()
    static, dynamic, viscous = (
        np.asarray(x).copy() for x in articulation.get_dof_friction_properties()
    )
    drive_damping = np.asarray(articulation.get_dof_gains()[1])
    for name, (arm, friction, velocity_damping) in terms.items():
        index = dof_names.index(name)
        armature[0, index] = arm
        static[0, index] = dynamic[0, index] = friction
        # The drive damping reads back in single precision; 6 decimals drop that noise (0.6000001 -> 0.6).
        viscous[0, index] = round(
            max(0.0, velocity_damping - float(drive_damping[0, index])), 6
        )
    articulation.set_dof_armatures(armature)
    articulation.set_dof_friction_properties(static, dynamic, viscous)


def apply_frames(stage: Any, desc: RobotDescription) -> None:
    """Add `desc.frames` as zero-extent Xforms under their URDF link prim
    (e.g. `wristframe`), the Isaac analogue of MuJoCo's added sites.
    """
    from pxr import Gf, UsdGeom

    for frame in desc.frames:
        parent_path = f"/{stage.GetDefaultPrim().GetName()}/Geometry/{_geometry_subpath(stage, frame.parent_link)}"
        parent = stage.GetPrimAtPath(parent_path)
        if not parent.IsValid():
            continue
        xform = UsdGeom.Xform.Define(stage, parent_path + "/" + frame.name)
        xform.AddTranslateOp().Set(Gf.Vec3d(*frame.pos))
        w, x, y, z = frame.quat
        xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))


#: USD's own default camera vertical aperture (mm), used as the fixed point
#: the MuJoCo-style `fovy` (full vertical angle) is solved against.
DEFAULT_VERTICAL_APERTURE_MM = 20.955

#: USD's own default camera clipping range is `(1, 1_000_000)` stage units;
#: with this project's meter-scale stage, that 1-unit near plane clips away
#: everything closer than 1 metre -- this robot's whole reach (~0.2-0.6 m)
#: and any wrist-mounted camera's typical subject distance. Both
#: `apply_cameras` and `sim.isaac.scene.add_world_camera` set this instead.
DEFAULT_CLIPPING_RANGE_M = (0.01, 100.0)


def fovy_to_focal_length(
    fovy_deg: float, *, vertical_aperture_mm: float = DEFAULT_VERTICAL_APERTURE_MM
) -> float:
    """A USD camera's focal length (mm) for a MuJoCo-style vertical FOV.

    Solves the pinhole vertical-FOV relation
    (`vertical_aperture = 2 * focal_length * tan(fovy / 2)`) for focal
    length, matching `fovy` the way MuJoCo itself defines it: the full
    vertical angle. Not independently re-verified against a rendered
    projection (see this module's docstring) — the camera parity tier
    is what validates or corrects this.
    """
    import math

    if not 0.0 < fovy_deg < 180.0:
        raise ValueError(f"fovy_deg must be in (0, 180), got {fovy_deg!r}")
    return vertical_aperture_mm / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))


def apply_cameras(
    stage: Any,
    desc: RobotDescription,
    *,
    size: tuple[int, int] | None = None,
) -> dict[str, str]:
    """Add `desc.cameras` as USD cameras under their URDF link prim.

    Returns `{camera_name: prim_path}` for the cameras actually added; a
    camera whose `parent_link` this stage lacks is skipped (see
    `sim.mujoco.scenes.common.apply_description`'s matching MuJoCo behavior for
    the same reason — one description may cover more than one upstream
    variant). Only the first match per camera name is added, in the
    description's own priority order. `size` is the render `(width, height)`
    every camera uses (the description's own is only the default), which sets
    the horizontal aperture so pixels stay square at any aspect ratio.
    """
    from pxr import Gf, UsdGeom

    added: dict[str, str] = {}
    for camera in desc.cameras:
        if camera.name in added:
            continue
        parent_subpath = _geometry_subpath(stage, camera.parent_link)
        if parent_subpath is None:
            continue
        parent_path = f"/{stage.GetDefaultPrim().GetName()}/Geometry/{parent_subpath}"
        prim_path = f"{parent_path}/{camera.name}_camera"
        cam = UsdGeom.Camera.Define(stage, prim_path)
        cam.AddTranslateOp().Set(Gf.Vec3d(*camera.pos))
        w, x, y, z = camera.quat
        cam.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        vertical_aperture_mm = DEFAULT_VERTICAL_APERTURE_MM
        cam.CreateFocalLengthAttr(
            fovy_to_focal_length(
                camera.fovy_deg, vertical_aperture_mm=vertical_aperture_mm
            )
        )
        cam.CreateVerticalApertureAttr(vertical_aperture_mm)
        width, height = size or (camera.width, camera.height)
        cam.CreateHorizontalApertureAttr(vertical_aperture_mm * width / height)
        cam.CreateClippingRangeAttr(Gf.Vec2f(*DEFAULT_CLIPPING_RANGE_M))
        added[camera.name] = prim_path
    return added


def apply_contact_friction(stage: Any, desc: RobotDescription) -> None:
    """Set a PhysX material's static/dynamic friction from each contact
    pad's `friction[0]` (MuJoCo's sliding-friction component; the only one
    a PhysX isotropic material has a direct equivalent for) on its parent
    link's collision geometry.

    PhysX combines two materials' friction by averaging by default, where
    MuJoCo takes the max; the combine mode is forced to "max" here (see
    `sim.isaac.objects.add_cube`'s matching fix on the object side) so a
    grasp/slip comparison isn't confounded by the two engines disagreeing
    on combine policy before either engine's grasp physics enters the
    picture.
    """
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    for pad in desc.contact_pads:
        parent_subpath = _geometry_subpath(stage, pad.parent_link)
        if parent_subpath is None:
            continue
        parent_path = f"/{stage.GetDefaultPrim().GetName()}/Geometry/{parent_subpath}"
        material_path = f"{parent_path}/{pad.name}_material"
        material = UsdShade.Material.Define(stage, material_path)
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr(pad.friction[0])
        physics_material.CreateDynamicFrictionAttr(pad.friction[0])
        physx_material = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        physx_material.CreateFrictionCombineModeAttr("max")
        parent_prim = stage.GetPrimAtPath(parent_path)
        if parent_prim.IsValid():
            UsdShade.MaterialBindingAPI.Apply(parent_prim).Bind(
                material, materialPurpose="physics"
            )


def apply_contact_pad_colliders(stage: Any, desc: RobotDescription) -> None:
    """Add each `desc.contact_pads` entry as a box collider under its parent
    link, and (where `disable_parent_mesh_collision`) turn off that link's own
    collision meshes -- the Isaac analogue of what
    `sim.mujoco.scenes.common` does with its pad box geoms.

    Without this, only `apply_contact_friction`'s material reached Isaac: the
    gripper gripped with the raw jaw mesh, not the 12 x 12 x 6 mm fingertip
    pads MuJoCo grips with (position, tilt, contact patch all differ), so
    "same friction, same solver" was never a like-for-like comparison.

    The URDF importer wraps each link's collision mesh in an instanceable
    `<mesh>_1` Xform whose Mesh is an instance proxy (read-only), so the
    collision is removed by deactivating that wrapper rather than by
    clearing `physics:collisionEnabled` on the mesh.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    root = stage.GetDefaultPrim().GetName()
    pad_names = {pad.name for pad in desc.contact_pads}
    for pad in desc.contact_pads:
        subpath = _geometry_subpath(stage, pad.parent_link)
        if subpath is None:
            continue
        link_path = f"/{root}/Geometry/{subpath}"
        link = stage.GetPrimAtPath(link_path)
        if not link.IsValid():
            continue
        if pad.disable_parent_mesh_collision:
            for child in link.GetChildren():
                if (
                    child.GetName() in pad_names
                    or child.HasAPI(UsdPhysics.RigidBodyAPI)
                    or child.IsA(UsdShade.Material)
                ):
                    continue  # a pad, a nested link, or a material
                if any(
                    p.HasAPI(UsdPhysics.CollisionAPI)
                    for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
                ):
                    child.SetActive(False)
        cube = UsdGeom.Cube.Define(stage, f"{link_path}/{pad.name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pad.pos))
        w, x, y, z = pad.quat
        cube.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        cube.AddScaleOp().Set(Gf.Vec3f(*(2.0 * s for s in pad.half_size)))
        # A collision-only proxy: `guide` purpose keeps it out of camera
        # renders (MuJoCo hides its pad with alpha 0 for the same reason).
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        material = UsdShade.Material.Get(stage, f"{link_path}/{pad.name}_material")
        if material:
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
                material, materialPurpose="physics"
            )


def noncolliding_meshes(model: Any) -> dict[str, set[str]]:
    """Per MJCF body, the meshes none of whose geoms on that body ever collide.

    A geom takes part in no contact when its `contype` and `conaffinity` are both 0 (the SO-101's base
    geoms are visual only: the collision geoms of the other links are separate, in group 3). A mesh that has
    one colliding geom on the body is left out even if another geom of the same mesh is visual. A geom
    that is not a mesh is not read (the contact pads are set by `apply_contact_pad_colliders`).
    """
    seen: dict[str, set[str]] = {}
    colliding: dict[str, set[str]] = {}
    for geom in range(model.ngeom):
        if model.geom_type[geom] != MJCF_MESH_GEOM:
            continue
        body = model.body(model.geom_bodyid[geom]).name
        mesh = model.mesh(model.geom_dataid[geom]).name
        seen.setdefault(body, set()).add(mesh)
        if model.geom_contype[geom] or model.geom_conaffinity[geom]:
            colliding.setdefault(body, set()).add(mesh)
    return {
        body: meshes - colliding.get(body, set())
        for body, meshes in seen.items()
        if meshes - colliding.get(body, set())
    }


def apply_mjcf_collision(stage: Any, model: Any) -> list[str]:
    """Switch off the USD collision meshes the MJCF does not collide, and return their prim paths.

    The URDF importer gives every link a collision mesh, where the MJCF makes some geoms visual only
    (`noncolliding_meshes`). On Isaac Sim 6.2.0.0, where the articulation was not fixed-base, the SO-101's
    base pressed 2.5 mm into the floor and the contact pushed it up by that much and tilted it; on 6.3.0.0
    the base does not move, and this keeps the set of colliders MuJoCo's. The collision wrapper
    is deactivated as `apply_contact_pad_colliders` does, so the visual mesh and the mass the stage
    authors stay. `model` is the MJCF model MuJoCo simulates; call before physics initialises.
    """
    from pxr import Usd, UsdPhysics

    root = stage.GetDefaultPrim().GetName()
    switched_off = []
    for body, meshes in noncolliding_meshes(model).items():
        subpath = _geometry_subpath(stage, body)
        if subpath is None:
            continue
        link = stage.GetPrimAtPath(f"/{root}/Geometry/{subpath}")
        for child in link.GetChildren():
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                continue  # a nested link
            shapes = [
                p.GetName()
                for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
                if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            if shapes and all(name in meshes for name in shapes):
                child.SetActive(False)
                switched_off.append(str(child.GetPath()))
    return switched_off


def welded_collider_bodies(model: Any) -> list[str]:
    """The MJCF bodies welded to the world (no joint between them and it) that have a geom that collides.

    MuJoCo checks no contact between two geoms whose bodies share one weld group, so such a body and
    the static geoms of the scene (the floor, the table) never touch in it. The world body itself is left out.
    """
    return [
        model.body(body).name
        for body in range(1, model.nbody)
        if model.body_weldid[body] == 0
        and any(
            model.geom_contype[geom] or model.geom_conaffinity[geom]
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == body
        )
    ]


def static_colliders(stage: Any, robot_prim_path: str) -> list[str]:
    """The prims outside the robot that collide and belong to no rigid body: the scene's static colliders.

    The scene builds the floor and the table beside the robot as static colliders, the counterpart of the
    geoms on the MJCF's world body, so they are read from the stage and not by name.
    """
    from pxr import UsdPhysics

    found = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path == robot_prim_path or path.startswith(robot_prim_path + "/"):
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                break
            ancestor = ancestor.GetParent()
        else:
            found.append(path)
    return found


def filter_world_welded_contacts(
    stage: Any, model: Any, robot_prim_path: str
) -> list[tuple[str, str]]:
    """Filter the contacts between the robot's world-welded bodies and the scene's static colliders.

    In the MJCF the base of an arm and the table or floor it stands on are all welded to the world, and
    MuJoCo forms no contact between them. `FilteredPairsAPI` on each such link switches that contact off,
    the way MuJoCo's weld rule does. On Isaac Sim 6.2.0.0, where the articulation was not fixed-base, the
    contact of the ViperX 300 S's base (2 mm into the table) pushed the base back; on 6.3.0.0 the base does
    not move, and this keeps the set of contacts MuJoCo's.
    Bodies that move (fingers, cubes) are left alone. Returns the (link, collider) prim paths filtered.
    `model` is the MJCF model MuJoCo simulates; call before physics initialises.
    """
    from pxr import UsdPhysics

    root = stage.GetDefaultPrim().GetName()
    colliders = static_colliders(stage, robot_prim_path)
    filtered = []
    for body in welded_collider_bodies(model):
        subpath = _geometry_subpath(stage, body)
        if subpath is None:
            continue  # a body of the scene, not of the robot
        link = stage.GetPrimAtPath(f"/{root}/Geometry/{subpath}")
        if not link.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        pairs = UsdPhysics.FilteredPairsAPI.Apply(link).CreateFilteredPairsRel()
        for collider in colliders:
            pairs.AddTarget(collider)
            filtered.append((str(link.GetPath()), collider))
    return filtered


def articulation_root_path(stage: Any, robot_prim_path: str) -> str:
    """The prim carrying `ArticulationRootAPI` under the robot, else the robot prim.

    The MJCF importer puts the root on the base link rather than on the robot's
    top prim, and `Articulation` wants the former.
    """
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(robot_prim_path)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            return str(prim.GetPath())
    return robot_prim_path


def apply_articulation_solver(
    stage: Any,
    robot_prim_path: str,
    *,
    position_iterations: int | None,
    velocity_iterations: int | None,
) -> None:
    """Author the articulation's solver iteration counts (`PhysxArticulationAPI` on its root).

    Neither importer applies that API, so without this the counts are PhysX's schema defaults
    (32 position, 1 velocity). `None` leaves a count unauthored (the PhysX default, docs/DECISIONS.md, D).
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    root = next(
        (
            p
            for p in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path))
            if p.HasAPI(UsdPhysics.ArticulationRootAPI)
        ),
        None,
    )
    if root is None:
        raise ValueError(f"no articulation root under {robot_prim_path}")
    api = PhysxSchema.PhysxArticulationAPI.Apply(root)
    if position_iterations is not None:
        api.CreateSolverPositionIterationCountAttr().Set(int(position_iterations))
    if velocity_iterations is not None:
        api.CreateSolverVelocityIterationCountAttr().Set(int(velocity_iterations))


def zero_initial_link_velocities(stage: Any, robot_prim_path: str) -> int:
    """Zero the `physics:velocity` / `physics:angularVelocity` authored on every rigid body of the robot
    and return how many were nonzero.

    Isaac Sim writes the link velocities of its first physics initialisation back to the stage, and they
    are uninitialised memory (up to hundreds of rad/s, different in every process); the next
    `initialize_physics()` starts the arm from them. Call before `initialize_physics()`.
    """
    from pxr import Gf, Usd, UsdPhysics

    count = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path)):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        for name in ("physics:velocity", "physics:angularVelocity"):
            attr = prim.GetAttribute(name)
            if attr and attr.HasAuthoredValue():
                if any(attr.Get()):
                    count += 1
                attr.Set(Gf.Vec3f(0, 0, 0))
    return count


def apply_gravity_compensation(stage: Any, robot_prim_path: str) -> int:
    """Switch gravity off on every rigid link under the robot and return how many.

    The Isaac analogue of MuJoCo's per-body `gravcomp = 1`: a soft position drive
    (the ViperX's is as soft as a few N·m/rad) otherwise sags under the arm's
    own weight, which a real servo with a gravity-compensated controller does not.
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    count = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            count += 1
    return count


def ensure_physics_scene(stage: Any) -> None:
    """Define a `/physicsScene` when the imported stage has none."""
    from pxr import UsdPhysics

    if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
        UsdPhysics.Scene.Define(stage, "/physicsScene")


def _geometry_subpath(stage: Any, mjcf_body_name: str) -> str | None:
    """Find a link's path under `.../Geometry/`, or `None`: `<body>_link` for a
    URDF import, `<body>` for an MJCF import.

    The importer nests links under their parent (see `robots/so101
    /description.yaml`'s link-tree comment), so this is a search, not a
    fixed depth.
    """
    # A URDF import suffixes the link name; an MJCF import keeps the body name.
    link_names = (urdf_link_name(mjcf_body_name), mjcf_body_name)
    root_name = stage.GetDefaultPrim().GetName()
    geometry_root = f"/{root_name}/Geometry"
    for link_name in link_names:
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if path.startswith(geometry_root) and prim.GetName() == link_name:
                return path[len(geometry_root) + 1 :]
    return None


def physics_scene_settings(stage: Any) -> dict[str, Any]:
    """What the stage's physics scene says (read-only): the step rate, solver type, GPU dynamics
    and broadphase, and the step the simulation manager is stepping with. A value PhysX computes itself, not authored on the scene, reads as its sentinel."""
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdPhysics

    scene = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    names = ("timeStepsPerSecond", "solverType", "enableGPUDynamics", "broadphaseType")
    settings = {name: scene.GetAttribute(f"physxScene:{name}").Get() for name in names}
    settings["physicsDt"] = float(SimulationManager.get_physics_dt())
    return settings


def camera_local_poses(
    stage: Any, camera_prims: dict[str, str]
) -> dict[str, tuple[list[float], list[float]]]:
    """Each camera prim's position and `wxyz` orientation relative to its parent prim (read-only).

    A link-mounted camera is relative to its link and a world camera to the world, as MuJoCo's
    `cam_pos` and `cam_quat` are; both cameras look along their own -z with +y up.
    """
    from pxr import UsdGeom

    poses = {}
    for name, path in camera_prims.items():
        matrix = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetLocalTransformation()
        rotation = matrix.ExtractRotationQuat()
        poses[name] = (
            [float(v) for v in matrix.ExtractTranslation()],
            [float(rotation.GetReal()), *(float(v) for v in rotation.GetImaginary())],
        )
    return poses


def link_world_poses(root_path: str) -> tuple[list[str], Any]:
    """The articulation's link names and world poses (links x 7: position, then `xyzw`), read
    through the physics tensor view after its kinematics are brought up to date, so a pose written with
    `set_dof_positions` shows in them without a step."""
    from isaacsim.core.simulation_manager import SimulationManager

    view = SimulationManager.get_physics_sim_view()
    articulation = view.create_articulation_view(root_path)
    view.update_articulations_kinematic()
    return list(
        articulation.shared_metatype.link_names
    ), articulation.get_link_transforms()[0]

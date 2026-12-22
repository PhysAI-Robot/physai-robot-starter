"""What a running engine says about itself: its model values and its settings.

Every function takes the robot's raw env (the object a session's robot adapter wraps) and reads
the engine's own data, not the MuJoCo model the env keeps beside it, wherever the engine has one:
mujoco-warp's model for Newton, the rigid solver's links and dofs for Genesis, the physics tensor
view and the USD stage for Isaac. MuJoCo itself has nothing else to read, so its values are the
reference. Nothing here sets anything.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any

import mujoco
import numpy as np

ENGINE_PACKAGE = {
    "mujoco": "mujoco",
    "newton": "newton",
    "genesis": "genesis-world",
    "isaac": "isaacsim",
}


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _mj(model: mujoco.MjModel, kind: Any, ident: int) -> str:
    return mujoco.mj_id2name(model, kind, ident)


def robot_bodies(model: mujoco.MjModel) -> list[str]:
    """The robot's bodies: everything under the root body of the first actuated joint."""
    joint = int(model.actuator_trnid[0, 0])
    root = int(model.body_rootid[int(model.jnt_bodyid[joint])])
    return [
        _mj(model, mujoco.mjtObj.mjOBJ_BODY, b)
        for b in range(model.nbody)
        if int(model.body_rootid[b]) == root
    ]


def arm_bodies(model: mujoco.MjModel, arm_joints: list[int]) -> list[str]:
    """The robot bodies whose pose depends on the arm joints only (not on the gripper)."""
    allowed, out = set(arm_joints), []
    robot = set(robot_bodies(model))
    blocked: set[int] = set()
    for b in range(model.nbody):
        name = _mj(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if name not in robot:
            continue
        own = range(
            int(model.body_jntadr[b]),
            int(model.body_jntadr[b]) + int(model.body_jntnum[b]),
        )
        if int(model.body_parentid[b]) in blocked or any(j not in allowed for j in own):
            blocked.add(b)
        else:
            out.append(name)
    return out


def actuated_joints(model: mujoco.MjModel) -> list[str]:
    return [
        _mj(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a, 0]))
        for a in range(model.nu)
    ]


def _eigenvalues(inertia: np.ndarray) -> list[float]:
    """The principal moments of an inertia given as 3 values or as a 3 x 3 matrix, ascending."""
    inertia = np.asarray(inertia, float).reshape(-1)
    values = inertia if inertia.size == 3 else np.linalg.eigvalsh(inertia.reshape(3, 3))
    return sorted(float(v) for v in values)


def _static(
    bodies: dict[str, tuple[float, Any, Any]],
    joints: dict[str, dict[str, float]],
) -> dict:
    return {
        "mass": {n: float(m) for n, (m, _, _) in bodies.items()},
        "com": {n: [float(v) for v in c] for n, (_, c, _) in bodies.items()},
        "inertia": {n: _eigenvalues(i) for n, (_, _, i) in bodies.items()},
        "joints": joints,
    }


def mujoco_static(model: mujoco.MjModel, arrays: Any = None) -> dict:
    """Masses, centres of mass, principal inertias, limits, drive gains and joint terms from a
    MuJoCo-layout model. `arrays` is the same layout as numpy arrays when it is not `model`
    itself (mujoco-warp's model, whose arrays have a leading world axis)."""
    get = (
        (lambda name: getattr(model, name))
        if arrays is None
        else (lambda name: getattr(arrays, name).numpy()[0])
    )
    bodies = {}
    for name in robot_bodies(model):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        bodies[name] = (
            get("body_mass")[b],
            get("body_ipos")[b],
            get("body_inertia")[b],
        )
    joints = {}
    for a in range(model.nu):
        j = int(model.actuator_trnid[a, 0])
        adr = int(model.jnt_dofadr[j])
        kv = -float(get("actuator_biasprm")[a, 2])
        joints[_mj(model, mujoco.mjtObj.mjOBJ_JOINT, j)] = {
            "lower": float(get("jnt_range")[j, 0]),
            "upper": float(get("jnt_range")[j, 1]),
            "kp": float(get("actuator_gainprm")[a, 0]),
            "velocity_damping": float(get("dof_damping")[adr]) + kv,
            "armature": float(get("dof_armature")[adr]),
            "friction": float(get("dof_frictionloss")[adr]),
        }
    return _static(bodies, joints)


def _relative_to_base(
    pos: np.ndarray, quat: np.ndarray, base: str, names: list[str]
) -> dict[str, dict[str, list[float]]]:
    """Link poses (world, wxyz) expressed in the base link's frame, so where the robot stands is
    not part of its kinematics."""
    i = names.index(base)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat[i])
    rot = rot.reshape(3, 3)
    inverse = np.zeros(4)
    mujoco.mju_negQuat(inverse, quat[i])
    out = {}
    for n, name in enumerate(names):
        rel = np.zeros(4)
        mujoco.mju_mulQuat(rel, inverse, quat[n])
        out[name] = {
            "position": (rot.T @ (pos[n] - pos[i])).tolist(),
            "quaternion": rel.tolist(),
        }
    return out


def arm_joint_ids(env: Any) -> list[int]:
    """The MuJoCo-model ids of the arm's joints (the Isaac env keeps that model as a kinematics tool)."""
    if hasattr(env, "arm_joint_ids"):
        return [int(j) for j in env.arm_joint_ids]
    return [
        mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            env._mujoco_joint_name(env.dof_names[i]),
        )
        for i in env._arm_indices
    ]


def random_arm_poses(
    model: mujoco.MjModel, arm_joints: list[int], seed: int, count: int
) -> np.ndarray:
    """`count` arm poses inside 80 % of the joint ranges, from a seeded generator."""
    rng = np.random.default_rng(seed)
    lo, hi = model.jnt_range[arm_joints, 0], model.jnt_range[arm_joints, 1]
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.8
    return mid + rng.uniform(-1, 1, (count, len(arm_joints))) * half


def _mujoco_family_fk(
    env: Any, engine: str, pose: np.ndarray, names: list[str]
) -> dict:
    """The engine's own link poses for one arm pose (gripper as reset)."""
    env.data.qpos[env.arm_qadr] = pose
    model = env.model
    if engine == "newton":
        env._push_newton()
        table = env._newton_model.body_label
        q = env._s0.body_q.numpy()
        index = {str(label).rsplit("/", 1)[-1]: i for i, label in enumerate(table)}
        pos = np.array([q[index[n]][:3] for n in names], float)
        quat = np.array(
            [q[index[n]][[6, 3, 4, 5]] for n in names], float
        )  # xyzw -> wxyz
    elif engine == "genesis":
        entity = env._genesis_entities[0]
        entity.set_qpos(
            env.data.qpos[: entity.n_qs].astype(np.float32), zero_velocity=True
        )
        links = [link.name for link in entity.links]
        p = entity.get_links_pos().cpu().numpy()
        r = entity.get_links_quat().cpu().numpy()
        pos = np.array([p[links.index(n)] for n in names], float)
        quat = np.array([r[links.index(n)] for n in names], float)
    else:  # mujoco: the model is the reference
        mujoco.mj_kinematics(model, env.data)
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
        pos, quat = env.data.xpos[ids].copy(), env.data.xquat[ids].copy()
    return _relative_to_base(pos, quat, names[0], names)


def _isaac_fk(env: Any, pose: np.ndarray, names: list[str]) -> dict:
    from ..sim.isaac.description import link_world_poses, urdf_link_name

    q = np.asarray(env.articulation.get_dof_positions()).copy()
    q[0, env._arm_indices] = pose
    env.articulation.set_dof_positions(q)
    links, transforms = link_world_poses(env.articulation.paths[0])
    transforms = np.asarray(transforms, float)
    rows = [
        links.index(n) if n in links else links.index(urdf_link_name(n)) for n in names
    ]
    pos = transforms[rows, :3]
    quat = transforms[rows][:, [6, 3, 4, 5]]  # xyzw -> wxyz
    return _relative_to_base(pos, quat, names[0], names)


def _genesis_static(env: Any, model: mujoco.MjModel) -> dict:
    entity = env._genesis_entities[0]
    links = [link.name for link in entity.links]
    mass = entity.get_links_mass().cpu().numpy().reshape(-1)
    com = entity.get_links_COM().cpu().numpy()
    inertia = entity.get_links_inertia().cpu().numpy()
    bodies = {
        n: (mass[links.index(n)], com[links.index(n)], inertia[links.index(n)])
        for n in robot_bodies(model)
    }
    dofs = {
        name: int(entity.get_joint(name).dofs_idx_local[0])
        for name in actuated_joints(model)
    }

    def column(values, dof):
        return float(
            np.asarray(
                values.cpu().numpy() if hasattr(values, "cpu") else values
            ).reshape(-1)[dof]
        )

    lower, upper = entity.get_dofs_limit()
    joints = {}
    for name, dof in dofs.items():
        joints[name] = {
            "lower": column(lower, dof),
            "upper": column(upper, dof),
            "kp": column(entity.get_dofs_kp(), dof),
            "velocity_damping": column(entity.get_dofs_kv(), dof)
            + column(entity.get_dofs_damping(), dof),
            "armature": column(entity.get_dofs_armature(), dof),
            "friction": column(entity.get_dofs_frictionloss(), dof),
        }
    return _static(bodies, joints)


def _isaac_static(env: Any, model: mujoco.MjModel) -> dict:
    from ..sim.isaac.description import urdf_link_name

    a = env.articulation
    links = list(a.link_names)
    mass = np.asarray(a.get_link_masses())[0]
    com = np.asarray(a.get_link_coms()[0])[0]
    inertia = np.asarray(a.get_link_inertias())[0]
    rows = {
        n: (links.index(n) if n in links else links.index(urdf_link_name(n)))
        for n in robot_bodies(model)
    }
    bodies = {n: (mass[i], com[i], inertia[i]) for n, i in rows.items()}
    lower, upper = (np.asarray(x)[0] for x in a.get_dof_limits())
    kp, kd = (np.asarray(x)[0] for x in a.get_dof_gains())
    armature = np.asarray(a.get_dof_armatures())[0]
    static, _, viscous = (np.asarray(x)[0] for x in a.get_dof_friction_properties())
    by_joint = {env._mujoco_joint_name(d): i for i, d in enumerate(env.dof_names)}
    joints = {}
    for name in actuated_joints(model):
        i = by_joint[name]
        joints[name] = {
            "lower": float(lower[i]),
            "upper": float(upper[i]),
            "kp": float(kp[i]),
            "velocity_damping": float(kd[i] + viscous[i]),
            "armature": float(armature[i]),
            "friction": float(static[i]),
        }
    return _static(bodies, joints)


def _cameras(env: Any, engine: str) -> dict:
    """Camera mount poses (position, wxyz) in the parent frame, as the engine holds them.

    Isaac's are its USD camera prims. Newton and Genesis hold none (their models carry no camera; they
    draw the MuJoCo model's), so they have nothing to read; MuJoCo's own are the reference.
    """
    if engine == "mujoco":
        return reference_cameras(env)
    if engine == "isaac":
        from ..sim.isaac.description import camera_local_poses

        poses = camera_local_poses(env.stage, dict(env._camera_prims))
        return {k: {"position": p, "quaternion": q} for k, (p, q) in poses.items()}
    return {}


def _base_pose(env: Any, engine: str, name: str) -> dict:
    """Where the engine holds the robot's base link (world position, wxyz) after a reset."""
    model = env.model
    if engine == "isaac":
        position, quaternion = env.articulation.get_world_poses()
        return {
            "position": np.asarray(position)[0].tolist(),
            "quaternion": np.asarray(quaternion)[0].tolist(),
        }
    if engine == "newton":
        index = [
            str(label).rsplit("/", 1)[-1] for label in env._newton_model.body_label
        ].index(name)
        q = env._s0.body_q.numpy()[index]
        return {"position": q[:3].tolist(), "quaternion": q[[6, 3, 4, 5]].tolist()}
    if engine == "genesis":
        entity = env._genesis_entities[0]
        index = [link.name for link in entity.links].index(name)
        return {
            "position": entity.get_links_pos().cpu().numpy()[index].tolist(),
            "quaternion": entity.get_links_quat().cpu().numpy()[index].tolist(),
        }
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return {
        "position": env.data.xpos[body].tolist(),
        "quaternion": env.data.xquat[body].tolist(),
    }


def read_model(env: Any, engine: str, *, poses: int, seed: int) -> dict:
    """Everything the model level compares, read from `engine`'s running model."""
    model, arm = env.model, arm_joint_ids(env)
    names = arm_bodies(model, arm)
    if engine == "newton":
        static = mujoco_static(model, env._newton_solver.mjw_model)
    elif engine == "genesis":
        static = _genesis_static(env, model)
    elif engine == "isaac":
        static = _isaac_static(env, model)
    else:
        static = mujoco_static(model)
    env.reset(seed=seed)
    base = _base_pose(env, engine, names[0])
    fk = []
    for pose in random_arm_poses(model, arm, seed, poses):
        fk.append(
            _isaac_fk(env, pose, names)
            if engine == "isaac"
            else _mujoco_family_fk(env, engine, pose, names)
        )
    static["fk"], static["base"] = fk, base
    static["cameras"] = _cameras(env, engine)
    return static


def reference_fk(env: Any, *, poses: int, seed: int) -> list[dict]:
    """The same poses through MuJoCo's own kinematics, on a private copy of the model."""
    model, arm = env.model, arm_joint_ids(env)
    names = arm_bodies(model, arm)
    data = mujoco.MjData(model)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    out = []
    for pose in random_arm_poses(model, arm, seed, poses):
        data.qpos[:] = model.qpos0
        data.qpos[[int(model.jnt_qposadr[j]) for j in arm]] = pose
        mujoco.mj_kinematics(model, data)
        out.append(
            _relative_to_base(
                data.xpos[ids].copy(), data.xquat[ids].copy(), names[0], names
            )
        )
    return out


def reference_base(env: Any) -> dict:
    """The base link where MuJoCo's own kinematics put it."""
    model, data = env.model, mujoco.MjData(env.model)
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, arm_bodies(model, arm_joint_ids(env))[0]
    )
    return {
        "position": data.xpos[body].tolist(),
        "quaternion": data.xquat[body].tolist(),
    }


def reference_cameras(env: Any) -> dict:
    model = env.model
    out = {}
    for c in range(model.ncam):
        out[_mj(model, mujoco.mjtObj.mjOBJ_CAMERA, c)] = {
            "position": model.cam_pos[c].tolist(),
            "quaternion": model.cam_quat[c].tolist(),
        }
    return out


def _core(env: Any, engine: str) -> Any:
    return env.core if engine == "isaac" else env


def _welded_contacts(env: Any) -> str:
    """The contacts the env filtered between world-welded bodies and the scene's static colliders."""
    if not env.cfg.filter_world_welded_contacts:
        return "off: every contact kept"
    pairs = env.welded_contact_filters
    if not pairs:
        return "on: no welded body collides in the MJCF"
    return "on: " + ", ".join(
        f"{link.rsplit('/', 1)[-1]} x {collider.strip('/')}" for link, collider in pairs
    )


def engine_settings(env: Any, engine: str) -> dict:
    """The settings the engine is running with, read back from it: the timestep, substeps and control
    period, where physics and rendering run, the joint model and the solver."""
    core = _core(env, engine)
    settings: dict[str, Any] = {
        "engine": engine,
        "engine_version": _version(ENGINE_PACKAGE[engine]),
        "substeps_per_control_step": int(core.n_substeps),
        "control_dt_s": float(core.control_dt),
        "control_hz": float(env.cfg.control_hz),
        # the probes draw no camera image; the renderer is not part of what they measure
        "render_device": "none (no camera is rendered)",
    }
    if engine == "isaac":
        from ..sim.isaac.description import physics_scene_settings

        scene = physics_scene_settings(env.stage)
        counts = np.asarray(env.articulation.get_solver_iteration_counts()).reshape(-1)
        settings.update(
            timestep_s=float(scene["physicsDt"]),
            physics_device="gpu" if scene["enableGPUDynamics"] else "cpu",
            joint_model="MJCF armature, joint friction and damping applied"
            if env.cfg.apply_mjcf_joint_model
            else "off (importer default: none)",
            base_collision="as the MJCF: no collider on a mesh it never collides"
            if getattr(env, "mjcf_collision_off", None)
            else "the importer's colliders",
            welded_contacts=_welded_contacts(env),
            solver={
                "type": str(scene["solverType"]),
                "broadphase": str(scene["broadphaseType"]),
                "articulation_position_iterations": int(counts[0]),
                "articulation_velocity_iterations": int(counts[1]),
                "physics_hz": float(scene["timeStepsPerSecond"]),
            },
        )
        return settings
    model = env.model
    settings["joint_model"] = "armature, joint friction and damping from the MJCF"
    if engine == "newton":
        opt = env._newton_solver.mjw_model.opt
        # The solver is given its step as an argument each call; `opt.timestep` only takes it on the first
        # step and reads the MJCF's 2 ms before that. `_newton_dt` is the step it is given.
        settings.update(
            timestep_s=float(env._newton_dt),
            physics_device=str(env._wp.get_device()),
            solver={
                "integrator": mujoco.mjtIntegrator(int(opt.integrator)).name,
                "solver": mujoco.mjtSolver(int(opt.solver)).name,
                "iterations": int(opt.iterations),
                "tolerance": float(
                    f"{np.asarray(opt.tolerance.numpy()).reshape(-1)[0]:.6g}"
                ),
                "cone": mujoco.mjtCone(int(opt.cone)).name,
                "impratio": float(
                    f"{1.0 / np.asarray(opt.impratio_invsqrt.numpy()).reshape(-1)[0] ** 2:.6g}"
                ),
                "noslip_iterations": int(opt.noslip_iterations),
            },
        )
    elif engine == "genesis":
        from ..sim.genesis.core import load_genesis

        gs = load_genesis()
        rigid = env._genesis_scene.sim.rigid_solver.options
        keys = (
            "integrator", "constraint_solver", "iterations", "tolerance", "noslip_iterations",
            "friction_cone", "impratio", "enable_torsional_friction", "enable_mujoco_compatibility",
            "box_box_detection", "max_collision_pairs", "enable_self_collision",
        )  # fmt: skip
        sim = env._genesis_scene.sim
        settings.update(
            timestep_s=float(sim.substep_dt),
            physics_device=str(gs.device),
            solver={k: str(getattr(rigid, k)) for k in keys if hasattr(rigid, k)},
        )
    else:
        settings.update(
            timestep_s=float(model.opt.timestep),
            physics_device="cpu",
            solver={
                "integrator": mujoco.mjtIntegrator(int(model.opt.integrator)).name,
                "solver": mujoco.mjtSolver(int(model.opt.solver)).name,
                "iterations": int(model.opt.iterations),
                "tolerance": float(model.opt.tolerance),
                "cone": mujoco.mjtCone(int(model.opt.cone)).name,
                "impratio": float(model.opt.impratio),
                "noslip_iterations": int(model.opt.noslip_iterations),
            },
        )
    return settings

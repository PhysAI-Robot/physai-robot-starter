"""SO-101 robot environment backed by the shared MuJoCo simulation core."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

import mujoco
import numpy as np

from ...contracts import (
    Action,
    CameraIntrinsics,
    GripperCommand,
    Header,
    ImageFrame,
    JointState,
    Observation,
    Pose,
    Quaternion,
    Twist,
    Vector3,
)
from ...control.resolver import TwistToJointResolver
from ...robots.base import RobotSpec, RobotTrainingContract
from ...robots.reach import GraspProfile, GraspReach, grasp_reach_at

from ...sim.mujoco.core import MuJoCoSimulationCore
from ...sim.mujoco.domain_randomization import (
    DomainRandomizationConfig,
    DomainRandomizationEngine,
    RandomizationMetadata,
)
from ...sim.mujoco.scenes import (
    ManipulationSceneConfig,
    SingleCubePlaceSceneConfig,
)
from ..cube_start import CubeStart
from ..layout import CubeGeometry
from .contracts import (
    ALL_JOINT_NAMES,
    ARM_JOINT_NAMES,
    GRIPPER_JOINT_NAME,
    so101_training_contract,
)
from .jog import resolve_jog
from .kinematics import PINCH_OFFSET, ArmKinematics
from .layout import (
    DEFAULT_CUBE_X_RANGE,
    DEFAULT_CUBE_Y_RANGE,
    DEFAULT_TARGET_X_RANGE,
    DEFAULT_TARGET_Y_RANGE,
    create_layout,
)
from .scene import scene_defaults

# How this arm grasps: pinch point at the cube centre, no lift, wrist top-down, the gripper
# open until the pinch point is at the cube. A tower is built from the side (`place_tilt` 0):
# the top-down grasp reaches no higher than about 0.09 m, and a flat gripper reaches 0.05 m
# and up out at 0.32 m.
SO101_GRASP = GraspProfile(
    grasp_dz=0.0,
    hover=0.045,
    carry=0.0,
    place_hover_dz=0.055,
    release_dz=0.029,
    grip_open=0.55,
    grip_hold=0.06,
    approach_dir=(0.0, 0.0, -1.0),
    open_descent=True,
    place_tilt=0.0,
    place_tilt_min_z=0.05,
    square_jaws=True,
    back_off=(0.0, 0.0, -0.005),  # away from the fixed jaw
    pinch_offset=tuple(float(v) for v in PINCH_OFFSET),
)

HOME_QPOS = np.array([0.0, -1.05, 1.25, 0.75, 0.0], dtype=np.float64)


@dataclass
class EnvConfig:
    """SO-101-specific simulation and observation settings."""

    scene: ManipulationSceneConfig = field(
        default_factory=lambda: SingleCubePlaceSceneConfig(**scene_defaults())
    )
    control_hz: float = 30.0
    render: bool = True
    cameras: tuple[str, ...] = ("front", "wrist")
    camera_stride: int = 1
    max_steps: int = 400
    randomize_cube: bool = True
    cube_x_range: tuple[float, float] = DEFAULT_CUBE_X_RANGE
    cube_y_range: tuple[float, float] = DEFAULT_CUBE_Y_RANGE
    randomize_target: bool = False
    target_x_range: tuple[float, float] = DEFAULT_TARGET_X_RANGE
    target_y_range: tuple[float, float] = DEFAULT_TARGET_Y_RANGE
    # Reachable region: when set, cube and target are redrawn until
    # their distance from the robot base lies in this range (metres), and the
    # target until it is `min_cube_target_distance` from the cube.
    spawn_radius_range: tuple[float, float] | None = None
    min_cube_target_distance: float = 0.0
    seed: int | None = None
    domain_randomization: DomainRandomizationConfig = field(
        default_factory=DomainRandomizationConfig
    )
    # Gripper actuator torque cap (N*m), emulating a current-limited servo. The
    # model's own +/-3.35 N*m rating drives a position-controlled squeeze to
    # 20-50x a cube's weight and makes the contact chatter. visual_servo's
    # shallow grip needs the cap; the scripted expert's deeper squeeze does not,
    # but the shared default stays for its other callers. Measurements are in
    # `physai-study-01`.
    gripper_force_limit: float = 0.3
    # Study 01: a JSON file (see `physai.robots.cube_start`) that moves the
    # cube's start to where another simulator puts it. Off by default; with it off
    # a reset is exactly what it was.
    cube_start: str | None = None


class SO101Env(CubeGeometry, MuJoCoSimulationCore):
    """SO-101 embodiment environment for registered task scenes."""

    def __init__(self, cfg: EnvConfig | None = None) -> None:
        self.cfg = cfg or EnvConfig()
        defaults = scene_defaults()
        missing = {
            key: value
            for key, value in defaults.items()
            if getattr(self.cfg.scene, key) is None
        }
        if missing:
            self.cfg = replace(
                self.cfg,
                scene=replace(self.cfg.scene, **missing),
            )
        self.model, self.spec = self.cfg.scene.build_model()
        self.randomization = DomainRandomizationEngine(
            self.model, self.cfg.domain_randomization
        )
        super().__init__(
            self.model,
            control_hz=self.cfg.control_hz,
            render=self.cfg.render,
            camera_width=self.cfg.scene.camera_width,
            camera_height=self.cfg.scene.camera_height,
            video_view=self.cfg.scene.video_view,
        )
        self.rng = np.random.default_rng(self.cfg.seed)

        def jid(name: str) -> int:
            index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if index < 0:
                raise KeyError(f"joint {name!r} missing from model")
            return index

        def aid(name: str) -> int:
            index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if index < 0:
                raise KeyError(f"actuator {name!r} missing from model")
            return index

        self.arm_joint_ids = np.array([jid(name) for name in ARM_JOINT_NAMES])
        self.gripper_joint_id = jid(GRIPPER_JOINT_NAME)
        self.arm_qadr = self.model.jnt_qposadr[self.arm_joint_ids]
        self.arm_vadr = self.model.jnt_dofadr[self.arm_joint_ids]
        self.grip_qadr = int(self.model.jnt_qposadr[self.gripper_joint_id])
        self.grip_vadr = int(self.model.jnt_dofadr[self.gripper_joint_id])
        self.arm_act_ids = np.array([aid(name) for name in ARM_JOINT_NAMES])
        self.grip_act_id = aid(GRIPPER_JOINT_NAME)
        self.arm_limits = self.model.jnt_range[self.arm_joint_ids].copy()
        self.grip_limits = self.model.jnt_range[self.gripper_joint_id].copy()
        if self.cfg.gripper_force_limit is not None:
            limit = float(self.cfg.gripper_force_limit)
            self.model.actuator_forcerange[self.grip_act_id] = [-limit, limit]

        self.layout = create_layout(self.model, self.cfg.scene)
        self._cube_start = (
            CubeStart.load(self.cfg.cube_start) if self.cfg.cube_start else None
        )
        self.target_sid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site"
        )
        self.kin = ArmKinematics(self.model, ee_site=self.cfg.scene.description.ee_site)
        self.jog_kin = ArmKinematics(
            self.model, ee_site="wristframe", joint_names=ARM_JOINT_NAMES[1:3]
        )
        self._jog_resolver = TwistToJointResolver(
            self.jog_kin,
            self.data,
            dt=1.0 / self.cfg.control_hz,
            position_only=True,
            # Damping this high enough to fully suppress wrist coupling
            # (~0.15) made the 2-joint solve direction-inaccurate instead:
            # e.g. holding pure -x from the home pose (near a singularity
            # for that direction) leaked most of the response into +z, so
            # "back up" visibly lifted the arm. `jog.py`'s MAX_TARGET_LEAD
            # now caps wrist coupling directly, so this only needs to keep
            # the Cartesian solve numerically stable, not do double duty.
            damping=0.03,
        )
        self._jog_target = HOME_QPOS.copy()
        self.randomization_metadata = RandomizationMetadata(
            enabled=False,
            seed=self.cfg.seed,
            friction_scale=1.0,
            mass_scale=1.0,
            lighting_scale=1.0,
            camera_position_offset={},
            clutter_position={},
        )
        self._last_action = Action(joint_position=HOME_QPOS.copy())

    @cached_property
    def robot_spec(self) -> RobotSpec:
        """Built once: the Host reads it on every tick."""
        return RobotSpec(
            name="so101",
            kind="fixed_base_manipulator",
            joint_names=ALL_JOINT_NAMES,
            action_joint_names=ARM_JOINT_NAMES,
            action_modes=("joint_position",),
            observation_modalities=("state", "images", "ee_pose"),
            capabilities=("joint_position", "arm_kinematics", "gripper", "images"),
            joint_limits={
                name: tuple(float(value) for value in limit)
                for name, limit in zip(ARM_JOINT_NAMES, self.arm_limits)
            },
            # JointRateLimiter caps command-to-command steps at 0.5 rad, but
            # this gate compares a command against the *measured* position,
            # which trails it by the servo's tracking error. Equal values would
            # reject a command the limiter considers exactly legal, so leave
            # headroom: the gate still catches IK teleports, not normal lag.
            max_joint_delta={name: 0.75 for name in ARM_JOINT_NAMES},
            metadata={
                "control_hz": self.cfg.control_hz,
                "action_schema": "so101.joint_position.v1",
                "simulator": "mujoco",
            },
            joint_state_frame="base",
            camera_frames={"front": "camera_front", "wrist": "camera_wrist"},
            units={
                "joint_position": "rad",
                "joint_velocity": "rad/s",
                "position": "m",
            },
        )

    @property
    def training_contract(self) -> RobotTrainingContract:
        """Return the configured SO-101 contract for training adapters."""
        camera_config = {
            name: {
                "width": self.cfg.scene.camera_width,
                "height": self.cfg.scene.camera_height,
                "encoding": "rgb8",
            }
            for name in self.cfg.cameras
        }
        return so101_training_contract(camera_config=camera_config)

    def gripper_to_joint(self, normalized: float) -> float:
        lo, hi = self.grip_limits
        return float(lo + np.clip(normalized, 0.0, 1.0) * (hi - lo))

    def joint_to_gripper(self, q: float) -> float:
        lo, hi = self.grip_limits
        return float(np.clip((q - lo) / (hi - lo), 0.0, 1.0))

    def resolve_twist_jog(
        self,
        twist: Twist,
        joint_state: JointState,
        gripper: GripperCommand | None = None,
    ) -> Action:
        return resolve_jog(
            twist,
            joint_state,
            cartesian_resolver=self._jog_resolver,
            target=self._jog_target,
            shoulder_pan_limits=tuple(self.arm_limits[0]),
            wrist_flex_limits=tuple(self.arm_limits[3]),
            wrist_roll_limits=tuple(self.arm_limits[4]),
            dt=self._jog_resolver.dt,
            gripper=gripper,
        )

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.reset_simulation()
        self.data.qpos[self.arm_qadr] = HOME_QPOS
        self.data.qpos[self.grip_qadr] = self.gripper_to_joint(1.0)
        self._jog_target = HOME_QPOS.copy()

        protected_xy = self.layout.reset(self.data, self.rng, self.cfg)
        if self._cube_start is not None:
            protected_xy = self.layout.move_cube_start(
                self.data,
                protected_xy,
                self._cube_start,
                seed if seed is not None else self.cfg.seed,
            )
        self.randomization_metadata = self.randomization.apply(
            self.rng,
            seed=seed if seed is not None else self.cfg.seed,
            protected_xy=protected_xy,
        )
        self.upload_textures(self.randomization.pop_dirty_textures())
        self.layout.show_target()

        self.data.ctrl[self.arm_act_ids] = HOME_QPOS
        self.data.ctrl[self.grip_act_id] = self.gripper_to_joint(1.0)
        mujoco.mj_forward(self.model, self.data)
        self._last_action = Action(
            joint_position=HOME_QPOS.copy(),
            gripper=GripperCommand(position=1.0),
        )
        return self.observe()

    def send_action(self, action: Action) -> None:
        if action.joint_position is None:
            raise ValueError(
                "Action.joint_position is required by this env. Convert a Twist "
                "command with physai.control.TwistToJointResolver first."
            )
        q_arm = np.clip(
            action.joint_position.reshape(5),
            self.arm_limits[:, 0],
            self.arm_limits[:, 1],
        )
        self.data.ctrl[self.arm_act_ids] = q_arm
        gripper = action.gripper or GripperCommand()
        self.data.ctrl[self.grip_act_id] = self.gripper_to_joint(gripper.clipped())

    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict]:
        self.send_action(action)
        self.step_simulation()
        self._last_action = action
        observation = self.observe()
        info: dict = {}
        reward = 0.0
        terminated = False
        truncated = self.step_count >= self.cfg.max_steps
        info["randomization"] = self.randomization_metadata.as_dict()
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        super().close()

    def gripper_contact_force(self) -> float:
        """Total normal force (N) on the two gripper pads right now."""
        pads = {
            geom
            for geom in range(self.model.ngeom)
            if (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            ).endswith(("pad_static", "pad_moving"))
        }
        wrench, total = np.zeros(6), 0.0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.geom1 in pads or contact.geom2 in pads:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                total += float(wrench[0])
        return total

    def joint_state(self) -> JointState:
        position = np.concatenate(
            [
                self.data.qpos[self.arm_qadr],
                [self.data.qpos[self.grip_qadr]],
            ]
        )
        velocity = np.concatenate(
            [
                self.data.qvel[self.arm_vadr],
                [self.data.qvel[self.grip_vadr]],
            ]
        )
        effort = np.concatenate(
            [
                self.data.actuator_force[self.arm_act_ids],
                [self.data.actuator_force[self.grip_act_id]],
            ]
        )
        return JointState(
            name=ALL_JOINT_NAMES,
            position=position,
            velocity=velocity,
            effort=effort,
            header=Header(stamp=float(self.data.time), frame_id="base"),
        )

    def render_camera(self, name: str) -> np.ndarray:
        if not self.render_enabled:
            raise RuntimeError("env constructed with render=False")
        return super().render_camera(name)

    def camera_calibration(self, name: str) -> tuple[CameraIntrinsics, Pose]:
        """This camera's pinhole intrinsics and its pose in the base frame.

        The pose is converted from MuJoCo's camera-axis convention (x right,
        y up, z backward) to the ROS optical-frame convention `ImageFrame
        .extrinsics` documents (x right, y down, z forward), so a policy
        never has to
        know a simulator's own axis convention.
        """
        camera_id = self.model.camera(name).id
        width, height = self.cfg.scene.camera_width, self.cfg.scene.camera_height
        fy = height / (
            2.0 * np.tan(np.deg2rad(float(self.model.cam_fovy[camera_id])) / 2.0)
        )
        # `fovy` is the vertical field of view and pixels are square, so the
        # focal length in pixels is the same on both axes at every aspect
        # ratio (the horizontal field of view already carries it).
        intrinsics = CameraIntrinsics(
            fx=fy, fy=fy, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0
        )
        rotation = self.data.cam_xmat[camera_id].reshape(3, 3) @ np.diag(
            [1.0, -1.0, -1.0]
        )
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.reshape(9))
        position = self.data.cam_xpos[camera_id].copy()
        if not self.cfg.domain_randomization.camera_shift_calibrated:
            # The camera moved but the policy's calibration did not: report
            # where the camera was mounted, not where it is.
            body_rotation = self.data.xmat[self.model.cam_bodyid[camera_id]]
            position -= body_rotation.reshape(3, 3) @ self.randomization.camera_shift(
                camera_id
            )
        extrinsics = Pose(
            position=Vector3.from_array(position),
            orientation=Quaternion.from_mujoco(quat),
        )
        return intrinsics, extrinsics

    def observe(self) -> Observation:
        images: dict[str, ImageFrame] = {}
        if (
            self.render_enabled
            and self.cfg.camera_stride > 0
            and self.step_count % self.cfg.camera_stride == 0
        ):
            for camera in self.cfg.cameras:
                intrinsics, extrinsics = self.camera_calibration(camera)
                images[camera] = ImageFrame(
                    data=self.render_camera(camera),
                    camera_name=camera,
                    header=Header(
                        stamp=float(self.data.time),
                        frame_id=f"camera_{camera}",
                    ),
                    intrinsics=intrinsics,
                    extrinsics=extrinsics,
                )
        return Observation(
            joint_state=self.joint_state(),
            images=images,
            ee_pose=self.kin.fk(self.data),
            step=self.step_count,
            sim_time=float(self.data.time),
        )

    @property
    def target_color(self) -> str | None:
        """The color the current episode asks for (sorting scenes only)."""
        return self.layout.target_color

    @property
    def cube_pos(self) -> np.ndarray:
        return self.layout.cube_pos(self.data)

    @property
    def cube_geom_id(self) -> int:
        """Collision geom of the cube the task is currently asking for."""
        return self.layout.cube_geom_id()

    @property
    def cube_positions(self) -> dict[str, np.ndarray]:
        return self.layout.cube_positions(self.data)

    @property
    def target_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.target_sid].copy()

    @property
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.kin.site_id].copy()

    @property
    def table_top(self) -> float:
        return self.cfg.scene.table_pos[2] + self.cfg.scene.table_size[2]

    @property
    def cube_half(self) -> float:
        return self.cfg.scene.cube_half

    @property
    def rest_z(self) -> float:
        """Height a cube resting on the table sits at.

        `SO101VisualServoPolicy._waypoint()` reads this instead of
        `table_top + cube_half` inline, so the same call works against
        `SO101IsaacEnv` (which has no table or `cfg.scene` at all).
        """
        return self.table_top + self.cube_half

    def pinch_center(self) -> np.ndarray:
        """Where the gripper's pinch point currently is.

        A no-arg wrapper of `self.kin.pinch_center(self.data)`, so callers
        (`SO101PickPlaceExpert`, `SO101VisualServoPolicy`) can read it
        without holding a MuJoCo `data` reference — `SO101IsaacEnv` has the
        same method, backed by observed joint state instead.
        """
        return self.kin.pinch_center(self.data)

    def grasp_profile(self) -> GraspProfile:
        """How this arm grasps a cube."""
        return SO101_GRASP

    def grasp_reach_defaults(self) -> dict[str, float]:
        """Pinch height, hover clearance and carry lift `grasp_reach` uses unless told."""
        return self.grasp_profile().reach_defaults(self.rest_z)

    def grasp_reach(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
        hover: float | None = None,
        carry: float | None = None,
        tilt: float = 90.0,
        q_init: np.ndarray | None = None,
    ) -> GraspReach:
        """Whether the arm grasps an object at (x, y) with the gripper `tilt` degrees below horizontal.

        90 is top-down; below that the gripper points away from the base along (x, y).
        `q_init` is a joint-state position vector to start the IK from (default: the
        kinematics' own)."""
        phi, t = np.arctan2(y, x), np.radians(tilt)
        direction = np.array(
            [np.cos(phi) * np.cos(t), np.sin(phi) * np.cos(t), -np.sin(t)]
        )
        return grasp_reach_at(
            self.kin,
            self.grasp_reach_defaults(),
            x,
            y,
            direction,
            z=z,
            hover=hover,
            carry=carry,
            q_init=q_init,
        )

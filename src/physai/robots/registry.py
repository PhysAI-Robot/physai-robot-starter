"""Runtime registry for robot embodiment factories.

Adding a robot is one call: build a `RobotDescriptor` bundling its factories
and pass it to `register_embodiment()`, which stores that one descriptor. A
robot-owned policy (so101's core "demo", or a plugin's own policy) calls
`register_robot_policy()` directly, since it registers
independently of — and often after — the embodiment itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..contracts import PolicyTraits
from .base import RobotPort

RobotFactory = Callable[..., RobotPort]
ROS2NodeFactory = Callable[..., Any]
EnvConfigFactory = Callable[..., Any]
NavigationFactory = Callable[..., Any]
SceneDefaultsFactory = Callable[[], dict[str, Any]]
RobotPolicyFactory = Callable[..., Any]
SharedAttachHook = Callable[[Any], None]
SharedInstanceFactory = Callable[[Any, Any], Any]
JogFactory = Callable[[Any], Callable[..., Any]]


@dataclass(frozen=True)
class RobotDescriptor:
    """Everything one embodiment registers, bundled for one `register_embodiment()` call."""

    factory: RobotFactory
    kind: str | None
    simulators: tuple[str, ...] = ("mujoco",)
    scene_defaults: SceneDefaultsFactory | None = None
    default_task: str | None = None
    env_config: EnvConfigFactory | None = None
    ros2_node: ROS2NodeFactory | None = None
    navigation: NavigationFactory | None = None
    shared_attach: SharedAttachHook | None = None
    shared_instance: SharedInstanceFactory | None = None
    jog: JogFactory | None = None


_ROBOTS: dict[str, RobotDescriptor] = {}
_POLICY_FACTORIES: dict[tuple[str, str], RobotPolicyFactory] = {}
_POLICY_TRAITS: dict[tuple[str, str], PolicyTraits] = {}


def register_embodiment(name: str, descriptor: RobotDescriptor) -> RobotDescriptor:
    """Register every factory one embodiment owns in a single call.

    This is the seam for adding a new robot: build one `RobotDescriptor` and
    call this once.
    """
    if name in _ROBOTS:
        raise ValueError(f"robot {name!r} is already registered")
    _ROBOTS[name] = descriptor
    return descriptor


def register_robot_policy(
    robot_name: str,
    policy_name: str,
    factory: RobotPolicyFactory,
    *,
    traits: PolicyTraits = PolicyTraits(),
) -> RobotPolicyFactory:
    """Register a policy implementation owned by one robot adapter."""
    key = (robot_name, policy_name)
    if key in _POLICY_FACTORIES:
        raise ValueError(
            f"policy {policy_name!r} for robot {robot_name!r} is already registered"
        )
    _POLICY_FACTORIES[key] = factory
    _POLICY_TRAITS[key] = traits
    return factory


def _having(field: str) -> dict[str, Any]:
    """Robot name -> the value of one optional descriptor field, where it is set."""
    _load_builtins()
    return {
        name: getattr(descriptor, field)
        for name, descriptor in _ROBOTS.items()
        if getattr(descriptor, field) is not None
    }


def robot_kind(name: str) -> str | None:
    """Return the registered embodiment kind without constructing the robot."""
    _load_builtins()
    descriptor = _ROBOTS.get(name)
    return None if descriptor is None else descriptor.kind


def scene_defaults(name: str) -> dict[str, Any]:
    """Return robot-owned defaults for generic scene attachment fields."""
    factory = _having("scene_defaults").get(name)
    return {} if factory is None else dict(factory())


def default_task(name: str) -> str | None:
    """The task a robot runs when none is named, or None if it has no task."""
    return _having("default_task").get(name)


def available_robots() -> tuple[str, ...]:
    _load_builtins()
    return tuple(sorted(_ROBOTS))


def available_ros2_robots() -> tuple[str, ...]:
    """Return robots with a registered ROS2 node adapter."""
    return tuple(sorted(_having("ros2_node")))


def available_simulators(name: str) -> tuple[str, ...]:
    """The simulator engines a registered robot's factory can build."""
    _load_builtins()
    try:
        return _ROBOTS[name].simulators
    except KeyError as exc:
        choices = ", ".join(available_robots())
        raise ValueError(f"unknown robot {name!r}; available: {choices}") from exc


def create_robot(
    name: str,
    *,
    adapter: str = "direct",
    simulator: str = "mujoco",
    renderer: str | None = None,
    **kwargs: Any,
) -> RobotPort:
    """Create a robot through the selected simulator engine and transport adapter.

    `renderer` names the engine that draws its cameras (default: the
    simulator's own); a robot supports as renderers the engines it supports as
    simulators.
    """
    _load_builtins()
    try:
        descriptor = _ROBOTS[name]
    except KeyError as exc:
        choices = ", ".join(available_robots())
        raise ValueError(f"unknown robot {name!r}; available: {choices}") from exc
    if simulator not in descriptor.simulators:
        choices = ", ".join(descriptor.simulators)
        raise ValueError(
            f"robot {name!r} does not support simulator {simulator!r}; "
            f"available: {choices}"
        )
    if renderer not in (None, simulator):
        if renderer not in descriptor.simulators:
            choices = ", ".join(descriptor.simulators)
            raise ValueError(
                f"robot {name!r} does not support renderer {renderer!r}; "
                f"available: {choices}"
            )
    if renderer is not None and len(descriptor.simulators) > 1:
        # Passed on even when it names the simulator: a Newton or Genesis env draws with
        # MuJoCo until its own renderer is attached.
        kwargs["renderer"] = renderer
    return descriptor.factory(adapter=adapter, simulator=simulator, **kwargs)


def has_robot_policy(robot_name: str, policy_name: str) -> bool:
    """Whether a robot owns a policy of this name (plugin policies register on import)."""
    _load_builtins()
    return (robot_name, policy_name) in _POLICY_FACTORIES


def robot_policy_traits(robot_name: str, policy_name: str) -> PolicyTraits:
    """The traits a robot-owned policy registered with."""
    _load_builtins()
    return _POLICY_TRAITS[(robot_name, policy_name)]


def robot_policies(robot_name: str | None = None) -> tuple[str, ...]:
    """Names of robot-owned policies, for one robot or for any robot."""
    _load_builtins()
    return tuple(
        sorted(
            {
                policy
                for robot, policy in _POLICY_FACTORIES
                if robot_name is None or robot == robot_name
            }
        )
    )


def create_robot_policy(robot_name: str, policy_name: str, **kwargs: Any) -> Any:
    """Create a robot-owned policy without importing its implementation."""
    _load_builtins()
    try:
        factory = _POLICY_FACTORIES[(robot_name, policy_name)]
    except KeyError as exc:
        raise ValueError(f"robot {robot_name!r} has no policy {policy_name!r}") from exc
    return factory(**kwargs)


def create_ros2_node(name: str, node: Any, **kwargs: Any) -> Any:
    """Create an embodiment ROS2 node through the shared registry."""
    factories = _having("ros2_node")
    try:
        factory = factories[name]
    except KeyError as exc:
        choices = ", ".join(sorted(factories))
        raise ValueError(f"unknown ROS2 robot {name!r}; available: {choices}") from exc
    return factory(node, **kwargs)


def create_env_config(name: str, *, simulator: str | None = None, **kwargs: Any) -> Any:
    """Create an embodiment-owned environment config through the registry.

    `simulator` is only forwarded to the robot's factory when it declares
    more than one supported simulator (see `RobotDescriptor.simulators`);
    a single-simulator robot's config factory never has to accept or ignore
    a parameter it has no second value for.
    """
    _load_builtins()
    factories = _having("env_config")
    try:
        factory = factories[name]
    except KeyError as exc:
        choices = ", ".join(sorted(factories))
        raise ValueError(f"unknown robot {name!r}; available: {choices}") from exc
    if len(_ROBOTS[name].simulators) > 1:
        kwargs = {"simulator": simulator or _ROBOTS[name].simulators[0], **kwargs}
    return factory(**kwargs)


def navigate(name: str, **kwargs: Any) -> Any:
    """Run a robot's registered navigation baseline."""
    factories = _having("navigation")
    try:
        factory = factories[name]
    except KeyError as exc:
        choices = ", ".join(sorted(factories)) or "none"
        raise ValueError(
            f"robot {name!r} has no registered navigation baseline; available: {choices}"
        ) from exc
    return factory(**kwargs)


def create_jog_resolver(name: str, robot: Any) -> Callable[..., Any] | None:
    """The robot's resolver from a Cartesian jog twist to a joint `Action`, if any.

    Called with the constructed robot (or the port wrapping it), which owns the
    state the resolver reads. A robot without jogging returns None, and a UI
    hides its jog controls.
    """
    factory = _having("jog").get(name)
    return None if factory is None else factory(robot)


def shared_attach(name: str, spec: Any) -> None:
    """Call the robot's shared-world attach hook, if it registered one."""
    hook = _having("shared_attach").get(name)
    if hook is not None:
        hook(spec)


def create_shared_instance(name: str, world: Any, config: Any) -> Any:
    """Build a robot's shared-world instance adapter through the registry."""
    factories = _having("shared_instance")
    try:
        factory = factories[name]
    except KeyError as exc:
        choices = ", ".join(sorted(factories)) or "none"
        raise ValueError(
            f"robot {name!r} has no registered shared-world instance; "
            f"available: {choices}"
        ) from exc
    return factory(world, config)


def _load_builtins() -> None:
    # Core ships one robot-owned policy, so101's "demo". Every other robot
    # policy comes from a plugin a manifest names (see physai.plugins); it
    # registers itself with register_robot_policy() on import.
    if ("so101", "demo") not in _POLICY_FACTORIES:
        from .so101.demo_policy import make_demo_policy

        register_robot_policy(
            "so101",
            "demo",
            make_demo_policy,
            # Newton and Genesis come with "mujoco" (PolicyTraits.runs_on).
            traits=PolicyTraits(simulators=("mujoco", "isaac")),
        )
    if "so101" not in _ROBOTS:
        from .so101.factory import make_so101, so101_env_config
        from .so101.jog import so101_jog_resolver
        from .so101.ros2_node import SO101ROS2Node
        from .so101.scene import scene_defaults as so101_scene_defaults
        from .so101.shared import SO101SharedInstance, so101_shared_attach

        register_embodiment(
            "so101",
            RobotDescriptor(
                factory=make_so101,
                kind="fixed_base_manipulator",
                simulators=("mujoco", "isaac", "newton", "genesis"),
                scene_defaults=so101_scene_defaults,
                default_task="single_cube_place",
                env_config=so101_env_config,
                ros2_node=SO101ROS2Node,
                shared_attach=so101_shared_attach,
                shared_instance=SO101SharedInstance,
                jog=so101_jog_resolver,
            ),
        )
    if "viperx300s" not in _ROBOTS:
        from .viperx300s.factory import viperx300s_env_config, make_viperx300s
        from .viperx300s.scene import scene_defaults as viperx300s_scene_defaults

        register_embodiment(
            "viperx300s",
            RobotDescriptor(
                factory=make_viperx300s,
                kind="fixed_base_manipulator",
                simulators=("mujoco", "isaac", "newton", "genesis"),
                scene_defaults=viperx300s_scene_defaults,
                default_task="single_cube_place",
                env_config=viperx300s_env_config,
            ),
        )
    if "turtlebot4" not in _ROBOTS:
        from .turtlebot.env import TurtleBot4Config
        from .turtlebot.factory import make_turtlebot4
        from .turtlebot.navigation import navigate_to_coordinates
        from .turtlebot.ros2_node import TurtleBot4ROS2Node
        from .turtlebot.shared import TurtleBot4SharedInstance

        register_embodiment(
            "turtlebot4",
            RobotDescriptor(
                factory=make_turtlebot4,
                kind="mobile_base",
                env_config=TurtleBot4Config,
                ros2_node=TurtleBot4ROS2Node,
                navigation=navigate_to_coordinates,
                shared_instance=TurtleBot4SharedInstance,
            ),
        )

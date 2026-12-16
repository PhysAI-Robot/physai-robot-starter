"""Run a session and look at it: a quick check, the viewer or web host, a video, a recording.

For numbers you compare across policies use `eval_policy.py`; both run the session in
a manifest and stop an episode the same way.

python scripts/run_sim.py                      # the robot's demo policy, 1 episode
python scripts/run_sim.py --manifest configs/manifests/so101_single_cube_fixed_place.yaml
python scripts/run_sim.py --episodes 5 --seed 0
python scripts/run_sim.py --video --episodes 5 --seed 0
python scripts/run_sim.py --record --video     # also save every input as data (outputs/)
python scripts/run_sim.py --policy constant    # baseline: do nothing
python scripts/run_sim.py --viewer             # native MuJoCo viewer
python scripts/run_sim.py --viewer --serve     # native viewer plus shared web host
python scripts/run_sim.py --serve              # web host only, no desktop window
python scripts/run_sim.py --sim isaac --manifest configs/manifests/so101_single_cube_fixed_place.yaml --policy constant
                                                # the same manifest on Isaac Sim; --video, --record
                                                # and --serve (web viewer) work as on MuJoCo
                                                # (no --viewer/--dataset with --serve; needs
                                                # isaacsim installed, see README.md; not exercised
                                                # by this repo's own CI)

A run is described by a session manifest (`--manifest`, default: the SO-101
single-cube pick-and-place). A policy from your own module is named in the
manifest together with that module in its `plugins:` list.
"""

from __future__ import annotations

import argparse
import signal
import threading
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from _cli import new_parser
from _common_args import (
    add_camera_resolution,
    add_episodes,
    add_max_steps,
    add_policy,
    add_policy_args,
    DEFAULT_MANIFEST,
    add_run_outputs,
    add_seed,
    add_simulator,
    add_list_policies,
    policy_kwargs,
    print_policies,
)

from _outputs import RunOutputs, wants_cameras
from physai.config import SessionManifest, load_manifest
from physai.config.compat import with_overrides
from physai.robots import has_robot_policy
from physai.runtime import RenderGlitch, Session, run_episode
from physai.runtime import create_session as _create_session
from physai.web.host import Host


# What a headless episode runs when neither --policy nor the manifest names one:
# the robot's demo policy if it has one, otherwise the do-nothing policy.
def default_headless_policy(robot: str) -> str:
    return "demo" if has_robot_policy(robot, "demo") else "constant"


def create_session(manifest: SessionManifest, **kwargs) -> Session:
    """`physai.runtime.create_session`, with a bad policy input reported as a CLI error."""
    try:
        return _create_session(manifest, **kwargs)
    except ValueError as exc:
        raise SystemExit(f"run_sim.py: error: {exc}") from exc


def parse_args(
    argv: list[str] | None = None,
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    ap = new_parser(__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="session manifest to run (for example "
        "configs/manifests/turtlebot4.yaml or heterogeneous_world.yaml)",
    )
    add_simulator(ap)
    # No `choices`: a plugin the manifest loads can add policies, so the name
    # is checked after the manifest is loaded (physai.config.compat).
    add_policy(
        ap,
        help="override the manifest's policy; viewer/serve stays idle unless "
        "this or the manifest names one",
    )
    add_episodes(ap, default=1)
    add_seed(ap, default=None, help="override the seed (default: the manifest's, or 0)")
    add_max_steps(ap, help="override the episode length")
    add_policy_args(ap)
    add_list_policies(ap)
    add_camera_resolution(ap)
    add_run_outputs(ap)
    ap.add_argument(
        "--dataset",
        type=Path,
        help="with --serve: record browser episodes into this dataset folder "
        "(episode_NNNNN.npz + meta.json; an existing dataset there is continued)",
    )
    ap.add_argument(
        "--viewer",
        action="store_true",
        help="open MuJoCo's native interactive scene viewer",
    )
    ap.add_argument(
        "--serve",
        action="store_true",
        help="serve the same authoritative simulation to the web viewer; "
        "without --viewer, this runs with no desktop window",
    )
    ap.add_argument("--host", default="127.0.0.1", help="web host bind address")
    ap.add_argument("--port", type=int, default=8000, help="web host port")
    return ap, ap.parse_args(argv)


def build_manifest(
    ap: argparse.ArgumentParser, args: argparse.Namespace
) -> SessionManifest:
    """The session the flags describe, with command-line overrides applied."""
    manifest = load_manifest(args.manifest)

    if manifest.world is not None and args.policy:
        ap.error("--policy cannot be used with a shared world")
    if args.policy == "replay":
        ap.error("--policy replay needs recorded actions: use eval_policy.py --dataset")
    try:
        return with_overrides(
            manifest,
            seed=args.seed,
            max_steps=args.max_steps,
            camera_resolution=args.camera_resolution,
            policy=args.policy,
            simulator=args.simulator,
            renderer=args.renderer,
        )
    except ValueError as exc:
        ap.error(str(exc))


def main(argv: list[str] | None = None) -> int:
    ap, args = parse_args(argv)
    if args.list_policies:
        return print_policies(args.manifest, exclude=("replay",))
    if args.record and args.serve:
        ap.error("--record writes per-episode files; with --serve use --dataset")
    if args.dataset and not args.serve:
        ap.error("--dataset records browser episodes and needs --serve")

    manifest = build_manifest(ap, args)
    if manifest.world is not None and not (args.viewer or args.serve):
        ap.error("a shared-world session requires --viewer or --serve")
    if args.dataset and manifest.world is not None:
        ap.error("--dataset is not available with a shared world")
    if manifest.simulator != "mujoco":
        if args.viewer:
            ap.error(
                f"--viewer is MuJoCo-only; simulator {manifest.simulator!r} "
                "supports --serve (web viewer) or headless episodes"
            )
        if args.serve and args.dataset:
            ap.error("--dataset is MuJoCo-only")
    if (args.viewer or args.serve) and manifest.renderer == "genesis":
        ap.error(
            "--render genesis does not work with --viewer or --serve: their cameras "
            "are drawn by MuJoCo. Drop --render genesis, or record with --video"
        )

    if args.viewer or args.serve:
        return run_viewer(args, manifest)
    return run_episodes(args, manifest)


def run_episodes(args: argparse.Namespace, manifest: SessionManifest) -> int:
    if manifest.policy_for(manifest.robots[0]) == "idle":
        if manifest.simulator == "isaac":
            raise SystemExit(
                f"--policy is required for simulator {manifest.simulator!r}: the "
                f"default headless policy ({default_headless_policy(manifest.robots[0].robot)!r}) needs "
                "MuJoCo-only kinematics (ArmKinematics)"
            )
        manifest = with_overrides(
            manifest, policy=default_headless_policy(manifest.robots[0].robot)
        )
    policy_name = manifest.policy_for(manifest.robots[0])
    # Built once — a lerobot checkpoint is expensive to reload per episode.
    session = create_session(
        manifest,
        render=wants_cameras(args),
        policy_kwargs=policy_kwargs(args),
    )
    runtime = session.runtime
    env = runtime.robot
    seed = manifest.simulation.seed
    outputs = RunOutputs(
        runtime,
        args,
        simulator=manifest.simulator,
        robot=manifest.robots[0].robot,
        policy=policy_name,
        task=policy_name,
        fps=env.cfg.control_hz,
    )
    successes = 0

    for ep in range(args.episodes):
        try:
            outcome = run_episode(runtime, seed + ep, outputs.begin())
        except RenderGlitch as exc:
            session.close()
            raise SystemExit(f"episode {ep}: {exc}; restart the run") from exc
        randomization = getattr(env, "randomization_metadata", None)
        if randomization is not None:
            print(f"  randomization={randomization.as_dict()}")

        successes += outcome.success
        distance = outcome.info.get("dist_cube_target")
        suffix = f" dist_cube_target={distance:.3f}" if distance is not None else ""
        refused = f" UNSAFE: {outcome.violation}" if outcome.violation else ""
        print(
            f"episode {ep}: success={outcome.success} steps={outcome.steps} "
            f"return={outcome.reward:.2f}{suffix}{refused}"
        )

        outputs.save(outcome.success, seed + ep)

    outputs.close()
    session.close()
    print(f"\n{successes}/{args.episodes} successful")
    return 0


def wait_for_shutdown() -> None:
    """Block the main thread until Ctrl+C or SIGTERM.

    Containers and process managers stop a service with SIGTERM, so it is
    handled like Ctrl+C: the caller's ``finally`` block then stops the web
    server and the physics host in order instead of being killed mid-render.
    The wait is polled with a timeout because an untimed ``Event.wait`` is not
    reliably interrupted by signals on Windows.
    """
    stop = threading.Event()

    def request_stop(signum, frame) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    while not stop.wait(0.5):
        pass


def build_host(
    args: argparse.Namespace, manifest: SessionManifest
) -> tuple[Host, Session]:
    session = create_session(
        manifest,
        render=True,
        host_driven=True,
        policy_kwargs=({} if manifest.world is not None else policy_kwargs(args)),
    )
    if session.world is not None:
        return Host.for_world(session.world, session.instances), session
    robot = session.runtime.robot
    host = Host.for_robot(
        robot,
        robot_name=session.robot_name,
        policy=session.runtime.policy,
        reset_seed=manifest.simulation.seed,
        async_cameras=session.host_renders_cameras,
        record_dir=args.dataset,
    )
    return host, session


def serve_on_own_loop(server) -> None:
    """Run uvicorn without `asyncio.run`, which Isaac Sim's Kit app replaces
    with a version that rejects uvicorn's `loop_factory` argument."""
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(server.serve())
    finally:
        loop.close()


def run_viewer(args: argparse.Namespace, manifest: SessionManifest) -> int:
    if args.viewer:
        import mujoco
        import mujoco.viewer
    host, _session = build_host(args, manifest)
    # Isaac Sim, as the simulator or the renderer, must be driven from the thread
    # that created it, so the host loop takes the main thread.
    isaac = "isaac" in (manifest.simulator, manifest.renderer)
    if not isaac:
        host.start()
    server = None
    server_thread = None
    if args.serve:
        try:
            import uvicorn

            from physai.web.app import create_app
        except ImportError as exc:
            if not isaac:
                host.stop()
            raise SystemExit(
                "fastapi/uvicorn are missing; reinstall with: uv sync"
            ) from exc
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(host=host),
                host=args.host,
                port=args.port,
                log_level="info",
            )
        )
        server_thread = threading.Thread(
            target=serve_on_own_loop if isaac else server.run,
            args=(server,) if isaac else (),
            daemon=True,
        )
        server_thread.start()

    try:
        if isaac:
            # Signals just stop the host loop on the main thread.
            print(f"Isaac host running. Web viewer: http://{args.host}:{args.port}/")
            print("Press Ctrl+C to stop.")
            signal.signal(signal.SIGINT, lambda *_: host.stop())
            signal.signal(signal.SIGTERM, lambda *_: host.stop())
            host.run()
        elif not args.viewer:
            # No desktop window: --serve alone runs headless.
            print(f"Headless host running. Web viewer: http://{args.host}:{args.port}/")
            print("Press Ctrl+C to stop.")
            wait_for_shutdown()
        else:
            print("MuJoCo viewer open. Close the window to exit.")
            if args.serve:
                print(f"Web viewer: http://{args.host}:{args.port}/")
            # Host.start() steps physics on its own thread. launch_passive's
            # own render thread reads its mjData continuously, not only at
            # sync() — sharing host.data directly races that render thread
            # against Host's physics/camera threads (both guarded by
            # host.physics_lock, which the native viewer knows nothing
            # about). Mirror Host._camera_loop's pattern instead: render a
            # private copy, refreshed each tick under the same lock (docs/DECISIONS.md, E).
            viewer_data = mujoco.MjData(host.model)
            with mujoco.viewer.launch_passive(host.model, viewer_data) as viewer:
                period = 1.0 / host.control_hz
                while viewer.is_running():
                    with host.physics_lock:
                        mujoco.mj_copyData(viewer_data, host.model, host.data)
                    viewer.sync()
                    time.sleep(period)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=2.0)
        host.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

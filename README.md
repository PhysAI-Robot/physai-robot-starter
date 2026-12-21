# PhysAI Robot Starter

An open-source platform for embodied AI and robotics. It puts robots, tasks, policies and
simulators behind stable observation and action contracts, so the same policy runs on a
different robot, simulator or transport without rewriting it. Run a session from one YAML
manifest, watch and drive it in the browser, and plug your own robot, task or policy in with
one file and one registration call.

<p align="center">
  <img src="docs/media/viewer_so101.gif" width="760"
       alt="The PhysAI browser viewer replaying a pick-and-place: an SO-101 arm picks up a cube and places it on a green pad, with joint readouts, tip pose and live camera panels">
</p>

<p align="center">
  <em>The browser viewer started by <code>run_sim.py --serve</code>, replaying a recorded
  scripted pick-and-place episode: 3D scene, joints, tip pose and live camera panels.</em>
</p>

- **Contracts, not glue.** `Observation`, `Action`, `RobotSpec` capabilities and a safety gate
  sit between every policy and every robot; adding a robot is a descriptor, not a fork.
- **Several robots, one world.** Heterogeneous robots (an arm and a mobile base today) share
  one scene, clock and viewer.
- **Simulator, renderer and transport are independent.** MuJoCo, Isaac Sim, Newton or Genesis World for the
  physics (`--sim`) and for drawing the cameras (`--render`), in any pairing; direct in-process
  calls for speed, ROS2 Jazzy topics for integration.
- **Reproducible runs.** Seeds, scenes and settings live in a session manifest; evaluation,
  demonstration collection and video recording share one episode loop.
- **Your research stays outside the core.** Robots, the contracts and a minimal `demo` policy
  live here; your own scenes, tasks and policies live in your own folder and register themselves
  when a manifest lists that module under `plugins:`. Core never imports a plugin by name
  ([DECISIONS.md G](docs/DECISIONS.md#g-plugins-load-by-name-from-the-manifest-core-ships-a-demo-policy)).
  This project's studies are such a plugin: a separate repository cloned into the git-ignored
  `research/` folder, for example `physai-study-01`
  ([DECISIONS.md F](docs/DECISIONS.md#f-research-is-a-folder-you-fill-with-a-plugin-repo-a-paper-ships-as-its-own-repo)).

<p align="center">
  <img src="docs/media/viewer_multi_robot.png" width="560"
       alt="SO-101 arm and TurtleBot4 base in one shared MuJoCo world">
</p>

**Status:** simulation only. See the [roadmap](ROADMAP.md) for scope.

## Install

Ubuntu 24.04 LTS and Python 3.12 are the baseline (ROS2 Jazzy targets it; the Docker image
includes ROS2). The direct simulator runs without ROS2, and CUDA is optional. Install
[`uv`](https://docs.astral.sh/uv/), then from the project root:

```bash
uv sync                       # MuJoCo, viewer, tests, Newton, PyTorch + LeRobot (add --extra isaac for Isaac Sim)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest tests/ -q
```

A plain `uv sync` installs MuJoCo, Newton and the training stack (PyTorch + LeRobot). Two engines are optional
extras, and both fit in the same environment: Isaac Sim (several GB, an NVIDIA GPU, an accepted EULA) with
`uv sync --extra isaac`, Genesis World with `uv sync --extra genesis`, or both with
`uv sync --extra isaac --extra genesis`. Tests for a part the machine cannot run (Isaac Sim without
`OMNI_KIT_ACCEPT_EULA=YES`, Newton or Genesis without an NVIDIA GPU) skip.

The core, its scripts and `tests/` run without `research/`. To use a plugin repository such as
[`physai-study-01`](https://github.com/PhysAI-Robot/physai-study-01), clone it into `research/`
(`git clone <repo> research`); its tests run with `pytest research/tests -q`, and its CI lives in that repo.

### Bring your own research

Put a module next to `src/` (for example `my_lab/plugin.py`) that registers what you add,
then name it in a manifest. Nothing else changes: no CLI flag, no core edit.

```python
# my_lab/plugin.py
from physai.robots.registry import register_robot_policy

register_robot_policy(
    "so101", "my_policy", make_my_policy
)  # also register_scene / register_task
```

```yaml
# my_lab/configs/exp1.yaml: a core scene, your policy
schema_version: 1
plugins: [my_lab.plugin]
scene: {name: single_cube_place}
task: single_cube_place
robots: [{id: arm, robot: so101, policy: my_policy}]
```

Run it with `uv run python scripts/run_sim.py --manifest my_lab/configs/exp1.yaml`.
`--list-policies` (on `run_sim.py` and `eval_policy.py`) prints what `--policy` accepts for
the manifest's robot, after its `plugins:` have loaded.
Scene variants need no code: change `scene.overrides` in your manifest.

## Quick start

```bash
uv run python scripts/fetch_assets.py --robot so101
uv run python scripts/run_sim.py                                 # headless run of the demo policy; add --video
MUJOCO_GL=egl uv run python scripts/run_sim.py --serve --policy demo   # then open http://127.0.0.1:8000
MUJOCO_GL=egl uv run python scripts/run_sim.py --manifest configs/manifests/heterogeneous_world.yaml --serve
```

A run is described by a manifest in `configs/manifests/` (seed, scene, robots, policy,
simulator); `--seed`, `--max-steps` and `--camera-res` override it. Without `--policy`, serve
mode holds the current pose so you can jog the robot from the keyboard. The
[web viewer runbook](docs/WEB_VIEWER_RUNBOOK.md) covers controls, recording and playback,
and troubleshooting (including WSL2 and dual-GPU Windows).

| Script | Use it to |
| --- | --- |
| `run_sim.py` | run and look at one session: headless check, desktop `--viewer`, browser `--serve`, `--video`, `--record` |
| `eval_policy.py` | measure a policy over N seeds (`--json`, difficulty flags); use at least 100 seeds |
| `eval_policy_sharded.py` | run `eval_policy.py` in shards, each in its own process, and merge them; repeats a shard that hit Isaac Sim's startup render glitch |
| `sweep_difficulty.py` | measure a policy over lighting, camera shift and clutter levels and tabulate each cell |
| `compare_evaluations.py` | compare two evaluations of one policy (for example MuJoCo against Isaac Sim): Wilson intervals and per-seed agreement |
| `report_evaluation.py` | summarize evaluation JSON as Markdown; `--require-all-success` and `--expect-episodes` turn it into a gate |
| `plan_task.py` | print the plan a planner makes for a manifest's scene (SO-101 and ViperX 300 S) |
| `workspace_map.py` | map the cube positions the robot can grasp, to size a manifest's spawn range |
| `agreement_report.py` | measure how far the engines agree with MuJoCo on one robot, level by level, under named conditions ([below](#agreement-between-the-engines)) |

A policy checkpoint is a folder, or a Hugging Face reference that downloads one:
`--checkpoint hf:<owner>/<repo>/<subfolder>[@<revision>]` fetches only that subfolder into
`checkpoints/<owner>/<repo>/<subfolder>` (ignored by git, like `assets/`) and uses it; the
`scripts/fetch_checkpoints.py` downloads the same folder ahead of time (for offline use). Name a revision
for a published result; without one `main` is used. `uv sync` brings the download library
(`huggingface-hub`).

A manifest picks the robot, so every script below takes `--manifest`; `configs/manifests/` has
`so101_single_cube_fixed_place`, `so101_single_cube_randomized_place`, `so101_sorting`,
`so101_stack_cubes` and the two `viperx300s_single_cube_*` ones, plus the multi-robot and TurtleBot4 examples.

Every script documents its flags with `--help`. Other tools: `fetch_assets.py`, `fetch_checkpoints.py`,
`show_ros2_contract.py`, `teleop_keyboard.py`, `benchmark_ik.py`, `export_scene.py`, `run_web.py` (browser
viewer for a running host, see the [web viewer runbook](docs/WEB_VIEWER_RUNBOOK.md)) and the TurtleBot4
navigation tools in the [robot runbooks](docs/ROBOT_RUNBOOKS.md).

## Agreement between the engines

```bash
uv run python scripts/agreement_report.py --quick --engines mujoco newton --conditions matched_by_model   # a smoke test
uv run python scripts/agreement_report.py                        # SO-101, all four engines, all conditions
uv run python scripts/agreement_report.py --manifest configs/manifests/viperx300s_single_cube_fixed_place.yaml
uv run python scripts/agreement_report.py --engines isaac --probes free_motion --conditions matched_by_model --force
```

For the manifest's robot the command runs physics probes on each engine: the model (forward kinematics, masses,
inertias, joint limits, drive gains, camera poses), free motion (one long joint trajectory), the first observation
after `reset()`, a cube resting on the table for 10 s and a cube held by the gripper for 30 s. The cost of a physics
step comes from the free-motion run. Each probe runs twice, each run in a fresh process (20 s before it, 60 s before an
Isaac Sim run: `--pause`, `--isaac-pause`), so the difference between the two is the noise a gap is read against. The
conditions are `engine_defaults` (what the repository can still leave at the engines' own values), `matched_by_model`
(the repository defaults) and `calibrated` (reserved, shown as not run); [decision J](docs/DECISIONS.md#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)
says what each is for.

It writes `report.md`, `report.json` and one JSON file per run (plus the free-motion samples) to
`outputs/agreement/<robot>` (git-ignored; `--out` moves it). The Markdown has an overview of one number per level,
and per condition the settings every engine ran with (read back from the engine: timestep, substeps, control period,
devices, joint model, collision meshes, solver), then a table per level: each engine's number against MuJoCo's with the engine's own
repeat beside it. A pair that does not share its timestep, as the ViperX 300 S on Isaac Sim (pinned to 60 Hz) does not,
carries `(!)` and its reason; the free-motion gaps leave out the first 125 samples (4.2 s). Sliding contact (a pushed
cube) has no probe and is listed as not covered. `--quick` shortens the trajectory, uses one seed, one run and a 5 s
hold: a smoke test, not a report. Runs already stored are skipped; `--force` runs them again and `--report-only`
rebuilds the tables. Isaac Sim needs its EULA accepted, as for any Isaac Sim run.

## Supported robots

| Robot | Action space | What it has |
| --- | --- | --- |
| SO-101 arm | joint positions | IK safety validation, front and wrist cameras, a core `demo` policy (your own come as plugins), ROS2 joint/gripper/camera/TF bridge. The development focus. |
| ViperX 300 S arm | joint positions | Six-joint ALOHA follower arm: front and wrist cameras, grasp profile for the scripted planner, MuJoCo, Isaac Sim, Newton and Genesis World. No core policy; the scripted expert is a plugin ([runbook](docs/ROBOT_RUNBOOKS.md#viperx-300-s-aloha-follower-arm)). |
| TurtleBot4 base | twist | Deterministic navigation, obstacle detection, ROS2/Nav2 acceptance path. Maintained, not extended. |

The SO-101 and the TurtleBot4 run in one world, as in the screenshot above. Robot workflows are in the
[robot runbooks](docs/ROBOT_RUNBOOKS.md).

## Python API

```python
from physai.runtime import create_runtime

runtime = create_runtime("so101", task_name="single_cube_place")
observation = runtime.reset(seed=0)
try:
    ...  # pass actions from a policy here
finally:
    runtime.close()
```

## Engines, ROS2, Docker

- **Engines.** MuJoCo and Newton come with `uv sync` (Newton needs an NVIDIA GPU and is pinned to the version Isaac Sim
  6.2.0.0 pins, so one environment holds all four); Isaac Sim and Genesis World are the extras `isaac` and `genesis`
  (`uv sync --extra isaac`, `uv sync --extra genesis`). `--sim` picks the physics and `--render` the camera renderer, in
  any pairing, for example `uv run python scripts/run_sim.py --sim newton --render isaac --policy demo --video`.
  The first Newton or Genesis run compiles kernels (a few minutes, cached after). The viewer's own camera panels
  (`--viewer`, `--serve`) are always drawn by MuJoCo, and `--render genesis` is refused there. Limits and results per
  engine: [decision D](docs/DECISIONS.md#d-isaac-sim-is-an-optional-peer-engine) (Isaac Sim) and
  [decision I](docs/DECISIONS.md#i-four-engines-and-the-renderer-is-chosen-apart-from-the-physics).
- **Isaac Sim** (optional, local RTX GPU): set `OMNI_KIT_ACCEPT_EULA=YES` yourself, then add `--sim isaac` to `run_sim.py` or
  `eval_policy.py` (observation-only policies, single-cube scene). With Isaac Sim installed,
  `fetch_assets.py --robot <robot>` also imports the robot into USD (`assets/<robot>/usd/`); a run stops with the command
  to rerun if that USD is missing or was written by another Isaac Sim version (`--force` rewrites it), so fetch again
  after installing or upgrading `isaacsim`. The packages are large, and `uv` gives up on a download after 30 s by
  default (`Failed to download ... network timeout`): rerun with `$env:UV_HTTP_TIMEOUT=600` in PowerShell or
  `export UV_HTTP_TIMEOUT=600` in bash. Downloaded packages are cached, and a failed sync leaves the environment as it was.
- **ROS2 Jazzy.** `uv run python scripts/show_ros2_contract.py` prints the message-shaped
  contract without ROS2; the `rclpy` nodes and Nav2 acceptance paths are in the
  [robot runbooks](docs/ROBOT_RUNBOOKS.md).
- **Docker.** `python docker/container.py build --cpu` (or `--gpu`), then `start`, `shell`,
  `stop`. On a Linux host, `docker/setup_gpu.sh` installs the NVIDIA Container Toolkit so `--gpu` can see the GPU.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): module ownership, contracts, extension seams.
- [Design decisions](docs/DECISIONS.md): why the frozen design is shaped this way.
- Runbooks: [robots](docs/ROBOT_RUNBOOKS.md) and [web viewer](docs/WEB_VIEWER_RUNBOOK.md).
- [Benchmark](docs/BENCHMARK.md): time per step and VRAM for each simulator with its own renderer.
- [Study 1](https://github.com/PhysAI-Robot/physai-study-01): scripted experts, visual servo, ACT, Diffusion Policy and SmolVLA, the code
  behind the paper (checkpoints and per-seed results on [Hugging Face](https://huggingface.co/rizgiak/physai-study-01-checkpoints)).
  Paper: Aulia Khilmi Rizgi, "How Much of a Simulator Gap Is Visual? A Physics-by-Renderer Factorial for Learned Pick-and-Place Policies", engrXiv preprint, 2026. <https://doi.org/10.31224/8878>
- [Contributing](CONTRIBUTING.md), [agent guide](AGENTS.md), [roadmap](ROADMAP.md) and
  [third-party notices](THIRD_PARTY_NOTICES.md).

## Related work

[RoboVerse](https://roboverse.wiki/) and its MetaSim layer (RSS 2025, [arXiv:2504.18904](https://arxiv.org/abs/2504.18904))
put many simulators behind one interface (Isaac Sim, Isaac Gym, MuJoCo, Genesis, SAPIEN and PyBullet) to build
datasets, benchmarks and learning pipelines at scale. PhysAI has a narrower aim: it runs the same manifest episode on
MuJoCo, Isaac Sim, Newton and Genesis World, and on each camera renderer, with everything else held fixed, so that the
differences between engines can be measured and compared. See
[decision J](docs/DECISIONS.md#j-what-the-framework-guarantees-and-which-tasks-belong-in-it).

## Generated files and licenses

`assets/`, `data/` and `outputs/` (downloads, demonstrations, videos, checkpoints) are ignored
by Git and Docker; copy `.env.example` to `.env` for gated Hugging Face models and never commit
it. The source is Apache License 2.0; downloaded assets, checkpoints and dependencies keep their
own licenses. Run commands from the project root with `uv run`; if robot files are missing, run
`fetch_assets.py` again. Without an H.264 encoder videos fall back to GIF (install
`imageio-ffmpeg` for MP4).

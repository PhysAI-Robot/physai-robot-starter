# Project Roadmap: physai-robot-starter

`physai-robot-starter` runs the same manipulation episode on a different physics engine or renderer (MuJoCo, Isaac Sim, Newton, Genesis World), with everything else fixed. Features that do not serve this are out of scope.

This roadmap lists framework features. Studies built on the framework live in their own plugin repositories, for example [`physai-study-01`](https://github.com/PhysAI-Robot/physai-study-01). `[x]` is shipped, `[ ]` is planned or partial. Design rationale is in [DECISIONS.md](docs/DECISIONS.md).

Simulation only for now; no hardware work is planned.

## Next

In order:

- [x] SO-101 pick-and-place agreement on all four engines: the scripted pick leaves the cube released and upright on the pad,
      checked on test seeds that chose no setting.
- [ ] Each robot's benchmark under both engine defaults and matched settings, and the same choice of settings in
      `run_sim.py` and `eval_policy.py` (only `scripts/agreement_report.py` has it today).
- [ ] One environment architecture for the four engines: what does not depend on an engine (settings, cube and target,
      gripper) is written once and used by Isaac Sim as well as by the MuJoCo-based environments.
- [ ] ViperX 300 S: a core `demo` policy, and its agreement on Genesis World.
- [ ] Franka Panda arm (seven joints) on all four engines, with its `demo` policy and benchmark.
- [ ] Sorting and the three-cube stack on Newton, Genesis World and Isaac Sim, with multi-cube scenes where an engine has
      only single-cube ones.
- [ ] Rendered-image agreement between the renderers, including that the SO-101's fingertip pads show in no camera image.
- [ ] A sliding probe (a pushed cube), then Push-T on MuJoCo and one other engine, then on the remaining engines.

`scripts/agreement_report.py` measures the model, free motion, a resting cube and a held cube. The task outcome is measured
for the SO-101's pick-and-place only ([BENCHMARK.md](docs/BENCHMARK.md#pick-and-place-on-unused-seeds)); sliding contact and
the rendered image are still open above.

A robot is supported when it runs on all four engines, its `demo` policy passes pick-and-place on each, and
[BENCHMARK.md](docs/BENCHMARK.md) records its agreement under engine defaults and matched settings, with the engine versions
and the settings used.

A task joins the framework with its agreement check on every engine ([DECISIONS.md J](docs/DECISIONS.md#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)); a task that only one study needs stays in that study's plugin.

## Robots

- [x] SO-101 arm: MuJoCo, Isaac Sim, Newton and Genesis World backends, FK/IK, safety layer.
- [x] ViperX 300 S arm (a second manipulator, six joints): MuJoCo, Isaac Sim, Newton and Genesis World backends, FK/IK, grasp profile.
- [x] TurtleBot4: navigation baseline, maintained, no new work.
- [ ] Franka Panda arm (seven joints) on all four engines (under Next).

## Simulation engines

- [x] MuJoCo as the default engine.
- [x] Isaac Sim as an optional peer engine (local RTX GPU, never installed by CI); the SO-101 places the cube on every unused test seed, as on MuJoCo ([BENCHMARK.md](docs/BENCHMARK.md#pick-and-place-on-unused-seeds)).
- [x] Newton as a third engine, and a renderer chosen apart from the physics (`--sim`, `--render`).
- [x] Genesis World as an optional fourth engine and renderer, for the SO-101 and the ViperX 300 S on single-cube scenes.

## Tasks and scenes

- [x] Single-cube pick-and-place (fixed target), three-cube sorting and a three-cube stack (`stack_cubes`, SO-101).
- [x] Seeded domain randomization (lighting, camera shift, clutter, distractors).
- [x] Spawn sampling for cube and place target over the reachable workspace (the region `scripts/workspace_map.py` reports), shared by all engines.
- [x] Minimum cube-to-target distance option.
- [x] `randomize_target` on Isaac Sim.
- [ ] Object variation: size, shape, then multi-object scenes.
- [ ] `scripts/capability_report.py`: min/max graspable size and placement repeatability (the reachable workspace is already `scripts/workspace_map.py`).

## Contracts, policies and planners

- [x] Capability-aware robot, task, observation and action contracts.
- [x] Policy, planner, scene, task and robot registries; plugins load by name from a manifest's `plugins:` without core importing them. A core `demo` policy drives the SO-101.
- [x] Planner contract with scripted backends (`ScriptedPlanner`, `StackPlanner`; `scripts/plan_task.py`) executed by `PlanRunner`, and a per-arm `GraspProfile` so one plan runs on SO-101 and ViperX 300 S.

## Data and training bridge

- [x] Observation/action specs, Gymnasium adapter, versioned datasets and checkpoints.
- [ ] Dataset collection exports the standard `LeRobotDataset` format (currently a LeRobot-shaped `.npz`).

## Evaluation

- [x] Shared evaluation reports with Wilson 95% intervals, sharded runs, difficulty sweeps (`scripts/eval_policy.py`; sharded runs and sweeps are in the research plugin).
- [ ] Trajectory-quality metrics in the report: completion time, path length, jerk (done in `eval_policy.py`), joint-limit margin, peak speed.
- [x] Per-region success breakdown over the workspace (a plot script in the research plugin, from `cube_start` and `target_pos` in each result row).

## Transports and bridges

- [x] Direct and ROS2 simulation transports; ROS2 bridge.

## Viewer and tooling

- [x] Browser viewer ([runbook](docs/WEB_VIEWER_RUNBOOK.md)), video recording, camera comparison across engines.
- [ ] Browser viewer, single-step on a live session (it has pause and, for recordings, a scrubber).
- [ ] Browser viewer, a simulation speed for a live session.
- [ ] Browser viewer, toggles for contacts and forces, joint axes and wireframe.
- [ ] Browser viewer, dragging a body with the mouse.

## Not planned

- New ROS2 and TurtleBot4 features (both are maintained only).
- Model-backed planners and VLA policies.
- RL training hooks.
- Parallel episode generation.
- Real robot backends.
- Additional simulators.

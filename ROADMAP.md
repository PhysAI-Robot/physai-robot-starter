# Project Roadmap: physai-robot-starter

`physai-robot-starter` runs the same manipulation episode on a different physics engine or renderer (MuJoCo, Isaac Sim, Newton, Genesis World), with everything else fixed. Features that do not serve this are out of scope.

This roadmap lists framework features. Studies built on the framework live in their own plugin repositories, for example [`physai-study-01`](https://github.com/PhysAI-Robot/physai-study-01). `[x]` is shipped, `[ ]` is planned or partial. Design rationale is in [DECISIONS.md](docs/DECISIONS.md).

Simulation only for now; no hardware work is planned.

## Next

In order:

- [ ] Isaac Sim: pick-and-place parity test against MuJoCo.
- [ ] Physics agreement on all four engines: the model, free motion, a resting cube and a held cube are measured by `scripts/agreement_report.py`; a sliding probe (a pushed cube), the task-outcome level and the rendered-image level are not.
- [ ] Push-T on MuJoCo and one other engine.
- [ ] Push-T on the remaining engines.
- [ ] Sorting on Newton, Genesis World and Isaac Sim.

A task joins the framework with its agreement check on every engine ([DECISIONS.md J](docs/DECISIONS.md#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)); a task that only one study needs stays in that study's plugin.

## Robots

- [x] SO-101 arm: MuJoCo, Isaac Sim, Newton and Genesis World backends, FK/IK, safety layer.
- [x] ViperX 300 S arm (a second manipulator, six joints): MuJoCo, Isaac Sim, Newton and Genesis World backends, FK/IK, grasp profile.
- [x] TurtleBot4: navigation baseline, maintained, no new work.
- [ ] Franka Panda arm (seven joints) on all four engines, after Push-T.

## Simulation engines

- [x] MuJoCo as the default engine.
- [x] Isaac Sim as an optional peer engine (local RTX GPU, never installed by CI); the pick-and-place parity test against MuJoCo is still open under Next.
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

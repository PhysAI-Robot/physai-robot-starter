# Design decisions

The few decisions that shape the frozen design and are not obvious from the code. Each
section is a rule plus its reason; the module layout and contracts are in
[ARCHITECTURE.md](ARCHITECTURE.md). Add a new decision as the next letter, and change an
existing one in place when it no longer holds (git history keeps the old text).

## A. Research code lives outside the core package

`src/physai` holds the frozen infrastructure (contracts, ports, registries) and
technique-agnostic baselines (`ScriptedPlanner`, `PlanRunner`, `SortingTask`, `ReplayPolicy`,
the Gymnasium adapter, TurtleBot4 navigation, the SO-101 `demo` policy). Approach-specific code
(scripted expert, visual servo, ACT, VLA adapter, VLM planner) lives in a plugin module, for
this project in `research/<topic>/`, and registers itself with a core registry
(`policy.registry`, `planner.registry`, `robots.registry`, scenes, tasks) on import. A new
technique needs a package and a registration call, never a core change.

Core never imports `research/`: not `src/physai`, not `scripts/`, not `tests/core/` (an AST scan
in `tests/core/boundaries/test_import_boundaries.py`, because `research/` may be absent and
import-linter cannot check a missing package). The other dependency rules are declared in
`pyproject.toml`'s `[tool.importlinter]` and listed under
[Dependency direction](ARCHITECTURE.md#dependency-direction); `pytest tests/ -q` fails on a violation.

## B. The manifest is the only run description

A `SessionManifest` (`physai/config/manifest.py`, files in `configs/manifests/`) describes a
run: robots (`{id, robot, pose, task?, policy?}`), scene or `world`, `backend`
(`direct | ros2_sim | ros2_real`, the last accepted but not implemented), `simulator`, `viewer`
and a `simulation` block. A single-robot run is a manifest with one entry. The field list and
validation rules are in the module docstring.

- `physai.runtime.create_session()` builds a run from a manifest; `robot_env_config` gives the
  ROS2 node the same robot fields and scene. There is no second loader: `--robot`, `--config`,
  `--world`, `configs/tasks/` and `configs/sim_config.yaml` are gone.
- One source per default: the `simulation` block owns seed and randomization (a robot `config`
  repeating them is rejected), the task owns success defaults, the robot registry owns a
  robot's default task. `max_steps` is the manifest's (`--max-steps` overrides it).
- `run_sim.py` (run and look) and `eval_policy.py` (measure, and record episodes with `--save-dataset`)
  share the session and `physai.runtime.run_episode`, which ends an episode on termination, truncation,
  `policy.done` or a `SafetyViolation` and raises `RenderGlitch` when Isaac stops drawing the
  robot. Video and recording are `EpisodeObserver`s. Difficulty flags become manifest overrides
  through `config.compat.with_overrides`, which re-validates the result.
- A host-driven (viewer or serve) session steps the bare robot and composes no task. The host's
  camera thread renders only for robots that accept `camera_stride=0`; TurtleBot4 renders
  inline because a second GL context on another thread fails on Windows.
- One flag name per concept (`--out DIR`, `--json FILE`, `--dataset DIR`, `--max-steps`), built
  by `scripts/_cli.new_parser`; `tests/core/unit/test_cli_conventions.py` rejects retired names
  and flags without help. Old names are removed, not aliased.

## C. Sim-neutral data

Everything the engines read is free of any simulator SDK (import-linter enforces it):

- `physai.robots.description.RobotDescription`: frames, cameras, contact pads, actuators and
  per-simulator `sim_overrides`, loaded from one `description.yaml` per robot (metres, `wxyz`
  quaternions, radians). Each engine has one builder. Solver tuning with no cross-engine
  equivalent (MuJoCo `solref`/`solimp`) lives under `sim_overrides` and is re-tuned per engine.
  The SO-101 pad quaternions are baked forward-kinematics output; a test re-derives them to 1e-6.
- `ImageFrame` carries optional `intrinsics` (`CameraIntrinsics`) and `extrinsics` (ROS optical
  convention, x right, y down, z forward), so a vision policy reads calibration off the
  observation and works on any backend that fills them. `contracts.py` is frozen, which is why
  this needed a decision.
- `physai.sim.workspace`: `WorkspaceConfig` (table, target, front camera, `cubes()`), `CubeSpec`
  and the shared constants (`TABLE_FRICTION`, `CUBE_FRICTION`, `TARGET_RGBA`,
  `FRONT_CAMERA_FOVY_DEG`), so a value the engines must agree on is written once and a test
  checks the compiled MuJoCo scene against it.

## D. Isaac Sim is an optional peer engine

Goal: evaluate a MuJoCo-tuned policy on a second engine to measure the sim-to-sim gap.

- **Layout.** `physai/sim/mujoco/` and `physai/sim/isaac/` are peers; `sim/__init__.py` is a
  docstring so importing `physai.sim` never needs an engine SDK. Only `physai.sim.isaac` and
  the arms' `isaac_env` modules (`robots.so101`, `robots.viperx300s`) may import `isaacsim`/`omni`/`pxr`, always
  function-locally (they are not import-safe before a `SimulationApp` exists). Adapters match the
  manifest `backend` one to one: `DirectAdapter`, `ROS2SimAdapter`, `ROS2HardwareAdapter`.
- **Selection.** `RobotDescriptor.simulators` (default `("mujoco",)`; the SO-101 and ViperX 300 S also `isaac`, `newton` and `genesis`) and the
  manifest's top-level `simulator`, validated at load: every robot must support it, and Isaac
  rejects a `world` block and `backend: ros2_sim`. `--sim isaac`
  overrides any manifest, so `so101_single_cube_fixed_place.yaml` is the one session all engines
  run.
- **Same scene.** `IsaacEnvConfig.scene` takes the scene MuJoCo builds from; the per-seed cube
  and target positions come from `layout.draw_xy`, pinned by `golden_layouts.json`. Limits:
  single-cube scenes, no randomization beyond the cube and target spawn, a lighting scale and
  camera jitter, observation-only policies (`visual_servo`, `constant`, `lerobot`); web recording
  and playback, `SharedWorld`, the ROS2 bridge and `ArmKinematics` stay MuJoCo-only. Isaac
  `--serve` runs the `Host` on the main thread (Isaac must stay on the thread that created
  `SimulationApp`) with uvicorn on a worker thread, and shows a display mirror refreshed from
  Isaac's joint and cube state.
- **Install.** Isaac Sim is the extra `isaac`. A plain `uv sync` installs MuJoCo, Newton and the training stack (torch, lerobot),
  and `uv sync --extra isaac` adds Isaac Sim (several GB, an NVIDIA GPU, an accepted EULA; no macOS wheels, a marker
  skips it there). Nothing in the default environment differs from the Isaac one: the lock holds one version of every
  package, because the default is pinned to what `isaacsim-core` 6.2.0.0 pins (`newton==1.6.1`, hence `mujoco` and
  `mujoco-warp` 3.12.0) and the resolver takes the rest from `isaacsim-kernel` (`uvicorn` 0.29.0, `fastapi`,
  `websockets`, `idna` and others, older than the newest), so adding the extra moves no version.
  Isaac Sim needs the NVIDIA index and `index-strategy = "unsafe-best-match"`, which `pyproject.toml` documents.
  `lerobot` wants `numpy<2.3` and Isaac pins `numpy==2.3.1`, so a `[tool.uv] override-dependencies` entry
  forces `numpy>=2.0,<2.3` (Isaac runs on 2.2.x; `uv pip check` lists the broken pin); when a release needs `numpy`
  2.3 it goes. The other overrides belong to the `genesis` extra and are in [I](#i-four-engines-and-the-renderer-is-chosen-apart-from-the-physics). Isaac Sim's livestream and web extensions are not exercised.
  **`isaacsim` is held at 6.2.0.0 on purpose.** Study 01 compares Isaac Sim results across its runs, so
  every Isaac Sim number is measured on one version, and MuJoCo, mujoco-warp and Newton are whatever it pins
  (3.12.0, 3.12.0, 1.6.1), not the 3.13 of the study's first runs. A bump means re-measuring the Isaac Sim
  rows that a comparison uses. `.github/dependabot.yml` allows only `isaacsim` and the few packages Isaac does not pin; a Dependabot
  bump of `isaacsim` cannot resolve alone (`newton` is pinned beside it), so it is a notice: raise both by hand.
  On Windows `torch` comes from the `cu128` index. `OMNI_KIT_ACCEPT_EULA=YES` is set by the person running
  Isaac, never by this repo, and the Isaac tests skip without it (the Newton tests skip without an NVIDIA GPU).
  `lerobot`'s `draccus` installs a top-level `tests` package, hence `tests/__init__.py`.
- **All four engines step physics at 1/600 s; the ViperX 300 S on Isaac Sim is the one exception.**
  `DEFAULT_TIMESTEP` (`sim/mujoco/scenes/common.py`) is 1/600 s, the one value every engine follows: MuJoCo takes it
  as its model's timestep, Newton and Genesis follow the MuJoCo model, and `IsaacEnvConfig.physics_hz` is
  `1 / timestep` of the scene (a number set in the config overrides it). That is 20 substeps per 30 Hz control step
  and a control period of exactly 1/30 s on every engine (`control_dt` and `1 / control_hz` agree; at the former 2 ms
  it was 17 substeps and 34 ms, 29.4 Hz where the manifests said 30). A manifest's `scene.overrides.timestep`
  replaces the default, so one number still moves all four. Why 1/600: in a timestep ablation over the four
  engines the gap between them was smallest and flat there (joint RMS against MuJoCo of
  the same step: Isaac 0.67 mrad, Newton 0.18, Genesis 0.09; at 2 ms Newton's and Genesis' gaps rise to 0.40 and
  0.25 and the control period is 34 ms), Isaac's own run at 1/1200 s had a 0.2 rad excursion in a fast all-joint
  sine under PhysX's default solver (see the solver bullet below), and the contact time constants (pads 4 ms, cube and table 10 to 20 ms) stay above the 2 x dt floor of
  MuJoCo, mujoco-warp and Genesis (3.3 ms), so no engine clamps them silently. **Study 01 numbers were taken with
  a 2 ms timestep, Isaac Sim at 60 Hz (2 substeps) and GPU dynamics**; the research manifests still set
  `timestep: 0.002`, and `physics_hz: 60` in the Isaac robot config gives the 60 Hz (GPU dynamics is no longer a
  setting, see the next bullet; the Isaac solver settings of the bullets below also differ from what study 01 ran).
  The price on Isaac Sim is time: PhysX on the CPU costs a roughly fixed few
  milliseconds per `SimulationManager.step()` call, so physics is about 116 ms per control step with two cameras on an
  RTX 3060 laptop ([BENCHMARK.md](BENCHMARK.md)) against about 13 ms at 60 Hz.
  **The exception.** `ViperX300SIsaacEnvConfig` pins `physics_hz` to 60 (a test reads it). With PhysX's default
  articulation solver the waist settles off its command with nothing moving, by an offset that grows as 1/dt^2:
  0.0013 rad at 60 Hz, 0.023 at 250, 0.088 at 500 and 0.12 at 600 Hz (0.0022 to 0.135 rad without the MJCF joint
  model, 60 to 500 Hz). The solver settings of the next bullets remove it (the waist holds HOME within 4 mrad at 600 Hz)
  and the ViperX's picks lift at step 88 to 90, but `test_held_cube[viperx300s-isaac]` at 600 Hz still fails with
  them on seed 0, the first episode of a fresh process: the cube slides 42 mm in the 60 s hold (35 mm with 12 position
  iterations) while the other seeds hold at 0.00 mm, and the same loop passes with 0.00 mm on all four seeds when it
  follows a hold and two picks. The cause of that slip is not known, so the ViperX 300 S on Isaac Sim does not run the
  shared timestep and its numbers are not comparable with the other engines' at that step. The SO-101 does not have
  the problem (7e-5 rad at 500 Hz). On MuJoCo, Newton and Genesis the ViperX 300 S uses the shared 1/600 s.
- **PhysX runs on the CPU; the GPU is for rendering.** `IsaacSimulationCore` calls
  `SimulationManager.set_device("cpu")` before physics is initialized, which authors `enableGPUDynamics` false and
  the `MBP` broadphase on the physics scene. Without it Isaac Sim 6.2.0.0's scene defaults are GPU dynamics and a GPU
  broadphase, while `SimulationManager.get_device()` still says `cpu` (with readback on it does not look at the
  scene), so check the device on the scene. The device changes results: at 500 Hz, with GPU dynamics and the GPU
  broadphase authored on the scene, the SO-101's joint trajectory differs from the CPU one by 1 mrad RMS (up to
  0.04 rad in 0.3 rad steps) and physics takes about 2.2 times longer per control step (130 against 58 ms, no
  cameras), while a resting cube ends at the same place. Isaac Sim numbers measured before this was set need
  re-measuring before they are compared.

- **Isaac Sim's joints carry the MJCF's joint model, and a switch turns it off.** Neither importer applies the
  armature, the joint friction (`frictionloss`) or the passive damping of the MJCF (all read back 0 on this build;
  the SO-101's MJCF has 0.028 kg.m^2, 0.052 N.m and 0.60 N.m.s/rad on every joint, the ViperX 300 S's 0 to 0.251,
  0 to 1.74 and 0.78 to 10). `sim.isaac.description.apply_joint_model` sets them on every dof from values the env
  reads from the MJCF at runtime, none typed in: armature as PhysX's joint armature, `frictionloss` as its static and
  dynamic joint friction effort (equal), and the velocity damping MuJoCo applies (the joint's `damping` plus the
  position actuator's `kv`) as PhysX's viscous coefficient minus what the drive damping already carries, so the
  SO-101 (drive damping = `kv`) gets its 0.6 and the ViperX 300 S (drive damping = the joint's `damping`) none.
  Adding the passive damping to the drive damping instead does not work (the step overshoot was 190 to 330 mrad against MuJoCo's 57 to 83). The
  mapping is an approximation (PhysX's static/dynamic friction pair is not MuJoCo's smoothed dry friction), and it
  is sensitive: a viscous coefficient off by 1e-7 changed one trajectory by up to 3 mrad, which is why it is rounded
  to 6 decimals. `IsaacEnvConfig.apply_mjcf_joint_model` (default `True`) switches it off, which is the engine
  default and stays runnable beside the matched one ([J](#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)).
  Effect on the SO-101: the Isaac-minus-MuJoCo joint RMS over the trajectory goes from
  3.3-15 mrad (per joint) to 0.2-1.0 mrad, and the arm holds at 1200 and 1500 Hz, where it collapses without the model.
  `reset()` zeroes the joint velocities, because `initialize_physics` keeps the last ones (up to +-10 rad/s at the
  first reset of a process, the previous episode's afterwards) and with armature they carried the arm 0.16 rad away
  from HOME in the first control step.

- **The ViperX 300 S's articulation solver runs 4 position and 0 velocity iterations (TGS), the SO-101's runs PhysX's defaults, and a reset starts from zero link
  velocities.** Neither importer applies `PhysxArticulationAPI`, so the counts were PhysX's schema defaults (32 and 1)
  and under them three things went wrong: the ViperX 300 S's waist (and the elbow and
  wrist angle) settled off its command with nothing moving, by an offset that grows as 1/dt^2 (0.0013 rad at 60 Hz,
  0.12 rad at 600 Hz; the reason it was pinned to 60 Hz); the SO-101 left its trajectory by up to 0.21 rad on
  `shoulder_lift` in a fast all-joint sine at 1/1200 s; and the first observation of the first reset in a process was
  27 mrad off HOME on the elbow. `IsaacEnvConfig.articulation_position_iterations` (ViperX 300 S: 4; SO-101: `None`) and
  `articulation_velocity_iterations` (ViperX 300 S: 0; SO-101: `None`) author the counts (`None` leaves PhysX's default, which is how to run the ViperX 300 S
  beside the matched setting), and `reset()` zeroes the link velocities that Isaac Sim writes back to the stage from
  uninitialised memory (hundreds of rad/s, different in every process) before the next initialisation. The counts
  came from a sweep judged by criteria written before it, not by agreement with another engine: of 0, 1 and 4 velocity
  iterations only 0 removes the offset (0.00, 0.12 and 0.28 rad at 32 position iterations), PGS removes it too but
  leaves the SO-101's sine 2 mrad RMS off its own 1/600 s run, and of the position counts tried with 0 velocity
  iterations (1, 4, 8, 12, 16, 20, 24, 28, 32 and more) only 4 passed every criterion: 8 and 16 lift the cube of seed
  900 late (step 151 and 162 against 90), 12 lets the cube of seed 0 slip 35 mm in `test_held_cube[viperx300s-isaac]`,
  20 lets the SO-101's held cube creep 0.012 mm, 24 and 28 leave the elbow 5.7 and 10.6 mrad off HOME (inside the
  elbow's 16 mrad friction band, which makes that criterion sensitive), and 1 and 2 were not carried past the hold.
  With 4 the ViperX 300 S holds HOME within 3.9 mrad at 600 Hz and its picks lift at step 88 to 90, but its
  held-cube test still fails there (previous bullet), so the pin stays; the SO-101's 1/1200 s run differs from
  its 1/600 s run by at most 0.4 mrad RMS (7.3 mrad in a sample), its first observation is within 0.9 mrad of HOME on
  every reset, the held cube creeps at most 0.007 mm in 30 s, Isaac's joint RMS against MuJoCo at 1/600 s falls from 0.67 to 0.47 mrad, and the physics cost per control
  step is unchanged (67 ms without cameras). **What is known about the cause:** it needs a contact between the robot and the static surface it stands
  on and a TGS velocity iteration: switching off the table's collider removes the ViperX offset (0.12 to 0.0000 rad),
  switching off the ground's removes the SO-101's sine excursion and its first-reset kick, switching off the cube's
  does nothing, and a ViperX without a table, a clean six-joint chain of the same gains in an empty PhysX scene, and
  PGS show no offset. Not the drive law (rewriting the target each step changes nothing), the armature, gravity,
  the articulation's self-collision flag or the garbage velocities (clearing them alone leaves the ViperX offset). **Not
  known:** why the ViperX's seed 0 slips at 600 Hz in a fresh process, which contact and why it produces a constant force growing as 1/dt^2 (the velocity PhysX reports for
  the waist times dt is the same 0.005 rad at 60 and at 600 Hz while its position does not move), whether filtering the collision between the ViperX 300 S's
  base and its surface would remove it without changing the solver (not tried as a setting), and whether another count between
  the ones swept would do as well. **For the SO-101, once its base collider is off (next bullet), the two settings
  differ little:** the first observation is within 0.54 mrad of HOME at every timestep under both (no kick), the resting cube
  and the held cube (creep at most 0.0002 mm, lowest height within 0.06 mm) agree between them, and the free-motion gap against MuJoCo's 1/600 s run is 0.64 (4 and 0 iterations)
  against 0.47 mrad (the PhysX defaults, 32 and 1) at 1/300 s, 0.49 against 0.36 at 1/600 s and 0.35 against 0.34 at 1/1200 s,
  so the PhysX defaults are not worse for the SO-101 on these probes, and it now runs them (4 and 0 were chosen against the symptoms of the base contact, which is gone; the counts are chosen per robot on the
  criteria above, and the ViperX 300 S, whose base collider is the MJCF's and whose offset has not been shown to share that source, keeps 4 and 0 and is not re-measured). The gap does not scale as 1/dt^2 either way
  (a factor of 1.3 and 1.4 per halving of the timestep with 4 and 0 iterations, with MuJoCo's own 1/600 s step in the reference). The effect of the settings on a robot that touches more than its base is not
  measured. Study 01's Isaac Sim numbers were taken with the PhysX default solver, no joint model and the
  uninitialised start velocities, so they are not reproduced by the defaults: `articulation_position_iterations` and
  `articulation_velocity_iterations` set to `None`, `apply_mjcf_joint_model` false and `physics_hz` 60 give the solver
  and the rate, `apply_mjcf_collision` false (SO-101) gives its importer colliders, and the velocity zeroing at reset has no switch.

- **Isaac Sim's SO-101 has no collider where the MJCF has none, and a switch turns it off.** The URDF importer gives
  every link a collision mesh. The SO-101's MJCF makes the four meshes of its base visual only (`contype` and
  `conaffinity` 0), so in MuJoCo the base touches nothing; in Isaac Sim they pressed into the floor (the base mesh
  reaches 2.498 mm below it at the pose the robot is authored in) and the articulation is not fixed-base (its
  `ArticulationRootAPI` is on the base link, and the `root_joint` to the world is an ordinary fixed joint, a constraint
  that holds it softly). The contact lifted the base by that depth, 2.50 mm, and tilted it by 2.1 mrad. The base against
  the floor was the only active contact pair (the table and the cube had none), pushed against the joint with 5, 21 and
  84 kN at 1/300, 1/600 and 1/1200 s (the robot weighs 6.5 N), and the arm left HOME by up to 16 mrad in the first 10
  substeps. The offset itself was 2.50 mm at all three timesteps, so it is the depth of the mesh and not a transient
  that grows with 1/dt^2. `sim.isaac.description.apply_mjcf_collision` switches off the collision mesh of every mesh
  none of whose geoms on its body collide in the MJCF the env simulates (read at runtime, no list typed in; the visual
  mesh, the masses, inertias and centres of mass are untouched), and `IsaacEnvConfig.apply_mjcf_collision` (default
  `True`, SO-101 only) turns it off, which is the engine default and stays runnable beside the matched one. The
  ViperX 300 S has no such switch because its MJCF has a colliding base geom (`contype` and `conaffinity` 1), so the
  one collider Isaac Sim gives its base is the MJCF's; its base sits within 0.1 mm of its pose all the same, but it is
  not fixed-base either and what holds it is not measured. Effect on the SO-101 at 1/600 s, base collider off against
  on: the base stays within 0.0001 mm and 0.002 mrad of its pose (the model probe's base position difference goes from
  2.50 mm to 0.00015 mm) at every timestep from 1/300 to 1/1200 s; the arm's distance from HOME 10 substeps after the
  start falls from 16.3 to 0.56 mrad and the first observation after a reset from 0.857 to 0.533 mrad; the pooled RMS of
  free motion against MuJoCo goes from 0.468 to 0.491 mrad, which is not better (shoulder lift and elbow 0.54 and 0.63
  to 0.60 and 0.69); the resting cube stays 0.1256 mm above MuJoCo's; the held cube creeps at most 0.0002 mm; the
  physics cost stays inside the spread between sessions (66.9 and 72.8 ms per control step with the switch off and on,
  72.4 ms in an earlier session with it off). **Not known:** why free motion does not come closer
  with the base clean, and the 0.52 mrad that the elbow keeps off HOME in every run (it is the same with the floor's
  collider switched off, so it does not come from the base contact; a sag of the drive under gravity is the candidate,
  not tested).

## E. One `Host`, the web viewer is the only viewer, record and replay through the data path

- **One class.** `physai.web.host.Host` serves one robot or a shared world (a single robot is a
  world with one instance). Every method is instance-keyed, the id may be omitted for one robot,
  reset and pause are world-atomic, and `web/app.py` never branches on host type.
- **The web viewer is the only viewer.** `run_sim.py --serve` is the one way to look at a live
  session, on any engine; MuJoCo's native viewer (`--viewer`) was removed because every
  viewer feature would otherwise have to be built and kept working twice. Camera panels, jog,
  instance selection, telemetry, overlays and the shared-world session live in the web viewer only.
- **Record and replay** reuse `EpisodeRecorder`; the web layer has no episode format. A world
  reset or a policy ending its episode discards the take. Playback exists only while paused: it
  restores recorded state and calls `mj_forward`, with no re-simulation, and refuses commands,
  resets and recording meanwhile. Episodes may carry `observation.environment_state` (full
  `qpos`, float64), which `eval_policy.py --save-dataset` sets; older datasets cannot be played back, and a
  different `nq` is rejected. Both are single-instance only.

## F. `research/` is a folder you fill with a plugin repo; a paper ships as its own repo

- **Not a submodule.** `research/` is git-ignored, like `assets/` and `checkpoints/`. Whatever repository
  you clone into it is the plugin: `physai-study-NN` for a published study, or your own lab's repo. The folder name stays
  `research/` because the plugins import themselves as `research...` (`plugins: [research.plugin]` in a
  manifest), so the run commands do not change from one repo to the next. A submodule pointer to a private
  repository would show every public user a URL they cannot clone and fail `--recurse-submodules` for them.
- **The core works without it.** Research loads as a plugin named in a manifest
  ([G](#g-plugins-load-by-name-from-the-manifest-core-ships-a-demo-policy)); the research-only scripts and
  tests live in the plugin repo. This repository's CI has no checkout of it and holds no credential for it:
  the plugin's own tests run in its repository against a tagged or `dev` core.
- **One public repo per paper.** When a paper is out, publish just that study's runnable code (topic modules,
  manifests, tests; no findings or plans) as `PhysAI-Robot/physai-study-NN`, with checkpoints and data on
  Hugging Face. It is tagged like the core (`study-NN` on both), and its README says to clone the core
  at that tag and the study into `research/`.
- **Pinning.** A plugin version is a tag in the plugin repo; the matching core version is the same tag
  here. There is no pointer in this repository to update.


## G. Plugins load by name from the manifest; core ships a demo policy

- **Physai is the framework; research is a plugin.** Anyone researches in their own folder with
  their own scenes, tasks and policies. A study repository is one such folder, not a special
  one: core has no code path that names it.
- **The manifest is the loader.** An optional `plugins: [module, ...]` list is imported by
  `physai.plugins.load_plugins` before any name is validated, so one manifest is self-contained
  and a run's plugins are recorded with it. There is no `--plugin` flag and no environment
  variable. `--policy` and the other content flags only override what the manifest says, and
  `--policy` is checked against the registries after the manifest has loaded its plugins.
- **A scene variant is data.** A different layout, range or cube is `scene.name` plus
  `scene.overrides` in the researcher's manifest. A genuinely new scene registers itself with
  `register_scene`. Scenes are `ManipulationSceneConfig` today; anything else needs a seam
  extension in core first.
- **Core still moves a robot.** `so101`'s `demo` policy (a planner plus `PlanRunner`, true
  object poses, which looks each cube up again before it descends) is the minimal proof that a
  policy drives the arm and the default of `run_sim.py` and `eval_policy.py`. It plans the
  single cube with `ScriptedPlanner` and the `stack_cubes` task with `StackPlanner`, the one
  core planner that decides something (order, level heights, carry height, and, when the
  arm's top-down grasp is too low for the tower, the tilt and roll of each waypoint). It is a demo, not a
  baseline to beat; a researcher's expert, visual servo or ACT checkpoint comes from their
  plugin. Language grounding stays out of core: `StackPlanner` takes an order, not a sentence.
- **A policy declares its own traits.** `register_policy` and `register_robot_policy` take
  `PolicyTraits` (`needs_images`, `simulators`); manifest validation rejects a policy on an
  engine it does not list, and `eval_policy.py` renders cameras from `needs_images`. A policy
  may also override `episode_metrics()` (extra columns in an evaluation row) and set
  `training_seeds` (evaluation warns when seeds overlap). No core script branches on a
  policy's name, so a plugin's policy is treated like a built-in one.
  `run_sim.py --list-policies` and `eval_policy.py --list-policies` print what is available
  for the manifest's robot once its `plugins:` have loaded.
- **Generic tools live in core, study-specific ones with the study.** Evaluation, recording
  (`--save-dataset`), difficulty sweeps and sharded evaluation (`eval_policy_sharded.py`) work on any
  registered policy and are core scripts. A script that depends on one study's cameras, probes or
  plots stays in that study's repo and reuses core's `scripts/` helpers.

## H. Core does not ship weights; `--checkpoint` takes a path or a Hugging Face reference

- **No weights in the repository.** Model snapshots stay out of git (`AGENTS.md`); a paper's checkpoints
  live on Hugging Face (see [F](#f-research-is-a-folder-you-fill-with-a-plugin-repo-a-paper-ships-as-its-own-repo)),
  one repository with one subfolder per checkpoint.
- **One flag, two forms.** `--checkpoint` is a folder, as before, or `hf:<owner>/<repo>/<subfolder>[@<revision>]`.
  `physai.policy.checkpoints.resolve_checkpoint` downloads only that subfolder into `checkpoints/<owner>/<repo>/<subfolder>`
  at the repository root (git-ignored, like `assets/`, so a checkout shows where its weights are and an
  offline machine can be prepared with `scripts/fetch_checkpoints.py`) and hands the policy the local folder,
  so a policy still receives a path and no plugin changes. It lives in core because `--checkpoint` does, and
  any plugin's policy gets it. Unchanged files are not downloaded again; changing the revision of a folder
  replaces its files in place.
- **Optional dependency, lazy import.** `huggingface-hub` is imported only when a reference is used
  (`uv sync` installs it through lerobot); without it the error says what to install.
- **A revision pins a result.** Without one, `main` is used, which can change; a published number should
  name a commit. The evaluation JSON records the reference as given.

## I. Four engines, and the renderer is chosen apart from the physics

Goal: run one scene on MuJoCo, Isaac Sim, Newton or Genesis World, and draw it with any of the four, so a
policy can be measured against a change of physics, of renderer, or both (`--sim` and `--render`).

- **The MuJoCo model and data are the shared state.** Every SO-101 and ViperX 300 S env keeps its
  scene in a MuJoCo `model`/`data`: the simulation itself on MuJoCo, Newton and Genesis, the display
  mirror (`_sync_mirror`) on Isaac. A renderer is any object with `render(camera) -> HxWx3 uint8`
  and `close()` that draws from that pair (`MuJoCoRenderer`, `NewtonRenderer`, `GenesisRenderer`,
  `IsaacRenderer`); `robots/rendering.py:attach_renderer` swaps it onto `env.renderer`, and the
  factories take `simulator` and `renderer` independently. Without `--render`, Isaac draws with Isaac
  and the other three draw with MuJoCo, whose env they are; `--render newton` and `--render genesis`
  attach that renderer also over their own physics. All sixteen pairings work for both arms.
- **Newton physics is MuJoCo's solver on the GPU.** `SO101NewtonEnv` and `ViperX300SNewtonEnv`
  are the MuJoCo envs with `step_simulation` replaced by Newton's `SolverMuJoCo` (`NewtonPhysics`):
  the scene is exported to an MJCF beside the robot's meshes (`sim/mjcf.py`, which Newton and Genesis
  both read, since the engine packages do not import each other), one control period runs as a CUDA
  graph, and the result is copied back into `data` so sites, kinematics, contacts and cameras keep
  reading MuJoCo. It reproduces MuJoCo to within about 1e-4 rad away from contact and follows it
  through a pick and place. Limits: no `domain_randomization` (it edits the MjModel after Newton is
  built), a free joint's `qvel` is Newton's world-frame velocity, and contacts differ by a pad or
  two where the gripper rests on the table. A policy that runs on MuJoCo runs on Newton
  (`PolicyTraits.runs_on`).
- **Genesis contact is MuJoCo-family, with MuJoCo's options set explicitly.** `SO101GenesisEnv` and
  `ViperX300SGenesisEnv` have the same shape (`GenesisPhysics`), with the exported MJCF loaded into
  Genesis' own rigid solver, which is modelled on MuJoCo's: soft constraints, `solref`/`solimp`, both
  friction cones, a Newton solver and a no-slip pass. It matches only with each description's
  `sim_overrides.genesis`, which is therefore required and follows what that arm runs on in MuJoCo:
  - SO-101: Euler, pyramidal, no-slip 5, torsional friction, `enable_mujoco_compatibility`. Genesis'
    defaults roughly double the joint tracking error.
  - ViperX 300 S: `implicitfast`, elliptic with `impratio` 30, no no-slip pass, torsional friction,
    `enable_mujoco_compatibility`, and `box_box_detection`. The last one matters most: without the
    dedicated collider for the box pads on the box cube, the cube tips over as it is released (14 of 20 seeds in the tuning audit) and ends
    about 19 mm from where MuJoCo leaves it on average.

  With them the core `demo` places the cube in 10 of 10 seeds on both arms, on average 0.9 mm (SO-101)
  and 0.6 mm (ViperX) from where MuJoCo leaves it, a held cube moves at most 0.4 mm in 60 s, and a run
  repeats bit for bit on one machine. It costs about 40 ms per control step on an RTX 3060 (MuJoCo:
  about 1 to 4 ms). The settings are per engine and matched to MuJoCo, not measured against a physical value ([J](#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)); there is no per-geom tuning. Limits: checked on single-cube scenes, no
  `domain_randomization`, a free joint's `qvel` is Genesis' velocity as it stands.
- **Gravity compensation is per entity in Genesis.** The ViperX env cancels gravity on the arm's bodies
  (`gravcomp`, without which the arm sags 20 mm at the pinch point), which Genesis does not read and
  offers only for a whole entity. `GenesisPhysics` therefore loads a scene with compensated bodies as two
  entities, the world with the robot and the free bodies. That needs the free bodies last in `qpos` and
  compensation on all of the robot's bodies or none; anything else is refused.
- **The other engines as renderers of someone else's state.** `NewtonRenderer` and `GenesisRenderer`
  each build their own scene from the drawable MJCF with the studio's tiled floor and take the state,
  the target pad and the camera pose from `data` each frame. Genesis draws with its headless
  rasterizer, lit by the scene's two light directions and an ambient term fitted to MuJoCo's table and
  cube colours; it has no headlight, so shadows and faces turned away from the lights are lighter than
  MuJoCo's, the far floor has no haze or reflection, and MuJoCo sites (the dot at the target's centre)
  are not drawn, nor are lights that come with a robot's model (the ViperX's follows its gripper and
  puts a bright patch on the table in MuJoCo). Isaac draws another simulator's state through `show_state`, which writes the joint
  positions, the cube and the target into its stage and steps once (a pose written through the tensor
  API reaches the cameras only after a step). Visual randomization (`domain_randomization`, lighting
  scale, camera jitter) belongs to one engine's scene, so a renderer other than the simulator refuses it.
- **`--video` records a diagonal view, not an observation camera.** The ViperX `front` camera
  is a task view with the arm cut off at the top edge, and a policy reads it, so it stays as it is.
  Instead `WorkspaceConfig.video_view` (a `ViewCamera`, MuJoCo's free-camera parameters, sized per
  robot in `scene_defaults`) is a free camera that every renderer draws on request under the name
  `video`. It is not in any model, so it is no observation and no camera-randomization draw (adding
  a model camera would shift every seeded jitter); `VideoObserver` renders it each step, and
  `--camera front|wrist` records what a policy sees. File names end `_o` (success) or `_x` (failure).
- **Same limits as Isaac (D).** Single-cube scenes for an Isaac simulator or renderer; no `world`
  block or `backend: ros2_sim` with a non-MuJoCo simulator or renderer;
  `SharedWorld`, the ROS2 bridge and TurtleBot stay MuJoCo-only. With Isaac in the pairing
  `--serve` runs the `Host` on the main thread.
- **One environment.** Newton is a default dependency, pinned to the version Isaac Sim 6.2.0.0 pins
  (`newton==1.6.1`, `mujoco-warp==3.12.0`, `mujoco==3.12.0`), so it and Isaac share one environment and one lock
  with no conflict and nothing overridden for them. Newton 1.7 (mujoco-warp 3.15) was tried and would have split
  them into two environments; following Isaac is what keeps one. These are the versions of the published Study 01
  results; only the study's first runs used MuJoCo 3.13. One ordering rule: Kit brings its own warp,
  and an Isaac app started after the pip warp has been imported comes up without `omni.usd`, so the
  factories start Isaac first (`start_isaac_first`), and nothing may import `newton` or `warp`
  at collection or import time (hence `find_spec`, not `importorskip`, in the Newton tests). Genesis
  adds no ordering rule; it is imported when the first Genesis env or renderer is built.
- **Genesis joins that environment through three overrides.** `genesis-world==1.6.0` is an optional
  extra, `genesis`, and resolves next to `isaac` only with these entries in `[tool.uv]
  override-dependencies`:
  - `trimesh>=5.0.0`: Genesis needs it, `isaacsim-core` 6.2.0.0 pins 4.11.1. Of the engines here only
    Newton loads meshes through trimesh, and the SO-101 and ViperX meshes come out vertex for vertex
    the same on both versions; Isaac's robot import and scenes do not import it (two replicator
    extensions this repo does not load do).
  - `coacd>=1.0.14`: Genesis needs it, `isaacsim-core` pins 1.0.7. Nothing in Isaac Sim imports it.
  - `opencv-python; python_version < '0'`: Genesis asks for the GUI wheel, which installs into the same
    `cv2/` folder as the headless wheels lerobot and Isaac Sim bring, leaving a mix of files whose
    version depends on install order. The marker never holds, so the wheel is never installed; Genesis
    uses cv2 only for image export and a preview window.

  No older Genesis avoids them (up to 1.4.4 it needs `pillow<12`, Isaac needs `>=12.1.1`). The first two
  apply to the whole lock, so Isaac runs on trimesh 5.2.5 and coacd 1.0.14 with or without the extra;
  Isaac's collision geometry and trajectories on both arms were checked unchanged. Re-check all three
  when `isaacsim` or `genesis-world` moves.
- **Contact settings carry over to Newton by hand.** `SolverMuJoCo.register_custom_attributes` is called
  before the MJCF is read, or the pads' `condim`, `solref` and `solimp` are dropped. MuJoCo's writer omits
  trailing default numbers (`solref="0.004"`) and Newton reads them as zero, so `scene_mjcf` writes them
  out (for Genesis too). mujoco-warp has no no-slip solver (`noslip_iterations > 0` raises), which is what holds the SO-101's
  cube in MuJoCo, so Newton runs `cone="elliptic"` with `impratio` 20 (the description's `sim_overrides.newton`
  may change it). Without a substitute the SO-101's cube creeps 15 mm in 12 s. The SO-101 sets `impratio` 30
  (the scripted pick starts to fail from about 100) and, on its pads, `condim` 6 with torsional and rolling
  friction (they stop the cube turning in the jaws) and a contact damping ratio of 2; the cube then moves
  at most 0.7 mm in 60 s. The hold is measured after a 10 s settle, because the cube turns and seats itself
  between the jaws as they take its weight (up to about 2.5 mm, in the first seconds) and then stops;
  `tests/core/acceptance/test_held_cube.py` checks every robot and engine at under 2 mm over the next 60 s
  (SO-101 MuJoCo 0.01 mm, SO-101 Newton 0.7, SO-101 Genesis 0.4, ViperX MuJoCo 1.3, ViperX Newton 0.3,
  ViperX Genesis 0.3, both on Isaac Sim 0.00).
- **The ViperX on MuJoCo integrates implicit-fast, with stiffer friction and a damped contact.** Its arm
  actuators are soft and damped, and with the default Euler integrator the held arm trembles and shakes a held
  cube loose (1.5-3 mm in 60 s); `implicitfast` stops that, as in Newton's solver. What is left is MuJoCo's soft
  friction, which the stock gripper (about 1 N per side) does not hold against: `impratio` 30 and a contact
  damping ratio of 3 on the pads and the cube bring the drift to at most 1.4 mm over ten seeds (60 s after a
  10 s settle; 1.3 mm in the test's four). Damping the pads alone is worse (2.9 mm), because MuJoCo averages the two geoms' `solref`.
  No-slip is not the fix here: it drops the ViperX's cube.

## J. What the framework guarantees, and which tasks belong in it

Goal: a comparison across engines is worth reading only if the episode is the same on each of them. This decision says how the framework shows that, and which tasks it carries.

- **A task belongs in the core when it must run, and pass an agreement check, on every engine for results to be comparable.** Its definition, its scene on each engine, its success rule and the check live in this repository. A task that exists only because one policy or experiment needs it stays in a plugin ([A](#a-research-code-lives-outside-the-core-package)). A new task enters the core together with its check, because every task adds upkeep on four engines and on each robot that supports it.
- **Agreement is stated by level, not as one number.** From the most basic: the model (forward kinematics, masses, joint limits and camera poses, identical on every engine); motion without contact; resting contact (a cube on the table, a held cube for 30 s); the outcome of the task; the rendered image. A claim says up to which level the engines agree and how large the difference is at the next one.
- **Functional agreement, SO-101 single-cube pick and place with the core `demo` policy.** A seed counts as placed when the cube ends inside the target pad (horizontal distance below the 40 mm success tolerance), at table height, and with its starting up-axis within 15 degrees of vertical (a turn about the vertical axis does not count). Finer agreement is the difference in the final cube position between engines on the same seed, inside the pad, compared with each engine's own run-to-run noise. The tolerance for it is fixed from the first measurement and written here.
- **Settings are matched once, then frozen, and the engine defaults are reported beside them.** Settings that follow from physics (a held cube must not creep, a static hold, kinematics) may be fitted on the setting-check seeds 900-999. A setting chosen to match another engine is recorded as such. The test seeds 10000-10099 (100 episodes per engine) are run after the settings are fixed and never change one. Every report gives both conditions, so the reader sees how much of the agreement comes from matching.
- **What is matched is physics, measured by probes; the task outcome only verifies.** A setting is chosen so that a physical quantity agrees across engines: held-cube creep and grip force against friction, resting-cube height and penetration, the sliding distance of a pushed cube, free motion of the joints. These probes do not depend on a task, so one set serves every task. The task outcome (placed or not, the final cube position) is read on the test seeds after the settings are frozen and is never used to choose a setting; otherwise agreement on the outcome would hold by construction. A task adds a probe only when it uses a contact regime the existing probes do not cover (sliding, for pushing and sorting), and a regime without a probe is listed as not covered.
- **Three conditions are reported, and each states what was set.** (1) Engine defaults. (2) Matched by model: values read from the same description for every engine (timestep, joint armature, friction and damping, device, solver iterations: PhysX's defaults, or counts chosen by stability criteria that do not look at another engine), nothing fitted. (3) Calibrated: parameters fitted to a physical probe, listed with their values and the probe used. The difference between (1) and (2) is the part of the gap that comes from setup, the difference between (2) and (3) is what fitting removes, and what is left after (3) is the engine's own behaviour. That remainder is reported as a residual and not tuned away (for example the height of a resting cube, which differs from MuJoCo's by up to about 0.13 mm at every timestep).
- **No engine is the reference for truth.** Settings are matched to MuJoCo's because the scenes were built there. Only physics itself (kinematics, a resting cube, free fall) gives an answer that does not depend on another engine.
- **The grip is measured, not tuned to a common value.** For each engine, the lowest gripper force cap that holds the cube for 30 s and the highest that still carries it to the target are reported. An engine whose range is empty is a result.
- **One command produces the report.** `scripts/agreement_report.py` ([README](../README.md#agreement-between-the-engines)) runs the probes above for one robot on the four engines under the three conditions, each probe twice and each run in a process of its own, and writes per level each engine's numbers against MuJoCo's with the engine's own repeat beside every gap, the settings each run read back from its engine (timestep, substeps, control period, devices, joint model, solver, seeds), and a flag on a pair that does not share its timestep, which is never combined with the others. It only measures: it sets no value to make a number agree. The condition `calibrated` is reserved and reads "not run" until something is fitted; a calibrated run must record, beside each number, the parameter, its value and the probe it was fitted to. The sliding contact of a pushed cube has no probe yet and is listed as not covered.
- **Scope so far:** one robot, one task, one policy. The numbers of the first measurement are added here when it is done.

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
  camera jitter, policies that declare Isaac Sim (`demo`, `constant`, `lerobot`, and plugins' own such as `visual_servo`); web recording
  and playback, `SharedWorld` and the ROS2 bridge stay MuJoCo-only. Isaac
  `--serve` runs the `Host` on the main thread (Isaac must stay on the thread that created
  `SimulationApp`) with uvicorn on a worker thread, and shows a display mirror refreshed from
  Isaac's joint and cube state.
- **Install.** Isaac Sim is the extra `isaac`. A plain `uv sync` installs MuJoCo, Newton and the training stack (torch, lerobot),
  and `uv sync --extra isaac` adds Isaac Sim (several GB, an NVIDIA GPU, an accepted EULA; no macOS wheels, a marker
  skips it there). The lock holds one version of every package, because the default is pinned to what `isaacsim-core` pins
  ([I](#i-four-engines-and-the-renderer-is-chosen-apart-from-the-physics), "One environment") and the resolver takes the rest from
  `isaacsim-kernel`, so adding the extra moves no version. Isaac Sim needs the NVIDIA index and
  `index-strategy = "unsafe-best-match"`, which `pyproject.toml` documents. `lerobot` wants `numpy<2.3` and Isaac pins
  `numpy==2.4.6`, so a `[tool.uv] override-dependencies` entry forces `numpy>=2.0,<2.3` (Isaac runs on 2.2.x; `uv pip check`
  lists the broken pin); when `lerobot` allows Isaac's `numpy` it goes. **`isaacsim` is held at one version on purpose**: every
  Isaac Sim number is measured on it, and a bump means re-measuring the rows that use it. `.github/dependabot.yml` allows
  only `isaacsim` and the few packages Isaac does not pin; a Dependabot bump of `isaacsim` cannot resolve alone (`newton` is
  pinned beside it), so it is a notice: raise both by hand. On Windows `torch` comes from the `cu128` index.
  `OMNI_KIT_ACCEPT_EULA=YES` is set by the person running Isaac, never by this repo, and the Isaac tests skip without it (the
  Newton tests skip without an NVIDIA GPU). `lerobot`'s `draccus` installs a top-level `tests` package, hence
  `tests/__init__.py`. Isaac Sim's livestream and web extensions are not exercised.
- **All four engines step physics at one shared timestep, 1/600 s.**
  `DEFAULT_TIMESTEP` (`sim/mujoco/scenes/common.py`) is the one value every engine follows: MuJoCo takes it as its model's
  timestep, Newton and Genesis follow the MuJoCo model, `IsaacEnvConfig.physics_hz` is its inverse (a number set in the config
  overrides it), and a shared world takes it too. A manifest's `scene.overrides.timestep` or `world.timestep` replaces it, so
  one number still moves all of them. Why 1/600: 20 substeps make a 30 Hz control step exactly 1/30 s (a 2 ms step gives 17
  substeps and 34 ms); the contact time constants (pads 4 ms, cube and table 10 to 20 ms) stay above the stability floor of
  2 x dt (3.3 ms) of MuJoCo, mujoco-warp and Genesis, so no engine clamps them silently; and the price on Isaac Sim is time,
  which grows with the substeps (about 45 ms of physics per control step at 20 substeps with two cameras on Isaac Sim 6.3.0.0,
  [BENCHMARK.md](BENCHMARK.md); on 6.2.0.0 the cost was a roughly fixed few milliseconds per `SimulationManager.step()` call).
  It is not the value at which the engines agree best: for the SO-101 on Isaac Sim 6.2.0.0 the free-motion gap against MuJoCo
  kept falling with the timestep (0.64, 0.49 and 0.35 mrad at 1/300, 1/600 and 1/1200 s with 4 and 0 solver iterations; 0.48,
  0.36 and 0.34 with PhysX's defaults). The gap per level at 1/600 s on the current versions is in
  [BENCHMARK.md](BENCHMARK.md#agreement-between-the-engines).
- **Isaac Sim forms no contact between a body welded to the world and the scene's static colliders, as MuJoCo forms none, and a
  switch turns it off.** In the MJCF the arm's base, the table and the floor are all welded to the world (`body_weldid` 0) and
  MuJoCo checks no contact between geoms of one weld group. `sim.isaac.description.filter_world_welded_contacts` reads from
  the MJCF the bodies welded to the world that have a colliding geom, and from the stage the colliders that belong to no rigid
  body (the floor and the table), and filters each pair with `FilteredPairsAPI`; bodies that move (the fingers, the cube) are
  left alone. `IsaacEnvConfig.filter_world_welded_contacts` (default `True`, both arms) turns it off, which is the engine
  default. The SO-101 has no welded body with a colliding geom (its base geoms are visual only), so the switch changes nothing
  for it. **On Isaac Sim 6.3.0.0 both arms' articulations are fixed-base, and these contacts no longer move a base:** with
  this switch and the collider switch below both off, each base stays within 3.7e-6 mm of its pose with no rotation, and the
  first observation and the first 40 steps are identical to those with them on (a held cube with the switches off was not
  measured). On 6.2.0.0 the articulation was not fixed-base (a fixed joint held the base softly), and the ViperX 300 S, whose
  base mesh overlaps the table by 2.0 mm, was pushed back by that much, which left its waist off HOME (3.9 mrad to 0.12 rad at
  600 Hz, by solver counts) and let the cube slip out on the first pick of a process. The switch stays: it keeps the set of
  contacts MuJoCo's.
- **PhysX runs on the CPU; the GPU is for rendering.** `IsaacSimulationCore` calls `SimulationManager.set_device("cpu")` before
  physics is initialized, which authors `enableGPUDynamics` false and the `MBP` broadphase on the physics scene. Without it
  Isaac Sim's scene defaults (seen on 6.2.0.0) are GPU dynamics and a GPU broadphase, while `SimulationManager.get_device()` still says `cpu`
  (with readback on it does not look at the scene), so check the device on the scene. The device changes results: at 500 Hz on 6.2.0.0 the
  SO-101's joint trajectory differed by 1 mrad RMS (up to 0.04 rad in 0.3 rad steps) between GPU and CPU dynamics, and a
  resting cube ended at the same place. GPU dynamics is not a setting.
- **Isaac Sim's joints carry the MJCF's joint model, and a switch turns it off.** Neither importer applies the armature, the
  joint friction (`frictionloss`) or the passive damping of the MJCF (all read back 0 on 6.3.0.0), and since 6.3.0.0 the
  MJCF importer no longer writes the actuators' force limits either, which the env sets from the description.
  `sim.isaac.description.apply_joint_model` sets them on every dof from values the env reads from the MJCF at runtime, none
  typed in: armature as PhysX's joint armature, `frictionloss` as its static and dynamic joint friction effort (equal), and the
  velocity damping MuJoCo applies (the joint's `damping` plus the position actuator's `kv`) as PhysX's viscous coefficient minus
  what the drive damping already carries, so the SO-101 (drive damping = `kv`) gets 0.6 and the ViperX 300 S (drive damping =
  the joint's `damping`) none. Adding the passive damping to the drive damping instead does not work (the step overshoot was 190
  to 330 mrad against MuJoCo's 57 to 83). The mapping is an approximation (PhysX's static/dynamic friction pair is not MuJoCo's
  smoothed dry friction) and sensitive (a viscous coefficient off by 1e-7 changed one trajectory by up to 3 mrad, which is why
  it is rounded to 6 decimals). `IsaacEnvConfig.apply_mjcf_joint_model` (default `True`) switches it off, which is the engine
  default ([J](#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)). On the SO-101 (measured on 6.2.0.0, as are the other numbers of this bullet) it takes the Isaac-minus-MuJoCo joint
  RMS over the trajectory from 3.3-15 mrad (per joint) to 0.2-1.0 mrad, and the arm holds at 1200 and 1500 Hz, where it collapses
  without it. `reset()` zeroes the joint velocities, because `initialize_physics` keeps the last ones (up to ±10 rad/s at the
  first reset of a process) and with armature they carried the arm 0.16 rad away from HOME in the first control step.
- **Both arms run PhysX's default articulation solver counts (32 position, 1 velocity), and `reset()` zeroes the link
  velocities.** Neither importer applies `PhysxArticulationAPI`, so the counts are PhysX's schema defaults unless authored:
  `IsaacEnvConfig.articulation_position_iterations` and `articulation_velocity_iterations` author them (`None` leaves PhysX's
  default), and `reset()` zeroes the link velocities that Isaac Sim writes back to the stage from uninitialised memory (hundreds of
  rad/s, different in every process) before the next initialisation. On Isaac Sim 6.2.0.0, with the welded contacts filtered
  (the bullet above) the counts made no difference on the probes measured (the ViperX 300 S held HOME and lifted at step 88 to
  89 under 32 and 1 and under 4 and 0 at 600 Hz), and with the filter off they decided how large the base-contact offset was.
  For the SO-101 with its base collider off (below) the free-motion gap against MuJoCo was smaller with the defaults (the
  shared-timestep bullet above). The effect of the settings on a robot that touches more than its base is not measured.
- **Isaac Sim's SO-101 has no collider where the MJCF has none, and a switch turns it off.** The URDF importer gives every link a
  collision mesh. The SO-101's MJCF makes the four meshes of its base visual only (`contype` and `conaffinity` 0), so in MuJoCo
  the base touches nothing. `sim.isaac.description.apply_mjcf_collision` switches off the collision mesh of every mesh none of
  whose geoms on its body collide in the MJCF the env simulates (read at runtime, no list typed in; the visual mesh, masses,
  inertias and centres of mass are untouched), and `IsaacEnvConfig.apply_mjcf_collision` (default `True`, SO-101 only) turns it
  off, which is the engine default. The ViperX 300 S has no such switch because its MJCF has a colliding base geom (`contype`
  and `conaffinity` 1): the one collider Isaac Sim gives its base is the MJCF's, and the contacts of that base are the welded
  contacts of the bullet above. With the fixed-base articulation of 6.3.0.0 the extra collider no longer moves the base (above).
  On 6.2.0.0 it lifted the base by the 2.50 mm the mesh reaches below the floor and tilted it by 2.1 mrad; switching it off put
  the base on its pose and lowered the first observation after a reset from 0.857 to 0.533 mrad, and did not bring free motion
  closer to MuJoCo (0.468 to 0.491 mrad). **Not known:** why free motion does not come closer with the base clean, and why the
  arm keeps about 0.53 mrad off HOME after a reset (a sag of the drive under gravity is the candidate, not tested).
- **Isaac Sim's observations carry `ee_pose`, and `reset()` leaves the cube where it was placed.** Both arms fill `ee_pose`
  with the forward kinematics of their MuJoCo env, from the joint positions read from PhysX (within 0.002 mm of the gripper link
  on the stage), so `ScriptedPlanner` plans the same sub-goals on all four engines. `reset()` runs one control step for the
  renderer and then places the cube again, which had dropped 2 mm during that step.
- **PhysX's contact is harder than MuJoCo's, and that difference stays.** Where the corner of a jaw lands on the cube's top face,
  MuJoCo's soft contact lets it sink (about 2 mm on the SO-101) until the contact normal turns sideways and the jaw slides past;
  PhysX holds the penetration to 0.06 mm, the normal stays vertical and the arm stalls on the cube. It is how the engine models
  contact, not a value of the setup that failed to arrive: geometry, masses, sliding friction, gains and force limits read the
  same on both, pads made compliant (3000 N/m) let Isaac Sim pass, and a stiffened contact stalled MuJoCo too. With an earlier
  path of the scripted pick, over SO-101 seeds 900-999, a jaw touched the cube on the same 14 seeds on both engines, and the pick
  failed on none on MuJoCo and on 10 on Isaac Sim (9 of them touching; the cause of the tenth is not known). The scripted pick
  now stays clear of the cube ([J](#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)), which avoids the case: a
  policy or plan that lands a jaw on the cube can still stall on Isaac Sim and pass on MuJoCo. No contact is softened to hide it.
- **Reproducing Study 01 on Isaac Sim.** Study 01's Isaac Sim numbers were taken on Isaac Sim 6.2.0.0, with the other engines at a 2 ms timestep (the
  research manifests still set `timestep: 0.002`), Isaac Sim at 60 Hz, GPU dynamics, no joint model, the importer's colliders
  and PhysX's default solver, so the defaults above do not reproduce them. At the `study-01` tag of this repository the SO-101
  and the ViperX 300 S ran 60 Hz (`IsaacEnvConfig.physics_hz`), authored no solver counts, applied no joint model and kept the
  importer's colliders and contacts. SO-101: `physics_hz` 60, `apply_mjcf_joint_model` false and `apply_mjcf_collision` false
  (its solver is already PhysX's default, and `filter_world_welded_contacts` changes nothing for it). ViperX 300 S: `physics_hz` 60,
  `apply_mjcf_joint_model` false and `filter_world_welded_contacts` false (its solver is already PhysX's default). Not
  reproducible: GPU dynamics (not a setting) and the uninitialised start velocities (their zeroing at reset has no switch).
  On 6.3.0.0 the articulation is fixed-base, so the two contact switches no longer give the base pose of those runs; the
  engine itself is reproduced by the `study-01` tag's lock, which pins 6.2.0.0.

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
  `IsaacRenderer`; `NewtonRenderer` is Newton's camera sensor, `SensorCamera`, ray traced on CUDA, whose images match
  those of the tiled camera sensor newton 1.9.0 removed to within 1/255); `robots/rendering.py:attach_renderer` swaps it onto `env.renderer`, and the
  factories take `simulator` and `renderer` independently. Without `--render`, Isaac draws with Isaac
  and the other three draw with MuJoCo, whose env they are; `--render newton` and `--render genesis`
  attach that renderer also over their own physics. All sixteen pairings work for both arms.
- **Newton physics is MuJoCo's solver on the GPU.** `SO101NewtonEnv` and `ViperX300SNewtonEnv`
  are the MuJoCo envs with `step_simulation` replaced by Newton's `SolverMuJoCo` (`NewtonPhysics`):
  the scene is exported to an MJCF beside the robot's meshes (`sim/mjcf.py`, which Newton and Genesis
  both read, since the engine packages do not import each other), one control period runs as a CUDA
  graph, and the result is copied back into `data` so sites, kinematics, contacts and cameras keep
  reading MuJoCo. It runs with the friction options of the env's own MuJoCo model (below). Without contact it
  follows MuJoCo to 0.17 mrad RMS on the SO-101 and 0.008 on the ViperX 300 S ([BENCHMARK.md](BENCHMARK.md#agreement-between-the-engines)),
  and it follows it through a pick and place. Limits: no `domain_randomization` (it edits the MjModel after Newton is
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

  The placement numbers and the tuning comparisons here were measured on Genesis 1.6.0; the held cube, the
  repeat and the cost hold on 1.7.0. With them the core `demo` places the cube in 10 of 10 seeds on both arms, on average 0.9 mm (SO-101)
  and 0.6 mm (ViperX) from where MuJoCo leaves it, a held cube moves at most 0.4 mm in 60 s, and a run
  repeats bit for bit on one machine. It costs about 40 ms per control step (MuJoCo:
  about 1 to 4 ms; [BENCHMARK.md](BENCHMARK.md)). The settings are per engine and matched to MuJoCo, not measured against a physical value ([J](#j-what-the-framework-guarantees-and-which-tasks-belong-in-it)); there is no per-geom tuning. Limits: checked on single-cube scenes, no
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
- **One environment.** Newton is a default dependency, pinned to the version Isaac Sim 6.3.0.0 pins
  (`pyproject.toml` has the versions, `mujoco` and `mujoco-warp` included), so it and Isaac share one environment and one
  lock with no conflict and nothing overridden for them. A newer Newton would need a newer mujoco-warp and split them into two
  environments; following Isaac is what keeps one. One ordering rule: Kit brings its own warp,
  and an Isaac app started after the pip warp has been imported comes up without `omni.usd`, so the
  factories start Isaac first (`start_isaac_first`), and nothing may import `newton` or `warp`
  at collection or import time (hence `find_spec`, not `importorskip`, in the Newton tests). Genesis
  adds no ordering rule; it is imported when the first Genesis env or renderer is built.
- **Genesis joins that environment through two overrides.** `genesis-world==1.7.0` is an optional
  extra, `genesis`, and resolves next to `isaac` only with these entries in `[tool.uv]
  override-dependencies`:
  - `trimesh>=5.0.0`: Genesis needs it, `isaacsim-core` 6.3.0.0 pins 4.11.1. Of the engines here only
    Newton loads meshes through trimesh, and the SO-101 and ViperX meshes come out vertex for vertex
    the same on both versions; Isaac's robot import and scenes do not import it (two replicator
    extensions this repo does not load do).
  - `opencv-python; python_version < '0'`: Genesis asks for the GUI wheel, which installs into the same
    `cv2/` folder as the headless wheels lerobot and Isaac Sim bring, leaving a mix of files whose
    version depends on install order. The marker never holds, so the wheel is never installed; Genesis
    uses cv2 only for image export and a preview window.

  No older Genesis avoids them (up to 1.4.4 it needs `pillow<12`, Isaac needs `>=12.1.1`). The trimesh one
  applies to the whole lock, so Isaac runs on trimesh 5.2.5 with or without the extra. Re-check both
  when `isaacsim` or `genesis-world` moves.
- **Contact settings carry over to Newton from the MuJoCo model.** `SolverMuJoCo.register_custom_attributes` is called
  before the MJCF is read, or the pads' `condim`, `solref` and `solimp` are dropped. MuJoCo's writer omits
  trailing default numbers (`solref="0.004"`) and Newton reads them as zero, so `scene_mjcf` writes them
  out (for Genesis too). `NewtonPhysics` passes the `cone`, `impratio` and `noslip_iterations` of the env's own compiled
  MuJoCo model to `SolverMuJoCo`, so a robot is set up once, for MuJoCo, and Newton has no settings of its own: the SO-101
  runs a pyramidal cone with the no-slip pass that holds its cube, the ViperX 300 S an elliptic cone with `impratio` 30 and
  no such pass (`tests/core/unit/test_newton_solver_options.py`). The hold is measured after a 10 s settle, because the cube
  turns and seats itself between the jaws as they take its weight and then stops;
  `tests/core/acceptance/test_held_cube.py` checks every robot and engine at under 2 mm over the next 60 s
  (SO-101: MuJoCo 0.01 mm, Newton 0.01, Genesis 0.40, Isaac Sim 0.00; ViperX 300 S: MuJoCo 1.2, Newton 0.27,
  Genesis 0.39, Isaac Sim 0.03).
- **The ViperX on MuJoCo integrates implicit-fast, with stiffer friction and a damped contact.** Its arm
  actuators are soft and damped, and with the default Euler integrator the held arm trembles and shakes a held
  cube loose (1.5-3 mm in 60 s); `implicitfast` stops that, as in Newton's solver. What is left is MuJoCo's soft
  friction, which the stock gripper (about 1 N per side) does not hold against: `impratio` 30 and a contact
  damping ratio of 3 on the pads and the cube bring the drift to at most 1.4 mm over ten seeds (60 s after a
  10 s settle). Damping the pads alone is worse (2.9 mm), because MuJoCo averages the two geoms' `solref`.
  No-slip is not the fix here: it drops the ViperX's cube. These drift numbers and the no-slip result were measured on
  MuJoCo 3.12.0; on 4.1.0 the test's four seeds drift at most 1.2 mm.

## J. What the framework guarantees, and which tasks belong in it

Goal: a comparison across engines is worth reading only if the episode is the same on each of them. This decision says how the framework shows that, and which tasks it carries.

- **A task belongs in the core when it must run, and pass an agreement check, on every engine for results to be comparable.** Its definition, its scene on each engine, its success rule and the check live in this repository. A task that exists only because one policy or experiment needs it stays in a plugin ([A](#a-research-code-lives-outside-the-core-package)). A new task enters the core together with its check, because every task adds upkeep on four engines and on each robot that supports it.
- **Agreement is stated by level, not as one number.** From the most basic: the model (forward kinematics, masses, joint limits and camera poses, identical on every engine); motion without contact; resting contact (a cube on the table, a held cube for 30 s); the outcome of the task; the rendered image. A claim says up to which level the engines agree and how large the difference is at the next one.
- **A cube is placed when it is on the pad, standing and let go.** `SingleCubePlaceTask` (and `sorting`, which builds on it) counts a step when the cube is within `DEFAULT_SUCCESS_XY_TOL` of the pad's centre horizontally, within 2 cm of table height, with its starting up-axis within 15 degrees of vertical (a turn about the vertical axis does not count) and with no colliding geom of the robot within 0.5 mm of it; success is 10 such steps in a row. The tilt and the distance are computed with MuJoCo's geometry from the joint state and the cube's pose, never from an engine's contacts, so every engine applies one rule. `stack_cubes` still judges position and height only.
- **Functional agreement, SO-101 single-cube pick and place with the core `demo` policy.** A seed counts as placed by the rule above, read after the whole plan. Finer agreement is the difference in the final cube position between engines on the same seed, inside the pad, compared with each engine's own run-to-run noise. The tolerance for it is fixed from the first measurement and written here.
- **Settings are matched once, then frozen, and the engine defaults are reported beside them.** Settings that follow from physics (a held cube must not creep, a static hold, kinematics) may be fitted on the setting-check seeds 900-999. A setting chosen to match another engine is recorded as such. The test seeds 10000-10099 (100 episodes per engine) are run after the settings are fixed and never change one. Every report gives both conditions, so the reader sees how much of the agreement comes from matching.
- **What is matched is physics, measured by probes; the task outcome only verifies.** A setting is chosen so that a physical quantity agrees across engines: held-cube creep and grip force against friction, resting-cube height and penetration, the sliding distance of a pushed cube, free motion of the joints. These probes do not depend on a task, so one set serves every task. The task outcome (placed or not, the final cube position) is read on the test seeds after the settings are frozen and is never used to choose a setting; otherwise agreement on the outcome would hold by construction. A task adds a probe only when it uses a contact regime the existing probes do not cover (sliding, for pushing and sorting), and a regime without a probe is listed as not covered.
- **Three conditions are reported, and each states what was set.** (1) Engine defaults. (2) Matched by model: values read from the same description for every engine (timestep, joint armature, friction and damping, device, solver iterations: PhysX's defaults, or counts chosen by stability criteria that do not look at another engine), nothing fitted. (3) Calibrated: parameters fitted to a physical probe, listed with their values and the probe used. The difference between (1) and (2) is the part of the gap that comes from setup, the difference between (2) and (3) is what fitting removes, and what is left after (3) is the engine's own behaviour. That remainder is reported as a residual and not tuned away (for example the height of the SO-101's resting cube, which differs from MuJoCo's by up to about 0.13 mm at every timestep).
- **No engine is the reference for truth.** Settings are matched to MuJoCo's because the scenes were built there. Only physics itself (kinematics, a resting cube, free fall) gives an answer that does not depend on another engine.
- **The grip is measured, not tuned to a common value.** For each engine, the lowest gripper force cap that holds the cube for 30 s and the highest that still carries it to the target are reported. An engine whose range is empty is a result.
- **One command produces the report.** `scripts/agreement_report.py` ([README](../README.md#agreement-between-the-engines)) runs the probes above for one robot on the four engines under the three conditions and writes per level each engine's numbers against MuJoCo's, with the engine's own repeat beside every gap and the settings each run read back from its engine; a pair that does not share its timestep is flagged and never combined with the others. It only measures: it sets no value to make a number agree. The condition `calibrated` is reserved and reads "not run" until something is fitted; a calibrated run must record, beside each number, the parameter, its value and the probe it was fitted to. The sliding contact of a pushed cube has no probe yet and is listed as not covered.
- **The scripted pick keeps the jaws off the cube, the same way on every engine.** The SO-101's top-down IK leaves the turn of
  the jaws nearly free, and a few degrees off the cube's faces puts a corner in a jaw's path. So its `GraspProfile` asks for jaws
  square to the base axes (every layout sets the cube square to them; a turned cube is not handled), the "rise" is aimed with the
  pinch point, and `PlanRunner` starts that descent only once the joint command has arrived in full. The ViperX 300 S's plan has
  none of the three. After the release `ScriptedPlanner` raises the open gripper back to the place hover, on both arms, so the
  cube is left standing on its own; the SO-101 first moves 5 mm away from its fixed jaw (`GraspProfile.back_off`), which would
  otherwise brush the cube on the way up. Over seeds 900-999, on all four engines and both arms, nothing touches the cube before the grasp and all 100
  picks lift it (the closest SO-101 approach is 0.61 mm). Read after the whole plan and 1 s of rest, the SO-101 places all
  100 by the rule above on all four engines; the ViperX 300 S places all 100 on Newton and Isaac Sim and 99 on MuJoCo,
  where on one seed the cube tips onto its side as the jaws open (the ViperX was not run on Genesis).
- **Limit: in part of the spawn area the arm is within 0.5 mm of the cube.** On a 5 mm grid over the spawn areas of both SO-101 single-cube
  manifests (MuJoCo kinematics, 1082 cells), 72 cells of the randomized area (x 0.185 to 0.22 m, y within 0.02 m of the centre
  line) are already closer than 0.5 mm to the arm at its start pose, 64 of them overlapping it, which no path can change; 9 more
  come closer than 0.5 mm on the way. On a 10 mm grid (1880 cells) the ViperX 300 S's pick touches the cube in 37 cells at the
  far sides of its randomized area (y beyond 0.37 m either way). Where the arm overlaps the cube at reset, MuJoCo can
  push the cube onto a side, and such an episode succeeds only if the policy turns the cube back up: over seeds 900-999 the asked cube ends up so on 11 of
  `so101_sorting` and on 3 of `so101_single_cube_randomized_place`.
- **Scope so far:** one robot, one task, one policy. The SO-101 measurement at 1/600 s is in [BENCHMARK.md](BENCHMARK.md#agreement-between-the-engines).

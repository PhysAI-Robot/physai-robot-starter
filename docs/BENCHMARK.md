# Simulator benchmark

The same SO-101 episode on each of the four simulators, each drawing its cameras with its own
renderer. Times are milliseconds per control step, with two 320x240 cameras (front and wrist)
rendered every step. Lower is better. **Each row is a single run** (one process per simulator, 300 steps, the
first 30 dropped), so differences of a few percent between rows are inside the run-to-run spread.

| Simulator | Physics device | Renderer and device | Physics substeps per control step | Physics (ms) | Rendering (ms) | Total `env.step` (ms) | Peak VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MuJoCo 3.12.0 | CPU | MuJoCo OpenGL, RTX 3060 | 20 | 0.77 | 3.2 | 4.3 | 121 |
| Isaac Sim 6.2.0.0 | CPU (PhysX) | RTX real-time path tracing, RTX 3060 | 20 | 116.3 | 113.8 (mean 117.6) | 232.3 | 1377 |
| Newton 1.6.1 | GPU (CUDA) | Newton tiled camera (ray tracer, CUDA), RTX 3060 | 20 | 14.2 | 4.9 | 19.4 | 291 |
| Genesis World 1.6.0 | GPU (CUDA) | Genesis rasterizer (OpenGL), RTX 3060 | 20 | 39.9 (mean 51.7) | 20.6 | 60.9 | 487 |

All four simulators step physics at 600 Hz (1/600 s), so 20 substeps make one 33.3 ms control step (30 Hz, exactly).

- Isaac Sim's rendering time has a floor near 110 ms and a tail of slower frames (the 95th percentile of this run
  is 149 ms), so its mean (117.6 ms) lies above the median and moves more between runs.
- Genesis' physics time has a slow subset of steps: the median is 39.9 ms, the mean 51.7 ms and the 95th
  percentile 75 ms. The median is the typical step; the mean includes the slow ones.

## Setup

- **Hardware:** Intel Core i7-10750H, 16 GB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), Windows 11 build 26300, NVIDIA driver 617.42
- **Date:** 2026-12-19.

## Reproduce

Needs an NVIDIA RTX GPU. Set `OMNI_KIT_ACCEPT_EULA=YES` yourself if you accept the Isaac Sim EULA.
Run one command at a time.

```bash
uv sync --extra isaac --extra genesis
uv run python scripts/fetch_assets.py --robot so101

uv run python scripts/run_sim.py --sim mujoco  --render mujoco  --manifest configs/manifests/so101_single_cube_fixed_place.yaml --policy constant --episodes 1 --seed 0 --max-steps 300 --video failures --camera front
uv run python scripts/run_sim.py --sim isaac   --render isaac   --manifest configs/manifests/so101_single_cube_fixed_place.yaml --policy constant --episodes 1 --seed 0 --max-steps 300 --video failures --camera front
uv run python scripts/run_sim.py --sim newton  --render newton  --manifest configs/manifests/so101_single_cube_fixed_place.yaml --policy constant --episodes 1 --seed 0 --max-steps 300 --video failures --camera front
uv run python scripts/run_sim.py --sim genesis --render genesis --manifest configs/manifests/so101_single_cube_fixed_place.yaml --policy constant --episodes 1 --seed 0 --max-steps 300 --video failures --camera front
```

`--video` is what turns camera rendering on. These commands run the benchmarked episodes but do not
print timings; the numbers above were taken with wall-clock timers wrapped around the calls listed below.

## What is measured

- **Physics** is the env's `step_simulation`, including copying the state back for Newton and Genesis.
  **Rendering** is both `render_camera` calls. **Total** is all of `env.step`, so it also contains
  observation building. Startup, reset and video encoding are excluded.
- Each pair was run once, in a fresh process, one process at a time, with a pause before it (20 s, 60 s
  before Isaac Sim) and no warm-up run. The first 30 of 300 steps are dropped. Each time is the median
  over the remaining 270 steps of that one run; the means quoted beside two of them are the mean of the same
  270 steps.
- **Peak VRAM** is the highest device-wide use reported by `nvidia-smi` during the run (0 MiB before the
  run). It includes CUDA and graphics contexts.

## Limits

- One laptop on Windows, one robot, one cube, one environment. Nothing here says how the simulators
  scale to many parallel environments, which is what the GPU simulators are built for.
- The arm is idle (`constant` policy). Contact-rich motion can cost more.
- All four simulators take the same 20 substeps of 1/600 s per control step, but they do not do the same work:
  the solvers, contact models and renderers differ (path tracing, ray tracing, rasterization), so the
  times compare what each simulator costs in this project, not the cost of an identical computation.
- Isaac Sim's physics cost is mostly a fixed overhead of about 5.7 ms per `SimulationManager.step()` call, so
  it grows with the number of substeps and not with the size of the timestep: about 13 ms for 2 substeps (60 Hz)
  and 116 ms for 20 (600 Hz) with the two cameras rendering. Without cameras the same 20 calls take about 68 ms.
- This table is the SO-101; nothing in it is a ViperX 300 S number. The ViperX 300 S's agreement is measured below.
- The Isaac Sim row has the SO-101's importer base collider and PhysX's default solver counts. Dropping the collider
  where the MJCF has none ([DECISIONS.md](DECISIONS.md), D) did not change the cost of physics at 1/600 s without
  cameras measurably: 72.8 ms with it and 66.9 and 72.4 ms without it in two sessions, a spread between sessions
  (6 ms) larger than the difference.

## Agreement between the engines

The SO-101 on each engine against MuJoCo, from `scripts/agreement_report.py` ([README](../README.md#agreement-between-the-engines)),
condition "matched by model" ([DECISIONS.md](DECISIONS.md), J): every engine at 1/600 s with 20 substeps per 30 Hz control step
(a control period of exactly 1/30 s); Isaac Sim with PhysX on the CPU, the MJCF joint model, no collider on the base and PhysX's
default solver counts. No camera is rendered, so these are not the table above. Isaac Sim and MuJoCo: commit 0d3d684 (working
tree with uncommitted changes that do not touch their physics), 2026-12-22. **The Newton and Genesis columns are from the
earlier measurement of 2026-12-21 (commit 362d021, working tree modified)**, not rerun: their code has not changed since.

| Level | MuJoCo | Newton (earlier measurement) | Genesis (earlier measurement) | Isaac Sim |
| --- | ---: | ---: | ---: | ---: |
| Model: base pose difference (um, urad) | reference | 0, 0 | 0, 0 | 0.064, 0.864 |
| Free motion: pooled RMS against MuJoCo (mrad) | reference | 0.175 | 0.090 | 0.361 |
| First observation: largest distance from HOME (mrad) | 0.000 | 0.000 | 0.000 | 0.532 |
| Resting cube: dz against MuJoCo, mean of seeds 900-902 (mm) | reference | +0.0178 | +0.0907 | +0.1256 |
| Held cube: largest creep in 30 s, seeds 0-2 (mm) | 0.008 | 0.726 | 0.221 | 0.0001 |

Isaac Sim's difference between its two runs of each probe is 0 at every level (the runs are bit-identical); the other
engines' repeats are in the report (at most 0.04 mm in the held-cube creep of Newton).

- **Model**: the engine's forward kinematics, masses, joint limits, gains and camera poses read from the running model against
  MuJoCo's; the base pose is the one that shows whether the robot stands where it was authored.
- **Free motion**: one long all-joint trajectory without contact; the pooled RMS of the joint difference against MuJoCo from the
  125th sample on (the first 4.2 s hold the move from HOME to the base pose).
- **First observation**: how far the arm is from HOME in the first observation after `reset()`, which shows whether an episode
  starts from rest.
- **Resting cube**: where a cube resting on the table for 10 s ends, against MuJoCo; the height difference is the contact's
  penetration, which each engine settles differently.
- **Held cube**: how far the cube creeps in the gripper over 30 s of holding after a scripted lift; it should not creep.

Not covered: sliding contact (a pushed cube), the task outcome and the rendered image. In the same runs Isaac Sim lifts the
cube 54, 61 and 50 steps earlier than MuJoCo on seeds 0-2, mostly because its observations carry no `ee_pose`
([DECISIONS.md](DECISIONS.md), D), so `lifted_at` is not a comparison between engines.

The ViperX 300 S on MuJoCo and Isaac Sim, the same report and condition ("matched by model"), every engine at 1/600 s with 20 substeps
per 30 Hz control step; Isaac Sim with PhysX on the CPU, the MJCF joint model, PhysX's default solver counts and no contact between
the base and the table or the floor ([DECISIONS.md](DECISIONS.md), D). Commit a9c33f2 (working tree with uncommitted changes), 2026-12-22.
Newton and Genesis were not measured for this robot.

| Level | MuJoCo | Newton | Genesis | Isaac Sim |
| --- | ---: | ---: | ---: | ---: |
| Model: base pose difference (um, urad) | reference | not measured | not measured | 0.015, 0.060 |
| Free motion: pooled RMS against MuJoCo (mrad) | reference | not measured | not measured | 4.196 |
| First observation: largest distance from HOME (mrad) | 0.000 | not measured | not measured | 0.000 |
| Resting cube: dz against MuJoCo, mean of seeds 900-902 (mm) | reference | not measured | not measured | +0.2302 |
| Held cube: largest creep in 30 s, seeds 0-2 (mm) | 0.380 | not measured | not measured | 0.020 |

Isaac Sim's difference between its two runs of each probe is 0 at every level. The levels mean what they do for the SO-101 above. The
free-motion gap is larger than the SO-101's and sits mostly in one joint (the elbow: 10.27 mrad RMS, 19.28 mrad at most); its cause
is not known. Isaac Sim lifts the cube 41 or 42 steps earlier than MuJoCo (step 89 against 130 or 131) on seeds 0-2, so `lifted_at`
is not a comparison between engines ([DECISIONS.md](DECISIONS.md), D).

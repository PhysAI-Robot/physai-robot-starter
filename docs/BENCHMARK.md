# Simulator benchmark

The same SO-101 episode on each of the four simulators, each drawing its cameras with its own
renderer. Times are milliseconds per control step, with two 320x240 cameras (front and wrist)
rendered every step. Lower is better. **Each row is a single run** (one process per simulator, 300 steps, the
first 30 dropped), so differences of a few percent between rows are inside the run-to-run spread.

| Simulator | Physics device | Renderer and device | Physics substeps per control step | Physics (ms) | Rendering (ms) | Total `env.step` (ms) | Peak VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MuJoCo 4.1.0 | CPU | MuJoCo OpenGL, RTX 3060 | 20 | 0.71 | 3.1 | 4.1 | 121 |
| Isaac Sim 6.3.0.0 | CPU (PhysX) | RTX real-time path tracing, RTX 3060 | 20 | 44.9 (mean 47.2) | 158.8 (mean 160.3) | 205.9 | 1487 |
| Newton 1.9.0 | GPU (CUDA) | Newton camera sensor (ray tracer, CUDA), RTX 3060 | 20 | 16.5 | 5.1 | 21.9 | 301 |
| Genesis World 1.7.0 | GPU (CUDA) | Genesis rasterizer (OpenGL), RTX 3060 | 20 | 40.5 (mean 51.7) | 20.3 | 61.4 | 486 |

All four simulators step physics at 600 Hz (1/600 s), so 20 substeps make one 33.3 ms control step (30 Hz, exactly).

- Isaac Sim renders this scene more slowly on 6.3.0.0 than it did on 6.2.0.0 (159 and 173 ms in two runs, against
  114 ms), while its physics is faster (45 and 43 ms, against 116 ms). The cause of the slower rendering is not known,
  and the images of the two releases were not compared. The 95th percentile of its rendering time is 196 ms in the run
  in the table and 188 ms in the second.
- Genesis' physics time has a slow subset of steps: the median is 40.5 ms, the mean 51.7 ms and the 95th
  percentile 73 ms. The median is the typical step; the mean includes the slow ones.
- A second run of Newton and of Genesis was within 1% of the total in the table, a second run of Isaac Sim within 5%
  (216 ms).

## Setup

- **Hardware:** Intel Core i7-10750H, 16 GB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), Windows 11 build 26300, NVIDIA driver 617.42
- **Date:** 2026-12-22 (MuJoCo, Isaac Sim, Genesis World) and 2026-12-23 (Newton).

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
- Each row is one run in a fresh process, one process at a time, with a pause before it (60 s before
  Isaac Sim) and no warm-up run. The first 30 of 300 steps are dropped. Each time is the median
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
- Without cameras Isaac Sim's physics takes about 47 ms per control step on the SO-101 and 49 ms on the ViperX 300 S (the
  agreement tables below). How that splits between a cost per `SimulationManager.step()` call and the solve was not measured
  on 6.3.0.0.
- This table is the SO-101; nothing in it is a ViperX 300 S number. The ViperX 300 S's agreement is measured below.

## Agreement between the engines

The SO-101 on each engine against MuJoCo, from `scripts/agreement_report.py` ([README](../README.md#agreement-between-the-engines)),
condition "matched by model" ([DECISIONS.md](DECISIONS.md), J): every engine at 1/600 s with 20 substeps per 30 Hz control step
(a control period of exactly 1/30 s); Isaac Sim with PhysX on the CPU, the MJCF joint model, no collider on the base and PhysX's
default solver counts; Newton with the friction options of the robot's MuJoCo model. No camera is rendered, so these are not the
table above. MuJoCo 4.1.0, Isaac Sim 6.3.0.0, Newton 1.9.0 and Genesis World 1.7.0, measured 2026-12-23.

| Level | MuJoCo | Newton | Genesis | Isaac Sim |
| --- | ---: | ---: | ---: | ---: |
| Model: base pose difference (um, urad) | reference | 0, 0 | 0, 0 | 0.004, 0 |
| Free motion: pooled RMS against MuJoCo (mrad) | reference | 0.172 | 0.090 | 0.342 |
| First observation: largest distance from HOME (mrad) | 0.000 | 0.000 | 0.000 | 0.533 |
| Resting cube: dz against MuJoCo, mean of seeds 900-902 (mm) | reference | 0.000 | +0.0909 | +0.1256 |
| Held cube: largest creep in 30 s, seeds 0-2 (mm) | 0.006 | 0.004 | 0.009 | < 0.0001 |
| Cost: physics per control step, no camera (ms) | 0.61 | 14.6 | 37.2 | 46.6 |

The two runs of each probe agree on every engine (the largest difference is 0.005 mm, in a held cube's lowest height).

- **Model**: the engine's forward kinematics, masses, joint limits, gains and camera poses read from the running model against
  MuJoCo's; the base pose is the one that shows whether the robot stands where it was authored.
- **Free motion**: one long all-joint trajectory without contact; the pooled RMS of the joint difference against MuJoCo from the
  125th sample on (the first 4.2 s hold the move from HOME to the base pose).
- **First observation**: how far the arm is from HOME in the first observation after `reset()`, which shows whether an episode
  starts from rest.
- **Resting cube**: where a cube resting on the table for 10 s ends, against MuJoCo; the height difference is the contact's
  penetration, which each engine settles differently.
- **Held cube**: how far the cube creeps in the gripper over 30 s of holding after a scripted lift; it should not creep.

Not covered by the report: sliding contact (a pushed cube), the rendered image and the task outcome ([below](#pick-and-place-on-unused-seeds)). In the same runs, on seeds 0-2, Newton
lifts the cube at the same step as MuJoCo (steps 194, 208 and 189), Genesis at most 1 step earlier and Isaac Sim 3 steps
earlier. The scripted pick keeps the jaws off the cube ([DECISIONS.md](DECISIONS.md), J), so these rows do not show how the
engines differ when a jaw lands on it (D).

The ViperX 300 S on MuJoCo, Newton and Isaac Sim, the same report and condition ("matched by model"), every engine at 1/600 s with
20 substeps per 30 Hz control step; Newton with the friction options of the robot's MuJoCo model; Isaac Sim with PhysX on the CPU,
the MJCF joint model, PhysX's default solver counts and no contact between the base and the table or the floor
([DECISIONS.md](DECISIONS.md), D). Genesis was not measured for this robot.

| Level | MuJoCo | Newton | Genesis | Isaac Sim |
| --- | ---: | ---: | ---: | ---: |
| Model: base pose difference (um, urad) | reference | 0, 0 | not measured | 0.004, 0 |
| Free motion: pooled RMS against MuJoCo (mrad) | reference | 0.008 | not measured | 4.194 |
| First observation: largest distance from HOME (mrad) | 0.000 | 0.000 | not measured | 0.000 |
| Resting cube: dz against MuJoCo, mean of seeds 900-902 (mm) | reference | +0.0001 | not measured | +0.2302 |
| Held cube: largest creep in 30 s, seeds 0-2 (mm) | 0.002 | 0.140 | not measured | 0.021 |
| Cost: physics per control step, no camera (ms) | 0.52 | 13.4 | not measured | 49.3 |

The levels mean what they do for the SO-101 above. Isaac Sim's free-motion gap is larger than the SO-101's and sits mostly in one
joint (the elbow: 10.27 mrad RMS, 19.27 mrad at most); its cause is not known. Newton lifts the cube at the same step as MuJoCo
(step 130 or 131) and Isaac Sim 5 or 6 steps earlier (step 125), on seeds 0-2. MuJoCo's held-cube creep on this arm was
0.380 mm on MuJoCo 3.12.0 and is 0.002 mm on 4.1.0; the cause of the
change is not known.

## Pick and place on unused seeds

The SO-101's scripted pick and place (`demo` policy, `so101_single_cube_fixed_place`) on test seeds 10000-10099, which chose
no setting: 100 episodes per engine, one run each, with the repository's default settings (matched to MuJoCo's, not the engines'
own defaults), no camera rendered, measured 2026-12-24 on the engine versions above. Each episode is read after the whole plan
and 1 s of rest, by the task's success rule ([DECISIONS.md](DECISIONS.md), J).

| SO-101 | MuJoCo | Newton | Genesis | Isaac Sim |
| --- | ---: | ---: | ---: | ---: |
| Placed | 100/100 | 100/100 | 100/100 | 100/100 |
| Distance to the pad's centre, median / largest (mm) | 0.32 / 1.62 | 0.99 / 1.67 | 0.13 / 0.74 | 2.49 / 6.54 |
| Tilt, largest (degrees) | 0.00 | 0.00 | 0.02 | 0.00 |
| Final position against MuJoCo, same seed, median / largest (mm) | reference | 0.85 / 1.21 | 0.37 / 1.21 | 2.29 / 6.82 |

After the release the arm moves 5 mm away from its fixed jaw and then rises. This step was added after a first run on the same
test seeds, and its size was chosen on seeds 900-999. From the release to the end of the episode the cube then moves at most
0.004 mm on MuJoCo, Newton and Genesis (0.51 mm without the step). On Isaac Sim it still moves more than 1 mm on 7 seeds
(7.5 mm at most), about as far as without the step; the cause is not known.

This is the scripted pick on one robot and one fixed target; it says nothing about a learned policy or a camera image. Results
with each engine's own default settings are not measured.

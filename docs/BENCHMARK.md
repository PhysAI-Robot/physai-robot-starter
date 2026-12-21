# Simulator benchmark

The same SO-101 episode on each of the four simulators, each drawing its cameras with its own
renderer. Times are milliseconds per control step, with two 320x240 cameras (front and wrist)
rendered every step. Lower is better. **Each row is a single run** (one process per simulator, 300 steps, the
first 30 dropped), not the median of several as in earlier versions of this file, so differences of a few percent
between rows or between versions are inside the run-to-run spread.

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

- **Hardware:** Razer Blade 15 laptop (the machine reports "Blade 15 Base Model (Early 2021)") with a Full HD
  144 Hz display, Intel Core i7-10750H, 16 GB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), on AC power.
- **Software:** Windows 11 Home (build 26300), NVIDIA driver 617.42, Python 3.12.9, Warp 1.18.0 (Isaac Sim's
  process loads its own Warp 1.17.0), mujoco-warp 3.12.0, PyTorch 2.11.0 (CUDA 12.8), and the simulator versions
  in the table.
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
  it grows with the number of substeps and not with the size of the timestep: about 13 ms for 2 substeps (60 Hz,
  measured earlier with three runs) and 116 ms for 20 (600 Hz) with the two cameras rendering. Without cameras the
  same 20 calls take about 68 ms.
- **The ViperX 300 S on Isaac Sim runs at 60 Hz, not at the shared timestep, so it is not comparable with this
  table**, and nothing in this table is a ViperX 300 S number. With PhysX's default articulation solver its waist
  settles off the command by an offset that grows as 1/dt^2 (0.0013 rad at 60 Hz, 0.12 rad at 600 Hz); with the
  solver settings now in use (4 position and 0 velocity iterations) the offset is gone, but its held-cube test still
  fails at 600 Hz on one seed, and the cause is not found ([DECISIONS.md](DECISIONS.md), D). The ViperX 300 S on the
  other three simulators uses the shared 1/600 s.
- How closely the engines agree on the physics (not what a step costs) is a different measurement:
  `scripts/agreement_report.py` ([DECISIONS.md](DECISIONS.md), J), which also records the cost of a physics step
  in the same runs that measure free motion.
- Isaac Sim's joints carry the armature, joint friction and passive damping of the MJCF (neither importer applies
  them); this is on by default (`IsaacEnvConfig.apply_mjcf_joint_model`) and was on for the Isaac Sim row. It did
  not change the cost (98.0 ms of physics against 99.5 ms in the earlier table, both at the old 17 substeps, one run
  against three), and it can be switched off to run the engine default. The Isaac Sim row was taken before the
  articulation solver settings above (4 position and 0 velocity iterations, which the SO-101 ran then and the ViperX 300 S runs; the SO-101 now runs PhysX's defaults again, as in the row); a second run with them
  gave 114.8 ms of physics, 114.1 ms of rendering and 231.3 ms in total (116.3 / 113.8 / 232.3 in the table), so
  the row is unchanged.
- Isaac Sim's SO-101 has no collider on the base, as in the MJCF (`IsaacEnvConfig.apply_mjcf_collision`, on by default;
  [DECISIONS.md](DECISIONS.md), D). The cost of physics per control step at 1/600 s without cameras, from the same probe of the agreement report,
  was 72.8 ms with it and 66.9 and 72.4 ms without it in two sessions: the spread between sessions (6 ms) is larger than
  the difference, so no change in cost is claimed or ruled out.

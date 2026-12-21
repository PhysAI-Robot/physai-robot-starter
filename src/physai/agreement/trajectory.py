"""The free-motion trajectory: one fixed joint-space motion every engine is driven with.

It starts at the robot's reset pose (HOME), moves to a base pose, then moves each arm joint alone
and all of them together around that pose, in ramps and sines of two sizes and two speeds, and ends
with a step of every joint. All targets are a function of simulated time (node k is the target at
k/30 s; ramps and sines interpolate between nodes, steps hold), so an engine whose control period is
not 1/30 s still follows the same motion. The motion never touches the table, the cube or the floor
when the base pose is chosen so that it clears them (a test checks that on MuJoCo). No engine
is read; nothing here depends on a simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

NODE_HZ = 30.0
AMPLITUDES = (0.10, 0.25)  # rad, small and large excursion of every arm joint
STEP = 0.3  # rad, the step of every joint
GRIPPER_STEP = STEP / 1.91986  # of the gripper command's 0..1 range, closing from open
RAMP_STEPS = {"fast": 10, "slow": 40}  # nodes up (and the same back)
SINE_PERIOD = {"fast": 20, "slow": 80}  # nodes per period, two periods
HOLD_BEFORE_MOVE, MOVE_STEPS, HOLD_AT_BASE = 20, 60, 40
QUICK_SEGMENTS = (
    "all_sine_a1_fast",
)  # the quick trajectory: the move, this one, and the steps


@dataclass(frozen=True)
class Segment:
    name: str
    kind: str  # hold, ramp, sine or step
    joint: int  # arm joint index, the gripper is len(arm); -1 for all arm joints
    start: int  # first node
    length: int


@dataclass(frozen=True)
class Trajectory:
    targets: np.ndarray  # nodes x (arm joints + gripper command 0..1)
    segments: tuple[Segment, ...]

    def step_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "step"]

    def at(self, k: int, control_dt: float) -> np.ndarray:
        """The target for control step `k`, whose period is `control_dt`: a function of time."""
        x = k * control_dt * NODE_HZ + 1e-6
        i = min(int(np.floor(x)), len(self.targets) - 1)
        if i >= len(self.targets) - 1 or self._is_step[i]:
            return self.targets[i]
        w = x - i
        return (1 - w) * self.targets[i] + w * self.targets[i + 1]

    def steps_for(self, control_dt: float) -> int:
        return int(np.ceil((len(self.targets) - 1) / NODE_HZ / control_dt - 1e-9))

    @cached_property
    def _is_step(self) -> np.ndarray:
        flags = np.zeros(len(self.targets), bool)
        for s in self.step_segments():
            flags[s.start : s.start + s.length] = True
        return flags


def _ramp(a: float, d: int) -> np.ndarray:
    up = np.linspace(0, 1, d + 1)[1:]
    return (
        np.concatenate([np.zeros(10), up, np.ones(20), up[::-1][1:], [0], np.zeros(20)])
        * a
    )


def _sine(a: float, p: int) -> np.ndarray:
    k = np.arange(2 * p)
    return np.concatenate([np.zeros(10), np.sin(2 * np.pi * k / p), np.zeros(20)]) * a


def build(home: np.ndarray, base: np.ndarray, *, quick: bool = False) -> Trajectory:
    """The trajectory from `home` through `base` (arm joint angles, rad). `quick` keeps the move,
    one all-joint sine and the steps."""
    home, base = np.asarray(home, float), np.asarray(base, float)
    n = len(home)
    smooth = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, MOVE_STEPS + 1))[1:]
    pre = np.vstack(
        [
            np.tile(home, (HOLD_BEFORE_MOVE, 1)),
            home + smooth[:, None] * (base - home),
            np.tile(base, (HOLD_AT_BASE, 1)),
        ]
    )
    rows, grip, segs = [pre], [np.ones(len(pre))], []
    cursor = len(pre)
    segs.append(Segment("hold", "hold", -1, 0, cursor))

    def add(name, kind, joint, q, g):
        nonlocal cursor
        rows.append(q)
        grip.append(g)
        segs.append(Segment(name, kind, joint, cursor, len(q)))
        cursor += len(q)

    def excursion(profile, amps):
        q = np.tile(base, (len(profile), 1))
        q += profile[:, None] * (np.asarray(amps) / max(amps))[None, :]
        return q

    def motions(label, joint, amps, amp_index):
        for speed in ("fast", "slow"):
            for kind, shape in (
                ("ramp", _ramp(max(amps), RAMP_STEPS[speed])),
                ("sine", _sine(max(amps), SINE_PERIOD[speed])),
            ):
                name = f"{label}_{kind}_a{amp_index}_{speed}"
                if quick and name not in QUICK_SEGMENTS:
                    continue
                add(name, kind, joint, excursion(shape, amps), np.ones(len(shape)))

    for joint in range(n):
        for i, amp in enumerate(AMPLITUDES):
            amps = np.zeros(n)
            amps[joint] = amp
            motions(f"joint{joint}", joint, amps, i)
    for i, amp in enumerate(AMPLITUDES):
        motions("all", -1, np.full(n, amp), i)
    prof = np.concatenate([np.zeros(20), np.full(60, STEP), np.zeros(40)])
    for joint in range(n + 1):
        q, g = np.tile(base, (len(prof), 1)), np.ones(len(prof))
        if joint < n:
            q[:, joint] += prof
        else:
            g = 1.0 - prof / STEP * GRIPPER_STEP
        add(f"joint{joint}_step", "step", joint, q, g)
    return Trajectory(
        np.column_stack([np.vstack(rows), np.concatenate(grip)]), tuple(segs)
    )

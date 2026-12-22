"""From the stored runs to the report: per condition and per level, each engine against MuJoCo.

A run is a `Cell`: one engine, condition, probe and repeat, with the settings it ran under, its
result and, for free motion, its samples. `build_report` pairs each engine's first run with
MuJoCo's, puts the engine's own second run beside every gap as the noise to read it against,
flags pairs that do not share a timestep, and `render_markdown` writes the tables. No simulator is imported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import numerics
from .conditions import CALIBRATED_RECORDS, CONDITIONS, NOT_REPRODUCIBLE, meaning
from .probes import NOT_COVERED

ENGINES = ("mujoco", "newton", "genesis", "isaac")
REFERENCE = "mujoco"
LEVELS = (
    "model",
    "free_motion",
    "first_observation",
    "resting_cube",
    "held_cube",
    "cost",
)
LEVEL_TITLES = {
    "model": "Model: kinematics, masses, limits, gains, cameras",
    "free_motion": "Free motion: a joint trajectory without contact",
    "first_observation": "First observation after reset",
    "resting_cube": "Resting contact: a cube on the table for 10 s",
    "held_cube": "Held cube: lift and hold",
    "cost": "Cost: physics time per control step",
}
SCHEMA = 1


@dataclass
class Cell:
    """One stored run."""

    meta: dict
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def result(self) -> dict:
        return self.meta["result"]

    @property
    def settings(self) -> dict:
        return self.meta["settings"]


def cell_stem(robot: str, condition: str, engine: str, probe: str, repeat: int) -> str:
    return f"{robot}__{condition}__{engine}__{probe}__r{repeat}"


def write_cell(directory: Path, meta: dict, arrays: dict[str, np.ndarray]) -> Path:
    """Store a run: its JSON and, beside it, its samples."""
    c = meta["cell"]
    stem = cell_stem(c["robot"], c["condition"], c["engine"], c["probe"], c["repeat"])
    directory.mkdir(parents=True, exist_ok=True)
    if arrays:
        np.savez_compressed(directory / f"{stem}.npz", **arrays)
    path = directory / f"{stem}.json"
    path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


def read_cell(
    directory: Path, robot: str, condition: str, engine: str, probe: str, repeat: int
) -> Cell | None:
    stem = cell_stem(robot, condition, engine, probe, repeat)
    path = directory / f"{stem}.json"
    if not path.exists():
        return None
    arrays: dict[str, np.ndarray] = {}
    if (directory / f"{stem}.npz").exists():
        with np.load(directory / f"{stem}.npz") as data:
            arrays = {k: data[k] for k in data.files}
    return Cell(json.loads(path.read_text(encoding="utf-8")), arrays)


# --- the numbers of each level -------------------------------------------------------------------


def _scale(unit: str) -> tuple[float, str]:
    return (1e3, "mrad") if unit == "rad" else (1e3, "mm")


def _pooled_columns(cell: Cell) -> list[int]:
    return [j for j, u in enumerate(cell.result["joint_units"]) if u == "rad"]


def _free_motion_gap(ref: Cell, cell: Cell) -> dict:
    return numerics.joint_gap(
        ref.arrays["t"],
        ref.arrays["pos"],
        cell.arrays["t"],
        cell.arrays["pos"],
        _pooled_columns(ref),
    )


def _model_numbers(cell: Cell) -> dict:
    return {
        k: v
        for k, v in cell.result.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _largest_change(a: dict, b: dict) -> float | None:
    """The largest absolute change between two flat dicts of numbers, `None` when nothing is shared."""
    keys = [
        k
        for k in a
        if k in b
        and isinstance(a[k], (int, float))
        and "_compared" not in k
        and k != "fk_poses"
    ]
    return max((abs(a[k] - b[k]) for k in keys), default=None)


def _resting_gap(ref: Cell, cell: Cell) -> dict:
    per_seed = {}
    for seed, xyz in cell.result["cube_xyz_m"].items():
        per_seed[seed] = [
            (a - b) * 1e3 for a, b in zip(xyz, ref.result["cube_xyz_m"][seed])
        ]
    return per_seed


def _held_summary(cell: Cell) -> dict:
    seeds = cell.result["per_seed"]
    return {
        "lifted_at": {s: v.get("lifted_at_step") for s, v in seeds.items()},
        "creep_mm": {s: v.get("creep_mm") for s, v in seeds.items()},
        "lowest_mm": {s: v.get("lowest_cube_height_mm") for s, v in seeds.items()},
    }


def _entry(
    cells: dict[str, list[Cell]], engine: str
) -> tuple[Cell, Cell | None] | None:
    runs = cells.get(engine, [])
    return (runs[0], runs[1] if len(runs) > 1 else None) if runs else None


def _flags(cell: Cell, ref: Cell) -> list[str]:
    return [] if cell is ref else numerics.pair_flags(cell.settings, ref.settings)


def level_numbers(level: str, probe_cells: dict[str, list[Cell]]) -> dict[str, dict]:
    """The per-engine numbers of one level of one condition: each engine's run against MuJoCo's, and the
    engine's own repeat. `probe_cells` maps an engine to its runs of the level's probe, in repeat order."""
    ref_runs = probe_cells.get(REFERENCE)
    out: dict[str, dict] = {}
    for engine in ENGINES:
        entry = _entry(probe_cells, engine)
        if entry is None or not ref_runs:
            continue
        cell, again = entry
        ref = ref_runs[0]
        row: dict[str, Any] = {
            "settings": cell.settings,
            "reference": engine == REFERENCE,
            "flags": _flags(cell, ref),
            "repeats": 1 + (again is not None),
        }
        if level == "model":
            row["numbers"] = _model_numbers(cell)
            row["repeat_largest_change"] = (
                _largest_change(cell.result, again.result) if again else None
            )
        elif level == "free_motion":
            gap = _free_motion_gap(ref, cell)
            row["gap"] = gap
            row["repeat"] = _free_motion_gap(cell, again) if again else None
            row["joint_units"] = cell.result["joint_units"]
            row["overshoot"] = [o["overshoot"] for o in cell.result["step_overshoot"]]
            row["reference_overshoot"] = [
                o["overshoot"] for o in ref.result["step_overshoot"]
            ]
            row["repeat_overshoot"] = (
                [o["overshoot"] for o in again.result["step_overshoot"]]
                if again
                else None
            )
            row["step_sizes"] = cell.result["step_sizes"]
        elif level == "first_observation":
            row["largest_mrad"] = cell.result["largest_mrad"]
            row["first_reset_mrad"] = cell.result["first_reset_mrad"]
            row["per_reset_mrad"] = cell.result["max_distance_from_home_mrad_per_reset"]
            row["reference_largest_mrad"] = ref.result["largest_mrad"]
            row["repeat_largest_mrad"] = again.result["largest_mrad"] if again else None
        elif level == "resting_cube":
            row["difference_mm"] = _resting_gap(ref, cell)
            row["repeat_difference_mm"] = _resting_gap(cell, again) if again else None
        elif level == "held_cube":
            row["held"] = _held_summary(cell)
            row["reference_held"] = _held_summary(ref)
            row["repeat_held"] = _held_summary(again) if again else None
        elif level == "cost":
            ms = cell.result["physics_ms_median"]
            row["physics_ms"] = ms
            row["reference_physics_ms"] = ref.result["physics_ms_median"]
            row["repeat_physics_ms"] = (
                again.result["physics_ms_median"] if again else None
            )
        out[engine] = row
    return out


def build_report(
    cells: dict[tuple[str, str, str], list[Cell]],
    *,
    robot: str,
    quick: bool,
    meta: dict,
) -> dict:
    """`cells` maps (condition, engine, probe) to the runs in repeat order."""
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "robot": robot,
        "quick": quick,
        **meta,
        "not_covered": list(NOT_COVERED),
        "not_reproducible_engine_defaults": list(NOT_REPRODUCIBLE),
        "conditions": {},
    }
    for name, condition in CONDITIONS.items():
        entry: dict[str, Any] = {
            "title": condition.title,
            "what": condition.what,
            "ran": False,
            "levels": {},
        }
        if not condition.runnable:
            entry["calibrated_records"] = list(CALIBRATED_RECORDS)
        for level in LEVELS:
            probe = "free_motion" if level == "cost" else level
            by_engine = {
                e: cells[(name, e, probe)]
                for e in ENGINES
                if cells.get((name, e, probe))
            }
            numbers = level_numbers(level, by_engine)
            if numbers:
                entry["levels"][level] = numbers
                entry["ran"] = True
        entry["engines"] = {}
        for (c, e, _), runs in cells.items():
            if c == name and runs:
                entry["engines"].setdefault(
                    e,
                    {"settings": runs[0].settings, "meaning": meaning(name, e, robot)},
                )
        report["conditions"][name] = entry
    return report


# --- the Markdown -------------------------------------------------------------------------------


def table(headers: list[str], rows: list[list[Any]]) -> str:
    """A GitHub Markdown table; every cell is turned into text."""
    text = [[str(c) for c in row] for row in rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in text]
    return "\n".join(lines)


def _g(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _engine_label(row: dict) -> str:
    s = row["settings"]
    return f"{s['engine']} ({numerics.timestep_text(s['timestep_s'])} x {s['substeps_per_control_step']})"


def _flag_text(row: dict) -> str:
    return "; ".join(row["flags"]) if row["flags"] else ""


def _mark(row: dict, text: str) -> str:
    return text + (" (!)" if row["flags"] else "")


def level_tables(level: str, rows: dict[str, dict]) -> str:
    """The Markdown tables of one level."""
    engines = [e for e in ENGINES if e in rows]
    if level == "model":
        keys = [
            ("fk_position_max_m", "FK position (um)", 1e6),
            ("fk_rotation_max_rad", "FK rotation (urad)", 1e6),
            ("base_position_max_m", "base position (um)", 1e6),
            ("base_rotation_max_rad", "base rotation (urad)", 1e6),
            ("mass_max_abs_kg", "mass (g)", 1e3),
            ("inertia_max_relative", "inertia (relative)", 1.0),
            ("joint_limits_max_abs", "limits (urad or um)", 1e6),
            ("drive_stiffness_max_relative", "drive stiffness (relative)", 1.0),
            ("velocity_damping_max_abs", "velocity damping (N m s/rad)", 1.0),
            ("armature_max_abs", "armature (kg m^2)", 1.0),
            ("joint_friction_max_abs", "joint friction (N m)", 1.0),
            ("camera_position_max_m", "camera position (um)", 1e6),
            ("camera_rotation_max_rad", "camera rotation (urad)", 1e6),
        ]
        body = []
        for e in engines:
            r = rows[e]
            n = r["numbers"]
            cells = [
                "n/a" if n.get(k) is None else f"{n[k] * s:.4g}" for k, _, s in keys
            ]
            body.append(
                [_engine_label(r)]
                + cells
                + [
                    _g(r["repeat_largest_change"], 6)
                    if r["repeat_largest_change"] is not None
                    else "n/a",
                    _flag_text(r),
                ]
            )
        return (
            table(
                ["engine"]
                + [h for _, h, _ in keys]
                + ["repeat (largest change)", "flags"],
                body,
            )
            + "\n\nLargest difference from MuJoCo's model over the bodies, joints and poses compared; the MuJoCo row compares its model with itself."
        )
    if level == "free_motion":
        units = rows[engines[0]]["joint_units"]
        body, per_joint = [], []
        for e in engines:
            r = rows[e]
            g, rep = r["gap"], r["repeat"]
            cols = [j for j, u in enumerate(units) if u == "rad"]
            worst = int(np.argmax([g["per_joint_rms"][j] for j in cols]))
            body.append(
                [
                    _engine_label(r),
                    _mark(
                        r,
                        "reference"
                        if r["reference"]
                        else f"{g['pooled_rms'] * 1e3:.3f}",
                    ),
                    "n/a" if rep is None else f"{rep['pooled_rms'] * 1e3:.3f}",
                    f"{g['per_joint_rms'][cols[worst]] * 1e3:.3f} (joint {cols[worst]})"
                    if not r["reference"]
                    else "",
                    ""
                    if r["reference"]
                    else f"{max(g['per_joint_max'][j] for j in cols) * 1e3:.2f}",
                    _flag_text(r),
                ]
            )
            joint_cells = []
            for j, u in enumerate(units):
                s, _ = _scale(u)
                joint_cells.append(
                    ("ref" if r["reference"] else f"{g['per_joint_rms'][j] * s:.3f}")
                    + ("" if rep is None else f" ({rep['per_joint_rms'][j] * s:.3f})")
                )
            per_joint.append([_engine_label(r)] + joint_cells)
        out = table(
            [
                "engine",
                "pooled RMS (mrad)",
                "repeat (mrad)",
                "worst joint RMS (mrad)",
                "largest difference (mrad)",
                "flags",
            ],
            body,
        )
        out += "\n\nPer joint RMS against MuJoCo, the engine's own repeat in brackets (mrad; mm for a prismatic gripper):\n\n"
        out += table(
            ["engine"] + [f"joint {j} ({u})" for j, u in enumerate(units)], per_joint
        )
        over = []
        for e in engines:
            r = rows[e]
            cells = []
            for j, (value, ref_value) in enumerate(
                zip(r["overshoot"], r["reference_overshoot"])
            ):
                s, _ = _scale(units[j])
                text = f"{value * s:.1f}" + (
                    "" if r["reference"] else f" ({(value - ref_value) * s:+.1f})"
                )
                if r["repeat_overshoot"] is not None:
                    text += f" [rep {abs(value - r['repeat_overshoot'][j]) * s:.2f}]"
                cells.append(text)
            over.append([_engine_label(r)] + cells)
        out += "\n\nStep-response overshoot of each joint's own step, engine value (difference from MuJoCo) [own repeat difference] in mrad (mm for a prismatic gripper):\n\n"
        out += table(["engine"] + [f"joint {j}" for j in range(len(units))], over)
        return out
    if level == "first_observation":
        body = [
            [
                _engine_label(rows[e]),
                _mark(rows[e], f"{rows[e]['largest_mrad']:.3f}"),
                f"{rows[e]['first_reset_mrad']:.3f}",
                _g(rows[e]["repeat_largest_mrad"]),
                _flag_text(rows[e]),
            ]
            for e in engines
        ]
        return table(
            [
                "engine",
                "largest distance from HOME (mrad)",
                "first reset of the process (mrad)",
                "repeat run's largest (mrad)",
                "flags",
            ],
            body,
        )
    if level == "resting_cube":
        seeds = sorted(rows[engines[0]]["difference_mm"], key=int)
        body = []
        for e in engines:
            r = rows[e]
            cells = []
            for s in seeds:
                d = r["difference_mm"][s]
                cells.append(f"{d[0]:+.4f} {d[1]:+.4f} {d[2]:+.4f}")
            rep = r["repeat_difference_mm"]
            body.append(
                [_engine_label(r)]
                + [_mark(r, c) if i == 0 else c for i, c in enumerate(cells)]
                + [
                    "n/a"
                    if rep is None
                    else f"{max(abs(v) for d in rep.values() for v in d) * 1e3:.3f}",
                    _flag_text(r),
                ]
            )
        return table(
            ["engine"]
            + [f"seed {s}: dx dy dz (mm)" for s in seeds]
            + ["repeat (um)", "flags"],
            body,
        )
    if level == "held_cube":
        seeds = sorted(rows[engines[0]]["held"]["lifted_at"], key=int)
        body = []
        for e in engines:
            r = rows[e]
            h, ref, rep = r["held"], r["reference_held"], r["repeat_held"]
            cells = []
            for s in seeds:
                lift, creep, low = (
                    h["lifted_at"][s],
                    h["creep_mm"][s],
                    h["lowest_mm"][s],
                )
                if lift is None:
                    cells.append("never lifted")
                    continue
                text = f"lifted at {lift}, creep {creep:.4f} mm, lowest {low:.2f} mm"
                if not r["reference"] and ref["lowest_mm"].get(s) is not None:
                    text += f" (vs MuJoCo: {lift - ref['lifted_at'][s]:+d} steps, {low - ref['lowest_mm'][s]:+.2f} mm)"
                if rep and rep["creep_mm"].get(s) is not None:
                    text += f" [rep: creep {abs(creep - rep['creep_mm'][s]):.4f} mm, lowest {abs(low - rep['lowest_mm'][s]):.3f} mm]"
                cells.append(text)
            body.append(
                [_engine_label(r)]
                + [_mark(r, c) if i == 0 else c for i, c in enumerate(cells)]
                + [_flag_text(r)]
            )
        return table(["engine"] + [f"seed {s}" for s in seeds] + ["flags"], body)
    # cost
    body = [
        [
            _engine_label(rows[e]),
            _mark(rows[e], f"{rows[e]['physics_ms']:.2f}"),
            f"{rows[e]['physics_ms'] / rows[e]['reference_physics_ms']:.1f}x",
            _g(
                None
                if rows[e]["repeat_physics_ms"] is None
                else abs(rows[e]["physics_ms"] - rows[e]["repeat_physics_ms"]),
                2,
            ),
            _flag_text(rows[e]),
        ]
        for e in engines
    ]
    return table(
        [
            "engine",
            "physics ms per control step (median)",
            "against MuJoCo",
            "repeat (ms)",
            "flags",
        ],
        body,
    )


def settings_table(engines: dict[str, dict]) -> str:
    body = []
    for e in ENGINES:
        if e not in engines:
            continue
        s = engines[e]["settings"]
        body.append(
            [
                e,
                s["engine_version"],
                numerics.timestep_text(s["timestep_s"]),
                s["substeps_per_control_step"],
                f"{s['control_dt_s'] * 1e3:.3f} ms",
                s["physics_device"],
                s["render_device"],
                s["joint_model"],
                s.get("base_collision", "as the MJCF"),
                s.get("welded_contacts", "as the MJCF"),
                "; ".join(f"{k} {v}" for k, v in s["solver"].items()),
                engines[e]["meaning"],
            ]
        )
    return table(
        [
            "engine",
            "version",
            "physics timestep",
            "substeps per control step",
            "control period",
            "physics device",
            "render device",
            "joint model",
            "collision meshes",
            "welded-body contacts",
            "solver",
            "what the condition set",
        ],
        body,
    )


def summary_table(report: dict) -> str:
    """One headline number per level and engine, a column per condition."""
    names = list(CONDITIONS)
    heads = {
        "free_motion": (
            "free motion: pooled RMS against MuJoCo (mrad)",
            lambda r: None if r["reference"] else r["gap"]["pooled_rms"] * 1e3,
        ),
        "first_observation": (
            "first observation: largest distance from HOME (mrad)",
            lambda r: r["largest_mrad"],
        ),
        "resting_cube": (
            "resting cube: dz against MuJoCo, mean over seeds (mm)",
            lambda r: (
                None
                if r["reference"]
                else float(np.mean([d[2] for d in r["difference_mm"].values()]))
            ),
        ),
        "held_cube": (
            "held cube: largest creep (mm)",
            lambda r: (
                max(v for v in r["held"]["creep_mm"].values() if v is not None)
                if any(v is not None for v in r["held"]["creep_mm"].values())
                else None
            ),
        ),
        "cost": ("cost: physics ms per control step", lambda r: r["physics_ms"]),
    }
    body = []
    for level, (title, pick) in heads.items():
        for e in ENGINES:
            cells, used = [], False
            for c in names:
                row = report["conditions"][c]["levels"].get(level, {}).get(e)
                if row is None:
                    cells.append("not run")
                    continue
                value = pick(row)
                used = used or value is not None
                cells.append(
                    "reference"
                    if value is None
                    else _mark(
                        row, f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"
                    )
                )
            if used or e == REFERENCE:
                body.append([title if e == ENGINES[0] else "", e] + cells)
    return table(["level", "engine"] + [CONDITIONS[c].title for c in names], body)


def render_markdown(report: dict) -> str:
    out = [
        f"# Agreement report: {report['robot']}"
        + (" (quick run, not a full report)" if report["quick"] else ""),
        "",
    ]
    out.append(
        f"Each engine against MuJoCo, which is the reference only because the scenes were built there, not because it is the truth. "
        f"Repository version {report['repo_version']}, date {report['date']}. (!) marks a pair that does not share its "
        f"timestep or control period; its number is shown, never combined with the others."
    )
    if report["quick"]:
        out.append(
            "\nThe quick run uses a shorter free-motion trajectory (the move, one all-joint sine and the steps), one seed "
            "for the cube probes and a 5 s hold. It is a smoke test, not a measurement of the full report."
        )
    out += ["", "## Agreement at a glance", "", summary_table(report), ""]
    for cond in report["conditions"].values():
        out += [f"## {cond['title']}", "", cond["what"], ""]
        if not cond["ran"]:
            if "calibrated_records" in cond:
                out += [
                    "Not run. A calibrated run records beside every number: "
                    + ", ".join(cond["calibrated_records"])
                    + ".",
                    "",
                ]
            else:
                out += ["Not run.", ""]
            continue
        out += ["### Settings of each run", "", settings_table(cond["engines"]), ""]
        for level in LEVELS:
            if level in cond["levels"]:
                out += [
                    f"### {LEVEL_TITLES[level]}",
                    "",
                    level_tables(level, cond["levels"][level]),
                    "",
                ]
    out += ["## Not covered", ""] + [f"- {t}" for t in report["not_covered"]]
    out += ["", "## What the engine defaults can no longer reproduce", ""] + [
        f"- {t}" for t in report["not_reproducible_engine_defaults"]
    ]
    out += [
        "",
        "Free-motion gaps leave out the first 125 samples (4.2 s), which hold the move from HOME to the base pose and any start-up transient.",
        "",
    ]
    return "\n".join(out)

"""Running the probes: one run in this process, or every requested run in a process of its own.

A run is identified by (robot, condition, engine, probe, repeat). `run_cell` builds the session,
reads the engine's settings, runs the probe and stores the result. `run_requested` starts one fresh
process per missing run (an engine's first episode in a process is not like its later ones, so runs
are never batched), pausing before each as the engines need to release the GPU.
"""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from . import probes, readback, report
from .conditions import CONDITIONS, build_manifest, meaning
from .report import Cell, cell_stem, read_cell, write_cell

DEFAULT_PAUSE_SECONDS = 20.0
ISAAC_PAUSE_SECONDS = 60.0


def repo_version(root: Path) -> str:
    """`git describe --always --dirty`, or `unknown` outside a checkout."""
    try:
        return subprocess.check_output(
            ["git", "describe", "--always", "--dirty"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def robot_of(manifest: Path) -> str:
    """The robot a one-robot manifest runs."""
    from ..config import load_manifest

    return load_manifest(manifest).robots[0].robot


def run_cell(
    root: Path,
    directory: Path,
    manifest: Path,
    condition: str,
    engine: str,
    probe: str,
    repeat: int,
    *,
    quick: bool,
) -> Path:
    """Run one probe on one engine in this process and store it. Returns the JSON path."""
    from ..runtime import create_session

    started = time.perf_counter()
    robot = robot_of(manifest)
    session = create_session(build_manifest(manifest, engine, condition), render=False)
    try:
        env = session.runtime.robot.robot._environment
        result, arrays = probes.PROBES[probe](env, engine, quick=quick)
        # after the probe: Isaac's solver counts can only be read once physics is initialised, and a
        # reset before a probe would change what the first-observation probe measures
        settings = readback.engine_settings(env, engine)
        settings.update(
            robot=robot,
            condition=condition,
            condition_meaning=meaning(condition, engine, robot),
            repo_version=repo_version(root),
        )
    finally:
        session.close()
    meta = {
        "schema": report.SCHEMA,
        "cell": {
            "robot": robot,
            "condition": condition,
            "engine": engine,
            "probe": probe,
            "repeat": repeat,
            "quick": quick,
        },
        "settings": settings,
        "result": result,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "wall_seconds": time.perf_counter() - started,
    }
    return write_cell(directory, meta, arrays)


def requested_cells(
    conditions: Iterable[str],
    engines: Iterable[str],
    probe_names: Iterable[str],
    repeats: int,
) -> list[tuple[str, str, str, int]]:
    """(condition, engine, probe, repeat) of every run asked for, an engine's runs together, Isaac first
    (Isaac Sim has to start before anything loads Warp, which Newton does)."""
    order = {"isaac": 0, "newton": 1, "genesis": 2, "mujoco": 3}
    return [
        (c, e, p, r)
        for c in conditions
        if CONDITIONS[c].runnable
        for e in sorted(engines, key=order.get)
        for p in probe_names
        for r in range(1, repeats + 1)
    ]


def run_requested(
    script: Path,
    root: Path,
    directory: Path,
    manifest: Path,
    cells: list[tuple[str, str, str, int]],
    *,
    quick: bool,
    force: bool,
    pause: float,
    isaac_pause: float,
    inline: bool,
    log: Callable[[str], None] = lambda message: print(message, flush=True),
) -> list[tuple[str, str, str, int, str]]:
    """Run every requested run that is not stored yet; returns the ones that failed with a reason."""
    failures = []
    first = True
    robot = robot_of(manifest)
    for condition, engine, probe, repeat in cells:
        stem = cell_stem(robot, condition, engine, probe, repeat)
        if not force and (directory / f"{stem}.json").exists():
            log(f"skip {stem} (stored)")
            continue
        if not first and not inline:
            time.sleep(isaac_pause if engine == "isaac" else pause)
        first = False
        log(f"run  {stem}")
        started = time.perf_counter()
        try:
            if inline:
                run_cell(
                    root,
                    directory,
                    manifest,
                    condition,
                    engine,
                    probe,
                    repeat,
                    quick=quick,
                )
            else:
                done = subprocess.run(
                    [
                        sys.executable, str(script), "--manifest", str(manifest), "--out", str(directory),
                        "--run-cell", f"{condition}:{engine}:{probe}:{repeat}",
                        *(["--quick"] if quick else []),
                    ],
                    cwd=root,
                    check=False,
                )  # fmt: skip
                if done.returncode or not (directory / f"{stem}.json").exists():
                    raise RuntimeError(
                        f"the process exited with status {done.returncode}"
                    )
        # A failed run is a hole in the report, not the end of the others.
        except Exception as error:  # noqa: BLE001
            failures.append((condition, engine, probe, repeat, str(error)))
            log(f"FAILED {stem}: {error}")
        log(f"     {time.perf_counter() - started:.0f} s")
    return failures


def load_cells(
    directory: Path, robot: str, conditions, engines, probe_names, repeats: int
):
    """Every stored run asked for, as the mapping `report.build_report` takes."""
    cells: dict[tuple[str, str, str], list[Cell]] = {}
    for c in conditions:
        if not CONDITIONS[c].runnable:
            continue
        for e in engines:
            for p in probe_names:
                runs = [
                    read_cell(directory, robot, c, e, p, r)
                    for r in range(1, repeats + 1)
                ]
                runs = [r for r in runs if r is not None]
                if runs:
                    cells[(c, e, p)] = runs
    return cells


def write_report(
    directory: Path, robot: str, quick: bool, cells, root: Path
) -> tuple[Path, Path]:
    meta = {
        "repo_version": repo_version(root),
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    built = report.build_report(cells, robot=robot, quick=quick, meta=meta)
    json_path, md_path = directory / "report.json", directory / "report.md"
    json_path.write_text(json.dumps(built, indent=1, default=float), encoding="utf-8")
    md_path.write_text(report.render_markdown(built), encoding="utf-8")
    return json_path, md_path

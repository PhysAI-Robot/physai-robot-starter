"""Report how far the engines agree with MuJoCo, level by level, under named conditions.

uv run python scripts/agreement_report.py --quick --engines mujoco newton --conditions matched_by_model
uv run python scripts/agreement_report.py --out outputs/agreement/so101
uv run python scripts/agreement_report.py --manifest configs/manifests/viperx300s_single_cube_fixed_place.yaml --quick
uv run python scripts/agreement_report.py --engines isaac --probes free_motion --conditions matched_by_model --force
"""

from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
from _cli import new_parser
from _common_args import add_manifest

from physai.agreement import report, runner
from physai.agreement.conditions import CONDITIONS
from physai.agreement.probes import PROBES

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = new_parser(__doc__)
    add_manifest(parser, help="session manifest whose robot and scene the probes use")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=list(report.ENGINES),
        choices=report.ENGINES,
        help="engines to run; MuJoCo is the reference of every gap",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["engine_defaults", "matched_by_model", "calibrated"],
        choices=list(CONDITIONS),
        help="named conditions; calibrated is reserved and shows as not run",
    )
    parser.add_argument(
        "--probes",
        nargs="+",
        default=list(PROBES),
        choices=list(PROBES),
        help="probes to run (cost is read from free_motion)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="runs of each probe on each engine, whose difference is the noise a gap is read against (default: 2, 1 with --quick)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="shorter trajectory, one seed, a 5 s hold: a smoke test, not a full report",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="directory for the stored runs and the report (default: outputs/agreement/<robot>, with -quick for a quick run)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="run again what is already stored (use it with --engines and --probes to redo one probe on one engine)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="run nothing, build the report from the stored runs",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=runner.DEFAULT_PAUSE_SECONDS,
        help="seconds to wait before starting a run in a new process",
    )
    parser.add_argument(
        "--isaac-pause",
        type=float,
        default=runner.ISAAC_PAUSE_SECONDS,
        help="seconds to wait before an Isaac Sim run",
    )
    parser.add_argument(
        "--inline",
        action="store_true",
        help="run every run in this process, without pauses (for tests; engines are then not isolated)",
    )
    parser.add_argument(
        "--run-cell",
        metavar="CONDITION:ENGINE:PROBE:REPEAT",
        help="run one stored run in this process and exit (what the command starts for each run)",
    )
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    robot = runner.robot_of(manifest)
    repeats = args.repeats or (1 if args.quick else 2)
    out = args.out or ROOT / "outputs" / "agreement" / (
        robot + ("-quick" if args.quick else "")
    )
    if args.run_cell:
        condition, engine, probe, repeat = args.run_cell.split(":")
        runner.run_cell(
            ROOT, out, manifest, condition, engine, probe, int(repeat), quick=args.quick
        )
        return
    if not args.report_only:
        cells = runner.requested_cells(
            args.conditions, args.engines, args.probes, repeats
        )
        failures = runner.run_requested(
            Path(__file__).resolve(), ROOT, out, manifest, cells, quick=args.quick, force=args.force,
            pause=args.pause, isaac_pause=args.isaac_pause, inline=args.inline,
        )  # fmt: skip
        if failures:
            print(
                f"{len(failures)} run(s) failed; the report has holes where they belong"
            )
    stored = runner.load_cells(
        out, robot, args.conditions, report.ENGINES, PROBES, repeats
    )
    json_path, md_path = runner.write_report(out, robot, args.quick, stored, ROOT)
    print(f"wrote {json_path}\nwrote {md_path}")


if __name__ == "__main__":
    main()

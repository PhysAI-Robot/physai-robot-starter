"""The agreement report: how far the engines agree with MuJoCo, level by level.

`scripts/agreement_report.py` runs the probes of `probes` on each engine under the named
conditions of `conditions`, stores one JSON file (and one `.npz` of samples) per run, and `report`
turns those into per-level tables. `numerics`, `trajectory` and `report` import no simulator.
The levels, the conditions and why they are separate are in docs/DECISIONS.md, J.
"""

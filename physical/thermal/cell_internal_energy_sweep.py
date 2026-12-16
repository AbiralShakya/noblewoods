#!/usr/bin/env python3
"""Summarize per-cell internal energy across temperature from falling_energy_probe.py rows.

The probe simulates each extracted Nangate45 cell over its Liberty slew by load grid at every
temperature with the shipped tables' convention (E_fall_library and E_rise_library: VDD work from
the input edge to 90% output swing, negative work counted as zero, static leakage removed, and the
rise less the load charge supplied in the window). The record sums both arcs over the grid at each
temperature and divides by the 25 C sum. It also counts the 25 C points that meet the nominal
bound (0.05 fJ + 20% of the shipped value) for each arc.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from characterize_inverter import ENERGY_OUTPUT_FRACTION, write_json

REFERENCE_C = 25.0


def within(value, reference):
    return abs(value - reference) <= 5e-17 + 0.2 * abs(reference)


def summarize(rows):
    cells = {}
    for row in rows:
        cell = cells.setdefault(row["label"], {})
        sums = cell.setdefault(float(row["temperature"]), {"fall_internal_j": 0.0, "rise_internal_j": 0.0, "points": 0})
        sums["fall_internal_j"] += row["E_fall_library"]
        sums["rise_internal_j"] += row["E_rise_library"]
        sums["points"] += 1
    out = {}
    for label, by_t in sorted(cells.items()):
        if REFERENCE_C not in by_t:
            raise SystemExit(f"{label}: no {REFERENCE_C:g} C rows")
        points = {sums["points"] for sums in by_t.values()}
        if len(points) != 1:
            raise SystemExit(f"{label}: temperatures cover different grids")
        reference = by_t[REFERENCE_C]["fall_internal_j"] + by_t[REFERENCE_C]["rise_internal_j"]
        nominal = [row for row in rows if row["label"] == label and float(row["temperature"]) == REFERENCE_C]
        out[label] = {
            "points_per_temperature": points.pop(),
            "nominal_within_bound": {edge: sum(within(row[f"E_{edge}_library"], row[f"lib_{edge}_power"])
                                               for row in nominal) for edge in ("fall", "rise")},
            "rows": [{"temperature_c": t, **sums, "internal_j": sums["fall_internal_j"] + sums["rise_internal_j"],
                      "internal_ratio": (sums["fall_internal_j"] + sums["rise_internal_j"]) / reference}
                     for t, sums in sorted(by_t.items())],
        }
    return out


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="probe rows (JSON lines)")
    parser.add_argument("--input", action="append", required=True, metavar="FILE=SHA256",
                        help="Liberty, cell netlist and transistor models the probe ran on, with their SHA-256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if "skipped" not in row]
    write_json(args.output, {
        "source": ("Extracted Nangate45 cells simulated with ngspice at each temperature by "
                   "physical/thermal/falling_energy_probe.py, nominal supply and FreePDK45 model corner, "
                   "over each cell's full Liberty slew by load grid."),
        "measurement_boundary": (f"Sum over the grid of E_fall_library and E_rise_library: VDD work from the input "
                                 f"edge to {ENERGY_OUTPUT_FRACTION:.0%} output swing, negative work counted as zero, "
                                 "static leakage removed; the rise excludes the load charge supplied in the window. "
                                 "Internal energy excludes the C x VDD^2 energy of the output load."),
        "reference_c": REFERENCE_C,
        "inputs": [dict(zip(("file", "sha256"), item.split("=", 1))) for item in args.input],
        "cells": summarize(rows),
    })


if __name__ == "__main__":
    sys.exit(main())

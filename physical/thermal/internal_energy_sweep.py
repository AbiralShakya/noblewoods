#!/usr/bin/env python3
"""Summarize the inverter internal-energy temperature sweep for the evaluator.

Each corner directory holds one `corner-TC.json` hash record and its Liberty, as written by
`characterize_inverter.py --temperature T`. The record sums the rise_power and fall_power
internal-energy tables of the cell over its full input-slew by output-load grid at every corner.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from characterize_inverter import CELL, write_json
from validate_liberty import sha256, tables

FIELDS = ("rise_power", "fall_power")


def summed_internal_energy(path):
    from liberty.parser import parse_liberty

    library = parse_liberty(path.read_text())
    sums = dict.fromkeys(FIELDS, 0.0)
    points = dict.fromkeys(FIELDS, 0)
    for (cell, _, _, field, _), _, values in tables(library):
        if cell == CELL and field in sums:
            sums[field] += sum(values.values())
            points[field] += len(values)
    if not all(points.values()):
        raise SystemExit(f"{path.name}: no {CELL} internal-energy tables")
    return sums, points


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--corners", type=Path, nargs="+", required=True)
    parser.add_argument("--nominal", type=Path, required=True,
                        help="the qualified nominal record (data/openroad/nangate45_inverter_nominal.json)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    nominal = json.loads(args.nominal.read_text())
    rows = []
    for directory in args.corners:
        [record_path] = directory.glob("corner-*C.json")
        record = json.loads(record_path.read_text())
        liberty = directory / record["file"]
        if sha256(liberty) != record["sha256"]:
            raise SystemExit(f"{liberty}: hash differs from {record_path.name}")
        sums, points = summed_internal_energy(liberty)
        rows.append({"temperature_c": record["temperature_c"], "liberty_sha256": record["sha256"],
                     "qualification_sha256": record["qualification_sha256"], "points": points,
                     "rise_internal_j": sums["rise_power"], "fall_internal_j": sums["fall_power"],
                     "internal_j": sums["rise_power"] + sums["fall_power"]})
    rows.sort(key=lambda row: row["temperature_c"])
    reference = [row for row in rows if row["temperature_c"] == nominal["temperature_c"]]
    if len(reference) != 1 or reference[0]["liberty_sha256"] != nominal["characterized_sha256"]:
        raise SystemExit("the nominal corner must be the qualified Liberty of the nominal record")
    for row in rows:
        row["internal_ratio"] = row["internal_j"] / reference[0]["internal_j"]
    write_json(args.output, {
        "source": ("Extracted Nangate45 INV_X1 characterized with lctime and ngspice at each temperature, at the "
                   "nominal record's supply, model corner, energy window and grid."),
        "cell": CELL, "voltage": nominal["voltage"], "reference_c": nominal["temperature_c"],
        "reference_sha256": nominal["reference_sha256"], "characterized_sha256": nominal["characterized_sha256"],
        "measurement_boundary": ("Sum of the rise_power and fall_power internal-energy tables over the full input "
                                 "slew by output load grid. Internal energy excludes the C x VDD^2 energy of the "
                                 "output load."),
        "rows": rows,
    })


if __name__ == "__main__":
    sys.exit(main())

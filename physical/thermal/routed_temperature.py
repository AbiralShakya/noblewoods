#!/usr/bin/env python3
"""Measure a single routed block with the OpenSTA engine in OpenROAD or OpenSTA."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

TCL = Path(__file__).with_suffix(".tcl")
POWER_FIELDS = ("internal_w", "switching_w", "leakage_w", "total_w")
# OpenSTA adds the three nonnegative components in binary32 and prints rounded decimal columns.
POWER_REPORT_REL_TOL = 2**-22


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parse_output(output):
    clock = {}
    for name, period in re.findall(r"^THERMAL_CLOCK (\S+) (\S+)$", output, re.M):
        clock[name] = float(period)
    if not clock or not all(0 < period < math.inf for period in clock.values()):
        raise ValueError("OpenSTA did not find positive minimum periods on every timed clock")
    annotated = re.findall(r"Annotated\s+(\d+)\s+pin activities", output, re.I)
    if not any(int(count) > 0 for count in annotated):
        raise ValueError("OpenSTA matched no VCD pin activities. Check the VCD scope against the routed top.")
    drivers = set(re.findall(r"^THERMAL_DRIVER (.+)$", output, re.M))
    library_cells = sorted(set(re.findall(r"^THERMAL_MODEL (.+)$", output, re.M)))
    activity = re.search(r"THERMAL_ACTIVITY_BEGIN\n(.*?)\nTHERMAL_ACTIVITY_END", output, re.S)
    parasitics = re.search(r"THERMAL_PARASITICS_BEGIN\n(.*?)\nTHERMAL_PARASITICS_END", output, re.S)
    if not drivers or not library_cells or not activity or not parasitics:
        raise ValueError("OpenSTA did not report linked cells, driven nets and annotation coverage")
    for scope, section in (("VCD", activity[1]), ("SPEF", parasitics[1])):
        missing = sorted(drivers & {line.strip() for line in section.splitlines() if line.startswith(" ")})
        if missing:
            raise ValueError(f"{scope} missed {len(missing)} connected drivers; first missing driver {missing[0]}")
    hold = re.search(r"^worst slack min (\S+)", output, re.M)
    if hold is None or not 0 <= float(hold[1]) < math.inf:
        raise ValueError("OpenSTA did not establish nonnegative worst hold slack")
    power_report = re.search(r"THERMAL_POWER_BEGIN\n(.*?)\nTHERMAL_POWER_END", output, re.S)
    total = re.search(r"^\s*Total\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", power_report[1], re.M) if power_report else None
    if total is None:
        raise ValueError("OpenSTA did not print a complete power report")
    power = dict(zip(POWER_FIELDS, map(float, total.groups())))
    if (not all(0 <= value < math.inf for value in power.values())
            or not math.isclose(sum(power[key] for key in POWER_FIELDS[:-1]), power["total_w"],
                                rel_tol=POWER_REPORT_REL_TOL)):
        raise ValueError("OpenSTA power components do not reconcile")
    return {"clock_min_period_s": clock, "annotated_vcd_pins": int(annotated[-1]),
            "connected_drivers": len(drivers), "linked_cells": library_cells, **power}


def run_corner(args, liberty, common):
    env = {
        **os.environ, **{f"THERMAL_{name.upper()}": str(path.resolve()) for name, path in common.items()},
        "THERMAL_LIBERTY": str(liberty.resolve()), "THERMAL_TOP": args.top, "THERMAL_VCD_SCOPE": args.vcd_scope,
    }
    completed = subprocess.run([*args.command, "-no_init", "-exit", str(TCL.resolve())],
                               env=env, text=True, capture_output=True, check=False)
    output = completed.stdout + completed.stderr
    args.logs.mkdir(parents=True, exist_ok=True)
    log = (args.logs / liberty.name).with_suffix(".log")
    log.write_text(output)
    if (completed.returncode or re.search(r"^\s*(?:Error:|\[ERROR|Warning:.*(?:black box|not found))", output, re.M | re.I)
            or re.search(r"^\s*(?:Warning:|\[WARNING).*"
                         r"(?:no liberty|no timing model|unconstrained endpoints|registers without clocks)", output, re.M | re.I)):
        raise ValueError(f"OpenSTA could not analyze {liberty.name}. See {log}.")
    return parse_output(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--top", required=True)
    parser.add_argument("--netlist", type=Path, required=True)
    parser.add_argument("--sdc", type=Path, required=True)
    parser.add_argument("--spef", type=Path, required=True)
    parser.add_argument("--vcd", type=Path, required=True)
    parser.add_argument("--vcd-scope", required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    corners = parser.add_mutually_exclusive_group(required=True)
    corners.add_argument("--typical", type=Path, help="shipped Liberty for a nominal timing and power preflight")
    corners.add_argument("--liberties", type=Path, help="validated temperature Liberty manifest")
    parser.add_argument("command", nargs="+", help="OpenROAD or OpenSTA command and arguments after --")
    args = parser.parse_args()
    common = {name: getattr(args, name) for name in ("netlist", "sdc", "spef", "vcd")}
    try:
        qualification = None
        if args.typical:
            libraries = [(25, args.typical, digest(args.typical))]
        else:
            manifest = json.loads(args.liberties.read_text())
            if not manifest["qualification"]["passed"]:
                raise ValueError("temperature libraries require a passing nominal validation receipt")
            qualification = manifest["qualification"]
            libraries = [(row["temperature_c"], args.liberties.parent / row["file"], row["sha256"])
                         for row in manifest["liberties"]]
            temperatures = [temperature for temperature, _, _ in libraries]
            if len(temperatures) < 2 or temperatures != sorted(set(temperatures)):
                raise ValueError("temperature Liberty manifest must describe distinct ordered corners")
            nominal = [digest for temperature, _, digest in libraries
                       if temperature == qualification["temperature_c"]]
            if nominal != [qualification["characterized_sha256"]]:
                raise ValueError("nominal Liberty differs from the one validated")
        rows = []
        for temperature, lib, expected in libraries:
            if digest(lib) != expected:
                raise ValueError(f"{lib.name}: Liberty hash differs from the characterization manifest")
            row = run_corner(args, lib, common)
            if qualification and (missing := set(row["linked_cells"]) - set(qualification["cells"])):
                raise ValueError(f"{lib.name}: linked cells without nominal qualification: {', '.join(sorted(missing))}")
            rows.append({"temperature_c": temperature, "liberty_sha256": expected, **row})
        if any(row["annotated_vcd_pins"] != rows[0]["annotated_vcd_pins"]
               or row["clock_min_period_s"].keys() != rows[0]["clock_min_period_s"].keys()
               or row["linked_cells"] != rows[0]["linked_cells"]
               or row["connected_drivers"] != rows[0]["connected_drivers"] for row in rows[1:]):
            raise ValueError("linked cells, timed clocks or annotation coverage changed across corners")
        if any(left["leakage_w"] >= right["leakage_w"] for left, right in zip(rows, rows[1:])):
            raise ValueError("routed leakage did not increase at every adjacent temperature")
        version = subprocess.run([*args.command, "-version"], text=True, capture_output=True, check=True).stdout.strip()
        result = {
            "source": "OpenSTA post-route timing and static power analysis with propagated clocks and VCD activity",
            "version": version, "top": args.top, "vcd_scope": args.vcd_scope,
            "inputs_sha256": {key: digest(path) for key, path in common.items()},
            "points": rows,
            **({"qualification": qualification} if qualification else {}),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"routed temperature: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

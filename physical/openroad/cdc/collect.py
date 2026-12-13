"""Summarize mapped word handoff characterization at the typical corner."""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def power(path):
    log = path.read_text()
    values = re.search(r"^Total\s+([\deE+.\-]+)\s+([\deE+.\-]+)\s+([\deE+.\-]+)", log, re.M)
    slack = re.search(r"worst slack max\s+([\deE+.\-]+)", log)
    annotation = re.search(r"Annotated (\d+) pin activities", log)
    complete = re.search(r"^\s*unannotated\s+0\s*$", log, re.M)
    if not (values and slack and annotation and complete and int(annotation[1])) or float(slack[1]) < 0:
        raise ValueError(f"{path.name}: expected VCD annotation, power, and nonnegative setup slack")
    internal, switching, leakage = map(float, values.groups())
    return {"dynamic_w": internal + switching, "leakage_w": leakage,
            "setup_slack_ns": float(slack[1]), "vcd_annotated_pins": int(annotation[1])}


def digests(path):
    return {Path(name).name: value for value, name in (line.split(maxsplit=1)
                                                       for line in path.read_text().splitlines())}


def stream(path, expected):
    log = path.read_text()
    timing = re.search(r"words (\d+) window_ps (\d+)", log)
    if not timing or int(timing[1]) != expected or int(timing[2]) <= 0:
        raise ValueError(f"{path.name}: invalid word count or timing window")
    row = {"words": expected, "window_ps": int(timing[2])}
    if expected:
        first = re.search(r"latency_ps (\d+)", log)
        if not first:
            raise ValueError(f"{path.name}: missing first-word capture latency")
        row.update(first_word_latency_ps=int(first[1]), ps_per_word=row["window_ps"] / expected)
    return row


def point(directory, bits, vcd):
    with (directory / f"stats-{bits}.json").open() as source:
        netlist = json.load(source)["design"]
    idle_run = stream(directory / f"sim-idle-{bits}.log", 0)
    if idle_run["window_ps"] != 10_000_000:
        raise ValueError(f"{bits} bits: wrong idle measurement window")
    busy_run = stream(directory / f"sim-busy-{bits}.log", 1024)
    idle = power(directory / f"sta-idle-{bits}.log")
    idle_high_run = stream(directory / f"sim-idle_high-{bits}.log", 0)
    idle_high = power(directory / f"sta-idle_high-{bits}.log")
    busy = power(directory / f"sta-busy-{bits}.log")
    if idle_high_run["window_ps"] != idle_run["window_ps"]:
        raise ValueError(f"{bits} bits: mismatched idle windows")
    increment = (busy["dynamic_w"] - idle["dynamic_w"]) * busy_run["ps_per_word"]
    high_increment = (busy["dynamic_w"] - idle_high["dynamic_w"]) * busy_run["ps_per_word"]
    if not busy["vcd_annotated_pins"] == idle["vcd_annotated_pins"] == idle_high["vcd_annotated_pins"]:
        raise ValueError(f"{bits} bits: inconsistent VCD annotation coverage")
    if increment <= 0:
        raise ValueError(f"{bits} bits: word energy after all-zero idle subtraction is {increment:g} pJ "
                         f"(all-one idle subtraction {high_increment:g} pJ). The word model requires positive energy.")
    rates = []
    for write, read in ((1739, 1000), (1282, 1000), (1000, 1000), (571, 1000), (1000, 1739), (1000, 571)):
        for phase in (177, 701):
            suffix = f"{bits}-{write}:{read}-{phase}.log"
            rates.append({"source_half_period_ps": write, "destination_half_period_ps": read, "phase_ps": phase,
                          "ready": stream(directory / f"ready-{suffix}", 1024),
                          "stalled": stream(directory / f"stall-{suffix}", 1024)})
    return {"bits": bits, "area_um2": netlist["area"], "cells": netlist["num_cells_by_type"],
            "mapped_netlist_sha256": sha256((directory / f"mapped-{bits}.v").read_bytes()).hexdigest(),
            "vcd_sha256": {label: vcd[f"{label}-{bits}.vcd"] for label in ("idle", "idle_high", "busy")},
            "idle": {**idle, **idle_run}, "busy": {**busy, **busy_run}, "streams": rates,
            "incremental_pj_per_word": increment,
            "idle_held_ones": {**idle_high, **idle_high_run, "incremental_pj_per_word": high_increment}}


def main():
    directory, destination = map(Path, sys.argv[1:])
    inputs = digests(directory / "sha256")
    protocol = (directory / "protocol").read_text().strip()
    if protocol not in {"four_phase", "toggle"}:
        raise ValueError("expected a named word handoff protocol")
    rtl = "four_phase_handoff.v" if protocol == "four_phase" else "word_handoff.v"
    library = "NangateOpenCellLibrary_typical.lib"
    vcd = digests(directory / "activity-sha256")
    data = {
        "library": library,
        "library_sha256": inputs[library],
        "rtl_sha256": inputs[rtl],
        "protocol": protocol,
        "node_nm": 45,
        "vdd": 1.1,
        "clock_half_periods_ps": [1282, 1000],
        "setup_constraints_ns": [2.564, 2.0],
        "scope": "One direction. Nangate45 cell-mapped RTL, zero-delay gate activity, no wire or clock tree parasitics.",
        "provenance": {"inputs_sha256": inputs, "tools_sha256": digests(directory / "tool-sha256"),
                       "collector_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                       "versions": {path.name.removesuffix("-version.txt"): path.read_text().strip()
                                    for path in sorted(directory.glob("*-version.txt"))}},
        "points": [point(directory, bits, vcd) for bits in (8, 64)],
    }
    destination.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

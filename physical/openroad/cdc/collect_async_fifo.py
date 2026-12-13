"""Collect same-netlist Nangate45 FIFO paths, switching activity and stream observations."""

import hashlib
import json
from pathlib import Path
import re
import sys

from collect import power

WRITE_HALF_PS, READ_HALF_PS = 1282, 1000
RATIOS = ((1739, 1000), (1282, 1000), (1000, 1000), (571, 1000), (1000, 1739), (1000, 571))
PHASES = (177, 701)
PULP_REVISION = "1281545696eb3fcba50ec5b4275993476a3c710e"
NUMBER = r"[\deE+.\-]+"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches(text, pattern, path):
    match = re.search(pattern, text, re.M)
    if not match:
        raise ValueError(f"{path.name}: missing observation for {pattern}")
    return match


def digests(path, *, basename=True):
    return {(Path(name).name if basename else name): value
            for value, name in (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def stream(path, expected):
    text = path.read_text()
    words, window = map(int, matches(text, r"words (\d+) window_ps (\d+)", path).groups())
    if words != expected or (words and not window):
        raise ValueError(f"{path.name}: unexpected word count or measurement window")
    row = {"words": words, "window_ps": window}
    if expected or path.name.startswith("single-"):
        row["first_word_latency_ps"] = int(matches(text, r"latency_ps (\d+)", path)[1])
        full, stalled = map(int, matches(text, r"writer_full_cycles (\d+) reader_stalled_cycles (\d+)", path).groups())
        row.update(writer_full_cycles=full, reader_stalled_cycles=stalled)
    if words:
        row["ps_per_word"] = window / words
    return row


def paths(path, bits, asize, pulp):
    text = path.read_text()
    constraints = {"write_local": 2 * WRITE_HALF_PS / 1000, "read_local": 2 * READ_HALF_PS / 1000}
    bound = min(constraints.values())
    constraints.update(write_to_read=bound, read_to_write=bound)
    minimum_nets = {}
    if pulp:
        minimum_nets = {"async_data": bits * (1 << asize), "async_write_pointer": asize + 1,
                        "async_read_pointer": asize + 1}
        constraints.update(dict.fromkeys(minimum_nets, bound))
    rows = {}
    for name, limit in constraints.items():
        block = matches(text, rf"(?s)cdc_path_begin {name}\n(.*?)cdc_path_end", path)[1]
        slack = float(matches(block, rf"^\s*({NUMBER})\s+slack \(", path)[1])
        if name in minimum_nets:
            count = int(matches(block, r"cdc_net_count (\d+)", path)[1])
            if count < minimum_nets[name]:
                raise ValueError(f"{path.name}: incomplete mapped net coverage for {name}")
        else:
            count = None
        start = matches(block, r"^Startpoint:\s+(\S+)", path)[1]
        end = matches(block, r"^Endpoint:\s+(\S+)", path)[1]
        rows[name] = {"setup_slack_ns": slack, "constraint_ns": limit, "limiting_path_ns": limit - slack,
                      "mapped_nets": count, "startpoint": start, "endpoint": end}
    return rows


def point(directory, bits, asize, pulp, vcd_hashes):
    tag = f"{bits}-{asize}"
    netlist = json.loads((directory / f"stats-{tag}.json").read_text())["design"]
    busy_sta = directory / f"sta-busy-{tag}.log"
    idle_run = stream(directory / f"sim-idle-{tag}.log", 0)
    if idle_run["window_ps"] != 10_000_000:
        raise ValueError(f"{tag}: idle window must be 10 us")
    idle = power(directory / f"sta-idle-{tag}.log")
    area = float(matches(busy_sta.read_text(), r"Design area ([\d.]+) um\^2", busy_sta)[1])
    timing = paths(busy_sta, bits, asize, pulp)
    activity = {}
    for label in ("busy", "full_toggle"):
        run = stream(directory / f"sim-{label}-{tag}.log", 1024)
        active = power(directory / f"sta-{label}-{tag}.log")
        if active["vcd_annotated_pins"] != idle["vcd_annotated_pins"]:
            raise ValueError(f"{tag}: idle and active activity must cover the same mapped pin count")
        energy = (active["dynamic_w"] - idle["dynamic_w"]) * run["ps_per_word"]
        if energy <= 0:
            raise ValueError(f"{tag}: busy simulation must consume additional dynamic energy")
        activity[label] = {**active, **run, "incremental_pj_per_word": energy}
    rates = []
    for write, read in RATIOS:
        for phase in PHASES:
            suffix = f"{tag}-{write}:{read}-{phase}.log"
            ready = stream(directory / f"ready-{suffix}", 1024)
            stalled = stream(directory / f"stall-{suffix}", 1024)
            if not stalled["reader_stalled_cycles"] or stalled["ps_per_word"] < ready["ps_per_word"]:
                raise ValueError(f"{suffix}: reader stalls were ineffective or improved throughput")
            rates.append({"write_half_period_ps": write, "read_half_period_ps": read, "phase_ps": phase,
                          "ready": ready, "stalled": stalled, "single": stream(directory / f"single-{suffix}", 0)})
    return {"bits": bits, "depth": 1 << asize, "sync_stages": 2, "area_um2": area,
            "mapped_area_um2": netlist["area"], "cells": netlist["num_cells_by_type"],
            "mapped_netlist_sha256": digest(directory / f"mapped-{tag}.v"),
            "converted_rtl_sha256": digest(directory / f"rtl-{tag}.v") if pulp else None,
            "path_pins_sha256": digest(directory / f"paths-{tag}.txt") if pulp else None,
            "vcd_sha256": {label: vcd_hashes[f"{label}-{tag}.vcd"] for label in ("idle", *activity)},
            "idle": {**idle, **idle_run}, "busy": activity["busy"], "full_toggle": activity["full_toggle"],
            "timing_paths": timing, "incremental_pj_per_word": activity["busy"]["incremental_pj_per_word"],
            "streams": rates}


def main():
    directory, destination = map(Path, sys.argv[1:])
    pulp_manifest = directory / "pulp-sources.sha256"
    pulp = pulp_manifest.exists()
    scripts = Path(__file__).parent
    if pulp and pulp_manifest.read_bytes() != (scripts / "pulp_common_cells.sha256").read_bytes():
        raise ValueError("PULP common_cells source manifest differs from the pinned input")
    vcd_hashes = digests(directory / "activity-sha256")
    inputs = digests(directory / "input-sha256")
    liberty = "NangateOpenCellLibrary_typical.lib"
    data = {
        "library": liberty,
        "library_sha256": inputs[liberty],
        "design": ("PULP common_cells cdc_fifo_gray with its destination spill register" if pulp
                   else "Cummings SNUG 2002 FIFO style #1"),
        "implementation": "pulp_common_cells_cdc_fifo_gray" if pulp else "cummings_style_1",
        "node_nm": 45,
        "vdd": 1.1,
        "clock_half_periods_ps": [WRITE_HALF_PS, READ_HALF_PS],
        "scope": ("One direction at the Nangate45 typical corner, cell-mapped RTL and zero-delay gate activity, "
                  "without wire or clock tree parasitics."),
        "provenance": {
            "inputs_sha256": inputs,
            "collector_sha256": digest(Path(__file__)),
            "tools_sha256": digests(directory / "tool-sha256"),
            "versions": {path.name.removesuffix("-version.txt"): path.read_text().strip()
                         for path in sorted(directory.glob("*-version.txt"))},
        },
        "points": [point(directory, bits, asize, pulp, vcd_hashes) for bits in (8, 64) for asize in (2, 3, 4)],
    }
    if pulp:
        data["provenance"].update(upstream="https://github.com/pulp-platform/common_cells", version="v1.40.0",
                                  commit=PULP_REVISION, sources_sha256=digests(pulp_manifest, basename=False))
    destination.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

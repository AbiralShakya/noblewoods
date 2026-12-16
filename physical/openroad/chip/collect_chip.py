"""Read and seal the raw output of one fresh OpenROAD chip assembly."""

import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

CASES = ("reference", "pad_0.6x", "spacing_2x")
IR_STEPS = ("generate", "synth", "floorplan", *(f"ir-{case}" for case in CASES))
FULL_STEPS = (*IR_STEPS, "place", "cts", "grt")
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
FLOORPLAN_ODB = "2_floorplan.odb"
ROUTED_ODB = "5_1_grt.odb"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def last_float(pattern, text):
    found = re.findall(pattern, text, re.M)
    return float(found[-1]) if found else None


def clock_arrivals(log):
    arrivals = {}
    for sink in log.split("NW_CLOCK_SINK ")[1:]:
        pin = sink.splitlines()[0].strip()
        match = re.search(rf"\([^\n]* \^\)\s+r\s+{NUMBER}\s*:\s*({NUMBER})", sink)
        if match:
            require(pin not in arrivals, f"duplicate rising clock arrival at {pin}")
            arrivals[pin] = float(match[1])
    return arrivals


def power_grid(record, inputs):
    log = (record / "ir.log").read_text()
    cases = {}
    settings = {case["case"]: case for case in inputs["bumps"]["cases"]}
    for block in re.split(r"^NW_IR_CASE ", log, flags=re.M)[1:]:
        tag = block.split()[0]
        require(tag in settings and tag not in cases, f"unexpected or duplicate IR case {tag}")
        require(re.search(rf"^NW_IR_COMPLETE {re.escape(tag)}\s*$", block, re.M), f"incomplete IR case {tag}")
        source = re.search(r"\[INFO PSM-0073\] Using bump pattern on (\S+) with x-pitch ([\d.]+)um, "
                           r"y-pitch ([\d.]+)um, and size ([\d.]+)um with a reduction factor of (\d+)x\.", block)
        cfg = settings[tag]
        pattern = [] if source is None else [source[1], float(source[2]), float(source[3]), float(source[4]), int(source[5])]
        require(pattern == ["metal7", cfg["bump_dx_um"], cfg["bump_dy_um"], cfg["bump_size_um"], cfg["bump_interval"]],
                f"IR case {tag}: unexpected applied PDNSim bump settings {pattern}")
        sources = last_float(r"^Source nodes: (\d+)\s*$", block)
        require(positive(sources), f"IR case {tag}: missing applied source count")
        require(re.search(r"^Net\s*:\s*VDD\s*$", block, re.M), f"IR case {tag}: expected a VDD solve")
        watts = last_float(rf"^Total power\s*:\s*({NUMBER})\s*W", block)
        expected_watts = inputs["bank_peak_power_w"] * inputs["compute_banks"]
        # PDNSim prints total power to three significant figures.
        require(positive(watts) and watts == float(f"{expected_watts:.2e}"),
                f"IR case {tag}: applied {watts} W, expected {expected_watts} W")
        voltage = last_float(rf"^Supply voltage\s*:\s*({NUMBER})\s*V", block)
        require(voltage == 1.1, f"IR case {tag}: unexpected supply voltage {voltage}")
        with gzip.open(record / f"chip-openroad.json.{tag}.voltage.csv.gz", "rt") as stream:
            solved = {row["Instance"] for row in csv.DictReader(stream)
                      if row["Terminal"] == "VDD" and math.isfinite(float(row["Voltage"]))}
        metrics = read_json(record / f"ir-{tag}.metrics.json")
        drops = {}
        for field in ("worst", "average"):
            prefix = f"design_powergrid__drop__{field}__net:VDD__corner:"
            values = [v for key, v in metrics.items() if key.startswith(prefix)]
            require(len(values) == 1 and positive(values[0]), f"IR case {tag}: missing measured {field} drop")
            drops[f"{field}_ir_drop_mv"] = values[0] * 1000
        require(drops["average_ir_drop_mv"] <= drops["worst_ir_drop_mv"], f"IR case {tag}: inconsistent drops")
        cases[tag] = {**drops, "applied_bumps": {"layer": pattern[0], **cfg}, "source_nodes": int(sources),
                      "loaded_power_w_reported": watts, "solved_instances": sorted(solved)}
    require(tuple(cases) == CASES, f"expected all IR cases {CASES}, found {tuple(cases)}")
    return {"net": "VDD", "supply_v": 1.1, "cases": cases}


def cugr_overflow(log):
    reports = log.split("CUGR congestion report:")
    if len(reports) > 1:
        match = re.search(r"^Total(?: +--?)? +([\d. ]+)\s*$", reports[-1], re.M)
        if match:
            values = [float(v) for v in match[1].split()]
            if len(values) == 5:
                return (0.0, 0.0, 0.0)  # CUGR omits the columns when no edge overflows.
            if len(values) == 8:
                return tuple(values[-3:])
    return (None, None, None)


def read_database(path):
    db = {"macro": {}, "signal": {}, "supply": {}, "power_pin": {}}
    for line in path.read_text().splitlines():
        tag, *items = line.split()
        if tag in ("macro", "signal", "supply", "power_pin"):
            name, *values = items
            require(name not in db[tag], f"duplicate {tag} {name} in {path.name}")
            db[tag][name] = list(map(int, values)) if tag in ("macro", "power_pin") else values
        else:
            require(tag in ("dbu", "die", "core", "stdcells") and tag not in db, f"unexpected database row: {line}")
            db[tag] = int(items[0]) if tag in ("dbu", "stdcells") else list(map(int, items))
    require(all(field in db for field in ("dbu", "die", "core", "stdcells")), f"missing geometry in {path.name}")
    return db


def _timings(record, steps):
    def read(name):
        with (record / name).open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        for row in rows:
            require(row["exit_status"] == "0" and math.isfinite(float(row["wall_seconds"]))
                    and float(row["wall_seconds"]) >= 0, f"{name}: incomplete or invalid time for {row['step']}")
        return rows

    wrapper = read("step-times.tsv")
    require(tuple(row["step"] for row in wrapper) == steps, "missing or out-of-order flow steps")
    processes = read("openroad-step-times.tsv")
    names = {row["step"] for row in processes}
    expected = {"version", "2_1_floorplan", "2_2_floorplan_macro", "2_4_floorplan_pdn", *IR_STEPS[3:]}
    if steps == FULL_STEPS:
        expected.update(("4_1_cts", "5_1_grt"))
    require(expected <= names, f"missing OpenROAD process timing for {sorted(expected - names)}")
    for row in processes:
        require(int(row["max_rss_kib"]) > 0 and all(math.isfinite(float(row[k])) and float(row[k]) >= 0
                for k in ("user_seconds", "system_seconds")), f"invalid OpenROAD resource use for {row['step']}")
    return {"flow": wrapper, "openroad": processes}


def collect(record, mode):
    record = Path(record)
    inputs = read_json(record / "chip-inputs.json")
    ir = power_grid(record, inputs)
    steps = _timings(record, FULL_STEPS if mode == "full" else IR_STEPS)
    out = {"inputs": inputs, "power_grid": ir, "steps": steps,
           "floorplan_database": read_database(record / "chip-openroad.json.floorplan.tsv")}
    if mode == "ir":
        return out
    out.update(read_json(record / "chip-openroad.json"))
    out["routed_database"] = read_database(record / "chip-openroad.json.routed.tsv")
    grt = (record / "5_1_grt.log").read_text()
    wire_overflow, via_overflow, max_edge_overflow = cugr_overflow(grt)
    require(wire_overflow is not None, "global route: complete CUGR congestion report required")
    patterns = {axis.lower(): [int(v) for v in m.split()] for axis, m in
                re.findall(r"^NW_GCELL_([XY]) ([0-9 -]+)$", grt, re.M)}
    route_lengths = {}
    for line in (record / "chip-openroad.json.routes.tsv").read_text().splitlines():
        name, length = line.split()
        require(name not in route_lengths and int(length) >= 0, "invalid routed-segment summary")
        route_lengths[name] = int(length)
    out["global_route"] = {
        "native_tile_size_dbu": last_float(r"^NW_GCELL_NATIVE_TILE_DBU (\d+)$", grt),
        "tile_size_dbu": last_float(r"^NW_GCELL_TILE_DBU (\d+)$", grt), "grid_patterns": patterns,
        "wirelength_um": sum(route_lengths.values()) / out["routed_database"]["dbu"],
        "net_lengths_dbu": route_lengths, "wire_overflow": wire_overflow, "via_overflow": via_overflow,
        "max_edge_overflow": max_edge_overflow, "finished_with_congestion": "GRT-0115" in grt,
    }
    out["clock_arrivals_ns"] = clock_arrivals(grt)
    out["clock_pin_boxes_dbu"] = {name: [int(v) for v in xy.split()] for name, xy in
                                  re.findall(r"^NW_CLOCK_PIN (\S+) ([0-9 -]+)$", grt, re.M)}
    source = re.search(r"^NW_CLOCK_SOURCE clock ([0-9 -]+)$", grt, re.M)
    out["clock_source_box_dbu"] = [] if source is None else [int(v) for v in source[1].split()]
    reports = re.split(r"^NW_CLOCK_NET (\S+)\s*$", grt.split("NW_CLOCK_SINK ", 1)[0], flags=re.M)
    out["clock_net_reports"] = dict(zip(reports[1::2], reports[2::2], strict=True))
    power = (record / "chip-openroad.json.clock-power.json").read_text()
    start = re.search(r"^[ 	]*[\[{]", power, re.M)
    require(start, "missing OpenSTA clock instance power report")
    rows = json.loads(power[start.start():])
    cells = dict(re.findall(r"^NW_CLOCK_CELL (\S+) (\S+)\s*$", grt, re.M))
    require(len(rows) == len(cells) == out["clock_buffers"] and {row["name"] for row in rows} == set(cells),
            "clock instance power coverage differs from the routed clock cells")
    out["clock_cells"] = cells
    by_cell = {}
    for row in rows:
        by_cell[cells[row["name"]]] = by_cell.get(cells[row["name"]], 0.0) + float(row["total"])
    out["clock_cell_power_w"] = dict(sorted(by_cell.items()))
    out["clock_tree_power_w"] = sum(float(row["total"]) for row in rows)
    return out


def _raw_names(mode):
    names = ["chip-inputs.json", "chip-openroad.json.floorplan.tsv", "openroad.txt", "step-times.tsv",
             "openroad-step-times.tsv", "ir.log"]
    for tag in CASES:
        names += [f"ir-{tag}.metrics.json", f"chip-openroad.json.{tag}.voltage.csv.gz"]
    if mode == "full":
        names += ["4_1_cts.log", "5_1_grt.log", "chip-openroad.json", "chip-openroad.json.clock-power.json",
                  "chip-openroad.json.routed.tsv", "chip-openroad.json.routes.tsv"]
    return names


def _checkpoint_names(mode):
    return (FLOORPLAN_ODB, ROUTED_ODB) if mode == "full" else (FLOORPLAN_ODB,)


def verify_checkpoints(record, mode, checkpoints):
    require(isinstance(checkpoints, dict) and set(checkpoints) == set(_checkpoint_names(mode))
            and all(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) for sha in checkpoints.values()),
            f"{record}: incomplete or invalid checkpoint receipt")
    floorplan = (FLOORPLAN_ODB, checkpoints[FLOORPLAN_ODB])
    for case in re.split(r"^NW_IR_CASE ", (record / "ir.log").read_text(), flags=re.M)[1:]:
        seen = re.findall(r"^NW_CHECKPOINT (\S+) (\S+)$", case, re.M)
        require(seen == [floorplan], f"{record}: IR case {case.split()[0]} used a different checkpoint")
    if mode == "full":
        seen = re.findall(r"^NW_CHECKPOINT (\S+) (\S+)$", (record / "5_1_grt.log").read_text(), re.M)
        require(seen == [(ROUTED_ODB, checkpoints[ROUTED_ODB])], f"{record}: global route used a different checkpoint")


def verify_database(ref, expected, mode, power_pins):
    def verify(db):
        require(db["dbu"] == expected["dbu"] and db["die"] == expected["die"], "OpenDB die differs from snapped input")
        x0, y0, x1, y1 = db["core"]
        rx0, ry0, rx1, ry1 = expected["requested_core"]
        step = db["dbu"] // 200   # 0.005 µm manufacturing grid
        require(all(v % step == 0 for v in db["core"]), "OpenDB core is off the manufacturing grid")
        require(rx0 <= x0 < x1 <= rx1 and ry0 <= y0 < y1 <= ry1 and
                x0 - rx0 < 0.19 * db["dbu"] and rx1 - x1 < 0.19 * db["dbu"] and
                y0 - ry0 < 1.4 * db["dbu"] and ry1 - y1 < 1.4 * db["dbu"],
                "OpenDB core differs from site-aligned inset bounds")
        require(db["macro"] == expected["macro"], "OpenDB macro outlines differ from the snapped placement")
        require(all(x0 <= a <= c <= x1 and y0 <= b <= d <= y1 for a, b, c, d in db["macro"].values()),
                "macro outside the applied OpenDB core")
        require(db["power_pin"] == power_pins, "OpenDB power-pin rectangles differ from the requested segmentation")
        require(db["signal"] == expected["signal"], "OpenDB net terminals differ from the installed route ledger")
        require(db["supply"] == {"VDD": ["metal6", "metal7"], "VSS": ["metal6", "metal7"]},
                "OpenDB supply shapes differ from the M6/M7 macro power grid")

    require(ref["floorplan_database"]["stdcells"] == 0, "fixed-macro supply includes unexpected standard cells")
    verify(ref["floorplan_database"])
    for tag, case in ref["power_grid"]["cases"].items():
        solved = set(case["solved_instances"])
        require(set(pin.rsplit("/", 1)[0] for pin in expected["clock_sinks"]) <= solved,
                f"IR case {tag}: missing solved compute-bank loads")
    if mode == "full":
        verify(ref["routed_database"])


def verify_route(ref, expected):
    grt = ref["global_route"]
    dbu = expected["dbu"]
    size = round(expected["target_global_route_tile_um"] * dbu)
    require(positive(grt["native_tile_size_dbu"]) and
            grt["tile_size_dbu"] == max(size, grt["native_tile_size_dbu"]), "global route used a different tile size")
    tile = int(grt["tile_size_dbu"])
    for axis, dimension in zip(("x", "y"), expected["die"][2:]):
        pattern = grt["grid_patterns"].get(axis, [])
        require(len(pattern) == 3 and pattern == [0, (dimension - 1) // tile, tile],
                f"router applied a different {axis} grid pattern")
    require(set(expected["signal"]) <= grt["net_lengths_dbu"].keys() and positive(grt["wirelength_um"]),
            "global route is missing installed signal nets")
    require("clock" in grt["net_lengths_dbu"] and positive(ref["clock_wire_um"]), "missing routed clock through the port")
    require(set(ref["clock_arrivals_ns"]) == set(ref["clock_pin_boxes_dbu"]) == set(expected["clock_sinks"]),
            "missing named clock sinks or rising arrivals")
    require(len(ref["clock_source_box_dbu"]) == 4 and all(len(v) == 4 for v in ref["clock_pin_boxes_dbu"].values())
            and "clock" in ref["clock_net_reports"] and len(ref["clock_net_reports"]) == ref["clock_nets"],
            "missing clock placement or parasitic reports")
    require(all(math.isfinite(v) and v >= 0 for v in ref["clock_arrivals_ns"].values()) and
            all(positive(ref.get(field)) for field in ("clock_buffers", "clock_buffer_area_um2", "clock_tree_power_w")),
            "invalid clock timing, CTS area or power")


def finish(mode, record, work, openroad, inspect):
    from make_chip import build, expected_database, power_pin_counts

    result = collect(record, mode)
    _, die, blocks, nets, _, _, _ = build(read_json(inspect), result["inputs"]["die"])
    expected = expected_database(die, blocks, nets)
    verify_database(result, expected, mode, power_pin_counts(blocks, result["inputs"]["power_pin_segment_um"]))
    if mode == "full":
        verify_route(result, expected)
    inputs = Path(work) / "chip"
    odb = Path(work) / "results" / "nangate45" / "chip" / "base"
    generated = ("chip.v", "blocks.lef", "blocks.lib", "blocks.tcl", "config.mk", "constraint.sdc", "psm_sources.tcl",
                 "route_grid.tcl")
    platform = Path("/OpenROAD-flow-scripts/flow")
    pinned = ("platforms/nangate45/setRC.tcl", "platforms/nangate45/lef/NangateOpenCellLibrary.tech.lef",
              "platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib", "scripts/global_route.tcl")
    manifest = {
        "schema": 1, "mode": mode, "inspect_sha256": digest(inspect), "openroad_sha256": digest(openroad),
        "platform_sha256": {name: digest(platform / name) for name in pinned},
        "flow_inputs_sha256": {name: digest(inputs / name) for name in generated},
        "flow_scripts_sha256": {f.name: digest(f) for f in sorted(Path(__file__).resolve().parent.iterdir())
                                if f.suffix in (".py", ".sh", ".tcl")},
        "checkpoints_sha256": {name: digest(odb / name) for name in _checkpoint_names(mode)},
        "record_sha256": {name: digest(record / name) for name in _raw_names(mode)},
    }
    verify_checkpoints(record, mode, manifest["checkpoints_sha256"])
    temporary = record / "run-complete.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = "chip.json" if mode == "full" else "chip-ir.json"
    (record / summary).write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(record / "run-complete.json")


def read_completed(record, allowed_modes):
    record = Path(record)
    manifest = read_json(record / "run-complete.json")
    mode = manifest.get("mode")
    require(manifest.get("schema") == 1 and mode in allowed_modes, f"{record}: expected a completed {allowed_modes} run")
    files = manifest["record_sha256"]
    require(set(files) == set(_raw_names(mode)), f"{record}: incomplete file receipt")
    for name, digest_at_finish in files.items():
        require(digest(record / name) == digest_at_finish, f"{record}: {name} changed after the run")
    verify_checkpoints(record, mode, manifest.get("checkpoints_sha256"))
    require(bool((record / "openroad.txt").read_text().strip()), f"{record}: missing OpenROAD version")
    return collect(record, mode), manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish", required=True, choices=("full", "ir"))
    for field in ("record", "work", "openroad", "inspect"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    try:
        finish(args.finish, args.record, args.work, args.openroad, args.inspect)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))

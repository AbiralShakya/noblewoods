"""Collect routed Gemmini block records into the block library the evaluator composes meshes from.

Usage: collect_blocks.py LIBRARY OPERANDS STD_CELL_LIB RECORD [RECORD ...]

Each RECORD is a characterize_block.sh record directory. The library keeps, per block, the routed
geometry and signoff, the internal and port-constrained clock limits, the boundary timing and pin
capacitance read from the block's abstract timing model, the measured energies, and the toggle
rates of the words that cross between blocks, computed from the same operand streams.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from statistics import mean
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "sim")]
from vlsr.backends.mesh_assembly import CHANNEL_UM, interpolate
from physical.openroad.gemmini.collect_meshes import IMAGE_SIF
from physical.openroad.gemmini.make_assembly_config import lef_size
from physical.openroad.gemmini.measure_mesh import geometry, operands as case_operands, stimulus as case_stimulus

from make_stimulus import bf16_bits_from_f32, quantize, random_codes  # noqa: E402
from sa_model import column_reference  # noqa: E402

CHARACTERIZE = ("NW_STAGES='elaborate block' physical/openroad/gemmini/run_assembly.sh WORK FORMAT ROWS COLUMNS "
                "TILE_LATENCY MAC_STAGES PERIOD_NS")
GROUPS = {  # output pin prefix, facing input pin prefix
    "activation": ("io_out_a_", "io_in_a_"),
    "partial_sum": ("io_out_b_", "io_in_b_"),
    "weight": ("io_out_c_", "io_in_d_"),
    "control": (("io_out_control_", "io_out_id_", "io_out_last_", "io_out_valid_"),
                ("io_in_control_", "io_in_id_", "io_in_last_", "io_in_valid_")),
}
WIDTH = {"int8": 8, "bf16": 16}
ACCUMULATOR_BITS = 32


def _groups(text, kind):
    """Find Liberty groups even when their contents span arbitrary lines."""
    expression = rf'\b{kind}\s*\(\s*([^)]*?)\s*\)\s*\{{'
    syntax = re.compile(r'"(?:[^"\\]|\\.)*"|[{}]')
    for match in re.finditer(expression, text):
        depth = 1
        for token in syntax.finditer(text, match.end()):
            depth += {"{": 1, "}": -1}.get(token.group(), 0)
            if depth == 0:
                yield match.group(1).strip('"'), text[match.end():token.start()]
                break
        else:
            raise ValueError(f"unterminated Liberty {match.group(0)}")


def _attribute(text, name, pattern):
    value = re.search(rf"\b{name}\s*:\s*({pattern})\s*;", text)
    return value.group(1) if value else None


def liberty_pins(text):
    """Read all arcs per pin. Keep separate load axes and constraint grids."""
    cap_unit = re.search(r'capacitive_load_unit\s*\(\s*([.\d]+)\s*,\s*(ff|pf)\s*\)', text, re.I)
    time_unit = _attribute(text, "time_unit", r'"[.\d]+(?:ps|ns)"')
    cap_scale = (float(cap_unit[1]) * (1000 if cap_unit[2].lower() == "pf" else 1)) if cap_unit else 1
    time_scale = (float(time_unit[1:-3]) * (1000 if time_unit.endswith('ns"') else 1)) if time_unit else 1000
    templates = dict(_groups(text, "lu_table_template"))
    pins = {}
    for name, body in _groups(text, "pin"):
        direction = _attribute(body, "direction", r"\w+")
        value = _attribute(body, "capacitance", r"[\d.eE+-]+")
        cap = float(value) * cap_scale if value is not None else None
        function = _attribute(body, "function", '"[^"]+"')
        arcs = {}
        for _, timing in _groups(body, "timing"):
            kind = _attribute(timing, "timing_type", r"\w+")
            tables = []
            for key in ("cell_rise", "cell_fall", "rise_constraint", "fall_constraint",
                        "rise_transition", "fall_transition"):
                for template, table in _groups(timing, key):
                    def axis(n):
                        pattern = rf'index_{n}\s*\(\s*"([^"]+)"\s*\)'
                        entry = re.search(pattern, table) or re.search(pattern, templates.get(template, ""))
                        return [float(x) for x in entry[1].split(",")] if entry else []
                    values = re.search(r"\bvalues\s*\((.*?)\)\s*;", table, re.S)
                    if values is None:
                        raise ValueError(f"missing Liberty {name}/{key} values")
                    rows = [[float(x) * time_scale for x in item.split(",")]
                            for item in re.findall(r'"([^"]+)"', values[1])]
                    load_axis = next((n for n in (1, 2) if _attribute(
                        templates.get(template, ""), f"variable_{n}", r"\w+") == "total_output_net_capacitance"), 1)
                    if key.startswith("cell_") and load_axis == 2:
                        rows = list(zip(*rows))
                    elif key.startswith("cell_") and load_axis == 1 and len(rows) == 1:
                        rows = [[x] for x in rows[0]]
                    loads = [x * cap_scale for x in axis(load_axis)]
                    tables.append((key, loads, rows))
            arcs.setdefault(kind, []).extend(tables)
        pins[name] = (direction, cap, arcs, function)
    return pins


def _prefixed(pins, prefixes):
    prefixes = (prefixes,) if isinstance(prefixes, str) else prefixes
    return {(i, name[len(prefix):]): pin for i, prefix in enumerate(prefixes)
            for name, pin in pins.items() if name.startswith(prefix)}


def boundary(lib_text):
    pins = liberty_pins(lib_text)
    out = {}
    for group, (outputs, inputs) in GROUPS.items():
        driven, facing = _prefixed(pins, outputs), _prefixed(pins, inputs)
        if not driven or driven.keys() != facing.keys():
            raise ValueError(f"unpaired macro pins in {group}")
        if any(pin[0] != "output" for pin in driven.values()) or any(
                pin[0] != "input" or pin[1] is None for pin in facing.values()):
            raise ValueError(f"invalid direction or capacitance for {group}")
        tables = [table for _, _, arc, _ in driven.values()
                  for edge in ("rising_edge", "falling_edge") for table in arc.get(edge, [])]
        launches = []
        for key, loads, rows in tables:
            if key.startswith("cell_"):
                if len(rows) != len(loads or [0.0]):
                    raise ValueError(f"invalid {group} launch load axis")
                launches.append(list(zip(loads or [0.0], map(max, rows))))
        if not launches:
            raise ValueError(f"timing model has no characterized {group} launch")
        loads = sorted({c for arc in launches for c, _ in arc})
        ranges = [(arc[0][0], arc[-1][0]) for arc in launches if len(arc) > 1]
        common_loads = [max(lo for lo, _ in ranges), min(hi for _, hi in ranges)] if ranges else None
        constraints = {kind: [v for _, _, arc, _ in facing.values()
                              for key, _, rows in arc.get(kind, [])
                              if key.endswith("_constraint") for row in rows for v in row]
                       for kind in ("setup_rising", "hold_rising", "setup_falling", "hold_falling")}
        setup = constraints["setup_rising"] + constraints["setup_falling"]
        holds = constraints["hold_rising"] + constraints["hold_falling"]
        if not setup:
            raise ValueError(f"timing model has no characterized {group} setup")
        slew = [v for key, _, rows in tables if key.endswith("_transition") for row in rows for v in row]
        out[group] = {"clock_to_output_ps_by_load_ff": [[c, max(interpolate(arc, c) for arc in launches)]
                                                          for c in loads],
                      "common_characterized_load_range_ff": common_loads,
                      "minimum_clock_to_output_ps": min(v for key, _, rows in tables
                                                        if key.startswith("cell_") for row in rows for v in row),
                      "maximum_launch_slew_ps": max(slew, default=None),
                      "input_setup_ps": max(setup), "input_hold_ps": max(holds, default=None),
                      "input_pin_cap_ff": max(cap for _, cap, _, _ in facing.values()),
                      "outputs_without_clock_arc": sum(not ({"rising_edge", "falling_edge"} & arc.keys())
                                                       and function not in ('"0"', '"1"')
                                                       for _, _, arc, function in driven.values()),
                      "output_pins": len(driven), "input_pins": len(facing)}
    return out, pins["clock"][1]


def _popcount(x):
    return bin(int(x) & 0xFFFFFFFF).count("1")


def _word(fmt, code):
    """An operand code as carried on a 32-bit chain (INT8 sign-extends, BF16 zero-extends)."""
    code = int(code)
    if fmt == "int8":
        return (code - 256 if code >= 128 else code) & 0xFFFFFFFF
    return code


def toggle_statistics(fmt, weights, tokens, depths):
    """Mean bit flips per word between consecutive words on each joining wire group."""
    rows, cols = weights.shape
    act = mean(_popcount(a ^ b) for t0, t1 in zip(tokens, tokens[1:] + tokens[:1]) for a, b in zip(t0, t1))
    wts = mean(_popcount(_word(fmt, weights[r, c]) ^ _word(fmt, weights[(r + 1) % rows, c]))
               for r in range(rows) for c in range(cols))
    partial = {}
    previous, accumulated = 0, [[0] * cols for _ in tokens]
    for k in depths:
        sums = [[column_reference(fmt, t[previous:k], [int(w) for w in weights[previous:k, c]], accumulated[i][c])
                 for c in range(cols)] for i, t in enumerate(tokens)]
        partial[str(k)] = mean(_popcount(a ^ b) for s0, s1 in zip(sums, sums[1:] + sums[:1])
                               for a, b in zip(s0, s1))
        previous, accumulated = k, sums
    return {"activation_bits": act, "weight_bits": wts, "partial_sum_bits_by_depth": partial}


def operand_toggles(fmt, capture, rows, columns, stages, latency, activity, depth_max=128):
    args = SimpleNamespace(format=fmt, rows=rows, columns=columns, tile_rows=1, tile_columns=1,
                           tile_latency=latency, pe_latency=stages, output_delay=stages,
                           operands=capture, stationary="weights", reference_netlist=None)
    hop, vertical, tile_columns = geometry(args)
    drain = vertical + tile_columns * hop
    count = max(128, drain + 34)
    width = WIDTH[fmt]
    digits = ((rows + columns) * width + 1 + 3 * columns + 3) // 4
    merged = {}
    with np.load(capture) as captured:
        for source in ("real", "random"):
            cases = []
            for index, measurement in enumerate(activity[source]):
                weights, tokens, provenance = case_operands(args, index, source, count)
                sha = hashlib.sha256()
                for word in case_stimulus(args, weights, tokens, width, drain):
                    sha.update(f"{word:0{digits}x}\n".encode())
                if sha.hexdigest() != measurement["stimulus_sha256"]:
                    raise ValueError(f"{source} case {index}: recorded stimulus differs from the operand replay")
                base = toggle_statistics(fmt, np.array(weights), tokens, [rows])
                extent = max(rows, depth_max)
                if source == "real":
                    site = provenance["site"]
                    start, column = provenance["row_origin"], provenance["column_origin"]
                    full_weights = captured[f"{site}.weight"]
                    x = captured[f"{site}.input"]
                    w, x = quantize(fmt, full_weights, bf16_bits_from_f32(full_weights), x)
                    extent = min(extent, w.shape[1] - start)
                    weights = w[column:column + columns, start:start + extent].T
                    tokens = x[:count, start:start + extent].tolist()
                else:
                    # The measured square is the first slice. Use the same distribution beyond it.
                    rng = np.random.default_rng(2000 + index)
                    weights = np.concatenate([weights, random_codes(fmt, rng, (extent - rows, columns))])
                    activation_extension = random_codes(fmt, rng, (count, extent - rows)).tolist()
                    tokens = [a + b for a, b in zip(tokens, activation_extension, strict=True)]
                depths = range(rows, extent + 1, rows)
                base["partial_sum_bits_by_depth"].update(
                    toggle_statistics(fmt, np.asarray(weights), tokens, depths)["partial_sum_bits_by_depth"])
                cases.append(base)
            common = set.intersection(*(set(c["partial_sum_bits_by_depth"]) for c in cases))
            merged[source] = {key: mean(c[key] for c in cases) for key in ("activation_bits", "weight_bits")}
            merged[source]["partial_sum_bits_by_depth"] = {
                depth: mean(c["partial_sum_bits_by_depth"][depth] for c in cases) for depth in sorted(common, key=int)}
    merged["source"] = ("Periodic transitions in recorded block operands; depth samples continue the captured "
                        "projections or the random distribution. All samples start at zero incoming partial sum.")
    return merged


def measured(activity, macs_per_cycle):
    out = {}
    for stimulus in ("real", "random"):
        cases = activity.get(stimulus)
        if not cases or any(type(case["mismatches"]) is not int or case["mismatches"]
                            or type(case["outputs_checked"]) is not int or case["outputs_checked"] <= 0
                            for case in cases):
            raise ValueError(f"{stimulus} gate equivalence failed")
        out[stimulus] = {
            "energy_pj_per_mac": mean(case["dynamic_pj_per_mac"] for case in cases),
            "weight_shift_pj_per_write": mean(case["shift_pj_per_write"] for case in cases),
            "idle_pj_per_cycle": mean(case["idle"]["dynamic_pj_per_cycle"] for case in cases),
            "leakage_w": mean(case["idle"]["power_w"]["total"]["leakage_w"] for case in cases),
            **internal_energy(cases, macs_per_cycle),
            "cases": len(cases), "outputs_checked": sum(case["outputs_checked"] for case in cases),
        }
    return out


def internal_energy(cases, macs_per_cycle):
    """OpenSTA cell-internal part of the MAC energy and of the clocked idle energy.

    The MAC energy of a case is its activity window above its idle window, per MAC; the internal part
    is the Internal group of the same two windows. Load switching is the remainder.
    """
    from vlsr.backends.openroad import window_internal_energy

    rows = [window_internal_energy(case, macs_per_cycle) for case in cases]
    fields = ("internal_pj_per_mac", "weight_shift_internal_pj_per_write", "idle_internal_pj_per_cycle")
    return {field: mean(row[field] for row in rows) for field in fields}


def cell(lib_text, name):
    """Area (um2) and clock-pin capacitance (fF) of a standard cell."""
    start = lib_text.index(f"cell ({name})")
    body = lib_text[start:start + 20000]
    area = float(re.search(r"area\s*:\s*([\d.]+)", body).group(1))
    ck = re.search(r'pin \(CK\)\s*\{.*?capacitance\s*:\s*([\d.]+)', body, re.S)
    return area, float(ck.group(1))


def block_record(record, operands, std_lib):
    key = record.name.removeprefix("block-")
    fmt, rows, columns, tile_latency, stages = key.split("-")
    rows, columns, tile_latency, stages = int(rows), int(columns), int(tile_latency), int(stages)
    if (record / "5_route_drc.rpt").read_text().strip():
        raise ValueError(f"{record}: detailed route has violations")
    with (record / "macro.sha256").open() as receipt:
        hashes = dict((name, digest) for digest, name in (line.split() for line in receipt))
    required = {"MeshBlock.lef", "MeshBlock.lib", "MeshBlock.v", "block-rtl.sha256", "block-point.txt",
                "image-sha256.txt", "capture-sha256.txt", "timing.json", "timing.json.setup.txt", "internal.json",
                "activity.json", "rtl-preflight.json", "5_route_drc.rpt", "simulator.txt", "pin-locations.tsv"}
    if hashes.keys() != required or any(
            hashlib.sha256((record / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
        raise ValueError(f"{record}: incomplete or modified routed block artifacts")
    if ((record / "image-sha256.txt").read_text().strip() != IMAGE_SIF
            or not (record / "simulator.txt").read_text().startswith("Verilator ")):
        raise ValueError(f"{record}: expected pinned Nangate45 image and Verilator")
    timing = json.loads((record / "timing.json").read_text())
    if ("OpenRCX SPEF" not in timing["parasitics"]
            or any(not math.isfinite(timing[key]) or timing[key] < 0
                   for key in ("certified_setup_slack_ns", "certified_hold_slack_ns"))
            or (record / "timing.json.setup.txt").read_text().strip()):
        raise ValueError(f"{record}: failed detailed-route timing signoff")
    internal = json.loads((record / "internal.json").read_text())
    pins, clock_cap = boundary((record / "MeshBlock.lib").read_text())
    dff_area, dff_ck = cell(std_lib, "DFF_X1")
    vdd = 1.1  # NangateOpenCellLibrary_typical nominal voltage
    capture_hashes = []
    for path in (operands, operands.with_suffix(".json")):
        with path.open("rb") as capture:
            capture_hashes.append(hashlib.file_digest(capture, "sha256").hexdigest())
    if (record / "capture-sha256.txt").read_text().splitlines() != capture_hashes:
        raise ValueError(f"{record}: operand capture differs from routed activity")
    rtl = json.loads((record / "rtl-preflight.json").read_text())
    activity = json.loads((record / "activity.json").read_text())
    summary = measured(activity, rows * columns)
    for stimulus in summary:
        def signature(cases):
            return [(c["stimulus_sha256"], c["outputs_checked"], c["mismatches"], c["retired_sha256"])
                    for c in cases]
        if signature(rtl[stimulus]) != signature(activity[stimulus]):
            raise ValueError(f"{record}: {stimulus} RTL and gate retirements differ")
        if stages:
            for original, routed in zip(rtl[stimulus], activity[stimulus], strict=True):
                proof = routed["stock_equivalence"]
                if (proof != original["stock_equivalence"] or proof["outputs_checked"] < 1
                        or proof["bubble_slots"] < 1 or proof["stock_retired_sha256"] != proof["candidate_retired_sha256"]):
                    raise ValueError(f"{record}: {stimulus} stock and pipelined arithmetic differ")
    return {
        "format": fmt, "rows": rows, "columns": columns, "tile_rows": 1, "tile_columns": 1,
        "tile_latency": tile_latency, "mac_pipeline_stages": stages,
        "core_width_um": timing["core_um"]["width"], "core_height_um": timing["core_um"]["height"],
        "macro_um": lef_size(record / "MeshBlock.lef"),
        "core_area_um2": timing["area_um2"]["core"], "cell_area_um2": timing["area_um2"]["std_cells"],
        "route_violations": 0, "setup_slack_ns": timing["certified_setup_slack_ns"],
        "hold_slack_ns": timing["certified_hold_slack_ns"],
        "certified_period_ps": timing["certified_period_ps"],
        "internal_min_period_ps": internal["internal_min_period_ps"],
        "internal_hold_slack_ns": internal["internal_hold_slack_ns"],
        "boundary": {**pins, "activation": {**pins["activation"], "bits": WIDTH[fmt]},
                     "partial_sum": {**pins["partial_sum"], "bits": ACCUMULATOR_BITS},
                     "weight": {**pins["weight"], "bits": ACCUMULATOR_BITS}},
        "clock_pin_cap_ff": clock_cap,
        "measured": summary,
        "boundary_toggles": operand_toggles(fmt, operands, rows, columns, stages, tile_latency, activity),
        "assembly": {"channel_um": CHANNEL_UM, "output_bits_per_column": pins["weight"]["output_pins"] // columns
                     + pins["control"]["output_pins"] // columns,
                     "edge_register_area_um2": dff_area,
                     "edge_register_clock_pj": dff_ck * 1e-3 * vdd * vdd,
                     "source": "physical/openroad/gemmini/make_assembly_config.py channel; Nangate45 DFF_X1 area "
                               "and CK pin capacitance at 1.1 V (clock-pin charge only)"},
        "sha256": {Path(name).name: digest for digest, name in (
            line.split(maxsplit=1) for line in (record / "hashes.txt").read_text().splitlines()
        )},
        "operands_sha256": capture_hashes[0],
        "operand_metadata_sha256": capture_hashes[1], "record_sha256": hashes,
        "openroad_version": timing["openroad_version"],
        "simulator_version": (record / "simulator.txt").read_text().strip(),
        "characterize": CHARACTERIZE.replace("FORMAT", fmt).replace("ROWS", str(rows))
                        .replace("COLUMNS", str(columns)).replace("TILE_LATENCY", str(tile_latency))
                        .replace("MAC_STAGES", str(stages)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("operands", type=Path)
    parser.add_argument("std_cell_lib", type=Path)
    parser.add_argument("records", type=Path, nargs="+")
    args = parser.parse_args()
    library = json.loads(args.library.read_text())
    std = args.std_cell_lib.read_text()
    blocks = {(b["format"], b["rows"], b["columns"], b["tile_latency"], b["mac_pipeline_stages"]): b
              for b in library["blocks"]}
    for record in args.records:
        entry = block_record(record, args.operands, std)
        blocks[(entry["format"], entry["rows"], entry["columns"], entry["tile_latency"],
                entry["mac_pipeline_stages"])] = entry
    library["blocks"] = [blocks[k] for k in sorted(blocks)]
    args.library.write_text(json.dumps(library, indent=1) + "\n")

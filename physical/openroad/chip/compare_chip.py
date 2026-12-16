"""Compare completed OpenROAD assembly records with a prediction for the same inspection."""

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

from collect_chip import CASES, require, read_completed, verify_database, verify_route  # noqa: E402
from make_chip import build, bump_cases, expected_database, power_pin_counts  # noqa: E402


def _row(name, model, reference, unit, note=""):
    error = model - reference
    return {"quantity": name, "model": model, "openroad": reference, "unit": unit, "signed_error": error,
            "rel_diff": error / reference if reference else None, "note": note}


def verify_inputs(ref, manifest, prediction, expected, blocks, segment_um):
    inputs = ref["inputs"]
    power_pins = power_pin_counts(blocks, segment_um)
    fields = {
        "die": prediction["die"],
        "inspect_sha256": prediction["inspect_sha256"],
        "bank_peak_power_w": prediction["bank"]["peak_power_w"],
        "power_pin_segment_um": segment_um,
        "power_pin_rectangles": sum(v[0] for v in power_pins.values()),
        "bank_clock_pin_cap_ff": prediction["bank_clock_pin_cap_ff"],
        "clock_ghz": prediction["clock_ghz"],
        "nets": len(expected["signal"]),
        "blocks": len(expected["macro"]),
        "compute_banks": len(expected["clock_sinks"]),
        "skipped_routes": [],
        "target_global_route_tile_um": expected["target_global_route_tile_um"],
        "assembly_die_bounds_um": [v / expected["dbu"] for v in expected["die"]],
        "assembly_core_bounds_um": [v / expected["dbu"] for v in expected["requested_core"]],
    }
    for field, value in fields.items():
        require(inputs.get(field) == value, f"assembly input {field} is {inputs.get(field)!r}, expected {value!r}")
    require(manifest["inspect_sha256"] == fields["inspect_sha256"], "completion receipt uses a different inspection")
    require(inputs["bumps"]["cases"] == bump_cases()["cases"], "assembly bump settings differ from the pad derivation")
    pads = prediction["power_grid"]["pads"]
    reference = inputs["bumps"]["cases"][0]
    require((reference["bump_dx_um"], reference["bump_size_um"]) == (pads["spacing_um"], pads["pad_um"]),
            "prediction uses a different pad lattice")
    verify_database(ref, expected, manifest["mode"], power_pins)


def verify_pair(segmented, unsegmented):
    for key in ("inspect_sha256", "openroad_sha256", "platform_sha256", "flow_scripts_sha256"):
        require(segmented[key] == unsegmented[key], f"IR pair differs in {key}")
    first, second = (row["flow_inputs_sha256"] for row in (segmented, unsegmented))
    # blocks.tcl carries the script location as well as the macro origins, so placement is compared through the
    # applied floorplan database instead of the file hash.
    shared = ("chip.v", "blocks.lib", "psm_sources.tcl", "constraint.sdc")
    require(all(first[name] == second[name] for name in shared), "IR pair differs in netlist or load")
    require(first["blocks.lef"] != second["blocks.lef"], "IR pair uses the same macro pin geometry")


def verified_pair(record, single_record, prediction, inspect, modes):
    require(prediction["schema"] == 2, "regenerate the prediction with the current chip derivation")
    inspect_bytes = inspect.read_bytes()
    if inspect.suffix == ".gz":
        inspect_bytes = gzip.decompress(inspect_bytes)
    require(hashlib.sha256(inspect_bytes).hexdigest() == prediction["inspect_sha256"],
            "prediction and inspection hashes differ")
    _, die, blocks, nets, _, _, _ = build(json.loads(inspect_bytes), prediction["die"])
    expected = expected_database(die, blocks, nets)
    ref, manifest = read_completed(record, modes)
    single, single_manifest = read_completed(single_record, ("ir", "full"))
    verify_inputs(ref, manifest, prediction, expected, blocks, segment_length(ref, record))
    verify_inputs(single, single_manifest, prediction, expected, blocks, 0)
    verify_pair(manifest, single_manifest)
    base, variant = ({k: v for k, v in r["floorplan_database"].items() if k != "power_pin"} for r in (ref, single))
    require(base == variant, "IR arms have different applied floorplans")
    return ref, single, manifest, expected


def segment_length(run, where):
    segment = run["inputs"].get("power_pin_segment_um")
    require(isinstance(segment, (int, float)) and math.isfinite(segment) and segment > 0,
            f"{where}: the segmented arm needs a positive power-pin segment length, found {segment!r}")
    return segment


def anchor_drops(anchor, prediction, blocks):
    """Drops of an archived finer IR solve. Its raw metrics must name the same inspection, pads and pin cuts."""
    anchor = Path(anchor)
    inputs = json.loads((anchor / "chip-inputs.json").read_text())
    segment = segment_length({"inputs": inputs}, anchor)
    require(inputs.get("inspect_sha256") == prediction["inspect_sha256"], f"{anchor}: different inspection")
    require(inputs.get("bumps", {}).get("cases") == bump_cases()["cases"], f"{anchor}: different bump settings")
    require(inputs.get("power_pin_rectangles") == sum(v[0] for v in power_pin_counts(blocks, segment).values()),
            f"{anchor}: power-pin rectangles do not match {segment:g} um cuts")
    cases, digests = {}, {}
    for tag in CASES:
        path = anchor / f"ir-{tag}.metrics.json"
        if not path.exists():
            continue
        metrics = json.loads(path.read_text())
        drops = {}
        for field in ("worst", "average"):
            values = [v for k, v in metrics.items() if k.startswith(f"design_powergrid__drop__{field}__net:VDD__")]
            require(len(values) == 1 and values[0] > 0, f"{path}: missing {field} VDD drop")
            drops[f"{field}_ir_drop_mv"] = values[0] * 1000
        cases[tag], digests[tag] = drops, hashlib.sha256(path.read_bytes()).hexdigest()
    require(cases, f"{anchor}: no IR metrics")
    return segment, cases, digests


def ir_discretization(ref, record, ladder, anchor, prediction, inspect):
    """VDD drop against the power-pin segment length, extrapolated to the assembly's segment length.

    PDNSim ties every pin rectangle of a macro to one terminal, so the factorization grows roughly with the square
    of the rectangle count. Shorter segments add terminals, and the worst drop falls about linearly with the segment
    length because each segment injects current in proportion to its length. With the two shortest measured lengths
    s1 < s2, the first-order estimate at the target length t is V(s1) - (V(s2) - V(s1)) (s1 - t) / (s2 - s1). The
    same estimate from the next pair (s2, s3) gives the spread. An archived solve at the target length, when given,
    is the measured check of the estimate."""
    _, _, blocks, _, _, _, _ = build(_inspection(inspect), prediction["die"])
    target = prediction["power_pin_segment_um"]
    points = {segment_length(ref, record): ref["power_grid"]["cases"]}
    single = read_completed(ref["_unsegmented"], ("ir", "full"))[1]
    for path in ladder:
        run, manifest = read_completed(path, ("ir", "full"))
        s = segment_length(run, path)
        require(s not in points, f"{path}: ladder segment lengths must be distinct")
        verify_inputs(run, manifest, prediction, ref["_expected"], blocks, s)
        verify_pair(manifest, single)
        points[s] = run["power_grid"]["cases"]
    require(min(points) >= target, f"measured segment lengths must not be shorter than the target {target:g} um")
    finer = None
    if anchor is not None:
        s, cases, digests = anchor_drops(anchor, prediction, blocks)
        require(s == target, f"{anchor}: the anchor must use the target segment length {target:g} um")
        finer = {"segment_um": s, "cases": cases, "metrics_sha256": digests}

    def estimate(pair, field):
        (s1, c1), (s2, c2) = pair
        return c1[field] - (c2[field] - c1[field]) * (s1 - target) / (s2 - s1)

    out = {}
    for tag in CASES:
        series = sorted((s, c[tag]) for s, c in points.items())
        case = {"target_segment_um": target,
                "series": [{"segment_um": s, "worst_ir_drop_mv": c["worst_ir_drop_mv"],
                            "average_ir_drop_mv": c["average_ir_drop_mv"]} for s, c in series]}
        for field in ("worst_ir_drop_mv", "average_ir_drop_mv"):
            measured = series[0][0] == target
            value = series[0][1][field] if measured else (estimate(series[:2], field) if len(series) > 1 else None)
            spread = None
            if not measured and len(series) > 2:
                spread = abs(value - estimate(series[1:3], field))
            entry = {"value": value, "basis": "measured" if measured else "first-order extrapolation",
                     "spread_mv": spread, "anchor_mv": None, "value_minus_anchor_mv": None}
            if finer and tag in finer["cases"]:
                entry["anchor_mv"] = finer["cases"][tag][field]
                if value is not None:
                    entry["value_minus_anchor_mv"] = value - entry["anchor_mv"]
            case[field] = entry
        out[tag] = case
    return {"cases": out, "anchor": finer}


def _inspection(inspect):
    data = Path(inspect).read_bytes()
    return json.loads(gzip.decompress(data) if Path(inspect).suffix == ".gz" else data)


def chip_summary(out):
    """The whole-die record: measured clock tree, global route and VDD drop, and the model error of each."""
    rows = {r["quantity"]: r for r in out["rows"]}
    errors = {name: {k: rows[name][k] for k in ("model", "openroad", "unit", "signed_error", "rel_diff", "note")}
              for name in rows}
    grid = out["ir_discretization"]["cases"]
    pick = lambda name: rows[name]["openroad"]
    return {
        "schema": 1, "scope": out["input_scope"], "inspect_sha256": out["inspect_sha256"],
        "openroad_version": out["openroad_version"],
        "clock_tree": {"rising_skew_ns": pick("rising clock skew"),
                       "rising_insertion_delay_ns": pick("rising clock insertion delay"),
                       "wire_mm": pick("clock tree wire"), "power_w": pick("clock tree power"),
                       "repeater_area_mm2": pick("clock repeater area")},
        "global_route": {"wirelength_mm": pick("global route wirelength (signal + clock)"),
                         "signal_wirelength_mm": pick("signal wirelength"),
                         "congestion": out["routing_diagnostics"]},
        "ir_drop_vdd": {tag: {"segment_um": c["target_segment_um"],
                              "worst_mv": c["worst_ir_drop_mv"]["value"], "average_mv": c["average_ir_drop_mv"]["value"],
                              "basis": c["worst_ir_drop_mv"]["basis"],
                              "worst_spread_mv": c["worst_ir_drop_mv"]["spread_mv"],
                              "average_spread_mv": c["average_ir_drop_mv"]["spread_mv"],
                              "worst_minus_anchor_mv": c["worst_ir_drop_mv"]["value_minus_anchor_mv"],
                              "average_minus_anchor_mv": c["average_ir_drop_mv"]["value_minus_anchor_mv"]}
                        for tag, c in grid.items()},
        "ir_discretization": out["ir_discretization"],
        "status": {"clock_tree_skew_and_insertion_delay": "measured", "global_route_wirelength_and_congestion": "measured",
                   "worst_ir_drop": "measured", "average_ir_drop": "measured; the analytical model has no average value",
                   "per_region_tiled_ir_solve": "not modelled"},
        "ir_method": ("PDNSim VDD solves of the whole die with macro power pins cut into segments of each measured "
                      "length, extrapolated to first order in segment length to the target length. The error bound "
                      "is worst_spread_mv and average_spread_mv: the difference between the estimates from the two "
                      "shortest and the next pair of segment lengths. worst_minus_anchor_mv compares the estimate "
                      "with the archived solve at the target length where one exists."),
        "model_error": errors,
        "clock_model": _clock_model(out["clock_diagnostics"]),
        "wall_seconds": {row["step"]: float(row["wall_seconds"]) for row in out["steps"]["flow"]},
    }


def _clock_model(diagnostics):
    model = diagnostics["model_at_applied_source_and_sink_positions"]
    return {"tolerance": diagnostics["tolerance"], "clock_buffers": model["clock_buffers"], "arms": model["segments"],
            "arrivals_ns": dict(zip(sorted(diagnostics["arrivals_ns"]), model["arrivals_ns"])),
            "buffer_cells": model["buffer_cells"], "repair_buffers": model["repair_buffers"],
            "openroad_buffer_cells": diagnostics["openroad_buffer_cells"], "method": model["method"]}


def ir_comparison(ref, single, prediction, discretization):
    rows, pairs = [], {}
    for tag, point in prediction["prediction"]["vdd_uniform_periodic_mv"].items():
        after = ref["power_grid"]["cases"][tag]
        before = single["power_grid"]["cases"][tag]
        at_target = discretization["cases"][tag]["worst_ir_drop_mv"]
        require(at_target["value"] is not None, f"IR case {tag}: no value at the target segment length")
        rows.append(_row(f"worst IR drop, VDD ({tag})", point, at_target["value"], "mV",
                         "Uniform periodic sheet against the finite tied-terminal solve "
                         f"({at_target['basis']} to {prediction['power_pin_segment_um']:g} um pin segments). "
                         "Includes the load-boundary difference."))
        pairs[tag] = {"unsegmented": before, "segmented": after,
                      "segmented_minus_unsegmented_mv": after["worst_ir_drop_mv"] - before["worst_ir_drop_mv"]}
    rows.append(_row("unsegmented worst IR drop, VDD (reference)", prediction["power_grid"]["unsegmented_pins"]["one_net_mv"],
                     pairs["reference"]["unsegmented"]["worst_ir_drop_mv"], "mV",
                     "Uniform strip injection and a midpoint terminal in the hand estimate."))
    return rows, pairs


def compare(record, single_record, prediction, inspect, *, pdn_only=False, ladder=(), anchor=None):
    modes = ("ir", "full") if pdn_only else ("full",)
    ref, single, manifest, expected = verified_pair(record, single_record, prediction, inspect, modes)
    discretization = ir_discretization({**ref, "_unsegmented": single_record, "_expected": expected}, record, ladder,
                                       anchor, prediction, inspect)
    ir_rows, ir_pair = ir_comparison(ref, single, prediction, discretization)
    out = {"reference": "OpenROAD", "input_scope": prediction["input_scope"],
           "inspect_sha256": manifest["inspect_sha256"],
           "openroad_version": (Path(record) / "openroad.txt").read_text().strip(),
           "power_pin_segment_um": segment_length(ref, record), "ir_discretization": discretization,
           "ir_segmentation_pair": ir_pair, "steps": ref["steps"], "steps_unsegmented": single["steps"]}
    if pdn_only:
        return {**out, "rows": ir_rows}
    verify_route(ref, expected)
    return {**out, **route_comparison(ref, expected, prediction, ir_rows)}


APPLIED_CLOCK = ("Model at the clock entry and bank pins the flow applied; the I/O placer chooses the entry, so the "
                 "floorplan-only prediction uses the die centre.")
CTS_CELL = "CLKBUF_X3"
CLOCK_TOLERANCE = {"insertion_delay_rel": 0.10, "skew_rel": 0.25, "wire_rel": 0.05}


def route_comparison(ref, expected, prediction, ir_rows):
    from noblewoods.chip_assembly import clock_distribution

    pred = prediction["prediction"]
    wiring = prediction["chip"]["global_wiring"]
    floorplan = prediction["chip"]["floorplan"]
    db = ref["routed_database"]
    scale = db["dbu"] * 1000
    x0, y0, x1, y1 = db["die"]
    die_area = (x1 - x0) * (y1 - y0) / scale ** 2
    macro_area = sum((c - a) * (d - b) for a, b, c, d in db["macro"].values()) / scale ** 2
    grt = ref["global_route"]
    signal_mm = sum(grt["net_lengths_dbu"][name] for name in expected["signal"]) / scale
    require(math.isclose(grt["wirelength_um"], ref["routed_wire_um"], rel_tol=1e-10), "routed wire summaries disagree")
    arrivals = ref["clock_arrivals_ns"]
    worst_arrival, skew = max(arrivals.values()), max(arrivals.values()) - min(arrivals.values())
    center = lambda box: ((box[0] + box[2]) / (2 * scale), (box[1] + box[3]) / (2 * scale))
    clock_geometry = clock_distribution([center(ref["clock_pin_boxes_dbu"][pin]) for pin in sorted(arrivals)],
                                        center(ref["clock_source_box_dbu"]), ref["inputs"]["clock_ghz"],
                                        [tuple(v / scale for v in box) for box in db["macro"].values()])
    rows = [
        _row("die area", floorplan["die_area_mm2"], die_area, "mm²", "OpenROAD includes the assembly clearance"),
        _row("placed block area", floorplan["block_area_mm2"], macro_area, "mm²"),
        _row("clock repeater area", pred["clock_repeater_area_mm2"], ref["clock_buffer_area_um2"] / 1e6, "mm²",
             "Model area includes the synthetic edge endpoints. OpenROAD uses CTS cells."),
        _row("global route wirelength (signal + clock)", wiring["total_wire_mm"], grt["wirelength_um"] / 1000, "mm"),
        _row("signal wirelength", wiring["signal_wire_mm"], signal_mm, "mm",
             "The router chooses its own path between the packed macro pins."),
        _row("clock tree wire", clock_geometry["wire_mm"], ref["clock_wire_um"] / 1000, "mm", APPLIED_CLOCK),
        _row("clock tree power", pred["clock_tree_dynamic_w"] + prediction["chip_clock_leakage_w"],
             ref["clock_tree_power_w"], "W",
             "Boundary difference: model includes synthetic drivers and receivers. OpenROAD sums inserted CTS cells and "
             "the nets they drive. The clock input port is external to that power sum."),
        _row("clock tree power at the applied entry", clock_geometry["dynamic_w"] + clock_geometry["leakage_w"],
             ref["clock_tree_power_w"], "W", APPLIED_CLOCK),
        _row("clock repair buffer power", clock_geometry["repair_w"],
             sum(w for cell, w in ref["clock_cell_power_w"].items() if cell != CTS_CELL), "W",
             f"Buffers other than the CTS {CTS_CELL} with the nets they drive. {APPLIED_CLOCK}"),
        _row("rising clock insertion delay", clock_geometry["insertion_delay_ns"], worst_arrival, "ns", APPLIED_CLOCK),
        _row("rising clock skew", clock_geometry["skew_ns"], skew, "ns", APPLIED_CLOCK),
    ]
    return {
        "rows": rows + ir_rows,
        "routing_diagnostics": {"model_rudy": wiring["tiles_over_capacity"], "openroad_wire_overflow": grt["wire_overflow"],
                                "openroad_via_overflow": grt["via_overflow"], "openroad_grid_dbu": grt["grid_patterns"]},
        "clock_diagnostics": {"source_box_dbu": ref["clock_source_box_dbu"], "sink_boxes_dbu": ref["clock_pin_boxes_dbu"],
                              "arrivals_ns": arrivals, "openroad_sink_capacitance_ff": ref["inputs"]["bank_clock_pin_cap_ff"],
                              "model_at_applied_source_and_sink_positions": clock_geometry,
                              "model_load": ("Each stage drives its wire into the next buffer's Liberty input or the "
                                             "bank pin; the branch buffer of a split drives both child arms' first "
                                             "segments."),
                              "model_buffer_cells": clock_geometry["buffer_cells"],
                              "openroad_buffer_cells": dict(sorted(Counter(ref["clock_cells"].values()).items())),
                              "openroad_cell_power_w": ref["clock_cell_power_w"],
                              "tolerance": CLOCK_TOLERANCE},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("record", type=Path)
    ap.add_argument("--unsegmented-record", required=True, type=Path)
    ap.add_argument("--pdn-only", action="store_true", help="compare only the fixed-macro VDD solves")
    ap.add_argument("--inspect", type=Path, default=REPO / "data" / "chip" / "hbm_floorplan_inspect.json.gz")
    ap.add_argument("--prediction", type=Path, default=REPO / "data" / "derivations" / "chip_grid.json")
    ap.add_argument("--ladder", type=Path, nargs="*", default=(),
                    help="completed IR records at coarser power-pin segment lengths")
    ap.add_argument("--anchor", type=Path, help="archived IR directory solved at a finer segment length")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--record-out", type=Path, help="write the whole-die summary (full comparison only)")
    args = ap.parse_args()
    try:
        out = compare(args.record, args.unsegmented_record, json.loads(args.prediction.read_text()), args.inspect,
                      pdn_only=args.pdn_only, ladder=args.ladder, anchor=args.anchor)
        if args.record_out:
            require(not args.pdn_only, "the whole-die summary needs the full comparison")
            summary = chip_summary(out)
    except (ValueError, KeyError, OSError) as exc:
        ap.error(str(exc))
    for row in out["rows"]:
        diff = "—" if row["rel_diff"] is None else f"{row['rel_diff']:+.2%}"
        print(f"{row['quantity']:<48} model {row['model']:>13.8g}  OpenROAD {row['openroad']:>13.8g}  "
              f"{row['unit']:<4} {diff:>9}  {row['note']}")
    for tag, case in out["ir_discretization"]["cases"].items():
        worst = case["worst_ir_drop_mv"]
        print(f"VDD worst drop ({tag}) at {case['target_segment_um']:g} um segments: {worst['value']} mV "
              f"({worst['basis']}), spread {worst['spread_mv']}, value minus anchor {worst['value_minus_anchor_mv']}")
    if args.json_out:
        args.json_out.write_text(json.dumps(out, indent=2) + "\n")
    if args.record_out:
        args.record_out.parent.mkdir(parents=True, exist_ok=True)
        args.record_out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

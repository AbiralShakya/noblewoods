"""Predict the OpenROAD chip assembly of the HBM floorplan die from the analytical whole-chip model, before the run.

Input: data/chip/hbm_floorplan_inspect.json.gz, the floorplan inspection the OpenROAD job
(physical/openroad/chip/run_chip.sh) assembles. The output, data/derivations/chip_grid.json, holds:

* the whole-chip model of that die (noblewoods.chip_model.whole_chip): floorplan, global wiring, clock tree and the
  power grid with each bank's peak power spread over its area;
* an illustration of PDNSim’s tied-terminal load: an explicit periodic mesh of the grid over a bank (metal7 straps, metal6
  block pins cut at the strap pitch, via6 arrays, pads at 0 V) whose load terminals are tied through 1 mOhm to one
  node (PDNSim's hard-macro model), over selected idealized placement phases, with the uniform-load mesh, the
  homogenised sheet and the hand formula beside it, one mesh of each load solved again by ngspice, and the pad-size
  and pad-spacing cases the job also runs;
* the drop the earlier, unsegmented pins would have given (hand formula), and a sweep of the pin segment length.

Nothing is fitted: the OpenROAD record is compared afterwards (physical/openroad/chip/compare_chip.py).
Run: python -m noblewoods.derivations.chip_grid
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from noblewoods._resources import resource_path

INSPECT = ("data", "chip", "hbm_floorplan_inspect.json.gz")
JSON_PATH = resource_path("data", "derivations", "chip_grid.json")
TERMINAL_PHASES_UM = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0)    # where a pin segment's centre falls between two straps
SEGMENT_SWEEP_UM = (30.0, 60.0, 150.0, 300.0)               # periodic cells small enough for a dense solve
SEGMENT_UM = 30.0                                           # the assembly's pin segment: the metal7 strap pitch


def load_inspect() -> Dict[str, Any]:
    with gzip.open(resource_path(*INSPECT), "rt") as fh:
        return json.load(fh)


def _banks(die):
    return {k: b for k, b in die["blocks"].items() if k.startswith("array/")}


def mesh_cases(tech, stack, pads, j, die, load, *, spacing_um=None, pad_um=None, segment_um=SEGMENT_UM):
    """Sample idealized pin and terminal phases and retain the extrema over those samples."""
    from noblewoods.chip_model import pad_cell_mesh

    pin = stack["power_grid"]["block_pins"]
    x_phases = sorted({round(b["x_mm"] * 1000 + pin["offset_um"], 6) for b in _banks(die).values()})
    rows = []
    for x0 in x_phases:
        for ty in TERMINAL_PHASES_UM:
            r = pad_cell_mesh(tech, stack, pads, j, pin_x0_um=x0, terminal_y0_um=ty, load=load,
                              spacing_um=spacing_um, pad_um=pad_um, segment_um=segment_um)
            rows.append({"pin_x0_um": x0, "terminal_y0_um": ty, "max_mv": r["max_v"] * 1e3, "mean_mv": r["mean_v"] * 1e3,
                         "sources": r["sources"], "cell_um": r["cell_um"]})
    worst = [r["max_mv"] for r in rows]
    return {"load": load, "max_mv": max(worst), "min_mv": min(worst), "phases": rows}


def derive(*, spice: bool = True, inspect_path: Optional[Path] = None) -> Dict[str, Any]:
    from noblewoods.chip_assembly import chip_overheads
    from noblewoods.chip_model import (bank_peak_power_w, block_drop, load_stack, over_block_sheet, pad_cell_mesh,
                                       pad_lattice, whole_chip)
    from silicon.links import cell_ir_drop_closed_form
    from silicon.tech import load_tech

    source = inspect_path or Path(resource_path(*INSPECT))
    raw = gzip.decompress(source.read_bytes()) if source.suffix == ".gz" else source.read_bytes()
    inspect = json.loads(raw)
    plan, logic = inspect["fabric"]["floorplan"], inspect["fabric"]["logic"]
    die_name = next(n for n, d in plan["dies"].items() if any(k.startswith("array/") for k in d["blocks"]))
    die = plan["dies"][die_name]
    tech, stack, pads = load_tech(stack_tech := load_stack()["tech"]), load_stack(), pad_lattice()
    clock = chip_overheads(plan, die_name, logic["matrix"]["clock_ghz"])["clock_tree"]
    chip = whole_chip(plan, die_name, clock, logic, stack_tech)
    power = bank_peak_power_w(logic)
    bank = next(iter(_banks(die).values()))
    area_um2 = bank["width_mm"] * bank["height_mm"] * 1e6
    vdd = stack["power_grid"]["vdd_v"]
    j = power / vdd / area_um2
    rx, ry = over_block_sheet(tech, stack)
    g = stack["power_grid"]

    # The earlier assembly: one rectangle per pin strip, PDNSim's terminal at its centre. Every strip carries the
    # same share of the bank current, injected uniformly along it by the strap vias and collected at the middle:
    # dV = r I L / 8.
    pin = g["block_pins"]
    strips = math.floor((bank["width_mm"] * 1000 - pin["offset_um"] - pin["width_um"]) / pin["pitch_um"]) + 1
    strip_len = bank["height_mm"] * 1000 - 2.0           # make_chip.py EDGE_UM at each end
    r6 = tech.layer(pin["layer"]).r_ohm_per_um * tech.layer(pin["layer"]).width_um / pin["width_um"]
    i_strip = power / vdd / strips
    unsegmented = {"strips": strips, "strip_um": strip_len, "i_strip_a": i_strip, "r_pin_ohm_per_um": r6,
                   "one_net_mv": r6 * i_strip * strip_len / 8 * 1e3,
                   "formula": "dV = r_pin I_strip L / 8 (uniform injection along the strip, collected at its centre)"}

    inspection_hash = hashlib.sha256(raw).hexdigest()
    fixture_hash = hashlib.sha256(gzip.decompress(Path(resource_path(*INSPECT)).read_bytes())).hexdigest()
    out: Dict[str, Any] = {
        "schema": 2, "input": "/".join(INSPECT) if inspect_path is None else source.name, "die": die_name, "openroad_flow": "physical/openroad/chip/run_chip.sh",
        "inspect_sha256": inspection_hash,
        "power_pin_segment_um": SEGMENT_UM, "bank_clock_pin_cap_ff": 1.421,
        "clock_ghz": clock["clock_ghz"],
        "input_scope": ("historical HBM fixture with provisional bank characterization"
                        if inspection_hash == fixture_hash
                        else "supplied floorplan inspection"),
        "bank": {"peak_power_w": power, "area_mm2": area_um2 / 1e6, "j_a_per_um2": j, "vdd_v": vdd,
                 "power_rule": "every mesh clocked, busiest format active, leakage (make_chip.py bank_power_w)"},
        "chip": chip, "chip_clock_leakage_w": clock["leakage_w"],
        "power_grid": {
            "sheet_ohm_sq": [rx, ry], "pads": pads,
            "hand_one_net_mv": cell_ir_drop_closed_form(rx, ry, pads["spacing_um"], pads["spacing_um"], pads["shape"],
                                                        pads["pad_um"], j) * 1e3,
            "homogenised_one_net_mv": block_drop(tech, stack, pads, power, area_um2 / 1e6)["max_one_net_mv"],
            "mesh_uniform": mesh_cases(tech, stack, pads, j, die, "uniform"),
            "mesh_star": mesh_cases(tech, stack, pads, j, die, "star"),
            "unsegmented_pins": unsegmented,
            "cases": {
                "pad_0.6x": {"pad_um": 0.6 * pads["pad_um"],
                             "mesh_star": mesh_cases(tech, stack, pads, j, die, "star", pad_um=0.6 * pads["pad_um"]),
                             "mesh_uniform": mesh_cases(tech, stack, pads, j, die, "uniform", pad_um=0.6 * pads["pad_um"])},
                "spacing_2x": {"spacing_um": 2 * pads["spacing_um"],
                               "mesh_star": mesh_cases(tech, stack, pads, j, die, "star", spacing_um=2 * pads["spacing_um"]),
                               "mesh_uniform": mesh_cases(tech, stack, pads, j, die, "uniform",
                                                          spacing_um=2 * pads["spacing_um"])},
            },
            "segment_sweep": [{"segment_um": s, **{k: v for k, v in mesh_cases(tech, stack, pads, j, die, "star",
                                                                             segment_um=s).items() if k != "phases"}}
                              for s in SEGMENT_SWEEP_UM],
            "stimulus": ("DC operating point: pads held at 0 V on the strap nodes they cover; the bank current J x cell "
                         "area sunk at the pin-segment terminals (uniform) or at one node tied to every terminal by "
                         "1 mOhm (star, PDNSim's hard-macro model); no window or strobe"),
        },
    }
    x0 = min(b["x_mm"] for b in _banks(die).values()) * 1000 + pin["offset_um"]
    out["power_grid"]["discretisation"] = [
        {"load": load, "strap_node_um": h,
         "max_mv": pad_cell_mesh(tech, stack, pads, j, pin_x0_um=x0, terminal_y0_um=10.0, load=load,
                                 node_um=h)["max_v"] * 1e3}
        for load in ("uniform", "star") for h in (5.0, 2.5, 1.25)]
    if spice:
        from noblewoods.derivations.pdn import _ngspice

        checks = []
        for load in ("uniform", "star"):
            r = pad_cell_mesh(tech, stack, pads, j, pin_x0_um=x0, terminal_y0_um=10.0, load=load)
            v, ver = _ngspice(r["netlist"])
            drops = [-x for k, x in v.items() if k.startswith("v(n")]
            checks.append({"load": load, "pin_x0_um": x0, "terminal_y0_um": 10.0, "nodes": r["nodes"],
                           "solver_max_mv": r["max_v"] * 1e3, "ngspice_max_mv": max(drops) * 1e3,
                           "rel_diff": r["max_v"] / max(drops) - 1.0, "ngspice": ver})
        out["power_grid"]["spice_check"] = checks
    case_geometry = {
        "reference": (pads["spacing_um"], pads["pad_um"]),
        **{tag: (case.get("spacing_um", pads["spacing_um"]), case.get("pad_um", pads["pad_um"]))
           for tag, case in out["power_grid"]["cases"].items()},
    }
    homologous_sheet = {
        tag: max(block_drop(tech, stack, pads, power, b["width_mm"] * b["height_mm"],
                            spacing_um=spacing, pad_um=pad)["max_one_net_mv"] for b in _banks(die).values())
        for tag, (spacing, pad) in case_geometry.items()
    }
    out["prediction"] = {
        "vdd_uniform_periodic_mv": homologous_sheet,
        "power_grid_note": ("Worst loaded bank in the uniform periodic VDD sheet. The finite PDNSim hard-macro solve "
                            "uses tied terminals, actual strap and pad placement and a perimeter ring. The explicit "
                            "meshes sample idealized phases. Their extrema describe only those examples."),
        "global_route_signal_wire_mm": chip["global_wiring"]["signal_wire_mm"],
        "clock_tree_wire_mm": clock["wire_mm"], "clock_tree_dynamic_w": clock["dynamic_w"],
        "clock_repeater_area_mm2": clock["repeater_area_mm2"],
        "clock_insertion_delay_ns": clock["insertion_delay_ns"],
        "clock_skew_ns": clock["skew_ns"],
    }
    return out


MARKDOWN_PATH = Path(__file__).resolve().parents[2] / "docs" / "design" / "CHIP_ASSEMBLY_NUMBERS.md"


def markdown(d: Dict[str, Any]) -> str:
    """The numbers docs/design/CHIP_ASSEMBLY.md cites, rendered from chip_grid.json."""
    f = lambda v, n=3: f"{v:.{n}g}"
    pg, chip, bank = d["power_grid"], d["chip"], d["bank"]
    fp, gw = chip["floorplan"], chip["global_wiring"]
    un = pg["unsegmented_pins"]
    lines = [
        "<!-- Generated by `python -m noblewoods.derivations.chip_grid` from data/derivations/chip_grid.json; "
        "do not edit. -->", "",
        "# Chip assembly: numbers", "",
        f"Die `{d['die']}` of `{d['input']}`: {fp['blocks']} blocks, {f(fp['die_mm'][0])} × {f(fp['die_mm'][1])} mm, "
        f"{fp['utilization']:.1%} placed. Bank peak power {f(bank['peak_power_w'])} W over {f(bank['area_mm2'])} mm² "
        f"(J = {f(bank['j_a_per_um2'])} A/µm² at {bank['vdd_v']} V).", "",
        "## Power grid over a bank (one net, VDD)", "",
        "| Model | Worst drop (mV) |", "| --- | --- |",
        f"| Hand formula, homogenised sheet, pad contact over its footprint | {f(pg['hand_one_net_mv'])} |",
        f"| Homogenised sheet, pad on the strap chord (`silicon.links.cell_ir_drop`; the evaluator's figure) | "
        f"{f(pg['homogenised_one_net_mv'])} |",
        f"| Explicit mesh, bank current spread over the pin segments | {f(pg['mesh_uniform']['min_mv'])}–"
        f"{f(pg['mesh_uniform']['max_mv'])} |",
        f"| Explicit mesh, pin segments tied to one node (PDNSim's macro model) | {f(pg['mesh_star']['min_mv'])}–"
        f"{f(pg['mesh_star']['max_mv'])} |",
        f"| One rectangle per pin, PDNSim's macro model (hand: r I L / 8; {un['strips']} strips, "
        f"{f(un['i_strip_a'] * 1e3)} mA each, {f(un['strip_um'])} µm) | {f(un['one_net_mv'], 4)} |", "",
        "Sheet " + f"r_x = {f(pg['sheet_ohm_sq'][0])} Ω/sq (metal7 straps), r_y = {f(pg['sheet_ohm_sq'][1])} Ω/sq "
        "(metal6 block pins). Ranges are over the placement phases of the pins and pin segments against the straps "
        "and pads in the illustrated periodic meshes.", "",
        "| Case (as the OpenROAD job) | Tied pins (mV) | Spread load (mV) |", "| --- | --- | --- |",
        f"| reference ({f(pg['pads']['pad_um'])} µm pads every {f(pg['pads']['spacing_um'])} µm) | "
        f"{f(pg['mesh_star']['min_mv'])}–{f(pg['mesh_star']['max_mv'])} | {f(pg['mesh_uniform']['min_mv'])}–"
        f"{f(pg['mesh_uniform']['max_mv'])} |"]
    for tag, c in pg["cases"].items():
        lines.append(f"| {tag} | {f(c['mesh_star']['min_mv'])}–{f(c['mesh_star']['max_mv'])} | "
                     f"{f(c['mesh_uniform']['min_mv'])}–{f(c['mesh_uniform']['max_mv'])} |")
    lines += ["", "| Pin rectangle (µm) | Tied pins, worst drop (mV) |", "| --- | --- |"]
    lines += [f"| {f(r['segment_um'])} | {f(r['min_mv'])}–{f(r['max_mv'])} |" for r in pg["segment_sweep"]]
    lines += ["", "| Check | Result |", "| --- | --- |"]
    lines += [f"| ngspice on the identical mesh ({c['load']}, {c['nodes']} nodes) | solver {f(c['solver_max_mv'], 6)} mV, "
              f"ngspice-{c['ngspice']} {f(c['ngspice_max_mv'], 6)} mV |" for c in pg.get("spice_check", [])]
    lines += [f"| strap node spacing {f(r['strap_node_um'])} µm ({r['load']}) | {f(r['max_mv'], 4)} mV |"
              for r in pg["discretisation"]]
    lines += ["", "## Global wiring and clock", "",
              f"{gw['wires']} wires on {gw['routes']} routes, {f(gw['signal_wire_mm'], 4)} mm of signal wire and "
              f"{f(gw['clock_wire_mm'])} mm of clock tree. Peak RUDY demand over capacity "
              f"{f(gw['peak_demand_over_capacity']['x'])} (horizontal), {f(gw['peak_demand_over_capacity']['y'])} "
              f"(vertical); tiles over capacity: {sum(gw['tiles_over_capacity'].values())}.", "",
              "| Family | Routes | Wires | Wire (mm) |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {v['routes']} | {v['wires']} | {f(v['wire_mm'], 4)} |" for k, v in gw["by_family"].items()]
    p = d["prediction"]
    lines += ["", "## Predictions for the assembly comparison", "",
              f"Uniform periodic VDD sheet, reference pads: {f(p['vdd_uniform_periodic_mv']['reference'])} mV. "
              f"Global wirelength {f(p['global_route_signal_wire_mm'] + p['clock_tree_wire_mm'], 4)} mm. "
              f"Clock tree {f(p['clock_tree_wire_mm'])} mm, {f(p['clock_tree_dynamic_w'] * 1e3)} mW dynamic, "
              f"skew {f(p['clock_skew_ns'])} ns.", ""]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inspect", type=Path, help="use a supplied full inspection JSON or gzip file")
    ap.add_argument("--output", type=Path, default=JSON_PATH)
    ap.add_argument("--no-spice", action="store_true", help="skip the ngspice mesh checks")
    args = ap.parse_args(argv)
    if args.inspect is not None and args.output == JSON_PATH:
        ap.error("--inspect requires a separate --output path")
    if not args.no_spice and shutil.which("ngspice") is None:
        ap.error("install ngspice on PATH for mesh verification or pass --no-spice for the grid prediction alone")
    data = derive(spice=not args.no_spice, inspect_path=args.inspect)
    args.output.write_text(json.dumps(data, indent=1, default=float) + "\n")
    if args.output == JSON_PATH:
        MARKDOWN_PATH.write_text(markdown(json.loads(json.dumps(data, default=float))))


if __name__ == "__main__":
    main()

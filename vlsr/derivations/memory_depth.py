"""Memory depth: SRAM macro tiling, intra-macro wiring, H-tree distribution, bank tiling and cache tags.

Report: docs/sections/MEMORY.md. Data: data/derivations/memory_depth.json (``python -m
vlsr.derivations.memory_depth --write-docs``). Inputs, all already in the repository:

* the OpenRAM FreePDK45 macro table (data/openram/freepdk45.json, vlsr.backends.openram);
* the bitcell pitch, pin layers and per-macro cell counts that physical/openram/intra_macro_wires.py read from
  OpenRAM 1.2.48's own cell library and generated netlists (data/openram/intra_macro/*.geometry.json), and its
  ngspice runs with and without the wires (data/openram/intra_macro/*.spice_*.json);
* the silicon tech card's wire R and C per um (silicon/presets/45nm_ptm.yaml metal M1-M3, NanGate45 LEF), its
  device units (C0, gamma) and its semi-global layer (the SRAM H-tree's layer);
* the 16 MiB tile pool of vlsr/presets/tile_derivations.py and its H-tree (openram.htree_distribution);
* CACTI 7 runs (data/cacti/cacti7_45nm.json) for its chosen subarray partition and bitline share;
* the tagged cache arithmetic of vlsr/cache_tier.py and the example examples/design/on_die_tagged_cache.yaml.

The wire increment uses the stated geometry and material inputs without fitting to the paired bench results.
The macro table and silicon card keep their own characterization bases. The logical efforts and parasitic delays
for tag comparison and LRU gates come from Sutherland, Sproull and Harris, *Logical Effort*, ch. 1, Tables 1.1–1.2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from vlsr.derivations import memory_spice_receipts as receipts

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "data" / "derivations" / "memory_depth.json"
GEOM_DIR = ROOT / "data" / "openram" / "intra_macro"
DOC_PATH = ROOT / "docs" / "sections" / "MEMORY.md"
OPENRAM_TECH = "freepdk45"
SILICON_TECH = "45nm"
# OpenRAM's FreePDK45 layer names -> the tech card's metal names (same FreePDK45 back end of line)
TECH_LAYER = {"m1": "M1", "m2": "M2", "m3": "M3", "m4": "M4"}
# Control nets that span every column of the bank, and how many of them charge per access (one each of p_en_bar
# and s_en (read) or w_en (write), plus one column-select line rising while another falls when the column changes)
CTRL_CHARGES_PER_ACCESS = 3
RC_STEP_50 = 4 / math.pi ** 2 * math.log(8 / math.pi)

# Logical effort g (per input) and parasitic delay p (multiples of p_inv) of static CMOS gates: Sutherland, Sproull
# and Harris, Logical Effort (1999), ch. 1, Table 1.1 (g: inverter 1, n-input NAND (n+2)/3, n-input NOR (2n+1)/3,
# multiplexer 2, 2-input XOR 4) and Table 1.2 (p: inverter 1, n-input NAND n, n-input NOR n, n-way mux 2n, XOR 4).
GATES = {"inv": (1.0, 1.0), "nand2": (4.0 / 3.0, 2.0), "nor2": (5.0 / 3.0, 2.0), "xnor2": (4.0, 4.0),
         "mux2": (2.0, 4.0)}


# ---------------------------------------------------------------------------------------------------------------
# Intra-macro wiring
# ---------------------------------------------------------------------------------------------------------------

def load_geometries() -> Dict[str, Dict[str, Any]]:
    out = {}
    for p in sorted(GEOM_DIR.glob("*.geometry.json")):
        out[p.name.split(".")[0]] = json.loads(p.read_text())
    return out


def segments(tech, geo: Dict[str, Any]) -> Dict[str, Any]:
    """Wire R and C of one cell pitch of bitline and wordline, and of one column-spanning control net.

    Bitlines and wordlines run on the cell's own pin layers (GDS labels), one cell pitch per cell; the control nets
    run across the bank on the tech's ``local`` routing layer. C is the quiet-neighbour total (ground + both
    couplings): in a read or write the neighbours of a bitline are a supply stripe and the complementary bitline,
    which stays at the precharge level while this one moves."""
    cell, counts = geo["cell"], geo["counts"]
    bl = tech.layer(TECH_LAYER[cell["pin_layers"]["bl"]])
    wl = tech.layer(TECH_LAYER[cell["pin_layers"]["wl"]])
    loc = tech.layer(tech.roles["local"])
    return {"bl_r_ohm": bl.r_ohm_per_um * cell["height_um"], "bl_c_ff": bl.c_total_ff_per_um * cell["height_um"],
            "wl_r_ohm": wl.r_ohm_per_um * cell["width_um"], "wl_c_ff": wl.c_total_ff_per_um * cell["width_um"],
            "ctrl_c_ff": loc.c_total_ff_per_um * cell["width_um"] * counts["cells_per_wordline"],
            "layers": {"bl": bl.name, "wl": wl.name, "ctrl": loc.name}, "tech": tech.name}


# Cells that discharge the bitline a read-0's output follows: OpenRAM's sense amplifier (sense_amp subcircuit) joins
# its latch nodes to the column's bitlines through PMOS isolation devices that stay on until s_en rises, so its
# output inverters follow the selected bitline, which one cell discharges.
DISCHARGE_CELLS = 1


def cell_current() -> Optional[Dict[str, Any]]:
    p = GEOM_DIR / "cell_read_current.json"
    return json.loads(p.read_text()) if p.exists() else None


def effective_read_current_ua(current, swing_v):
    """Integrate reciprocal current by trapezoid on the measured voltage axis."""
    elapsed_per_cap = 0.0
    remaining = swing_v
    if swing_v <= 0:
        raise ValueError("cell current: expected positive discharge voltage")
    for first, second in zip(current["sweep"], current["sweep"][1:]):
        step = first["v_bl"] - second["v_bl"]
        if step <= 0 or min(first["i_ua"], second["i_ua"]) <= 0:
            raise ValueError("cell current: expected descending voltage and positive current")
        used = min(remaining, step)
        a, b = 1 / first["i_ua"], 1 / second["i_ua"]
        elapsed_per_cap += used * (a + (a + (b - a) * used / step)) / 2
        remaining -= used
        if remaining <= 1e-12:
            return swing_v / elapsed_per_cap
    raise ValueError("cell current: requested discharge exceeds the characterized voltage range")


def intra_macro(entry: Dict[str, Any], geo: Dict[str, Any], tech, vdd: float, current) -> Dict[str, Any]:
    """Full-swing charging scenario for one bitline per pair, one wordline and three control nets.

    The full swing is motivated by one selected read-zero line in the parasitic-free
    256-word macro. Applying it to all columns, variants and writes is a study assumption.
    """
    s = segments(tech, geo)
    c, cell = geo["counts"], geo["cell"]
    c_bl = c["cells_per_bitline"] * s["bl_c_ff"]
    r_bl = c["cells_per_bitline"] * s["bl_r_ohm"]
    c_wl = c["cells_per_wordline"] * s["wl_c_ff"]
    r_wl = c["cells_per_wordline"] * s["wl_r_ohm"]
    n_bl = c["cols"] + 1
    e_bl = n_bl * c_bl * vdd ** 2 * 1e-3
    e_wl = c_wl * vdd ** 2 * 1e-3
    e_ctrl = CTRL_CHARGES_PER_ACCESS * s["ctrl_c_ff"] * vdd ** 2 * 1e-3
    added = e_bl + e_wl + e_ctrl
    b = entry["best"]
    array_um2 = c["cells_per_bitline"] * cell["height_um"] * c["cells_per_wordline"] * cell["width_um"]
    cells_um2 = c["rows"] * c["cols"] * cell["height_um"] * cell["width_um"]
    area_um2 = b["area_mm2"]["value"] * 1e6
    return {
        "macro": entry["name"], "cell": cell, "counts": c, "netlist_sha256": geo["netlist_sha256"], "vdd": vdd, "rows": c["rows"], "cols": c["cols"], "word_bits": entry["word_bits"],
        "words": entry["words"], "cells_per_bitline": c["cells_per_bitline"],
        "cells_per_wordline": c["cells_per_wordline"],
        "bitline_um": c["cells_per_bitline"] * cell["height_um"], "wordline_um": c["cells_per_wordline"] * cell["width_um"],
        "c_bitline_ff": c_bl, "c_wordline_ff": c_wl, "c_ctrl_ff": s["ctrl_c_ff"],
        "r_bitline_ohm": r_bl, "r_wordline_ohm": r_wl,
        "e_bitlines_pj": e_bl, "e_wordline_pj": e_wl, "e_ctrl_pj": e_ctrl, "e_added_pj": added,
        "read_pj_table": b["read_energy_pj"]["value"], "read_basis": b["read_energy_pj"]["basis"],
        "write_pj_table": b["write_energy_pj"]["value"],
        "read_pj_with_wires": b["read_energy_pj"]["value"] + added,
        "write_pj_with_wires": b["write_energy_pj"]["value"] + added,
        "read_pj_per_bit_with_wires": (b["read_energy_pj"]["value"] + added) / entry["word_bits"],
        "added_over_read": added / b["read_energy_pj"]["value"],
        "bitline_share_of_added": e_bl / added,
        "e_added_without_column_select_pj": added - e_ctrl / CTRL_CHARGES_PER_ACCESS,
        # First mode of the open-end distributed RC step response at the far end.
        "t_wordline_wire_ps": RC_STEP_50 * r_wl * c_wl * 1e-3,
        "t_bitline_wire_ps": RC_STEP_50 * r_bl * c_bl * 1e-3,
        "t_sense_added_ps": (c_bl * 1e3 * (vdd / 2) / (DISCHARGE_CELLS * effective_read_current_ua(current, vdd / 2))
                             if current and current["vdd"] == vdd else None),
        "array_area_um2": array_um2, "macro_area_um2": area_um2,
        "array_efficiency": cells_um2 / area_um2, "array_share_of_macro": array_um2 / area_um2,
        "segments": s,
    }


def regimes(intra: Dict[str, Dict[str, Any]], vdd: float, ic) -> Dict[str, Any]:
    """Compare open-ended wire propagation with a lumped-capacitance discharge estimate."""
    if not ic or not intra or ic["vdd"] != vdd:
        return {}
    any_r = next(iter(intra.values()))
    r_seg = any_r["segments"]["bl_r_ohm"]
    out = {"r_per_cell_ohm": r_seg, "i_cell_ua": effective_read_current_ua(ic, vdd / 2), "rows": {}}
    for name, dv in (("full_swing_trip", vdd / 2.0), ("low_swing_100mV", 0.1)):
        effective_i = effective_read_current_ua(ic, dv) * 1e-6
        per_row = RC_STEP_50 * r_seg * effective_i / dv
        out["rows"][name] = {"dv": dv, "ratio_per_row": per_row, "rows_for_10pct": 0.1 / per_row,
                             "effective_i_ua": effective_i * 1e6, "rows_for_equal": 1.0 / per_row,
                             "ratio_at_max_rows": per_row * max(r["cells_per_bitline"] for r in intra.values())}
    out["low_swing_bitline_energy_fraction"] = 0.1 / vdd
    return out


# ---------------------------------------------------------------------------------------------------------------
# H-tree
# ---------------------------------------------------------------------------------------------------------------

def htree_levels(side_x_mm: float, side_y_mm: float, n_leaves: int) -> Dict[str, Any]:
    """Binary H-tree over n_leaves equal tiles of a side_x x side_y region, split along the longer side first.

    A split of a side of length a puts the two children's centres a/4 from the parent's centre, so each level adds
    one arm of a/4 to every root-to-leaf path and 2^level arms to the tree."""
    if n_leaves < 1 or n_leaves & (n_leaves - 1):
        raise ValueError("n_leaves: expected a positive power of two")
    if not all(math.isfinite(side) and side > 0 for side in (side_x_mm, side_y_mm)):
        raise ValueError("region dimensions: expected positive finite lengths")
    levels, x, y = [], side_x_mm, side_y_mm
    n_lv = n_leaves.bit_length() - 1
    for j in range(n_lv):
        if x >= y:
            arm, x = x / 4.0, x / 2.0
            axis = "x"
        else:
            arm, y = y / 4.0, y / 2.0
            axis = "y"
        levels.append({"level": j + 1, "axis": axis, "arm_mm": arm, "arms": 2 ** (j + 1)})
    return {"levels": levels, "root_to_leaf_mm": sum(l["arm_mm"] for l in levels),
            "total_mm": sum(l["arm_mm"] * l["arms"] for l in levels), "leaf_mm": [x, y]}


def htree_study(regions_list=(1, 4, 16, 64, 256, 1024)) -> Dict[str, Any]:
    """The 16 MiB tile pool (vlsr/presets/tile_derivations.py) and its distribution H-tree, per region count."""
    from vlsr.backends import openram
    from vlsr.presets import tile_derivations as td
    from silicon.tech import load_tech

    tech = load_tech(td.SILICON_TECH)
    layer = tech.layer(tech.roles["semi_global"])
    base = td.sram(False)
    n_macros, active = base["n_macros"], base["active"]
    area = base["fields"]["area_mm2"]
    vdd = float(openram.load_table(td.OPENRAM_TECH)["conditions"]["vdd"])
    out = []
    for R in regions_list:
        if type(R) is not int or R <= 0 or n_macros % R or active % R:
            raise ValueError(f"regions: {R!r} must divide both installed and active macro counts")
        a_r = area / R
        side = math.sqrt(a_r)
        geo = htree_levels(side, side, n_macros // R)
        tree = openram.htree_distribution(a_r, td.SRAM_WORD_BITS, td.SRAM_BYTES / R, silicon_tech=td.SILICON_TECH,
                                          clock_ghz=td.SRAM_CLOCK_GHZ, activity=td.DATA_ACTIVITY, vdd=vdd)
        bits = td.SRAM_PORT_BITS // R
        e_mm = tree["link_energy_pj_per_bit"] / tree["length_mm"]
        # Contract: each subtree accepts at most ceil(active / arms) simultaneous words.
        # A tree serving arbitrary selections instead needs to carry every active word
        # that could originate in the subtree.
        leaves = n_macros // R
        active_words = active // R
        tracks_per_word = td.SRAM_WORD_BITS + tree["addr_bits"]
        widths = [
            {**l, "balanced_tracks": math.ceil(active_words / l["arms"]) * tracks_per_word,
             "any_selection_tracks": min(active_words, leaves // l["arms"]) * tracks_per_word}
            for l in geo["levels"]
        ]
        pitch_mm = layer.pitch_um * 1e-3
        by_axis = {
            axis: sum(l["balanced_tracks"] * l["arms"] * l["arm_mm"] * pitch_mm
                      for l in widths if l["axis"] == axis)
            for axis in ("x", "y")
        }
        wire_mm2 = sum(by_axis.values())
        # lock-step alternative: every active macro reads the same row, so one address (row in the macro + which of
        # the n_macros/active macro groups) is broadcast over the whole tree once per cycle
        words = td.SRAM_MACRO_KB * 1024 * 8 // td.SRAM_WORD_BITS
        bcast_bits = math.ceil(math.log2(words)) + math.ceil(math.log2(n_macros // active))
        e_steered = tree["link_energy_pj_per_bit"] * (tree["address_overhead"] - 1.0)
        e_bcast = bcast_bits * geo["total_mm"] * e_mm / bits
        # hand check: the wire's own charge alone, alpha/2 x c x l x V^2 per bit (no repeaters, no short circuit)
        hand_wire = td.DATA_ACTIVITY / 2.0 * layer.c_total_ff_per_um * tree["length_mm"] * 1e3 * vdd ** 2 * 1e-3
        out.append({
            "hand_wire_only_pj_per_bit": hand_wire,
            "model_over_hand_wire": tree["link_energy_pj_per_bit"] / hand_wire,
            "regions": R, "macros_per_region": n_macros // R, "region_area_mm2": a_r, "side_mm": side,
            "root_to_leaf_exact_mm": geo["root_to_leaf_mm"], "model_length_mm": tree["length_mm"],
            "model_over_exact": tree["length_mm"] / geo["root_to_leaf_mm"] if geo["root_to_leaf_mm"] else None,
            "tree_total_mm": geo["total_mm"], "levels": len(geo["levels"]),
            "distribution_pj_per_bit": tree["distribution_pj_per_bit"], "latency_ns": tree["distribution_latency_ns"],
            "data_wire_pj_per_bit": tree["link_energy_pj_per_bit"], "address_steered_pj_per_bit": e_steered,
            "address_broadcast_pj_per_bit": e_bcast, "broadcast_address_bits": bcast_bits,
            "addr_bits_steered": tree["addr_bits"], "bits_per_region": bits,
            "wire_area_mm2_per_region": wire_mm2, "layer_pair_fraction": wire_mm2 / (2.0 * a_r),
            "levels_and_widths": widths,
            "directional_layer_fraction": {axis: value / a_r for axis, value in by_axis.items()},
            "root_cut_tracks": widths[0]["balanced_tracks"],
            "root_cut_any_selection_tracks": widths[0]["any_selection_tracks"],
            "root_cut_capacity_tracks": math.floor(side / pitch_mm),
            "energy_pj_per_bit_total": base["macro_pj_per_bit"]["read"] + tree["distribution_pj_per_bit"],
        })
    return {"pool": {"capacity_bytes": td.SRAM_BYTES, "macro_kb": td.SRAM_MACRO_KB, "word_bits": td.SRAM_WORD_BITS,
                     "port_bits_per_cycle": td.SRAM_PORT_BITS, "clock_ghz": td.SRAM_CLOCK_GHZ,
                     "n_macros": n_macros, "active_macros": active, "area_mm2": area,
                     "service_verified": False, "target_bytes_per_second": td.SRAM_PORT_BITS * td.SRAM_CLOCK_GHZ * 1e9 / 8,
                     "unqualified_path": ["address routing and decode", "wired bank read and output load",
                                          "mux and steering", "repeated wires and competing routes",
                                          "capture and consumer intake"],
                     "macro_read_pj_per_bit": base["macro_pj_per_bit"]["read"], "activity": td.DATA_ACTIVITY,
                     "layer": layer.name, "layer_pitch_um": layer.pitch_um, "vdd": vdd},
            "regions": out}


def htree_real_data(regions_list=(1, 16)) -> Dict[str, Any]:
    """The pool's H-tree data wire at measured stream statistics beside the random-bit control.

    Weight activity and the energy Miller factor use the same measured streams and lane packing from
    data/derivations/link_coupling.json. KV and activation activity come from data/derivations/link_activity.json
    and use the independent-neighbour assumption (m = 1). The repeaters stay
    sized for the clock at the default delay Miller factor (miller_delay = 1) in every row, so only the charged
    energy moves; the steered address stays at the random-bit control. One more row sizes a repeated wire at the worst
    case real data shows (miller_delay = 2, link_coupling.md section 6) at random-data energy."""
    from vlsr.presets import tile_derivations as td
    from vlsr.backends import openram
    from silicon.links import characterize_link
    from silicon.tech import load_tech

    act = json.loads((ROOT / "data" / "derivations" / "link_activity.json").read_text())
    cpl = json.loads((ROOT / "data" / "derivations" / "link_coupling.json").read_text())
    by_fmt = act["evaluator"]["by_class_fmt"]
    streams = []
    for cls, fmt in (("weight", "int8"), ("weight", "fp8_e4m3"), ("weight", "bf16"), ("kv_cache", "bf16"),
                     ("activation", "bf16")):
        measured = cpl["detail"].get(cls, {}).get(fmt, {}).get("line/word_contiguous")
        if measured:
            alpha = measured["real"]["activity"]
            miller = measured["real"]["miller_energy"]
            basis = "link_coupling.json: line/word_contiguous real streams"
        else:
            alpha, basis = by_fmt[cls][fmt]["value"], by_fmt[cls][fmt]["basis"]
            miller = 1.0
        streams.append({"class": cls, "format": fmt, "activity": alpha, "activity_basis": basis,
                        "miller_energy": miller, "miller_measured": measured is not None})
    tech = load_tech(td.SILICON_TECH)
    lay = tech.roles["semi_global"]
    base = td.sram(False)
    vdd = float(openram.load_table(td.OPENRAM_TECH)["conditions"]["vdd"])
    out = []
    for R in regions_list:
        a_r = base["fields"]["area_mm2"] / R
        tree = openram.htree_distribution(a_r, td.SRAM_WORD_BITS, td.SRAM_BYTES / R, silicon_tech=td.SILICON_TECH,
                                          clock_ghz=td.SRAM_CLOCK_GHZ, activity=td.DATA_ACTIVITY, vdd=vdd)

        def link(activity, miller, miller_delay):
            return characterize_link("sram_htree", tech=td.SILICON_TECH, kind="wire_2d", layer=lay,
                                     length_mm=tree["length_mm"], clock_ghz=td.SRAM_CLOCK_GHZ, activity=activity,
                                     vdd=vdd, miller=miller, miller_delay=miller_delay)

        ctrl = link(0.5, 1.0, 1.0)
        addr = ctrl.energy_pj_per_bit * (tree["address_overhead"] - 1.0)
        rows = [{"class": "random-bit control", "format": "-", "activity": 0.5, "miller_energy": 1.0,
                 "data_pj_per_bit": ctrl.energy_pj_per_bit, "distribution_pj_per_bit": ctrl.energy_pj_per_bit + addr,
                 "latency_ns": ctrl.latency_ns}]
        for s in streams:
            activity_only = link(s["activity"], 1.0, 1.0).energy_pj_per_bit
            miller_only = link(0.5, s["miller_energy"], 1.0).energy_pj_per_bit
            ln = link(s["activity"], s["miller_energy"], 1.0)
            rows.append({**s, "data_pj_per_bit": ln.energy_pj_per_bit,
                         "activity_only_delta_pj_per_bit": activity_only - ctrl.energy_pj_per_bit,
                         "miller_only_delta_pj_per_bit": miller_only - ctrl.energy_pj_per_bit,
                         "interaction_delta_pj_per_bit": ln.energy_pj_per_bit - activity_only - miller_only
                         + ctrl.energy_pj_per_bit,
                         "distribution_pj_per_bit": ln.energy_pj_per_bit + addr, "latency_ns": ln.latency_ns})
        for r in rows:
            r["real_minus_control_pj_per_bit"] = r["distribution_pj_per_bit"] - rows[0]["distribution_pj_per_bit"]
            r["over_control"] = r["distribution_pj_per_bit"] / rows[0]["distribution_pj_per_bit"]
        worst = link(0.5, 1.0, 2.0)
        out.append({"regions": R, "length_mm": tree["length_mm"], "address_overhead": tree["address_overhead"],
                    "evaluator_distribution_pj_per_bit": tree["distribution_pj_per_bit"],
                    "address_pj_per_bit": addr, "rows": rows,
                    "worst_case_timing": {"miller_delay": 2.0, "data_pj_per_bit": worst.energy_pj_per_bit,
                                          "distribution_pj_per_bit": worst.energy_pj_per_bit
                                          * tree["address_overhead"], "latency_ns": worst.latency_ns,
                                          "over_control": worst.energy_pj_per_bit / ctrl.energy_pj_per_bit}})
    return {"packing": cpl["evaluator"]["packing"], "regions": out}


HTREE_SPICE_PATH = ROOT / "data" / "derivations" / "memory_htree_spice.json"


def htree_wire_bench(region, pool, miller):
    """Build an exact geometric repeated-line case from one analytical design."""
    from silicon.links import design_link, resolve_params
    from silicon.spice_gen import link_bench
    from silicon.tech import load_tech

    tech = load_tech(SILICON_TECH)
    kind = "wire_2d"
    params = resolve_params(tech, kind, {
        "layer": pool["layer"], "length_mm": region["root_to_leaf_exact_mm"],
        "clock_ghz": pool["clock_ghz"], "activity": pool["activity"], "vdd": pool["vdd"],
        "miller": miller, "miller_delay": miller, "corner": "TT", "include_boundary_ff": False,
    })
    design = design_link(tech, kind, params)
    bench = link_bench(tech, kind, params, design)
    return design, bench


def htree_spice_check(out: Path, *, prepare_only: bool = False) -> None:
    """Write fixed-size decks and receipts for quiet and opposite switching neighbors."""
    from silicon.spice_gen import QUIET_TOLERANCE
    from silicon.spice_runner import _fullswing_result, ngspice_version, run_bench

    study = htree_study((16, 1))
    out.mkdir(parents=True, exist_ok=False)
    for region in study["regions"]:
        for miller in (1, 2):
            design, bench = htree_wire_bench(region, study["pool"], miller)
            # Preserve sizes while allowing enough time for the slowest edge to settle.
            bench = bench.rebuild(2 * design.delay_ps)
            deck = bench.ngspice()
            name = f"regions-{region['regions']}-miller-{miller}"
            (out / f"{name}.cir").write_text(deck)
            receipt = {
                "regions": region["regions"], "length_mm": region["root_to_leaf_exact_mm"],
                "corner": bench.netlist.corner, "vdd": bench.vdd, "clock_period_ps": bench.t_clk_ps,
                "delay_boundary": "50% source inverter input to 50% loaded receiver output",
                "energy_boundary": "one victim 0→1→0 cycle, source input charge included, leakage removed",
                "boundary_flops": False, "miller": miller, "plan": bench.plan,
                "deck_sha256": hashlib.sha256(deck.encode()).hexdigest(),
                "card_sha256": {Path(file).name: hashlib.sha256(Path(file).read_bytes()).hexdigest()
                                for file in bench.netlist.tech.card.files},
                "analytical_delay_ps": design.delay_ps,
                "analytical_energy_pj_per_cycle": 2 * design.e_toggle_pj,
                "command": ["ngspice", "-b", f"{name}.cir"],
            }
            if not prepare_only:
                measures = run_bench(bench)
                measured = _fullswing_result(bench, measures, bench.netlist.tech)
                settled = all(abs(measures[a] - measures[b]) <= QUIET_TOLERANCE *
                              max(abs(measures[a]), abs(measures[b])) for a, b in bench.plan["quiet_pairs"])
                qualified = (settled and measured.delay_ps <= bench.plan["phase_ps"] / 4 and
                             all(math.isfinite(value) for value in measures.values()) and
                             0 < measures["t_r"] and 0 < measures["t_f"] and measured.e_dyn_cycle_pj > 0)
                receipt.update(ngspice=ngspice_version(), measured=measures,
                               spice_delay_ps=measured.delay_ps, spice_energy_pj_per_cycle=measured.e_dyn_cycle_pj,
                               qualified=qualified)
            (out / f"{name}.json").write_text(json.dumps(receipt, indent=1) + "\n")
            if not prepare_only and not qualified:
                raise ValueError(f"{name}: SPICE windows or measurements failed qualification")


# ---------------------------------------------------------------------------------------------------------------
# Bank tiling
# ---------------------------------------------------------------------------------------------------------------

def bank_tiling(intra: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Every characterized 1rw macro shape as the 16 MiB tile pool (same port width, clock and one H-tree region),
    with and without the intra-macro wires, plus CACTI 7's own choice of subarrays for 16 MiB."""
    from vlsr.backends import openram
    from vlsr.presets import tile_derivations as td

    table = openram.load_table(td.OPENRAM_TECH)
    vdd = float(table["conditions"]["vdd"])
    rows = []
    for e in table["macros"]:
        if e["ports"] != "1rw":
            continue
        kb = e["capacity_bytes"] / 1024.0
        rec = {"macro": e["name"], "words": e["words"], "word_bits": e["word_bits"], "rows": e["rows"],
               "cols": e["cols"], "macro_kb": kb}
        try:
            args = (td.OPENRAM_TECH, td.SRAM_BYTES, kb, e["word_bits"], td.SRAM_PORT_BITS, td.SRAM_CLOCK_GHZ)
            opts = dict(charge="read", leakage=td.SRAM_LEAKAGE, temp_c=td.SRAM_JUNCTION_C)
            zero = {"distribution_pj_per_bit": 0.0, "distribution_latency_ns": 0.0, "distribution_area_mm2": 0.0}
            bare = openram.sram_level_breakdown(*args, **opts, **zero)
            area = bare["fields"]["area_mm2"]
            tree = openram.htree_distribution(area, e["word_bits"], td.SRAM_BYTES, silicon_tech=td.SILICON_TECH,
                                              clock_ghz=td.SRAM_CLOCK_GHZ, activity=td.DATA_ACTIVITY, vdd=vdd)
        except (ValueError, LookupError) as exc:
            rec["excluded"] = str(exc).split("\n")[0][:160]
            rows.append(rec)
            continue
        m = bare["macro_pj_per_bit"]["read"]
        im = intra.get(e["name"])
        add = im["e_added_pj"] / e["word_bits"] if im else None
        rec.update(n_macros=bare["n_macros"], area_mm2=area, macro_pj_per_bit=m,
                   htree_mm=tree["length_mm"], htree_pj_per_bit=tree["distribution_pj_per_bit"],
                   total_pj_per_bit=m + tree["distribution_pj_per_bit"],
                   intra_wire_pj_per_bit=add,
                   total_with_wires_pj_per_bit=(m + add + tree["distribution_pj_per_bit"]) if add is not None else None,
                   array_efficiency=im["array_efficiency"] if im else None,
                   basis=bare["macro"]["basis"]["read_energy_pj"])
        rows.append(rec)
    ok = [r for r in rows if "excluded" not in r]
    best = min(ok, key=lambda r: r["total_pj_per_bit"])["macro"] if ok else None
    okw = [r for r in ok if r["total_with_wires_pj_per_bit"] is not None]
    best_w = min(okw, key=lambda r: r["total_with_wires_pj_per_bit"])["macro"] if okw else None
    cacti = []
    data = json.loads((ROOT / "data" / "cacti" / "cacti7_45nm.json").read_text())
    for r in data["results"]:
        i = r["inputs"]
        if r.get("returncode") != 0:
            continue
        res = r["results"]
        comp = res.get("read_energy_components_nj") or {}
        tot = res["read_energy_nj"]
        bl = (comp.get("bitlines", 0.0) + comp.get("precharge", 0.0))
        cacti.append({"name": r["name"], "capacity_bytes": i["capacity_bytes"], "word_bits": i["word_bits"],
                      "banks": i["banks"], "ndwl": res.get("ndwl"), "ndbl": res.get("ndbl"), "nspd": res.get("nspd"),
                      "area_efficiency_pct": res.get("area_efficiency_pct"),
                      "bitline_precharge_share": bl / tot if tot else None,
                      "htree_share": comp.get("htree", 0.0) / tot if tot else None,
                      "read_pj": tot * 1e3})
    return {"shapes": rows, "best_without_wires": best, "best_with_wires": best_w, "cacti": cacti}


# ---------------------------------------------------------------------------------------------------------------
# Cache tags
# ---------------------------------------------------------------------------------------------------------------

def tag_geometry(capacity: int, line_bytes: int, ways: int, address_bits: int,
                 state_word_bits: int = 64) -> Dict[str, Any]:
    """The tag/state row of vlsr/cache_tier.py: tag = address - set index - line offset; per way the tag, a
    valid and a dirty bit and an exact LRU rank of ceil(log2 ways) bits."""
    for field, value in (("line_bytes", line_bytes), ("ways", ways), ("capacity", capacity)):
        if type(value) is not int or value < 1 or value & (value - 1):
            raise ValueError(f"{field}: expected a positive power of two")
    if capacity < line_bytes * ways:
        raise ValueError("capacity: must fit at least one full set")
    if type(address_bits) is not int or type(state_word_bits) is not int or state_word_bits < 1:
        raise ValueError("address_bits and state_word_bits: expected integer widths and a positive state word")
    sets = capacity // (line_bytes * ways)
    tag = address_bits - (sets.bit_length() - 1) - (line_bytes.bit_length() - 1)
    if tag < 1:
        raise ValueError("address_bits: must leave at least one tag bit")
    rank = (ways - 1).bit_length()
    state = ways * (tag + 2 + rank)
    return {"capacity_bytes": capacity, "line_bytes": line_bytes, "ways": ways, "sets": sets, "tag_bits": tag,
            "rank_bits": rank, "state_bits_per_set": state, "state_words": math.ceil(state / state_word_bits),
            "overhead_vs_data": state / (ways * line_bytes * 8)}


def _gate_c(tech, kind: str, fanout_c0: float) -> float:
    """Switched capacitance (in C0) of one minimum gate's output node: its parasitic p*gamma plus what it drives."""
    g, p = GATES[kind]
    return p * tech.units.gamma + fanout_c0


def tag_logic(tech, tag_bits: int, ways: int, vdd: float, activity: float) -> Dict[str, Any]:
    """Gate-capacitance subtotal for a valid-gated tag comparator, encoder and partial LRU logic."""
    if type(ways) is not int or ways < 1 or ways & (ways - 1):
        raise ValueError("ways: expected a positive power of two")
    if type(tag_bits) is not int or tag_bits < 1:
        raise ValueError("tag_bits: expected a positive integer")
    if not math.isfinite(vdd) or vdd <= 0 or not math.isfinite(activity) or not 0 <= activity <= 1:
        raise ValueError("tag logic: expected positive finite voltage and activity from 0 to 1")
    c0 = tech.units.c_in_ff
    gi = {k: v[0] for k, v in GATES.items()}
    r = (ways - 1).bit_length()
    nodes: Dict[str, float] = {}
    # AND reduction of all XNOR outputs plus a valid input. The match output drives
    # one NOR input per encoded 1 in its way number (two-way case: one output load).
    t = tag_bits
    compare_input = t * (2 * gi["xnor2"] + _gate_c(tech, "xnor2", gi["nand2"]))
    internal = (t - 1) * (_gate_c(tech, "nand2", gi["inv"]) + _gate_c(tech, "inv", gi["nand2"]))
    nodes["tag_compare"] = ways * (compare_input + internal + gi["nand2"] +
                                   _gate_c(tech, "nand2", gi["inv"]) + _gate_c(tech, "inv", 0.0))
    encoded_fanout = gi["nor2"] if ways >= 4 else 0.0
    nodes["hit_encode"] = sum(way.bit_count() * encoded_fanout for way in range(ways))
    if ways >= 4:
        nodes["hit_encode"] += r * ((ways // 2 - 1) * _gate_c(tech, "nor2", gi["inv"]) +
                                    (ways // 2 - 2) * _gate_c(tech, "inv", gi["nor2"]) +
                                    _gate_c(tech, "inv", 0.0))
    lru_way = r * (2 * gi["xnor2"] + _gate_c(tech, "xnor2", gi["nand2"]))
    lru_way += 2 * r * _gate_c(tech, "nand2", gi["nand2"])
    lru_way += r * (_gate_c(tech, "xnor2", gi["mux2"]) + _gate_c(tech, "nand2", gi["inv"]) + _gate_c(tech, "inv", gi["xnor2"]))
    lru_way += r * _gate_c(tech, "mux2", 0.0)
    nodes["lru_update"] = ways * lru_way
    gates = ways * (3 * t) + r * max(ways // 2 - 1, 0) * 2 + ways * r * 7
    tot = sum(nodes.values())
    e = {k: activity / 2.0 * v * c0 * vdd ** 2 * 1e-3 for k, v in nodes.items()}
    return {"c0_ff": c0, "gamma": tech.units.gamma, "switched_c_ff": {k: v * c0 for k, v in nodes.items()},
            "energy_pj": e, "energy_pj_total": sum(e.values()), "gates": gates, "activity": activity, "vdd": vdd,
            "total_c_ff": tot * c0}


def tag_study() -> Dict[str, Any]:
    """The example tagged cache (examples/design/on_die_tagged_cache.yaml) priced as cache_tier does, with the
    lookup's control budget beside the derived tag-compare and LRU logic, and the tag overhead over line sizes."""
    from vlsr.design import inspect_config
    from silicon.tech import load_tech

    example = inspect_config(ROOT / "examples" / "design" / "on_die_tagged_cache.yaml")
    tier = next(t for t in example["memory"] if t["kind"] == "cache")
    circuit = tier["cache_array"]
    cfg = circuit["geometry"]
    tags, data = circuit["tag_macro"], circuit["data_macro"]
    cap = int(tier["capacity_bytes"])
    tag_width, data_width = tags["word_bits"], data["word_bits"]
    g = tag_geometry(cap, cfg["line_bytes"], cfg["ways"], circuit["address_bits"], tag_width)
    tech = load_tech(SILICON_TECH)
    logic = tag_logic(tech, g["tag_bits"], cfg["ways"], tech.vdd_nom, 0.5)
    cases = [{"activity": a, "gate_size_multiple": size,
              "pj_per_lookup": logic["energy_pj_total"] * a / logic["activity"] * size}
             for a in (0.0, 0.5, 1.0) for size in (1, 2)]
    ctrl = circuit["control"]
    state_rw = g["state_words"] * (tags["read_energy_pj"] + tags["write_energy_pj"])
    data_words = cfg["line_bytes"] * 8 // data_width
    sweep = []
    for line in (32, 64, 128, 256):
        for ways in (1, 4, 8, 32):
            for capk in (2, 64, 2048):
                capacity = capk * 1024
                if capacity < line * ways:
                    continue
                gg = tag_geometry(capacity, line, ways, circuit["address_bits"] if capk == 2 else 40)
                if gg["tag_bits"] >= 1:
                    sweep.append(gg)
    return {"example": {"capacity_bytes": cap, **cfg, "address_bits": circuit["address_bits"],
                        "tag_word_bits": tag_width, "data_word_bits": data_width,
                        "geometry": g, "tag_macro": {k: tags[k] for k in ("read_energy_pj", "write_energy_pj",
                                                                         "area_mm2", "clk_to_dout_ns", "basis")},
                        "data_macro_read_pj": data["read_energy_pj"], "data_words_per_line": data_words,
                        "state_read_write_pj": state_rw, "control_budget_pj": ctrl["energy_pj_per_request"],
                        "control_source": ctrl["source"], "lookup_pj_as_charged": circuit["lookup_pj"],
                        "derived_logic": logic, "counted_gate_sensitivity": cases,
                        "state_and_partial_logic_pj": state_rw + logic["energy_pj_total"],
                        "line_read_pj": data_words * data["read_energy_pj"]},
            "sweep": sweep}


# ---------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------

def derive(spice_directories=()) -> Dict[str, Any]:
    from vlsr.backends import openram
    from silicon.tech import load_tech

    tech = load_tech(SILICON_TECH)
    table = openram.load_table(OPENRAM_TECH)
    vdd = float(table["conditions"]["vdd"])
    geos = load_geometries()
    current = cell_current()
    intra = {}
    for e in table["macros"]:
        if e["name"] in geos:
            intra[e["name"]] = intra_macro(e, geos[e["name"]], tech, vdd, current)
    inputs = [ROOT / name for name in (
        "data/openram/freepdk45.json", "data/cacti/cacti7_45nm.json",
        "data/derivations/link_activity.json", "data/derivations/link_coupling.json",
        "silicon/presets/45nm_ptm.yaml", "silicon/presets/45nm_freepdk45_vtl.yaml",
        "silicon/presets/45nm_freepdk45_vtl.calibration.yaml", "silicon/links.py", "silicon/tech.py",
        "silicon/spice_gen.py", "silicon/spice_runner.py", "silicon/netlist.py",
        "examples/design/on_die_tagged_cache.yaml", "examples/design/on_die_tagged_cache.json",
        "vlsr/backends/openram.py", "vlsr/derivations/memory_figures.py",
        "vlsr/derivations/figure_style.py", "physical/openram/intra_macro_wires.py",
        "vlsr/derivations/memory_spice_receipts.py",
    )]
    inputs.extend([Path(__file__), Path(tech.path), *map(Path, tech.card.files)])
    inputs.extend(sorted(GEOM_DIR.glob("*.json")))
    if HTREE_SPICE_PATH.exists():
        inputs.append(HTREE_SPICE_PATH)
    any_geo = next(iter(geos.values()), {})
    runs = receipts.spice_runs(GEOM_DIR)
    for directory in spice_directories:
        runs.extend(receipts.spice_runs(directory))
    pairs, statuses = receipts.pair_runs(intra, runs)
    return {
        "schema": "vlsr.derivations.memory_depth/1",
        "provenance": {"input_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in inputs},
                       # The engine's own modules by name: they change for reasons of their own, and what they do to these numbers shows in the numbers.
                       "engine": ["vlsr/cache_tier.py", "vlsr/design.py", "vlsr/presets/tile_derivations.py"],
                       "openram_table": "data/openram/freepdk45.json",
                       "geometry": sorted(p.name for p in GEOM_DIR.glob("*.geometry.json")),
                       "spice": sorted(p.name for p in GEOM_DIR.glob("*.spice_*.json")),
                       "silicon_tech": tech.name, "cell": any_geo.get("cell"),
                       "cell_read_current": current},
        "intra_macro": intra,
        "spice_check": receipts.spice_check(intra, pairs),
        "spice_receipts": statuses,
        "regimes": regimes(intra, vdd, current),
        "bitlines_only": receipts.bitlines_only_check(intra, pairs),
        "htree": htree_study(),
        "htree_real_data": htree_real_data(),
        "htree_spice": json.loads(HTREE_SPICE_PATH.read_text()) if HTREE_SPICE_PATH.exists() else None,
        "bank_tiling": bank_tiling(intra),
        "tags": tag_study(),
    }


# ---------------------------------------------------------------------------------------------------------------
# Report tables
# ---------------------------------------------------------------------------------------------------------------

def _f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if x == 0:
        return "0"
    return f"{x:.{nd}g}"


def _pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def _summary(d: Dict[str, Any]) -> str:
    out = []
    im = list(d["intra_macro"].values())
    if im:
        lo = min(im, key=lambda r: r["added_over_read"])
        hi = max(im, key=lambda r: r["added_over_read"])
        out.append(f"* **Intra-macro wires.** The bitline, wordline and control-net wire the netlists leave out adds "
                   f"{_f(min(r['e_added_pj'] for r in im))}-{_f(max(r['e_added_pj'] for r in im))} pJ per access to the "
                   f"{len(im)} single-port macros, {_pct(lo['added_over_read'])} ({lo['words']} x {lo['word_bits']}) to "
                   f"{_pct(hi['added_over_read'])} ({hi['words']} x {hi['word_bits']}) of the table's read energy; "
                   f"{_pct(min(r['bitline_share_of_added'] for r in im))} or more of it is bitline. Array efficiency "
                   f"{_pct(min(r['array_efficiency'] for r in im))}-{_pct(max(r['array_efficiency'] for r in im))}.")
    for r in d["spice_check"]:
        x = r["primary_window"]
        if r.get("predicted_added_pj"):
            out.append(f"* **SPICE, {r['macro'].replace('freepdk45_', '')}, T = {_f(r['period_ns'], 4)} ns, edge "
                       f"{_f(r['edge_ps'])} ps:** the wires add {_f(x['d_read_pj'])} pJ per read and "
                       f"{_f(x['d_write_pj'])} pJ per write against {_f(r['predicted_added_pj'])} pJ estimated "
                       f"(measured / estimated {_f(r['read_ratio_measured_over_predicted'])}, "
                       f"{_f(r['write_ratio_measured_over_predicted'])}); clk->dout {_f(x['base']['clk_to_dout_ns'])} -> "
                       f"{_f(x['wire']['clk_to_dout_ns'])} ns; sampled output bit in every read "
                       f"{'correct' if x['base']['all_reads_correct'] and x['wire']['all_reads_correct'] else 'NOT correct'}.")
    for r in d["spice_check"]:
        if r.get("measured_dt_dout_ps") is not None and r["period_ns"] == min(
                x["period_ns"] for x in d["spice_check"] if x["macro"] == r["macro"]) and r["edge_ps"] == 5.0:
            out.append(f"* **Delay, {r['macro'].replace('freepdk45_', '')}:** the wires slow clk->dout by "
                       f"{_f(r['measured_dt_dout_ps'])} ps in ngspice; the hand estimate (the bitline's added charge to the "
                       f"output's trip through one cell) gives {_f(r['predicted_dt_sense_ps'])} ps.")
    t = d["bank_tiling"]
    ok = [r for r in t["shapes"] if "excluded" not in r]
    if ok:
        ratio = [r["htree_pj_per_bit"] / r["macro_pj_per_bit"] for r in ok]
        out.append(f"* **Tiling.** In the 16 MiB pool the H-tree costs {_f(min(ratio), 2)}-{_f(max(ratio), 2)}x the macro "
                   f"per bit for every shape admitted by the table's minimum periods. Lowest estimated energy "
                   f"{t['best_without_wires'].replace('freepdk45_', '')} without the intra-macro wires, "
                   f"{(t['best_with_wires'] or '-').replace('freepdk45_', '')} with them.")
    h = d["htree"]["regions"]
    if h:
        r1 = h[0]
        out.append(f"* **H-tree, {r1['regions']} region.** {_f(r1['distribution_pj_per_bit'])} pJ/bit of "
                   f"{_f(r1['energy_pj_per_bit_total'])} ({_pct(r1['distribution_pj_per_bit'] / r1['energy_pj_per_bit_total'])}); "
                   f"balanced whole-word routing uses {_pct(r1['layer_pair_fraction'])} of an ideal directional layer pair and "
                   f"each root arm needs {r1['root_cut_tracks']:,} tracks, or {r1['root_cut_any_selection_tracks']:,} for arbitrary bank selections, against {r1['root_cut_capacity_tracks']:,} ideal "
                   f"tracks of one layer across the cut. The steered address is {_f(r1['address_steered_pj_per_bit'])} "
                   f"pJ/bit of it; a broadcast address for lock-step reads would be "
                   f"{_f(r1['address_broadcast_pj_per_bit'])}.")
        rr = [r for r in h if r["regions"] == 16]
        if rr:
            r = rr[0]
            out.append(f"* **16 regions:** distribution {_f(r['distribution_pj_per_bit'])} pJ/bit, total "
                       f"{_f(r['energy_pj_per_bit_total'])}, {_pct(r['layer_pair_fraction'])} of a layer pair.")
    hr = d.get("htree_real_data")
    if hr:
        b = hr["regions"][0]
        real = [r["over_control"] for r in b["rows"][1:]]
        out.append(f"* **Measured data on the tree.** Stream activity and the stated coupling factors put the "
                   f"{b['regions']}-region tree at {_f(min(real), 3)}-{_f(max(real), 3)}x the random-bit control; "
                   f"sizing its repeaters for the worst-case neighbour (Miller 2, which real weights do reach) costs "
                   f"{_f(b['worst_case_timing']['over_control'], 3)}x.")
    x = d["tags"]["example"]
    lg = x["derived_logic"]
    out.append(f"* **Tags (example 2 KiB, 32-way).** Lookup as charged {_f(x['lookup_pj_as_charged'])} pJ: state "
               f"read + write {_f(x['state_read_write_pj'])} + declared control {_f(x['control_budget_pj'])}. Derived "
               f"compare + encode + LRU logic {_f(lg['energy_pj_total'])} pJ "
               f"({_f(x['state_read_write_pj'] / lg['energy_pj_total'], 2)}x less than the state array, "
               f"{_f(x['control_budget_pj'] / lg['energy_pj_total'], 2)}x less than the budget).")
    return "\n".join(out)


def render(d: Dict[str, Any]) -> Dict[str, str]:
    """Markdown blocks of docs/sections/MEMORY.md, keyed by their marker names."""
    blocks = {"SUMMARY": _summary(d)}
    cell = d["provenance"].get("cell") or {}
    im = next(iter(d["intra_macro"].values()), None)
    ic = d["provenance"].get("cell_read_current")
    if cell and im:
        sg = im["segments"]
        L = ["| quantity | value | source |", "|---|---|---|",
             f"| cell pitch along the wordline x along the bitline | {_f(cell['width_um'], 4)} um x "
             f"{_f(cell['height_um'], 4)} um ({_f(cell['width_um'] * cell['height_um'], 3)} um^2 per bit) | "
             f"OpenRAM gds_lib/cell_1rw.gds boundary |",
             f"| pin layers bl / br / wl | {cell['pin_layers'].get('bl')} / {cell['pin_layers'].get('br')} / "
             f"{cell['pin_layers'].get('wl')} | GDS pin labels |",
             f"| bitline per cell: R / C | {_f(sg['bl_r_ohm'])} ohm / {_f(sg['bl_c_ff'])} fF ({sg['layers']['bl']}) | "
             f"tech card |",
             f"| wordline per cell: R / C | {_f(sg['wl_r_ohm'])} ohm / {_f(sg['wl_c_ff'])} fF ({sg['layers']['wl']}) | "
             f"tech card |"]
        if ic:
            L.append(f"| access / pull-down NMOS (W/L) | {_f(ic['access']['w_nm'])}/{_f(ic['access']['l_nm'])} nm, "
                     f"{_f(ic['pull_down']['w_nm'])}/{_f(ic['pull_down']['l_nm'])} nm ({ic['access']['model']}) | "
                     f"cell_1rw subcircuit |")
            L.append(f"| read current, bitline {_f(ic['vdd'])} -> {_f(ic['vdd'] / 2)} V | "
                     f"{_f(effective_read_current_ua(ic, ic['vdd'] / 2))} uA (effective) | ngspice DC "
                     f"({ic['ngspice_version']}) |")
        blocks["CELL"] = "\n".join(L)
    L = ["| macro (words x bits) | rows x cols | cells on a bitline / wordline | bitline / wordline (um) | "
         "C bitline / wordline / control net (fF) | added E per access (pJ) | of which bitlines | table read E (pJ) [basis] | "
         "added / read | array efficiency |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(d["intra_macro"].values(), key=lambda r: (r["word_bits"], r["words"])):
        L.append(f"| {r['words']} x {r['word_bits']} | {r['rows']} x {r['cols']} | {r['cells_per_bitline']} / "
                 f"{r['cells_per_wordline']} | {_f(r['bitline_um'])} / {_f(r['wordline_um'])} | {_f(r['c_bitline_ff'])} / "
                 f"{_f(r['c_wordline_ff'])} / {_f(r['c_ctrl_ff'])} | {_f(r['e_added_pj'])} | {_pct(r['bitline_share_of_added'])} | "
                 f"{_f(r['read_pj_table'])} [{r['read_basis']}] | {_pct(r['added_over_read'])} | {_pct(r['array_efficiency'])} |")
    blocks["INTRA"] = "\n".join(L)
    L = ["| macro | T (ns) | edge (ps) | window | read E base / wire (pJ) | write E base / wire (pJ) | "
         "d read / d write (pJ) | predicted (pJ) | measured / predicted (read, write) | clk->dout base / wire (ns) | "
         "shallowest bitline minimum base / wire (V) | sampled output bit correct |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d["spice_check"]:
        for win in ("primary_window", "shifted_quarter"):
            x = r[win]
            mr = x["d_read_pj"] / r["predicted_added_pj"] if r.get("predicted_added_pj") else None
            mw = x["d_write_pj"] / r["predicted_added_pj"] if r.get("predicted_added_pj") else None
            L.append(f"| {r['macro'].replace('freepdk45_', '')} | {_f(r['period_ns'], 4)} | {_f(r['edge_ps'])} | "
                     f"{x['offset_cycles']:+g}T | {_f(x['base']['read_pj'])} / {_f(x['wire']['read_pj'])} | "
                     f"{_f(x['base']['write_pj'])} / {_f(x['wire']['write_pj'])} | {_f(x['d_read_pj'])} / "
                     f"{_f(x['d_write_pj'])} | {_f(r.get('predicted_added_pj'))} | {_f(mr)}, {_f(mw)} | "
                     f"{_f(x['base']['clk_to_dout_ns'])} / {_f(x['wire']['clk_to_dout_ns'])} | "
                     f"{_f(x['base']['bl_min_v'], 2)} / {_f(x['wire']['bl_min_v'], 2)} | "
                     f"{_f(x['base']['all_reads_correct'] and x['wire']['all_reads_correct'])} |")
    sc = [r for r in d["spice_check"] if r.get("predicted_added_pj")]
    if sc:
        rr = [r["primary_window"]["d_read_pj"] / r["predicted_added_pj"] for r in sc]
        ww = [r["primary_window"]["d_write_pj"] / r["predicted_added_pj"] for r in sc]
        sh = [r["shifted_quarter"]["d_read_pj"] - r["primary_window"]["d_read_pj"] for r in sc]
        sp = [r["primary_window"]["wire"]["read_spread_pj"] for r in sc]
        ok = all(r[w][v]["all_reads_correct"] for r in sc for w in ("primary_window", "shifted_quarter")
                 for v in ("base", "wire"))
        L += ["", f"Over {len(sc)} settings: read increment {_f(min(rr), 3)}-{_f(max(rr), 3)}x the estimate, write "
                  f"{_f(min(ww), 3)}-{_f(max(ww), 3)}x; moving the window by T/4 changes the read increment by "
                  f"{min(sh):+.3g} to {max(sh):+.3g} pJ (the spread of the wired macro's read cycles is "
                  f"{_f(min(sp))}-{_f(max(sp))} pJ). All sampled read bits match the written values: "
                  f"{_f(ok)}."]
    blocks["SPICE"] = "\n".join(L)
    L = ["| macro | T (ns) | edge (ps) | added delay, hand: C_BL (V/2) / I_cell (ps) | clk->dout increase, ngspice, "
         "all wires (ps) | bitlines only: d read (pJ) / clk->dout increase (ps) |", "|---|---|---|---|---|---|"]
    for r in d["spice_check"]:
        bl = r.get("bitlines_only") or {}
        L.append(f"| {r['macro'].replace('freepdk45_', '')} | {_f(r['period_ns'], 4)} | {_f(r['edge_ps'])} | "
                 f"{_f(r.get('predicted_dt_sense_ps'))} | {_f(r.get('measured_dt_dout_ps'))} | "
                 f"{_f(bl.get('d_read_pj'))} / {_f(bl.get('dt_dout_ps'))} |")
    for r in d.get("bitlines_only") or []:
        L.append(f"| {r['macro'].replace('freepdk45_', '')} (bitline ladders only) | {_f(r['period_ns'], 4)} | "
                 f"{_f(r['edge_ps'])} | {_f(r['predicted_dt_ps'])} | – | {_f(r['d_read_pj'])} (bitline estimate "
                 f"{_f(r['predicted_bitline_pj'])}) / {_f(r['dt_dout_ps'])} |")
    hb = [(r["predicted_dt_ps"], r["dt_dout_ps"]) for r in d.get("bitlines_only") or []]
    ha = [(r["predicted_dt_sense_ps"], r["measured_dt_dout_ps"]) for r in d["spice_check"]
          if r.get("measured_dt_dout_ps") and r.get("predicted_dt_sense_ps")]
    if hb or ha:
        L += [""]
        if hb:
            L[-1] += (f"Hand / ngspice, bitlines only: {_f(min(h / m for h, m in hb), 3)}-"
                      f"{_f(max(h / m for h, m in hb), 3)}. ")
        if ha:
            L[-1] += (f"Hand / ngspice, all wires: {_f(min(h / m for h, m in ha), 3)}-"
                      f"{_f(max(h / m for h, m in ha), 3)}.")
    L += ["", "| receipt | basis | comparison status |", "|---|---|---|"]
    for status in d["spice_receipts"]:
        detail = f" ({status['detail']})" if "detail" in status else ""
        L.append(f"| {status['receipt']} | {status['basis']} | {status['status']}{detail} |")
    blocks["DELAY"] = "\n".join(L)
    g = d.get("regimes") or {}
    if g:
        L = [f"Cell read current {_f(g['i_cell_ua'])} uA (ngspice DC, effective over the full modeled swing), bitline wire "
             f"{_f(g['r_per_cell_ohm'])} ohm per cell.", "",
             "| sense swing dV | wire RC / discharge per row | rows where the wire RC is 10 % | rows where it equals the "
             "discharge | at the deepest characterized bitline |", "|---|---|---|---|---|"]
        for name, x in g["rows"].items():
            L.append(f"| {name.replace('_', ' ')} ({_f(x['dv'])} V) | {_f(x['ratio_per_row'])} | "
                     f"{_f(x['rows_for_10pct'])} | {_f(x['rows_for_equal'])} | {_pct(x['ratio_at_max_rows'])} |")
        blocks["REGIME"] = "\n".join(L)
    hs = d.get("htree_spice")
    if hs:
        L = [f"{hs['layer']}, {_f(hs['clock_ghz'])} GHz, activity {_f(hs['activity'])}, {_f(hs['vdd'])} V, meet-clock "
             f"repeaters; {hs['ngspice_version']}.", "",
             "| regions | square-side proxy (mm) | energy nominal / refitted ngspice (pJ/bit) | ratio | delay nominal / refitted ngspice "
             "(ns) | ratio |", "|---|---|---|---|---|---|"]
        for r in hs["rows"]:
            L.append(f"| {r['regions']} | {_f(r['length_mm'])} | {_f(r['analytical_pj_per_bit'], 4)} / "
                     f"{_f(r['spice_pj_per_bit'], 4)} | {_f(r['energy_ratio'], 3)} | {_f(r['analytical_latency_ns'])} / "
                     f"{_f(r['spice_latency_ns'])} | {_f(r['latency_ratio'], 3)} |")
        L += ["", "This archived comparison uses separate sizing passes, quiet neighbors and a single repeated wire. "
                  "Its energy includes analytic boundary flop terms."]
        blocks["HTREE_SPICE"] = "\n".join(L)
    hr = d.get("htree_real_data")
    if hr:
        L = ["| stream | toggle probability | energy Miller factor | " + " | ".join(
            f"{b['regions']} region{'s' if b['regions'] > 1 else ''}: pJ/bit (x control)" for b in hr["regions"]) + " |",
             "|---|---|---|" + "---|" * len(hr["regions"])]
        for i, r0 in enumerate(hr["regions"][0]["rows"]):
            name = r0["class"] if r0["class"].startswith("random") else f"{r0['class']} {r0['format']}"
            m = f"{_f(r0['miller_energy'], 4)}" + ("" if r0.get("miller_measured", True) else " (not measured)")
            cells = [f"{_f(b['rows'][i]['distribution_pj_per_bit'])} ({_f(b['rows'][i]['over_control'], 3)})"
                     for b in hr["regions"]]
            L.append(f"| {name} | {_f(r0['activity'], 4)} | {m} | " + " | ".join(cells) + " |")
        cells = [f"{_f(b['worst_case_timing']['distribution_pj_per_bit'])} "
                 f"({_f(b['worst_case_timing']['over_control'], 3)}), {_f(b['worst_case_timing']['latency_ns'])} ns"
                 for b in hr["regions"]]
        L.append("| random bits, repeaters sized for the worst-case Miller factor 2 | 0.5 | 1 | " + " | ".join(cells) + " |")
        L += ["", "Energy changes from random control in pJ/bit, at fixed sizing and address energy.", "",
              "| regions | stream | activity only Δ | Miller only Δ | interaction Δ |",
              "|---|---|---|---|---|"]
        for b in hr["regions"]:
            for r in b["rows"][1:]:
                shifts = " | ".join(f"{r[key]:+.6f}" for key in (
                    "activity_only_delta_pj_per_bit", "miller_only_delta_pj_per_bit",
                    "interaction_delta_pj_per_bit"))
                L.append(f"| {b['regions']} | {r['class']} {r['format']} | {shifts} |")
        blocks["HTREE_REAL"] = "\n".join(L)
    h = d["htree"]
    p = h["pool"]
    L = [f"Pool: {p['capacity_bytes'] // 2**20} MiB of {p['n_macros']} x {p['macro_kb']} KB macros, "
         f"target {p['port_bits_per_cycle']} bits per cycle from {p['active_macros']} active macros at {p['clock_ghz']} GHz, "
         f"macro area {_f(p['area_mm2'])} mm², macro read {_f(p['macro_read_pj_per_bit'])} pJ/bit; tree on "
         f"{p['layer']} (pitch {p['layer_pitch_um']} um), random data (activity {p['activity']}).", "",
         "| regions | macros / region | region side (mm) | levels | root-to-leaf exact / model (mm) | tree length per track (mm) | "
         "distribution pJ/bit (model) | of which steered address | broadcast address instead | latency (ns) | "
         "balanced wire area / region (mm²) | fraction of an x+y layer pair | root arm tracks balanced / arbitrary / ideal capacity | total pJ/bit | data wire pJ/bit: model / hand "
         "(wire charge only) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in h["regions"]:
        L.append(f"| {r['regions']} | {r['macros_per_region']} | {_f(r['side_mm'])} | {r['levels']} | "
                 f"{_f(r['root_to_leaf_exact_mm'])} / {_f(r['model_length_mm'])} | {_f(r['tree_total_mm'])} | "
                 f"{_f(r['distribution_pj_per_bit'])} | {_f(r['address_steered_pj_per_bit'])} | "
                 f"{_f(r['address_broadcast_pj_per_bit'])} | {_f(r['latency_ns'])} | {_f(r['wire_area_mm2_per_region'])} | "
                 f"{_pct(r['layer_pair_fraction'])} | {r['root_cut_tracks']} / {r['root_cut_any_selection_tracks']} / "
                 f"{r['root_cut_capacity_tracks']} | {_f(r['energy_pj_per_bit_total'])} | "
                 f"{_f(r['data_wire_pj_per_bit'])} / {_f(r['hand_wire_only_pj_per_bit'])} |")
    blocks["HTREE"] = "\n".join(L)
    t = d["bank_tiling"]
    L = ["| macro (words x bits) | rows x cols | macros | pool area (mm²) | macro pJ/bit [basis] | H-tree (mm) | "
         "H-tree pJ/bit | total pJ/bit | + intra-macro wires pJ/bit | total with wires | array efficiency |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(t["shapes"], key=lambda r: (r["word_bits"], r["words"])):
        tag = ""
        if r["macro"] == t["best_without_wires"]:
            tag += " *"
        if r["macro"] == t["best_with_wires"]:
            tag += " †"
        if "excluded" in r:
            L.append(f"| {r['words']} x {r['word_bits']} | {r['rows']} x {r['cols']} | excluded: {r['excluded']} |"
                     " | | | | | | | |")
            continue
        L.append(f"| {r['words']} x {r['word_bits']}{tag} | {r['rows']} x {r['cols']} | {r['n_macros']} | "
                 f"{_f(r['area_mm2'])} | {_f(r['macro_pj_per_bit'])} [{r['basis']}] | {_f(r['htree_mm'])} | "
                 f"{_f(r['htree_pj_per_bit'])} | {_f(r['total_pj_per_bit'])} | {_f(r['intra_wire_pj_per_bit'])} | "
                 f"{_f(r['total_with_wires_pj_per_bit'])} | {_pct(r['array_efficiency'])} |")
    blocks["TILING"] = "\n".join(L)
    L = ["| CACTI run | Ndwl | Ndbl | Nspd | area efficiency | bitline + precharge share of read | H-tree share | read (pJ) |",
         "|---|---|---|---|---|---|---|---|"]
    for c in t["cacti"]:
        if c["word_bits"] in (64, 256) and c["capacity_bytes"] in (8192, 65536, 1048576, 16777216):
            L.append(f"| {c['name']} | {_f(c['ndwl'])} | {_f(c['ndbl'])} | {_f(c['nspd'])} | "
                     f"{_f(c['area_efficiency_pct'])}% | {_pct(c['bitline_precharge_share'])} | {_pct(c['htree_share'])} | "
                     f"{_f(c['read_pj'])} |")
    blocks["CACTI"] = "\n".join(L)
    x = d["tags"]["example"]
    g, lg = x["geometry"], x["derived_logic"]
    L = ["| quantity | value |", "|---|---|",
         f"| capacity, line, ways, sets | {x['capacity_bytes']} B, {x['line_bytes']} B, {x['ways']}, {g['sets']} |",
         f"| address bits -> tag bits | {x['address_bits']} -> {g['tag_bits']} |",
         f"| state bits per set (tag + valid + dirty + {g['rank_bits']}-bit LRU rank, per way) | {g['state_bits_per_set']} "
         f"({g['state_words']} words of {x['tag_word_bits']} b); {_pct(g['overhead_vs_data'])} of the data bits |",
         f"| tag/state macro read / write per word (pJ) [basis] | {_f(x['tag_macro']['read_energy_pj'])} / "
         f"{_f(x['tag_macro']['write_energy_pj'])} [{x['tag_macro']['basis'].get('read_energy_pj')}] |",
         f"| state read + write per lookup (pJ) | {_f(x['state_read_write_pj'])} |",
         f"| control budget per lookup, as declared (pJ) | {_f(x['control_budget_pj'])} ({x['control_source']}) |",
         f"| lookup as charged (pJ) | {_f(x['lookup_pj_as_charged'])} |",
         f"| derived logic: tag compare / hit encode / LRU update (pJ) | "
         f"{_f(lg['energy_pj']['tag_compare'])} / {_f(lg['energy_pj']['hit_encode'])} / {_f(lg['energy_pj']['lru_update'])} "
         f"(activity {lg['activity']}, {lg['vdd']} V, C0 {_f(lg['c0_ff'])} fF, {lg['gates']} gates) |",
         f"| state-array energy plus partial logic estimate (pJ) | {_f(x['state_and_partial_logic_pj'])} |",
         f"| one line read from the data macros (pJ) | {_f(x['line_read_pj'])} ({x['data_words_per_line']} x "
         f"{_f(x['data_macro_read_pj'])}) |"]
    L += ["", "| uniform activity | gate size multiple | counted-gate pJ/lookup |", "|---|---|---|"]
    for r in x["counted_gate_sensitivity"]:
        L.append(f"| {r['activity']} | {r['gate_size_multiple']} | {_f(r['pj_per_lookup'])} |")
    blocks["TAGS"] = "\n".join(L)
    L = ["| capacity | line (B) | ways | sets | tag bits | state bits / set | state / data |", "|---|---|---|---|---|---|---|"]
    for s in d["tags"]["sweep"]:
        if s["ways"] in (4, 32) or s["line_bytes"] == 64:
            L.append(f"| {s['capacity_bytes'] // 1024} KiB | {s['line_bytes']} | {s['ways']} | {s['sets']} | {s['tag_bits']} | "
                     f"{s['state_bits_per_set']} | {_pct(s['overhead_vs_data'])} |")
    blocks["TAGSWEEP"] = "\n".join(L)
    return blocks


def write_docs(d: Dict[str, Any], path: Path = DOC_PATH) -> None:
    text = path.read_text()
    for name, block in render(d).items():
        pat = re.compile(rf"(<!-- BEGIN {name} \(generated\) -->\n)(?:.*?\n)?(<!-- END {name} -->)", re.S)
        if not pat.search(text):
            raise ValueError(f"{path}: missing block {name}")
        text = pat.sub(lambda m: m.group(1) + block + "\n" + m.group(2), text)
    path.write_text(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=JSON_PATH)
    ap.add_argument("--spice-runs", type=Path, action="append", default=[], metavar="DIRECTORY",
                    help="include the SRAM bench run bundles in this output directory (repeatable)")
    ap.add_argument("--write-docs", action="store_true")
    ap.add_argument("--docs-only", action="store_true", help="regenerate the doc tables from the existing JSON")
    ap.add_argument("--htree-spice", type=Path, metavar="DIRECTORY",
                    help="write fixed-design repeated-wire SPICE decks and measurements")
    ap.add_argument("--prepare-only", action="store_true", help="write SPICE decks without simulation")
    ap.add_argument("--segments", nargs=2, metavar=("GEOMETRY_JSON", "OUT_JSON"),
                    help="write the per-cell wire R/C that physical/openram/intra_macro_wires.py inserts")
    a = ap.parse_args(argv)
    if a.htree_spice:
        try:
            htree_spice_check(a.htree_spice, prepare_only=a.prepare_only)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            ap.exit(2, f"repeated-wire bench: {exc}\n")
        print(f"wrote {a.htree_spice}")
        return 0
    if a.segments:
        from silicon.tech import load_tech

        geo = json.loads(Path(a.segments[0]).read_text())
        Path(a.segments[1]).write_text(json.dumps(segments(load_tech(SILICON_TECH), geo), indent=1))
        return 0
    if a.docs_only:
        from vlsr.derivations.memory_figures import write_figures

        d = json.loads(a.out.read_text())
        write_docs(d)
        write_figures(d)
        return 0
    for directory in a.spice_runs:
        if not any(directory.glob("*/receipt.json")):
            ap.error(f"--spice-runs {directory}: expected a directory containing SRAM bench run bundles")
    d = derive(a.spice_runs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(d, indent=1, default=str) + "\n")
    if a.write_docs:
        write_docs(d)
        from vlsr.derivations.memory_figures import write_figures

        write_figures(d)
    print(f"wrote {a.out}")
    return int(any(r["status"] == "rejected" for r in d["spice_receipts"]))


if __name__ == "__main__":
    raise SystemExit(main())

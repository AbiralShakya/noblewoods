"""Assemble a Gemmini mesh analytically from a routed block macro.

A block is placed and routed once (``physical/openroad/gemmini/run_assembly.sh`` with
``NW_STAGES="elaborate block"``); its record holds the routed area, internal clock limit, boundary
timing from its abstract timing model, pin capacitances, measured per-MAC, idle, shift and leakage
energies, and the operand-dependent toggle rates of the wires that join blocks. The mesh is that
block on a regular grid. This module prices what the grid adds:

* geometry: identical blocks at their abstract macro size, a snapped routing channel between
  neighbours, and the MAC-pipeline input and output registers at the array edge;
* wires between blocks: each output pin faces the input pin it drives across the channel, so each
  crossing is one channel-length wire. Delay uses the block's own output timing table at the wire
  plus pin load and the Elmore delay of the distributed wire; energy is half C V^2 per toggle;
* clock: a buffered H-tree from the array centre to every block clock pin, sized by the same
  repeater rules as other on-die wires, at the assembled clock;
* power grid: no grid model is attached yet, so IR drop is reported as not modelled.

The boundary timing is analytical and reports hold bounds and load coverage separately.
"""

from __future__ import annotations

from functools import lru_cache
from collections import Counter
import math
from typing import List, Tuple

from noblewoods.derivations.clock_tree import tree_tech
from silicon.tech import ELMORE

# Wire roles. Block pins on the left/right edges sit on metal5, on the top/bottom edges on metal6
# (ORFS's Nangate45 IO_PLACER_H/V). NanGate45 metal4-metal6 share one geometry; the 45 nm preset lists
# metal4 and metal6, so metal4 stands for metal5. The clock tree runs on metal7.
HORIZONTAL_LAYER = "M4"
VERTICAL_LAYER = "M6"
CLOCK_LAYER = "M7"
SITE_WIDTH_UM = 0.19
ROW_HEIGHT_UM = 1.4
# Floorplan inputs of the OpenROAD mesh assembly flow (physical/openroad/gemmini/make_assembly_config.py):
# the routing channel between block macros, the core margin around the grid, and the die edge.
CHANNEL_UM = 15.0
MARGIN_UM = 40.0
DIE_EDGE_UM = 9.8
HALF = 0.5  # supply energy per transition of a full-swing node, in units of C V^2


@lru_cache
def _tech(name: str):
    from silicon.tech import load_tech

    return load_tech(name)


def _check_block(block: dict, rows: int, columns: int) -> Tuple[int, int]:
    br, bc = block["rows"], block["columns"]
    if min(rows, columns) < 1 or rows % br or columns % bc:
        raise ValueError(f"logic.matrix_rows: a {rows}×{columns} mesh is not a whole grid of "
                         f"{br}×{bc} blocks")
    return rows // br, columns // bc


def interpolate(points: List[Tuple[float, float]], x: float) -> float:
    """Piecewise-linear table lookup, extrapolated linearly beyond the ends."""
    points = sorted(points)
    if len(points) == 1:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1 or (x1, y1) == points[-1]:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    raise AssertionError("unreachable")


def _toggles(block: dict, stimulus: str, group: str, depth: int = 0) -> float:
    stats = block["boundary_toggles"][stimulus]
    if group == "partial_sum":
        table = [(int(k), v) for k, v in stats["partial_sum_bits_by_depth"].items()]
        return max(0.0, min(block["boundary"][group]["bits"], interpolate(table, depth)))
    return stats[f"{group}_bits"]


def _crossing(tech, block: dict, group: str, layer: str, length_um: float) -> dict:
    """Timing and per-toggle energy of one block-to-block wire of a boundary group."""
    pin = block["boundary"][group]
    lay = tech.layer(layer)
    r_wire = lay.r_ohm_per_um * length_um
    # Neighbouring wires in a bus switch independently: Miller factor 1 on the coupling capacitance.
    c_wire = (lay.c_gnd_ff_per_um + 2.0 * lay.c_coup_each_ff_per_um) * length_um
    c_load = c_wire + pin["input_pin_cap_ff"]
    model = [tuple(p) for p in pin["clock_to_output_ps_by_load_ff"]]
    launch = interpolate(model, c_load)
    load_range = pin.get("common_characterized_load_range_ff", (model[0][0], model[-1][0]))
    flight = ELMORE * r_wire * (0.5 * c_wire + pin["input_pin_cap_ff"]) * 1e-3
    vdd = tech.vdd_nom
    return {
        "group": group, "layer": layer, "length_um": length_um, "wire_cap_ff": c_wire,
        "load_cap_ff": c_load, "launch_ps": launch, "wire_ps": flight,
        "setup_ps": pin["input_setup_ps"],
        "input_hold_ps": pin.get("input_hold_ps"),
        "minimum_launch_ps": pin.get("minimum_clock_to_output_ps"),
        "load_within_characterized_range": load_range is None or load_range[0] <= c_load <= load_range[-1],
        "outputs_without_clock_arc": pin.get("outputs_without_clock_arc"),
        "maximum_characterized_launch_slew_ps": pin.get("maximum_launch_slew_ps"),
        "path_ps": launch + flight + pin["input_setup_ps"],
        "energy_pj_per_toggle": HALF * c_load * 1e-3 * vdd * vdd,
    }


def grid_snap(x, grid=SITE_WIDTH_UM):
    """Round up to the placement grid using integer nanometres."""
    step = round(grid * 1000)
    return -(-round(x * 1000) // step) * step / 1000


def grid_layout(width, height, grid_rows, grid_columns, channel, margin):
    """Shared macro placement geometry in µm."""
    pitch_x = grid_snap(width + channel)
    pitch_y = grid_snap(height + channel, ROW_HEIGHT_UM)
    core_w = grid_snap(grid_columns * pitch_x - channel + 2 * margin)
    core_h = grid_snap(grid_rows * pitch_y - channel + 2 * margin, ROW_HEIGHT_UM)
    return pitch_x, pitch_y, core_w, core_h


def _branches(nx, ny, pitch_x, pitch_y):
    if nx == ny == 1:
        return ()
    along_x = nx > 1 and (ny == 1 or nx * pitch_x >= ny * pitch_y)
    n = nx if along_x else ny
    pitch = pitch_x if along_x else pitch_y
    return tuple(((n - part) * pitch / 2,
                  _branches(part if along_x else nx, ny if along_x else part, pitch_x, pitch_y))
                 for part in (n // 2, n - n // 2))


def h_tree(nx: int, ny: int, pitch_x: float, pitch_y: float) -> List[Tuple[float, int]]:
    """Lengths and multiplicities of segments from grid centre to macro clocks."""
    def walk(branches):
        for length, children in branches:
            yield length
            yield from walk(children)
    return sorted(Counter(walk(_branches(nx, ny, pitch_x, pitch_y))).items())


def _clock_tree(tech_name, grid_rows, grid_columns, pitch_x, pitch_y, pin_cap_ff):
    tech = tree_tech(tech_name, CLOCK_LAYER)
    c0, r0, gamma = tech.c_in_ff, tech.r_unit_ohm, tech.gamma
    r, c = tech.r_ohm_per_um, tech.c_ff_per_um

    def size(branches):
        if not branches:
            return pin_cap_ff, [0.0], 0.0, 0.0, 0.0
        wires = []
        for length, children in branches:
            load, path, cap, leak, area = size(children)
            n_repeaters = max(0, math.ceil(length / tech.repeater_spacing_um) - 1)
            segment = length / (n_repeaters + 1)
            repeater_size = tech.repeater_size
            first = repeater_size * c0 if n_repeaters else load
            wires.append((length, path, cap, leak, area, n_repeaters, segment, repeater_size, first, load))

        input_load = sum(c * wire[6] + wire[8] for wire in wires)
        driver = max(1.0, input_load / (tech.stage_effort * c0))
        driver_ps = tech.ln2 * r0 / driver * (gamma * driver * c0 + input_load) * 1e-3
        cap = (1 + gamma) * driver * c0
        leak = driver * tech.leak_uw_per_unit
        area = tech.area_um2(driver)
        delays = []
        for length, path, down_cap, down_leak, down_area, n, seg, k, first, load in wires:
            rc_ps = tech.ln2 * r * seg * (c * seg / 2 + first) * 1e-3
            repeater_delays = 0.0
            if n:
                repeater_load = (n - 1) * k * c0 + load
                repeater_delays = tech.ln2 * 1e-3 * (
                    r0 / k * (n * (gamma * k * c0 + c * seg) + repeater_load)
                    + r * seg * (n * c * seg / 2 + repeater_load))
            delays.extend(driver_ps + rc_ps + repeater_delays + delay for delay in path)
            cap += down_cap + length * c + n * (1 + gamma) * k * c0
            leak += down_leak + n * k * tech.leak_uw_per_unit
            area += down_area + n * tech.area_um2(k)
        return driver * c0, delays, cap, leak, area

    branches = _branches(grid_columns, grid_rows, pitch_x, pitch_y)
    _, delays, cap, leakage_uw, area_um2 = size(branches)
    blocks = grid_rows * grid_columns
    cap += blocks * pin_cap_ff
    return {"levels": [{"length_um": length, "segments": count}
                       for length, count in h_tree(grid_columns, grid_rows, pitch_x, pitch_y)],
            "pj_per_cycle": cap * tech.vdd ** 2 * 1e-3 * (1 + tech.short_circuit_frac if branches else 1),
            "leakage_w": leakage_uw * 1e-6, "repeater_area_um2": area_um2,
            "insertion_delay_ps": max(delays), "leaf_delays_ps": delays,
            "block_clock_pin_cap_ff": pin_cap_ff, "skew_ps": max(delays) - min(delays)}


def compose(block: dict, rows: int, columns: int, *, stimulus: str = "real", tech: str = "45nm") -> dict:
    """Price a rows×columns mesh made of copies of ``block``."""
    spec = _tech(tech)
    grid_rows, grid_columns = _check_block(block, rows, columns)
    blocks = grid_rows * grid_columns
    assembly = block["assembly"]
    if "channel_um" not in assembly:
        raise ValueError("block assembly: record the routed channel_um of the OpenROAD assembly")
    # A record without its own margin was assembled with the flow's core margin.
    channel, margin = assembly["channel_um"], assembly.get("margin_um", MARGIN_UM)
    width, height = block["core_width_um"], block["core_height_um"]
    if "macro_um" in block:
        width, height = block["macro_um"]
        pitch_x, pitch_y, array_w, array_h = grid_layout(width, height, grid_rows, grid_columns, channel, margin)
    else:
        pitch_x, pitch_y = width + channel, height + channel
        array_w, array_h = grid_columns * pitch_x - channel, grid_rows * pitch_y - channel
    pe = block["mac_pipeline_stages"]
    # With a pipelined MAC the assembly delays the activation and weight-port inputs and every output
    # except the partial sum by the pipeline depth (CharacterizeMeshBlock.BlockMesh).
    operand_bits = block["boundary"]["activation"]["bits"]
    input_sum_bits = block["boundary"]["partial_sum"]["bits"]
    edge_bits = pe * (rows * operand_bits + columns * (input_sum_bits + assembly["output_bits_per_column"]))
    edge_area = edge_bits * assembly["edge_register_area_um2"]
    area_um2 = array_w * array_h

    crossings = {
        "activation": _crossing(spec, block, "activation", HORIZONTAL_LAYER, pitch_x - width),
        "partial_sum": _crossing(spec, block, "partial_sum", VERTICAL_LAYER, pitch_y - height),
        "weight": _crossing(spec, block, "weight", VERTICAL_LAYER, pitch_y - height),
        "control": _crossing(spec, block, "control", VERTICAL_LAYER, pitch_y - height),
    }
    internal_ps = block["internal_min_period_ps"]
    clock = _clock_tree(tech, grid_rows, grid_columns, pitch_x, pitch_y, block["clock_pin_cap_ff"])
    joined = {key: path for key, path in crossings.items()
              if (grid_columns if key == "activation" else grid_rows) > 1}
    for path in joined.values():
        path["setup_with_nominal_skew_ps"] = path["path_ps"] + clock["skew_ps"]
        short, hold = path["minimum_launch_ps"], path["input_hold_ps"]
        path["hold_margin_lower_bound_ps"] = (None if short is None or hold is None else
                                               short - hold - clock["skew_ps"])
    boundary_ps = max((path["setup_with_nominal_skew_ps"] for path in joined.values()), default=0.0)
    # Both mesh variants retain direct macro ports. Keep the port-constrained clock bound.
    edge_ps = block["certified_period_ps"]
    period_ps = max(edge_ps, boundary_ps)
    binding = ("block-to-block boundary path" if boundary_ps > edge_ps
               else "routed block with its port constraints")
    clock_ghz = 1000 / period_ps

    # Active switching on the joining wires, per cycle at full occupancy.
    horizontal = grid_rows * (grid_columns - 1) * block["rows"]
    activation_pj = horizontal * _toggles(block, stimulus, "activation") * crossings["activation"]["energy_pj_per_toggle"]
    partial_pj = sum(grid_columns * block["columns"] * _toggles(block, stimulus, "partial_sum", i * block["rows"])
                     * crossings["partial_sum"]["energy_pj_per_toggle"] for i in range(1, grid_rows))
    shift_pj = ((grid_rows - 1) * grid_columns * block["columns"] * _toggles(block, stimulus, "weight")
                * crossings["weight"]["energy_pj_per_toggle"])
    macs = rows * columns
    measured = block["measured"][stimulus]
    edge_clock_pj = edge_bits * assembly["edge_register_clock_pj"]
    wires = {"activation_pj_per_cycle": activation_pj, "partial_sum_pj_per_cycle": partial_pj,
             "weight_shift_pj_per_cycle": shift_pj, "crossings": crossings,
             "horizontal_crossings": horizontal * block["boundary"]["activation"]["bits"],
             "vertical_crossings": (grid_rows - 1) * grid_columns * block["columns"]
             * block["boundary"]["partial_sum"]["bits"]}
    return {
        "rows": rows, "columns": columns, "grid": [grid_rows, grid_columns], "blocks": blocks,
        "area_mm2": area_um2 / 1e6,
        "area_mm2_cells": (blocks * block["cell_area_um2"] + edge_area + clock["repeater_area_um2"]) / 1e6,
        "array_um": [array_w, array_h], "edge_register_bits": edge_bits,
        "fmax_ghz": clock_ghz, "period_ps": period_ps, "clock_binding": binding,
        "internal_min_period_ps": internal_ps, "boundary_period_ps": boundary_ps,
        "energy_pj_per_mac": measured["energy_pj_per_mac"] + (activation_pj + partial_pj) / macs,
        "weight_shift_pj_per_write": measured["weight_shift_pj_per_write"] + shift_pj / macs,
        "idle_pj_per_cycle": blocks * measured["idle_pj_per_cycle"] + clock["pj_per_cycle"] + edge_clock_pj,
        # The temperature-dependent portion comes from the routed blocks. The analytical top-level tree and
        # edge-register clock-pin estimate retain their nominal energy; they have no routed internal capture.
        "internal_pj_per_mac": measured.get("internal_pj_per_mac"),
        "weight_shift_internal_pj_per_write": measured.get("weight_shift_internal_pj_per_write"),
        "idle_internal_pj_per_cycle": (None if measured.get("idle_internal_pj_per_cycle") is None else
                                       blocks * measured["idle_internal_pj_per_cycle"]),
        "leakage_w": blocks * measured["leakage_w"] + clock["leakage_w"],
        "wires": wires, "clock_tree": clock,
        "power_grid": {"ir_drop_mv": None,
                       "status": "not modelled: no power-grid model is attached; IR drop is a placeholder"},
    }

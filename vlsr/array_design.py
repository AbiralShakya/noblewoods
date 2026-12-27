"""Opt-in design of the matrix array itself: ``compute.arrays`` fields ``shape``, ``dataflow`` and ``weight_load.buffer``.

    compute:
      arrays:
        count: 8
        shape: [128, 32]                 # int8 rows x columns; the bf16 mesh beside it has half the columns
        dataflow: weight_stationary      # or output_stationary
        weight_load: {rows_per_cycle: 32, mode: broadcast, buffer: pipelined}
                                         # buffer: pipelined | double | single; mode: broadcast | shift_chain
        bus_bytes_per_cycle: 16384       # optional: ask for this much controller-to-bank bus for the whole die. Without it
                                         # the engine sizes the bus to the arrays' weight ports, so a new array quietly moves
                                         # the bus. Either way the wires that fit past one array's edge can hold it lower

A chip file that states none of these never reaches this module. ``shape: [64, 64]`` with the other two at their defaults
gives today's numbers exactly.

What each size costs is derived from our routed 8x8 blocks (``vlsr.backends.mesh_assembly.compose``) at every size, so that sizes
compare on one basis. ``check_against_routed`` compares that with every mesh we did route.

* Area, clock, leakage, idle clock, energy per multiply: the block composition.
* Broadcast loader: the hand model of ``ch4_hand_022.json`` (a write mux per bit, a driver per bus bit) at R x C and n rows. Its
  wire energy grows with the mesh height. At most 32 rows per cycle: the widest loader we routed, and already two metal layers
  over a 51 um column, whatever R is.
* Accumulator: the hand circuit, one per column, so its area goes as C.
* Weight buffering: ``pipelined`` is Gemmini (two weight registers, folds back to back). ``double`` keeps the second register but
  fills and drains the mesh on every fold. ``single`` drops that register from each PE.
* Output-stationary: each PE holds its sum and weights move down one PE per cycle. The move is charged at our routed energy for
  shifting a weight by one PE. Registers added and removed are counted per PE (``os_register_bits``). Not routed: derived.

Row-stationary is refused. It saves work by sliding a filter row inside each PE's scratchpad (Eyeriss: Chen et al., JSSC 2017,
doi 10.1109/JSSC.2016.2616357). A matrix multiply has nothing to slide, the pinned AccelForge mapping here has no such mode, and
we have no routed PE with a scratchpad.
"""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

HAND = Path(__file__).resolve().parent / "chipspec/data/ch4_hand_022.json"
DATAFLOWS = ("weight_stationary", "output_stationary")
BUFFERS = {"pipelined": "pipelined", "double": "double_buffered", "single": "none"}    # -> ComputeUnit.fold_pipelining
MODES = ("broadcast", "shift_chain")
BLOCK, SIDE_MIN, SIDE_MAX = 8, 16, 256
MAX_BROADCAST_ROWS = 32            # widest routed loader (docs/results/broadcast_routed.md)
MUX_UM2, DRIVER_UM2 = 1.862, 0.8   # tools/broadcast_rows_entry.py: NanGate45 MUX2_X1, port driver
BITS = {"int8": 8, "bf16": 16}
SUM_BITS = 32                      # int32 / fp32 partial sums
BASE = (64, 64)


def columns(shape, fmt):
    return shape[1] if fmt == "int8" else shape[1] // 2


# ------------------------------------------------------------------ chip-file fields
def parse(arrays: Dict[str, Any], error):
    """Split the opt-in fields off ``compute.arrays``. Returns (remaining fields, design or None)."""
    if not isinstance(arrays, dict):
        return arrays, None                    # absent or malformed: the chip-file reader's own check handles it
    arrays = dict(arrays)
    load = arrays.get("weight_load")
    load = dict(load) if isinstance(load, dict) else {}
    bus = arrays.pop("bus_bytes_per_cycle", None)
    if bus not in (None, "derived") and (type(bus) is not int or bus < 1):
        error("compute.arrays.bus_bytes_per_cycle", f"{bus!r}: a positive whole number of bytes for the whole die")
    derived = (None, "derived")
    if (arrays.get("shape") in derived and arrays.get("dataflow") in derived and load.get("buffer") in derived
            and bus in derived and load.get("mode") != "shift_chain"):
        arrays.pop("dataflow", None)
        if "buffer" in load:
            arrays["weight_load"] = {k: v for k, v in load.items() if k != "buffer"}
        return arrays, None
    where = "compute.arrays"
    shape = arrays.pop("shape", None)
    shape = BASE if shape in derived else shape
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(type(v) is not int for v in shape)
            or any(not SIDE_MIN <= v <= SIDE_MAX or v & (v - 1) for v in shape)):
        error(f"{where}.shape", f"{shape!r}: give [rows, columns] of the int8 mesh, each a power of two from {SIDE_MIN} to "
              f"{SIDE_MAX}; every size is built from the routed {BLOCK}x{BLOCK} block")
    shape = tuple(shape)
    dataflow = arrays.pop("dataflow", None)
    dataflow = DATAFLOWS[0] if dataflow in derived else dataflow
    if dataflow == "row_stationary":
        error(f"{where}.dataflow", "row-stationary reuses a sliding filter row, which a matrix multiply does not have; neither "
              "the AccelForge mapping nor our routed PEs support it", ", ".join(DATAFLOWS))
    if dataflow not in DATAFLOWS:
        error(f"{where}.dataflow", f"{dataflow!r}", ", ".join(DATAFLOWS))
    extra = set(load) - {"rows_per_cycle", "mode", "buffer"}
    if extra:
        error(f"{where}.weight_load.{sorted(extra)[0]}", "unknown field", "rows_per_cycle, mode, buffer")
    buffer = "pipelined" if load.get("buffer") in derived else load["buffer"]
    if buffer not in BUFFERS:
        error(f"{where}.weight_load.buffer", f"{buffer!r}", ", ".join(BUFFERS))
    mode = load.get("mode") or ("broadcast" if "rows_per_cycle" in load else "shift_chain")
    if mode not in MODES:
        error(f"{where}.weight_load.mode", f"{mode!r}", ", ".join(MODES))
    rows = load.get("rows_per_cycle", 1 if mode == "shift_chain" else min(16, shape[0]))
    limit = 1 if mode == "shift_chain" else min(MAX_BROADCAST_ROWS, shape[0])
    if type(rows) is not int or not 1 <= rows <= limit or rows & (rows - 1):
        error(f"{where}.weight_load.rows_per_cycle", f"{rows!r} with {mode} on {shape[0]} rows",
              f"a power of two up to {limit}" + ("; 32 is the widest loader we routed" if limit == MAX_BROADCAST_ROWS else ""))
    if dataflow == "output_stationary":        # no weight tile is ever loaded: weight_load is read, checked and not built
        buffer, mode, rows = "pipelined", None, 1
    if arrays.pop("fold", None) not in (None, "derived", "pipelined"):
        error(f"{where}.fold", "with these fields the folds follow weight_load.buffer", "derived, pipelined")
    accumulator = arrays.pop("accumulator", None)
    if accumulator not in (None, "derived", "hand"):
        error(f"{where}.accumulator", f"{accumulator!r}", "hand, derived")
    arrays.pop("weight_load", None)
    return arrays, {"shape": list(shape), "dataflow": dataflow, "buffer": buffer, "mode": mode, "rows_per_cycle": rows,
                    "accumulator": accumulator == "hand", "bus": None if bus in derived else bus}


# ------------------------------------------------------------------ what one array costs
def mesh(fmt, shape):
    """One R x C mesh composed from the routed 8x8 block, whatever records exist for that size."""
    from vlsr.backends import openroad
    stages = openroad.tiling_block_stages(fmt, shape[0], columns(shape, fmt), 0)
    return openroad._composed(fmt, shape[0], columns(shape, fmt), {
        "tile_rows": 1, "tile_columns": 1, "tile_latency": 0, "output_delay": None, "mac_pipeline_stages": stages})


def loader_area_mm2(shape, rows):
    mux = sum(shape[0] * columns(shape, f) * b * MUX_UM2 for f, b in BITS.items())
    drive = rows * sum(columns(shape, f) * b * DRIVER_UM2 for f, b in BITS.items())
    return (mux + drive) * 1e-6


def loader_layers(rows):
    """Metal layers an int8 broadcast bus needs over one PE column (0.28 um per wire over the 64-column mesh)."""
    hand = json.loads(HAND.read_text())["broadcast"]
    return rows * BASE[1] * BITS["int8"] * 0.28 / hand["int8_mesh_width_um"]


def loader_pj(fmt, shape):
    """Energy per weight written: the hand wire at this mesh's height, plus the write itself."""
    hand = json.loads(HAND.read_text())["broadcast"]
    total, wire = hand["write_pj_per_weight"][fmt], hand["wire_pj_per_weight"][fmt]
    if shape[0] == BASE[0]:
        return total
    return total - wire + wire * mesh(fmt, shape)["assembly"]["array_um"][1] / mesh(fmt, BASE)["assembly"]["array_um"][1]


def os_register_bits(fmt, stages):
    """Register bits an output-stationary PE adds to the weight-stationary one.

    Weight-stationary: two weights, one partial sum moving down. Output-stationary: one weight moving down, and two banks of
    accumulators (one adds while the other shifts out, as Gemmini's c1/c2). A multiplier-adder with ``stages`` internal registers
    returns a sum after stages + 1 cycles, so a PE that adds every cycle needs that many sums in flight."""
    b = BITS[fmt]
    return (b + 2 * (stages + 1) * SUM_BITS) - (2 * b + SUM_BITS)


def register_bits(design, fmt, stages):
    if design["dataflow"] == "output_stationary":
        return os_register_bits(fmt, stages)
    return -BITS[fmt] if design["buffer"] == "single" else 0


def adjust_mesh(record, design):
    """Add or remove PE registers: DFF area at the block's own cell density, clock-pin energy, leakage by cell area."""
    from vlsr.backends import openroad
    fmt, stages = record["format"], record["mac_pipeline_stages"]
    bits = register_bits(design, fmt, stages)
    if not bits:
        return record
    block = next(b for b in openroad.block_library()["blocks"] if b["format"] == fmt and b["mac_pipeline_stages"] == stages)
    registers, a = bits * record["rows"] * record["columns"], block["assembly"]
    cells = registers * a["edge_register_area_um2"] / 1e6
    clock = registers * a["edge_register_clock_pj"]
    out = {**record, "area_mm2": record["area_mm2"] + cells * block["core_area_um2"] / block["cell_area_um2"],
           "area_mm2_cells": record["area_mm2_cells"] + cells,
           "idle_pj_per_cycle": record["idle_pj_per_cycle"] + clock,
           "idle_internal_pj_per_cycle": record["idle_internal_pj_per_cycle"] + clock,
           "leakage_w": record["leakage_w"] * (1 + cells / record["area_mm2_cells"])}
    if design["dataflow"] == "output_stationary":
        out["energy_pj_per_mac"] += record["weight_shift_pj_per_write"]
        out["internal_pj_per_mac"] += record["weight_shift_internal_pj_per_write"]
    return out


def array_cost(design) -> Dict[str, Any]:
    """Area, clock, energy and cycles of one array (both formats), for tables."""
    shape = tuple(design["shape"])
    meshes = {f: adjust_mesh(mesh(f, shape), design) for f in BITS}
    hand = json.loads(HAND.read_text())
    broadcast = design["dataflow"] == "weight_stationary" and design["mode"] == "broadcast"
    loader = loader_area_mm2(shape, design["rows_per_cycle"]) if broadcast else 0.0
    accumulator = hand["accumulator"]["area_mm2_per_array"] * shape[1] / BASE[1]
    multipliers = shape[0] * shape[1]
    area = sum(m["area_mm2"] for m in meshes.values()) + loader + accumulator
    return {
        "shape": list(shape), "multipliers_int8": multipliers, "area_mm2": area, "loader_mm2": loader,
        "accumulator_mm2": accumulator, "um2_per_multiplier": area * 1e6 / multipliers,
        "period_ps": max(1000 / m["fmax_ghz"] for m in meshes.values()),
        "idle_pj_per_cycle": sum(m["idle_pj_per_cycle"] for m in meshes.values()),
        "weight_load_cycles": shape[0] // design["rows_per_cycle"],
        "partial_sum_bytes_per_multiply": 0.0 if design["dataflow"] == "output_stationary" else 2 * SUM_BITS / 8 / shape[0],
        **{f: {"area_mm2": m["area_mm2"], "pj_per_mac": m["energy_pj_per_mac"], "fill_drain_cycles": m["fill_drain_cycles"],
               "side_um": m["assembly"]["array_um"], "clock_insertion_ps": m["assembly"]["clock_tree"]["insertion_delay_ps"],
               "leakage_w": m["leakage_w"],
               "write_pj_per_weight": loader_pj(f, shape) if broadcast else m["weight_shift_pj_per_write"] * shape[0]}
           for f, m in meshes.items()}}


def fit_count(design, area_mm2):
    """Largest whole number of arrays within an area (matrix arrays, loaders and accumulators only)."""
    return max(1, math.floor(area_mm2 / array_cost(design)["area_mm2"] + 1e-9))


# ------------------------------------------------------------------ hooks
def edit_design(hardware: Dict[str, Any], design, count):
    """Edit the design mapping: mesh size, SRAM regions, and the clock-gate and power-gate inventories that depend on them.

    The engine lets an array reach the ports of one SRAM region. Two arrays beside eight regions would leave six idle, so
    with fewer arrays than regions the regions merge to one per array, at the same capacity and total ports. With more arrays, several
    share a region as before: splitting it would stop an array using an idle neighbour's ports. Chip-file overrides still win."""
    logic, shape = hardware["logic"], tuple(design["shape"])
    for tier in hardware["tiers"]:
        ports = tier.get("regions", 0) * tier.get("active_banks_per_region", 0)
        if tier.get("attachment") == "on_die" and count < tier.get("regions", 0) and ports % count == 0:
            tier["regions"], tier["active_banks_per_region"] = count, ports // count
    logic["matrix_rows"], logic["matrix_columns"] = shape[0], {f: columns(shape, f) for f in BITS}

    def under_gates(meshes):
        from vlsr.backends import openroad
        idle = {b["format"]: b["measured"]["real"]["idle_pj_per_cycle"] for b in openroad.block_library()["blocks"]}
        return (sum(m["assembly"]["blocks"] * idle[f] for f, m in meshes.items())
                / sum(m["idle_pj_per_cycle"] for m in meshes.values()))
    if logic.get("array_clock_gating"):
        gate = logic["array_clock_gating"] = dict(logic["array_clock_gating"])
        here, base = ({f: mesh(f, s) for f in BITS} for s in (shape, BASE))
        gate["gates"] = count * shape[0] * sum(columns(shape, f) for f in BITS)
        if shape != BASE:
            gate["gateable_fraction"] *= under_gates(here) / under_gates(base)
    if logic.get("array_power_modes"):         # the header is sized by the leakage it switches
        modes = logic["array_power_modes"] = dict(logic["array_power_modes"])
        modes["header_area_um2_per_array"] *= shape[0] * shape[1] / (BASE[0] * BASE[1])


def _edit_profile(p, design):
    shape, hand = tuple(design["shape"]), json.loads(HAND.read_text())
    m = p["compute"][0]
    count, added = m["count"], []
    m["partial_sum_unit"] = None
    m["fold_pipelining"] = BUFFERS[design["buffer"]]
    m["assumptions"]["array_design"] = (
        "Derived: this array shape, weight buffering and dataflow are scaled from our routed 8x8 blocks and hand circuits "
        "(vlsr/array_design.py); only the sizes in docs/results/arch_arrays.md were routed.")
    if design["accumulator"]:
        added.append(hand["accumulator"]["area_mm2_per_array"] * shape[1] / BASE[1])
    clock, ingress, n = p["matrix"]["clock_ghz"] * 1e9, p["ingress"], design["rows_per_cycle"]
    if design["dataflow"] == "output_stationary":
        m.update(dataflow="output_stationary", output_drain_rows_per_cycle=1)
    elif design["mode"] == "broadcast":
        m.update(weight_load_rows_per_cycle=n, weight_load_mode="broadcast")
        ingress.update(rows_per_cycle=n, tile_load_cycles=shape[0] // n)
        for key in ("per_array_bytes_per_s", "peak_bytes_per_s"):
            ingress[key] = {f: v * n for f, v in ingress[key].items()}
        by_format = {f: count * (v + shape[0] * BITS[f] // 8 * clock) for f, v in ingress["per_array_bytes_per_s"].items()}
        m.update(operand_ingress_bytes_per_s_by_format=by_format, operand_ingress_bytes_per_s=max(by_format.values()))
        write = {f: loader_pj(f, shape) for f in m["stationary_write_energy_pj"]}
        m.update(stationary_write_energy_pj=dict(write), weight_load_pj_per_pe=dict(write))
        added.append(loader_area_mm2(shape, n))
    if design["bus"]:
        # The engine requests a bus as wide as the arrays' weight ports. Stated, the request stays put instead.
        ingress["peak_bytes_per_s"] = dict.fromkeys(ingress["peak_bytes_per_s"], design["bus"] * clock)
    for area in added:
        m["area_mm2"] += count * area
        p["logic_area_estimate_mm2"] += count * area
    return p


def _output_stationary_cycles(original):
    """AccelForge's action counts with the timing of Gemmini's output-stationary PE: finished sums shift out of one register
    bank while the other accumulates, so panels follow each other every max(K, drain) cycles and the mesh fills once per run."""
    def panel(op, unit, mode, m, n, *args):
        result, *rest = original(op, unit, mode, m, n, *args)
        if mode == "output_stationary":
            rows, cols, fmt = unit.shape[0], unit.physical_columns(op.compute_fmt), op.compute_fmt
            sums = mesh(fmt, (rows, cols * (2 if fmt == "bf16" else 1)))["mac_pipeline_stages"] + 1
            drain = math.ceil(rows * sums / unit.output_drain_rows_per_cycle)
            panels = op.count * math.ceil(op.m / rows) * math.ceil(op.n / cols)
            fill = unit.fill_drain_cycles(fmt) / max(1, math.ceil(panels / unit.count))
            result = replace(result, array_cycles=max(op.k, drain) + fill)
        return (result, *rest)
    return panel


@contextmanager
def scope(design):
    """Install the design for one evaluation (nothing when the chip file states none)."""
    if not design:
        yield
        return
    import vlsr.logic as logic
    from vlsr.accuracy import TURN
    from vlsr.backends import openroad
    from vlsr.mappers import systolic
    TURN.acquire()
    saved = logic.logic_profile, openroad.matrix_mesh, systolic._panel
    openroad.matrix_mesh = lambda fmt, rows, cols, **_: adjust_mesh(
        mesh(fmt, (rows, cols * (2 if fmt == "bf16" else 1))), design)
    logic.logic_profile = lambda *a, **k: _edit_profile(saved[0](*a, **k), design)
    systolic._panel = _output_stationary_cycles(saved[2])
    try:
        yield
    finally:
        logic.logic_profile, openroad.matrix_mesh, systolic._panel = saved
        TURN.release()


# ------------------------------------------------------------------ the check on the scaling
def check_against_routed():
    """The block composition against every weight-stationary mesh we routed: percent, composed over routed.

    ``macro``: routed blocks joined in a routed top, the way the composition assumes. ``flat``: the whole mesh placed and routed
    as one block, at 50% utilisation and with no channels."""
    from vlsr.backends import openroad
    from vlsr.techpack import data_file
    rows, folder = [], Path(data_file("openroad.gemmini_blocks")).parent
    for name in ("nangate45_gemmini_macro_route.json", "nangate45_gemmini_macro_route_bf16.json"):
        for r in json.loads((folder / name).read_text()):
            if "composed" not in r:                    # the hierarchical bf16 test structure is a different floorplan
                continue
            fmt, (m, n), routed = r["format"], r["mesh"], r["routed"]
            ours = mesh(fmt, (m, n * (2 if fmt == "bf16" else 1)))
            rows.append({"kind": "macro", "format": fmt, "mesh": [m, n],
                         "area": 100 * (ours["area_mm2"] / routed["core_area_mm2"] - 1),
                         "power": 100 * r["relative_error"]["active_power_w"],
                         "period": 100 * (1000 / ours["fmax_ghz"] / routed["period_ps"] - 1)})
    for r in openroad._load()["meshes"]:
        fmt, stages = r["format"], r.get("mac_pipeline_stages", 0)
        if ((r["tile_rows"], r["tile_columns"], r["tile_latency"]) != (1, 1, 0) or r["columns"] % BLOCK
                or stages != (2 if fmt == "bf16" else 0)):
            continue
        routed = openroad._metrics(r, "real")
        ours = mesh(fmt, (r["rows"], r["columns"] * (2 if fmt == "bf16" else 1)))
        rows.append({"kind": "flat", "format": fmt, "mesh": [r["rows"], r["columns"]],
                     "area": 100 * (ours["area_mm2"] / routed["area_mm2"] - 1),
                     "energy_per_mac": 100 * (ours["energy_pj_per_mac"] / routed["energy_pj_per_mac"] - 1),
                     "idle": 100 * (ours["idle_pj_per_cycle"] / routed["idle_pj_per_cycle"] - 1),
                     "period": 100 * (routed["fmax_ghz"] / ours["fmax_ghz"] - 1)})
    return rows

"""Routed compute organizations for the design-space study.

Published accelerators anchor the organization. The selected process supplies routed clock,
area and energy measurements. A physical package supplies the memory hierarchy and fabric.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
import math
from typing import Any

from vlsr.backends import openroad
from vlsr.backends.openroad_vector import FMA_SOURCE_OPERANDS, RESOURCE_FIELDS, vector_bank
from vlsr.ir import FORMAT_BITS
from vlsr.presets import HW_DIR
from vlsr.process_nodes import process_node
from vlsr.spec import load_yaml
from vlsr.evaluate import BITS_PER_BYTE, HZ_PER_GHZ

_GROQ_PIPELINE = "https://arxiv.org/abs/2206.11062"
_EXECUTION = HW_DIR.parent / "fabric" / "execution.yaml"
# Gemmini RTL evidence for the array knobs: the same commit as the routed NanGate45 meshes
# (data/openroad/nangate45_gemmini_comparison.json generator_commit).
GEMMINI_RTL = "github.com/ucb-bar/gemmini@8c3f9923a44a2fe2c7930587be297d6d4f8c09ca, src/main/scala/gemmini"
GEMMINI_EVIDENCE = {
    "fold_pipelining": (
        f"Pipelined folds, as Gemmini ({GEMMINI_RTL}): each PE holds two weight registers c1/c2 and the propagate "
        "bit selects which one multiplies while the other takes the next tile (PE.scala lines 70-71, 118-131: "
        "WS branch, mac in_b := c2 while c1 := in_d, and the reverse); the execute controller feeds one row of A, B "
        "and the next tile's D per fire for block_size fires when a new tile is preloaded (ExecuteController.scala "
        "lines 200, 285-301) and MeshWithDelays accepts the next request at last_fire without draining "
        "(MeshWithDelays.scala lines 110-128), so per tile max(streamed rows, R) cycles and one fill/drain per run."),
    "weight_load": (
        f"One row per cycle down a shift chain, as Gemmini ({GEMMINI_RTL}): D enters the top of the mesh one "
        "row-vector per fire (ExecuteController.scala lines 253, 437-439: d_address = base + block_size - 1 - "
        "d_fire_counter) and moves down each column through out_c -> in_d (Tile.scala lines 64-71, Mesh.scala "
        "lines 67-72)."),
    "partial_sum_unit": (
        f"Partial sums over K folds accumulate in the accumulator SRAM at the mesh output, as Gemmini "
        f"({GEMMINI_RTL}): AccumulatorMem.scala lines 113-129 and 180-188 (a write with acc set reads the old row, "
        "adds it in AccPipe, lines 63-70, and writes the sum back); H. Genc et al., \"Gemmini: Enabling Systematic "
        "Deep-Learning Architecture Evaluation via Full-Stack Integration,\" DAC 2021 (arXiv:1911.09925v3), Sec. "
        "III-A (the array \"writes results to a local accumulator storage with a higher bitwidth than the inputs\") "
        "and Fig. 6a (a 64 KB accumulator beside a 16x16 array). Read-modify-write traffic is charged at the "
        "nearest level that may hold partial sums (OpenRAM-characterized on-die SRAM); each add at the FPnew bank's "
        "routed int32/fp32 add energy (data/openroad/nangate45_fpnew_characterization.json), an upper bound for a "
        "bare accumulator adder because it includes the lane's operand and result registers (assumption: the "
        "bare adder is 0.3-1.0x of it)."),
}


@lru_cache
def _profile_catalog():
    return load_yaml(HW_DIR.parent / "fabric" / "logic.yaml")


def logic_profile_inputs():
    """Authored architecture choices and their implementation assumptions."""
    catalog = _profile_catalog()
    return {**catalog["profiles"], "geometry": catalog["geometry"]}


def logic_profiles():
    """Names and citations for the available local compute organizations."""
    return {name: {"description": profile["organization"], "source": profile["source"]}
            for name, profile in _profile_catalog()["profiles"].items()}


MAX_MESH_SIDE = 100_000  # numerical: a mesh this wide is already larger than a wafer
MAX_ARRAYS = 10**9      # numerical: far past any wafer (about 1e6 cores), below where areas and powers overflow


def logic_profile(name: str, *, array_count: int | None = None,
                  compute_area_budget_mm2: float | None = None,
                  formats: Sequence[str] = ("int8", "bf16"),
                  matrix_rows: int | None = None,
                  matrix_columns: Mapping[str, int] | None = None,
                  matrix_energy: str = "characterized",
                  matrix_clock: str = "auto",
                  matrix_area: str = "characterized",
                  matrix_tile_rows: int = openroad.STOCK_TILE_SIDE,
                  matrix_tile_columns: int = openroad.STOCK_TILE_SIDE,
                  matrix_tile_latency: int = openroad.STOCK_TILE_DELAY,
                  matrix_output_delay: int | None = None,
                  mac_pipeline_stages: int | None = None,
                  vector_lanes: int | None = None,
                  vector_dividers: int | None = None,
                  vector_pipeline_registers: int | None = None,
                  vector_arithmetic: str | None = None,
                  fold_pipelining: str | None = None,
                  split_reduction: bool = False,
                  weight_load_rows_per_cycle: int | None = None,
                  weight_load_mode: str = "shift_chain",
                  vector_banks_per_array: int = 1,
                  partial_sum_unit: str | None = "vpu", process=None) -> dict[str, Any]:
    """Build raw ``HardwareSpec.compute`` mappings and an auditable per-chip intake budget.

    ``matrix_columns`` sets a format's physical mesh columns; by default INT8 is square and BF16 has half the
    columns for equal weight-port width. ``matrix_energy`` is ``characterized`` (use post-layout simulated energies of an
    exactly matching implementation when one is recorded) or ``composed`` (block composition only). ``matrix_clock``
    is ``auto`` (cap the compact clock estimate of an exactly matching mesh at the period its implementation was
    signed off at) or ``composed`` (the compact estimate). ``matrix_area`` is ``characterized`` (use the measured core
    area of an exactly matching implementation on a compact floorplan when one is recorded) or ``composed``. The
    three choices are independent.
    ``array_count`` overrides the number of independent banks. ``compute_area_budget_mm2``
    selects the largest whole number of banks fitting the supplied compute-only silicon area.
    The accumulator, bulk SRAM, interface circuitry, and NoC require additional area. The
    default mixed precision tile reserves independent INT8 and BF16 MAC paths, sized for
    half-rate BF16. Both paths use the same modeled clock and never execute concurrently.

    ``fold_pipelining`` defaults to serialized folds ("none") on the 45 nm meshes and to the routed profile's own
    convention on a routed process; ``partial_sum_unit`` defaults to the vector unit. Gemmini's RTL (GEMMINI_RTL, read
    at the commit the routed meshes were built from) supports "pipelined" folds (each PE double-buffers its stationary
    weight) and "accumulator" partial sums (added in the array's own accumulator SRAM adders); select them explicitly.
    """
    catalog = _profile_catalog()
    profiles, geometry = catalog["profiles"], catalog["geometry"]
    if not isinstance(name, str) or name not in profiles:
        raise ValueError(f"unknown logic profile {name!r}; choose from {sorted(profiles)}")
    design = profiles[name]
    process = process or process_node("freepdk45", "hardware.dies.node")
    routed_compute = process.routed_compute
    default_rows = routed_compute["rows"] if routed_compute else design["rows"]
    rows = default_rows if matrix_rows is None else matrix_rows
    if type(rows) is not int or rows < 2 or rows % 2:
        raise ValueError("logic.matrix_rows must be a positive even integer")
    if rows > MAX_MESH_SIDE:
        raise ValueError(f"logic.matrix_rows: at most {MAX_MESH_SIDE:,} rows per array")
    default_count = design["default_banks"]
    organization, source = design["organization"], design["source"]
    if (not isinstance(formats, Sequence) or isinstance(formats, (str, bytes)) or not formats
            or any(f not in ("int8", "bf16") for f in formats) or len(set(formats)) != len(formats)):
        raise ValueError("logic.formats must be a nonempty list of distinct int8 and/or bf16 formats")
    formats = tuple(formats)
    format_columns = {"int8": rows, "bf16": rows // 2}
    if matrix_columns is not None:
        if (not isinstance(matrix_columns, Mapping) or not matrix_columns
                or any(f not in formats for f in matrix_columns)):
            raise ValueError("logic.matrix_columns maps installed formats to physical mesh column counts")
        for fmt, value in matrix_columns.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"logic.matrix_columns.{fmt} must be a positive integer")
            if value > MAX_MESH_SIDE:
                raise ValueError(f"logic.matrix_columns.{fmt}: at most {MAX_MESH_SIDE:,} columns per array")
            format_columns[fmt] = value
    format_columns = {f: format_columns[f] for f in formats}
    if matrix_energy not in ("characterized", "composed"):
        raise ValueError("logic.matrix_energy must be characterized or composed")
    if matrix_clock not in ("auto", "composed"):
        raise ValueError("logic.matrix_clock must be auto or composed")
    if matrix_area not in ("characterized", "composed"):
        raise ValueError("logic.matrix_area must be characterized or composed")
    tile = {"tile_rows": matrix_tile_rows, "tile_columns": matrix_tile_columns,
            "tile_latency": matrix_tile_latency}
    if matrix_output_delay is not None:
        tile["output_delay"] = matrix_output_delay
    for field, value in tile.items():
        if type(value) is not int or value < int(field in ("tile_rows", "tile_columns")):
            raise ValueError(f"logic.matrix_{field} must be an integer in the qualified geometry")
    if mac_pipeline_stages is None:
        recommended = {}
        if not routed_compute:
            recommended = openroad.matrix_catalog()["defaults"].get("mac_pipeline_stages_by_rows", {})
        default_tile = (matrix_tile_rows, matrix_tile_columns, matrix_tile_latency) == (1, 1, 0)
        mac_pipeline_stages = 0
        if "bf16" in formats and default_tile and not routed_compute:
            mac_pipeline_stages = recommended.get(str(rows)) if format_columns["bf16"] == rows // 2 else None
            if mac_pipeline_stages is None:
                mac_pipeline_stages = openroad.tiling_block_stages("bf16", rows, format_columns["bf16"],
                                                                   matrix_tile_latency)
    if type(mac_pipeline_stages) is not int or mac_pipeline_stages not in (0, 1, 2):
        raise ValueError("logic.mac_pipeline_stages must be an integer from 0 to 2")
    if mac_pipeline_stages and "bf16" not in formats:
        raise ValueError("logic.mac_pipeline_stages requires a BF16 mesh; INT8 stays stock Gemmini")
    if array_count is not None and (type(array_count) is not int or array_count < 1):
        raise ValueError("array_count must be a positive integer")
    if array_count is not None and array_count > MAX_ARRAYS:
        raise ValueError(f"array_count: at most {MAX_ARRAYS:,} arrays")
    if array_count is not None and compute_area_budget_mm2 is not None:
        raise ValueError("give either array_count or compute_area_budget_mm2")

    if compute_area_budget_mm2 is not None and (
            type(compute_area_budget_mm2) not in (int, float) or not 0 < compute_area_budget_mm2 < math.inf):
        raise ValueError("logic.compute_area_budget_mm2 must be a finite positive number")
    if fold_pipelining not in (None, "none", "double_buffered", "pipelined"):
        raise ValueError("logic.fold_pipelining must be 'none', 'double_buffered', or 'pipelined'")
    if type(split_reduction) is not bool:
        raise ValueError("logic.split_reduction must be a Boolean")
    if weight_load_mode not in ("shift_chain", "broadcast"):
        raise ValueError("logic.weight_load_mode must be 'shift_chain' or 'broadcast'")
    rows_per_cycle = 1 if weight_load_rows_per_cycle is None else weight_load_rows_per_cycle
    if type(rows_per_cycle) is not int or not 1 <= rows_per_cycle <= rows:
        raise ValueError(f"logic.weight_load_rows_per_cycle must be an integer from 1 to {rows}")
    if type(vector_banks_per_array) is not int or vector_banks_per_array < 1:
        raise ValueError("logic.vector_banks_per_array must be a positive integer")
    if partial_sum_unit not in ("vpu", "accumulator", None):
        raise ValueError("logic.partial_sum_unit must be 'vpu', 'accumulator', or null")

    if routed_compute:
        from vlsr.process_routed_logic import routed_logic_profile

        if rows % default_rows:
            raise ValueError(f"logic.matrix_rows: {process.name} has qualified {default_rows}-row meshes "
                             f"(give a multiple of {default_rows} to tile them)")
        if matrix_columns is not None:
            raise ValueError(f"logic.matrix_columns: {process.name} has qualified mesh columns")
        for field, value in tile.items():
            if value != int(field in ("tile_rows", "tile_columns")):
                raise ValueError(f"logic.matrix_{field}: no qualified geometry for {process.name}")
        if mac_pipeline_stages:
            raise ValueError(f"logic.mac_pipeline_stages: {process.name} has qualified stock Gemmini")
        vector_geometry = routed_compute["vector_geometry"]
        requested = {"vector_lanes": vector_lanes, "vector_dividers": vector_dividers,
                     "vector_pipeline_registers": vector_pipeline_registers, "vector_arithmetic": vector_arithmetic}
        # Lanes replicate the routed bank (each copy brings its own divider); dividers may be fewer than copies.
        copies = 1
        if vector_lanes is not None:
            measured = vector_geometry["vector_lanes"]
            if type(vector_lanes) is not int or vector_lanes < measured or vector_lanes % measured:
                raise ValueError(f"logic.vector_lanes: {process.name} has a routed {measured}-lane bank "
                                 f"(give a multiple of {measured} to replicate it)")
            copies = vector_lanes // measured
        dividers = None
        if vector_dividers is not None:
            if (type(vector_dividers) is not int or vector_dividers < 1
                    or vector_dividers > copies * vector_geometry["vector_dividers"]):
                raise ValueError(f"logic.vector_dividers: at most {copies * vector_geometry['vector_dividers']} "
                                 f"with {copies} routed bank copies")
            dividers = vector_dividers
        for field in ("vector_pipeline_registers", "vector_arithmetic"):
            measured, value = vector_geometry[field], requested[field]
            if value is not None and (type(value) is not type(measured) or value != measured):
                raise ValueError(f"logic.{field}: {process.name} has qualified {measured!r} for this field")
        from vlsr.techpack import active as active_techpack

        exact = bool(active_techpack().routed_vector_instructions) or copies > 1 or dividers is not None
        return routed_logic_profile(process, name, design, formats, array_count, compute_area_budget_mm2,
                                    tiles=rows // default_rows, vector_copies=copies, vector_dividers=dividers,
                                    exact_vector=exact, fold_pipelining=fold_pipelining,
                                    partial_sum_unit=partial_sum_unit)
    if process.openroad_platform != "nangate45":
        raise ValueError(f"hardware.dies.node: {process.name} has no qualified Gemmini and FPnew compute bank")
    fold_pipelining = fold_pipelining or "none"

    cols = max(rows, *format_columns.values())
    estimates = {fmt: openroad.matrix_mesh(fmt, rows, format_columns[fmt], **tile,
                                          mac_pipeline_stages=mac_pipeline_stages if fmt == "bf16" else 0,
                                          energy=matrix_energy, clock=matrix_clock, area=matrix_area)
                 for fmt in formats}
    from vlsr import node_scaling
    signoff = node_scaling.active()
    kit = "ASAP7 sign-off" if signoff is None or signoff.node == 7 else "ASAP5 estimated"
    signoff = signoff.period_ratio or None if signoff is not None else None
    if signoff:
        # clock basis asap7_signoff or asap5_estimate: each block's 45 nm ceiling over its period ratio.
        estimates = {fmt: {**mesh, "fmax_ghz": mesh["fmax_ghz"] / signoff[fmt],
                           "fmax_basis": f"45 nm {1 / mesh['fmax_ghz']:.4g} ns x {kit} ratio {signoff[fmt]:.4g}"}
                     for fmt, mesh in estimates.items()}
    matrix_clock = min(mesh["fmax_ghz"] for mesh in estimates.values())
    bank, vector_source = vector_bank(vector_lanes, vector_dividers, vector_pipeline_registers, vector_arithmetic)
    vector_fmax = 1000 / bank["certified_period_ps"] / (signoff["fpnew"] if signoff else 1.0)
    clock = min(matrix_clock, vector_fmax)
    clock_binding = [f"Gemmini {fmt.upper()}" for fmt, mesh in estimates.items() if mesh["fmax_ghz"] == clock]
    if vector_fmax == clock:
        clock_binding.append("FPnew vector bank")
    vector_area = bank["core_area_um2"] / 1e6
    vector_leakage = bank["leakage_w"]
    matrix_area = sum(e["area_mm2"] for e in estimates.values())
    bank_area = matrix_area + vector_banks_per_array * vector_area
    if compute_area_budget_mm2 is not None:
        if compute_area_budget_mm2 < bank_area:
            raise ValueError(f"compute_area_budget_mm2 must fit at least one {bank_area:.5g} mm² compute bank")
        count = math.floor(compute_area_budget_mm2 / bank_area)
    else:
        count = array_count or default_count
    vpu_count = count * vector_banks_per_array

    fold_desc = {
        "none": "Each tile loads its stationary weights before execution and drains before the next tile.",
        "double_buffered": "Next stationary tile loads into shadow registers concurrently with execution; fill/drain remain sequential.",
        "pipelined": "Next stationary tile loads into Gemmini c1/c2 shadow registers concurrently with execution and pipelined folds.",
    }[fold_pipelining]
    load_desc = (
        "Gemmini shifts one row into the inactive stationary registers per cycle."
        if rows_per_cycle == 1 and weight_load_mode == "shift_chain"
        else f"Declared weight loader delivers {rows_per_cycle} rows/cycle via {weight_load_mode} into stationary registers."
    )
    if fold_pipelining == "pipelined":
        fold_desc += " " + GEMMINI_EVIDENCE["fold_pipelining"]
    if rows_per_cycle == 1 and weight_load_mode == "shift_chain":
        load_desc += " " + GEMMINI_EVIDENCE["weight_load"]
    matrix_assumptions = {
        "rate_ceiling_ghz": "All execution routes share the specified clock. This design allocates no higher clock mode.",
        "freq_ghz": "Shared clock is the lowest of the installed Gemmini and FPnew clock ceilings.",
        "fold_pipelining": fold_desc,
        "weight_load_rows_per_cycle": load_desc,
        "area_mm2": "Sum of the selected Gemmini mesh core areas. SRAM, controller and NoC area are budgeted separately.",
    }
    characterized = {fmt: e["characterized_energy"] for fmt, e in estimates.items() if "characterized_energy" in e}
    if characterized:
        composed = [fmt.upper() for fmt in characterized if "characterized_area" not in estimates[fmt]]
        matrix_assumptions["energy_pj_per_mac"] = (
            "Post-layout simulated per-event energies of a separately implemented mesh of the same format and geometry, "
            "transferred to this mesh. "
            + (f"The {' and '.join(composed)} mesh area comes from the block composition. " if composed else "")
            + " ".join(" ".join(c["limitations"]) for c in characterized.values()))
    for basis, wording in ((False, "is the measured core"), (True, "is estimated from the measured cells")):
        areas = [fmt.upper() for fmt, e in estimates.items()
                 if "characterized_area" in e and bool(e["characterized_area"].get("estimate")) is basis]
        if areas:
            matrix_assumptions["area_mm2"] += (f" The {' and '.join(areas)} mesh core area {wording} of a "
                                               "separately implemented mesh of the same geometry on a compact floorplan.")
    capped = [fmt.upper() for fmt, e in estimates.items() if "reference_clock" in e]
    if capped:
        matrix_assumptions["freq_ghz"] += (f" The {' and '.join(capped)} compact clock estimate, which is not signed "
                                           "off, is capped at the period a matching implementation was signed off at.")
    register_write_pj = {fmt: estimates[fmt]["weight_shift_pj_per_write"] for fmt in formats}
    matrix_assumptions["stationary_write_energy_pj"] = (
        "Each loaded weight traverses the mesh shift chain. The measured energy is per physical write above clocked idle."
        if weight_load_mode == "shift_chain"
        else "Broadcast load writes each stationary register once using the routed per-write energy baseline."
    )
    matrix = {
        "name": "mxu", "kind": "systolic", "count": count, "shape": [rows, cols], "freq_ghz": clock,
        "rate_ceiling_ghz": clock,
        "systolic_columns_by_format": {f: format_columns[f] for f in formats},
        "systolic_fill_cycles_by_format": {f: estimates[f]["fill_drain_cycles"] for f in formats},
        "macs_per_pe_per_cycle": {f: format_columns[f] / cols for f in formats},
        "accumulator_fmt": {f: "int32" if f == "int8" else "fp32" for f in formats},
        "energy_pj_per_mac": {f: estimates[f]["energy_pj_per_mac"] for f in formats},
        "weight_load_pj_per_pe": register_write_pj,
        "stationary_write_energy_pj": register_write_pj,
        "area_mm2": count * matrix_area,
        "leakage_w": count * sum(e["leakage_w"] for e in estimates.values()),
        "executes": ["matmul"], "mapper": "analytic", "dataflow": "weight_stationary",
        "fold_pipelining": fold_pipelining, "split_reduction": split_reduction,
        "weight_load_rows_per_cycle": rows_per_cycle, "weight_load_mode": weight_load_mode,
        "source": f"{organization} ({source}). " + " ".join(e["source"] for e in estimates.values()),
        "assumptions": matrix_assumptions,
    }
    if "bf16" in formats:
        matrix["emulates"] = load_yaml(_EXECUTION)["matrix_emulation"]["emulates"]
        matrix_assumptions["emulates"] = (
            "Cost estimate for three BF16 terms per logical FP32 product in the normal exponent range. "
            "Cancellation can expose discarded terms. Overflow and subnormal rounding can change results. "
            "The evaluator prices vector work and does not certify numerical accuracy.")
    resource_count = {resource: bank[field] for resource, field in RESOURCE_FIELDS.items()}
    if bank.get("sfu_units"):            # a special-function unit beside the bank (chipspec special_units.sfu)
        resource_count["sfu"] = bank["sfu_units"]
    instructions = bank["instructions"]
    vector_rates = {op: resource_count[entry["resource"]] / entry["issue_cycles"]
                    for op, entry in instructions.items()}
    vector_energies = {op: entry["dynamic_pj"] for op, entry in instructions.items()}
    vector = {
        "name": "vpu", "kind": "vector", "executes": ["vector", "gather"], "count": vpu_count,
        "freq_ghz": clock, "rate_ceiling_ghz": clock, "flops_per_cycle": 2 * vector_rates["fma"],
        "area_mm2": vector_area * vpu_count, "leakage_w": vector_leakage * vpu_count,
        "vector_rates": vector_rates, "energy_pj_per_vector_op": vector_energies,
        "vector_instructions": {op: entry["result_latency_cycles"] for op, entry in instructions.items()},
        "vector_resources": {op: entry["resource"] for op, entry in instructions.items()},
        "vector_resource_width": resource_count,
        "source": vector_source,
        "assumptions": {
            "freq_ghz": "One fixed-voltage clock domain for the vector bank and matrix datapaths.",
            "area_mm2": "Placed FPnew and Ara execution blocks, operand and result registers, and clock tree.",
            "vector_rates": "Physical issue intervals and shared lane and divider occupancy. Dependent phases serialize.",
        },
    }
    vector_internal = {op: entry["internal_pj"] / entry["dynamic_pj"] for op, entry in instructions.items()
                       if "internal_pj" in entry and entry["dynamic_pj"]}
    # The routed collector uses the same add measurement for a reduction step.
    if "add" in vector_internal:
        vector_internal["reduce"] = vector_internal["add"]
    vector["internal_energy_fraction"] = {f"energy_pj_per_vector_op:{op}": value for op, value in vector_internal.items()}
    plain_flops = {"add": 1, "mul": 1, "fma": 2}
    if plain_flops.keys() <= vector_internal.keys():
        # Componentwise maxima bound every mixture over the temperature sweep.
        internal_pj = max(vector_energies[op] * vector_internal[op] / count for op, count in plain_flops.items())
        load_pj = max(vector_energies[op] * (1 - vector_internal[op]) / count for op, count in plain_flops.items())
        vector["energy_pj_per_flop"] = internal_pj + load_pj
        vector["internal_energy_fraction"]["energy_pj_per_flop"] = internal_pj / (internal_pj + load_pj)
        vector["assumptions"]["energy_pj_per_flop"] = (
            "For untyped plain arithmetic, separately bound routed internal and load energy per FLOP "
            "over addition, multiplication, and fused multiply-add. A reduction step uses the add measurement.")
    split_basis = ("OpenSTA report_power Internal share of the routed block's dynamic energy; the Switching share is "
                   "load C x VDD^2.")
    vector["assumptions"]["internal_energy_fraction"] = split_basis
    matrix["internal_energy_fraction"] = {
        f"energy_pj_per_mac:{f}": estimates[f]["internal_pj_per_mac"] / estimates[f]["energy_pj_per_mac"]
        for f in formats if estimates[f].get("internal_pj_per_mac") is not None}
    matrix["internal_energy_fraction"].update({
        f"{field}:{fmt}": estimates[fmt]["weight_shift_internal_pj_per_write"] / register_write_pj[fmt]
        for fmt in formats if estimates[fmt].get("weight_shift_internal_pj_per_write") is not None
        for field in ("weight_load_pj_per_pe", "stationary_write_energy_pj")})
    matrix_assumptions["internal_energy_fraction"] = (
        f"{split_basis} Wires joining assembled blocks are load switching.")
    # Always-clocked mesh and bank power uses the routed idle capture at the shared clock. The mesh capture
    # holds valid and presents zero operands after fill. Its operation energies are measured above this baseline.
    matrix_idle_pj = sum(e["idle_pj_per_cycle"] for e in estimates.values())
    powered_idle_w = {matrix["name"]: count * clock / 1000 * matrix_idle_pj,
                      vector["name"]: vpu_count * clock / 1000 * bank["idle_pj_per_cycle"]}
    powered_idle_internal = {vector["name"]: bank["idle_internal_pj_per_cycle"] / bank["idle_pj_per_cycle"]}
    if all(e.get("idle_internal_pj_per_cycle") is not None for e in estimates.values()):
        powered_idle_internal[matrix["name"]] = (sum(e["idle_internal_pj_per_cycle"] for e in estimates.values())
                                                 / matrix_idle_pj)
    matrix["partial_sum_unit"] = vector["name"] if partial_sum_unit == "vpu" else None
    if partial_sum_unit == "accumulator":
        matrix["accumulator_add_energy_pj"] = {
            f: instructions["int_add" if matrix["accumulator_fmt"][f] == "int32" else "add"]["dynamic_pj"]
            for f in formats}
        matrix_assumptions["partial_sum_unit"] = GEMMINI_EVIDENCE["partial_sum_unit"]

    clock_hz = clock * HZ_PER_GHZ
    per_array_ingress = {f: rows_per_cycle * format_columns[f] * FORMAT_BITS[f] / BITS_PER_BYTE * clock_hz
                         for f in formats}
    # Matrix input is the sum of occupied bank ports; the mapper can reduce it for sparse/output-limited waves.
    ingress = {f: per_array_ingress[f] + rows * FORMAT_BITS[f] / BITS_PER_BYTE * clock_hz for f in formats}
    matrix["operand_ingress_bytes_per_s"] = count * max(ingress.values())
    matrix["operand_ingress_bytes_per_s_by_format"] = {fmt: count * rate for fmt, rate in ingress.items()}
    matrix_assumptions["operand_ingress_bytes_per_s_by_format"] = (
        "Combined activation and weight input ports at the shared clock. Only uncapped bank traffic "
        "can use the whole array port; the physical controller fabrics are modeled separately.")

    useful_rates = {**vector_rates, **{op: row["ideal_results_per_cycle"] for op, row in bank["recipes"].items()}}
    return {
        "name": name, "organization": organization, "requires_region_routing": design.get("requires_region_routing", False),
        "node": process.name, "logic_library": process.logic_library,
        "die_area_mm2": None, "logic_area_estimate_mm2": count * bank_area,
        "compute_area_per_array_mm2": bank_area, "array_count": count, "formats": list(formats),
        "compute": [matrix, vector],
        "powered_idle_w": powered_idle_w, "powered_idle_internal_fraction": powered_idle_internal,
        "matrix": {"unit": matrix["name"], "banks_per_rank": count, "meshes": estimates, "clock_ghz": clock,
                   "clock_binding": clock_binding, "mac_pipeline_stages": mac_pipeline_stages,
                   "partial_sum_unit": matrix["partial_sum_unit"],
                   "design_dependence": "Mesh dimensions determine fold size and input width. Tile and MAC pipelines "
                                        "set fill/drain cycles. The shared clock, MAC energy, weight shifts, area "
                                        "and idle power follow the selected meshes."},
        "peak_macs_per_s": {f: count * rows * format_columns[f] * clock_hz for f in formats},
        "vector": {
            **bank, "unit": vector["name"], "banks_per_rank": vpu_count, "source": vector_source,
            "clock_ghz": clock, "routed_ceiling_ghz": vector_fmax,
            "matrix_clock_limit_ghz": matrix_clock, "domain": "shared with matrix",
            "matrix_peak_rate_fraction": clock / matrix_clock,
            "clock_binding": "vector bank timing" if clock < matrix_clock else "matrix clock limit",
            "operations_per_cycle_per_bank": useful_rates,
            "operations_per_s_per_rank": {op: vpu_count * rate * clock_hz for op, rate in useful_rates.items()},
            "installed_area_mm2": vpu_count * vector_area, "installed_leakage_w": vpu_count * vector_leakage,
            "operand_port_bytes_per_cycle": {"arithmetic": 16 * bank["vector_lanes"],
                                             "divider": 8 * bank["vector_dividers"]},
            "design_dependence": (
                "Installed vector area, clock power, and leakage follow the selected bank. Its instruction capacity, "
                "dependency latency, and shared clock affect vector-limited work and can limit matrix throughput."
            ),
            "result_port_bytes_per_cycle": 4 * sum(resource_count.values()),
        },
        "vector_ingress": {
            "unit": vector["name"], "operation": "fma",
            "operands_per_operation": FMA_SOURCE_OPERANDS, "element_bits": FORMAT_BITS["fp32"],
            "peak_bytes_per_s": vpu_count * vector["vector_rates"]["fma"] * FMA_SOURCE_OPERANDS
            * FORMAT_BITS["fp32"] / BITS_PER_BYTE * clock_hz,
            "derivation": "vector_rates.fma per tile × FMA source operands × FP32 element width × logic clock × tiles",
            "scope": "Each issuing FPnew FMA lane reads its three FP32 source operands per cycle, the rate the "
                     "vector compute model issues at."},
        "ingress": {"rows_per_cycle": rows_per_cycle, "tile_load_cycles": rows // rows_per_cycle,
                    "per_array_bytes_per_s": per_array_ingress,
                    "peak_bytes_per_s": {f: count * rate for f, rate in per_array_ingress.items()},
                    "scope": "Local stationary weight input. Peak is the sum of occupied arrays' ports.",
                    "derivation": "rows per cycle × effective columns × format bytes × logic clock × active arrays"},
        "sources": [source, geometry["source"], _GROQ_PIPELINE],
        "assumptions": {
            "memory": "Each array consumes the weights for its own output tile. A placement must provide local "
                      "SRAM banks and stage or distribute tensors across tiles before claiming aggregate bandwidth.",
            "logic_area": "Matrix paths and routed vector-bank core area. Accumulator SRAM and fabric are budgeted separately.",
            "powered_idle": "Routed idle energy per cycle at the installed shared clock. The mesh capture holds "
                            "valid and presents zero operands after fill with stationary weights.",
        },
    }

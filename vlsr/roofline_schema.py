"""The Very Large Scale Roofline report: its data structure (docs/roofline_schema.md).

One step (decode, prefill, or a training step or one of its passes) of one model on one chip (or system), itemized by
every boundary data crosses, from the array's registers out to the rack, in time and in energy. Each row gives a floor
(bytes / bandwidth and bytes x energy per bit, or FLOPs / peak and FLOPs x energy per op) beside what the engine
actually charged, so the gap to each floor is itemized.

Entry points (all return a :class:`RooflineReport` as a plain dict, JSON-serialisable):

* Python: ``vlsr.roofline.roofline_report(model, chip, *, phase="decode", batch=1, context=4096, **options)``
* CLI: ``vlsr roofline MODEL CHIP [--phase decode|prefill|train|train_fwd|train_bwd] [--batch N] [--ctx N] [--json]``
* HTTP: ``GET /api/roofline?model=<id or path>&chip=<preset, hardware or design yaml>&phase=..&batch=..&ctx=..``

Units are SI throughout: bytes, bytes/s, J, J/bit, s, W, FLOP, FLOP/s. ``None`` means the quantity does not apply or
is not modelled for this chip (never zero as a stand-in); ``provenance`` says which.
"""
from __future__ import annotations

from typing import List, Literal, Optional, TypedDict

SCHEMA_VERSION = 1

# train is one optimizer step (forward, backward and the parameter update); train_fwd and train_bwd are its two passes.
Phase = Literal["decode", "prefill", "train", "train_fwd", "train_bwd"]

# Boundary levels, innermost first. The order is the report's row order.
LEVELS = (
    "register",        # register file / systolic-array operand registers
    "local_sram",      # SRAM next to the array (scratchpad, accumulator, L1/shared memory)
    "on_die_bus",      # on-die network / bus between SRAM tiers (L2, NoC)
    "die_edge",        # die edge: HBM PHY / memory controller crossing
    "hbm",             # the DRAM devices themselves (array + TSV + base die)
    "die_to_die",      # bond, microbump, interposer between dies in one package
    "package_board",   # package to board (SerDes off the package, board traces)
    "chip_to_chip",    # direct chip-to-chip links (a fully connected board, no switch)
    "scale_up",        # scale-up link (NVLink-class, within a node/pod)
    "scale_out",       # scale-out network (NIC, switch tiers)
    "rack",            # the rack as a whole (switch and NIC power not tied to one level's bytes)
)
Level = Literal["register", "local_sram", "on_die_bus", "die_edge", "hbm", "die_to_die", "package_board",
                "chip_to_chip", "scale_up", "scale_out", "rack"]
# Evidence behind a row's constants, read from their sources (never typed per row): measured-validated (fitted on our
# measurements), characterized (our SPICE / OpenROAD / OpenRAM runs), published (datasheet, standard, paper),
# derived (computed by the engine from other inputs), assumption (stated assumption, or not modelled),
# extrapolated (a fitted term used beyond the range it was measured over).
Evidence = Literal["measured-validated", "characterized", "published", "derived", "assumption", "extrapolated"]

# Where a number came from. "engine" = computed by the simulator for this step; "datasheet" / "paper" = a published
# value with its citation in *_source; "calibrated" = fitted on measurements (the fit named in *_source);
# "assumption" = an explicit labelled assumption with a range in *_source; "not_modelled" = the chip has no model for it.
Provenance = Literal["engine", "datasheet", "paper", "spice", "calibrated", "assumption", "not_modelled"]


class BoundaryRow(TypedDict):
    name: str                              # e.g. "hbm", "nvlink", "l2_noc", "accumulator_sram"
    level: Level
    present: bool                          # False: the chip has no such boundary (row kept so views align)
    bytes_per_step: Optional[float]        # bytes crossing this boundary in one step (both directions summed)
    bandwidth_bytes_per_s: Optional[float]
    bandwidth_source: Optional[str]
    energy_per_bit_j: Optional[float]      # J/bit (multiply by 1e12 for pJ/bit)
    energy_per_bit_source: Optional[str]
    time_floor_s: Optional[float]          # bytes_per_step / bandwidth_bytes_per_s
    energy_floor_j: Optional[float]        # bytes_per_step * 8 * energy_per_bit_j
    actual_time_s: Optional[float]         # time the engine attributes to this boundary (critical-path share or busy time)
    actual_energy_j: Optional[float]       # energy the engine charges to this boundary for the step
    time_gap_s: Optional[float]            # actual_time_s - time_floor_s
    energy_gap_j: Optional[float]          # actual_energy_j - energy_floor_j
    provenance: Provenance                 # of the bandwidth / energy-per-bit pair (worst of the two)
    evidence: Evidence
    note: str


class ComputeFloor(TypedDict):
    unit: str                              # e.g. "sm_tensor", "sm_fp32", "sm_sfu", "array", "vector"
    flops_per_step: float
    peak_flops_per_s: Optional[float]
    peak_source: Optional[str]
    energy_per_op_j: Optional[float]       # J per FLOP on this unit
    energy_per_op_source: Optional[str]
    time_floor_s: Optional[float]          # flops_per_step / peak_flops_per_s
    energy_floor_j: Optional[float]        # flops_per_step * energy_per_op_j
    actual_time_s: Optional[float]
    actual_energy_j: Optional[float]
    time_gap_s: Optional[float]
    energy_gap_j: Optional[float]
    provenance: Provenance
    evidence: Evidence
    note: str


class BackgroundTerm(TypedDict):
    static_power_w: Optional[float]        # leakage + idle + always-on clock, whole chip (or system)
    static_power_source: Optional[str]
    step_time_s: float                     # actual step time the background power is paid over
    energy_j: Optional[float]              # static_power_w * step_time_s
    by_component_w: dict                   # the background power by engine component (static, clock:<unit>, grid loss)
    waiting_w: Optional[float]             # while it waits for the next batch, arrays switched off; None when the design cannot switch them off
    provenance: Provenance
    evidence: Evidence
    note: str


class Summary(TypedDict):
    step_time_s: float                     # actual, from the engine
    step_energy_j: Optional[float]         # actual, from the engine (None when the chip has no energy model)
    tokens_per_s: float                    # tokens per step / step time (N chips: the rack's)
    j_per_token: Optional[float]           # N chips: switch power pro rata to the ports used (see rack)
    power_w: Optional[float]               # one chip: step energy / step time; N chips: the rack's power
    time_floor_s: float                    # max over every boundary and compute floor (the binding roofline)
    binding_floor: str                     # name of the row that sets time_floor_s
    floor_limited_by: str                  # the same row: largest whole-step floor (the roofline sense)
    time_bound_by: Optional[str]           # row whose operations bound the most step time (the engine's bound_by)
    time_bound_s: Optional[float]          # that step time
    time_bound_margin: Optional[float]     # its lead over the next row, as a fraction of it
    time_bound_by_row_s: dict              # step time bound by each row
    binding_boundary: str                  # alias kept for compatibility: one chip = floor_limited_by; N chips = the
                                           # network level when its time exceeds the chip's share, else the chip's floor row
    energy_floor_j: Optional[float]        # sum of every boundary and compute energy floor + background energy
    time_gap_s: float                      # step_time_s - time_floor_s
    energy_gap_j: Optional[float]          # step_energy_j - energy_floor_j
    energy_unattributed_j: Optional[float]  # step_energy_j - (sum of row actual energies + background)


class RooflineReport(TypedDict):
    schema_version: int                    # SCHEMA_VERSION
    model: str
    chip: str
    phase: Phase
    batch: int
    context: int
    chips: int                             # chips in the system the step runs on
    tokens_per_step: int
    boundaries: List[BoundaryRow]          # one row per boundary present, LEVELS order, innermost first
    compute: List[ComputeFloor]
    background: BackgroundTerm
    summary: Summary
    hooks: dict                            # optional extras: process, training, memory; consumers ignore unknown keys
    assumptions: List[str]

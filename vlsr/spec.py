"""Hardware description: any chip (GPU, TPU, systolic tile) as data, loadable from YAML.

A ``HardwareSpec`` is compute units plus a memory hierarchy joined by links,
optionally replicated over several chips joined by an interconnect. Nothing in
the evaluator may hard-code a technology, link, memory, package or thermal
number: it reads them from here. Numbers taken from a datasheet or paper carry
a ``source`` string, and the results carry those strings forward.

Links are where the circuit physics enters: a link is either given directly
(datasheet numbers) or written as ``derive: {...}``, which
``silicon.links.characterize_link`` turns into a ``LinkModel`` from the
technology (repeated 2D wire, 2.5D interposer lane, 3D hybrid bond, ...).

Example (YAML)::

    name: tpu_like
    compute:
      - {name: mxu, kind: systolic, count: 4, shape: [128, 128], freq_ghz: 1.5,
         macs_per_pe_per_cycle: {bf16: 1}, energy_pj_per_mac: {bf16: 0.35},
         dataflow: weight_stationary}
      - {name: vpu, kind: vector, count: 1, flops_per_cycle: 2048, freq_ghz: 1.5}
    memory:
      - {name: vmem, capacity: 128MiB, bandwidth: 20TB/s, energy_pj_per_bit: 0.3, link: sram_bus}
      - {name: hbm, capacity: 16GiB, bandwidth: 0.82TB/s, energy_pj_per_bit: 4.0, link: hbm_phy}
    links:
      sram_bus: {derive: {kind: wire_2d, layer: M6, length_mm: 3.0}}
      hbm_phy: {kind: interposer_25d, energy_pj_per_bit: 1.2, lane_rate_gbps: 6.4}
    package: {area_mm2: 300}
    thermal: {max_w_per_mm2: 0.85, policy: throttle}
    system: {chips: 8, interconnect: {topology: torus2d, bandwidth: 100GB/s, energy_pj_per_bit: 5}}
"""

from __future__ import annotations

from copy import deepcopy
import dataclasses
import json
import math
from functools import cached_property
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

# --------------------------------------------------------------------------------------
# Units: YAML may say "128MiB", "16GiB", "3.35TB/s", "900GB/s"; Python gets SI floats.
# --------------------------------------------------------------------------------------

_PREFIX = {"": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15}
_BIN = {"Ki": 2.0**10, "Mi": 2.0**20, "Gi": 2.0**30, "Ti": 2.0**40, "Pi": 2.0**50}
# Route parts a measured memory latency can contain (MemoryLevel.latency_scope):
# the requesting core's issue and return path, the request and command hops, the
# tier's controller stages, its payload hops, and fills of and reads from its staging tiers.
LATENCY_SCOPE_PARTS = ("requester", "request_path", "controller", "data_path", "staging_fill", "staging_read")


def _finite_quantity(v: Union[str, float, int], what: str) -> float:
    try:
        number = float(v)
    except (ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"cannot parse {what} {str(v)[:40]!r}: it must be a finite number")
    return number


def parse_bytes(v: Union[str, float, int]) -> float:
    """Sizes in bytes. Case matters for the unit: 'B' = bytes, 'b' = bits.
    '128MiB' -> 134217728.0 ; '80GB' -> 8e10 ; '64Gb' -> 8e9 (bits) ; numbers pass through as bytes."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return _finite_quantity(v, "size")
    if not isinstance(v, str):
        raise ValueError(f"cannot parse size {v!r}: use e.g. 128MiB, 80GB, 64Gb (bits)")
    m = re.fullmatch(r"\s*(?P<num>[0-9.eE+-]+)\s*(?P<pre>Ki|Mi|Gi|Ti|Pi|k|K|M|G|T|P)?(?P<unit>B|b|bit|bits)?\s*", v)
    if not m:
        raise ValueError(f"cannot parse size {v!r}: use e.g. 128MiB, 80GB, 64Gb (bits)")
    num, pre, unit = _finite_quantity(m.group("num"), "size"), m.group("pre") or "", m.group("unit") or "B"
    scale = _BIN[pre] if pre in _BIN else _PREFIX[pre]
    bits = unit != "B"
    return num * scale / (8.0 if bits else 1.0)


def parse_bandwidth(v: Union[str, float, int]) -> float:
    """'3.35TB/s' -> 3.35e12 bytes/s ; numbers pass through as bytes/s."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return _finite_quantity(v, "bandwidth")
    if not isinstance(v, str):
        raise ValueError(f"cannot parse bandwidth {v!r}: use e.g. 3.35TB/s, 1600Gb/s for bits")
    s = v.strip()
    if not s.endswith("/s"):
        raise ValueError(f"bandwidth {v!r} must end in /s (e.g. 3.35TB/s, 1600Gb/s for bits)")
    return parse_bytes(s[:-2])


# --------------------------------------------------------------------------------------
# Spec dataclasses
# --------------------------------------------------------------------------------------

STAGING_ACCESS = ("fill_and_read", "fill")
LinkKind = Literal["wire_2d", "interposer_25d", "hybrid_bond_3d", "microbump_3d", "serdes", "noc", "offchip"]

# Basis of a tensor-core unit's m+n+k-2 array edge (ComputeUnit.array_edge_basis): a stated assumption.
TENSOR_CORE_EDGE_BASIS = ("assumed systolic fill/drain of the unit shape "
                          "(no published tensor-core pipeline depth)")


@dataclass(frozen=True)
class LinkModel:
    """A physical channel. Either typed in, or produced by silicon.links.characterize_link."""
    name: str
    kind: LinkKind
    energy_pj_per_bit: Optional[float]    # driver + wire/bond + receiver + boundary flops, at `activity`
    activity: Optional[float] = None      # bit-toggle probability the energy was characterized at (required)
    lane_rate_gbps: Optional[float] = None   # per physical lane; None = link does not limit the rate
    lanes: int = 0                        # 0 = derive from area/perimeter in the package model
    lane_area_um2: float = 0.0
    lane_pitch_um: float = 0.0            # edge pitch of one physical lane (wire track, RDL/bump escape); 0 = n/a
    wires_per_bit: Optional[float] = None    # 1 single-ended, 2 differential/dual-rail; required when lanes are counted
    # Energy split so the evaluator can rescale to a workload's own toggle rate:
    # energy_pj_per_bit = fixed_pj_per_bit + activity * switching_pj_per_toggle, where activity
    # is the probability a bit toggles. fixed = data-independent cost per bit slot (clocked
    # receivers, flop clock pins); switching = cost per data transition. None = not split.
    fixed_pj_per_bit: Optional[float] = None
    switching_pj_per_toggle: Optional[float] = None
    leakage_w_per_lane: Optional[float] = None   # idle/static power of one lane's circuits
    # Coupling part of switching_pj_per_toggle at the characterized driver sizing. Lanes sit on a
    # "line" (wires, traces) or a "grid" (bonds). None = not split.
    coupling_pj_per_toggle: Optional[float] = None
    miller: Optional[float] = None
    coupling_topology: Optional[str] = None
    # Share of this link's per-bit energy a READ from a memory level with drives_link dissipates
    # outside that level's own I/O (the host-side receiver). The level's energy already counts the
    # rest (its device-side driver charges the channel), so such reads are charged only this share;
    # writes, which the host drives, are charged in full. A derived link computes it from its own
    # design (evaluate.read_host_share); a typed link behind a drives_link level states it.
    # None on a typed link = full energy on reads too (listed in the report's excludes).
    read_host_share: Optional[float] = None
    latency_ns: Optional[float] = None       # None = not stated (latency not modelled for this link)
    request_latency_ns: Optional[float] = None   # absent means the same traversal as latency_ns
    write_latency_ns: Optional[float] = None
    router_pipeline: Optional[Dict[str, Any]] = None  # clock_ghz, cycles and source for a routed link
    timing_unknown: Tuple[str, ...] = ()  # stages outside the published timing boundary
    transfer_clock_ghz: Optional[float] = None
    clock_ratio: float = 1.0       # lane clock / the characterized clock (vlsr.bus_clock); sizing checks divide by it
    transfer_stripes: int = 1  # independent word lanes for first-beat service
    # Packet framing of a packet-switched hop. Every packet that crosses the link (a request, a write
    # data packet or a read response) carries one header of packet_header_bytes ahead of its payload,
    # and one packet carries at most max_packet_payload_bytes (None = one packet per transfer).
    # None header = the link carries unframed words.
    packet_header_bytes: Optional[int] = None
    max_packet_payload_bytes: Optional[int] = None
    vdd: Optional[float] = None
    derived_from: Optional[Dict[str, Any]] = None   # the `derive:` block, kept for provenance
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)
    # True when both directions use the same delivery lanes and cannot run concurrently.
    shared_directions: bool = False
    package_wire_budget: bool = False  # derive with the design's package geometry budgets
    copper_r_scale: float = 1.0  # channel resistance multiplier from package temperature
    ethernet: Optional[str] = None
    endpoint_bytes_per_s: Optional[float] = None

    @property
    def bandwidth_bytes_per_s(self) -> float:
        if self.ethernet:
            from vlsr.ethernet import rates

            return min(rates(self.ethernet)[2], self.endpoint_bytes_per_s or float("inf"))
        if self.lanes and self.lane_rate_gbps:
            if not self.wires_per_bit:
                raise ValueError(f"link {self.name!r}: wires_per_bit is required to turn lanes into bandwidth")
            return self.lanes * self.lane_rate_gbps * 1e9 / 8.0 / self.wires_per_bit
        return 0.0


INTERNAL_ENERGY_FIELDS = ("energy_pj_per_mac", "energy_pj_per_flop", "energy_pj_per_vector_op",
                          "weight_load_pj_per_pe", "stationary_write_energy_pj", "dataflow_setup_energy_pj")


def internal_energy_problems(unit, key, value):
    field_name, _, entry = str(key).partition(":")
    if field_name not in INTERNAL_ENERGY_FIELDS:
        return [f"name one of {', '.join(INTERNAL_ENERGY_FIELDS)}, optionally with a format or operation"]
    energy = getattr(unit, field_name)
    if isinstance(energy, dict) != bool(entry) or (entry and entry not in energy) or energy is None:
        return [f"{field_name} has no {'entry ' + entry if entry else 'single value'} to split"]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        return ["expected a dynamic energy fraction in [0, 1]"]
    return []


@dataclass(frozen=True)
class ComputeUnit:
    name: str
    kind: Literal["systolic", "tensor_core", "matrix", "vector", "scalar"]
    count: int = 1
    freq_ghz: float = 0.0                 # required (validate() rejects 0)
    # systolic: PE grid [rows, cols]; tensor_core: mapper rounding tile [m, n, k]
    shape: Tuple[int, ...] = ()
    macs_per_pe_per_cycle: Dict[str, float] = field(default_factory=dict)   # by compute format
    flops_per_cycle: float = 0.0          # vector/scalar units, per unit instance; an FMA counts as 2 FLOPs
    # Accumulator / partial-sum format per input format, e.g. {"bf16": "fp32", "int8": "int32"};
    # sets partial-sum traffic width. Required when a mapper spills partial sums.
    accumulator_fmt: Dict[str, str] = field(default_factory=dict)
    # Energy to shift one weight into one PE (stationary dataflows), per format; charged per
    # tile load by mappers using the physical characterization for the selected geometry.
    weight_load_pj_per_pe: Dict[str, float] = field(default_factory=dict)
    # Rows of stationary weights shifted into the array per cycle (stationary dataflows). A plain
    # shift chain loads 1 row per cycle, so a decode GEMV is limited to C weights/cycle; wider
    # load ports or banked loading raise it. None = the mapper's shift-chain model (1 row/cycle),
    # stated in the Report.
    weight_load_rows_per_cycle: Optional[int] = None
    # How a stationary tile is written into the array (energy of weight_load_pj_per_pe):
    # "shift_chain": each weight passes through every PE register above its own, so every PE is
    # written R times per tile (R x C x R writes). With weight_load_rows_per_cycle L > 1 a chain
    # hops L rows per cycle: R/L register writes per weight, but the same R PE pitches of wire;
    # weight_load_pj_per_pe (register + one pitch, at L = 1) is not split, so R writes are kept
    # (an upper bound for L > 1). "broadcast": a row-addressed (banked) bus writes each PE once
    # (R x C writes; the bus wire is inside weight_load_pj_per_pe as stated for that design).
    # None = "shift_chain", stated in the op notes.
    weight_load_mode: Optional[Literal["shift_chain", "broadcast"]] = None
    # Formats this matrix unit lacks but executes with one it has: {fmt: {via: <fmt in
    # macs_per_pe_per_cycle>, passes: n, vector_ops_per_mac: {class: count}}}, e.g. TPU bf16x3 for
    # fp32: {fp32: {via: bf16, passes: 3}}. The op then runs passes x its MACs in the via format
    # (throughput / passes, energy passes x the via format's energy per MAC), plus the stated
    # split / convert element-ops per emulated MAC at this unit's element-op energies (their time
    # overlaps the passes). Empty = no emulation (an unsupported format raises).
    emulates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # GPU tensor cores: the SM-level numbers the CTA-tiling model of the analytic mapper needs
    # (vlsr/derivations/gemm_tiling.py: cuBLAS-like tile choice, occupancy, tile and wave
    # quantization, per-CTA prologue / epilogue): {sms, smem_per_sm_bytes, smem_reserved_per_cta_bytes,
    # regs_per_sm, max_threads_per_sm, max_ctas_per_sm, l2_bytes_per_clk, mem_latency_cycles} and
    # optionally stall_cycles (per-warp stall per k16 step). The per-SM MMA rate is this unit's
    # rate x count / sms. Empty = MMA-tile and wave quantization with back-to-back issue.
    gemm_tiling: Dict[str, float] = field(default_factory=dict)
    # Matrix units that share one output tile and operand staging (a thread block on one SM, a
    # cluster of arrays behind one buffer): {units, accumulator_bytes}. units = matrix units per group
    # (count must be a multiple); accumulator_bytes = the group's storage for output-tile partial sums
    # (register file, accumulator SRAM). The analytic matrix path then chooses the group tile among the
    # power-of-two multiples of the unit shape whose partial sums fit: tile quantization of M and N,
    # wave quantization of tiles over count / units groups (a fractional last wave idles groups), and
    # operand re-reads once per tile row / column at operand_ingress_bytes_per_s when that port is
    # stated. Empty = per-unit MMA-tile waves.
    work_group: Dict[str, float] = field(default_factory=dict)
    pipeline_fill_drain_cycles: Optional[float] = None
    cta_issue_cycles: Optional[float] = None
    cta_drain_cycles: Optional[float] = None
    energy_pj_per_mac: Dict[str, float] = field(default_factory=dict)
    energy_pj_per_flop: Optional[float] = None   # vector/scalar
    dataflow: Literal["weight_stationary", "output_stationary", "input_stationary", "native"] = "native"
    # Systolic arrays: how consecutive folds (tiles) of one GEMM follow each other. "none": each fold
    # loads its stationary operand and fills/drains the array; "double_buffered": the next fold's
    # operand loads during the current fold, fill/drain still per fold; "pipelined": folds stream
    # back to back (per fold max(stream, load)), one fill/drain per GEMM. None = not stated (the
    # analytic mapper then raises): it is a design property, not something to assume.
    fold_pipelining: Optional[Literal["none", "double_buffered", "pipelined"]] = None
    # Which op kinds this unit runs ("matmul", "vector", "gather"); empty = by kind
    # (systolic/tensor_core -> matmul, vector/scalar -> vector, gather).
    executes: Tuple[str, ...] = ()
    # Element-ops per cycle per unit instance (an FMA is ONE element-op here; contrast
    # flops_per_cycle, where an FMA is 2 FLOPs). Keys are a class ("fma") or a class at a
    # format ("fma:bf16"); lookup is "class:fmt", then "class". A class with no entry is
    # an error, never a fallback to flops_per_cycle; a class this unit doesn't execute
    # (e.g. exp on a separate SFU unit) must be routed to the unit that lists it.
    vector_rates: Dict[str, float] = field(default_factory=dict)
    energy_pj_per_vector_op: Dict[str, float] = field(default_factory=dict)
    # A routed instruction contract supplies latency by opcode and a per-bank
    # dynamic baseline with all clocked registers idle. Operation pJ excludes it.
    vector_instructions: Dict[str, float] = field(default_factory=dict)
    vector_resources: Dict[str, str] = field(default_factory=dict)
    vector_resource_width: Dict[str, int] = field(default_factory=dict)
    exact_vector_instructions: bool = field(default=False, kw_only=True)
    clock_pj_per_cycle: float = 0.0
    # Host-side cost per kernel launch / dispatch on this unit (a fused group is one
    # kernel). Launches are asynchronous: one host queue spends this per GPU kernel and never
    # waits for the device; a kernel starts once issued and once the device is free, so issue
    # and execution overlap and the step is the later of the two (evaluate._schedule); "graph"
    # mode issues one launch per step.
    launch_overhead_us: Optional[float] = None
    # GPU-side floor of one kernel on this unit, us (launch latency, a tiny grid, a cold L2):
    # kernel time = max(min_kernel_us, modelled). None = not modelled (listed in Report.excludes).
    min_kernel_us: Optional[float] = None
    # GPU-side time every launched kernel on this unit adds to its modelled time, us (a per-kernel ramp: grid
    # dispatch, the first dependent memory round trips before the kernel streams, and the drain before the next
    # dependent kernel starts): kernel time = modelled + n_kernels x kernel_ramp_us, reported as the kernel_fixed
    # term. None = not modelled.
    kernel_ramp_us: Optional[float] = None
    # Voltage-frequency curve ((freq_ghz, volts), ...); volts may be relative. When the clock
    # drops (power limit, thermal throttle) dynamic energy per op scales with
    # (V(f) / V(freq_ghz))^2. Empty = energy per op does not change with clock (stated).
    vf_curve: Tuple[Tuple[float, float], ...] = ()
    # Sustained clock of a kernel the board power limit holds back, GHz (NVML; A100 80GB PCIe:
    # 1.14 GHz). Stated = a two-state clock under PackageSpec.power_limit_w (freq_ghz, or this
    # when over the limit) instead of solving the limit on vf_curve. None = solve it.
    power_limited_freq_ghz: Optional[float] = None
    # Units this one runs concurrently with (TPU MXU || VPU). On a GPU SM, tensor
    # cores and CUDA cores share issue slots: leave empty to serialize.
    concurrent_with: Tuple[str, ...] = ()
    # Opt-in split-K for tensor_core units (mappers.builtin._tensor_core): when an op has fewer output tiles than
    # units, its K steps are split over the idle units (cuBLAS/Triton split-K or GEMV kernels). False = one unit
    # per output tile for the whole K (the original model). Set it for large MMA tiles (e.g. tcgen05 128x256 on
    # nvidia_b200), where a small-M op has fewer output tiles than units; the split-K reduction is not charged.
    split_k: bool = False
    # Measured or fitted efficiency per op class (filled by `vlsr calibrate`).
    efficiency: Dict[str, float] = field(default_factory=dict)
    # Mapper for this unit's ops ("analytic", "ideal", "calibrated", "timeloop", ...);
    # "" = evaluator default. The CLI's --mapper overrides it.
    mapper: str = ""
    area_mm2: float = 0.0
    leakage_w: float = 0.0
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)
    # False assigns each independent output tile's full K reduction to one array. This avoids
    # inter-array partial-sum reduction and replicas of stationary operands. True or None allow
    # the mapper's default placement, including the analytic mapper's split-reduction model.
    split_reduction: Optional[bool] = None
    # Aggregate compulsory GEMM operand ingress, before reuse within the matrix unit, from a
    # stated local datapath width and clock. None leaves ingress to the mapper's own tile model.
    operand_ingress_bytes_per_s: Optional[float] = None
    # Maximum clock allowed by the execution contract. Omit for a nominal operating point.
    rate_ceiling_ghz: Optional[float] = None
    # Per actual stationary-register write, where the tile load energy above
    # is normalized to the full reference array width.
    stationary_write_energy_pj: Dict[str, float] = field(default_factory=dict)
    # Cell-internal share of a dynamic energy input from OpenSTA report_power of the routed block,
    # keyed by field ("energy_pj_per_flop") or field:key ("energy_pj_per_mac:int8"). The rest is
    # load switching energy, C x VDD^2, which is independent of temperature to first order.
    internal_energy_fraction: Dict[str, float] = field(default_factory=dict)
    # Physical columns when formats have separate meshes within one compute bank.
    systolic_columns_by_format: Dict[str, int] = field(default_factory=dict)
    systolic_fill_cycles_by_format: Dict[str, int] = field(default_factory=dict)
    operand_ingress_bytes_per_s_by_format: Dict[str, float] = field(default_factory=dict)
    # Compute group that merges accumulator tiles when a systolic mapping folds K.
    partial_sum_unit: Optional[str] = field(default=None, kw_only=True)
    # Energy of one partial-sum add in the array's own accumulator (Gemmini's AccumulatorMem adders at the
    # mesh output), keyed by compute format. Charged per add when partial_sum_unit is not set; the accumulator
    # array's read-modify-write traffic is the mapper's partial-sum traffic at the nearest "psum" level.
    accumulator_add_energy_pj: Dict[str, float] = field(default_factory=dict, kw_only=True)
    # Modes implemented by a reconfigurable systolic array. Omit for a fixed dataflow.
    dataflows: Tuple[str, ...] = ()
    output_drain_rows_per_cycle: Optional[int] = None
    # Opt-in corrections (vlsr.accuracy), left out of a described unit that does not use them. weight_arrival: a broadcast load
    # writes a row in all columns at once ("together") or through delay registers ("skewed", which are in the area and
    # energy above). wave_row_cycles_by_format: clocks a partial sum takes to move down one row.
    weight_arrival: Optional[Literal["together", "skewed"]] = field(default=None, kw_only=True)
    wave_row_cycles_by_format: Dict[str, int] = field(default_factory=dict, kw_only=True)
    fold_drain_basis: Optional[Literal["by_format"]] = field(default=None, kw_only=True)
    # Clocked cycles to set the mode for a kernel, including any required drain.
    dataflow_setup_cycles: Optional[int] = None
    dataflow_setup_energy_pj: Optional[float] = None
    # Clock-independent rates, aggregated over the entire named unit group.
    macs_per_s: Dict[str, float] = field(default_factory=dict, kw_only=True)
    vector_ops_per_s: Dict[str, float] = field(default_factory=dict, kw_only=True)
    flops_per_s: Optional[float] = field(default=None, kw_only=True)
    hard_rate_ceiling: bool = field(default=False, kw_only=True)

    def physical_columns(self, fmt: Optional[str]) -> int:
        return self.systolic_columns_by_format.get(fmt, self.shape[1])

    def fill_drain_cycles(self, fmt: Optional[str], *, derived=None) -> float:
        if derived is None:
            derived = self.shape[0] + self.physical_columns(fmt) - 2
        cycles = self.systolic_fill_cycles_by_format.get(fmt, derived)
        return self.array_edge_cycles(cycles)

    def operand_ingress(self, fmt: Optional[str]) -> Optional[float]:
        return self.operand_ingress_bytes_per_s_by_format.get(fmt, self.operand_ingress_bytes_per_s)
    @property
    def direct_rate(self):
        return bool(self.macs_per_s or self.vector_ops_per_s or self.flops_per_s)

    def array_edge_cycles(self, derived):
        return derived if self.pipeline_fill_drain_cycles is None else self.pipeline_fill_drain_cycles

    @property
    def array_edge_basis(self):
        # A systolic array's (rows-1)+(cols-1) edge follows from its declared PE grid. A tensor-core
        # unit's m+n+k-2 is an ASSUMED systolic fill/drain of the unit shape: no vendor publishes a
        # tensor-core pipeline depth, nor documents tensor cores as systolic arrays.
        if self.pipeline_fill_drain_cycles is not None:
            return "asserted (user)"
        return TENSOR_CORE_EDGE_BASIS if self.kind == "tensor_core" else "derived"

    @property
    def timing_units_per_s(self):
        """Clocked mappers return cycles. Direct-rate mappers return seconds."""
        return 1 if self.direct_rate else self.freq_ghz * 1e9

    def peak_macs_per_s(self, fmt: str) -> float:
        if self.kind == "matrix":
            return self.macs_per_s[fmt]
        if self.kind in ("systolic", "tensor_core"):
            pes = 1
            for d in (self.shape[:2] if self.kind == "systolic" else self.shape[:1]):
                pes *= d
            per_pe = self.macs_per_pe_per_cycle.get(fmt)
            if per_pe is None:
                raise KeyError(f"compute unit {self.name!r} has no rate for format {fmt!r}")
            return self.count * pes * per_pe * self.freq_ghz * 1e9
        return self.count * self.flops_per_cycle / 2.0 * self.freq_ghz * 1e9


@dataclass(frozen=True)
class MemoryLevel:
    name: str
    capacity_bytes: float
    bandwidth_bytes_per_s: Optional[float]
    energy_pj_per_bit: Optional[float]    # INCREMENTAL energy per bit moved (array/device access, excl. idle);
                                          # the link's energy is added separately, idle power goes in leakage_w
    # Physical path from this level to the compute unit: one link name or a list in
    # order (e.g. [hbm_phy, die_crossing]). None = co-located with the compute unit.
    link: Optional[Union[str, Tuple[str, ...]]] = None
    # Nearer levels the data must be staged through on its way to compute (TPU HBM ->
    # [vmem]; H100 HBM -> [l2]); [] = direct. Required for every level except the
    # nearest: validate() rejects None there. Each staging level's energy, bandwidth and
    # links are charged too.
    staged_through: Optional[Tuple[str, ...]] = None
    # Directions whose data passes each staging tier, keyed by a staged_through name: "read" for
    # data on its way from this level to compute, "write" for data on its way back. A tier not
    # listed carries both. A memory-side cache that holds no dirty data stages reads only.
    staging_directions: Dict[str, Tuple[str, ...]] = field(default_factory=dict, kw_only=True)
    # Array accesses charged per byte another level stages through this one: "fill_and_read" writes the
    # byte into the array and reads it out again; "fill" writes it once and serves the requester from the
    # fill or response buffer, so a pass-through byte costs one access. Hits are charged as usual.
    staging_access: str = field(default="fill_and_read", kw_only=True)
    latency_ns: Optional[float] = None    # Read response at the memory port, including its local distribution
    write_latency_ns: Optional[float] = None  # Acceptance of one write at the memory port, when characterized
    # Route parts that a stated latency already contains, per direction ("read" for latency_ns,
    # "write" for write_latency_ns), from LATENCY_SCOPE_PARTS. A figure timed from the requesting
    # core contains the core's issue and return path ("requester") and the hops it crossed.
    # Contained parts add no delay or first beat to this tier's route; their service still applies.
    latency_scope: Dict[str, Tuple[str, ...]] = field(default_factory=dict, kw_only=True)
    initial_row_state: Optional[Literal["precharged", "hit", "conflict"]] = None
    request_path: Optional[Tuple[str, ...]] = None  # Ordered controller-to-memory command hops
    controller_pipeline: Optional[Dict[str, Any]] = None  # clock, request/response cycles and provenance
    # per_unit: capacity and bandwidth are PER INSTANCE (e.g. one SM's shared memory,
    # as datasheets state them); the evaluator multiplies by the unit count for the
    # aggregate. per_chip / per_package: totals for the chip / package.
    # Memory technology, so backends never sniff names: e.g. "sram", "hbm3", "hbm3e",
    # "ddr5", "lpddr5x", "sedram" (3D DRAM over logic). None = not stated.
    # Which operands this level may hold, for mappers: any of "weight", "input", "output",
    # "psum" (partial sums). Empty = any. E.g. an accumulator buffer: ("psum", "output").
    holds: Tuple[str, ...] = ()
    technology: Optional[str] = None
    # Whether energy_pj_per_bit includes the memory-side I/O drivers (True for HBM figures
    # measured at the DRAM, e.g. Ayna). Required when this level has a link, so device-side
    # I/O energy is neither double-counted with the link nor dropped.
    io_included: Optional[bool] = None
    scope: Literal["per_unit", "per_chip", "per_package"] = "per_chip"
    # Smallest transfer (cache line / DRAM burst). Gathers pay whole granules.
    access_granularity_bytes: Optional[float] = None   # required if gathers touch this level
    # Fraction of peak bandwidth reached by scattered (gather) access vs streaming.
    random_access_efficiency: Optional[float] = None
    # Exact gathered row width covered by the scalar's evidence, when scoped.
    random_access_efficiency_row_bytes: Optional[int] = field(default=None, kw_only=True)
    # Conflict-safe issue interval for one read granule in a granule-aligned packed table.
    # Independent instances follow the same scope multiplication as bandwidth.
    indexed_read_issue_ns: Optional[float] = field(default=None, kw_only=True)
    # Fraction of ``bandwidth`` reached by streaming access (measured copy bandwidth / peak);
    # required by the evaluator for any level that carries traffic (no silent 100%).
    stream_efficiency: Optional[float] = None
    # Per-direction streaming fractions (measured read-only and write-only rates / bandwidth),
    # given together: streamed reads then take read_bytes / (bw x read) and writes
    # write_bytes / (bw x write), one after the other on the bus (A100 HBM2e: 0.808 / 0.915
    # reproduce the copy rate within 0.6%). None = stream_efficiency for both directions.
    stream_efficiency_read: Optional[float] = None
    stream_efficiency_write: Optional[float] = None
    # Whose area this level's power counts against for power density.
    location: Literal["on_die", "stacked_3d", "package_25d", "off_package"] = "on_die"
    # A stacked_3d level built as `tiers` identical dies stacked one above the other (each
    # area_mm2 / tiers), still one level of this capacity: data is placed uniformly, so each tier
    # serves 1/tiers of the bytes (energy_pj_per_bit is that weighted average, the far tiers' extra
    # bond + TSV path included). None = one die.
    tiers: Optional[int] = None
    # Compute unit whose voltage this level's access energy follows: when that unit's clock drops
    # (power limit, throttle), energy_pj_per_bit scales with (V(f) / V(freq_ghz))^2 on its
    # vf_curve (A100: L2 and SMEM sit on the SM rail). None = energy per bit held at nominal.
    energy_follows_clock: Optional[str] = None
    # Gathers from this level: time per gathered row, ns (the small-row floor: a gather takes at
    # least rows x random_row_ns; large rows stay bandwidth-bound at random_access_efficiency;
    # A100 HBM: 0.742 ns). None = bandwidth only.
    random_row_ns: Optional[float] = None
    # Nearer level that caches a gather source read from this level: when the source tensor fits
    # in its capacity, rows fetched again hit it, so this level reads min(gathered bytes, source
    # bytes) (the MoE token gather reads each token top_k times). None = every row from here.
    gather_reuse_level: Optional[str] = None
    # Largest gathered row priced as a random access, bytes (from the device's page or the
    # controller's channel interleave): a longer row (a 3 MiB expert slice) streams, at
    # stream_efficiency, without the per-row floor. None = every gathered row is random.
    random_row_max_bytes: Optional[float] = None
    # Controller channel interleave, bytes (design input): a gathered row is split over channels in
    # chunks of min(row, interleave); the ramulator memory backend prices random access at that chunk.
    channel_interleave_bytes: Optional[float] = None
    # True when this level's stated energy already includes driving its attached link's channel on
    # reads (the device-side driver charges the channel from the device's supply: an HBM's VDDQ
    # I/O energy in Ayna). Reads from it then charge that link only its host-side receiver share
    # (evaluate.read_host_share); writes, which the host drives, pay the full link. False (default):
    # the level's energy stops at its own port (an SRAM macro), and the link is charged in full.
    drives_link: bool = False
    area_mm2: float = 0.0
    leakage_w: float = 0.0
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)
    # Explicit incremental device write energy, where different from the read coefficient above.
    write_energy_pj_per_bit: Optional[float] = None
    # Where stated, per-bit coefficients exclude activation/precharge. Streams fill whole
    # pages; random fetches may activate a page for only one interleaved chunk.
    activation_energy_pj_per_page: Optional[float] = None
    activation_page_bytes: Optional[float] = None
    # Physical storage already allocated for streaming, named by receiving tier. Sizes are
    # per rank and include both buffers when transfers are double-buffered.
    staging_buffer_bytes: Dict[str, float] = field(default_factory=dict)
    # Resolved DRAM device timings and organization. Overrides scalar
    # bandwidth fractions for evaluating actual traffic, while leaving
    # the installed DQ rating and device energy model separately stated.
    dram_timing: Optional[Dict[str, Any]] = None
    # Commands used for device energy in a study with an ideal DQ service ceiling.
    dram_energy_timing: Optional[Dict[str, Any]] = field(default=None, kw_only=True)
    # Equal independently serviced SRAM regions under a shared rank-level port.
    addressable_regions: Optional[int] = None
    # Hard port ceilings at the maximum permitted operating point, in this level's scope.
    # A shared ceiling limits concurrent read plus write traffic on the same physical port.
    read_ceiling_bytes_per_s: Optional[float] = None
    write_ceiling_bytes_per_s: Optional[float] = None
    shared_ceiling_bytes_per_s: Optional[float] = None
    kind: Literal["storage", "cache"] = "storage"
    cache: Optional[Dict[str, Any]] = None
    cache_array: Optional[Dict[str, Any]] = None
    owner: Optional[str] = field(default=None, kw_only=True)

    def indexed_efficiency(self, row_bytes: Optional[float]) -> Optional[float]:
        scope = self.random_access_efficiency_row_bytes
        return self.random_access_efficiency if scope is None or row_bytes == scope else None

    def stages(self, direction: str) -> Tuple[str, ...]:
        """Staging tiers that data moving in ``direction`` ("read" or "write") passes, in route order."""
        return tuple(stage for stage in self.staged_through or ()
                     if direction in self.staging_directions.get(stage, ("read", "write")))

    def staged_payload(self, stage: str, read_bytes: float, write_bytes: float) -> float:
        """Bytes of a home access that pass one staging tier."""
        directions = self.staging_directions.get(stage, ("read", "write"))
        return (read_bytes if "read" in directions else 0.0) + (write_bytes if "write" in directions else 0.0)


@dataclass(frozen=True)
class PackageSpec:
    kind: Literal["2d", "2.5d", "3d", "unspecified"] = "unspecified"
    area_mm2: float = 0.0                 # compute-die footprint used for power density
    layout: str = ""                      # free-form (e.g. 2D floorplan pattern), used by derive models
    # Package static power (idle/leakage/always-on) while the chip is serving, W. None = not
    # stated: reports then say "energy excludes static power". Do not also give per-unit leakage_w.
    static_power_w: Optional[float] = None
    # Logic-die share of that idle power. The entire aggregate remains supply load.
    static_on_die_fraction: Optional[float] = field(default=None, kw_only=True)
    # Static power's temperature slope, W/degC, about static_power_w at static_power_ref_c degC
    # (A100 80GB PCIe: 0.62 W/degC). The die temperature is die_temp_c when stated, else the
    # thermal model's hottest junction (solved to a fixed point with the static power it causes).
    # None = static_power_w at every temperature.
    static_power_w_per_c: Optional[float] = None
    static_power_ref_c: Optional[float] = None
    die_temp_c: Optional[float] = None
    # For thermal model hotspot: the layer-stack YAML (physical/hotspot/stacks/*.yaml or a
    # path) and the cooler (e.g. "air_hotspot_ref", a cold plate) — see docs/backends/HOTSPOT.md.
    thermal_stack: Optional[str] = None
    cooler: Optional[str] = None
    # Sustained board/package power limit, W: the firmware lowers the compute clock until the
    # step's power fits (A100 80GB PCIe: 300 W). None = not modelled (listed in Report.excludes).
    power_limit_w: Optional[float] = None
    # Published module/card rating, independent of the modeled enforcement setting.
    board_power_rating_w: Optional[float] = field(default=None, kw_only=True)
    # What the limit applies to: "step" (the step's average power) or "kernel" (each kernel's
    # own power: the firmware's power window is shorter than a step). None = "step".
    power_limit_scope: Optional[Literal["step", "kernel"]] = None
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ThermalSpec:
    # "w_per_mm2": average power density against max_w_per_mm2 (first order, see
    # docs/backends/HOTSPOT.md for where it is wrong); "hotspot": steady-state junction
    # temperatures from HotSpot 7.0 against tj_max_c. None = no thermal model stated.
    model: Optional[Literal["w_per_mm2", "hotspot"]] = None
    max_w_per_mm2: Optional[float] = None   # for model w_per_mm2
    # Junction limits for model hotspot, keyed by die tier, layer, layer/region or power key.
    # The generated package accepts "*" as a common limit.
    # (e.g. {"logic": 105.0, "dram": 85.0}); each needs a source or an assumptions entry.
    tj_max_c: Dict[str, float] = field(default_factory=dict)
    transient: Optional[Dict[str, Any]] = None
    ambient_c: Optional[float] = None
    # Fixed-temperature mode (generated HotSpot package only): every cell of every die is held at this junction
    # temperature and no conduction solve runs. Leakage laws, SRAM and logic repricing and DRAM refresh are evaluated
    # at it, so step energy is reported without a thermal solve (an isothermal counterfactual, not a thermal check).
    fixed_junction_c: Optional[float] = None
    policy: Literal["throttle", "reject", "ignore"] = "throttle"
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Interconnect:
    topology: Optional[Literal["ring", "torus2d", "torus3d", "switch", "mesh2d", "fully_connected"]] = None
    # ONE link, ONE direction (YAML key `link_bandwidth`, e.g. "25GB/s" per NVLink4 link).
    link_bandwidth_bytes_per_s: Optional[float] = None
    links_per_chip: Optional[int] = None  # e.g. 18 NVLink4 links per H100; 4 ICI links per TPU v5e
    energy_pj_per_bit: Optional[float] = None
    # One-way latency of ONE link traversal, in us. A switched route is 2 traversals
    # (chip -> switch -> chip); a torus/ring hop is 1. None = not stated (collectives raise).
    latency_us: Optional[float] = None
    dims: Optional[Tuple[int, ...]] = None  # torus/mesh shape, e.g. (4, 4)
    link: Optional[str] = None
    ethernet: Optional[str] = None
    endpoint_bytes_per_s: Optional[float] = None
    # One local full-duplex port at the stated idle condition. Remote switch power is separate.
    idle_w_per_port: Optional[float] = field(default=None, kw_only=True)
    # fully_connected only: physical links joining each pair of chips (an HGX A100 4-GPU board: 4 NVLinks per
    # pair, 3 peers, 12 of 12 links used). A collective over g chips uses (g - 1) x links_per_pair links per chip,
    # one pair's bundle to each peer. None = links_per_chip / (chips - 1).
    links_per_pair: Optional[int] = field(default=None, kw_only=True)
    # Measured software-stack terms per collective (NCCL on this system): time = latency_us
    # + latency_per_peer_us x (g - 1) + the topology's bandwidth time at bandwidth_efficiency x the links'
    # bandwidth, replacing the per-link latency_us for that collective. Keys: all_reduce, all_gather,
    # reduce_scatter, all_to_all, p2p; each with latency_us, latency_per_peer_us, bandwidth_efficiency, source.
    collective_terms: Optional[Dict[str, Dict[str, Any]]] = field(default=None, kw_only=True)

    @property
    def chip_bandwidth_bytes_per_s(self) -> Optional[float]:
        """Aggregate per chip, per direction (= links_per_chip x link bandwidth)."""
        if self.link_bandwidth_bytes_per_s is None or self.links_per_chip is None:
            return None
        return self.links_per_chip * self.link_bandwidth_bytes_per_s
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)
    endpoint_energy_split: Optional[Dict[str, Any]] = field(default=None, kw_only=True)
    switch_forwarding: Optional[Dict[str, Any]] = field(default=None, kw_only=True)


COLLECTIVE_TERM_OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "p2p")
COLLECTIVE_TERM_FIELDS = ("latency_us", "latency_per_peer_us", "bandwidth_efficiency", "source")


def interconnect_topology_errors(ic: "Interconnect", chips: Any) -> List[str]:
    """Problems with links_per_pair and collective_terms (both optional)."""
    errs: List[str] = []
    path = "hardware.system.interconnect"
    if ic.links_per_pair is not None:
        if type(ic.links_per_pair) is not int or ic.links_per_pair <= 0:
            errs.append(f"{path}.links_per_pair: expected a positive integer")
        elif ic.topology != "fully_connected":
            errs.append(f"{path}.links_per_pair: only a fully_connected topology has per-pair link bundles "
                        f"(a switch carries every link through the fabric)")
        elif type(ic.links_per_chip) is not int or type(chips) is not int or chips < 2:
            errs.append(f"{path}.links_per_pair: needs links_per_chip and at least 2 chips")
        elif ic.links_per_pair * (chips - 1) > ic.links_per_chip:
            errs.append(f"{path}.links_per_pair: {ic.links_per_pair} links to each of {chips - 1} peers exceed "
                        f"the {ic.links_per_chip} links per chip")
    if ic.collective_terms is not None:
        if not isinstance(ic.collective_terms, dict):
            return errs + [f"{path}.collective_terms: expected a mapping per collective"]
        for op, terms in ic.collective_terms.items():
            where = f"{path}.collective_terms.{op}"
            if op not in COLLECTIVE_TERM_OPS:
                errs.append(f"{where}: unknown collective; choose from {COLLECTIVE_TERM_OPS}")
                continue
            if not isinstance(terms, dict) or set(terms) != set(COLLECTIVE_TERM_FIELDS):
                errs.append(f"{where}: give exactly {', '.join(COLLECTIVE_TERM_FIELDS)}")
                continue
            for name in ("latency_us", "latency_per_peer_us"):
                if type(terms[name]) not in (int, float) or not 0 <= terms[name] < math.inf:
                    errs.append(f"{where}.{name}: expected a finite nonnegative time")
            eff = terms["bandwidth_efficiency"]
            if type(eff) not in (int, float) or not 0 < eff <= 1:
                errs.append(f"{where}.bandwidth_efficiency: expected a fraction in (0, 1]")
            if not isinstance(terms["source"], str) or not terms["source"].strip():
                errs.append(f"{where}.source: name the measurement the terms were fitted on")
    return errs


@dataclass(frozen=True)
class FusionSpec:
    """What the compiler/kernel library fuses. Transient tensors inside a fused
    group stay in the nearest level; outside one they round-trip to their home level."""
    patterns: Optional[Tuple[str, ...]] = None   # required if the workload has fusion groups; ("none",) = unfused
    # Whether memory traffic and compute overlap inside one kernel of a pattern. A value is
    # a bool, or rules on the row length n as ((max_n_inclusive | None, bool), ...) checked
    # in order, e.g. softmax: ((1024, True), (None, False)) for PyTorch's one-pass kernel up
    # to 1024 columns and three passes above. Pattern = the declared fusion kind, else the
    # op's structural kind: "softmax", "norm", "activation", "elementwise". Required for each
    # pattern the evaluator needs; never assumed.
    # For a declared fusion kind, true still bounds the kernel by its last operand beat plus all of its compute, because
    # nothing says how the kernel is scheduled. "tiled" says it: the kernel is many tiles and loads a later tile while it
    # computes an earlier one, so compute starts at the first beats and the output drains after the last tile.
    overlap: Dict[str, Any] = field(default_factory=dict)
    # Launch overhead per kernel of a pattern, for software stacks whose paths differ (e.g.
    # eager softmax vs a compiled norm); overrides ComputeUnit.launch_overhead_us.
    launch_overhead_us: Dict[str, float] = field(default_factory=dict)
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)
    # Price the dependency sequence of a query row in supported analytical attention groups.
    analytical_attention: bool = False


@dataclass(frozen=True)
class SystemSpec:
    chips: int = 1
    interconnect: Interconnect = field(default_factory=Interconnect)
    source: str = ""
    # Fields NOT covered by `source`, each with its justification; every report lists the
    # assumptions it used (sensitivities with --sensitivity). Unlisted numbers must be sourced.
    assumptions: Dict[str, str] = field(default_factory=dict)
    collective_hierarchy: Dict[str, Any] = field(default_factory=dict, kw_only=True)


@dataclass(frozen=True)
class HardwareCapabilities:
    """Resolved contracts used by mapping, physical installation and reporting."""
    installation: Dict[str, Any]
    reserves_tiled_scratch: bool
    checks_metric_coverage: bool
    directional_serial_links: bool
    strict_rate_evidence: bool

    @property
    def has_routed_ranks(self):
        return bool(self.installation.get("dies"))


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    compute: List[ComputeUnit]
    memory: List[MemoryLevel]             # nearest first
    links: Dict[str, LinkModel] = field(default_factory=dict)
    package: PackageSpec = PackageSpec()
    thermal: ThermalSpec = ThermalSpec()
    system: SystemSpec = field(default_factory=SystemSpec)
    fusion: FusionSpec = FusionSpec()
    tech: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    @cached_property
    def capabilities(self) -> HardwareCapabilities:
        installation = self.meta.get("fabric") or {}
        coverage = self.meta.get("rate_inputs") is not None
        return HardwareCapabilities(
            installation=installation,
            reserves_tiled_scratch=bool(installation) or self.meta.get("residency", {}).get("scratch") == "tiled_sram",
            checks_metric_coverage=coverage,
            directional_serial_links=self.meta.get("closed_serial_routes", False),
            strict_rate_evidence=self.meta.get("strict_rate_evidence", False),
        )

    def link(self, name: str) -> LinkModel:
        try:
            return self.links[name]
        except KeyError as e:
            raise KeyError(f"hardware {self.name!r} has no link {name!r}; have {sorted(self.links)}") from e

    def unit(self, name: str) -> ComputeUnit:
        for u in self.compute:
            if u.name == name:
                return u
        raise KeyError(f"hardware {self.name!r} has no compute unit {name!r}")

    def to_dict(self) -> Dict[str, Any]:
        data = dataclasses.asdict(self)
        for unit in data["compute"]:
            for field in ("systolic_columns_by_format", "systolic_fill_cycles_by_format",
                          "operand_ingress_bytes_per_s_by_format", "partial_sum_unit", "accumulator_add_energy_pj",
                          "clock_pj_per_cycle", "weight_arrival", "wave_row_cycles_by_format", "fold_drain_basis",
                          "vector_instructions", "vector_resources", "vector_resource_width"):
                if not unit[field]:
                    del unit[field]
        if data["meta"].pop("_shared_clock_mode", False):
            data["clock_domains"] = {"mode": "shared"}
        if "_clock_definition" in self.meta:
            from vlsr.clock_domains import strip_clock_runtime

            strip_clock_runtime(data["meta"])
        return data

    def validate(self) -> "HardwareSpec":
        """Reject specs that leave an essential number unstated. No silent defaults."""
        from vlsr.dram_timing import controller_packet_only
        from vlsr.ethernet import profile, validate_electrical_process
        from vlsr.expert_network_inputs import exchange_inputs

        interconnect = self.system.interconnect
        validate_electrical_process(interconnect.ethernet, (self.tech,), "hardware.system.interconnect.ethernet")
        exchange_inputs(interconnect.topology, interconnect.endpoint_energy_split, interconnect.switch_forwarding,
                        "hardware.system.interconnect")
        within = (self.system.collective_hierarchy or {}).get("within", {})
        if not isinstance(within, dict):
            raise ValueError("hardware.system.collective_hierarchy.within: expected a mapping")
        validate_electrical_process(within.get("ethernet"), (self.tech,),
                                    "hardware.system.collective_hierarchy.within.ethernet")
        exchange_inputs(within.get("topology"), within.get("endpoint_energy_split"), within.get("switch_forwarding"),
                        "hardware.system.collective_hierarchy.within")
        errs = []

        def positive_count(value, path):
            if type(value) is not int or value <= 0:
                errs.append(f"{path}: expected a positive integer")

        positive_count(self.system.chips, "hardware.system.chips")
        for name in ("residency", "thermal_attribution"):
            if name in self.meta and not isinstance(self.meta[name], dict):
                raise ValueError(f"hardware.meta.{name}: expected a mapping")
        attribution = self.meta.get("thermal_attribution", {})
        if "package_static_residual" in attribution:
            path = "hardware.meta.thermal_attribution.package_static_residual"
            residual = attribution["package_static_residual"]
            if not isinstance(residual, dict) or set(residual) != {"source", "destinations"}:
                raise ValueError(f"{path}: give source and destinations")
            if not isinstance(residual["source"], str) or not residual["source"].strip():
                raise ValueError(f"{path}.source: state the basis for residual idle placement")
        if "chips_per_package" in self.meta:
            count = self.meta["chips_per_package"]
            positive_count(count, "hardware.meta.chips_per_package")
            if type(count) is int and count > 0 and type(self.system.chips) is int and self.system.chips % count:
                errs.append("hardware.meta.chips_per_package: must divide the installed system.chips")
        ic = self.system.interconnect
        if ic.links_per_chip is not None:
            positive_count(ic.links_per_chip, "hardware.system.interconnect.links_per_chip")
        errs.extend(interconnect_topology_errors(ic, self.system.chips))
        if ic.idle_w_per_port is not None and (
                type(ic.idle_w_per_port) not in (int, float) or not 0 <= ic.idle_w_per_port < math.inf
                or ic.link or not ic.topology or ic.links_per_chip is None
                or self.system.collective_hierarchy.get("levels") or self.package.static_power_w is not None):
            errs.append("hardware.system.interconnect.idle_w_per_port: requires finite nonnegative watts, "
                        "inline topology and port count with component power accounting")
        if ic.dims is not None:
            for index, count in enumerate(ic.dims):
                positive_count(count, f"hardware.system.interconnect.dims[{index}]")
        if not self.compute:
            errs.append("no compute units")
        groups = {u.name: u for u in self.compute}
        for u in self.compute:
            positive_count(u.count, f"hardware.compute.{u.name}.count")
            for index, count in enumerate(u.shape or ()):
                positive_count(count, f"hardware.compute.{u.name}.shape[{index}]")
            if u.freq_ghz <= 0 and not u.direct_rate:
                errs.append(f"compute {u.name}: freq_ghz not given")
            ceiling = u.rate_ceiling_ghz
            if ceiling is not None and (type(ceiling) not in (int, float) or
                                        not 0 < u.freq_ghz <= ceiling < math.inf):
                errs.append(f"compute {u.name}: rate_ceiling_ghz must be finite and at least freq_ghz")
            if u.kind in ("systolic", "tensor_core") and (not u.shape or not u.macs_per_pe_per_cycle):
                errs.append(f"compute {u.name}: shape and macs_per_pe_per_cycle required")
            if not isinstance(u.systolic_columns_by_format, dict) or (u.systolic_columns_by_format and (
                    u.kind != "systolic" or len(u.shape) != 2 or
                    any(fmt not in u.macs_per_pe_per_cycle or type(cols) is not int or not 0 < cols <= u.shape[1]
                        for fmt, cols in u.systolic_columns_by_format.items()))):
                errs.append(f"compute {u.name}: systolic_columns_by_format requires whole physical columns within shape")
            fill_cycles = u.systolic_fill_cycles_by_format
            if not isinstance(fill_cycles, dict) or (fill_cycles and (
                    u.kind != "systolic" or any(fmt not in u.macs_per_pe_per_cycle
                    or type(cycles) is not int or cycles < 0 for fmt, cycles in fill_cycles.items()))):
                errs.append(f"compute {u.name}: systolic_fill_cycles_by_format requires nonnegative integer cycles "
                            "for supported systolic formats")
            if (u.kind in ("vector", "scalar") and tuple(u.executes) != ("gather",)
                    and not (u.flops_per_cycle or u.vector_rates or u.direct_rate)):
                errs.append(f"compute {u.name}: flops_per_cycle or vector_rates required")
            if type(u.clock_pj_per_cycle) not in (int, float) or not 0 <= u.clock_pj_per_cycle < math.inf:
                errs.append(f"compute {u.name}: clock_pj_per_cycle must be finite and nonnegative")
            for opcode, latency in u.vector_instructions.items():
                if (type(latency) not in (int, float) or not 0 < latency < math.inf
                        or not u.vector_rates.get(opcode, 0) > 0
                        or opcode not in u.energy_pj_per_vector_op):
                    errs.append(f"compute {u.name}: vector_instructions.{opcode} requires positive latency and rate and stated energy")
            for fmt, em in (u.emulates or {}).items():
                if not isinstance(em, dict) or em.get("via") not in u.macs_per_pe_per_cycle:
                    errs.append(f"compute {u.name}: emulates.{fmt}.via must be a format in macs_per_pe_per_cycle")
                elif not isinstance(em.get("passes"), int) or isinstance(em.get("passes"), bool) or em["passes"] < 1:
                    errs.append(f"compute {u.name}: emulates.{fmt}.passes must be an integer >= 1")
                else:
                    extra = set(em) - {"via", "passes", "vector_ops_per_mac", "operand_split"}
                    if extra:
                        errs.append(f"compute {u.name}: emulates.{fmt}: unknown fields {sorted(extra)}")
                    if em.get("operand_split") is not None and (
                            em["operand_split"] != "bf16_residual" or fmt != "fp32"
                            or em["via"] != "bf16" or em["passes"] != 3 or em.get("vector_ops_per_mac")):
                        errs.append(f"compute {u.name}: emulates.{fmt}.operand_split requires three BF16 residual passes")
            if not isinstance(u.internal_energy_fraction, dict):
                errs.append(f"compute {u.name}: internal_energy_fraction must map energy fields to fractions")
            else:
                for key, value in u.internal_energy_fraction.items():
                    errs.extend(f"compute {u.name}: internal_energy_fraction.{key}: {problem}"
                                for problem in internal_energy_problems(u, key, value))
            need_t = {"sms", "smem_per_sm_bytes", "smem_reserved_per_cta_bytes", "regs_per_sm", "max_threads_per_sm",
                      "max_ctas_per_sm", "l2_bytes_per_clk", "mem_latency_cycles"}
            if u.gemm_tiling and (need_t - set(u.gemm_tiling) or set(u.gemm_tiling) - need_t - {"stall_cycles"}):
                errs.append(f"compute {u.name}: gemm_tiling needs exactly {sorted(need_t)} (+ optional stall_cycles)")
            wg = u.work_group
            if wg:
                units, storage = wg.get("units"), wg.get("accumulator_bytes")
                if set(wg) != {"units", "accumulator_bytes"}:
                    errs.append(f"compute {u.name}: work_group needs exactly ['accumulator_bytes', 'units']")
                elif u.kind != "tensor_core" or u.gemm_tiling:
                    errs.append(f"compute {u.name}: work_group applies to a tensor_core unit without gemm_tiling")
                elif type(units) is not int or units < 1 or u.count % units:
                    errs.append(f"compute {u.name}: work_group.units must be a positive integer dividing count {u.count}")
                elif isinstance(storage, bool) or not isinstance(storage, (int, float)) or not 0 < storage < math.inf:
                    errs.append(f"compute {u.name}: work_group.accumulator_bytes must be positive and finite")
            rows_per_cycle = u.weight_load_rows_per_cycle
            if rows_per_cycle is not None and (
                    u.kind != "systolic" or not u.shape or type(rows_per_cycle) is not int
                    or not 1 <= rows_per_cycle <= u.shape[0]):
                errs.append(f"compute {u.name}: weight_load_rows_per_cycle must be an integer from 1 to the array's rows")
            if u.weight_load_mode not in (None, "shift_chain", "broadcast"):
                errs.append(f"compute {u.name}: weight_load_mode {u.weight_load_mode!r}: give shift_chain or broadcast")
            drain = u.output_drain_rows_per_cycle
            if drain is not None and (u.kind != "systolic" or not u.shape or type(drain) is not int
                                      or not 1 <= drain <= u.shape[0]):
                errs.append(f"compute.{u.name}.output_drain_rows_per_cycle must be an integer from 1 to the array's rows")
            setup = u.dataflow_setup_cycles
            if setup is not None and (u.kind != "systolic" or type(setup) is not int or setup < 0):
                errs.append(f"compute.{u.name}.dataflow_setup_cycles must be nonnegative on a systolic unit")
            energy = u.dataflow_setup_energy_pj
            if energy is not None and (u.kind != "systolic" or type(energy) not in (int, float)
                                       or not 0 <= energy < math.inf):
                errs.append(f"compute.{u.name}.dataflow_setup_energy_pj must be finite and nonnegative")
            if len(u.dataflows) > 1 and (setup is None or energy is None):
                errs.append(f"compute.{u.name}.dataflows needs dataflow_setup_cycles and dataflow_setup_energy_pj")
            if "output_stationary" in u.dataflows and drain is None:
                errs.append(f"compute.{u.name}.dataflows needs output_drain_rows_per_cycle for output-stationary service")
            if u.split_reduction is not None and (u.kind != "systolic" or type(u.split_reduction) is not bool):
                errs.append(f"compute {u.name}: split_reduction must be a Boolean on a systolic array")
            if u.partial_sum_unit is not None:
                target = groups.get(u.partial_sum_unit) if isinstance(u.partial_sum_unit, str) else None
                accumulators = {u.accumulator_fmt.get(fmt) for fmt in u.macs_per_pe_per_cycle}
                opcodes = {"int_add" if fmt == "int32" else "add" for fmt in accumulators}
                if (u.kind != "systolic" or not target or target.kind not in ("vector", "scalar")
                        or "vector" not in (target.executes or ("vector",))
                        or not accumulators <= {"fp32", "int32"}
                        or not opcodes <= target.vector_instructions.keys()):
                    errs.append(f"compute {u.name}: partial_sum_unit must name a vector group with characterized "
                                "adds for the systolic unit's FP32 or INT32 accumulators")
            ingress = u.operand_ingress_bytes_per_s
            if ingress is not None and (u.kind not in ("systolic", "tensor_core", "matrix") or
                                        isinstance(ingress, bool) or not isinstance(ingress, (int, float)) or
                                        not 0 < ingress < float("inf")):
                errs.append(f"compute {u.name}: operand_ingress_bytes_per_s must be positive and finite "
                            "on a matrix unit")
            ingress_by_format = u.operand_ingress_bytes_per_s_by_format
            if not isinstance(ingress_by_format, dict) or (ingress_by_format and (
                    u.kind not in ("systolic", "tensor_core") or any(
                        fmt not in u.macs_per_pe_per_cycle or type(rate) not in (int, float) or not 0 < rate < math.inf
                        for fmt, rate in ingress_by_format.items()))):
                errs.append(f"compute {u.name}: operand_ingress_bytes_per_s_by_format requires positive finite rates "
                            "for the matrix unit's supported formats")
            if u.power_limited_freq_ghz is not None and not 0 < u.power_limited_freq_ghz <= u.freq_ghz:
                errs.append(f"compute {u.name}: power_limited_freq_ghz must be in (0, freq_ghz]")
        circuits = self.meta.get("fabric", {}).get("link_circuits", {})
        for ln, lk in self.links.items():
            path = f"hardware.links.{ln}"
            try:
                validate_electrical_process(lk.ethernet, (self.tech,), f"{path}.ethernet")
            except ValueError as exc:
                errs.append(str(exc))
            circuit = circuits.get(ln, {})
            if circuit.get("ethernet") == "40GBASE-KR4":
                phy = profile("40GBASE-KR4")
                if (lk.ethernet, lk.lanes, lk.lane_rate_gbps) != (
                        circuit["ethernet"], phy["lanes"], phy["symbol_rate_gbaud"]):
                    errs.append(f"{path}: use the fabric attachment inputs to recompile 40GBASE-KR4 signaling")
            if type(lk.lanes) is not int or lk.lanes != LinkModel.lanes:
                positive_count(lk.lanes, f"hardware.links.{ln}.lanes")
            if lk.lane_rate_gbps is not None and (type(lk.lane_rate_gbps) not in (int, float)
                                                   or not 0 < lk.lane_rate_gbps < math.inf):
                errs.append(f"hardware.links.{ln}.lane_rate_gbps: expected a finite positive rate")
            if lk.endpoint_bytes_per_s is not None and (type(lk.endpoint_bytes_per_s) not in (int, float)
                                                        or not 0 < lk.endpoint_bytes_per_s < math.inf):
                errs.append(f"hardware.links.{ln}.endpoint_bytes_per_s: expected a finite positive rate")
            width = lk.wires_per_bit
            if width is not None and (type(width) not in (int, float)
                                      or not math.isfinite(width) or width <= 0 or not float(width).is_integer()):
                errs.append(f"hardware.links.{ln}.wires_per_bit: expected a positive whole wire count")
            for field_name in ("latency_ns", "request_latency_ns", "write_latency_ns"):
                delay = getattr(lk, field_name)
                if delay is not None and (type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0):
                    errs.append(f"links.{ln}: {field_name} must be finite and nonnegative")
            router = lk.router_pipeline
            if router is not None and (not isinstance(router, dict)
                    or set(router) != {"clock_ghz", "cycles", "source"}
                    or type(router["cycles"]) is not int or router["cycles"] <= 0
                    or type(router["clock_ghz"]) not in (int, float) or not 0 < router["clock_ghz"] < math.inf
                    or not isinstance(router["source"], str) or not router["source"].strip()):
                errs.append(f"links.{ln}: router_pipeline requires positive whole cycles, a positive clock and a source")
            if not isinstance(lk.timing_unknown, (list, tuple)) or any(
                    not isinstance(stage, str) or not stage.strip() for stage in lk.timing_unknown):
                errs.append(f"links.{ln}: timing_unknown must list nonempty stage names")
            clock = lk.transfer_clock_ghz
            if (clock is not None and (type(clock) not in (int, float) or not 0 < clock < math.inf)
                    or type(lk.transfer_stripes) is not int or lk.transfer_stripes <= 0
                    or (lk.transfer_stripes != 1 and clock is None)):
                errs.append(f"links.{ln}: transfer stripes need a positive whole count and a stated transfer clock")
            header, payload = lk.packet_header_bytes, lk.max_packet_payload_bytes
            if any(value is not None and (type(value) is not int or value <= 0) for value in (header, payload)):
                errs.append(f"links.{ln}: packet_header_bytes and max_packet_payload_bytes must be positive whole "
                            "byte counts")
            elif payload is not None and header is None:
                errs.append(f"links.{ln}: max_packet_payload_bytes describes framed packets; state packet_header_bytes")
            if lk.read_host_share is not None and not 0 <= lk.read_host_share <= 1:
                errs.append(f"links.{ln}: read_host_share must be in [0, 1]")
            if type(lk.shared_directions) is not bool:
                errs.append(f"links.{ln}: shared_directions must be a Boolean")
        pk = self.package
        rating = pk.board_power_rating_w
        if rating is not None and (type(rating) not in (int, float) or not math.isfinite(rating) or rating <= 0):
            errs.append("hardware.package.board_power_rating_w: expected a positive finite rating")
        if pk.static_power_w_per_c is not None and (pk.static_power_w is None or pk.static_power_ref_c is None):
            errs.append("package.static_power_w_per_c needs static_power_w and static_power_ref_c (the temperature "
                        "static_power_w was measured at)")
        if pk.static_power_w is not None and (not math.isfinite(pk.static_power_w) or pk.static_power_w < 0):
            errs.append("package.static_power_w: expected finite nonnegative idle power")
        if (pk.static_power_w is not None and pk.static_power_w_per_c is not None
                and pk.static_power_ref_c is not None and pk.die_temp_c is not None):
            effective = pk.static_power_w + pk.static_power_w_per_c * (pk.die_temp_c - pk.static_power_ref_c)
            if not math.isfinite(effective) or effective < 0:
                errs.append("package.static_power_w: effective idle power must be finite and nonnegative "
                            "at package.die_temp_c")
        if self.package.power_limit_scope not in (None, "step", "kernel"):
            errs.append(f"package.power_limit_scope {self.package.power_limit_scope!r}: give step or kernel")
        for m in self.memory:
            if m.owner is not None and (m.scope != "per_unit" or m.owner not in {u.name for u in self.compute}):
                errs.append(f"memory.{m.name}.owner: name the compute unit that owns a per_unit tier")
            bandwidth = m.bandwidth_bytes_per_s
            unpublished_bandwidth = self.meta.get("unpublished_inputs", {}).get(
                f"memory.{m.name}.bandwidth_bytes_per_s", {}).get("status") == "unavailable"
            if m.capacity_bytes <= 0 or (bandwidth is None and not unpublished_bandwidth) or (
                    bandwidth is not None and bandwidth <= 0):
                errs.append(f"memory {m.name}: capacity and bandwidth required")
            if m.addressable_regions is not None and (
                type(m.addressable_regions) is not int or m.addressable_regions < 1 or m.technology != "sram"
                or m.scope == "per_unit" or m.dram_timing
            ):
                errs.append(f"memory.{m.name}.addressable_regions needs a positive region count on shared SRAM")
            for field_name in ("latency_ns", "write_latency_ns"):
                delay = getattr(m, field_name)
                if delay is not None and (type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0):
                    errs.append(f"memory {m.name}: {field_name} must be finite and nonnegative")
            scope = m.latency_scope
            if not isinstance(scope, dict) or any(
                    direction not in ("read", "write") or not isinstance(parts, tuple) or not parts
                    or len(set(parts)) != len(parts) or any(part not in LATENCY_SCOPE_PARTS for part in parts)
                    for direction, parts in scope.items()):
                errs.append(f"memory.{m.name}.latency_scope: map read or write to distinct route parts from "
                            f"{', '.join(LATENCY_SCOPE_PARTS)}")
            elif any((m.latency_ns if direction == "read" else m.write_latency_ns) is None for direction in scope):
                errs.append(f"memory.{m.name}.latency_scope: scope only a stated latency")
            if m.initial_row_state not in (None, "precharged", "hit", "conflict"):
                errs.append(f"memory {m.name}: initial_row_state must be precharged, hit or conflict")
            elif m.initial_row_state is not None and not m.dram_timing:
                errs.append(f"memory {m.name}: initial_row_state requires DRAM command timings")
            if m.request_path is not None and (not isinstance(m.request_path, (list, tuple)) or any(
                    not isinstance(link, str) or link not in self.links for link in m.request_path)):
                errs.append(f"memory {m.name}: request_path must list declared links in route order")
            elif (m.dram_timing or (isinstance(m.controller_pipeline, dict) and
                                   "controller_burst_bytes" in m.controller_pipeline)) and m.request_path is not None:
                data_path = (m.link,) if isinstance(m.link, str) else tuple(m.link or ())
                if len(set(data_path)) != len(data_path) or tuple(m.request_path) != data_path[::-1]:
                    errs.append(f"memory.{m.name}.request_path: timed DRAM requires the connected reverse data route; "
                                "independent CA routes require an explicit topology")
            controller = m.controller_pipeline
            tier = self.meta.get("fabric", {}).get("memory", {}).get(m.name, {})
            installed = tier.get("memory_interface", {}).get("hbm3_pins", {}).get("installed_timing")
            packet_only = controller_packet_only(controller)
            if installed is not None and (controller is None or packet_only):
                errs.append(f"memory.{m.name}.controller_pipeline: installed HBM3 timing requires a bound controller")
            if packet_only:
                if (m.dram_timing or not m.request_path or type(controller["request_bytes"]) is not int
                        or controller["request_bytes"] <= 0 or not isinstance(controller["source"], str)
                        or not controller["source"].strip()):
                    errs.append(f"memory.{m.name}.controller_pipeline: a packet-only declaration requires an untimed "
                                "tier, a request route and a sourced positive header size")
            elif controller is not None:
                required = {"clock_ghz", "request_cycles", "response_cycles", "source"}
                if not isinstance(controller, dict) or not required <= controller.keys() or set(controller) - required - {
                        "clock_domain", "request_bytes", "memory_side_links", "clock_crossing", "write_slot_cycles",
                        "column_commands", "host_request_bytes", "column_burst_bytes", "device_burst_latency_included",
                        "command_issue_cycles", "column_issue_cycles", "burst_port_bits", "controller_burst_bytes",
                        "activity_pj_per_burst", "standby_w", "area_mm2",
                        "qualification", "device_command_phase", "burst_interval_ns", "read_window_ns_per_burst",
                        "phase_command_ns", "phase_return_ns", "phase_write_ns", "activate_framing_ns",
                        "read_pin_sample_ns", "read_pin_source"}:
                    errs.append(f"memory {m.name}: controller_pipeline needs clock_ghz, request_cycles, "
                                "response_cycles and source")
                else:
                    hz = controller["clock_ghz"]
                    request_links = len(m.request_path) if isinstance(m.request_path, (list, tuple)) else 0
                    data_links = len(m.link) if isinstance(m.link, (list, tuple)) else int(isinstance(m.link, str))
                    if ((m.dram_timing or "controller_burst_bytes" in controller) and request_links
                            and controller.get("memory_side_links") != int(m.location != "on_die")):
                        errs.append(f"memory.{m.name}.controller_pipeline.memory_side_links: separate the device CA hop "
                                    "from the upstream host request route")
                    if (type(hz) not in (int, float) or not 0 < hz < float("inf") or
                            any(type(controller[k]) is not int or controller[k] < 0
                                for k in ("request_cycles", "response_cycles")) or
                            not isinstance(controller["source"], str) or not controller["source"].strip() or
                            controller.get("clock_domain", "memory") not in ("logic", "memory") or
                            ("request_bytes" in controller and (type(controller["request_bytes"]) is not int or
                                                                 controller["request_bytes"] <= 0))
                            or ("memory_side_links" in controller and (
                                type(controller["memory_side_links"]) is not int
                                or not 0 <= controller["memory_side_links"] <= min(request_links, data_links)))
                            or any(type(controller[field]) is not bool for field in
                                   ("column_commands", "device_burst_latency_included") if field in controller)
                            or (controller.get("column_commands") and (
                                m.dram_timing or "controller_burst_bytes" in controller
                                or controller.get("memory_side_links", request_links) != 1
                                or not controller.get("request_bytes") or not m.access_granularity_bytes))
                            # A column burst is a whole fraction of the read unit on a column-command tier.
                            or ("column_burst_bytes" in controller and (
                                not controller.get("column_commands")
                                or type(controller["column_burst_bytes"]) is not int
                                or controller["column_burst_bytes"] <= 0
                                or not m.access_granularity_bytes
                                or m.access_granularity_bytes % controller["column_burst_bytes"]))
                            # The host packet is separate from the device command only on column-command tiers.
                            or ("host_request_bytes" in controller and (
                                not controller.get("column_commands")
                                or type(controller["host_request_bytes"]) is not int
                                or controller["host_request_bytes"] <= 0))
                            or any(field in controller and (
                                type(controller[field]) is not int or controller[field] <= 0
                            ) for field in ("write_slot_cycles", "command_issue_cycles", "column_issue_cycles",
                                            "burst_port_bits", "controller_burst_bytes"))):
                        errs.append(f"memory {m.name}: controller_pipeline needs a positive clock, sourced "
                                    "nonnegative whole cycles, a logic or memory clock domain and a valid route boundary")
                    host_packet = controller.get("host_request_bytes")
                    if controller.get("column_commands") and isinstance(m.request_path, (list, tuple)):
                        # A read request on a framed hop is one header-only packet.
                        for hop in m.request_path[:len(m.request_path) - controller.get("memory_side_links", 1)]:
                            framed = self.links[hop].packet_header_bytes if hop in self.links else None
                            if framed is not None and host_packet is not None and host_packet != framed:
                                errs.append(f"memory.{m.name}.controller_pipeline.host_request_bytes: a read request "
                                            f"on links.{hop} is one {framed}-byte header-only packet")
                    for field in ("standby_w", "area_mm2", "phase_command_ns", "phase_return_ns", "phase_write_ns",
                                  "activate_framing_ns", "burst_interval_ns", "read_window_ns_per_burst"):
                        if field in controller and (type(controller[field]) not in (int, float)
                                                    or not 0 <= controller[field] < math.inf):
                            errs.append(f"memory.{m.name}.controller_pipeline.{field}: give a finite nonnegative number")
                    if installed is not None or {"read_pin_sample_ns", "read_pin_source"} & controller.keys():
                        from vlsr.fabric_path_timing import (
                            apply_hbm3_read_alignment, hbm3_pin_timing, hbm3_read_pin_fields, installed_hbm3_timing,
                        )

                        first_link = (m.link if isinstance(m.link, str) else m.link[0]) if data_links else None
                        attachment = self.links.get(first_link) if isinstance(first_link, str) else None
                        pins = hbm3_pin_timing(
                            m.dram_timing, link_kind=attachment.kind, lane_rate_gbps=attachment.lane_rate_gbps,
                            wires_per_bit=attachment.wires_per_bit,
                        ) if attachment is not None and attachment.latency_ns is not None else None
                        if pins and isinstance(installed, dict):
                            path = f"memory.{m.name}.installed_hbm3_timing"
                            try:
                                checked = installed_hbm3_timing(
                                    installed.get("evidence"), pins, tier.get("installed_hbm3_attachment"), path,
                                )
                            except ValueError as exc:
                                errs.append(str(exc))
                            else:
                                if any(getattr(attachment, field) != value
                                       for field, value in checked["edge_delays_ns"].items()):
                                    errs.append(f"{path}: does not match the timed attachment")
                                apply_hbm3_read_alignment(pins, checked)
                        if (m.technology != "hbm3" or m.location == "on_die" or not request_links
                                or controller.get("memory_side_links") != 1 or pins is None
                                or any(controller.get(key) != value for key, value in hbm3_read_pin_fields(pins).items())):
                            errs.append(f"memory.{m.name}.controller_pipeline: a read pin sample requires "
                                        "a timed HBM3 device attachment and its JESD238A speed-bin delay and source "
                                        "on a parallel DQ hop at the same lane rate")
                    if "activity_pj_per_burst" in controller:
                        activity = controller["activity_pj_per_burst"]
                        if ((not m.dram_timing and "controller_burst_bytes" not in controller) or not isinstance(activity, dict)
                                or set(activity) != {"read", "write", "gather"}
                                or any(type(value) not in (int, float) or not 0 <= value < math.inf
                                       for value in activity.values())):
                            errs.append(f"memory.{m.name}.controller_pipeline.activity_pj_per_burst: "
                                        "give finite nonnegative read, write and gather burst energies for timed DRAM")
                    if controller.get("qualification") not in (None, "conditional", "unresolved"):
                        errs.append(f"memory.{m.name}.controller_pipeline.qualification: give conditional or unresolved")
                    crossing = controller.get("clock_crossing")
                    if crossing is not None and (not isinstance(crossing, dict)
                            or set(crossing) != {"host_clock_ghz", "receiving_cycles", "source"}
                            or type(crossing["host_clock_ghz"]) not in (int, float)
                            or not 0 < crossing["host_clock_ghz"] < math.inf
                            or type(crossing["receiving_cycles"]) not in (int, float)
                            or not 0 < crossing["receiving_cycles"] < math.inf
                            or not isinstance(crossing["source"], str) or not crossing["source"].strip()):
                        errs.append(f"memory {m.name}: clock_crossing requires a host clock, positive receiving cycles and a source")
            for field_name in ("read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s"):
                rate = getattr(m, field_name)
                if rate is not None and (type(rate) not in (int, float) or not 0 < rate < math.inf):
                    errs.append(f"memory {m.name}: {field_name} must be positive and finite")
            if m.dram_timing is not None:
                if not isinstance(m.dram_timing, dict) or m.dram_timing.get("technology") != m.technology:
                    errs.append(f"memory {m.name}: dram_timing must name this level's memory technology")
            for ln in ((m.link,) if isinstance(m.link, str) else (m.link or ())):
                if ln not in self.links:
                    errs.append(f"memory {m.name}: unknown link {ln!r}")
            if m.link is not None and m.io_included is None:
                errs.append(f"memory {m.name}: io_included is required when a link is given "
                            f"(does energy_pj_per_bit include the memory-side I/O drivers?)")
        for m in self.memory:
            if m.tiers is not None and (isinstance(m.tiers, bool) or not isinstance(m.tiers, int) or m.tiers < 1):
                errs.append(f"memory {m.name}: tiers must be an integer >= 1, got {m.tiers!r}")
            elif m.tiers is not None and m.location != "stacked_3d":
                errs.append(f"memory {m.name}: tiers applies to stacked_3d levels only (location {m.location!r})")
            if m.drives_link and not m.link:
                errs.append(f"memory {m.name}: drives_link needs a link to drive")
            if m.gather_reuse_level is not None and m.gather_reuse_level not in {x.name for x in self.memory}:
                errs.append(f"memory {m.name}: gather_reuse_level {m.gather_reuse_level!r} names no memory level")
            if m.random_row_max_bytes is not None and m.random_row_max_bytes <= 0:
                errs.append(f"memory {m.name}: random_row_max_bytes must be > 0")
            if m.random_row_ns is not None and m.random_row_ns < 0:
                errs.append(f"memory {m.name}: random_row_ns must be >= 0")
            row_bytes = m.random_access_efficiency_row_bytes
            if row_bytes is not None and (type(row_bytes) is not int or row_bytes <= 0
                                          or m.random_access_efficiency is None):
                errs.append(f"memory {m.name}: a random access efficiency scope requires a positive whole row "
                            "width in bytes and an efficiency value")
            if m.indexed_read_issue_ns is not None:
                interval = m.indexed_read_issue_ns
                granule = m.access_granularity_bytes
                if type(interval) not in (int, float) or not 0 < interval < math.inf:
                    errs.append(f"memory {m.name}: indexed_read_issue_ns must be positive and finite")
                if type(granule) not in (int, float) or not 0 < granule < math.inf or granule % 1:
                    errs.append(f"memory {m.name}: indexed_read_issue_ns requires a whole-byte access granule")
                if m.scope != "per_chip":
                    errs.append(f"memory {m.name}: indexed_read_issue_ns requires a per-chip tier-wide schedule")
                if m.dram_timing is not None or m.random_access_efficiency is not None or m.random_row_ns is not None:
                    errs.append(f"memory {m.name}: indexed_read_issue_ns requires a single indexed service model")
                if m.random_row_max_bytes is not None:
                    errs.append(f"memory {m.name}: indexed_read_issue_ns is incompatible with random_row_max_bytes")
                if m.activation_energy_pj_per_page is not None or m.dram_energy_timing is not None:
                    errs.append(f"memory {m.name}: indexed_read_issue_ns has no page-activation energy model")
                if not (m.assumptions.get("indexed_read_issue_ns") or m.assumptions.get("*")
                        or (m.source or "").strip()):
                    errs.append(f"memory {m.name}: indexed_read_issue_ns requires a schedule source")
            if m.energy_follows_clock is not None and m.energy_follows_clock not in {u.name for u in self.compute}:
                errs.append(f"memory {m.name}: energy_follows_clock {m.energy_follows_clock!r} names no compute unit")
            rw = (m.stream_efficiency_read, m.stream_efficiency_write)
            if (rw[0] is None) != (rw[1] is None):
                errs.append(f"memory {m.name}: give stream_efficiency_read and stream_efficiency_write together")
            elif rw[0] is not None and not all(0 < x <= 1 for x in rw):
                errs.append(f"memory {m.name}: stream_efficiency_read/_write must be in (0, 1]")
            if (m.activation_page_bytes is None) != (m.activation_energy_pj_per_page is None):
                errs.append(f"memory {m.name}: give activation_page_bytes and activation_energy_pj_per_page together")
            for attr in ("energy_pj_per_bit", "write_energy_pj_per_bit", "activation_energy_pj_per_page",
                         "activation_page_bytes"):
                value = getattr(m, attr)
                if value is None:
                    continue
                if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or value < 0 or (attr == "activation_page_bytes" and value == 0)):
                    errs.append(f"memory {m.name}: invalid {attr}: {value!r}")
        from vlsr.cache_tier import validate_tiers

        validate_tiers(self)
        names = [m.name for m in self.memory]
        for idx, m in enumerate(self.memory):
            if idx > 0 and m.staged_through is None:
                errs.append(f"memory {m.name}: staged_through is required for levels beyond the nearest "
                            f"(list the nearer levels data passes through, or [] for direct access)")
            for st in (m.staged_through or ()):
                if st not in names[:idx]:
                    errs.append(f"memory {m.name}: staged_through {st!r} is not a nearer level")
            if not isinstance(m.staging_directions, dict) or any(
                    st not in (m.staged_through or ()) or not isinstance(directions, tuple) or not directions
                    or len(set(directions)) != len(directions) or set(directions) - {"read", "write"}
                    for st, directions in m.staging_directions.items()):
                errs.append(f"memory.{m.name}.staging_directions: map a staged_through tier to distinct "
                            "directions from read, write")
            if m.staging_access not in STAGING_ACCESS:
                errs.append(f"memory.{m.name}.staging_access must be one of {', '.join(STAGING_ACCESS)}")
            for st, size in m.staging_buffer_bytes.items():
                if st not in (m.staged_through or ()):
                    errs.append(f"memory {m.name}: staging_buffer_bytes {st!r} is not in staged_through")
                if (isinstance(size, bool) or not isinstance(size, (int, float)) or
                    not math.isfinite(size) or size <= 0 or not float(size).is_integer()):
                    errs.append(f"memory {m.name}: staging_buffer_bytes {st!r} must be a positive whole byte count")
            if self.capabilities.installation and set(m.staged_through or ()) - set(m.staging_buffer_bytes):
                errs.append(f"memory {m.name}: every staged_through hop needs a staging_buffer_bytes reservation")
        for label, value in (*((f"link {l.name}", l.energy_pj_per_bit) for l in self.links.values()),
                             ("system.interconnect", interconnect.energy_pj_per_bit)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value < 0):
                errs.append(f"{label}: invalid energy_pj_per_bit: {value!r}")
        for l in self.links.values():
            if l.energy_pj_per_bit is not None and l.activity is None:
                errs.append(f"link {l.name}: activity the energy was characterized at is required")
        if errs:
            raise ValueError(f"hardware {self.name!r} is incomplete: " + "; ".join(errs))
        return self


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def _build(cls, data: Dict[str, Any]):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)} (allowed: {sorted(names)})")
    return cls(**data)


def _memory_from_dict(d: Dict[str, Any]) -> MemoryLevel:
    d = dict(d)
    if isinstance(d.get("holds"), list):
        d["holds"] = tuple(d["holds"])
    if isinstance(d.get("link"), list):
        d["link"] = tuple(d["link"])
    if isinstance(d.get("staged_through"), list):
        d["staged_through"] = tuple(d["staged_through"])
    if isinstance(d.get("request_path"), list):
        d["request_path"] = tuple(d["request_path"])
    if isinstance(d.get("staging_directions"), dict):
        d["staging_directions"] = {stage: tuple(directions) if isinstance(directions, list) else directions
                                   for stage, directions in d["staging_directions"].items()}
    if isinstance(d.get("latency_scope"), dict):
        d["latency_scope"] = {direction: tuple(parts) if isinstance(parts, list) else parts
                              for direction, parts in d["latency_scope"].items()}
    for alias, field_name in (("capacity", "capacity_bytes"), ("bandwidth", "bandwidth_bytes_per_s")):
        if alias in d and field_name in d:
            raise ValueError(f"hardware.memory.{d.get('name')}.{alias}: give one spelling for {field_name}")
    if "capacity" in d:
        d["capacity_bytes"] = parse_bytes(d.pop("capacity"))
    if "bandwidth" in d:
        d["bandwidth_bytes_per_s"] = parse_bandwidth(d.pop("bandwidth"))
    d.setdefault("bandwidth_bytes_per_s", None)
    if d.get("activation_page_bytes") is not None and not isinstance(d["activation_page_bytes"], bool):
        d["activation_page_bytes"] = parse_bytes(d["activation_page_bytes"])
    if "staging_buffer_bytes" in d:
        if not isinstance(d["staging_buffer_bytes"], dict):
            raise ValueError("staging_buffer_bytes must map a receiving tier to its reserved bytes per rank")
        d["staging_buffer_bytes"] = {
            name: parse_bytes(size) if not isinstance(size, bool) else size
            for name, size in d["staging_buffer_bytes"].items()
        }
    return _build(MemoryLevel, d)


def _link_from_dict(name: str, d: Dict[str, Any], tech: str) -> LinkModel:
    if "lanes" in d and (type(d["lanes"]) is not int or d["lanes"] <= 0):
        raise ValueError(f"hardware.links.{name}.lanes: expected a positive integer")
    if "derive" in d:
        if not isinstance(d["derive"], dict):
            raise ValueError(f"hardware.links.{name}.derive: expected a mapping")
        from vlsr.default_assumptions import default_scope
        from vlsr.package_wires import characterize_design_link

        own = {k: d[k] for k in ("read_host_share", "shared_directions", "router_pipeline",
                                 "request_latency_ns", "write_latency_ns", "timing_unknown", "transfer_clock_ghz",
                                 "transfer_stripes", "packet_header_bytes", "max_packet_payload_bytes") if k in d}
        bus_clock = d.get("bus_clock")
        extra = {k: v for k, v in d.items() if k not in ("derive", "assumptions", "bus_clock") and k not in own}
        derive = d["derive"]
        if not isinstance(derive, Mapping):
            raise ValueError(f"links.{name}.derive: expected a mapping")
        if "tech" in derive:
            raise ValueError(f"links.{name}.derive.tech: comes from the owning hardware's technology")
        with default_scope(f"links.{name}"):
            lm = characterize_design_link(name=name, tech=tech, **derive, **extra)
        if own:
            lm = dataclasses.replace(lm, **own)
        if bus_clock and bus_clock["ratio"] != 1:
            # Faster bus clock behind the endpoint registers (vlsr.bus_clock): lane rate x ratio, energy per
            # bit x the study's factor (wire resizing + retiming flops), one bus cycle per mid-route flop.
            r, f = bus_clock["ratio"], bus_clock["energy_factor"]
            mul = lambda v: None if v is None else v * f
            lm = dataclasses.replace(
                lm, lane_rate_gbps=lm.lane_rate_gbps * r, energy_pj_per_bit=mul(lm.energy_pj_per_bit),
                fixed_pj_per_bit=mul(lm.fixed_pj_per_bit), switching_pj_per_toggle=mul(lm.switching_pj_per_toggle),
                coupling_pj_per_toggle=mul(lm.coupling_pj_per_toggle), clock_ratio=float(r),
                transfer_clock_ghz=None if lm.transfer_clock_ghz is None else lm.transfer_clock_ghz * r,
                latency_ns=lm.latency_ns + bus_clock["mid_flops"] / (lm.lane_rate_gbps * r),
                assumptions={**lm.assumptions, "bus_clock": f"ratio {r}: {bus_clock['source']}"})
        if d.get("assumptions"):   # keys like "derive.activity" justify the derive inputs
            lm = dataclasses.replace(lm, assumptions={**lm.assumptions, **dict(d["assumptions"])})
        return lm
    return _build(LinkModel, {"name": name, **d})


def _fusion_from_dict(d: Dict[str, Any]) -> FusionSpec:
    d = dict(d)
    if "patterns" in d and d["patterns"] is not None:
        d["patterns"] = tuple(d["patterns"])
    ov = {}
    for k, v in (d.get("overlap") or {}).items():
        if isinstance(v, bool) or v == "tiled":
            ov[k] = v
        else:
            rules = tuple((None if r[0] is None else int(r[0]), bool(r[1])) for r in v)
            if not rules or rules[-1][0] is not None:
                raise ValueError(f"fusion.overlap.{k}: rules must end with a (null, bool) catch-all")
            ov[k] = rules
    if "overlap" in d:
        d["overlap"] = ov
    return _build(FusionSpec, d)


def hardware_from_dict(d: Dict[str, Any], *, serving=False, pool=None, _assertions=None) -> HardwareSpec:
    if not isinstance(d, Mapping) or not d:
        raise ValueError("hardware: the spec is empty or not a mapping; give a name and at least one compute unit, "
                         "or extend a preset (extends: <preset name>)")
    compiled_disclosures = {}
    if isinstance(d.get("meta"), Mapping) and "unpublished_inputs" in d["meta"]:
        if "unpublished" in d or "format" in d:
            raise ValueError("hardware.meta.unpublished_inputs: use hardware.unpublished for vendor declarations")
        from vlsr.unpublished import snapshot

        d, compiled_disclosures = snapshot(d)
    thermal = d.get("thermal")
    characterization = None
    if isinstance(thermal, dict) and "characterization" in thermal:
        from vlsr.thermal_characterization import resolve_paths

        thermal = resolve_paths(thermal, Path.cwd())
        characterization = thermal["characterization"]
        d = {**d, "thermal": thermal}
    assertions = _assertions
    if "asserted" in d:
        from vlsr.asserted import Assertions

        if assertions is not None:
            raise ValueError("hardware.asserted: declare assertions once")
        assertions = Assertions(d, serving=serving, pool=pool)
        d = {key: value for key, value in d.items() if key != "asserted"}
    unpublished = {}
    link_reference = None
    if "unpublished" in d:
        from vlsr.unpublished import prepare

        d, unpublished, link_reference = prepare(d)
    if characterization is not None:
        d = {**d, "thermal": {key: value for key, value in thermal.items() if key != "characterization"}}
    from vlsr.default_assumptions import compiling_defaults

    with compiling_defaults(assertions):
        hw = _compile_hardware(d, serving=serving, pool=pool, assertions=assertions, characterization=characterization)
    hw = assertions.finish(hw) if assertions else hw
    if unpublished:
        from vlsr.unpublished import check_compiled_link_scope, finish

        if link_reference is not None:
            check_compiled_link_scope(hw, link_reference, serving=serving, pool=pool)
        hw = finish(hw, unpublished)
    if compiled_disclosures:
        from vlsr.unpublished import finish

        hw = finish(hw, compiled_disclosures)
    if characterization:
        from vlsr.thermal_characterization import load

        rows = load(hw, characterization)
        meta = {**hw.meta, "thermal_component_characterization": rows}
        for key in ("fabric_rate_inputs", "fabric_declaration"):
            if key in meta:
                meta[key] = {**meta[key], "thermal": thermal}
        hw = dataclasses.replace(hw, meta=meta)
    from vlsr.lookup_bound import fill

    return fill(hw)         # the same object unless a refused step is being answered from the memory's own timing


def _compile_hardware(d, *, serving, pool, assertions, characterization):
    if d.get("format") == "vlsr.fabric/1":
        from vlsr.fabric import _compile_fabric_inputs

        if isinstance(d.get("floorplan"), str):
            from vlsr.design import _read_mapping

            d = {**d, "floorplan": _read_mapping(Path(d["floorplan"]))}
        hw = _compile_fabric_inputs(d, serving=serving, assertions=assertions, characterization=characterization)
    elif d.get("format") == "vlsr.rates/1":
        from vlsr.rate_hardware import compile_rate_hardware

        hw = compile_rate_hardware(d, assertions=assertions)
    elif "format" in d:
        raise ValueError(f"hardware.format: unsupported format {d['format']!r}. Use vlsr.rates/1 or "
                         "vlsr.fabric/1. Place timing sources and limitations at the top level and "
                         "memory_paths in the named memory rows.")
    else:
        from vlsr.rate_hardware import compile_bare_hardware

        hw = compile_bare_hardware(assertions.overlay(d, evidence=True) if assertions else d, assertions=assertions)
    if d.get("format") != "vlsr.fabric/1":
        from vlsr.clock_domains import load_clock_domains

        hw = load_clock_domains(hw, d, assertions=assertions, serving=serving, pool=pool)
    return hw


def check_sections(d: Any) -> None:
    """Refuse a hardware section of the wrong shape by name, before a reader iterates over it."""
    if not isinstance(d, Mapping):
        raise ValueError(f"hardware: expected a mapping, got {type(d).__name__}")
    for key, shape, words in (("system", Mapping, "a mapping"), ("package", Mapping, "a mapping"),
                              ("links", Mapping, "a mapping"), ("meta", Mapping, "a mapping"),
                              ("thermal", Mapping, "a mapping"),
                              ("compute", (list, tuple), "a list of named units"),
                              ("memory", (list, tuple), "a list of named levels")):
        if key not in d or (d[key] is None and key in ("links", "meta", "thermal")):
            continue
        if not isinstance(d[key], shape):
            raise ValueError(f"hardware.{key}: expected {words}, got {type(d[key]).__name__}")
    limit = (d.get("package") or {}).get("power_limit_w")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 < limit < math.inf):
        raise ValueError(f"hardware.package.power_limit_w: give a positive finite power in watts, got {limit!r}")
    for row in d.get("memory") or ():
        value = row.get("stream_efficiency") if isinstance(row, Mapping) else None
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1):
            raise ValueError(f"hardware.memory.{row.get('name')}.stream_efficiency: give a fraction of the peak "
                             f"bandwidth above 0 and at most 1, got {value!r}")


def check_option(spec: Any, path: str, numbers=()) -> Mapping:
    """An opt-in section as a mapping whose named numeric fields, where given, are finite (numeric text counts)."""
    if not isinstance(spec, Mapping):
        raise ValueError(f"{path}: expected a mapping, got {type(spec).__name__}")
    for key in numbers:
        if key not in spec:
            continue
        value = spec[key]
        try:
            finite = not isinstance(value, bool) and math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            finite = False
        if not finite:
            shown = value if isinstance(value, (str, float, bool, type(None))) else type(value).__name__
            raise ValueError(f"{path}.{key}: give a finite number, got {shown!r}")
    return spec


def _hardware_from_rates(d: Dict[str, Any], *, validate=True, assertions=None) -> HardwareSpec:
    """Build the common evaluator representation from normalized rates."""
    check_sections(d)
    if not d.get("name"):
        raise ValueError("hardware.name: required; name the hardware, or extend a preset (extends: <preset name>)")
    tech = d.get("tech", "")
    sysd = dict(d.get("system", {}))
    records = None
    if "network_levels" in sysd:
        from vlsr.network_levels import compile_declared_network

        d, sysd = compile_declared_network(d, sysd, assertions)
        records = d["meta"]["package_network"]["network_levels"]
    icd = dict(sysd.pop("interconnect", {}))
    if "bandwidth" in icd:
        raise ValueError("interconnect: `bandwidth` is ambiguous; give `link_bandwidth` (one link, one "
                         "direction) and `links_per_chip`")
    if "link_bandwidth" in icd and "link_bandwidth_bytes_per_s" in icd:
        raise ValueError("hardware.system.interconnect.link_bandwidth: give one bandwidth spelling")
    if "link_bandwidth" in icd:
        icd["link_bandwidth_bytes_per_s"] = parse_bandwidth(icd.pop("link_bandwidth"))
    if isinstance(icd.get("dims"), list):
        icd["dims"] = tuple(icd["dims"])
    compute = []
    for c in d["compute"]:
        c = dict(c)
        if "dataflows" in c:
            modes = c["dataflows"]
            label = f"compute.{c.get('name', len(compute))}.dataflows"
            if not isinstance(modes, (list, tuple)) or any(
                mode not in ("weight_stationary", "input_stationary", "output_stationary") for mode in modes
            ) or len(modes) != len(set(modes)):
                raise ValueError(f"{label} needs distinct declared stationary modes")
            if modes and (c.get("kind") != "systolic" or c.get("dataflow", "native") not in ("native", *modes)):
                raise ValueError(f"{label} needs a systolic unit and must include its fixed dataflow if stated")
            c["dataflows"] = tuple(modes)
        for key in ("shape", "executes", "concurrent_with"):
            if key in c:
                c[key] = tuple(c[key])
        if "vf_curve" in c:
            c["vf_curve"] = tuple(tuple(float(x) for x in pt) for pt in c["vf_curve"])
        compute.append(_build(ComputeUnit, c))
    package = d.get("package", {})
    meta = d.get("meta", {})
    if isinstance(package, Mapping) and "installed_cost" in package:
        from vlsr.rate_schema import validate_installed_cost

        meta = {**meta, "installed_cost": validate_installed_cost(package["installed_cost"])}
        package = {key: value for key, value in package.items() if key != "installed_cost"}
    hw = HardwareSpec(
        name=d["name"],
        compute=compute,
        memory=[_memory_from_dict(m) for m in d.get("memory", [])],
        links={k: _link_from_dict(k, v, tech) for k, v in (d.get("links") or {}).items()},
        package=_build(PackageSpec, package),
        thermal=_build(ThermalSpec, d.get("thermal", {})),
        system=_build(SystemSpec, {"interconnect": _build(Interconnect, icd), **sysd}),
        fusion=_fusion_from_dict(d.get("fusion") or {}),
        tech=tech,
        meta=meta,
    )
    if assertions:
        hw = assertions.compiled_links(hw)
    if validate:
        hw = hw.validate()
    if endpoint := hw.system.collective_hierarchy.get("endpoint"):
        from vlsr.network_levels import endpoint_storage

        endpoint_storage(hw, endpoint)
    if records is not None:
        from vlsr.network_levels import explain_levels

        explain_levels(hw, records)
    return hw


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """A YAML or JSON file: safe types only, unique keys, and no document that expands or nests without bound."""
    import yaml  # pyyaml
    from vlsr.config_json import load_json
    from vlsr.safe_yaml import load

    try:
        text = Path(path).read_text(encoding="utf-8")
        if not str(path).endswith(".json"):
            return load(text)
        return load_json(text)
    except RecursionError:
        raise ValueError(f"{path}: nested too deeply") from None
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        where = f"{path}:{mark.line + 1}:{mark.column + 1}" if mark is not None else str(path)
        raise ValueError(f"{where}: {getattr(error, 'problem', None) or 'invalid YAML'}") from error
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def load_mapping_file(path: Union[str, Path]) -> Dict[str, Any]:
    """``load_yaml`` of a file that must hold a mapping at the top level."""
    data = load_yaml(path)
    if not isinstance(data, dict):
        found = "an empty file" if data is None else f"a {type(data).__name__}"
        raise ValueError(f"{path}: expected a mapping at the top level, got {found}")
    return data


def load_hardware(path: Union[str, Path]) -> HardwareSpec:
    from vlsr.design import _hardware, _read_mapping

    path = Path(path).resolve()
    return hardware_from_dict(_hardware(_read_mapping(path, check_finite=False), path.parent, frozenset({path})))



def resolve_technology_path(data: dict, root: Path) -> dict:
    """Resolve a path at the declaration boundary before applying inheritance."""
    technology = data.get("tech")
    if isinstance(technology, str) and ("/" in technology or technology.endswith((".yaml", ".yml"))):
        data = {**data, "tech": str((root / technology).resolve())}
    return data

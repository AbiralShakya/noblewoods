"""Dual-Roofline Silicon-to-Tokens Bridge (Time + Energy).

Connects ECE 462 45nm interconnect physics (`TileConfig` + `LinkPoint` + weight bit statistics)
directly to operator-level execution of Dense-3B, Inkling-2-Mini, and Qwen4-35B-A3B.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Dict, Mapping, Iterable, List, Literal, Optional, Sequence, Tuple, Union
import warnings

from arch.tile import (
    ExternalMemoryTier,
    IsoMode,
    LayoutPattern,
    TileConfig,
    TopologyKind,
    build_iso_die_tile,
    build_tile,
    get_external_memory_spec,
    inkling_loop_cache_hit,
)
from silicon.analytical import (
    SignalingMode,
    eval_25d_interposer_analytical,
    eval_2d_wire_analytical,
    eval_3d_bond_analytical,
)
from silicon.tech_45nm import METAL_LAYERS_45NM, Tech45nm
from workloads.models import (
    _expected_unique_experts,
    ArchKind,
    ModelSummary,
    OperatorWorkload,
    build_dense_baseline,
    build_inkling_2_mini,
    build_qwen4_35b_a3b,
)
from workloads.weight_stats import BusActivityStats, PrecisionKind, measure_bus_activity


@lru_cache(maxsize=16)
def _cached_bus_activity(precision: PrecisionKind, use_bus_invert: bool) -> BusActivityStats:
    """Deterministic cache over fixed-seed bit-switching statistics."""
    return measure_bus_activity(precision, use_bus_invert=use_bus_invert)

CollectiveFabric = Literal[
    "on_die_3d_hb",
    "on_die_2d_noc",
    "pkg_25d_interposer",
    "off_pkg_serdes",
]
PPSchedule = Literal["naive_1f1b_unrolled", "loop_pp"]


@dataclass(frozen=True)
class CollectiveConfig:
    """Multi-tile / multi-chiplet parallelism, fabric topology, and pipeline schedule."""

    n_tiles: int = 1
    tp_degree: int = 1
    ep_degree: int = 1
    pp_degree: int = 1
    fabric: CollectiveFabric = "on_die_3d_hb"
    pp_schedule: PPSchedule = "loop_pp"
    n_microbatches: int = 8


ClusterConfig = CollectiveConfig


@dataclass(frozen=True)
class FabricLinkSpec:
    """Physical energy, bandwidth, and hop latency for an inter-tile collective fabric."""

    fabric: CollectiveFabric
    e_bit_fabric_pj: float
    bw_tbps_fabric: float
    latency_per_hop_ns: float


def eval_collective_fabric(
    tile: TileConfig,
    fabric: CollectiveFabric,
    tech: Tech45nm = Tech45nm(),
) -> FabricLinkSpec:
    """Derive inter-tile collective fabric physics directly from 45nm silicon analytical models."""
    tile_side_um = math.sqrt(max(tile.footprint_mm2, 1.0)) * 1000.0
    v_scale = (tile.vdd_link / tech.vdd_nom) ** 2

    if fabric == "on_die_3d_hb":
        pitch = min(tile.bond_pitch_nom_um, 4.0)
        lp_hb = eval_3d_bond_analytical(
            pitch_um=pitch, vdd=tile.vdd_link, signaling="full_swing", tech=tech
        )
        lp_stub = eval_2d_wire_analytical(
            length_um=250.0, vdd=tile.vdd_link, layer_name="M8", signaling="full_swing", tech=tech
        )
        e_bit_pj = lp_hb.e_total_pj + lp_stub.e_total_pj + 0.02 * v_scale
        p_eff = max(pitch, math.sqrt(lp_hb.io_area_um2))
        n_lanes = max(256, (int((tile.logic_area_mm2 * 1e6 * 0.06) / (p_eff ** 2)) // 64) * 64)
        eff_rate = min(lp_hb.max_rate_gbps, tile.f_core_ghz)
        bw_tbps = (n_lanes * eff_rate) / 8000.0
        lat_ns = (lp_hb.delay_ps + lp_stub.delay_ps) * 1e-3 + 0.6
        return FabricLinkSpec(
            fabric=fabric,
            e_bit_fabric_pj=e_bit_pj,
            bw_tbps_fabric=bw_tbps,
            latency_per_hop_ns=lat_ns,
        )

    if fabric == "on_die_2d_noc":
        hop_len_um = 0.65 * tile_side_um
        lp_2d = eval_2d_wire_analytical(
            length_um=hop_len_um, vdd=tile.vdd_link, layer_name="M8", signaling="full_swing", tech=tech
        )
        e_bit_pj = lp_2d.e_total_pj + 0.12 * v_scale
        wire_pitch = METAL_LAYERS_45NM["M8"].pitch_um
        n_lanes = max(128, (int((tile_side_um * 0.30 * 2.0) / wire_pitch) // 64) * 64)
        eff_rate = min(lp_2d.max_rate_gbps, tile.f_core_ghz)
        bw_tbps = (n_lanes * eff_rate) / 8000.0
        lat_ns = lp_2d.delay_ps * 1e-3 + 1.5
        return FabricLinkSpec(
            fabric=fabric,
            e_bit_fabric_pj=e_bit_pj,
            bw_tbps_fabric=bw_tbps,
            latency_per_hop_ns=lat_ns,
        )

    if fabric == "pkg_25d_interposer":
        vdd_io = max(tile.vdd_link, 0.75)
        v_io_scale = (vdd_io / tech.vdd_nom) ** 2
        lp_int = eval_25d_interposer_analytical(length_um=3500.0, vdd=vdd_io, tech=tech)
        lp_shore = eval_2d_wire_analytical(
            length_um=0.35 * tile_side_um, vdd=vdd_io, layer_name="M8", signaling="full_swing", tech=tech
        )
        e_bit_pj = lp_int.e_total_pj + lp_shore.e_total_pj + 0.35 * v_io_scale
        shore_bumps = (tile_side_um * 1200.0 / (tech.interposer_bump_pitch_um ** 2)) * 0.50
        rdl_tracks = (tile_side_um * 2.0 * 0.50) / tech.interposer_pitch_um
        n_lanes = max(128, (int(min(shore_bumps, rdl_tracks)) // 64) * 64)
        eff_rate = min(lp_int.max_rate_gbps, tile.f_core_ghz * 2.0)
        bw_tbps = (n_lanes * eff_rate) / 8000.0
        lat_ns = (lp_int.delay_ps + lp_shore.delay_ps) * 1e-3 + 3.5
        return FabricLinkSpec(
            fabric=fabric,
            e_bit_fabric_pj=e_bit_pj,
            bw_tbps_fabric=bw_tbps,
            latency_per_hop_ns=lat_ns,
        )

    if fabric == "off_pkg_serdes":
        return FabricLinkSpec(
            fabric=fabric,
            e_bit_fabric_pj=4.0,
            bw_tbps_fabric=0.2,
            latency_per_hop_ns=50.0,
        )

    raise ValueError(f"Unknown collective fabric: {fabric}")


@dataclass(frozen=True)
class EvalResult:
    """End-to-end latency, throughput, and energy breakdown for one (model, tile, B, S) run."""

    model_name: str
    topology: str
    signaling: str
    batch_size: int
    seq_len: int
    sram_mb: float
    bond_pitch_um: float
    vdd_link: float
    bandwidth_tbps: float
    peak_tops_fp8: float
    latency_ms_per_step: float
    tokens_per_sec: float
    energy_mj_per_step: float
    tokens_per_joule: float

    # Component energy breakdown (mJ per step across the batch)
    e_mac_mj: float
    e_sram_array_mj: float
    e_redist_mj: float
    e_link_wire_or_bond_mj: float
    e_link_drv_rx_mj: float
    e_link_leak_mj: float

    # Operator category energy breakdown (mJ per step)
    e_by_category_mj: Dict[str, float]
    t_math_ms: float
    t_wire_ms: float
    e_ext_mem_mj: float = 0.0
    e_collective_mj: float = 0.0
    t_ext_mem_ms: float = 0.0
    t_collective_ms: float = 0.0
    memory_tier: str = "none_on_die"
    power_watts: float = 0.0
    power_density_w_mm2: float = 0.0
    sram_capacity_exceeded: bool = False

    @property
    def e_total_move_mj(self) -> float:
        return (
            self.e_sram_array_mj
            + self.e_redist_mj
            + self.e_link_wire_or_bond_mj
            + self.e_link_drv_rx_mj
            + self.e_link_leak_mj
            + self.e_ext_mem_mj
            + self.e_collective_mj
        )

    @property
    def wire_fraction_of_energy(self) -> float:
        return self.e_total_move_mj / max(self.energy_mj_per_step, 1e-12)

    @property
    def is_time_wire_bound(self) -> bool:
        return max(self.t_wire_ms, self.t_ext_mem_ms) + self.t_collective_ms > self.t_math_ms

    @property
    def is_energy_wire_bound(self) -> bool:
        return self.e_total_move_mj > self.e_mac_mj


def _evaluate_model_core(
    model: ModelSummary,
    tile: TileConfig,
    batch_size: int,
    seq_len: int,
    use_bus_invert: bool = False,
    n_tiles_scale: int = 1,
    memory_tier: ExternalMemoryTier = "none_on_die",
    loop_working_set_mb: Optional[float] = None,
    unroll_loop_factor: float = 1.0,
    bus_stats: Optional[Mapping[str, BusActivityStats]] = None,
) -> EvalResult:
    """Internal evaluator supporting tiered external memory and optional loop-unroll penalty."""
    effective_tier: ExternalMemoryTier = (
        memory_tier if memory_tier != "none_on_die" else tile.external_memory
    )
    effective_tokens = model.tokens_per_step if model.tokens_per_step > 0 else batch_size

    stats_cache: Dict[str, BusActivityStats] = {}
    for prec in ("nvfp4", "mxfp8", "int8", "bf16"):
        stats_cache[prec] = _cached_bus_activity(prec, use_bus_invert)  # type: ignore[arg-type]
    if bus_stats:
        # Measured (e.g. real-checkpoint) statistics replace the synthetic defaults per precision
        stats_cache.update(bus_stats)

    agg_bw_bytes_per_s = tile.bandwidth_tbps * 1e12 * n_tiles_scale
    agg_ops_fp8 = tile.peak_tops_fp8 * 1e12 * n_tiles_scale
    agg_ops_fp4 = tile.peak_tops_fp4 * 1e12 * n_tiles_scale

    ext_spec = get_external_memory_spec(effective_tier)
    agg_ext_bw_bytes_per_s = ext_spec.bandwidth_tbps * 1e12 * n_tiles_scale
    eff_sram_mb = tile.sram_mb * n_tiles_scale
    eff_sram_bytes = eff_sram_mb * 1024.0 * 1024.0

    # Precompute workload residency pools for honest SRAM vs. external memory tier assignment
    deltanet_footprints = [
        (op.state_footprint_bytes if op.state_footprint_bytes > 0.0 else op.state_bytes * 0.5)
        for op in model.operators
        if "deltanet_state" in op.name
    ]
    max_deltanet_layer_bytes = max(deltanet_footprints) if deltanet_footprints else 0.0
    total_deltanet_bytes = sum(deltanet_footprints)
    deltanet_fits_sram = (
        tile.sram_mb >= 4.0 and max_deltanet_layer_bytes <= eff_sram_bytes
    )
    reserved_sram_bytes = min(eff_sram_bytes, max_deltanet_layer_bytes) if deltanet_fits_sram else 0.0
    rem_sram_bytes = max(0.0, eff_sram_bytes - reserved_sram_bytes)

    first_visit_weight_bytes = sum(
        op.full_weight_bytes for op in model.operators if not op.is_loop_revisit
    )
    kv_or_ckpt_footprint = sum(
        (op.state_footprint_bytes if op.state_footprint_bytes > 0.0 else op.state_bytes)
        for op in model.operators
        if op.category not in ("ngram_lookup", "optimizer_update")
        and "deltanet_state" not in op.name
    )
    persistent_pool_bytes = first_visit_weight_bytes + kv_or_ckpt_footprint
    persistent_fit_frac = min(1.0, rem_sram_bytes / max(persistent_pool_bytes, 1.0))
    total_model_footprint_bytes = persistent_pool_bytes + total_deltanet_bytes
    sram_exceeded = effective_tier == "none_on_die" and total_model_footprint_bytes > eff_sram_bytes
    if sram_exceeded:
        warnings.warn(
            f"{model.name} working/weight footprint ({total_model_footprint_bytes / 1e9:.2f} GB) exceeds "
            f"on-die SRAM ({eff_sram_mb:.1f} MB) with external_memory='none_on_die'; "
            "pass an external memory_tier (e.g., 'dram_3d_stacked' or 'hbm_25d_interposer') for realistic spill.",
            RuntimeWarning,
            stacklevel=3,
        )

    n_revisit_passes = max(
        1,
        len({op.name.split("_p")[1].split("_")[0] for op in model.operators if op.is_loop_revisit and "_p" in op.name}),
    )
    looped_attn_mb = sum(
        op.full_weight_bytes
        for op in model.operators
        if op.is_loop_revisit and op.category in ("attn_proj", "moe_router")
    ) / (float(n_revisit_passes) * 1024.0 * 1024.0)
    looped_moe_mb = sum(
        op.full_weight_bytes
        for op in model.operators
        if op.is_loop_revisit and op.category == "moe_ffn"
    ) / (float(n_revisit_passes) * 1024.0 * 1024.0)

    total_t_ms = 0.0
    total_t_math_ms = 0.0
    total_t_wire_ms = 0.0
    total_t_ext_mem_ms = 0.0

    e_mac = 0.0
    e_sram = 0.0
    e_redist = 0.0
    e_wire_bond = 0.0
    e_drv_rx = 0.0
    e_leak = 0.0
    e_ext_mem = 0.0
    cat_energy: Dict[str, float] = {}

    for op in model.operators:
        st = stats_cache[op.precision]
        # Scale base LinkPoint energy (which was computed at alpha_01=0.25, Miller=1.0)
        # by exact precision bit-activity and 1D vs 2D spatial neighbor coupling!
        miller = st.miller_1d_bus if tile.topology == "2d_planar" else st.miller_2d_bond_grid
        alpha_scale = st.alpha_01 / 0.25
        # Coupling accounts for ~45% of wire/bond cap; scale that portion by Miller
        coup_scale = 0.55 + 0.45 * miller
        dyn_scale = alpha_scale * coup_scale

        if effective_tier == "none_on_die":
            if unroll_loop_factor > 1.0 and op.is_loop_revisit:
                # Naive 1F1B unrolling duplicates looped weights across stages, losing SRAM loop reuse
                bytes_moved = op.full_weight_bytes + op.state_bytes + op.act_bytes
            else:
                bytes_moved = op.total_bytes
            ext_bytes = 0.0
        else:
            # Tiered physical SRAM vs. external memory spill assignment
            if op.is_loop_revisit:
                if loop_working_set_mb is not None:
                    ws_mb = loop_working_set_mb
                elif op.category in ("attn_proj", "moe_router"):
                    ws_mb = max(12.0, looped_attn_mb)
                else:
                    ws_mb = max(12.0, looped_attn_mb + looped_moe_mb)
                hit_frac = inkling_loop_cache_hit(eff_sram_mb / unroll_loop_factor, ws_mb)
                ext_weight_bytes = op.full_weight_bytes * (1.0 - hit_frac)
            else:
                ext_weight_bytes = op.full_weight_bytes * (1.0 - persistent_fit_frac)

            if "deltanet_state" in op.name:
                if deltanet_fits_sram:
                    ext_state_bytes = 0.0
                else:
                    dn_fit = min(1.0, eff_sram_bytes / max(total_deltanet_bytes, 1.0))
                    ext_state_bytes = op.state_bytes * (1.0 - dn_fit)
            elif op.category == "ngram_lookup":
                # The op's own resident table size; 20.5 GB (Qwen4 Engram) only when none was given
                ngram_fp = op.state_footprint_bytes if op.state_footprint_bytes > 0.0 else 20.5e9
                ng_fit = min(1.0, rem_sram_bytes / ngram_fp)
                ext_state_bytes = op.state_bytes * (1.0 - ng_fit)
            elif op.category == "optimizer_update":
                opt_fp = op.state_footprint_bytes if op.state_footprint_bytes > 0.0 else op.state_bytes
                opt_fit = min(1.0, eff_sram_bytes / max(opt_fp, 1.0))
                ext_state_bytes = op.state_bytes * (1.0 - opt_fit)
            else:
                ext_state_bytes = op.state_bytes * (1.0 - persistent_fit_frac)

            # Intra-layer activation vectors stream through tiled on-die SRAM buffers;
            # persistent cross-layer activations are accounted in state_bytes (checkpoints).
            ext_act_bytes = 0.0
            ext_bytes = ext_weight_bytes + ext_state_bytes + ext_act_bytes
            bytes_moved = op.full_weight_bytes + op.state_bytes + op.act_bytes

        bits_moved = bytes_moved * 8.0
        ext_bits = ext_bytes * 8.0

        peak_ops = agg_ops_fp4 if op.precision == "nvfp4" else agg_ops_fp8
        t_math_s = (2.0 * op.macs) / peak_ops
        t_wire_s = bytes_moved / agg_bw_bytes_per_s
        t_ext_s = (ext_bytes / agg_ext_bw_bytes_per_s) if (ext_bytes > 0.0 and agg_ext_bw_bytes_per_s > 0.0) else 0.0
        t_op_s = max(t_math_s, t_wire_s, t_ext_s)

        total_t_math_ms += t_math_s * 1e3
        total_t_wire_ms += t_wire_s * 1e3
        total_t_ext_mem_ms += t_ext_s * 1e3
        total_t_ms += t_op_s * 1e3

        op_e_mac = (op.macs * (tile.e_mac_fp4_pj if op.precision == "nvfp4" else tile.e_mac_fp8_pj)) * 1e-9
        op_e_sram = (bits_moved * tile.e_sram_array_pj_per_bit * alpha_scale) * 1e-9
        op_e_redist = (bits_moved * tile.e_redist_pj_per_bit * alpha_scale) * 1e-9
        op_e_wb = (bits_moved * tile.link_point.e_wire_or_bond_pj * dyn_scale) * 1e-9
        op_e_drx = (bits_moved * tile.link_point.e_drv_rx_pj * alpha_scale) * 1e-9
        op_e_leak = (bits_moved * tile.link_point.e_leak_pj) * 1e-9
        op_e_ext = (
            ext_bits * (ext_spec.e_io_pj_per_bit * alpha_scale + ext_spec.e_array_pj_per_bit)
        ) * 1e-9

        e_mac += op_e_mac
        e_sram += op_e_sram
        e_redist += op_e_redist
        e_wire_bond += op_e_wb
        e_drv_rx += op_e_drx
        e_leak += op_e_leak
        e_ext_mem += op_e_ext

        op_tot = op_e_mac + op_e_sram + op_e_redist + op_e_wb + op_e_drx + op_e_leak + op_e_ext
        cat_energy[op.category] = cat_energy.get(op.category, 0.0) + op_tot

    e_tot_mj = e_mac + e_sram + e_redist + e_wire_bond + e_drv_rx + e_leak + e_ext_mem
    tokens_per_s = effective_tokens / max(total_t_ms * 1e-3, 1e-12)
    tokens_per_j = effective_tokens / max(e_tot_mj * 1e-3, 1e-12)
    power_watts = (e_tot_mj * 1e-3) / max(total_t_ms * 1e-3, 1e-12)
    power_density_w_mm2 = (power_watts / max(1, n_tiles_scale)) / max(tile.footprint_mm2, 1e-6)

    return EvalResult(
        model_name=model.name,
        topology=tile.topology,
        signaling=tile.signaling,
        batch_size=batch_size,
        seq_len=seq_len,
        sram_mb=tile.sram_mb,
        bond_pitch_um=tile.bond_pitch_eff_um,
        vdd_link=tile.vdd_link,
        bandwidth_tbps=tile.bandwidth_tbps * n_tiles_scale,
        peak_tops_fp8=tile.peak_tops_fp8 * n_tiles_scale,
        latency_ms_per_step=total_t_ms,
        tokens_per_sec=tokens_per_s,
        energy_mj_per_step=e_tot_mj,
        tokens_per_joule=tokens_per_j,
        e_mac_mj=e_mac,
        e_sram_array_mj=e_sram,
        e_redist_mj=e_redist,
        e_link_wire_or_bond_mj=e_wire_bond,
        e_link_drv_rx_mj=e_drv_rx,
        e_link_leak_mj=e_leak,
        e_by_category_mj=cat_energy,
        t_math_ms=total_t_math_ms,
        t_wire_ms=total_t_wire_ms,
        e_ext_mem_mj=e_ext_mem,
        e_collective_mj=0.0,
        t_ext_mem_ms=total_t_ext_mem_ms,
        t_collective_ms=0.0,
        memory_tier=effective_tier,
        power_watts=power_watts,
        power_density_w_mm2=power_density_w_mm2,
        sram_capacity_exceeded=sram_exceeded,
    )


def evaluate_model_on_tile(
    model: ModelSummary,
    tile: TileConfig,
    batch_size: int,
    seq_len: int,
    use_bus_invert: bool = False,
    n_tiles_scale: int = 1,
    memory_tier: ExternalMemoryTier = "none_on_die",
    loop_working_set_mb: Optional[float] = None,
    bus_stats: Optional[Mapping[str, BusActivityStats]] = None,
) -> EvalResult:
    """Evaluate a complete model forward/training step on a 45nm tile/cluster.

    `bus_stats` maps a precision ("nvfp4", "mxfp8", "int8", "bf16") to measured BusActivityStats
    (e.g. from `weight_stats.measure_checkpoint_bus_activity`); unlisted precisions keep the
    synthetic Gaussian defaults.

    Note: `n_tiles_scale` scales aggregate compute, SRAM capacity & bandwidth uniformly across K
    identical tiles. When `memory_tier == "none_on_die"`, behaves identically to legacy on-die mode;
    otherwise, working sets/weights/Engram/optimizer state exceeding on-die SRAM spill to `memory_tier`.
    """
    return _evaluate_model_core(
        model=model,
        tile=tile,
        batch_size=batch_size,
        seq_len=seq_len,
        use_bus_invert=use_bus_invert,
        n_tiles_scale=n_tiles_scale,
        memory_tier=memory_tier,
        loop_working_set_mb=loop_working_set_mb,
        unroll_loop_factor=1.0,
        bus_stats=bus_stats,
    )


def evaluate_cluster_collective_step(
    model: ModelSummary,
    tile: TileConfig,
    collective_cfg: CollectiveConfig,
    batch_size: Optional[int] = None,
    seq_len: Optional[int] = None,
    use_bus_invert: bool = False,
    memory_tier: ExternalMemoryTier = "none_on_die",
    loop_working_set_mb: Optional[float] = None,
    comm_overlap_eff: float = 0.0,
) -> EvalResult:
    """Evaluate a multi-tile / multi-chiplet step with TP All-Reduce, MoE All-to-All, and PP/Loop-PP."""
    eff_batch = batch_size if batch_size is not None else model.batch_size
    eff_seq = seq_len if seq_len is not None else model.seq_len
    eff_tokens = model.tokens_per_step if model.tokens_per_step > 0 else eff_batch

    tp = max(1, collective_cfg.tp_degree)
    ep = max(1, collective_cfg.ep_degree)
    pp = max(1, collective_cfg.pp_degree)
    effective_n_tiles = max(collective_cfg.n_tiles, tp * ep * pp)

    if collective_cfg.n_tiles == 1 and tp == 1 and ep == 1 and pp == 1:
        return evaluate_model_on_tile(
            model=model,
            tile=tile,
            batch_size=eff_batch,
            seq_len=eff_seq,
            use_bus_invert=use_bus_invert,
            n_tiles_scale=1,
            memory_tier=memory_tier,
            loop_working_set_mb=loop_working_set_mb,
        )

    has_looped_core = any(op.is_loop_revisit for op in model.operators)
    unroll_factor = (
        3.0
        if (pp > 1 and has_looped_core and collective_cfg.pp_schedule == "naive_1f1b_unrolled")
        else 1.0
    )

    base_res = _evaluate_model_core(
        model=model,
        tile=tile,
        batch_size=eff_batch,
        seq_len=eff_seq,
        use_bus_invert=use_bus_invert,
        n_tiles_scale=effective_n_tiles,
        memory_tier=memory_tier,
        loop_working_set_mb=loop_working_set_mb,
        unroll_loop_factor=unroll_factor,
    )

    fabric_spec = eval_collective_fabric(tile, collective_cfg.fabric)
    bw_fabric_bps = fabric_spec.bw_tbps_fabric * 1e12
    hop_lat_s = fabric_spec.latency_per_hop_ns * 1e-9
    e_bit_pj = fabric_spec.e_bit_fabric_pj

    d_model = model.d_model if model.d_model > 0 else 2048
    top_k = model.top_k if model.top_k > 0 else 8
    bwd_mult = 2.0 if model.is_training else 1.0
    hidden_tensor_bytes = float(eff_tokens) * float(d_model) * 2.0

    # 1. TP All-Reduce: 2 * (tp - 1) / tp * act_bytes on O-proj / DeltaNet output & FFN Down-proj
    e_tp_mj = 0.0
    t_tp_ms = 0.0
    if tp > 1:
        n_tp_collectives = sum(
            1 for op in model.operators if op.category in ("attn_proj", "dense_ffn", "moe_ffn")
        )
        per_rank_bytes = 2.0 * (tp - 1) / float(tp) * (hidden_tensor_bytes / float(ep)) * bwd_mult
        # Total cluster bytes = tp * ep * per_rank_bytes = 2 * (tp - 1) * hidden_tensor_bytes * bwd_mult
        cluster_tp_bytes = float(n_tp_collectives) * 2.0 * (tp - 1) * hidden_tensor_bytes * bwd_mult
        e_tp_mj = (cluster_tp_bytes * 8.0 * e_bit_pj) * 1e-9
        stages_per_rank = float(n_tp_collectives) / float(pp)
        n_mb_sync = max(1, collective_cfg.n_microbatches) if pp > 1 else 1
        t_tp_s = stages_per_rank * (per_rank_bytes / bw_fabric_bps + 2.0 * (tp - 1) * hop_lat_s * n_mb_sync)
        t_tp_ms = t_tp_s * 1e3

    # 2. MoE All-to-All: 2 * (ep - 1) / ep * active_token_act_bytes at dispatch + combine
    e_ep_mj = 0.0
    t_ep_ms = 0.0
    if ep > 1:
        n_moe_layers = sum(1 for op in model.operators if op.category == "moe_ffn")
        if n_moe_layers > 0:
            active_token_act_bytes = float(eff_tokens) * float(top_k) * float(d_model) * 2.0
            avg_hops = 1.0 if collective_cfg.fabric == "on_die_3d_hb" else max(1.0, 0.5 * math.sqrt(ep))
            cluster_ep_bytes = (
                float(n_moe_layers)
                * 2.0
                * (ep - 1)
                / float(ep)
                * active_token_act_bytes
                * bwd_mult
                * avg_hops
            )
            e_ep_mj = (cluster_ep_bytes * 8.0 * e_bit_pj) * 1e-9
            per_tile_ep_bytes = (
                (float(n_moe_layers) / float(pp))
                * (2.0 * (ep - 1) / float(ep) * (active_token_act_bytes / float(ep * tp)) * bwd_mult * avg_hops)
            )
            t_ep_s = per_tile_ep_bytes / bw_fabric_bps + (float(n_moe_layers) / float(pp)) * (ep - 1) * hop_lat_s
            t_ep_ms = t_ep_s * 1e3

    # 3. PP / Loop-PP cyclic back-edges & pipeline bubble
    e_pp_mj = 0.0
    t_pp_ms = 0.0
    t_bubble_ms = 0.0
    if pp > 1:
        n_mb = max(1, collective_cfg.n_microbatches)
        if has_looped_core:
            if collective_cfg.pp_schedule == "loop_pp":
                # Cyclic activation back-edges across 3 loop passes + prologue/epilogue boundaries
                n_pp_sends = (pp - 1) + (3 * pp - 1)
                bubble_frac = (pp - 1.0) / float(n_mb + pp - 1.0)
            else:
                # Naive 1F1B unrolled: linear stage boundaries + 3x drain bubble across unrolled blocks
                n_pp_sends = 3 * (pp - 1) + (pp - 1)
                bubble_frac = (3.0 * (pp - 1.0)) / float(n_mb + 3.0 * (pp - 1.0))
        else:
            n_pp_sends = pp - 1
            bubble_frac = (pp - 1.0) / float(n_mb + pp - 1.0)

        cluster_pp_bytes = float(n_pp_sends) * hidden_tensor_bytes * bwd_mult
        e_pp_mj = (cluster_pp_bytes * 8.0 * e_bit_pj) * 1e-9
        per_tile_pp_bytes = float(n_pp_sends) * (hidden_tensor_bytes / float(ep * tp)) * bwd_mult
        t_pp_ms = (per_tile_pp_bytes / bw_fabric_bps + float(n_pp_sends) * hop_lat_s) * 1e3
        t_bubble_ms = base_res.latency_ms_per_step * (bubble_frac / max(1.0 - bubble_frac, 0.1))

    # 4. Optional DP gradient All-Reduce during training if n_tiles > tp * ep * pp
    e_dp_mj = 0.0
    t_dp_ms = 0.0
    dp = max(1, effective_n_tiles // (tp * ep * pp))
    if model.is_training and dp > 1:
        grad_bytes = model.physical_params_b * 1e9 * 2.0
        shard_grad_bytes = grad_bytes / float(tp * ep * pp)
        cluster_dp_bytes = 2.0 * (dp - 1) / float(dp) * grad_bytes
        e_dp_mj = (cluster_dp_bytes * 8.0 * e_bit_pj) * 1e-9
        t_dp_ms = ((2.0 * (dp - 1) / float(dp) * shard_grad_bytes) / bw_fabric_bps + 2.0 * (dp - 1) * hop_lat_s) * 1e3

    e_coll_mj = e_tp_mj + e_ep_mj + e_pp_mj + e_dp_mj
    t_net_coll_ms = t_tp_ms + t_ep_ms + t_pp_ms + t_dp_ms
    if comm_overlap_eff > 0.0:
        overlap = min(1.0, max(0.0, comm_overlap_eff))
        t_net_exposed_ms = max(0.0, t_net_coll_ms - overlap * base_res.t_math_ms)
        t_coll_ms = t_net_exposed_ms + t_bubble_ms
    else:
        t_coll_ms = t_net_coll_ms + t_bubble_ms

    tot_energy_mj = base_res.energy_mj_per_step + e_coll_mj
    tot_latency_ms = base_res.latency_ms_per_step + t_coll_ms
    cat_energy = dict(base_res.e_by_category_mj)
    cat_energy["collective"] = cat_energy.get("collective", 0.0) + e_coll_mj
    power_watts = (tot_energy_mj * 1e-3) / max(tot_latency_ms * 1e-3, 1e-12)
    power_density_w_mm2 = (power_watts / max(1, effective_n_tiles)) / max(tile.footprint_mm2, 1e-6)

    return EvalResult(
        model_name=base_res.model_name,
        topology=base_res.topology,
        signaling=base_res.signaling,
        batch_size=base_res.batch_size,
        seq_len=base_res.seq_len,
        sram_mb=base_res.sram_mb,
        bond_pitch_um=base_res.bond_pitch_um,
        vdd_link=base_res.vdd_link,
        bandwidth_tbps=base_res.bandwidth_tbps,
        peak_tops_fp8=base_res.peak_tops_fp8,
        latency_ms_per_step=tot_latency_ms,
        tokens_per_sec=eff_tokens / max(tot_latency_ms * 1e-3, 1e-12),
        energy_mj_per_step=tot_energy_mj,
        tokens_per_joule=eff_tokens / max(tot_energy_mj * 1e-3, 1e-12),
        e_mac_mj=base_res.e_mac_mj,
        e_sram_array_mj=base_res.e_sram_array_mj,
        e_redist_mj=base_res.e_redist_mj,
        e_link_wire_or_bond_mj=base_res.e_link_wire_or_bond_mj,
        e_link_drv_rx_mj=base_res.e_link_drv_rx_mj,
        e_link_leak_mj=base_res.e_link_leak_mj,
        e_by_category_mj=cat_energy,
        t_math_ms=base_res.t_math_ms,
        t_wire_ms=base_res.t_wire_ms,
        e_ext_mem_mj=base_res.e_ext_mem_mj,
        e_collective_mj=e_coll_mj,
        t_ext_mem_ms=base_res.t_ext_mem_ms,
        t_collective_ms=t_coll_ms,
        memory_tier=base_res.memory_tier,
        power_watts=power_watts,
        power_density_w_mm2=power_density_w_mm2,
    )


def find_dual_ridge_points(
    model_builder,
    tile: TileConfig,
    seq_len: int = 4096,
    batch_grid: Sequence[int] = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024),
    memory_tier: ExternalMemoryTier = "none_on_die",
    n_tiles_scale: int = 1,
) -> Tuple[Optional[int], Optional[int]]:
    """Find empirical B_crit^time and B_crit^energy across a batch-size sweep."""
    b_time: Optional[int] = None
    b_energy: Optional[int] = None
    for b in batch_grid:
        m = model_builder(batch_size=b, seq_len=seq_len)
        res = evaluate_model_on_tile(
            m, tile, batch_size=b, seq_len=seq_len, n_tiles_scale=n_tiles_scale, memory_tier=memory_tier
        )
        if b_time is None and not res.is_time_wire_bound:
            b_time = b
        if b_energy is None and not res.is_energy_wire_bound:
            b_energy = b
        if b_time is not None and b_energy is not None:
            break
    return b_time, b_energy


def optimize_vdd_link(
    model_builder,
    topology: Literal["2d_planar", "3d_hybrid"],
    batch_size: int,
    seq_len: int = 4096,
    sram_mb: float = 8.0,
    bond_pitch_um: float = 4.0,
    vdd_grid: Sequence[float] = (0.55, 0.65, 0.75, 0.85, 1.0),
    signaling_modes: Sequence[SignalingMode] = ("full_swing", "low_swing_sa"),
    iso_mode: IsoMode = "iso_capacity",
    footprint_budget_mm2: Optional[float] = None,
    memory_tier: ExternalMemoryTier = "none_on_die",
) -> EvalResult:
    """Sweep Vdd_link and signaling mode to maximize Tokens/J at >=92% peak throughput."""
    m = model_builder(batch_size=batch_size, seq_len=seq_len)
    candidates: List[EvalResult] = []
    for sig in signaling_modes:
        for v in vdd_grid:
            tile = build_tile(
                topology=topology,
                sram_mb=sram_mb,
                vdd_link=v,
                bond_pitch_um=bond_pitch_um,
                signaling=sig,
                iso_mode=iso_mode,
                footprint_budget_mm2=footprint_budget_mm2,
            )
            candidates.append(
                evaluate_model_on_tile(
                    m, tile, batch_size=batch_size, seq_len=seq_len, memory_tier=memory_tier
                )
            )

    max_tps = max(c.tokens_per_sec for c in candidates)
    feasible = [c for c in candidates if c.tokens_per_sec >= 0.92 * max_tps]
    return max(feasible, key=lambda c: c.tokens_per_joule)


def _strict_pareto_2d(points: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract strict 2D Pareto frontier maximizing (tokens_per_sec, tokens_per_joule)."""
    if not points:
        return []
    ordered = sorted(
        points,
        key=lambda p: (-p["tokens_per_sec"], -p["tokens_per_joule"], p["power_density_w_mm2"]),
    )
    frontier: List[Dict[str, Any]] = []
    best_tok_j = -1.0
    for pt in ordered:
        if pt["tokens_per_joule"] > best_tok_j:
            frontier.append(pt)
            best_tok_j = pt["tokens_per_joule"]
    frontier.reverse()
    return frontier


def _scale_custom_model_for_batch(base: ModelSummary, batch_size: int, seq_len: int) -> ModelSummary:
    """Scale a custom ModelSummary's per-token compute/state/activation traffic to target batch_size."""
    base_b = max(1, base.batch_size)
    if batch_size == base_b and seq_len == base.seq_len:
        return base
    ratio = float(batch_size) / float(base_b)
    # MoE expert weights: the number of DISTINCT experts loaded grows with batch (coupon collector)
    moe_ratio = 1.0
    if base.num_experts > 0 and base.top_k > 0:
        moe_ratio = _expected_unique_experts(base.num_experts, base.top_k, batch_size) / _expected_unique_experts(
            base.num_experts, base.top_k, base_b
        )

    def _w(op: OperatorWorkload, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        return v * moe_ratio if op.category == "moe_ffn" else v

    scaled_ops = [
        OperatorWorkload(
            name=op.name,
            category=op.category,
            macs=op.macs * ratio,
            weight_bytes=_w(op, op.weight_bytes),
            state_bytes=op.state_bytes * ratio,
            act_bytes=op.act_bytes * ratio,
            precision=op.precision,
            is_loop_revisit=op.is_loop_revisit,
            raw_weight_bytes=_w(op, op.raw_weight_bytes),
            state_footprint_bytes=op.state_footprint_bytes * ratio,
        )
        for op in base.operators
    ]
    return ModelSummary(
        name=base.name,
        physical_params_b=base.physical_params_b,
        active_params_per_visit_b=base.active_params_per_visit_b,
        logical_passes=base.logical_passes,
        operators=scaled_ops,
        d_model=base.d_model,
        top_k=base.top_k,
        batch_size=batch_size,
        seq_len=seq_len,
        tokens_per_step=int(round(base.tokens_per_step * ratio)) if base.tokens_per_step > 0 else 0,
        is_training=base.is_training,
        optimizer=base.optimizer,
        num_experts=base.num_experts,
    )


def solve_pareto_accelerators(
    arch: Union[ArchKind, str],
    memory_tier: ExternalMemoryTier = "dram_3d_stacked",
    max_power_density_w_mm2: float = 0.85,
    max_tpot_ms: float = 15.0,
    seq_len: int = 4096,
    footprint_budget_mm2: Optional[float] = 100.0,
    custom_model: Optional[ModelSummary] = None,
) -> Dict[str, Any]:
    """Sweep packaging, DVFS, bond pitch, area split, and batch size under thermal & TPOT SLA caps.

    Evaluates 2D clustered checkerboard, 2.5D silicon interposer, and 3D F2F hybrid bonding across
    `vdd_core`, `vdd_link`, `bond_pitch_um` (for 3D), `logic_fraction_phi`, and `batch_size`.
    Returns all points, thermal/SLA feasibility breakdowns, best-per-topology side-by-side winners,
    and the strict 2D Pareto frontier maximizing (tokens_per_sec, tokens_per_joule).
    """
    if custom_model is None and arch not in ("dense_3b", "inkling_2_mini", "qwen4_35b_a3b"):
        raise ValueError(f"Unknown arch for Pareto sweep: {arch}")

    topologies: Tuple[TopologyKind, ...] = ("2d_planar", "25d_interposer", "3d_hybrid")
    vdd_core_grid: Tuple[float, ...] = (0.75, 0.85, 1.0)
    vdd_link_grid: Tuple[float, ...] = (0.60, 0.65, 0.75, 0.85, 1.0)
    bond_pitches_3d: Tuple[float, ...] = (2.0, 4.0, 8.0)
    phis: Tuple[float, ...] = (0.35, 0.50, 0.65, 0.80)
    batches: Tuple[int, ...] = (1, 4, 16, 64)

    model_cache: Dict[Tuple[float, int], ModelSummary] = {}

    def _get_model(sram_mb: float, b: int) -> ModelSummary:
        cache_key = (inkling_loop_cache_hit(sram_mb) if (custom_model is None and arch == "inkling_2_mini") else 0.0, b)
        if cache_key not in model_cache:
            if custom_model is not None:
                model_cache[cache_key] = _scale_custom_model_for_batch(custom_model, b, seq_len)
            elif arch == "dense_3b":
                model_cache[cache_key] = build_dense_baseline(batch_size=b, seq_len=seq_len)
            elif arch == "inkling_2_mini":
                model_cache[cache_key] = build_inkling_2_mini(
                    batch_size=b,
                    seq_len=seq_len,
                    loop_sram_cache_hit=cache_key[0],
                )
            else:
                model_cache[cache_key] = build_qwen4_35b_a3b(batch_size=b, seq_len=seq_len)
        return model_cache[cache_key]

    all_points: List[Dict[str, Any]] = []
    for topo in topologies:
        layout_pattern: LayoutPattern = "clustered_checkerboard" if topo == "2d_planar" else "single_slab"
        pitches = bond_pitches_3d if topo == "3d_hybrid" else (4.0,)
        for vc in vdd_core_grid:
            for vl in vdd_link_grid:
                for pitch in pitches:
                    for phi in phis:
                        if footprint_budget_mm2 is not None:
                            tile = build_iso_die_tile(
                                footprint_mm2=footprint_budget_mm2,
                                logic_fraction_phi=phi,
                                topology=topo,
                                layout_pattern=layout_pattern,
                                vdd_link=vl,
                                bond_pitch_um=pitch,
                                external_memory=memory_tier,
                                vdd_core=vc,
                            )
                        else:
                            tile = build_tile(
                                topology=topo,
                                sram_mb=max(4.0, 32.0 * (1.0 - phi)),
                                mac_array_dim=256,
                                vdd_core=vc,
                                vdd_link=vl,
                                bond_pitch_um=pitch,
                                layout_pattern=layout_pattern,
                                iso_mode="iso_capacity",
                                external_memory=memory_tier,
                            )
                        for b in batches:
                            model = _get_model(tile.sram_mb, b)
                            res = evaluate_model_on_tile(
                                model=model,
                                tile=tile,
                                batch_size=b,
                                seq_len=seq_len,
                                memory_tier=memory_tier,
                            )
                            passes_thermal = res.power_density_w_mm2 <= max_power_density_w_mm2
                            passes_sla = res.latency_ms_per_step <= max_tpot_ms
                            all_points.append(
                                {
                                    "topology": topo,
                                    "layout_pattern": layout_pattern,
                                    "vdd_core": vc,
                                    "vdd_link": vl,
                                    "bond_pitch_um": pitch,
                                    "logic_fraction_phi": phi,
                                    "batch_size": b,
                                    "seq_len": seq_len,
                                    "sram_mb": tile.sram_mb,
                                    "footprint_mm2": tile.footprint_mm2,
                                    "peak_tops_fp8": res.peak_tops_fp8,
                                    "bandwidth_tbps": res.bandwidth_tbps,
                                    "tokens_per_joule": res.tokens_per_joule,
                                    "tokens_per_sec": res.tokens_per_sec,
                                    "tpot_ms": res.latency_ms_per_step,
                                    "latency_ms_per_step": res.latency_ms_per_step,
                                    "energy_mj_per_step": res.energy_mj_per_step,
                                    "power_watts": res.power_watts,
                                    "power_density_w_mm2": res.power_density_w_mm2,
                                    "passes_thermal": passes_thermal,
                                    "passes_sla": passes_sla,
                                    "feasible": passes_thermal and passes_sla,
                                }
                            )

    feasible_points = [p for p in all_points if p["feasible"]]
    thermal_violating_points = [p for p in all_points if not p["passes_thermal"]]
    sla_violating_points = [p for p in all_points if not p["passes_sla"]]
    pareto_frontier = _strict_pareto_2d(feasible_points)

    best_by_topology: Dict[str, Dict[str, Any]] = {}
    for topo in topologies:
        t_all = [p for p in all_points if p["topology"] == topo]
        t_feas = [p for p in feasible_points if p["topology"] == topo]
        t_therm_bad = [p for p in t_all if not p["passes_thermal"]]
        t_sla_bad = [p for p in t_all if not p["passes_sla"]]
        best_by_topology[topo] = {
            "n_total": len(t_all),
            "n_feasible": len(t_feas),
            "n_thermal_violations": len(t_therm_bad),
            "n_sla_violations": len(t_sla_bad),
            "min_power_density_w_mm2": min(p["power_density_w_mm2"] for p in t_all),
            "max_power_density_w_mm2": max(p["power_density_w_mm2"] for p in t_all),
            "min_tpot_ms": min(p["tpot_ms"] for p in t_all),
            "best_tok_per_j": max(
                t_feas,
                key=lambda p: (p["tokens_per_joule"], p["tokens_per_sec"], -p["power_density_w_mm2"]),
            ) if t_feas else None,
            "best_tok_per_s": max(
                t_feas,
                key=lambda p: (p["tokens_per_sec"], p["tokens_per_joule"], -p["power_density_w_mm2"]),
            ) if t_feas else None,
            "closest_to_thermal_cap": min(t_all, key=lambda p: p["power_density_w_mm2"]),
        }

    return {
        "arch": arch,
        "memory_tier": memory_tier,
        "max_power_density_w_mm2": max_power_density_w_mm2,
        "max_tpot_ms": max_tpot_ms,
        "seq_len": seq_len,
        "footprint_budget_mm2": footprint_budget_mm2,
        "n_total": len(all_points),
        "n_feasible": len(feasible_points),
        "n_thermal_violations": len(thermal_violating_points),
        "n_sla_violations": len(sla_violating_points),
        "all_points": all_points,
        "feasible_points": feasible_points,
        "thermal_violating_points": thermal_violating_points,
        "pareto_frontier": pareto_frontier,
        "best_by_topology": best_by_topology,
        "best_overall_tok_per_j": max(
            feasible_points,
            key=lambda p: (p["tokens_per_joule"], p["tokens_per_sec"], -p["power_density_w_mm2"]),
        ) if feasible_points else None,
        "best_overall_tok_per_s": max(
            feasible_points,
            key=lambda p: (p["tokens_per_sec"], p["tokens_per_joule"], -p["power_density_w_mm2"]),
        ) if feasible_points else None,
    }

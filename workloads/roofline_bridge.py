"""Dual-Roofline Silicon-to-Tokens Bridge (Time + Energy).

Connects ECE 462 45nm interconnect physics (`TileConfig` + `LinkPoint` + weight bit statistics)
directly to operator-level execution of Dense-3B, Inkling-2-Mini, and Qwen4-35B-A3B.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from arch.tile import IsoMode, TileConfig, build_tile
from silicon.analytical import SignalingMode
from workloads.models import ModelSummary, OperatorWorkload
from workloads.weight_stats import BusActivityStats, measure_bus_activity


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

    @property
    def e_total_move_mj(self) -> float:
        return (
            self.e_sram_array_mj
            + self.e_redist_mj
            + self.e_link_wire_or_bond_mj
            + self.e_link_drv_rx_mj
            + self.e_link_leak_mj
        )

    @property
    def wire_fraction_of_energy(self) -> float:
        return self.e_total_move_mj / max(self.energy_mj_per_step, 1e-12)

    @property
    def is_time_wire_bound(self) -> bool:
        return self.t_wire_ms > self.t_math_ms

    @property
    def is_energy_wire_bound(self) -> bool:
        return self.e_total_move_mj > self.e_mac_mj


def evaluate_model_on_tile(
    model: ModelSummary,
    tile: TileConfig,
    batch_size: int,
    seq_len: int,
    use_bus_invert: bool = False,
    n_tiles_scale: int = 1,
) -> EvalResult:
    """Evaluate a complete model forward pass (decode/prefill step) on a 45nm tile/cluster.

    Note: `n_tiles_scale` scales aggregate compute & SRAM bandwidth uniformly across K identical
    tiles (keeping arithmetic intensity and energy/bit physics unchanged while letting a 45nm
    cluster represent wafer-scale or multi-tile inference). Default K=1 reports normalized
    per-tile throughput alongside exact system-independent Tokens/J and ridge points!
    """
    stats_cache: Dict[str, BusActivityStats] = {}
    for prec in ("nvfp4", "mxfp8", "int8", "bf16"):
        stats_cache[prec] = measure_bus_activity(prec, use_bus_invert=use_bus_invert)  # type: ignore[arg-type]

    agg_bw_bytes_per_s = tile.bandwidth_tbps * 1e12 * n_tiles_scale
    agg_ops_fp8 = tile.peak_tops_fp8 * 1e12 * n_tiles_scale
    agg_ops_fp4 = tile.peak_tops_fp4 * 1e12 * n_tiles_scale

    total_t_ms = 0.0
    total_t_math_ms = 0.0
    total_t_wire_ms = 0.0

    e_mac = 0.0
    e_sram = 0.0
    e_redist = 0.0
    e_wire_bond = 0.0
    e_drv_rx = 0.0
    e_leak = 0.0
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

        # If a looped core pass hit local SRAM (is_loop_revisit), weight_bytes already reflects
        # reduced off-tile fetches; act/state still traverse local interface.
        bytes_moved = op.total_bytes
        bits_moved = bytes_moved * 8.0

        peak_ops = agg_ops_fp4 if op.precision == "nvfp4" else agg_ops_fp8
        t_math_s = (2.0 * op.macs) / peak_ops
        t_wire_s = bytes_moved / agg_bw_bytes_per_s
        t_op_s = max(t_math_s, t_wire_s)

        total_t_math_ms += t_math_s * 1e3
        total_t_wire_ms += t_wire_s * 1e3
        total_t_ms += t_op_s * 1e3

        op_e_mac = (op.macs * (tile.e_mac_fp4_pj if op.precision == "nvfp4" else tile.e_mac_fp8_pj)) * 1e-9
        op_e_sram = (bits_moved * tile.e_sram_array_pj_per_bit * alpha_scale) * 1e-9
        op_e_redist = (bits_moved * tile.e_redist_pj_per_bit * alpha_scale) * 1e-9
        op_e_wb = (bits_moved * tile.link_point.e_wire_or_bond_pj * dyn_scale) * 1e-9
        op_e_drx = (bits_moved * tile.link_point.e_drv_rx_pj * alpha_scale) * 1e-9
        op_e_leak = (bits_moved * tile.link_point.e_leak_pj) * 1e-9

        e_mac += op_e_mac
        e_sram += op_e_sram
        e_redist += op_e_redist
        e_wire_bond += op_e_wb
        e_drv_rx += op_e_drx
        e_leak += op_e_leak

        op_tot = op_e_mac + op_e_sram + op_e_redist + op_e_wb + op_e_drx + op_e_leak
        cat_energy[op.category] = cat_energy.get(op.category, 0.0) + op_tot

    e_tot_mj = e_mac + e_sram + e_redist + e_wire_bond + e_drv_rx + e_leak
    tokens_per_s = batch_size / max(total_t_ms * 1e-3, 1e-12)
    tokens_per_j = batch_size / max(e_tot_mj * 1e-3, 1e-12)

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
    )


def find_dual_ridge_points(
    model_builder,
    tile: TileConfig,
    seq_len: int = 4096,
    batch_grid: Sequence[int] = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024),
) -> Tuple[Optional[int], Optional[int]]:
    """Find empirical B_crit^time and B_crit^energy across a batch-size sweep."""
    b_time: Optional[int] = None
    b_energy: Optional[int] = None
    for b in batch_grid:
        m = model_builder(batch_size=b, seq_len=seq_len)
        res = evaluate_model_on_tile(m, tile, batch_size=b, seq_len=seq_len)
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
            candidates.append(evaluate_model_on_tile(m, tile, batch_size=batch_size, seq_len=seq_len))

    max_tps = max(c.tokens_per_sec for c in candidates)
    feasible = [c for c in candidates if c.tokens_per_sec >= 0.92 * max_tps]
    return max(feasible, key=lambda c: c.tokens_per_joule)

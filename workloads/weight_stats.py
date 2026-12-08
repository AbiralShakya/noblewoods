"""Bit-switching (alpha_01), Lecture 13 C_T matrix, and 1D/2D neighbor coupling statistics.

Quantifies how real quantized LLM weight distributions (block-scaled NVFP4, MXFP8,
INT8, BF16) drive the ECE 462 Lecture 13 capacitive bus energy matrix
E_Tran = (V^new)^T C_T (V^new - V^old) on 1D metal buses and 2D hybrid-bond grids,
and compares raw transmission against bus-invert and V-S-G-S-V-S / checkerboard shielding.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
from typing import Any, Dict, Literal, Optional, Tuple
import warnings
import numpy as np

from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
from silicon.tech_45nm import METAL_LAYERS_45NM, hybrid_bond_parasitics

PrecisionKind = Literal["nvfp4", "mxfp8", "int8", "bf16"]
BusTopologyKind = Literal["1d_m6", "1d_m8", "2d_hb_4um", "2d_hb_2um"]
BusCodingKind = Literal["raw", "bus_invert", "vsgsvs_shield"]
PackingKind = Literal["word_contiguous", "bit_plane_msb_grouped", "col_major_bitplane"]
ProjKind = Literal["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

_POPCOUNT_256 = tuple(bin(i).count("1") for i in range(256))


@dataclass(frozen=True)
class BusActivityStats:
    """Measured switching and coupling factors for a weight stream."""

    precision: PrecisionKind
    coding: str
    alpha_01: float             # P(0->1) per bit-period (0.25 = uniform i.i.d.)
    toggle_rate: float          # P(0->1 or 1->0)
    miller_1d_bus: float        # Effective Miller multiplier for 1D adjacent wires (1.0=quiet)
    miller_2d_bond_grid: float  # Effective Miller multiplier for 2D 3x3 bond grid (1.0=quiet)


def _sample_quantized_bits(
    precision: PrecisionKind,
    n_words: int = 8192,
    seed: int = 42,
) -> np.ndarray:
    """Sample realistic quantized neural weight bitstreams (Gaussian weights quantized to format)."""
    rng = np.random.default_rng(seed)
    # Typical transformer linear weights follow zero-mean Gaussian / Laplace-like heavy tails
    w = rng.normal(loc=0.0, scale=0.35, size=n_words)

    if precision == "nvfp4":
        # 4-bit E2M1 codebook levels (16 values) with sign bit + 3 magnitude/exp bits
        # Mapped to 4-bit integers 0..15 representing quantized FP4 indices
        levels = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0, 0.5, 1, 1.5, 2, 3, 4, 6]) / 3.0
        idx = np.argmin(np.abs(w[:, None] - levels[None, :]), axis=1).astype(np.uint8)
        n_bits = 4
    elif precision == "mxfp8":
        # 8-bit E4M3 quantized integer representation (sign bit + biased exponent + mantissa)
        # Exponent clustered near bias -> upper exponent bits have low entropy!
        q = np.clip(np.round(w * 32.0), -127, 127).astype(np.int16)
        sign = (q < 0).astype(np.uint8) << 7
        mag = np.abs(q).astype(np.uint8)
        # Convert magnitude to log2-like exponent+mantissa encoding (realistic FP8 bit structure)
        exp = np.where(mag > 0, np.clip(np.floor(np.log2(np.maximum(mag, 1))).astype(np.uint8) + 4, 0, 15), 0)
        mant = (mag & 0x07)
        idx = (sign | (exp << 3) | mant).astype(np.uint8)
        n_bits = 8
    elif precision == "int8":
        # Two's complement INT8: small weights cluster around 0x00 or 0xFF (sign extension!)
        q = np.clip(np.round(w * 48.0), -127, 127).astype(np.int8)
        idx = q.view(np.uint8)
        n_bits = 8
    else:
        # BF16: 1 sign + 8 exponent + 7 mantissa (high bits heavily correlated across weights)
        f32 = w.astype(np.float32).view(np.uint32)
        idx = (f32 >> 16).astype(np.uint16)
        n_bits = 16

    bits = np.zeros((n_words, n_bits), dtype=np.uint8)
    for b in range(n_bits):
        bits[:, b] = (idx >> b) & 1
    return bits


def _apply_bus_invert(bits: np.ndarray, group_width: int = 8) -> np.ndarray:
    """Standard Stan/Burleson bus-invert encoding per word/group + 1 invert flag bit."""
    n_words, n_bits = bits.shape
    if n_bits <= 8:
        bit_weights = (1 << np.arange(n_bits, dtype=np.uint16))
        codes = (bits.astype(np.uint16) @ bit_weights).tolist()
        mask = (1 << n_bits) - 1
        thresh = n_bits // 2
        pop = _POPCOUNT_256
        tx_codes = np.empty(n_words, dtype=np.uint8)
        out_inv = np.empty(n_words, dtype=np.uint8)
        prev = 0
        for i, cur in enumerate(codes):
            if pop[cur ^ prev] > thresh:
                tx = cur ^ mask
                inv = 1
            else:
                tx = cur
                inv = 0
            tx_codes[i] = tx
            out_inv[i] = inv
            prev = tx
        out = np.empty((n_words, n_bits + 1), dtype=np.uint8)
        for b in range(n_bits):
            out[:, b] = (tx_codes >> b) & 1
        out[:, n_bits] = out_inv
        return out

    # Fallback for wider groups (> 8 bits)
    out = np.zeros((n_words, n_bits + 1), dtype=np.uint8)
    prev_arr = np.zeros(n_bits, dtype=np.uint8)
    for i in range(n_words):
        cur_arr = bits[i]
        hd = int(np.sum(cur_arr ^ prev_arr))
        if hd > (n_bits // 2):
            tx_arr = 1 - cur_arr
            inv = 1
        else:
            tx_arr = cur_arr
            inv = 0
        out[i, :n_bits] = tx_arr
        out[i, n_bits] = inv
        prev_arr = tx_arr
    return out


def measure_bus_activity(
    precision: PrecisionKind,
    use_bus_invert: bool = False,
    n_words: int = 8192,
    seed: int = 42,
) -> BusActivityStats:
    """Measure switching alpha_01 and 1D/2D Miller coupling factors on weight streams."""
    bits = _sample_quantized_bits(precision, n_words=n_words, seed=seed)
    return bus_activity_from_bits(bits, precision, use_bus_invert)


def bus_activity_from_bits(
    bits: np.ndarray,
    precision: PrecisionKind,
    use_bus_invert: bool = False,
) -> BusActivityStats:
    """Switching alpha_01 and 1D/2D Miller factors of a [n_words, n_bits] stream sent word by word."""
    if use_bus_invert:
        bits = _apply_bus_invert(bits)

    # Temporal transitions between consecutive words transmitted on the same lanes
    prev = bits[:-1]
    curr = bits[1:]
    trans = curr.astype(np.int8) - prev.astype(np.int8)  # +1 (0->1), -1 (1->0), 0 (idle)

    alpha_01 = float(np.mean(trans == 1))
    toggle_rate = float(np.mean(trans != 0))

    # 1D Metal Bus: wire j couples to neighbors j-1 and j+1
    # Coupling switching factor relative to a quiet neighbor when wire j switches 0->1:
    # Miller weight = 1 - E[trans_neighbor | trans_victim = +1]
    # (+1 -> 0 coupling; 0 -> 1x; -1 -> 2x Miller!)
    victim_mask = (trans[:, 1:-1] == 1)
    if np.any(victim_mask):
        left_d = trans[:, :-2][victim_mask]
        right_d = trans[:, 2:][victim_mask]
        avg_neighbor_same_dir = 0.5 * (float(np.mean(left_d)) + float(np.mean(right_d)))
        miller_1d = max(0.2, 1.0 - avg_neighbor_same_dir)
    else:
        miller_1d = 1.0

    # 2D 3x3 Hybrid Bond Array: map sequential words across a 3x3 grid of 9 bonds
    n_rows = (bits.shape[0] // 9) * 9
    n_bits = bits.shape[1]
    # Flatten consecutive time chunks mapped onto 3x3 bond tiles (bit-plane tiled)
    grid_seq = bits[:n_rows].reshape(-1, 9, n_bits)  # [T, 9_bonds, bits]
    g_prev = grid_seq[:-1]
    g_curr = grid_seq[1:]
    g_trans = g_curr.astype(np.int8) - g_prev.astype(np.int8)  # [T-1, 9, bits]
    # Center bond = index 4; axial = {1,3,5,7}; diagonal = {0,2,6,8}
    c_mask = (g_trans[:, 4, :] == 1)
    if np.any(c_mask):
        ax_mean = np.mean([np.mean(g_trans[:, idx, :][c_mask]) for idx in (1, 3, 5, 7)])
        diag_mean = np.mean([np.mean(g_trans[:, idx, :][c_mask]) for idx in (0, 2, 6, 8)])
        # Weighted ~80% axial + 20% diagonal (matching C_ax vs C_diag)
        miller_2d = max(0.2, 1.0 - (0.8 * float(ax_mean) + 0.2 * float(diag_mean)))
    else:
        miller_2d = 1.0

    # Account for extra bus-invert flag wire energy overhead as an effective alpha multiplier
    if use_bus_invert:
        wire_overhead = (bits.shape[1]) / float(bits.shape[1] - 1)
        alpha_01 *= wire_overhead
        toggle_rate *= wire_overhead

    return BusActivityStats(
        precision=precision,
        coding="bus_invert" if use_bus_invert else "raw",
        alpha_01=alpha_01,
        toggle_rate=toggle_rate,
        miller_1d_bus=miller_1d,
        miller_2d_bond_grid=miller_2d,
    )


def summarize_all_precisions() -> Dict[str, BusActivityStats]:
    """Return raw vs. bus-invert statistics across all model weight precisions."""
    out: Dict[str, BusActivityStats] = {}
    for p in ("nvfp4", "mxfp8", "int8", "bf16"):
        out[f"{p}_raw"] = measure_bus_activity(p, use_bus_invert=False)  # type: ignore[arg-type]
        out[f"{p}_bi"] = measure_bus_activity(p, use_bus_invert=True)    # type: ignore[arg-type]
    return out


def build_1d_ct_matrix(
    n_wires: int,
    c_l_ff: float,
    c_i_ff: float,
    shielded: bool = False,
) -> np.ndarray:
    """Construct the exact n x n ECE 462 Lecture 13 1D capacitive bus matrix C_T.

    Unshielded buses couple adjacent wires via -c_i_ff, with diagonal C_L + deg * C_I
    (C_L + 2*C_I for interior wires, C_L + C_I for edge wires, C_L for n_wires=1).
    When shielded=True (V-S-G-S-V-S), quiet AC-ground VDD/GND rails interleave every
    signal lane, zeroing mutual off-diagonal coupling while capping diagonal at C_L + 2*C_I.
    """
    if n_wires < 1:
        raise ValueError(f"n_wires must be >= 1, got {n_wires}")
    c_t = np.zeros((n_wires, n_wires), dtype=np.float64)
    if shielded:
        np.fill_diagonal(c_t, c_l_ff + 2.0 * c_i_ff)
        return c_t

    for i in range(n_wires):
        n_neighbors = int(i > 0) + int(i < n_wires - 1)
        c_t[i, i] = c_l_ff + n_neighbors * c_i_ff
        if i > 0:
            c_t[i, i - 1] = -c_i_ff
        if i < n_wires - 1:
            c_t[i, i + 1] = -c_i_ff
    return c_t


def build_2d_ct_matrix(
    rows: int,
    cols: int,
    c_self_ff: float,
    c_ax_ff: float,
    c_diag_ff: float,
    checkerboard_shield: bool = False,
) -> np.ndarray:
    """Construct the exact (R*C) x (R*C) 2D hybrid-bond coupling matrix C_T.

    Each interior pad couples to 4 axial neighbors (-c_ax_ff) and 4 diagonal neighbors
    (-c_diag_ff), with diagonal C_self + sum(neighbor couplings). When
    checkerboard_shield=True, AC-ground VDD/GND shield pads occupy axial neighbors,
    zeroing axial off-diagonal switching couplings while retaining diagonal -c_diag_ff.
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"rows and cols must be >= 1, got ({rows}, {cols})")
    n = rows * cols
    c_t = np.zeros((n, n), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            diag = c_self_ff
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        v = nr * cols + nc
                        is_axial = (abs(dr) + abs(dc) == 1)
                        cap = c_ax_ff if is_axial else c_diag_ff
                        diag += cap
                        if not (checkerboard_shield and is_axial):
                            c_t[u, v] = -cap
            c_t[u, u] = diag
    return c_t


def compute_ct_transition_energy(
    v_old: np.ndarray,
    v_new: np.ndarray,
    c_t: np.ndarray,
    vdd: float = 1.0,
) -> np.ndarray:
    """Compute exact supply-drawn transition energy E_Tran = (V^new)^T C_T (V^new - V^old) Vdd^2."""
    v0 = np.asarray(v_old, dtype=np.float64)
    v1 = np.asarray(v_new, dtype=np.float64)
    dv = v1 - v0
    return np.sum(v1 * (dv @ c_t.T), axis=-1) * (vdd ** 2)


def _quantize_fp8_e4m3_positive(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize positive scale factors to OCP/NVIDIA 8-bit FP8 E4M3 (bias=7)."""
    clipped = np.clip(np.asarray(values, dtype=np.float64), 1.0 / 512.0, 448.0)
    codes = np.arange(1, 127, dtype=np.uint8)  # positive finite codes (E=15,M=7 is NaN)
    exp = (codes >> 3) & 0x0F
    mant = codes & 0x07
    vals = np.where(
        exp == 0,
        (2.0 ** -6) * (mant / 8.0),
        (2.0 ** (exp.astype(np.int32) - 7)) * (1.0 + mant / 8.0),
    )
    idx = np.argmin(np.abs(clipped[:, None] - vals[None, :]), axis=1)
    return codes[idx], vals[idx]


def _nvfp4_two_level_scales(
    w_blocks: np.ndarray,
    tensor_amax: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """NVFP4 two-level scaling: one FP32 per-tensor scale + one FP8 E4M3 scale per 16-weight block.

    s_tensor = amax(tensor) / (448 * 6) stretches the block scales into E4M3's normal range, so
    block_scale = E4M3(amax(block) / (6 * s_tensor)) uses all 8 bits instead of clipping at the
    E4M3 subnormal floor (2^-9) for small-magnitude LLM weights. Returns
    (block scale codes, block scale values, s_tensor); a weight is decoded as code * scale * s_tensor.
    """
    blk_amax = np.max(np.abs(w_blocks), axis=1)
    t_amax = float(np.max(blk_amax)) if tensor_amax is None else float(tensor_amax)
    s_tensor = max(t_amax, 1e-30) / (448.0 * 6.0)
    codes, vals = _quantize_fp8_e4m3_positive(np.maximum(blk_amax, 1e-30) / (6.0 * s_tensor))
    return codes, vals, s_tensor


def _sample_block_nvfp4_bits(
    n_words: int = 8192,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """Sample realistic block-scaled NVFP4 bitstream (16-weight E2M1 blocks + FP8 E4M3 scale + outliers).

    Returns:
        (nibble_bits, logical_payload_bits) where nibble_bits has shape (n_blocks * 18, 4)
        encoding 16 4-bit sign-magnitude E2M1 weights plus 2 nibbles for the shared E4M3 scale.
    """
    rng = np.random.default_rng(seed)
    n_blocks = max(1, (n_words + 15) // 16)
    n_weights = n_blocks * 16

    # Periodic outlier channel perturbation (~6.25% of channels at 4x std dev)
    chan_idx = np.arange(n_weights) % 64
    is_outlier = np.isin(chan_idx, (5, 19, 37, 53))
    scales = np.where(is_outlier, 1.40, 0.35)
    block_gain = rng.uniform(0.75, 1.35, size=(n_blocks, 1))
    w_blocks = (rng.normal(0.0, 1.0, size=n_weights) * scales).reshape(n_blocks, 16) * block_gain

    scale_codes, scale_vals, s_tensor = _nvfp4_two_level_scales(w_blocks)
    w_norm = w_blocks / (scale_vals[:, None] * s_tensor)

    # 4-bit E2M1 sign-magnitude codebook: bit3 = sign, bits2..0 = {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    mags = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    mag_codes = np.argmin(np.abs(np.abs(w_norm)[..., None] - mags[None, None, :]), axis=-1).astype(np.uint8)
    sign_bit = (w_norm < 0.0).astype(np.uint8) << 3
    q_nibbles = (sign_bit | mag_codes).astype(np.uint8)

    scale_lo = (scale_codes & 0x0F)[:, None]
    scale_hi = ((scale_codes >> 4) & 0x0F)[:, None]
    stream_nibbles = np.concatenate([q_nibbles, scale_lo, scale_hi], axis=1).reshape(-1)

    bits = np.zeros((stream_nibbles.shape[0], 4), dtype=np.uint8)
    for b in range(4):
        bits[:, b] = (stream_nibbles >> b) & 1
    logical_payload_bits = n_blocks * 16 * 4
    return bits, logical_payload_bits


def _apply_bus_invert_per_lane(bits: np.ndarray) -> np.ndarray:
    """Apply Stan-Burleson bus-invert per 4-bit or 8-bit lane (two 8-bit lanes for 16-bit BF16)."""
    if bits.shape[1] == 16:
        return np.concatenate(
            [_apply_bus_invert(bits[:, :8]), _apply_bus_invert(bits[:, 8:])],
            axis=1,
        )
    return _apply_bus_invert(bits)


def _evaluate_tx_stream_ct(
    tx_stream: np.ndarray,
    total_logical_bits: int,
    raw_n_words: int,
    k_words: int,
    n_beats: int,
    topology: BusTopologyKind,
    coding: BusCodingKind,
    area_overhead: float,
    bi_group_width: int,
) -> Dict[str, float]:
    """Compute exact Lecture 13 C_T energy, Miller coupling, delay, and ADE on a packed beat stream."""
    if topology in ("1d_m6", "1d_m8"):
        layer_name = "M6" if topology == "1d_m6" else "M8"
        layer = METAL_LAYERS_45NM[layer_name]
        # Evaluate canonical 1.0 mm (1000 um) 1D global bus segment at Vdd = 1.0 V (fF = fJ)
        c_l_ff = layer.c_gnd_ff_per_um * 1000.0
        c_i_ff = layer.c_coup_each_ff_per_um * 1000.0
        c_t = build_1d_ct_matrix(
            tx_stream.shape[1],
            c_l_ff,
            c_i_ff,
            shielded=(coding == "vsgsvs_shield"),
        )
        if coding == "vsgsvs_shield":
            miller_wc = 1.0
        elif coding == "bus_invert" and bi_group_width == 4:
            # 4b+1b BI limits Hamming distance to <=2 per beat, bounding opposite-neighbor swing
            miller_wc = (c_l_ff + 3.0 * c_i_ff) / (c_l_ff + 2.0 * c_i_ff)
        else:
            miller_wc = (c_l_ff + 4.0 * c_i_ff) / (c_l_ff + 2.0 * c_i_ff)
        delay_ps = eval_2d_wire_analytical(
            1000.0, vdd=1.0, layer_name=layer_name, coupling_miller=miller_wc
        ).delay_ps
    else:
        pitch_um = 4.0 if topology == "2d_hb_4um" else 2.0
        bond = hybrid_bond_parasitics(pitch_um)
        m6 = METAL_LAYERS_45NM["M6"]
        c_self_ff = bond.c_self_ff + m6.c_total_ff_per_um * bond.stub_len_um
        c_ax_ff = bond.c_coup_axial_ff
        c_diag_ff = bond.c_coup_diag_ff
        rows = 8
        cols = tx_stream.shape[1] // rows  # 8x8 raw/shield (64), 8x9 BI-8b (72), 8x10 BI-4b (80)
        c_t = build_2d_ct_matrix(
            rows,
            cols,
            c_self_ff,
            c_ax_ff,
            c_diag_ff,
            checkerboard_shield=(coding == "vsgsvs_shield"),
        )
        if coding == "vsgsvs_shield":
            # 4 quiet axial shields (1x) + 4 opposite-switching diagonal neighbors (2x)
            miller_wc = (4.0 * c_ax_ff + 8.0 * c_diag_ff) / (4.0 * c_ax_ff + 4.0 * c_diag_ff)
        elif coding == "bus_invert" and bi_group_width == 4:
            miller_wc = 1.75
        else:
            miller_wc = 2.0
        delay_ps = eval_3d_bond_analytical(
            pitch_um, vdd=1.0, coupling_miller=miller_wc
        ).delay_ps

    if coding == "bus_invert":
        # Lightweight XOR majority/polarity encoder overhead (~4 ps at 45nm)
        delay_ps += 4.0

    v_old = tx_stream[:-1].astype(np.float64)
    v_new = tx_stream[1:].astype(np.float64)
    dv = v_new - v_old

    e_ct_total_ff = float(np.sum(compute_ct_transition_energy(v_old, v_new, c_t, vdd=1.0)))
    c_iso = np.diag(np.diag(c_t))
    e_iso_total_ff = float(np.sum(compute_ct_transition_energy(v_old, v_new, c_iso, vdd=1.0)))

    frac_words_used = (n_beats * k_words) / float(raw_n_words)
    logical_bits_tx = total_logical_bits * frac_words_used * ((n_beats - 1) / float(n_beats))

    e_ct_ff_per_bit = e_ct_total_ff / logical_bits_tx
    e_isolated_ff_per_bit = e_iso_total_ff / logical_bits_tx
    coupling_multiplier = e_ct_ff_per_bit / max(e_isolated_ff_per_bit, 1e-12)
    area_delay_energy_product = area_overhead * delay_ps * e_ct_ff_per_bit

    return {
        "e_ct_ff_per_bit": float(e_ct_ff_per_bit),
        "e_isolated_ff_per_bit": float(e_isolated_ff_per_bit),
        "coupling_multiplier": float(coupling_multiplier),
        "wire_pitch_or_area_overhead": float(area_overhead),
        "worst_case_delay_ps": float(delay_ps),
        "area_delay_energy_product": float(area_delay_energy_product),
        "alpha_01": float(np.mean(dv == 1.0)),
        "toggle_rate": float(np.mean(dv != 0.0)),
        "logical_payload_bits": float(logical_bits_tx),
        "physical_lanes": float(tx_stream.shape[1]),
    }


def evaluate_ct_matrix_bus(
    precision: PrecisionKind,
    topology: BusTopologyKind,
    coding: BusCodingKind,
    n_words: int = 8192,
    seed: int = 42,
    use_block_nvfp4: bool = True,
) -> Dict[str, float]:
    """Evaluate exact Lecture 13 C_T supply energy, Miller coupling, and ADE product on weight streams."""
    if precision not in ("nvfp4", "mxfp8", "int8", "bf16"):
        raise ValueError(f"Unsupported precision: {precision}")
    if topology not in ("1d_m6", "1d_m8", "2d_hb_4um", "2d_hb_2um"):
        raise ValueError(f"Unsupported topology: {topology}")
    if coding not in ("raw", "bus_invert", "vsgsvs_shield"):
        raise ValueError(f"Unsupported coding: {coding}")

    if precision == "nvfp4" and use_block_nvfp4:
        raw_bits, total_logical_bits = _sample_block_nvfp4_bits(n_words=n_words, seed=seed)
    else:
        raw_bits = _sample_quantized_bits(precision, n_words=n_words, seed=seed)
        total_logical_bits = int(raw_bits.size)

    n_word_bits = raw_bits.shape[1]
    k_words = 64 // n_word_bits  # pack 64 logical payload bits per parallel bus beat
    n_beats = raw_bits.shape[0] // k_words
    if n_beats < 2:
        raise ValueError(f"n_words={n_words} too small to form >= 2 64-bit bus beats")

    word_streams = raw_bits[: n_beats * k_words].reshape(n_beats, k_words, n_word_bits)
    if coding == "bus_invert":
        tx_stream = np.concatenate(
            [_apply_bus_invert_per_lane(word_streams[:, j, :]) for j in range(k_words)],
            axis=1,
        )
        area_overhead = 1.25 if n_word_bits == 4 else 1.125
    else:
        tx_stream = word_streams.reshape(n_beats, 64)
        area_overhead = 2.0 if coding == "vsgsvs_shield" else 1.0

    return _evaluate_tx_stream_ct(
        tx_stream=tx_stream,
        total_logical_bits=total_logical_bits,
        raw_n_words=raw_bits.shape[0],
        k_words=k_words,
        n_beats=n_beats,
        topology=topology,
        coding=coding,
        area_overhead=area_overhead,
        bi_group_width=4 if n_word_bits == 4 else 8,
    )


def _resolve_hf_tensor_key(layer_idx: int, proj_kind: ProjKind) -> str:
    """Map standard transformer projection shorthand to HuggingFace safetensors weight key."""
    if proj_kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return f"model.layers.{layer_idx}.self_attn.{proj_kind}.weight"
    if proj_kind in ("gate_proj", "up_proj", "down_proj"):
        return f"model.layers.{layer_idx}.mlp.{proj_kind}.weight"
    raise ValueError(f"Unsupported proj_kind: {proj_kind}")


def _find_hf_safetensors(model_hint: str, tensor_key: str) -> Optional[Tuple[Path, str]]:
    """Locate a cached HuggingFace model.safetensors (or sharded file) matching `model_hint`."""
    hint_low = model_hint.strip().lower()
    if not hint_low or hint_low in ("synthetic", "synthetic_fallback", "fallback"):
        return None

    explicit = Path(model_hint).expanduser()
    if explicit.is_file() and explicit.suffix == ".safetensors":
        return explicit, explicit.stem

    cache_roots = []
    for env_var in ("HF_HUB_CACHE",):
        val = os.environ.get(env_var)
        if val:
            cache_roots.append(Path(val).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        cache_roots.append(Path(hf_home).expanduser() / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    canonical_hints = [
        ("qwen3-0.6b", "models--Qwen--Qwen3-0.6B", "Qwen3-0.6B"),
        ("smollm2-135m", "models--HuggingFaceTB--SmolLM2-135M", "SmolLM2-135M"),
    ]
    norm_hint = hint_low.replace("_", "-").replace("/", "--")

    candidate_dirs: list[Tuple[Path, str]] = []
    for root in cache_roots:
        if not root.is_dir():
            continue
        for key, folder, label in canonical_hints:
            if key in norm_hint or norm_hint in key:
                d = root / folder
                if d.is_dir():
                    candidate_dirs.append((d, label))
        for d in sorted(root.glob("models--*")):
            if not d.is_dir():
                continue
            d_norm = d.name.lower().replace("_", "-")
            if norm_hint in d_norm or hint_low.replace("-", "") in d_norm.replace("-", ""):
                label = d.name.split("--")[-1]
                if not any(existing == d for existing, _ in candidate_dirs):
                    candidate_dirs.append((d, label))

    for model_dir, label in candidate_dirs:
        snapshots = sorted((model_dir / "snapshots").glob("*")) if (model_dir / "snapshots").is_dir() else [model_dir]
        for snap in reversed(snapshots):
            single = snap / "model.safetensors"
            if single.is_file():
                return single, label
            idx_file = snap / "model.safetensors.index.json"
            if idx_file.is_file():
                weight_map = json.loads(idx_file.read_text()).get("weight_map", {})
                shard_name = weight_map.get(tensor_key)
                if shard_name and (snap / shard_name).is_file():
                    return snap / shard_name, label
            shards = sorted(snap.glob("*.safetensors"))
            if shards:
                return shards[0], label
    return None


def _read_safetensors_2d_slice(
    sf_path: Path,
    tensor_key: str,
    max_weights: int,
    col_major: bool = False,
) -> np.ndarray:
    """Read a bounded 2D float64 slice of `tensor_key` from safetensors (supporting BF16 with or without torch)."""
    try:
        from safetensors import safe_open  # type: ignore[import-not-found]
    except ImportError:
        safe_open = None

    if safe_open is not None:
        try:
            import torch  # type: ignore[import-not-found]

            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                if tensor_key not in f.keys():
                    raise KeyError(f"Tensor '{tensor_key}' not found in {sf_path}")
                sl = f.get_slice(tensor_key)
                shape = sl.get_shape()
                if len(shape) == 1:
                    n = min(shape[0], max_weights)
                    return sl[:n].to(torch.float64).numpy().reshape(1, n)
                rows, cols = shape[0], int(np.prod(shape[1:]))
                if not col_major:
                    n_rows = min(rows, max(1, (max_weights + cols - 1) // cols))
                    t = sl[:n_rows, :] if len(shape) == 2 else sl[:n_rows]
                    return t.reshape(n_rows, cols).to(torch.float64).numpy()
                max_r = min(rows, max_weights)
                n_cols = min(cols, max(1, (max_weights + max_r - 1) // max_r))
                t = sl[:max_r, :n_cols] if len(shape) == 2 else sl[:max_r]
                return np.ascontiguousarray(t.reshape(max_r, -1)[:, :n_cols].to(torch.float64).numpy().T)
        except ImportError:
            pass

        # safetensors without torch: try numpy framework first (works for F16/F32/F64)
        try:
            with safe_open(str(sf_path), framework="np") as f:
                if tensor_key not in f.keys():
                    raise KeyError(f"Tensor '{tensor_key}' not found in {sf_path}")
                sl = f.get_slice(tensor_key)
                shape = sl.get_shape()
                if len(shape) == 1:
                    n = min(shape[0], max_weights)
                    return np.asarray(sl[:n], dtype=np.float64).reshape(1, n)
                rows, cols = shape[0], int(np.prod(shape[1:]))
                if not col_major:
                    n_rows = min(rows, max(1, (max_weights + cols - 1) // cols))
                    arr = np.asarray(sl[:n_rows], dtype=np.float64).reshape(n_rows, cols)
                    return arr
                max_r = min(rows, max_weights)
                n_cols = min(cols, max(1, (max_weights + max_r - 1) // max_r))
                t = sl[:max_r, :n_cols] if len(shape) == 2 else sl[:max_r]
                arr = np.asarray(t, dtype=np.float64).reshape(max_r, -1)[:, :n_cols]
                return np.ascontiguousarray(arr.T)
        except TypeError:
            pass

    # Pure-Python/NumPy safetensors reader supporting BF16/F16/F32/F64 without torch
    with sf_path.open("rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(header_len).decode("utf-8"))
        if tensor_key not in header:
            raise KeyError(f"Tensor '{tensor_key}' not found in {sf_path}")
        meta = header[tensor_key]
        dtype_str = meta["dtype"]
        shape = meta["shape"]
        start_off, end_off = meta["data_offsets"]
        data_base = 8 + header_len + start_off
        item_bytes = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}[dtype_str]

        def _decode(raw: bytes, count: int) -> np.ndarray:
            if dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2", count=count)
                return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            np_dt = {"F16": "<f2", "F32": "<f4", "F64": "<f8"}[dtype_str]
            return np.frombuffer(raw, dtype=np_dt, count=count).astype(np.float64)

        if len(shape) == 1:
            n = min(shape[0], max_weights)
            fp.seek(data_base)
            return _decode(fp.read(n * item_bytes), n).reshape(1, n)

        rows, cols = shape[0], int(np.prod(shape[1:]))
        if not col_major:
            n_rows = min(rows, max(1, (max_weights + cols - 1) // cols))
            fp.seek(data_base)
            return _decode(fp.read(n_rows * cols * item_bytes), n_rows * cols).reshape(n_rows, cols)

        max_r = min(rows, max_weights)
        n_cols = min(cols, max(1, (max_weights + max_r - 1) // max_r))
        fp.seek(data_base)
        arr = _decode(fp.read(max_r * cols * item_bytes), max_r * cols).reshape(max_r, cols)
        return np.ascontiguousarray(arr[:, :n_cols].T)


def _synthetic_outlier_surrogate_2d(
    layer_idx: int,
    proj_kind: ProjKind,
    max_weights: int,
    col_major: bool = False,
) -> np.ndarray:
    """Deterministic heavy-tailed outlier-channel transformer weight surrogate (for offline fallback)."""
    proj_offsets = {
        "q_proj": 11, "k_proj": 23, "v_proj": 37, "o_proj": 53,
        "gate_proj": 71, "up_proj": 89, "down_proj": 103,
    }
    seed = 2026 + layer_idx * 131 + proj_offsets[proj_kind]
    rng = np.random.default_rng(seed)

    cols = 1024 if max_weights >= 1024 else max(16, max_weights)
    rows = max(1, (max_weights + cols - 1) // cols)
    n_r = cols if col_major else rows
    n_c = rows if col_major else cols

    # Structured heavy-tailed weights: Laplace/Gaussian mixture + systematic outlier input channels + row norms
    chan_idx = np.arange(n_c) % 64
    col_scales = np.where(np.isin(chan_idx, (5, 19, 37, 53)), 0.11, 0.024)
    row_scales = rng.uniform(0.75, 1.35, size=(n_r, 1))
    base = rng.standard_t(df=4.0, size=(n_r, n_c)) * 0.72
    mat = base * col_scales[None, :] * row_scales
    if col_major:
        return np.ascontiguousarray(mat.T)
    return mat


def _load_checkpoint_2d_slice(
    model_hint: str = "Qwen3-0.6B",
    layer_idx: int = 0,
    proj_kind: ProjKind = "q_proj",
    max_weights: int = 65536,
    col_major: bool = False,
) -> Tuple[np.ndarray, str]:
    """Load a 2D weight slice from HF cache or deterministic heavy-tailed surrogate fallback."""
    if max_weights < 1:
        raise ValueError(f"max_weights must be >= 1, got {max_weights}")
    tensor_key = _resolve_hf_tensor_key(layer_idx, proj_kind)
    found = _find_hf_safetensors(model_hint, tensor_key)
    if found is None:
        if model_hint.strip().lower() not in ("", "synthetic", "synthetic_fallback", "fallback"):
            warnings.warn(
                f"Checkpoint '{model_hint}' not found in local HuggingFace cache; falling back to synthetic weights.",
                RuntimeWarning,
                stacklevel=3,
            )
        return _synthetic_outlier_surrogate_2d(layer_idx, proj_kind, max_weights, col_major=col_major), "synthetic_fallback"

    sf_path, model_label = found
    arr_2d = _read_safetensors_2d_slice(sf_path, tensor_key, max_weights=max_weights, col_major=col_major)
    tensor_stem = tensor_key[:-7] if tensor_key.endswith(".weight") else tensor_key
    return arr_2d, f"{model_label}:{tensor_stem}"


def load_real_checkpoint_weights(
    model_hint: str = "Qwen3-0.6B",
    layer_idx: int = 0,
    proj_kind: ProjKind = "q_proj",
    max_weights: int = 65536,
) -> Tuple[np.ndarray, str]:
    """Load real pretrained transformer projection weights from HuggingFace safetensors cache.

    Searches `~/.cache/huggingface/hub` (and `HF_HOME` / `HF_HUB_CACHE`) for `Qwen3-0.6B`
    or `SmolLM2-135M`, reads the requested projection slice as `float64` flattened rows,
    and falls back deterministically to a heavy-tailed outlier-channel surrogate if offline.
    """
    arr_2d, source_label = _load_checkpoint_2d_slice(
        model_hint=model_hint,
        layer_idx=layer_idx,
        proj_kind=proj_kind,
        max_weights=max_weights,
        col_major=False,
    )
    flat = np.ascontiguousarray(arr_2d, dtype=np.float64).reshape(-1)[:max_weights]
    return flat, source_label


def quantize_tensor_to_bits(
    weights: np.ndarray,
    precision: PrecisionKind,
    tensor_amax: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Quantize any real float tensor into exact bit-arrays and logical payload bit count.

    Formats:
    - `"nvfp4"`: 16-weight block-scaled E2M1 sign-magnitude + 2 shared FP8 E4M3 scale nibbles, with
      NVIDIA's two-level scaling (FP32 per-tensor scale; `tensor_amax` overrides the slice amax when the
      caller knows the whole tensor's max). The per-tensor scale is 4 bytes per tensor and never streamed.
    - `"mxfp8"`: 32-weight E8M0 block-scaled real OCP FP8 E4M3 bit patterns.
    - `"int8"`: per-row (2D+) / symmetric (1D) INT8 (`-127..127`) two's complement with sign extension.
    - `"bf16"`: exact IEEE-754 `uint16` top 16 bits of `float32` (`sign + 8b exp + 7b mant`).
    """
    if precision not in ("nvfp4", "mxfp8", "int8", "bf16"):
        raise ValueError(f"Unsupported precision: {precision}")

    w = np.asarray(weights, dtype=np.float64)
    w_flat = w.reshape(-1)
    n_orig = int(w_flat.size)
    if n_orig == 0:
        raise ValueError("weights tensor must be non-empty")

    if precision == "nvfp4":
        n_blocks = max(1, (n_orig + 15) // 16)
        pad = n_blocks * 16 - n_orig
        w_padded = np.pad(w_flat, (0, pad)) if pad > 0 else w_flat
        w_blocks = w_padded.reshape(n_blocks, 16)
        scale_codes, scale_vals, s_tensor = _nvfp4_two_level_scales(w_blocks, tensor_amax)
        w_norm = w_blocks / (scale_vals[:, None] * s_tensor)
        mags = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
        mag_codes = np.argmin(np.abs(np.abs(w_norm)[..., None] - mags[None, None, :]), axis=-1).astype(np.uint8)
        sign_bit = (w_norm < 0.0).astype(np.uint8) << 3
        q_nibbles = (sign_bit | mag_codes).astype(np.uint8)
        scale_lo = (scale_codes & 0x0F)[:, None]
        scale_hi = ((scale_codes >> 4) & 0x0F)[:, None]
        idx = np.concatenate([q_nibbles, scale_lo, scale_hi], axis=1).reshape(-1)
        n_bits = 4
        logical_payload_bits = n_orig * 4
    elif precision == "mxfp8":
        n_blocks = max(1, (n_orig + 31) // 32)
        pad = n_blocks * 32 - n_orig
        w_padded = np.pad(w_flat, (0, pad)) if pad > 0 else w_flat
        w_blocks = w_padded.reshape(n_blocks, 32)
        amax_blk = np.maximum(np.max(np.abs(w_blocks), axis=1), 1e-12)
        scale_e8m0 = 2.0 ** np.ceil(np.log2(amax_blk / 448.0))
        wn = (w_blocks / scale_e8m0[:, None]).reshape(-1)[:n_orig]
        codes_pos, _ = _quantize_fp8_e4m3_positive(np.maximum(np.abs(wn), 1.0 / 512.0))
        codes_pos = np.where(np.abs(wn) < (1.0 / 1024.0), 0, codes_pos).astype(np.uint8)
        sign_bit = np.where((wn < 0.0) & (codes_pos > 0), np.uint8(0x80), np.uint8(0))
        idx = (sign_bit | codes_pos).astype(np.uint8)
        n_bits = 8
        logical_payload_bits = n_orig * 8
    elif precision == "int8":
        if w.ndim >= 2:
            amax = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True), 1e-8)
        else:
            amax = max(float(np.max(np.abs(w_flat))), 1e-8)
        q = np.clip(np.round(w / amax * 127.0), -127, 127).astype(np.int8)
        idx = q.reshape(-1).view(np.uint8)
        n_bits = 8
        logical_payload_bits = n_orig * 8
    else:
        f32_u32 = w_flat.astype(np.float32).view(np.uint32)
        idx = (f32_u32 >> 16).astype(np.uint16)
        n_bits = 16
        logical_payload_bits = n_orig * 16

    bits = np.zeros((idx.shape[0], n_bits), dtype=np.uint8)
    for b in range(n_bits):
        bits[:, b] = (idx >> b) & 1
    return bits, int(logical_payload_bits)


def _compute_word_shannon_entropy(raw_bits: np.ndarray, precision: PrecisionKind) -> float:
    """Compute empirical word-level Shannon entropy H(W) in bits per quantized weight."""
    n_word_bits = raw_bits.shape[1]
    if precision == "nvfp4" and raw_bits.shape[0] >= 18 and (raw_bits.shape[0] % 18 == 0):
        # Measure entropy over the 16 weight nibbles (excluding the 2 shared scale nibbles)
        sym_bits = raw_bits.reshape(-1, 18, 4)[:, :16, :].reshape(-1, 4)
    else:
        sym_bits = raw_bits
    bit_weights = (1 << np.arange(n_word_bits, dtype=np.uint32))
    codes = sym_bits.astype(np.uint32) @ bit_weights
    _, counts = np.unique(codes, return_counts=True)
    probs = counts.astype(np.float64) / float(np.sum(counts))
    return float(-np.sum(probs * np.log2(np.maximum(probs, 1e-15))))


def _pack_and_eval_ct(
    w_2d: np.ndarray,
    max_weights: int,
    precision: PrecisionKind,
    topology: BusTopologyKind,
    packing: PackingKind,
    coding: BusCodingKind,
) -> Tuple[Dict[str, float], float]:
    """Quantize a 2D weight slice, apply spatial packing + coding, and evaluate Lecture 13 C_T."""
    n_elems = min(w_2d.size, max_weights)
    if precision == "int8" and w_2d.ndim >= 2:
        # Quantize per-row in 2D before bounding to max_weights so non-divisor widths (e.g. 3072) keep per-row scales
        raw_bits_full, _ = quantize_tensor_to_bits(w_2d, precision)
        raw_bits = raw_bits_full[:n_elems]
        total_logical_bits = int(raw_bits.size)
    else:
        w_use = w_2d.reshape(-1)[:max_weights] if w_2d.size > max_weights else w_2d
        raw_bits, total_logical_bits = quantize_tensor_to_bits(w_use, precision)
    shannon_h = _compute_word_shannon_entropy(raw_bits, precision)

    n_word_bits = raw_bits.shape[1]
    k_words = 64 // n_word_bits
    n_beats = raw_bits.shape[0] // k_words
    if n_beats < 2:
        raise ValueError(f"max_weights={max_weights} too small to form >= 2 64-bit bus beats")

    word_streams = raw_bits[: n_beats * k_words].reshape(n_beats, k_words, n_word_bits)
    if packing == "word_contiguous":
        if coding == "bus_invert":
            tx_stream = np.concatenate(
                [_apply_bus_invert_per_lane(word_streams[:, j, :]) for j in range(k_words)],
                axis=1,
            )
            area_overhead = 1.25 if n_word_bits == 4 else 1.125
            bi_group_width = 4 if n_word_bits == 4 else 8
        else:
            tx_stream = word_streams.reshape(n_beats, 64)
            area_overhead = 2.0 if coding == "vsgsvs_shield" else 1.0
            bi_group_width = 8
    else:
        # Group same-bit-significance lanes across the k_words weights (MSB -> LSB)
        base_tx = word_streams[:, :, ::-1].transpose(0, 2, 1).reshape(n_beats, 64)
        if coding == "bus_invert":
            # 8 contiguous 8-lane bit-plane groups -> 8x9 = 72 lanes (1.125x across all precisions!)
            planes_g8 = base_tx.reshape(n_beats, 8, 8)
            tx_stream = np.concatenate(
                [_apply_bus_invert(planes_g8[:, j, :]) for j in range(8)],
                axis=1,
            )
            area_overhead = 1.125
            bi_group_width = 8
        else:
            tx_stream = base_tx
            area_overhead = 2.0 if coding == "vsgsvs_shield" else 1.0
            bi_group_width = 8

    metrics = _evaluate_tx_stream_ct(
        tx_stream=tx_stream,
        total_logical_bits=total_logical_bits,
        raw_n_words=raw_bits.shape[0],
        k_words=k_words,
        n_beats=n_beats,
        topology=topology,
        coding=coding,
        area_overhead=area_overhead,
        bi_group_width=bi_group_width,
    )
    return metrics, shannon_h


def evaluate_real_checkpoint_ct(
    model_hint: str = "Qwen3-0.6B",
    proj_kind: ProjKind = "q_proj",
    precision: PrecisionKind = "nvfp4",
    topology: BusTopologyKind = "2d_hb_4um",
    packing: PackingKind = "word_contiguous",
    coding: BusCodingKind = "raw",
    max_weights: int = 65536,
    layer_idx: int = 0,
) -> Dict[str, Any]:
    """Evaluate Lecture 13 C_T energy and spatial bit-packing on real transformer weights.

    Compares `word_contiguous`, `bit_plane_msb_grouped`, and `col_major_bitplane`
    against `raw`, `bus_invert`, and `vsgsvs_shield` on real `Qwen3-0.6B` / `SmolLM2-135M`
    checkpoints (with deterministic heavy-tailed offline fallback).
    """
    if precision not in ("nvfp4", "mxfp8", "int8", "bf16"):
        raise ValueError(f"Unsupported precision: {precision}")
    if topology not in ("1d_m6", "1d_m8", "2d_hb_4um", "2d_hb_2um"):
        raise ValueError(f"Unsupported topology: {topology}")
    if packing not in ("word_contiguous", "bit_plane_msb_grouped", "col_major_bitplane"):
        raise ValueError(f"Unsupported packing: {packing}")
    if coding not in ("raw", "bus_invert", "vsgsvs_shield"):
        raise ValueError(f"Unsupported coding: {coding}")

    w_row_2d, source_tensor = _load_checkpoint_2d_slice(
        model_hint=model_hint,
        layer_idx=layer_idx,
        proj_kind=proj_kind,
        max_weights=max_weights,
        col_major=False,
    )
    if packing == "col_major_bitplane":
        w_eval_2d, source_tensor = _load_checkpoint_2d_slice(
            model_hint=model_hint,
            layer_idx=layer_idx,
            proj_kind=proj_kind,
            max_weights=max_weights,
            col_major=True,
        )
    else:
        w_eval_2d = w_row_2d

    metrics, shannon_h = _pack_and_eval_ct(
        w_2d=w_eval_2d,
        max_weights=max_weights,
        precision=precision,
        topology=topology,
        packing=packing,
        coding=coding,
    )

    if packing == "word_contiguous" and coding == "raw":
        baseline_e = metrics["e_ct_ff_per_bit"]
        reduction_pct = 0.0
    else:
        base_metrics, _ = _pack_and_eval_ct(
            w_2d=w_row_2d,
            max_weights=max_weights,
            precision=precision,
            topology=topology,
            packing="word_contiguous",
            coding="raw",
        )
        baseline_e = base_metrics["e_ct_ff_per_bit"]
        reduction_pct = 100.0 * (1.0 - metrics["e_ct_ff_per_bit"] / max(baseline_e, 1e-12))

    return {
        **metrics,
        "shannon_entropy_bits": float(shannon_h),
        "wire_overhead": float(metrics["wire_pitch_or_area_overhead"]),
        "source_tensor": source_tensor,
        "used_real_checkpoint": bool(source_tensor != "synthetic_fallback"),
        "baseline_word_contiguous_raw_ff_per_bit": float(baseline_e),
        "reduction_vs_word_contiguous_raw_pct": float(reduction_pct),
        "model_hint": model_hint,
        "proj_kind": proj_kind,
        "precision": precision,
        "topology": topology,
        "packing": packing,
        "coding": coding,
    }


def measure_checkpoint_bus_activity(
    model_hint: str,
    precision: PrecisionKind,
    use_bus_invert: bool = False,
    proj_kinds: Tuple[ProjKind, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    layer_idxs: Tuple[int, ...] = (0,),
    max_weights_per_tensor: int = 65536,
) -> BusActivityStats:
    """Bus statistics measured on REAL checkpoint tensors (pooled over the given layers/projections).

    Each tensor slice is quantized on its own (NVFP4 two-level scaling, MXFP8 blocks, INT8 per row,
    BF16 truncation) and the resulting word streams are concatenated. Tensors missing from the local HF
    cache are skipped; raises FileNotFoundError if none were found (no silent synthetic fallback here).
    Pass the result to `evaluate_model_on_tile(..., bus_stats={precision: stats})`.
    """
    streams = []
    for li in layer_idxs:
        for pk in proj_kinds:
            key = _resolve_hf_tensor_key(li, pk)
            found = _find_hf_safetensors(model_hint, key)
            if found is None:
                continue
            try:
                w2d = _read_safetensors_2d_slice(found[0], key, max_weights=max_weights_per_tensor)
            except KeyError:
                continue
            w = w2d.reshape(-1)[:max_weights_per_tensor]
            bits, _ = quantize_tensor_to_bits(w2d if precision == "int8" else w, precision)
            streams.append(bits[: (bits.shape[0] if precision != "int8" else w.size)])
    if not streams:
        raise FileNotFoundError(
            f"No tensors of {model_hint!r} found in the local HuggingFace cache for {proj_kinds} x layers {layer_idxs}; "
            "fetch them first (scripts/fetch_hf_slice.py)."
        )
    return bus_activity_from_bits(np.concatenate(streams, axis=0), precision, use_bus_invert)

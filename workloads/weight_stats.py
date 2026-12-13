"""Bit statistics of quantized weights on a link: toggle activity and C_T transition energy.

What is here
------------
* Exact quantizers to bit patterns: NVFP4 (E2M1 elements, FP8-E4M3 scale per 16, and the FP32
  per-tensor global scale), MXFP8 (E4M3 elements, E8M0 scale per 32 with the OCP MX rule),
  per-row INT8 and BF16 (:func:`quantize_tensor_to_bits`, :func:`nvfp4_quantize`).
* The capacitive transition-energy matrix ``E = V_new^T C_T (V_new - V_old) Vdd^2`` for 1D buses
  and 2D bond grids (:func:`build_1d_ct_matrix`, :func:`build_2d_ct_matrix`).
* :func:`link_bit_statistics`: per-lane toggle activity and C_T energy of *real* weights on a link
  whose C_T the caller supplies (from the silicon/link characterization), with Bus-Invert costed by
  an explicit :class:`BusInvertCodec` (encoder/decoder energy and delay the caller must give).
* :func:`load_checkpoint_tensor`: read real weights from safetensors; no synthetic fallback.

Provenance rules: real-weight functions raise when the checkpoint is missing unless the caller
passes ``allow_synthetic=True``, and every result says where its bits came from. The legacy
``measure_bus_activity`` / ``evaluate_ct_matrix_bus`` generators are synthetic by construction and
say so in their results.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np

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
    # Where the bits came from. measure_bus_activity draws i.i.d. Gaussian weights through an
    # approximate code mapping, so its results are always "synthetic_gaussian".
    source: str = "synthetic_gaussian"


@dataclass(frozen=True)
class BusInvertCodec:
    """Cost of a Bus-Invert encoder/decoder pair, supplied by the caller (e.g. from SPICE).

    ``energy_fj_per_group_beat``: encoder (XOR, majority/popcount, polarity XOR) + decoder + the
    previous-word state register, per BI group per transmitted beat. ``delay_ps``: added to the
    link's critical path. There is deliberately no default: Bus-Invert is never free.
    """

    energy_fj_per_group_beat: float
    delay_ps: float
    source: str = ""

    def __post_init__(self) -> None:
        if self.energy_fj_per_group_beat < 0 or self.delay_ps < 0:
            raise ValueError("BusInvertCodec energy and delay must be >= 0")


def _require_codec(coding: str, bus_invert: Optional[BusInvertCodec]) -> None:
    if coding == "bus_invert" and bus_invert is None:
        raise ValueError(
            "coding='bus_invert' needs the encoder/decoder cost: pass bus_invert=BusInvertCodec("
            "energy_fj_per_group_beat=..., delay_ps=..., source=...) from a circuit characterization")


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
    """Switching alpha_01 and 1D/2D Miller factors of a *synthetic* stream (legacy).

    Bits come from i.i.d. Gaussian weights mapped through ``_sample_quantized_bits`` (an index code
    for "nvfp4" and an approximate code for "mxfp8", no block scales). The result's ``source`` is
    ``"synthetic_gaussian"``. For real weights use :func:`link_bit_statistics`.
    """
    bits = _sample_quantized_bits(precision, n_words=n_words, seed=seed)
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


def _round_to_grid_rne(x: np.ndarray, grid: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Index into an ascending grid of magnitudes: round to nearest, ties to the even code, saturate at the top.

    Exact for inputs that are exactly representable in float64 (e.g. BF16 / FP32 values times powers of two):
    a tie is detected as two equal distances, never by tolerance.
    """
    v = np.minimum(np.asarray(x, dtype=np.float64), grid[-1])            # satfinite
    hi = np.clip(np.searchsorted(grid, v, side="left"), 0, len(grid) - 1)
    lo = np.clip(hi - 1, 0, len(grid) - 1)
    d_lo = v - grid[lo]
    d_hi = grid[hi] - v
    take_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((codes[hi] & 1) == 0)) | (lo == hi)
    return np.where(take_hi, hi, lo)


def _e4m3_grid() -> Tuple[np.ndarray, np.ndarray]:
    """All non-negative finite FP8-E4M3 (OCP, bias 7) codes 0..126 and their values (code 127 is NaN)."""
    codes = np.arange(0, 127, dtype=np.uint8)
    exp = (codes >> 3) & 0x0F
    mant = codes & 0x07
    vals = np.where(exp == 0, (2.0 ** -6) * (mant / 8.0),
                    (2.0 ** (exp.astype(np.int32) - 7)) * (1.0 + mant / 8.0))
    return codes, vals


_E4M3_CODES, _E4M3_VALS = _e4m3_grid()


def _quantize_fp8_e4m3_positive(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Non-negative values to FP8-E4M3 codes with round-to-nearest-even and saturation at 448
    (the NVIDIA ``cvt.rn.satfinite`` conversion)."""
    idx = _round_to_grid_rne(np.abs(np.asarray(values, dtype=np.float64)), _E4M3_VALS, _E4M3_CODES)
    return _E4M3_CODES[idx], _E4M3_VALS[idx]


def _sample_block_nvfp4_bits(
    n_words: int = 8192,
    seed: int = 42,
    global_scale: bool = True,
) -> Tuple[np.ndarray, int]:
    """Synthetic block-scaled NVFP4 bitstream (Gaussian weights with periodic outlier channels).

    Synthetic by construction (legacy figures). Returns ``(nibble_bits, logical_payload_bits)``:
    per 16-weight block, 16 E2M1 nibbles then the two nibbles of the FP8-E4M3 block scale.
    """
    rng = np.random.default_rng(seed)
    n_blocks = max(1, (n_words + 15) // 16)
    n_weights = n_blocks * 16
    chan_idx = np.arange(n_weights) % 64
    is_outlier = np.isin(chan_idx, (5, 19, 37, 53))
    scales = np.where(is_outlier, 1.40, 0.35)
    block_gain = rng.uniform(0.75, 1.35, size=(n_blocks, 1))
    w = (rng.normal(0.0, 1.0, size=n_weights) * scales).reshape(n_blocks, 16) * block_gain
    return _nvfp4_stream_bits(nvfp4_quantize(w, global_scale=global_scale)), n_blocks * 16 * 4


# ---- exact block-scaled formats ------------------------------------------------------

_E2M1_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_E2M1_CODES = np.arange(len(_E2M1_MAGS), dtype=np.uint8)              # magnitude code = index (LSB = mantissa)
_E2M1_MAX = 6.0          # largest E2M1 magnitude
_E4M3_MAX = 448.0        # largest finite FP8-E4M3 value
_E4M3_EMAX = 8           # exponent of the largest E4M3 power of two (2^8 = 256 <= 448)
_NVFP4_BLOCK = 16        # NVFP4: one FP8-E4M3 scale per 16 elements
_MX_BLOCK = 32           # OCP MX: one E8M0 scale per 32 elements


@dataclass(frozen=True)
class NVFP4Encoded:
    """NVFP4 tensor: E2M1 element codes, FP8-E4M3 block scales and the FP32 global scale."""

    element_codes: np.ndarray    # uint8 (n_blocks, 16): bit3 = sign, bits2..0 = E2M1 magnitude index
    scale_codes: np.ndarray      # uint8 (n_blocks,): E4M3 codes of the block scales
    scale_values: np.ndarray     # float64 (n_blocks,): decoded block scales
    global_scale: float          # FP32 per-tensor scale (1.0 when the two-level scale is disabled)
    n: int                       # elements before padding


def nvfp4_quantize(weights: np.ndarray, *, global_scale: bool = True) -> NVFP4Encoded:
    """Quantize to NVFP4 with the two-level scale used by NVIDIA ModelOpt / TensorRT.

    ``s_global = amax(|W|) / (6 * 448)`` (FP32, per tensor); per 16-element block
    ``s_block = E4M3(amax_block / (6 * s_global))``; elements ``E2M1(w / (s_block * s_global))``
    (round to nearest). ``global_scale=False`` reproduces the single-level variant
    (``s_block = E4M3(amax_block / 6)``), whose block scales mostly fall into E4M3 subnormals for
    typical weight magnitudes.
    """
    flat = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = int(flat.size)
    if n == 0:
        raise ValueError("weights tensor must be non-empty")
    n_blocks = (n + _NVFP4_BLOCK - 1) // _NVFP4_BLOCK
    pad = n_blocks * _NVFP4_BLOCK - n
    blocks = (np.pad(flat, (0, pad)) if pad else flat).reshape(n_blocks, _NVFP4_BLOCK)
    amax_t = float(np.max(np.abs(flat)))
    gs = amax_t / (_E2M1_MAX * _E4M3_MAX) if (global_scale and amax_t > 0.0) else 1.0
    blk_amax = np.max(np.abs(blocks), axis=1)
    sc_codes, sc_vals = _quantize_fp8_e4m3_positive(blk_amax / (_E2M1_MAX * gs))
    safe = np.where(sc_vals > 0.0, sc_vals, 1.0)                        # an all-zero block keeps scale 0
    wn = np.where(sc_vals[:, None] > 0.0, blocks / (safe[:, None] * gs), 0.0)
    mag = _round_to_grid_rne(np.abs(wn), _E2M1_MAGS, _E2M1_CODES).astype(np.uint8)
    sign = ((wn < 0.0) & (mag > 0)).astype(np.uint8) << 3
    return NVFP4Encoded(element_codes=(sign | mag).astype(np.uint8), scale_codes=sc_codes.astype(np.uint8),
                        scale_values=sc_vals, global_scale=float(gs), n=n)


def nvfp4_dequantize(enc: NVFP4Encoded) -> np.ndarray:
    mags = _E2M1_MAGS[enc.element_codes & 0x07]
    sign = np.where(enc.element_codes & 0x08, -1.0, 1.0)
    return (sign * mags * enc.scale_values[:, None] * enc.global_scale).reshape(-1)[: enc.n]


def _nvfp4_stream_bits(enc: NVFP4Encoded) -> np.ndarray:
    """Nibble stream: 16 element nibbles, then low and high nibble of the block scale, per block."""
    lo = (enc.scale_codes & 0x0F)[:, None]
    hi = ((enc.scale_codes >> 4) & 0x0F)[:, None]
    nib = np.concatenate([enc.element_codes, lo, hi], axis=1).reshape(-1)
    return ((nib[:, None] >> np.arange(4, dtype=np.uint8)[None, :]) & 1).astype(np.uint8)


def mxfp8_quantize(weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """OCP MX FP8-E4M3: per 32 elements ``X = 2^(floor(log2 amax) - 8)`` (E8M0), elements E4M3(w / X).

    Element magnitudes above 448 after scaling saturate to 448. Returns ``(element_codes, scale_exponents)``
    where ``scale_exponents`` are the unbiased E8M0 exponents.
    """
    flat = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = int(flat.size)
    if n == 0:
        raise ValueError("weights tensor must be non-empty")
    nb = (n + _MX_BLOCK - 1) // _MX_BLOCK
    pad = nb * _MX_BLOCK - n
    blocks = (np.pad(flat, (0, pad)) if pad else flat).reshape(nb, _MX_BLOCK)
    amax = np.max(np.abs(blocks), axis=1)
    with np.errstate(divide="ignore"):
        e = np.where(amax > 0, np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - _E4M3_EMAX, -127.0)
    e = np.clip(e, -127.0, 127.0)
    wn = np.clip(blocks / (2.0 ** e)[:, None], -_E4M3_MAX, _E4M3_MAX).reshape(-1)[:n]
    codes_pos = _quantize_fp8_e4m3_positive(np.abs(wn))[0].astype(np.uint8)
    sign = np.where((wn < 0.0) & (codes_pos > 0), np.uint8(0x80), np.uint8(0))
    return (sign | codes_pos).astype(np.uint8), e.astype(np.int16)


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
    bus_invert: Optional[BusInvertCodec] = None,
) -> Dict[str, float]:
    """C_T energy, Miller coupling, delay and ADE of a packed beat stream on a 45 nm preset link (legacy).

    Wire parasitics and delays come from the silicon package (imported here, not at module import,
    so the workload layer does not depend on silicon). Bus-Invert adds the caller's codec energy and
    delay; ``e_ct_ff_per_bit`` stays the wire energy and ``e_total_ff_per_bit`` includes the codec.
    """
    from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
    from silicon.tech_45nm import METAL_LAYERS_45NM, hybrid_bond_parasitics

    _require_codec(coding, bus_invert)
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

    n_groups = 0
    if coding == "bus_invert":
        assert bus_invert is not None
        delay_ps += bus_invert.delay_ps
        n_groups = int(round(tx_stream.shape[1] / float(bi_group_width + 1)))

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
    e_codec_ff_per_bit = 0.0
    if coding == "bus_invert":
        assert bus_invert is not None
        e_codec_ff_per_bit = bus_invert.energy_fj_per_group_beat * n_groups * (n_beats - 1) / logical_bits_tx
    e_total = e_ct_ff_per_bit + e_codec_ff_per_bit
    area_delay_energy_product = area_overhead * delay_ps * e_total

    return {
        "e_ct_ff_per_bit": float(e_ct_ff_per_bit),
        "e_codec_ff_per_bit": float(e_codec_ff_per_bit),
        "e_total_ff_per_bit": float(e_total),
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
    bus_invert: Optional[BusInvertCodec] = None,
) -> Dict[str, Any]:
    """C_T energy, Miller coupling and ADE of a *synthetic* weight stream (legacy; ``source`` says so).

    ``coding="bus_invert"`` requires ``bus_invert=BusInvertCodec(...)``.
    """
    _require_codec(coding, bus_invert)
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

    out: Dict[str, Any] = dict(_evaluate_tx_stream_ct(
        tx_stream=tx_stream,
        total_logical_bits=total_logical_bits,
        raw_n_words=raw_bits.shape[0],
        k_words=k_words,
        n_beats=n_beats,
        topology=topology,
        coding=coding,
        area_overhead=area_overhead,
        bi_group_width=4 if n_word_bits == 4 else 8,
        bus_invert=bus_invert,
    ))
    out["source"] = "synthetic_block_nvfp4" if (precision == "nvfp4" and use_block_nvfp4) else "synthetic_gaussian"
    return out


def _resolve_hf_tensor_key(layer_idx: int, proj_kind: ProjKind) -> str:
    """Map standard transformer projection shorthand to HuggingFace safetensors weight key."""
    if proj_kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return f"model.layers.{layer_idx}.self_attn.{proj_kind}.weight"
    if proj_kind in ("gate_proj", "up_proj", "down_proj"):
        return f"model.layers.{layer_idx}.mlp.{proj_kind}.weight"
    raise ValueError(f"Unsupported proj_kind: {proj_kind}")


def _hf_cache_roots() -> List[Path]:
    roots: List[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


# Bare model names accepted for backward compatibility, mapped to their exact repo ids.
_CANONICAL_REPOS = {"qwen3-0.6b": "Qwen/Qwen3-0.6B", "smollm2-135m": "HuggingFaceTB/SmolLM2-135M"}


def _find_hf_safetensors(model_hint: str, tensor_key: str, revision: Optional[str] = None) -> Optional[Tuple[Path, str]]:
    """Locate the safetensors file holding ``tensor_key`` for an exact model.

    ``model_hint`` is a ``.safetensors`` path, a snapshot directory, an HF repo id ``org/name``, or a bare
    name from ``_CANONICAL_REPOS``. Cache folders must match the repo exactly (``Qwen3-0.6B`` never matches
    ``Qwen3-0.6B-FP8``). Sharded checkpoints are resolved through their index; a shard is only returned
    when the index says it holds the tensor. Cached snapshots are commits: ``revision`` (a sha or its prefix)
    selects one; without it a single cached snapshot is used and several raise. The returned label names the
    commit (``name@sha12``).
    """
    hint = model_hint.strip()
    explicit = Path(hint).expanduser()
    if explicit.is_file() and explicit.suffix == ".safetensors":
        return explicit, explicit.stem
    snapshots: List[Path] = []
    label = hint
    if explicit.is_dir():
        snapshots = [explicit]
        label = explicit.name
    else:
        repo = hint if "/" in hint else _CANONICAL_REPOS.get(hint.lower().replace("_", "-"))
        if repo is None:
            return None
        label = repo.split("/")[-1]
        folder = "models--" + repo.replace("/", "--")
        for root in _hf_cache_roots():
            snap_dir = root / folder / "snapshots"
            if snap_dir.is_dir():
                snapshots += sorted(p for p in snap_dir.iterdir() if p.is_dir())
        if revision is not None:
            snapshots = [p for p in snapshots if p.name.startswith(revision)]
        elif len({p.name for p in snapshots}) > 1:
            raise ValueError(f"{repo}: several cached revisions {sorted({p.name[:12] for p in snapshots})}; pass "
                             "revision=<commit sha> to choose one")
    for snap in snapshots:
        tag = f"{label}@{snap.name[:12]}"
        single = snap / "model.safetensors"
        if single.is_file():
            return single, tag
        idx = snap / "model.safetensors.index.json"
        if idx.is_file():
            shard = json.loads(idx.read_text()).get("weight_map", {}).get(tensor_key)
            if shard and (snap / shard).is_file():
                return snap / shard, tag
    return None


_SAFETENSORS_DTYPES = {
    "BOOL": "?", "I8": "i1", "U8": "u1", "I16": "<i2", "U16": "<u2", "I32": "<i4", "U32": "<u4",
    "I64": "<i8", "U64": "<u8", "F16": "<f2", "F32": "<f4", "F64": "<f8", "BF16": "<u2",
    "F8_E4M3": "u1", "F8_E5M2": "u1", "F8_E8M0": "u1",
    "F8_E4M3FNUZ": "u1", "F8_E5M2FNUZ": "u1",
}


def _bf16_to_float(words: np.ndarray) -> np.ndarray:
    return (np.asarray(words, dtype=np.uint32) << 16).view(np.float32)


def _safetensors_values(words: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return _bf16_to_float(words)
    if dtype == "F8_E8M0":
        return np.where(words == 255, np.nan, np.exp2(words.astype(np.float64) - 127))
    if dtype not in ("F8_E4M3", "F8_E5M2", "F8_E4M3FNUZ", "F8_E5M2FNUZ"):
        return words

    mantissa_bits = 3 if dtype.startswith("F8_E4M3") else 2
    fnuz = dtype.endswith("FNUZ")
    bias = (7 if mantissa_bits == 3 else 15) + fnuz
    exponent = ((words & 0x7F) >> mantissa_bits).astype(np.int16)
    mantissa_mask = (1 << mantissa_bits) - 1
    mantissa = words & mantissa_mask
    fraction = mantissa / (1 << mantissa_bits)
    magnitude = np.where(exponent == 0, np.ldexp(fraction, 1 - bias), np.ldexp(1 + fraction, exponent - bias))
    values = np.where(words & 0x80, -magnitude, magnitude)
    if fnuz:
        return np.where(words == 0x80, np.nan, values)
    if dtype == "F8_E4M3":
        return np.where((words & 0x7F) == 0x7F, np.nan, values)
    nonfinite = np.where(mantissa != 0, np.nan, np.copysign(np.inf, values))
    return np.where(exponent == 31, nonfinite, values)


def _safetensors_header(path: Path) -> Tuple[dict, int]:
    with path.open("rb") as file:
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: missing safetensors header length")
        header_len, = struct.unpack("<Q", prefix)
        if not 0 < header_len <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError(f"{path}: invalid safetensors header length {header_len}")
        header = json.loads(file.read(header_len))
    return header, 8 + header_len


def _safetensors_array(path: Path, key: str, header: dict, data_base: int) -> Tuple[np.ndarray, str]:
    from math import prod

    if key not in header:
        raise KeyError(f"Tensor {key!r} not found in {path}")
    metadata = header[key]
    stored_dtype = metadata["dtype"]
    if stored_dtype not in _SAFETENSORS_DTYPES:
        raise ValueError(f"{path}: tensor {key!r} has unsupported dtype {stored_dtype}")
    dtype = np.dtype(_SAFETENSORS_DTYPES[stored_dtype])
    shape = tuple(metadata["shape"])
    start, end = metadata["data_offsets"]
    if (any(type(n) is not int or n < 0 for n in shape) or not 0 <= start <= end
            or end - start != prod(shape) * dtype.itemsize or data_base + end > path.stat().st_size):
        raise ValueError(f"{path}: invalid data range or shape for tensor {key!r}")
    if start == end:
        return np.empty(shape, dtype=dtype), stored_dtype
    return np.memmap(path, dtype=dtype, mode="r", offset=data_base + start, shape=shape), stored_dtype


def _read_safetensors_2d_slice(
    sf_path: Path,
    tensor_key: str,
    max_weights: int,
    col_major: bool = False,
) -> np.ndarray:
    """Read a bounded float64 slice of a cached numerical tensor."""
    header, data_base = _safetensors_header(sf_path)
    tensor, dtype = _safetensors_array(sf_path, tensor_key, header, data_base)
    if tensor.ndim <= 1:
        selection = tensor.reshape(-1)[:max_weights].reshape(1, -1)
    else:
        rows = tensor.shape[0]
        matrix = tensor.reshape(rows, int(np.prod(tensor.shape[1:])))
        cols = matrix.shape[1]
        if rows == 0 or cols == 0:
            selection = matrix.T if col_major else matrix
        elif col_major:
            n_rows = min(rows, max_weights)
            n_cols = min(cols, (max_weights + n_rows - 1) // n_rows) if n_rows else 0
            selection = matrix[:n_rows, :n_cols].T
        else:
            n_rows = min(rows, max(1, (max_weights + cols - 1) // cols))
            selection = matrix[:n_rows]
    values = _safetensors_values(selection, dtype)
    return np.array(values, dtype=np.float64, order="C", copy=True)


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
    allow_synthetic: bool = False,
    tensor_key: Optional[str] = None,
    revision: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """A 2D slice of a real checkpoint tensor. Missing checkpoint -> FileNotFoundError.

    Only with ``allow_synthetic=True`` is a deterministic heavy-tailed surrogate returned instead, and its
    source label is then ``"synthetic_fallback"``.
    """
    if max_weights < 1:
        raise ValueError(f"max_weights must be >= 1, got {max_weights}")
    key = tensor_key or _resolve_hf_tensor_key(layer_idx, proj_kind)
    found = _find_hf_safetensors(model_hint, key, revision)
    if found is None:
        if allow_synthetic:
            return _synthetic_outlier_surrogate_2d(layer_idx, proj_kind, max_weights, col_major=col_major), \
                "synthetic_fallback"
        raise FileNotFoundError(
            f"checkpoint tensor {key!r} for {model_hint!r}{'@' + revision if revision else ''} not found (searched "
            f"{[str(r) for r in _hf_cache_roots()]}); "
            "download it (huggingface_hub.snapshot_download) or pass allow_synthetic=True to use a labelled surrogate")
    sf_path, model_label = found
    arr_2d = _read_safetensors_2d_slice(sf_path, key, max_weights=max_weights, col_major=col_major)
    stem = key[:-7] if key.endswith(".weight") else key
    return arr_2d, f"{model_label}:{stem}"


def load_real_checkpoint_weights(
    model_hint: str = "Qwen3-0.6B",
    layer_idx: int = 0,
    proj_kind: ProjKind = "q_proj",
    max_weights: int = 65536,
    allow_synthetic: bool = False,
    revision: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Real projection weights (flattened rows, float64) from a cached HF checkpoint (``revision``: commit sha).

    Raises FileNotFoundError when the checkpoint is not available, unless ``allow_synthetic=True``.
    """
    arr_2d, source_label = _load_checkpoint_2d_slice(
        model_hint=model_hint, layer_idx=layer_idx, proj_kind=proj_kind, max_weights=max_weights,
        col_major=False, allow_synthetic=allow_synthetic, revision=revision,
    )
    flat = np.ascontiguousarray(arr_2d, dtype=np.float64).reshape(-1)[:max_weights]
    return flat, source_label


def load_checkpoint_tensor(model_hint: str, tensor_key: str, max_elems: int = 65536,
                           revision: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Any tensor (by its exact safetensors key) from a checkpoint, as a 2D float64 slice. No fallback."""
    return _load_checkpoint_2d_slice(model_hint, max_weights=max_elems, tensor_key=tensor_key, revision=revision)


def quantize_tensor_to_bits(
    weights: np.ndarray,
    precision: PrecisionKind,
    nvfp4_global_scale: bool = True,
    include_scales: bool = True,
) -> Tuple[np.ndarray, int]:
    """Quantize a real tensor to the bit words a link carries, and the logical payload bit count.

    * ``"nvfp4"``: per 16-element block, 16 E2M1 nibbles then the FP8-E4M3 block scale as two nibbles;
      two-level scaling with the FP32 per-tensor global scale (:func:`nvfp4_quantize`) unless
      ``nvfp4_global_scale=False``.
    * ``"mxfp8"``: OCP MX E4M3 bytes; with ``include_scales`` each 32-element block is followed by its
      E8M0 scale byte (bias 127), so scale traffic is counted as for NVFP4.
    * ``"int8"``: per-row (2D+) / per-tensor (1D) symmetric INT8, two's complement.
    * ``"bf16"``: the top 16 bits of float32.

    ``logical_payload_bits`` counts element bits only (scales are overhead on the same link).
    """
    if precision not in ("nvfp4", "mxfp8", "int8", "bf16"):
        raise ValueError(f"Unsupported precision: {precision}")
    w = np.asarray(weights, dtype=np.float64)
    w_flat = w.reshape(-1)
    n_orig = int(w_flat.size)
    if n_orig == 0:
        raise ValueError("weights tensor must be non-empty")
    if precision == "nvfp4":
        bits = _nvfp4_stream_bits(nvfp4_quantize(w_flat, global_scale=nvfp4_global_scale))
        if not include_scales:
            bits = bits.reshape(-1, _NVFP4_BLOCK + 2, 4)[:, :_NVFP4_BLOCK, :].reshape(-1, 4)
        return bits, n_orig * 4
    if precision == "mxfp8":
        codes, exps = mxfp8_quantize(w_flat)
        if include_scales:
            nb = len(exps)
            padded = np.zeros(nb * _MX_BLOCK, dtype=np.uint8)
            padded[:n_orig] = codes
            words = np.concatenate([padded.reshape(nb, _MX_BLOCK), (exps.astype(np.int16) + 127).astype(np.uint8)[:, None]],
                                   axis=1).reshape(-1)
        else:
            words = codes
        n_bits = 8
        idx = words
        logical_payload_bits = n_orig * 8
    elif precision == "int8":
        if w.ndim >= 2:
            amax = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True), 1e-30)
        else:
            amax = max(float(np.max(np.abs(w_flat))), 1e-30)
        q = np.clip(np.round(w / amax * 127.0), -127, 127).astype(np.int8)
        idx = q.reshape(-1).view(np.uint8)
        n_bits = 8
        logical_payload_bits = n_orig * 8
    else:
        idx = (w_flat.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        n_bits = 16
        logical_payload_bits = n_orig * 16
    bits = ((idx[:, None].astype(np.uint32) >> np.arange(n_bits, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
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
    bus_invert: Optional[BusInvertCodec] = None,
) -> Tuple[Dict[str, float], float]:
    """Quantize a 2D weight slice, apply spatial packing + coding, and evaluate C_T on a preset link."""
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
        bus_invert=bus_invert,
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
    bus_invert: Optional[BusInvertCodec] = None,
    allow_synthetic: bool = False,
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    """C_T energy of real checkpoint weights under a packing and a coding, on a 45 nm preset link.

    Raises FileNotFoundError when the checkpoint is not cached (``allow_synthetic=True`` substitutes a
    labelled surrogate). ``coding="bus_invert"`` needs ``bus_invert=BusInvertCodec(...)``.
    """
    _require_codec(coding, bus_invert)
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
        allow_synthetic=allow_synthetic,
        revision=revision,
    )
    if packing == "col_major_bitplane":
        w_eval_2d, source_tensor = _load_checkpoint_2d_slice(
            model_hint=model_hint,
            layer_idx=layer_idx,
            proj_kind=proj_kind,
            max_weights=max_weights,
            col_major=True,
            allow_synthetic=allow_synthetic,
            revision=revision,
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
        bus_invert=bus_invert,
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


# --------------------------------------------------------------------------------------
# Real-weight link statistics for the evaluator
# --------------------------------------------------------------------------------------

_WORD_BITS = {"nvfp4": 4, "mxfp8": 8, "int8": 8, "bf16": 16}


def _pack_beats(bits: np.ndarray, payload_lanes: int, packing: str) -> np.ndarray:
    wb = bits.shape[1]
    if payload_lanes % wb:
        raise ValueError(f"payload_lanes={payload_lanes} must be a multiple of the {wb}-bit word")
    k = payload_lanes // wb
    n_beats = bits.shape[0] // k
    if n_beats < 2:
        raise ValueError("need at least two beats of data")
    words = bits[: n_beats * k].reshape(n_beats, k, wb)
    if packing == "word_contiguous":
        return words.reshape(n_beats, payload_lanes)
    if packing == "bit_plane_msb_grouped":
        return words[:, :, ::-1].transpose(0, 2, 1).reshape(n_beats, payload_lanes)
    raise ValueError(f"packing must be 'word_contiguous' or 'bit_plane_msb_grouped', got {packing!r} "
                     "(for column-major data order pass the transposed weights)")


def link_bit_statistics(
    weights: np.ndarray,
    fmt: str,
    c_t_ff: np.ndarray,
    *,
    payload_lanes: int,
    vdd: float,
    packing: str = "word_contiguous",
    coding: str = "raw",
    bus_invert: Optional[BusInvertCodec] = None,
    bi_group_bits: Optional[int] = None,
    source: str = "",
    nvfp4_global_scale: bool = True,
) -> Dict[str, Any]:
    """Per-lane toggle activity and C_T transition energy of real weights streamed over a link.

    ``weights``: real tensor values (e.g. from :func:`load_checkpoint_tensor`); ``source`` should name them.
    ``fmt``: ``nvfp4`` | ``mxfp8`` | ``int8`` | ``bf16`` (block scales are sent in-band, see
    :func:`quantize_tensor_to_bits`). ``c_t_ff``: the link's ``n x n`` transition-capacitance matrix in fF
    for the *transmitted* lanes (payload plus Bus-Invert flags), e.g. from :func:`build_1d_ct_matrix` /
    :func:`build_2d_ct_matrix` with the silicon characterization's capacitances; shielding is a property of
    that matrix. ``payload_lanes``: data wires per beat. ``vdd`` in volts; energies are in fJ.

    ``coding="bus_invert"`` inverts each ``bi_group_bits`` group (default: the word size, two 8-bit groups
    for BF16) when more than half its lanes would toggle, adds one flag lane per group, and charges
    ``bus_invert`` (required) per group per beat.
    """
    if fmt not in _WORD_BITS:
        raise ValueError(f"fmt must be one of {sorted(_WORD_BITS)}")
    if coding not in ("raw", "bus_invert"):
        raise ValueError("coding must be 'raw' or 'bus_invert' (shielding is expressed in c_t_ff)")
    _require_codec(coding, bus_invert)
    if vdd <= 0:
        raise ValueError("vdd must be > 0")
    bits, logical_bits = quantize_tensor_to_bits(weights, fmt, nvfp4_global_scale=nvfp4_global_scale)  # type: ignore[arg-type]
    payload_frac = logical_bits / float(bits.size)            # element bits / all transmitted data bits
    beats = _pack_beats(bits, payload_lanes, packing)
    n_groups = 0
    if coding == "bus_invert":
        g = bi_group_bits or min(8, _WORD_BITS[fmt])
        if payload_lanes % g:
            raise ValueError(f"payload_lanes={payload_lanes} is not a multiple of bi_group_bits={g}")
        n_groups = payload_lanes // g
        tx = np.concatenate([_apply_bus_invert(beats[:, j * g:(j + 1) * g]) for j in range(n_groups)], axis=1)
    else:
        tx = beats
    c_t = np.asarray(c_t_ff, dtype=np.float64)
    if c_t.shape != (tx.shape[1], tx.shape[1]):
        raise ValueError(f"c_t_ff is {c_t.shape}; the coded stream has {tx.shape[1]} lanes")
    v_old = tx[:-1].astype(np.float64)
    v_new = tx[1:].astype(np.float64)
    trans = v_new - v_old
    e_ct = float(np.sum(compute_ct_transition_energy(v_old, v_new, c_t, vdd=vdd)))
    e_iso = float(np.sum(compute_ct_transition_energy(v_old, v_new, np.diag(np.diag(c_t)), vdd=vdd)))
    n_tx = tx.shape[0] - 1
    logical_tx = payload_lanes * payload_frac * n_tx
    e_codec = (bus_invert.energy_fj_per_group_beat * n_groups * n_tx / logical_tx) if bus_invert is not None and n_groups else 0.0
    per_alpha = np.mean(trans == 1.0, axis=0)
    per_toggle = np.mean(trans != 0.0, axis=0)
    return {
        "source": source or "caller-supplied weights",
        "fmt": fmt,
        "packing": packing,
        "coding": coding,
        "payload_lanes": int(payload_lanes),
        "lanes": int(tx.shape[1]),
        "beats": int(tx.shape[0]),
        "per_lane_alpha_01": per_alpha.tolist(),
        "per_lane_toggle": per_toggle.tolist(),
        "alpha_01": float(np.mean(per_alpha)),
        "toggle_rate": float(np.mean(per_toggle)),
        "payload_fraction": float(payload_frac),
        "e_ct_fj_per_bit": e_ct / logical_tx,
        "e_isolated_fj_per_bit": e_iso / logical_tx,
        "coupling_multiplier": e_ct / max(e_iso, 1e-30),
        "e_codec_fj_per_bit": float(e_codec),
        "e_total_fj_per_bit": e_ct / logical_tx + float(e_codec),
        "codec_delay_ps": float(bus_invert.delay_ps) if (bus_invert is not None and coding == "bus_invert") else 0.0,
        "codec_source": bus_invert.source if (bus_invert is not None and coding == "bus_invert") else "",
        "vdd": float(vdd),
    }

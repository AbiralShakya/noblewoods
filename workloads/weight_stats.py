"""Bit-switching (alpha_01) and 1D vs. 2D spatial neighbor coupling (Miller) statistics.

Quantifies how real quantized LLM weight distributions (NVFP4, MXFP8, INT8, BF16)
drive the ECE 462 1D metal bus energy matrix and 2D 3x3 hybrid-bond grid energy matrix,
and evaluates lightweight bus-invert coding on both topologies.
"""

from dataclasses import dataclass
from typing import Dict, Literal
import numpy as np

PrecisionKind = Literal["nvfp4", "mxfp8", "int8", "bf16"]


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
    if n_bits <= 4:
        # 4-bit word + 1 invert bit = 5 bits (25% wire overhead); invert if Hamming dist > 2
        out = np.zeros((n_words, n_bits + 1), dtype=np.uint8)
        prev = np.zeros(n_bits, dtype=np.uint8)
        for i in range(n_words):
            cur = bits[i]
            hd = int(np.sum(cur ^ prev))
            if hd > (n_bits // 2):
                inv = 1
                tx = 1 - cur
            else:
                inv = 0
                tx = cur
            out[i, :n_bits] = tx
            out[i, n_bits] = inv
            prev = tx
        return out

    # For 8-bit / 16-bit: apply per 8-bit lane
    out = np.zeros((n_words, n_bits + 1), dtype=np.uint8)
    prev = np.zeros(n_bits, dtype=np.uint8)
    for i in range(n_words):
        cur = bits[i]
        hd = int(np.sum(cur ^ prev))
        if hd > (n_bits // 2):
            tx = 1 - cur
            inv = 1
        else:
            tx = cur
            inv = 0
        out[i, :n_bits] = tx
        out[i, n_bits] = inv
        prev = tx
    return out


def measure_bus_activity(
    precision: PrecisionKind,
    use_bus_invert: bool = False,
    n_words: int = 8192,
    seed: int = 42,
) -> BusActivityStats:
    """Measure switching alpha_01 and 1D/2D Miller coupling factors on weight streams."""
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

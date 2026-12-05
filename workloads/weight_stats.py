"""Bit-switching (alpha_01), Lecture 13 C_T matrix, and 1D/2D neighbor coupling statistics.

Quantifies how real quantized LLM weight distributions (block-scaled NVFP4, MXFP8,
INT8, BF16) drive the ECE 462 Lecture 13 capacitive bus energy matrix
E_Tran = (V^new)^T C_T (V^new - V^old) on 1D metal buses and 2D hybrid-bond grids,
and compares raw transmission against bus-invert and V-S-G-S-V-S / checkerboard shielding.
"""

from dataclasses import dataclass
from typing import Dict, Literal, Tuple
import numpy as np

from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
from silicon.tech_45nm import METAL_LAYERS_45NM, hybrid_bond_parasitics

PrecisionKind = Literal["nvfp4", "mxfp8", "int8", "bf16"]
BusTopologyKind = Literal["1d_m6", "1d_m8", "2d_hb_4um", "2d_hb_2um"]
BusCodingKind = Literal["raw", "bus_invert", "vsgsvs_shield"]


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

    amax = np.maximum(np.max(np.abs(w_blocks), axis=1), 1e-4)
    scale_codes, scale_vals = _quantize_fp8_e4m3_positive(amax / 6.0)
    w_norm = w_blocks / scale_vals[:, None]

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
        elif coding == "bus_invert" and n_word_bits == 4:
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
        elif coding == "bus_invert" and n_word_bits == 4:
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

    frac_words_used = (n_beats * k_words) / float(raw_bits.shape[0])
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

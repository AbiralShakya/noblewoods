"""Standalone CPU-only weight quantization, C_T packing & bus-invert analysis for Della Qwen4-35B-A3B.

Reads sampled attention, GDN/Gated DeltaNet, MoE router, and routed/shared expert slices directly
from `/scratch/gpfs/GOENKA/as0714/models/Qwen4-35B-A3B` via safetensors mmap (never loading the
entire ~70 GB checkpoint at once or requesting GPUs). Outputs a compact JSON summary table.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _fp8_e4m3_positive_lut() -> Tuple[np.ndarray, np.ndarray]:
    codes = np.arange(1, 127, dtype=np.uint8)
    exp = (codes >> 3) & 0x0F
    mant = codes & 0x07
    vals = np.where(
        exp == 0,
        (2.0 ** -6) * (mant / 8.0),
        (2.0 ** (exp.astype(np.int32) - 7)) * (1.0 + mant / 8.0),
    )
    return codes, vals


_FP8_CODES, _FP8_VALS = _fp8_e4m3_positive_lut()
_POPCOUNT_256 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def build_1d_ct_matrix(n_wires: int, c_l_ff: float, c_i_ff: float, shielded: bool = False) -> np.ndarray:
    c_t = np.zeros((n_wires, n_wires), dtype=np.float64)
    if shielded:
        np.fill_diagonal(c_t, c_l_ff + 2.0 * c_i_ff)
        return c_t
    for i in range(n_wires):
        deg = int(i > 0) + int(i < n_wires - 1)
        c_t[i, i] = c_l_ff + deg * c_i_ff
        if i > 0:
            c_t[i, i - 1] = -c_i_ff
        if i < n_wires - 1:
            c_t[i, i + 1] = -c_i_ff
    return c_t


def build_2d_ct_matrix(rows: int, cols: int, c_self_ff: float, c_ax_ff: float, c_diag_ff: float, shielded: bool = False) -> np.ndarray:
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
                        is_ax = (abs(dr) + abs(dc) == 1)
                        cap = c_ax_ff if is_ax else c_diag_ff
                        diag += cap
                        if not (shielded and is_ax):
                            c_t[u, v] = -cap
            c_t[u, u] = diag
    return c_t


def _quantize_fp8_pos(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    clipped = np.clip(vals.astype(np.float64), 1.0 / 512.0, 448.0)
    idx = np.argmin(np.abs(clipped[:, None] - _FP8_VALS[None, :]), axis=1)
    return _FP8_CODES[idx], _FP8_VALS[idx]


def quantize_to_bits(w_arr: np.ndarray, precision: str) -> Tuple[np.ndarray, int]:
    arr = np.asarray(w_arr, dtype=np.float64)
    flat = arr.reshape(-1)
    if precision == "nvfp4":
        n_blk = flat.size // 16
        wb = flat[: n_blk * 16].reshape(n_blk, 16)
        amax = np.maximum(np.max(np.abs(wb), axis=1), 1e-6)
        sc_codes, sc_vals = _quantize_fp8_pos(amax / 6.0)
        wn = wb / sc_vals[:, None]
        mags = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        mc = np.argmin(np.abs(np.abs(wn)[..., None] - mags[None, None, :]), axis=-1).astype(np.uint8)
        sb = (wn < 0.0).astype(np.uint8) << 3
        qn = sb | mc
        stream = np.concatenate([qn, (sc_codes & 0x0F)[:, None], ((sc_codes >> 4) & 0x0F)[:, None]], axis=1).reshape(-1)
        bits = ((stream[:, None] >> np.arange(4, dtype=np.uint8)[None, :]) & 1).astype(np.uint8)
        return bits, n_blk * 64
    if precision == "mxfp8":
        n_blk = max(1, flat.size // 32)
        wb = flat[: n_blk * 32].reshape(n_blk, 32)
        amax = np.maximum(np.max(np.abs(wb), axis=1), 1e-6)
        exp_sc = np.clip(np.ceil(np.log2(amax / 448.0)), -20, 20)
        sc_vals = np.maximum(2.0 ** exp_sc, 1e-12)
        wn = wb / sc_vals[:, None]
        codes, _ = _quantize_fp8_pos(np.abs(wn).reshape(-1))
        sign = ((wn.reshape(-1) < 0.0).astype(np.uint8)) << 7
        stream = (sign | codes).reshape(-1)
        bits = ((stream[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1).astype(np.uint8)
        return bits, n_blk * 32 * 8
    if precision == "int8":
        if arr.ndim >= 2:
            rows = arr.reshape(arr.shape[0], -1)
            amax = np.maximum(np.max(np.abs(rows), axis=1, keepdims=True), 1e-6)
            q = np.clip(np.round(rows / (amax / 127.0)), -127, 127).astype(np.int8).reshape(-1)
        else:
            amax = max(float(np.max(np.abs(flat))), 1e-6)
            q = np.clip(np.round(flat / (amax / 127.0)), -127, 127).astype(np.int8)
        u = q.view(np.uint8)
        bits = ((u[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1).astype(np.uint8)
        return bits, u.size * 8
    f32 = flat.astype(np.float32).view(np.uint32)
    u16 = (f32 >> 16).astype(np.uint16)
    bits = ((u16[:, None] >> np.arange(16, dtype=np.uint16)[None, :]) & 1).astype(np.uint8)
    return bits, u16.size * 16


def apply_bus_invert(bits: np.ndarray) -> np.ndarray:
    n_words, n_bits = bits.shape
    out = np.zeros((n_words, n_bits + 1), dtype=np.uint8)
    prev = np.zeros(n_bits, dtype=np.uint8)
    thresh = n_bits // 2
    for i in range(n_words):
        cur = bits[i]
        if int(np.sum(cur ^ prev)) > thresh:
            tx = 1 - cur
            out[i, :n_bits] = tx
            out[i, n_bits] = 1
        else:
            tx = cur
            out[i, :n_bits] = tx
        prev = tx
    return out


def eval_packing_matrix(w_arr: np.ndarray, precision: str, topology: str, packing: str, coding: str) -> Dict[str, float]:
    bits, total_logical_bits = quantize_to_bits(w_arr, precision)
    nb = bits.shape[1]
    k_words = 64 // nb
    n_beats = bits.shape[0] // k_words
    ws = bits[: n_beats * k_words].reshape(n_beats, k_words, nb)

    if packing == "word_contiguous":
        if coding == "bus_invert":
            lanes = []
            for j in range(k_words):
                if nb == 16:
                    lanes.append(apply_bus_invert(ws[:, j, :8]))
                    lanes.append(apply_bus_invert(ws[:, j, 8:]))
                else:
                    lanes.append(apply_bus_invert(ws[:, j, :]))
            tx = np.concatenate(lanes, axis=1)
            ovh = 1.25 if nb == 4 else 1.125
        else:
            tx = ws.reshape(n_beats, 64)
            ovh = 2.0 if coding == "vsgsvs_shield" else 1.0
    else:
        # bit_plane_msb_grouped: bits ordered MSB->LSB across k_words
        bp = np.transpose(ws, (0, 2, 1))[:, ::-1, :].reshape(n_beats, 64)
        if coding == "bus_invert":
            tx = np.concatenate([apply_bus_invert(bp[:, g * 8 : (g + 1) * 8]) for g in range(8)], axis=1)
            ovh = 1.125
        else:
            tx = bp
            ovh = 2.0 if coding == "vsgsvs_shield" else 1.0

    if topology == "1d_m6":
        c_t = build_1d_ct_matrix(tx.shape[1], 82.0, 58.0, shielded=(coding == "vsgsvs_shield"))
    else:
        # 4um hybrid bond: C_self=2.216 fF, C_ax=0.575 fF, C_diag=0.14375 fF (M6 stub=0.198*2=0.396 -> self+stub)
        c_t = build_2d_ct_matrix(8, tx.shape[1] // 8, 2.216 + 0.396, 0.575, 0.14375, shielded=(coding == "vsgsvs_shield"))

    v_old = tx[:-1].astype(np.float64)
    v_new = tx[1:].astype(np.float64)
    dv = v_new - v_old
    e_ct = float(np.sum(v_new * (dv @ c_t.T)))
    e_iso = float(np.sum(v_new * (dv * np.diag(c_t)[None, :])))
    frac = (n_beats * k_words) / float(bits.shape[0])
    l_bits = total_logical_bits * frac * ((n_beats - 1) / float(n_beats))
    return {
        "e_ct_ff_per_bit": e_ct / l_bits,
        "coupling_multiplier": e_ct / max(e_iso, 1e-12),
        "alpha_01": float(np.mean(dv == 1.0)),
        "wire_overhead": ovh,
    }


def _select_sample_tensors(index_path: Path) -> List[Tuple[str, str]]:
    idx = json.loads(index_path.read_text())
    wmap: Dict[str, str] = idx["weight_map"]
    picks: List[Tuple[str, str]] = []
    # Categorize layers cleanly: DeltaNet/GDN, Attention/QSA, Router, Routed/Shared Experts
    want_patterns = [
        ("attn_proj", ["self_attn.q_proj.weight", "self_attn.o_proj.weight"]),
        ("gdn_deltanet", ["linear_attn.in_proj_qkv.weight", "linear_attn.out_proj.weight", "deltanet"]),
        ("moe_router", ["mlp.gate.weight", "shared_expert_gate.weight"]),
        ("moe_shared_expert", ["mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"]),
        ("moe_routed_expert", ["experts.0.gate_proj.weight", "experts.0.down_proj.weight", "experts.7.up_proj.weight"]),
    ]
    matched_by_cat: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for k, shard in wmap.items():
        if "layers." not in k or not k.endswith(".weight"):
            continue
        for cat, pats in want_patterns:
            if any(p in k for p in pats) and len(matched_by_cat[cat]) < 3:
                matched_by_cat[cat].append((k, shard))
                break
        if all(len(v) >= 2 for v in matched_by_cat.values()) and len(matched_by_cat) == len(want_patterns):
            break
    for cat in want_patterns:
        picks.extend(matched_by_cat[cat[0]])
    return picks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/scratch/gpfs/GOENKA/as0714/models/Qwen4-35B-A3B")
    parser.add_argument("--out-json", default="della_qwen4_real_weights.json")
    parser.add_argument("--max-weights", type=int, default=65536)
    args = parser.parse_args()

    from safetensors import safe_open
    import torch

    model_dir = Path(args.model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Expected shard index at {index_path}")

    picks = _select_sample_tensors(index_path)
    by_shard: Dict[str, List[str]] = defaultdict(list)
    for key, shard in picks:
        by_shard[shard].append(key)

    rows: List[Dict[str, Any]] = []
    for shard, keys in by_shard.items():
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for key in keys:
                t = f.get_tensor(key)
                flat = t.to(torch.float32).numpy()
                if flat.size > args.max_weights and flat.ndim >= 2:
                    r_take = max(1, args.max_weights // flat.shape[1])
                    arr = flat[:r_take, : flat.shape[1]]
                    if arr.size > args.max_weights:
                        arr = arr.reshape(-1)[: args.max_weights]
                else:
                    arr = flat.reshape(-1)[: args.max_weights]
                for prec in ("nvfp4", "mxfp8", "int8", "bf16"):
                    for topo in ("1d_m6", "2d_hb_4um"):
                        for pack in ("word_contiguous", "bit_plane_msb_grouped"):
                            for cod in ("raw", "bus_invert"):
                                metrics = eval_packing_matrix(arr, prec, topo, pack, cod)
                                rows.append({
                                    "tensor": key,
                                    "shape": list(t.shape),
                                    "precision": prec,
                                    "topology": topo,
                                    "packing": pack,
                                    "coding": cod,
                                    **metrics,
                                })

    Path(args.out_json).write_text(json.dumps({"model_dir": str(model_dir), "n_tensors": len(picks), "rows": rows}, indent=2))
    print(f"Wrote {len(rows)} evaluations across {len(picks)} Qwen4-35B-A3B tensors to {args.out_json}")


if __name__ == "__main__":
    main()

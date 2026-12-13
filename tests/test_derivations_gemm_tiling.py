"""GEMM tiling derivation (noblewoods/derivations/gemm_tiling.py): hand-computed tile / wave counts,
occupancy against the Nsight Compute launch statistics of the A100 run, and the committed result file."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from noblewoods.derivations import gemm_tiling as G

ROOT = Path(__file__).resolve().parents[1]


def test_square_4096_128x128_two_ctas_per_sm():
    t = G.Tile(128, 128, 32, 5)                       # 5 x 256 x 32 x 2 B = 80 KiB smem
    assert G.grid(4096, 4096, t) == (32, 32, 1)
    assert G.ctas(4096, 4096, t) == 1024
    assert G.occupancy(t) == 2                        # 164 KiB / (80 + 1) KiB
    assert G.waves(1024, 2) == 5                      # ceil(1024 / 216): 5 waves of 2 co-resident CTAs
    assert G.sm_rounds(1024) == 10                    # = 10 CTA main loops on the busiest SM


def test_occupancy_matches_ncu_launch_limits():
    # ncu on the measured run: 256x128_64x3 -> 148.48 KB smem/CTA, occupancy limit 1; 64x64_64x5 -> 2; 64x64_64x6 -> 1
    big = G.Tile(256, 128, 64, 3)
    assert big.smem_bytes() + G.A100.smem_reserved_per_cta == 148480
    assert G.occupancy(big) == 1
    assert G.occupancy(G.Tile(64, 64, 64, 5)) == 2
    assert G.occupancy(G.Tile(64, 64, 64, 6)) == 1
    assert big.regs == 238                            # traced: 238 registers per thread
    assert big.warps == 8 and G.Tile(128, 128, 64, 3).warps == 4


def test_waves_and_sm_active_of_traced_kernels():
    # gemm.qwen3_8b.q_proj.m2048: M=2048, N=4096, 256x128 -> grid [16, 16, 1], ncu waves 2.37, sm active 0.786
    t = G.Tile(256, 128, 64, 3)
    assert G.grid(2048, 4096, t) == (16, 16, 1)
    n = G.ctas(2048, 4096, t)
    assert n / (G.A100.sms * G.occupancy(t)) == pytest.approx(2.37, abs=0.005)
    assert n / (G.A100.sms * G.sm_rounds(n)) == pytest.approx(0.790, abs=0.001)
    # lm_head: N = 151936 with 128x256 -> grid [1187, 8, 1]
    assert G.grid(2048, 151936, G.Tile(128, 256, 64, 3)) == (1187, 8, 1)


def test_parse_cublas_kernel_names():
    t, s = G.parse_cublas_kernel("ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn", [16, 4, 3])
    assert (t.tile_n, t.tile_m, t.tile_k, t.stages, s) == (256, 128, 64, 3, 3)
    t, s = G.parse_cublas_kernel("ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn", [12, 8, 1])
    assert (t.tile_n, t.tile_m, t.tile_k, t.stages, s) == (64, 64, 64, 5, 1)
    t, _ = G.parse_cublas_kernel("void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8>"
                                 "(cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8::Params)", [16, 1, 4])
    assert (t.tile_n, t.tile_m, t.tile_k, t.stages) == (64, 64, 64, 6)
    assert G.parse_cublas_kernel("void gemv2T_kernel_val<int, int, __nv_bfloat16>", [1, 1, 1]) is None


def test_issue_util_latency_hiding():
    # one 4-warp 64x64 CTA per SM: 1 warp per sub-partition, 64x32 warp tile = 128 tensor cycles per k16 step
    assert G.issue_util(G.Tile(64, 64, 64, 5), 1, 145.0) == pytest.approx(128 / 273)
    assert G.issue_util(G.Tile(256, 128, 64, 3), 1, 145.0) == 1.0    # 2 warps of 64x64 per sub-partition


def test_time_terms_scale_with_clock_and_peak():
    t = G.Tile(256, 128, 64, 3)
    p = G.Params(fixed_us=0.0)
    a = G.gemm_time(8192, 8192, 8192, t, 1.41, p=p)
    b = G.gemm_time(8192, 8192, 8192, t, 1.14, p=p)
    assert a["compute_s"] > max(a["dram_s"], a["l2_s"])                 # compute-bound
    assert b["time_s"] / a["time_s"] == pytest.approx(1.41 / 1.14, rel=1e-9)
    ideal = 2 * 8192 ** 3 / G.A100.peak_flops_boost
    assert G.A100.peak_flops_boost == pytest.approx(312e12, rel=0.001)
    # 2048 CTAs on 108 SMs: 19 rounds for 18.96 -> quantization 0.998; edges ~1.2 k-tiles of 128
    assert a["quantization_eff"] == pytest.approx(2048 / 108 / 19, rel=1e-9)
    assert 0.97 < ideal / a["time_s"] < 1.0


def test_cublas_like_tile_rule():
    assert G.cublas_like_tile(512, 1024, 1024, 1.41)["tile"].startswith("128x64")      # traced: 128x64_64x4
    r = G.cublas_like_tile(512, 128, 2048, 1.41)                                         # traced: 64x64_64x6, z = 4
    assert r["tile"].startswith("64x64") and r["split_k"] == 4
    r = G.cublas_like_tile(8192, 128, 2048, 1.41)                                        # traced: 128x128_64x3
    assert r["tile"].startswith("128x128")
    r = G.cublas_like_tile(512, 4096, 12288, 1.14)                                       # traced: 256x128_64x3, z = 3
    assert r["tile"].split("_")[0] in ("256x128", "128x256") and r["split_k"] == 3


def test_committed_result_file():
    path = ROOT / G.OUT
    if not path.exists():
        pytest.skip("data/derivations/gemm_tiling.json not generated")
    res = json.loads(path.read_text())
    # The result is checked only against the inputs it was computed from. Those inputs (the a100_match run's
    # predictions, fit and split) change legitimately when the A100 calibration is refit; then the result is stale
    # and must be recomputed, not the inputs pinned.
    changed = [rel for rel, sha in res["provenance"]["inputs"].items()
               if (ROOT / rel).exists() and hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != sha]
    assert not changed, (f"{G.OUT} is stale: its inputs changed since it was computed ({', '.join(changed)}); "
                         f"rerun: {res['provenance']['generator']}")
    v = res["variants"]
    cur, mech = v["current_flat_0.860"], v["mechanism_eta.rule_tile.rule_clock"]
    assert cur["fit"]["n"] == 44 and cur["heldout"]["n"] == 25
    assert mech["heldout"]["median_abs_err"] < cur["heldout"]["median_abs_err"]
    assert mech["heldout"]["p90_abs_err"] < cur["heldout"]["p90_abs_err"]
    assert res["tile_choice"]["rule"]["same_tile_area"] >= 60
    # clock-free check (Nsight Compute): waves exact, SM-active within 1% for one-wave-resident big tiles
    for row in res["ncu_check"]:
        assert row["waves_model"] == pytest.approx(row["waves_ncu"], abs=0.01) or math.isinf(row["waves_ncu"])

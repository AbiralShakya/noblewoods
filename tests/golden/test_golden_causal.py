"""Golden causal-attention tests: a masked GEMM stated as its full tile range is charged for the
work it computes, not for the square.

Every expected number below is worked out by hand from the contract (noblewoods/ir.py: Op.flops is
the work; m, n, k, count the GEMM shape). None is copied from the implementation. If one of these
fails, the disagreement is a finding: see docs/GOLDEN_TESTS.md, don't edit the number.

Contract used here
------------------
* A causal QK^T over q_len = kv_len = T queries and keys with head dim D is stated as the shape
  m = T, n = T, k = D (the tile range a kernel iterates) with the triangle's FLOPs
  2 * D * T (T + 1) / 2 (the diagonal included), as validation/gpu/bench/cases.py states it.
  FlashAttention / cuDNN skip the fully masked tiles, so the op computes
  frac = flops / (2 m n k count) of its shape.
* mapper "ideal": cycles = MACs / (R * C * MACs/PE/cycle), MACs = flops / 2.
* mapper "analytic", weight-stationary systolic R x C, folds pipelined:
  folds = ceil(K / R) * ceil(N / C), each streaming M rows; stationary load R cycles per fold;
  cycles = folds * max(M, R) + (R - 1) + (C - 1) for the full shape, times frac for a masked one,
  and never below the ideal cycles.
* time = cycles / f when compute bound (operands here are in a fast SRAM).

Hardware ("golden_causal")
--------------------------
mxu : systolic 128 x 128, 1.0 GHz, bf16 1 MAC/PE/cycle, weight-stationary, folds pipelined
sram: 64 MiB, 1e15 B/s (memory never binds), 0.25 pJ/bit, stream_efficiency 1.0
T = 1024, D = 128, one head:
  shape cycles  = 8 folds x max(1024, 128) + 254 = 8446
  frac          = (1024 x 1025 / 2) / (1024 x 1024) = 524800 / 1048576 = 0.50048828125
  analytic      = 8446 x frac = 4227.1240234375 cycles (> ideal)
  ideal         = 2 x 128 x 524800 / 2 / 16384 = 4100 cycles
  the dense (non-causal) op: analytic 8446 cycles, ideal 8192 cycles
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

T, D = 1024, 128
PAIRS = T * (T + 1) / 2          # 524800
NS = 1e-9


def exact(v: float):
    """Hand-computed value; only float rounding is tolerated."""
    return pytest.approx(v, rel=1e-9, abs=0.0)


def causal_hw() -> HardwareSpec:
    return HardwareSpec(
        name="golden_causal",
        compute=[ComputeUnit(name="mxu", kind="systolic", count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5},
                             accumulator_fmt={"bf16": "fp32"}, dataflow="weight_stationary",
                             fold_pipelining="pipelined", source="golden: mxu")],
        memory=[MemoryLevel(name="sram", capacity_bytes=64 * 2**20, bandwidth_bytes_per_s=1e15,
                            energy_pj_per_bit=0.25, stream_efficiency=1.0, latency_ns=0.0, source="golden: sram")],
    ).validate()


def qk(causal: bool) -> Workload:
    pairs = PAIRS if causal else float(T * T)
    q = Tensor("q", "activation", T * D * 2, "bf16", False)
    k = Tensor("k", "activation", T * D * 2, "bf16", False)
    s = Tensor("s", "activation", pairs * 2, "bf16", False)
    op = Op("qk", "matmul", "prefill", 2.0 * D * pairs, "bf16",
            (Access(q, q.bytes), Access(k, k.bytes), Access(s, 0.0, s.bytes)), m=T, n=T, k=D, count=1)
    return Workload("golden_causal", "prefill", 1, T, T, [op])


def compute_s(causal: bool, mapper: str) -> float:
    r = evaluate(causal_hw(), qk(causal), mapper=mapper, exclude_terms=("static_power", "launch", "thermal"))
    return r.ops[0].terms_s["compute:mxu"]


def test_causal_gemm_is_charged_its_triangle():
    assert compute_s(True, "analytic") == exact(8446 * 524800 / 1048576 * NS)
    assert compute_s(True, "ideal") == exact(4100 * NS)


def test_dense_gemm_is_unchanged():
    assert compute_s(False, "analytic") == exact(8446 * NS)
    assert compute_s(False, "ideal") == exact(8192 * NS)


def test_causal_is_about_half_the_dense_square_for_every_mapper():
    for mapper in ("analytic", "ideal"):
        assert compute_s(True, mapper) / compute_s(False, mapper) == pytest.approx(0.5, abs=0.01)

"""Findings of the workloads review that land in the evaluator and mappers, one class each.

F6: an expert GEMM's weight is moved by the gather that selects the experts (the gather holds that traffic),
so the GEMM's weight access reads 0 B. Mappers picked operands among accesses with nonzero reads, so the
activation was taken as the weight too and the weight's re-reads were charged to it. ``Access.operand_bytes``
(ir.py) states the bytes the compute consumes; mappers pick and size operands by it (else by read_bytes), and
traffic totals keep read_bytes.

Hand numbers (Qwen3-30B-A3B prefill, S = 8192, int8; a 256 x 256 output-stationary array)
--------------------------------------------------------------------------------------------------------
L0.experts.gate_up: m = 512 rows per expert, n = 2 x 768 = 1536, k = 2048, count = 128 experts (8192 x 8 / 128).
  weight operand  = 128 x 1536 x 2048 x 1 B = 402,653,184 B; activation = 8192 x 8 x 2048 x 1 B = 134,217,728 B
  output-stationary re-reads (analytic mapper docstring): weight (ceil(m / R) - 1) = 1 more pass -> 402,653,184 B;
  activation (ceil(n / C) - 1) = 5 more passes -> 671,088,640 B. Before the fix: the activation's 6 x 134,217,728.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from noblewoods.ir import FORMAT_BITS, Access, Op, Parallelism, Precision, Scenario  # noqa: E402
from noblewoods.mappers import make_mapper  # noqa: E402
from noblewoods.mappers import timeloop as tl  # noqa: E402
from noblewoods.presets import load_preset  # noqa: E402
from noblewoods.run import workload_from_dict, workload_to_dict  # noqa: E402

QWEN3_30B = ROOT / "data" / "model_oracle" / "Qwen__Qwen3-30B-A3B@ad44e777bcd1.json"
W_OPERAND = 128 * 1536 * 2048          # B, int8
ACT = 8192 * 8 * 2048                  # B, int8


def _with_operand_bytes(op: Op) -> Op:
    """The expert GEMM with its weight access's operand_bytes stated: the builder's value once it sets it,
    else the GEMM shape's weight operand (k x n x count in the weight's format)."""
    acc = []
    for a in op.accesses:
        if a.tensor.cls == "weight" and a.read_bytes == 0 and a.operand_bytes is None:
            a = dataclasses.replace(a, operand_bytes=op.k * op.n * op.count * FORMAT_BITS[a.tensor.fmt] / 8)
        acc.append(a)
    return dataclasses.replace(op, accesses=tuple(acc))


@pytest.fixture(scope="module")
def expert_gemm():
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import config_from_dict
    cfg = config_from_dict(json.loads(QWEN3_30B.read_text())["config"])
    sc = Scenario(phase="prefill", batch=1, seq_len=8192, parallelism=Parallelism(),
                  precision=Precision(weights="int8", activations="int8", compute="int8", kv_cache="bf16"))
    wl = build_workload(cfg, sc, BuildOptions())
    return _with_operand_bytes(next(o for o in wl.ops if o.name == "L0.experts.gate_up"))


def _os_tile():
    from test_evaluate_helpers import toy_hw
    from noblewoods.evaluate import set_path

    hw = set_path(toy_hw(), "memory.dram.name", "hbm")
    u = next(c for c in hw.compute if c.kind == "systolic")
    u_os = dataclasses.replace(u, dataflow="output_stationary", macs_per_pe_per_cycle={"int8": 1})
    return dataclasses.replace(hw, compute=[u_os if c is u else c for c in hw.compute]), u_os


class TestF6GatheredWeightOperand:
    def test_shape_is_the_hand_one(self, expert_gemm):
        op = expert_gemm
        assert (op.m, op.n, op.k, op.count) == (512, 1536, 2048, 128)
        w = next(a for a in op.accesses if a.tensor.cls == "weight")
        assert w.read_bytes == 0.0 and w.operand_bytes == pytest.approx(W_OPERAND, rel=1e-9)

    def test_output_stationary_re_reads_the_weight_not_the_activation(self, expert_gemm):
        hw, u = _os_tile()
        hbm = next(m for m in hw.memory if m.name == "hbm")
        r = make_mapper("analytic").map(expert_gemm, u, hw, {a.tensor.name: hbm for a in expert_gemm.accesses})
        w = next(a.tensor.name for a in expert_gemm.accesses if a.tensor.cls == "weight")
        x = next(a.tensor.name for a in expert_gemm.accesses if a.read_bytes > 0)
        near = r.accesses["sram"]
        assert near[w].read_bytes == pytest.approx((math.ceil(512 / u.shape[0]) - 1) * W_OPERAND, rel=1e-9)
        assert near[x].read_bytes == pytest.approx((math.ceil(1536 / u.shape[1]) - 1) * ACT, rel=1e-9)
        # the gather holds the weight's compulsory traffic: none at its home here
        assert r.accesses["hbm"].get(w) is None or r.accesses["hbm"][w].read_bytes == 0.0

    def test_operand_bytes_survive_the_workload_json(self, expert_gemm):
        from noblewoods.ir import Workload
        wl = Workload("f6", "prefill", 1, 8192, 8192, [expert_gemm])
        back = workload_from_dict(json.loads(json.dumps(workload_to_dict(wl))))
        assert back.ops[0].accesses == expert_gemm.accesses


@pytest.mark.skipif(not tl.timeloop_available(), reason="timeloop-mapper not installed (scripts/install_timeloop.sh)")
def test_timeloop_drops_only_the_gathered_compulsory_read(tmp_path):
    """The same GEMM with its weight read by the op and with it moved by a gather (read 0 B, operand_bytes =
    the weight): the same binding and mapping, and the home level loses exactly the weight's compulsory read."""
    from test_mapper_timeloop import gemm, homes, systolic_hw
    hw = systolic_hw(16, 16, dataflow="output_stationary")
    op = gemm(256, 256, 256)
    w = next(a for a in op.accesses if a.tensor.name == "w")
    gathered = dataclasses.replace(op, accesses=tuple(
        dataclasses.replace(a, read_bytes=0.0, operand_bytes=w.read_bytes) if a is w else a for a in op.accesses))
    b = tl.bind_operands(gathered)
    assert [t for t, _ in b.roles["B"]] == ["w"] and b.moved_elsewhere == {"w": w.read_bytes}
    mp = make_mapper("timeloop", timeloop_cache_dir=str(tmp_path))
    r = mp.map(op, hw.compute[0], hw, homes(hw, op))
    g = mp.map(gathered, hw.compute[0], hw, homes(hw, gathered))
    assert g.cycles == r.cycles
    full = r.accesses["hbm"]["w"].read_bytes
    assert full >= w.read_bytes
    assert g.accesses["hbm"]["w"].read_bytes == pytest.approx(full - w.read_bytes, abs=1e-6)
    for lvl, per in r.accesses.items():
        for t, tr in per.items():
            if (lvl, t) != ("hbm", "w"):
                assert g.accesses[lvl][t].read_bytes == pytest.approx(tr.read_bytes, rel=1e-12)
                assert g.accesses[lvl][t].write_bytes == pytest.approx(tr.write_bytes, rel=1e-12)

"""Timeloop mapper on the new contract fields (lead, cd4073c): MemoryLevel.holds, ComputeUnit.
accumulator_fmt, and GEMMs on the H100 preset's SM-local hierarchy (CTA tilings), plus the
search-budget escalation. Tests that run Timeloop skip where it is not installed."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from conftest import characterize_for_test  # noqa: E402
from test_evaluate_helpers import gemm  # noqa: E402

from noblewoods.mappers import EvaluationError, make_mapper  # noqa: E402
from noblewoods.mappers import timeloop as tl  # noqa: E402
from noblewoods.presets import load_preset  # noqa: E402
from noblewoods.run import load_hw  # noqa: E402

needs_timeloop = pytest.mark.skipif(not tl.timeloop_available(), reason="timeloop-mapper not installed")


def _opts(**kw):
    return tl.TimeloopOptions.from_mapper_options(**{f"timeloop_{k}": v for k, v in kw.items()})


def _homes(hw, op, level=None):
    lvl = level or hw.memory[-1]
    return {a.tensor.name: lvl for a in op.accesses}


def test_holds_decide_what_a_staging_level_keeps():
    hw = load_preset("fabric_hbm")
    hw = dataclasses.replace(hw, memory=[
        dataclasses.replace(m, holds=("psum", "output")) if m.name == "local" else m for m in hw.memory])
    op = gemm("g", 512, 2048, 4096)
    spec = tl.build_timeloop_inputs(op, hw.unit("mxu"), hw, _homes(hw, op), _opts())
    local = next(lv for lv in spec.levels if lv.nw_level == "local")
    assert set(local.bypass) >= {"A", "B"} and "Z" not in local.bypass
    assert any("'local' holds" in n for n in spec.notes)
    # a home staged through a level that may not hold the operand is a spec error
    bad = dataclasses.replace(hw, memory=[dataclasses.replace(m, staged_through=("local",)) if m.name == "hbm" else m
                                          for m in hw.memory])
    with pytest.raises(EvaluationError):
        tl.build_timeloop_inputs(op, bad.unit("mxu"), bad, _homes(bad, op), _opts())


def test_partial_sums_take_the_units_accumulator_format():
    hw = load_preset("fabric_hbm")
    op = gemm("g", 512, 2048, 4096)
    u = hw.unit("mxu")
    assert tl.build_timeloop_inputs(op, u, hw, _homes(hw, op), _opts()).psum_bits == 32           # bf16 -> fp32
    assert tl.build_timeloop_inputs(op, u, hw, _homes(hw, op), _opts(partial_sum_fmt="output")).psum_bits == 16
    bare = dataclasses.replace(u, accumulator_fmt={})
    with pytest.raises(EvaluationError):
        tl.build_timeloop_inputs(op, bare, hw, _homes(hw, op), _opts())


def test_h100_tilings_fit_the_sm_and_are_screened():
    hw = load_preset("nvidia_h100_sxm")
    u = hw.unit("tensor_core")
    op = gemm("g", 4096, 4096, 4096)
    probe = tl.build_timeloop_inputs(op, u, hw, _homes(hw, op), _opts())
    olev, zlev = tl.sm_local_roles(probe.levels, hw, u.count)
    assert (olev.nw_level, zlev.nw_level) == ("smem", "rf")
    tiles = tl.tensor_core_tiles(op, u, hw, probe, 6)
    assert 1 <= len(tiles) <= 6
    cap = {lv.nw_level: lv.attrs["depth"] / lv.attrs["multiple_buffering"] for lv in probe.levels if lv.nw_level}
    for s_g, s_m, s_n, m, n, k in tiles:
        assert s_g * s_m * s_n <= u.count
        assert m * k + k * n <= cap["smem"] and m * n <= cap["rf"]


def test_unknown_access_energy_leaves_the_search_to_delay():
    # An explicit empty circuit leaves the device energy unresolved.
    hw = load_hw({"extends": "fabric_hbm", "asserted": {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": {}, "source": "Test device with unknown array energy."}}})
    op = gemm("g", 512, 2048, 4096)
    assert next(m for m in hw.memory if m.name == "hbm").energy_pj_per_bit is None
    spec = tl.build_timeloop_inputs(op, hw.unit("mxu"), hw, _homes(hw, op), _opts())
    assert "optimization_metrics: [delay]" in spec.text
    assert spec.key["search_metrics"] == ["delay"]
    assert all(lv.attrs["vector_access_energy"] == 0.0 for lv in spec.levels if "vector_access_energy" in lv.attrs)
    assert any("memory.hbm.energy_pj_per_bit" in n and "ranks mappings by ['delay'] only" in n for n in spec.notes)
    # an objective that can only rank by energy has nothing to rank by
    with pytest.raises(EvaluationError, match="memory.hbm.energy_pj_per_bit"):
        tl.build_timeloop_inputs(op, hw.unit("mxu"), hw, _homes(hw, op), _opts(metrics=("energy",)))


def test_stated_access_energy_ranks_the_search():
    hw = characterize_for_test(load_preset("fabric_hbm"))
    op = gemm("g", 512, 2048, 4096)
    spec = tl.build_timeloop_inputs(op, hw.unit("mxu"), hw, _homes(hw, op), _opts())
    assert "optimization_metrics: [delay, energy]" in spec.text
    assert spec.key["search_metrics"] == ["delay", "energy"]
    home = next(lv for lv in spec.levels if lv.name == tl.HOME)
    assert home.attrs["vector_access_energy"] > 0
    assert not any("ranks mappings by" in n for n in spec.notes)


@needs_timeloop
@pytest.mark.parametrize("m,n,k", [(4096, 4096, 4096), (4096, 2048, 1024), (512, 3072, 1024)])
def test_h100_prefill_gemms_map_with_operands_in_smem(m, n, k):
    hw = load_preset("nvidia_h100_sxm")
    op = gemm("g", m, n, k)
    r = make_mapper("timeloop").map(op, hw.unit("tensor_core"), hw, _homes(hw, op))
    assert r.timeloop["cta"] is not None
    assert 0.3 < r.utilization <= 1.0
    assert "smem" in r.accesses and "rf" not in r.accesses       # accumulators stay in the MMA registers
    assert any("CTA tilings tried" in x for x in r.notes)


@needs_timeloop
def test_a_free_search_with_no_valid_mapping_escalates_its_budget():
    hw = load_hw("nvidia_h100_sxm", patch={"memory": [{"name": "rf", "_delete": True}],
                                           "meta": {"residency": {"allowed_classes": {"smem": [], "l2": ["activation"]}}}})
    op = gemm("g", 4096, 4096, 4096)
    r = make_mapper("timeloop").map(op, hw.unit("tensor_core"), hw, _homes(hw, op))
    assert r.timeloop.get("cta") is None                            # no partial-sum level: free search
    assert r.timeloop.get("search_timeout") in tl.load_search_budget()["escalate_search_timeout"]
    assert any("escalated" in x for x in r.notes)


def _causal_qk(causal: bool, T: int = 1024, D: int = 128, H: int = 4):
    """QK^T over T queries and keys, stated as the full T x T tile range; causal = the triangle's
    FLOPs (validation/gpu/bench/cases.py states prefill attention this way)."""
    from noblewoods.ir import Access, Op, Tensor, Workload

    pairs = T * (T + 1) / 2 if causal else float(T * T)
    q = Tensor("q", "activation", H * T * D * 2, "bf16", False)
    k = Tensor("k", "activation", H * T * D * 2, "bf16", False)
    s = Tensor("s", "activation", H * pairs * 2, "bf16", False)
    op = Op("qk", "matmul", "prefill", 2.0 * H * D * pairs, "bf16",
            (Access(q, q.bytes), Access(k, k.bytes), Access(s, 0.0, s.bytes)), m=T, n=T, k=D, count=H)
    return Workload("causal", "prefill", 1, T, T, [op])


@needs_timeloop
def test_causal_attention_is_charged_its_triangle_by_every_mapper():
    """RTX 3070 validation finding: causal prefill attention was charged the full square. Every
    mapper now charges the computed fraction; Timeloop and the analytic mapper agree."""
    from noblewoods.evaluate import evaluate

    from test_evaluate_helpers import toy_hw

    hw = toy_hw()
    frac = (1024 * 1025 / 2) / (1024 * 1024)
    got, ops = {}, {}
    for mp in ("ideal", "analytic", "timeloop"):
        c, d = (evaluate(hw, _causal_qk(x), mapper=mp, backends={"thermal": "w_per_mm2"}).ops[0] for x in (True, False))
        assert c.terms_s["compute:mxu"] / d.terms_s["compute:mxu"] == pytest.approx(frac, rel=1e-9), mp
        got[mp], ops[mp] = c.terms_s["compute:mxu"], c
        if mp != "ideal":
            assert any("computes 0.5005 of its shape" in n for n in c.notes), mp
    assert got["timeloop"] == pytest.approx(got["analytic"], rel=1e-6)
    # the skipped tiles move no data: Timeloop's per-level bytes (and the energy priced from them)
    # match the analytic mapper's declared + scaled re-read traffic
    a, t = ops["analytic"], ops["timeloop"]
    assert set(a.bytes_by_level) == set(t.bytes_by_level)
    for lvl, v in a.bytes_by_level.items():
        assert t.bytes_by_level[lvl] == pytest.approx(v, rel=1e-6), lvl
    for comp, v in a.energy_by_component.items():
        if comp.startswith(("memory:", "link:")):
            assert t.energy_by_component[comp] == pytest.approx(v, rel=1e-6), comp

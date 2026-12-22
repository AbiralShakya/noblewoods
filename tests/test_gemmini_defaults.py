"""The array options read from Gemmini's RTL, and the hand-derived per-tile cycle count.

The opt-in choices fold_pipelining="pipelined" and partial_sum_unit="accumulator" (vlsr.logic.GEMMINI_EVIDENCE cites file and line at the commit the routed meshes were built from):
* PE.scala keeps two weight registers c1/c2 and a propagate bit, and the execute controller streams the next tile's
  weights while the current one computes -> fold_pipelining = "pipelined";
* weights enter one row per fire and shift down each column (Tile.scala, Mesh.scala) -> 1 row/cycle, shift_chain;
* K-fold partial sums accumulate in AccumulatorMem's read-modify-write adders -> partial sums in the accumulator,
  not on the vector unit, each add at the FPnew bank's routed int32 / fp32 add energy.
"""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from vlsr import logic as lg
from vlsr.backends.openroad_vector import vector_bank

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def profile():
    return lg.logic_profile("banked_45nm", array_count=8, fold_pipelining="pipelined", partial_sum_unit="accumulator")


def test_cited_gemmini_commit_is_the_routed_mesh_commit():
    routed = json.loads((REPO / "data/openroad/nangate45_gemmini_comparison.json").read_text())
    assert routed["generator_commit"] in lg.GEMMINI_RTL


def test_gemmini_options_match_the_rtl(profile):
    mxu = profile["compute"][0]
    assert mxu["fold_pipelining"] == "pipelined"                      # c1/c2 double buffer + streamed preload
    assert mxu["weight_load_rows_per_cycle"] == 1 and mxu["weight_load_mode"] == "shift_chain"
    assert mxu["partial_sum_unit"] is None and profile["matrix"]["partial_sum_unit"] is None
    bank, _ = vector_bank()
    assert mxu["accumulator_add_energy_pj"] == {"int8": bank["instructions"]["int_add"]["dynamic_pj"],
                                                "bf16": bank["instructions"]["add"]["dynamic_pj"]}
    a = mxu["assumptions"]
    assert "PE.scala lines 70-71" in a["fold_pipelining"] and "Tile.scala lines 64-71" in a["weight_load_rows_per_cycle"]
    assert "AccumulatorMem.scala" in a["partial_sum_unit"] and "arXiv:1911.09925" in a["partial_sum_unit"]


def test_vector_partial_sums_and_serial_folds_remain_the_default():
    p = lg.logic_profile("banked_45nm", array_count=8)
    mxu = p["compute"][0]
    assert mxu["partial_sum_unit"] == "vpu" and mxu["fold_pipelining"] == "none"
    assert "accumulator_add_energy_pj" not in mxu


def _unit(profile, **kw):
    from test_evaluate_helpers import toy_hw
    m = profile["compute"][0]
    base = toy_hw().compute[0]
    return replace(base, name="mxu", kind="systolic", count=m["count"], shape=list(m["shape"]),
                   dataflow="weight_stationary", macs_per_pe_per_cycle=dict(m["macs_per_pe_per_cycle"]),
                   systolic_fill_cycles_by_format=dict(m["systolic_fill_cycles_by_format"]),
                   systolic_columns_by_format=dict(m["systolic_columns_by_format"]),
                   accumulator_fmt=dict(m["accumulator_fmt"]), fold_pipelining=m["fold_pipelining"],
                   weight_load_rows_per_cycle=m["weight_load_rows_per_cycle"], split_reduction=False,
                   operand_ingress_bytes_per_s=None, operand_ingress_bytes_per_s_by_format={},
                   pipeline_fill_drain_cycles=None, **kw)


@pytest.mark.parametrize("batch,before,after", [
    # hand: 64 x 64 int8 mesh, R = 64 rows, fill/drain F = 126 cycles (63 + 63), shift-chain load L = 64 cycles.
    # 80 folds (K = 64, N = 80 x 64) over 8 arrays = 10 rounds of one fold per array.
    # before (fold none):  10 x (M + F + L)            = 10 x 191 (b1) | 10 x 206 (b16)
    # after  (pipelined):  10 x max(M, L) + F (once)   = 10 x 64 + 126 = 766 (both)
    (1, 1910, 766), (16, 2060, 766)])
def test_hand_derived_per_tile_cycles(profile, batch, before, after):
    from vlsr.mappers.builtin import AnalyticMapper
    from test_evaluate_helpers import gemm, toy_hw

    hw = toy_hw()
    op = gemm("tile", m=batch, n=80 * 64, k=64, fmt="int8")
    homes = {a.tensor.name: hw.memory[0] for a in op.accesses}
    unit = _unit(profile)
    cycles, _, _, _ = AnalyticMapper()._systolic(op, unit, hw, homes, [])
    assert cycles == after
    old = replace(unit, fold_pipelining="none")
    cycles_old, _, _, _ = AnalyticMapper()._systolic(op, old, hw, homes, [])
    assert cycles_old == before
    assert before // 10 == batch + 126 + 64          # the 191-cycle tile at batch 1


def test_accumulator_adds_are_charged_on_the_array(profile):
    """K = 4 folds of R = 64 -> 3 partial-sum adds per output: M x N x 3 adds at the int32 add energy."""
    from vlsr.mappers.builtin import accumulator_add_pj
    from test_evaluate_helpers import gemm

    unit = _unit(profile, partial_sum_unit=None,
                 accumulator_add_energy_pj=dict(profile["compute"][0]["accumulator_add_energy_pj"]))
    op = gemm("acc", m=16, n=128, k=256, fmt="int8")
    notes = []
    pj = accumulator_add_pj(op, unit, None, notes)
    assert pj == pytest.approx(16 * 128 * 3 * profile["compute"][0]["accumulator_add_energy_pj"]["int8"], rel=1e-12)
    assert notes and "partial-sum adds" in notes[0]
    assert accumulator_add_pj(op, replace(unit, partial_sum_unit="vpu"), None, []) == 0.0     # vector path charges its own


def test_vector_leakage_is_the_fpnew_bank_times_banks():
    from vlsr import ppa_optimizer as O
    bank, _ = vector_bank()
    circuits = json.loads((REPO / "vlsr/chipspec/data/circuits.json").read_text())
    # The optimizer charges the dividers and converters per unit, so its vector term is the banks alone.
    assert O.P["vpu_leak_w"] == pytest.approx(32 * bank["leakage_w"], rel=1e-12)
    assert O.P["div_leak_w"] == pytest.approx(circuits["pipelined_divider"]["leakage_w"], rel=1e-3)
    assert O.P["cvt_leak_w"] == pytest.approx(circuits["port_converters"]["leakage_w"], rel=1e-3)


def test_registry_vector_leakage_is_what_the_final_design_installs():
    from vlsr.chipspec import compile_chip, load_spec
    from vlsr.chipspec.runner import hardware_spec
    bank, _ = vector_bank()
    circuits = json.loads((REPO / "vlsr/chipspec/data/circuits.json").read_text())
    exp = json.loads((REPO / "vlsr/chipspec/data/ch4_exp_unit.json").read_text())["simulator_inputs"]
    reg = {e["id"]: e for e in json.loads((REPO / "vlsr/constants_registry.json").read_text())["entries"]}
    entry = reg["compute.vpu.leakage_w"]
    assert entry["split"] == pytest.approx({
        "fpnew_banks_w": 32 * bank["leakage_w"], "exp_unit_w": 128 * exp["leakage_w"],
        "pipelined_dividers_w": 64 * circuits["pipelined_divider"]["leakage_w"],
        "port_converters_w": 128 * circuits["port_converters"]["leakage_w"]}, rel=1e-12)
    assert entry["value"] == pytest.approx(sum(entry["split"].values()), rel=1e-12)
    hw = hardware_spec(compile_chip(load_spec(REPO / "examples/chips/nw45_final.yaml")),
                       str(REPO / "tests/fixtures/hf_configs/qwen4_35b_a3b/config.json"), 16, 4096, "decode")
    vpu = next(unit for unit in hw.compute if unit.name == "vpu")
    assert entry["value"] == pytest.approx(vpu.leakage_w, rel=1e-12)

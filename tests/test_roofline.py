"""Roofline report arithmetic, checked against hand derivations on the toy hardware (tests/test_evaluate_helpers.py:
sram 4 TB/s 0.25 pJ/bit; dram 100 GB/s 4 pJ/bit behind an offchip link at 1 pJ/bit; a 256 x 256 bf16 array at 1 GHz,
1 pJ per MAC; a 256-FLOP/cycle vector unit at 1 pJ per FLOP)."""
import pytest

from vlsr.roofline import format_report, report_from_result
from vlsr.roofline_schema import BoundaryRow, ComputeFloor, LEVELS
from test_evaluate_helpers import toy_hw

W = 4096 * 4096 * 2          # one bf16 4096 x 4096 weight, read once from DRAM through SRAM
FLOPS = 2.0 * 4096 * 4096    # one decode token


def _result(step=4e-4):
    gemm = {"name": "proj", "kind": "matmul", "units": ["mxu"], "compute_fmt": "bf16", "flops": FLOPS,
            "time_s": step, "bytes_by_level": {"dram": W, "sram": W},
            "terms_s": {"memory:dram": W / 100e9, "memory:sram": W / 4e12, "compute:mxu": 3e-7},
            "energy_by_component": {"memory:dram": W * 8 * 4e-12, "link:phy": W * 8 * 1e-12,
                                    "memory:sram": W * 8 * 0.25e-12, "compute:mxu": FLOPS / 2 * 1e-12}}
    return {"report": {"ops": [gemm]}, "results": {"step_time_s": step, "tokens_per_step_system": 1}}


def test_floors_match_hand_derivation():
    rep = report_from_result(toy_hw(), _result(), model="m", chip="toy", phase="decode", batch=1, context=1)
    rows = {r["name"]: r for r in rep["boundaries"]}
    # DRAM: 33,554,432 B / 100 GB/s = 335.54 us; 33,554,432 x 8 x 4 pJ = 1.0737 mJ.
    assert rows["dram"]["level"] == "hbm"
    assert rows["dram"]["time_floor_s"] == pytest.approx(335.54e-6, rel=1e-4)
    assert rows["dram"]["energy_floor_j"] == pytest.approx(1.0737e-3, rel=1e-4)
    # The off-chip PHY carries the DRAM's bytes: 33,554,432 x 8 x 1 pJ = 0.26844 mJ; no stated bandwidth.
    assert rows["phy"]["level"] == "package_board" and rows["phy"]["bytes_per_step"] == W
    assert rows["phy"]["energy_floor_j"] == pytest.approx(0.26844e-3, rel=1e-4)
    assert rows["phy"]["time_floor_s"] is None
    # SRAM (first on-die level): / 4 TB/s = 8.389 us; x 8 x 0.25 pJ = 67.11 uJ.
    assert rows["sram"]["level"] == "local_sram"
    assert rows["sram"]["time_floor_s"] == pytest.approx(8.389e-6, rel=1e-3)
    assert rows["sram"]["energy_floor_j"] == pytest.approx(67.11e-6, rel=1e-3)
    # Array: 256 x 256 x 1 GHz x 2 = 131.07 TFLOP/s -> 0.25600 us; 0.5 pJ/FLOP -> 16.777 uJ.
    (mxu,) = rep["compute"]
    assert mxu["peak_flops_per_s"] == pytest.approx(1.31072e14)
    assert mxu["time_floor_s"] == pytest.approx(0.256e-6, rel=1e-4)
    assert mxu["energy_floor_j"] == pytest.approx(16.777e-6, rel=1e-4)
    # The binding floor is DRAM; the gap to the 400 us step is 64.46 us.
    s = rep["summary"]
    assert s["binding_floor"] == "dram" and s["time_gap_s"] == pytest.approx(64.46e-6, rel=1e-3)
    # The engine charged exactly bytes x pJ/bit here, so the per-row energy gaps are zero.
    assert rows["dram"]["energy_gap_j"] == pytest.approx(0.0, abs=1e-15)


def test_rows_follow_schema_order_and_fields():
    rep = report_from_result(toy_hw(), _result(), model="m", chip="toy", phase="decode", batch=1, context=1)
    levels = [LEVELS.index(r["level"]) for r in rep["boundaries"]]
    assert levels == sorted(levels) and rep["boundaries"][0]["level"] == "register"
    for r in rep["boundaries"]:
        assert set(r) == set(BoundaryRow.__annotations__)
    for c in rep["compute"]:
        assert set(c) == set(ComputeFloor.__annotations__)
    one_chip = {r["level"]: r for r in rep["boundaries"]}
    assert not one_chip["scale_up"]["present"] and not one_chip["rack"]["present"]
    assert "dram" in format_report(rep)


def test_needs_operation_times():
    with pytest.raises(ValueError, match="operation_times"):
        report_from_result(toy_hw(), {"results": {"step_time_s": 1.0}}, model="m", chip="toy", phase="decode",
                           batch=1, context=1)


def test_a100_graph_preset_energy_terms_are_the_sourced_arithmetic():
    """O'Connor et al., MICRO 2017, Table 3 (HBM2 at 50 % activity): 1.51 + 1.17 pJ/bit data movement, 0.80 pJ/bit
    I/O, 909 pJ per 1 KB row activation -> 3.591 pJ/bit; Yao thesis Table 5.2 idle 78.57 W; one GPU at the NVML
    500 W limit of the measured card."""
    from pathlib import Path
    from vlsr.design import _hardware_config, _load_design_hardware
    hw = _load_design_hardware(_hardware_config(
        {"hardware": "examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml"}, Path(__file__).parents[1]))
    mem = {m.name: m for m in hw.memory}
    assert mem["hbm"].energy_pj_per_bit == pytest.approx(1.51 + 1.17 + 0.80 + 909 / 8192)
    assert hw.package.static_power_w == pytest.approx(78.57)
    assert hw.system.chips == 1 and hw.package.power_limit_w == 500


# ---- register to rack: one command for one chip or N chips ---------------------------------------------------------
EVIDENCE = {"measured-validated", "characterized", "published", "derived", "assumption", "extrapolated"}
QWEN4 = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "examples/chips/qwen4_35b_a3b_config.json")


def _one_chip_report():
    res = _result(step=4e-4)
    res["results"].update(j_per_token=2.0e-3, tokens_per_step_system=16)
    return report_from_result(toy_hw(), res, model="m", chip="toy", phase="decode", batch=16, context=4096)


def test_one_chip_is_todays_report_with_an_evidence_column():
    from vlsr.roofline import rack_report
    one = _one_chip_report()
    assert rack_report(one, QWEN4, chips=1) == one
    for row in one["boundaries"] + one["compute"] + [one["background"]]:
        assert row["evidence"] in EVIDENCE
    assert one["summary"]["binding_boundary"] == one["summary"]["binding_floor"] == "dram"
    assert set(one["hooks"]) == {"mapper"} and not any("rack-scale" in r["note"] for r in one["boundaries"])


@pytest.mark.parametrize("chips,strategy,algorithm", [(8, "tp", "in_switch"), (16, "tp", "ring"), (72, "ep", "ring")])
def test_n_chips_adds_the_network_rows_vlsr_rack_charges(chips, strategy, algorithm):
    from vlsr import rack
    from vlsr.roofline import ALGORITHMS, rack_report
    one = _one_chip_report()
    rep = rack_report(one, QWEN4, chips=chips, topology="nvl72", strategy=strategy, algorithm=algorithm)
    base = {"chip": "toy", "feasible": True, "infeasible": None, "step_s": 4e-4, "tokens_per_step": 16,
            "energy_j_per_step": 16 * 2.0e-3, "power_w": None,
            "static_w": one["background"]["energy_j"] / 4e-4 if one["background"]["energy_j"] is not None else None}
    want = rack.rack(rack.model_shape(QWEN4), base, chips, "nvl72", strategy, ALGORITHMS[algorithm])
    assert rep["summary"]["step_time_s"] == pytest.approx(want["step_s"])
    assert rep["rack"]["tokens_per_s"] == pytest.approx(want["tokens_per_s"])
    assert rep["rack"]["j_per_token"] == pytest.approx(want["switch_power_pro_rata"]["j_per_token"])
    net = [r for r in rep["boundaries"] if r["level"] in ("chip_to_chip", "scale_up", "scale_out")]
    assert {r["name"] for r in net} == set(want["levels"])
    for r in net:
        lv = want["levels"][r["name"]]
        assert r["actual_time_s"] == pytest.approx(lv["seconds"])
        assert r["bytes_per_step"] == pytest.approx(lv["bytes_per_gpu"])
        assert r["actual_energy_j"] == pytest.approx((
            lv["link_j"] + lv["lanes_idle_j"] + lv["switch_j_pro_rata"] + lv["nic_j"]) / chips)
        assert r["media"] and all(h["medium"] in ("copper", "optics") for h in r["media"])
    # Per-chip rows are the one-chip rows times the chip's share of the step (TP: 1/N; EP: whole).
    share = want["compute_s"] / 4e-4
    dram1 = next(r for r in one["boundaries"] if r["name"] == "dram")
    dramN = next(r for r in rep["boundaries"] if r["name"] == "dram")
    assert dramN["bytes_per_step"] == pytest.approx(dram1["bytes_per_step"] * share)
    for row in rep["boundaries"] + rep["compute"] + [rep["background"]]:
        assert row["evidence"] in EVIDENCE
    assert rep["summary"]["binding_boundary"] in {r["name"] for r in rep["boundaries"]} | {"dram"}


def test_one_chip_and_n_chips_report_rate_energy_and_power():
    from vlsr.roofline import format_report, rack_report
    one = _one_chip_report()
    s = one["summary"]
    # Toy: 16 tokens in 0.4 ms at 2 mJ/token -> 40,000 tok/s, 2 mJ/token, 80 W.
    assert s["tokens_per_s"] == pytest.approx(40000.0)
    assert s["j_per_token"] == pytest.approx(2.0e-3) and s["power_w"] == pytest.approx(80.0)
    assert "1 chip: 40,000.0 tok/s, 0.002 J/token, 80.0 W" in format_report(one)
    rep = rack_report(one, QWEN4, chips=8, topology="nvl72", strategy="tp", algorithm="in_switch")
    k = rep["rack"]
    assert k["j_per_token_full_switch_power"] >= k["j_per_token"]   # whole switches >= ports used
    text = format_report(rep)
    assert "pro rata to the ports used" in text and "whole installed switches" in text


def test_floor_limited_and_time_bound_are_named_separately_and_can_differ():
    """Op 1 moves 40 GB through SRAM (4 TB/s: 10 ms floor) but is bound by the array (12 ms); op 2 is bound by DRAM
    (1 MB at 100 GB/s: 10 us, run 2 ms). SRAM has the largest whole-step floor; the array bounds the most step time."""
    big = 40e9
    ops = [{"name": "a", "kind": "matmul", "units": ["mxu"], "compute_fmt": "bf16", "flops": 1e9, "time_s": 12e-3,
            "bound_by": "compute:mxu", "bytes_by_level": {"sram": big},
            "terms_s": {"memory:sram": big / 4e12, "compute:mxu": 12e-3}, "energy_by_component": {}},
           {"name": "b", "kind": "vector", "units": ["vpu"], "compute_fmt": "bf16", "flops": 0.0, "time_s": 2e-3,
            "bound_by": "memory:dram", "bytes_by_level": {"dram": 1e6, "sram": 1e6},
            "terms_s": {"memory:dram": 1e-5}, "energy_by_component": {}}]
    rep = report_from_result(toy_hw(), {"report": {"ops": ops}, "results": {"step_time_s": 14e-3, "tokens_per_step_system": 1}},
                             model="m", chip="toy", phase="decode", batch=1, context=1)
    s = rep["summary"]
    assert s["floor_limited_by"] == "sram" == s["binding_boundary"] == s["binding_floor"]
    assert s["time_bound_by"] == "compute:mxu" and s["time_bound_s"] == pytest.approx(12e-3)
    assert s["time_bound_margin"] == pytest.approx((12e-3 - 2e-3) / 12e-3)
    text = format_report(rep)
    assert "floor-limited by: sram" in text and "time-bound by: compute:mxu" in text


def test_background_split_sums_to_the_background_and_vector_flops_exclude_fused_macs():
    from vlsr.roofline import _background, _compute_rows
    comps = {"static": 0.031, "clock:mxu": 0.0278, "clock:vpu": 0.00056, "grid_loss:logic": 0.00003,
             "static:grid_loss:logic": 0.000097, "memory:hbm": 0.03}
    bg = _background(toy_hw(), {}, 1.0, comps)
    # Hand: 0.031 + 0.0278 + 0.00056 + 0.00003 + 0.000097 = 0.059487 J over a 1 s step; memory:hbm is not background.
    assert sum(bg["by_component_w"].values()) == pytest.approx(0.059487)
    assert sum(bg["by_component_w"].values()) == pytest.approx(bg["energy_j"] / 1.0)
    assert "memory:hbm" not in bg["by_component_w"]
    # A fused kernel on the array and the vector unit: its FLOPs are MACs, all on the array (toy: 256x256 bf16).
    ops = [{"name": "k", "kind": "fused", "units": ["mxu", "vpu"], "compute_fmt": "bf16", "flops": 1e9, "time_s": 1e-3,
            "terms_s": {"compute:mxu": 1e-5, "compute:vpu": 5e-4}, "energy_by_component": {}}]
    rows = {c["unit"]: c for c in _compute_rows(toy_hw(), ops)}
    assert rows["mxu"]["flops_per_step"] == pytest.approx(1e9) and "vpu" not in rows


def test_the_schema_names_every_phase():
    from pathlib import Path
    from typing import get_args

    from vlsr.roofline import PHASES
    from vlsr.roofline_schema import Phase

    assert set(get_args(Phase)) == set(PHASES)
    guide = (Path(__file__).resolve().parents[1] / "docs" / "roofline_schema.md").read_text()
    assert "|".join(PHASES) in guide and all(f"`{phase}`" in guide for phase in PHASES)


def test_a_label_does_not_claim_more_than_its_source():
    from vlsr.roofline import _evidence, _provenance
    formula = "Elmore delay; FO4 10.28 ps (spice); analytical, not SPICE-calibrated"
    assert _provenance(formula) == "engine" and _evidence("engine", formula) == "derived"
    assert _evidence(_provenance("calibrated on our runs"), "calibrated on our runs") == "measured-validated"
    assert _evidence(_provenance("JEDEC JESD270-4", "Assumption: HBM3E energy applied to HBM4"), "JEDEC JESD270-4") == "assumption"

"""Unit tests of the levers report (noblewoods.levers_report)."""
import pytest
from noblewoods import levers_report as L

OPS = [
    {"name": "L0.state_update", "time_s": 4.0, "start_s": 0.0, "bound_by": "compute:vpu:fma",
     "terms_s": {"compute:vpu": 4.0, "memory:hbm": 1.0}, "bytes_by_level": {"hbm": 8e6},
     "energy_by_component": {"compute:vpu": 0.1}},
    {"name": "L0.mix", "time_s": 3.0, "start_s": 4.0, "bound_by": "compute:vpu:div",
     "terms_s": {"compute:vpu": 3.0, "memory:sram": 0.5}, "bytes_by_level": {}, "energy_by_component": {}},
    {"name": "L0.gemm", "time_s": 2.0, "start_s": 7.0, "bound_by": "compute:mxu",
     "terms_s": {"compute:mxu": 2.0, "link:logic_controller_to_bank": 1.5}, "bytes_by_level": {}, "energy_by_component": {}},
    {"name": "L0.bus", "time_s": 1.0, "start_s": 9.0, "bound_by": "link:logic_controller_to_bank",
     "terms_s": {"link:logic_controller_to_bank": 1.0, "compute:mxu": 0.2}, "bytes_by_level": {}, "energy_by_component": {}},
]
COMP = {"clock:mxu": 3.0, "static": 4.0, "memory:hbm": 1.0, "link:logic_controller_to_bank": 1.0, "compute:mxu": 1.0}


def test_limits_and_serial_bound():
    r = L.kernel_limits(OPS)
    k = {x["name"]: x for x in r["kernels"]}
    assert k["L0.gemm"]["limit"] == "compute cycles" and k["L0.gemm"]["slack"] == pytest.approx(0.25)
    assert k["L0.bus"]["limit"] == "link bandwidth"
    assert r["step_s"] == 10.0 and r["serial_schedule"]["busiest_unit"] == "compute:vpu"
    assert r["serial_schedule"]["overlap_bound_speedup"] == pytest.approx(10.0 / 7.0)


def test_sensitivities_are_exact_shares():
    s = L.sensitivities(OPS, COMP, 1)
    n = s["numbers"]
    assert n["array clock energy per cycle"]["dlnJ_dlnx"] == pytest.approx(3.0 / 10.0)
    assert n["divider issue"]["dln_toks_dlnx"] == pytest.approx(-3.0 / 10.0)        # binds 3 s of a 10 s step
    p_time = 7.0 / 10.0                                                               # (clock 3 + static 4) J over 10 s
    assert n["divider issue"]["dlnJ_dlnx"] == pytest.approx(p_time * 3.0 / 10.0)


def test_candidates_rank_and_recurrence():
    c = L.candidates(OPS, COMP, 1)
    names = [x["lever"] for x in c["ranked"]]
    assert "memory-side recurrent-state engine" not in names                          # no model-specific blocks
    assert "pipelined divider" in names and "per-PE array clock gating" in names
    r = L.recurrence_check(4, 4, 3.48, 1, 3.138)
    assert r["verdict"] == "loss" and r["throughput_ratio"] == pytest.approx((4 / 5) / 3.138 * 3.48)
    assert L.recurrence_check(4, 8, 3.48, 1, 3.138)["verdict"] == "gain"               # enough chains: the clock wins
    c2 = L.candidates(OPS, COMP, 1, applied=["divider"])
    assert all(x["lever"] != "pipelined divider" for x in c2["ranked"])


def test_numerics_status(tmp_path):
    out = L.numerics({"divide": "fp32 RNE", "weights": "int8", "kv_cache": "bf16"}, rules_path=str(tmp_path / "missing.py"))
    assert out["divide"]["status"] == "verified"
    # with the installed static rules module the int8 weights get a rule verdict; a class with no rule says so
    assert out["weights"]["status"] in ("passes static rules", "fails or not covered by static rules", "unverified")
    if out["weights"]["status"] != "unverified":
        assert out["weights"]["rules"].startswith("noblewoods.numerics")
        assert out["kv_cache"]["status"] in ("passes static rules", "fails or not covered by static rules")

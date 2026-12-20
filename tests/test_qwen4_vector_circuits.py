"""Unit tests of the opt-in Qwen4-derived vector circuits (noblewoods.vector_circuits)."""
import copy
from types import SimpleNamespace

import pytest

from noblewoods import vector as V
from noblewoods.vector_circuits import apply, overlapped

DIV = dict(count=64, latency_cycles=9, energy_pj=90.4, area_um2=21268, leakage_w=4.84e-4, idle_pj_per_cycle=3.1,
           source="routed fdiv")
CVT = dict(count=128, latency_cycles=3, energy_pj=1.5, area_um2=4200, leakage_w=3e-5, idle_pj_per_cycle=0.4,
           source="routed cvt")


def _profile():
    ins = {"div": 25, "sqrt": 25, "fma": 5, "bf16_to_float": 5, "float_to_bf16": 5, "int8_to_float": 5,
           "float_to_int8": 5}
    vec = {"name": "vpu", "kind": "vector", "count": 8, "freq_ghz": 0.3187, "area_mm2": 6.0, "leakage_w": 0.1,
           "vector_rates": {"div": 8 / 12, "sqrt": 8 / 12, "fma": 16.0, "bf16_to_float": 16.0, "float_to_bf16": 16.0,
                            "int8_to_float": 16.0, "float_to_int8": 16.0},
           "vector_instructions": dict(ins),
           "vector_resources": {"div": "divider", "sqrt": "divider", **{k: "lanes" for k in ins if k not in ("div", "sqrt")}},
           "vector_resource_width": {"lanes": 16, "divider": 8},
           "energy_pj_per_vector_op": {k: 10.0 for k in ins}}
    return {"compute": [{"kind": "matrix"}, vec], "logic_area_estimate_mm2": 100.0, "powered_idle_w": {"vpu": 1.0},
            "sources": []}


def test_divider_moves_div_only():
    p = _profile()
    s = apply(p, {"pipelined_divider": DIV})
    v = p["compute"][1]
    assert v["vector_resources"]["div"] == "pdiv" and v["vector_resources"]["sqrt"] == "divider"
    assert v["vector_resource_width"]["pdiv"] == 8 and v["vector_rates"]["div"] == 8.0
    assert v["vector_rates"]["sqrt"] == pytest.approx(8 / 12)             # sqrt keeps the iterative rate
    assert v["vector_instructions"]["div"] == 9 and v["energy_pj_per_vector_op"]["div"] == 90.4
    assert p["logic_area_estimate_mm2"] == pytest.approx(100 + 64 * 21268e-6)
    assert p["powered_idle_w"]["vpu"] == pytest.approx(1.0 + 64 * 3.1 * 0.3187 / 1000)
    assert s["pipelined_divider"]["per_unit"] == 8


def test_converters_and_validation():
    p = _profile()
    apply(p, {"port_converters": CVT})
    v = p["compute"][1]
    assert all(v["vector_resources"][k] == "port" for k in ("bf16_to_float", "float_to_bf16", "int8_to_float", "float_to_int8"))
    assert v["vector_rates"]["bf16_to_float"] == 16.0
    unit = SimpleNamespace(vector_resources=v["vector_resources"])
    assert overlapped(unit, "float_to_bf16") and not overlapped(unit, "fma")
    for bad in ({"pipelined_divider": {**DIV, "count": 60}}, {"pipelined_divider": {k: x for k, x in DIV.items() if k != "source"}},
                {"bogus": DIV}):
        with pytest.raises(ValueError):
            apply(_profile(), bad)


def test_service_overlaps_port_stream(monkeypatch):
    unit = SimpleNamespace(vector_resources={"fma": "lanes", "float_to_bf16": "port"})
    by = {"fma": 100.0, "float_to_bf16": 60.0}
    monkeypatch.setattr(V, "expand", lambda op, u: {"fma": 1, "float_to_bf16": 1})
    monkeypatch.setattr(V, "instruction_stream_cycles", lambda u, opc, amt, banks, fmt: (by[opc], by[opc]))
    monkeypatch.setattr(V, "dependency_cycles", lambda op, u, chain: 0)
    monkeypatch.setattr(V, "vector_classes", lambda op: {})
    unit.count = 1; unit.energy_pj_per_vector_op = {"fma": 0, "float_to_bf16": 0}; unit.vector_instructions = {}
    unit.energy_pj_per_flop = None
    op = SimpleNamespace(n=1, m=1, count=1, compute_fmt="fp32", vector_dependency=(), softmax_reduction=None,
                         vector_implementation={})
    t, _, _ = V.service(op, unit)
    assert t == 100.0                                    # max(lanes 100, port 60), not 160
    unit.vector_resources["float_to_bf16"] = "lanes"
    t, _, _ = V.service(op, unit)
    assert t == 160.0

"""Default DRAM array energy on rate hardware with command timing."""

from copy import deepcopy

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import hardware_from_dict
from noblewoods.unpublished import disclosure_lines, unavailable

pytestmark = pytest.mark.usefixtures("board_test_transport", "isolated_thermal")

_ALL_FIELDS = ["activation_energy_pj_per_page", "energy_pj_per_bit", "leakage_w", "write_energy_pj_per_bit"]


def _device(**memory):
    """A rate-described chip with one HBM3 stack on a declared bump attachment (scoped test inputs)."""
    return {
        "name": "array", "format": "noblewoods.rates/1", "limitations": ["Nominal compute and memory ports."],
        "compute": [{"name": "lanes", "kind": "vector", "freq_ghz": 1, "leakage_w": 0,
                     "vector_rates": {"add:bf16": 16}, "assertion": "16 lanes issue one add per cycle."}],
        "memory": [{
            "name": "store", "technology": "hbm3", "capacity": "16GiB", "bandwidth": "716.8GB/s",
            "data_io_bits": 1024, "device_io_bits": 1024, "lane_rate_gbps": 5.6,
            "location": "package_25d", "attachment": "silicon interposer", "link": "bump",
            "request_path": ["bump"], "io_included": False, "assertion": "Synthetic device geometry.",
            **memory,
        }],
        "links": {"bump": {
            "kind": "interposer_25d", "lanes": 1024, "lane_rate_gbps": 5.6, "wires_per_bit": 1,
            "latency_ns": 0.027, "assertion": "Declared 27 ps transit for the test route.",
        }},
    }


def _detail(hw):
    return hw.meta["rate_description"]["memory"]["store"]["dram_energy"]


def _run(hw):
    payload = Tensor("payload", "activation", 1 << 16, "bf16")
    op = Op("copy", "vector", "decode", 6.0, "bf16", (Access(payload, 1 << 17),), vector_ops={"add": 6})
    return evaluate(hw, Workload("copy", "decode", 1, 1, 1, [op]), pin={payload.name: "store"},
                    include_latency=False, exclude_terms=("thermal", "power_limit"), assumption_sensitivity=False)


def test_rate_dram_counts_labeled_array_estimate_by_default():
    hw = hardware_from_dict(_device())
    level = hw.memory[0]
    detail = _detail(hw)
    assert detail["status"] == "partial estimated defaults"
    assert detail["estimated_fields"] == _ALL_FIELDS
    for quantity in detail["quantities"].values():
        assert quantity["basis"] == "estimate" and quantity["value"] > 0
        assert quantity["label"].startswith("engineering estimate for HBM3")
    assert level.energy_pj_per_bit == detail["read_pj_per_dq_bit"] > 0
    assert level.write_energy_pj_per_bit == detail["write_pj_per_dq_bit"] > 0
    assert level.activation_energy_pj_per_page == detail["activation_precharge_pj_per_page"] > 0
    assert level.leakage_w == pytest.approx(level.dram_timing["instances"] * (
        detail["standby_w_per_instance"] + detail["refresh_w_per_instance"]))
    # The DQ transfer has no characterization on this attachment, so it stays a reported gap.
    assert detail["missing"] == ["memory.store.dram_circuit.dq"]
    assert level.dram_timing["dq_energy_missing"] == "memory.store.dram_circuit.dq"
    result = _run(hw)
    assert "memory.store.dram_circuit.dq" in result.metric_coverage["step_energy"]
    assert "memory.store.leakage_w" not in result.metric_coverage.get("idle_power", ())


def test_rate_dram_authored_attachment_energy_closes_dq_once():
    data = _device()
    data["links"]["bump"].update(energy_pj_per_bit=0.5, activity=0.5, leakage_w_per_lane=0)
    hw = hardware_from_dict(data)
    detail = _detail(hw)
    assert detail["status"] == "estimated defaults" and detail["missing"] == []
    assert "dq_energy_missing" not in hw.memory[0].dram_timing
    result = _run(hw)
    # Only the unrelated vector-op price stays open; memory and its attachment are fully priced.
    assert result.metric_coverage["step_energy"] == ["compute.lanes.energy_pj_per_vector_op.add"]
    assert result.energy_by_component["memory:store"] > 0


def test_rate_dram_authored_idle_replaces_estimated_standby_and_refresh():
    hw = hardware_from_dict(_device(leakage_w=2.5))
    level, detail = hw.memory[0], _detail(hw)
    assert level.leakage_w == 2.5
    assert not {"array_standby", "array_refresh_energy", "partial_array_refresh"} & level.dram_timing.keys()
    assert detail["authored_terms"] == {"idle": ["memory.store.leakage_w"]}
    for quantity in ("standby_w_per_instance", "refresh_w_per_instance"):
        assert detail[quantity] is None
        assert detail["quantities"][quantity]["status"] == "authored"
    assert detail["estimated_fields"] == ["activation_energy_pj_per_page", "energy_pj_per_bit",
                                          "write_energy_pj_per_bit"]
    assert level.activation_energy_pj_per_page > 0


def test_rate_dram_asserted_access_energy_replaces_estimated_transfer_and_page_terms():
    data = _device()
    data["asserted"] = {"memory.store.energy_pj_per_bit": {
        "scope": "memory.store", "source": "Synthetic whole-access energy for this test.", "value": 4.0}}
    hw = hardware_from_dict(data)
    level, detail = hw.memory[0], _detail(hw)
    assert level.energy_pj_per_bit == 4.0
    assert level.write_energy_pj_per_bit is None and level.activation_energy_pj_per_page is None
    assert "array_energy_requires_act_pre" not in level.dram_timing
    assert detail["authored_terms"] == {"dynamic": ["memory.store.energy_pj_per_bit"]}
    assert detail["estimated_fields"] == ["leakage_w"]
    # The authored access price covers the transfer, so the DQ is not charged again.
    assert detail["missing"] == [] and "dq_energy_missing" not in level.dram_timing


def test_rate_dram_circuit_assertion_still_rejects_authored_energy():
    data = _device(leakage_w=1.0)
    data["asserted"] = {"memory.store.dram_circuit": {
        "scope": "memory.store", "source": "Synthetic circuit.", "value": {"rails_v": {"VDDC": 1.1}}}}
    with pytest.raises(ValueError, match="choose either authored energy or dram_circuit"):
        hardware_from_dict(data)


def test_rate_dram_vendor_disclosure_keeps_label_and_names_estimate():
    data = _device()
    row = {"source": "https://example.org/spec#memory", "scope": "Array energy is not in the product sheet."}
    data["unpublished"] = {"memory.store.energy_pj_per_bit": deepcopy(row), "memory.store.leakage_w": deepcopy(row)}
    hw = hardware_from_dict(data)
    rows = hw.meta["unpublished_inputs"]
    for field in ("energy_pj_per_bit", "leakage_w"):
        disclosed = rows[f"memory.store.{field}"]
        assert disclosed["classification"] == "not published by the vendor"
        assert disclosed["status"] == "estimated"
        assert disclosed["estimate"] == "engineering estimate for memory.store"
    assert not unavailable(hw) & {"memory.store.energy_pj_per_bit", "memory.store.leakage_w"}
    lines = list(disclosure_lines(rows))
    assert "memory.store.leakage_w filled by engineering estimate for memory.store" in lines
    assert any(line.startswith("memory.store.leakage_w [not published by the vendor]") for line in lines)


def test_rate_dram_vendor_disclosure_with_assertion_stays_overridden():
    data = _device()
    data["unpublished"] = {"memory.store.leakage_w": {
        "source": "https://example.org/spec#memory", "scope": "Idle power is not in the product sheet."}}
    data["asserted"] = {"memory.store.leakage_w": {
        "scope": "memory.store", "source": "Synthetic idle measurement for this test.", "value": 3.0}}
    hw = hardware_from_dict(data)
    assert hw.memory[0].leakage_w == 3.0
    assert hw.meta["unpublished_inputs"]["memory.store.leakage_w"]["status"] == "overridden"
    assert _detail(hw)["authored_terms"] == {"idle": ["memory.store.leakage_w"]}


def test_board_idle_replaces_automatic_dram_idle_but_preserves_dynamic_energy():
    data = _device()
    data["package"] = {"static_power_w": 35.0, "static_on_die_fraction": 0.75,
                       "assumptions": {"static_power_w": "Synthetic board idle including memory.",
                                       "static_on_die_fraction": "Three quarters of the idle load is on the logic die."}}
    data["links"]["bump"].update(energy_pj_per_bit=0.5, activity=0.5)
    hw = hardware_from_dict(data)
    level = hw.memory[0]
    assert level.leakage_w == 0
    assert "array_refresh_energy" not in level.dram_timing
    assert _detail(hw)["authored_terms"]["idle"] == ["package.static_power_w"]
    result = _run(hw)
    assert result.energy_by_component["memory:store"] > 0
    assert result.energy_by_component["static"] == pytest.approx(35.0 * result.step_time_s)

"""Charged endpoint and device delays close their timing stage and keep the physical uncertainty disclosed."""

import pytest

from noblewoods.default_assumptions import collect_defaults
from noblewoods.ethernet import KR4, LR4, rates
from noblewoods.fabric import _link, _sku
from noblewoods.memory_completion import memory_paths
from noblewoods.mappers.base import LevelTraffic
from noblewoods.run import load_hw

ALIGNMENT = "attachments.scaleup_board_40g_kr4.registered_endpoint.receive_alignment_ns"
HOST_PHY = "controller_interfaces.hbm3.host_phy"


def test_uncharacterized_kr4_charges_the_ieee_allocation_and_keeps_client_stages_open():
    medium = _sku("scaleup_board_40g_kr4", "attachments")
    link = _link(medium, rates(KR4)[1], medium["reference_route_mm"], 4)
    circuit = link["link_circuits"]
    estimate = circuit["timing_estimates"]["actual_endpoint_latency_ns"]
    assert estimate["classification"] == "standard maximum"
    assert estimate["charged_ns"] == pytest.approx(circuit["endpoint_budget_ns"])
    assert estimate["physical_range_ns"] == pytest.approx([0, circuit["endpoint_budget_ns"]])
    assert link["latency_ns"] == pytest.approx(circuit["endpoint_budget_ns"] + circuit["modeled_channel_flight_ns"])
    # The delay is charged, so the stage closes. Client stages charge nothing and stay open.
    assert "actual_endpoint_latency_ns" not in link["timing_unknown"]
    assert set(link["timing_unknown"]) == {"mac_client_dma_and_intake", "mac_client_framing_and_tail_completion"}
    assert "actual_endpoint_latency_ns" in circuit["unresolved_reasons"]


def test_lr4_charges_the_ieee_allocation_and_keeps_client_stages_open():
    medium = _sku("scaleup_optical_40g_lr4", "attachments")
    mode = medium["ethernet"]
    link = _link(medium, rates(LR4)[1], mode["reference_fiber_mm"], mode["lanes_per_direction"])
    detail = link["link_circuits"]["ethernet"]
    estimate = detail["timing_estimates"]["actual_endpoint_latency_ns"]
    assert estimate["charged_ns"] == pytest.approx(detail["endpoint_budget_ns"])
    assert link["latency_ns"] == pytest.approx(detail["one_way_service_budget_ns"])
    assert set(link["timing_unknown"]) == {"mac_client_dma_and_intake", "mac_client_framing_and_tail_completion"}


def test_registered_kr4_endpoint_adds_a_replayable_receive_alignment_estimate():
    with collect_defaults() as run:
        hw = load_hw("fabric_hbm")
    record = run.values[ALIGNMENT]
    assert record["kind"] == "default assumption" and record["unit"] == "ns"
    assert record["value"] == pytest.approx(3 * 66 / 10.3125)
    assert record["trial_values"] == pytest.approx((66 / 10.3125, 6 * 66 / 10.3125))
    nominal = hw.links["fabric_between"].latency_ns
    with collect_defaults() as trial:
        trial.override = (ALIGNMENT, 0.0)
        bare = load_hw("fabric_hbm").links["fabric_between"].latency_ns
    assert nominal - bare == pytest.approx(record["value"])
    estimate = hw.meta["fabric"]["link_circuits"]["fabric_between"]["timing_estimates"]["actual_endpoint_latency_ns"]
    assert estimate["components_ns"]["registered_pipeline"] == 38.4
    assert not hw.links["fabric_between"].timing_unknown


def test_hbm3_host_phy_estimate_is_charged_once_and_replayable():
    with collect_defaults() as run:
        hw = load_hw("fabric_hbm")
    link = hw.links["hbm_attachment"]
    clock = next(level for level in hw.memory if level.name == "hbm").dram_timing["clock_ns"]
    phy = hw.meta["fabric"]["link_circuits"]["hbm_attachment"]["timing_estimates"]["analog_phy_endpoint"]
    assert run.values[f"{HOST_PHY}.launch_ck"]["value"] == 2
    assert run.values[f"{HOST_PHY}.capture_ck"]["value"] == 3
    assert phy["charged_ns"] == pytest.approx({"request_latency_ns": 2 * clock, "write_latency_ns": 2 * clock,
                                               "latency_ns": 3 * clock})
    assert "analog_phy_endpoint" not in link.timing_unknown
    with collect_defaults() as trial:
        trial.override = (f"{HOST_PHY}.capture_ck", 6)
        slower = load_hw("fabric_hbm").links["hbm_attachment"]
    assert slower.latency_ns - link.latency_ns == pytest.approx(3 * clock)
    assert slower.request_latency_ns == pytest.approx(link.request_latency_ns)
    access = {"hbm": {"operand": LevelTraffic(read_bytes=32)}}
    (path,) = memory_paths(hw, access)
    assert not path.missing
    assert {"links.hbm_attachment.analog_phy_endpoint", "memory.hbm.device_array_timing"} <= path.estimated


def test_receive_alignment_default_is_one_record_across_links_with_different_routes():
    from noblewoods.link_characterization import registered_receive_alignment

    link = {"ethernet": KR4}
    with collect_defaults() as run:
        short = registered_receive_alignment(link, {"endpoint_budget_ns": 840.0}, "scaleup_board_40g_kr4", 38.4,
                                             "links.short.endpoint_characterization.actual_endpoint_latency_ns")
        long = registered_receive_alignment(link, {"endpoint_budget_ns": 600.0}, "scaleup_board_40g_kr4", 38.4,
                                            "links.long.endpoint_characterization.actual_endpoint_latency_ns")
    # The shared record holds only the PHY estimate; each link keeps its own allocation.
    assert short["value_ns"] == long["value_ns"] == pytest.approx(3 * 66 / 10.3125)
    assert (short["allowance_ns"], long["allowance_ns"]) == (840.0, 600.0)
    assert list(run.values) == [ALIGNMENT]
    with pytest.raises(ValueError, match="exceeds the 50 ns endpoint allocation"):
        registered_receive_alignment(link, {"endpoint_budget_ns": 50.0}, "scaleup_board_40g_kr4", 38.4,
                                     "links.tight.endpoint_characterization.actual_endpoint_latency_ns")


@pytest.mark.parametrize("example", ["prefill_decode", "attention_ffn"])
def test_serving_examples_with_two_registered_kr4_links_compile(example):
    from pathlib import Path

    from noblewoods.cli import main

    # Pool boards and the serving link share one attachment over different routes.
    config = Path(__file__).resolve().parents[1] / "examples" / "serving" / f"{example}.yaml"
    assert main(["design", str(config), "--inspect"]) == 0

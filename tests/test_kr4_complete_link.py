"""Complete 40GBASE-KR4 lane power: simulated pilots plus labeled engineering estimates."""

import pytest

from noblewoods.default_assumptions import collect_defaults
from noblewoods.hardware_coverage import network_standby_gaps
from noblewoods.link_characterization import KR4_LANE_ESTIMATE_W
from noblewoods.run import load_hw

ANALOG_IDLE_W = 0.020208285371359117
KEY = "attachments.scaleup_board_40g_kr4.complete_link"


def _between(hw):
    return hw.links["fabric_between"], hw.meta["fabric"]["link_circuits"]["fabric_between"]


@pytest.mark.parametrize("preset", ["fabric_hbm", "fabric_wafer_sram"])
def test_kr4_fabric_prices_the_complete_lane_from_pilots_and_labeled_estimates(preset):
    hw = load_hw(preset)
    link, circuit = _between(hw)
    estimate = circuit["complete_link_estimate"]
    parts = estimate["components_w_per_lane"]
    assert estimate["classification"] == "engineering estimate"
    assert parts["paired_analog_front_end"] == {"value_w": ANALOG_IDLE_W, "basis": "simulated",
                                                "source": "the declared paired analog idle input"}
    for name, (value, _) in KR4_LANE_ESTIMATE_W.items():
        assert parts[name]["value_w"] == value and parts[name]["basis"] == "engineering estimate"
    # Five comparable PCS/MAC blocks scaled from the routed scrambler, shared over four lanes.
    scrambler = circuit["scrambler_power"]
    assert parts["pcs_and_mac_digital"]["value_w"] == pytest.approx(5 * scrambler["idle_w_per_port"] / 4)
    assert link.leakage_w_per_lane == pytest.approx(sum(row["value_w"] for row in parts.values()))
    assert 0.04 < link.leakage_w_per_lane < 0.08  # about 5.5 pJ per raw bit at 10.3125 GBd
    framing = circuit["mac_bytes_per_s"] / circuit["full_frame_payload_bytes_per_s"]
    assert link.energy_pj_per_bit == pytest.approx(5 * scrambler["incremental_pj_per_mac_bit"] * framing)
    assert link.activity == 0.5
    assert "Engineering estimate" in link.assumptions["leakage_w_per_lane"]
    assert "Not measured" in link.assumptions["energy_pj_per_bit"]
    assert not {"energy_pj_per_bit", "leakage_w_per_lane", "activity"} & set(circuit["unresolved_reasons"])
    assert not {"links.fabric_between.energy_pj_per_bit", "links.fabric_between.leakage_w_per_lane"} & set(
        hw.meta.get("unpublished_inputs", {}))
    assert "links.fabric_between.leakage_w_per_lane" not in network_standby_gaps(hw)
    # Timing gaps outside the power estimate stay reported.
    assert "actual_endpoint_latency_ns" in circuit["unresolved_reasons"]


def test_kr4_estimate_is_a_disclosed_default_with_trial_values():
    with collect_defaults() as run:
        link, _ = _between(load_hw("fabric_hbm"))
    idle = run.values[f"{KEY}.idle_w_per_lane"]
    assert idle["kind"] == "default assumption" and idle["value"] == link.leakage_w_per_lane
    low, high = idle["trial_values"]
    # Trials vary only the estimated share; the simulated analog front end stays.
    assert ANALOG_IDLE_W < low < link.leakage_w_per_lane < high
    assert low - ANALOG_IDLE_W == pytest.approx((link.leakage_w_per_lane - ANALOG_IDLE_W) / 2)
    energy = run.values[f"{KEY}.energy_pj_per_bit"]
    assert energy["trial_values"] == pytest.approx((link.energy_pj_per_bit / 2, link.energy_pj_per_bit * 1.5))
    for trial_value in (low, high):
        with collect_defaults() as trial:
            trial.override = (f"{KEY}.idle_w_per_lane", trial_value)
            assert _between(load_hw("fabric_hbm"))[0].leakage_w_per_lane == trial_value


def test_kr4_assertions_replace_the_estimate():
    asserted = {
        "links.fabric_between.leakage_w_per_lane": {
            "scope": "links.fabric_between", "value": 0.07, "source": "Stated complete lane standby."},
        "links.fabric_between.energy_pj_per_bit": {
            "scope": "links.fabric_between", "value": 1.5, "source": "Stated traffic energy."},
        "links.fabric_between.activity": {
            "scope": "links.fabric_between", "value": 0.5, "source": "Stated line activity."},
    }
    with collect_defaults() as run:
        link, circuit = _between(load_hw({"extends": "fabric_hbm", "asserted": asserted}))
    assert (link.leakage_w_per_lane, link.energy_pj_per_bit) == (0.07, 1.5)
    assert "complete_link_estimate" not in circuit
    assert not any(key.startswith(KEY) for key in run.values)


def test_unpriced_kr4_keeps_traffic_energy_unknown_but_counts_standby():
    link, circuit = _between(load_hw({"extends": "fabric_hbm", "system": {"between": {"price_energy": False}}}))
    assert link.energy_pj_per_bit is None
    assert link.leakage_w_per_lane == pytest.approx(circuit["complete_link_estimate"]["applied"]["leakage_w_per_lane"])
    assert set(circuit["complete_link_estimate"]["applied"]) == {"leakage_w_per_lane"}


def test_optical_lr4_power_stays_unknown_without_inputs():
    hw = load_hw({"extends": "fabric_hbm", "system": {"between": {
        "attachment": "scaleup_optical_40g_lr4", "endpoint_characterization": None}}})
    link, circuit = _between(hw)
    assert link.energy_pj_per_bit is None and link.leakage_w_per_lane is None
    assert "complete_link_estimate" not in circuit["ethernet"]
    assert "links.fabric_between.leakage_w_per_lane" in network_standby_gaps(hw)

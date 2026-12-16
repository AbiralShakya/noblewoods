"""Installed DRAM attachment lanes: DQ priced once by the declared lane, and standby charged per lane."""

import pytest

from noblewoods.default_assumptions import collect_defaults
from noblewoods.link_characterization import DQ_LANE_IDLE_ESTIMATE_W
from noblewoods.link_endpoint import bonded_lane_standby, lumped_endpoint
from noblewoods.fabric import catalog
from noblewoods.run import load_hw

LPDDR_IDLE_KEY = "attachments.lpddr_board.endpoint_budget.lpddr5_idle_w_per_lane"


def _tier(hw, name):
    return hw.meta["fabric"]["memory"][name]


def _medium(name):
    return {**catalog()["attachments"][name], "catalog_key": f"attachments.{name}"}


def test_lpddr5_board_budget_prices_dq_once_and_charges_labeled_lane_idle():
    with collect_defaults() as run:
        hw = load_hw("fabric_edge")
    link = hw.links["lpddr_attachment"]
    budget = catalog()["attachments"]["lpddr_board"]["endpoint_budget"]
    assert link.energy_pj_per_bit == budget["energy"]
    energy = _tier(hw, "lpddr")["dram_energy"]
    # The device record takes the attachment's lane price and closes its DQ gap; nothing else prices DQ.
    assert energy["dq_attachment_pj_per_bit"] == link.energy_pj_per_bit
    assert "memory.lpddr.dram_circuit.dq" not in energy["missing"]
    assert not (next(level for level in hw.memory if level.name == "lpddr").dram_timing or {}).get("dq_energy")
    nominal, basis = DQ_LANE_IDLE_ESTIMATE_W["lpddr5"]
    assert link.leakage_w_per_lane == nominal
    assert link.assumptions["leakage_w_per_lane"] == basis and "not measured" in basis
    idle = run.values[LPDDR_IDLE_KEY]
    assert idle["kind"] == "default assumption" and idle["conditional"]
    assert idle["trial_values"] == (nominal / 2, 2 * nominal)
    estimate = hw.meta["fabric"]["link_circuits"]["lpddr_attachment"]["endpoint_idle_estimate"]
    assert estimate["classification"] == "engineering estimate" and estimate["interface"] == "lpddr5"


def test_lpddr5_idle_trial_reaches_the_link():
    nominal, _ = DQ_LANE_IDLE_ESTIMATE_W["lpddr5"]
    with collect_defaults() as trial:
        trial.override = (LPDDR_IDLE_KEY, 2 * nominal)
        assert load_hw("fabric_edge").links["lpddr_attachment"].leakage_w_per_lane == 2 * nominal


def test_asserted_lpddr_attachment_inputs_replace_the_defaults():
    asserted = {
        "links.lpddr_attachment.leakage_w_per_lane": {
            "scope": "links.lpddr_attachment", "value": 0.004, "source": "Stated installed PHY idle."},
        "links.lpddr_attachment.energy_pj_per_bit": {
            "scope": "links.lpddr_attachment", "value": 3.5, "source": "Stated installed PHY transfer energy."},
    }
    with collect_defaults() as run:
        hw = load_hw({"extends": "fabric_edge", "asserted": asserted})
    link = hw.links["lpddr_attachment"]
    assert (link.leakage_w_per_lane, link.energy_pj_per_bit) == (0.004, 3.5)
    assert LPDDR_IDLE_KEY not in run.values
    assert "dq_attachment_pj_per_bit" not in _tier(hw, "lpddr")["dram_energy"]


STATED_STANDBY = {"links.dram_attachment.leakage_w_per_lane": {
    "scope": "links.dram_attachment", "value": 1e-6, "source": "Stated attachment standby."}}


def test_bonded_dram_lane_charges_complete_standby_once():
    hw = load_hw("fabric_direct_dram")
    stated = load_hw({"extends": "fabric_direct_dram", "asserted": STATED_STANDBY})
    link, gross = hw.links["dram_attachment"], stated.links["dram_attachment"]
    reference = hw.meta["fabric"]["link_circuits"]["dram_attachment"]["single_lane_reference"]
    complete = reference["complete_standby_estimate"]
    leakage = bonded_lane_standby(_medium("hybrid_sedram"))["value"]
    assert reference["standby_default"]["value"] == leakage
    parts = complete["components"]
    assert parts["lane_cell_leakage"]["value_w"] == leakage
    # Held-data clocking of two DFF_X1 flops from Liberty internal power at the 1 GHz reference.
    assert parts["held_lane_flop_clocking"]["value_w"] == pytest.approx(2 * (2.419478 + 4.474442) * 1e-6)
    assert parts["clock_net_share"]["basis"] == "engineering estimate"
    assert link.leakage_w_per_lane == pytest.approx(sum(row["value_w"] for row in parts.values()))
    assert 1e-5 < link.leakage_w_per_lane < 5e-5
    # Leakage and flop clocking inside the reference UI move from the transfer price to standby exactly once.
    assert link.energy_pj_per_bit == pytest.approx(gross.energy_pj_per_bit - complete["in_reference_pj_per_ui"])
    assert link.energy_pj_per_bit > 0
    assert _tier(hw, "dram")["dram_energy"]["dq_attachment_pj_per_bit"] == link.energy_pj_per_bit
    row = hw.meta["unpublished_inputs"]["links.dram_attachment.leakage_w_per_lane"]
    assert row["status"] == "overridden" and row["engineering_estimate"]["value"] == link.leakage_w_per_lane


def test_bonded_lane_clock_net_estimate_is_a_disclosed_default():
    key = "attachments.hybrid_sedram.lumped_endpoint.clock_net_fj_per_lane_cycle"
    with collect_defaults() as run:
        nominal = load_hw("fabric_direct_dram").links["dram_attachment"].leakage_w_per_lane
    record = run.values[key]
    assert record["kind"] == "default assumption" and "Not extracted" in record["basis"]
    low, high = record["trial_values"]
    with collect_defaults() as trial:
        trial.override = (key, high)
        assert load_hw("fabric_direct_dram").links["dram_attachment"].leakage_w_per_lane == pytest.approx(
            nominal + (high - record["value"]) * 1e-6)


def test_asserted_bonded_dram_standby_wins():
    hw = load_hw({"extends": "fabric_direct_dram", "asserted": STATED_STANDBY})
    assert hw.links["dram_attachment"].leakage_w_per_lane == 1e-6
    reference = hw.meta["fabric"]["link_circuits"]["dram_attachment"]["single_lane_reference"]
    assert "standby_default" not in reference and "complete_standby_estimate" not in reference


def test_carrier_bond_standby_and_estimated_routed_hbm_dq():
    hw = load_hw("fabric_hbm_hybrid_cache")
    bond = hw.links["carrier_bond"]
    complete = hw.meta["fabric"]["link_circuits"]["carrier_bond"]["single_lane_reference"]["complete_standby_estimate"]
    assert bond.leakage_w_per_lane == complete["value"]
    assert hw.meta["unpublished_inputs"]["links.carrier_bond.leakage_w_per_lane"]["status"] == "overridden"
    link = hw.links["hbm_attachment"]
    detail = _tier(hw, "hbm")["dram_energy"]
    assert detail["dq_attachment_pj_per_bit"] == link.energy_pj_per_bit > 0
    assert not detail["missing"]


def test_device_dq_price_keeps_precedence_over_the_routed_lane():
    hw = load_hw("fabric_hbm")
    energy = _tier(hw, "hbm")["dram_energy"]
    assert "dq_attachment_pj_per_bit" not in energy
    assert hw.links["hbm_attachment"].energy_pj_per_bit is None


def test_budget_interface_without_an_idle_estimate_stays_unknown():
    medium = _medium("gddr_board")
    link = {"energy_pj_per_bit": medium["endpoint_budget"]["energy"], "leakage_w_per_lane": None, "assumptions": {}}
    from noblewoods.link_characterization import apply_lane_standby_default

    assert apply_lane_standby_default(link, medium, technology="gddr6") is None
    assert link["leakage_w_per_lane"] is None
    # Unpriced lumped lanes outside a priced default also stay as they were.
    plain = _medium("hybrid_sram")
    lane = lumped_endpoint(plain, 1.0)
    lane["leakage_w_per_lane"] = None
    assert apply_lane_standby_default(lane, plain) is None and lane["leakage_w_per_lane"] is None


def test_routed_hbm_dq_is_completed_by_the_device_side_estimate_once():
    from noblewoods.link_characterization import AYNA_HBM3E_DATAPATTERN, HBM_BASE_DIE_PHY_IDLE_W_PER_LANE

    with collect_defaults() as run:
        hw = load_hw("fabric_hbm_hybrid_cache")
    link = hw.links["hbm_attachment"]
    circuits = hw.meta["fabric"]["link_circuits"]["hbm_attachment"]
    device = circuits["hbm_device_dq_estimate"]
    parts = device["components"]
    assert device["classification"] == "engineering estimate"
    assert device["pj_per_bit"] == pytest.approx(parts["base_die_phy_pj_per_bit"]["value"] + parts["tsv_pj_per_bit"]["value"])
    # 12-high stack: mean 6.5 crossings of 40 fF at activity 0.5 and 1.1 V.
    assert parts["tsv_pj_per_bit"]["value"] == pytest.approx(0.25 * 6.5 * 40 * 1.21e-3)
    without = load_hw({"extends": "fabric_hbm_hybrid_cache", "asserted": {
        "links.hbm_attachment.energy_pj_per_bit": {
            "scope": "links.hbm_attachment", "value": 1.0, "source": "Stated DQ energy."}}})
    assert "hbm_device_dq_estimate" not in without.meta["fabric"]["link_circuits"]["hbm_attachment"]
    routed = circuits["routed_lane"]
    assert link.energy_pj_per_bit > device["pj_per_bit"]
    detail = _tier(hw, "hbm")["dram_energy"]
    assert detail["dq_attachment_pj_per_bit"] == link.energy_pj_per_bit
    assert not detail["missing"]
    assert routed["source"] in link.assumptions["energy_pj_per_bit"]
    # The whole device data path from the bundled data-pattern coefficients bounds the device-side share.
    pattern = AYNA_HBM3E_DATAPATTERN
    assert device["pj_per_bit"] < device["datapattern_bracket_pj_per_bit"] == pytest.approx(
        pattern["c_dq"] / 2 + pattern["c_t2bit"] * 0.5)
    assert link.leakage_w_per_lane == pytest.approx(without.links["hbm_attachment"].leakage_w_per_lane
                                                     + HBM_BASE_DIE_PHY_IDLE_W_PER_LANE)
    for key in ("tsv_crossing_ff", "base_die_phy_pj_per_bit", "base_die_phy_idle_w_per_lane"):
        record = run.values[f"memory.hbm3_12high.device_dq.{key}"]
        assert record["kind"] == "default assumption" and record["trial_values"]


def test_hbm_device_phy_trial_reaches_the_dq_price():
    key = "memory.hbm3_12high.device_dq.base_die_phy_pj_per_bit"
    nominal = load_hw("fabric_hbm_hybrid_cache").links["hbm_attachment"].energy_pj_per_bit
    with collect_defaults() as trial:
        trial.override = (key, 0.7)
        hw = load_hw("fabric_hbm_hybrid_cache")
    assert hw.links["hbm_attachment"].energy_pj_per_bit == pytest.approx(nominal + 0.35)
    assert _tier(hw, "hbm")["dram_energy"]["dq_attachment_pj_per_bit"] == hw.links["hbm_attachment"].energy_pj_per_bit


def test_bundled_datapattern_coefficients_match_the_device_record():
    import json
    from pathlib import Path

    from noblewoods.link_characterization import AYNA_HBM3E_DATAPATTERN

    path = Path(__file__).resolve().parents[1] / "physical/ramulator/devices/ayna_hbm3e_6400_h200_validated.json"
    pattern = json.loads(path.read_text())["datapattern"]
    assert {key: pattern[key] for key in AYNA_HBM3E_DATAPATTERN} == AYNA_HBM3E_DATAPATTERN

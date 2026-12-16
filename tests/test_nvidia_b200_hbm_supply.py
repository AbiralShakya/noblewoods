"""Installed B200 HBM supply and the modeled attachment."""

import pytest

from noblewoods.hardware_provenance import evidence_for
from noblewoods.run import load_hw


def test_installed_hbm_supply():
    hw = load_hw("nvidia_b200")
    hbm = next(level for level in hw.memory if level.name == "hbm")
    phy = hw.link("hbm_phy")

    assert phy.lanes == 8192
    assert phy.lane_rate_gbps == pytest.approx(7.51953125)
    assert phy.wires_per_bit == 1
    assert phy.shared_directions
    assert phy.bandwidth_bytes_per_s == pytest.approx(7.7e12)
    assert hbm.bandwidth_bytes_per_s == pytest.approx(phy.bandwidth_bytes_per_s)
    assert not hbm.staged_through
    assert hbm.link == phy.name
    assert not hbm.io_included
    assert "Technical Specifications, NVIDIA HGX B200" in phy.source
    assert hbm.request_path is None
    # Device energy is derived from HBM3E 6400 MT/s IDD inputs; the PHY carries no separate price.
    assert hbm.energy_pj_per_bit == pytest.approx((560.7 - 73.3) * 1.1 * 2 * 0.625 / 256, rel=1e-3)
    energy = evidence_for(hw)["fields"]["memory.hbm.energy_pj_per_bit"]
    assert energy["kind"] == "derived" and energy["value"] == hbm.energy_pj_per_bit
    assert any("HBM3E_6400MTs" in item for item in energy["inputs"])
    # The device energy excludes the logic-side PHY, whose energy and idle NVIDIA does not publish.
    fields = evidence_for(hw)["fields"]
    assert "logic-side PHY is separate" in energy["scope"]
    assert phy.energy_pj_per_bit is None and phy.leakage_w_per_lane is None
    disclosed = hw.meta["unpublished_inputs"]
    for field in ("links.hbm_phy.energy_pj_per_bit", "links.hbm_phy.leakage_w_per_lane"):
        assert disclosed[field]["classification"] == "not published by the vendor"
        assert disclosed[field]["status"] == "unavailable"
    assert phy.latency_ns == pytest.approx(8192 / (8 * 7.7e12) * 1e9)
    assert phy.latency_ns == fields["links.hbm_phy.latency_ns"]["value"]

"""Installed B200 HBM supply and the modeled attachment."""

import pytest

from vlsr.hardware_provenance import evidence_for
from vlsr.run import load_hw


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
    # The PHY, then the on-device L2 and crossbar to the SMs: an estimated rate scaled from the A100 L2 per SM,
    # wire energy only (the L2 fill is priced on memory.hbm), and an unpublished delay.
    assert tuple(hbm.link) == (phy.name, "l2_crossbar")
    crossbar = hw.link("l2_crossbar")
    assert crossbar.bandwidth_bytes_per_s == pytest.approx(5120 * 148 / 108 * 1.8557987e9, rel=1e-4)
    assert crossbar.energy_pj_per_bit == pytest.approx(0.25 * 0.1771 * 0.75 ** 2 * 30.36, rel=1e-3)
    assert not crossbar.timing_unknown
    assert "links.l2_crossbar.latency_ns" in hw.meta["unpublished_inputs"]
    assert not hbm.io_included
    assert "Technical Specifications, NVIDIA HGX B200" in phy.source
    assert tuple(hbm.request_path) == ("l2_crossbar", "hbm_column_ca")
    assert hbm.controller_pipeline["memory_side_links"] == 1
    assert "memory.hbm.request_path" not in hw.meta.get("unpublished_inputs", {})
    ca = hw.link("hbm_column_ca")
    assert ca.lanes == 1024
    assert ca.transfer_stripes == 128
    assert hbm.controller_pipeline["request_bytes"] == 2
    assert hbm.controller_pipeline["column_commands"] is True
    assert ca.bandwidth_bytes_per_s == pytest.approx(481.25e9)
    # Device energy is derived from HBM3E 6400 MT/s IDD inputs; the logic-side PHY is priced on the link.
    # plus one L2 array fill per byte (this record has no L2 tier) at the A100 shared-memory SRAM figure.
    # The third part is what random data add to a read of zeros on an H200.
    random = (255.22 - 44.95) / (4523.3 * 8e-3) - (226.70 - 44.95) / (4519.9 * 8e-3)
    assert hbm.energy_pj_per_bit == pytest.approx((560.7 - 73.3) * 1.1 * 2 * 0.625 / 256 + 12.72 / 8 + random, rel=1e-3)
    energy = evidence_for(hw)["fields"]["memory.hbm.energy_pj_per_bit"]
    assert energy["kind"] == "derived" and energy["value"] == hbm.energy_pj_per_bit
    assert any("HBM3E_6400MTs" in item for item in energy["inputs"])
    # The device energy excludes the logic-side PHY, which carries labeled host-PHY estimates.
    fields = evidence_for(hw)["fields"]
    assert "logic-side PHY and crossbar wires are separate" in energy["scope"]
    assert phy.energy_pj_per_bit == fields["links.hbm_phy.energy_pj_per_bit"]["value"] == 0.5
    assert "VLSID64188.2025.00096" in fields["links.hbm_phy.energy_pj_per_bit"]["reason"]
    # The PHY standby is inside the measured module idle charged through package.static_power_w.
    assert phy.leakage_w_per_lane is None and hw.package.static_power_w == 182
    disclosed = hw.meta.get("unpublished_inputs", {})
    assert "links.hbm_phy.energy_pj_per_bit" not in disclosed
    # The HBM device timings end with the burst, whose last unit interval the PHY captures,
    # so the PHY adds no separate delay; the estimate states what stays outside.
    assert phy.latency_ns == 0 and fields["links.hbm_phy.latency_ns"]["estimate"] is True
    assert phy.latency_ns == fields["links.hbm_phy.latency_ns"]["value"]
    assert any("Interposer flight" in item for item in fields["links.hbm_phy.latency_ns"]["inputs"])
    assert hbm.controller_pipeline["device_burst_latency_included"] is True

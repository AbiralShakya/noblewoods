"""Installed A100 HBM supply and the modeled attachment."""

import pytest

from noblewoods.hardware_provenance import evidence_for
from noblewoods.run import load_hw
from noblewoods.unpublished import LABEL


def test_installed_hbm_supply():
    hw = load_hw("nvidia_a100_sxm4_80gb")
    hbm = next(level for level in hw.memory if level.name == "hbm")
    phy = hw.link("hbm_phy")

    assert phy.lanes == 5120
    assert phy.lane_rate_gbps == pytest.approx(3.1859375)
    assert phy.wires_per_bit == 1
    assert phy.shared_directions
    assert phy.bandwidth_bytes_per_s == pytest.approx(2.039e12)
    assert hbm.bandwidth_bytes_per_s == pytest.approx(phy.bandwidth_bytes_per_s)
    assert tuple(hbm.staged_through) == ("l2",)
    assert hbm.link is None
    assert hbm.shared_ceiling_bytes_per_s == pytest.approx(phy.bandwidth_bytes_per_s)
    assert hbm.request_path is None
    # NVIDIA publishes neither HBM2e device energy nor PHY energy; both take the unpublished-input path.
    fields = evidence_for(hw)["fields"]
    unpublished = hw.meta["unpublished_inputs"]
    datasheet = "nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf#page=1"
    for path, obj in (("memory.hbm.energy_pj_per_bit", hbm), ("links.hbm_phy.energy_pj_per_bit", phy)):
        assert obj.energy_pj_per_bit is None
        assert fields.get(path) is None
        row = unpublished[path]
        assert row["classification"] == LABEL and row["status"] == "unavailable"
        assert row["source"].endswith(datasheet) and row["scope"].startswith("A100 SXM4 80GB.")
    assert "HBM2e device energy" in unpublished["memory.hbm.energy_pj_per_bit"]["scope"]
    assert "HBM2e PHY transfer energy" in unpublished["links.hbm_phy.energy_pj_per_bit"]["scope"]
    # The interface record carries its own cited PHY timing; the memory level does not route through it.
    assert phy.latency_ns == fields["links.hbm_phy.latency_ns"]["value"] == 3.5
    assert "JESD235C p.108 Table 67" in fields["links.hbm_phy.latency_ns"]["reason"]

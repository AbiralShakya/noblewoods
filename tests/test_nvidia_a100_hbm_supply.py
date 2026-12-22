"""Installed A100 HBM supply and the modeled attachment."""

import pytest

from vlsr.hardware_provenance import evidence_for
from vlsr.mappers.base import link_path
from vlsr.run import load_hw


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
    assert link_path(hbm) == ("hbm_phy", "l2_crossbar")
    assert hbm.shared_ceiling_bytes_per_s == pytest.approx(phy.bandwidth_bytes_per_s)
    assert tuple(hbm.request_path) == ("l2_crossbar", "hbm_column_ca")
    # The HBM2e stack-side energy is the calibrated whole-interface coefficient less the PHY and command pins
    # charged on the links, so each segment is charged once.
    fields = evidence_for(hw)["fields"]
    unpublished = hw.meta["unpublished_inputs"]
    assert "memory.hbm.energy_pj_per_bit" not in unpublished
    assert hbm.energy_pj_per_bit == pytest.approx(65.3125 / 8 - 1.07 - 1.07 / 16)
    device = fields["memory.hbm.energy_pj_per_bit"]
    assert (device["kind"], device["estimate"]) == ("derived", True)
    # The GPU-side PHY energy is a labelled engineering estimate from a published 3.2 Gb/s HBM2E PHY.
    assert "links.hbm_phy.energy_pj_per_bit" not in unpublished
    estimate = fields["links.hbm_phy.energy_pj_per_bit"]
    assert phy.energy_pj_per_bit == estimate["value"] == 1.07
    assert (estimate["kind"], estimate["estimate"]) == ("derived", True)
    assert estimate["inputs"][0].startswith("Engineering estimate")
    assert "HC2020.SamsungFoundry" in estimate["source"]
    # The PHY delay is the JESD235C strobe skew. Writes take it; the measured HBM read latency already contains
    # it (latency_scope.read lists data_path), so a read is not charged it a second time.
    assert phy.latency_ns == 3.5 and fields["links.hbm_phy.latency_ns"]["estimate"] is True
    assert "JESD235C p.108 Table 67" in phy.source
    assert hbm.controller_pipeline["device_burst_latency_included"] is True
    # The crossbar is inside the measured SM load latencies and the L2 coefficient, so its estimates add no
    # delay or energy; it carries the published L2 read rate.
    crossbar = hw.link("l2_crossbar")
    assert crossbar.timing_unknown == ()
    assert crossbar.latency_ns == 0 and crossbar.energy_pj_per_bit == 0
    assert crossbar.bandwidth_bytes_per_s == pytest.approx(5120 * 1.41e9)
    for field in ("latency_ns", "energy_pj_per_bit", "lanes", "lane_rate_gbps"):
        assert fields[f"links.l2_crossbar.{field}"]["estimate"] is True
    # Column commands: two 2-byte commands per 64-byte access on 320 DDR pins at the DQ-inferred CK, after
    # one 8-byte SM request on the crossbar. The command slots match the DQ rate.
    ca = hw.link("hbm_column_ca")
    assert ca.timing_unknown == () and ca.latency_ns == 0
    assert (ca.lanes, ca.transfer_stripes) == (320, 40)
    assert ca.transfer_clock_ghz == pytest.approx(phy.lane_rate_gbps / 2)
    assert ca.bandwidth_bytes_per_s * hbm.access_granularity_bytes / 4 == pytest.approx(phy.bandwidth_bytes_per_s)
    controller = hbm.controller_pipeline
    assert (controller["column_commands"], controller["request_bytes"], controller["host_request_bytes"]) == (True, 4, 8)
    for field in ("links.hbm_column_ca.lanes", "links.hbm_column_ca.latency_ns",
                  "memory.hbm.controller_pipeline.request_bytes", "memory.hbm.controller_pipeline.host_request_bytes"):
        assert fields[field]["estimate"] is True
    for path in ("memory.hbm.data_path", "memory.hbm.request_path"):
        assert path not in unpublished

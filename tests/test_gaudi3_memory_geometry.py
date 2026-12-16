"""Gaudi 3 HBM2E device command geometry and its scoped service inputs."""

import pytest

from noblewoods.hardware_provenance import evidence_for
from noblewoods.run import load_hw


def test_gaudi3_hbm_charges_device_bursts_with_cited_inputs():
    hw = load_hw("intel_gaudi3")
    hbm = next(level for level in hw.memory if level.name == "hbm")
    fields = evidence_for(hw)["fields"]

    # One JEDEC HBM2E pseudo-channel burst: 64 data bits per beat, burst length 4.
    granule = fields["memory.hbm.access_granularity_bytes"]
    assert hbm.access_granularity_bytes == granule["value"] == 64 * 4 // 8
    assert granule["kind"] == "derived"
    assert "JESD235D" in granule["source"]
    # The scope is the device-side burst; controller coalescing stays outside it.
    assert "Controller-client coalescing" in granule["source"]

    # Peak aggregate issue interval of one such burst at the published 3.7 TB/s.
    assert hbm.indexed_read_issue_ns == pytest.approx(32 / 3.7e12 * 1e9)
    assert fields["memory.hbm.indexed_read_issue_ns"]["value"] == hbm.indexed_read_issue_ns

    energy = fields["memory.hbm.energy_pj_per_bit"]
    assert hbm.energy_pj_per_bit == energy["value"] == 4.3
    assert energy["kind"] == "published"
    assert "15-6_Tue_14482.pdf" in energy["source"]

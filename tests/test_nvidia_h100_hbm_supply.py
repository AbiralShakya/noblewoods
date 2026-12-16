"""H100 SXM installed HBM supply and staging."""

import pytest

from noblewoods.mappers.base import LevelTraffic
from noblewoods.memory_completion import memory_paths
from noblewoods.run import load_hw


def test_h100_sxm_installed_hbm_supply():
    hw = load_hw("nvidia_h100_sxm")
    hbm = next(level for level in hw.memory if level.name == "hbm")
    phy = hw.link("hbm_phy")

    assert phy.lanes == 5120
    assert phy.lane_rate_gbps == pytest.approx(5.234375)
    assert phy.wires_per_bit == 1
    assert phy.shared_directions
    assert phy.bandwidth_bytes_per_s == pytest.approx(3.35e12)
    assert hbm.bandwidth_bytes_per_s == pytest.approx(phy.bandwidth_bytes_per_s)
    assert hbm.shared_ceiling_bytes_per_s == pytest.approx(phy.bandwidth_bytes_per_s)
    assert tuple(hbm.staged_through) == ("l2",)
    assert hbm.link == "hbm_phy"
    assert hbm.request_path is None
    assert hbm.energy_pj_per_bit is None
    assert phy.energy_pj_per_bit is None
    assert phy.latency_ns is None


def test_h100_sxm_hbm_completion_requires_directional_timing():
    hw = load_hw("nvidia_h100_sxm")
    access = {"hbm": {"tensor": LevelTraffic(read_bytes=32, write_bytes=32)}}
    read, write = memory_paths(hw, access)

    assert (read.direction, write.direction) == ("read", "write")
    assert {
        "memory.hbm.controller_pipeline",
        "memory.hbm.latency_ns",
        "memory.hbm.request_path",
    } <= read.missing
    assert "memory.hbm.write_latency_ns" in write.missing
    # The installed DQ interface carries the data, so its unpublished latency is the open gap.
    for path in (read, write):
        assert "links.hbm_phy.latency_ns" in path.missing
        assert "memory.hbm.data_path" not in path.missing
        assert [stage.resource for stage in path.stages] == (
            ["memory:hbm", "link:hbm_phy"] if path.direction == "read" else ["link:hbm_phy", "memory:hbm"])

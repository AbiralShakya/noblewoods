"""H100 SXM installed HBM supply and staging."""

import pytest

from vlsr.mappers.base import LevelTraffic
from vlsr.memory_completion import memory_paths
from vlsr.run import load_hw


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
    # The PHY, then the SM-to-L2 crossbar, which also carries the 8-byte SM read request.
    assert tuple(hbm.link) == ("hbm_phy", "l2_crossbar")
    assert tuple(hbm.request_path) == ("l2_crossbar",) and hbm.controller_pipeline["request_bytes"] == 8
    assert hw.link("l2_crossbar").energy_pj_per_bit == pytest.approx(0.756)
    # HBM3 device read energy above active standby: the HBM3E reference burst current scaled from its 1.6 GHz CK
    # to the H100 CK, over the two-CK burst at that clock.
    ck = 1.30859375e9
    # The currents are for zeros; random data add what an H200 reading them draws over the same board reading zeros.
    random = (255.22 - 44.95) / (4523.3 * 8e-3) - (226.70 - 44.95) / (4519.9 * 8e-3)
    assert hbm.energy_pj_per_bit == pytest.approx(
        (560.7 - 73.3) * 1e-3 * (ck / 1.6e9) * 1.1 * (2 / ck) / 256 * 1e12 + random, rel=1e-4)
    assert phy.energy_pj_per_bit == pytest.approx(0.5)
    assert phy.latency_ns == pytest.approx(4.0)
    assert phy.activity == pytest.approx(0.5)
    assert hbm.write_latency_ns == pytest.approx(6.11343)
    # HBM standby is inside the measured module idle charged through package.static_power_w.
    assert not hbm.leakage_w and hw.package.static_power_w == pytest.approx(73.3)
    assert hbm.controller_pipeline["clock_ghz"] == pytest.approx(1.30859375)
    assert (hbm.controller_pipeline["request_cycles"], hbm.controller_pipeline["response_cycles"]) == (1, 0)


def test_h100_sxm_hbm_completion_requires_directional_timing():
    hw = load_hw("nvidia_h100_sxm")
    access = {"hbm": {"tensor": LevelTraffic(read_bytes=32, write_bytes=32)}}
    read, write = memory_paths(hw, access)

    assert (read.direction, write.direction) == ("read", "write")
    # The SM read request crosses the stated SM-to-L2 crossbar, whose delay is unpublished.
    assert {"memory.hbm.latency_ns", "links.l2_crossbar.latency_ns"} <= read.missing
    assert "memory.hbm.request_path" not in read.missing
    assert "memory.hbm.controller_pipeline" not in read.missing
    assert "memory.hbm.write_latency_ns" not in write.missing
    # The installed DQ interface carries the data with its estimated PHY traversal; the SM-to-L2 crossbar carries
    # the read request out and the returned data back, and the write payload on its way to HBM3.
    for path in (read, write):
        assert "links.hbm_phy.latency_ns" not in path.missing
        assert "memory.hbm.data_path" not in path.missing
        assert [stage.resource for stage in path.stages if stage.resource] == (
            ["link:l2_crossbar", "memory:hbm", "link:hbm_phy", "link:l2_crossbar"] if path.direction == "read"
            else ["link:l2_crossbar", "link:hbm_phy", "memory:hbm"])

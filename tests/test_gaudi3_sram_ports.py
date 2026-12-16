from dataclasses import replace

import pytest

from noblewoods.mappers.base import LevelTraffic, transfer_times
from noblewoods.run import load_hw


def test_gaudi3_l2_directional_service():
    hw = load_hw("intel_gaudi3")
    sram = next(level for level in hw.memory if level.name == "sram_l2")
    assert sram.read_ceiling_bytes_per_s == pytest.approx(12.8e12)
    assert sram.write_ceiling_bytes_per_s == pytest.approx(6.4e12)
    assert sram.shared_ceiling_bytes_per_s == pytest.approx(19.2e12)

    read = transfer_times(hw, {"sram_l2": {"in": LevelTraffic(read_bytes=12_800)}}, 1.0)
    write = transfer_times(hw, {"sram_l2": {"out": LevelTraffic(write_bytes=12_800)}}, 1.0)
    mixed_traffic = {"sram_l2": {
        "in": LevelTraffic(read_bytes=12_800), "out": LevelTraffic(write_bytes=6_400),
    }}
    mixed = transfer_times(hw, mixed_traffic, 1.0)
    assert read["memory:sram_l2"] == pytest.approx(1e-9, abs=0)
    assert write["memory:sram_l2"] == pytest.approx(2e-9, abs=0)
    assert mixed["memory:sram_l2"] == pytest.approx(1e-9, abs=0)

    reduced_shared = replace(sram, shared_ceiling_bytes_per_s=9.6e12)
    constrained_hw = replace(hw, memory=[
        reduced_shared if level.name == sram.name else level for level in hw.memory
    ])
    constrained = transfer_times(constrained_hw, mixed_traffic, 1.0)
    assert constrained["memory:sram_l2"] == pytest.approx(2e-9, abs=0)


def test_gaudi3_ethernet_rate_is_independent_of_unpublished_port_power():
    hw = load_hw("intel_gaudi3")
    network = hw.system.interconnect
    assert network.link_bandwidth_bytes_per_s == 25e9
    assert network.links_per_chip == 21
    for field in ("energy_pj_per_bit", "idle_w_per_port"):
        assert getattr(network, field) is None
        evidence = hw.meta["unpublished_inputs"][f"system.interconnect.{field}"]
        assert evidence["status"] == "unavailable"
        assert "intel.com" in evidence["source"]

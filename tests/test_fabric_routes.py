"""Controller routes connect physical track, clock and circuit budgets."""

from math import floor, sqrt

import pytest

from noblewoods.fabric_routes import controller_route
from noblewoods.spec import _link_from_dict


def test_longer_route_increases_transfer_cost_and_can_limit_lane_count():
    area, banks, clock = 840, 8, 0.39
    short_config, short = controller_route("bus", area, banks, clock, 3e12, 2.0)
    config, long = controller_route("bus", area, banks, clock, 3e12)
    route = sqrt(area) / 2
    per_wire_area_mm2 = 0.8e-3 * route  # M8 pitch times the default half-die run
    expected = banks * (floor(area / 2 / per_wire_area_mm2) // banks)
    assert long["lane_count"] == expected
    assert long["capacity_bytes_per_s"] == pytest.approx(expected * clock * 1e9 / 8)
    assert long["capacity_bytes_per_s"] < short["capacity_bytes_per_s"]
    assert long["energy_pj_per_bit"] > short["energy_pj_per_bit"]
    assert long["latency_ns"] > short["latency_ns"]
    assert long["area_mm2"] > 0
    assert long["idle_w"] > 0
    link = _link_from_dict("bus", config, "45nm")
    assert link.bandwidth_bytes_per_s == long["capacity_bytes_per_s"]
    assert link.energy_pj_per_bit == long["energy_pj_per_bit"]
    assert _link_from_dict("bus", short_config, "45nm").latency_ns == short["latency_ns"]


@pytest.mark.parametrize("length", [0.0, 50.0])
def test_reject_nonphysical_die_route_length(length):
    with pytest.raises(ValueError, match="die diagonal"):
        controller_route("bus", 840, 8, 0.39, 1.596e12, length)

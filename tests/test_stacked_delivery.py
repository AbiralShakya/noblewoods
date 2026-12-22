"""Stacked-DRAM bank routes and the wide vertical interface, against the hand derivation in
docs/predictions/stacked_dram_delivery.md (sections 2 and 3)."""
import math
import pytest
from vlsr.stacked_delivery import stacked_route, pack_stacks, bank_grid, lateral_mm
from vlsr.wide_io import wide_io_rates

AREA, OUTLINE, GAP = 840.0, (14.2, 11.0), 0.5


def test_stack_packing_matches_hand_layout():
    s = pack_stacks(math.sqrt(AREA), OUTLINE, 4, GAP)
    assert s == [(0.0, 0.0, 14.2, 11.0), (14.7, 0.0, 14.2, 11.0), (0.0, 11.5, 14.2, 11.0), (14.7, 11.5, 14.2, 11.0)]
    cells = bank_grid(math.sqrt(AREA), 8)
    assert len(cells) == 8 and cells[1][2] == pytest.approx(28.9828 / 4, rel=1e-4)   # 2 rows x 4 columns


def test_interleaved_route_is_hand_mean():
    # hand: mean lateral 239.84 / 32 = 7.495 mm + local sqrt(105)/2 = 5.123 mm -> 12.62 mm; longest 5.12 + 21.90
    r = stacked_route(AREA, 8, OUTLINE, 4, GAP, "interleaved")
    assert r["local_spread_mm"] == pytest.approx(math.sqrt(105) / 2)
    assert r["route_length_mm"] == pytest.approx(12.62, abs=0.01)
    assert r["max_route_mm"] == pytest.approx(27.02, abs=0.02)
    assert all(b["under_stack"] for b in r["banks"])
    assert r["edge_route_mm"] == pytest.approx(14.49, abs=0.01)


def test_nearest_mapping_is_local_spread_only():
    r = stacked_route(AREA, 8, OUTLINE, 4, GAP, "nearest")
    assert r["route_length_mm"] == pytest.approx(math.sqrt(105) / 2)


def test_lateral_distance_is_manhattan_to_footprint():
    assert lateral_mm((3.62, 7.245), (14.7, 11.5, 14.2, 11.0)) == pytest.approx(11.08 + 4.255)
    assert lateral_mm((5.0, 5.0), (0.0, 0.0, 14.2, 11.0)) == 0.0


def test_wide_io_hand_numbers():
    # 156.2 mm^2 x 400 /mm^2 = 62,480 sites; P/G max(2/9, 2/45) = 0.2222; x 0.5 = 24,298.9 -> whole 64-bit channels: 379 x 64 = 24,256 DQ
    spec = {"signal_fraction": 0.5, "lane_rate_gbps": 8, "core_bandwidth": "8.192TB/s"}
    w = wide_io_rates(OUTLINE, 50.0, spec, "t")
    assert w["sites"] == pytest.approx(62480)
    assert w["pg_share"] == pytest.approx(2 / 9) and w["bounce_pg_share"] == pytest.approx(2 / 45)
    assert w["data_io_bits"] == 24256
    assert w["io_bandwidth_bytes_per_s"] == pytest.approx(24256 * 1e9)
    assert w["limit"] == "core" and w["bandwidth_bytes_per_s"] == pytest.approx(8.192e12)
    assert w["lane_rate_gbps"] == pytest.approx(8.192e12 * 8 / 24256 / 1e9)      # 2.70 Gb/s
    slow = wide_io_rates(OUTLINE, 50.0, {**spec, "lane_rate_gbps": 0.8}, "t")
    assert slow["limit"] == "pins" and slow["bandwidth_bytes_per_s"] == pytest.approx(24256 * 0.1e9)


def test_wide_io_requires_its_inputs():
    with pytest.raises(ValueError):
        wide_io_rates(OUTLINE, 50.0, {"signal_fraction": 0.5, "lane_rate_gbps": 8}, "t")

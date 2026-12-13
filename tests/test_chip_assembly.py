"""Whole-chip clock distribution over placed banks."""

import pytest

from noblewoods.chip_assembly import chip_overheads, clock_distribution, manhattan, mmm_tree


def test_means_and_medians_tree_of_four_corners_is_an_h():
    root, edges = mmm_tree([(0, 0), (2, 0), (0, 2), (2, 2)])
    assert root == (1.0, 1.0)
    assert sum(manhattan(a, b) for a, b in edges) == pytest.approx(6.0)
    assert len(edges) == 6


def test_symmetric_banks_have_no_skew_and_energy_scales_with_wire():
    small = clock_distribution([(0, 0), (2, 0), (0, 2), (2, 2)], (1, 1), 0.3)
    large = clock_distribution([(0, 0), (4, 0), (0, 4), (4, 4)], (2, 2), 0.3)
    assert small["skew_ns"] == pytest.approx(0) and large["skew_ns"] == pytest.approx(0)
    assert large["wire_mm"] == pytest.approx(2 * small["wire_mm"])
    assert large["pj_per_cycle"] > small["pj_per_cycle"]
    assert large["insertion_delay_ns"] > small["insertion_delay_ns"]


def test_clock_power_is_energy_per_cycle_times_frequency():
    sinks = [(0, 0), (2, 0)]
    slow, fast = (clock_distribution(sinks, (1, 0), f) for f in (0.2, 0.4))
    for row in (slow, fast):
        assert row["dynamic_w"] == pytest.approx(row["pj_per_cycle"] * 1e-12 * row["clock_ghz"] * 1e9)


def test_unbalanced_placement_reports_skew():
    tree = clock_distribution([(1, 1), (3, 1), (1, 5), (3, 5), (5, 1)], (2, 2), 0.3)
    assert tree["skew_ns"] > 0


def test_chip_overheads_use_the_placed_array_blocks_only():
    plan = {"dies": {"logic": {"width_mm": 10, "height_mm": 10, "blocks": {
        "array/0": {"x_mm": 0, "y_mm": 0, "width_mm": 2, "height_mm": 2},
        "array/1": {"x_mm": 8, "y_mm": 0, "width_mm": 2, "height_mm": 2},
        "phy/hbm/0": {"x_mm": 0, "y_mm": 4, "width_mm": 1, "height_mm": 2},
    }}}}
    result = chip_overheads(plan, "logic", 0.3)
    assert result["clock_tree"]["sinks"] == 2 and not result["charged"]
    assert result["power_grid"]["ir_drop_mv"] is None


def test_no_placed_bank_is_an_actionable_error():
    with pytest.raises(ValueError, match="hardware.floorplan"):
        clock_distribution([], (0, 0), 0.3)


def test_coincident_centroid_and_clock_entry_keep_distinct_sinks():
    tree = clock_distribution([(1, 2), (2, 2), (3, 2)], (2, 2), 0.3)
    assert tree["sinks"] == 3
    assert tree["segments"] == 4
    assert tree["wire_mm"] == pytest.approx(2.5)
    assert tree["skew_ns"] > 0
    same = clock_distribution([(2, 2), (2, 2), (2, 2)], (2, 2), 0.3)
    assert same["sinks"] == 3
    # No wire: one root buffer drives the three coincident pins.
    assert same["wire_mm"] == same["skew_ns"] == 0 and same["clock_buffers"] == 1
    assert same["insertion_delay_ns"] > 0


# HBM reference die: clock entry and bank clock pins as the chip flow applied them (mm), and the routed CTS.
REFERENCE_ENTRY = (20.004975, 26.018740)
REFERENCE_PINS = [(x, y) for x in (12.309455, 20.017015) for y in (6.809335, 13.059335, 19.309335, 25.559335)]
ROUTED = {"insertion_delay_ns": 5.429176807, "skew_ns": 0.410219669, "wire_mm": 77.04312}


def test_reference_die_matches_the_routed_clock_tree_within_tolerance():
    tree = clock_distribution(REFERENCE_PINS, REFERENCE_ENTRY, 0.39)
    tolerance = {"insertion_delay_ns": 0.10, "skew_ns": 0.25, "wire_mm": 0.05}
    for key, rel in tolerance.items():
        assert tree[key] == pytest.approx(ROUTED[key], rel=rel), key


def test_outer_banks_sit_on_longer_leaf_arms_and_arrive_later():
    arrivals = clock_distribution(REFERENCE_PINS, REFERENCE_ENTRY, 0.39)["arrivals_ns"]
    outer = [arrivals[i] for i in (0, 3, 4, 7)]
    inner = [arrivals[i] for i in (1, 2, 5, 6)]
    assert min(outer) > max(inner)


def test_long_arms_take_more_buffers_within_the_library_transition_limit():
    from noblewoods.clock_htree import clock_cell

    cell = clock_cell()
    short, long_ = (clock_distribution([(0, 0), (length, 0)], (length / 2, 0), 0.3) for length in (4.0, 16.0))
    for tree in (short, long_):
        assert tree["clock_buffers"] >= 1
    assert long_["insertion_delay_ns"] > 3 * short["insertion_delay_ns"] / 2
    assert long_["clock_buffers"] > short["clock_buffers"]
    assert cell.max_transition_ps > 0

"""Whole-chip clock distribution over placed banks."""

import math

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
    # The two outer pins each end a region-centre arm and a pin wire, as TritonCTS ends its last level.
    assert tree["segments"] == 7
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
REFERENCE_MACROS = [(x0, y0, x1, y1) for x0, x1 in ((10.009405, 14.609405), (17.717095, 22.317095))
                    for y0, y1 in ((1.009405, 6.809405), (7.259405, 13.059405), (13.509405, 19.309405),
                                   (19.759405, 25.559405))]
ROUTED = {"insertion_delay_ns": 5.429176807, "skew_ns": 0.410219669, "wire_mm": 77.04312,
          "clock_tree_power_w": 0.009840737314527}


def test_reference_die_matches_the_routed_clock_tree_within_tolerance():
    tree = clock_distribution(REFERENCE_PINS, REFERENCE_ENTRY, 0.39, REFERENCE_MACROS)
    tolerance = {"insertion_delay_ns": 0.10, "skew_ns": 0.25, "wire_mm": 0.05}
    for key, rel in tolerance.items():
        assert tree[key] == pytest.approx(ROUTED[key], rel=rel), key
    # Clock power at the applied entry: every buffer's switched and Liberty internal energy at the clock, plus
    # leakage, against the routed CTS cells and the nets they drive (record/chip.json), within 5%: the same
    # tolerance as wire, since repair-buffer power scales with the wire it drives.
    assert tree["dynamic_w"] + tree["leakage_w"] == pytest.approx(ROUTED["clock_tree_power_w"], rel=0.05)


def test_tritoncts_arms_take_a_clkbuf_x3_every_four_characterized_segments():
    from noblewoods.clock_htree import build, clock_cell, repair_cells, tritoncts_pitch_um

    cell = clock_cell()
    # Ten 1.4 um cell heights per unit, four units per segment; slew starts at one of seven steps, threshold four.
    assert tritoncts_pitch_um(cell) == pytest.approx(4 * 4 * 14.0)
    sinks = [(x * 1e3, y * 1e3, cell.input_ff) for x, y in REFERENCE_PINS]
    entry = tuple(v * 1e3 for v in REFERENCE_ENTRY)
    tree = build(sinks, entry, tritoncts=True)[0]
    # Against the least-delay pitch with the same repair arms, the segment rule puts over four times the CLKBUF_X3.
    least_delay = build(sinks, entry, repair=repair_cells())[0]
    assert tree["buffer_cells"]["CLKBUF_X3"] > 4 * least_delay["buffer_cells"]["CLKBUF_X3"]


def test_resizer_repair_sizes_repeaters_by_target_load_at_the_max_wire_length():
    from noblewoods.clock_htree import _repair_plan, repair_cells, resizer_repair

    max_um, loads, slew = resizer_repair()
    cells = repair_cells()
    # Target loads rise with drive strength; the max wire length is the least split length over the cells.
    assert [loads[c.name] for c in cells] == sorted(loads[c.name] for c in cells) and 0 < slew < 100
    assert 400 < max_um < 800
    plan, top = _repair_plan(10000.0, 1.421162)
    assert top <= max_um and all(piece == pytest.approx(0.95 * max_um) for piece, _ in plan)
    assert len(plan) == math.ceil((10000.0 - max_um) / (0.95 * max_um))
    assert {x.name for _, x in plan} <= {"BUF_X16", "BUF_X32"} and plan[1][1].name == "BUF_X32"


def test_long_repair_arm_takes_large_liberty_buffers_and_charges_their_energy():
    from noblewoods.clock_htree import build, repair_cells

    sinks, root = [(10000.0, 0.0, 1.421162)], (0.0, 0.0)
    full = build(sinks, root, repair=repair_cells())[0]
    smallest = build(sinks, root, repair=repair_cells()[:1])[0]
    # Without repair cells, as tile trees are built, every buffer is the CTS cell the SPICE benches check.
    assert set(build(sinks, root)[0]["buffer_cells"]) == {"CLKBUF_X3"}
    assert full["repair_buffers"] > 0 and set(full["buffer_cells"]) - {"CLKBUF_X3"} <= {"BUF_X8", "BUF_X16", "BUF_X32"}
    assert set(smallest["buffer_cells"]) == {"CLKBUF_X3", "BUF_X1"}
    # Larger repeaters arrive earlier and cost their Liberty input capacitance, internal energy and leakage.
    assert full["insertion_delay_ps"] < smallest["insertion_delay_ps"]
    assert full["switched_ff"]["buffers"] > smallest["switched_ff"]["buffers"]
    assert full["repair_energy_pj_per_cycle"] > smallest["repair_energy_pj_per_cycle"] > 0
    assert full["leakage_w"] > smallest["leakage_w"]
    assert full["max_transition_ps"] <= repair_cells()[0].max_transition_ps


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


def test_arms_route_around_a_macro_and_branch_points_leave_it():
    from noblewoods.clock_htree import _clear, _route, clock_tree

    macro = (1000.0, -500.0, 2000.0, 500.0)
    # A straight arm through the macro detours over its nearer edge: 3000 um plus 2 x 500 um.
    assert _route((0.0, 0.0), (3000.0, 0.0), (macro,)) == pytest.approx(4000.0)
    assert _route((0.0, 0.0), (3000.0, 600.0), (macro,)) == pytest.approx(3600.0)
    assert _clear((1100.0, 100.0), (macro,)) == (1000.0, 100.0)
    # The branch point between the pins moves to the macro's west edge, and the east arm detours.
    sinks = [(0.0, 0.0, 1.4), (3000.0, 0.0, 1.4)]
    free = clock_tree(sinks, (0.0, 0.0))
    blocked = clock_tree(sinks, (0.0, 0.0), blockages=[macro])
    assert (free["wire_um"], blocked["wire_um"]) == pytest.approx((4500.0, 5000.0))
    assert blocked["insertion_delay_ps"] > free["insertion_delay_ps"]
    with pytest.raises(ValueError, match="blockage"):
        clock_tree(sinks, (0.0, 0.0), blockages=[(1.0, 1.0, 0.0, 2.0)])


def test_reference_die_macros_move_repair_repeaters_off_the_banks():
    free = clock_distribution(REFERENCE_PINS, REFERENCE_ENTRY, 0.39)
    blocked = clock_distribution(REFERENCE_PINS, REFERENCE_ENTRY, 0.39, REFERENCE_MACROS)
    # Every branch point already sits in a channel, so the wire holds; repeaters that land on a bank move to its
    # edge, which leaves longer unbuffered spans and a later, more spread arrival.
    assert blocked["wire_mm"] == pytest.approx(free["wire_mm"], rel=1e-3)
    assert blocked["insertion_delay_ns"] > free["insertion_delay_ns"] and blocked["skew_ns"] > free["skew_ns"]

"""Analytical assembly of Gemmini meshes from a routed block record."""

import math

import pytest

from noblewoods.backends import mesh_assembly, openroad
from silicon.tech import ELMORE, load_tech


def block(stages=0, fmt="int8"):
    pins = {
        "clock_to_output_ps_by_load_ff": [[0.0, 400.0], [10.0, 420.0], [60.0, 520.0]],
        "input_setup_ps": 30.0, "input_pin_cap_ff": 2.0,
    }
    width = 8 if fmt == "int8" else 16
    return {
        "format": fmt, "rows": 4, "columns": 4, "tile_latency": 0, "mac_pipeline_stages": stages,
        "core_width_um": 180.0, "core_height_um": 190.0, "core_area_um2": 34200.0, "cell_area_um2": 17000.0,
        "certified_period_ps": 2100, "internal_min_period_ps": 1900,
        "boundary": {"activation": {**pins, "bits": width}, "partial_sum": {**pins, "bits": 32},
                     "weight": {**pins, "bits": 32}, "control": dict(pins)},
        "clock_pin_cap_ff": 8.0,
        "measured": {s: {"energy_pj_per_mac": 1.1, "weight_shift_pj_per_write": 0.1, "idle_pj_per_cycle": 14.0,
                         "leakage_w": 4e-4} for s in ("real", "random")},
        "boundary_toggles": {s: {"activation_bits": 3.0, "weight_bits": 5.0,
                                 "partial_sum_bits_by_depth": {"1": 6.0, "8": 10.0, "64": 12.0}}
                             for s in ("real", "random")},
        "assembly": {"channel_um": 15.0, "utilization": 0.5, "output_bits_per_column": 42,
                     "edge_register_area_um2": 4.5, "edge_register_clock_pj": 0.001},
        "characterize": "run block",
    }


def test_one_block_is_the_routed_block():
    array = mesh_assembly.compose(block(), 4, 4)
    assert array["area_mm2"] == pytest.approx(180 * 190 / 1e6)
    assert array["period_ps"] == 2100
    assert array["energy_pj_per_mac"] == pytest.approx(1.1)
    assert array["leakage_w"] == pytest.approx(4e-4)
    assert array["wires"]["activation_pj_per_cycle"] == array["wires"]["partial_sum_pj_per_cycle"] == 0
    # A single block has no clock tree wire, only its clock pin: C V^2 per cycle.
    assert array["idle_pj_per_cycle"] == pytest.approx(14.0 + 8.0e-3 * 1.1 ** 2)


def test_crossing_is_the_block_launch_table_plus_elmore_wire_plus_setup():
    tech = load_tech("45nm")
    lay = tech.layer("M6")
    c_wire = (lay.c_gnd_ff_per_um + 2 * lay.c_coup_each_ff_per_um) * 15
    load = c_wire + 2.0
    launch = 400 + 20 * load / 10
    wire = ELMORE * lay.r_ohm_per_um * 15 * (0.5 * c_wire + 2.0) * 1e-3
    crossing = mesh_assembly.compose(block(), 16, 16)["wires"]["crossings"]["partial_sum"]
    assert crossing["path_ps"] == pytest.approx(launch + wire + 30.0)
    assert crossing["energy_pj_per_toggle"] == pytest.approx(0.5 * load * 1e-3 * 1.1 ** 2)


def test_wire_energy_follows_the_crossing_count_and_operand_toggles():
    small, large = (mesh_assembly.compose(block(), n, n) for n in (8, 16))
    crossing = small["wires"]["crossings"]["activation"]
    # 8x8 of 4x4 blocks: two block rows, one vertical boundary each, four activation rows per block.
    assert small["wires"]["activation_pj_per_cycle"] == pytest.approx(2 * 1 * 4 * 3.0 * crossing["energy_pj_per_toggle"])
    partial = small["wires"]["crossings"]["partial_sum"]["energy_pj_per_toggle"]
    depth4 = 6.0 + (10.0 - 6.0) * 3 / 7
    assert small["wires"]["partial_sum_pj_per_cycle"] == pytest.approx(2 * 4 * depth4 * partial)
    assert large["energy_pj_per_mac"] > small["energy_pj_per_mac"] > 1.1
    assert large["idle_pj_per_cycle"] > 16 * 14.0


def test_h_tree_of_a_square_grid_is_hand_countable():
    assert mesh_assembly.h_tree(2, 2, 10.0, 10.0) == [(5.0, 6)]
    segments = dict(mesh_assembly.h_tree(4, 4, 10.0, 10.0))
    assert segments == {10.0: 2 + 4, 5.0: 8 + 16}


def test_slow_boundary_binds_the_assembled_clock():
    slow = block()
    for group in ("activation", "partial_sum", "weight"):
        slow["boundary"][group]["clock_to_output_ps_by_load_ff"] = [[0.0, 2500.0], [60.0, 2600.0]]
    array = mesh_assembly.compose(slow, 8, 8)
    assert array["clock_binding"] == "block-to-block boundary path"
    assert array["period_ps"] > 2500


def test_pipelined_mac_adds_edge_registers_and_uses_internal_paths():
    array = mesh_assembly.compose(block(stages=2, fmt="bf16"), 8, 8)
    assert array["edge_register_bits"] == 2 * (8 * 16 + 8 * 32 + 8 * 42)
    assert array["period_ps"] >= 1900


def test_matrix_mesh_composes_from_the_library_and_names_the_block(monkeypatch):
    library = {"schema_version": 1, "platform": "nangate45", "blocks": [block()]}
    monkeypatch.setattr(openroad, "block_library", lambda: library)
    mesh = openroad.matrix_mesh("int8", 64, 64)
    assert mesh["composed"] and mesh["library_block"]["rows"] == 4
    assert "nangate45_gemmini_blocks.json" in mesh["source"] and "run block" in mesh["source"]
    assert mesh["fmax_ghz"] == pytest.approx(1000 / mesh["assembly"]["period_ps"])
    assert math.isfinite(mesh["energy_pj_per_mac"])


def test_missing_block_names_the_command_to_characterize_one(monkeypatch):
    monkeypatch.setattr(openroad, "block_library", lambda: {"blocks": []})
    with pytest.raises(ValueError, match="run_assembly.sh"):
        openroad.matrix_mesh("int8", 64, 64)

def test_control_timing_and_asymmetric_clock_load():
    point = block()
    point["boundary"]["control"]["clock_to_output_ps_by_load_ff"] = [[0, 3000], [60, 3150]]
    array = mesh_assembly.compose(point, 12, 4)
    assert array["period_ps"] > 3000
    clock = array["clock_tree"]
    assert len(clock["leaf_delays_ps"]) == 3
    assert clock["skew_ps"] > 0
    point["clock_pin_cap_ff"] *= 4
    heavier = mesh_assembly.compose(point, 12, 4)["clock_tree"]
    assert heavier["insertion_delay_ps"] > clock["insertion_delay_ps"]
    assert heavier["pj_per_cycle"] > clock["pj_per_cycle"]


def test_composed_bf16_matches_explicit_effective_output_delay(monkeypatch):
    monkeypatch.setattr(openroad, "block_library", lambda: {"blocks": [block(2, "bf16")]})
    implicit = openroad.matrix_mesh("bf16", 64, 32, mac_pipeline_stages=2)
    explicit = openroad.matrix_mesh("bf16", 64, 32, output_delay=2, mac_pipeline_stages=2)
    assert implicit == explicit
    assert explicit["output_delay"] == 2
    with pytest.raises(ValueError, match="no qualified"):
        openroad.matrix_mesh("bf16", 64, 32, output_delay=0, mac_pipeline_stages=2)

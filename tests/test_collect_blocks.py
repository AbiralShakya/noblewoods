"""Reading a block's abstract timing model into the block library."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "collect_blocks", Path(__file__).resolve().parents[1] / "physical/openroad/gemmini/collect_blocks.py")
collect = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collect)


def _output(name, cap, delays):
    values = ",".join(f"{d:.5f}" for d in delays)
    table = '          index_1("1.0,  10.0");\n          values("{v}");\n'
    return (f'    pin("{name}") {{\n      direction : output;\n      capacitance : {cap};\n      timing() {{\n'
            f'        related_pin : "clock";\n        timing_type : rising_edge;\n'
            f'        cell_rise(template_1) {{\n{table.format(v=values)}        }}\n'
            f'        cell_fall(template_1) {{\n{table.format(v=values)}        }}\n      }}\n    }}\n')


def _input(name, cap, setup):
    return (f'    pin("{name}") {{\n      direction : input;\n      capacitance : {cap};\n      timing() {{\n'
            f'        related_pin : "clock";\n        timing_type : setup_rising;\n'
            f'        rise_constraint(scalar) {{\n          values("{setup}");\n        }}\n'
            f'        fall_constraint(scalar) {{\n          values("{setup / 2}");\n        }}\n      }}\n    }}\n')


def test_boundary_takes_the_worst_pin_of_each_group_in_picoseconds():
    pins = ['    pin("clock") {\n      direction : input;\n      capacitance : 7.5;\n    }\n']
    for group, (out, inp) in {"a": ("io_out_a_0_0", "io_in_a_0_0"), "b": ("io_out_b_0_0", "io_in_b_0_0"),
                              "c": ("io_out_c_0_0", "io_in_d_0_0"),
                              "v": ("io_out_valid_0_0", "io_in_valid_0_0")}.items():
        pins.append(_output(f"{out}[0]", 1.0, [0.2, 0.3]))
        pins.append(_output(f"{out}[1]", 1.0, [0.25, 0.28]))
        pins.append(_input(f"{inp}[0]", 1.5, 0.04))
        pins.append(_input(f"{inp}[1]", 2.5, 0.01))
    boundary, clock = collect.boundary("library (MeshBlock) {\n  cell (MeshBlock) {\n" + "".join(pins) + "  }\n}\n")
    assert clock == 7.5
    activation = boundary["activation"]
    assert activation["clock_to_output_ps_by_load_ff"] == [[1.0, 250.0], [10.0, 300.0]]
    assert activation["input_setup_ps"] == pytest.approx(40.0)
    assert activation["input_pin_cap_ff"] == 2.5
    assert boundary["control"]["output_pins"] == 2


def test_word_toggles_sign_extend_int8_and_count_flipped_bits():
    stats = collect.toggle_statistics("int8", __import__("numpy").array([[1, 0], [255, 0]]),
                                      [[0, 0], [1, 0]], [1, 2])
    # Weight rows 1 -> -1 flip 31 bits of a 32-bit word; 0 -> 0 flips none.
    assert stats["weight_bits"] == pytest.approx(15.5)
    assert stats["activation_bits"] == pytest.approx(0.5)

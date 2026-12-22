"""Controller-to-bank bus clock knob (vlsr.bus_clock, chip spec floorplan.bus_clock_ratio)."""
import dataclasses
from pathlib import Path

import pytest
import yaml

from vlsr.bus_clock import option
from vlsr.chipspec import ChipSpecError, compile_chip, runner

REPO = Path(__file__).resolve().parents[1]


def _bus(ratio):
    import vlsr.design as dm
    import vlsr.packaging_compare as pc
    spec = yaml.safe_load((REPO / "examples/chips/nw45_final.yaml").read_text())
    if ratio is not None:
        spec.setdefault("floorplan", {})["bus_clock_ratio"] = ratio
    chip = compile_chip(spec)
    path = chip.base_path.with_name("interposer_25d.yaml")
    with runner._design_scope(chip.design_edits):
        d = pc._design(str(path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str((REPO / "examples/chips/qwen4_35b_a3b_config.json").resolve()))
        hw = dm._load_design_hardware(d["hardware"] if "hardware" in d else d)
    return hw.links["logic_controller_to_bank"], hw.meta["fabric"]["controller_routes"]["logic"]


def test_ratio_1_reproduces_today_exactly():
    base, route = _bus(None)
    one, route1 = _bus(1)
    assert dataclasses.asdict(one) == dataclasses.asdict(base)
    assert route1["capacity_bytes_per_s"] == route["capacity_bytes_per_s"]
    # today: 51,232 lanes x one bit per core cycle (0.3187 GHz) = 2.04 TB/s (docs/results/memory_numbers.md)
    assert base.lanes * base.lane_rate_gbps / 8 * 1e9 == pytest.approx(2.0408e12, rel=1e-4)


def test_ratio_2_doubles_bandwidth_and_adds_the_study_energy():
    base, route = _bus(None)
    two, route2 = _bus(2)
    assert two.lane_rate_gbps == pytest.approx(2 * base.lane_rate_gbps, rel=1e-12)
    assert route2["capacity_bytes_per_s"] == pytest.approx(2 * route["capacity_bytes_per_s"], rel=1e-12)
    # docs/results/bus_floor.md: 412 / 395 fJ/bit = +4.4 %
    f = option(2)["energy_factor"]
    assert f == pytest.approx(1.0436, abs=5e-4)
    assert two.energy_pj_per_bit == pytest.approx(base.energy_pj_per_bit * f, rel=1e-12)
    assert two.latency_ns == base.latency_ns            # no mid-route flop at 2x


def test_ratio_3_adds_one_mid_flop_cycle():
    base, _ = _bus(None)
    three, _ = _bus(3)
    assert three.latency_ns == pytest.approx(base.latency_ns + 1 / (3 * base.lane_rate_gbps), rel=1e-12)


def test_unsupported_ratio_refused():
    spec = yaml.safe_load((REPO / "examples/chips/nw45_final.yaml").read_text())
    spec.setdefault("floorplan", {})["bus_clock_ratio"] = 5
    with pytest.raises(ChipSpecError, match="bus_clock_ratio"):
        compile_chip(spec)

import math
from copy import deepcopy
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from noblewoods.backends import hotspot
from noblewoods.dram_temperature import (apply_state, evaluate_at_dram_temperature, temperature_state, tier_state,
                                         validate_temperature_config)
from noblewoods.dram_timing import derive_dram_timing, dram_bandwidth
from noblewoods.spec import MemoryLevel

pytestmark = pytest.mark.usefixtures("hotspot_default")


def hbm_circuit_assertion(tier):
    """Synthetic HBM array circuit for the per-bank refresh example, which leaves it uncharacterized."""
    from test_dram_energy_paths import _reference_dram_circuit

    circuit = _reference_dram_circuit()
    circuit["refresh"]["per_bank"] = {**circuit["refresh"]["all_bank"], "banks_per_command": 1}
    return {f"memory.{tier}.dram_circuit": {
        "scope": f"memory.{tier}", "value": circuit,
        "source": "Synthetic circuit fixture for DRAM temperature qualification.",
    }}


@pytest.mark.parametrize("protocol,hot,max_c", [
    ("ddr4", 2, 95), ("ddr5", 2, 95), ("lpddr4", 4, 105), ("lpddr5", 8, 105),
])
def test_standard_band_edges(protocol, hot, max_c):
    assert temperature_state(protocol, 85)["refresh_rate_multiplier"] == 1
    assert temperature_state(protocol, math.nextafter(85, math.inf))["refresh_rate_multiplier"] == hot
    assert temperature_state(protocol, max_c)["refresh_rate_multiplier"] == hot
    assert temperature_state(protocol, math.nextafter(max_c, math.inf))["status"] == "out of specification"


@pytest.mark.parametrize("protocol,code,hot,offset", [
    ("lpddr4", "110", 4, 1.875), ("lpddr5", "01111", 8, 0),
])
def test_lpddr_only_derates_command_timings_in_the_standard(protocol, code, hot, offset):
    row = temperature_state(protocol, 92)
    assert (row["code"], row["refresh_rate_multiplier"]) == (code, hot)
    assert row["timing_offsets_ns"]["tRC"] == 3.75
    for key in ("tRCD_read", "tRCD_write", "tRAS", "tRP"):
        assert row["timing_offsets_ns"][key] == 1.875
    assert row["timing_offsets_ns"].get("tRRD_S", 0) == offset
    assert row["timing_offsets_ns"].get("tRRD_L", 0) == offset


@pytest.mark.parametrize("protocol,codes,rates", [
    ("hbm2e", ("000", "001", "011", "010", "110"), (0.25, 0.5, 1, 2, 4)),
    ("hbm3", ("00", "01", "11"), (1, 2, 4)),
    ("lpddr4", ("001", "010", "011", "100", "101", "110"), (0.25, 0.5, 1, 2, 4, 4)),
    ("lpddr5x", ("00001", "01001", "01010", "01011", "01101", "01111"), (0.125, 1, 1 / 0.7, 2, 4, 8)),
])
def test_register_encodings_and_device_defined_trip_points(protocol, codes, rates):
    bounds = ([50, 65, 85, 90, 95, 105] if protocol == "lpddr4" else
              [50, 85, 90, 95, 100, 105] if protocol == "lpddr5x" else list(range(50, 50 + len(codes))))
    cfg = {"source": "Hypothetical test thresholds",
           "bands": [{"up_to_c": celsius, "code": code} for celsius, code in zip(bounds, codes)]}
    validate_temperature_config(protocol, cfg, "temperature")
    assert [temperature_state(protocol, t, cfg)["refresh_rate_multiplier"] for t in bounds] == list(rates)
    assert temperature_state(protocol, bounds[-1] + 0.01, cfg)["status"] == "out of specification"


def test_gddr6_extended_refresh_is_set_by_device_input():
    assert temperature_state("gddr6", 50)["status"] == "unqualified"
    cfg = {"source": "Hypothetical test thresholds",
           "bands": [{"up_to_c": 85, "refresh_rate_multiplier": 1}, {"up_to_c": 95, "refresh_rate_multiplier": 2}]}
    validate_temperature_config("gddr6", cfg, "temperature")
    assert temperature_state("gddr6", 95, cfg)["refresh_rate_multiplier"] == 2
    assert temperature_state("gddr6", 96, cfg)["status"] == "out of specification"


def test_gddr6_thermal_qualification_requires_sourced_device_timings():
    config = {"source": "Test junction range", "bands": [{"up_to_c": 85, "refresh_rate_multiplier": 1}]}
    # Two x16 channels at 14 Gb/s/pin with eight transfers per command clock.
    ck_ns = 8 / 14
    timings = {
        "tCL": 18 * ck_ns, "tCWL": 7 * ck_ns, "tRTP": 6 * ck_ns,
        "tCCD_S": 2 * ck_ns, "tCCD_L": 4 * ck_ns,
        "tCCD_write_S": 2 * ck_ns, "tCCD_write_L": 4 * ck_ns,
        "tRCD_read": 19, "tRCD_write": 16, "tRAS": 38, "tRP": 18, "tRC": 56,
        "tWR": 25, "tRRD_S": 5, "tRRD_L": 10, "tFAW": 30,
        "tWTR_S": 5, "tWTR_L": 10, "tRTW": (18 - 7 + 2 + 1) * ck_ns,
        "tRFC_all": 160,
    }
    source = {"document": "Hypothetical device timing table", "location": "Test operating point"}
    detail = {"tj_c": {"store/0": 60}}
    for inputs, attribution, expected, reason in (
        (timings, {}, "unqualified", "Cite the GDDR6 device timing assertions"),
        ({key: value for key, value in timings.items() if key != "tRFC_all"},
         {"source": source}, "unqualified", "tRFC_all"),
        (timings, {"source": source}, "within specification", None),
    ):
        overrides = {"temperature": config, "timings_ns": inputs, **attribution}
        level = MemoryLevel(name="store", technology="gddr6", bandwidth_bytes_per_s=56e9,
                            capacity_bytes=2**30, energy_pj_per_bit=1,
                            dram_timing=derive_dram_timing("gddr6", 56e9, overrides=overrides))
        row = tier_state(level, detail)
        assert row["status"] == expected
        if reason:
            assert reason in row["reason"]


@pytest.mark.parametrize("bands,field", [
    ([{"up_to_c": 80, "code": "10"}], "code"),
    ([{"up_to_c": True, "code": "00"}], "up_to_c"),
    ([{"up_to_c": float("nan"), "code": "00"}], "up_to_c"),
    ([{"up_to_c": 90, "code": 0}], "code"),
    ([{"up_to_c": 90, "code": "00"}, {"up_to_c": 80, "code": "01"}], "up_to_c"),
    ([{"up_to_c": 80, "code": "01"}, {"up_to_c": 90, "code": "00"}], "nondecreasing"),
])
def test_invalid_band_inputs_name_the_field(bands, field):
    with pytest.raises(ValueError, match=rf"tier\.temperature\.bands\[\d\].*{field}"):
        validate_temperature_config("hbm3", {"source": "test", "bands": bands}, "tier.temperature")


def test_refresh_overhead_energy_and_rename_invariance():
    rates = dict(technology="ddr4", bandwidth_bytes_per_s=3.2e9, leakage_w=2.0,
                 capacity_bytes=2**30, energy_pj_per_bit=1.0)
    with pytest.raises(ValueError, match=r"dram_timing_overrides\.refresh_mode: ddr4 supports all_bank"):
        derive_dram_timing("ddr4", 3.2e9, io_bits=16, instance_capacity_bytes=2**30,
                           overrides={"refresh_mode": "per_bank", "timings_ns": {"tRFC_bank": 100}})
    record = derive_dram_timing("ddr4", 3.2e9, io_bits=16, instance_capacity_bytes=2**30,
                                overrides={"temperature": {"nominal_refresh_w": 0.5, "source": "test"}})
    assert record["clock_ns"] == 1.25
    assert record["timings_ns"]["tCL"] == 11 * 1.25
    assert record["timings_ns"]["tCWL"] == 9 * 1.25
    expected_block = 2 * 350 / 7800
    for name in ("weights", "storage"):
        level = MemoryLevel(name=name, dram_timing=record, **rates)
        detail = {"tj_c": {f"rank/0/{name}/0": 90, f"rank/1/{name}/0": 86, f"{name}_other/0": 100},
                  "hbm_rail_envelope": {"tj_c": {f"rank/0/{name}/0": 89}}}
        row = tier_state(level, detail)
        assert row["temperature_c"] == 90
        warm = apply_state(level, row, static_enabled=True)
        rate = dram_bandwidth(warm)
        nominal = dram_bandwidth(level)
        assert rate["refresh_blocked_fraction"] == pytest.approx(expected_block)
        # One BL8 transfer at 1.6 Gb/s per pin takes 5 ns. In a bank-striped
        # row stream, the command slots and amortized row work fit that cadence.
        active_ns = 8 / 1.6
        assert nominal["refresh_blocked_fraction"] == pytest.approx(350 / 7800)
        assert rate["ns_per_burst"]["refresh"] == pytest.approx(active_ns * expected_block / (1 - expected_block))
        assert rate["effective_bytes_per_s"] < nominal["effective_bytes_per_s"]
        assert row["refresh_power_w"] == 1
        assert warm.leakage_w == 2.5
        assert level.leakage_w == 2


def test_hot_lpddr4_apply_state_prices_derated_cycles():
    record = derive_dram_timing("lpddr4", 6.4e9, io_bits=16, instance_capacity_bytes=2**29)
    level = MemoryLevel(name="tier", technology="lpddr4", bandwidth_bytes_per_s=6.4e9,
                        capacity_bytes=2**29, energy_pj_per_bit=1.0, dram_timing=record)
    row = temperature_state("lpddr4", 95)
    hot = apply_state(level, row, static_enabled=False)
    ck_ns = 2 / 3.2
    assert record["clock_ns"] == ck_ns
    cold = record["timings_ns"]
    assert cold["tCL"] == 28 * ck_ns
    assert cold["tCWL"] == 14 * ck_ns
    assert cold["tRCD_read"] == math.ceil(18 / ck_ns) * ck_ns
    assert cold["tRC"] == (math.ceil(42 / ck_ns) + math.ceil(18 / ck_ns)) * ck_ns
    charged = hot.dram_timing["timings_ns"]
    assert charged["tRC"] == (math.ceil(42 / ck_ns) + math.ceil(18 / ck_ns)) * ck_ns + 3.75
    assert charged["tRRD_L"] == 11.875
    assert charged["tRCD_read"] == math.ceil(18 / ck_ns) * ck_ns + 1.875
    # Each 32 B gather opens one row for a single BL16 read. ACT spacing
    # dominates the DQ interval and the row-cycle work shared across 8 banks.
    cold_rate = dram_bandwidth(level, "random", row_bytes=32)
    hot_rate = dram_bandwidth(hot, "random", row_bytes=32)
    assert cold_rate["effective_bytes_per_s"] == pytest.approx(32e9 * (1 - 180 / 3904) / 10)
    assert hot_rate["effective_bytes_per_s"] == pytest.approx(32e9 * (1 - 4 * 180 / 3904) / 11.875)
    assert hot_rate["effective_bytes_per_s"] < cold_rate["effective_bytes_per_s"]
    for technology in ("lpddr4", "lpddr4x"):
        timing = derive_dram_timing(technology, 6.4e9, io_bits=16, instance_capacity_bytes=2**29)
        device = replace(level, technology=technology, dram_timing=timing)
        # ACT to WRITE takes 29 CK. Explicit PRE follows WRITE by
        # 14 CK of WL, 8 CK of BL16 and 30 CK of recovery (Table 32).
        # Bank-local precharge takes another 29 CK.
        write = dram_bandwidth(device, read_fraction=0, stream_bytes=32)
        assert write["ns_per_burst"]["bank row cycle"] == (29 + 52 + 29) * ck_ns
        with pytest.raises(ValueError, match=r"timings_ns\.tWR: selected command requires at least 18.75 ns"):
            derive_dram_timing(technology, 6.4e9, io_bits=16, instance_capacity_bytes=2**29,
                               overrides={"timings_ns": {"tWR": 18.125}})


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_thermal_example_reprices_timing_and_refresh_energy(compact_package_mesh):
    from noblewoods.design import evaluate_config
    from noblewoods.spec import load_yaml
    from test_dram_energy_paths import _reference_dram_circuit

    path = Path(__file__).resolve().parents[1] / "examples/design/hbm_temperature_refresh.yaml"
    config = load_yaml(path)
    config["workload"]["model"] = str(path.parent / config["workload"]["model"])
    config["hardware"]["thermal"] = {"ambient_c": 35}
    circuit = _reference_dram_circuit()
    source = circuit["refresh"].pop("all_bank")
    circuit["refresh"]["per_bank"] = {**source, "banks_per_command": 1}
    config["hardware"]["asserted"] = {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": circuit, "source": "Synthetic HBM circuit fixture.",
    }}
    result = evaluate_config(config)
    detail = result["constraints"]["thermal"]
    row = detail["dram_temperature"]["hbm"]
    assert row["status"] == "within specification"
    assert row["priced_refresh_rate_multiplier"] == row["refresh_rate_multiplier"] == 2
    assert row["refresh_blocked_fraction"] == pytest.approx(2 * 240 / 3900)
    page_pj = 8192 * 1.1 * (20 * 0.05 + 200 * 0.55) / 1000 + (100 * 1.8**2 + 10 * 1.1**2) / 1000
    command_pj = 2 * page_pj + 30 * 1.1**2 / 1000
    expected_w = command_pj * 32 * 32 * 2 / 3900 * 1e-3
    assert row["refresh_energy_j_per_rank"] == pytest.approx(expected_w * result["results"]["step_time_s"])
    assert result["constraints"]["dram_timing"]["hbm"]["loss_seconds"]["refresh"] > 0
    assert sum(detail["power_on_stack_w"].values()) > 0


@pytest.mark.parametrize("protocol,bound", [("ddr4", 0), ("ddr5", 0), ("lpddr4", -25), ("lpddr5", -25)])
def test_standard_lower_operating_edge(protocol, bound):
    assert temperature_state(protocol, bound)["status"] == "within specification"
    assert temperature_state(protocol, math.nextafter(bound, -math.inf))["status"] == "out of specification"


def test_lpddr5_hot_reprices_refresh_mode_when_per_bank_commands_cannot_fit():
    config = {"nominal_refresh_w": 0.5, "all_bank_nominal_refresh_w": 0.7, "source": "test"}
    record = derive_dram_timing("lpddr5", 12.8e9, overrides={
        "temperature": config, "timings_ns": {"tRFC_all": 210, "tRFC_bank": 100, "tREFI": 3900,
                                              "tREFI_bank_command": 487.5},
    })
    # Represent a device whose provisional mode may be changed by the controller.
    record["refresh_mode"] = "per_bank"
    level = MemoryLevel(name="tier", technology="lpddr5", bandwidth_bytes_per_s=12.8e9,
                        capacity_bytes=2**30, energy_pj_per_bit=1, leakage_w=2, dram_timing=record)
    cold = temperature_state("lpddr5", 85)
    cold_level = apply_state(level, cold, static_enabled=True)
    assert cold_level.dram_timing["refresh_mode"] == "per_bank"
    assert cold["refresh_command_fraction"] == pytest.approx(7.5 / 487.5)

    hot = temperature_state("lpddr5", 95)
    hot_level = apply_state(level, hot, static_enabled=True)
    assert hot_level.dram_timing["refresh_mode"] == "all_bank"
    assert hot["refresh_blocked_fraction"] == pytest.approx(210 * 8 / 3900)
    assert hot["refresh_power_w"] == pytest.approx(0.7 * 8)
    assert hot_level.leakage_w == pytest.approx(2 - 0.5 + 0.7 * 8)
    assert hot_level.dram_timing["timings_ns"]["tRCD_read"] > record["timings_ns"]["tRCD_read"]


def test_tier_uses_thermal_owner_instead_of_physical_name():
    record = derive_dram_timing("ddr5", 25.6e9)
    level = MemoryLevel(name="backing", technology="ddr5", bandwidth_bytes_per_s=25.6e9,
                        capacity_bytes=2**30, energy_pj_per_bit=1, dram_timing=record)
    result = {"tj_c": {"another-device": 88, "some-junction": 75},
              "block_assignments": {"a": {"die": "some-junction", "inputs": ["memory:backing"]},
                                    "b": {"die": "another-device", "inputs": ["memory:other"]}}}
    row = tier_state(level, result)
    assert (row["limiting_die"], row["refresh_rate_multiplier"]) == ("some-junction", 1)


def test_standard_refresh_interval_cannot_be_relaxed_by_a_timing_override():
    record = derive_dram_timing("ddr4", 3.2e9, overrides={"timings_ns": {"tREFI": 15600}})
    level = MemoryLevel(name="storage", technology="ddr4", bandwidth_bytes_per_s=3.2e9,
                        capacity_bytes=2**30, energy_pj_per_bit=1, dram_timing=record)
    row = tier_state(level, {"tj_c": {"storage/0": 95}})
    assert row["status"] == "out of specification"
    assert "tREFI" in row["reason"] and "7800 ns" in row["reason"]
    standard = replace(level, dram_timing=derive_dram_timing("ddr4", 3.2e9))
    assert tier_state(standard, {"tj_c": {"storage/0": 95}})["status"] == "within specification"


def test_lpddr5_two_gibibit_bin_can_keep_per_bank_refresh_at_eight_times_rate():
    record = derive_dram_timing("lpddr5", 12.8e9, instance_capacity_bytes=2**28,
                                overrides={"refresh_mode": "per_bank", "timings_ns": {"tRFC_all": 130}})
    level = MemoryLevel(name="tier", technology="lpddr5", bandwidth_bytes_per_s=12.8e9,
                        capacity_bytes=2**28, energy_pj_per_bit=1, dram_timing=record)
    hot = temperature_state("lpddr5", 95)
    priced = apply_state(level, hot, static_enabled=False)
    assert priced.dram_timing["refresh_mode"] == "per_bank"
    # JESD209-5C Table 240 uses 488 ns for bank pairs. At x8 this
    # clears the 60 ns spacing limit for a 2 Gib device by one nanosecond.
    assert hot["refresh_command_interval_ns"] == pytest.approx(488 / 8)
    assert hot["refresh_blocked_fraction"] == pytest.approx(8 * 60 / 3906)
    assert hot["refresh_command_fraction"] == pytest.approx(7.5 / 61)


def test_tier_checks_coldest_device_against_the_minimum():
    record = derive_dram_timing("ddr4", 6.4e9, instances=2)
    level = MemoryLevel(name="storage", technology="ddr4", bandwidth_bytes_per_s=6.4e9,
                        capacity_bytes=2**31, energy_pj_per_bit=1, dram_timing=record)
    assert record["io_bits_per_instance"] == 16
    assert record["pin_rate_gbps"] == 1.6
    assert tier_state(level, {"tj_c": {"storage/0": 30, "storage/1": 0}})["status"] == "within specification"
    row = tier_state(level, {"tj_c": {"storage/0": 30, "storage/1": -2}})
    assert row["status"] == "out of specification"
    assert row["limiting_die"] == "storage/1"


def test_device_minimum_is_checked_on_coldest_attributed_die():
    config = {"source": "Test operating range", "minimum_c": 20,
              "bands": [{"up_to_c": 85, "code": "011"}]}
    record = derive_dram_timing("hbm2", 64e9, overrides={"temperature": config})
    level = MemoryLevel(name="store", technology="hbm2", bandwidth_bytes_per_s=64e9,
                        capacity_bytes=4 * 2**30, energy_pj_per_bit=1, dram_timing=record)
    detail = {"tj_c": {"store/0": 26, "store/1": math.nextafter(20, -math.inf)}}
    row = tier_state(level, detail)
    assert row["status"] == "out of specification"
    assert row["band_min_c"] == 20
    assert row["minimum_source"] == config["source"]
    assert row["limiting_die"] == "store/1"
    assert temperature_state("hbm2", 20, config)["status"] == "within specification"


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hbm_minimum_without_bands_reports_violation_and_unresolved_refresh(compact_package_mesh):
    from noblewoods.cli import _print_thermal_constraints
    from noblewoods.design import evaluate_config

    example = Path(__file__).resolve().parents[1] / "examples/design/hbm_temperature_refresh.yaml"
    config = yaml.safe_load(example.read_text())
    config["workload"]["model"] = str(example.with_name("causal_attention.json"))
    config["options"] = {"estimate_range": False}
    overrides = config["hardware"]["tiers"][0]["dram_timing_overrides"]
    source = "Test die junction operating floor"
    overrides["temperature"] = {"source": source, "minimum_c": 85}
    config["hardware"]["asserted"] = hbm_circuit_assertion("hbm")

    cold = evaluate_config(config)
    thermal = cold["constraints"]["thermal"]
    row = thermal["dram_temperature"]["hbm"]
    assert cold["results"]["feasible"] is False
    assert thermal["status"] == "DRAM out of specification"
    assert row["status"] == "out of specification"
    assert row["temperature_c"] < row["band_min_c"] == 85
    assert row["minimum_source"] == source
    assert row["priced_refresh_rate_multiplier"] == 1
    output = StringIO()
    _print_thermal_constraints(cold["constraints"], file=output)
    assert "Raise DRAM temperature to at least 85 C" in output.getvalue()

    overrides["temperature"]["minimum_c"] = 0
    warm = evaluate_config(config, detail=True)
    thermal = warm["constraints"]["thermal"]
    row = thermal["dram_temperature"]["hbm"]
    assert warm["results"]["feasible"] is None
    assert thermal["status"] == "unqualified DRAM temperature"
    assert row["status"] == "unqualified"
    assert "Declare temperature.bands" in row["reason"]
    assert row["priced_refresh_rate_multiplier"] == 1
    for report in (warm["results"], warm["report"]):
        assert report["thermal_checked"] is False
        assert report["terms"]["thermal"] is False
        assert tuple(report["term_coverage"]["thermal"]) == ("off",)
        assert report["model_status"]["thermal"]["model"] == "unchecked (DRAM temperature qualification unresolved)"


@pytest.mark.parametrize("protocol,minimum_c,bands", [
    ("ddr4", -1, None),
    ("ddr5", 96, None),
    ("hbm3", True, None),
    ("hbm3", 80, [{"up_to_c": 70, "code": "00"}]),
])
def test_invalid_device_minimum_names_the_field(protocol, minimum_c, bands):
    config = {"source": "Test operating range", "minimum_c": minimum_c}
    if bands:
        config["bands"] = bands
    with pytest.raises(ValueError, match=r"tier\.temperature\.minimum_c"):
        validate_temperature_config(protocol, config, "tier.temperature")


@pytest.mark.parametrize("protocol,override,setting,mode", [
    ("lpddr5", {"tREFI_bank_command": 1000}, {"source": "test"}, "per_bank"),
    ("hbm3", {"tREFI": 7800}, {"source": "test", "bands": [{"up_to_c": 85, "code": "11"}]}, "all_bank"),
])
def test_excessive_base_refresh_intervals_cannot_qualify(protocol, override, setting, mode):
    record = derive_dram_timing(protocol, 12.8e9,
                                overrides={"timings_ns": override, "temperature": setting, "refresh_mode": mode})
    level = MemoryLevel(name="tier", technology=protocol, bandwidth_bytes_per_s=12.8e9,
                        capacity_bytes=2**30, energy_pj_per_bit=1, dram_timing=record)
    row = tier_state(level, {"tj_c": {"tier/0": 60}})
    assert row["status"] == "out of specification"
    assert next(iter(override)) in row["reason"]
    if mode == "per_bank":
        all_bank = replace(level, dram_timing={**record, "refresh_mode": "all_bank"})
        assert tier_state(all_bank, {"tj_c": {"tier/0": 60}})["status"] == "within specification"


@pytest.mark.parametrize("height,mode,field,duration,status", [
    (8, "per_bank", "tRFC_bank", 200, "out of specification"),
    (8, "per_bank", "tRFC_bank", 240, "within specification"),
    (12, "per_bank", "tRFC_bank", 240, "unqualified"),
    (12, "all_bank", "tRFC_all", 350, "out of specification"),
    (12, "all_bank", "tRFC_all", 410, "within specification"),
])
def test_hbm3_stack_height_and_density_qualify_refresh(height, mode, field, duration, status):
    profile = {"source": "test", "bands": [{"up_to_c": 85, "code": "01"}]}
    record = derive_dram_timing("hbm3", 665.6e9, instance_capacity_bytes=24 * 2**30,
                                overrides={"timings_ns": {field: duration}, "temperature": profile, "refresh_mode": mode})
    level = MemoryLevel(name="tier", technology="hbm3", bandwidth_bytes_per_s=665.6e9,
                        capacity_bytes=24 * 2**30, energy_pj_per_bit=1, dram_timing=record)
    detail = {"tj_c": {f"die{i}": 60 for i in range(height)},
              "block_assignments": {f"block{i}": {"die": f"die{i}", "rank": 0, "inputs": ["memory:tier", "memory:tier/0"]}
                                    for i in range(height)}}
    assert tier_state(level, detail)["status"] == status


@pytest.mark.parametrize("capacity_gib,height", [(2, 4), (4, 4), (6, 4), (8, 4),
                                                (8, 8), (12, 8), (16, 8),
                                                (12, 12), (18, 12), (24, 12)])
def test_hbm2_refresh_profile_must_match_table_4_address_count(capacity_gib, height):
    profile = {"source": "Test trip points", "bands": [{"up_to_c": 85, "code": "010"}]}
    capacity = capacity_gib * 2**30
    record = derive_dram_timing("hbm2", 256e9, instance_capacity_bytes=capacity,
                                overrides={"temperature": profile})
    bank_count = record["organization"]["banks_per_pseudochannel"]
    level = MemoryLevel(name="tier", technology="hbm2", bandwidth_bytes_per_s=256e9,
                        capacity_bytes=capacity, energy_pj_per_bit=1, dram_timing=record)
    detail = {"tj_c": {f"die{i}": 60 for i in range(height)},
              "block_assignments": {f"block{i}": {"die": f"die{i}", "rank": 0,
                                                 "inputs": ["memory:tier", "memory:tier/0"]}
                                    for i in range(height)}}
    row = tier_state(level, detail)
    expected_banks = 8 if capacity_gib == 2 else {4: 16, 8: 32, 12: 48}[height]
    if bank_count == expected_banks:
        assert row["status"] == "within specification"
        apply_state(level, row, static_enabled=False)
        assert row["refresh_command_interval_ns"] == record["timings_ns"]["tREFI_bank_command"] / 2
    else:
        assert row["status"] == "unqualified"
        assert "matching bank count" in row["reason"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_thermal_hbm_geometry_and_charged_service_are_rename_invariant(compact_package_mesh):
    from noblewoods.design import evaluate_config
    from noblewoods.presets import HW_DIR
    from noblewoods.rate_evidence import _ATTACHMENT_MEASUREMENTS

    example = Path(__file__).resolve().parents[1] / "examples/design/hbm_temperature_refresh.yaml"
    config = yaml.safe_load(example.read_text())
    config["workload"]["model"] = str(example.with_name("causal_attention.json"))
    reference = yaml.safe_load((HW_DIR / "fabric_hbm.yaml").read_text())
    config["options"] = {"estimate_range": False}
    config["hardware"]["asserted"] = hbm_circuit_assertion("hbm")
    first = evaluate_config(config)
    renamed = deepcopy(config)
    renamed["hardware"].pop("extends")
    # As extends does, drop attachment measurements of the replaced stack.
    backing = {key: value for key, value in reference["tiers"][-1].items() if key not in _ATTACHMENT_MEASUREMENTS}
    renamed["hardware"] = {
        **reference, **renamed["hardware"], "name": "lateral_memory",
        "tiers": [*reference["tiers"][:-1], {**backing, **renamed["hardware"]["tiers"][0]}],
        "system": {**reference["system"], **renamed["hardware"]["system"]},
        "asserted": hbm_circuit_assertion("backing"),
    }
    renamed["hardware"]["tiers"][-1]["name"] = "backing"
    renamed["placement"][0]["level"] = "backing"
    second = evaluate_config(renamed)
    for field in ("step_time_s", "power_w", "j_per_token", "feasible"):
        assert first["results"][field] == second["results"][field]
    base, renamed = [out["constraints"] for out in (first, second)]
    row = renamed["thermal"]["dram_temperature"]["backing"]
    assert "backing/" in row["limiting_die"]
    for key in ("temperature_c", "priced_refresh_rate_multiplier", "refresh_energy_j_per_rank"):
        assert row[key] == base["thermal"]["dram_temperature"]["hbm"][key]
    assert renamed["dram_timing"]["backing"]["loss_seconds"] == base["dram_timing"]["hbm"]["loss_seconds"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hot_lpddr5_workload_charges_derated_refresh_and_reports_per_bank_refusal(compact_package_mesh, monkeypatch):
    from noblewoods.cli import _print_thermal_constraints
    from noblewoods.design import evaluate_config
    from noblewoods.fabric import catalog
    from noblewoods.presets import HW_DIR

    example = Path(__file__).resolve().parents[1] / "examples/design/hbm_temperature_refresh.yaml"
    config = yaml.safe_load(example.read_text())
    config["workload"]["model"] = str(example.with_name("causal_attention.json"))
    config["options"] = {"estimate_range": False}
    # Exercise the hypothetical laterally coupled LPDDR die with the same
    # package geometry and ownership path used for other lateral memory.
    memory = catalog()["memory"]
    monkeypatch.setitem(memory, "lpddr5_fixture", {
        **memory["lpddr5_6400_x16"], "footprint_mm2": 64,
        "attachments": ["hbm_interposer"],
    })
    config["hardware"]["thermal"] = {"ambient_c": 85}

    def load(rail, capacitance, swing):
        return {"rail": rail, "capacitance_ff": capacitance, "charge_swing_v": swing}

    row_loads = {
        "cell_per_bit": load("VDD2H", 20, 0.05),
        "bitline_per_bit": load("VDD2H", 200, 0.525),
        "wordline_per_page": load("VDD1", 100, 1.8),
        "peripheral_per_page": load("VDD2H", 10, 1.05),
    }
    column = {"data_per_dq_bit": load("VDD2H", 10, 1.05), "peripheral_per_burst": load("VDD2H", 20, 1.05)}
    dq = {"channel_per_rise": load("VDDQ", 500, 0.5), "endpoint_per_bit": load("VDDQ", 10, 0.5),
          "rise_fraction": 0.25, "termination": "disabled"}
    refresh = {**row_loads, "rows_per_bank": 2, "peripheral_per_command": load("VDD2H", 30, 1.05)}
    currents = {"VDD1": 0, "VDD2H": 1, "VDD2L": 0, "VDDQ": 0}
    circuit = {
        "act_pre": row_loads, "read": column, "write": column, "dq": {"read": dq, "write": dq},
        "refresh": {"all_bank": refresh, "per_bank": {**refresh, "banks_per_command": 2}},
        "standby": {"reference_c": 25, "samples": [
            {"temperature_c": 25, "current_ma": currents},
            {"temperature_c": 105, "current_ma": {**currents, "VDD2H": 2}},
        ]},
    }
    config["hardware"]["asserted"] = {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": circuit, "source": "Synthetic LPDDR5 circuit fixture.",
    }}
    hardware = config["hardware"]
    reference = yaml.safe_load((HW_DIR / f"{hardware.pop('extends')}.yaml").read_text())
    tier = {**reference["tiers"][-1], **hardware["tiers"][0]}
    # The substituted device cannot inherit the reference HBM3 electrical evidence.
    tier.pop("clocked_hbm_characterization")
    tier.pop("dq_transition_characterization")
    tier.update(technology="lpddr5_fixture", stack_dice=1, dram_timing_overrides={})
    config["hardware"] = {
        **reference, **hardware,
        "tiers": [*reference["tiers"][:-1], tier],
        "system": {**reference["system"], **hardware["system"]},
    }
    result = evaluate_config(config)
    constraints = result["constraints"]
    row = constraints["thermal"]["dram_temperature"]["hbm"]
    charged = constraints["dram_timing"]["hbm"]
    assert 85 < row["temperature_c"] <= 105
    assert row["status"] == "within specification"
    assert row["priced_refresh_rate_multiplier"] == 8
    assert row["priced_refresh_mode"] == "all_bank"
    # One x16, 6.4 Gb/s/pin channel at eight transfers per CK. Table 381
    # specifies an 18 ns minimum, and the hot MR4 band adds 1.875 ns.
    ck_ns = 8 / 6.4
    assert charged["timings_ns"]["tRCD_read"] == pytest.approx(math.ceil((18 + 1.875) / ck_ns) * ck_ns)
    memory_detail = result["hardware"]["memory"]["hbm"]
    nominal_timing = memory_detail["dram_timing"]["timings_ns"]
    assert memory_detail["latency_ns"] == pytest.approx(nominal_timing["tRCD_read"] + nominal_timing["tCL"])
    assert row["refresh_blocked_fraction"] == pytest.approx(8 * 280 / 3906)
    assert charged["loss_seconds"]["refresh"] > 0
    org = memory_detail["dram_timing"]["organization"]
    bit_load_pj = 8 * org["page_bytes"] * 1.05 * (20 * 0.05 + 200 * 0.525) / 1000
    row_pj = bit_load_pj + (100 * 1.8**2 + 10 * 1.05**2) / 1000
    refresh_w = (16 * 2 * row_pj + 30 * 1.05**2 / 1000) * 8e-3 / 3906
    assert row["refresh_power_w"] == pytest.approx(refresh_w)
    assert row["refresh_energy_j_per_rank"] == pytest.approx(refresh_w * result["results"]["step_time_s"])
    assert row["standby_power_w"] == pytest.approx(1.05e-3 * (1 + (row["temperature_c"] - 25) / 80))

    tier["dram_timing_overrides"]["refresh_mode"] = "per_bank"
    refused = evaluate_config(config)
    constraints = refused["constraints"]
    row = constraints["thermal"]["dram_temperature"]["hbm"]
    assert constraints["feasible"] is False
    assert row["attempted_refresh_rate_multiplier"] == 8
    assert row["attempted_refresh_mode"] == "per_bank"
    assert row["attempted_refresh_command_interval_ns"] == 488 / 8
    assert row["priced_refresh_rate_multiplier"] == 1
    assert row["priced_refresh_mode"] == "per_bank"
    output = StringIO()
    _print_thermal_constraints(constraints, file=output)
    assert "Attempted x8 per bank" in output.getvalue()
    assert "Priced x1 per bank" in output.getvalue()

    # A 4x MR4 band clears the 90 ns successive REFpb spacing. The
    # refreshed pair still needs 140 ns, and REFpb to ACT elsewhere takes 7.5 ns.
    tier["dram_timing_overrides"]["temperature"] = {"source": "Synthetic MR4 trip points.", "bands": [
        {"up_to_c": 85, "code": "01001"}, {"up_to_c": 105, "code": "01100"},
    ]}
    per_bank = evaluate_config(config)["constraints"]
    row = per_bank["thermal"]["dram_temperature"]["hbm"]
    charged = per_bank["dram_timing"]["hbm"]
    assert row["status"] == "within specification"
    assert row["priced_refresh_rate_multiplier"] == 4
    assert row["priced_refresh_mode"] == "per_bank"
    assert row["refresh_command_interval_ns"] == 488 / 4
    assert row["refresh_blocked_fraction"] == pytest.approx(4 * 140 / 3906)
    assert row["refresh_command_fraction"] == pytest.approx(7.5 / 122)
    assert row["refresh_power_w"] == pytest.approx((2 * 2 * row_pj + 30 * 1.05**2 / 1000) * 4e-3 / 488)
    assert charged["timings_ns"]["tRFC_bank"] == 140
    assert "Table 240" in charged["source"]
    tier["dram_timing_overrides"]["timings_ns"] = {"tRFC_bank": 100}
    with pytest.raises(ValueError, match=r"timings_ns\.tRFC_bank: selected command requires at least 140 ns"):
        evaluate_config(config)

    for technology, rated, clock in (("lpddr5", 12.8e9, 1.25), ("lpddr5x", 17.066e9, 8 / 8.533)):
        reference = derive_dram_timing(technology, rated, io_bits=16, instance_capacity_bytes=2**31,
                                       overrides={"refresh_mode": "per_bank"})
        assert reference["timings_ns"]["tRFC_bank"] == pytest.approx(math.ceil(140 / clock) * clock)
        with pytest.raises(ValueError, match=r"timings_ns\.tRFC_bank: selected command requires at least 140 ns"):
            derive_dram_timing(technology, rated, io_bits=16, instance_capacity_bytes=2**31,
                               overrides={"refresh_mode": "per_bank", "timings_ns": {"tRFC_bank": 100}})


def test_reference_refresh_reports_unresolved_service_for_each_tier():
    from noblewoods.cli import _print_thermal_constraints

    memory = [MemoryLevel(name=name, technology=protocol, bandwidth_bytes_per_s=bandwidth,
                          capacity_bytes=4 * 2**30, energy_pj_per_bit=1, location=location,
                          dram_timing=derive_dram_timing(protocol, bandwidth))
              for name, protocol, bandwidth, location in (
                  ("stack", "hbm2", 64e9, "package_25d"), ("board", "ddr5", 25.6e9, "off_package"))]
    thermal = {"model": "hotspot", "status": "within modeled junction limit",
               "tj_c": {"stack/0": 50}}
    point = SimpleNamespace(thermal_detail=thermal)
    report = evaluate_at_dram_temperature(lambda *args: point, SimpleNamespace(memory=memory), None, {})
    assert report is point
    assert thermal["status"] == "within modeled junction limit"
    for row in thermal["dram_temperature"].values():
        assert row["status"] == "provisional reference refresh"
        assert row["priced_refresh_rate_multiplier"] == 1
        assert "Service uses the reference refresh timing. Energy depends on circuit coverage." in row["reason"]
    output = StringIO()
    _print_thermal_constraints({"thermal": thermal}, file=output)
    assert "DRAM stack   provisional reference refresh" in output.getvalue()
    assert "DRAM board   provisional reference refresh" in output.getvalue()


def test_nonsettling_tiers_keep_charged_state_and_withdraw_thermal_coverage():
    from noblewoods.cli import _print_thermal_constraints
    from noblewoods.spec import HardwareSpec

    memory = [MemoryLevel(name=name, technology="ddr5", bandwidth_bytes_per_s=25.6e9,
                          capacity_bytes=2**30, energy_pj_per_bit=1, location="package_25d",
                          dram_timing=derive_dram_timing("ddr5", 25.6e9)) for name in ("first", "second")]
    hw = HardwareSpec(name="two controllers", compute=[], memory=memory)
    priced_rates = []

    def price(current, _workload, **_options):
        rates = [level.dram_timing["refresh_rate_multiplier"] for level in current.memory]
        priced_rates.append(rates)
        temperatures = {f"{level.name}/0": 90 if rate == 1 else 80
                        for level, rate in zip(current.memory, rates)}
        return SimpleNamespace(
            thermal_detail={"model": "hotspot", "status": "within modeled junction limit", "tj_c": temperatures},
            thermal_checked=True, terms={"thermal": True}, term_coverage={"thermal": ("on",)},
            model_status={"thermal": {"model": "checked junctions"}},
            provenance={"thermal": {"model": "checked junctions"}}, feasible=True,
            infeasibility_reasons=[], warnings=[], step_time_s=1, thermal_policy="reject")

    report = evaluate_at_dram_temperature(price, hw, None, {"exclude_terms": ("static_power",)})
    assert priced_rates == [[1, 1], [2, 2], [1, 1]]
    assert report.feasible is None
    assert not report.thermal_checked and not report.terms["thermal"]
    assert report.term_coverage["thermal"] == ("off",)
    assert report.provenance["thermal"]["model"] == "unchecked (DRAM temperature qualification unresolved)"
    assert report.model_status["thermal"]["model"] == report.provenance["thermal"]["model"]
    for row in report.thermal_detail["dram_temperature"].values():
        assert "did not settle" in row["reason"]
        assert row["applied_refresh_rate_multiplier"] == 2
        assert row["priced_refresh_rate_multiplier"] == 1
    output = StringIO()
    _print_thermal_constraints({"thermal": report.thermal_detail}, file=output)
    assert output.getvalue().count("Priced x1 all bank") == 2


@pytest.mark.parametrize(("technology", "rate"), [("lpddr5", 12.8e9), ("lpddr5x", 17.066e9)])
def test_hot_mode_change_retains_estimated_refresh_energy(technology, rate):
    from noblewoods.dram_energy import install_array_energy

    record = derive_dram_timing(technology, rate, instance_capacity_bytes=2**30)
    # Start in per-bank mode with the device's actual command timings and allow automatic switching.
    record["refresh_mode"] = "per_bank"
    energy, detail = install_array_energy(technology, record, core_parallelism=1, name="tier", assertions=None)
    level = MemoryLevel(name="tier", technology=technology, bandwidth_bytes_per_s=rate,
                        capacity_bytes=2**30, dram_timing=record, **energy)
    hot = temperature_state(technology, 95)
    adjusted = apply_state(level, hot, static_enabled=True)
    assert adjusted.dram_timing["refresh_mode"] == "all_bank"
    assert not hot.get("energy_missing")
    command = detail["refresh_commands"]["all_bank"]
    expected_w = (command["command_energy_pj"] * record["organization"]["pseudochannels_per_instance"]
                  * record["instances"] * 1e-3 / hot["refresh_command_interval_ns"])
    assert hot["refresh_power_w"] == pytest.approx(expected_w)
    assert expected_w > detail["refresh_w_per_instance"] > 0
    assert adjusted.leakage_w == pytest.approx(detail["standby_w_per_instance"] + hot["refresh_power_w"])

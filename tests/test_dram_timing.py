"""Independent device-timing, transfer padding, and service-accounting checks."""

import dataclasses
from math import inf, nextafter

import pytest

from noblewoods.asserted import Assertions
from noblewoods.default_assumptions import compiling_defaults
from noblewoods.dram_temperature import apply_state, temperature_state, uses_temperature_profile
from noblewoods.dram_timing import (
    AddressedExtent,
    DRAMTimingError,
    DirectionBytes,
    addressed_bandwidth,
    derive_dram_timing,
    dram_bandwidth,
    dram_traffic_service,
    gather_layout,
    hbm3_refpb_rotation,
    stream_activation_count,
)
from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers.base import LevelTraffic, declared_traffic
from noblewoods.run import load_hw
from noblewoods.spec import MemoryLevel

from test_evaluate_helpers import toy_hw, wl_of


def _tier(kind, rated, pins, *, instances=1, capacity=None, overrides=None):
    timing = derive_dram_timing(kind, rated, instances=instances, io_bits=pins,
                                instance_capacity_bytes=capacity, overrides=overrides)
    return MemoryLevel("dram", 2**30, rated, 1.0, technology=kind, dram_timing=timing,
                       channel_interleave_bytes=256, staged_through=(), location="off_package")


def test_scoped_dram_service_retains_timing_and_allocation_identity():
    from noblewoods.backends.builtin import Fields
    from noblewoods.dram_timing import group_bandwidth
    from noblewoods.memory_pricing import memory_pricing_scope

    tier = dataclasses.replace(
        _tier("hbm3", 819.2e9, 1024),
        controller_pipeline={"column_issue_cycles": 1000, "clock_ghz": 1.0},
    )
    other_stripe = dataclasses.replace(tier, channel_interleave_bytes=512)
    partial = [LevelTraffic(read_bytes=256), LevelTraffic(write_bytes=256)]
    mixed = [LevelTraffic(read_bytes=256, write_bytes=256)]
    requests = [(level, traffic, rate) for level in (tier, other_stripe) for traffic in (partial, mixed)
                for rate in (None, tier.bandwidth_bytes_per_s / 2)]
    expected = [dram_traffic_service(level, traffic, effective_rated_bytes_per_s=rate)
                for level, traffic, rate in requests]
    with memory_pricing_scope():
        for _ in range(2):
            actual = [dram_traffic_service(level, traffic, effective_rated_bytes_per_s=rate)
                      for level, traffic, rate in requests]
            assert actual == expected
        allocations = (DirectionBytes(256, 0), DirectionBytes(0, 256))
        report = group_bandwidth(tier, "stream", None, allocations)
        fraction = report["ns_per_burst"]["row_hit_fraction"]
        report["ns_per_burst"]["row_hit_fraction"] = -1
        assert group_bandwidth(tier, "stream", None, allocations)["ns_per_burst"]["row_hit_fraction"] == fraction
        backend = Fields()
        initial_efficiency = backend.access_efficiency(tier, "stream")[0]
        tier.controller_pipeline["clock_ghz"] /= 2
        updated = dram_traffic_service(tier, partial)
        updated_efficiency = backend.access_efficiency(tier, "stream")[0]
        assert updated[0] > expected[0][0]
        assert updated_efficiency < initial_efficiency
        organization = dram_bandwidth(tier)["organization"]
        page_bytes = organization.pop("page_bytes")
        with pytest.raises(KeyError, match="page_bytes"):
            backend.access_efficiency(tier, "stream")
        with pytest.raises(KeyError, match="page_bytes"):
            dram_traffic_service(tier, partial)
        organization["page_bytes"] = page_bytes
    assert dram_traffic_service(tier, partial) == updated
    assert backend.access_efficiency(tier, "stream")[0] == updated_efficiency


def test_private_timing_ids_follow_route_snapshot_lifetime():
    from noblewoods.dram_timing import _timing_token
    from noblewoods.memory_pricing import active_pricing, memory_pricing_scope, memory_route_snapshot, route_configuration
    from noblewoods.spec import HardwareSpec

    tier = dataclasses.replace(
        _tier("hbm3", 819.2e9, 1024),
        controller_pipeline={"column_issue_cycles": 1000, "clock_ghz": 1.0},
    )
    hw = HardwareSpec("private DRAM timing", [], [tier], {})
    traffic = [LevelTraffic(read_bytes=256)]
    original = dram_traffic_service(tier, traffic)
    with memory_pricing_scope():
        memo = active_pricing.get()
        with memory_route_snapshot(hw):
            private_hw, _ = route_configuration(memo, hw)
            private = private_hw.memory[0]
            assert private is not tier
            identity = _timing_token(memo, private)
            assert id(private) not in memo.timing
            assert dram_traffic_service(private, traffic) == original
        tier.controller_pipeline["clock_ghz"] /= 2
        updated = dram_traffic_service(tier, traffic)
        assert updated[0] > original[0]
        with memory_route_snapshot(hw):
            private_hw, _ = route_configuration(memo, hw)
            new_private = private_hw.memory[0]
            assert _timing_token(memo, new_private) is not identity
            assert dram_traffic_service(new_private, traffic) == updated
        assert dram_traffic_service(private, traffic) == original


@pytest.mark.parametrize("kind,rated,pins,instances,pseudo", [
    ("ddr5", 25.6e9, 32, 1, 1),
    ("lpddr5", 12.8e9, 16, 1, 1),
    ("lpddr5x", 17.066e9, 16, 1, 1),
    ("gddr6", 448e9, 32, 8, 2),
    ("hbm2e", 1935e9, 1024, 5, 16),
    ("hbm3", 819.2e9, 1024, 1, 32),
    ("hbm3e", 1200e9, 1024, 1, 32),
    ("hbm4", 2048e9, 2048, 1, 64),
    ("sedram", 1596e9, 49152, 1, 384),
])
def test_each_protocol_preserves_installed_io_width_and_rate(kind, rated, pins, instances, pseudo):
    tier = _tier(kind, rated, pins, instances=instances)
    timing = dram_bandwidth(tier)
    assert timing["organization"]["pseudochannels_per_instance"] == pseudo
    assert timing["rated_per_instance_bytes_per_s"] == rated / instances
    assert 0 < timing["effective_bytes_per_s"] <= rated
    assert timing["effective_bytes_per_s"] == pytest.approx(timing["effective_per_instance_bytes_per_s"] * instances)
    assert sum(timing["loss_ns_per_burst"].values()) == pytest.approx(
        timing["ns_per_burst"]["total"] - timing["ns_per_burst"]["DQ burst"])


@pytest.mark.parametrize("kind,rated,pins,population,geometry", [
    ("hbm2", 256e9, 1024, None, (2, 64, 4, 2)),
    ("hbm2e", 409.6e9, 1024, None, (2, 64, 4, 2)),
    ("hbm3", 716.8e9, 1024, None, (2, 32, 8, 4)),
    ("hbm3e", 1200e9, 1024, None, (2, 32, 8, 4)),
    ("ddr5", 25.6e9, 32, None, (1, 32, 16, 2)),
    ("hbm3", 716.8e9, 1024, (16, 12, 16), (2, 32, 8, 4)),
    ("hbm3e", 1200e9, 1024, (16, 12, 16), (2, 32, 8, 4)),
    ("ddr5", 25.6e9, 32, (16, 4, 1), (1, 32, 16, 2)),
])
def test_shared_dram_interface_sets_device_burst_and_clock(kind, rated, pins, population, geometry):
    selected = dict(zip(("component_density_gib", "components_per_instance", "channels_per_instance"),
                        population)) if population is not None else None
    timing = derive_dram_timing(kind, rated, io_bits=pins, device_population=selected)
    organization = timing["organization"]
    pseudochannels, dq_bits, burst_beats, transfers_per_clock = geometry
    pin_rate_gbps = 8 * rated / pins / 1e9
    assert organization["pseudochannels_per_channel"] == pseudochannels
    assert organization["bits_per_pseudochannel"] == dq_bits
    assert organization["burst_bytes"] == burst_beats * dq_bits // 8
    assert organization["pin_transfers_per_clock"] == transfers_per_clock
    assert timing["burst_ns"] == pytest.approx(burst_beats / pin_rate_gbps)
    assert timing["clock_ns"] == pytest.approx(transfers_per_clock / pin_rate_gbps)


def test_declared_device_population_does_not_take_an_alternate_timing_mode():
    with pytest.raises(ValueError, match=r"hbm2e\.organization has no checked device timing mode"):
        derive_dram_timing("hbm2e", 409.6e9, io_bits=1024, device_population={"components_per_instance": 8})


def test_unqualified_hbm4_reports_its_organization_and_refresh_budgets():
    from noblewoods.default_assumptions import inspect_defaults

    timing = inspect_defaults(lambda: derive_dram_timing("hbm4", 2048e9, io_bits=2048))
    budgets = timing["default_assumptions"]
    prefix = "memory.dram_timing.devices.hbm4"
    assert timing["organization"]["banks_per_pseudochannel"] == 32
    assert timing["timings_ns"]["tREFI"] == 4000
    assert budgets[f"{prefix}.organization.banks_per_pseudochannel"]["value"] == 32
    assert budgets[f"{prefix}.refresh_interval_budget.tREFI"]["conditional"]
    assert all(record["basis"].startswith("Design:") for record in budgets.values())


def test_gddr6_reference_refresh_budget_and_width_are_charged():
    tier = _tier("gddr6", 56e9, 32, capacity=2**30)
    result = dram_bandwidth(tier)
    # Two x16 channels transfer 32 bytes per channel in 16/14 ns.
    # The conditional refresh interval rounds up to the next command clock.
    assert result["ns_per_burst"]["DQ burst"] == pytest.approx(16 / 14)
    assert result["organization"]["page_bytes"] == 2048
    assert result["organization"]["burst_bytes"] == 32
    assert result["refresh_blocked_fraction"] == pytest.approx(400 / 1900)
    assert result["timings_ns"]["tCWL"] == pytest.approx(6 * 8 / 14)
    assert result["effective_bytes_per_s"] == pytest.approx(56e9 * (1 - 400 / 1900))
    high_density = _tier("gddr6", 80e9, 32, capacity=2 * 2**30)
    assert high_density.dram_timing["organization"]["page_bytes"] == 4096
    assert high_density.dram_timing["device_array_timing_budget"]
    matching_mode = _tier("gddr6", 56e9, 32, capacity=2 * 2**30)
    assert matching_mode.dram_timing["timings_ns"]["tRFC_all"] == pytest.approx(263 * 8 / 14)


def test_hbm_per_bank_refresh_uses_per_bank_interval_not_command_interval():
    tier = _tier("hbm2e", 409.6e9, 1024)
    base = dram_bandwidth(tier)
    changed = dram_bandwidth(tier, refresh_scale=2)
    t = base["timings_ns"]
    assert t["tCCD_S"] == pytest.approx(2 * tier.dram_timing["clock_ns"])
    assert t["tCCD_L"] >= 2.8
    assert t["tRFC_bank"] >= 200
    assert t["tREFI_bank_command"] * 32 == pytest.approx(t["tREFI"], rel=0.01)
    assert base["refresh_blocked_fraction"] == pytest.approx(t["tRFC_bank"] / t["tREFI"])
    assert changed["refresh_blocked_fraction"] == pytest.approx(2 * base["refresh_blocked_fraction"])
    assert changed["effective_bytes_per_s"] < base["effective_bytes_per_s"]


@pytest.mark.parametrize("technology,rate,pins", [("gddr6", 56e9, 32), ("hbm3e", 1152e9, 1024)])
def test_timing_overrides_reconcile_row_and_turnaround_constraints(technology, rate, pins):
    original = _tier(technology, rate, pins)
    clock = original.dram_timing["clock_ns"]
    new_cwl = 10 * clock
    column = 3 * clock if technology == "gddr6" else 20
    changed = _tier(technology, rate, pins, overrides={"timings_ns": {
        "tRP": 100, "tCWL": new_cwl, "tCCD_L": column}})
    times = changed.dram_timing["timings_ns"]
    assert times["tRC"] == pytest.approx(times["tRAS"] + 100)
    assert times["tRTW"] == pytest.approx(max(0, times["tCL"] - new_cwl + changed.dram_timing["burst_ns"] + clock))
    assert times["tCCD_write_L"] == column
    metric = lambda level: dram_bandwidth(level, "random", row_bytes=32, read_fraction=.5)["ns_per_burst"]
    assert metric(changed)["bank row cycle"] > metric(original)["bank row cycle"]
    with pytest.raises(ValueError, match=r"timings_ns\.tRC: must cover"):
        _tier(technology, rate, pins, overrides={"timings_ns": {"tRP": 100, "tRC": 60}})


@pytest.mark.parametrize("height,minimum", [(8, 350), (12, 410)])
def test_selected_hbm3_refresh_diagnostic_keeps_the_population_floor(height, minimum):
    population = {"component_density_gib": 16, "components_per_instance": height, "channels_per_instance": 16}
    level = _tier("hbm3", 716.8e9, 1024)
    timing = derive_dram_timing("hbm3", 716.8e9, io_bits=1024, device_population=population)
    level = dataclasses.replace(level, dram_timing=timing)
    normal = dram_bandwidth(level)
    shorter = dram_bandwidth(level, refresh_scale=.5)
    longer = dram_bandwidth(level, refresh_scale=2)
    assert normal["timings_ns"]["tRFC_all"] >= minimum
    assert shorter["refresh_blocked_fraction"] == normal["refresh_blocked_fraction"]
    assert longer["refresh_blocked_fraction"] == 2 * normal["refresh_blocked_fraction"]
    with pytest.raises(ValueError, match=r"timings_ns\.tRFC_all"):
        derive_dram_timing("hbm3", 716.8e9, io_bits=1024, device_population=population,
                           overrides={"timings_ns": {"tRFC_all": minimum / 2}})


def test_jesd238a_per_bank_refresh_overrides_preserve_coverage_and_command_pricing():
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    level = _tier("hbm3", 716.8e9, 1024)

    def selected(**timings):
        return derive_dram_timing("hbm3", 716.8e9, io_bits=1024, device_population=population,
                                  overrides={"refresh_mode": "per_bank", "timings_ns": timings})

    base = selected()
    clock = base["clock_ns"]
    assert base["organization"]["banks_per_pseudochannel"] == 48
    times = base["timings_ns"]
    interval = 1920
    command_interval = interval / 48
    spacing = 10  # Exactly 14 CK at 5.6 Gb/s.
    recovery = times["tRFC_bank"] + clock
    valid = selected(tREFI=interval, tREFI_bank_command=command_interval, tRREFD=spacing, tRFC_bank=recovery)
    service = dram_bandwidth(dataclasses.replace(level, dram_timing=valid))
    assert service["ns_per_burst"]["refresh_command_fraction"] == pytest.approx(spacing / command_interval)
    assert service["refresh_blocked_fraction"] == pytest.approx(recovery / interval)
    with pytest.raises(ValueError, match=r"tREFI_bank_command.*bank coverage"):
        selected(tREFI=interval, tREFI_bank_command=times["tREFI_bank_command"])
    with pytest.raises(ValueError, match=r"tREFI_bank_command.*bank coverage"):
        selected(tREFI=interval, tREFI_bank_command=nextafter(command_interval, inf))
    with pytest.raises(ValueError, match=r"tREFI_bank_command.*bank coverage"):
        selected(tREFI=nextafter(interval, -inf), tREFI_bank_command=command_interval)
    for field in ("tRREFD", "tRFC_bank"):
        with pytest.raises(ValueError, match=rf"{field}.*whole command clock"):
            selected(**{field: times[field] - clock / 2})
        with pytest.raises(ValueError, match=rf"{field}.*requires at least"):
            selected(**{field: times[field] - clock})


def test_jesd238a_refpb_spacing_must_leave_row_command_time_within_coverage():
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    clock = 4 / 6.4
    rate = 819.2e9
    command_interval = 40 * clock
    interval = 48 * command_interval

    def selected(mode="per_bank", multiplier=1, **timings):
        return derive_dram_timing(
            "hbm3", rate, io_bits=1024, device_population=population,
            overrides={"refresh_mode": mode, "refresh_rate_multiplier": multiplier,
                       "timings_ns": {"tREFI": interval, **timings}},
        )

    valid = selected(tRREFD=39 * clock)
    level = MemoryLevel("dram", 24 * 2**30, rate, 1.0, technology="hbm3", dram_timing=valid)
    assert valid["timings_ns"]["tREFI_bank_command"] == command_interval
    assert dram_bandwidth(level)["ns_per_burst"]["refresh_command_fraction"] == pytest.approx(39 / 40)
    match = r"tREFI_bank_command: must exceed .* to satisfy tRREFD"
    with pytest.raises(ValueError, match=match):
        selected(tRREFD=41 * clock)
    with pytest.raises(ValueError, match=match):
        selected(tRREFD=command_interval)
    with pytest.raises(ValueError, match=match):
        selected(tRREFD=39 * clock, tREFI_bank_command=38 * clock)
    with pytest.raises(ValueError, match=match):
        selected(multiplier=2, tRREFD=21 * clock)
    assert selected(mode="all_bank", tRREFD=41 * clock)["refresh_mode"] == "all_bank"


@pytest.mark.parametrize(("edge", "direction", "expected"), [
    ("spacing", -inf, (1009, 20)), ("spacing", None, (1009, 20)), ("spacing", inf, (1009, 21)),
    ("coverage", -inf, (960, 19)), ("coverage", None, (961, 19)), ("coverage", inf, (961, 19)),
    ("command", -inf, (959, 19)), ("command", None, (960, 19)), ("command", inf, (960, 19)),
])
def test_jesd238a_refpb_clock_edges(edge, direction, expected):
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}

    def neighbor(value):
        return value if direction is None else nextafter(value, direction)

    def selected(**timings):
        return derive_dram_timing(
            "hbm3", 819.2e9, io_bits=1024, device_population=population,
            overrides={"refresh_mode": "per_bank", "refresh_rate_multiplier": 2, "timings_ns": timings},
        )

    if edge == "spacing":
        timings = {"tREFI": 1261.25, "tRREFD": neighbor(12.5)}
    elif edge == "coverage":
        timings = {"tREFI": neighbor(1201.25), "tRREFD": 11.875}
    else:
        timings = {"tREFI": 1201.25, "tREFI_bank_command": neighbor(25.0), "tRREFD": 11.875}
    record = selected(**timings)
    rotation = hbm3_refpb_rotation(record, record["timings_ns"], 2)
    assert (rotation.rotation_clocks, rotation.spacing_clocks) == expected

    if edge == "spacing" and direction == inf:
        with pytest.raises(ValueError, match="leave a row-command clock"):
            selected(tREFI=1201.25, tRREFD=timings["tRREFD"])
    if edge == "coverage" and direction == -inf:
        with pytest.raises(ValueError, match="leave a row-command clock"):
            selected(tREFI=timings["tREFI"], tRREFD=12.5)


def test_jesd238a_refpb_nominal_clocks_at_56g():
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    record = derive_dram_timing("hbm3", 716.8e9, io_bits=1024, device_population=population,
                                overrides={"refresh_mode": "per_bank"})
    rotation = hbm3_refpb_rotation(record, record["timings_ns"], 1)
    assert (rotation.rotation_clocks, rotation.spacing_clocks) == (5460, 12)


@pytest.mark.parametrize(("spacing_ns", "base_clocks", "reserved_clocks"), [
    (12.5, 1923, 20), (20.00000001 * .625, 2019, 21), (nextafter(12.5, inf), 2019, 21),
])
def test_jesd238a_refpb_fractional_rotation_deadline_uses_whole_clocks(
    spacing_ns, base_clocks, reserved_clocks,
):
    from noblewoods.dram_energy import refresh_power
    from noblewoods.dram_temperature import apply_state

    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    clock, rate, banks = .625, 819.2e9, 48

    def selected(base_cycles, multiplier=1, spacing=12.5):
        return derive_dram_timing(
            "hbm3", rate, io_bits=1024, device_population=population,
            overrides={"refresh_mode": "per_bank", "refresh_rate_multiplier": multiplier,
                       "timings_ns": {"tREFI": base_cycles * clock, "tRREFD": spacing}},
        )

    with pytest.raises(ValueError, match=r"tREFI_bank_command: .*whole-clock rotation"):
        selected(1921, 2)
    level = MemoryLevel("dram", 24 * 2**30, rate, 1.0, technology="hbm3", dram_timing=selected(1921))
    hot = {"refresh_rate_multiplier": 2, "timing_offsets_ns": {}}
    assert apply_state(level, hot, static_enabled=False) is level
    assert hot["status"] == "out of specification"
    assert hot["attempted_refresh_command_interval_ns"] == pytest.approx(960.5 * clock / banks)
    invalid = {**level.dram_timing, "refresh_rate_multiplier": 2}
    with pytest.raises(DRAMTimingError, match="whole-clock rotation"):
        dram_bandwidth(dataclasses.replace(level, dram_timing=invalid))

    reference = selected(base_clocks, spacing=spacing_ns)
    reference = {**reference, "temperature": {"nominal_refresh_w": 0.4, "source": "test rail power"}}
    level = dataclasses.replace(level, dram_timing=reference)
    hot = {"refresh_rate_multiplier": 2, "timing_offsets_ns": {}}
    priced = apply_state(level, hot, static_enabled=True)
    direct = selected(base_clocks, 2, spacing=spacing_ns)
    assert priced.dram_timing["timings_ns"] == direct["timings_ns"]
    assert priced.dram_timing["refresh_rate_multiplier"] == direct["refresh_rate_multiplier"]
    service = dram_bandwidth(priced)
    rotation_clocks = base_clocks // 2
    rotation_ns = rotation_clocks * clock
    assert hot["refresh_command_interval_ns"] == pytest.approx(rotation_ns / banks)
    assert hot["refresh_command_fraction"] == pytest.approx(banks * reserved_clocks / rotation_clocks)
    assert service["ns_per_burst"]["refresh_command_fraction"] == pytest.approx(hot["refresh_command_fraction"])
    blocked = priced.dram_timing["timings_ns"]["tRFC_bank"] / rotation_ns
    assert hot["refresh_blocked_fraction"] == pytest.approx(blocked)
    assert service["refresh_blocked_fraction"] == pytest.approx(blocked)
    energy = {"per_bank": {"banks_per_command": 1, "command_energy_pj": 100}}
    assert refresh_power(priced.dram_timing, energy) == pytest.approx(32 * banks * 100e-3 / rotation_ns)
    expected_power = 0.4 * base_clocks / rotation_clocks
    assert hot["refresh_power_w"] == pytest.approx(expected_power)
    assert hot["refresh_power_delta_w"] == pytest.approx(expected_power - 0.4)
    assert priced.leakage_w == pytest.approx(level.leakage_w + expected_power - 0.4)


@pytest.mark.parametrize("preset", [
    "fabric_hbm", "fabric_hbm_in_package", "fabric_hbm_hybrid_cache", "fabric_speculative",
])
def test_installed_hbm3_array_timing(preset):
    tier, = [level for level in load_hw(preset).memory if level.technology == "hbm3"]
    record = tier.dram_timing
    org, times = record["organization"], record["timings_ns"]
    clock = 4 / 5.6
    assert record["instance_capacity_bytes"] == 24 * 2**30
    assert record["pin_rate_gbps"] == pytest.approx(5.6)
    assert record["clock_ns"] == pytest.approx(clock)
    assert (org["channels_per_instance"], org["pseudochannels_per_channel"]) == (16, 2)
    assert (org["bits_per_pseudochannel"], org["banks_per_pseudochannel"], org["bank_groups"]) == (32, 48, 12)
    assert record["refresh_mode"] == "all_bank"
    assert (times["tRFC_all"], times["tRFC_bank"]) == pytest.approx((574 * clock, 280 * clock))
    assert (times["tREFI"], times["tREFI_bank_command"]) == (3900, 81.25)
    assert times["tRREFD"] == pytest.approx(12 * clock)
    assert record["jesd238a_commands"]["max_open_row_refresh_intervals"] == 9
    assert {"tRCDRD", "tRCDWR", "tRP", "tRAS"} <= set(record["jesd238a_commands"]["device_defined_minima"])
    assert record["device_array_timing_budget"]
    assert "tRP_all" not in times
    assert not uses_temperature_profile(tier)
    assert temperature_state("hbm3", 95)["status"] == "unqualified"


def test_installed_lpddr5_array_timing():
    tier, = [level for level in load_hw("fabric_edge").memory if level.technology == "lpddr5"]
    record = tier.dram_timing
    org, times = record["organization"], record["timings_ns"]
    assert record["instance_capacity_bytes"] == 2 * 2**30
    assert record["pin_rate_gbps"] == pytest.approx(6.4)
    assert record["clock_ns"] == 1.25
    assert (org["channels_per_instance"], org["bits_per_pseudochannel"]) == (1, 16)
    assert (org["banks_per_pseudochannel"], org["bank_groups"], org["burst_bytes"]) == (16, 4, 32)
    assert record["refresh_mode"] == "all_bank"
    assert (times["tRCD_read"], times["tRCD_write"], times["tRAS"]) == (18.75, 18.75, 42.5)
    assert (times["tRP"], times["tRP_all"], times["tRC"]) == (18.75, 21.25, 61.25)
    assert (times["tRFC_all"], times["tRFC_bank"], times["tREFI"], times["tREFI_bank_command"]) == (280, 140, 3906, 488)
    assert not record.get("device_array_timing_budget", False)
    assert temperature_state("lpddr5", 85)["code"] == "01001"
    hot = temperature_state("lpddr5", 105)
    warm = apply_state(tier, hot, static_enabled=False).dram_timing
    assert hot["code"] == "01111"
    assert warm["refresh_mode"] == "all_bank"
    assert warm["refresh_rate_multiplier"] == 8
    assert hot["target_refresh_interval_ns"] == 488.25
    charged = warm["timings_ns"]
    assert (charged["tRCD_read"], charged["tRCD_write"], charged["tRAS"]) == (20, 20, 45)
    assert (charged["tRP"], charged["tRP_all"], charged["tRC"]) == (20, 23.75, 65)
    assert temperature_state("lpddr5", 106)["status"] == "out of specification"
    with pytest.raises(ValueError, match="tRP_all"):
        derive_dram_timing("lpddr5", 12.8e9, io_bits=16, instance_capacity_bytes=2 * 2**30,
                           overrides={"timings_ns": {"tRP_all": 21}})


@pytest.mark.parametrize(("group", "field", "value"), [
    ("minimum_ns", "tRP_all", 20),
    ("minimum_cycles", "tRP_all", 1),
    ("minimum_ns", "tRCD_write", 7),
])
@pytest.mark.parametrize(("kind", "rated"), [("lpddr5", 12.8e9), ("lpddr5x", 17.066e9)])
def test_lpddr_row_assertions_cannot_weaken_jedec_minima(kind, rated, group, field, value):
    path = f"memory.fabric_timing.{kind}.{group}.{field}"
    assertions = Assertions({"asserted": {path: {
        "value": value, "source": "Device timing declaration", "scope": "memory.fabric_timing",
    }}})
    with compiling_defaults(assertions), pytest.raises(ValueError, match=path):
        _tier(kind, rated, 16)
    with pytest.raises(ValueError, match=field):
        _tier(kind, rated, 16, overrides={"timings_ns": {field: value}})


@pytest.mark.parametrize(("kind", "rated", "precharge_ck", "cycle_ck"), [
    ("lpddr5", 12.8e9, 22, 58), ("lpddr5x", 17.066e9, 29, 76),
])
@pytest.mark.parametrize("authored_minima", [False, True])
def test_hot_lpddr_row_timing_uses_authored_precharge(kind, rated, precharge_ck, cycle_ck, authored_minima):
    times = {"tRP": 25, "tRP_all": 25}
    if authored_minima:
        assertions = Assertions({"asserted": {
            f"memory.fabric_timing.{kind}.minimum_ns.{name}": {
                "value": value, "source": "Device timing declaration", "scope": "memory.fabric_timing",
            } for name, value in times.items()
        }})
        with compiling_defaults(assertions):
            tier = _tier(kind, rated, 16)
            with pytest.raises(ValueError, match="tRP_all"):
                _tier(kind, rated, 16, overrides={"timings_ns": {"tRP_all": 24}})
    else:
        tier = _tier(kind, rated, 16, overrides={"timings_ns": times})
    hot = temperature_state(kind, 105)
    assert hot["code"] == "01111"
    charged = apply_state(tier, hot, static_enabled=False).dram_timing["timings_ns"]
    clock = tier.dram_timing["clock_ns"]
    assert (charged["tRP"], charged["tRP_all"], charged["tRC"]) == pytest.approx(
        (precharge_ck * clock, precharge_ck * clock, cycle_ck * clock)
    )


def test_selected_lpddr5x_row_timing_minima():
    population = {"component_density_gib": 8, "components_per_instance": 1, "channels_per_instance": 1}
    rated = 17.066e9
    record = derive_dram_timing("lpddr5x", rated, io_bits=16, device_population=population)
    tier = MemoryLevel("dram", 2**30, rated, 1.0, technology="lpddr5x", dram_timing=record)
    fields = ("tRCD_read", "tRCD_write", "tRP", "tRP_all", "tRAS")
    clock = record["clock_ns"]
    assert tuple(record["timings_ns"][field] / clock for field in fields) == pytest.approx((20, 9, 20, 23, 45))
    hot = apply_state(tier, temperature_state("lpddr5x", 105), static_enabled=False).dram_timing["timings_ns"]
    assert tuple(hot[field] / clock for field in fields) == pytest.approx((22, 11, 22, 25, 47))


def test_installed_bonded_dram_array_timing():
    tier, = [level for level in load_hw("fabric_direct_dram").memory if level.technology == "sedram"]
    record = tier.dram_timing
    org, times = record["organization"], record["timings_ns"]
    assert record["instance_capacity_bytes"] == 8 * 2**30
    assert record["pin_rate_gbps"] == record["clock_ns"] == 1
    assert (org["channels_per_instance"], org["bits_per_pseudochannel"]) == (128, 128)
    assert (org["banks_per_pseudochannel"], org["modeled_rows_per_bank_from_capacity"]) == (1, 32768)
    assert record["device_array_timing_budget"]
    assert (times["tRCD_read"], times["tRCD_write"], times["tRAS"], times["tRP"]) == (20, 20, 40, 20)
    assert times["tRFC_all"] == 60
    assert times["tREFI"] == 32_000_000 / 32768
    assert {"tRFC_bank", "tRP_all"}.isdisjoint(times)
    assert not uses_temperature_profile(tier)


def test_jesd238a_56g_commands_for_selected_hbm3_stack():
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}

    def selected(**timings):
        return derive_dram_timing("hbm3", 716.8e9, io_bits=1024, device_population=population,
                                  overrides={"timings_ns": timings})

    record = selected()
    clock = 4 / 5.6
    times = record["timings_ns"]
    assert record["clock_ns"] == pytest.approx(clock)
    assert record["burst_ns"] == pytest.approx(2 * clock)
    assert record["activates_per_tFAW"] == 4
    assert times["tCCD_S"] == pytest.approx(4 * clock)
    assert times["tCCD_L"] == pytest.approx(4 * clock)
    assert times["tCCD_write_S"] == pytest.approx(2 * clock)
    assert times["tPPD"] == pytest.approx(2 * clock)
    assert times["tRTW"] == pytest.approx(24 * clock)
    assert times["tREFI"] == 3900
    assert times["tRFC_all"] >= 410
    assert record["device_array_timing_budget"]
    commands = record["jesd238a_commands"]
    assert commands["clock_ns"] == pytest.approx(clock)
    assert commands["read_row_close"] == "RDA"
    assert {"tRCDRD", "tRTP"} <= set(commands["device_defined_minima"])
    assert selected(tCL=29 * clock)["timings_ns"]["tRTW"] == pytest.approx(25 * clock)
    with pytest.raises(ValueError, match="tRTW"):
        selected(tRTW=23 * clock)
    with pytest.raises(ValueError, match="tCCD_S"):
        selected(tCCD_S=3 * clock)
    with pytest.raises(ValueError, match="tREFI"):
        selected(tREFI=4000)

    def addressed(timing, extent):
        tier = MemoryLevel("dram", 24 * 2**30, 716.8e9, 1.0, technology="hbm3", dram_timing=timing)
        return addressed_bandwidth(tier, (extent,))

    burst = record["organization"]["burst_bytes"]
    read = AddressedExtent(0, 0, 5 * burst, 0)
    read_service = addressed(record, read)
    assert read_service["addressed_activations"] == 1
    assert read_service["addressed_precharges"] == 0
    late_read = addressed(selected(tRTP=15 * clock), read)
    assert late_read["effective_bytes_per_s"] < read_service["effective_bytes_per_s"]

    write = AddressedExtent(0, 0, 0, burst)
    rounded = selected(tWR=50.2 * clock, tRP=28.2 * clock)
    assert rounded["timings_ns"]["tWR"] == pytest.approx(51 * clock)
    assert rounded["timings_ns"]["tRP"] == pytest.approx(29 * clock)
    write_service = addressed(rounded, write)
    assert write_service["addressed_precharges"] == 1
    assert write_service["effective_bytes_per_s"] < addressed(record, write)["effective_bytes_per_s"]


def test_jesd238a_read_to_write_uses_table_92_input_offset_at_64g():
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    record = derive_dram_timing("hbm3", 819.2e9, io_bits=1024, device_population=population)
    clock = 4 / 6.4
    assert record["timings_ns"]["tRTW"] == pytest.approx(25 * clock)
    with pytest.raises(ValueError, match="tRTW"):
        derive_dram_timing("hbm3", 819.2e9, io_bits=1024, device_population=population,
                           overrides={"timings_ns": {"tRTW": 24 * clock}})


def test_jesd238a_finite_precharge_spacing_counts_write_rows():
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    clock = 4 / 5.6
    rate = 716.8e9

    def mixed_service(precharge_cycles, write_rows):
        record = derive_dram_timing(
            "hbm3", rate, io_bits=1024, device_population=population,
            overrides={"timings_ns": {"tPPD": precharge_cycles * clock}},
        )
        org = record["organization"]
        channels = org["pseudochannels_per_instance"]
        burst = org["burst_bytes"]
        read_page = channels * org["page_bytes"]
        write_row = channels * burst
        level = MemoryLevel("dram", 24 * 2**30, rate, 1.0, technology="hbm3", dram_timing=record)
        traffic = (DirectionBytes(read_page, 0),) + (DirectionBytes(0, write_row),) * write_rows
        return dram_bandwidth(level, stream_allocations=traffic)

    # One full read row and two one-burst write rows give two explicit PREs per pseudochannel.
    nominal = mixed_service(2, 2)
    stressed = mixed_service(256, 2)
    terms = stressed["ns_per_burst"]
    assert terms["bursts_per_row_run"] > 1
    assert terms["activation spacing"] == pytest.approx(
        2 * 256 * clock * stressed["organization"]["pseudochannels_per_channel"]
        / (3 * terms["bursts_per_row_run"])
    )
    assert stressed["effective_bytes_per_s"] < nominal["effective_bytes_per_s"]
    assert mixed_service(256, 0)["effective_bytes_per_s"] == mixed_service(2, 0)["effective_bytes_per_s"]


def test_jesd238a_addressed_write_recovery_uses_device_burst_at_reduced_width():
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    clock = 4 / 5.6

    def service(active_width, rate):
        record = derive_dram_timing(
            "hbm3", rate, io_bits=1024, active_io_bits=active_width, device_population=population,
            overrides={"timings_ns": {"tWR": 50.2 * clock}},
        )
        tier = MemoryLevel("dram", 24 * 2**30, rate, 1.0, technology="hbm3", dram_timing=record)
        burst = record["organization"]["burst_bytes"]
        result = addressed_bandwidth(tier, (AddressedExtent(0, 0, 0, burst),))
        timing = record["timings_ns"]
        write_row_ns = timing["tRCD_write"] + timing["tCWL"] + 2 * clock + 51 * clock + timing["tRP"]
        assert result["ns_per_burst"]["DQ burst"] == pytest.approx(2 * clock)
        assert result["ns_per_burst"]["bank_row_write_ns"] == pytest.approx(write_row_ns)
        assert burst / result["effective_bytes_per_s"] == pytest.approx(
            write_row_ns / (1 - result["refresh_blocked_fraction"]) * 1e-9, rel=1e-9, abs=0
        )
        return result

    full = service(1024, 716.8e9)
    reduced = service(256, 179.2e9)
    assert reduced["installed_pseudochannels"] * 4 == full["installed_pseudochannels"]
    assert reduced["effective_bytes_per_s"] == pytest.approx(full["effective_bytes_per_s"])


@pytest.mark.parametrize("rate_scale, expected_cycles", [(1, 19), (0.25, 15)])
def test_jesd238a_write_to_read_uses_physical_burst_and_reserved_slot(rate_scale, expected_cycles):
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}
    rated = 716.8e9
    clock = 4 / 5.6

    def service(write_to_read_cycles, read_fraction=0.5):
        timing = derive_dram_timing(
            "hbm3", rated, io_bits=1024, device_population=population,
            overrides={"read_write_run_bursts": 1, "timings_ns": {"tWTR_S": write_to_read_cycles * clock}},
        )
        tier = MemoryLevel("dram", 24 * 2**30, rated * rate_scale, 1.0, technology="hbm3", dram_timing=timing)
        return dram_bandwidth(tier, read_fraction=read_fraction)

    nominal = service(7.2)
    delayed = service(12)
    assert nominal["timings_ns"]["tWTR_S"] == pytest.approx(8 * clock)
    # The full-rate slot is 3 CK. RD->WR occupies 6 CK between burst
    # starts, and WR->RD occupies 2 + 8 + 28 CK. At quarter rate the
    # slot is 8 CK, covering the whole RD->WR gap. Each pair takes two bursts.
    assert nominal["ns_per_burst"]["DQ turnaround"] == pytest.approx(expected_cycles * clock)
    assert delayed["ns_per_burst"]["DQ turnaround"] == pytest.approx((expected_cycles + 2) * clock)
    assert delayed["effective_bytes_per_s"] < nominal["effective_bytes_per_s"]
    assert service(12, 1)["effective_bytes_per_s"] == service(7.2, 1)["effective_bytes_per_s"]


def test_selected_hbm3e_faw_budget_changes_busy_channel_service():
    from noblewoods.default_assumptions import collect_defaults

    rate = 1200e9
    population = {"component_density_gib": 16, "components_per_instance": 12, "channels_per_instance": 16}

    def service():
        # Use a separate device-defined tRRD budget so the four-ACT window is binding.
        timing = derive_dram_timing("hbm3e", rate, io_bits=1024, device_population=population,
                                   overrides={"timings_ns": {"tRRD_S": 2}})
        tier = MemoryLevel("dram", 24 * 2**30, rate, 1.0, technology="hbm3e", dram_timing=timing)
        return dram_bandwidth(tier, stream_allocations=(DirectionBytes(32, 0),) * 128)

    key = "memory.dram_timing.devices.hbm3e.device_defined.tFAW"
    with collect_defaults() as nominal:
        service()
    budget = nominal.values[key]
    assert budget["basis"] == "default assumption: device-defined in JEDEC, no standard value"
    low, high = budget["trial_values"]
    assert (low, high) == pytest.approx((budget["value"] * .8, budget["value"] * 1.2))
    arms = []
    for value in (low, high):
        with collect_defaults() as trial:
            trial.override = (key, value)
            arms.append(service())
    assert arms[0]["ns_per_burst"]["activation spacing"] < arms[1]["ns_per_burst"]["activation spacing"]
    assert arms[0]["effective_bytes_per_s"] > arms[1]["effective_bytes_per_s"]


def test_tFAW_tRRD_and_rw_turnaround_change_the_service_ceiling():
    unmodified = _tier("ddr5", 25.6e9, 32)
    tFAW = _tier("ddr5", 25.6e9, 32, overrides={"timings_ns": {"tFAW": 256}})
    both = _tier("ddr5", 25.6e9, 32, overrides={"timings_ns": {"tFAW": 256, "tRRD_S": 128, "tRRD_L": 128}})
    point = lambda level: dram_bandwidth(level, "random", row_bytes=64)
    assert point(tFAW)["binding"] == "activation spacing"
    assert point(both)["effective_bytes_per_s"] < point(tFAW)["effective_bytes_per_s"] < point(unmodified)["effective_bytes_per_s"]

    fast_turns = _tier("gddr6", 56e9, 32, overrides={"read_write_run_bursts": 2})
    read = dram_bandwidth(fast_turns)
    mixed = dram_bandwidth(fast_turns, read_fraction=0.5)
    assert mixed["loss_ns_per_burst"]["DQ turnaround"] > 0
    assert mixed["effective_bytes_per_s"] < read["effective_bytes_per_s"]


def test_finite_contiguous_kv_append_uses_partial_rows_and_channels():
    tier = _tier("hbm3", 819.2e9, 1024)
    writes = dram_bandwidth(tier, read_fraction=0, stream_bytes=1024)
    saturated_write = dram_bandwidth(tier, read_fraction=0)
    # Four 256-B stripes are occupied out of 32 pseudochannels.
    assert writes["active_pseudochannels"] == 4
    assert writes["row_payload_bytes"] == 256
    assert writes["binding"] == "finite channel stripe"
    assert writes["effective_bytes_per_s"] < saturated_write["effective_bytes_per_s"] / 4
    assert writes["ns_per_burst"]["DQ burst"] == saturated_write["ns_per_burst"]["DQ burst"]


def test_mixed_stream_allocations_round_each_direction_before_combining():
    tier = _tier("hbm3", 819.2e9, 1024)
    burst = tier.dram_timing["organization"]["burst_bytes"]
    stripe = tier.channel_interleave_bytes
    allocations = (DirectionBytes(stripe + 1, 1), DirectionBytes(1, stripe + 1))

    result = dram_bandwidth(tier, stream_allocations=allocations)

    assert result["active_pseudochannels"] == 2
    assert result["wire_read_bytes"] == stripe + 2 * burst
    assert result["wire_write_bytes"] == stripe + 2 * burst
    assert result["payload_fraction"] == (stripe + 2) / (stripe + 2 * burst)


def test_random_payload_rounds_once_and_report_uses_physical_bytes():
    tier = _tier("ddr5", 25.6e9, 32)
    table = Tensor("embedding", "embedding_table", 4096, "int8")
    gather = Op("row_fetch", "gather", "decode", 0, "int8", (Access(table, 16),),
                gather_rows=1, gather_row_bytes=16)
    by_level = declared_traffic(gather, {table.name: tier})
    assert gather_layout(tier, 16) == {
        "payload_bytes": 16, "wire_bytes": 64, "activations": 1, "mean_bursts_per_activation": 1,
    }
    assert by_level["dram"][table.name].read_bytes == 64
    estimate = dram_bandwidth(tier, "random", row_bytes=16, random_wire_bytes=64)
    assert estimate["effective_bytes_per_s"] == estimate["wire_effective_bytes_per_s"] / 4
    service, wire_bytes = dram_traffic_service(tier, by_level["dram"].values())
    assert wire_bytes == 64
    assert service == pytest.approx(16 / estimate["effective_bytes_per_s"], rel=1e-8)
    hw = toy_hw()
    hw = dataclasses.replace(hw, memory=[hw.memory[0], tier])
    result = evaluate(hw, wl_of([gather]), pin={table.name: "dram"})
    memory = result.dram_timing["dram"]
    assert memory["read_bytes"] == memory["wire_bytes"] == 64
    assert memory["useful_read_bytes"] == 16
    assert memory["charged_service_s"] == pytest.approx(result.ops[0].terms_s["memory:dram"])
    assert memory["charged_service_s"] == pytest.approx(memory["rated_service_s"] + sum(memory["loss_seconds"].values()))
    assert memory["sensitivity"]["longer_tRFC_service_s"] > memory["charged_service_s"]


def test_a_single_gather_does_not_occupy_an_entire_hbm_stack():
    tier = _tier("hbm3", 819.2e9, 1024)
    one_row = dram_bandwidth(tier, "random", row_bytes=32, random_wire_bytes=32)
    assert one_row["active_pseudochannels"] == 1
    assert one_row["active_banks_per_pseudochannel"] == 1
    assert one_row["effective_bytes_per_s"] < dram_bandwidth(tier, "random", row_bytes=32)[
        "effective_bytes_per_s"] / one_row["installed_pseudochannels"]


# The preset leaves direct DRAM energy unknown; the reconciliation needs explicit numeric inputs.
@pytest.mark.usefixtures("characterized_test_fabric")
def test_finite_gather_charges_second_chunk_on_a_single_bank_channel():
    hw = load_hw("fabric_direct_dram")
    tier = hw.memory[-1]
    table = Tensor("table", "embedding_table", 2**20, "int8")
    row_bytes = 256
    channels = tier.dram_timing["organization"]["pseudochannels_per_instance"] * tier.dram_timing["instances"]

    def evaluate_gather(rows):
        op = Op("lookup", "gather", "decode", 0, "int8", (Access(table, rows * row_bytes),),
                gather_rows=rows, gather_row_bytes=row_bytes)
        return evaluate(hw, wl_of([op]), pin={table.name: tier.name})

    filled, spill, doubled = (evaluate_gather(rows) for rows in (channels, channels + 1, 2 * channels))
    first, tail, second = (result.dram_timing[tier.name] for result in (filled, spill, doubled))
    assert tail["wire_read_bytes"] == (channels + 1) * row_bytes
    raw_dq_seconds = 2 * row_bytes / (tier.bandwidth_bytes_per_s / channels)
    assert tail["charged_service_s"] >= raw_dq_seconds
    assert tail["charged_service_s"] == pytest.approx(2 * first["charged_service_s"])
    assert tail["charged_service_s"] == pytest.approx(second["charged_service_s"])
    assert tail["charged_service_s"] == pytest.approx(tail["rated_service_s"] + sum(tail["loss_seconds"].values()))
    data_energy = tail["wire_read_bytes"] * 8 * tier.energy_pj_per_bit
    array_energy = spill.energy_by_component[f"memory:{tier.name}"] * 1e12
    assert array_energy == pytest.approx(data_energy + (channels + 1) * tier.activation_energy_pj_per_page)


# The preset leaves direct DRAM energy unknown; the reconciliation needs explicit numeric inputs.
@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("allocations", [1, 2])
def test_independent_partial_gathers_reconcile_payload_bursts_and_activations(allocations):
    hw = load_hw("fabric_direct_dram")
    tier = hw.memory[-1]
    table = Tensor("table", "embedding_table", 2**20, "int8")
    op = Op("lookup", "gather", "decode", 0, "int8", (Access(table, 514),) * allocations,
            gather_rows=2 * allocations, gather_row_bytes=513)
    report = evaluate(hw, wl_of([op]), pin={table.name: tier.name})
    timing = report.dram_timing[tier.name]
    expected_wire = 544 * allocations
    assert timing["useful_read_bytes"] == 514 * allocations
    assert timing["wire_read_bytes"] == expected_wire
    data_energy = expected_wire * 8 * tier.energy_pj_per_bit
    array_energy = report.energy_by_component[f"memory:{tier.name}"] * 1e12
    assert array_energy == pytest.approx(data_energy + 4 * allocations * tier.activation_energy_pj_per_page)
    assert timing["loss_seconds"]["burst padding"] == pytest.approx(
        (expected_wire - 514 * allocations) / tier.bandwidth_bytes_per_s)
    assert timing["charged_service_s"] == pytest.approx(
        timing["rated_service_s"] + sum(timing["loss_seconds"].values()))


def test_gather_stripe_spanning_multiple_pages_keeps_them_on_same_channel():
    tier = _tier("sedram", 1596e9, 49152)
    page = tier.dram_timing["organization"]["page_bytes"]
    stripe = 2 * page
    tier = dataclasses.replace(tier, channel_interleave_bytes=stripe)
    layout = gather_layout(tier, stripe + 1)
    assert layout["activations"] == 3
    rate = dram_bandwidth(tier, "random", row_bytes=stripe + 1, random_wire_bytes=layout["wire_bytes"])
    assert rate["active_pseudochannels"] == 2
    assert rate["active_banks_per_pseudochannel"] == 1
    channel_peak = tier.bandwidth_bytes_per_s / rate["installed_pseudochannels"]
    elapsed = layout["wire_bytes"] / rate["wire_effective_bytes_per_s"]
    assert elapsed >= stripe / channel_peak


def test_gather_tail_stripes_follow_channel_rotation():
    tier = _tier("sedram", 12.46875e9, 3 * 128)
    # Two rows issue [256, 16, 256, 16] B to channels [0, 1, 2, 0].
    total = 2 * (256 + 16)
    rate = dram_bandwidth(tier, "random", row_bytes=257, random_wire_bytes=total)
    assert rate["active_pseudochannels"] == 3
    charged_ns = total / rate["wire_effective_bytes_per_s"] * 1e9
    stripe_loss_ns = charged_ns * rate["loss_ns_per_burst"]["finite channel stripe"] / rate["ns_per_burst"]["total"]
    assert stripe_loss_ns == pytest.approx((3 * 272 - total) / tier.bandwidth_bytes_per_s * 1e9)


@pytest.mark.parametrize("row_hit_fraction", [0.0, 1.0])
def test_gather_within_one_page_obeys_same_bank_column_cadence(row_hit_fraction):
    tier = _tier("ddr5", 25.6e9, 32, overrides={"random_row_hit_fraction": row_hit_fraction})
    page = tier.dram_timing["organization"]["page_bytes"]
    tier = dataclasses.replace(tier, channel_interleave_bytes=page)
    layout = gather_layout(tier, page)
    rate = dram_bandwidth(tier, "random", row_bytes=page, random_wire_bytes=layout["wire_bytes"])
    elapsed = layout["wire_bytes"] / rate["wire_effective_bytes_per_s"]
    tccd = tier.dram_timing["timings_ns"]["tCCD_L"]
    assert elapsed >= (layout["mean_bursts_per_activation"] - 1) * tccd * 1e-9


def test_timed_dram_uses_physical_wire_only_on_the_device_link():
    tier = _tier("ddr5", 25.6e9, 32)
    hw = toy_hw()
    link = dataclasses.replace(hw.links["phy"], lanes=8, lane_rate_gbps=20, wires_per_bit=1)
    internal = dataclasses.replace(link, name="internal")
    tier = dataclasses.replace(tier, link=("phy", "internal"), io_included=True)
    hw = dataclasses.replace(hw, memory=[hw.memory[0], tier], links={"phy": link, "internal": internal})
    from noblewoods.mappers.base import transfer_times

    costs = transfer_times(hw, {"dram": {"KV": LevelTraffic(read_bytes=12)}}, 1.0)
    assert costs["link:phy"] == pytest.approx(64 / link.bandwidth_bytes_per_s)
    assert costs["link:internal"] == pytest.approx(12 / internal.bandwidth_bytes_per_s)


def test_infeasible_refresh_sensitivity_preserves_valid_baseline():
    original = _tier("lpddr5", 12.8e9, 16)
    interval = original.dram_timing["timings_ns"]["tREFI"]
    tier = _tier("lpddr5", 12.8e9, 16, overrides={"timings_ns": {"tRFC_all": 0.95 * interval}})
    table = Tensor("embedding", "embedding_table", 4096, "int8")
    gather = Op("fetch", "gather", "decode", 0, "int8", (Access(table, 256),),
                gather_rows=1, gather_row_bytes=256)
    base = toy_hw()
    hw = dataclasses.replace(base, memory=[base.memory[0], tier])
    result = evaluate(hw, wl_of([gather]), pin={table.name: "dram"})
    timing = result.dram_timing["dram"]
    assert timing["charged_service_s"] > 0
    sensitivity = timing["sensitivity"]
    assert sensitivity["longer_tRFC_service_s"] is None
    assert "refresh occupies" in sensitivity["infeasibility_reasons"]["longer_tRFC_service_s"]
    assert sensitivity["shorter_tRFC_service_s"] < timing["charged_service_s"]
    invalid = _tier("lpddr5", 12.8e9, 16, overrides={"timings_ns": {"tRFC_all": interval}})
    with pytest.raises(DRAMTimingError, match="refresh occupies"):
        dram_bandwidth(invalid)


@pytest.mark.parametrize("writes", [False, True])
def test_finite_stream_time_is_monotonic_across_stripes_and_pages(writes):
    tier = _tier("hbm3", 819.2e9, 1024)
    for stripe in (256, 65536):
        level = dataclasses.replace(tier, channel_interleave_bytes=stripe)
        channels = 32
        sizes = sorted({point + offset for point in (256, stripe, 2 * stripe, channels * stripe,
                                                       (channels + 1) * stripe, 2 * channels * stripe)
                        for offset in (-1, 0, 1)})
        times = []
        for size in sizes:
            payload = DirectionBytes(0, size) if writes else DirectionBytes(size, 0)
            estimate = dram_bandwidth(level, stream_traffic=payload)
            elapsed = size / estimate["effective_bytes_per_s"]
            stripes, tail = divmod(size, stripe)
            local_stripes, extra = divmod(stripes, channels)
            busiest = (local_stripes + bool(extra)) * stripe + (0 if extra else tail)
            assert elapsed >= busiest / (level.bandwidth_bytes_per_s / channels)
            times.append(elapsed)
        assert times == pytest.approx(sorted(times), rel=1e-12)


def test_stream_opens_rows_at_channel_local_page_boundaries():
    level = _tier("hbm3", 819.2e9, 1024)
    assert stream_activation_count(level, 256, 512) == 1
    assert stream_activation_count(level, 257, 512) == 2
    assert stream_activation_count(level, 32 * 512, 512) == 32
    assert stream_activation_count(level, 32 * 512 + 1, 512) == 33


SOURCE = {"document": "Recorded HBM2E device table", "location": "repository HBM2 resolved timing"}


def test_selected_device_record_reproduces_the_recorded_product_timing():
    from noblewoods.backends.ramulator import load_table
    from noblewoods.dram_timing import device_records

    name, sources = next(iter(device_records()["hbm2e"]["eligible_products"].items()))
    recorded = derive_dram_timing("hbm2e", 1935e9, instances=5, io_bits=1024,
                                  product_identity={"name": name, "sources": sources},
                                  overrides={"device_record": "hbm2e", "source": SOURCE})
    table = load_table("hbm2")["resolved_timing"]
    assert recorded["timings_ns"]["tRCD_read"] == pytest.approx(table["nRCDRD"] * table["tCK_ps"] / 1000)
    assert recorded["source"] == "Recorded HBM2E device table, repository HBM2 resolved timing"
    assert "device_record" not in recorded.get("controller_inputs", {})
    assert "device_array_timing_budget" not in recorded
    assert recorded["device_record"]["classification"] == "recorded simulator table"
    assert "neither a JEDEC value nor a device datasheet value" in recorded["device_record"]["basis"]
    standard = derive_dram_timing("hbm2e", 1935e9, instances=5, io_bits=1024)
    assert standard["device_array_timing_budget"]
    part = device_records()["gddr6"]
    name, sources = next(iter(part["eligible_products"].items()))
    product = {"name": name, "sources": sources}
    gddr = derive_dram_timing("gddr6", 448e9, instances=8, io_bits=32, instance_capacity_bytes=2**30,
                              product_identity=product, overrides={"device_record": "gddr6"})
    assert gddr["timings_ns"]["tRCD_read"] == 15
    assert gddr["timing_record_provenance"] == "device datasheet of the card's identified memory part"
    for identity, capacity in (({"sources": product["sources"]}, 2**30), (product, 2**31)):
        with pytest.raises(ValueError, match=r"dram_timing_overrides\.device_record"):
            derive_dram_timing("gddr6", 448e9, instances=8, io_bits=32, instance_capacity_bytes=capacity,
                               product_identity=identity, overrides={"device_record": "gddr6"})


@pytest.mark.parametrize("overrides,message", [
    ({"device_record": "hbm3e"}, "technology 'hbm2e'"),
    ({"device_record": "lpddr5"}, "select the recorded table for technology 'hbm2e'"),
])
def test_device_record_must_name_the_tier_technology(overrides, message):
    with pytest.raises(ValueError, match=message):
        derive_dram_timing("hbm2e", 1935e9, instances=5, io_bits=1024, overrides=overrides)


def test_hbm2e_record_matches_product_citation_and_applies_standard_commands():
    from noblewoods.dram_timing import device_records

    record = device_records()["hbm2e"]
    pcie, sxm = record["eligible_products"].items()
    options = {"device_record": "hbm2e", "command_minima": "standard"}
    for name, sources in (pcie, sxm):
        timing = derive_dram_timing("hbm2e", 2039e9, instances=5, io_bits=1024, overrides=options,
                                    product_identity={"name": name, "sources": sources})
        assert timing["device_record"]["field_classification"] == record["field_classification"]
    for product in (None, {"name": sxm[0], "sources": pcie[1]},
                    {"name": "Hypothetical", "sources": sxm[1]}):
        with pytest.raises(ValueError, match=r"dram_timing_overrides\.device_record:.*matching product citation"):
            derive_dram_timing("hbm2e", 2039e9, instances=5, io_bits=1024, overrides=options,
                               product_identity=product)
    clock = timing["clock_ns"]
    assert timing["timings_ns"]["tCCD_L"] == pytest.approx(5 * clock)
    assert timing["timings_ns"]["tCCD_write_L"] == pytest.approx(5 * clock)
    assert timing["timings_ns"]["tRREFD"] >= 13 * clock


def test_device_record_does_not_replace_a_declared_population():
    population = {"component_density_gib": 16, "components_per_instance": 8, "channels_per_instance": 16,
                  "dq_bits_per_channel": 64, "pin_rate_gbps": 5.6}
    with pytest.raises(ValueError, match="replaces the declared device population"):
        derive_dram_timing("hbm3", 716.8e9, io_bits=1024, device_population=population,
                           overrides={"device_record": "hbm3e"})


@pytest.mark.parametrize("kind,rated,pins,expected", [
    ("lpddr5", 12.8e9, 16, {"tRAS": 42, "tWR": 34 + 1.25, "tCL": 17 * 1.25, "tCWL": 9 * 1.25, "tCCD_L": 4 * 1.25}),
    ("lpddr5x", 17.066e9, 16, {"tRAS": 42, "tCL": 23 * 8 / 8.533, "tCCD_L": 4 * 8 / 8.533}),
    ("ddr5", 25.6e9, 32, {"tCL": 52 * 0.3125, "tCWL": 50 * 0.3125, "tCCD_S": 8 * 0.3125, "tCCD_L": 16 * 0.3125}),
    ("hbm3", 819.2e9, 1024, {"tRFC_all": 410}),
])
def test_undeclared_population_keeps_the_standard_minima(kind, rated, pins, expected):
    timings = derive_dram_timing(kind, rated, io_bits=pins)["timings_ns"]
    for field, minimum in expected.items():
        assert timings[field] >= minimum - 1e-9, field

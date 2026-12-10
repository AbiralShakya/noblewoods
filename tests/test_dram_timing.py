"""Independent device-timing, transfer padding, and service-accounting checks."""

import dataclasses

import pytest

from noblewoods.dram_timing import (
    DRAMTimingError,
    DirectionBytes,
    derive_dram_timing,
    dram_bandwidth,
    dram_traffic_service,
    gather_layout,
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


def test_gddr6_vendor_all_bank_refresh_and_width_are_charged():
    tier = _tier("gddr6", 56e9, 32, capacity=2**30)
    result = dram_bandwidth(tier)
    # One Samsung x32 package is two x16 channels. BL16 at 14 Gb/s gives
    # 32 bytes per x16 channel in 16/14 ns. All-bank refresh blocks 120 ns/1.9 us.
    assert result["ns_per_burst"]["DQ burst"] == pytest.approx(16 / 14)
    assert result["organization"]["page_bytes"] == 2048
    assert result["organization"]["burst_bytes"] == 32
    assert result["refresh_blocked_fraction"] == pytest.approx(120 / 1900)
    assert result["effective_bytes_per_s"] == pytest.approx(56e9 * (1 - 120 / 1900))
    high_density = _tier("gddr6", 80e9, 32, capacity=2 * 2**30)
    assert high_density.dram_timing["organization"]["page_bytes"] == 4096
    assert "proxy" in " ".join(high_density.dram_timing["assumptions"])


def test_hbm_per_bank_refresh_uses_per_bank_interval_not_command_interval():
    tier = _tier("hbm2e", 409.6e9, 1024)
    base = dram_bandwidth(tier)
    changed = dram_bandwidth(tier, refresh_scale=2)
    t = base["timings_ns"]
    assert t["tREFI_bank_command"] * 32 == pytest.approx(t["tREFI"], rel=0.01)
    assert base["refresh_blocked_fraction"] == pytest.approx(t["tRFC_bank"] / t["tREFI"])
    assert changed["refresh_blocked_fraction"] == pytest.approx(2 * base["refresh_blocked_fraction"])
    assert changed["effective_bytes_per_s"] < base["effective_bytes_per_s"]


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


def test_finite_gather_charges_second_chunk_on_a_single_bank_channel():
    hw = load_hw("fabric_direct_dram")
    tier = hw.memory[-1]
    table = Tensor("table", "embedding_table", 2**20, "int8")
    row_bytes = 256
    channels = 384

    def evaluate_gather(rows):
        op = Op("lookup", "gather", "decode", 0, "int8", (Access(table, rows * row_bytes),),
                gather_rows=rows, gather_row_bytes=row_bytes)
        return evaluate(hw, wl_of([op]), pin={table.name: tier.name})

    filled, spill, doubled = (evaluate_gather(rows) for rows in (channels, channels + 1, 2 * channels))
    first, tail, second = (result.dram_timing[tier.name] for result in (filled, spill, doubled))
    assert tail["wire_read_bytes"] == 98560
    raw_dq_seconds = 2 * row_bytes / (tier.bandwidth_bytes_per_s / channels)
    assert tail["charged_service_s"] >= raw_dq_seconds
    assert tail["charged_service_s"] == pytest.approx(2 * first["charged_service_s"])
    assert tail["charged_service_s"] == pytest.approx(second["charged_service_s"])
    assert tail["charged_service_s"] == pytest.approx(tail["rated_service_s"] + sum(tail["loss_seconds"].values()))
    data_energy = tail["wire_read_bytes"] * 8 * tier.energy_pj_per_bit
    array_energy = spill.energy_by_component[f"memory:{tier.name}"] * 1e12
    assert array_energy == pytest.approx(data_energy + (channels + 1) * tier.activation_energy_pj_per_page)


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
    tier = _tier("lpddr5", 12.8e9, 16, overrides={"timings_ns": {"tRFC_bank": 0.95 * interval}})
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
    invalid = _tier("lpddr5", 12.8e9, 16, overrides={"timings_ns": {"tRFC_bank": interval}})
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

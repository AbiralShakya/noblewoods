"""Device bursts reconcile transfer timing and energy at physical memory boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from noblewoods.dram_timing import DirectionBytes, derive_dram_timing, dram_bandwidth, dram_traffic_service
from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers.base import LevelTraffic, transfer_times
from noblewoods.serving import _kv_endpoint
from noblewoods.serving_transport import BufferCopy, price_resident_copy
from noblewoods.spec import LinkModel

from test_evaluate_helpers import toy_hw, wl_of


def _ddr5_hw(*, receiver_share=None, timing_overrides=None, production=False):
    hw = toy_hw()
    granularity = 64
    rate = 25.6e9
    part = replace(hw.memory[-1], capacity_bytes=2**30, bandwidth_bytes_per_s=rate,
                   energy_pj_per_bit=1, technology="ddr5", latency_ns=0,
                   access_granularity_bytes=granularity, link=("phy", "internal"),
                   drives_link=receiver_share is not None,
                   dram_timing=derive_dram_timing(
                       "ddr5", rate, io_bits=32, overrides=None if production else {
                           "timings_ns": {"tRC": 60, "tRFC_all": 400, "tCWL": 15, **(timing_overrides or {})},
                           "source": {"document": "Synthetic transport fixture",
                                      "location": "Independent row, refresh and write constraints"},
                       }))
    # Each route is 1 GB/s so its duration directly exposes charged bytes.
    phy = LinkModel("phy", "offchip", 1, activity=0.5, lane_rate_gbps=1, lanes=8,
                    wires_per_bit=1, latency_ns=0, read_host_share=receiver_share)
    wire = replace(phy, name="internal", kind="wire_2d", read_host_share=None)
    return replace(hw, memory=[*hw.memory[:-1], part], links={phy.name: phy, wire.name: wire})


def test_partial_stream_read_charges_one_burst_on_array_and_attachment():
    hw = _ddr5_hw()
    payload = Tensor("source", "activation", 64, "bf16")
    op = Op("copy", "vector", "decode", 6.0, "bf16", (Access(payload, 12),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={payload.name: "dram"})
    term = report.ops[0].terms_s
    energy = report.energy_by_component
    assert term["link:phy"] == pytest.approx(64e-9)
    assert term["link:internal"] == pytest.approx(12e-9)
    assert energy["memory:dram"] == pytest.approx(512e-12, abs=1e-18)
    assert energy["link:phy"] == pytest.approx(512e-12, abs=1e-18)
    assert energy["link:internal"] == pytest.approx(96e-12, abs=1e-18)


def test_mixed_directions_round_separately_and_phy_reads_keep_host_fraction():
    hw = _ddr5_hw(receiver_share=0.25)
    payload = Tensor("cache", "kv_cache", 64, "bf16")
    op = Op("update", "vector", "decode", 6.0, "bf16", (Access(payload, 12, 16),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={payload.name: "dram"})
    term = report.ops[0].terms_s
    energy = report.energy_by_component
    assert term["link:phy"] == pytest.approx(128e-9)
    assert term["link:internal"] == pytest.approx(28e-9)
    assert energy["memory:dram"] == pytest.approx(1024e-12, abs=1e-18)
    assert energy["link:phy"] == pytest.approx(640e-12, abs=1e-18)
    assert energy["link:internal"] == pytest.approx(224e-12, abs=1e-18)
    timing = report.dram_timing["dram"]
    assert (timing["wire_read_bytes"], timing["wire_write_bytes"]) == (64, 64)
    assert timing["charged_service_s"] == pytest.approx(
        timing["rated_service_s"] + sum(timing["loss_seconds"].values()))


def test_fused_reads_share_the_same_burst_group_in_time_and_energy():
    hw = _ddr5_hw()
    source = Tensor("source", "activation", 64, "bf16")
    ops = [
        Op(name, "vector", "decode", 6.0, "bf16", (Access(source, 12),),
           fusion_group="layer.attention", vector_ops={"add": 6})
        for name in ("first", "second")
    ]
    report = evaluate(hw, wl_of(ops), pin={source.name: "dram"})
    assert len(report.ops) == 1
    assert report.ops[0].terms_s["link:phy"] == pytest.approx(64e-9)
    assert report.energy_by_component["memory:dram"] == pytest.approx(512e-12, abs=1e-18)


def test_gather_uses_one_physical_burst_and_only_useful_internal_bytes():
    hw = _ddr5_hw()
    table = Tensor("table", "embedding_table", 4096, "int8")
    op = Op("gather", "gather", "decode", 0.0, "int8", (Access(table, 16),),
            gather_rows=1, gather_row_bytes=16)
    report = evaluate(hw, wl_of([op]), pin={table.name: "dram"})
    assert report.ops[0].terms_s["link:phy"] == pytest.approx(64e-9)
    assert report.ops[0].terms_s["link:internal"] == pytest.approx(16e-9)
    assert report.energy_by_component["memory:dram"] == pytest.approx(512e-12, abs=1e-18)
    assert report.energy_by_component["link:internal"] == pytest.approx(128e-12, abs=1e-18)


@pytest.mark.parametrize("activation_spacing_ns", [None, 70])
def test_resident_copies_keep_independent_bursts_at_the_busiest_rank(activation_spacing_ns):
    hw = _ddr5_hw(timing_overrides={"tRRD_S": activation_spacing_ns} if activation_spacing_ns else None)
    payload = Tensor("buffer", "activation", 64, "bf16")
    op = Op("produce", "vector", "decode", 6.0, "bf16", (Access(payload, write_bytes=12),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={payload.name: "dram"}, include_latency=False)
    leg = price_resident_copy(hw, report, [BufferCopy(payload.name, 12, 2, 2)], writes=False, label="handoff")
    # Each cold copy pays its own ACT or row cycle, derated for all-bank refresh.
    ns = activation_spacing_ns or 60
    assert leg.seconds == pytest.approx(2 * max(64, ns / (1 - 400 / 3900)) * 1e-9)
    assert leg.energy_j == pytest.approx(2 * (512 + 512 + 96) * 1e-12, abs=1e-18)
    assert leg.wire_bytes == 24


@pytest.mark.parametrize("controller_rate_gb_s", [1, 0.5])
@pytest.mark.parametrize("production,cwl_ns", [(False, 15), (True, 50 * 0.3125)])
def test_kv_endpoint_charges_physical_dq_and_useful_controller_bytes(controller_rate_gb_s, production, cwl_ns):
    hw = _ddr5_hw(production=production)
    hw = replace(hw, links={**hw.links, "phy": replace(hw.links["phy"], lane_rate_gbps=0.5),
                            "internal": replace(hw.links["internal"], lane_rate_gbps=controller_rate_gb_s)})
    cache = Tensor("cache", "kv_cache", 64, "bf16")
    op = Op("append", "vector", "decode", 6.0, "bf16", (Access(cache, write_bytes=12),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={cache.name: "dram"})
    stage = SimpleNamespace(name="cache", scenario=SimpleNamespace(parallelism=SimpleNamespace(tp=1, dp=1)))
    completions = []
    seconds, energy_j = _kv_endpoint(hw, stage, report, {cache.name: 12}, writes=True, completions=completions)

    # DDR5-6400B uses 50 CK for CWL. The synthetic fixture uses 48 CK.
    # The DQ leg serializes one complete 64-byte burst.
    cwl_s = cwl_ns * 1e-9
    controller_s = 12 / (controller_rate_gb_s * 1e9)
    dq_s = 64 / 0.5e9
    start_s = max(cwl_s, controller_s)
    assert seconds == pytest.approx(start_s + dq_s, abs=1e-15)
    timing, = completions
    assert timing["status"] == "incomplete"
    assert "memory.dram.initial_row_state" in timing["missing"]
    assert timing["added_kernel_s"] == pytest.approx(start_s, abs=1e-15)

    service = evaluate(hw, wl_of([op]), pin={cache.name: "dram"}, include_latency=False)
    service_seconds, service_energy_j = _kv_endpoint(hw, stage, service, {cache.name: 12}, writes=True)
    assert service_seconds == pytest.approx(dq_s, abs=1e-15)
    assert energy_j == pytest.approx((512 + 512 + 96) * 1e-12, abs=1e-18)
    assert service_energy_j == pytest.approx(energy_j, abs=1e-18)


@pytest.mark.parametrize("tech,pins,rated,instances,chunk", [
    ("hbm2e", 1024, 1935e9, 5, 32 * 160 * 4096),
    ("gddr6", 32, 448e9, 8, 32 * 16 * 4096),
])
@pytest.mark.parametrize("reads,writes", [(2, 0), (0, 4), (2, 4)])
def test_aligned_bf16_directions_keep_the_existing_timing_equation(tech, pins, rated, instances, chunk, reads, writes):
    payload = DirectionBytes(reads * chunk, writes * chunk)
    level = replace(_ddr5_hw().memory[-1], technology=tech, bandwidth_bytes_per_s=rated,
                    dram_timing=derive_dram_timing(tech, rated, io_bits=pins, instances=instances))
    estimate = dram_bandwidth(level, stream_traffic=payload)
    # With both directions burst-aligned across all occupied pseudochannels,
    # aggregate and independent burst rounding agree exactly. Command and
    # bank timing still uses the original normalized direction mix.
    assert estimate["payload_fraction"] == 1
    assert estimate["dq_read_fraction"] == estimate["read_fraction"] == payload.read_bytes / payload.bytes
    assert estimate["wire_read_bytes"] == payload.read_bytes
    assert estimate["wire_write_bytes"] == payload.write_bytes
    hw = _ddr5_hw()
    hw = replace(hw, memory=[*hw.memory[:-1], level])
    times = transfer_times(hw, {"dram": {"bf16": LevelTraffic(*payload)}}, 1.0)
    assert times["memory:dram"] == pytest.approx(payload.bytes / estimate["wire_effective_bytes_per_s"])
    assert times["link:phy"] == times["link:internal"] == pytest.approx(payload.bytes * 1e-9)


def test_distinct_allocations_round_to_separate_bursts():
    hw = _ddr5_hw()
    tensors = [Tensor(name, "activation", 64, "bf16") for name in ("left", "right")]
    op = Op("read", "vector", "decode", 12.0, "bf16", tuple(Access(t, 12) for t in tensors),
            vector_ops={"add": 12})
    report = evaluate(hw, wl_of([op]), pin={t.name: "dram" for t in tensors})
    assert report.ops[0].terms_s["link:phy"] == pytest.approx(128e-9)
    assert report.ops[0].terms_s["link:internal"] == pytest.approx(24e-9)
    assert report.energy_by_component["memory:dram"] == pytest.approx(1024e-12, abs=1e-18)
    assert report.dram_timing["dram"]["wire_read_bytes"] == 128


def test_runtime_and_resident_copy_charge_the_same_channel_row_energy():
    hw = _ddr5_hw()
    level = replace(hw.memory[-1], channel_interleave_bytes=256, activation_page_bytes=512,
                    activation_energy_pj_per_page=100,
                    dram_timing=derive_dram_timing("ddr5", 25.6e9, io_bits=64))
    hw = replace(hw, memory=[*hw.memory[:-1], level])
    tensor = Tensor("buffer", "activation", 1024, "bf16")
    op = Op("read", "vector", "decode", 128.0, "bf16", (Access(tensor, 257),),
            vector_ops={"add": 128})
    report = evaluate(hw, wl_of([op]), pin={tensor.name: "dram"})
    memory_pj = 320 * 8 + 2 * 100
    assert report.energy_by_component["memory:dram"] == pytest.approx(memory_pj * 1e-12, abs=1e-18)
    leg = price_resident_copy(hw, report, [BufferCopy(tensor.name, 257, 1, 1)], writes=False, label="handoff")
    assert leg.energy_j == pytest.approx((memory_pj + (320 + 257) * 8) * 1e-12, abs=1e-18)

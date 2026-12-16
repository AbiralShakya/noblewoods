"""Independent endpoint reservation and copy accounting checks."""

from copy import deepcopy
from dataclasses import replace
from math import ceil
from types import SimpleNamespace

import pytest

from noblewoods.clock_domains import ASYNC_FIFO
from noblewoods.evaluate import ResidencyRecord, with_staging
from noblewoods.mappers.base import LevelTraffic
from noblewoods.run import load_hw
from noblewoods.serving_transport import BufferCopy, compile_transport_routes, price_resident_copy
from noblewoods.spec import HardwareSpec, LinkModel, MemoryLevel
from silicon.tech import load_tech


def test_wire_power_replaces_the_reserve_for_its_shared_channel():
    from noblewoods.serving_transport import TransportPower

    power = TransportPower(limit_w=10, scope="step", adapter_idle_w=1,
                           concurrent_wire_w={"road": 3, "other": 2})
    assert power.reserve_w == 6
    assert power.check(4, 1, 3, "road", wire="road") is None
    assert power.check(4, 1, 4, "road", wire="road") is not None


def test_adapter_has_its_own_finite_45nm_track_and_cell_envelopes():
    hw = load_hw("fabric_hbm")
    ports = {"first": {"bandwidth_bytes_per_s": 80e9, "route_length_mm": 5},
             "second": {"bandwidth_bytes_per_s": 80e9, "route_length_mm": 20}}
    routes = compile_transport_routes(hw, "decode", ports)
    a, b = routes["first"], routes["second"]
    assert a.layer == b.layer == "M7"
    assert a.track_area_mm2 + b.track_area_mm2 <= a.track_budget_mm2
    assert a.corridor_width_mm + b.corridor_width_mm <= a.corridor_budget_mm
    assert a.area_mm2 + b.area_mm2 <= a.available_cell_area_mm2
    messages = (1024,) * 4
    pitch_mm = load_tech("45nm").layer("M7").pitch_um / 1000
    incoming = []
    for route in (a, b):
        lane_rate = route.lane_rate_gbps * 1e9 / 8
        assert route.lane_count == ceil(80e9 / lane_rate)
        assert route.bandwidth_bytes_per_s == pytest.approx(route.lane_count * lane_rate)
        assert route.corridor_width_mm == pytest.approx(route.lane_count * pitch_mm)
        assert route.track_area_mm2 == pytest.approx(route.lane_count * pitch_mm * route.route_length_mm)
        crossing, = route.handoffs
        assert crossing.style == ASYNC_FIFO and crossing.send_pj > 0
        assert route.idle_w > crossing.idle_clock_w + crossing.leakage_w > 0
        leg = route.cost(sum(messages), len(messages), message_sizes=messages)
        assert leg.wire_bytes == 4096
        words = ceil(1024 / crossing.word_bytes)
        groups = ceil(words / crossing.parallel_words)
        slow_hz = min(crossing.source_ghz, crossing.destination_ghz) * 1e9
        # The wire and FIFO stream concurrently. Every message pays its own
        # propagation delay and fill (synchronization, read edge and mean phase).
        stream = max(1024 / route.bandwidth_bytes_per_s, groups / (slow_hz * crossing.saturation_fraction))
        fill = (crossing.sync_stages + 1.5) / (crossing.destination_ghz * 1e9)
        assert leg.seconds == pytest.approx(4 * (stream + route.latency_s + fill), rel=1e-9, abs=0)
        visit, = leg.clock_visits
        # A gated lane clock runs once per carried word.
        assert visit.words == 4 * words
        assert visit.dynamic_j_per_call == pytest.approx(crossing.word_energy_j(4 * words), rel=1e-12)
        wire_j = 4096 * 8 * route.energy_pj_per_bit * 1e-12
        assert leg.energy_j == pytest.approx(wire_j + visit.dynamic_j_per_call, rel=1e-9, abs=0)
        incoming.append(leg)
    sent, longer = incoming
    assert longer.seconds > sent.seconds and longer.energy_j > sent.energy_j


def test_adapter_bundle_refuses_shared_corridor_reuse():
    hw = load_hw("fabric_hbm")
    port = {"bandwidth_bytes_per_s": 500e9}
    assert compile_transport_routes(hw, "decode", {"first": port})
    with pytest.raises(ValueError, match="adapters first, second.*corridor width.*available"):
        compile_transport_routes(hw, "decode", {"first": port, "second": port})


def test_adapter_refuses_insufficient_cell_area_or_unplaced_geometry():
    hw = load_hw("fabric_edge")
    meta = deepcopy(hw.meta)
    die = meta["fabric"]["dies"][0]
    die["placement_budget"]["die_used_mm2"] = die["area_mm2"]
    with pytest.raises(ValueError, match="endpoint cell area"):
        compile_transport_routes(replace(hw, meta=meta), "decode", {"link": {"bandwidth_bytes_per_s": 80e9}})
    with pytest.raises(ValueError, match="die diagonal"):
        compile_transport_routes(hw, "decode", {"link": {"bandwidth_bytes_per_s": 80e9, "route_length_mm": 200}})


def _hardware():
    level = MemoryLevel("sram", capacity_bytes=1024, bandwidth_bytes_per_s=10000, energy_pj_per_bit=2,
                        write_energy_pj_per_bit=3, latency_ns=10, stream_efficiency=0.5, link="bank_wire")
    link = LinkModel("bank_wire", kind="wire_2d", energy_pj_per_bit=1, latency_ns=5,
                     lanes=1, lane_rate_gbps=0.001, wires_per_bit=1)
    return HardwareSpec(name="endpoint_fixture", compute=[], memory=[level], links={"bank_wire": link})


def _report(transient=False):
    return SimpleNamespace(residency=[ResidencyRecord("buf.exchange", "activation", "int8", 256,
                                                      "sram", 0.0, "declared", is_transient=transient)],
                           options={"include_latency": True})


def test_resident_payload_prices_each_read_and_write_at_its_actual_tier():
    hw, report = _hardware(), _report()
    extent, copies, busiest_rank = 64, 4, 2
    payload = [BufferCopy("buf.exchange", extent, copies, busiest_rank)]
    read = price_resident_copy(hw, report, payload, writes=False, label="producer")
    write = price_resident_copy(hw, report, payload, writes=True, label="consumer")
    assert read.wire_bytes == write.wire_bytes == 256
    # The busiest rank moves 128 B at the derated 5000 B/s. The 10 ns sram read
    # latency and the 5 ns bank wire precede that stream. The write latency is
    # unstated, so only the wire precedes the write stream.
    assert read.seconds == pytest.approx(128 / 5000 + 15e-9, abs=1e-12)
    assert write.seconds == pytest.approx(128 / 5000 + 5e-9, abs=1e-12)
    assert read.memory_completion["status"] == write.memory_completion["status"] == "incomplete"
    assert "memory.sram.write_latency_ns" in write.memory_completion["missing"]
    assert read.energy_j == pytest.approx(256 * 8 * (2 + 1) * 1e-12)
    assert write.energy_j == pytest.approx(256 * 8 * (3 + 1) * 1e-12)


def test_resident_copy_prices_the_endpoint_memory_clock():
    hw, report = _hardware(), _report()
    transfers = [BufferCopy("buf.exchange", 64, 4, 2)]
    report.throttle_factor = 0.5
    report._off_core_clock_factor = 1.0
    fixed = price_resident_copy(hw, report, transfers, writes=False, label="producer")
    report._off_core_clock_factor = None
    shared = price_resident_copy(hw, report, transfers, writes=False, label="producer")
    assert fixed.seconds == pytest.approx(128 / 5000 + 15e-9, abs=1e-12)
    # The SRAM service and its 10 ns access track the clock. Wire propagation stays at 5 ns.
    assert shared.seconds == pytest.approx((128 / 5000 + 10e-9) / 0.5 + 5e-9, abs=1e-12)
    assert shared.energy_j == fixed.energy_j == pytest.approx(256 * 8 * 3e-12)


def test_resident_copy_refuses_unmaterialized_or_oversized_payloads():
    hw = _hardware()
    with pytest.raises(ValueError, match="no materialized tier residence"):
        price_resident_copy(hw, _report(transient=True), [BufferCopy("buf.exchange", 64, 2, 1)],
                            writes=False, label="producer")
    with pytest.raises(ValueError, match="only 256 B materialized"):
        price_resident_copy(hw, _report(), [BufferCopy("buf.exchange", 257, 2, 1)],
                            writes=False, label="producer")
    with pytest.raises(ValueError, match="only 256 B reserved"):
        price_resident_copy(hw, _report(), [BufferCopy("buf.exchange", 256, 2, 2)],
                            writes=True, label="consumer")


def test_resident_copy_charges_both_legs_of_existing_staging_path():
    hw = _hardware()
    far = MemoryLevel("bulk", capacity_bytes=4096, bandwidth_bytes_per_s=20000, energy_pj_per_bit=4,
                      write_energy_pj_per_bit=5, latency_ns=15, stream_efficiency=1.0,
                      staged_through=("sram",), staging_buffer_bytes={"sram": 64})
    hw = replace(hw, memory=[*hw.memory, far])
    report = SimpleNamespace(residency=[ResidencyRecord("buf.exchange", "activation", "int8", 256,
                                                       "bulk", 0.0, "declared")],
                             options={"include_latency": True})
    result = price_resident_copy(hw, report, [BufferCopy("buf.exchange", 64, 2, 1)],
                                 writes=False, label="source")
    assert result.wire_bytes == 128
    # One bulk read plus a paired SRAM write and read. Both SRAM visits cross the bank wire.
    assert result.energy_j == pytest.approx(128 * 8 * (4 + 3 + 2 + 2 * 1) * 1e-12)
    assert result.seconds == pytest.approx(2 * 64 / 5000, abs=1e-12)
    assert "memory.bulk.staged_through.sram.route" in result.memory_completion["missing"]


def test_staging_keeps_a_resident_tensor_with_a_colliding_label():
    hw = _hardware()
    far = MemoryLevel("bulk", capacity_bytes=4096, bandwidth_bytes_per_s=20000, energy_pj_per_bit=4,
                      staged_through=("sram",), staging_buffer_bytes={"sram": 64})
    hw = replace(hw, memory=[*hw.memory, far])
    traffic = {"bulk": {"key": LevelTraffic(read_bytes=64)},
               "sram": {"key@bulk": LevelTraffic(write_bytes=8)}}
    result = with_staging(hw, traffic)["sram"]
    assert result["key@bulk"] == LevelTraffic(write_bytes=8)
    copy, = [entry for entry in result.values() if entry.staged]
    assert copy.staging_source == ("key", "bulk")
    assert (copy.read_bytes, copy.write_bytes) == (64, 64)


def test_timed_transfer_keeps_controller_latency_across_copies():
    hw = load_hw("fabric_hbm")
    tier = next(m for m in hw.memory if m.name == "hbm")
    controller = dict(tier.controller_pipeline)
    extent, copies = 8192, 8
    report = SimpleNamespace(residency=[ResidencyRecord("buf.exchange", "activation", "int8", extent * copies,
                                                       "hbm", 0.0, "declared")],
                             options={"include_latency": True})

    def leg(response_cycles):
        changed = replace(hw, memory=[replace(m, controller_pipeline={**controller, "response_cycles": response_cycles})
                                      if m.name == "hbm" else m for m in hw.memory])
        return price_resident_copy(changed, report, [BufferCopy("buf.exchange", extent, copies, copies)],
                                   writes=False, label="source")

    base, later = leg(controller["response_cycles"]), leg(controller["response_cycles"] + 40)
    # Every copy's page boundaries set the charged service, and the response
    # pipeline still follows the last data of the busiest rank.
    assert later.seconds - base.seconds == pytest.approx(40 * 1e-9 / controller["clock_ghz"], rel=1e-6)

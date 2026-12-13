"""Causal path constraints and missing-timing diagnostics."""

from dataclasses import replace
import json
from math import ceil, ulp
from pathlib import Path

import pytest
import yaml

from model_fixtures import COMPACT_DECODER, full_workload
from noblewoods.cli import main
from noblewoods.evaluate import with_staging
from noblewoods.mappers.base import LevelTraffic, link_path, transfer_times
from noblewoods.memory_completion import completion, endpoint_completion, memory_paths
from noblewoods.run import load_hw


def _tier(hw, name, **fields):
    return replace(hw, memory=[replace(tier, **fields) if tier.name == name else tier for tier in hw.memory])


def _event(hw, access, **kwargs):
    seconds, events = completion(memory_paths(hw, access), details=True, **kwargs)
    return seconds, events[0]


def test_closed_read_and_write_use_directional_commands_and_existing_service():
    hw = load_hw("fabric_hbm")
    tier = next(m for m in hw.memory if m.name == "hbm")
    hw = _tier(hw, "hbm", link=None, request_path=(), controller_pipeline={
        "clock_ghz": .5, "request_cycles": 2, "response_cycles": 1, "source": "Controller stage specification.",
    })
    burst = tier.dram_timing["organization"]["burst_bytes"]
    read = {"hbm": {"operand": LevelTraffic(read_bytes=burst)}}
    write = {"hbm": {"result": LevelTraffic(write_bytes=burst)}}
    rt, rd = _event(hw, read)
    wt, wr = _event(hw, write)
    timing = tier.dram_timing["timings_ns"]
    hit_t, hit = _event(_tier(hw, "hbm", initial_row_state="hit"), read)
    _, conflict = _event(_tier(hw, "hbm", initial_row_state="conflict"), read)
    assert (rd["first_beat_s"] - hit["first_beat_s"]) * 1e9 == pytest.approx(timing["tRCD_read"])
    assert (conflict["first_beat_s"] - rd["first_beat_s"]) * 1e9 == pytest.approx(timing["tRP"])
    assert rt >= hit_t
    assert (rd["first_beat_s"] - wr["first_beat_s"]) * 1e9 == pytest.approx(
        timing["tRCD_read"] + timing["tCL"] + 2 - timing["tRCD_write"] - timing["tCWL"])
    service = transfer_times(hw, read, 1.0)
    # One burst drains no faster than its charged device service, less the
    # final row cycle that bank pacing can leave after the data departs.
    core = next(stage for stage in memory_paths(hw, read)[0].stages if stage.name == "hbm read data")
    assert core.service_overlap_s == pytest.approx(tier.dram_timing["timings_ns"]["tRC"] * 1e-9)
    assert core.stream_s == pytest.approx(max(core.beat_s, service["memory:hbm"] - core.service_overlap_s),
                                          abs=1e-18)
    assert rt - rd["first_beat_s"] == pytest.approx(core.stream_s - core.beat_s, abs=1e-15)
    assert endpoint_completion(memory_paths(hw, read), service, enabled=True)[0] == pytest.approx(
        max(service["memory:hbm"], rt), abs=1e-15)
    assert wt >= wr["first_beat_s"]


def test_link_and_declared_controller_latency_change_the_critical_path():
    hw = load_hw("fabric_hbm")
    tier = next(m for m in hw.memory if m.name == "hbm")
    path = link_path(tier)
    hw = _tier(hw, "hbm", request_path=tuple(reversed(path)), controller_pipeline={
        "clock_ghz": .5, "request_cycles": 2, "response_cycles": 1, "request_bytes": 8,
        "source": "Controller stage specification.",
    })
    access = {"hbm": {"operand": LevelTraffic(read_bytes=32)}}
    first_hop = path[0]
    hw = replace(hw, links={**hw.links, first_hop: replace(hw.links[first_hop], timing_unknown=())})
    raw, event = _event(hw, access)
    assert event["status"] == "incomplete"
    assert set(event["unknown_stages"]) == {"memory.hbm.device_array_timing"}
    stretched = replace(hw, links={**hw.links, first_hop: replace(
        hw.links[first_hop], latency_ns=hw.links[first_hop].latency_ns + 12,
        request_latency_ns=hw.links[first_hop].request_latency_ns + 12)})
    moved, moved_event = _event(stretched, access)
    assert moved > raw
    assert moved - raw == pytest.approx(24e-9, abs=1e-15)
    assert moved_event["first_beat_s"] - event["first_beat_s"] == pytest.approx(24e-9, abs=1e-15)
    assert transfer_times(hw, access, 1.0) == transfer_times(stretched, access, 1.0)
    slow, _ = _event(hw, access, memory=.5)
    assert slow > raw


def test_staging_orders_write_before_read_and_keeps_the_port_service():
    hw = load_hw("fabric_hbm")
    hw = _tier(hw, "hbm", staged_through=("sram",), staging_buffer_bytes={"sram": 8192})
    hw = _tier(hw, "sram", write_latency_ns=3)
    acc = with_staging(hw, {"hbm": {"operand": LevelTraffic(read_bytes=8192)}})
    traffic = next(iter(acc["sram"].values()))
    assert traffic.read_bytes == traffic.write_bytes == 8192
    _, read = _event(hw, acc)
    names = [row["component"] for row in read["stages"]]
    assert names.index("sram write data") < names.index("sram read data")
    assert names.index("hbm read data") < names.index("sram write data")
    delayed = _tier(hw, "sram", write_latency_ns=300)
    original, _ = _event(hw, acc)
    updated, _ = _event(delayed, acc)
    assert updated > original
    assert transfer_times(delayed, acc, 1.0) == transfer_times(hw, acc, 1.0)


def test_design_defaults_to_completion_and_reports_unknown_paths(tmp_path, capsys, full_workload):
    from noblewoods.design import evaluate_config

    model = Path(__file__).resolve().parents[1] / "examples/models/Llama-3.2-1B.config.json"
    design = {
        "hardware": "fabric_hbm",
        "workload": {"model": str(model if full_workload else COMPACT_DECODER),
                     "phase": "decode", "context": 16, "batch": 1},
        "options": {"exclude_terms": ["thermal"]},
    }
    config = tmp_path / "design.yaml"
    output = tmp_path / "result.json"
    config.write_text(yaml.safe_dump(design))
    assert main(["design", str(config), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    result = json.loads(output.read_text())
    api = json.loads(json.dumps(evaluate_config(config)))
    assert result["results"] == api["results"]
    assert result["constraints"]["memory_completion"] == api["constraints"]["memory_completion"]
    event = result["constraints"]["memory_completion"]
    assert event["status"] == "incomplete"
    assert "Memory completion incomplete" in console
    assert event["added_kernel_s"] > 0
    assert "links.hbm_attachment.analog_phy_endpoint" in event["missing"]
    assert "memory.hbm.controller_pipeline" not in event["missing"]
    assert all(key in console for key in event["missing"])
    assert event["mapped_boundary_kernels"] > 0
    assert f"Native wave boundaries for {event['mapped_boundary_kernels']} kernels" in console
    design["options"]["include_latency"] = False
    config.write_text(yaml.safe_dump(design))
    assert main(["design", str(config), "--json-out", str(output)]) == 0
    without = json.loads(output.read_text())
    assert without["constraints"]["memory_completion"]["status"] == "disabled"
    assert result["results"]["step_time_s"] > without["results"]["step_time_s"]
    assert result["constraints"]["bytes_moved_by_tier"] == without["constraints"]["bytes_moved_by_tier"]


def test_mapped_wave_positions_keep_late_operands_out_of_entry():
    from noblewoods.mapped_timing import boundary_timing, compile_boundaries
    from noblewoods.mappers.base import Panel, TilePlan
    from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

    unit = ComputeUnit("array", "systolic", 2, 1, (2, 2), {"bf16": 1})
    ports = [MemoryLevel(name, 4096, 8e9, 1, access_granularity_bytes=8,
                         latency_ns=delay, write_latency_ns=delay)
             for name, delay in (("first", 4), ("late", 100), ("output", 20))]
    hw = HardwareSpec("independent operands", [unit], ports)
    boundary = {
        0: {"first": {"A": LevelTraffic(read_bytes=8)}},
        1: {"late": {"V": LevelTraffic(read_bytes=8)},
            "output": {"Y": LevelTraffic(write_bytes=8)}},
    }
    panel = Panel(2, 2, 999_999, 4, 0, {}, boundary_by_member=boundary, entry_roles=("A",), issued_macs=8)
    plan = TilePlan({}, {}, {}, (), (), {}, 2, 500_000, 0, 0, 0, panels=(panel,))
    phases = compile_boundaries(hw, unit, plan, "bf16", lambda access: access)
    _, (row,) = boundary_timing(phases, logic=1, memory=1, details=True)
    assert row["waves"] == 500_000
    assert row["first_wave_input_ready_not_before_s"] == pytest.approx(4e-9)
    first, late = row["first_wave_reads"]
    assert first["entry"] and first["active_banks"] == 2
    assert late["role"] == "V" and not late["entry"]
    assert row["last_wave_writes"][0]["active_banks"] == 1
    assert row["last_output_beat_not_before_s"] > row["terminal_compute_release_not_before_s"]


def test_sharded_worker_commits_all_logit_beats_before_readback():
    from noblewoods.mapped_timing import (DependencyPhase, MaterializedBarrier, OperandPath, WaveBoundary,
                                         boundary_timing)
    from noblewoods.memory_completion import BeatStage, MemoryPath

    def visit(member, role, direction, stream_ns):
        stage = BeatStage(f"{role} {direction}", 0, 1e-9, stream_ns * 1e-9)
        return OperandPath(member, role, MemoryPath("exchange", direction, (stage,), frozenset()))

    shard = visit(0, "Z", "write", 100)
    readback = visit(1, "Z", "read", 5)
    maximum = visit(1, "ShardMax", "write", 1)
    barrier = MaterializedBarrier((shard,), (readback,))
    worker_bank = WaveBoundary((), (maximum,), 1, barrier)
    worker = DependencyPhase((worker_bank,), (worker_bank,), 10e-9, 0, 1)
    coordinator_bank = WaveBoundary((), (), 1)
    coordinator = DependencyPhase((coordinator_bank,), (coordinator_bank,), 0, 0, 1)

    _, (first, second) = boundary_timing((worker, coordinator), logic=1, memory=1,
                                        memory_floors=(100e-9,), post_array_floors={(0, 0): 1e-9}, details=True)
    assert first["post_array_barriers"][0]["shard_write_complete_not_before_s"] == pytest.approx(110e-9)
    assert first["terminal_compute_release_not_before_s"] == pytest.approx(115e-9)
    assert first["last_output_beat_not_before_s"] == pytest.approx(116e-9)
    assert second["phase_start_not_before_s"] == pytest.approx(116e-9)

    fast = replace(worker_bank, array_s=3e-9)
    slow = replace(worker_bank, array_s=10e-9)
    parallel = replace(worker, last_wave=(fast, slow))
    _, (row,) = boundary_timing((parallel,), logic=1, memory=1, details=True)
    assert [barrier["shard_write_complete_not_before_s"] for barrier in row["post_array_barriers"]] == pytest.approx(
        [103e-9, 110e-9])
    assert row["last_output_beat_not_before_s"] == pytest.approx(116e-9)

    a = replace(visit(0, "A", "read", 1), entry=True)
    b = replace(a, role="B", path=replace(a.path, stages=(BeatStage("late operand", 99e-9, 1e-9, 1e-9),)))
    late = replace(slow, reads=(a, b), arithmetic_s=20e-9)
    delayed = replace(worker, first_wave=(late,), last_wave=(late,), arithmetic_s=20e-9)
    _, (first, second) = boundary_timing((delayed, coordinator), logic=1, memory=1,
                                        post_array_floors={(0, 0): 1e-9}, details=True)
    assert first["first_wave_input_ready_not_before_s"] == pytest.approx(100e-9)
    assert first["post_array_barriers"][0]["shard_write_complete_not_before_s"] == pytest.approx(220e-9)
    assert first["last_output_beat_not_before_s"] == pytest.approx(226e-9)
    assert second["phase_start_not_before_s"] == pytest.approx(226e-9)

    mixed = replace(delayed, first_wave=(fast, late), last_wave=(fast, late))
    _, (row,) = boundary_timing((mixed,), logic=1, memory=1,
                                post_array_floors={(0, 1): 1e-9}, details=True)
    assert [barrier["shard_write_complete_not_before_s"] for barrier in row["post_array_barriers"]] == pytest.approx(
        [103e-9, 220e-9])
    assert row["last_output_beat_not_before_s"] == pytest.approx(226e-9)


def test_output_tail_uses_data_beats_independently_of_release():
    from noblewoods.memory_completion import BeatStage, MemoryPath, path_tail, path_timing

    path = MemoryPath("output", "write", (
        BeatStage("request", 5e-9, 2e-9, 0, before_payload=True),
        BeatStage("device", 4e-9, 1e-9, 30e-9, command_can_precede_payload=True),
        BeatStage("response", 3e-9, 2e-9, 0),
    ), frozenset())
    assert path_tail(path) == pytest.approx(6e-9)
    assert path_tail(path) == path_timing(path, release_s=1e-6)[2]


def test_resident_vector_suffix_delays_output_without_materializing_a_shard():
    from noblewoods.mapped_timing import DependencyPhase, OperandPath, WaveBoundary, boundary_timing
    from noblewoods.memory_completion import BeatStage, MemoryPath

    write = MemoryPath("output", "write", (BeatStage("output SRAM", 0, 2e-9, 2e-9),), frozenset())
    bank = WaveBoundary((), (OperandPath(2, "O", write),), 1, array_s=10e-9,
                        post_array_member=1, post_array_ops={"div": 9})
    phase = DependencyPhase((bank,), (bank,), 10e-9, 0, 1)
    _, (row,) = boundary_timing((phase,), logic=1, memory=1, post_array_floors={(0, 0): 9e-9}, details=True)
    assert row["terminal_compute_release_not_before_s"] == pytest.approx(19e-9)
    assert row["last_output_beat_not_before_s"] == pytest.approx(21e-9)
    assert row["post_array_barriers"] == []
    assert row["post_array_vector_suffixes"][0]["start_not_before_s"] == pytest.approx(10e-9)


def test_reference_controller_phy_and_router_run_in_physical_path_order():
    hw = load_hw("fabric_hbm_hybrid_cache")
    access = {"hbm": {"operand": LevelTraffic(read_bytes=32)}}
    _, event = _event(hw, access)
    names = [stage["component"] for stage in event["stages"]]
    assert names.index("request logic_controller_to_bank") < names.index("request carrier_bond")
    assert names.index("request carrier_controller_to_bank") < names.index("hbm controller request")
    assert names.index("hbm controller request") < names.index("request hbm_attachment")
    assert names.index("return hbm_attachment") < names.index("hbm controller response")
    assert names.index("hbm controller response") < names.index("return carrier_controller_to_bank")
    assert "links.hbm_attachment.analog_phy_endpoint" in event["unknown_stages"]
    assert all(not name.endswith("hbm_attachment data") for name in names)


def test_declared_controller_pipeline_increases_causal_latency_without_changing_service():
    hw = load_hw("fabric_edge", patch={"clock_domains": {"mode": "shared"}})
    buffered = load_hw("fabric_edge", overrides={"timing_pipeline": "buffered"}, patch={"clock_domains": {"mode": "shared"}})
    access = {"lpddr": {"operand": LevelTraffic(read_bytes=32)}}
    _, short = _event(hw, access)
    _, long = _event(buffered, access)
    dram = next(tier for tier in hw.memory if tier.name == "lpddr")
    controller = dram.controller_pipeline
    ns = 2 / controller["clock_ghz"] + 1 / controller["clock_crossing"]["host_clock_ghz"]
    assert long["first_beat_s"] - short["first_beat_s"] == pytest.approx(ns * 1e-9, abs=1e-15)
    assert transfer_times(buffered, access, 1.0) == transfer_times(hw, access, 1.0)


def test_first_request_uses_a_registered_bank_stripe():
    hw = load_hw("fabric_edge")
    route = hw.links["logic_controller_to_bank"]
    _, event = _event(hw, {"lpddr": {"operand": LevelTraffic(read_bytes=32)}})
    first = next(s["first_beat_s"] for s in event["stages"]
                 if s["component"] == "request logic_controller_to_bank data")
    assert first >= 1e-9 / route.transfer_clock_ghz
    assert route.transfer_stripes > 1


def test_board_phy_charges_conditional_endpoint_budget_and_trace():
    from noblewoods.fabric import catalog

    medium = catalog()["attachments"]["scaleup_board"]
    hw = load_hw("fabric_hbm")
    buffered = load_hw("fabric_hbm", overrides={"timing_pipeline": "buffered"})
    compact_port, buffered_port = hw.links["fabric_between"], buffered.links["fabric_between"]
    nominal = medium["endpoint_budget"]["latency_ns"]
    velocity = medium["propagation_mm_per_ns"]
    assert compact_port.latency_ns == pytest.approx(nominal + medium["reference_route_mm"] / velocity)
    assert buffered_port.latency_ns == compact_port.latency_ns
    assert set(compact_port.timing_unknown) == {
        "phy_and_protocol_endpoint", "serdes_lane_rate", "serdes_channel_and_protocol",
    }
    length = 2 * medium["reference_route_mm"]
    longer = load_hw("fabric_hbm", patch={"system": {"between": {"length_mm": length}}})
    assert longer.links["fabric_between"].latency_ns == pytest.approx(nominal + length / velocity)
    with pytest.raises(ValueError, match="reach"):
        load_hw("fabric_hbm", patch={"system": {"between": {"length_mm": 1001}}})


def test_unsourced_sram_and_carrier_endpoints_are_incomplete_when_used():
    stacked = load_hw("fabric_hbm", overrides={
        "tiers.sram.attachment": "hybrid_sram", "tiers.sram.size": "2MiB",
    })
    access = {"sram": {"operand": LevelTraffic(read_bytes=32)}}
    _, local = _event(stacked, access)
    assert "links.sram_attachment.phy_endpoint" in local["unknown_stages"]

    derived = load_hw("fabric_hbm", overrides={
        "tiers.sram.attachment": "hybrid_sram_short", "tiers.sram.size": "2MiB",
    })
    assert derived.links["sram_attachment"].transfer_clock_ghz > 0
    _, local_derived = _event(derived, access)
    assert "links.sram_attachment.phy_clock_handoff" in local_derived["unknown_stages"]

    carrier = load_hw("fabric_hbm_hybrid_cache", overrides={"carrier_link.attachment": "hybrid_sram"})
    _, remote = _event(carrier, access)
    assert {"links.carrier_bond.phy_endpoint", "links.carrier_bond.carrier_link_clock_handoff"} <= set(
        remote["unknown_stages"])


def test_wafer_router_pipeline_is_charged_per_forwarding_hop():
    from collections import deque

    from noblewoods.wafer import WaferTraffic

    short = WaferTraffic(load_hw("fabric_wafer_sram"))
    long = WaferTraffic(load_hw("fabric_wafer_sram", overrides={"timing_pipeline": "buffered"}))
    pipeline, buffered_pipeline = short.link.router_pipeline, long.link.router_pipeline
    assert buffered_pipeline["clock_ghz"] == pipeline["clock_ghz"]
    cycle_s = 1e-9 / pipeline["clock_ghz"]
    # Forwarding depth from the first placed reticle to its farthest consumer
    # over the reticles that fit inside the usable wafer.
    nodes = list(short.nodes)
    active, origin = set(nodes), nodes[0]
    depth, ready = {origin: 0}, deque([origin])
    while ready:
        row, column = ready.popleft()
        for point in ((row, column - 1), (row, column + 1), (row - 1, column), (row + 1, column)):
            if point in active and point not in depth:
                depth[point] = depth[row, column] + 1
                ready.append(point)
    assert len(depth) == len(nodes)
    hops = max(depth.values())
    assert hops > 1
    flit = short.link.lanes / 8
    for payload in (flit, 4096):
        packet = ((origin, tuple(nodes), payload),)
        base, buffered = short._schedule_links(packet), long._schedule_links(packet)
        # One uncontended tree pays the router pipeline once per forwarding hop.
        assert buffered.seconds - base.seconds == pytest.approx(
            hops * (buffered_pipeline["cycles"] - pipeline["cycles"]) * cycle_s)
        assert short.energy(base) == long.energy(buffered)
    # A single flit: router pipeline plus one link capture cycle at each hop.
    one = short._schedule_links(((origin, tuple(nodes), flit),))
    assert one.seconds == pytest.approx(hops * (pipeline["cycles"] + 1) * cycle_s)
    base, buffered = short.multicast(4096), long.multicast(4096)
    assert buffered.seconds > base.seconds
    assert short.energy(base) == long.energy(buffered)


def test_bonded_device_array_budget_remains_visible():
    hw = load_hw("fabric_direct_dram")
    _, event = _event(hw, {"dram": {"operand": LevelTraffic(read_bytes=16)}})
    assert "memory.dram.device_array_timing" in event["unknown_stages"]


def test_dram_write_joins_command_and_dq_instead_of_adding_them():
    hw = load_hw("fabric_edge")
    access = {"lpddr": {"result": LevelTraffic(write_bytes=32)}}
    base, event = _event(hw, access)
    assert {stage["branch"] for stage in event["stages"]} == {"write command eligibility", "write command", "write data"}
    assert event["last_beat_s"] == pytest.approx(base)
    name = "lpddr_attachment"
    phy = hw.links[name]
    def with_write_latency(ns):
        return replace(hw, links={**hw.links, name: replace(phy, write_latency_ns=ns)})

    faster, _ = _event(with_write_latency(phy.write_latency_ns / 2), access)
    assert faster == pytest.approx(base, abs=1e-15)
    slower, _ = _event(with_write_latency(phy.write_latency_ns + 100), access)
    assert slower > base


def test_required_input_and_produced_output_gate_compute():
    from noblewoods.evaluate import _Kernel, _kernel_terms
    from noblewoods.spec import HardwareSpec, MemoryLevel

    def port(name, read, write):
        return MemoryLevel(name, 1024, 8e9, 0.0, access_granularity_bytes=8, stream_efficiency=1,
                           latency_ns=read, write_latency_ns=write)

    hw = HardwareSpec("ports", [], [port("fast", 3, 3), port("slow", 100, 100)])
    traffic = {"fast": {"x": LevelTraffic(read_bytes=8)},
               "slow": {"y": LevelTraffic(read_bytes=8), "z": LevelTraffic(write_bytes=8)}}
    kernel = _Kernel("sum", [], ("vector",), False, comp_cycles_s={"vector": 200e-9}, access=traffic,
                     memory_paths=memory_paths(hw, traffic))
    assert _kernel_terms(hw, kernel, 1.0, True)[0] == pytest.approx(400e-9, abs=1e-16)

    traffic = {"slow": traffic["slow"]}
    kernel = replace(kernel, comp_cycles_s={"vector": 20e-9}, access=traffic,
                     memory_paths=memory_paths(hw, traffic))
    assert _kernel_terms(hw, kernel, 1.0, False)[0] == pytest.approx(220e-9, abs=1e-16)
    traffic = {**traffic, "fast": {"x": LevelTraffic(read_bytes=80)}}
    kernel = replace(kernel, access=traffic, memory_paths=memory_paths(hw, traffic))
    # The extra home stream adds ten one-nanosecond beats and two ns of access startup.
    assert _kernel_terms(hw, kernel, 1.0, False)[0] == pytest.approx(232e-9, abs=1e-16)

    traffic = {"slow": {"y": LevelTraffic(read_bytes=8)}}
    fused = replace(kernel, fused=True, entry_read_tiers=frozenset({"slow"}),
                    comp_cycles_s={"vector": 200e-9}, access=traffic, memory_paths=memory_paths(hw, traffic))
    assert _kernel_terms(hw, fused, 1.0, True)[0] == pytest.approx(300e-9, abs=1e-16)

    # A reduction can finish producing its scalar only after its last input.
    traffic = {"fast": {"x": LevelTraffic(read_bytes=8000)}, "slow": {"z": LevelTraffic(write_bytes=8)}}
    reduction = replace(kernel, comp_cycles_s={"vector": 100e-9}, access=traffic,
                        memory_paths=memory_paths(hw, traffic))
    assert _kernel_terms(hw, reduction, 1.0, True)[0] == pytest.approx(1102e-9, abs=1e-16)


def test_concurrent_units_reserve_the_same_occupied_memory_port():
    from noblewoods.evaluate import _Kernel, _schedule
    from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

    hw = HardwareSpec("shared", [
        ComputeUnit(name="a", kind="vector", count=1, freq_ghz=1.0, concurrent_with=("b",)),
        ComputeUnit(name="b", kind="vector", count=1, freq_ghz=1.0, concurrent_with=("a",)),
    ], [MemoryLevel("sram", 1024, 1e9, 0.0)])
    kernels = [_Kernel(unit, [], (unit,), False) for unit in ("a", "b")]
    times = [{"memory:sram": 128e-9}] * len(kernels)
    elapsed, starts = _schedule(hw, kernels, [128e-9, 128e-9], True, resource_times=times)
    assert starts == pytest.approx([0, 128e-9], abs=1e-16)
    assert elapsed == pytest.approx(256e-9, abs=1e-16)
    # An output visit may occur at the end of the first kernel. Releasing
    # its shared port after the aggregate ten ns from issue is unsafe.
    times = [{"memory:sram": 10e-9}, {"memory:sram": 100e-9}]
    elapsed, starts = _schedule(hw, kernels, [110e-9, 100e-9], True, resource_times=times)
    assert starts == pytest.approx([0, 110e-9], abs=1e-16)
    assert elapsed == pytest.approx(210e-9, abs=1e-16)


def test_declared_controller_request_cycles_raise_read_window_requirement():
    from noblewoods.design import inspect_config

    hardware = {"extends": "fabric_hbm", "tiers": [{
        "name": "hbm", "controller_pipeline": {
            "clock_ghz": .5, "request_cycles": 500_000, "response_cycles": 1,
            "request_bytes": 8, "memory_side_links": 1,
            "source": "Controller queue stage specification.",
        },
    }]}
    with pytest.raises(ValueError, match="controller read windows"):
        inspect_config({"hardware": hardware})


@pytest.mark.parametrize("field", ["request_cycles", "response_cycles"])
def test_hbm_controller_stage_assertion_moves_first_read_edge(field):
    nominal = load_hw("fabric_hbm")
    tier = next(level for level in nominal.memory if level.name == "hbm")
    pipe = tier.controller_pipeline
    access = {"hbm": {"operand": LevelTraffic(read_bytes=tier.access_granularity_bytes)}}
    _, before = _event(nominal, access)
    revised = load_hw("fabric_hbm", patch={"asserted": {f"memory.hbm.controller_pipeline.{field}": {
        "value": pipe[field] + 1, "scope": "memory.hbm", "source": "A controller stage with one extra registered cycle."
    }}})
    _, after = _event(revised, access)
    assert (after["first_beat_s"] - before["first_beat_s"]) * 1e9 == pytest.approx(1 / pipe["clock_ghz"])


def test_last_beat_responds_to_channel_stripings_without_reserializing_dq():
    hw = load_hw("fabric_hbm")
    tier = next(m for m in hw.memory if m.name == "hbm")
    timing = {**tier.dram_timing, "timings_ns": {**tier.dram_timing["timings_ns"], "tCL": 150}}
    access = {"hbm": {"operand": LevelTraffic(read_bytes=192)}}
    narrow = _tier(hw, "hbm", dram_timing=timing, channel_interleave_bytes=32)
    wide = _tier(hw, "hbm", dram_timing=timing, channel_interleave_bytes=256)
    first, before = _event(narrow, access)
    last, after = _event(wide, access)
    assert before["first_beat_s"] == pytest.approx(after["first_beat_s"], abs=1e-16)
    from noblewoods.memory_completion import _device

    def train(hw_):
        tier_ = next(m for m in hw_.memory if m.name == "hbm")
        return _device(tier_, hw_, "read", 192, tier_.access_granularity_bytes, set(),
                       traffic=list(access["hbm"].values())).stream_s

    # Wider striping leaves five more bursts on the busiest channel. The
    # installed port serves one complete burst on each controller clock edge.
    assert train(wide) - train(narrow) == pytest.approx(
        5e-9 / tier.controller_pipeline["clock_ghz"], abs=1e-15,
    )

    def core(hw_):
        return next(stage for stage in memory_paths(hw_, access)[0].stages if stage.name == "hbm read data").stream_s

    device = lambda event: next(stage for stage in event["stages"] if stage["component"] == "hbm read data")
    assert device(after)["last_beat_s"] - device(before)["last_beat_s"] == pytest.approx(
        core(wide) - core(narrow), abs=1e-15)
    assert last > first
    assert all("hbm_attachment data" not in stage["component"] for stage in after["stages"])


def test_independent_gather_extents_rotate_across_channels_in_both_models():
    from noblewoods.dram_timing import busiest_direction_bursts, dram_bandwidth

    hw = _tier(load_hw("fabric_hbm"), "hbm", channel_interleave_bytes=256)
    tier = next(m for m in hw.memory if m.name == "hbm")
    traffic = [LevelTraffic(read_bytes=32, random=True, row_bytes=32) for _ in range(64)]
    service = dram_bandwidth(tier, "random", row_bytes=32, random_allocations=(32.0,) * len(traffic))
    assert service["active_pseudochannels"] == 64
    assert busiest_direction_bursts(tier, traffic, "read") == 1


def _gather_kernel(eff, latency_ns):
    import sys

    sys.path.insert(0, str(Path(__file__).parent / "golden"))
    from test_golden_gather import gather_hw, gather_wl

    from noblewoods.evaluate import evaluate

    hw = _tier(gather_hw(dram_random_eff=eff), "dram", latency_ns=latency_ns)
    return evaluate(hw, gather_wl(), mapper="ideal").ops[0]


@pytest.mark.parametrize("eff", [1.0, 0.5, 0.25])
def test_gather_latency_precedes_the_derated_row_stream(eff):
    # 1000 rows of 100 B in 64 B dram granules: 128,000 B at 1e11 * eff B/s. The
    # first 64 B granule arrives 100 ns after the request, the derated stream
    # then completes the rows, and the final 4 B output granule is written to
    # sram at 4e12 B/s.
    expected = (100e-9 - 64 / 1e11) + 128_000 / (1e11 * eff) + 4 / 4e12
    kernel = _gather_kernel(eff, 100.0)
    assert kernel.time_s == pytest.approx(expected, rel=1e-12)
    assert kernel.terms_s["memory:dram"] == pytest.approx(128_000 / (1e11 * eff), rel=1e-12)
    assert kernel.time_s > kernel.terms_s["memory:dram"]


def test_derated_tier_latency_and_efficiency_both_set_kernel_time():
    from test_evaluate_helpers import gemm, toy_hw, wl_of

    from noblewoods.evaluate import evaluate, set_path

    gemv = wl_of([gemm("gemv", 1, 4096, 4096)])
    weights = 4096 * 4096 * 2

    def kernel(latency_ns, eff):
        hw = set_path(set_path(toy_hw(), "memory.dram.stream_efficiency", eff), "memory.dram.latency_ns", latency_ns)
        return evaluate(hw, gemv).ops[0]

    base = kernel(100.0, 0.8)
    assert base.terms_s["memory_completion"] > 0
    # An access latency on a derated tier lengthens the kernel by exactly its change.
    assert kernel(200.0, 0.8).time_s - base.time_s == pytest.approx(100e-9, rel=1e-9)
    # Halving the efficiency doubles the derated weight stream.
    assert kernel(100.0, 0.4).time_s - base.time_s == pytest.approx(
        weights / (0.4 * 100e9) - weights / (0.8 * 100e9), rel=1e-9)


def test_memory_backend_derating_reaches_the_causal_stream():
    from noblewoods.backends import register_backend
    from test_evaluate_helpers import gemm, toy_hw, wl_of

    from noblewoods.evaluate import evaluate, set_path

    class Half:
        name, validation, model = "half_causal_test", "first-order-unvalidated", "50% of streaming bandwidth"

        def __init__(self, **_):
            pass

        def access_efficiency(self, level, pattern):
            return 0.5, level.energy_pj_per_bit

    register_backend("memory", "half_causal_test", Half)
    hw = set_path(toy_hw(), "memory.dram.latency_ns", 100.0)
    gemv = wl_of([gemm("gemv", 1, 4096, 4096)])
    plain = evaluate(hw, gemv, backends={"memory": "half_causal_test"}).ops[0]
    slower = evaluate(set_path(hw, "memory.dram.latency_ns", 300.0), gemv,
                      backends={"memory": "half_causal_test"}).ops[0]
    assert plain.time_s > plain.terms_s["memory:dram"] == pytest.approx(4096 * 4096 * 2 / 50e9)
    assert slower.time_s - plain.time_s == pytest.approx(200e-9, rel=1e-9)


def test_timed_dram_stream_keeps_its_path_latency():
    from noblewoods.ir import Access, Op, Tensor, Workload
    from noblewoods.evaluate import evaluate

    weights = Tensor("w", "weight", 64 * 2**20, "bf16")
    out = Tensor("y", "activation", 4096, "bf16", shared_across_batch=False)
    read = Op("stream", "vector", "decode", 0.0, "bf16", (Access(weights, weights.bytes), Access(out, 0.0, out.bytes)))
    wl = Workload("stream", "decode", 1, 1, 1, [read])
    hw = load_hw("fabric_hbm", patch={"clock_domains": {"mode": "shared"}})
    tier = next(m for m in hw.memory if m.name == "hbm")
    controller, record = dict(tier.controller_pipeline), tier.dram_timing
    timings = record["timings_ns"]
    clock = record["clock_ns"]
    capture_ns = 1 / controller["clock_ghz"]
    whole_cycles_ns = 4 * capture_ns

    def on_device_edge(ns):
        cycles = ns / clock
        return ceil(cycles - ulp(cycles)) * clock * 1e-9

    def kernel(**fields):
        return evaluate(_tier(hw, "hbm", **fields), wl, mapper="analytic",
                        placement=[{"class": "weight", "level": "hbm"}]).ops[0]

    def with_timing(**changes):
        return {**record, "timings_ns": {**timings, **changes}}

    base = kernel(initial_row_state="precharged")
    # The long weight stream is paced by the derated data bus, not by its first access.
    assert base.terms_s["memory:hbm"] > base.time_s * 0.9
    # Controller, activation, column and precharge latency each stay in front of the stream.
    later = kernel(initial_row_state="precharged",
                   controller_pipeline={**controller, "response_cycles": controller["response_cycles"] + 40})
    assert later.time_s - base.time_s == pytest.approx(40 * 1e-9 / controller["clock_ghz"], rel=1e-6)
    activation = kernel(initial_row_state="precharged",
                        dram_timing=with_timing(tRCD_read=timings["tRCD_read"] + whole_cycles_ns))
    initial_activation = on_device_edge(timings["tRCD_read"]) + controller["activate_framing_ns"] * 1e-9
    assert activation.time_s - base.time_s == pytest.approx(whole_cycles_ns * 1e-9)
    hit, conflict = kernel(initial_row_state="hit"), kernel(initial_row_state="conflict")
    assert base.time_s - hit.time_s == pytest.approx(initial_activation, abs=capture_ns * 1e-9)
    initial_precharge = on_device_edge(timings["tRP"])
    assert conflict.time_s - base.time_s == pytest.approx(initial_precharge, abs=capture_ns * 1e-9)
    precharge = kernel(initial_row_state="conflict", dram_timing=with_timing(tRP=timings["tRP"] + whole_cycles_ns))
    assert precharge.time_s - conflict.time_s == pytest.approx(whole_cycles_ns * 1e-9)


@pytest.mark.parametrize("row_state", ["hit", "precharged"])
def test_activation_paced_gather_keeps_the_last_row_activation(row_state):
    hw = _tier(load_hw("fabric_hbm"), "hbm", initial_row_state=row_state)
    tier = next(m for m in hw.memory if m.name == "hbm")
    timings = tier.dram_timing["timings_ns"]
    access = {"hbm": {f"row{i}": LevelTraffic(read_bytes=32, random=True, row_bytes=32) for i in range(4096)}}

    def last(**changes):
        record = {**tier.dram_timing, "timings_ns": {**timings, **changes}}
        return _event(_tier(hw, "hbm", dram_timing=record), access)[0]

    base = last()
    # Rows open throughout the gather, so the last one's activation and column
    # latency follow the activation cadence whatever the first row's state.
    added_ns = 4 / tier.controller_pipeline["clock_ghz"]
    assert last(tRCD_read=timings["tRCD_read"] + added_ns) - base == pytest.approx(added_ns * 1e-9)
    assert last(tCL=timings["tCL"] + added_ns) - base == pytest.approx(added_ns * 1e-9)
    assert base >= transfer_times(hw, access, 1.0)["memory:hbm"]

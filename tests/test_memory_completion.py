"""Causal path constraints and missing-timing diagnostics."""

from dataclasses import replace
from io import StringIO
import json
from math import ceil, inf, nextafter, ulp
from pathlib import Path

import pytest
import yaml

from model_fixtures import COMPACT_DECODER, compact_decode, full_workload
from vlsr.cli import _print_memory_completion, main
from vlsr.evaluate import with_staging
from vlsr.mappers.base import LevelTraffic, link_path, transfer_times
from vlsr.memory_completion import (completion, completion_sides, completion_summary, endpoint_completion,
                                          memory_paths, record_sides)
from vlsr.run import load_hw


def _tier(hw, name, **fields):
    return replace(hw, memory=[replace(tier, **fields) if tier.name == name else tier for tier in hw.memory])


def _event(hw, access, **kwargs):
    seconds, events = completion(memory_paths(hw, access), details=True, **kwargs)
    return seconds, events[0]


def test_scoped_memory_paths_reprice_traffic_hardware_and_clocks():
    from vlsr.backends.builtin import Fields
    from vlsr.memory_completion import _walk, charge_paths
    from vlsr.memory_pricing import memory_pricing_scope
    from vlsr.spec import HardwareSpec, MemoryLevel

    tier = MemoryLevel("sram", 4096, 8e9, 1, access_granularity_bytes=32,
                       stream_efficiency=1, latency_ns=10)
    hw = HardwareSpec("scoped routes", [], [tier], {})
    slower = _tier(hw, "sram", latency_ns=40)
    traffic = LevelTraffic(read_bytes=128)
    access = {"sram": {"tensor": traffic}}
    backend = Fields()
    expected = memory_paths(hw, access, backend)
    slower_paths = memory_paths(slower, access, backend)
    bigger_access = {"sram": {"tensor": LevelTraffic(read_bytes=256)}}
    slower_bigger_paths = memory_paths(slower, bigger_access, backend)
    with memory_pricing_scope():
        paths = memory_paths(hw, access, backend)
        assert paths == expected
        assert memory_paths(hw, access, backend) is paths
        assert slower_paths != paths
        assert memory_paths(slower, access, backend) == slower_paths
        hw.memory[0] = slower.memory[0]
        assert memory_paths(hw, access, backend) == slower_paths
        traffic.read_bytes = 256
        assert memory_paths(hw, access, backend) == slower_bigger_paths
        charged = {"memory:sram": 1e-6}
        first = charge_paths(paths, charged)
        assert charge_paths(paths, charged) is first
        charged["memory:sram"] *= 2
        assert charge_paths(paths, charged) != first
        stage = replace(first[0].stages[0], clock_domain="memory")
        path = replace(first[0], stages=(stage,))
        original = _walk(path, 1.0, 1.0, 0.0, False, None)
        original[3].append("unrelated")
        assert _walk(path, 1.0, 1.0, 0.0, False, None)[3] == []
        assert _walk(path, 1.0, 0.5, 0.0, False, None)[1] > original[1]


def test_route_snapshot_reprices_nested_controller_changes_between_batches():
    from vlsr.backends.builtin import Fields
    from vlsr.memory_pricing import memory_pricing_scope, memory_route_snapshot
    from vlsr.spec import HardwareSpec, LinkModel, MemoryLevel

    controller = {"clock_ghz": 1, "request_cycles": 1, "response_cycles": 1, "request_bytes": 8}
    tier = MemoryLevel("remote", 4096, 8e9, 1, link=("data",), request_path=("request",),
                       controller_pipeline=controller, access_granularity_bytes=32,
                       stream_efficiency=1, latency_ns=2, io_included=False)
    data = LinkModel("data", "noc", 1, lanes=8, lane_rate_gbps=8, wires_per_bit=1, latency_ns=1)
    request = replace(data, name="request")
    hw = HardwareSpec("snapshot route", [], [tier], {"data": data, "request": request},
                      meta={"closed_serial_routes": True})
    access = {"remote": {"operand": LevelTraffic(read_bytes=64)}}
    backend = Fields()
    expected = memory_paths(hw, access, backend)

    with memory_pricing_scope():
        with memory_route_snapshot(hw):
            first = memory_paths(hw, access, backend)
            assert first == expected
        with memory_route_snapshot(hw):
            assert memory_paths(hw, access, backend) is first

        controller["response_cycles"] = 41
        with memory_route_snapshot(hw):
            changed = memory_paths(hw, access, backend)
            assert changed != first
        assert changed == memory_paths(hw, access, backend)


def test_compiled_route_identity_validates_once_per_hardware_variant(monkeypatch):
    from vlsr import memory_pricing as pricing

    hw = load_hw("fabric_hbm")
    retimed = replace(hw, meta={**hw.meta, "dram_service_rate_multipliers": {"hbm": 0.5}})
    validate = pricing.configuration_token
    validated = []

    def count(cache, owner, *values, **kwargs):
        validated.append(owner)
        return validate(cache, owner, *values, **kwargs)

    monkeypatch.setattr(pricing, "configuration_token", count)
    with pricing.compiled_declaration_routes(True), pricing.memory_pricing_scope():
        memo = pricing.active_pricing.get()
        pricing.prepare_compiled_routes(hw)
        snapshot, identity = pricing.route_configuration(memo, hw)
        assert snapshot is not hw and identity is not None
        assert pricing.active_route_snapshot(hw) == (memo.transfers, snapshot, identity)
        assert pricing.route_configuration(memo, snapshot) == (snapshot, identity)
        assert pricing.route_configuration(memo, hw) == (snapshot, identity)
        assert pricing.route_configuration(memo, retimed)[1] is not identity
        assert validated == [hw, retimed]

        pricing.prepare_compiled_routes(hw, callbacks=True)
        assert pricing.active_route_snapshot(hw) is None
        assert pricing.route_configuration(memo, hw)[0] is hw
        assert not memo.compiled_levels


def test_registered_extensions_disable_compiled_routes(monkeypatch):
    from vlsr import backends, mappers
    from vlsr.mappers import base

    assert backends.native_registrations()
    assert mappers.native_registrations()
    with monkeypatch.context() as patch:
        patch.setitem(base._MAPPERS, "analytic", lambda **kwargs: None)
        assert not mappers.native_registrations()
    monkeypatch.setitem(backends._REG["memory"], "fields", lambda **kwargs: None)
    assert not backends.native_registrations()


def _mutable_priced_route():
    from vlsr.spec import HardwareSpec, LinkModel, MemoryLevel

    data = LinkModel("data", "noc", 1, lanes=8, lane_rate_gbps=8, wires_per_bit=1, latency_ns=1)
    tier = MemoryLevel("remote", 4096, 8e9, 1, link=("data",), request_path=("request",),
                       access_granularity_bytes=32, stream_efficiency=1, latency_ns=2, io_included=False)
    return HardwareSpec("mutable route", [], [tier], {"data": data, "request": replace(data, name="request")},
                        meta={"closed_serial_routes": True})


@pytest.mark.parametrize("extension", ["mapper", "backend"])
def test_late_registry_callback_reads_live_route(monkeypatch, extension):
    from vlsr import backends, memory_pricing as pricing
    from vlsr.backends.builtin import Fields
    from vlsr.mappers import base

    hw = _mutable_priced_route()
    access = {"remote": {"operand": LevelTraffic(read_bytes=64)}}
    missing = "links.data.latency_ns"

    def factory():
        hw.links["data"] = replace(hw.links["data"], latency_ns=None)
        return memory_paths(hw, access, Fields())

    with pricing.compiled_declaration_routes(True), pricing.memory_pricing_scope():
        assert pricing.active_route_snapshot(hw) is None
        pricing.prepare_compiled_routes(hw)
        assert pricing.active_route_snapshot(hw) is not None
        assert all(missing not in path.missing for path in memory_paths(hw, access, Fields()))
        if extension == "mapper":
            monkeypatch.setitem(base._MAPPERS, "analytic", factory)
            paths = base.make_mapper("analytic")
        else:
            monkeypatch.setitem(backends._REG["memory"], "fields", factory)
            paths = backends.make_backend("memory", "fields")
        assert any(missing in path.missing for path in paths)
        pricing.prepare_compiled_routes(hw)
        assert pricing.active_route_snapshot(hw) is None


def test_external_product_retain_callback_keeps_live_route(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vlsr import design, memory_pricing as pricing
    from vlsr.backends.builtin import Fields
    from vlsr.fixed_plan import capture_product, fixed_evaluation
    from vlsr.mappers import base

    declaration = tmp_path / "design.yaml"
    declaration.write_text("options: {}\n")
    hw = _mutable_priced_route()
    wl = SimpleNamespace(expert_program=False)
    access = {"remote": {"operand": LevelTraffic(read_bytes=64)}}
    missing = "links.data.latency_ns"

    def plan_candidates():
        hw.links["data"] = replace(hw.links["data"], latency_ns=None)
        return memory_paths(hw, access, Fields())

    def retain(plan):
        def factory():
            return SimpleNamespace(plan_candidates=plan_candidates)

        monkeypatch.setitem(base._MAPPERS, "analytic", factory)
        return False

    @fixed_evaluation
    @pricing.memory_pricing_scope()
    def evaluate(current, workload):
        pricing.prepare_compiled_routes(current)
        assert pricing.active_route_snapshot(current) is None
        mapper = base.make_mapper("analytic")
        assert all(missing not in path.missing for path in memory_paths(current, access, Fields()))
        paths = mapper.plan_candidates()
        assert any(missing in path.missing for path in paths)
        return {"kind": "test"}

    monkeypatch.setattr(design, "_evaluate_design", lambda *_: evaluate(hw, wl))
    result, plan = capture_product(design.evaluate_config, declaration, retain_if=retain)
    assert result["kind"] == "test"
    assert not plan.evaluations


def test_route_snapshot_transfer_prices_follow_traffic_clocks_and_service(monkeypatch):
    from vlsr.backends.builtin import Fields
    from vlsr.mappers import base
    from vlsr.memory_pricing import memory_pricing_scope, memory_route_snapshot

    hw = load_hw("fabric_hbm")
    multiplier = {"hbm": 1.0}
    hw.meta["dram_service_rate_multipliers"] = multiplier
    backend = Fields()
    row = LevelTraffic(read_bytes=64, dram_extents=((0, 0, 64.0, 0.0),))
    access = {"hbm": {"operand": row}}
    renamed = {"hbm": {"alias": row}}
    price = base._price_transfers
    expected = price(hw, access, 1.0, backend, None)
    calls = []

    def observe(*args):
        calls.append(args[0])
        return price(*args)

    monkeypatch.setattr(base, "_price_transfers", observe)
    with memory_pricing_scope():
        with memory_route_snapshot(hw):
            first = transfer_times(hw, access, 1.0, backend)
            assert first == expected
            first.clear()
        with memory_route_snapshot(hw):
            assert transfer_times(hw, renamed, 1.0, backend) == expected
            assert len(calls) == 1
            throttle = transfer_times(hw, access, 1.0, backend, 0.5)
            assert throttle == price(hw, access, 1.0, backend, 0.5)
            assert len(calls) == 2
            row.dram_extents = ((1, 0, 64.0, 0.0),)
            assert transfer_times(hw, access, 1.0, backend) == price(hw, access, 1.0, backend, None)
            assert len(calls) == 3
            row.dram_extents = ((0, 0, 64.0, 0.0),)
        multiplier["hbm"] = 0.5
        with memory_route_snapshot(hw):
            changed = transfer_times(hw, access, 1.0, backend)
            assert changed == price(hw, access, 1.0, backend, None)
            assert changed["memory:hbm"] > expected["memory:hbm"]
            assert len(calls) == 4
        assert transfer_times(hw, access, 1.0, backend) == changed
        assert calls[-1] is hw


def test_unstaged_paths_reuse_physical_traffic_across_tensor_names_and_tiers():
    from vlsr.memory_pricing import memory_pricing_scope
    from vlsr.spec import HardwareSpec, MemoryLevel

    near = MemoryLevel("near", 4096, 8e9, 1, access_granularity_bytes=32,
                       stream_efficiency=1, latency_ns=10)
    far = replace(near, name="far", bandwidth_bytes_per_s=4e9)
    hw = HardwareSpec("independent memory paths", [], [near, far], {})
    original = {"near": {"a": LevelTraffic(read_bytes=64)}, "far": {"b": LevelTraffic(read_bytes=128)}}
    changed = {"far": {"c": LevelTraffic(read_bytes=256)},
               "near": {"d": LevelTraffic(read_bytes=64, address_ranges=(("read", 128, 64),))}}
    expected = memory_paths(hw, changed)

    with memory_pricing_scope():
        first = memory_paths(hw, original)
        actual = memory_paths(hw, changed)
        assert actual == expected
        assert actual[0] is not first[1]
        assert actual[1] is first[0]


def test_route_snapshot_lazily_falls_back_for_deep_unused_metadata(monkeypatch):
    import sys

    from vlsr import memory_pricing
    from vlsr.backends.builtin import Fields
    from vlsr.spec import HardwareSpec, MemoryLevel

    nested = []
    for _ in range(sys.getrecursionlimit()):
        nested = [nested]
    tier = MemoryLevel("sram", 4096, 8e9, 1, access_granularity_bytes=32,
                       stream_efficiency=1, latency_ns=10)
    hw = HardwareSpec("deep route metadata", [], [tier], {}, meta={"unused": nested})
    access = {"sram": {"operand": LevelTraffic(read_bytes=64)}}
    backend = Fields()
    expected = memory_paths(hw, access, backend)
    copies = []
    deepcopy = memory_pricing.deepcopy

    def observe_copy(source):
        copies.append(source)
        return deepcopy(source)

    monkeypatch.setattr(memory_pricing, "deepcopy", observe_copy)
    with memory_pricing.memory_pricing_scope(), memory_pricing.memory_route_snapshot(hw):
        assert not copies
        assert memory_paths(hw, access, backend) == expected
        assert memory_paths(hw, access, backend) == expected
        assert len(copies) == 1 and copies[0] is hw


@pytest.mark.parametrize("preset,name,data,request_route,supply", [
    ("amd_mi300x", "infinity_cache", ("iod_xcd",), ("iod_xcd",), 17.2e12),
    ("amd_mi300x", "hbm3", ("hbm3_dq", "iod_xcd"), ("iod_xcd", "hbm3_column_ca"), 5.3248e12),
    ("nvidia_a100_sxm4_80gb", "hbm", ("hbm_phy", "l2_crossbar"), ("l2_crossbar", "hbm_column_ca"), 2.039e12),
    ("tenstorrent_blackhole_p150", "gddr6", ("gddr6_dq", "dram_noc"), ("dram_noc", "gddr6_ca"), 512e9),
    ("intel_gaudi3", "hbm", ("hbm2e_dq", "engine_fabric"), ("engine_fabric", "hbm2e_column_ca"), 3.6864e12),
    ("nvidia_b200", "hbm", ("hbm_phy", "l2_crossbar"), ("l2_crossbar", "hbm_column_ca"), 7.7e12),
])
def test_native_memory_routes(preset, name, data, request_route, supply):
    hw = _tier(load_hw(preset), name, stream_efficiency=1)
    tier = next(tier for tier in hw.memory if tier.name == name)
    assert link_path(tier) == data
    assert tuple(tier.request_path or ()) == request_route
    if name == "infinity_cache":
        assert tier.bandwidth_bytes_per_s == pytest.approx(supply)
    # Every routed payload hop has a finite rate, so the route's energy and service are priced. The
    # fabric from the controllers to the engines has an unpublished delay, which every path names as open.
    assert hw.link(data[0]).bandwidth_bytes_per_s == pytest.approx(supply)
    disclosed = hw.meta.get("unpublished_inputs", {})
    unpublished = [link for link in dict.fromkeys((*data, *request_route)) if f"links.{link}.latency_ns" in disclosed]
    assert all(hw.link(link).bandwidth_bytes_per_s > 0 for link in data)

    volume = 1 << 20
    access = with_staging(hw, {name: {"operand": LevelTraffic(read_bytes=volume)}})
    deadline, event = _event(hw, access)
    stages = {stage["component"]: stage for stage in event["stages"]}
    assert f"memory.{name}.data_path" not in event["unknown_stages"]
    assert f"memory.{name}.request_path" not in event["unknown_stages"]
    for link in unpublished:
        assert f"links.{link}.latency_ns" in event["unknown_stages"]
        assert f"links.{link}.bandwidth" not in event["unknown_stages"]
        assert event["status"] == "incomplete"
    # Gaudi 3 and B200 state their engine and crossbar read requests (estimates).
    host_packet = f"memory.{name}.controller_pipeline.host_request_bytes"
    assert host_packet not in event["unknown_stages"]
    assert f"memory.{name}.staged_through.infinity_cache.route" not in event["unknown_stages"]

    # Every tier sends its device column commands over its CA link.
    command_supply = {"amd_mi300x": 332.8e9, "nvidia_a100_sxm4_80gb": 127.4375e9, "tenstorrent_blackhole_p150": 80e9,
                      "intel_gaudi3": 230.4e9, "nvidia_b200": 481.25e9}
    if name != "infinity_cache":
        assert tier.controller_pipeline["column_commands"]
        ca = request_route[-1]
        resource = f"link:{ca}"
        command_bytes = tier.controller_pipeline["request_bytes"] / tier.access_granularity_bytes
        assert command_bytes == 2 / 32 if "hbm" in name else 2.5 / 32
        seconds = volume * command_bytes / command_supply[preset]
        assert transfer_times(hw, access, 1)[resource] == pytest.approx(seconds)
        assert stages[f"request {ca} data"]["last_beat_s"] >= seconds - 1e-15
        slower_ca = replace(hw, links={**hw.links, ca: replace(hw.link(ca), lane_rate_gbps=hw.link(ca).lane_rate_gbps / 4)})
        assert _event(slower_ca, access)[0] > deadline
        writes = with_staging(hw, {name: {"operand": LevelTraffic(write_bytes=volume)}})
        assert transfer_times(hw, writes, 1)[resource] == pytest.approx(seconds)
        compute_s = 1e-3
        write_deadline, write_event = _event(hw, writes, compute_s=compute_s, materialized=True)
        latency = tier.write_latency_ns
        if latency is None:
            # The vendor leaves the device write latency open. An asserted
            # value is priced between the column command and the DQ burst.
            assert f"memory.{name}.write_latency_ns" in write_event["unknown_stages"]
            latency = 5.8
            asserted = _tier(load_hw(preset, overrides={f"memory.{name}.write_latency_ns": latency}), name,
                             stream_efficiency=1)
            write_deadline, write_event = _event(asserted, writes, compute_s=compute_s, materialized=True)
            assert f"memory.{name}.write_latency_ns" not in write_event["unknown_stages"]
        write_stages = {stage["component"]: stage for stage in write_event["stages"]}
        command = write_stages[f"request {ca} data"]
        device = write_stages[f"{name} write data"]
        payload = write_stages[f"write {data[0]} data"]
        assert device["first_beat_s"] - command["first_beat_s"] == pytest.approx(latency * 1e-9, rel=0, abs=1e-15)
        if tier.controller_pipeline.get("device_burst_latency_included"):
            # The device write timing already ends with the first burst on DQ. The rest of the access
            # follows on the same channel, after the host PHY delay the device timing does not contain.
            dq = hw.link(data[0])
            channel = dq.bandwidth_bytes_per_s / dq.transfer_stripes
            rest = (tier.access_granularity_bytes - tier.controller_pipeline["column_burst_bytes"]) / channel
            phy = dq.latency_ns * 1e-9
            assert phy == pytest.approx({"nvidia_a100_sxm4_80gb": 3.5e-9, "nvidia_b200": 0}[preset])
            assert payload["first_beat_s"] == pytest.approx(device["first_beat_s"] + rest + phy, rel=0, abs=1e-15)
        else:
            assert payload["first_beat_s"] > device["first_beat_s"]
        assert payload["last_beat_s"] > command["last_beat_s"]
        assert write_event["tail_after_release_s"] == pytest.approx(write_event["first_beat_s"], rel=0, abs=1e-15)
        assert write_deadline == pytest.approx(compute_s + write_event["tail_after_release_s"], rel=0, abs=1e-15)

    if preset == "intel_gaudi3":
        assert stages["return hbm2e_dq data"]["beat_service_s"] == pytest.approx(2 / 1.8e9)
    if preset == "nvidia_a100_sxm4_80gb" and name == "hbm":
        assert stages["return hbm_phy data"]["beat_service_s"] == 0
        # The measured load latency contains the column command slot as well as the DQ burst.
        assert stages["request hbm_column_ca data"]["beat_service_s"] == 0
        # The crossbar, PHY and command pins are closed by their estimates.
        assert not any(stage.startswith("links.") for stage in event["unknown_stages"])
        assert f"memory.{name}.controller_pipeline.host_request_bytes" not in event["unknown_stages"]
        # The SM-timed load contains the crossbar request, both L2 visits and the controller:
        # the first beat is the measured 290 cycles at 1.41 GHz.
        assert stages["request l2_crossbar data"]["first_beat_s"] == 0
        assert event["first_beat_s"] == pytest.approx(205.67e-9, rel=1e-12)
    if preset == "tenstorrent_blackhole_p150":
        # The read request is one header-only 64-byte packet: one 1.35 GHz flit cycle, serialized once.
        assert "request dram_noc" not in stages
        assert stages["request dram_noc data"]["beat_service_s"] == pytest.approx(64 / 86.4e9)
        # The first command is one 20-bit command on one channel's 10 CA pins at 4 Gb/s. The board
        # flight before it delays the command and does not shorten it.
        assert stages["request gddr6_ca data"]["beat_service_s"] == pytest.approx(20 / 40e9, rel=1e-12)
        # The response's header flit precedes its first 64-byte payload flit: two cycles.
        payload = stages["return dram_noc data"]
        assert payload["beat_service_s"] == pytest.approx(2 * 64 / 86.4e9)
        # The 1 MiB stream returns as 64 packets of 16 KiB, each behind one header. Their 64 requests
        # travel the opposite direction, so the response direction bounds the hop.
        packets = volume // 16384
        assert transfer_times(hw, access, 1)["link:dram_noc"] == pytest.approx(
            (volume + 64 * packets) / hw.link("dram_noc").bandwidth_bytes_per_s, rel=1e-12)
        assert "links.dram_noc.latency_ns" in event["unknown_stages"]
    if preset == "amd_mi300x":
        assert not any(stage.startswith("links.iod_xcd.") for stage in event["unknown_stages"])

    # The A100 and MI300X reads have every hop measured or estimated.
    assert event["status"] == ("complete" if preset in ("nvidia_a100_sxm4_80gb", "amd_mi300x") else "incomplete")
    link = hw.link(data[0])
    if link.lane_rate_gbps:
        slower = replace(hw, links={**hw.links, link.name: replace(
            link, lane_rate_gbps=link.lane_rate_gbps / 2,
        )})
        assert _event(slower, access)[0] > deadline


def test_asserted_host_request_packet_closes_the_column_command_route():
    # MI300X HBM3 column commands without the XCD request packet that precedes them.
    name, field = "hbm3", "memory.hbm3.controller_pipeline.host_request_bytes"
    volume, packet = 1 << 20, 64
    base = load_hw("amd_mi300x")
    controller = next(tier for tier in base.memory if tier.name == name).controller_pipeline
    hw = _tier(base, name, stream_efficiency=1,
               controller_pipeline={key: value for key, value in controller.items() if key != "host_request_bytes"})
    access = with_staging(hw, {name: {"operand": LevelTraffic(read_bytes=volume)}})
    _, event = _event(hw, access)
    assert field in event["unknown_stages"]
    assert not any(stage["component"] == "request iod_xcd data" for stage in event["stages"])

    asserted = _tier(load_hw("amd_mi300x", overrides={field: packet}), name, stream_efficiency=1)
    access = with_staging(asserted, {name: {"operand": LevelTraffic(read_bytes=volume)}})
    _, closed = _event(asserted, access)
    assert field not in closed["unknown_stages"]
    request = next(stage for stage in closed["stages"] if stage["component"] == "request iod_xcd data")
    # The measured HBM point contains the request crossing, so the packet adds no first beat there.
    # A latency that does not contain it pays the packet's serialization.
    assert request["beat_service_s"] == 0
    unscoped = _tier(asserted, name, latency_scope={})
    _, open_scope = _event(unscoped, with_staging(unscoped, {name: {"operand": LevelTraffic(read_bytes=volume)}}))
    request = next(stage for stage in open_scope["stages"] if stage["component"] == "request iod_xcd data")
    assert request["beat_service_s"] == pytest.approx(packet / 17.2e12, rel=1e-9)
    # One packet per 32-byte read granule occupies the XCD-to-IOD direction,
    # which carries twice the returned payload and binds the directed link.
    tier = next(tier for tier in asserted.memory if tier.name == name)
    requests = volume / tier.access_granularity_bytes * packet
    assert requests == 2 * volume
    assert transfer_times(hw, access, 1)["link:iod_xcd"] == pytest.approx(volume / 17.2e12, rel=1e-9)
    assert transfer_times(asserted, access, 1)["link:iod_xcd"] == pytest.approx(requests / 17.2e12, rel=1e-9)
    # Writes carry no host read request.
    writes = {name: {"operand": LevelTraffic(write_bytes=volume)}}
    assert transfer_times(asserted, writes, 1)["link:iod_xcd"] == transfer_times(hw, writes, 1)["link:iod_xcd"]

    # The host packet is a separate field only where the device bus carries column commands.
    controller = {**tier.controller_pipeline, "column_commands": False}
    with pytest.raises(ValueError, match="controller_pipeline"):
        _tier(asserted, name, controller_pipeline=controller).validate()


def test_a100_read_burst_is_charged_once():
    hw = _tier(load_hw("nvidia_a100_sxm4_80gb"), "hbm", stream_efficiency=1)
    access = with_staging(hw, {"hbm": {"operand": LevelTraffic(read_bytes=64)}})
    _, event = _event(hw, access)
    stages = {stage["component"]: stage for stage in event["stages"]}
    device = stages["hbm read data"]
    dq = stages["return hbm_phy data"]
    for beat in ("first_beat_s", "last_beat_s"):
        assert dq[beat] == pytest.approx(device[beat], rel=0, abs=1e-15)
    assert transfer_times(hw, access, 1)["link:hbm_phy"] == pytest.approx(64 / 2.039e12, rel=1e-9)


def _probe(hw, name, direction, size):
    access = with_staging(hw, {name: {"probe": LevelTraffic(**{f"{direction}_bytes": size})}})
    return _event(hw, access)[1]


@pytest.mark.parametrize("preset,name,read_ns", [
    # 290 SM cycles at 1.41 GHz, a dependent load timed from an SM through the L2 to HBM and back.
    ("nvidia_a100_sxm4_80gb", "hbm", 205.67),
    # 200 SM cycles at 1.41 GHz.
    ("nvidia_a100_sxm4_80gb", "l2", 141.84),
    # 105 ns L2 plateau + 114 ns MALL increment + 131.01 ns HBM increment, against about 350 ns
    # measured from a CU (the HBM increment is 350 - 218.99 ns).
    ("amd_mi300x", "hbm3", 350.01),
    # 105 ns L2 plateau + 114 ns MALL increment, against the 218.99 ns MALL point.
    ("amd_mi300x", "infinity_cache", 219.0),
])
def test_measured_load_latency_is_not_stacked_with_the_stages_it_contains(preset, name, read_ns):
    hw = load_hw(preset)
    event = _probe(hw, name, "read", 32)
    assert event["first_beat_s"] == pytest.approx(read_ns * 1e-9, rel=1e-12)
    if preset == "nvidia_a100_sxm4_80gb":
        assert event["status"] == "complete"
    # Without the scope the same route stacks controller, hop and staging latencies on the measurement.
    unscoped = replace(hw, memory=[replace(tier, latency_scope={}) for tier in hw.memory])
    assert _probe(unscoped, name, "read", 32)["first_beat_s"] > event["first_beat_s"]


def test_a100_hbm_write_discloses_the_l2_array_access_outside_the_sm_timed_latencies():
    hw = load_hw("nvidia_a100_sxm4_80gb")
    event = _probe(hw, "hbm", "write", 64)
    stages = {stage["component"]: stage for stage in event["stages"]}
    # The SM store reaches L2 in the measured 281 cycles, crossbar included. The eviction read
    # of the L2 array is not that SM-timed load, so it is named and charged its sector only.
    assert stages["write l2_crossbar data"]["first_beat_s"] == 0
    assert stages["l2 write data"]["first_beat_s"] == pytest.approx(199.29e-9, rel=1e-12)
    assert "memory.l2.latency_ns.array_access" in event["unknown_stages"]
    assert event["status"] == "incomplete"
    sector = 32 / 7.2192e12
    assert stages["l2 read data"]["first_beat_s"] == pytest.approx(199.29e-9 + sector, rel=1e-12)
    # Then the 10 ns reference controller and the 29 ns device write timing, which ends with the
    # first 32-byte burst. The second burst of the 64-byte access follows on the same 64-DQ
    # pseudochannel: four DDR beats at 3.1859375 Gb/s, two CK. The write device timing does not contain
    # the host PHY, so the payload also takes its 3.5 ns (tDQSCK, JESD235C Table 67).
    burst = 32 * 8 / (64 * 3.1859375e9)
    phy = 3.5e-9
    assert stages["write hbm_phy data"]["beat_service_s"] == pytest.approx(burst, rel=1e-12)
    assert stages["write hbm_phy data"]["first_beat_s"] - stages["hbm write data"]["first_beat_s"] == pytest.approx(
        burst + phy, rel=0, abs=1e-15)
    assert event["first_beat_s"] == pytest.approx((199.29 + 10 + 29) * 1e-9 + sector + burst + phy, rel=1e-12)


@pytest.mark.parametrize("direction,device_ns", [("read", 33.125), ("write", 16.875)])
def test_b200_device_timings_are_not_stacked_with_the_command_slot_and_burst_they_contain(direction, device_ns):
    hw = load_hw("nvidia_b200")
    tier = next(tier for tier in hw.memory if tier.name == "hbm")
    assert tier.controller_pipeline["device_burst_latency_included"] is True
    label = "return" if direction == "read" else "write"
    event = _probe(hw, "hbm", direction, 32)
    stages = {stage["component"]: stage for stage in event["stages"]}
    # ACT through device-side completion of the 8-beat burst: (31 nRCD + 20 nRL + 2) or
    # (15 nRCDWR + 10 nWL + 2) CK at 0.625 ns. The column command slot, the DQ beat and the capture
    # of the last unit interval are inside it. Ahead of the command, the SM-to-L2 crossbar carries the
    # 8-byte read request or the 32-byte write payload; a read returns its 32 bytes across it after.
    rate = hw.link("l2_crossbar").bandwidth_bytes_per_s
    ahead = (8 if direction == "read" else 32) / rate
    crossbar = ahead + (32 / rate if direction == "read" else 0)
    assert event["first_beat_s"] == pytest.approx(device_ns * 1e-9 + crossbar, rel=0, abs=1e-15)
    assert stages["request hbm_column_ca data"]["first_beat_s"] == pytest.approx(ahead, rel=0, abs=1e-15)
    assert stages[f"{label} hbm_phy data"]["first_beat_s"] == pytest.approx(device_ns * 1e-9 + ahead, rel=0, abs=1e-15)
    assert hw.link("hbm_phy").latency_ns == 0
    # The crossbar delay stays open.
    assert "links.hbm_column_ca.latency_ns" not in event["unknown_stages"]
    assert "links.l2_crossbar.latency_ns" in event["unknown_stages"]
    assert event["status"] == "incomplete"

    # A device timing that ended before the burst would pay the command slot (2 B on 8 pins at
    # 2 x 1.8799 GT/s) and the 32 B DQ beat on one 32-DQ pseudo-channel (8 beats, 2 CK) on top of it.
    controller = {key: value for key, value in tier.controller_pipeline.items()
                  if key != "device_burst_latency_included"}
    stacked = _probe(_tier(hw, "hbm", controller_pipeline=controller), "hbm", direction, 32)
    slot = 16 / (8 * 3.759765625e9)
    beat = 32 * 8 / (32 * 7.51953125e9)
    assert beat == pytest.approx(2 / 1.8798828125e9, rel=1e-12)
    assert stacked["first_beat_s"] == pytest.approx(device_ns * 1e-9 + slot + beat + crossbar, rel=1e-9)


@pytest.mark.parametrize("preset,name,direction,wire,channel_dq,dq_gbps", [
    # HBM2E: a 32-byte BL4 burst on one 64-DQ pseudochannel at 3.6 Gb/s, 2 CK at 1.8 GHz.
    ("intel_gaudi3", "hbm", "read", 32, 64, 3.6), ("intel_gaudi3", "hbm", "write", 32, 64, 3.6),
    # GDDR6: the 64-byte read unit is two 32-byte BL16 bursts on one x16 channel at 16 Gb/s (2 ns).
    # A 32-byte write is one burst (1 ns).
    ("tenstorrent_blackhole_p150", "gddr6", "read", 64, 16, 16),
    ("tenstorrent_blackhole_p150", "gddr6", "write", 32, 16, 16),
])
def test_device_timings_without_the_burst_charge_the_command_slot_and_burst_once(preset, name, direction, wire,
                                                                                  channel_dq, dq_gbps):
    hw = load_hw(preset)
    tier = next(tier for tier in hw.memory if tier.name == name)
    # Gaudi 3 states no device timing; the p150 figures are ACTIVATE-to-READ and ACTIVATE-to-WRITE,
    # which end before the column command, the CAS latency and the burst.
    assert not tier.controller_pipeline.get("device_burst_latency_included")
    assert not tier.latency_scope
    event = _probe(hw, name, direction, 32)
    stages = [stage for stage in event["stages"] if stage["component"].endswith(" data")]
    ca, dq = tier.request_path[-1], link_path(tier)[0]
    label = "return" if direction == "read" else "write"
    names = [stage["component"] for stage in stages]
    command = names.index(f"request {ca} data")
    device = names.index(f"{name} {direction} data")
    payload = names.index(f"{label} {dq} data")
    # One command slot, then the device timing, then one DQ beat, each charged once.
    assert names.count(f"request {ca} data") == names.count(f"{label} {dq} data") == 1
    assert command < device < payload
    # The beat serializes on the one channel that holds the access, not on the aggregate bus. Board
    # flight delays the beat and does not shorten it.
    beat = wire * 8 / (channel_dq * dq_gbps * 1e9)
    flight = (hw.link(dq).latency_ns or 0) * 1e-9
    assert stages[payload]["beat_service_s"] == pytest.approx(beat, rel=1e-12)
    assert stages[payload]["first_beat_s"] - stages[device]["first_beat_s"] == pytest.approx(beat + flight, rel=0, abs=1e-15)
    assert event["first_beat_s"] >= stages[payload]["first_beat_s"]
    assert beat > wire / hw.link(dq).bandwidth_bytes_per_s
    if tier.latency_ns is not None:
        delay = (tier.latency_ns if direction == "read" else tier.write_latency_ns) * 1e-9
        assert stages[device]["first_beat_s"] - stages[command]["first_beat_s"] == pytest.approx(
            delay, rel=0, abs=1e-15)
        assert stages[payload]["first_beat_s"] > stages[device]["first_beat_s"]
    else:
        field = "latency_ns" if direction == "read" else "write_latency_ns"
        assert f"memory.{name}.{field}" in event["unknown_stages"]


def test_mi300x_writes_do_not_pass_the_infinity_cache():
    hw = _tier(load_hw("amd_mi300x"), "hbm3", stream_efficiency=1)
    tier = next(tier for tier in hw.memory if tier.name == "hbm3")
    assert tier.staged_through == ("infinity_cache", "l2")
    assert tier.staging_directions == {"infinity_cache": ("read",)}
    assert tier.stages("read") == ("infinity_cache", "l2") and tier.stages("write") == ("l2",)
    volume = 1 << 20
    reads = with_staging(hw, {"hbm3": {"operand": LevelTraffic(read_bytes=volume)}})
    writes = with_staging(hw, {"hbm3": {"operand": LevelTraffic(write_bytes=volume)}})
    # A read is filled into and read from both staging tiers.
    assert sum(item.bytes for item in reads["infinity_cache"].values()) == 2 * volume
    assert sum(item.bytes for item in reads["l2"].values()) == 2 * volume
    # A write-back leaves the L2 for the HBM3 channel without an Infinity Cache visit (CDNA 3 white
    # paper p.10: the memory-side cache cannot hold dirty data evicted from a lower-level cache).
    assert "infinity_cache" not in writes
    assert sum(item.bytes for item in writes["l2"].values()) == 2 * volume
    both = with_staging(hw, {"hbm3": {"operand": LevelTraffic(read_bytes=volume, write_bytes=volume)}})
    (item,) = both["infinity_cache"].values()
    assert (item.read_bytes, item.write_bytes) == (volume, volume)
    assert "memory:infinity_cache" not in transfer_times(hw, writes, 1)

    event = _probe(hw, "hbm3", "write", 32)
    components = [stage["component"] for stage in event["stages"]]
    assert not any(component.startswith("infinity_cache") for component in components)
    assert "memory.hbm3.staging_buffer_bytes.infinity_cache" not in event["unknown_stages"]
    # The write path: L2 write-back sector, XCD-to-IOD crossing, controller, column command,
    # the WL4 device write timing and the DQ burst. The 114 ns MALL read increment is not on it.
    assert event["first_beat_s"] < 10e-9
    # The burst is 8 beats on one 32-DQ pseudo-channel at 5.2 Gb/s, 2 CK at 1.3 GHz, after the
    # device write timing. It ends the write.
    stages = {stage["component"]: stage for stage in event["stages"]}
    burst = 32 * 8 / (32 * 5.2e9)
    assert burst == pytest.approx(2 / 1.3e9, rel=1e-12)
    assert stages["write hbm3_dq data"]["beat_service_s"] == pytest.approx(burst, rel=1e-12)
    assert stages["write hbm3_dq data"]["first_beat_s"] - stages["hbm3 write data"]["first_beat_s"] == pytest.approx(
        burst, rel=0, abs=1e-15)
    assert event["first_beat_s"] == pytest.approx(stages["write hbm3_dq data"]["first_beat_s"], rel=0, abs=1e-15)
    read = _probe(hw, "hbm3", "read", 32)
    assert any(stage["component"] == "infinity_cache read data" for stage in read["stages"])
    assert read["first_beat_s"] == pytest.approx(350.01e-9, rel=1e-12)
    # Staging writes through the cache as well would add its fill and its 114 ns read visit.
    through = _probe(_tier(hw, "hbm3", staging_directions={}), "hbm3", "write", 32)
    assert through["first_beat_s"] - event["first_beat_s"] > 114e-9


@pytest.mark.parametrize("direction", ["read", "write"])
def test_p150_noc_header_is_serialized_once_per_packet(direction):
    hw = load_hw("tenstorrent_blackhole_p150")
    noc = hw.link("dram_noc")
    assert (noc.packet_header_bytes, noc.max_packet_payload_bytes) == (64, 256 * 64)
    # The request packet's header is its own serialization. No separate request or write delay is stated.
    assert noc.request_latency_ns is None and noc.write_latency_ns is None
    event = _probe(hw, "gddr6", direction, 64)
    names = [stage["component"] for stage in event["stages"]]
    stages = {stage["component"]: stage for stage in event["stages"]}
    flit = 64 / 86.4e9
    label = "return" if direction == "read" else "write"
    assert not any(name in ("request dram_noc", f"{label} dram_noc") for name in names)
    # One header and one 64-byte data flit, each one cycle on a directed link.
    assert stages[f"{label} dram_noc data"]["beat_service_s"] == pytest.approx(2 * flit, rel=1e-12)
    if direction == "read":
        assert names.count("request dram_noc data") == 1
        assert stages["request dram_noc data"]["beat_service_s"] == pytest.approx(flit, rel=1e-12)
    else:
        # A write carries its address in its own packet's header; no read request is sent.
        assert "request dram_noc data" not in names
    # Unframed, the hop would move the data flit alone.
    bare = replace(hw, links={**hw.links, "dram_noc": replace(noc, packet_header_bytes=None,
                                                              max_packet_payload_bytes=None)})
    stages = {stage["component"]: stage for stage in _probe(bare, "gddr6", direction, 64)["stages"]}
    assert stages[f"{label} dram_noc data"]["beat_service_s"] == pytest.approx(flit, rel=1e-12)


def test_packet_framing_is_validated():
    hw = load_hw("tenstorrent_blackhole_p150")
    noc = hw.link("dram_noc")
    for fields in ({"packet_header_bytes": 0}, {"packet_header_bytes": 64.5}, {"max_packet_payload_bytes": -1},
                   {"packet_header_bytes": None}):
        framed = replace(hw, links={**hw.links, "dram_noc": replace(noc, **fields)})
        with pytest.raises(ValueError, match="packet_header_bytes"):
            framed.validate()
    # A read request on a framed hop is one header-only packet, so a stated host packet matches the header.
    tier = next(tier for tier in hw.memory if tier.name == "gddr6")
    with pytest.raises(ValueError, match="header-only packet"):
        _tier(hw, "gddr6", controller_pipeline={**tier.controller_pipeline, "host_request_bytes": 32}).validate()
    replace(hw, links={**hw.links, "dram_noc": replace(noc, max_packet_payload_bytes=None)}).validate()


def test_staging_directions_are_validated():
    hw = load_hw("amd_mi300x")
    for directions in ({"l3": ("read",)}, {"infinity_cache": ("fill",)}, {"infinity_cache": ()},
                       {"infinity_cache": ("read", "read")}):
        with pytest.raises(ValueError, match="staging_directions"):
            _tier(hw, "hbm3", staging_directions=directions).validate()


def test_latency_scope_and_column_burst_are_validated():
    hw = load_hw("nvidia_a100_sxm4_80gb")
    tier = next(tier for tier in hw.memory if tier.name == "hbm")
    with pytest.raises(ValueError, match="latency_scope"):
        _tier(hw, "hbm", latency_scope={"read": ("device",)}).validate()
    with pytest.raises(ValueError, match="latency_scope"):
        _tier(hw, "hbm", latency_scope={"write": ("controller",)}, write_latency_ns=None).validate()
    # A column burst divides the read unit.
    with pytest.raises(ValueError, match="controller_pipeline"):
        _tier(hw, "hbm", controller_pipeline={**tier.controller_pipeline, "column_burst_bytes": 48}).validate()
    no_columns = {key: value for key, value in tier.controller_pipeline.items()
                  if key not in ("column_commands", "host_request_bytes")}
    with pytest.raises(ValueError, match="controller_pipeline"):
        _tier(hw, "hbm", controller_pipeline=no_columns).validate()


@pytest.mark.parametrize("preset,name,dq,ca,dq_rate,ca_rate,command", [
    # GDDR6: 32 B per 16n burst on a x16 channel, one 20-bit command per burst.
    ("tenstorrent_blackhole_p150", "gddr6", "gddr6_dq", "gddr6_ca", 512e9, 80e9, 2.5),
    # HBM2E pseudochannel: 32 B per BL4 burst on 64 DQ, one 2-byte column command per burst.
    ("nvidia_a100_sxm4_80gb", "hbm", "hbm_phy", "hbm_column_ca", 2.039e12, 127.4375e9, 2),
])
@pytest.mark.parametrize("size", [16, 32, 64])
def test_column_command_tiers_move_whole_bursts(preset, name, dq, ca, dq_rate, ca_rate, command, size):
    from vlsr.dram_timing import column_command_bytes, memory_access_directions, untimed_request_bytes

    hw = _tier(load_hw(preset), name, stream_efficiency=1)
    tier = next(tier for tier in hw.memory if tier.name == name)
    assert tier.controller_pipeline["column_burst_bytes"] == 32 and tier.access_granularity_bytes == 64
    assert column_command_bytes(tier) == command
    # Reads move the 64-byte read unit, two bursts. Writes round up to whole 32-byte bursts.
    expected = {"read": 64, "write": 32 * ceil(size / 32)}
    for direction, wire in expected.items():
        traffic = LevelTraffic(**{f"{direction}_bytes": size})
        (_, moved), = memory_access_directions(tier, [traffic])
        assert getattr(moved, f"{direction}_bytes") == wire
        commands = command * wire / 32
        reads, writes = (size, 0) if direction == "read" else (0, size)
        assert untimed_request_bytes(tier, reads, (), writes) == pytest.approx(commands, rel=1e-12)
        service = transfer_times(hw, {name: {"operand": traffic}}, 1)
        assert service[f"link:{dq}"] == pytest.approx(wire / dq_rate, rel=1e-9)
        assert service[f"link:{ca}"] == pytest.approx(commands / ca_rate, rel=1e-9)


@pytest.mark.parametrize("direction,label", [("read", "return"), ("write", "write")])
def test_gaudi3_partial_access_uses_full_dq_burst(direction, label):
    hw = _tier(load_hw("intel_gaudi3"), "hbm", stream_efficiency=1)
    stages = []
    for volume in (16, 32):
        access = {"hbm": {"operand": LevelTraffic(**{f"{direction}_bytes": volume})}}
        service = transfer_times(hw, access, 1)
        assert service["link:hbm2e_dq"] == pytest.approx(32 / 3.6864e12, rel=1e-9)
        assert service["link:hbm2e_column_ca"] == pytest.approx(2 / 230.4e9, rel=1e-9)
        _, event = _event(hw, access)
        stages.append(next(stage for stage in event["stages"] if stage["component"] == f"{label} hbm2e_dq data"))
    assert stages[0]["beat_service_s"] == pytest.approx(2 / 1.8e9, rel=1e-9)
    # Both accesses move one whole burst on DQ; only the engine fabric carries the smaller payload.
    assert stages[0]["beat_service_s"] == stages[1]["beat_service_s"]


def test_declared_request_route_limits_untimed_memory_delivery():
    from vlsr.backends.builtin import Fields
    from vlsr.floorplan_traffic import link_bytes
    from vlsr.physical_floor import transfer_memory_floor
    from vlsr.serving_transport import copy_energy_parts
    from vlsr.spec import HardwareSpec, LinkModel, MemoryLevel

    tier = MemoryLevel(
        "remote", 4096, 8e9, 1, link=("data",), staged_through=(), request_path=("request",),
        controller_pipeline={
            "clock_ghz": 1, "request_cycles": 1, "response_cycles": 1, "request_bytes": 8,
        },
        access_granularity_bytes=32, stream_efficiency=1, latency_ns=2, io_included=False,
    )
    data = LinkModel("data", "noc", 1, lanes=8, lane_rate_gbps=8, wires_per_bit=1, latency_ns=1)
    request = replace(data, name="request", lanes=1)
    hw = HardwareSpec("separate request and payload paths", [], [tier], {"data": data, "request": request},
                      meta={"closed_serial_routes": True})
    access = {"remote": {"operand": LevelTraffic(read_bytes=64)}}
    fast = replace(hw, links={**hw.links, "request": replace(request, lanes=4)})

    service = transfer_times(hw, access, 1)
    assert service["memory:remote"] == service["link:data"] == pytest.approx(8e-9)
    assert service["link:request"] == pytest.approx(16e-9)
    assert transfer_times(fast, access, 1)["link:request"] == pytest.approx(4e-9)
    floor = transfer_memory_floor(hw, access)["link:request:write"]
    assert floor["required_work"] == 16
    assert floor["seconds"] == pytest.approx(16e-9)
    assert hw.memory[0].bandwidth_bytes_per_s == fast.memory[0].bandwidth_bytes_per_s == 8e9
    assert hw.link("data").bandwidth_bytes_per_s == fast.link("data").bandwidth_bytes_per_s == 8e9

    deadline, event = _event(hw, access)
    faster_deadline, faster_event = _event(fast, access)
    assert event["status"] == faster_event["status"] == "complete"
    assert deadline > faster_deadline
    missing = set()
    traffic = [access["remote"]["operand"], LevelTraffic(write_bytes=32)]
    charges = list(copy_energy_parts(hw, tier, traffic, Fields(), missing))
    assert [cost for kind, name, cost in charges if kind == "request"] == [128]
    assert not missing

    undeclared = _tier(hw, "remote", request_path=None)
    assert "memory.remote.request_path" in _event(undeclared, access)[1]["unknown_stages"]
    assert "link:request" not in transfer_times(undeclared, access, 1)

    placed = replace(hw, meta={**hw.meta, "floorplan_branches": {"request": [{}]},
                               "fabric": {"memory": {"remote": {}}}})
    independent = LevelTraffic(read_bytes=16, independent_lines=((8, 2, 0),))
    ledger = {"remote": {"operand": independent}}
    assert link_bytes(placed, ledger)["request"]["remote", "operand"].command_bytes == 16
    staged = {"remote": {"operand": replace(independent, staged=True)}}
    assert link_bytes(placed, staged)["request"]["remote", "operand"].command_bytes == 0
    topology = {"memory": {"remote": {"sram_gap": "request"}}}
    gap = replace(placed, meta={**placed.meta, "fabric": topology})
    assert link_bytes(gap, staged)["request"]["remote", "operand"].command_bytes == 16
    no_size = _tier(gap, "remote", controller_pipeline={"clock_ghz": 1, "request_cycles": 1, "response_cycles": 1})
    assert link_bytes(no_size, staged)["request"]["remote", "operand"].command_bytes == 0

    buffer = replace(no_size.memory[0], name="buffer", link=("request",), location="on_die")
    home = replace(tier, link=("data", "request"), staged_through=("buffer",))
    staged_hw = replace(hw, memory=[buffer, home],
                        meta={**hw.meta, "fabric": {"memory": {"buffer": {"sram_gap": "request"}}}})
    staged_access = {**access, "buffer": {"operand": LevelTraffic(read_bytes=64, write_bytes=64, staged=True)}}
    assert "memory.buffer.controller_pipeline.request_bytes" in _event(staged_hw, staged_access)[1]["unknown_stages"]


def test_hbm3_pin_timing_uses_one_directional_sample_budget():
    hw = load_hw("fabric_hbm")
    tier = next(level for level in hw.memory if level.name == "hbm")
    pins = hw.meta["fabric"]["memory"]["hbm"]["memory_interface"]["hbm3_pins"]
    assert pins["pin_rate_gbps"] == 5.6
    assert pins["ca"]["setup_min_ns"] == pytest.approx(0.079)
    assert pins["read"]["valid_by_after_rl_ns"] == pytest.approx(2.55)
    sample_ns = 2.5 + (0.05 + 0.37 * 2 / 5.6) / 2
    assert pins["read"]["sample_after_rl_ns"] == pytest.approx(sample_ns)
    pipe = dict(tier.controller_pipeline)
    assert pipe.pop("read_pin_sample_ns") == pytest.approx(sample_ns)
    assert "JESD238A" in pipe.pop("read_pin_source")
    without_pin_budget = _tier(hw, "hbm", controller_pipeline=pipe)
    burst = tier.dram_timing["organization"]["burst_bytes"]
    read = {"hbm": {"operand": LevelTraffic(read_bytes=burst)}}
    write = {"hbm": {"result": LevelTraffic(write_bytes=burst)}}
    before, after = (
        next(stage for stage in memory_paths(config, read)[0].stages if stage.name == "hbm read data")
        for config in (without_pin_budget, hw)
    )
    assert (after.delay_s - before.delay_s) * 1e9 == pytest.approx(sample_ns)
    assert (after.beat_s, after.stream_s) == (before.beat_s, before.stream_s)
    assert _event(hw, write) == _event(without_pin_budget, write)
    _, read_event = _event(hw, read)
    # Without an installed timing record the host PHY delay is charged at its labeled estimate.
    assert "links.hbm_attachment.analog_phy_endpoint" not in read_event["unknown_stages"]
    assert "links.hbm_attachment.analog_phy_endpoint" in read_event["estimated_stages"]


def _drop_route_scoped_captures(tier):
    """Remove the preset DQ captures, which are bound to the shipped 4 mm hbm3_12high route.

    Compiling a different route or stack with them is refused (see test_fabric_design); tests that
    change the geometry study the timing path, not those captures.
    """
    for field in ("dq_transition_characterization", "clocked_hbm_characterization"):
        tier.pop(field)


def test_hbm3_passive_write_route_consumes_geometry_and_reports_in_console(capsys):
    from vlsr.cli import _print_memory_controllers
    from vlsr.fabric import compile_fabric
    from vlsr.presets import preset_path
    from vlsr.spec import load_yaml

    config = load_yaml(preset_path("fabric_hbm"))
    base = compile_fabric(config)
    _drop_route_scoped_captures(config["tiers"][-1])
    config["tiers"][-1]["length_mm"] = 8
    extended = compile_fabric(config)
    base_fabric, extended_fabric = (hw.meta["fabric"] for hw in (base, extended))
    base_hbm, extended_hbm = (fabric["memory"]["hbm"] for fabric in (base_fabric, extended_fabric))
    assert base_hbm["device_class"] == "hypothetical JESD238A HBM3"
    short, long = (tier["memory_interface"]["hbm3_pins"]["routed_dq"] for tier in (base_hbm, extended_hbm))
    assert long["length_mm"] == 8
    assert long["resistance_ohm"] > short["resistance_ohm"] > 0
    assert long["ground_ff"] > short["ground_ff"] > 0
    assert long["coupling_ff"] > short["coupling_ff"] > 0
    assert short["stack_load_ff"] == 500
    assert short["ideal_swing_v"] == .4
    assert short["aggressor_cases"]["quiet"]["write_ideal_rise_supply_pj"] == pytest.approx(
        (short["ground_ff"] + short["coupling_ff"] + 500) * .4**2 * 1e-3
    )
    for route in (short, long):
        moments = [route["aggressor_cases"][pattern]["write_elmore_ps"]
                   for pattern in ("same_direction", "quiet", "opposite_direction")]
        assert 0 < moments[0] < moments[1] < moments[2]
    quiet = long["aggressor_cases"]["quiet"]
    assert quiet["write_elmore_ps"] > short["aggressor_cases"]["quiet"]["write_elmore_ps"]
    assert "analog_phy_endpoint" not in extended.link("hbm_attachment").timing_unknown
    phy = extended_fabric["link_circuits"]["hbm_attachment"]["timing_estimates"]["analog_phy_endpoint"]
    assert phy["classification"] == "engineering estimate"
    assert set(phy["physical_uncertainty"]) == {"host_phy_launch_capture", "package_lane_skew"}
    _print_memory_controllers(json.loads(json.dumps(extended_fabric)))
    console = capsys.readouterr().out
    assert extended_hbm["device_class"] in console
    assert f"Elmore moment {quiet['write_elmore_ps']:.9g} ps" in console
    assert f"{quiet['write_ideal_rise_supply_pj']:.9g} pJ per rise" in console


def _hbm3_installed_config():
    from vlsr.fabric import compile_fabric
    from vlsr.presets import preset_path
    from vlsr.spec import load_yaml

    config = load_yaml(preset_path("fabric_hbm"))
    baseline = compile_fabric(config)
    hbm = baseline.meta["fabric"]["memory"]["hbm"]
    pins = hbm["memory_interface"]["hbm3_pins"]
    ca, write = pins["ca"], pins["write"]
    tier = config["tiers"][-1]
    evidence = tier["hbm3_phy_timing"] = {
        "source": "Test fixture for assembled route timing",
        "attachment": {"host": "logic", "host_node": "freepdk45", "medium": tier["attachment"],
                       "stack": tier["technology"], "instances": tier["instances"], "route_mm": hbm["route_mm"]},
        "pin_rate_gbps": pins["pin_rate_gbps"],
        "host_ns": {"ca_launch": .3, "write_launch": .4, "read_capture": .5, "read_setup": .01, "read_hold": .01},
        "route_ns": {"ca_transit": .1, "write_transit": .11, "read_transit": .12,
                     "read_open_loss": .01, "read_close_loss": .01},
        "stack_ns": {"ca_setup": ca["setup_min_ns"], "ca_hold": ca["hold_min_ns"], "ca_pulse": ca["pulse_min_ns"],
                     "write_pulse": write["dq_pulse_min_ns"], "write_valid": write["dq_valid_min_ns"],
                     "wdqs_to_ck_min": .001, "wdqs_to_ck_max": .002,
                     "wdqs_to_dq_min": write["wdqs_to_dq_min_ns"], "wdqs_to_dq_max": write["wdqs_to_dq_max_ns"]},
        "stack_duty": {"ck_min": .5, "ck_max": .5, "wdqs_min": .5, "wdqs_max": .5},
        "wdqs_strobe_ns": {f"{direction}_{edge}": pins["strobes"][f"{direction}_wdqs"][f"{edge}_ns"]
                          for direction in ("read", "write") for edge in ("preamble", "postamble")},
    }
    return config, pins, evidence


def test_hbm3_installed_timing_record_applies_to_the_compiled_attachment(capsys):
    from vlsr.cli import _print_memory_controllers
    from vlsr.fabric import compile_fabric

    config, pins, evidence = _hbm3_installed_config()
    installed = compile_fabric(config)
    controller = installed.memory[-1].controller_pipeline
    assert controller["read_pin_sample_ns"] == pytest.approx(pins["read"]["sample_after_rl_ns"] + .002)
    assert evidence["source"] in controller["read_pin_source"]
    nominal_only = {**controller, "read_pin_sample_ns": pins["read"]["sample_after_rl_ns"]}
    with pytest.raises(ValueError, match="a read pin sample requires"):
        _tier(installed, "hbm", controller_pipeline=nominal_only).validate()
    link = installed.link("hbm_attachment")
    assert (link.request_latency_ns, link.write_latency_ns, link.latency_ns) == pytest.approx((.4, .51, .62))
    assert "analog_phy_endpoint" not in link.timing_unknown
    mismatched_links = {**installed.links, link.name: replace(link, latency_ns=link.latency_ns + .2)}
    with pytest.raises(ValueError, match="does not match the timed attachment"):
        replace(installed, links=mismatched_links).validate()
    burst = installed.memory[-1].dram_timing["organization"]["burst_bytes"]
    access = {"hbm": {"operand": LevelTraffic(read_bytes=burst)}}
    _, read = _event(installed, access)
    assert "memory.hbm.device_array_timing" not in read["unknown_stages"]
    assert read["estimated_stages"] == ["memory.hbm.device_array_timing"]
    capture_clock_ns = 1 / installed.memory[-1].controller_pipeline["clock_ghz"]
    # Route transit is continuous. Controller delivery is aligned to its next clock edge.
    subcycle_ns = .2
    evidence["host_ns"]["read_capture"] += subcycle_ns
    slower = compile_fabric(config)
    assert slower.link("hbm_attachment").latency_ns == pytest.approx(link.latency_ns + subcycle_ns)
    _, slower_read = _event(slower, access)
    def attachment_arrival(event):
        return next(stage["first_beat_s"] for stage in event["stages"]
                    if stage["component"] == "return hbm_attachment")

    assert (attachment_arrival(slower_read) - attachment_arrival(read)) * 1e9 == pytest.approx(subcycle_ns)
    assert slower_read["first_beat_s"] == pytest.approx(read["first_beat_s"], rel=0, abs=1e-16)
    evidence["host_ns"]["read_capture"] += capture_clock_ns
    _, next_edge = _event(compile_fabric(config), access)
    assert (next_edge["first_beat_s"] - read["first_beat_s"]) * 1e9 == pytest.approx(capture_clock_ns)
    fabric = json.loads(json.dumps(installed.meta["fabric"]))
    installed_pins = fabric["memory"]["hbm"]["memory_interface"]["hbm3_pins"]
    for field in ("valid_by_after_rl_ns", "sample_after_rl_ns"):
        assert installed_pins["read"][field] == pytest.approx(pins["read"][field] + .002)
    rendered_evidence = installed_pins["installed_timing"]["evidence"]
    assert rendered_evidence["stack_ns"]["wdqs_to_ck_min"] == .001
    assert rendered_evidence["stack_ns"]["wdqs_to_ck_max"] == .002
    assert rendered_evidence["host_ns"]["read_capture"] == .5
    assert rendered_evidence["route_ns"]["read_transit"] == .12
    _print_memory_controllers(fabric)
    console = capsys.readouterr().out
    assert evidence["source"] in console
    assert "Nominal WDQS/2 to CK 0 ns" in console
    assert "Installed WDQS/2 to CK [+0.001, +0.002] ns" in console
    for label, group in (("Host", "host_ns"), ("Route", "route_ns")):
        line = next(line for line in console.splitlines() if line.startswith(f"      {label} timing "))
        for field, value in rendered_evidence[group].items():
            assert f"{field} {value:.9g} ns" in line
    assert "latency_ns 0.62 ns" in console
    evidence["route_ns"]["read_open_loss"] = pins["read"]["centered_window_margin_ns"]
    with pytest.raises(ValueError, match=r"\(read_setup_ns\)"):
        compile_fabric(config)
    evidence["route_ns"]["read_open_loss"] = .01
    evidence["route_ns"]["read_close_loss"] = pins["read"]["centered_window_margin_ns"]
    with pytest.raises(ValueError, match=r"\(read_hold_ns\)"):
        compile_fabric(config)
    _drop_route_scoped_captures(config["tiers"][-1])
    config["tiers"][-1]["length_mm"] = 8
    with pytest.raises(ValueError, match="match the compiled host"):
        compile_fabric(config)


def test_hbm3_installed_timing_binds_authored_controller_and_console(capsys):
    from vlsr.cli import _print_memory_controllers
    from vlsr.fabric import compile_fabric

    config, nominal, evidence = _hbm3_installed_config()
    authored = {"clock_ghz": .5, "request_cycles": 3, "response_cycles": 2,
                "request_bytes": 8, "memory_side_links": 1, "source": "Controller queue stage specification."}
    config["tiers"][-1]["controller_pipeline"] = authored
    installed = compile_fabric(config)
    tier = installed.memory[-1]
    controller = tier.controller_pipeline
    assert {field: controller[field] for field in authored} == authored
    assert "qualification" not in controller
    sample = nominal["read"]["sample_after_rl_ns"] + .002
    assert controller["read_pin_sample_ns"] == pytest.approx(sample)
    assert evidence["source"] in controller["read_pin_source"]

    unbound = _tier(installed, "hbm", controller_pipeline=authored)
    with pytest.raises(ValueError, match="a read pin sample requires"):
        unbound.validate()
    burst = tier.dram_timing["organization"]["burst_bytes"]
    read = {"hbm": {"operand": LevelTraffic(read_bytes=burst)}}
    before, after = (
        next(stage for stage in memory_paths(hw, read)[0].stages if stage.name == "hbm read data")
        for hw in (unbound, installed)
    )
    assert (after.delay_s - before.delay_s) * 1e9 == pytest.approx(sample)
    assert (after.beat_s, after.stream_s) == (before.beat_s, before.stream_s)

    fabric = json.loads(json.dumps(installed.meta["fabric"]))
    described = fabric["memory"]["hbm"]
    assert described["controller_pipeline"] == controller
    assert described["memory_interface"]["hbm3_pins"]["read"]["sample_after_rl_ns"] == pytest.approx(sample)
    _print_memory_controllers(fabric)
    console = capsys.readouterr().out
    assert "hbm memory controller at 0.5 GHz. 3 request cycles, 2 response cycles." in console
    assert f"sample at RL + {sample:.9g} ns" in console
    assert evidence["source"] in console

    config["tiers"][-1]["controller_pipeline"] = {**authored, "read_pin_sample_ns": sample + .1}
    with pytest.raises(ValueError, match="a read pin sample requires"):
        compile_fabric(config)


def test_hbm3_refresh_limits_follow_die_density_and_stack_height():
    from vlsr.fabric import compile_fabric
    from vlsr.presets import preset_path
    from vlsr.spec import load_yaml

    config = load_yaml(preset_path("fabric_hbm"))
    timing = compile_fabric(config).memory[-1].dram_timing
    assert timing["timings_ns"]["tRFC_bank"] == pytest.approx(ceil(200 / timing["clock_ns"]) * timing["clock_ns"])
    assert timing["timings_ns"]["tREFI_bank_command"] == pytest.approx(3900 / 48)
    _drop_route_scoped_captures(config["tiers"][-1])
    config["tiers"][-1]["technology"] = "hbm3_24gib_8high"
    timing = compile_fabric(config).memory[-1].dram_timing
    assert timing["timings_ns"]["tRFC_all"] == pytest.approx(ceil(410 / timing["clock_ns"]) * timing["clock_ns"])
    assert timing["timings_ns"]["tRFC_bank"] == pytest.approx(ceil(240 / timing["clock_ns"]) * timing["clock_ns"])
    assert timing["timings_ns"]["tREFI_bank_command"] == pytest.approx(3900 / 32)
    assert timing["timings_ns"]["tRREFD"] == pytest.approx(ceil(8 / timing["clock_ns"]) * timing["clock_ns"])
    assert timing["device_array_timing_budget"]


def test_hbm3_refresh_assertion_preserves_and_validates_authored_bank_cadence():
    from vlsr.dram_energy import refresh_power
    from vlsr.dram_temperature import apply_state
    from vlsr.dram_timing import dram_bandwidth, hbm3_refpb_rotation
    from vlsr.fabric import compile_fabric
    from vlsr.presets import preset_path
    from vlsr.spec import load_yaml

    config = load_yaml(preset_path("fabric_hbm"))
    overrides = config["tiers"][-1]["dram_timing_overrides"] = {
        "refresh_mode": "per_bank", "refresh_rate_multiplier": 2,
        "timings_ns": {"tREFI": 1920, "tREFI_bank_command": 30},
    }
    field = "memory.hbm.dram_timing.timings_ns.tREFI"
    assertion = {"value": 1800, "scope": "memory.hbm", "source": "Package refresh interval requirement"}
    config["asserted"] = {field: assertion}
    tier = compile_fabric(config).memory[-1]
    record = tier.dram_timing
    times = record["timings_ns"]
    assert times["tREFI"] == 1800
    assert times["tREFI_bank_command"] == 30
    assert record["timings_ns_inputs"]["tREFI"] == assertion["source"]
    assert record["timings_ns_inputs"]["tREFI_bank_command"] == "user-supplied override"
    rotation = hbm3_refpb_rotation(record, times, 2)
    assert (rotation.banks, rotation.rotation_clocks) == (48, 1008)
    thermal = {"refresh_rate_multiplier": 2, "timing_offsets_ns": {}}
    apply_state(tier, thermal, static_enabled=False)
    service = dram_bandwidth(tier)
    assert thermal["refresh_command_interval_ns"] == pytest.approx(15)
    assert thermal["refresh_command_fraction"] == pytest.approx(service["ns_per_burst"]["refresh_command_fraction"])
    assert thermal["refresh_blocked_fraction"] == pytest.approx(times["tRFC_bank"] / 720)
    assert service["refresh_blocked_fraction"] == pytest.approx(thermal["refresh_blocked_fraction"])
    energy = {"per_bank": {"banks_per_command": 1, "command_energy_pj": 100}}
    assert refresh_power(record, energy) == pytest.approx(32 * 100e-3 / 15)

    assertion["value"] = 1440
    assert compile_fabric(config).memory[-1].dram_timing["timings_ns"]["tREFI_bank_command"] == 30
    assertion["value"] = nextafter(1440, -inf)
    with pytest.raises(ValueError, match=r"asserted\.memory\.hbm.*tREFI_bank_command.*bank coverage"):
        compile_fabric(config)

    config["asserted"][f"{field}_bank_command"] = {**assertion, "value": 25}
    assert compile_fabric(config).memory[-1].dram_timing["timings_ns"]["tREFI_bank_command"] == 25

    del config["asserted"][f"{field}_bank_command"]
    del overrides["timings_ns"]["tREFI_bank_command"]
    assertion["value"] = 1800
    assert compile_fabric(config).memory[-1].dram_timing["timings_ns"]["tREFI_bank_command"] == 37.5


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
    # The allocated array budgets are charged, so they are estimated rather than open.
    assert event["status"] == "complete"
    assert event["unknown_stages"] == {}
    assert "memory.hbm.device_array_timing" in event["estimated_stages"]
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
    from vlsr.design import evaluate_config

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
    # The host PHY and device array delays are charged at labeled estimates, so the shipped path completes
    # and the console states each estimate.
    assert event["status"] == "complete"
    assert event["missing"] == []
    assert "Memory completion unavailable" not in console
    for key in ("launch_ck = 2 CK", "capture_ck = 3 CK"):
        assert f"Default assumption controller_interfaces.hbm3.host_phy.{key}" in console
    assert "memory.hbm.device_array_timing [not specified by the standard]" in console
    assert event["added_kernel_s"] > 0
    # Only a native mapper emits wave boundaries. The analytic mapper, the default where AccelForge is
    # not installed, has none to report, and the console must not claim any.
    if result["contraction_mapper"] == "accelforge":
        assert event["mapped_boundary_kernels"] > 0
        assert f"Native wave boundaries for {event['mapped_boundary_kernels']} kernels" in console
    else:
        assert result["contraction_mapper"] == "analytic" and event["mapped_boundary_kernels"] == 0
        assert "Native wave boundaries" not in console
    design["options"]["include_latency"] = False
    config.write_text(yaml.safe_dump(design))
    assert main(["design", str(config), "--json-out", str(output)]) == 0
    without = json.loads(output.read_text())
    assert without["constraints"]["memory_completion"]["status"] == "disabled"
    assert result["results"]["step_time_s"] > without["results"]["step_time_s"]
    assert result["constraints"]["bytes_moved_by_tier"] == without["constraints"]["bytes_moved_by_tier"]

    # The bonded port prices strobe distribution and the receiving FIFO separately.
    design["hardware"] = "fabric_direct_dram"
    design["options"]["include_latency"] = True
    config.write_text(yaml.safe_dump(design))
    assert main(["design", str(config), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    bonded = json.loads(output.read_text())["constraints"]["memory_completion"]
    assert bonded["status"] == "complete" and not bonded["missing"]
    assert {"links.dram_attachment.phy_endpoint", "links.dram_attachment.phy_clock_handoff",
            "memory.dram.controller_physical_implementation", "memory.dram.device_array_timing"} <= set(bonded["estimated"])
    assert "Estimated timing stages: " + ", ".join(bonded["estimated"]) in console

    for key in ("phy_endpoint.alignment_periods", "clock_handoff.receiving_cycles"):
        assert f"Default assumption attachments.hybrid_sedram.{key}" in console

    # A memory route the vendor does not publish has no basis for an estimate, so it stays open and named.
    design["hardware"] = "tenstorrent_wormhole_n150"
    design["placement"] = [{"class": "weight", "level": "gddr6"}]
    config.write_text(yaml.safe_dump(design))
    assert main(["design", str(config), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    unknown = json.loads(output.read_text())["constraints"]["memory_completion"]
    assert unknown["status"] == "incomplete"
    assert {"memory.gddr6.data_path", "memory.gddr6.request_path"} <= set(unknown["missing"])

    # No DMA or packet-release budget is supplied for this board link.
    del design["placement"]
    fixture = Path(__file__).parent / "fixtures" / "board_endpoint_range.yaml"
    design["hardware"] = yaml.safe_load(fixture.read_text())["hardware"]
    design["workload"]["parallelism"] = {"tp": 2}
    config.write_text(yaml.safe_dump(design))
    assert main(["design", str(config), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    unknown = json.loads(output.read_text())["constraints"]["memory_completion"]
    assert unknown["status"] == "incomplete"
    assert "links.fabric_between.mac_client_dma_and_intake" in unknown["missing"]
    assert "links.fabric_between.mac_client_framing_and_tail_completion" in unknown["missing"]
    assert all(key in console for key in unknown["missing"])
    # The open client stages belong to the collective link, not to local memory service.
    local, collective = unknown["local_memory"], unknown["collective"]
    assert collective["status"] == "incomplete"
    assert {"links.fabric_between.mac_client_dma_and_intake",
            "links.fabric_between.mac_client_framing_and_tail_completion"} <= set(collective["missing"])
    assert not set(local["missing"]) & set(collective["missing"])
    assert sorted({*local["missing"], *collective["missing"]}) == unknown["missing"]
    assert "Collective completion incomplete" in console
    assert "Open stages: " + ", ".join(collective["missing"]) in console


def test_mesh_collective_link_stages_are_reported_apart_from_local_memory(tmp_path, capsys):
    design = Path(__file__).resolve().parents[1] / "examples/design/sram_mesh_decode.yaml"
    config = tmp_path / "design.yaml"
    config.write_text(yaml.safe_dump(compact_decode(design)))
    output = tmp_path / "result.json"
    assert main(["design", str(config), "--json-out", str(output), "--detail"]) == 0
    console = capsys.readouterr().out
    constraints = json.loads(output.read_text())["constraints"]
    client = {"links.fabric_between.mac_client_dma_and_intake",
              "links.fabric_between.mac_client_framing_and_tail_completion"}
    # Both pipeline stages carry routed tensor-parallel traffic on the shared link, and the first stage also sends
    # the activation to the second. Per-rank collective paths are reported for each stage.
    stages = constraints["stage_constraints"]
    assert len(stages) == 2
    for stage in stages:
        path = stage["constraints"]["collective_path_per_rank"]["mesh_tensor_collective"]
        assert path["wire_bytes"] > 0 and path["seconds"] > 0
    send = stages[0]["constraints"]["collective_path_per_rank"]["mesh_pipeline_send"]
    assert send["wire_bytes"] > 0 and send["seconds"] > 0
    # The client stages are charged as estimates on the collective side. Local memory has no link stage.
    event = constraints["memory_completion"]
    assert event["status"] == "complete" and event["missing"] == []
    assert client <= set(event["estimated"])
    assert event["local_memory"] == {"status": "complete", "missing": []}
    assert event["collective"] == {"status": "complete", "missing": [], "estimated": event["estimated"]}
    for stage in stages:
        record = stage["constraints"]["memory_completion"]
        assert record["local_memory"] == event["local_memory"]
        assert client <= set(record["collective"]["estimated"])
    assert "Memory completion complete" in console
    assert "Local memory completion complete" in console
    assert "Collective completion complete" in console
    assert "      Estimated stages: " + ", ".join(event["collective"]["estimated"]) in console


def test_completion_sides_add_up_to_the_combined_record():
    local_gap = "memory.sram.controller_pipeline"
    local_charge = "links.sram_attachment.phy_endpoint"
    network_gap = "links.fabric_between.mac_client_dma_and_intake"
    network_charge = "links.fabric_between.mac_client_framing_and_tail_completion"
    # Without a link stage there is nothing to split.
    assert completion_sides({local_gap}, set(), set(), set()) == {}
    # A link crossed on a memory route is local memory, and the record still states both sides.
    assert completion_sides({local_gap}, {local_charge}, set(), set()) == {
        "local_memory": {"status": "incomplete", "missing": [local_gap], "estimated": [local_charge]},
        "collective": {"status": "complete", "missing": []},
    }
    sides = completion_sides({local_gap}, {local_charge, network_gap}, {network_gap}, {network_charge})
    # An estimate never stands beside the same stage left open.
    assert sides == {
        "local_memory": {"status": "incomplete", "missing": [local_gap], "estimated": [local_charge]},
        "collective": {"status": "incomplete", "missing": [network_gap], "estimated": [network_charge]},
    }
    estimated_only = completion_sides(set(), set(), set(), {network_charge})
    assert estimated_only["local_memory"] == {"status": "complete", "missing": []}
    assert estimated_only["collective"] == {"status": "complete", "missing": [], "estimated": [network_charge]}


def test_completion_summary_preserves_local_and_collective_stage_gaps():
    local_gap = "memory.sram.controller_pipeline"
    local_charge = "links.sram_attachment.phy_endpoint"
    network_gap = "links.fabric_between.mac_client_dma_and_intake"
    network_charge = "links.fabric_between.mac_client_framing_and_tail_completion"
    local = {"status": "incomplete", "missing": [local_gap], "estimated": [local_charge], "added_kernel_s": 1e-9,
             **completion_sides([local_gap], [local_charge], (), ())}
    collective = {
        "status": "incomplete", "missing": [network_gap], "estimated": [network_charge], "added_kernel_s": 2e-9,
        "local_memory": {"status": "complete", "missing": []},
        "collective": {"status": "incomplete", "missing": [network_gap], "estimated": [network_charge]},
    }
    summary = completion_summary((local, collective))
    assert summary["status"] == "incomplete"
    assert summary["missing"] == sorted([local_gap, network_gap])
    assert summary["estimated"] == sorted([local_charge, network_charge])
    assert summary["local_memory"] == {"status": "incomplete", "missing": [local_gap], "estimated": [local_charge]}
    assert summary["collective"] == collective["collective"]
    assert summary["added_kernel_s"] == pytest.approx(3e-9)
    # Summaries of summaries keep the same sides, as pipeline and serving records nest them.
    nested = completion_summary((summary, collective))
    assert {key: nested[key] for key in ("local_memory", "collective")} == {
        key: summary[key] for key in ("local_memory", "collective")}
    # Records without a link stage stay unsplit, and disabled timing reports no sides.
    unlinked = {"status": "incomplete", "missing": [local_gap], "added_kernel_s": 1e-9}
    assert "collective" not in completion_summary((unlinked,))
    disabled = {"status": "disabled", "missing": [], "added_kernel_s": 0.0}
    split = {**disabled, "local_memory": {"status": "complete", "missing": []},
             "collective": {"status": "complete", "missing": []}}
    assert "collective" not in completion_summary((disabled, split))


def test_link_stages_are_never_counted_as_local_memory_by_default():
    gap = "links.fabric_between.mac_client_dma_and_intake"
    interconnect = "system.interconnect.latency_us"
    # A producer that lists a link or interconnect stage without classifying it is rejected, whether the
    # stage is open or estimated, so no stage reaches the local memory side by omission.
    for record in ({"status": "incomplete", "missing": [gap], "added_kernel_s": 0.0},
                   {"status": "complete", "missing": [], "estimated": [gap], "added_kernel_s": 0.0},
                   {"status": "incomplete", "missing": [interconnect], "added_kernel_s": 0.0}):
        with pytest.raises(ValueError, match="without local memory and collective sides"):
            record_sides(record)
        with pytest.raises(ValueError, match="without local memory and collective sides"):
            completion_summary((record,))
    plain = {"status": "incomplete", "missing": ["memory.sram.controller_pipeline"], "added_kernel_s": 0.0}
    assert record_sides(plain) == (("memory.sram.controller_pipeline",), (), (), ())


def test_a_wire_record_lists_the_open_and_the_charged_stages_of_its_link_on_the_collective_side():
    from vlsr.memory_completion import collective_completion, link_stage_gaps

    # A link names its open stages and the stages its latency charges from labeled estimates, in its own
    # namespace. Ethernet circuits keep their estimates under the standard's detail.
    assert link_stage_gaps("state", ("cdr_lock_after_idle",),
                           {"timing_estimates": {"phy_protocol_completion": {}}}) == (
        ["links.state.cdr_lock_after_idle"], ["links.state.phy_protocol_completion"])
    assert link_stage_gaps("board", (), {"ethernet": {"timing_estimates": {"actual_endpoint_latency_ns": {}}}}) == (
        [], ["links.board.actual_endpoint_latency_ns"])
    assert link_stage_gaps("bare", (), None) == ([], [])
    # A wire with no open and no estimated stage adds no record.
    assert collective_completion([], []) is None
    # A wire charged only from estimates is complete, and its record still names them on the collective side.
    charged = collective_completion([], ["links.state.phy_protocol_completion"])
    assert charged == {"status": "complete", "missing": [], "estimated": ["links.state.phy_protocol_completion"],
                       "local_memory": {"status": "complete", "missing": []},
                       "collective": {"status": "complete", "missing": [],
                                      "estimated": ["links.state.phy_protocol_completion"]},
                       "added_kernel_s": 0.0}
    both = collective_completion(["links.state.cdr_lock_after_idle"], ["links.state.phy_protocol_completion"])
    assert both["collective"] == {"status": "incomplete", "missing": ["links.state.cdr_lock_after_idle"],
                                  "estimated": ["links.state.phy_protocol_completion"]}
    # Beside endpoint copies, the summary keeps the wire's stages on the collective side only.
    copies = {"status": "complete", "missing": [], "estimated": ["memory.sram.controller_physical_implementation"],
              "added_kernel_s": 0.0}
    summary = completion_summary((copies, both))
    assert summary["missing"] == ["links.state.cdr_lock_after_idle"]
    assert summary["estimated"] == ["links.state.phy_protocol_completion",
                                    "memory.sram.controller_physical_implementation"]
    assert summary["local_memory"] == {"status": "complete", "missing": [],
                                       "estimated": ["memory.sram.controller_physical_implementation"]}
    assert summary["collective"] == both["collective"]


def test_a_link_stage_on_a_memory_route_and_a_collective_is_listed_on_both_sides():
    shared = "links.fabric_between.phy_and_protocol_endpoint"
    local_gap = "memory.hbm.device_array_timing"
    # One link carries a memory route and a collective. Each side lists every open stage on its own paths,
    # and the combined record lists the shared stage once.
    sides = completion_sides({shared, local_gap}, (), {shared}, ())
    assert sides["local_memory"] == {"status": "incomplete", "missing": sorted([local_gap, shared])}
    assert sides["collective"] == {"status": "incomplete", "missing": [shared]}
    memory = {"status": "incomplete", "missing": sorted([local_gap, shared]), "added_kernel_s": 0.0,
              **completion_sides({shared, local_gap}, (), (), ())}
    wire = {"status": "incomplete", "missing": [shared], "added_kernel_s": 0.0,
            **completion_sides((), (), {shared}, ())}
    summary = completion_summary((memory, wire))
    assert summary["missing"] == sorted([local_gap, shared])
    assert summary["local_memory"] == sides["local_memory"]
    assert summary["collective"] == sides["collective"]
    # A stage estimated on one side and open on the other is open: it is not listed as estimated anywhere.
    charged = completion_sides((), {shared}, {shared}, ())
    assert charged["local_memory"] == {"status": "complete", "missing": []}
    assert charged["collective"] == {"status": "incomplete", "missing": [shared]}


def test_unpublished_collective_latency_is_an_open_collective_stage_without_latency():
    from vlsr.evaluate import evaluate
    from vlsr.ir import Op, Workload
    from vlsr.presets import resolve_hardware_path
    from vlsr.spec import hardware_from_dict

    latency = "system.interconnect.latency_us"
    hw = hardware_from_dict(yaml.safe_load(resolve_hardware_path("google_tpu_v6e").read_text()))
    op = Op("gather", "collective", "decode", 0.0, "bf16", collective="all_gather", collective_bytes=1e6)
    wl = Workload("ici", "decode", 1, 1, 1, [op], meta={
        "parallelism": {"tp": 4},
        "collectives": {"gather": {"axis": "tp", "group_size": 4, "payload_bytes": 1e6}},
    })
    report = evaluate(hw, wl, include_latency=False)
    record = report.memory_completion
    # Bandwidth-only timing still leaves the unpublished collective latency open. It is the collective side;
    # without latency no stage is charged at an estimate on either side.
    assert record["status"] == "incomplete"
    assert latency in record["missing"] and latency in record["unpublished"]
    assert record["collective"] == {"status": "incomplete", "missing": [latency]}
    assert latency not in record["local_memory"]["missing"]
    assert sorted({*record["local_memory"]["missing"], *record["collective"]["missing"]}) == record["missing"]
    assert "estimated" not in record and "estimated" not in record["local_memory"]
    console = StringIO()
    _print_memory_completion({"memory_completion": record}, file=console)
    assert "    Collective completion incomplete\n      Open stages: " + latency in console.getvalue()


def test_mapped_wave_positions_keep_late_operands_out_of_entry():
    from vlsr.mapped_timing import boundary_timing, compile_boundaries
    from vlsr.mappers.base import Panel, TilePlan
    from vlsr.spec import ComputeUnit, HardwareSpec, MemoryLevel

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
    from vlsr.mapped_timing import (DependencyPhase, MaterializedBarrier, OperandPath, WaveBoundary,
                                         boundary_timing)
    from vlsr.memory_completion import BeatStage, MemoryPath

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
    from vlsr.memory_completion import BeatStage, MemoryPath, path_tail, path_timing

    path = MemoryPath("output", "write", (
        BeatStage("request", 5e-9, 2e-9, 0, before_payload=True),
        BeatStage("device", 4e-9, 1e-9, 30e-9, command_can_precede_payload=True),
        BeatStage("response", 3e-9, 2e-9, 0),
    ), frozenset())
    assert path_tail(path) == pytest.approx(6e-9)
    assert path_tail(path) == path_timing(path, release_s=1e-6)[2]


def test_resident_vector_suffix_delays_output_without_materializing_a_shard():
    from vlsr.mapped_timing import DependencyPhase, OperandPath, WaveBoundary, boundary_timing
    from vlsr.memory_completion import BeatStage, MemoryPath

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
    assert "links.hbm_attachment.analog_phy_endpoint" in event["estimated_stages"]
    assert "links.hbm_attachment.analog_phy_endpoint" not in event["unknown_stages"]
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


def test_board_phy_charges_ieee_latency_allocation_and_trace():
    from vlsr.fabric import catalog
    from vlsr.presets import preset_path
    from vlsr.spec import load_yaml

    between = load_yaml(preset_path("fabric_hbm"))["system"]["between"]
    medium = catalog()["attachments"][between["attachment"]]
    declared = between["endpoint_characterization"]
    endpoint_ns = declared["actual_endpoint_latency_ns"]["value"]
    client_ns = declared["client_dma_latency_ns"]["value"] + declared["client_tail_latency_ns"]["value"]
    hw = load_hw("fabric_hbm")
    buffered = load_hw("fabric_hbm", overrides={"timing_pipeline": "buffered"})
    compact_port, buffered_port = hw.links["fabric_between"], buffered.links["fabric_between"]
    circuit = hw.meta["fabric"]["link_circuits"]["fabric_between"]
    allocation = circuit["sublayer_delay_limits_ns"]
    assert circuit["ethernet"] == medium["ethernet"]
    assert circuit["matched_link_standard_max_ns"] == pytest.approx(sum(allocation.values()))
    # The registered endpoint design sits inside the IEEE allocation left after channel flight.
    assert 0 < endpoint_ns <= circuit["endpoint_budget_ns"]
    velocity = medium["propagation_mm_per_ns"]
    flight_ns = medium["reference_route_mm"] / velocity
    assert circuit["modeled_channel_flight_ns"] == pytest.approx(flight_ns)
    estimate = circuit["timing_estimates"]["actual_endpoint_latency_ns"]
    alignment_ns = estimate["components_ns"]["receive_alignment"]
    # Three 66-bit block periods at 10.3125 GBd for clock recovery, elastic buffering and deskew.
    assert alignment_ns == pytest.approx(3 * 66 / 10.3125)
    assert estimate["charged_ns"] == pytest.approx(endpoint_ns + alignment_ns)
    assert estimate["physical_range_ns"] == pytest.approx([endpoint_ns, circuit["endpoint_budget_ns"]])
    assert compact_port.latency_ns == pytest.approx(endpoint_ns + alignment_ns + client_ns + flight_ns)
    assert buffered_port.latency_ns == compact_port.latency_ns
    power = circuit["complete_link_estimate"]
    assert power["classification"] == "engineering estimate"
    assert compact_port.energy_pj_per_bit == power["applied"]["energy_pj_per_bit"] > 0
    assert compact_port.leakage_w_per_lane == power["applied"]["leakage_w_per_lane"] > 0
    assert buffered_port.energy_pj_per_bit == compact_port.energy_pj_per_bit
    length = 2 * medium["reference_route_mm"]
    longer = load_hw("fabric_hbm", patch={"system": {"between": {"length_mm": length}}})
    assert longer.links["fabric_between"].latency_ns == pytest.approx(endpoint_ns + alignment_ns + client_ns + length / velocity)
    beyond = 1.01 * allocation["pmd_an_and_channel"] * velocity
    with pytest.raises(ValueError, match="backplane flight"):
        load_hw("fabric_hbm", patch={"system": {"between": {"length_mm": beyond}}})


def test_unsourced_sram_and_carrier_endpoints_charge_labeled_estimates_when_used():
    from vlsr.evaluate import _board_static_power

    stacked = load_hw("fabric_hbm", overrides={
        "tiers.sram.attachment": "hybrid_sram", "tiers.sram.size": "2MiB",
    })
    access = {"sram": {"operand": LevelTraffic(read_bytes=32)}}
    _, local = _event(stacked, access)
    assert "links.sram_attachment.phy_endpoint" not in local.get("unknown_stages", ())
    assert "links.sram_attachment.phy_endpoint" in local["estimated_stages"]

    derived = load_hw("fabric_hbm", overrides={
        "tiers.sram.attachment": "hybrid_sram_short", "tiers.sram.size": "2MiB",
    })
    clock = derived.links["sram_attachment"].transfer_clock_ghz
    assert clock > 0
    _, local_derived = _event(derived, access)
    assert "links.sram_attachment.phy_clock_handoff" not in local_derived.get("unknown_stages", ())
    assert "links.sram_attachment.phy_clock_handoff" in local_derived["estimated_stages"]
    handoff = derived.meta["fabric"]["link_circuits"]["sram_attachment"]["timing_estimates"]["phy_clock_handoff"]
    assert handoff["charged_ns"] == pytest.approx(handoff["receiving_cycles"] / clock)

    carrier = load_hw("fabric_hbm_hybrid_cache", overrides={"carrier_link.attachment": "hybrid_sram"})
    _, remote = _event(carrier, access)
    stages = {"links.carrier_bond.phy_endpoint", "links.carrier_bond.carrier_link_clock_handoff"}
    assert not stages & set(remote.get("unknown_stages", ()))
    assert stages <= set(remote["estimated_stages"])
    circuits = carrier.meta["fabric"]["link_circuits"]["carrier_bond"]
    boundary = circuits["clock_boundary"]
    assert boundary["charged_stage"] == "carrier_link_clock_handoff"
    assert "Endpoint clock relationship" in boundary["physical_uncertainty"]
    charged = circuits["timing_estimates"]
    assert charged["carrier_link_clock_handoff"]["classification"] == "engineering estimate"
    charged_ns = charged["carrier_link_clock_handoff"]["charged_ns"] + charged["phy_endpoint"]["charged_ns"]
    assert charged_ns > 0
    measurements = {field: {"value": value, "source": "Controlled endpoint fixture", "scope": "carrier_link"}
                    for field, value in {"endpoint_path_latency_ns": 8, "clock_handoff_latency_ns": 2,
                                         "leakage_w_per_lane": 0.125}.items()}
    measured = load_hw("fabric_hbm_hybrid_cache", overrides={
        "carrier_link.attachment": "hybrid_sram", "carrier_link.endpoint_characterization": measurements,
    })
    assert measured.links["carrier_bond"].latency_ns == pytest.approx(10)
    _, standby, total, *_ = _board_static_power(measured, None, True, [])
    _, _, unmeasured_total, *_ = _board_static_power(carrier, None, True, [])
    bond_standby = 2 * measured.links["carrier_bond"].lanes * 0.125
    assert standby["static:link:carrier_bond"] == pytest.approx(bond_standby)
    assert total - unmeasured_total == pytest.approx(bond_standby)
    _, remote_measured = _event(measured, access)
    # Sourced endpoint inputs replace the estimates instead of adding to them.
    for listed in ("unknown_stages", "estimated_stages"):
        assert not any(stage.startswith("links.carrier_bond.") for stage in remote_measured.get(listed, ()))


def test_wafer_router_pipeline_is_charged_per_forwarding_hop():
    from collections import deque

    from vlsr.wafer import WaferTraffic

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
    tier = next(level for level in hw.memory if level.name == "dram")
    window = hw.meta["fabric"]["memory"]["dram"]["read_window"]
    assert tier.latency_ns is None
    assert "memory.bonded_dram.service_latency_ns" not in hw.meta.get("default_assumptions", {})
    assert window["known_read_completion_s"] > 0
    # The device array budgets are charged and stay disclosed as estimated, apart from open stages.
    assert "memory.dram.device_array_timing" not in window["missing"]
    assert "memory.dram.device_array_timing" in window["estimated"]
    assert "Device service is unresolved" in window["scope"]
    _, event = _event(hw, {"dram": {"operand": LevelTraffic(read_bytes=16)}})
    assert "memory.dram.device_array_timing" not in event["unknown_stages"]
    assert "memory.dram.device_array_timing" in event["estimated_stages"]


def test_sourced_bonded_attachment_timing_reaches_memory_completion():
    for preset, tier, link, declaration, handoff in (
        ("fabric_direct_dram", "dram", "dram_attachment", "tiers.dram", "phy_clock_handoff"),
        ("fabric_hbm_hybrid_cache", "hbm", "carrier_bond", "carrier_link", "carrier_link_clock_handoff"),
    ):
        path = f"{declaration}.endpoint_characterization"
        access = {tier: {"operand": LevelTraffic(read_bytes=32)}}
        measurement = {"source": "Controlled endpoint fixture", "scope": f"{link} reference planes"}
        endpoint = {"endpoint_path_latency_ns": {**measurement, "value": 8}}
        measured = {**endpoint, "clock_handoff_latency_ns": {**measurement, "value": 2}}
        baseline = load_hw(preset)
        partial = load_hw(preset, overrides={path: endpoint})
        complete = load_hw(preset, overrides={path: measured})

        # A stage left open by the sourced inputs keeps its labeled estimate; a sourced stage replaces it.
        estimated_handoff = partial.meta["fabric"]["link_circuits"][link]["timing_estimates"][handoff]["charged_ns"]
        assert estimated_handoff > 0
        assert partial.links[link].latency_ns == pytest.approx(8 + estimated_handoff)
        assert complete.links[link].latency_ns == pytest.approx(10)
        _, before = _event(baseline, access)
        _, pending = _event(partial, access)
        _, after = _event(complete, access)
        endpoint_stage = f"links.{link}.phy_endpoint"
        handoff_stage = f"links.{link}.{handoff}"
        assert not {endpoint_stage, handoff_stage} & set(before.get("unknown_stages", ()))
        assert {endpoint_stage, handoff_stage, f"memory.{tier}.device_array_timing"} <= set(before["estimated_stages"])
        assert set(pending.get("unknown_stages", ())) == set(before.get("unknown_stages", ()))
        assert handoff_stage in pending["estimated_stages"] and endpoint_stage not in pending["estimated_stages"]
        assert not {endpoint_stage, handoff_stage} & set(after.get("estimated_stages", ()))
        assert set(after.get("unknown_stages", ())) == set(before.get("unknown_stages", ()))
        for hw, delay_ns in ((partial, 8 + estimated_handoff), (complete, 10)):
            stage = next(stage for path in memory_paths(hw, access) for stage in path.stages
                         if stage.name == f"return {link}")
            assert stage.delay_s * 1e9 == pytest.approx(delay_ns)
        circuits = complete.meta["fabric"]["link_circuits"][link]
        assert circuits["characterized_inputs"] == measured
        assert "missing_stage" not in circuits["clock_boundary"]
        for field in ("latency_ns", "request_latency_ns", "write_latency_ns"):
            assertion = {f"links.{link}.{field}": {"value": 0, "source": "Timing override fixture", "scope": "design"}}
            patch = {"asserted": assertion}
            assert getattr(load_hw(preset, patch=patch).links[link], field) == 0
            for characterization in (endpoint, measured, {"clock_handoff_latency_ns": measured["clock_handoff_latency_ns"]}):
                with pytest.raises(ValueError, match=rf"asserted\.links\.{link}\.{field}: conflicts with endpoint_characterization"):
                    load_hw(preset, overrides={path: characterization}, patch=patch)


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
    from vlsr.evaluate import _Kernel, _kernel_terms
    from vlsr.spec import HardwareSpec, MemoryLevel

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
    from vlsr.evaluate import _Kernel, _schedule
    from vlsr.spec import ComputeUnit, HardwareSpec, MemoryLevel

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
    from vlsr.design import inspect_config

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
    from vlsr.memory_completion import _device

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
    from vlsr.dram_timing import busiest_direction_bursts, dram_bandwidth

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

    from vlsr.evaluate import evaluate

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

    from vlsr.evaluate import evaluate, set_path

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
    from vlsr.backends import register_backend
    from test_evaluate_helpers import gemm, toy_hw, wl_of

    from vlsr.evaluate import evaluate, set_path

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


def _dram_bound_hbm():
    hw = load_hw("fabric_hbm", patch={"clock_domains": {"mode": "shared"}})
    tier = next(m for m in hw.memory if m.name == "hbm")
    host = hw.link("logic_controller_to_bank")
    # Keep this timing fixture device-bound. Allow twice the peak data rate
    # on the host link so commands and data can both traverse it.
    lanes = ceil(2 * tier.bandwidth_bytes_per_s * host.lanes / host.bandwidth_bytes_per_s)
    return replace(hw, links={**hw.links, host.name: replace(host, lanes=lanes)})


def test_timed_dram_stream_keeps_its_path_latency():
    from vlsr.ir import Access, Op, Tensor, Workload
    from vlsr.evaluate import evaluate

    weights = Tensor("w", "weight", 64 * 2**20, "bf16")
    out = Tensor("y", "activation", 4096, "bf16", shared_across_batch=False)
    read = Op("stream", "vector", "decode", 0.0, "bf16", (Access(weights, weights.bytes), Access(out, 0.0, out.bytes)))
    wl = Workload("stream", "decode", 1, 1, 1, [read])
    hw = _dram_bound_hbm()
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
    hw = _tier(_dram_bound_hbm(), "hbm", initial_row_state=row_state)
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


def test_unstated_request_packet_opens_the_infinity_cache_read():
    base = load_hw("amd_mi300x")
    controller = next(tier for tier in base.memory if tier.name == "infinity_cache").controller_pipeline
    hw = _tier(base, "infinity_cache",
               controller_pipeline={key: value for key, value in controller.items() if key != "request_bytes"})
    field = "memory.infinity_cache.controller_pipeline.request_bytes"
    read = _probe(hw, "infinity_cache", "read", 64)
    assert field in read["unknown_stages"] and read["status"] == "incomplete"
    write = _probe(hw, "infinity_cache", "write", 64)
    assert field not in write["unknown_stages"]


@pytest.mark.parametrize("direction,device_ns", [("read", 33.125), ("write", 16.875)])
def test_device_timing_with_its_burst_charges_no_burst_on_a_tier_without_column_commands(direction, device_ns):
    hw = load_hw("nvidia_b200")
    tier = next(tier for tier in hw.memory if tier.name == "hbm")
    # The same device timing, through burst completion, on a tier that issues no column commands:
    # the burst inside the device timing is charged there once, and the data link adds no burst.
    controller = {key: value for key, value in tier.controller_pipeline.items()
                  if key not in ("column_commands", "column_burst_bytes")}
    event = _probe(_tier(hw, "hbm", controller_pipeline=controller), "hbm", direction, 32)
    label = "return" if direction == "read" else "write"
    stages = {stage["component"]: stage for stage in event["stages"]}
    assert stages[f"{label} hbm_phy data"]["beat_service_s"] == 0

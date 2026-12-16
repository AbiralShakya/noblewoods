"""Causal path constraints and missing-timing diagnostics."""

from dataclasses import replace
import json
from math import ceil, inf, nextafter, ulp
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


def test_scoped_memory_paths_reprice_traffic_hardware_and_clocks():
    from noblewoods.backends.builtin import Fields
    from noblewoods.memory_completion import _walk, charge_paths
    from noblewoods.memory_pricing import memory_pricing_scope
    from noblewoods.spec import HardwareSpec, MemoryLevel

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
    from noblewoods.backends.builtin import Fields
    from noblewoods.memory_pricing import memory_pricing_scope, memory_route_snapshot
    from noblewoods.spec import HardwareSpec, LinkModel, MemoryLevel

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
    from noblewoods import memory_pricing as pricing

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
    from noblewoods import backends, mappers
    from noblewoods.mappers import base

    assert backends.native_registrations()
    assert mappers.native_registrations()
    with monkeypatch.context() as patch:
        patch.setitem(base._MAPPERS, "analytic", lambda **kwargs: None)
        assert not mappers.native_registrations()
    monkeypatch.setitem(backends._REG["memory"], "fields", lambda **kwargs: None)
    assert not backends.native_registrations()


def _mutable_priced_route():
    from noblewoods.spec import HardwareSpec, LinkModel, MemoryLevel

    data = LinkModel("data", "noc", 1, lanes=8, lane_rate_gbps=8, wires_per_bit=1, latency_ns=1)
    tier = MemoryLevel("remote", 4096, 8e9, 1, link=("data",), request_path=("request",),
                       access_granularity_bytes=32, stream_efficiency=1, latency_ns=2, io_included=False)
    return HardwareSpec("mutable route", [], [tier], {"data": data, "request": replace(data, name="request")},
                        meta={"closed_serial_routes": True})


@pytest.mark.parametrize("extension", ["mapper", "backend"])
def test_late_registry_callback_reads_live_route(monkeypatch, extension):
    from noblewoods import backends, memory_pricing as pricing
    from noblewoods.backends.builtin import Fields
    from noblewoods.mappers import base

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

    from noblewoods import design, memory_pricing as pricing
    from noblewoods.backends.builtin import Fields
    from noblewoods.fixed_plan import capture_product, fixed_evaluation
    from noblewoods.mappers import base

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
    from noblewoods.backends.builtin import Fields
    from noblewoods.mappers import base
    from noblewoods.memory_pricing import memory_pricing_scope, memory_route_snapshot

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
    from noblewoods.memory_pricing import memory_pricing_scope
    from noblewoods.spec import HardwareSpec, MemoryLevel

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

    from noblewoods import memory_pricing
    from noblewoods.backends.builtin import Fields
    from noblewoods.spec import HardwareSpec, MemoryLevel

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


def test_declared_request_route_limits_untimed_memory_delivery():
    from noblewoods.backends.builtin import Fields
    from noblewoods.floorplan_traffic import link_bytes
    from noblewoods.physical_floor import transfer_memory_floor
    from noblewoods.serving_transport import copy_energy_parts
    from noblewoods.spec import HardwareSpec, LinkModel, MemoryLevel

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
    from noblewoods.cli import _print_memory_controllers
    from noblewoods.fabric import compile_fabric
    from noblewoods.presets import preset_path
    from noblewoods.spec import load_yaml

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
    from noblewoods.fabric import compile_fabric
    from noblewoods.presets import preset_path
    from noblewoods.spec import load_yaml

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
    from noblewoods.cli import _print_memory_controllers
    from noblewoods.fabric import compile_fabric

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
    from noblewoods.cli import _print_memory_controllers
    from noblewoods.fabric import compile_fabric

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
    from noblewoods.fabric import compile_fabric
    from noblewoods.presets import preset_path
    from noblewoods.spec import load_yaml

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
    from noblewoods.dram_energy import refresh_power
    from noblewoods.dram_temperature import apply_state
    from noblewoods.dram_timing import dram_bandwidth, hbm3_refpb_rotation
    from noblewoods.fabric import compile_fabric
    from noblewoods.presets import preset_path
    from noblewoods.spec import load_yaml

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
    # The host PHY and device array delays are charged at labeled estimates, so the shipped path completes
    # and the console states each estimate.
    assert event["status"] == "complete"
    assert event["missing"] == []
    assert "Memory completion unavailable" not in console
    for key in ("launch_ck = 2 CK", "capture_ck = 3 CK"):
        assert f"Default assumption controller_interfaces.hbm3.host_phy.{key}" in console
    assert "memory.hbm.device_array_timing [not specified by the standard]" in console
    assert event["added_kernel_s"] > 0
    assert event["mapped_boundary_kernels"] > 0
    assert f"Native wave boundaries for {event['mapped_boundary_kernels']} kernels" in console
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
    design["hardware"] = "amd_mi300x"
    design["placement"] = [{"class": "weight", "level": "hbm3"}]
    config.write_text(yaml.safe_dump(design))
    assert main(["design", str(config), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    unknown = json.loads(output.read_text())["constraints"]["memory_completion"]
    assert unknown["status"] == "incomplete"
    assert {"memory.hbm3.data_path", "memory.hbm3.request_path"} <= set(unknown["missing"])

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
    from noblewoods.fabric import catalog
    from noblewoods.presets import preset_path
    from noblewoods.spec import load_yaml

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
    from noblewoods.evaluate import _board_static_power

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


def _dram_bound_hbm():
    hw = load_hw("fabric_hbm", patch={"clock_domains": {"mode": "shared"}})
    tier = next(m for m in hw.memory if m.name == "hbm")
    host = hw.link("logic_controller_to_bank")
    # Keep this timing fixture device-bound. Allow twice the peak data rate
    # on the host link so commands and data can both traverse it.
    lanes = ceil(2 * tier.bandwidth_bytes_per_s * host.lanes / host.bandwidth_bytes_per_s)
    return replace(hw, links={**hw.links, host.name: replace(host, lanes=lanes)})


def test_timed_dram_stream_keeps_its_path_latency():
    from noblewoods.ir import Access, Op, Tensor, Workload
    from noblewoods.evaluate import evaluate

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

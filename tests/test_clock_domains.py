"""Clock ceiling and handoff conservation at the evaluator boundary."""

from copy import deepcopy
from dataclasses import replace
from math import ceil
import json

import pytest

from vlsr.backends import hotspot
from vlsr.clock_domains import ASYNC_FIFO, COMPONENT_PREFIX, CONTROL, HANDSHAKE, bridge_component, handoffs
from vlsr.evaluate import evaluate
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.mappers.accelforge import accelforge_available
from vlsr.mappers.base import LevelTraffic
from vlsr.spec import hardware_from_dict
from vlsr.thermal_leakage import POWER_ACCOUNTING_TOL

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


def _carrier_clock_hardware(*, packages=1):
    from vlsr.fabric import catalog
    from vlsr.run import load_hw
    from silicon.links import characterize_link_detailed
    from test_dram_energy_paths import _reference_dram_circuit

    # Populate the power inputs for the clock and thermal experiments on the
    # carrier geometry. The packaged preset retains its evidence coverage.
    overrides = {"system.packages": packages, "tiers.hbm.instances": 1}
    if packages == 1:
        overrides["system.between"] = None
    else:
        overrides.update({"system.between.topology": "ring", "system.between.links_per_chip": 1})
    asserted = {
        "memory.hbm.dram_circuit": {
            "scope": "memory.hbm", "value": _reference_dram_circuit(),
            "source": "Circuit fixture for clock and thermal accounting.",
        },
    }
    bond = load_hw("fabric_hbm_hybrid_cache", overrides=overrides, patch={"asserted": asserted}).links["carrier_bond"]
    attachments = catalog()["attachments"]
    pitch = attachments[attachments["hybrid_sram_short"]["pad_geometry"]]["pitch_um"]
    circuit, _ = characterize_link_detailed(
        bond.name, "45nm_freepdk45_vtl", bond.kind, pitch_um=pitch, compact_sizing=True,
    )
    # The preset declares full carrier standby unpublished. The fixture asserts the compact
    # bond circuit's lane leakage through the general mechanism, so reports label it asserted.
    asserted["links.carrier_bond.leakage_w_per_lane"] = {
        "scope": "links.carrier_bond", "value": circuit.leakage_w_per_lane,
        "source": "Compact FreePDK45 bond-circuit leakage fixture for clock and thermal accounting.",
    }
    if packages > 1:
        # 40GBASE-KR4 does not specify installed port idle; state a synthetic standby for the scale-out ports.
        from conftest import SYNTHETIC_LINK_STANDBY_W_PER_LANE

        asserted["links.fabric_between.leakage_w_per_lane"] = {
            "scope": "links.fabric_between", "value": SYNTHETIC_LINK_STANDBY_W_PER_LANE,
            "source": "Synthetic scale-out port standby for clock and thermal accounting.",
        }
    return load_hw("fabric_hbm_hybrid_cache", overrides=overrides, patch={"asserted": asserted})


def hardware():
    return {
        "name": "clocked experiment",
        "tech": "45nm",
        "compute": [
            {"name": "arithmetic", "kind": "vector", "count": 1, "freq_ghz": 0.4, "rate_ceiling_ghz": 0.4,
             "flops_per_cycle": 4, "energy_pj_per_flop": 1, "executes": ["vector"], "source": "Exercise input."},
        ],
        "memory": [
            {"name": "scratch", "technology": "sram", "capacity": "8KiB", "bandwidth": "16GB/s",
             "energy_pj_per_bit": 1, "stream_efficiency": 1, "access_granularity_bytes": 16,
             "controller_pipeline": {"clock_ghz": 0.4, "request_cycles": 1, "response_cycles": 1,
                                     "source": "Exercise input."}},
        ],
    }


def workload():
    data = Tensor("data", "activation", 64, "fp32")
    op = Op("add", "vector", "decode", 64, "fp32", accesses=(Access(data, read_bytes=64, write_bytes=32),))
    return Workload("stream", "decode", 1, 1, 1, [op])


@pytest.mark.parametrize("latency", [False, True])
def test_shared_clock_preserves_evaluator_numbers(latency):
    raw = {**hardware(), "clock_domains": {"mode": "shared"}}
    baseline = evaluate(hardware_from_dict(raw), workload(), include_latency=latency, provenance=False).to_dict()
    raw["clock_domains"] = {"domains": {"common": {"members": ["compute:arithmetic", "controller:scratch"]}}}
    candidate = evaluate(hardware_from_dict(raw), workload(), include_latency=latency, provenance=False).to_dict()
    assert candidate.pop("clock_domains")["crossings"] == []
    if latency:
        def first_access_clocks(result):
            return [clock for row in result["fixed_operation_time"]["memory_first_access"]["events"]
                    for clock in row["clocks_ghz"]]

        shared_clocks = first_access_clocks(baseline)
        synchronous_clocks = first_access_clocks(candidate)
        for shared, synchronous in zip(shared_clocks, synchronous_clocks, strict=True):
            assert shared["domain"] == "memory"
            assert synchronous["domain"] == "logic"
            assert synchronous["frequency"] == shared["frequency"]
            synchronous["domain"] = shared["domain"]
    assert candidate == baseline


def test_every_word_pays_once_and_crossing_cannot_speed_up_service():
    raw = {**hardware(), "clock_domains": {"mode": "shared"}}
    baseline = evaluate(hardware_from_dict(raw), workload(), include_latency=False, provenance=False)
    raw["clock_domains"] = {"crossing": "four_phase_handshake"}
    separate = hardware_from_dict(raw)
    report = evaluate(separate, workload(), include_latency=False, provenance=False)
    pair = ("compute:arithmetic", "controller:scratch")
    control_key = (*pair, CONTROL)
    key = bridge_component(pair)
    bridge = separate.meta["_clock_bridges"][pair]
    serial_control = separate.meta["_clock_bridges"][control_key]
    assert handoffs(separate, {"scratch": {"data": LevelTraffic(read_bytes=64, write_bytes=32)}},
                    ("arithmetic",)) == {pair: 6, control_key: 4}
    # The declared handshake serializes each lane's words over six periods of each 0.4 GHz clock;
    # control lanes are sized for the access request rate.
    assert bridge.parallel_words == 1 and serial_control.parallel_words > 1
    rounds = 6 + ceil(4 / serial_control.parallel_words)
    assert report.step_time_s - baseline.step_time_s == pytest.approx(rounds * (6 / 0.4 + 6 / 0.4) * 1e-9)
    assert report.energy_by_component[key] == pytest.approx(6 * bridge.send_pj * 1e-12)
    assert report.energy_by_component[bridge_component(control_key)] == pytest.approx(4 * serial_control.send_pj * 1e-12)
    assert report.energy_by_component["static"] > 0
    # The default keeps its payload and control costs separately attributable.
    raw["clock_domains"] = {}
    piped = hardware_from_dict(raw)
    fifo = evaluate(piped, workload(), include_latency=False, provenance=False)
    stream = piped.meta["_clock_bridges"][pair]
    control = piped.meta["_clock_bridges"][control_key]
    assert stream.style == ASYNC_FIFO
    assert baseline.step_time_s < fifo.step_time_s < report.step_time_s
    assert fifo.energy_by_component[key] == pytest.approx(12 * stream.send_pj * 1e-12)
    # The FIFO carries each 16 B request as two 8 B words.
    assert control.style == ASYNC_FIFO and control.word_bytes == 8
    assert fifo.energy_by_component[bridge_component(control_key)] == pytest.approx(8 * control.send_pj * 1e-12)
    raw["clock_domains"] = {"domains": {"slow": {"members": ["controller:scratch"], "clock_ghz": 0.2}}}
    slow = hardware_from_dict(raw)
    slower = evaluate(slow, workload(), include_latency=False, provenance=False)
    # A slower controller clock lengthens each FIFO group; the request lanes
    # widen so both clock pairs serve the 1 G requests/s of the 16 GB/s stream.
    slow_control = slow.meta["_clock_bridges"][control_key]
    assert slow_control.seconds() > control.seconds()
    for lanes in (serial_control, control, slow_control):
        words = 1 if lanes.style == HANDSHAKE else 2
        assert lanes.parallel_words / lanes.seconds() >= words * 1e9 * (1 - 1e-12)
        assert (lanes.parallel_words - 1) / lanes.seconds() < words * 1e9
    assert slower.ops[0].terms_s[bridge_component(pair)] > fifo.ops[0].terms_s[bridge_component(pair)]
    # Halving the scratch controller clock cannot shorten the step; the scratch
    # controller binds this workload, so it lengthens it.
    assert slower.step_time_s > fifo.step_time_s


def test_control_handshake_scales_only_the_throttled_endpoint():
    from vlsr.fixed_plan import capture_plan

    raw = hardware()
    raw["memory"][0]["controller_pipeline"]["clock_ghz"] = 0.3
    raw["clock_domains"] = {"crossing": HANDSHAKE}
    hw = hardware_from_dict(raw)
    nominal, plan = capture_plan(hw, workload(), include_latency=False, provenance=False)
    logic_factor = 0.5
    plan.operating_point = replace(plan.operating_point, clock=logic_factor, off_core=1.0)
    reduced = plan.replay(view="fixed_clock")

    logic, controller = "compute:arithmetic", "controller:scratch"
    component = bridge_component((logic, controller, CONTROL))
    crossing, = (row for row in nominal.clock_domains["crossings"] if row.get("component") == component)
    assert crossing["style"] == HANDSHAKE
    # The fixture reads four 16-byte blocks. Each group takes two request/ack
    # edges per endpoint, with two synchronizer cycles and one decision cycle per edge.
    groups = ceil(4 / crossing["parallel_words"])
    for report, factor in ((nominal, 1.0), (reduced, logic_factor)):
        clocks = {name: member["effective_ghz"] for domain in report.clock_domains["domains"].values()
                  for name, member in domain["members"].items()}
        logic_ghz = raw["compute"][0]["freq_ghz"] * factor
        controller_ghz = raw["memory"][0]["controller_pipeline"]["clock_ghz"]
        assert clocks[logic] == pytest.approx(logic_ghz)
        assert clocks[controller] == pytest.approx(controller_ghz)
        op, = report.ops
        assert op.terms_s[component] == pytest.approx(
            groups * 6 * (1 / logic_ghz + 1 / controller_ghz) * 1e-9, rel=1e-12, abs=0)


@pytest.mark.parametrize("invalid", [None, [], {"domains": {"x": {"members": "compute:arithmetic"}}},
    {"domains": {"x": {"members": ["compute:arithmetic"], "clock_ghz": True}}},
    {"domains": {"x": {"members": ["compute:arithmetic"], "clock_ghz": 0.5}}},
    {"domains": {"x": {"members": ["controller:unknown"]}}},
    {"domains": {"x": {"members": ["compute:arithmetic", "compute:arithmetic"]}}}])
def test_invalid_clock_declarations_name_the_field(invalid):
    raw = {**deepcopy(hardware()), "clock_domains": invalid}
    with pytest.raises(ValueError, match=r"hardware\.clock_domains"):
        hardware_from_dict(raw)


def test_two_handoffs_preserve_each_boundary_and_the_shared_clock_uses_neither():
    raw = hardware()
    raw["links"] = {
        "fabric": {"kind": "on_die", "energy_pj_per_bit": 1.0, "activity": 0.5,
                   "lanes": 128, "wires_per_bit": 1, "lane_rate_gbps": 0.4, "transfer_clock_ghz": 0.4},
    }
    raw["memory"][0].update(link=["fabric"], request_path=["fabric"], io_included=False)
    raw["memory"][0]["controller_pipeline"]["memory_side_links"] = 0
    raw["clock_domains"] = {}
    spec = hardware_from_dict(raw)
    access = {"scratch": {"input": LevelTraffic(read_bytes=31), "output": LevelTraffic(write_bytes=17)}}
    assert handoffs(spec, access, ("arithmetic",)) == {
        ("compute:arithmetic", "link:fabric"): 7,
        ("controller:scratch", "link:fabric"): 7,
        ("compute:arithmetic", "link:fabric", CONTROL): 4,
        ("controller:scratch", "link:fabric", CONTROL): 4,
    }
    raw["clock_domains"] = {"domains": {"together": {
        "members": ["compute:arithmetic", "controller:scratch", "link:fabric"],
    }}}
    assert handoffs(hardware_from_dict(raw), access, ("arithmetic",)) == {}


def test_example_exposes_same_clock_service_in_console_and_json(capsys):
    from pathlib import Path

    from vlsr.cli import main
    from vlsr.design import evaluate_config

    path = Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml"
    result = evaluate_config(path, detail=True)
    domains = result["constraints"]["clock_domains"]
    assert main(["design", str(path)]) == 0
    console = capsys.readouterr().out
    assert len(result["report"]["ops"]) == 1
    assert result["constraints"]["physical_floor"]["seconds"] <= result["results"]["step_time_s"]
    for name, domain in domains["domains"].items():
        assert f"Clock domain {name} at {domain['clock_ghz']:g} GHz" in console
    for crossing in domains["crossings"]:
        assert f"{crossing['bytes_per_s']:g} B/s" in console
        assert crossing["service_clock_basis"] == "nominal endpoint clocks"
        assert f"ns word service at {crossing['service_clock_basis']}" in console
    assert any(name.startswith("clock crossing ") for name in result["constraints"]["energy_j_per_rank"])



def test_clock_hardware_round_trip_keeps_requested_rates_and_handoffs():
    raw = hardware()
    raw["clock_domains"] = {"domains": {"slow": {"members": ["controller:scratch"], "clock_ghz": 0.2}}}
    hw = hardware_from_dict(raw)
    reloaded = hardware_from_dict(json.loads(json.dumps(hw.to_dict())))
    assert reloaded.memory == hw.memory
    assert reloaded.meta["_clock_bridges"] == hw.meta["_clock_bridges"]


@pytest.mark.parametrize("read,write", [(1, 0), (16, 0), (17, 0), (0, 33), (49, 31)])
def test_route_charges_each_directed_transfer_once(read, write):
    from math import ceil

    raw = hardware()
    raw["links"] = {
        "port": {"kind": "wire_2d", "energy_pj_per_bit": 1.0, "activity": 0.5,
                 "lanes": 128, "wires_per_bit": 1, "lane_rate_gbps": 0.4, "transfer_clock_ghz": 0.4},
    }
    raw["memory"][0].update(link=["port"], request_path=["port"], io_included=False)
    raw["memory"][0]["controller_pipeline"]["memory_side_links"] = 0
    raw["clock_domains"] = {}
    spec = hardware_from_dict(raw)
    counts = handoffs(spec, {"scratch": {"message": LevelTraffic(read_bytes=read, write_bytes=write)}},
                      ("arithmetic",))
    payload = ceil(read / 8) + ceil(write / 8)
    # Each 16 B request crosses as two 8 B words of the request FIFO.
    request = 2 * ceil(read / 16)
    paths = (("compute:arithmetic", "link:port"), ("controller:scratch", "link:port"))
    expected = dict.fromkeys(paths, payload)
    if request:
        expected.update({(*pair, CONTROL): request for pair in paths})
    assert counts == expected


@pytest.mark.parametrize("frequency", [0.2, 0.3, 0.4])
@pytest.mark.parametrize("latency", [False, True])
def test_adding_a_crossing_cannot_reduce_service_at_fixed_clocks(frequency, latency):
    raw = hardware()
    raw["compute"][0].update(freq_ghz=frequency, rate_ceiling_ghz=frequency)
    raw["memory"][0]["controller_pipeline"]["clock_ghz"] = frequency
    raw["clock_domains"] = {"domains": {"common": {"members": ["compute:arithmetic", "controller:scratch"]}}}
    one = evaluate(hardware_from_dict(raw), workload(), include_latency=latency, provenance=False)
    raw["clock_domains"] = {}
    two = evaluate(hardware_from_dict(raw), workload(), include_latency=latency, provenance=False)
    assert two.step_time_s > one.step_time_s
    assert two.system_energy_j > one.system_energy_j


def test_fabric_defaults_to_characterized_independent_groups():
    from pathlib import Path
    from vlsr.design import inspect_config
    from vlsr.spec import load_yaml

    example = Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml"
    raw = load_yaml(example)["hardware"]
    raw.pop("clock_domains")
    independent = inspect_config({"hardware": raw})["clock_domains"]
    clocks = {member: domain["clock_ghz"] for domain in independent["domains"].values()
              for member in domain["members"]}
    assert len(independent["domains"]) == 3
    assert clocks["memory:local"] == clocks["controller:local"] > clocks["compute:mxu"]
    assert {tuple(row["endpoints"]) for row in independent["crossings"]} == {
        ("compute:mxu", "controller:local"), ("compute:vpu", "controller:local"), ("compute:mxu", "compute:vpu")}
    raw["clock_domains"] = {"mode": "shared"}
    assert "clock_domains" not in inspect_config({"hardware": raw})



def test_asserted_clock_survives_independent_default_and_labels_derived_rate():
    raw = hardware()
    raw["asserted"] = {"units.arithmetic.clock_ghz": {
        "value": "0.2 GHz", "source": "Declared operating point.", "scope": "arithmetic",
    }}
    hw = hardware_from_dict(raw)
    assert hw.unit("arithmetic").freq_ghz == 0.2
    assert hw.meta["_clock_domains"]["compute:arithmetic"].ghz == 0.2
    receipt = hw.meta["asserted_inputs"]["units.arithmetic.clock_ghz"]
    assert receipt["derived_value"] == 0.4
    assert receipt["classification"] == "asserted (user)"


def test_powered_idle_follows_installed_compute_counts_and_clocks():
    from vlsr.design import inspect_config
    from vlsr.run import load_hw

    raw = {"extends": "fabric_sram_mesh", "system": {"packages": 1, "between": None}}
    baseline = load_hw(raw)
    raw["asserted"] = {"units.mxu.count": {
        "value": baseline.unit("mxu").count // 2, "source": "Declared array inventory.", "scope": "units.mxu",
    }}
    slow_clock = baseline.unit("vpu").freq_ghz / 2
    raw["clock_domains"] = {
        "crossing": HANDSHAKE,
        "domains": {
            "core": {"members": ["compute:mxu", "memory:local", "controller:local", "memory:sram", "controller:sram"]},
            "vector": {"members": ["compute:vpu"], "clock_ghz": slow_clock},
        },
    }
    changed = load_hw(raw)
    assert changed.unit("mxu").count * 2 == baseline.unit("mxu").count
    assert changed.unit("vpu").freq_ghz == slow_clock
    assert changed.unit("mxu").freq_ghz == baseline.unit("mxu").freq_ghz
    assert changed.unit("vpu").count == baseline.unit("vpu").count
    nominal_idle = baseline.meta["compute_powered_idle_w"]
    assert all(watts > 0 for watts in nominal_idle.values())
    assert changed.meta["compute_powered_idle_w"] == pytest.approx(
        {name: watts / 2 for name, watts in nominal_idle.items()})
    inspected = inspect_config({"hardware": raw})
    assert inspected["fabric"]["logic"]["powered_idle_w"] == changed.meta["compute_powered_idle_w"]
    replay = hardware_from_dict(json.loads(json.dumps(changed.to_dict())))
    assert replay.meta["compute_powered_idle_w"] == changed.meta["compute_powered_idle_w"]


@pytest.mark.parametrize("scope", ["step", "kernel"])
@pytest.mark.parametrize("declaration", ["installed_inventory", "per_cycle"])
def test_board_cap_scales_clocked_idle_without_hotspot(scope, declaration, characterized_test_fabric):
    from dataclasses import replace

    from vlsr.run import load_hw

    hw = load_hw("fabric_sram_mesh", overrides={
        "system.packages": 2, "system.between.topology": "ring", "system.between.links_per_chip": 1,
    })
    idle_by_unit = hw.meta["compute_powered_idle_w"]
    if declaration == "per_cycle":
        units = [replace(unit, clock_pj_per_cycle=idle_by_unit[unit.name] * 1e3 / (unit.freq_ghz * unit.count))
                 for unit in hw.compute]
        hw = replace(hw, compute=units, meta={**hw.meta, "compute_powered_idle_w": {}})
    options = {"pin": {"data": "sram"}, "include_latency": False, "provenance": False, "exclude_terms": ["thermal"]}
    nominal = evaluate(replace(hw, package=replace(hw.package, power_limit_w=None)), workload(), **options)
    idle = sum(idle_by_unit.values())
    cap = nominal.power_w - idle / 2
    package = replace(hw.package, power_limit_w=cap, power_limit_scope=scope)
    limited = evaluate(replace(hw, package=package), workload(), **options)
    assert nominal.feasible and limited.feasible
    assert limited.clock_limited_by == ["power limit"]
    assert limited.power_w == pytest.approx(cap)
    idle_slot = limited.thermal_detail["installed_idle"]
    assert idle_slot["installed_rank_slots"] == 2 and idle_slot["mapped_ranks"] == 1
    expected_idle = sum(joules for term, joules in limited.energy_by_component.items()
                        if term.startswith(("static", "clock:"))) / limited.step_time_s
    assert idle_slot["power_w"] == pytest.approx(expected_idle)
    for name, watts in idle_by_unit.items():
        factor = limited.effective_clock_ghz[name] / nominal.effective_clock_ghz[name]
        assert 0 < factor < 1
        key = f"clock:{name}"
        assert nominal.energy_by_component[key] / nominal.step_time_s == pytest.approx(watts)
        assert limited.energy_by_component[key] / limited.step_time_s == pytest.approx(watts * factor)



@pytest.mark.parametrize("scope", ["step", "kernel"])
def test_electrical_caps_price_both_fifo_endpoint_clocks(scope):
    hw = _carrier_clock_hardware()
    package = replace(hw.package, power_limit_w=None, power_limit_scope=scope)
    options = dict(pin={"data": "hbm"}, include_latency=False, provenance=False, exclude_terms=["thermal"])
    nominal = evaluate(replace(hw, package=package), workload(), **options)
    cap = nominal.power_w * 0.75
    limited = evaluate(replace(hw, package=replace(package, power_limit_w=cap)), workload(), **options)
    assert nominal.feasible and limited.feasible
    assert 0 < limited.throttle_factor < 1
    assert limited.power_w <= cap * (1 + 1e-8)
    frequencies = {member: row["effective_ghz"] for domain in limited.clock_domains["domains"].values()
                   for member, row in domain["members"].items()}
    bridges = hw.meta["_clock_bridges"]
    fifo_delta = 0.0
    for row in limited.clock_domains["crossings"]:
        endpoints = tuple(row["endpoints"])
        pair = (*endpoints, row["traffic"]) if "traffic" in row else endpoints
        bridge = bridges[pair]
        if not bridge.idle_clock_w:
            continue
        scale = sum(frequencies[port] for port in endpoints) / (bridge.source_ghz + bridge.destination_ghz)
        assert row["idle_clock_w"] == pytest.approx(bridge.idle_clock_w * scale)
        fifo_delta += bridge.idle_clock_w * (scale - 1)
    assert fifo_delta < 0
    initial_static_w = nominal.energy_by_component["static"] / nominal.step_time_s
    assert limited.energy_by_component["static"] / limited.step_time_s == pytest.approx(initial_static_w + fifo_delta)


@pytest.mark.parametrize("style", [HANDSHAKE, ASYNC_FIFO])
def test_vector_split_pays_for_remote_operands_and_results(style):
    from math import ceil

    raw = {**hardware(), "clock_domains": {"crossing": style}}
    raw["compute"][0]["vector_rates"] = {"add": 4}
    raw["compute"].append({**raw["compute"][0], "name": "exponential", "freq_ghz": 0.3,
                           "rate_ceiling_ghz": 0.3, "vector_rates": {"exp": 1}})
    wl = workload()
    from dataclasses import replace

    wl.ops[0] = replace(wl.ops[0], vector_ops={"add": 8, "exp": 8})
    hw = hardware_from_dict(raw)
    report = evaluate(hw, wl, include_latency=False, provenance=False)
    pair = ("compute:arithmetic", "compute:exponential")
    bridge = hw.meta["_clock_bridges"][pair]
    words = 2 * ceil(8 * 4 / bridge.word_bytes)  # Eight FP32 operands and eight FP32 results.
    component = bridge_component(pair)
    if style == ASYNC_FIFO:
        groups = ceil((words // 2) / bridge.parallel_words)
        fills = bridge.latency(reverse=False) + bridge.latency(reverse=True)
        stream = (groups - 1) * bridge.seconds()
        # The pipelined consumer starts on the first word: each directed stream fits in the
        # kernel's own time, so the crossing adds only its fills.
        own = max(seconds for name, seconds in report.ops[0].terms_s.items() if name != component)
        assert stream <= own
        assert report.ops[0].terms_s[component] == pytest.approx(fills)
        # Without compute-memory overlap the consumer waits for complete data: both streams add in sequence.
        serial = evaluate(hw, wl, include_latency=False, provenance=False, overlap=False)
        assert serial.ops[0].terms_s[component] == pytest.approx(2 * stream + fills)
        assert serial.energy_by_component[component] == pytest.approx(words * bridge.send_pj * 1e-12)
    else:
        assert report.ops[0].terms_s[component] == pytest.approx(words * bridge.seconds())
    assert report.energy_by_component[component] == pytest.approx(words * bridge.send_pj * 1e-12)


def test_declared_fabric_preserves_distinct_compute_ceilings():
    from pathlib import Path
    from vlsr.spec import load_yaml

    example = Path(__file__).resolve().parents[1] / "examples/design/rate_mixed_attention.yaml"
    raw = load_yaml(example)["hardware"]
    raw["clock_domains"] = {"mode": "independent"}
    raw["logic"]["compute"][1]["freq_ghz"] = 0.4
    hw = hardware_from_dict(raw)
    assert hw.unit("products").freq_ghz == 0.5
    assert hw.unit("elements").freq_ghz == 0.4
    assert {key for key in hw.meta["_clock_bridges"] if len(key) == 2} == {
        ("compute:elements", "controller:local"), ("compute:products", "controller:local")}


@pytest.mark.parametrize("style", [HANDSHAKE, ASYNC_FIFO])
def test_fused_intermediate_pays_one_crossing_at_fixed_rates(style):
    from math import ceil

    raw = {**hardware(), "clock_domains": {"crossing": style}}
    raw["memory"][0].pop("controller_pipeline")
    # Both units share scratch, so each states the issue rate that bounds its
    # crossing: 4 FLOPs per cycle as 4 two-operand adds. The gatherer is a copy
    # of the same datapath that executes gather ops.
    raw["compute"][0]["vector_rates"] = {"add": 4}
    raw["compute"].append({**raw["compute"][0], "name": "gatherer", "executes": ["gather"]})
    raw["fusion"] = {"patterns": ["elementwise"], "overlap": {"elementwise": False}}
    value = Tensor("fused value", "activation", 64, "fp32", transient=True)
    producer = Op("produce", "vector", "decode", 8, "fp32", accesses=(Access(value, write_bytes=64),),
                  fusion_group="elementwise")
    consumer = Op("consume", "gather", "decode", 8, "fp32", accesses=(Access(value, read_bytes=64),),
                  fusion_group="elementwise")
    wl = Workload("fused", "decode", 1, 1, 1, [producer, consumer])
    physical = hardware_from_dict(raw)
    separate = evaluate(physical, wl, include_latency=False, provenance=False)
    pair = ("compute:arithmetic", "compute:gatherer")
    bridge = physical.meta["_clock_bridges"][pair]
    expected_words = value.bytes / bridge.word_bytes
    assert len(separate.ops) == 1
    groups = ceil(expected_words / bridge.parallel_words)
    seconds = ((groups - 1) * bridge.seconds() + bridge.latency(reverse=False)
               if style == ASYNC_FIFO else groups * bridge.seconds())
    assert separate.ops[0].terms_s[bridge_component(pair)] == pytest.approx(seconds)
    assert separate.energy_by_component[bridge_component(pair)] == pytest.approx(expected_words * bridge.send_pj * 1e-12)
    raw["clock_domains"] = {"domains": {"compute": {"members": ["compute:arithmetic", "compute:gatherer"]}}}
    common = evaluate(hardware_from_dict(raw), wl, include_latency=False, provenance=False)
    assert len(common.ops) == 1
    assert bridge_component(pair) not in common.ops[0].terms_s
    assert separate.step_time_s > common.step_time_s


def test_placed_bus_uses_only_its_installed_handoff():
    from test_floorplan import hardware as placed_hardware

    raw = placed_hardware(two=False)
    raw["floorplan"]["bus"] = {"layers": ["M8"], "clock_ghz": 0.78}
    hw = hardware_from_dict(raw)
    buses = hw.meta["_clock_bus_handoffs"]
    name = "logic_controller_to_bank"
    assert name in buses
    for side in ("device", "bank"):
        assert (f"link:{name}", f"port:{name}:{side}") not in hw.meta["_clock_bridges"]


def test_mesh_forwarding_pays_wire_edges_without_reinjecting_at_compute_ports():
    from math import ceil
    from types import SimpleNamespace

    from vlsr.pipeline_network import PipelineNetwork
    from vlsr.routed_pipeline import _clock_hops

    raw = hardware()
    raw["links"] = {
        "mesh": {"kind": "wire_2d", "lanes": 32, "wires_per_bit": 1, "lane_rate_gbps": 0.4,
                 "energy_pj_per_bit": 1, "activity": 0.5, "latency_ns": 5, "transfer_clock_ghz": 0.4,
                 "router_pipeline": {"clock_ghz": 0.4, "cycles": 2, "source": "Exercise input."}},
    }
    raw["system"] = {"chips": 3, "interconnect": {"topology": "ring", "link": "mesh", "links_per_chip": 1}}
    hw = hardware_from_dict(raw)
    path = ((0, 1), (1, 2))
    priced = {cost.name: cost for cost in _clock_hops(hw, "mesh", [path], 5, 1, 1)}
    for pair, events in {("compute:arithmetic", "router:mesh"): 2, ("link:mesh", "router:mesh"): 4}.items():
        bridge = hw.meta["_clock_bridges"][pair]
        words = ceil(5 / bridge.word_bytes)
        assert priced[bridge_component(pair)].energy_j == pytest.approx(events * words * bridge.send_pj * 1e-12)

    raw["memory"][0].update(location="on_die")
    raw["system"]["chips"] = 4  # Rank 2 takes two hops from rank 0 in this ring.
    hw = hardware_from_dict(raw)
    network = PipelineNetwork(hw, SimpleNamespace(tp=1, dp=1, pp=2), ranks=((0,), (2,)))
    route = network.route(0, 2)
    assert len(route) == 2
    op = SimpleNamespace(name="pp.send", collective="p2p", phase="decode")
    charge = network.charge(0, op, 5, 2, {})
    assert charge.clock_seconds == pytest.approx({name: row.seconds for name, row in priced.items()})
    assert charge.clock_energy == pytest.approx({name: row.energy_j for name, row in priced.items()})
    assert sum(charge.rank_clock_energy.values()) == pytest.approx(sum(charge.clock_energy.values()))
    assert all(network.rank_energy_bound(charge)[rank] > energy for rank, energy in charge.rank_clock_energy.items())


def test_memory_port_follows_the_logic_group_during_a_compute_only_cap():
    from pathlib import Path

    from vlsr.mappers.base import transfer_times
    from vlsr.spec import load_yaml

    raw = load_yaml(Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml")["hardware"]
    domains = raw["clock_domains"]["domains"]
    del domains["storage"]
    domains["array"]["members"].extend(("memory:local", "controller:local"))
    hw = hardware_from_dict(raw)
    access = {"local": {"payload": LevelTraffic(read_bytes=64)}}
    nominal = transfer_times(hw, access, 1.0)["memory:local"]
    limited = transfer_times(hw, access, 0.5, f_off=1.0)["memory:local"]
    assert limited == 2 * nominal


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_native_attention_scratch_visits_have_one_physical_route():
    from math import ceil
    from pathlib import Path

    from vlsr.design import evaluate_config

    case = Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml"
    result = evaluate_config(case, detail=True)
    kernel, = result["report"]["ops"]
    scratch = kernel["mapped_traffic"]["local"]
    columns = result["hardware"]["logic"]["matrix"]["meshes"]["bf16"]["columns"]
    assert scratch["scores"]["write_bytes"] == 1024
    assert scratch["probabilities"]["write_bytes"] == 512
    assert scratch["probabilities"]["read_bytes"] == 512 * ceil(16 / columns)
    energy = kernel["energy_by_component"]
    assert bridge_component(("compute:mxu", "compute:vpu")) not in energy
    rows = result["constraints"]["clock_domains"]["crossings"]
    from vlsr.spec import load_yaml

    tier = hardware_from_dict(load_yaml(case)["hardware"]).memory[0]
    scratch = kernel["mapped_traffic"]["local"]
    members = (
        ("vpu", ["scores", *(name for name in scratch if name.startswith("softmax."))],
         ["probabilities", *(name for name in scratch if name.startswith("softmax."))]),
        ("mxu", ["key", "query", "value", "probabilities"], ["query", "scores", "output"]),
    )
    for unit, reads, writes in members:
        pair = (f"compute:{unit}", "controller:local")
        payload, = [row for row in rows if tuple(row["endpoints"]) == pair and row["style"] == ASYNC_FIFO
                    and row.get("traffic") != CONTROL]
        control, = [row for row in rows if tuple(row["endpoints"]) == pair and row.get("traffic") == CONTROL]
        width = payload["word_bytes"]
        words = sum(ceil(scratch[name]["read_bytes"] / width) for name in reads)
        words += sum(ceil(scratch[name]["write_bytes"] / width) for name in writes)
        requests = sum(ceil(scratch[name]["read_bytes"] / tier.access_granularity_bytes) for name in reads)
        requests *= ceil(tier.access_granularity_bytes / control["word_bytes"])
        assert energy[bridge_component(pair)] == pytest.approx(words * payload["energy_pj_per_word"] * 1e-12)
        assert energy[bridge_component((*pair, CONTROL))] == pytest.approx(requests * control["energy_pj_per_word"] * 1e-12)


def test_staged_transfer_lands_at_the_buffer_before_consumption():
    raw = {**hardware(), "clock_domains": {"crossing": HANDSHAKE}}
    raw["links"] = {
        "delivery": {"kind": "wire_2d", "energy_pj_per_bit": 1.0, "activity": 0.5,
                     "lanes": 128, "wires_per_bit": 1, "lane_rate_gbps": 0.4, "transfer_clock_ghz": 0.4},
    }
    source = raw["memory"][0]
    raw["memory"].insert(0, {**deepcopy(source), "name": "buffer"})
    source.update(link=["delivery"], request_path=["delivery"], io_included=False,
                  staged_through=["buffer"], staging_buffer_bytes={"buffer": 128})
    source["controller_pipeline"].update(memory_side_links=0, clock_ghz=0.2)
    raw["memory"][0]["controller_pipeline"]["clock_ghz"] = 0.3
    core, buffer, scratch, wire = "compute:arithmetic", "controller:buffer", "controller:scratch", "link:delivery"
    clocks = {core: 0.4, buffer: 0.3, scratch: 0.2, wire: 0.4}

    def check_routes(words):
        hw = hardware_from_dict(raw)
        report = evaluate(hw, workload(), pin={"data": "scratch"}, include_latency=False, provenance=False)
        op, = report.ops
        expected_energy, expected_time = {}, {}
        for key, count in words.items():
            start, end = key[:2]
            bridge = hw.meta["_clock_bridges"][key]
            assert (bridge.source_ghz, bridge.destination_ghz) == (clocks[start], clocks[end])
            assert bridge.word_bytes == 16
            assert bridge.parallel_words == 1 or key[-1] == CONTROL
            component = bridge_component(key)
            expected_energy[component] = count * bridge.send_pj * 1e-12
            # Two request/ack edges per side, each with two synchronizer
            # cycles and one decision cycle on its own clock.
            rounds = ceil(count / bridge.parallel_words)
            expected_time[component] = rounds * 6 * (1 / clocks[start] + 1 / clocks[end]) * 1e-9
        assert {k: v for k, v in op.energy_by_component.items() if k.startswith(COMPONENT_PREFIX)} == pytest.approx(
            expected_energy, rel=1e-12, abs=0)
        assert {k: v for k, v in op.terms_s.items() if k.startswith(COMPONENT_PREFIX)} == pytest.approx(
            expected_time, rel=1e-12, abs=0)

    # Four read words and two write words traverse each payload leg.
    # Scratch receives four read requests. The buffer reads six words
    # because it services both the fetched data and the staged writeback.
    commands = {(core, wire, CONTROL): 4, (scratch, wire, CONTROL): 4}
    check_routes({**commands, (scratch, wire): 6, (buffer, wire): 6,
                  (core, buffer): 6, (core, buffer, CONTROL): 6})
    source["staged_through"] = []
    del source["staging_buffer_bytes"]
    check_routes({**commands, (scratch, wire): 6, (core, wire): 6})


@pytest.mark.parametrize("style", [HANDSHAKE, ASYNC_FIFO])
def test_ring_rounds_each_dependent_message(style):
    raw = {**hardware(), "clock_domains": {"crossing": style}}
    raw["links"] = {"ring": {"kind": "wire_2d", "lanes": 128, "wires_per_bit": 1,
                             "lane_rate_gbps": 0.4, "transfer_clock_ghz": 0.4,
                             "energy_pj_per_bit": 1, "activity": 0.5, "latency_ns": 1}}
    raw["system"] = {"chips": 4, "interconnect": {"topology": "ring", "link": "ring", "links_per_chip": 1}}
    hw = hardware_from_dict(raw)
    op = Op("reduce", "collective", "decode", 1, "fp32", collective="all_reduce", collective_bytes=16)
    wl = Workload("small ring", "decode", 1, 1, 1, [op], meta={"chips": 4, "parallelism": {"tp": 4}})
    report = evaluate(hw, wl, provenance=False)
    pair = ("compute:arithmetic", "link:ring")
    bridge = hw.meta["_clock_bridges"][pair]
    # Six ordered four-byte messages in both directions, each rounded to one word.
    component = bridge_component(pair)
    assert report.ops[0].energy_by_component[component] == pytest.approx(12 * bridge.send_pj * 1e-12)
    if style == ASYNC_FIFO:
        assert report.ops[0].terms_s[component] >= (6 - 1e-9) * bridge.latency(reverse=False)
    else:
        assert report.ops[0].terms_s[component] == pytest.approx(12 * bridge.seconds())


def test_wafer_collective_uses_each_installed_edge_and_concurrent_regions():
    from vlsr.run import load_hw
    from vlsr.wafer import WaferTraffic, _routed_edges

    hw = load_hw("fabric_wafer_sram")
    router = WaferTraffic(hw)
    nodes = tuple(router.nodes)
    op = Op("reduce", "collective", "decode", 1, "fp32", collective="all_reduce", collective_bytes=16)
    wl = Workload("wafer ring", "decode", 1, 1, 1, [op], meta={"chips": 4, "parallelism": {"tp": 4}})
    report = evaluate(hw, wl, provenance=False)
    rows = {tuple(row["endpoints"]): row for row in report.clock_domains["crossings"]}
    wire = ("link:wafer_stitch", "router:wafer_stitch")
    port = ("compute:mxu", "router:wafer_stitch")
    installed = hw.meta["fabric"]["wafer_stitch"]
    assert rows[wire]["instances"] == 2 * installed["directed_links"]
    assert rows[port]["instances"] == len(nodes)
    assert installed["max_region_clock_handoffs_mm2"] > 0
    hops = sum(len(_routed_edges(nodes[0], node, nodes)) for node in nodes)
    expected = {wire: 4 * hops, port: 4 * (len(nodes) - 1)}
    for pair, words in expected.items():
        term = bridge_component(pair)
        row = rows[pair]
        assert report.ops[0].energy_by_component[term] == pytest.approx(words * row["energy_pj_per_word"] * 1e-12)
        if pair == wire:
            assert report.ops[0].terms_s[term] < words * row["service_s_per_word"]


@pytest.mark.parametrize("frequency, crossing", [(20.0, None), (0.8002, HANDSHAKE), (1e-320, None)])
def test_clock_inputs_reject_unqualified_or_nonrepresentable_periods(frequency, crossing):
    raw = hardware()
    if crossing:
        raw["clock_domains"] = {"crossing": crossing}
    raw["compute"][0].update(freq_ghz=frequency, rate_ceiling_ghz=frequency)
    with pytest.raises(ValueError, match=r"^hardware\.compute\.arithmetic\.freq_ghz:"):
        hardware_from_dict(raw)


def test_declared_controller_synchronization_is_a_single_fixed_edge():
    raw = hardware()
    raw["memory"][0]["controller_pipeline"]["clock_crossing"] = {
        "host_clock_ghz": 0.4, "receiving_cycles": 40, "source": "Declared controller protocol."}
    independent = evaluate(hardware_from_dict(raw), workload(), include_latency=True, provenance=False)
    raw["clock_domains"] = {"mode": "shared"}
    shared = evaluate(hardware_from_dict(raw), workload(), include_latency=True, provenance=False)
    assert independent.step_time_s == shared.step_time_s
    assert independent.clock_domains["crossings"] == []
    assert independent.ops[0].terms_s["memory_completion"] >= 200e-9


def test_unwired_compute_does_not_install_a_private_sram_connection():
    raw = hardware()
    raw["memory"][0].update(scope="per_unit", owner="arithmetic")
    raw["clock_domains"] = {"domains": {"owner": {"members": ["compute:arithmetic", "controller:scratch"]}}}
    base = evaluate(hardware_from_dict(raw), workload(), provenance=False)
    raw["compute"].append({**raw["compute"][0], "name": "unwired"})
    extra = evaluate(hardware_from_dict(raw), workload(), provenance=False)
    assert base.clock_domains["crossings"] == extra.clock_domains["crossings"] == []
    assert base.power_on_die_w == extra.power_on_die_w


@pytest.mark.parametrize(("example", "pool", "local_ports"), [
    ("design/sram_mesh_decode.yaml", None, 512),
    ("design/transformer_training.yaml", "accelerator", 256),
    ("serving/attention_ffn.yaml", "projection", 512),
])
def test_core_coupled_sram_example(example, pool, local_ports):
    from pathlib import Path

    from vlsr.clock_domains import _sram_ceiling
    from vlsr.design import _hardware
    from vlsr.spec import load_yaml

    path = Path(__file__).resolve().parents[1] / "examples" / example
    design = load_yaml(path)
    declaration = design["pools"][pool] if pool else design
    raw = _hardware(declaration["hardware"], path.parent)
    hw = hardware_from_dict(raw, serving=pool is not None, pool=pool)
    clocks = hw.meta["_clock_domains"]
    members = {"compute:mxu", "compute:vpu", "memory:local", "controller:local",
               "memory:sram", "controller:sram"}
    assert {member for member, clock in clocks.items() if clock.domain == "core"} == members
    # The routed Gemmini mesh sets the shared core clock, below the OpenRAM macro ceiling.
    core_ghz = min(unit.rate_ceiling_ghz for unit in hw.compute)
    assert core_ghz < _sram_ceiling()
    assert all(clocks[member].ghz == pytest.approx(core_ghz) for member in members)
    assert not hw.meta["_clock_bridges"]

    slower = deepcopy(raw)
    slower["clock_domains"]["domains"]["core"]["clock_ghz"] = clocks["compute:mxu"].ghz / 2
    limited = hardware_from_dict(slower, serving=pool is not None, pool=pool)
    assert not limited.meta["_clock_bridges"]
    for name, ports in (("local", local_ports), ("sram", 1024)):
        tier = next(tier for tier in hw.memory if tier.name == name)
        cap = next(tier for tier in limited.memory if tier.name == name)
        controller = tier.controller_pipeline
        assert tier.link is None and tier.request_path == ()
        assert controller["request_cycles"] == controller["response_cycles"] == 0
        assert controller["clock_ghz"] == clocks[f"memory:{name}"].ghz
        assert not controller["memory_side_links"]
        assert tier.bandwidth_bytes_per_s == pytest.approx(ports * 8 * core_ghz * 1e9)
        assert cap.bandwidth_bytes_per_s == pytest.approx(tier.bandwidth_bytes_per_s / 2)
        assert cap.latency_ns == tier.latency_ns
        assert cap.write_latency_ns - tier.write_latency_ns == pytest.approx(1 / core_ghz)

    if "between" in raw["system"]:
        # A clocked transport endpoint stays separate, even at the same nominal frequency.
        # Use the handshake so this boundary check needs no production FIFO record.
        raw["system"]["between"]["transfer_clock_ghz"] = clocks["compute:mxu"].ghz
        raw["clock_domains"]["crossing"] = HANDSHAKE
        clocked = hardware_from_dict(raw, serving=pool is not None, pool=pool)
        assert set(clocked.meta["_clock_bridges"]) == {("compute:mxu", "link:fabric_between")}


def test_handoff_defaults_are_reported_with_fixed_plan_sensitivity(capsys):
    from pathlib import Path
    import re

    from vlsr.cli import main
    from vlsr.evaluate import set_path
    from vlsr.fixed_plan import capture_plan

    case = Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml"
    assert main(["design", str(case)]) == 0
    console = capsys.readouterr().out
    assert "Isolated Nangate45 typical-corner lane with extracted parasitics and zero-delay gate activity." in console
    assert "absolute rail energy is unqualified." in console
    assert "estimated installed FIFO enabled power" in console
    assert "clock_handoff.word_service" in console
    assert "clock_handoff.power" in console
    assert "tokens/J change" in console
    assert re.search(r"^[\d,.]+ tokens/s .* \| [\d,.]+ tokens/J$", console, re.MULTILINE)
    raw = hardware()
    raw["compute"][0]["leakage_w"] = 0.01
    raw["memory"][0]["leakage_w"] = 0.01
    hw = hardware_from_dict(raw)
    wl = workload()
    options = dict(include_latency=False, overlap=False, provenance=False)
    report, plan = capture_plan(hw, wl, **options)
    rows = {row["path"]: row["sensitivity"] for row in report.default_assumptions}
    service = rows["clock_handoff.word_service"]["tokens_per_s_change_fraction"]
    assert service["lower"] > 0 > service["upper"]
    power = rows["clock_handoff.power"]["tokens_per_j_change_fraction"]
    assert power["lower"] > 0 > power["upper"]

    slower = set_path(hw, "compute.arithmetic.flops_per_cycle", 0.25)
    replay = plan.replay(slower, view="fixed_clock", _pricing_only=True)
    assert replay.step_time_s > report.step_time_s
    excluded = evaluate(hw, wl, exclude_terms=("static_power",), **options)
    for result, include_static in ((report, True), (replay, True), (excluded, False)):
        clocks = result.clock_domains
        fifos = [row for row in clocks["crossings"] if row["style"] == ASYNC_FIFO]
        watts = sum(row["enabled_dynamic_w"] + row["leakage_w"] for row in fifos)
        assert watts > 0
        charged = sum(row["enabled_energy_j_per_rank"] for row in fifos)
        split = clocks["crossing_energy_by_domain"]["domains"]
        assert sum(row.get("enabled_w", 0.0) for row in split.values()) == pytest.approx(watts)
        assert sum(row.get("enabled_j", 0.0) for row in split.values()) == pytest.approx(charged, abs=0)
        if include_static:
            # Each row charges (leakage + enabled clock) · step on its own, so the
            # same per-row products summed in row order reproduce it exactly.
            assert charged == pytest.approx(sum((row["leakage_w"] + row["enabled_dynamic_w"]) * result.step_time_s
                                                for row in fifos), abs=0)
            # Σ(w_i·t) and (Σw_i)·t round differently once several FIFO rows are
            # summed; the two orders agree to float precision.
            assert charged == pytest.approx(watts * result.step_time_s, rel=1e-12)
            assert charged <= result.energy_by_component["static"]
        else:
            assert charged == sum(row["idle_j"] for row in split.values()) == 0
            assert "static" not in result.energy_by_component


def test_invalid_compiled_metadata_and_conflicting_assertions_name_fields():
    raw = hardware()
    malformed = {**raw, "meta": {"_clock_definition": {"meta": None}}}
    with pytest.raises(ValueError, match=r"hardware\.meta\._clock_definition\.meta"):
        hardware_from_dict(malformed)
    raw["clock_domains"] = {"domains": {"named": {"members": ["compute:arithmetic"], "clock_ghz": 0.35}}}
    raw["asserted"] = {"units.arithmetic.clock_ghz": {
        "value": "0.2 GHz", "source": "Declared test clock.", "scope": "arithmetic"}}
    with pytest.raises(ValueError, match=r"asserted\.units\.arithmetic\.clock_ghz"):
        hardware_from_dict(raw)


def test_compiled_hardware_rejects_a_stale_handoff_word_size():
    raw = hardware()
    compiled = json.loads(json.dumps(hardware_from_dict(raw).to_dict()))
    compiled["memory"][0]["access_granularity_bytes"] = 8
    with pytest.raises(ValueError, match=r"hardware\.memory\.scratch\.access_granularity_bytes"):
        hardware_from_dict(compiled)
    raw["memory"][0]["access_granularity_bytes"] = 8
    assert next(iter(hardware_from_dict(raw).meta["_clock_bridges"].values())).word_bytes == 8


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_carrier_handoff_power_stays_in_the_package(compact_package_mesh):
    from math import fsum

    from vlsr.thermal import DEFAULTS
    from vlsr.thermal_characterization import internal_energy_sweep
    from test_clock_tree import check_thermal_ratios

    hw = _carrier_clock_hardware()
    wl = workload()
    options = dict(pin={"data": "hbm"}, include_latency=False, provenance=False)
    actual = evaluate(hw, wl, **options)
    placement = hw.meta["_clock_bridges"]
    pair = ("controller:hbm", "device:hbm")
    installed = placement[pair]
    assert installed.host == "carrier" and not installed.on_logic_die
    assert installed.style == ASYNC_FIFO
    logic, = (die["name"] for die in hw.meta["fabric"]["dies"] if die["role"] == "logic")
    moved = dict(placement)
    moved[pair] = replace(installed, host=logic, on_logic_die=True)
    same_package = replace(hw, meta={**hw.meta, "_clock_bridges": moved})
    on_logic = evaluate(same_package, wl, **options)
    assert actual.step_time_s == on_logic.step_time_s
    assert actual.ops[0].terms_s == on_logic.ops[0].terms_s
    step = actual.step_time_s
    arms = (actual, on_logic)

    # Moving the FIFO changes no charge except through temperature. Split logic and handoff internal
    # energy follow the swept ratio r at their solved block or host temperature: E(r) = E_declared + I (r - 1).
    # Each arm's ratio is the sweep at that arm's used temperature. The declared energy (thermal term
    # excluded, the same for either placement) and the carrier arm give I, which predicts the logic-hosted
    # arm; every other component is identical.
    _, internal_curve = internal_energy_sweep()
    clock_fractions = hw.meta["compute_powered_idle_internal_fraction"]
    logic_split = {unit.name for unit in hw.compute if unit.internal_energy_fraction}
    ratios, clock_ratios = zip(*(check_thermal_ratios(report.thermal_detail, internal_curve, logic_split, clock_fractions)
                                 for report in arms), strict=True)
    assert ratios[0].keys() == ratios[1].keys()
    declared_report = evaluate(hw, wl, exclude_terms=["thermal"], **options)
    declared = declared_report.ops[0].energy_by_component
    assert evaluate(same_package, wl, exclude_terms=["thermal"], **options).ops[0].energy_by_component == declared
    on_carrier, logic_hosted = (report.ops[0].energy_by_component for report in arms)
    assert on_carrier.keys() == logic_hosted.keys() == declared.keys()
    repriced = {key: key.removeprefix("compute:") for key in on_carrier if key.removeprefix("compute:") in ratios[0]}
    assert "compute:vpu" in repriced and bridge_component(pair) in repriced
    assert {key for key in on_carrier if key.startswith(COMPONENT_PREFIX)} <= repriced.keys()
    for key in on_carrier.keys() - repriced.keys():
        assert logic_hosted[key] == on_carrier[key] == declared[key]
    internal_j = {}
    for key, name in repriced.items():
        internal_j[key] = (declared[key] - on_carrier[key]) / (1 - ratios[0][name])
        assert internal_j[key] > 0
        assert logic_hosted[key] == pytest.approx(declared[key] + internal_j[key] * (ratios[1][name] - 1),
                                                  rel=1e-12, abs=0)

    # Gated lanes hold leakage and gating-cell clock pins for the whole step.
    # Each carried word adds its lane switching energy to the bridge component,
    # which dissipates on the die that hosts the FIFO.
    # A word's internal share w and the idle clock's internal share s follow the ratio r at the host:
    # word energy word_j (1 - w + w r), idle clock power D (1 - s + s r).
    bridge = bridge_component(pair)
    assert installed.leakage_w > 0 and installed.idle_clock_w > 0
    assert 0 < installed.internal_fraction_word < 1 and 0 < installed.internal_fraction_idle < 1
    # 64 B read and 32 B written move in 8 B FIFO words.
    assert installed.word_bytes == 8
    word_j = (64 + 32) // installed.word_bytes * installed.send_pj * 1e-12
    assert declared[bridge] == pytest.approx(word_j, rel=1e-12)
    assert internal_j[bridge] == pytest.approx(word_j * installed.internal_fraction_word, rel=1e-12)

    def crossing_rows(report):
        return {row.get("component") or COMPONENT_PREFIX + " ↔ ".join(row["endpoints"]): row
                for row in report.clock_domains["crossings"]}

    declared_rows = crossing_rows(declared_report)
    rows = [crossing_rows(report) for report in arms]
    handoffs = declared_rows.keys()
    assert rows[0].keys() == rows[1].keys() == handoffs and handoffs <= ratios[0].keys()
    assert declared_rows[bridge]["idle_clock_w"] == installed.idle_clock_w
    for key in handoffs:
        assert rows[0][key]["leakage_w"] == rows[1][key]["leakage_w"] == declared_rows[key]["leakage_w"]
        if key != bridge:
            assert rows[0][key]["host"] == rows[1][key]["host"]
        internal_idle_w = (declared_rows[key]["idle_clock_w"] - rows[0][key]["idle_clock_w"]) / (1 - ratios[0][key])
        assert 0 < internal_idle_w < declared_rows[key]["idle_clock_w"]
        if key == bridge:
            assert internal_idle_w == pytest.approx(installed.idle_clock_w * installed.internal_fraction_idle,
                                                    rel=1e-12)
        assert rows[1][key]["idle_clock_w"] == pytest.approx(
            declared_rows[key]["idle_clock_w"] + internal_idle_w * (ratios[1][key] - 1), rel=1e-12, abs=0)
    topology = hw.meta["fabric"]["memory"]
    fixed_heat, leakage, enabled, repriced_w = [], [], [], []
    for report, host, ratio, clock_ratio, energy, row in zip(
            arms, ("carrier", logic), ratios, clock_ratios, (on_carrier, logic_hosted), rows, strict=True):
        r = ratio[bridge]
        assert energy[bridge] == pytest.approx(word_j * (1 - installed.internal_fraction_word * (1 - r)), rel=1e-12)
        standby = installed.leakage_w + installed.idle_clock_w * (1 - installed.internal_fraction_idle * (1 - r))
        assert row[bridge]["idle_clock_w"] == pytest.approx(standby - installed.leakage_w, rel=1e-12)
        enabled.append(standby + energy[bridge] / step)
        thermal = report.thermal_detail
        assert report.feasible and report.thermal_checked, thermal
        assert thermal["model"] == "hotspot" and thermal["grid_evaluations"] > 0
        crossing, = (row for row in report.clock_domains["crossings"]
                     if row["endpoints"] == pair and "traffic" not in row)
        assert crossing["host"] == host
        assert crossing["enabled_energy_j_per_rank"] == pytest.approx(standby * step, rel=1e-12, abs=0)
        # The ledger sums components; the heat map multiplies power by time.
        assert report.chip_energy_j == pytest.approx(thermal["energy_balance"]["mapped_stage_j_installed"],
                                                     rel=POWER_ACCOUNTING_TOL, abs=POWER_ACCOUNTING_TOL)
        assert report.system_energy_j == report.chip_energy_j
        dies = {row["die"] for row in thermal["block_assignments"].values()}
        heat = {die: fsum(w for block, w in thermal["power_on_stack_w"].items()
                          if thermal["block_assignments"][block]["die"] == die) for die in dies}
        solved = thermal["leakage_w_per_rank"]
        for component, watts in solved.items():
            _, kind, name = component.split(":", 2)
            heat[topology[name]["host"] if kind == "memory" else logic] -= watts
        fixed_heat.append(heat)
        leakage.append(solved)
        # Every repriced heat other than the moved FIFO's, on its host die: split logic energy and the
        # internal part of powered-idle logic power on the logic die, each other handoff's words and idle
        # clock on the die that hosts its registers.
        watts = dict.fromkeys(dies, 0.0)
        for key in repriced.keys() - handoffs:
            watts[logic] += energy[key] / step
        for name, fraction in clock_fractions.items():
            watts[logic] += hw.meta["compute_powered_idle_w"][name] * fraction * clock_ratio[name]
        for key in handoffs - {bridge}:
            watts[row[key]["host"]] += row[key]["idle_clock_w"] + energy.get(key, 0.0) / step
        repriced_w.append(watts)

    # The HBM circuit reprices standby at each arm's operating temperature. This fixture has
    # one HBM stack with equal-area core dice, so the core share is divided evenly among them.
    base_share, _ = DEFAULTS["hbm_unseparated_base_share"]
    core_dies = {die for die in fixed_heat[0] if die.startswith("hbm/0/die/")}
    assert len(core_dies) == topology["hbm"]["device_organization"]["components_per_instance"]
    carrier_hbm, logic_hbm = (report.thermal_detail["dram_temperature"]["hbm"] for report in arms)
    for field in ("priced_refresh_mode", "priced_refresh_rate_multiplier"):
        assert carrier_hbm[field] == logic_hbm[field]
    standby_delta = logic_hbm["standby_power_w"] - carrier_hbm["standby_power_w"]

    # After accounting for the thermal changes, the FIFO's enabled watts move between hosts.
    expected = {die: fixed_heat[0][die] + repriced_w[1][die] - repriced_w[0][die] for die in fixed_heat[0]}
    expected["hbm/0/base"] += standby_delta * base_share
    for die in core_dies:
        expected[die] += standby_delta * (1 - base_share) / len(core_dies)
    expected[logic] += enabled[1]
    expected["carrier"] -= enabled[0]
    assert fixed_heat[1].keys() == expected.keys()
    for die, watts in fixed_heat[1].items():
        assert watts == pytest.approx(expected[die], rel=1e-12, abs=1e-15), die
    leakage_delta = {key: leakage[1][key] - value for key, value in leakage[0].items()}
    repriced_delta = fsum(repriced_w[1].values()) - fsum(repriced_w[0].values())
    assert on_logic.power_w - actual.power_w == pytest.approx(
        fsum(leakage_delta.values()) + repriced_delta + standby_delta + enabled[1] - enabled[0], rel=1e-9, abs=0)
    assert on_logic.power_on_die_w - actual.power_on_die_w == pytest.approx(
        enabled[1] + fsum(leakage_delta.values()) + repriced_w[1][logic] - repriced_w[0][logic], rel=1e-9, abs=0)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_hotspot_kernel_cap_keeps_hbm_and_bond_clocks(compact_package_mesh):
    from math import isclose

    from vlsr.fixed_plan import capture_plan

    hw = _carrier_clock_hardware()
    package = replace(hw.package, power_limit_scope="kernel", power_limit_w=None)
    args = {"pin": {"data": "hbm"}, "include_latency": False, "provenance": False}
    nominal = evaluate(replace(hw, package=package), workload(), **args)
    # Exercise a reduced compute clock while retaining service from the installed HBM stack.
    cap = nominal.thermal_detail["board_power_w_per_rank"] * 0.75
    capped, plan = capture_plan(replace(hw, package=replace(package, power_limit_w=cap)), workload(), **args)
    assert nominal.feasible and capped.feasible
    assert 0 < capped.throttle_factor < nominal.throttle_factor
    assert capped.thermal_detail["board_power_w_per_rank"] <= cap * (1 + 1e-8)
    pair = ("controller:hbm", "device:hbm")
    component = bridge_component(pair)
    terms = nominal.ops[0].terms_s
    for key in ("memory:hbm", "link:carrier_bond", component):
        assert terms[key] > 0
        assert capped.ops[0].terms_s[key] == pytest.approx(terms[key])
    bridge = hw.meta["_clock_bridges"][pair]
    crossing, = (row for row in capped.clock_domains["crossings"] if row["endpoints"] == pair and "traffic" not in row)
    ratio = capped.thermal_detail["logic_energy"]["internal_energy_ratio"][component]
    expected = bridge.idle_clock_w * (1 + bridge.internal_fraction_idle * (ratio - 1))
    assert bridge.idle_clock_w > 0
    assert crossing["idle_clock_w"] == pytest.approx(expected)
    frequencies = {member: row["effective_ghz"] for domain in capped.clock_domains["domains"].values()
                   for member, row in domain["members"].items()}
    installed = hw.meta["_clock_bridges"]
    internal = capped.thermal_detail["logic_energy"]["internal_energy_ratio"]
    mixed = []
    for row in capped.clock_domains["crossings"]:
        component = row.get("component") or bridge_component(row["endpoints"])
        handoff = installed[(*row["endpoints"], row["traffic"])] if "traffic" in row else installed[row["endpoints"]]
        if not handoff.idle_clock_w:
            continue
        old = (handoff.source_ghz, handoff.destination_ghz)
        new = tuple(frequencies[port] for port in handoff.endpoints)
        if not isclose(new[0] / old[0], new[1] / old[1]):
            mixed.append(component)
        clock_w = handoff.idle_clock_w * (1 + handoff.internal_fraction_idle * (internal[component] - 1))
        assert row["idle_clock_w"] == pytest.approx(clock_w * sum(new) / sum(old))
    assert mixed
    replay = plan.replay(view="fixed_clock")
    assert replay.feasible
    assert replay.step_time_s == pytest.approx(capped.step_time_s)
    assert replay.system_energy_j == pytest.approx(capped.system_energy_j)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_growing_decode_bounds_bank_and_fifo_clock_heat_at_ambient(compact_package_mesh, monkeypatch):
    from types import SimpleNamespace

    from vlsr.evaluate import _unit_clock_power_w
    from vlsr.serving_thermal import qualify_growing_decode
    from vlsr.thermal import PackageThermal
    from vlsr.thermal_characterization import internal_energy_sweep, internal_ratio

    hw = _carrier_clock_hardware(packages=2)
    hw = replace(hw, compute=[replace(unit, clock_pj_per_cycle=1000.0) if unit.name == "mxu" else unit
                              for unit in hw.compute])
    args = dict(pin={"data": "hbm"}, include_latency=False, provenance=False,
                _pool_reserved_bytes={}, _capture_scheduled_heat=True)
    opening = workload()
    calls = [evaluate(hw, call, **args) for call in (opening, replace(opening, seq_len=2))]
    observed = {}
    assess = PackageThermal.assess

    def record_envelope(model, power, **options):
        # Subsequent mean and isolated heat solves price energy at operating temperature.
        # Only the leakage envelope uses the ambient internal-energy bound.
        if not options.get("bound_leakage"):
            return assess(model, power, **options)
        assert not observed
        observed.update(power)
        bank_terms = {term: watts for term, watts in power.items()
                      if term == "static:clock:mxu" or term.startswith("static:clock:mxu:site:")}
        observed["active_rank_bank_w"] = sum(bank_terms.values())
        observed["idle_rank_bank_w"] = sum(model.inactive_clock_power(term, watts)
                                           for term, watts in bank_terms.items())
        return assess(model, power, **options)

    monkeypatch.setattr(PackageThermal, "assess", record_envelope)
    joint = qualify_growing_decode(SimpleNamespace(hardware=hw), calls, sum(r.step_time_s for r in calls))
    assert joint["status"] == "within modeled junction limit"
    assert all(call.throttle_factor == 1.0 for call in calls)
    assert all(call.thermal_detail["installed_idle"]["idle_rank_slots"] == 1 for call in calls)
    ambient = calls[0].thermal_detail["ambient_c"]
    _, curve = internal_energy_sweep()
    ratio = max(internal_ratio(curve, ambient), *(r for temperature, r in curve if temperature >= ambient))
    bank_w = hw.meta["compute_powered_idle_w"]["mxu"]
    bank_fraction = hw.meta["compute_powered_idle_internal_fraction"]["mxu"]
    expected = _unit_clock_power_w(hw.unit("mxu")) + bank_w * (1 + bank_fraction * (ratio - 1))
    assert observed["active_rank_bank_w"] == pytest.approx(expected)
    assert observed["idle_rank_bank_w"] == pytest.approx(_unit_clock_power_w(hw.unit("mxu")) + bank_w)
    handoff = hw.meta["_clock_bridges"][("controller:hbm", "device:hbm")]
    fifo_w = handoff.idle_clock_w * (1 + handoff.internal_fraction_idle * (ratio - 1))
    assert observed[f"static:{bridge_component(handoff.endpoints)}"] == pytest.approx(handoff.leakage_w + fifo_w)


@pytest.mark.parametrize("frequency", [1000.0, 1e-320])
def test_serving_inspection_rejects_invalid_external_clocks_and_shows_effective_rate(
        frequency, tmp_path, capsys):
    from vlsr.cli import main
    from vlsr.design import inspect_config
    from vlsr.run import load_hw
    from vlsr.serving_transport import compile_transport_routes

    def pool(preset):
        return {"hardware": {"extends": preset, "system": {"packages": 1, "chips_per_package": 1, "between": None}}}

    case = {
        "pools": {"west": pool("fabric_hbm"), "east": pool("fabric_direct_dram")},
        "stages": [{"name": "send", "pool": "west"}, {"name": "receive", "pool": "east"}],
        "transfers": [{"from": "send", "to": "receive", "tensor": "activation", "link": "pipe"}],
        "links": {"pipe": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 20,
                           "length_mm": 100, "transfer_clock_ghz": frequency}},
    }
    with pytest.raises(ValueError, match=r"^links\.pipe\.transfer_clock_ghz:"):
        inspect_config(case)
    with pytest.raises(ValueError, match=r"^links\.pipe\.transfer_clock_ghz:"):
        compile_transport_routes(load_hw("fabric_hbm"), "west",
                                 {"pipe": {"bandwidth_bytes_per_s": 10e9, "transfer_clock_ghz": frequency}})
    case["links"]["pipe"]["transfer_clock_ghz"] = 0.4
    config, output = tmp_path / "serving.yaml", tmp_path / "inspect.json"
    config.write_text(json.dumps(case))
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    endpoint = json.loads(output.read_text())["links"]["pipe"]["endpoints"]["west"]
    assert endpoint["external_clock_ghz"] == 0.4
    assert endpoint["requested_bytes_per_s"] == 4 * 20e9 / 8
    local, remote = endpoint["handoffs"]
    assert local["endpoints"] == ["compute:mxu", "adapter:pipe"]
    assert remote["endpoints"] == ["adapter:pipe", "link:pipe"]
    assert local["destination_ghz"] == remote["source_ghz"] == endpoint["clock_ghz"]
    assert remote["destination_ghz"] == 0.4
    # Each FIFO lane accepts one word per slower period at its ready
    # fraction. The two pipelined handoffs and conductor run concurrently.
    rates = []
    for crossing in (local, remote):
        assert crossing["style"] == ASYNC_FIFO
        slow = min(crossing["source_ghz"], crossing["destination_ghz"]) * 1e9
        rates.append(crossing["parallel_words"] * crossing["word_bytes"] * crossing["saturation_fraction"] * slow)
    expected = min(endpoint["bandwidth_bytes_per_s"], *rates)
    assert expected == endpoint["bandwidth_bytes_per_s"]
    assert endpoint["effective_bandwidth_bytes_per_s"] == pytest.approx(expected)
    assert f"{expected / 1e9:,.1f} GB/s effective, external clock 0.4 GHz" in console


@pytest.mark.parametrize("rates, intake, result, op", [
    # 16 adds read 32 operands per cycle, more than 4 FMAs read (12): the add sets the bound.
    ({"add": 16, "fma": 4}, 32, 16, "add"),
    # Each FP64 operand and result spans two FP32 words.
    ({"fma:fp64": 4}, 24, 8, "fma:fp64"),
    # An exponential unit reads one operand and writes one result per op.
    ({"exp": 1}, 1, 1, "exp"),
])
def test_declared_vector_unit_bound_is_its_largest_stated_operand_and_result_rate(rates, intake, result, op):
    from dataclasses import replace

    from vlsr import clock_domains as cd
    from vlsr.run import load_hw

    hw = load_hw("fabric_direct_dram")
    vpu = replace(hw.unit("vpu"), vector_rates=rates)
    bare = replace(hw, compute=[vpu if unit.name == "vpu" else unit for unit in hw.compute])
    tier = next(level for level in hw.memory if level.name == "sram")
    clock = vpu.count * 4 * vpu.freq_ghz * 1e9
    rate, basis = cd._consumer_intake(bare, "compute:vpu", tier)
    assert rate == pytest.approx(intake * clock) and basis.startswith(
        f"upper bound: datapath operand rate; mapped traffic not used ({op} rate x ")
    rate, basis = cd._consumer_results(bare, "compute:vpu")
    assert rate == pytest.approx(result * clock) and f"({op} rate x 1 results per op" in basis


def test_shared_memory_consumer_without_intake_is_refused():
    from dataclasses import replace

    from vlsr import clock_domains as cd
    from vlsr.run import load_hw

    hw = load_hw("fabric_direct_dram")
    bare = replace(hw, compute=[replace(unit, vector_rates={}) if unit.name == "vpu" else unit
                                for unit in hw.compute])
    tier = next(level for level in hw.memory if level.name == "sram")
    with pytest.raises(ValueError, match=r"compute\.vpu\.vector_rates: vpu shares memory sram"):
        cd._consumer_intake(bare, "compute:vpu", tier)
    assert cd._consumer_intake(bare, "compute:mxu", tier) == (
        hw.unit("mxu").operand_ingress_bytes_per_s, "declared operand ingress (hardware ceiling)")


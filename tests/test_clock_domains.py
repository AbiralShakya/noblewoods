"""Clock ceiling and handoff conservation at the evaluator boundary."""

from copy import deepcopy
import json

import pytest

from noblewoods.clock_domains import bridge_component, handoffs
from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.mappers.base import LevelTraffic
from noblewoods.spec import hardware_from_dict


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
    raw["clock_domains"] = {}
    separate = hardware_from_dict(raw)
    report = evaluate(separate, workload(), include_latency=False, provenance=False)
    pair = ("compute:arithmetic", "controller:scratch")
    key = bridge_component(pair)
    bridge = separate.meta["_clock_bridges"][pair]
    assert handoffs(separate, {"scratch": {"data": LevelTraffic(read_bytes=64, write_bytes=32)}},
                    ("arithmetic",)) == {pair: 10}
    assert report.step_time_s - baseline.step_time_s == pytest.approx(10 * (3 / 0.4 + 3 / 0.4) * 1e-9)
    assert report.energy_by_component[key] == pytest.approx(10 * bridge.send_pj * 1e-12)
    assert report.energy_by_component["static"] > 0
    raw["clock_domains"] = {"domains": {"slow": {"members": ["controller:scratch"], "clock_ghz": 0.2}}}
    slower = evaluate(hardware_from_dict(raw), workload(), include_latency=False, provenance=False)
    assert slower.step_time_s > report.step_time_s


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
        ("compute:arithmetic", "link:fabric"): 6,
        ("controller:scratch", "link:fabric"): 6,
    }
    raw["clock_domains"] = {"domains": {"together": {
        "members": ["compute:arithmetic", "controller:scratch", "link:fabric"],
    }}}
    assert handoffs(hardware_from_dict(raw), access, ("arithmetic",)) == {}


def test_example_exposes_same_clock_service_in_console_and_json(capsys):
    from pathlib import Path

    from noblewoods.cli import main
    from noblewoods.design import evaluate_config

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
    expected = 2 * ceil(read / 16) + ceil(write / 16)
    assert counts == {("compute:arithmetic", "link:port"): expected,
                      ("controller:scratch", "link:port"): expected}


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
    from noblewoods.design import inspect_config
    from noblewoods.spec import load_yaml

    example = Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml"
    raw = load_yaml(example)["hardware"]
    raw.pop("clock_domains")
    independent = inspect_config({"hardware": raw})["clock_domains"]
    clocks = {member: domain["clock_ghz"] for domain in independent["domains"].values()
              for member in domain["members"]}
    assert len(independent["domains"]) == 3
    assert clocks["memory:local"] == clocks["controller:local"] > clocks["compute:mxu"]
    assert {tuple(row["endpoints"]) for row in independent["crossings"]} == {
        ("compute:mxu", "controller:local"), ("compute:vpu", "controller:local")}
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



def test_vector_split_pays_for_remote_operands_and_results():
    from math import ceil

    raw = hardware()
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
    assert report.ops[0].terms_s[bridge_component(pair)] == pytest.approx(words * bridge.seconds())
    assert report.energy_by_component[bridge_component(pair)] == pytest.approx(words * bridge.send_pj * 1e-12)


def test_declared_fabric_preserves_distinct_compute_ceilings():
    from pathlib import Path
    from noblewoods.spec import load_yaml

    example = Path(__file__).resolve().parents[1] / "examples/design/rate_mixed_attention.yaml"
    raw = load_yaml(example)["hardware"]
    assert raw.pop("clock_domains") == {"mode": "shared"}
    raw["logic"]["compute"][1]["freq_ghz"] = 0.4
    hw = hardware_from_dict(raw)
    assert hw.unit("products").freq_ghz == 0.5
    assert hw.unit("elements").freq_ghz == 0.4
    assert set(hw.meta["_clock_bridges"]) == {("compute:elements", "controller:local"),
                                             ("compute:products", "controller:local")}


def test_fused_intermediate_pays_one_crossing_at_fixed_rates():
    raw = hardware()
    raw["memory"][0].pop("controller_pipeline")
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
    assert separate.ops[0].terms_s[bridge_component(pair)] == pytest.approx(expected_words * bridge.seconds())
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

    from noblewoods.pipeline_network import PipelineNetwork
    from noblewoods.routed_pipeline import _clock_hops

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

    from noblewoods.mappers.base import transfer_times
    from noblewoods.spec import load_yaml

    raw = load_yaml(Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml")["hardware"]
    raw["clock_domains"]["domains"] = {
        "array": {"members": ["compute:mxu", "memory:local", "controller:local"], "clock_ghz": 0.25},
    }
    hw = hardware_from_dict(raw)
    access = {"local": {"payload": LevelTraffic(read_bytes=64)}}
    nominal = transfer_times(hw, access, 1.0)["memory:local"]
    limited = transfer_times(hw, access, 0.5, f_off=1.0)["memory:local"]
    assert limited == 2 * nominal


def test_native_attention_scratch_visits_have_one_physical_route():
    from math import ceil
    from pathlib import Path

    from noblewoods.design import evaluate_config

    case = Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml"
    result = evaluate_config(case, detail=True)
    kernel, = result["report"]["ops"]
    assert kernel["mapped_traffic"]["local"]["scores"]["write_bytes"] == 1024
    assert kernel["mapped_traffic"]["local"]["probabilities"]["read_bytes"] == 512
    energy = kernel["energy_by_component"]
    assert bridge_component(("compute:mxu", "compute:vpu")) not in energy
    bridges = {tuple(row["endpoints"]): row for row in result["constraints"]["clock_domains"]["crossings"]}
    pair = ("compute:vpu", "controller:local")
    bridge = bridges[pair]
    # The vector member reads scores, writes probabilities and issues one
    # local request per score word. The matrix member owns the reverse visits.
    scratch = kernel["mapped_traffic"]["local"]
    width = bridge["word_bytes"]
    vector_words = 2 * ceil(scratch["scores"]["read_bytes"] / width)
    vector_words += ceil(scratch["probabilities"]["write_bytes"] / width)
    vector_words += sum(2 * ceil(row["read_bytes"] / width) + ceil(row["write_bytes"] / width)
                        for name, row in scratch.items() if name.startswith("softmax."))
    assert energy[bridge_component(pair)] == pytest.approx(
        vector_words * bridge["energy_pj_per_word"] * 1e-12)
    pair = ("compute:mxu", "controller:local")
    bridge = bridges[pair]
    width = bridge["word_bytes"]
    matrix_words = 2 * sum(ceil(scratch[name]["read_bytes"] / width)
                           for name in ("key", "query", "value", "probabilities"))
    matrix_words += sum(ceil(scratch[name]["write_bytes"] / width) for name in ("scores", "output"))
    assert energy[bridge_component(pair)] == pytest.approx(matrix_words * bridge["energy_pj_per_word"] * 1e-12)


def test_staged_transfer_lands_at_the_buffer_before_consumption():
    raw = hardware()
    raw["links"] = {
        "delivery": {"kind": "wire_2d", "energy_pj_per_bit": 1.0, "activity": 0.5,
                     "lanes": 128, "wires_per_bit": 1, "lane_rate_gbps": 0.4, "transfer_clock_ghz": 0.4},
    }
    source = raw["memory"][0]
    raw["memory"].insert(0, {**deepcopy(source), "name": "buffer"})
    source.update(link=["delivery"], request_path=["delivery"], io_included=False,
                  staged_through=["buffer"], staging_buffer_bytes={"buffer": 128})
    source["controller_pipeline"]["memory_side_links"] = 0
    hw = hardware_from_dict(raw)
    report = evaluate(hw, workload(), pin={"data": "scratch"}, include_latency=False, provenance=False)
    energy = report.ops[0].energy_by_component
    bridges = hw.meta["_clock_bridges"]
    n_words = {"controller:buffer ↔ link:delivery": 6,
               "compute:arithmetic ↔ link:delivery": 4,
               "compute:arithmetic ↔ controller:buffer": 12}
    for name, expected in n_words.items():
        pair = tuple(name.split(" ↔ "))
        assert energy[bridge_component(pair)] == pytest.approx(expected * bridges[pair].send_pj * 1e-12)


def test_ring_rounds_each_dependent_message():
    raw = hardware()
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
    assert report.ops[0].terms_s[component] == pytest.approx(12 * bridge.seconds())


def test_wafer_collective_uses_each_installed_edge_and_concurrent_regions():
    from noblewoods.run import load_hw
    from noblewoods.wafer import WaferTraffic, _routed_edges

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


@pytest.mark.parametrize("frequency", [20.0, 0.8002, 1e-320])
def test_clock_inputs_reject_unqualified_or_nonrepresentable_periods(frequency):
    raw = hardware()
    raw["compute"][0].update(freq_ghz=frequency, rate_ceiling_ghz=frequency)
    with pytest.raises(ValueError, match=r"hardware\.compute\.arithmetic\.freq_ghz"):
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


def test_handoff_defaults_are_reported_with_fixed_plan_sensitivity(capsys):
    from pathlib import Path
    import re

    from noblewoods.cli import main

    case = Path(__file__).resolve().parents[1] / "examples/design/clock_domains.yaml"
    assert main(["design", str(case)]) == 0
    console = capsys.readouterr().out
    assert "Routed skew, clock distribution and metastability reliability are unqualified." in console
    assert "clock_handoff.word_service" in console
    assert "clock_handoff.power" in console
    assert "tokens/J change" in console
    assert re.search(r"^[\d,.]+ tokens/s .* \| [\d,.]+ tokens/J$", console, re.MULTILINE)
    raw = hardware()
    raw["compute"][0]["leakage_w"] = 0.01
    raw["memory"][0]["leakage_w"] = 0.01
    report = evaluate(hardware_from_dict(raw), workload(), provenance=False)
    rows = {row["path"]: row["sensitivity"] for row in report.default_assumptions}
    service = rows["clock_handoff.word_service"]["tokens_per_s_change_fraction"]
    assert service["lower"] > 0 > service["upper"]
    power = rows["clock_handoff.power"]["tokens_per_j_change_fraction"]
    assert power["lower"] > 0 > power["upper"]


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


def test_carrier_handoff_power_stays_in_the_package():
    from dataclasses import replace

    from noblewoods.run import load_hw

    hw = load_hw("fabric_hbm_hybrid_cache")
    wl = workload()
    actual = evaluate(hw, wl, pin={"data": "hbm"}, include_latency=False, provenance=False)
    placement = hw.meta["_clock_bridges"]
    pair = ("controller:hbm", "device:hbm")
    installed = placement[pair]
    assert installed.host == "carrier" and not installed.on_logic_die
    moved = dict(placement)
    moved[pair] = replace(installed, on_logic_die=True)
    same_package = replace(hw, meta={**hw.meta, "_clock_bridges": moved})
    on_logic = evaluate(same_package, wl, pin={"data": "hbm"}, include_latency=False, provenance=False)
    assert actual.chip_energy_j == on_logic.chip_energy_j
    assert actual.step_time_s == on_logic.step_time_s
    dynamic = actual.energy_by_component[bridge_component(pair)] / actual.step_time_s
    assert on_logic.power_on_die_w - actual.power_on_die_w == pytest.approx(
        dynamic + installed.leakage_w + installed.idle_clock_w)


@pytest.mark.parametrize("frequency", [1000.0, 1e-320])
def test_serving_inspection_rejects_invalid_external_clocks_and_shows_effective_rate(
        frequency, tmp_path, capsys):
    from noblewoods.cli import main
    from noblewoods.design import inspect_config
    from noblewoods.run import load_hw
    from noblewoods.serving_transport import compile_transport_routes

    def pool(preset):
        return {"hardware": {"extends": preset, "system": {"packages": 1, "ranks_per_package": 1, "between": None}}}

    case = {
        "pools": {"west": pool("fabric_hbm"), "east": pool("fabric_direct_dram")},
        "stages": [{"name": "send", "pool": "west"}, {"name": "receive", "pool": "east"}],
        "transfers": [{"from": "send", "to": "receive", "tensor": "activation", "link": "pipe"}],
        "links": {"pipe": {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 20,
                           "length_mm": 100, "transfer_clock_ghz": frequency}},
    }
    with pytest.raises(ValueError, match=r"links\.pipe\.transfer_clock_ghz"):
        inspect_config(case)
    with pytest.raises(ValueError, match=r"links\.pipe\.transfer_clock_ghz"):
        compile_transport_routes(load_hw("fabric_hbm"), "west",
                                 {"pipe": {"bandwidth_bytes_per_s": 10e9, "transfer_clock_ghz": frequency}})
    case["links"]["pipe"]["transfer_clock_ghz"] = 0.4
    config, output = tmp_path / "serving.yaml", tmp_path / "inspect.json"
    config.write_text(json.dumps(case))
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    endpoint = json.loads(output.read_text())["links"]["pipe"]["endpoints"]["west"]
    assert endpoint["external_clock_ghz"] == 0.4
    assert endpoint["effective_bandwidth_bytes_per_s"] < endpoint["bandwidth_bytes_per_s"]
    assert "GB/s effective, external clock 0.4 GHz" in console

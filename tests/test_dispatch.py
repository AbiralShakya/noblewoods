"""Hand-computed command readiness, backpressure and hardware isolation."""

from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import yaml

from noblewoods.dispatch import Control, ReadyCommands, Sequencer, pcie_standard, resolve_control
from noblewoods.evaluate import _Kernel, _schedule
from test_evaluate_helpers import toy_hw
from test_serving_invariants import model

NS = 1e-9
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "design" / "host_dispatch.yaml"


def run_commands(durations, queue, *, seq_latency=10, interval=2):
    hw = toy_hw()
    unit = hw.compute[0].name
    kernels = [_Kernel(str(i), [i], (unit,), False, deps={i - 1} if i else set())
               for i in range(len(durations))]
    protocol = Control("on_chip_sequencer", Sequencer(1, seq_latency, interval, queue, "Declared cycle model"))
    state = ReadyCommands(protocol, len(durations))
    seconds, starts = _schedule(hw, kernels, [value * NS for value in durations], False,
                               with_launch=False, commands=state)
    return seconds / NS, [start / NS for start in starts]


def test_first_ready_has_no_unused_final_interval():
    seconds, starts = run_commands([1, 1, 1], 4)
    assert starts == pytest.approx([10, 12, 14])
    assert seconds == pytest.approx(15)
    slow, starts = run_commands([3, 9, 7], 4)
    assert starts == pytest.approx([10, 13, 22])
    assert slow == pytest.approx(29)


def test_finite_queue_releases_capacity_at_device_start():
    end, starts = run_commands([20, 2, 2], 1)
    assert starts == pytest.approx([10, 30, 40])
    assert end == pytest.approx(42)
    assert end > run_commands([20, 2, 2], 4)[0]


def test_pcie_protocol_physics_and_graph_publication():
    declared = yaml.safe_load(EXAMPLE.read_text())["options"]["control"]
    eager = resolve_control(declared, toy_hw(), "eager")
    host = eager.host
    # Two aligned lines copied with load/store pairs. Four serialized L1
    # accesses, 24 copy instructions, publication fence and MMIO store.
    assert host.cpu_s / NS == pytest.approx(38)
    rate = 4 * 16e9 * (128 / 130) / 8
    assert host.doorbell_s == pytest.approx(28 / rate, abs=1e-20)
    assert host.request_packets_s == pytest.approx((24 / rate, 24 / rate), abs=1e-20)
    assert host.response_packets_s == pytest.approx((84 / rate, 52 / rate), abs=1e-20)
    assert host.propagation_s / NS == pytest.approx(4 + 100 / 150)
    declared["host"]["protocol"]["pre_recorded"] = True
    graph = resolve_control(declared, toy_hw(), "graph")
    assert graph.host.cpu_s / NS == pytest.approx(2)
    assert graph.host.prerecord_s / NS == pytest.approx(36)
    hw = toy_hw()
    kernels = [_Kernel(str(i), [i], (hw.compute[0].name,), False) for i in range(3)]
    queued = ReadyCommands(eager, 3)
    recorded = ReadyCommands(graph, 3)
    sync = ReadyCommands(replace(eager, waits=(1,)), 3)
    ends = []
    for state in (queued, recorded, sync):
        elapsed, starts = _schedule(hw, kernels, [100 * NS] * 3, False, commands=state, with_launch=False)
        ends.append(max(elapsed, state.final_signal))
        assert state.final_signal > starts[-1] + 100 * NS
    assert recorded.launches == 1 and queued.launches == sync.launches == 3
    assert sync.signals == 2 and queued.signals == recorded.signals == 1
    assert ends[1] < ends[0] < ends[2]


def test_pcie_flit_mode_packets_occupy_whole_flits():
    flit = pcie_standard()["flit_mode"]
    assert flit["tlp_bytes"] + flit["dlp_bytes"] + flit["crc_bytes"] + flit["ecc_bytes"] == flit["flit_bytes"]
    declared = yaml.safe_load(EXAMPLE.read_text())["options"]["control"]
    declared["host"]["pcie"].update(generation=6, lanes=16)
    host = resolve_control(declared, toy_hw(), "eager").host
    raw = 16 * 64e9 / 8  # 128 GB/s per direction before the flit's DLP, CRC and ECC bytes
    assert host.host_sources["effective_bytes_per_s_per_direction"] == pytest.approx(raw * 236 / 256)
    assert "6.0" in host.host_sources["specification"]["document"]
    # Each packet here fits in the 236 TLP bytes of one flit and is released
    # with that flit: 256 B at 128 GB/s = 2 ns.
    flit_s = 256 / raw
    assert host.doorbell_s == pytest.approx(flit_s)
    assert host.request_packets_s == pytest.approx((flit_s, flit_s))
    assert host.response_packets_s == pytest.approx((flit_s, flit_s))
    # A 4 KiB completion: 4096 B payload + 12 B header spans 18 flits.
    declared["host"]["protocol"]["argument_bytes"] = 4096
    declared["host"]["pcie"].update(max_payload_bytes=4096, max_read_request_bytes=4096)
    large = resolve_control(declared, toy_hw(), "eager").host
    assert large.response_packets_s[-1] == pytest.approx(18 * flit_s)
    declared["host"]["pcie"]["generation"] = 5
    gen5 = resolve_control(declared, toy_hw(), "eager").host
    gen5_rate = 16 * 32e9 * 128 / 130 / 8
    assert gen5.host_sources["effective_bytes_per_s_per_direction"] == pytest.approx(gen5_rate)
    assert gen5.response_packets_s[-1] == pytest.approx((4096 + 12 + 8) / gen5_rate)
    # Flit Mode shortens bulk transfers but waits for a whole flit on a lone doorbell.
    assert large.response_packets_s[-1] < gen5.response_packets_s[-1]
    assert large.doorbell_s > gen5.doorbell_s


@pytest.mark.parametrize(("generation", "lanes", "diagnostic"), [
    (7, 4, "host.pcie.generation"),
    (6, 32, "host.pcie.lanes"),
    (6, 12, "host.pcie.lanes"),
])
def test_pcie_generation_and_flit_width_name_the_field(generation, lanes, diagnostic):
    declared = yaml.safe_load(EXAMPLE.read_text())["options"]["control"]
    declared["host"]["pcie"].update(generation=generation, lanes=lanes)
    with pytest.raises(ValueError) as error:
        resolve_control(declared, toy_hw(), "eager")
    assert f"options.control.{diagnostic}:" in str(error.value)


def test_host_protocol_declaration_applies_to_each_hardware_description():
    from noblewoods.run import load_hw

    card = EXAMPLE.parents[2] / "validation" / "gpu" / "design" / "a100_pcie_80gb.yaml"
    hardware = (toy_hw(), load_hw("fabric_hbm"), load_hw(card))
    declaration = yaml.safe_load(EXAMPLE.read_text())["options"]["control"]
    expected = resolve_control(declaration, hardware[0], "eager")
    for hw in hardware:
        assert resolve_control(declaration, hw, "eager", use_assertions=False) == expected
        effective = resolve_control(declaration, hw, "eager")
        receipt = hw.meta.get("asserted_inputs", {}).get("dispatch.host_submit_time")
        if receipt:
            assert effective.host.cpu_s == receipt["value"]
            assert effective.asserted["dispatch.host_submit_time"]["source"] == receipt["source"]
            assert effective.asserted["dispatch.host_submit_time"]["derived_value"] == expected.host.cpu_s
        else:
            assert effective == expected
        undeclared = {**declaration, "host": {**declaration["host"], "vendor_software": {}}}
        with pytest.raises(ValueError, match=r"options\.control\.host\.vendor_software"):
            resolve_control(undeclared, hw, "eager")


def test_fan_in_visibility_can_be_hidden_by_the_other_producer():
    hw = toy_hw()
    left, right = (unit.name for unit in hw.compute[:2])
    kernels = [_Kernel("left", [0], (left,), False), _Kernel("right", [1], (right,), False),
               _Kernel("join", [2], (left,), False, deps={0, 1})]
    # Give the producers independent modeled engines.
    hw = replace(hw, compute=[replace(unit, concurrent_with=[right if unit.name == left else left])
                              for unit in hw.compute])
    base, starts = _schedule(hw, kernels, [4 * NS, 10 * NS, NS], False)
    assert starts == pytest.approx([0, 0, 10 * NS], abs=1e-18)
    hidden, _ = _schedule(hw, kernels, [4 * NS, 10 * NS, NS], False, visibility=([{}, {}, {0: ("x",)}], 2 * NS))
    exposed, _ = _schedule(hw, kernels, [4 * NS, 10 * NS, NS], False, visibility=([{}, {}, {1: ("y",)}], 2 * NS))
    assert hidden == base
    assert exposed - base == pytest.approx(2 * NS, abs=1e-18)


@pytest.mark.parametrize("term", ["memory", "fill", "handoff", "dispatch"])
def test_fixed_clock_monotonicity_for_positive_fixed_time(term):
    rng = Random(344)
    for _ in range(16):
        durations = [rng.randint(1, 20) for _ in range(4)]
        added = rng.randint(1, 10)
        if term in {"memory", "fill"}:
            before = run_commands(durations, 4)[0]
            durations[1] += added
            after = run_commands(durations, 4)[0]
        elif term == "dispatch":
            before = run_commands(durations, 4)[0]
            after = run_commands(durations, 4, seq_latency=10 + added, interval=2 + added)[0]
        else:
            hw = toy_hw()
            unit = hw.compute[0].name
            kernels = [_Kernel("a", [0], (unit,), False), _Kernel("b", [1], (unit,), False, deps={0})]
            before, _ = _schedule(hw, kernels, [x * NS for x in durations[:2]], False)
            after, _ = _schedule(hw, kernels, [x * NS for x in durations[:2]], False,
                                 visibility=([{}, {0: ("output",)}], added * NS))
        assert 1 / after <= 1 / before


def test_dispatch_toggle_keeps_power_limited_hardware_and_energy():
    from noblewoods.design import evaluate_config

    data = yaml.safe_load(EXAMPLE.read_text())
    data["workload"]["model"] = str(EXAMPLE.with_name("causal_attention.json"))
    data["hardware"] = {"extends": "fabric_hbm", "power_limit_w": 8.92, "clock_domains": {"mode": "shared"}}
    data["options"]["estimate_range"] = False
    data["options"]["exclude_terms"] = ["thermal"]
    fast = evaluate_config(data)
    data["options"]["control"]["host"]["host_cpu"]["clock_ghz"] = .01
    slow = evaluate_config(data)
    assert slow["results"] == fast["results"]
    assert slow["constraints"] == fast["constraints"]
    assert slow["fixed_operation_time"]["launch_dispatch"]["exposed_s"] > fast["fixed_operation_time"]["launch_dispatch"]["exposed_s"]
    assert fast["results"]["energy_by_component"]
    assert "power limit" in fast["constraints"]["clock_limited_by"]


@pytest.mark.parametrize("mode,edges", [("double_buffered", 4), ("pipelined", 1)])
def test_analytic_edge_cycles_follow_realized_fold_mode(mode, edges):
    from noblewoods.mappers.builtin import AnalyticMapper
    from test_evaluate_helpers import gemm

    hw = toy_hw()
    array = replace(hw.compute[0], shape=[8, 8], fold_pipelining=mode)
    op = gemm("fold", m=16, n=16, k=16)
    homes = {access.tensor.name: hw.memory[0] for access in op.accesses}
    mapping = AnalyticMapper().map(op, array, hw, homes)
    assert mapping.pipeline_edges == (14 * edges, edges, "derived")
    asserted = replace(array, pipeline_fill_drain_cycles=2)
    changed = AnalyticMapper().map(op, asserted, hw, homes)
    assert changed.pipeline_edges == (2 * edges, edges, "asserted (user)")
    assert changed.cycles < mapping.cycles


@pytest.mark.parametrize("ctas,waves", [(1, 1), (4, 1), (5, 2)])
def test_gpu_cta_schedule_counts_ramp_and_tail_once_per_wave(ctas, waves):
    from noblewoods.derivations import gemm_tiling as tiling

    # Two SMs with two resident CTAs each, one warp per CTA. The timing
    # fixture supplies values directly, independently of any card trace.
    gpu = tiling.GpuSpec(sms=2, max_ctas_per_sm=2, l2_bytes_per_clk=16, mem_latency_cycles=10)
    tile = tiling.Tile(tile_m=16, tile_n=16, tile_k=16, stages=1, threads=32)
    result = tiling.gemm_time(16, 16 * ctas, 16, tile, 1, gpu=gpu)
    assert result["ctas"] == ctas and result["ctas_per_sm"] == 2
    assert result["waves"] == waves
    # One 16×16 input tile per operand and one 16×16 output at two B/element.
    assert result["edge_s"] == pytest.approx(waves * (10 + 3 * 16 * 16 * 2 / 8) * NS)


def test_rate_level_without_pipeline_or_port_inputs_reports_partial_terms():
    from noblewoods.evaluate import evaluate
    from noblewoods.ir import Access, Op, Tensor
    from test_evaluate_helpers import wl_of

    tensor = Tensor("input", "activation", 32, "bf16")
    vector = Op("read", "vector", "decode", 1, "bf16", (Access(tensor, tensor.bytes),),
                vector_ops={"add": 1})
    row = evaluate(toy_hw(), wl_of([vector]), include_latency=True).fixed_operation_time
    assert row["memory_first_access"]["status"] == "incomplete"
    assert row["memory_first_access"]["local_s"] > 0
    assert row["memory_first_access"]["missing"] == ["memory.sram.latency_ns"]
    assert row["pipeline_fill_drain"]["status"] == "incomplete"
    assert row["pipeline_fill_drain"]["missing"] == ["compute.vpu.pipeline_depth_cycles"]
    assert row["kernel_handoff"]["status"] == "inapplicable"
    assert row["launch_dispatch"]["status"] == "incomplete"


@pytest.mark.parametrize(("block", "field", "value", "diagnostic"), [
    ("host_cpu", "source", "Measured on a proprietary CPU", "host.host_cpu.source"),
    ("host_cpu", "clock_ghz", 5e307, "host.host_cpu.clock_ghz"),
    ("pcie", "propagation_mm_per_ns", 3000, "host.pcie.propagation_mm_per_ns"),
    ("sequencer", "clock_ghz", 5e307, "sequencer.clock_ghz"),
    ("sequencer", "clock_ghz", 1e-320, "sequencer.clock_ghz"),
])
def test_bad_dispatch_input_names_the_field(block, field, value, diagnostic):
    declared = yaml.safe_load(EXAMPLE.read_text())["options"]["control"]
    scope = declared if block == "sequencer" else declared["host"]
    scope[block][field] = value
    with pytest.raises(ValueError) as error:
        resolve_control(declared, toy_hw(), "eager")
    assert f"options.control.{diagnostic}:" in str(error.value)


def test_routed_pool_dispatch_matches_global_and_validates_scope(model):
    from noblewoods.design import evaluate_config, inspect_config
    from test_serving_invariants import stage

    data = {"pools": {"source": {"hardware": "fabric_sram_mesh", "parallelism": {"tp": 2, "pp": 2}}},
            "stages": [stage(model, "extend", "source", "decode")],
            "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}},
            "options": {"estimate_range": False}}
    data["stages"][0]["workload"]["batch"] = 1
    del data["stages"][0]["workload"]["parallelism"]
    seq = {"style": "on_chip_sequencer", "sequencer": {
        "clock_ghz": 1, "issue_cycles": 5000, "initiation_cycles": 2000, "queue_entries": 2,
        "source": {"classification": "characterization", "basis": "Declared cycle counts from sequencer RTL"}}}
    pool = data["pools"]["source"]
    pool["control"] = seq
    local = evaluate_config(data)
    del pool["control"]
    data["options"]["control"] = seq
    shared = evaluate_config(data)
    assert local["results"] == shared["results"]
    assert local["fixed_operation_time"] == shared["fixed_operation_time"]
    dispatch = local["fixed_operation_time"]["launch_dispatch"]
    assert "physical_paths" in local["schedule"]
    assert dispatch["style"] == "on_chip_sequencer"
    assert dispatch["first_ready_s"] == pytest.approx(5000 * NS)
    assert dispatch["exposed_s"] > 0
    assert "routed_pipeline.cross_partition_dispatch" in dispatch["missing"]
    pool["control"] = {"style": "nonsense"}
    for entry_point in (evaluate_config, inspect_config):
        with pytest.raises(ValueError, match=r"pools\.source\.control\.style:"):
            entry_point(data)
    with pytest.raises(ValueError, match=r"options\.control\.style:"):
        inspect_config({"hardware": "fabric_hbm", "options": {"control": pool["control"]}})


def test_declared_mesh_routes_dispatch_without_placed_hardware_metadata(model):
    from noblewoods.design import _runtime_options
    from noblewoods.routed_pipeline import applies, evaluate_routed_call
    from noblewoods.run import ModelSource, load_hw, make_scenario

    physical = load_hw("fabric_sram_mesh")
    flat = replace(physical, meta={key: value for key, value in physical.meta.items() if key != "fabric"})
    scenario = make_scenario("decode", 1, 16, {}, {"tp": 2, "pp": 2})
    options = _runtime_options({"control": {"style": "on_chip_sequencer", "sequencer": {
        "clock_ghz": 1, "issue_cycles": 5000, "initiation_cycles": 2000, "queue_entries": 2,
        "source": {"classification": "characterization", "basis": "Declared cycle counts from sequencer RTL"},
    }}}, EXAMPLE.parent)
    reports = []
    for hw in (physical, flat):
        assert applies(hw, scenario)
        reports.append(evaluate_routed_call(hw, ModelSource(str(model)), scenario, options, None))
    assert reports[0]["fixed_operation_time"]["launch_dispatch"] == reports[1]["fixed_operation_time"]["launch_dispatch"]
    assert reports[1]["fixed_operation_time"]["launch_dispatch"]["first_ready_s"] == pytest.approx(5000 * NS)
    assert reports[0]["results"]["tokens_per_s"] == reports[1]["results"]["tokens_per_s"]


@pytest.mark.parametrize("class_value", ["measurement", "implementation_proxy", "declaration"])
def test_hypothetical_cpu_refuses_ineligible_source_classes(class_value):
    declared = yaml.safe_load(EXAMPLE.read_text())["options"]["control"]
    declared["host"]["host_cpu"]["source"] = {"classification": class_value, "basis": "Host proxy"}
    with pytest.raises(ValueError, match=r"options\.control\.host\.host_cpu\.source\.classification:"):
        resolve_control(declared, toy_hw(), "eager")


def test_cpu_default_assumption_reports_sensitivity_in_both_outputs(tmp_path, capsys):
    import json

    from noblewoods.cli import main

    out = tmp_path / "host.json"
    assert main(["design", str(EXAMPLE), "--json-out", str(out)]) == 0
    report = json.loads(out.read_text())["fixed_operation_time"]["launch_dispatch"]
    assumption = report["default_assumption"]
    assert assumption["field"] == "options.control.host.host_cpu"
    [fast, slow] = assumption["sensitivity"]
    assert fast["cpu_time_multiplier"] == .5 and slow["cpu_time_multiplier"] == 1.5
    assert fast["exposed_s"] < report["exposed_s"] < slow["exposed_s"]
    assert fast["hardware_throughput_change"] == slow["hardware_throughput_change"] == 0
    console = capsys.readouterr().out
    assert f"Default assumption  {assumption['field']} | {assumption['basis']}" in console
    assert "CPU time ×0.5" in console and "CPU time ×1.5" in console


def test_dispatch_assertions_replace_derived_stages_at_their_physical_boundary():
    from noblewoods.design import evaluate_config

    data = yaml.safe_load(EXAMPLE.read_text())
    data["workload"]["model"] = str(EXAMPLE.with_name(data["workload"]["model"]))
    nominal = evaluate_config(data)
    data["asserted"] = {
        "dispatch.host_submit_time": {"value": "70 ns", "source": "Declared host contract", "scope": "design"},
        "dispatch.sequencer.issue_latency": {"value": "3 ns", "source": "Controller specification", "scope": "design"},
    }
    result = evaluate_config(data)
    launch = result["fixed_operation_time"]["launch_dispatch"]
    host = result["results"]["asserted"]["dispatch.host_submit_time"]
    assert host["classification"] == "asserted (user)"
    assert host["source"] == "Declared host contract"
    assert host["derived_value"] == pytest.approx(38 * NS)
    assert host["controlled_sensitivity"]["first_ready_s"] == pytest.approx(32 * NS)
    assert launch["stage_seconds"]["host_submission_s"] == pytest.approx(70 * NS)
    assert launch["stage_seconds"]["sequencer_issue_s"] == pytest.approx(3 * NS)
    assert result["results"]["tokens_per_s"] == nominal["results"]["tokens_per_s"]
    data["asserted"]["dispatch.route_delay"] = {"value": "0.1 ns", "source": "Invalid path", "scope": "design"}
    with pytest.raises(ValueError, match=r"asserted.dispatch.route_delay.value"):
        evaluate_config(data)


def test_disabled_dispatch_still_validates_realized_wait_index(tmp_path, capsys):
    import json

    from noblewoods.cli import main

    data = yaml.safe_load(EXAMPLE.read_text())
    data["workload"]["model"] = str(EXAMPLE.with_name("causal_attention.json"))
    data["options"].update(estimate_range=False, exclude_terms=["launch"])
    data["options"]["control"]["host_wait_after"] = [1000]
    path = tmp_path / "dispatch.json"
    path.write_text(json.dumps(data))
    assert main(["design", str(path)]) == 2
    error, = capsys.readouterr().err.splitlines()
    assert "options.control.host_wait_after: command index exceeds realized kernel count" in error

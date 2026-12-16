"""Exercise linked pricing and dispatch with independently checkable heat inputs."""

from dataclasses import replace
from math import fsum
from types import SimpleNamespace

import pytest

from noblewoods import design, serving
from noblewoods.evaluate import BITS_PER_BYTE, PJ
from noblewoods.ir import Scenario
from noblewoods.latency import RequestClass
from noblewoods.serving_schedule_heat import QUALIFIED
from noblewoods.serving_simulation import simulate_graph
from noblewoods.serving_transport import TransferLeg
from noblewoods.thermal import PackageThermal
from noblewoods.spec import (ComputeUnit, HardwareSpec, Interconnect, MemoryLevel, PackageSpec, SystemSpec,
                             ThermalSpec)


def _module(xs, adapter_idle, limit, board_limit, *, routed=False):
    def rect(x, width):
        return {"x_mm": x, "y_mm": 0, "width_mm": width, "height_mm": 2}

    devices = [{"dies": {"logic": {**rect(x, 2), "orientation": "N", "origin_mm": [x, 0], "layer": 0}}}
               for x in xs]
    blocks = {"array/0": rect(0, 1), "serving/edge": rect(1, 1)}
    memory, interconnect = [], Interconnect()
    if routed:
        blocks["serving/edge"] = rect(1, 0.5)
        blocks.update({key: rect(1.5 + i / 8, 1 / 8) for i, key in enumerate(
            ("collective/between/0", "collective/between/1", "sram/buffer/0/0", "sram/buffer/0/1"))})
        memory = [MemoryLevel("buffer", 8, 4.0, 0.5 / (BITS_PER_BYTE * PJ),
                              technology="sram", stream_efficiency=1.0)]
        interconnect = Interconnect(
            topology="mesh2d", link_bandwidth_bytes_per_s=1.0, links_per_chip=2, latency_us=0,
            energy_pj_per_bit=2.0 / (BITS_PER_BYTE * PJ),
            endpoint_energy_split={"tx_fraction": 1.0, "source": "All fixture wire energy is on the transmitter."})
    floorplan = {
        "dies": {"logic": {"width_mm": 2, "height_mm": 2, "blocks": blocks}},
        "package": {"frame": "assembly", "width_mm": 12, "height_mm": 4, "ranks": devices},
    }
    hardware = HardwareSpec(
        "module", [ComputeUnit("core", "vector")], memory,
        package=PackageSpec(kind="2.5d", area_mm2=4, power_limit_w=board_limit),
        system=SystemSpec(chips=len(xs), interconnect=interconnect),
        thermal=ThermalSpec(model="hotspot", policy="reject", ambient_c=45, tj_max_c={"*": limit}),
        meta={"fabric": {"dies": [{"name": "logic", "role": "logic", "area_mm2": 4}],
                         "ranks_per_package": len(xs), "interposer_outline_mm2": 48, "floorplan": floorplan},
              "serving_adapter_idle_w_by_chip": {"edge": adapter_idle}},
    )
    return SimpleNamespace(hardware=hardware, package="assembly", replicas=1)



def test_separate_package_linked_heat_uses_billed_dispatch(monkeypatch, tmp_path):
    # Fully specified boundary receipts with a linear, independently
    # checkable cooler on each package. The serving graph and scheduler use
    # their normal copy, adapter and wire accounting interfaces.
    pools = {}
    for name, adapter_idle, installed in (("prompt_board", 0.5, 1), ("generation_board", 0.75, 2)):
        module = _module((0,), (adapter_idle,), 90.0, 100.0)
        hardware = module.hardware
        hardware = replace(hardware, compute=[replace(hardware.compute[0], leakage_w=1.0)],
                           system=replace(hardware.system, chips=installed), meta={
            **hardware.meta, "serving_adapter_idle_w": {"edge": adapter_idle},
            "serving_adapter_idle_w_by_chip": {},
            "fabric": {**hardware.meta["fabric"], "networks": {}},
        })
        pools[name] = serving.Pool(hardware, 1, {}, (), name)

    def conduction(model, power, *, stack_override=None):
        stack, blocks, _ = model.geometry
        stack = stack_override or stack
        temperature = stack.cooling.ambient_c + fsum(power.values())
        limit = model.hw.thermal.tj_max_c["*"]
        return {"grid": [stack.grid_rows, stack.grid_cols], "limiting": "logic",
                "tj_max_c": {"logic": limit}, "margin_c": limit - temperature,
                "tj_c": {"logic": temperature}, "ambient_c": stack.cooling.ambient_c,
                "power_on_stack_w": power, "block_temperature_c": dict.fromkeys(blocks, temperature)}

    monkeypatch.setattr(PackageThermal, "solve", conduction)
    source = SimpleNamespace(build={}, is_fixed=False, ref="transformer", local_path=tmp_path / "transformer.json",
                             model_config=lambda: SimpleNamespace(provenance={}))
    stages = {phase: serving.Stage(phase, name, source, Scenario(phase, 1, 8), None, (), None)
              for phase, name in zip(("prefill", "decode"), pools, strict=True)}
    edge = {"link": "edge", "from": "prefill", "to": "decode", "tensor": "kv_cache", "overlap": False}
    options = {"exclude_terms": (), "floor_boundary": None}
    analytical = {"requests": {"prefill_fraction": 1.0, "decode_tokens": 2}}
    completion = {"status": "complete", "missing": [], "added_kernel_s": 0.0}
    fault = None

    def workload(_, scenario):
        return SimpleNamespace(phase=scenario.phase, seq_len=scenario.seq_len, batch=scenario.batch,
                               meta={}, expert_program=None)

    def report(stage, pool, call, policy):
        assert policy.get("_capture_scheduled_heat") or fault == "timing"
        hw = pool.hardware
        idle = hw.meta["serving_adapter_idle_w"]["edge"]
        clock = 0.25
        local = "endpoint:logic:array/0"
        static = {"static:" + local: 1.0, "static:serving_adapter:edge": idle,
                  "static:clock:core:site:" + local: clock}
        seconds = 2.0
        dynamic = 8.0 if stage.scenario.phase == "prefill" else 6.0
        standby = 1.0 + idle + clock
        active = standby + dynamic / seconds
        spare = hw.system.chips - 1
        installed_idle = spare * standby
        energy = (active + installed_idle) * seconds
        _, blocks, _ = PackageThermal(hw).geometry
        detail = {
            "status": QUALIFIED, "block_assignments": blocks,
            "power_on_stack_w": {next(iter(blocks)): active}, "power_off_stack_w": {},
            "power_map_power_w_per_package": active, "installed_idle_power_w": installed_idle,
            "installed_mapped_power_w": active + installed_idle, "leakage_w_per_rank": {},
            "package_occupancy": [{"packages": 1, "active_ranks_per_package": 1,
                                   "mapped_w_per_package": active, "idle_w_per_package": 0.0, "status": QUALIFIED}],
            "energy_balance": {"report_interval_s": seconds, "stage_interval_s": seconds,
                               "report_j_installed": energy, "report_j_per_rank": active * seconds,
                               "installed_idle_j": installed_idle * seconds,
                               "pipeline_bubble_static_j_installed": 0.0, "mapped_stage_j_installed": energy},
        }
        if spare:
            detail["package_occupancy"].append({"packages": spare, "active_ranks_per_package": 0,
                                                "mapped_w_per_package": standby,
                                                "idle_w_per_package": standby, "status": QUALIFIED})
        if fault == "call":
            detail.pop("energy_balance")
        if fault == "standby":
            static.pop("static:" + local)
        return SimpleNamespace(
            feasible=True, infeasibility_reasons=(), chips=1, thermal_detail=detail, metric_coverage={}, missing_energy=(),
            power_limit_w=hw.package.power_limit_w, unchecked_constraints=dict, memory_completion=completion,
            fixed_operation_time={}, clock_limited_by=(), expert_routing=None, step_time_s=seconds, pipeline_idle_w={},
            energy_by_component={"static": seconds, "static:serving_adapter:edge": seconds * idle,
                                 "clock:core": seconds * clock, local: dynamic},
            options={"include_latency": True}, system_energy_j=energy,
            _scheduled_heat=lambda: (seconds, ((0.0, seconds, {local: dynamic}),), static),
        )

    def stage_result(stage, _, call, pool, uses):
        return {"name": stage.name, "pool": stage.pool, "phase": stage.scenario.phase,
                "seconds_per_call": call.step_time_s, "service_seconds_per_request": call.step_time_s * uses,
                "energy_j_per_request": call.system_energy_j * uses, "calls_per_request": uses,
                "active_ranks": call.chips, "feasible": call.feasible, "infeasibility_reasons": [],
                "constraints": {"thermal": call.thermal_detail}}

    def copy(hw, stage, report, sizes, *, writes, completions, heat_j=None, **kwargs):
        assert writes == (stage.scenario.phase == "decode")
        assert sizes == {"kv": 1.0}
        completions.append(completion)
        if heat_j is not None and fault != "copy":
            heat_j["endpoint:logic:array/0"] += 1.0
        return 1.0, 1.0, 1.0

    def adapter(idle, seconds, joules, stream, stream_j):
        stream_s = (stream,) if stream else ()
        stream_energy = (stream_j,) if stream else ()
        return SimpleNamespace(
            name="edge", idle_w=idle, lane_count=1, handoffs=(), effective_bandwidth_bytes_per_s=1.0,
            streams=bool(stream),
            cost=lambda payload, messages, **_: TransferLeg(seconds, joules, payload, stream_s=stream_s,
                                                              stream_j=stream_energy),
            to_dict=lambda: {"idle_w": idle})

    def path(flight, *, streaming=True):
        tx_stream = (1.0, 2.0) if streaming else (0.0, 0.0)
        rx_stream = (0.5, 1.5) if streaming else (0.0, 0.0)
        route = {"pools": frozenset(pools), "bandwidth_bytes_per_s": 0.5, "effective_bandwidth_bytes_per_s": 0.5,
                 "propagation_s": flight, "latency_s": flight, "energy_pj_per_bit": 2.0 / (8 * PJ),
                 "attachment": "physical_channel", "length_mm": 1.0, "source": "Test channel",
                 "assumptions": {}, "timing_unknown": ("channel",) if fault == "timing" else (),
                 "length_source": "declared scalar", "endpoint_placements": dict.fromkeys(pools, {"block": "serving/edge"}),
                 "endpoints": {"prompt_board": adapter(0.5, 1.5, 3.0, *tx_stream),
                               "generation_board": adapter(0.75, 1.0, 2.0, *rx_stream)},
                 "range_costs": {("serving_standby", "prompt_board"): ("tx_idle", 0.25),
                                 ("serving_standby", "generation_board"): ("rx_idle", 0.5)}}
        return {"edge": route}

    monkeypatch.setattr(design, "_workload", workload)
    monkeypatch.setattr(serving, "_shared_stage_plans", lambda *_, **__: {})
    monkeypatch.setattr(serving, "_reserve_pool_capacity", lambda *_: {})
    monkeypatch.setattr(serving, "_stage_score", report)
    monkeypatch.setattr(serving, "_stage_result", stage_result)
    monkeypatch.setattr(serving, "_payload_kv", lambda *_: {"kv": 1.0})
    monkeypatch.setattr(serving, "_kv_endpoint", copy)

    def isolated(flight=0.25):
        return serving._ordinary("pipeline", stages, pools, [edge], path(flight), analytical, options, False)

    short = isolated()
    long = isolated(1.0)
    for point in (short, long):
        assert point["thermal"]["status"] == QUALIFIED, point["thermal"]
        assert point["results"]["feasible"] is True
        assert point["results"]["tokens_per_s"] > 0
        assert point["results"]["energy_j_per_request"] is point["results"]["tokens_per_j"] is None
        packages = point["thermal"]["packages"]
        assert packages["prompt_board"]["active_board_upper_w"] == pytest.approx(7.0)
        assert packages["generation_board"]["active_board_upper_w"] == pytest.approx(7.5)
        assert packages["generation_board"]["idle"]["spatial_upper_w"] == pytest.approx(2.0)
        assert packages["prompt_board"]["active"]["spatial_upper_w"] == pytest.approx(11.0)
        assert point["thermal"]["traces"][0]["dispatched_dynamic_j"] == pytest.approx(29.0)
    short_wire, = short["transfers"]
    long_wire, = long["transfers"]
    assert long_wire["seconds_per_call"] - short_wire["seconds_per_call"] == pytest.approx(0.75)
    assert long_wire["link_seconds_per_request"] == short_wire["link_seconds_per_request"]
    assert long_wire["link_energy_j_per_request"] == short_wire["link_energy_j_per_request"] == 2.0

    def repeated(duration=35.0, *, overlap=False, streaming=True):
        return simulate_graph(stages, pools, [{**edge, "overlap": overlap}], path(0.25, streaming=streaming), options,
                              ((RequestClass(8, 2),), {"prefill": (1, 8), "decode": (1, 9)}, 1),
                              {"arrival_rates_rps": [0.05], "arrival_process": "regular",
                               "duration_s": duration, "warmup_s": 0.5},
                              {"ttft_s": 15.0, "tpot_s": 3.0}, chunk=None, analytical_policy="pipeline")

    result = repeated()
    assert result["joint_thermal"]["status"] == QUALIFIED, result["joint_thermal"]
    trace, = result["joint_thermal"]["traces"]
    assert trace["drained"] and trace["dispatched_dynamic_j"] == pytest.approx(58.0)
    assert trace["measurement_dynamic_j"] == pytest.approx(56.0)
    assert result["best"]["completed_requests"] == 1
    assert result["best"]["slo_output_tokens_per_s"] > 0
    assert result["best"]["energy_j"] is None
    assert result["best"]["nominal_energy_j"] == pytest.approx(56.0 + (2.0 + 4.5) * 34.5)

    overlap = repeated(overlap=True, streaming=False)
    assert overlap["joint_thermal"]["status"] == QUALIFIED, overlap["joint_thermal"]
    trace, = overlap["joint_thermal"]["traces"]
    assert trace["drained"] and trace["dispatched_dynamic_j"] == pytest.approx(58.0)

    for fault, reason in (("call", "installed heat"), ("standby", "static ledger"), ("copy", "energy"),
                          ("timing", "incomplete physical completion")):
        failed = isolated()
        assert failed["results"]["feasible"] is None and failed["results"]["tokens_per_s"] is None
        assert any(reason in message for message in failed["thermal"]["missing"])
        failed = repeated()
        assert failed["best"] is None and failed["candidates"]
        assert all(row["energy_j"] is None and row["slo_output_tokens_per_s"] is None
                   for row in failed["candidates"])
        assert failed["joint_thermal"]["status"] != QUALIFIED
        assert any(reason in message for message in failed["joint_thermal"]["missing"])

    fault = None
    unfinished = repeated(duration=24)
    assert unfinished["best"] is None
    assert any("unfinished" in message for message in unfinished["joint_thermal"]["missing"])

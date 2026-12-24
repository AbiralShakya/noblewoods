"""Fixed-work interventions go through the same evaluator and graph schedule."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import yaml

from model_fixtures import COMPACT_DECODER, compact_decode, compact_expert_decode, compact_prefill, long_prefill
from vlsr.backends import hotspot
from vlsr.design import evaluate_config
from vlsr.evaluate import set_path
from vlsr.fixed_plan import ReplayUnavailable, capture_plan, capture_product
from vlsr.mappers import CapacityError
from vlsr.mappers.accelforge import accelforge_available
from test_evaluate_helpers import gemm, toy_hw, wl_of


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples/design").glob("*.yaml")) + sorted((ROOT / "examples/serving").glob("*.yaml"))
LARGE_REPLAYS = {
    path for path in EXAMPLES
    if path.stem in {"hbm_mapping_decode", "layer_pipeline_decode", "mixed_traffic", "mixtral_experts",
                     "prefill_decode", "request_distribution"}
    or long_prefill(path)
}
needs_hotspot = pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
needs_accelforge = pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
# These examples name the optional tool: a HotSpot thermal model, paged KV on native fused attention, or a
# constraint on an AccelForge loop plan.
REQUIRED_TOOL = {
    "fullstack_reference": needs_hotspot,
    "hbm_transient": needs_hotspot,
    "power_delivery": needs_hotspot,
    "hbm_mapping_decode": needs_accelforge,
    "long_context_128k": needs_accelforge,
    "long_context_1m": needs_accelforge,
}


def replay_params(paths):
    return [pytest.param(path, id=path.stem, marks=REQUIRED_TOOL.get(path.stem, ())) for path in paths]


@pytest.fixture
def isolated_transport_timing(monkeypatch):
    """Replay identity is not a thermal subject: use the explicit power-density thermal model."""
    from vlsr import design

    load = design._load_design_hardware

    def load_timing_fixture(raw, **kwargs):
        hw = load(raw, **kwargs)
        return replace(hw, thermal=replace(hw.thermal, model="w_per_mm2"),
                       meta={**hw.meta, "validation": "isolated transport timing fixture"})

    monkeypatch.setattr(design, "_load_design_hardware", load_timing_fixture)


def test_explicit_call_plan_survives_unretained_product_capture():
    hw = toy_hw()
    workload = wl_of([gemm("projection", 8, 4, 4)])
    (report, local), product = capture_product(capture_plan, hw, workload, mapper="analytic",
                                               observe=True, retain_if=lambda _: False)
    assert not product.evaluations
    assert [entry[2] for entry in product.observations] == [report]
    assert local.replay(hw).to_dict() == report.to_dict()


@pytest.mark.parametrize("config", replay_params(path for path in EXAMPLES if path not in LARGE_REPLAYS))
@pytest.mark.usefixtures("compact_package_mesh")
def test_reference_replay_is_bit_identical(config):
    base, plan = capture_product(evaluate_config, config, detail=True)
    assert json.dumps(base) == json.dumps(plan.replay())
    if config.stem == "speculative":
        assert len(plan.evaluations) == 3


@pytest.mark.parametrize("inputs", ["shipped", "characterized"])
@pytest.mark.parametrize("reference", replay_params(sorted(LARGE_REPLAYS)))
@pytest.mark.usefixtures("compact_package_mesh", "isolated_transport_timing")
def test_compact_reference_replay_is_bit_identical(reference, inputs, tmp_path, request):
    # The shipped presets leave link and DRAM device inputs to characterization, so their result may be
    # unverified; that path must replay exactly too. Scoped synthetic inputs give a decided result.
    if inputs == "characterized":
        request.getfixturevalue("characterized_test_fabric")
    if reference.stem == "mixtral_experts":
        config = compact_expert_decode(reference, tmp_path)
    elif long_prefill(reference):
        config = compact_prefill(reference)
    elif reference.parent.name == "serving":
        config = yaml.safe_load(reference.read_text())
        for stage in config["stages"]:
            workload = stage["workload"]
            workload["model"] = str(COMPACT_DECODER)
            if reference.stem == "prefill_decode":
                workload["context"] = 32
                workload.pop("revision", None)
    else:
        config = compact_decode(reference)

    if reference.stem != "hbm_mapping_decode":
        config.setdefault("options", {})["mapper"] = "analytic"
    base, plan = capture_product(evaluate_config, config, detail=True)
    results = base["results"]
    serving_links = tuple(config.get("links", {}))
    if inputs == "characterized" and results["feasible"] is None and serving_links:
        # The scoped inputs characterize each pool's hardware. Links the serving graph itself declares
        # keep their stated endpoint evidence, so only those links may stay open.
        assert results["feasibility_status"] == "unverified" and results["unverified_reasons"]
        assert all(reason.startswith(tuple(f"{prefix}{name}:" for name in serving_links for prefix in ("", "links.")))
                   for reason in results["unverified_reasons"]), results["unverified_reasons"]
        for stage in base["stages"]:
            assert stage["feasible"] is True
            assert not [name for name, row in stage["constraints"].items()
                        if isinstance(row, dict) and row.get("missing")], stage["name"]
    elif inputs == "characterized" or results["feasible"] is not None:
        assert results["feasible"] is True
    else:
        assert results["feasibility_status"] == "unverified"
        assert results.get("unverified_reasons") or results.get("unpublished_inputs")
    assert json.dumps(base) == json.dumps(plan.replay())


# The shipped mesh joins packages with 40GBASE-KR4, whose line rate the standard fixes: relaxing its
# delivery above that rate cannot speed a step. The rate-price tests use a board medium whose lane rate is
# a design input, so the routed tensor and pipeline transfers are bound by the link rate under test.
LINK_BOUND_BETWEEN = {"attachment": "test_board_transport", "lane_gbps": 24.0}


def _routed_stage_plan(tmp_path, between=LINK_BOUND_BETWEEN, *, hidden=96, batch=1):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": hidden, "intermediate_size": 2 * hidden,
        "num_hidden_layers": 4, "num_attention_heads": 6, "num_key_value_heads": 3,
        "vocab_size": 96, "max_position_embeddings": 128, "tie_word_embeddings": True,
    }))
    hardware = "fabric_sram_mesh"
    if between is not None:
        hardware = {"extends": "fabric_sram_mesh", "system": {"between": dict(between)}}
    config = {"hardware": hardware, "workload": {
        "model": str(model), "phase": "decode", "batch": batch, "context": 32,
        "precision": {"weights": "int4"}, "parallelism": {"tp": 3, "pp": 4},
    }}
    base, plan = capture_product(evaluate_config, config, detail=True)
    assert len(plan.evaluations) == 4
    assert json.dumps(base) == json.dumps(plan.replay())
    from vlsr.marginal import _pricer
    from vlsr.marginal_resources import hardware_resources

    link = next(resource for resource in hardware_resources(None, plan.hardware[None])
                if resource.kind == "collective_link")
    return base, plan, link, _pricer(plan, link, "fixed_clock")


@pytest.mark.usefixtures("board_test_transport")
def test_routed_stage_replay_is_bit_identical(tmp_path, compact_package_mesh, monkeypatch):
    from vlsr import backends
    from vlsr.marginal import metrics, walk

    # The affine replay certifies the power-density path; with HotSpot (the shipped default) the replay is
    # refused, which test_routed_stage_link_price_refuses_uncertified_hotspot_schedule covers.
    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", None)
    monkeypatch.setenv("VLSR_DEFAULT_THERMAL_MODEL", "none")

    base, _, link, pricer = _routed_stage_plan(tmp_path)
    assert link.knob == "links.fabric_between.lane_rate_gbps"
    response = walk(pricer, metrics(base), link, "fixed_clock", -1)["objectives"]["throughput"]
    rate = link.value * 1.000001
    measured = (pricer(link.value / rate, None)["throughput"].seconds -
                base["results"]["step_time_s"]) / (rate - link.value)
    assert "d_seconds_d_unit" in response, response
    assert response["d_seconds_d_unit"] == pytest.approx(measured, rel=1e-5, abs=1e-14)
    assert measured < 0
    assert response["local_through"] >= rate
    # Check an interior point against the affine law in reciprocal link rate.
    reciprocal = (1 + link.value / response["local_through"]) / 2
    seconds = pricer(reciprocal, None)["throughput"].seconds
    predicted = base["results"]["step_time_s"] + response["d_seconds_d_unit"] * link.value * (1 - reciprocal)
    assert seconds == pytest.approx(predicted, rel=1e-12, abs=0)


@pytest.mark.parametrize("hidden,batch", [(96, 1), (1536, 8)])
def test_routed_kr4_delivery_is_bounded_by_the_standard_line_rate(tmp_path, compact_package_mesh, monkeypatch, hidden, batch):
    from vlsr import backends

    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", None)
    monkeypatch.setenv("VLSR_DEFAULT_THERMAL_MODEL", "none")
    base, plan, link, _ = _routed_stage_plan(tmp_path, between=None, hidden=hidden, batch=batch)
    assert link.knob == "links.fabric_between.endpoint_bytes_per_s"
    installed = plan.hardware[None].links["fabric_between"]
    assert installed.ethernet == "40GBASE-KR4"
    # The installed client intake exceeds the framed line rate, so the wire limits the routed transfers.
    assert installed.endpoint_bytes_per_s > installed.bandwidth_bytes_per_s
    step = base["results"]["step_time_s"]

    def replay(factor):
        return plan.replay(hardware={None: link.apply(factor)}, view="fixed_clock")["results"]["step_time_s"]

    # The knob scales the installed intake: no jump on either side of the installed point.
    assert replay(1 / 1.000001) == step
    assert replay(1.000001) == step
    # Faster intake leaves the standard line rate as the limit.
    assert replay(2.0) == step
    # Intake throttled to half the framed line rate binds the transfers.
    assert replay(0.5 * installed.bandwidth_bytes_per_s / installed.endpoint_bytes_per_s) > step


@needs_hotspot
@pytest.mark.usefixtures("hotspot_default", "board_test_transport", "characterized_test_fabric")
def test_routed_stage_link_price_refuses_uncertified_hotspot_schedule(tmp_path, compact_package_mesh):
    base, plan, link, pricer = _routed_stage_plan(tmp_path)
    with pytest.raises(ReplayUnavailable, match="cannot certify the coupled HotSpot"):
        pricer(link.value / (link.value * 1.000001), None)
    faster = plan.replay(hardware={None: link.apply(1.000001)}, view="fixed_clock")
    assert faster["results"]["step_time_s"] < base["results"]["step_time_s"]
    # The full replay solves each stage's own HotSpot package again, so the routed schedule's
    # unsolved joint (colocated, transfer and idle) heat publishes under the stated JESD51 package
    # boundary instead of being withheld. Only the affine price above stays refused.
    from vlsr.serving_thermal import ASSUMED_BOUNDARY, ASSUMED_STATUS

    for report in (base, faster):
        thermal, results = report["constraints"]["thermal"], report["results"]
        assert thermal["status"] == ASSUMED_STATUS and thermal["assumed"] is True
        assert thermal["conditions"] == ASSUMED_BOUNDARY["conditions"]
        assert thermal["references"] == ASSUMED_BOUNDARY["references"]
        assert "joint" in thermal["scope"] and "unsolved_stage_status" not in thermal
        assert thermal["min_stage_margin_c"] > 0
        assert results["feasible"] is True and results["metrics_scope"] == ASSUMED_STATUS
        assert results["tokens_per_s"] == results["tokens_per_step_system"] / results["step_time_s"]
    assert faster["results"]["tokens_per_s"] > base["results"]["tokens_per_s"]


def test_replay_refuses_spilling_captured_tensors(monkeypatch):
    hw = toy_hw()
    op = gemm("projection", 8, 4, 4)
    wl = wl_of([op])
    base, plan = capture_plan(hw, wl, mapper="analytic")
    assert base.levels[0].used_bytes > 0

    def no_search(*_args, **_kwargs):
        raise AssertionError("replay invoked search")

    monkeypatch.setattr("vlsr.evaluate.plan_residency", no_search)
    monkeypatch.setattr("vlsr.mappers.builtin.AnalyticMapper.map", no_search)
    assert plan.replay().to_dict() == base.to_dict()
    smaller = set_path(hw, f"memory.{hw.memory[0].name}.capacity_bytes", 1)
    with pytest.raises(CapacityError, match="capacity_bytes: fixed plan requires"):
        plan.replay(smaller)


def test_analytic_intake_reprices_cached_work():
    hw = toy_hw()
    hw = replace(hw, compute=hw.compute[:1])   # the array alone: with a vector unit these small products move to it
    op = gemm("projection", 8, 4, 4)
    wl = wl_of([op, replace(op, name="another projection")])
    _, plan = capture_plan(hw, wl, mapper="analytic", include_latency=False)
    slowed = set_path(hw, f"compute.{hw.compute[0].name}.operand_ingress_bytes_per_s", 1000)
    result = plan.replay(slowed, view="fixed_clock")
    assert [row.time_s for row in result.ops] == pytest.approx([0.096, 0.096])


def test_replay_keeps_a_small_product_on_the_vector_unit():
    """A port of the array does not slow a product the plan moved off it; a slower vector unit does."""
    from vlsr.evaluate import evaluate

    hw = toy_hw()
    wl = wl_of([gemm("projection", 8, 4, 4)])
    base, plan = capture_plan(hw, wl, mapper="analytic", include_latency=False)
    array, vector = hw.compute[0].name, base.ops[0].units[0]
    assert vector != array
    slow_port = set_path(hw, f"compute.{array}.operand_ingress_bytes_per_s", 1000)
    slow_lanes = replace(hw, compute=[replace(u, vector_rates={k: v / 4 for k, v in u.vector_rates.items()})
                                      if u.name == vector else u for u in hw.compute])
    for changed in (slow_port, slow_lanes):
        replayed = plan.replay(changed, view="fixed_clock").ops[0]
        direct = evaluate(changed, wl, mapper="analytic", include_latency=False).ops[0]
        assert replayed.units == direct.units == [vector]
        assert replayed.time_s == pytest.approx(direct.time_s)
    assert plan.replay(slow_port, view="fixed_clock").ops[0].time_s == base.ops[0].time_s
    assert plan.replay(slow_lanes, view="fixed_clock").ops[0].time_s > base.ops[0].time_s


def test_pricing_replay_charges_clock_energy_once():
    hw = toy_hw()
    unit = replace(hw.compute[0], clock_pj_per_cycle=2.0)
    hw = replace(hw, compute=[unit, *hw.compute[1:]])
    base, plan = capture_plan(hw, wl_of([gemm("projection", 8, 4, 4)]), mapper="analytic")
    priced = plan.replay(view="fixed_clock", _pricing_only=True)
    clock = f"clock:{unit.name}"
    assert priced.energy_by_component[clock] == pytest.approx(
        2e-12 * unit.freq_ghz * 1e9 * unit.count * priced.step_time_s)
    assert priced.energy_by_component[clock] == base.energy_by_component[clock]
    assert priced.chip_energy_j == base.chip_energy_j



def test_non_gather_projection_reports_hbm_completion(compact_package_mesh):
    from vlsr.evaluate import evaluate
    from vlsr.presets import load_preset

    hw = load_preset("fabric_hbm")
    op = gemm("projection", 8, 4, 4)
    report = evaluate(hw, wl_of([op]), mapper="analytic", include_latency=True,
                      pin={access.tensor.name: "hbm" for access in op.accesses})
    kernel, = report.ops
    assert any(path["tier"] == "hbm" and path["direction"] == "read" and path["last_beat_s"] > 0
               for path in kernel.memory_completion["paths"])


def test_timed_dram_service_reprices_drain_without_changing_pin_supply(compact_package_mesh):
    from vlsr.fixed_plan import with_dram_service_rate
    from vlsr.presets import load_preset

    hw = load_preset("fabric_hbm")
    op = gemm("projection", 8, 4, 4)
    base, plan = capture_plan(hw, wl_of([op]), mapper="analytic",
                              pin={access.tensor.name: "hbm" for access in op.accesses}, floor_boundary={})
    relaxed = plan.replay(with_dram_service_rate(hw, "hbm", 0.001), view="fixed_clock")
    first, second = base.ops[0], relaxed.ops[0]
    assert second.terms_s["memory:hbm"] == pytest.approx(1000 * first.terms_s["memory:hbm"])
    assert second.terms_s["link:hbm_attachment"] == first.terms_s["link:hbm_attachment"]
    assert second.time_s > first.time_s
    assert second.memory_completion["paths"][0]["last_beat_s"] > (
        first.memory_completion["paths"][0]["last_beat_s"])
    assert relaxed.physical_floor == base.physical_floor
    assert relaxed.levels[0].reserved_scratch_bytes == base.levels[0].reserved_scratch_bytes


def test_fixed_plan_checks_installed_controller_read_windows():
    from vlsr.presets import load_preset

    hw = load_preset("fabric_hbm")
    _, plan = capture_plan(hw, wl_of([gemm("projection", 8, 4, 4)]), mapper="analytic")
    link = hw.links["logic_controller_to_bank"]
    slower = replace(hw, links={**hw.links, link.name: replace(link, lane_rate_gbps=link.lane_rate_gbps / 1000)})
    with pytest.raises(CapacityError, match="installed controller read windows need"):
        plan.replay(slower)


def test_profiled_stage_keeps_each_pipeline_call_in_order():
    from vlsr.evaluate import evaluate
    from vlsr.fixed_plan import product_profile

    hw = toy_hw()
    calls = [wl_of([gemm("first", 8, 4, 4)]), wl_of([gemm("second", 8, 4, 4), gemm("third", 4, 4, 8)])]

    def stage():
        # One serving profile (stage, batch, context) prices every pipeline-stage call of its visit.
        with product_profile(("stage", 2, 8, None)):
            return [evaluate(hw, workload, mapper="analytic").to_dict() for workload in calls]

    base, plan = capture_product(stage)
    assert [len(entry.workload.ops) for entry in plan.profiled[("stage", 2, 8, None)]] == [1, 2]
    assert plan.replay() == base
    # Identity stays strict: a visit that makes a call the capture did not make refuses replay.
    calls.reverse()
    with pytest.raises(ReplayUnavailable, match="no matching call"):
        plan.replay()
    calls.reverse()
    last = calls.pop()
    with pytest.raises(ReplayUnavailable, match="unused calls"):
        plan.replay()
    calls.extend([last, calls[0]])
    with pytest.raises(ReplayUnavailable, match="no matching call"):
        plan.replay()

"""Independent checks of fixed-work slopes, discontinuities and product output."""

from copy import deepcopy
from dataclasses import replace
import json
from math import ceil
from pathlib import Path

import pytest

from model_fixtures import integration_mapper

from vlsr.backends import hotspot
from vlsr.cli import main
from vlsr.design import evaluate_config
from vlsr.evaluate import set_path
from vlsr.fixed_plan import capture_plan, capture_product
from vlsr.ir import Access, Op, Tensor
from vlsr.mappers.accelforge import accelforge_available
from vlsr.marginal import Branch, Metric, _pricer, metrics, walk
from vlsr.marginal_resources import Resource, hardware_resources
from vlsr.marginal_response import Sample, summarize
from vlsr.marginal_trace import Number, Trace, affine, ceil_beat, labelled, maximum
from vlsr.presets import load_preset
from vlsr.run import sweep
from vlsr.spec import load_yaml
from test_evaluate_helpers import TOY as TOY_HARDWARE, gemm, toy_hw, wl_of

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


ROOT = Path(__file__).resolve().parents[1]
SWITCH = ROOT / "examples/design/marginal_switch.yaml"
TOY = Resource(None, "rate", "test", 1.0, "B/s", "rate", None, ())


def _isolated_switch():
    from test_dram_energy_paths import _reference_dram_circuit

    config = load_yaml(SWITCH)
    # The shipped HBM attachment already carries its clocked DQ price, so the
    # synthetic circuit supplies only the array, refresh and standby loads.
    circuit = _reference_dram_circuit()
    del circuit["dq"]
    config["hardware"]["asserted"] = {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": circuit, "source": "Synthetic HBM circuit fixture.",
    }}
    config["workload"]["model"] = str(SWITCH.with_suffix(".json"))
    config["options"]["exclude_terms"] = ["thermal"]
    return config


def _isolated_sweep():
    config = load_yaml(ROOT / "examples/sweeps/marginal_switch.yaml")
    config["models"] = [str(SWITCH.with_suffix(".json"))]
    config["options"]["exclude_terms"].append("thermal")
    return sweep(config, write=False)


def _model(expression):
    def price(r, trace):
        x = trace.variable(r, 1) if trace is not None else r
        return {"throughput": Metric(expression(x), tokens=1)}
    return price


def _side(expression, r, direction):
    price = _model(expression)
    return walk(price, price(r, None), TOY, "fixed_clock", direction, start=r, domain=(0.25, 6))


@pytest.mark.parametrize(("expression", "r", "direction", "expected"), [
    (lambda r: 1 + max(0, r - 1, 2 * r - 4), 0.5, 1, 1),
    (lambda r: 1 + max(0, r - 1, 2 * r - 4), 2, 1, 3),
    (lambda r: 1 + max(0, min(r - 1, 3 - r)), 0.5, 1, 1),
    (lambda r: 1 + min(r, 2), 1, 1, 2),
])
def test_first_objective_switch_can_be_invisible_at_endpoints(expression, r, direction, expected):
    result = _side(expression, r, direction)["objectives"]["throughput"]
    switch = result["switch"]
    assert result["status"] == "exact"
    assert switch["installed"] == pytest.approx(1 / expected)
    assert switch["attained_seconds"] == pytest.approx(expression(expected))
    for label, sign in (("before", -1), ("after", 1)):
        dx = sign * 1e-6
        rate = 1 / (expected + dx)
        numeric = (expression(expected + dx) - expression(expected)) / (rate - 1 / expected)
        assert switch["limits"][label]["d_seconds_d_unit"] == pytest.approx(numeric, abs=1e-8, rel=1e-5)


def test_internal_trace_event_changes_neither_objective_nor_binding():
    answer = _side(lambda r: max(labelled(3.0, "fixed"), min(2 * r, 2), r), 0.5, 1)
    assert [event["installed"] for event in answer["internal_trace_events"]][:2] == pytest.approx([1, 1 / 3])
    assert answer["objectives"]["throughput"]["switch"]["installed"] == pytest.approx(1 / 3)


def test_budget_stop_keeps_certified_frontier_and_observed_endpoint():
    price = _model(lambda r: max(1, r * 2))
    answer = walk(price, price(1, None), TOY, "fixed_clock", -1, event_budget=0)["objectives"]["throughput"]
    assert answer["first_switch"] == "unresolved"
    assert answer["certified_through"] == 2
    assert answer["endpoint"]["installed"] > 2
    assert answer["endpoint"]["seconds"] == 1


@pytest.mark.parametrize("side", [-1, 1])
def test_leading_first_switch_walks_past_the_secondary_event_budget(side):
    from vlsr.marginal import _evaluate, _event_budget

    def response(x):
        for step in range(1, 31):
            # These comparisons change internal branches without changing service.
            min(x, 1 + side * step / 64)
        return 1 + min(x, 2) if side > 0 else 1 + max(x, .5)

    price = _model(response)
    base = price(1, None)
    initial = _evaluate(price, 1, side, base)
    budget = _event_budget(True, TOY, initial)
    arm = walk(price, base, TOY, "fixed_clock", side, initial=initial, event_budget=budget,
               leading={"throughput"}, stop_after_leading=True)
    assert len(arm["internal_trace_events"]) == 31
    result = arm["objectives"]["throughput"]
    assert result["leading"]
    switch = result["switch"]
    assert switch["installed"] == (2 if side < 0 else .5)
    for probe in switch["float_replays"].values():
        assert probe["seconds"] == probe["affine_seconds"] == response(probe["relative_reciprocal_rate"])


def test_designer_range_ends_at_continuous_gain_threshold():
    branch = Branch(3, 1, ("memory:cache",), 1, True, None)
    response = summarize([Sample(1, branch, .25)], 1, "fixed_clock", Sample(1, branch, 4))
    assert response["slope_range"]["rate"] == pytest.approx(7 / 6)
    assert response["slope_range"]["from_rate"] == pytest.approx(19 / 22)
    assert response["slope_range"]["before"]["gain_percent"] > .3
    assert response["slope_range"]["after"]["gain_percent"] < .3
    assert response["saturation"]["status"] == "through"


def test_designer_bracket_does_not_certify_an_untraced_gap():
    installed = Branch(3, 1, ("memory:cache",), 1, True, None)
    flat = Branch(2.5, 0, ("compute:array",), 1, True, None)
    response = summarize([Sample(1, installed, .9), Sample(.5, flat, .25)], 1, "fixed_clock",
                         Sample(1, installed, 4))
    assert response["slope_range"]["status"] == "bracketed"
    assert response["slope_range"]["certified_through"] == pytest.approx(1 / .9)
    assert response["saturation"]["after"]["tokens_per_s"] == pytest.approx(.4)
    assert response["next_binding"]["resources"] == ["compute:array"]


def test_adjacent_continuous_crossings_report_the_outer_slopes():
    from math import ulp

    next_rate = 1 + ulp(1)
    response = _side(lambda r: maximum(r, 1) + maximum(2 * r, 2 * next_rate), .9, 1)
    result = response["objectives"]["throughput"]
    assert result["status"] == "bracketed"
    assert "first_switch" not in result
    switch = result["switch"]
    assert switch["installed_interval"] == [1 / next_rate, 1]
    assert switch["limits"]["before"]["d_seconds_d_unit"] == 0
    assert switch["limits"]["after"]["d_seconds_d_unit"] == -3
    for probe in switch["float_replays"].values():
        assert probe["seconds"] == pytest.approx(probe["affine_seconds"], rel=1e-14)


def test_reciprocal_rate_keeps_the_installed_service_coefficient():
    demand, installed = 31_713.0, 1451.4784622371815
    for r in (0.967812451, 0.97610437, 1.0, 1.00371):
        with Trace(r, 1):
            rate = Number(1 / r, denominator=1 / r, rate=1.0) * installed
            duration = demand / rate
            assert affine(duration)[0] == demand / installed
            assert affine(duration * rate)[0] == 0

def test_tie_uses_the_slope_on_each_rate_side():
    expression = lambda r: max(2 * r, 2)
    inc = _side(expression, 1, -1)["objectives"]["throughput"]
    dec = _side(expression, 1, 1)["objectives"]["throughput"]
    assert inc["d_seconds_d_unit"] == 0
    assert dec["d_seconds_d_unit"] == -2
    assert dec["gain_per_unit"] == 0.5


def test_quantized_beat_attained_and_both_limits():
    from math import nextafter, ulp

    expression = lambda r: 1 + ceil_beat(r)
    response = _side(expression, .75, 1)["objectives"]["throughput"]
    switch = response["switch"]
    assert response["status"] == "jump"
    assert switch["installed"] == pytest.approx(1 / (1 + ulp(1)))
    assert switch["attained_seconds"] == 2
    assert switch["limits"]["before"]["seconds"] == 2
    assert switch["limits"]["after"]["seconds"] == 3
    assert expression(nextafter(1 + ulp(1), 0)) == 2
    assert expression(nextafter(1 + ulp(1), 2)) == 3


def test_euler_scales_all_reciprocal_rates_and_additive_time():
    def expression(a, b, delay):
        return max(2 * a, 3 * b) + delay
    point = (2.0, 3.0, 7.0)
    partials = []
    for i, x in enumerate(point):
        with Trace(x, 1) as trace:
            inputs = [trace.variable(value, 1) if k == i else value for k, value in enumerate(point)]
            partials.append(affine(expression(*inputs))[0])
    assert partials == [0, 3, 1]
    assert sum(a * b for a, b in zip(point, partials)) == expression(*point) == 16
    assert expression(*(4 * a for a in point)) == 64


def _vector_instruction_time(result, op, words):
    from vlsr.backends.openroad_vector import RESOURCE_FIELDS

    bank = result["hardware"]["logic"]["vector"]
    instructions = bank["instructions"][op]
    width = bank[RESOURCE_FIELDS[instructions["resource"]]] * bank["banks_per_rank"]
    cycles = (ceil(words / width) - 1) * instructions["issue_cycles"] + instructions["result_latency_cycles"]
    return cycles / (bank["clock_ghz"] * 1e9)


def _streamed_add_limit(result):
    seconds = _vector_instruction_time(result, "add", 524288)
    return seconds, 6 * 2**20 / seconds / 1e9


def _assert_switch_contains(event, expected):
    if event["status"] == "exact":
        assert event.get("rate_interval", [event.get("rate")] * 2) == pytest.approx([expected] * 2)
    else:
        assert event["status"] == "bracketed"
        lower, upper = event["rate_interval"]
        assert lower <= expected <= upper


def test_design_switch_and_remapped_sweep_agree_with_roofline(capsys, tmp_path):
    output = tmp_path / "marginal.json"
    config = tmp_path / "switch.json"
    config.write_text(json.dumps(_isolated_switch()))
    assert main(["design", str(config), "--marginal", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    result = json.loads(output.read_text())
    circuit = result["hardware"]["memory"]["hbm"]["dram_energy"]
    assert circuit["status"] == "asserted circuit inputs"
    assert circuit["standby_w_per_instance"] == pytest.approx(0.0011)
    rows = result["marginal_value"]["rows"]
    tier = next(row for row in rows if row["physical_id"] == "sram" and row["kind"] == "device_service")
    forward = tier["views"]["fixed_clock"]["increase"]["objectives"]["throughput"]
    vector_seconds, switch_rate = _streamed_add_limit(result)
    stream_bytes = 6 * 2**20
    assert result["results"]["tokens_per_s"] == pytest.approx(32e9 / stream_bytes)
    assert forward["gain_per_unit"] == pytest.approx(1e9 / stream_bytes)
    assert forward["holds_until"] == pytest.approx(switch_rate)
    assert result["estimate_range"]["realistic"]["metrics"]["tokens_per_s"] == result["results"]["tokens_per_s"]
    assert "compute:vpu" in forward["switch"]["then_limited_by"]
    response = forward["design_response"]
    _assert_switch_contains(response["slope_range"], switch_rate)
    saturation = response["saturation"]
    _assert_switch_contains(saturation, switch_rate)
    assert saturation.get("point", saturation.get("after"))["tokens_per_s"] == pytest.approx(1 / vector_seconds)
    assert response["next_binding"]["resources"] == ["compute:vpu"]
    takeover = response["takeover"]
    assert takeover["status"] == "sampled"
    assert takeover["through_rate"] > switch_rate
    after = takeover["observations"][-1]
    assert after["rate"] == takeover["through_rate"]
    assert next(row["gain_percent"] for row in after["ranking"]
                if row["knob"] == "compute.vpu.vector_rates.add") == 0
    assert "SRAM service rate (sram) | 32 GB/s | 158.9 | 1" in console
    assert "vector compute (vpu)" in console
    assert "credit each kernel's full time" in console
    assert console.count("  Throughput\n") == 1
    assert "SRAM service rate (sram) · fixed_clock" not in console
    assert result["marginal_value"]["steps"] == []
    unavailable = [row for row in rows if row["status"] == "unavailable"]
    assert unavailable and "pin rate (hbm) | unavailable" in console
    assert "consistent component timing record" in unavailable[0]["reason"]
    results, _ = _isolated_sweep()
    for record, rate in zip(results["records"], [32, 64, 96, 128, 160], strict=True):
        assert "error" not in record
        expected = min(rate * 1e9 / stream_bytes, 1 / vector_seconds)
        assert record["summary"]["tokens_per_s"] == pytest.approx(expected)
        row = next(x for x in record["marginal_value"]["rows"] if x["physical_id"] == "sram")
        actual = row["views"]["fixed_clock"]["increase"]["objectives"]["throughput"]["gain_per_unit"]
        assert actual == pytest.approx(1e9 / stream_bytes if rate < switch_rate else 0)


# The documented table is an AccelForge result; the analytic mapper ranks the same design with other gains.
@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_readme_hbm_marginal_ranking(capsys, tmp_path):
    source = ROOT / "examples/design/hbm_decode.yaml"
    config = load_yaml(source)
    config["workload"]["model"] = str((source.parent / config["workload"]["model"]).resolve())
    config.setdefault("options", {})["exclude_terms"] = ["thermal"]
    marginal = tmp_path / "hbm_decode_marginal.yaml"
    marginal.write_text(json.dumps(config))
    assert main(["design", str(marginal), "--offline", "--marginal",
                 "--json-out", str(tmp_path / "marginal.json")]) == 0
    console = capsys.readouterr().out
    if hotspot.available():
        assert "HotSpot thermal   counterfactual: thermal excluded" in console
    throughput = console.split("\n  Throughput\n", 1)[1].splitlines()
    assert throughput[0].startswith("  Resource | Installed | Gain per unit (tokens/s) | % per +1%")
    actual = [line.strip().split(" | ")[:4] for line in throughput[1:4]]
    readme = (ROOT / "docs" / "REFERENCE.md").read_text().split("## Marginal value on HBM decode", 1)[1]
    table = [line.strip().strip("|").strip().split(" | ") for line in readme.splitlines() if line.startswith("|")]
    documented = table[2:5]

    def normalize(value):
        return value.casefold().replace("`", "").replace(",", "")

    assert [[normalize(field) for field in row] for row in documented] == [
        [normalize(field) for field in row] for row in actual]


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("preset", ["fabric_hbm", "fabric_direct_dram", "fabric_edge", "fabric_hbm_hybrid_cache",
                                   "fabric_sram_mesh", "fabric_wafer_sram", "fabric_hbm_in_package"])
def test_exact_local_slopes_agree_with_independent_float_replay(preset):
    hw = load_preset(preset)
    op = gemm("multiply", 8, 64, 128)
    base, plan = capture_plan(hw, wl_of([op]), mapper="accelforge", floor_boundary={}, provenance=False,
                              exclude_terms=("thermal",))
    count = 0
    for resource in hardware_resources(None, hw):
        if resource.apply is None or resource.kind == "junction_limit":
            continue
        price = _pricer(plan, resource, "fixed_clock")
        for direction in ("increase", "decrease"):
            side = -1 if direction == "increase" else 1
            outcome = walk(price, metrics(base), resource, "fixed_clock", side, event_budget=2)
            for objective, row in outcome["objectives"].items():
                if row.get("d_seconds_d_unit") is None or row["status"] == "jump":
                    continue
                ratio = 1 + (-side) * 1e-6
                if row.get("holds_until") is not None and abs(row["holds_until"] / resource.value - 1) < 2e-6:
                    continue
                trial = price(1 / ratio, None)[objective]
                if trial.seconds is None:
                    continue
                expected = (trial.seconds - row["seconds"]) / (resource.value * (ratio - 1))
                assert row["d_seconds_d_unit"] == pytest.approx(expected, rel=1e-5, abs=1e-14), (
                    preset, resource.knob, objective, direction, row)
                count += 1
    assert count >= 6


def test_board_sustained_state_and_thermal_refusal():
    workload = wl_of([Op("work", "vector", "decode", 1e9, "bf16", vector_ops={"add": 1e9})])
    hw = toy_hw()
    hw = set_path(hw, "compute.vpu.power_limited_freq_ghz", 0.5)
    nominal, _ = capture_plan(hw, workload, include_latency=False)
    cap = nominal.power_w * 1.2
    limited, plan = capture_plan(set_path(hw, "package.power_limit_w", cap), workload, include_latency=False)
    resource = next(r for r in hardware_resources(None, plan.hardware) if r.physical_id == "power_limit_w")
    price = _pricer(plan, resource, "policy_resolved")
    change = walk(price, metrics(limited), resource, "policy_resolved", 1)["objectives"]["throughput"]
    assert change["status"] == "jump"
    switch = change["switch"]
    boundary = nominal.power_w / (1 + 1e-9)
    assert switch["installed"] == pytest.approx(boundary)
    assert switch["limits"]["after"]["seconds"] == pytest.approx(2 * limited.step_time_s)
    assert price(cap / (boundary * 1.001), None)["throughput"].seconds == limited.step_time_s
    assert price(cap / (boundary * .999), None)["throughput"].seconds == pytest.approx(2 * limited.step_time_s)
    fixed = plan.replay(set_path(plan.hardware, "package.power_limit_w", boundary * .99), view="fixed_clock")
    assert fixed.step_time_s == limited.step_time_s and not fixed.feasible

    point = nominal.power_density_w_mm2 * 1.1
    thermal = set_path(set_path(hw, "thermal.policy", "reject"), "thermal.max_w_per_mm2", point)
    base, thermal_plan = capture_plan(thermal, workload, include_latency=False)
    resource = next(r for r in hardware_resources(None, thermal) if r.physical_id == "max_w_per_mm2")
    price = _pricer(thermal_plan, resource, "policy_resolved")
    down = walk(price, metrics(base), resource, "policy_resolved", 1)["objectives"]["throughput"]
    assert down["switch"]["feasibility_changed"]
    temperature_boundary = nominal.power_density_w_mm2 * (1 - 1e-9)
    assert down["switch"]["installed"] == pytest.approx(temperature_boundary)
    assert price(point / (temperature_boundary * 1.001), None)["throughput"].feasible
    assert not price(point / (temperature_boundary * .999), None)["throughput"].feasible


def test_invalid_marginal_options_are_one_line(tmp_path, capsys):
    config = tmp_path / "invalid.yaml"
    config.write_text("hardware: fabric_hbm\noptions:\n  marginal: {steps: \"yes\"}\n")
    assert main(["design", str(config)]) == 2
    assert capsys.readouterr().err.splitlines() == [
        "vlsr design: error: options.marginal.steps must be true or false"]


@pytest.fixture
def model(tmp_path):
    file = tmp_path / "model.json"
    file.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": 128, "max_position_embeddings": 128, "eos_token_id": 2,
    }))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "</s>": 2}}}))
    return str(file)


def _fifo_stream_seconds(adapter, payload):
    bridges = adapter["handoffs"]
    assert {bridge["style"] for bridge in bridges} == {"pipelined_async_fifo"}
    carrier = payload / adapter["bandwidth_bytes_per_s"]
    fifo = max(
        ceil(payload / (bridge["word_bytes"] * bridge["parallel_words"]))
        / (min(bridge["source_ghz"], bridge["destination_ghz"]) * bridge["saturation_fraction"] * 1e9)
        for bridge in bridges
    )
    return max(carrier, fifo)


def test_shared_pool_prices_all_calls_and_nonoverlap(model):
    from test_serving_invariants import hardware, link, stage

    source = stage(model, "begin", "producer", "prefill")
    target = stage(model, "end", "consumer", "decode")
    data = {
        "pools": {"producer": {"hardware": hardware(), "replicas": 16},
                  "consumer": {"hardware": hardware(), "replicas": 1}},
        "stages": [source, target], "links": {"handoff": link()},
        "transfers": [{"from": "begin", "to": "end", "tensor": "kv_cache", "link": "handoff", "overlap": False}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2}},
        "options": {"exclude_terms": ["thermal"]},
    }
    base, plan = capture_product(evaluate_config, data)
    transfer, = base["transfers"]
    payload = 2 * 2 * 2 * (64 // 4) * 2 * 2 * 16  # Layers, K/V, heads, head width, bytes, batch, prefix.
    assert transfer["bytes_per_call"] == payload
    assert transfer["messages_per_call"] == 1
    rate = 4 * 20 / 8  # Lanes × Gb/s per lane ÷ bits per byte.
    assert transfer["bandwidth_bytes_per_s"] == rate * 1e9
    endpoint_hold = max(_fifo_stream_seconds(transfer[f"{side}_adapter"], payload)
                        for side in ("source", "target"))
    assert payload / (rate * 1e9) > endpoint_hold
    from vlsr.marginal_resources import serving_resources
    resource = next(r for r in serving_resources(plan.decisions["serving routes"][1]) if r.kind == "serving_link")
    pricer = _pricer(plan, resource, "fixed_clock")
    outcomes = walk(pricer, metrics(base), resource, "fixed_clock", -1)["objectives"]
    expected = -payload / (1e9 * rate**2)
    assert outcomes["throughput"]["d_seconds_d_unit"] == pytest.approx(expected)
    assert outcomes["ttft"]["d_seconds_d_unit"] == pytest.approx(expected)
    assert outcomes["tpot"]["d_seconds_d_unit"] == 0
    assert base["binding"] == "pool consumer"
    # Make the wire twice as fast as the slower end's FIFO or carrier.
    # The architecture and all endpoint rates stay fixed in this intervention.
    reciprocal = rate * 1e9 * endpoint_hold / (2 * payload)
    with Trace(reciprocal, -1) as trace:
        masked = pricer(reciprocal, trace)
        assert affine(masked["throughput"].seconds)[0] == 0
        assert affine(masked["ttft"].seconds)[0] == 0
        assert affine(masked["tpot"].seconds)[0] == 0
    assert masked["throughput"].seconds - base["schedule"]["throughput_interval_s"] == pytest.approx(
        endpoint_hold - payload / (rate * 1e9))
    owned = data["pools"].pop("producer")
    data["pools"]["consumer"] = {**owned, "replicas": 1}
    source["pool"] = "consumer"
    data["transfers"] = []
    data["links"] = {}
    shared, shared_plan = capture_product(evaluate_config, data)
    assert len(shared_plan.evaluations) == 2
    assert shared["schedule"]["throughput_interval_s"] == pytest.approx(
        sum(row["service_seconds_per_request"] for row in shared["stages"]))
    r = next(r for r in hardware_resources("consumer", shared_plan.hardware["consumer"]) if r.kind == "matrix_service")
    a = _pricer(shared_plan, r, "fixed_clock")(0.99, None)["throughput"].seconds
    assert a != shared["schedule"]["throughput_interval_s"]


def test_split_serving_path_identifies_adapter_and_resident_copy_at_each_pool(model, monkeypatch):
    from vlsr import backends
    from vlsr.mappers.base import link_path
    from vlsr.marginal import _transfer_uses_link
    from vlsr.marginal_resources import serving_resources

    def hardware(preset, tiers=()):
        return {"extends": preset, "system": {"packages": 1, "chips_per_package": 1, "between": None},
                **({"tiers": tiers} if tiers else {})}

    data = {
        "pools": {
            "producer": {"hardware": hardware("fabric_hbm", [{"name": "hbm", "staged_through": ["sram"],
                                                            "staging_buffer_bytes": {"sram": "1MiB"}}]),
                         "replicas": 2},
            "consumer": {"hardware": hardware("fabric_direct_dram")},
        },
        "stages": [
            {"name": "read", "pool": "producer", "workload": {"model": model, "phase": "prefill", "context": 7, "batch": 2},
             "placement": [{"class": "kv_cache", "level": "hbm"}]},
            {"name": "answer", "pool": "consumer", "workload": {"model": model, "phase": "decode", "context": 7, "batch": 2},
             "placement": [{"class": "kv_cache", "level": "dram"}]},
        ],
        "links": {"road": {"attachment": "test_board_transport", "lanes": 3, "lane_gbps": 12, "length_mm": 100}},
        "transfers": [{"from": "read", "to": "answer", "tensor": "kv_cache", "link": "road", "overlap": False}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 4, "prefill_fraction": .75}},
        "options": {"include_latency": False, "exclude_terms": ["thermal"]},
    }
    # The subject is the published serving path, so the design runs on the
    # default thermal model, where each pool qualifies on its own board budget.
    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", None)
    monkeypatch.setenv("VLSR_DEFAULT_THERMAL_MODEL", "none")
    plain, plan = capture_product(evaluate_config, data)
    result = evaluate_config(data, marginal=True)
    transfer, = result["transfers"]
    producer, consumer = result["stages"]
    payload = 2 * 2 * 2 * (64 // 4) * 2 * 2 * 7
    fraction = .75
    assert transfer["bytes_per_call"] == payload
    assert transfer["calls_per_request"] == fraction
    assert transfer["messages_per_call"] == 1
    wire_hold = payload / (3 * 12 * 1e9 / 8)
    endpoints = {side: _fifo_stream_seconds(transfer[f"{side}_adapter"], payload)
                 for side in ("source", "target")}
    assert wire_hold > max(endpoints.values())
    assert transfer["link_seconds_per_request"] == pytest.approx(fraction * wire_hold)
    stage_demand = {"producer": fraction * producer["seconds_per_call"],
                    "consumer": 4 * consumer["seconds_per_call"]}
    busy = {pool: stage_demand[pool] + transfer[f"{side}_copy_s_per_request"]
            + fraction * (wire_hold - endpoints[side])
            for pool, side in (("producer", "source"), ("consumer", "target"))}
    expected = max(busy["producer"] / 2, busy["consumer"], fraction * wire_hold)
    assert result["binding"] == "pool consumer"
    assert expected == busy["consumer"]
    for point in (plain, result):
        assert point["schedule"]["pool_seconds_per_request"] == pytest.approx(busy)
        assert point["results"]["feasible"] is True
        assert point["results"]["infeasibility_reasons"] == []
        assert point["schedule"]["throughput_interval_s"] == pytest.approx(expected)
        assert point["results"]["tokens_per_s"] == pytest.approx(
            point["results"]["tokens_per_request"] / expected)
    assert transfer["seconds_per_call"] >= transfer["physical_floor"]["seconds"]
    block = result["marginal_value"]
    assert block["base"]["throughput"]["seconds"] == pytest.approx(expected)
    resources = list(serving_resources(plan.decisions["serving routes"][1]))
    for pool, tier, stage, side in (("producer", "hbm", "read", "source"), ("consumer", "dram", "answer", "target")):
        hw = plan.hardware[pool]
        level = next(level for level in hw.memory if level.name == tier)
        for name in link_path(level):
            assert _transfer_uses_link(name, pool, hw, [transfer])
            row = next(row for row in block["rows"] if row["pool"] == pool and row["physical_id"] == name)
            assert not row.get("unused")
        adapter = next(row for row in block["rows"] if row["kind"] == "serving_adapter" and row["pool"] == pool)
        objectives = adapter["views"]["policy_resolved"]["increase"]["objectives"]
        assert objectives["ttft"]["d_seconds_d_unit"] == 0
        # Each adapter streams faster than the wire it feeds, so on the
        # published path neither moves the interval; the replay below slows it.
        assert objectives["throughput"]["status"] != "unavailable"
        assert objectives["throughput"]["d_seconds_d_unit"] == 0
        assert f"serving adapter:'road':'{pool}'" in objectives["ttft"]["binding_path"]
        assert f"serving resident copy:'road':'{pool}':'{stage}':{side}" in objectives["ttft"]["binding_path"]

        # At half the wire rate this adapter's carrier becomes the slowest
        # member of the stream. Price the same physical calls and reservations.
        resource = next(r for r in resources if r.kind == "serving_adapter" and r.pool == pool)
        slow_rate = payload / (2 * wire_hold * 1e9)
        reciprocal = resource.value / slow_rate
        reciprocal_slope = payload * fraction / (1e9 * resource.value)
        with Trace(reciprocal, -1):
            factor = Number(1 / reciprocal, 0, 1 / reciprocal)
            replay = plan.replay(links=resource.apply(factor), view="fixed_clock", _pricing_only=True)
            consumer_busy = replay["schedule"]["pool_seconds_per_request"]["consumer"]
            _, labels = affine(consumer_busy)
            assert "serving adapter:'road':'consumer'" in labels
            assert "serving adapter:'road':'producer'" not in labels
            assert affine(replay["latency"]["ttft_s"])[0] == pytest.approx(
                reciprocal_slope, rel=1e-13, abs=0)
            assert affine(consumer_busy)[0] == pytest.approx(
                reciprocal_slope, rel=1e-13, abs=0)
        assert consumer_busy == pytest.approx(expected + fraction * wire_hold)


def test_serving_speculative_weights_both_reachable_branches(model, compact_package_mesh):
    from test_serving_invariants import hardware, stage

    left = stage(model, "draft", "shared", "decode")
    right = stage(model, "verify", "shared", "decode")
    for call in (left, right):
        call["workload"].update(batch=1, context=4)
    chip = {**hardware("fabric_speculative"), "tiers": [{"name": "hbm", "instances": 1}]}
    data = {"pools": {"shared": {"hardware": chip}}, "stages": [left, right],
            "schedule": {"policy": "speculative", "draft": "draft", "verifier": "verify",
                         "lookahead": 2, "acceptance": 0.75}}
    base, plan = capture_product(evaluate_config, data, detail=True)
    assert len(plan.evaluations) == 3
    r = next(r for r in hardware_resources("shared", plan.hardware["shared"]) if r.kind == "matrix_service")
    changed = plan.replay(hardware={"shared": r.apply(1.01)}, view="fixed_clock")
    branch_times = changed["detail"]
    p = changed["schedule"]["catchup_probability"]
    seconds = ((1 - p) * branch_times["draft_round"]["step_time_s"]
               + p * branch_times["draft_with_catchup"]["step_time_s"]
               + branch_times["verify"]["step_time_s"])
    assert p > 0 and p < 1
    assert changed["schedule"]["expected_request_latency_s"] == pytest.approx(seconds)
    assert seconds != base["schedule"]["expected_request_latency_s"]
    floors = metrics(changed)
    assert floors["floor:stage:0:branch:0"].label == "floor / stage / draft / without_catchup"
    assert floors["floor:stage:0:branch:1"].label == "floor / stage / draft / with_catchup"


def test_renaming_preserves_local_response():
    inputs = [("array", "buffer", "work"), ("renamed unit", "named memory", "job")]
    slopes = []
    for compute, tier, operation in inputs:
        original = toy_hw()
        memory = replace(original.memory[0], name=tier, bandwidth_bytes_per_s=2e9)
        hw = replace(original, compute=[replace(original.compute[1], name=compute)], memory=[memory], links={})
        values = Tensor(f"{operation}.values", "activation", 512, "bf16")
        op = Op(operation, "vector", "decode", 256, "bf16", (Access(values, 512),), vector_ops={"add": 256})
        base, plan = capture_plan(hw, wl_of([op]), include_latency=False)
        resource = next(r for r in hardware_resources(None, hw) if r.kind == "device_service")
        price = _pricer(plan, resource, "fixed_clock")
        slope = walk(price, metrics(base), resource, "fixed_clock", -1)["objectives"]["throughput"]
        slopes.append(slope["d_seconds_d_unit"])
        assert slope["binding_path"] == [f"kernel:{operation}", f"memory:{tier}"]
    assert slopes == [-128e-9, -128e-9]


@pytest.fixture
def purchase_hardware(compact_package_mesh):
    from vlsr.design import _hardware

    # The streamed operands fit in SRAM. One HBM stack still exercises the
    # external-memory purchase without duplicating the idle stack in each solve.
    return _hardware({"extends": "fabric_hbm", "tiers": [{"name": "hbm", "instances": 1}]}, SWITCH.parent)


def test_capacity_macro_step_and_port_purchase_share_the_compiler(integration_mapper, compact_package_mesh,
                                                                  characterized_test_fabric):
    from vlsr.design import _read_design, _evaluate_design
    from vlsr.marginal_steps import product_purchases

    data, root = _read_design(SWITCH)
    data["hardware"]["tiers"].append({"name": "hbm", "instances": 1})
    data["options"]["mapper"] = integration_mapper
    base, plan = capture_product(_evaluate_design, data, root, False)
    if hotspot.available():
        assert base["constraints"]["thermal"]["status"] == "within modeled junction limit"
    rows = product_purchases(plan, base, {"steps": True})
    capacity = next(row for row in rows if row["field"] == "tiers.sram.size")
    assert capacity["increment"] == 8 * 4096
    assert capacity["first_timing_event"] is None
    assert capacity["no_time_change_through"] == 16 * 2**20 + 4 * 8 * 4096
    probe = capacity["probes"][0]
    assert probe["coupled_changes"]["memory_capacity_bytes_per_rank"]["sram"] == 8 * 4096
    assert probe["coupled_changes"]["tier_bandwidth_bytes_per_s"] == {}
    ports = next(row for row in rows if row["field"] == "tiers.sram.active_banks_per_region")
    assert ports["probes"][0]["coupled_changes"]["tier_bandwidth_bytes_per_s"]["sram"] == 32e9
    assert ports["probes"][0]["delta_tokens_per_s"] > 0


def test_a_distinct_time_within_two_ulps_is_not_a_tie():
    from math import ulp

    r = 1 + 2 * ulp(1.0)
    answer = _side(lambda r: max(1, r), r, -1)["objectives"]["throughput"]
    assert answer["seconds"] == r
    assert answer["d_seconds_d_unit"] == pytest.approx(-r**2)
    assert answer["switch"]["installed"] == 1.0


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_full_design_thermal_refusal_retains_latency_objectives(integration_mapper):
    from vlsr.marginal_console import format_marginal

    data = {
        "hardware": {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}, "tiers": [{"name": "sram", "active_banks_per_region": 8}],
                     "thermal": {"policy": "reject", "tj_max_c": {"*": 30.0}}},
        "workload": {"model": str(SWITCH.with_suffix(".json"))},
        "options": {"mapper": integration_mapper, "include_latency": False},
    }
    # A board attachment with no published or estimated lane standby leaves the junction unsolved, not refused.
    optical = deepcopy(data)
    optical["hardware"]["system"] = {"between": {"attachment": "scaleup_optical_40g_lr4", "endpoint_characterization": None}}
    unknown = evaluate_config(optical)
    thermal = unknown["constraints"]["thermal"]
    assert thermal["status"] == "unchecked" and unknown["results"]["thermal_checked"] is False
    assert "links.fabric_between.leakage_w_per_lane" in thermal["missing"]
    assert "memory.hbm.leakage_w" not in thermal["missing"]
    # As shipped, HBM device standby and complete KR4 lane standby carry labeled engineering estimates,
    # so the junction is solved and the 30 C limit refuses the design.
    result = evaluate_config(data, marginal=True)
    thermal = result["constraints"]["thermal"]
    assert thermal["status"] == "over junction limit" and result["results"]["thermal_checked"] is True
    assert not thermal.get("missing") and thermal["margin_c"] < 0
    assert any(reason.startswith("HotSpot over junction limit") for reason in result["results"]["infeasibility_reasons"])
    hardware = result["hardware"]
    standby = hardware["memory"]["hbm"]["dram_energy"]["quantities"]["standby_w_per_instance"]
    assert standby["basis"] == "estimate" and standby["label"].startswith("engineering estimate") and standby["value"] > 0
    circuit = hardware["link_circuits"]["fabric_between"]
    lane = circuit["complete_link_estimate"]
    assert lane["classification"] == "engineering estimate"
    assert lane["applied"]["leakage_w_per_lane"] > circuit["known_analog_idle_w_per_lane"] > 0
    assert result["results"]["feasible"] is False
    block = result["marginal_value"]
    for objective in ("ttft", "tpot", "throughput"):
        estimate = block["base"][objective]
        assert estimate["seconds"] > 0 and estimate["feasible"] is False
    row = next(r for r in block["rows"] if r["physical_id"] == "sram" and r["kind"] == "device_service")
    assert row["status"] == "unavailable"
    assert "cannot certify the coupled HotSpot" in format_marginal(block)


def test_density_limit_switch_retains_latency_objectives(integration_mapper):
    from vlsr.marginal_console import format_marginal

    # A rate declaration with a stated die area exercises the density backend.
    # A placed fabric design needs the junction-qualified package model.
    vector = {**TOY_HARDWARE["compute"][1], "energy_pj_per_vector_op": {"add": 1.0}}
    hardware = {**TOY_HARDWARE, "compute": [vector], "memory": [TOY_HARDWARE["memory"][0]], "links": {},
                "package": {**TOY_HARDWARE["package"], "static_power_w": 1.0, "static_on_die_fraction": 1.0},
                "clock_domains": {"mode": "shared"},
                "thermal": {"model": "w_per_mm2", "policy": "reject", "max_w_per_mm2": 0.5}}
    data = {
        "hardware": hardware,
        "workload": {"model": str(SWITCH.with_suffix(".json"))},
        "options": {"mapper": integration_mapper, "include_latency": False},
    }
    nominal = evaluate_config(data)["results"]["power_density_w_mm2"]
    data["hardware"]["thermal"]["max_w_per_mm2"] = nominal * 1.05
    result = evaluate_config(data, marginal=True)
    assert result["results"]["feasible"]
    assert result["constraints"]["thermal"]["model"] == "w_per_mm2"
    row = next(r for r in result["marginal_value"]["rows"] if r["physical_id"] == "max_w_per_mm2")
    decrease = row["views"]["policy_resolved"]["decrease"]["objectives"]
    rate = result["constraints"]["thermal"]["w_per_mm2"]
    step = result["results"]["step_time_s"]
    dynamic_j = (2**19 + 6 * 2**20 * 8 * .25) * 1e-12
    assert rate == pytest.approx((1 + dynamic_j / step) / hardware["package"]["area_mm2"])
    boundary = rate * (1 - 1e-9)
    assert row["headroom"] == pytest.approx(data["hardware"]["thermal"]["max_w_per_mm2"] - rate)
    for objective in ("throughput", "ttft", "tpot"):
        outcome = decrease[objective]
        if switch := outcome.get("switch"):
            assert outcome["status"] == "exact" and switch["feasibility_changed"]
            assert switch["installed"] == pytest.approx(boundary)
            assert switch["limits"]["before"]["feasible"] and not switch["limits"]["after"]["feasible"]
            if objective == "throughput":
                console = format_marginal(result["marginal_value"])
                assert f"decrease limit change at {switch['installed']:.4g} W/mm²" in console
                assert "installed headroom" in console
        else:
            assert outcome["status"] == "bracketed" and outcome["first_switch"] == "unresolved"
            before, after = (outcome["float_replays"][side] for side in ("before", "after"))
            assert before["feasible"] and not after["feasible"]
            assert before["seconds"] == after["seconds"] == result["results"]["step_time_s"]
            assert after["installed"] <= boundary <= before["installed"]
            assert before["installed"] - after["installed"] < rate * 1e-5
    for factor, feasible in ((.999, False), (1.001, True)):
        data["hardware"]["thermal"]["max_w_per_mm2"] = rate * factor
        assert evaluate_config(data)["results"]["feasible"] is feasible


def test_purchases_work_with_top_level_fabric_declarations(integration_mapper, purchase_hardware):
    from vlsr.design import _evaluate_design
    from vlsr.marginal_steps import product_purchases

    next(tier for tier in purchase_hardware["tiers"] if tier["name"] == "sram")["active_banks_per_region"] = 8
    data = {**purchase_hardware, "workload": {"model": SWITCH.with_suffix(".json").name},
            "options": {"mapper": integration_mapper, "include_latency": False}}
    base, plan = capture_product(_evaluate_design, data, SWITCH.parent, False)
    rows = product_purchases(plan, base, {})
    sram = next(row for row in rows if row["field"] == "tiers.sram.size")
    assert sram["probes"][0]["feasible"]
    assert sram["probes"][0]["coupled_changes"]["memory_capacity_bytes_per_rank"] == {"sram": 32768.0}


def test_an_isolated_attained_value_is_a_switch():
    answer = _side(lambda r: 2 if r == 2 else 1, 1, 1)["objectives"]["throughput"]
    assert answer["status"] == "jump"
    jump = answer["switch"]
    assert jump["installed"] == 0.5
    assert jump["attained_seconds"] == 2
    assert jump["limits"]["before"]["seconds"] == jump["limits"]["after"]["seconds"] == 1


# The workspace the step enlarges is an AccelForge tile plan; the analytic mapper reserves none.
@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_smallest_physical_capacity_step_improves_workspace_without_migrating_homes(tmp_path):
    from copy import deepcopy

    from vlsr.design import _evaluate_design
    from vlsr.marginal_steps import product_purchases
    from vlsr.run import save_workload

    name = "projection.json"
    save_workload(wl_of([gemm("projection", 256, 64, 128)]), tmp_path / name)
    data = {
        "hardware": {
            "extends": "fabric_sram_mesh",
            "clock_domains": {"mode": "shared"},
            "logic": {"array_count": 1, "matrix_rows": 16},
            "clock_domains": {"mode": "shared"},
            "system": {"packages": 1, "between": None},
            "tiers": [
                {"name": "local", "size": "4KiB", "regions": 1, "active_banks_per_region": 1},
                {"name": "sram", "size": "256KiB", "regions": 1, "active_banks_per_region": 1},
            ],
        },
        "workload": {"model": name},
        "options": {"include_latency": False},
        "asserted": {"memory.sram.bandwidth_bytes_per_s": {
            "value": 5e8, "scope": "memory.sram", "source": "Memory-bound fixture service rate."}},
    }
    base, plan = capture_product(_evaluate_design, data, tmp_path, False)
    local = next(r for r in product_purchases(plan, base, {}) if r["resource"] == "local")
    probe, = local["probes"]
    assert local["increment"] == 4096
    assert probe["workspace_changed"] and not probe["placement_changed"]
    assert local["first_placement_or_workspace_event"] == local["first_timing_event"] == 1
    upgraded = deepcopy(data)
    upgraded["hardware"]["tiers"][0]["size"] = "8KiB"
    replay = _evaluate_design(upgraded, tmp_path, False)
    before, after = (point["results"] for point in (base, replay))
    assert before["residency_by_level"] == after["residency_by_level"]
    delta = after["step_time_s"] - before["step_time_s"]
    assert delta < 0
    assert probe["delta_seconds"]["throughput"] == pytest.approx(delta)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_replay_checks_peers_and_staging_before_reusing_workspace():
    from vlsr.mappers import CapacityError
    from test_design_accelforge import _hardware, _pin_to_external

    op = gemm("projection", 16, 16, 32)
    resident = Tensor("resident", "weight", 16288, "bf16")
    initialize = Op("initialize", "vector", "decode", 1, "bf16", (Access(resident, 2),))
    pins = {**_pin_to_external(op), resident.name: "sram"}
    hw = _hardware(shape=(16, 16), size=16424, staging=64)
    _, plan = capture_plan(hw, wl_of([initialize, op]), mapper="accelforge", pin=pins,
                           _pool_reserved_bytes={"sram": 8})
    tighter = set_path(hw, "memory.sram.capacity_bytes", 16423)
    with pytest.raises(CapacityError, match="fixed plan workspace needs"):
        plan.replay(tighter)


def test_floor_finds_a_hidden_runner_up_operation():
    hw = toy_hw()
    vector = replace(hw.compute[1], rate_ceiling_ghz=1.0, vector_rates={"add": 256, "add:fp32": 256})
    hw = replace(hw, compute=[hw.compute[0], vector])
    workload = wl_of([
        Op("large", "vector", "decode", 1024, "bf16", vector_ops={"add": 1024}),
        Op("runner", "vector", "decode", 768, "fp32", vector_ops={"add": 768}),
    ])
    base, plan = capture_plan(hw, workload, floor_boundary={}, include_latency=False)
    r = next(r for r in hardware_resources(None, hw) if r.knob == "compute.vpu.vector_rates.add")
    price = _pricer(plan, r, "fixed_clock")
    floor = walk(price, metrics(base), r, "fixed_clock", -1)["objectives"]["floor"]
    assert floor["seconds"] == pytest.approx(4e-9)
    assert floor["holds_until"] == pytest.approx(256 * 4 / 3)
    switch = floor["switch"]
    assert "runner" in switch["then_limited_by"]
    assert switch["limits"]["before"]["seconds"] == pytest.approx(3e-9)
    assert switch["limits"]["after"]["gain_per_unit"] == 0


def test_tier_names_are_atomic_in_purchases(integration_mapper, purchase_hardware):
    from vlsr.design import _evaluate_design
    from vlsr.marginal_steps import product_purchases

    purchase_hardware["tiers"][0]["name"] = "cache.local"
    data = {"hardware": purchase_hardware, "workload": {"model": SWITCH.with_suffix(".json").name},
            "options": {"mapper": integration_mapper, "include_latency": False}}
    base, plan = capture_product(_evaluate_design, data, SWITCH.parent, False)
    added = next(row for row in product_purchases(plan, base, {}) if row["resource"] == "cache.local")
    assert added["field"] == 'tiers["cache.local"].size'
    assert added["probes"][0]["feasible"]


@pytest.mark.parametrize("expression", [
    lambda r: 1 + 1e-12 if r >= 2 else 1,
    lambda r: 1 + 1e-12 if r == 2 else 1,
])
def test_genuine_small_changes_are_not_reported_as_flat(expression):
    result = _side(expression, 1, 1)["objectives"]["throughput"]
    assert result["switch"]["installed"] == pytest.approx(0.5)
    assert "flat_through" not in result


def test_feasibility_can_switch_at_the_installed_point():
    def price(r, trace):
        value = trace.variable(r, 1) if trace is not None else r
        return {"throughput": Metric(1, tokens=1, feasible=value <= 1)}
    answer = walk(price, price(1, None), TOY, "fixed_clock", 1)["objectives"]["throughput"]
    assert answer["switch"]["installed"] == 1
    assert answer["switch"]["attained_feasible"]
    assert answer["switch"]["feasibility_changed"]
    assert not answer["feasible"]



def test_nearly_parallel_branches_bound_the_switch_when_float_rounding_obscures_it():
    from vlsr.marginal_console import _transition_lines

    price = _model(lambda r: max(r, r + (r - 2) * 1e-12))
    arm = walk(price, price(1, None), TOY, "fixed_clock", 1, leading={"throughput"}, event_budget=0)
    result = json.loads(json.dumps(arm))["objectives"]["throughput"]
    assert result["status"] == "bracketed"
    assert result["d_seconds_d_unit"] == -1
    assert min(result["sample_interval"]) < 0.5 < max(result["sample_interval"])
    assert result["first_switch"] == "unresolved"
    assert result["trace_refusals"] == [
        "near-parallel comparisons leave the switch inside a binary64 uncertainty interval"]
    endpoint = result["endpoint"]
    rate = endpoint["installed"]
    frontier = result["certified_through"]
    assert rate < .5 < frontier < TOY.value
    assert endpoint["seconds"] == price(endpoint["relative_reciprocal_rate"], None)["throughput"].seconds
    assert endpoint["feasible"]
    console, = _transition_lines(result, {"tokens": 1}, "decrease", TOY.row())
    assert result["reason"] in console
    assert f"certified from 1 up to {frontier:.10g} B/s" in console
    assert f"observed {rate:.10g} B/s ({endpoint['seconds']:.10g} s, feasible)" in console


def test_leading_candidate_with_a_sub_resolution_change_records_the_attained_endpoint():
    from math import ulp

    jump = 4 * ulp(2.0)
    price = _model(lambda x: x if x < 2 else x + jump)
    arm = walk(price, price(1, None), TOY, "fixed_clock", 1, leading={"throughput"}, event_budget=0)
    result = arm["objectives"]["throughput"]
    assert result["first_switch"] == "unresolved"
    assert result["reason"] == "The event differs within binary64 rounding."
    assert result["certified_through"] == .5
    assert result["candidate_limits"]["before"]["seconds"] == 2
    assert result["candidate_limits"]["after"]["seconds"] == 2 + jump
    assert result["endpoint"] == {"installed": .5, "relative_reciprocal_rate": 2,
                                  "seconds": 2 + jump, "feasible": True}



def test_traced_sum_preserves_float_values_and_small_affine_coefficients():
    from math import ulp
    from vlsr.marginal_trace import Number, total

    coefficients = [2.0] + [ulp(1.0) / 2] * 128
    values = [1.0] + [ulp(1.0) / 2] * 128
    with Trace(1, 1):
        result = total(Number(value, coefficient) for value, coefficient in zip(values, coefficients))
        slope, _ = affine(result)
    assert float(result).hex() == sum(values).hex()
    assert slope.hex() == sum(coefficients).hex()
    assert slope > 2


def _priority_design(tmp_path, *, stream_division=False):
    model = json.loads(SWITCH.with_suffix(".json").read_text())
    primary, secondary = ("div", "mul") if stream_division else ("add", "div")
    if stream_division:
        # One division per block of sixteen streamed words.
        model["ops"][0].update(name=primary, flops=32768, vector_ops={primary: 32768})
    words = 24960 if stream_division else 2048
    model["ops"].append({"name": secondary, "kind": "vector", "phase": "decode",
                         "compute_fmt": "fp32", "flops": words, "vector_ops": {secondary: words}, "deps": [primary]})
    path = tmp_path / "priority.json"
    path.write_text(json.dumps(model))
    return {"hardware": {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}, "tiers": [{"name": "sram", "active_banks_per_region": 1}]},
            "workload": {"model": str(path)}, "options": {"include_latency": False, "exclude_terms": ["thermal"]}}


def _throughput_arm(result, kind, view="policy_resolved", direction="increase", *, physical_id=None):
    row = next(row for row in result["marginal_value"]["rows"] if row["kind"] == kind
               and (physical_id is None or row["physical_id"] == physical_id))
    return row, row["views"][view][direction]["objectives"]["throughput"]


def test_hierarchical_collective_preserves_time_and_certifies_both_links(tmp_path, compact_package_mesh, request):
    from marginal_evidence import verify

    model = tmp_path / "exchange.json"
    model.write_text(json.dumps({
        "name": "hierarchical exchange", "phase": "decode", "batch": 1, "seq_len": 1,
        "tokens_per_step": 1, "meta": {"chips": 4, "parallelism": {"tp": 4},
                                      "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"),
                                                                 "bf16")},
        "ops": [{"name": "exchange", "kind": "collective", "phase": "decode", "compute_fmt": "bf16",
                 "flops": 0, "collective": "all_reduce", "collective_bytes": 1 << 20}], "tensors": [],
    }))
    data = {"hardware": {"extends": "fabric_hbm_in_package", "clock_domains": {"mode": "shared"}}, "workload": {"model": str(model)},
            "options": {"include_latency": False, "exclude_terms": ["thermal"]}}
    plain, plan = capture_product(evaluate_config, data)
    result = evaluate_config(data, marginal=True)
    block = result["marginal_value"]
    evidence = verify(plan, block)
    between = plain["constraints"]["collective_path_per_rank"]["between"]
    for name, payload in (("fabric_within", 1 << 20), ("fabric_between", 1 << 19)):
        for view in ("fixed_clock", "policy_resolved"):
            for direction in ("increase", "decrease"):
                row, arm = _throughput_arm(result, "collective_link", view, direction, physical_id=name)
                assert arm["seconds"].hex() == plain["results"]["step_time_s"].hex()
                if name == "fabric_within":
                    assert arm["d_seconds_d_unit"] == pytest.approx(-payload / (1e9 * row["installed"]**2), rel=1e-13)
                else:
                    # The Ethernet knob is the client intake. The 40GBASE-KR4 MAC line rate sets the framed
                    # wire time, so changing the faster intake leaves the exchange time unchanged.
                    assert row["knob"] == "links.fabric_between.endpoint_bytes_per_s"
                    assert between["seconds"] > between["wire_bytes"] / (1e9 * row["installed"])
                    assert arm["d_seconds_d_unit"] == 0
        checked = [entry for entry in evidence["slopes"]
                   if entry["knob"] == row["knob"] and entry["objective"] == "throughput"]
        assert len(checked) == 4 and all(entry["agree"] for entry in checked)
    # An omitted active link is caught by its probed slope. The intake row has no active slope to miss.
    for name, flagged in (("fabric_within", 4), ("fabric_between", 0)):
        knob = next(row["knob"] for row in block["rows"] if row["physical_id"] == name)
        incomplete = deepcopy(block)
        incomplete["rows"] = [row for row in incomplete["rows"] if row["physical_id"] != name]
        evidence = verify(plan, incomplete)
        missing = [entry for entry in evidence["slopes"]
                   if entry["knob"] == knob and entry["objective"] == "throughput"]
        assert len(missing) == flagged
        assert all(not entry["agree"] and entry["derivative"] is None for entry in missing)

    # A single decode call exercises both routed collective legs within the
    # thermal qualification boundary of the package. The thermal solve needs
    # the KR4 standby the preset leaves open, supplied here as a test input.
    request.getfixturevalue("characterized_test_fabric")
    serving = {
        "pools": {"exchange": {"hardware": data["hardware"]}},
        "stages": [{"name": "decode", "pool": "exchange", "workload": data["workload"]}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}},
        "options": {"include_latency": False, "estimate_range": False},
    }
    qualified = evaluate_config(serving)
    constraints = qualified["stages"][0]["constraints"]
    if hotspot.available():
        assert constraints["thermal"]["status"] == "within modeled junction limit"
    paths = constraints["collective_path_per_rank"]
    assert all(paths[name]["seconds"] > 0 for name in ("within", "between"))
    assert qualified["results"]["feasible"] is True
    assert qualified["latency"]["slo_eligible"] is True

    serving["schedule"]["slo"] = {"ttft_s": qualified["latency"]["ttft_s"] * .999}
    screened = evaluate_config(serving)
    assert screened["results"]["feasible"] is True
    assert screened["latency"]["slo_eligible"] is False
    assert screened["latency"]["slo_tokens_per_s"] == 0
    assert screened["results"]["tokens_per_s"] == qualified["results"]["tokens_per_s"]
    assert screened["stages"][0]["constraints"]["collective_path_per_rank"] == paths


@pytest.mark.usefixtures("int8_formats")
def test_routed_serving_link_and_slo_under_assumed_package_boundary(tmp_path):
    model = tmp_path / "mesh.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 96, "num_attention_heads": 6, "num_key_value_heads": 3,
        "num_hidden_layers": 3, "intermediate_size": 192, "vocab_size": 320,
        "max_position_embeddings": 128, "eos_token_id": 2, "torch_dtype": "bfloat16",
        "hidden_act": "silu", "tie_word_embeddings": True,
    }))
    between = {"attachment": "test_board_transport", "lane_gbps": 24.0}
    data = {
        "pools": {"lattice": {"hardware": {"extends": "fabric_sram_mesh", "clock_domains": {"mode": "shared"},
                                          "system": {"packages": 16, "between": between}}, "replicas": 2}},
        "stages": [{"name": "emit", "pool": "lattice", "workload": {
            "model": str(model), "phase": "decode", "batch": 1, "context": 12, "precision": {"weights": "int4"},
            "parallelism": {"tp": 3, "pp": 3},
            # The streaming sampler this slope was derived for (the default before 25668f1): its vocabulary
            # gather is what loads the routed link (the Gumbel-max default gives -1.40e-8 s per Gb/s).
            "build": {"sampling_implementation": "streaming"},
        }}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2}},
        "options": {"include_latency": False, "exclude_terms": ["thermal"]},
    }
    # An unpriced board cannot establish the installed limit. Keep the rate
    # derivative test on the same routed design without that optional cap.
    capped = evaluate_config(data)
    assert capped["results"]["feasible"] is None
    assert capped["results"]["tokens_per_s"] is None
    data["pools"]["lattice"]["hardware"]["power_limit_w"] = None
    base = evaluate_config(data, marginal=True)
    row, local = _throughput_arm(base, "collective_link", physical_id="fabric_between")
    seconds = base["schedule"]["throughput_interval_s"]
    assert seconds == base["stages"][0]["seconds_per_call"]
    assert base["results"]["tokens_per_request"] == 2
    between["lane_gbps"] *= 1 + 1e-6
    faster = evaluate_config(data)
    between["lane_gbps"] = 24.0
    observed = (faster["schedule"]["throughput_interval_s"] - seconds) / (row["installed"] * 1e-6)
    assert observed == pytest.approx(-4.944444444444445e-8, rel=2e-6, abs=0)
    # The routed joint heat is not solved; the rate and its marginal publish under the assumed package boundary.
    if hotspot.available():
        assert base["thermal"]["status"] == "assumed package boundary"
        assert base["results"]["feasibility_status"] == "feasible"
    assert base["results"]["tokens_per_s"] == pytest.approx(2 / seconds, rel=1e-12)
    assert local["d_seconds_d_unit"] == pytest.approx(observed, rel=2e-6, abs=0)
    assert local["d_seconds_d_unit"] == pytest.approx(-4.944444444444445e-8, rel=1e-13, abs=0)
    assert local["feasible"] is True
    # Throughput gain per installed unit and its elasticity, from the same affine slope.
    assert local["gain_per_unit"] == pytest.approx(-local["d_seconds_d_unit"] * 2 / seconds**2, rel=1e-12)
    assert local["percent_per_plus_one_percent"] == pytest.approx(
        -local["d_seconds_d_unit"] * row["installed"] / seconds, rel=1e-12)
    data["schedule"]["slo"] = {"ttft_s": base["latency"]["ttft_s"] * .999}
    screened = evaluate_config(data, marginal=True)
    # The routed schedule now publishes under the assumed package boundary instead of being
    # withheld, so a TTFT target 0.1% below the modelled TTFT is a decided miss: zero SLO goodput.
    from vlsr.serving_thermal import ASSUMED_BOUNDARY, ASSUMED_STATUS

    for report in (base, screened):
        if hotspot.available():
            assert report["thermal"]["status"] == ASSUMED_STATUS and report["thermal"]["assumed"] is True
            # The stage runs with exclude_terms thermal, so the boundary states that its package is not solved.
            assert report["thermal"]["conditions"] == {**ASSUMED_BOUNDARY["conditions"],
                                                       "package": ASSUMED_BOUNDARY["unsolved_package"]}
            assert report["thermal"]["unsolved_package_reasons"]
            assert report["thermal"]["references"] == ASSUMED_BOUNDARY["references"]
        assert report["results"]["feasible"] is True
    assert screened["latency"]["ttft_s"] == base["latency"]["ttft_s"] > data["schedule"]["slo"]["ttft_s"]
    assert screened["latency"]["slo_eligible"] is False
    assert screened["latency"]["slo_tokens_per_s"] == 0
    assert screened["results"]["tokens_per_s"] == base["results"]["tokens_per_s"]
    assert _throughput_arm(screened, "collective_link", physical_id="fabric_between")[1] == local


def test_unused_installed_controller_and_attachment_have_a_reason():
    from vlsr.marginal_console import format_marginal

    result = evaluate_config(_isolated_switch(), marginal=True)
    block = result["marginal_value"]
    for name in ("hbm_attachment", "logic_controller_to_bank"):
        row = next(row for row in block["rows"] if row["physical_id"] == name)
        assert row["unused"] and row["reason"] == "Installed but unused in the captured workload."
        arm = row["views"]["policy_resolved"]["increase"]["objectives"]["throughput"]
        assert arm["d_seconds_d_unit"] == 0
        assert name in next(line for line in format_marginal(block).splitlines() if "No active consumer" in line)
    row = next(row for row in block["rows"] if row["physical_id"] == "sram")
    assert not row.get("unused")
    arm = row["views"]["policy_resolved"]["increase"]["objectives"]["throughput"]
    binding = arm["design_response"]["next_binding"]
    _, switch_rate = _streamed_add_limit(result)
    _assert_switch_contains(binding, switch_rate)
    line = next(line for line in format_marginal(block).splitlines() if "SRAM service rate (sram)" in line)
    if binding["status"] == "exact":
        assert f"vector compute (vpu) at {switch_rate:.4g} |" in line
    else:
        assert "vector compute (vpu) at" in line and "bracket" in line


def test_supplied_floorplan_does_not_certify_an_unpriced_branch_change(model):
    from test_floorplan_regressions import local_hardware

    data = {"hardware": local_hardware(), "workload": {"model": model, "phase": "decode", "context": 7}}
    plain = evaluate_config(data)
    priced = evaluate_config(data, marginal=True)
    assert priced["results"]["step_time_s"] == plain["results"]["step_time_s"]
    rows = priced["marginal_value"]["rows"]
    assert rows and all(row["status"] == "unavailable" and "supplied floorplan" in row["reason"] for row in rows)


def test_priority_reranks_an_installed_zero_gain_competitor(tmp_path):
    data = _priority_design(tmp_path, stream_division=True)
    base = evaluate_config(data, marginal=True)
    div_knob = "compute.vpu.vector_rates.div"
    div_row = next(row for row in base["marginal_value"]["rows"] if row["knob"] == div_knob)
    assert div_row["views"]["policy_resolved"]["increase"]["objectives"]["throughput"]["gain_per_unit"] == 0
    _, arm = _throughput_arm(base, "device_service", physical_id="sram")
    event = arm["design_response"]["takeover"]
    assert event["status"] == "bracketed"
    assert event["alternative"]["knob"] == div_knob
    low, high = event["rate_interval"]
    div_seconds = _vector_instruction_time(base, "div", 32768)
    switch_rate = 6 * 2**20 / div_seconds / 1e9
    mul_seconds = _vector_instruction_time(base, "mul", 24960)
    bank = base["hardware"]["logic"]["vector"]
    div_result_seconds = bank["instructions"]["div"]["result_latency_cycles"] / (bank["clock_ghz"] * 1e9)
    assert low <= switch_rate <= high
    assert event["after"]["alternative_gain_percent"] == pytest.approx(
        (div_seconds - div_result_seconds) / (div_seconds + mul_seconds), rel=2e-6)


def test_wafer_zero_slope_keeps_first_packet_jump_visible(tmp_path, capsys):
    model = json.loads(SWITCH.with_suffix(".json").read_text())
    model["meta"]["precision"] = {field: "bf16" for field in model["meta"]["precision"]}
    model["tensors"] = model["tensors"][:1]
    model["tensors"][0]["bytes"] = 32768
    model["tensors"][0]["fmt"] = "bf16"
    model["ops"] = [
        {"name": f"work {i}", "kind": "vector", "phase": "decode", "compute_fmt": "bf16",
         "flops": 16384, "vector_ops": {"add": 16384}, "accesses": [{"tensor": "left", "read_bytes": 32768}]}
        for i in range(25)
    ]
    (tmp_path / "packets.json").write_text(json.dumps(model))
    data = {"hardware": {"extends": "fabric_wafer_sram", "clock_domains": {"mode": "shared"},
                         "system": {"wafer_stitch": {"lanes_per_direction": 256}}},
            "workload": {"model": "./packets.json"}, "options": {"include_latency": False, "exclude_terms": ["thermal"]}}
    config, output = tmp_path / "design.json", tmp_path / "result.json"
    config.write_text(json.dumps(data))
    assert main(["design", str(config), "--marginal", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    result = json.loads(output.read_text())
    row, arm = _throughput_arm(result, "wafer_stitch")
    assert arm["percent_per_plus_one_percent"] == 0
    assert arm["status"] == "jump"
    clock = result["hardware"]["logic"]["matrix"]["clock_ghz"]
    knot = (32768 / 60) * clock / 17
    switch = arm["switch"]
    assert switch["installed"] == pytest.approx(knot)
    _, plan = capture_product(evaluate_config, config)
    resource = next(r for r in hardware_resources(None, plan.hardware[None]) if r.knob == row["knob"])
    rates = {}
    for direction, factor in (("before", .999999), ("after", 1.000001)):
        replay = plan.replay(hardware={None: resource.apply(knot * factor / resource.value)})
        assert replay["results"]["step_time_s"] == pytest.approx(switch["limits"][direction]["seconds"])
        rates[direction] = replay["results"]["tokens_per_s"]
    jump = rates["after"] - rates["before"]
    assert jump > 0 and switch["delta_tokens_per_s"] == pytest.approx(jump)
    assert f"{jump:.4g} tokens/s" in console
    assert "jump" in console


def test_speculative_stage_rename_preserves_all_floor_keys(model, compact_package_mesh):
    from test_serving_invariants import hardware, stage

    chip = {**hardware("fabric_speculative"), "tiers": [{"name": "hbm", "instances": 1}]}
    data = {"pools": {"chip": {"hardware": chip}},
            "stages": [stage(model, "proposal", "chip", "decode"), stage(model, "verify", "chip", "decode")],
            "schedule": {"policy": "speculative", "draft": "proposal", "verifier": "verify",
                         "lookahead": 3, "acceptance": 0.7}}
    for call in data["stages"]:
        call["workload"].update(batch=1, context=4)
    before = metrics(evaluate_config(data))
    data["stages"][1]["name"] = data["schedule"]["verifier"] = "proposal:without_catchup"
    after = metrics(evaluate_config(data))
    before_floors = {key: value.seconds for key, value in before.items() if key.startswith("floor")}
    after_floors = {key: value.seconds for key, value in after.items() if key.startswith("floor")}
    assert len(before_floors) == 3
    assert before_floors == after_floors


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_infeasible_fixed_clock_numbers_and_unavailable_reason_reach_console(
        model, integration_mapper, compact_package_mesh):
    from vlsr.marginal_console import format_marginal
    from test_serving_invariants import hardware, link, stage

    refused = {**hardware(), "thermal": {"policy": "reject", "tj_max_c": {"*": 30.0}}}
    data = {"pools": {"prompt": {"hardware": hardware(), "replicas": 2}, "generating": {"hardware": refused}},
            "stages": [stage(model, "pref", "prompt", "prefill"), stage(model, "dec", "generating", "decode")],
            "links": {"wire": {**link(), "lane_gbps": 0.01}},
            "transfers": [{"from": "pref", "to": "dec", "tensor": "kv_cache", "link": "wire", "overlap": False}],
            "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "prefill_fraction": 0.75}},
            "options": {"mapper": integration_mapper, "include_latency": False}}
    for pool in data["pools"].values():
        pool["hardware"]["clock_domains"] = {"mode": "shared"}
    result = evaluate_config(data, marginal=True)
    assert result["results"]["feasible"] is False
    block = result["marginal_value"]
    row = next(r for r in block["rows"] if r["kind"] == "serving_link")
    # At 0.01 Gb/s per lane, the wire binds throughout the probed domain. The step time
    # is the fixed remainder plus the wire service time, which scales with reciprocal rate.
    assert row["status"] == "exact"
    service = row["views"]["fixed_clock"]["increase"]["objectives"]["throughput"]
    assert service["first_switch"] == "none_in_domain" and service["feasible"] is False
    end, wire = service["endpoint"], result["transfers"][0]["link_seconds_per_batch"]
    assert end["seconds"] == pytest.approx(
        block["base"]["throughput"]["seconds"] - wire * (1 - row["installed"] / end["installed"]))
    assert block["base"]["throughput"]["feasible"] is False
    assert result["results"]["tokens_per_s"] is None
    console = format_marginal(block)
    installed = f"{row['installed']:.4g} {row['unit']}"
    gain = f"{service['gain_per_unit']:.4g} | {service['percent_per_plus_one_percent']:.4g}"
    assert f"serving link (wire) · fixed_clock (infeasible counterfactual) | {installed} | {gain} |" in console
    assert "unavailable · A physical DQ change requires a consistent component timing record" in console


def test_marginal_mapping_rejects_mixed_key_types(tmp_path, capsys):
    config = tmp_path / "invalid.yaml"
    config.write_text("hardware: fabric_hbm\noptions:\n  marginal: {10: true, bad: false}\n")
    assert main(["design", str(config), "--marginal"]) == 2
    assert capsys.readouterr().err.splitlines() == [
        "vlsr design: error: options.marginal keys must be strings. The supported field is steps."]


def test_sweep_and_design_expose_same_isolated_latency():
    design = evaluate_config(_isolated_switch(), marginal=True)["marginal_value"]
    result, _ = _isolated_sweep()
    first = result["records"][0]["marginal_value"]
    for objective in ("ttft", "tpot"):
        assert first["base"][objective] == design["base"][objective]
        for view in ("fixed_clock", "policy_resolved"):
            for side in ("increase", "decrease"):
                arms = [next(r for r in block["rows"] if r["physical_id"] == "sram")
                        ["views"][view][side]["objectives"][objective] for block in (first, design)]
                assert arms[0]["d_seconds_d_unit"] == arms[1]["d_seconds_d_unit"]


def test_product_rate_replays_do_not_reread_operation_table(tmp_path, monkeypatch):
    data = _priority_design(tmp_path)
    path = Path(data["workload"]["model"])
    read = Path.read_text
    reads = []

    def count(self, *args, **kwargs):
        if self == path:
            reads.append(self)
        return read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", count)
    evaluate_config(data)
    plain_reads = len(reads)
    reads.clear()
    evaluate_config(data, marginal=True)
    assert len(reads) == plain_reads


def test_transfer_floors_use_structural_identity():
    def transfer(source, target, seconds):
        return {"link": "wire", "from": source, "to": target, "tensor": "kv_cache",
                "physical_floor": {"seconds": seconds}}
    result = {"kind": "serving_graph", "results": {"feasible": True, "tokens_per_request": 1},
              "schedule": {"throughput_interval_s": 1}, "latency": {}, "stages": [],
              "transfers": [transfer("a>b", "c", 1), transfer("a", "b>c", 2)]}
    floors = metrics(result)
    assert [floors[f"floor:transfer:{index}"].seconds for index in range(2)] == [1, 2]


def test_binding_reports_remaining_path_after_a_tie_resolves():
    before = Branch(2, 1, ("compute:array", "memory:sram"), 1, True, None)
    after = Branch(2, 0, ("compute:array",), 1, True, None)
    summary = summarize([Sample(1, before, .5), Sample(.5, after, .25)], 1, "fixed_clock",
                        Sample(1, before, 4))
    assert summary["next_binding"]["resources"] == ["compute:array"]


def test_reference_evidence_checks_both_directions_and_full_rankings(tmp_path):
    from marginal_evidence import verify

    data = _priority_design(tmp_path)
    _, plan = capture_product(evaluate_config, data)
    result = evaluate_config(data, marginal=True)
    block = result["marginal_value"]
    evidence = verify(plan, block)
    for view in ("fixed_clock", "policy_resolved"):
        for direction in ("increase", "decrease"):
            leading = [row for row in evidence["leading"] if row["objective"] == "throughput"
                       and row["view"] == view and row["direction"] == direction]
            assert len(leading) == 2 and all(row["agree"] for row in leading)
    switches = [event for event in evidence["switches"] if event["kind"] == "first_switch"]
    assert {event["direction"] for event in switches} == {"increase", "decrease"}
    assert all(event["agree"] and set(event["sides"]) == {"before", "after"} for event in switches)
    rank = next(event for event in evidence["rankings"] if event["status"] == "bracketed")
    assert rank["agree"]
    assert rank["observations"][-1]["ranking"][0]["knob"] == "compute.vpu.vector_rates.div"
    assert any(item["knob"] == "memory.sram.bandwidth_bytes_per_s" for item in rank["observations"][-1]["ranking"])
    incomplete = deepcopy(block)
    row = next(row for row in incomplete["rows"] if row["knob"] == "compute.vpu.vector_rates.div")
    arm = row["views"]["fixed_clock"]["increase"]
    active = arm["objectives"]["throughput"]
    rate = row["installed"]
    assert active["local_through"] > rate
    reciprocal = (1 + rate / active["local_through"]) / 2
    frontier = rate / ((1 + reciprocal) / 2)
    seconds = active["seconds"] - active["d_seconds_d_unit"] * rate * (reciprocal - 1)
    arm["internal_trace_events"] = [{"installed": frontier, "events": ["continuous comparison"]}]
    active.update(first_switch="unresolved", reason="Trace event budget (1) reached before the first switch.",
                  certified_through=frontier, endpoint={"installed": rate / reciprocal, "seconds": seconds,
                                                       "feasible": True}, switch=None)
    evidence = verify(plan, incomplete)
    first = next(entry["first_switch"] for entry in evidence["leading"]
                 if entry["knob"] == row["knob"] and entry["view"] == "fixed_clock"
                 and entry["direction"] == "increase" and entry["objective"] == "throughput")
    assert first["status"] == "unresolved" and not first["agree"]


def test_runtime_over_target_explains_additional_pricing_work(tmp_path):
    from vlsr.marginal_console import format_marginal

    block = evaluate_config(_priority_design(tmp_path), marginal=True)["marginal_value"]
    text = format_marginal({**block, "elapsed_s": 37.0})
    assert "37 s (about 30 s target exceeded)" in text
    for kind, shown in (("trace_replays", "traced prices"), ("endpoint_replays", "endpoint replays"),
                        ("ranking_replays", "replays to rank competing rates")):
        assert block["pricing_work"][kind] > 0
        assert f"{block['pricing_work'][kind]} {shown}" in text


@pytest.mark.parametrize(("kind", "field"), [
    ("device_service", "dram_service_rate_multipliers"),
    ("matrix_service", "array_service_rate_multipliers"),
    ("operand_intake", "operand_intake_rate_multipliers"),
])
def test_ranking_perturbs_incumbent_relative_to_its_revised_rate(kind, field):
    from types import SimpleNamespace

    from vlsr.marginal_cache import pricing_cache
    from vlsr.marginal_priority import _PROBE, _price

    hw = load_preset("fabric_hbm")
    resource = next(r for r in hardware_resources(None, hw) if r.kind == kind and (
        kind != "device_service" or r.physical_id == "hbm"))
    plan = SimpleNamespace(hardware=hw, replay=lambda changed, **options: changed)
    with pricing_cache():
        changed, _ = _price(plan, resource, 2, resource, "fixed_clock", lambda result: result)
    assert changed.meta[field][resource.physical_id] == 2 * (1 + _PROBE)


@pytest.mark.parametrize("observe", [False, True])
def test_cached_model_source_retains_full_replay_diagnostics(model, observe):
    from test_serving_invariants import hardware, stage

    path = Path(model)
    metadata = json.loads(path.read_text())
    path.write_text(json.dumps({**metadata, "unrecognized_model_option": True}))
    data = {"pools": {"chip": {"hardware": hardware()}},
            "stages": [stage(model, "decode", "chip", "decode")], "schedule": {"policy": "sequential"}}
    base, plan = capture_product(evaluate_config, data, observe=observe)
    assert any("unrecognized_model_option" in message for message in base["diagnostics"])
    assert plan.replay(observations=[] if observe else None)["diagnostics"] == base["diagnostics"]


def test_infeasible_landmark_throughput_is_labelled_at_its_rate():
    from vlsr.marginal_console import _range_cell

    landmark = {"status": "bracketed", "rate_interval": [250, 300],
                "before": {"tokens_per_s": 810, "feasible": True},
                "after": {"tokens_per_s": 820, "feasible": False}}
    assert _range_cell(landmark, "saturation") == (
        "250–300 bracket (810–820 tokens/s · includes infeasible counterfactual)")


def test_installed_beat_jump_groups_unobservable_intervals():
    from math import ulp

    from vlsr.marginal import _evaluate, _installed_switches

    price = _model(lambda r: 1 + ceil_beat((1 + ulp(1)) * r) + ceil_beat(r))
    base = price(1, None)
    directions = {name: walk(price, base, TOY, "fixed_clock", sign)
                  for name, sign in (("increase", -1), ("decrease", 1))}
    initial = {sign: _evaluate(price, 1, sign, base) for sign in (-1, 1)}
    _installed_switches(price, TOY, base, "fixed_clock", directions, initial)
    arm = directions["decrease"]["objectives"]["throughput"]
    jump = arm["switch"]
    assert arm["status"] == "jump"
    assert "d_seconds_d_unit" not in arm
    assert jump["installed_interval"][0] < 1 <= jump["installed_interval"][1]
    assert jump["attained_seconds"] == jump["limits"]["before"]["seconds"] == 3
    assert jump["limits"]["after"]["seconds"] == 5
    assert jump["delta_seconds"] == 2
    for probe in jump["float_replays"].values():
        actual = price(probe["relative_reciprocal_rate"], None)["throughput"].seconds
        assert actual == probe["seconds"] == probe["affine_seconds"]

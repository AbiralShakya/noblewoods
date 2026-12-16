"""Check named nominal rates against the physical serving schedule."""

import json
from io import StringIO

import pytest

from noblewoods import evaluate as evaluator
from noblewoods.design import evaluate_config
from noblewoods.fixed_plan import ProductPlan
from noblewoods.range_output import print_estimate_range
from noblewoods.range_projection import _missing_bounds
from test_dram_energy_paths import _reference_dram_circuit
from test_estimate_range import NS, term
from test_serving_invariants import hardware, link, model, stage


@pytest.mark.usefixtures("board_test_transport", "compact_package_mesh")
@pytest.mark.parametrize("withheld", [False, True])
def test_named_nominal_projection_reconciles_equivalent_and_changed_arms(model, monkeypatch, withheld):
    physical_reports, fresh_replays = [], []
    price_rank, replay_plan = evaluator._evaluate, ProductPlan.replay

    def price(hw, workload, **options):
        report = price_rank(hw, workload, **options)
        physical_reports.append(report)
        return report

    def replay(plan, **options):
        start = len(physical_reports)
        result = replay_plan(plan, **options)
        if options.get("reprice_unchanged"):
            fresh = physical_reports[start:]
            observed = [report for _, _, report, profile in options["observations"] if profile is None]
            assert all(any(report is priced for priced in fresh) for report in observed)
            fresh_replays.append(len(observed))
        return result

    monkeypatch.setattr(evaluator, "_evaluate", price)
    monkeypatch.setattr(ProductPlan, "replay", replay)
    stages = [stage(model, "encode", "west", "prefill"), stage(model, "emit", "east", "decode")]
    for row in stages:
        row["workload"].pop("context")
    hold_ns = 1_000_000
    # The fabric preset leaves HBM array energy and standby uncharacterized; price them with
    # a synthetic array circuit so the projection's energy ledger can be reconciled.
    # The preset's clocked attachment characterization already prices DQ transfers.
    array = {key: value for key, value in _reference_dram_circuit().items() if key != "dq"}
    circuit = {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": array, "source": "Synthetic HBM array circuit fixture.",
    }}
    config = {
        "pools": {"west": {"hardware": {**hardware(), "asserted": circuit}, "replicas": 2},
                  "east": {"hardware": {**hardware(), "asserted": circuit}}},
        "stages": stages, "links": {"wire": link()},
        "transfers": [{"from": "encode", "to": "emit", "tensor": "kv_cache", "link": "wire", "overlap": False}],
        "schedule": {"policy": "pipeline", "requests": {"context_policy": "growing",
                     "mix": [{"prompt_tokens": 4, "output_tokens": 2}, {"prompt_tokens": 8, "output_tokens": 3}],
                     "prompt_chunk_tokens": 4},
                     "slo": {"ttft_s": .01, "tpot_s": .01}},
        "options": {"mapper": "analytic", "exclude_terms": ["thermal"],
                    "estimate_range": {"terms": [term("serving_hold", "wire", 0, hold_ns)]}},
    }
    if withheld:
        config["pools"]["west"]["hardware"]["power_limit_w"] = 160
        config["links"]["wire"]["price_energy"] = False
        config["transfers"][0]["overlap"] = True
    result = evaluate_config(config)
    estimate = result["estimate_range"]
    labels = ("optimistic", "realistic_low", "realistic_high")
    first, equal, changed = (estimate[label]["nominal_projection"] for label in labels)
    transfer, = result["transfers"]
    pipe_seconds = transfer["link_seconds_per_batch"]
    added_seconds = transfer["calls_per_batch"] * transfer["messages_per_call"] * hold_ns * NS
    prompt, decode = (row["service_seconds_per_batch"] for row in result["stages"])
    endpoint_wire_fields = ("source_wire_block_s_per_batch", "target_wire_block_s_per_batch")
    # The endpoint hold excludes stream time already booked by its adapter.
    default_hold = 0 if withheld else pipe_seconds
    west = prompt + transfer["source_copy_s_per_batch"] + transfer.get(endpoint_wire_fields[0], default_hold)
    east = decode + transfer["target_copy_s_per_batch"] + transfer.get(endpoint_wire_fields[1], default_hold)
    tokens = (2 * 2 + 2 * 3) / 2
    for label, projection, hold in zip(labels, (first, equal, changed), (0, 0, added_seconds), strict=True):
        point = estimate[label]
        source_hold, target_hold = (hold if field in transfer or not withheld else 0
                                    for field in endpoint_wire_fields)
        busiest = max((west + source_hold) / 2, east + target_hold, pipe_seconds + hold)
        assert point["feasible"] is (None if withheld else True)
        assert projection["qualification_status"] == ("withheld" if withheld else "rate_emitted")
        assert projection["status"] == "projected", projection["missing_bounds"]
        assert projection["basis"] == "batch" and projection["tokens"] == tokens
        assert projection["interval_s"] == pytest.approx(busiest)
        assert projection["metrics"]["tokens_per_s"] == pytest.approx(tokens / busiest)
        assert projection["evaluation"]["physical_calls"] > 0
        if withheld:
            assert point["metrics"]["tokens_per_s"] is None
            assert point["metrics"]["slo_tokens_per_s"] is None
            assert "latency.slo_tokens_per_s" in projection["missing_bounds"]
            assert "transfers.0.encode.emit.kv_cache.wire.power_unverified_reasons" in projection["missing_bounds"]
        else:
            assert point["metrics"]["tokens_per_s"] == pytest.approx(tokens / busiest)
            assert "links.wire.endpoints.west.standby" in projection["missing_bounds"]
        assert "slo_tokens_per_s" not in projection["metrics"]
    assert len({projection["evaluation"]["id"] for projection in (first, equal, changed)}) == 3
    assert len({projection["evaluation"]["call_basis_id"] for projection in (first, equal, changed)}) == 1
    assert first["evaluation"]["rank_pricing"] == "captured"
    assert [projection["evaluation"]["rank_pricing"] for projection in (equal, changed)] == ["fresh", "fresh"]
    assert fresh_replays == [equal["evaluation"]["physical_calls"], changed["evaluation"]["physical_calls"]]
    assert equal["evaluation"]["equivalent_to"] == "optimistic"
    assert changed["evaluation"]["priced_values"] == estimate["realistic_high"]["values"]
    assert first["interval_s"] == pytest.approx(equal["interval_s"])
    assert changed["metrics"]["tokens_per_s"] < first["metrics"]["tokens_per_s"]
    assert changed["ledger"]["link_seconds"]["wire"] == pytest.approx(pipe_seconds + added_seconds)
    assert changed["ledger"]["transfers"][0]["tensor"] == "kv_cache"
    if withheld:
        assert first["energy_j"] is None and first["metrics"]["tokens_per_j"] is None
        assert "projection.energy" in first["missing_bounds"]
    else:
        assert first["energy_j"] == pytest.approx(
            sum(row["energy_j_per_batch"] for row in (*result["stages"], transfer)))
        assert first["metrics"]["tokens_per_j"] == pytest.approx(tokens / first["energy_j"])
    console = StringIO()
    print_estimate_range(estimate, file=console)
    assert "Nominal serving projections" in console.getvalue()
    expected_status = "qualified rate withheld" if withheld else "range rate emitted"
    json_estimate = json.loads(json.dumps(result))["estimate_range"]
    for label in labels:
        row = json_estimate[label]["nominal_projection"]
        name = label.replace("_", " ")
        rate = row["metrics"]["tokens_per_s"]
        assert (f"{name} ({expected_status})  {rate:.4g} tokens/s | "
                f"{row['tokens']:.4g} output tokens per {row['basis']} | "
                f"{row['interval_s'] * 1e3:.4g} ms per {row['basis']}") in console.getvalue()

    # Multiple tensors can share one direction and one wire in speculative serving.
    # Partial timing evidence keeps any remaining captured gaps in the same field.
    bounds = _missing_bounds({
        "results": {"feasible": None},
        "fixed_operation_time": {"kernel_handoff": {"status": "incomplete", "missing": ["producer"]}},
        "transfers": [{**transfer, "tensor": tensor, "missing_energy": {"source": [reason]},
                       "memory_completion": {"missing": [completion]}}
                      for tensor, reason, completion in (("proposal", "proposal energy", "proposal completion"),
                                                         ("logits", "logit energy", "logit completion"))],
        "latency": {"slo": {"ttft_s": .01}, "slo_status": "unverified for interpolated latency"},
        "simulation": {"joint_thermal": {"request_energy_unavailable_reason": "No periodic energy budget."}},
    }, {"omitted": {}}, {
        "fixed_operation_time": {"kernel_handoff": {"status": "incomplete", "missing": ["producer", "consumer"]}},
    }, ())
    assert bounds["fixed_operation_time.kernel_handoff"] == "producer; consumer (captured coverage)"
    assert bounds["transfers.0.encode.emit.proposal.wire.source.energy"] == "proposal energy"
    assert bounds["transfers.1.encode.emit.logits.wire.source.energy"] == "logit energy"
    assert bounds["transfers.0.encode.emit.proposal.wire.memory_completion"] == "proposal completion"
    assert bounds["transfers.1.encode.emit.logits.wire.memory_completion"] == "logit completion"
    assert bounds["latency.slo_tokens_per_s"] == "unverified for interpolated latency"
    assert bounds["simulation.joint_thermal.request_energy"] == "No periodic energy budget."


def test_projection_replaces_captured_gap_only_with_complete_handoff_evidence():
    captured = {"fixed_operation_time": {"kernel_handoff": {"status": "incomplete", "missing": ["producer"]}}}
    for status, missing, retained in (("conservative bound", [], False), ("charged", [], False),
                                      ("conservative bound", ["consumer"], True), ("disabled", [], True)):
        current = {"results": {"feasible": True},
                   "fixed_operation_time": {"kernel_handoff": {"status": status, "missing": missing}}}
        bounds = _missing_bounds(current, {"omitted": {}}, captured, ())
        assert ("fixed_operation_time.kernel_handoff" in bounds) is retained

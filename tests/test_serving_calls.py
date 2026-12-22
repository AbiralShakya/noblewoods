"""Causal query widths and cache updates at call boundaries."""

from dataclasses import replace
from math import fsum
import json
from pathlib import Path

import pytest
import yaml

from model_fixtures import full_workload
from thermal_boundary import assert_assumed_boundary
from vlsr.backends import hotspot
from vlsr.mappers.accelforge import accelforge_available
from vlsr.serving_thermal import REQUEST_ENERGY_GAP
from vlsr.cli import main
from vlsr.design import evaluate_config
from vlsr.ir import CallShape
from vlsr.run import ModelSource, make_scenario
from priced_inputs import priced

pytestmark = pytest.mark.usefixtures("board_test_transport", "compact_package_mesh", "hotspot_default")

# One package of the HBM reference with the scoped inputs it leaves unresolved (priced_inputs).
PRICED_HBM = priced({"extends": "fabric_hbm", "system": {"packages": 1, "between": None}})
# JESD238A leaves HBM array and PHY endpoint timing unspecified, so HBM designs withhold latency.
# Call-latency checks use the reference die's sourced SRAM tier instead.
SRAM_ONLY = {"extends": "fabric_hbm", "system": {"packages": 1, "between": None}, "tiers": [
    {"name": "hbm", "_delete": True},
    {"name": "sram", "auto_classes": ["activation", "kv_cache", "recurrent_state", "weight", "embedding_table"]}]}


@pytest.fixture
def model(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 1, "intermediate_size": 64, "vocab_size": 64, "max_position_embeddings": 8,
        "torch_dtype": "bfloat16", "tie_word_embeddings": False,
    }))
    return model


def test_cached_chunks_conserve_positions_attention_pairs_and_cache_writes(model):
    source = ModelSource(str(model))
    base = make_scenario("prefill", 1, 8)
    shapes = [CallShape(0, 4, False), CallShape(4, 4, True), CallShape(0, 8, True)]
    first, second, full = [
        source.workload(replace(base, call=shape, seq_len=shape.position_stop)) for shape in shapes
    ]

    def pair_count(workload):
        qk = next(op for op in workload.ops if op.name.endswith(".qk"))
        return qk.flops / (2 * 2 * 16)

    assert [pair_count(w) for w in (first, second, full)] == [10, 26, 36]
    qk = next(op for op in second.ops if op.name.endswith(".qk"))
    assert qk.m == 4 * 2
    assert any(op.name == "lm_head" for op in second.ops)
    assert not any(op.name == "lm_head" for op in first.ops)
    assert first.tensors()["lm_head"].bytes == second.tensors()["lm_head"].bytes

    def append(workload):
        access = next(a for op in workload.ops for a in op.accesses if a.tensor.cls == "kv_cache" and a.write_bytes)
        return access.write_bytes, access.tensor.bytes

    assert [append(w) for w in (first, second, full)] == [(256, 256), (256, 512), (512, 512)]
    common = {"hardware": "fabric_hbm", "workload": {"model": str(model), "phase": "prefill",
                                                      "call": {"cached_prefix": 4, "query_tokens": 4,
                                                               "emit_logits": True}}}
    result = evaluate_config(common)
    assert result["workload"]["call"]["position_stop"] == 8
    assert result["results"]["feasible"]
    probe = {**common, "workload": {**common["workload"], "phase": "decode",
                                   "call": {**common["workload"]["call"], "emit_logits": False}}}
    query_only = evaluate_config(probe)
    assert query_only["results"]["token_kind"] == "query"
    assert query_only["latency"]["ttft_s"] is None
    common["workload"]["call"]["query_tokens"] += 1
    with pytest.raises(ValueError, match=r"workload.call requests 9 tokens.*supports 8"):
        evaluate_config(common)
    common["workload"]["context"] = 8
    with pytest.raises(ValueError, match=r"workload.call conflicts with workload.context"):
        evaluate_config(common)


def test_fixed_tensor_names_do_not_select_static_pages_or_expert_shards(tmp_path, capsys):
    base = Path(__file__).resolve().parents[1] / "examples/design/causal_attention.json"
    source = tmp_path / "operators.json"
    cfg = tmp_path / "config.json"
    output = tmp_path / "result.json"
    cfg.write_text(json.dumps({"hardware": "fabric_hbm", "workload": {"model": str(source)}}))
    results = []
    for name in ("key", "key#pages=first", "key#expert=0"):
        table = json.loads(base.read_text())
        tensor = next(row for row in table["tensors"] if row["name"] == "key")
        tensor["name"] = name
        attention = table["ops"][0]
        next(entry for entry in attention["accesses"] if entry["tensor"] == "key")["tensor"] = name
        source.write_text(json.dumps(table))
        assert main(["design", str(cfg), "--json-out", str(output)]) == 0
        payload = json.loads(output.read_text())
        assert not payload["constraints"].get("kv_pages_by_tier")
        assert not payload["constraints"]["expert_layer_assignments_by_tier"]
        assert "Static KV pages" not in capsys.readouterr().out
        results.append(payload["results"])
    assert results[0] == results[1] == results[2]


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_routed_static_page_ledger_matches_console_per_pipeline_stage(model, tmp_path, capsys):
    model.write_text(json.dumps({**json.loads(model.read_text()), "hidden_size": 64,
                                "num_attention_heads": 4, "num_key_value_heads": 2,
                                "num_hidden_layers": 2, "max_position_embeddings": 128}))
    hardware = {"extends": "fabric_sram_mesh", "tiers": [{"name": "local", "classes": ["kv_cache"]}]}
    placement = [{"class": "kv_cache", "levels": ["local", "sram"],
                  "kv_pages": {"page_tokens": 2, "near_bytes": 128}}]
    workload = {"model": str(model), "phase": "decode", "context": 7,
                "parallelism": {"tp": 2, "pp": 2}, "batch": 1}
    cfg = tmp_path / "routed.json"
    output = tmp_path / "result.json"
    for config in (
        {"hardware": hardware, "placement": placement, "workload": workload},
        {"pools": {"accelerators": {"hardware": hardware, "placement": placement}},
         "stages": [{"name": "emit", "pool": "accelerators", "workload": workload}],
         "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "context_policy": "growing"}}},
    ):
        cfg.write_text(json.dumps(config))
        assert main(["design", str(cfg), "--json-out", str(output)]) == 0
        payload = json.loads(output.read_text())
        constraints = payload["constraints"] if "hardware" in config else payload["stages"][0]["constraints"]
        console = capsys.readouterr().out
        pipeline = constraints["stage_constraints"]
        assert len(pipeline) == 2
        for row in pipeline:
            assert f"pipeline stage {row['stage']}, ranks {json.dumps(row['ranks'])}" in console
            pages = row["constraints"]["kv_pages_by_tier"]
            assert pages["local"]["allocated_bytes"] == 128
            assert pages["local"]["write_bytes"] == 0 and pages["sram"]["write_bytes"] == 64
            for tier, usage in pages.items():
                assert (f"{tier}  {usage['allocated_bytes']:,.0f} allocated | "
                        f"{usage['read_bytes']:,.0f} read | {usage['write_bytes']:,.0f} written") in console


def test_routed_growth_reserves_a_common_kv_home_per_physical_stage(model, tmp_path, capsys):
    model.write_text(json.dumps({**json.loads(model.read_text()), "num_attention_heads": 4,
                                "num_key_value_heads": 2, "num_hidden_layers": 2, "max_position_embeddings": 129}))
    hardware = {"extends": "fabric_sram_mesh", "tiers": [
        {"name": "near", "technology": "sram", "attachment": "on_die", "host": "logic",
         "size": "4KiB", "regions": 1, "active_banks_per_region": 1,
         "classes": ["kv_cache"], "source": "Capacity boundary fixture."}]}
    hardware = priced(hardware, rails=False, transport=True)
    workload = {"model": str(model), "phase": "decode", "context": 128,
                "parallelism": {"pp": 2, "tp": 2}}
    flexible = [{"class": "kv_cache", "levels": ["near", "sram"]}]
    pinned = [{"class": "kv_cache", "level": "sram"}]
    # Each PP stage has one layer. Each TP rank holds one 8-wide KV head in BF16.
    bytes_per_position = 2 * (32 // 4) * (2 // 2) * 2
    near_bytes, peak_bytes = (length * bytes_per_position for length in (128, 129))

    def isolated(length, placement):
        result = evaluate_config({"hardware": hardware, "placement": placement,
                                  "workload": {**workload, "context": length}})
        return result["results"], [
            (row["ranks"], [(item["tier"], item["bytes"]) for item in row["placement"] if item["class"] == "kv_cache"])
            for row in result["constraints"]["stage_constraints"]
        ]

    assert [cache for _, cache in isolated(128, flexible)[1]] == [[("near", near_bytes)]] * 2
    assert [cache for _, cache in isolated(129, flexible)[1]] == [[("sram", peak_bytes)]] * 2
    at_128, ranks = isolated(128, pinned)
    at_129, _ = isolated(129, pinned)
    pool = {"hardware": hardware, "placement": flexible}
    cfg = {"pools": {"compute": pool}, "stages": [{"name": "emit", "pool": "compute", "workload": workload}],
           "schedule": {"policy": "pipeline", "requests": {"context_policy": "growing", "decode_tokens": 2,
                                                          "validate_context_sum": True}}}
    result = evaluate_config(cfg)
    row, = result["stages"]
    assert row["service_seconds_per_request"] == pytest.approx(
        at_128["step_time_s"] + at_129["step_time_s"], rel=1e-10, abs=0)
    assert row["energy_j_per_request"] == pytest.approx(
        at_128["system_energy_j"] + at_129["system_energy_j"], rel=1e-10, abs=0)
    physical = row["constraints"]["stage_constraints"]
    assert [row["ranks"] for row in physical] == [coords for coords, _ in ranks]
    assert all(any(item["tier"] == "sram" and item["bytes"] == peak_bytes
                   for item in row["placement"] if item["class"] == "kv_cache") for row in physical)

    cfg["stages"][0]["workload"] = {key: value for key, value in workload.items() if key != "context"}
    cfg["schedule"]["requests"] = {"mix": [{"prompt_tokens": length, "output_tokens": 1} for length in (128, 129)]}
    mixed = evaluate_config(cfg, detail=True)
    for cohort in mixed["detail"]["cohorts"]:
        for stage in cohort["stages"]["emit"]["constraints"]["stage_constraints"]:
            assert all(item["tier"] == "sram" for item in stage["placement"] if item["class"] == "kv_cache")

    pool["placement"] = [{"class": "kv_cache", "level": "near"}]
    cfg["stages"][0]["workload"] = workload
    cfg["schedule"]["requests"] = {"context_policy": "growing", "decode_tokens": 2, "validate_context_sum": True}
    path = tmp_path / "capacity.json"
    path.write_text(json.dumps(cfg))
    assert main(["design", str(path)]) == 2
    error = capsys.readouterr().err
    assert "schedule.requests.context_policy" in error and "near" in error and "Traceback" not in error


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize(("end", "paged"), [(262_144, True), (2_097_152, True), (2_097_152, False)])
def test_online_decode_detail_covers_every_key_and_state_slot(model, end, paged):
    model.write_text(json.dumps({**json.loads(model.read_text()), "max_position_embeddings": end}))
    placement = ({"levels": ["sram", "hbm"], "kv_pages": {"page_tokens": 4, "near_bytes": 2048}} if paged else
                 {"level": "hbm"})
    result = evaluate_config({
        "hardware": "fabric_hbm",
        "workload": {"model": str(model), "phase": "decode", "context": end},
        "placement": [{"class": "kv_cache", **placement}],
    }, detail=True)
    attention = next(row for row in result["report"]["ops"] if row["name"] == "L0.attention")
    plan, = attention["tile_plans"].values()
    block, = plan["attention_schedule"]["blocks"]
    runs = block["online_key_runs"]
    if end > 262_144:
        assert len(runs) < block["key_tiles"]
    else:
        assert not runs
        runs = [{"first_tile": tile, "repetitions": 1, "state_slot_period": 2} for tile in block["online_tiles"]]
    cursor = tiles = 0
    for run in runs:
        tile = run["first_tile"]
        assert tile["key_start"] == cursor
        assert tile["continues"] == bool(cursor)
        assert tile["state_slot"] == tiles % 2
        assert tile["previous_slot"] == ((tiles - 1) % 2 if tiles else None)
        assert run["state_slot_period"] == 2
        if paged and cursor == 0:
            assert tile["key_stop"] == 32
        if paged and "cache_tensor" in run:
            assert run["cache_tensor"].endswith("first" if cursor == 0 else "remaining")
        cursor += run["repetitions"] * (tile["key_stop"] - tile["key_start"])
        assert tile["finishes"] == (cursor == end)
        tiles += run["repetitions"]
    assert cursor == end
    assert tiles == block["key_tiles"]
    assert plan["grid"]["key"] == tiles


def test_traffic_examples_use_and_document_the_shared_interface():
    root = Path(__file__).resolve().parents[1]
    directory = root / "examples/serving"
    example = (directory / "README.md").read_text()
    preset = yaml.safe_load((root / "vlsr/presets/hw/fabric_hbm.yaml").read_text())
    hbm = next(tier for tier in preset["tiers"] if tier["name"] == "hbm")
    for name in ("request_distribution", "mixed_traffic", "long_context_128k", "long_context_1m"):
        config = yaml.safe_load((directory / f"{name}.yaml").read_text())
        pool, = config["pools"].values()
        assert pool["hardware"] == {"extends": "fabric_hbm"}
    assert "memory interface comes from the shared catalog" in example
    for field in (f'memory.{hbm["technology"]}', f'attachments.{hbm["attachment"]}',
                  f'attachments.{preset["system"]["between"]["attachment"]}', "ethernet.40GBASE-KR4",
                  "DRAM timing", "SRAM derivation", "controller routes", "Installed cost", "hardware measurement"):
        assert field in example


@pytest.mark.parametrize("name, end", [("long_context_128k", 131072), ("long_context_1m", 1048576)])
def test_long_context_receipts_scope_the_cached_decode_examples(name, end):
    directory = Path(__file__).resolve().parents[1] / "examples/serving"
    content = (directory / "README.md").read_text()
    graph = yaml.safe_load((directory / f"{name}.yaml").read_text())
    stage, = graph["stages"]
    request = graph["schedule"]["requests"]
    assert stage["workload"]["phase"] == "decode"
    assert request == {"decode_tokens": 2, "context_policy": "growing"}
    assert stage["workload"]["context"] + request["decode_tokens"] - 1 == end
    assert "profiles starting with a cached prefix" in content
    assert "chunk from the empty cache through terminal sampling" in content


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_static_pages_charge_only_touched_ranges_and_round_residency(model):
    placement = [{"class": "kv_cache", "levels": ["sram", "hbm"],
                  "kv_pages": {"page_tokens": 2, "near_bytes": 256}}]
    config = {"hardware": "fabric_hbm",
              "workload": {"model": str(model), "phase": "decode", "batch": 2, "context": 7},
              "placement": placement}
    result = evaluate_config(config)
    pages = result["constraints"]["kv_pages_by_tier"]
    assert [pages[tier]["allocated_bytes"] for tier in ("sram", "hbm")] == [512, 512]
    assert [pages[tier]["write_bytes"] for tier in ("sram", "hbm")] == [0, 128]
    assert pages["sram"]["read_bytes"] >= 512
    assert pages["sram"]["read_bytes"] / pages["hbm"]["read_bytes"] == pytest.approx(4 / 3)
    config["workload"] = {"model": str(model), "phase": "prefill",
                          "call": {"cached_prefix": 3, "query_tokens": 4, "emit_logits": False}}
    result = evaluate_config(config)
    pages = result["constraints"]["kv_pages_by_tier"]
    assert pages["sram"]["write_bytes"] == 64
    assert pages["hbm"]["write_bytes"] == 3 * 64
    placement[0]["kv_pages"]["near_bytes"] = 200
    with pytest.raises(ValueError, match=r"placement.kv_pages.near_bytes.*aligned to 128"):
        evaluate_config(config)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_growing_context_sums_exact_decode_service_and_preserves_latency_milestone(model):
    options = {"estimate_range": False}
    config = {"pools": {"compute": {"hardware": SRAM_ONLY}},
              "options": options,
              "stages": [{"name": "token", "pool": "compute", "workload": {"model": str(model), "context": 6}}],
              "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "context_policy": "growing",
                                                              "validate_context_sum": True},
                           "slo": {"ttft_s": 1, "tpot_s": 1}}}
    result = evaluate_config(config)
    exact = [
        evaluate_config({"hardware": SRAM_ONLY, "options": options, "workload": {"model": str(model), "context": context}})
        for context in (6, 7, 8)]
    times = [row["results"]["step_time_s"] for row in exact]
    energies = [row["results"]["j_per_token"] for row in exact]
    trajectory = result["schedule"]["decode_trajectory"]
    assert trajectory["method"] == "exact" and trajectory["profile_count"] == 3
    assert all(row["results"]["feasible"] is True for row in exact)
    thermal = result["thermal"]
    assert thermal["status"] == "within modeled junction limit", thermal
    assert result["results"]["feasible"] is True
    assert result["results"]["tokens_per_s"] == pytest.approx(3 / fsum(times), rel=1e-10, abs=0)
    for index, call in enumerate(thermal["calls"]):
        assert call["context"] == 6 + index
        assert call["start_s"] == pytest.approx(fsum(times[:index]), rel=1e-10, abs=0)
        assert call["end_s"] == pytest.approx(fsum(times[:index + 1]), rel=1e-10, abs=0)
    assert len(thermal["calls"]) == 3
    request = trajectory["exact_sum_validation"]["request"]
    assert "isolated" in request["energy_basis"]
    assert request["exact_energy_j"] == pytest.approx(fsum(energies), rel=1e-10, abs=0)
    assert result["stages"][0]["isolated_profile_energy_j_per_request"] == pytest.approx(
        fsum(energies), rel=1e-10, abs=0)
    # The repeated request prices leakage once, at the steady response to its time-averaged heat map.
    cycle = thermal["request_energy"]
    assert "request_energy_unavailable_reason" not in thermal
    assert cycle["classification"] == "estimate" and "time-averaged power map" in cycle["basis"]
    assert cycle["isolated_energy_j"] == pytest.approx(fsum(energies), rel=1e-10, abs=0)
    assert cycle["energy_j_per_request"] == pytest.approx(
        cycle["isolated_energy_j"] + cycle["leakage_change_j"], rel=1e-12)
    assert cycle["isolated_placed_heat_j"] <= cycle["isolated_energy_j"] * (1 + 1e-12)
    assert cycle["resolved_isolated_heat_j"] == pytest.approx(cycle["isolated_placed_heat_j"], rel=1e-6)
    # The three calls differ by one context token, so the mean map changes leakage only slightly.
    assert abs(cycle["leakage_change_j"]) < 1e-3 * cycle["isolated_energy_j"]
    assert cycle["energy_j_per_request"] <= cycle["upper_bound_j"]
    stage = result["stages"][0]
    assert stage["energy_j_per_request"] == cycle["energy_j_per_request"]
    assert stage["energy_basis"] == cycle["basis"]
    assert stage["energy_j_per_request_upper_bound"] == cycle["upper_bound_j"]
    assert result["results"]["energy_j_per_request"] == pytest.approx(cycle["energy_j_per_request"], rel=1e-12)
    assert result["results"]["tokens_per_j"] == pytest.approx(3 / cycle["energy_j_per_request"], rel=1e-12)
    assert not result["results"].get("metric_coverage", {}).get("request_energy")
    assert result["results"]["metrics_scope"] == "joint thermal throughput with estimated repeated-request energy"
    assert result["latency"]["ttft_s"] == pytest.approx(times[0], rel=1e-10, abs=0)
    assert result["latency"]["tpot_s"] == pytest.approx(fsum(times[1:]) / 2, rel=1e-10, abs=0)
    assert result["latency"]["slo_eligible"] is True
    assert result["latency"]["slo_tokens_per_s"] == result["results"]["tokens_per_s"]
    assert result["latency"]["slo_tokens_per_j"] == result["results"]["tokens_per_j"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("separate", [False, True])
def test_chunked_serving_reports_terminal_prefill_then_remaining_intervals(model, separate):
    pools = {"front": {"hardware": SRAM_ONLY}}
    generation = "front"
    if separate:
        generation = "back"
        pools[generation] = {"hardware": SRAM_ONLY}
    workload = {"model": str(model), "batch": 1}
    config = {
        "pools": pools,
        "options": {"exclude_terms": ["thermal"]},
        "stages": [{"name": "load", "pool": "front", "workload": {**workload, "phase": "prefill"}},
                   {"name": "step", "pool": generation, "workload": workload}],
        "schedule": {"policy": "pipeline",
                     "requests": {"mix": [{"prompt_tokens": 4, "output_tokens": 3}],
                                  "prompt_chunk_tokens": 2, "context_policy": "growing"},
                     "simulation": {"duration_s": 0.02, "arrival_rates_rps": [100],
                                    "arrival_process": "regular", "priority": "decode_first"},
                     "slo": {"ttft_s": 0.1, "tpot_s": 0.1}},
    }
    if separate:
        config["links"] = {"bus": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 45}}
        config["transfers"] = [{"from": "load", "to": "step", "tensor": "kv_cache", "link": "bus", "overlap": True}]
    result = evaluate_config(config)
    load, decode = result["stages"]
    assert [call["emit_logits"] for call in load["prompt_chunks"]] == [False, True]
    assert [call["cached_prefix"] for call in load["prompt_chunks"]] == [0, 2]
    assert result["latency"]["ttft_s"] == load["service_seconds_per_request"]
    assert result["latency"]["tpot_s"] == pytest.approx(
        (decode["service_seconds_per_request"] + sum(row["seconds_per_request"] for row in result["transfers"])) / 2)
    assert decode["latency"]["tpot_contribution_s"] == pytest.approx(decode["service_seconds_per_request"] / 2)
    assert result["latency"]["tpot_s"] == pytest.approx(sum(
        row["latency"]["tpot_contribution_s"] or 0 for row in (*result["stages"], *result["transfers"])))
    assert result["latency"]["first_output_milestone"] == "terminal prefill sampling"
    # Repeated prefill, decode and idle heat is not solved jointly, so the scheduler result is
    # published under the stated JESD51 package boundary instead of being withheld.
    assert_assumed_boundary(result["thermal"], [stage["constraints"].get("thermal") for stage in result["stages"]])
    assert_assumed_boundary(result["simulation"]["joint_thermal"], [
        stage["constraints"].get("thermal") for stage in result["stages"] if stage["calls_per_request"]])
    assert result["results"]["feasible"] is True
    assert result["results"]["metrics_scope"] == "assumed package boundary"
    candidate = result["simulation"]["best"]
    assert candidate in result["simulation"]["candidates"]
    assert candidate["slo_attainment"] == 1
    assert candidate["slo_output_tokens_per_s"] == candidate["output_tokens_per_s"] > 0
    assert candidate["completed_requests"] == 2
    assert candidate["output_emissions_by_stage"]["load"] == 2
    assert candidate["output_emissions_by_stage"]["step"] == 4
    assert sum(candidate["output_emissions_by_stage"].values()) == candidate["emitted_output_tokens"]
    assert max(candidate["resource_utilization"].values()) <= 1
    if separate:
        assert result["transfers"][0]["bytes_per_call"] == 4 * 64
        assert candidate["batch_calls_by_stage"]["link:bus:write"] == 2
    else:
        assert result["transfers"] == []


def test_sampled_decode_reports_observed_sum_errors_and_unverified_coverage():
    from vlsr.serving_context import decode_trajectory

    def price(position):
        return float(2 + position * position), float(5 + position)

    result = decode_trajectory(201, price)
    assert result.evidence["method"] == "piecewise linear estimate"
    assert result.evidence["profile_count"] <= 24
    assert result.evidence["feasibility_status"] == "unverified between profiles"
    assert result.total()[0] > sum(price(position)[0] for position in range(201))
    for check in result.evidence["validation"]:
        assert check["signed_seconds_error"] > 0
        assert check["signed_energy_error_j"] == pytest.approx(0)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_dense_pages_require_explicit_exact_service_when_estimate_cannot_split(model):
    from vlsr.serving_context import decode_trajectory

    model.write_text(json.dumps({**json.loads(model.read_text()), "max_position_embeddings": 300}))
    placement = [{"class": "kv_cache", "levels": ["sram", "hbm"],
                  "kv_pages": {"page_tokens": 1, "near_bytes": 32 * 64}}]
    config = {"pools": {"compute": {"hardware": "fabric_hbm", "placement": placement}},
              "stages": [{"name": "emit", "pool": "compute", "workload": {"model": str(model), "phase": "decode"}}],
              "schedule": {"policy": "pipeline", "requests": {"mix": [{"prompt_tokens": 20, "output_tokens": 257}],
                                                              "context_policy": "growing"},
                           "slo": {"ttft_s": 1, "tpot_s": 1}}}
    with pytest.raises(ValueError, match=r"schedule.requests.context_policy.*257 profiles.*validate_context_sum"):
        evaluate_config(config)

    exact = decode_trajectory(65, lambda i: (i**2, 1.0), transitions=range(1, 65), validate_sum=True)
    assert exact.evidence["method"] == "exact"
    assert exact.evidence["exact_sum_validation"]["profile_count"] == 65
    assert exact.total() == (sum(i**2 for i in range(65)), 65)


def test_observed_mapper_changes_keep_the_long_decode_profile_budget():
    from vlsr.serving_context import decode_trajectory

    measured = set()

    def price(index):
        measured.add(index)
        return float(index + 1), 1.0

    result = decode_trajectory(100_000, price, regime=lambda index: index)
    assert len(measured) == result.evidence["evaluated_contexts"] <= 48
    assert result.evidence["unresolved_regime_intervals"]
    assert result.evidence["feasibility_status"] == "unverified between profiles"


def test_exhaustive_validation_counts_estimator_and_total_contexts(model, tmp_path, capsys):
    model.write_text(json.dumps({**json.loads(model.read_text()), "max_position_embeddings": 80}))
    config = {"pools": {"compute": {"hardware": "fabric_hbm"}},
              "options": {"exclude_terms": ["thermal"]},
              "stages": [{"name": "emit", "pool": "compute",
                          "workload": {"model": str(model), "phase": "decode", "context": 37}}],
              "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 31, "context_policy": "growing",
                                                               "validate_context_sum": True},
                           "slo": {"ttft_s": 1, "tpot_s": 1}}}
    path, output = tmp_path / "graph.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path), "--json-out", str(output)]) == 0
    point = json.loads(output.read_text())
    evidence = point["schedule"]["decode_trajectory"]
    assert evidence["fit_profiles"] < evidence["profile_count"] < evidence["evaluated_contexts"] == 31
    assert evidence["exact_sum_validation"]["profile_count"] == 31
    assert f'{evidence["profile_count"]} estimator contexts, 31 total evaluated contexts' in capsys.readouterr().out
    assert point["latency"]["slo_status"] == "unverified for interpolated latency"


def test_striped_capacity_steps_partition_a_decode_trajectory(model):
    from vlsr.evaluate import _allocation_extent
    from vlsr.serving_context import DecodeShape, context_transitions, decode_trajectory

    prompt, count, stripe = 2, 35, 256
    shape = DecodeShape(((prompt, count),))
    config = json.loads(model.read_text())
    model.write_text(json.dumps({**config, "max_position_embeddings": shape.peak}))
    workload = ModelSource(str(model)).workload(make_scenario("decode", 1, shape.peak))
    kv = next(tensor for tensor in workload.tensors().values() if tensor.cls == "kv_cache")
    assert kv.bytes == shape.peak * 64
    allocation = [_allocation_extent(64 * shape.context(index), stripe) for index in range(count)]
    boundaries = context_transitions(shape, count, workload, (), stripe)
    assert not boundaries.live_steps
    transitions = boundaries.rounded_steps
    assert transitions == {index for index in range(1, count) if allocation[index] != allocation[index - 1]}
    trajectory = decode_trajectory(count, lambda i: (allocation[i], allocation[i]), transitions=transitions)
    assert trajectory.total() == (sum(allocation), sum(allocation))
    assert all(not any(left < step <= right for step in transitions) for left, right in trajectory.pieces)


def test_windowed_stripe_uses_bytes_per_live_position(model):
    from vlsr.serving_context import DecodeShape, context_transitions

    shape = DecodeShape(((2, 35),))
    model.write_text(json.dumps({**json.loads(model.read_text()), "model_type": "mistral",
                                "sliding_window": 11, "max_position_embeddings": shape.peak}))
    workload = ModelSource(str(model)).workload(make_scenario("decode", 1, shape.peak))
    boundaries = context_transitions(shape, 35, workload, (), stripe=256)
    assert boundaries.rounded_steps == {5 - 2, 9 - 2}
    assert boundaries.live_steps == {12 - 2}


def test_routed_transport_power_checks_receiving_rank(model):
    model.write_text(json.dumps({**json.loads(model.read_text()), "num_hidden_layers": 2, "max_position_embeddings": 20}))
    hardware = priced({"extends": "fabric_sram_mesh", "power_limit_w": 160, "clock_domains": {"mode": "shared"}},
                      rails=False, transport=True)
    config = {"pools": {"compute": {"hardware": hardware}},
              "stages": [{"name": "emit", "pool": "compute", "workload": {
                  "model": str(model), "phase": "decode", "context": 8,
                  "pipeline": {"schedule": "forward"},
                  "parallelism": {"pp": 2, "tp": 2}}}],
              "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}},
              "options": {"exclude_terms": ["thermal"]}}
    nominal = evaluate_config(config)
    constraints = nominal["stages"][0]["constraints"]
    source, receiver = (stage["rank_ids"][0] for stage in constraints["stage_constraints"])
    rank_power = constraints["rank_power"]
    assert rank_power[receiver]["network_energy_upper_j"] > rank_power[source]["network_energy_upper_j"] > 0
    low, high = (rank_power[r]["board_power_upper_w"] for r in (source, receiver))
    assert low < high
    cap = (low + high) / 2
    # A step-scoped cap is checked against each rank's pipeline bound and paces the interval. Only the
    # receiving rank, which also pays for the transfer, exceeds this cap, so it alone sets the pace.
    hardware.update(power_limit_w=cap, power_limit_scope="step")
    point = evaluate_config(config)
    paced = point["stages"][0]["constraints"]["rank_power"]
    assert point["results"]["feasible"] is True
    assert point["results"]["tokens_per_s"] < nominal["results"]["tokens_per_s"]
    assert paced[receiver]["board_power_upper_w"] == pytest.approx(cap, rel=1e-9)
    assert paced[source]["board_power_upper_w"] < cap
    # A kernel-scoped cap applies to every kernel. The shared clock is lowered until each kernel meets it,
    # so every rank's pipeline bound also meets it.
    hardware.update(power_limit_scope="kernel")
    point = evaluate_config(config)
    clocked = point["stages"][0]["constraints"]
    assert point["results"]["feasible"] is True
    assert point["results"]["tokens_per_s"] < nominal["results"]["tokens_per_s"]
    assert all(row["board_power_upper_w"] <= cap for row in clocked["rank_power"].values())
    assert any(f"exceeds the {cap:g} W limit: compute clock" in warning
               for stage in clocked["stage_constraints"] for warning in stage["constraints"]["warnings"])


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_growing_decode_brackets_every_known_page_transition(model, full_workload):
    prompt, count, page = 4, 65 if full_workload else 35, 8
    model.write_text(json.dumps({**json.loads(model.read_text()), "max_position_embeddings": prompt + count}))
    config = {"pools": {"compute": {"hardware": "fabric_hbm", "placement": [
                  {"class": "kv_cache", "levels": ["sram", "hbm"],
                   "kv_pages": {"page_tokens": page, "near_bytes": 0}}]}},
              "options": {"exclude_terms": ["thermal"]},
              "stages": [{"name": "emit", "pool": "compute", "workload": {
                  "model": str(model), "phase": "decode", "context": prompt}}],
              "schedule": {"policy": "pipeline", "requests": {"decode_tokens": count, "context_policy": "growing"}}}
    evidence = evaluate_config(config)["schedule"]["decode_trajectory"]
    pages = [(prompt + i + page - 1) // page for i in range(count)]
    changes = [i for i in range(1, count) if pages[i] != pages[i - 1]]
    expected = [5, 13, 21, 29, 37, 45, 53, 61] if full_workload else [5, 13, 21, 29]
    assert evidence["transition_steps"] == changes == expected
    checks = [row for row in evidence["validation"] if row["scope"] == "interior check"]
    assert checks and evidence["profile_count"] <= 48
    for row in checks:
        lo, hi, check = row["piece_start"], row["piece_stop"], row["step_start"]
        assert lo < check < hi - 1
        assert len(set(pages[lo:hi])) == 1


def test_typed_prefill_preserves_all_logits(model, tmp_path, capsys):
    workload = {"model": str(model), "phase": "prefill", "build": {"prefill_logits": "all"}}
    config = {"hardware": SRAM_ONLY, "workload": {**workload, "context": 8}}
    legacy = evaluate_config(config, detail=True)
    path, output = tmp_path / "queries.json", tmp_path / "result.json"
    config["workload"] = {**workload, "call": {"cached_prefix": 0, "query_tokens": 8, "emit_logits": True}}
    path.write_text(json.dumps(config))
    assert main(["design", str(path), "--detail", "--json-out", str(output)]) == 0
    typed = json.loads(output.read_text())
    assert typed["workload"]["sampling"]["rows_per_rank"] == legacy["workload"]["sampling"]["rows_per_rank"] == 8
    assert typed["workload"]["call"]["scored_positions_per_sequence"] == 8
    assert legacy["workload"]["scored_positions_per_sequence"] == 8
    for result in (legacy, typed):
        head = next(op for op in result["report"]["ops"] if op["name"] == "lm_head")
        assert head["flops"] == 2 * 32 * 64 * 8
        assert result["results"]["token_kind"] == "query"
        assert result["latency"]["ttft_s"] is None
        assert result["latency"]["call_seconds"] == result["results"]["step_time_s"]
    assert typed["results"]["step_time_s"] == pytest.approx(legacy["results"]["step_time_s"])
    assert "8 scored positions/sequence" in capsys.readouterr().out


def test_serving_prefill_scores_supplied_queries_without_output_slo(model, tmp_path, capsys):
    workload = {"model": str(model), "phase": "prefill", "context": 8, "build": {"prefill_logits": "all"}}
    config = {"pools": {"box": {"hardware": SRAM_ONLY}},
              "stages": [{"name": "score", "pool": "box", "workload": workload}],
              "schedule": {"policy": "pipeline"}}
    path, output = tmp_path / "score.json", tmp_path / "score-output.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    point = json.loads(output.read_text())
    standalone = evaluate_config({"hardware": SRAM_ONLY, "workload": workload})
    stage, = point["stages"]
    assert point["results"]["token_kind"] == "query"
    assert point["results"]["tokens_per_batch"] == stage["sampling"]["rows_per_rank"] == 8
    assert point["results"]["tokens_per_s"] == pytest.approx(standalone["results"]["tokens_per_s"])
    assert point["latency"]["call_seconds"] == stage["seconds_per_call"]
    assert all(point["latency"][key] is None for key in ("ttft_s", "tpot_s", "slo_tokens_per_s", "slo_attainment"))
    assert point["schedule"]["expected_response_latency_s_per_arrival"] is None
    assert "query tokens" in console and "Call duration" in console and "Request latency" not in console
    assert "TTFT" not in console and "SLO-constrained" not in console

    config["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1}
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    assert "schedule.slo TTFT and TPOT require autoregressive output" in capsys.readouterr().err

    config["schedule"] = {"policy": "pipeline", "requests": {"prompt_chunk_tokens": 4, "decode_tokens": 2}}
    config["stages"].append({"name": "generate", "pool": "box", "workload": {
        "model": str(model), "phase": "decode", "context": 8}})
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    error = capsys.readouterr().err
    assert "stages.score.workload.build.prefill_logits: all" in error
    assert "schedule.requests.prompt_chunk_tokens" in error


@pytest.mark.parametrize("emit_logits", [False, True])
def test_supplied_queries_have_call_duration_without_output_slo(model, tmp_path, capsys, emit_logits):
    from vlsr.cli import main

    config = {"hardware": SRAM_ONLY, "workload": {"model": str(model), "phase": "decode",
              "call": {"cached_prefix": 3, "query_tokens": 4, "emit_logits": emit_logits}}}
    path, output = tmp_path / "query.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    result = json.loads(output.read_text())
    metrics, latency = result["results"], result["latency"]
    assert metrics["token_kind"] == "query"
    assert metrics["tokens_per_step_system"] == 4
    assert metrics["tokens_per_s"] == pytest.approx(4 / latency["call_seconds"])
    assert latency["call_seconds"] == metrics["step_time_s"]
    assert all(latency[key] is None for key in ("ttft_s", "tpot_s", "slo_tokens_per_s"))
    assert "Call duration" in console and "query tokens" in console and "TPOT" not in console
    config["slo"] = {"ttft_s": 1, "tpot_s": 1}
    path.write_text(json.dumps(config))
    assert main(["design", str(path)]) == 2
    error = capsys.readouterr().err
    assert "slo" in error and "workload.call.query_tokens" in error and "Traceback" not in error
    config["workload"]["call"].update(query_tokens=1, emit_logits=True)
    legacy = evaluate_config(config)
    assert legacy["results"]["token_kind"] == "output"
    assert legacy["latency"]["ttft_s"] == legacy["latency"]["tpot_s"] == legacy["results"]["step_time_s"]


def check_growing_pages(model, page_tokens, *, full_scale):
    cfg = json.loads(model.read_text())
    model.write_text(json.dumps({**cfg, "max_position_embeddings": 64}))
    placement = ([{"class": "kv_cache", "levels": ["sram", "hbm"],
                   "kv_pages": {"page_tokens": page_tokens, "near_bytes": 32 * 64}}] if page_tokens else
                 [{"class": "kv_cache", "level": "hbm"}])
    workload = {"model": str(model), "phase": "decode"}
    # A paged cache requires native fused attention.
    options = {"mapper": "accelforge" if page_tokens or full_scale else "analytic",
               "exclude_terms": ["thermal"], "estimate_range": False}
    # The approximate-fit tolerance belongs to the shared-clock control.
    # The exhaustive arm still reconciles every independent-clock call.
    hardware = (PRICED_HBM if page_tokens == 2 else {**PRICED_HBM, "clock_domains": {"mode": "shared"}})
    prompt, output = (20, 29) if page_tokens else (21, 35)
    if not full_scale:
        prompt, output = {None: (8, 27), 2: (30, 5), 16: (12, 27)}[page_tokens]
    result = evaluate_config({
        "pools": {"compute": {"hardware": hardware, "placement": placement}},
        "options": options,
        "stages": [{"name": "emit", "pool": "compute", "workload": {**workload, "context": prompt}}],
        "schedule": {"policy": "pipeline", "requests": {"context_policy": "growing", "decode_tokens": output,
                                                       "validate_context_sum": True},
                     "slo": {"ttft_s": 1, "tpot_s": 1}},
    })
    exact = [evaluate_config({"hardware": hardware, "placement": placement,
                             "workload": {**workload, "context": context}, "options": options})
             for context in range(prompt, prompt + output)]
    times = [point["results"]["step_time_s"] for point in exact]
    joules = [point["results"]["j_per_token"] for point in exact]
    trajectory = result["schedule"]["decode_trajectory"]
    evidence = trajectory["exact_sum_validation"]
    request = evidence["request"]
    stage, = result["stages"]
    isolated_j = stage["isolated_profile_energy_j_per_request"]
    assert evidence["profile_count"] == output
    assert "isolated" in request["energy_basis"]
    assert request["exact_seconds"] == pytest.approx(fsum(times), rel=1e-10, abs=0)
    assert request["exact_energy_j"] == pytest.approx(fsum(joules), rel=1e-10, abs=0)
    assert request["estimated_energy_j"] == isolated_j
    assert request["signed_seconds_error"] == pytest.approx(
        result["schedule"]["throughput_interval_s"] - fsum(times), abs=1e-15)
    assert request["signed_energy_error_j"] == pytest.approx(isolated_j - fsum(joules), abs=1e-15)
    # Isolated call prices reconcile the trajectory even when the repeated thermal cycle is unqualified.
    # The repeated cycle is published under the assumed package boundary: its service rate is the
    # solved trajectory, while installed request energy still needs leakage over that cycle.
    assert_assumed_boundary(result["thermal"], [stage["constraints"].get("thermal")])
    assert result["results"]["feasible"] is True
    assert result["results"]["metrics_scope"] == "assumed package boundary"
    assert stage["energy_j_per_request"] is None
    assert result["results"]["energy_j_per_request"] is None
    assert result["results"]["tokens_per_s"] == (
        result["results"]["tokens_per_request"] / result["schedule"]["throughput_interval_s"])
    assert result["results"]["tokens_per_j"] is None
    assert result["results"]["metric_coverage"]["request_energy"] == [REQUEST_ENERGY_GAP]
    if trajectory["method"] == "piecewise linear estimate":
        # Interpolated latency cannot decide the SLO, whatever the thermal boundary.
        assert result["latency"]["slo_status"] == "unverified for interpolated latency"
        assert result["latency"]["slo_eligible"] is None
        assert result["latency"]["slo_tokens_per_s"] is None
    else:
        # The exact trajectory decides the SLO. The HBM pages charge their labeled array and PHY
        # endpoint delay, so latency qualifies and the goodput is the solved trajectory rate.
        latency = result["latency"]
        assert latency["ttft_s"] <= 1 and latency["tpot_s"] <= 1
        assert latency["slo_eligible"] is True
        assert latency["slo_tokens_per_s"] == result["results"]["tokens_per_s"]
    # The assumed boundary keeps the request energy gap, so goodput per joule stays withheld.
    assert result["latency"]["slo_tokens_per_j"] is None
    end = 0
    for segment in evidence["segments"]:
        lo, hi = segment["step_start"], segment["step_stop"]
        assert lo == end
        if page_tokens:
            assert not lo < 33 - prompt < hi
        assert segment["exact_seconds"] == pytest.approx(fsum(times[lo:hi]), rel=1e-10, abs=0)
        assert segment["exact_energy_j"] == pytest.approx(fsum(joules[lo:hi]), rel=1e-10, abs=0)
        end = hi
    assert end == output
    if page_tokens:
        assert 33 - prompt in trajectory["transition_steps"]
        assert "hbm" not in exact[32 - prompt]["constraints"]["kv_pages_by_tier"]
        assert exact[33 - prompt]["constraints"]["kv_pages_by_tier"]["hbm"]["write_bytes"] == 64
    tolerance = 1e-10 if page_tokens == 2 else 1e-4
    assert result["schedule"]["throughput_interval_s"] == pytest.approx(fsum(times), rel=tolerance, abs=0)
    assert isolated_j == pytest.approx(fsum(joules), rel=tolerance, abs=0)
    if page_tokens != 2:
        assert trajectory["method"] == "piecewise linear estimate"
        assert trajectory["profile_count"] <= output
        for check in trajectory["validation"]:
            lo, hi = check["step_start"], check["step_stop"]
            assert check["exact_seconds"] == pytest.approx(fsum(times[lo:hi]), rel=1e-10)
            assert check["exact_energy_j"] == pytest.approx(fsum(joules[lo:hi]), rel=1e-10)
            if page_tokens and check["scope"] == "interior check":
                assert not check["piece_start"] < 33 - prompt < check["piece_stop"]
    else:
        assert trajectory["method"] == "exact"


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("page_tokens", [None, *(pytest.param(tokens, marks=pytest.mark.skipif(
    not accelforge_available(), reason="pinned AccelForge is unavailable")) for tokens in (2, 16))])
def test_growing_pages_reconcile_independent_exact_service_and_energy(model, page_tokens):
    check_growing_pages(model, page_tokens, full_scale=False)


def test_sliding_cache_requires_wrap_address_for_chunks_and_pages(model):
    import json

    attrs = json.loads(model.read_text())
    model.write_text(json.dumps({**attrs, "model_type": "mistral", "sliding_window": 4}))
    cfg = {"hardware": "fabric_hbm", "workload": {"model": str(model), "phase": "prefill",
                                                   "call": {"cached_prefix": 3, "query_tokens": 2,
                                                            "emit_logits": True}}}
    with pytest.raises(ValueError, match=r"workload.call.*sliding window.*ring-address"):
        evaluate_config(cfg)
    cfg["workload"] = {"model": str(model), "context": 5}
    cfg["placement"] = [{"class": "kv_cache", "levels": ["sram", "hbm"],
                         "kv_pages": {"page_tokens": 2, "near_bytes": 128}}]
    with pytest.raises(ValueError, match=r"placement.kv_pages.*full-causal"):
        evaluate_config(cfg)

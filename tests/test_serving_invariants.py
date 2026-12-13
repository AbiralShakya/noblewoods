"""End-to-end checks for named pool schedules and physical data transfer costs."""

import json
import math
from pathlib import Path

import pytest

from model_fixtures import integration_mapper

from noblewoods.design import evaluate_config
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.run import load_hw, save_workload


PRECISION = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}


@pytest.fixture
def model(tmp_path):
    config = {
        "model_type": "llama",
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "vocab_size": 1024,
        "max_position_embeddings": 128,
        "eos_token_id": 2,
        "torch_dtype": "bfloat16",
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    path = tmp_path / "transformer.json"
    path.write_text(json.dumps(config))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "</s>": 2}}}))
    return str(path)


def hardware(name="fabric_hbm", ranks=1):
    system = {"packages": ranks, "ranks_per_package": 1}
    if ranks == 1:
        system["between"] = None
    elif ranks == 2:
        system["between"] = {"links_per_rank": 1}
    return {"extends": name, "system": system}


def stage(model, name, pool, phase, tp=1):
    return {
        "name": name, "pool": pool,
        "workload": {"model": model, "phase": phase, "batch": 2, "context": 16,
                     "precision": PRECISION, "parallelism": {"tp": tp}},
    }


def link():
    return {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 20, "length_mm": 100}


@pytest.mark.parametrize("external_clock", [0.4, 0.5])
def test_serving_adapter_reports_priced_handoff_evidence_and_sensitivity(model, tmp_path, capsys, external_clock):
    from noblewoods.cli import main

    prefill = stage(model, "prepare", "west", "prefill")
    decode = stage(model, "generate", "east", "decode")
    for row in (prefill, decode):
        row["workload"]["batch"] = 1
    config = {
        "pools": {"west": {"hardware": hardware()}, "east": {"hardware": hardware("fabric_direct_dram")}},
        "stages": [prefill, decode],
        "links": {"pipe": {**link(), "transfer_clock_ghz": external_clock}},
        "transfers": [{"from": "prepare", "to": "generate", "tensor": "kv_cache", "link": "pipe", "overlap": True}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2, "prefill_fraction": 1.0}},
    }
    design, output = tmp_path / "serving.json", tmp_path / "result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    transfer, = json.loads(output.read_text())["transfers"]
    adapters = [transfer[f"{side}_adapter"] for side in ("source", "target")]
    model = transfer["adapter_clock_handoff"]
    handoffs = [{**handoff, **visit} for side, adapter in zip(("source", "target"), adapters, strict=True)
                for handoff, visit in zip(adapter["handoffs"], model["visits"][side], strict=True)]
    assert len(handoffs) == 4 and transfer["messages_per_call"] == 1
    seconds = switching = installed_idle = 0.0
    for row in handoffs:
        assert row["kind"] == "default_assumption" and row["source_class"] == "local_characterization"
        assert row["width_extrapolated"] and row["word_bytes"] > 8
        assert row["words"] == math.ceil(transfer["bytes_per_call"] / row["word_bytes"])
        periods = 1 / row["source_ghz"] + 1 / row["destination_ghz"]
        busy = math.ceil(row["words"] / row["parallel_words"]) * row["service_cycles_each_side"] * periods * 1e-9
        energy = row["words"] * row["send_pj"] * 1e-12
        assert row["seconds_per_call"] == pytest.approx(busy)
        assert row["dynamic_j_per_call"] == pytest.approx(energy, abs=0)
        assert f"{row['word_bytes']} B/word · extrapolated width" in console
        seconds += busy
        switching += energy
        installed_idle += row["leakage_w"] + row["idle_clock_w"]
    model_rows = {row["path"]: row for row in model["default_assumptions"]}
    time = transfer["seconds_per_call"]
    occupied = time - transfer["wire_completion_delay_s_per_request"] / transfer["calls_per_request"]
    energy = transfer["energy_j_per_request"] / transfer["calls_per_request"]
    for arm, change in (("lower", -0.5), ("upper", 0.5)):
        service = model_rows["adapter_clock_handoff.word_service"]["sensitivity"][arm]
        power = model_rows["adapter_clock_handoff.power"]["sensitivity"][arm]
        width = model_rows["adapter_clock_handoff.width_extrapolation"]["sensitivity"][arm]
        assert service["seconds_per_call_change_fraction"] == pytest.approx(change * seconds / time)
        assert f"transfer time {service['seconds_per_call_change_fraction']:+.2%}" in console
        assert service["energy_j_per_call_change_fraction"] == pytest.approx(
            change * seconds * sum(adapter["idle_w"] for adapter in adapters) / energy, abs=0)
        # Reconstructing occupancy by subtracting the wire delay can round differently.
        assert power["energy_j_per_call_change_fraction"] == pytest.approx(
            change * (switching + installed_idle * occupied) / energy, rel=1e-12, abs=0)
        assert power["installed_standby_w_change"] == pytest.approx(change * installed_idle, abs=0)
        assert width["seconds_per_call_change_fraction"] == service["seconds_per_call_change_fraction"]
        assert f"energy {power['energy_j_per_call_change_fraction']:+.2%}" in console
    assert "Pre-layout Nangate45 clock handoff estimate" in console
    assert "Adapter clock sensitivity" in console
    assert main(["design", str(design), "--inspect", "--json-out", str(output)]) == 0
    inspection = capsys.readouterr().out
    assert "extrapolated width" in inspection and "mapped cell-clock limit" in inspection
    inspected = json.loads(output.read_text())["links"]["pipe"]["endpoints"]
    assert adapters == [inspected["west"], inspected["east"]]
    installed = inspected["west"]["handoffs"]
    assert all(row["kind"] == "default_assumption" and row["width_extrapolated"] for row in installed)


def _width_one_handoff(model):
    stages = [stage(model, "prime", "north", "prefill", tp=2), stage(model, "step", "south", "decode", tp=2)]
    for row in stages:
        row["workload"].update(batch=1)
        row["workload"].pop("context")
        row["workload"].pop("precision")
    return {
        "pools": {name: {"hardware": hardware(ranks=2)} for name in ("north", "south")},
        "stages": stages,
        "links": {"wire": {"attachment": "scaleup_board", "length_mm": 100, "lanes": 1, "lane_gbps": 10}},
        "transfers": [{"from": "prime", "to": "step", "tensor": "kv_cache", "link": "wire", "overlap": False}],
        "schedule": {
            "policy": "pipeline", "requests": {"context_policy": "growing"},
            "slo": {"ttft_s": 1, "tpot_s": 1},
            "simulation": {"duration_s": 0.005, "arrival_rates_rps": [2000],
                           "arrival_process": "regular", "max_batch_size": 1},
        },
    }


@pytest.mark.parametrize("include_decode", [False, True])
def test_terminal_prefill_reserves_only_reachable_kv(model, include_decode):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "vocab_size": 128}))
    cfg = _width_one_handoff(model)
    cfg["pools"]["south"]["hardware"]["tiers"] = [
        {"name": "sram", "size": "4KiB", "regions": 1, "active_banks_per_region": 1}]
    cfg["pools"]["south"]["placement"] = [{"class": "kv_cache", "level": "sram"}]
    mix = [{"name": "terminal", "prompt_tokens": 40, "output_tokens": 1}]
    if include_decode:
        mix.append({"name": "continued", "prompt_tokens": 4, "output_tokens": 2})
    cfg["schedule"]["requests"].update(mix=mix, prompt_chunk_tokens=16)
    result = evaluate_config(cfg, detail=True)
    assert result["results"]["feasible"]
    assert result["results"]["token_kind"] == "output"
    assert result["results"]["tokens_per_request"] == (1.5 if include_decode else 1)
    rows = {row["name"]: row for row in result["stages"]}
    assert set(rows) == ({"prime", "step"} if include_decode else {"prime"})
    cohorts = result["schedule"]["request_distribution"]["cohorts"]
    terminal = next(row for row in cohorts if "terminal" in row["counts"])
    assert terminal["decode_calls"] == 0 and terminal["peak_decode_context"] is None
    assert terminal["link_seconds"] == {}
    assert "south" not in terminal["pool_seconds"]
    if include_decode:
        assert rows["step"]["representative_cohort"] == {"continued": 1}
        assert rows["step"]["calls_per_request"] == 0.5
        assert result["transfers"][0]["calls_per_request"] == 0.5
        assert result["schedule"]["shared_pool_capacity"]["south"]["sram"]["persistent_bytes"] == 640
    else:
        assert result["transfers"] == []
        assert "south" not in result["schedule"]["shared_pool_capacity"]
    candidate, = result["simulation"]["candidates"]
    assert ("pool:south" in candidate["peak_resident_requests_per_replica"]) == include_decode
    assert candidate["censored_requests"] == 0


def test_transfer_stage_identity_is_independent_of_user_stage_names(model):
    cfg = _width_one_handoff(model)
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 8, "output_tokens": 2}], prompt_chunk_tokens=4)
    ordinary = evaluate_config(cfg)
    collision = "link:wire:read"
    cfg["stages"][0]["name"] = cfg["transfers"][0]["from"] = collision
    renamed = evaluate_config(cfg)
    assert ordinary["results"] == renamed["results"]
    assert ordinary["latency"] == renamed["latency"]
    first, = ordinary["simulation"]["candidates"]
    second, = renamed["simulation"]["candidates"]
    for field in ("batch_width_counts_by_stage", "batch_calls_by_stage",
                  "output_emissions_by_stage", "inactive_positions_by_stage"):
        assert second[field].pop(f"{collision} (transfer)") == first[field].pop(collision)
        assert second[field].pop(collision) == first[field].pop("prime")
    assert first == second


def test_chunked_cohort_hands_off_only_continuing_prefixes(model):
    cfg = _width_one_handoff(model)
    for row in cfg["stages"]:
        row["workload"].pop("batch")
    cfg["schedule"].pop("simulation")
    cfg["schedule"]["requests"].update(
        mix=[{"name": "terminal", "prompt_tokens": 40, "output_tokens": 1},
             {"name": "continued", "prompt_tokens": 4, "output_tokens": 2}],
        batches=[{"width": 2, "counts": {"terminal": 1, "continued": 1}}],
        prompt_chunk_tokens=16,
    )
    result = evaluate_config(cfg)
    cohort, = result["schedule"]["request_distribution"]["cohorts"]
    assert cohort["padded_prompt_tokens"] == 40
    assert cohort["peak_decode_context"] == 5
    assert cohort["decode_calls"] == 1
    assert cohort["padded_decode_positions"] == cohort["active_decode_positions"] == 1
    handoff, = result["transfers"]
    assert handoff["bytes_per_call"] == 4 * 2 * 2 * 16 * 2 * 2  # positions, layers, heads, width, K/V, BF16
    distribution = result["schedule"]["request_distribution"]
    demand = distribution["busy_seconds_per_batch_by_class"]
    wire = handoff["bytes_per_call"] / handoff["bandwidth_bytes_per_s"]
    assert demand["link wire"] == pytest.approx({"continued": wire, "terminal": 0})
    assert distribution["busy_fraction_by_class"]["link wire"] == {"continued": 1, "terminal": 0}
    assert demand["pool south"]["terminal"] == 0
    decode = result["stages"][1]["service_seconds_per_batch"]
    assert distribution["padding_busy_seconds_per_batch"]["pool south"] == pytest.approx(decode / 2)
    assert demand["pool south"]["continued"] == pytest.approx(
        decode / 2 + handoff["target_copy_s_per_batch"] + wire)
    for kind in ("pool", "link"):
        for name, seconds in result["schedule"][f"{kind}_seconds_per_batch"].items():
            resource = f"{kind} {name}"
            assert sum(demand[resource].values()) + distribution["padding_busy_seconds_per_batch"].get(
                resource, 0) == pytest.approx(seconds, rel=1e-12)

    # Multiple continuing classes share the coalesced legs by payload, not by head count.
    cfg["schedule"]["requests"]["mix"][0] = {"name": "terminal", "prompt_tokens": 16, "output_tokens": 3}
    changed = evaluate_config(cfg)["schedule"]["request_distribution"]
    assert changed["busy_fraction_by_class"]["link wire"] == pytest.approx({"continued": 0.2, "terminal": 0.8})

    # A divided cohort needs an explicit uniform placement of its continuing rows.
    for row in cfg["stages"]:
        row["workload"]["parallelism"] = {"dp": 2}
    with pytest.raises(ValueError, match=r"schedule.requests.batches.*parallelism.dp"):
        evaluate_config(cfg)


@pytest.mark.parametrize("overlap", [True, False])
def test_public_saturation_matches_width_one_kv_admission(model, tmp_path, capsys, overlap, integration_mapper):
    from noblewoods.cli import main

    cfg = _width_one_handoff(model)
    cfg["options"] = {"mapper": integration_mapper}
    cfg["links"]["wire"]["lane_gbps"] = 0.25
    cfg["transfers"][0]["overlap"] = overlap
    cfg["schedule"]["requests"]["mix"] = [{"prompt_tokens": 8, "output_tokens": 1}]
    path, output = tmp_path / "schedule.json", tmp_path / "result.json"
    rates = []
    for policy, duration, warmup in (("pipeline", 0.02, 0.005), ("sequential", 0.04, 0.015)):
        cfg["schedule"]["policy"] = policy
        cfg["schedule"]["simulation"].update(arrival_rates_rps=[50_000], duration_s=duration, warmup_s=warmup)
        path.write_text(json.dumps(cfg))
        assert main(["design", str(path), "--json-out", str(output)]) == 0
        result = json.loads(output.read_text())
        console = capsys.readouterr().out
        prefill, decode = [row["service_seconds_per_request"] for row in result["stages"]]
        transfer, = result["transfers"]
        wire = 8 * 2 * 2 * 16 * 2 * 2 / (0.25e9 / 8)  # positions, layers, heads, width, K/V, BF16
        assert transfer["link_seconds_per_request"] == pytest.approx(wire, rel=1e-12, abs=0)
        handoff = transfer["source_copy_s_per_request"] + wire + transfer["latency_s"] + transfer["target_copy_s_per_request"]
        assert transfer["seconds_per_request"] == pytest.approx(handoff, rel=1e-12, abs=0)
        # The first slot pair is acquired at source read. After the write the
        # next prompt and current decode can run together. Both must complete
        # before the following handoff, for either wire hold setting.
        period = handoff + max(prefill, decode)
        busy = {"pool:north": prefill + transfer["source_copy_s_per_request"] + (0 if overlap else wire),
                "pool:south": decode + transfer["target_copy_s_per_request"] + (0 if overlap else wire),
                "link:wire": wire}
        expected_interval = max(busy.values()) if policy == "pipeline" else prefill + handoff + decode
        assert result["results"]["tokens_per_s"] == pytest.approx(1 / expected_interval)
        simulation = result["simulation"]
        held = [] if overlap else ["pool:north", "pool:south"]
        assert simulation["admission"]["handoff"]["wire_holds"] == held
        assert "KV slots per replica  pool:north 1, pool:south 1" in console
        candidate, = simulation["candidates"]
        assert candidate["peak_resident_requests_per_replica"] == {"pool:north": 1, "pool:south": 1}
        assert candidate["peak_resident_requests_per_replica"] == simulation["admission"]["slots_per_replica"]
        measured = duration - warmup
        assert abs(candidate["emitted_output_tokens"] - measured / period) <= 1
        rates.append(candidate["output_tokens_per_s"])
        for name, seconds in busy.items():
            assert abs(candidate["resource_busy_seconds"][name] - measured / period * seconds) <= seconds
            assert candidate["resource_utilization"][name] <= 1
        assert all(set(counts) == {"1"} for counts in candidate["batch_width_counts_by_stage"].values())
        assert candidate["emitted_output_tokens"] == candidate["output_emissions_by_stage"]["step"]
        assert candidate["arrivals"] == pytest.approx(50_000 * measured, abs=1)
        assert candidate["arrivals"] == candidate["completed_requests"] + candidate["censored_requests"]
        assert candidate["slo_output_tokens_per_s"] == candidate["completed_requests"] / measured
        assert candidate["slo_attainment"] == candidate["completed_requests"] / candidate["arrivals"]
        assert candidate["completed_requests"] < candidate["emitted_output_tokens"]
        if policy == "pipeline":
            assert candidate["output_tokens_per_s"] < result["results"]["tokens_per_s"]
        else:
            assert candidate["output_tokens_per_s"] > result["results"]["tokens_per_s"]
    assert rates[0] == pytest.approx(rates[1], abs=1 / 0.015 + 1 / 0.025)


def test_kv_handoff_charges_endpoint_pages_and_matches_graph_denominators(model):
    source, target = stage(model, "prompt", "west", "prefill"), stage(model, "decode", "east", "decode")
    for spec in (source, target):
        spec["workload"]["context"] = 3
    source["placement"] = [{"class": "kv_cache", "level": "hbm"}]
    target["placement"] = [{"class": "kv_cache", "level": "dram"}]
    direct = hardware("fabric_direct_dram")
    data = {
        "pools": {"west": {"hardware": hardware(), "replicas": 2}, "east": {"hardware": direct}},
        "stages": [source, target],
        "links": {"pipe": link()},
        "transfers": [{"from": "prompt", "to": "decode", "tensor": "kv_cache", "link": "pipe", "overlap": True}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "prefill_fraction": 0.5}},
        "options": {"floor_boundary": {"resources": {"memory:hbm": {"write_credit_bytes": 16}}}},
    }
    for pool in data["pools"].values():
        pool["hardware"]["clock_domains"] = {"mode": "shared"}
    result = evaluate_config(data)
    transfer, = result["transfers"]
    # Two layers, two queues, three positions, two KV heads of width 16, K and V, BF16.
    bytes_per_layer = 2 * 3 * 2 * 16 * 2 * 2
    payload = 2 * bytes_per_layer
    assert transfer["bytes_per_call"] == payload
    assert transfer["link_seconds_per_request"] == pytest.approx(
        payload / transfer["bandwidth_bytes_per_s"] * 0.5)
    assert transfer["seconds_per_request"] == pytest.approx(
        transfer["source_copy_s_per_request"] + transfer["target_copy_s_per_request"]
        + transfer["link_seconds_per_request"] + transfer["latency_s"] * 0.5)
    assert transfer["link_energy_j_per_request"] == pytest.approx(payload * 8 * transfer["energy_pj_per_bit"] * 1e-12 * 0.5)
    # Reconcile target array, controller, request packets and payload wire energy.
    dram_hw = load_hw("fabric_direct_dram", patch={"clock_domains": {"mode": "shared"}})
    tier = next(m for m in dram_hw.memory if m.name == "dram")
    write_per_bit = tier.write_energy_pj_per_bit + sum(dram_hw.link(name).energy_pj_per_bit for name in tier.link)
    # The configured single-bank SeDRAM channels each open a page for their stripe.
    assert tier.channel_interleave_bytes < tier.activation_page_bytes
    opened_pages = 2 * math.ceil(bytes_per_layer / tier.channel_interleave_bytes)
    burst_bytes = tier.dram_timing["organization"]["burst_bytes"]
    completed_bursts = 2 * math.ceil(bytes_per_layer / burst_bytes)
    controller = tier.controller_pipeline
    assert tier.request_path == ("logic_controller_to_bank", "dram_attachment")
    per_command = controller["request_bytes"] * 8 * dram_hw.link("logic_controller_to_bank").energy_pj_per_bit
    controller_pj = completed_bursts * (per_command + controller["activity_pj_per_burst"]["write"])
    expected_write = (payload * 8 * write_per_bit + opened_pages * tier.activation_energy_pj_per_page + controller_pj) * 0.5e-12
    assert transfer["target_buffer_j_per_request"] == pytest.approx(expected_write, rel=1e-6)
    for side in ("source", "target"):
        endpoint = transfer[f"{side}_adapter"]
        active = payload * 8 * endpoint["energy_pj_per_bit"] * 1e-12
        occupied = (transfer["source_copy_s_per_request"] + transfer["wire_hold_s_per_request"]
                    + transfer["target_copy_s_per_request"]) / transfer["calls_per_request"]
        standby = endpoint["idle_w"] * occupied
        expected_adapter = (active + standby) * transfer["calls_per_request"]
        assert transfer[f"{side}_adapter_j_per_request"] == pytest.approx(expected_adapter, rel=1e-15, abs=0)
    report = result["results"]
    assert report["tokens_per_request"] == 2 * 3
    prompt, turn = result["stages"]
    prompt_floor = prompt["constraints"]["physical_floor"]
    assert prompt_floor["resources"]["memory:hbm:write"]["boundary_credit"] == 16
    decode_floor = turn["constraints"]["physical_floor"]
    assert decode_floor["boundary_credits"]["by_resource"] == {}
    prompt_s = 0.5 * prompt["seconds_per_call"]
    decode_s = 3 * turn["seconds_per_call"]
    west_s = prompt_s + transfer["source_copy_s_per_request"]
    east_s = decode_s + transfer["target_copy_s_per_request"]
    # West has two pool replicas. Both may overlap wire transfer while
    # the causal latency still includes the link and both endpoint copies.
    assert result["schedule"]["throughput_interval_s"] == pytest.approx(
        max(west_s / 2, east_s, transfer["link_seconds_per_request"]))
    assert result["schedule"]["expected_request_latency_s"] == pytest.approx(
        prompt_s + decode_s + transfer["seconds_per_request"])
    assert report["energy_j_per_request"] == pytest.approx(
        sum(row["energy_j_per_request"] for row in result["stages"]) + transfer["energy_j_per_request"])
    assert report["tokens_per_j"] == pytest.approx(6 / report["energy_j_per_request"])
    assert report["tokens_per_s"] == pytest.approx(6 / result["schedule"]["throughput_interval_s"])
    data["options"]["floor_boundary"]["resources"]["memory:misspeled"] = {"write_credit_bytes": 1}
    with pytest.raises(ValueError, match=r"options\.floor_boundary\.resources\.memory:misspeled"):
        evaluate_config(data)


@pytest.mark.parametrize("overlap", [True, False])
def test_optical_pipeline_prices_matched_wire_and_endpoint_occupancy(model, overlap):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "num_hidden_layers": 1, "vocab_size": 128}))
    stages = [stage(model, "prepare", "west", "prefill"), stage(model, "generate", "east", "decode")]
    for row in stages:
        row["workload"].update(batch=1)
        del row["workload"]["context"]
    data = {
        "pools": {name: {"hardware": {**hardware(), "clock_domains": {"mode": "shared"}}, "replicas": 32}
                  for name in ("west", "east")},
        "stages": stages,
        "links": {"optics": {"attachment": "scaleup_optical", "lanes": 4, "lane_gbps": 45, "length_mm": 100000}},
        "transfers": [{"from": "prepare", "to": "generate", "tensor": "kv_cache",
                       "link": "optics", "overlap": overlap}],
        "schedule": {
            "policy": "pipeline", "requests": {"mix": [{"prompt_tokens": 4, "output_tokens": 1}],
                                               "context_policy": "growing"},
            "slo": {"ttft_s": 1, "tpot_s": 1},
            "simulation": {"arrival_rates_rps": [3_000_000], "arrival_process": "regular",
                           "duration_s": 0.00012, "warmup_s": 0.00004, "max_batch_size": 1},
        },
    }
    result = evaluate_config(data)
    transfer, = result["transfers"]
    assert transfer["bytes_per_call"] == 512
    serialization = 512 / 22.5e9
    flight = data["links"]["optics"]["length_mm"] * 1.5 / 299.792458 * 1e-9
    completion = 1500e-9 + flight
    assert transfer["propagation_s"] == pytest.approx(flight, abs=1e-16)
    assert transfer["latency_s"] == pytest.approx(completion, abs=1e-16)
    assert transfer["link_seconds_per_request"] == pytest.approx(serialization, abs=1e-16)
    assert (transfer["seconds_per_call"] - transfer["source_copy_s_per_request"]
            - transfer["target_copy_s_per_request"]) == pytest.approx(serialization + completion, abs=1e-16)
    candidate, = result["simulation"]["candidates"]
    assert candidate["output_tokens_per_s"] == pytest.approx(3_000_000)
    assert candidate["output_tokens_per_s"] <= result["results"]["tokens_per_s"]
    assert candidate["resource_busy_seconds"]["link:optics"] == pytest.approx(
        candidate["emitted_output_tokens"] * serialization)
    for name in ("west", "east"):
        seconds = result["schedule"]["pool_seconds_per_request"][name]
        assert candidate["resource_busy_seconds"][f"pool:{name}"] == pytest.approx(
            candidate["emitted_output_tokens"] * seconds, rel=0.004)
    assert max(candidate["resource_utilization"].values()) <= 1


def test_layer_pipeline_checks_unique_directions_and_prices_each_boundary(model):
    a, b = stage(model, "mixer", "west", "decode", tp=2), stage(model, "experts", "east", "decode")
    a["partition"], b["partition"] = "attention", "ffn"
    outward = {"from": "mixer", "to": "experts", "tensor": "activation", "link": "pipe"}
    inward = {**outward, "from": "experts", "to": "mixer"}
    data = {
        "pools": {"west": {"hardware": hardware(ranks=2)}, "east": {"hardware": hardware()}},
        "stages": [a, b], "links": {"pipe": link()},
        "transfers": [outward, inward], "schedule": {"policy": "layer_pipeline"},
    }
    result = evaluate_config(data)
    by_direction = {row["from"]: row for row in result["transfers"]}
    for sender, destination_ranks in (("mixer", 1), ("experts", 2)):
        transfer = by_direction[sender]
        assert transfer["messages_per_call"] >= 2
        assert transfer["bytes_per_call"] == 2 * (2 * 64) * destination_ranks
    with pytest.raises(ValueError, match="activation transfer"):
        evaluate_config({**data, "transfers": [outward, inward, outward]})


def test_split_speculative_round_sends_logits_at_the_emitted_score_precision(model):
    draft, target = stage(model, "proposal", "west", "decode"), stage(model, "verify", "east", "decode")
    draft["workload"]["build"] = {"score_fmt": "fp32"}
    target["placement"] = [{"class": "weight", "level": "hbm"}]
    data = {
        "pools": {"west": {"hardware": hardware("fabric_direct_dram")}, "east": {"hardware": hardware()}},
        "stages": [draft, target], "links": {"pipe": link()},
        "options": {"floor_boundary": {"resources": {"memory:hbm": {"read_credit_bytes": 16}}}},
        "transfers": [
            {"from": "proposal", "to": "verify", "tensor": "tokens", "link": "pipe"},
            {"from": "proposal", "to": "verify", "tensor": "logits", "link": "pipe"},
            {"from": "verify", "to": "proposal", "tensor": "tokens", "link": "pipe"},
        ],
        "schedule": {"policy": "speculative", "draft": "proposal", "verifier": "verify",
                     "lookahead": 3, "acceptance": 1.0},
    }
    result = evaluate_config(data)
    logits = next(row for row in result["transfers"] if row["tensor"] == "logits")
    assert logits["bytes_per_call"] == 2 * 3 * 1024 * 4
    assert result["results"]["tokens_per_request"] == 2 * (3 + 1)
    data["schedule"]["acceptance"] = 0.8
    result = evaluate_config(data)
    proposal = result["stages"][0]
    constraints = proposal["constraints"]
    assert len(constraints["branches"]) == 2
    for floor in constraints["physical_floor"]["branches"].values():
        assert floor["boundary_credits"]["by_resource"] == {}
    verifier_floor = result["stages"][1]["constraints"]["physical_floor"]
    assert verifier_floor["resources"]["memory:hbm:read"]["boundary_credit"] == 16
    for field in ("energy_j_per_rank", "critical_path_seconds", "bytes_moved_by_tier"):
        expected = sum(branch["probability"] * sum(branch[field].values())
                       for branch in constraints["branches"].values())
        assert sum(constraints[field].values()) == pytest.approx(expected)
    assert sum(constraints["energy_j_per_rank"].values()) * proposal["active_ranks"] == pytest.approx(
        proposal["energy_j_per_request"])
    data["schedule"]["slo"] = {"ttft_s": 1}
    with pytest.raises(ValueError, match=r"schedule.slo is unavailable for speculative rounds"):
        evaluate_config(data)


def test_speculative_mapping_selects_original_and_scheduled_call_names(model):
    from noblewoods.mappers.accelforge import accelforge_available

    if not accelforge_available():
        pytest.skip("pinned AccelForge is unavailable")
    draft, target = stage(model, "propose", "coupled", "decode"), stage(model, "check", "coupled", "decode")
    draft["workload"]["context"] = target["workload"]["context"] = 4
    config = {
        "pools": {"coupled": {"hardware": "fabric_speculative", "parallelism": {"tp": 2}}},
        "stages": [draft, target],
        "schedule": {"policy": "speculative", "draft": "propose", "verifier": "check", "lookahead": 2,
                     "acceptance": 0.6, "assume_compatible_tokenizers": True},
    }
    rule = {"op": "L0.o_proj", "pool": "coupled", "unit": "mxu"}
    config["options"] = {"mapper_options": {"constraints": [rule]}}
    result = evaluate_config(config, detail=True)
    assert result["results"]["feasible"]
    rule["op"] = "proposal.2.L0.o_proj"
    assert evaluate_config(config)["results"]["feasible"]
    rule["op"] = "proposal.3.L0.o_proj"
    with pytest.raises(ValueError, match=r"constraints\[0\].*matches no operations in the scheduled calls"):
        evaluate_config(config)


def test_kv_handoff_rejects_replication_changes(model):
    data = {
        "pools": {"west": {"hardware": hardware()}, "east": {"hardware": "fabric_hbm"}},
        "stages": [stage(model, "prompt", "west", "prefill"), stage(model, "decode", "east", "decode", tp=4)],
        "links": {"pipe": link()},
        "transfers": [{"from": "prompt", "to": "decode", "tensor": "kv_cache", "link": "pipe"}],
        "schedule": {"policy": "pipeline"},
    }
    with pytest.raises(ValueError, match=r"cannot replicate or deduplicate KV heads"):
        evaluate_config(data)
    data["stages"][1]["workload"]["parallelism"]["tp"] = 2
    assert evaluate_config(data)["results"]["feasible"]


def test_split_speculative_branches_keep_the_same_kv_home(model):
    draft, target = stage(model, "proposal", "draft", "decode"), stage(model, "verify", "target", "decode")
    for row in (draft, target):
        row["workload"].update(batch=1, context=30)
    draft_hw = hardware()
    draft_hw["tiers"] = [{"name": "near", "technology": "sram", "attachment": "on_die", "host": "logic",
                          "size": "4KiB", "regions": 1, "active_banks_per_region": 1,
                          "classes": ["kv_cache"], "source": "Capacity boundary fixture."}]
    pool = {"hardware": draft_hw, "placement": [{"class": "kv_cache", "levels": ["near", "sram"]}]}
    data = {"pools": {"draft": pool, "target": {"hardware": hardware()}}, "stages": [draft, target],
            "links": {"wire": link()}, "transfers": [
                {"from": "proposal", "to": "verify", "link": "wire", "tensor": "tokens"},
                {"from": "proposal", "to": "verify", "link": "wire", "tensor": "logits"},
                {"from": "verify", "to": "proposal", "link": "wire", "tensor": "tokens"}],
            "schedule": {"policy": "speculative", "draft": "proposal", "verifier": "verify",
                         "lookahead": 2, "acceptance": 0}}
    assert evaluate_config(data)["stages"][0]["constraints"]["resident_bytes_by_class"]["near"]["kv_cache"] == 4096
    data["schedule"]["acceptance"] = 0.8
    result = evaluate_config(data)
    branches = result["stages"][0]["constraints"]["branches"]
    assert set(branches) == {"without_catchup", "with_catchup"}
    for branch in branches.values():
        assert branch["resident_bytes_by_class"].get("near", {}).get("kv_cache", 0) == 0
    pool["placement"] = [{"class": "kv_cache", "level": "sram"}]
    pinned = evaluate_config(data)
    for key in ("tokens_per_s", "tokens_per_j"):
        assert result["results"][key] == pytest.approx(pinned["results"][key], rel=1e-12)


def test_fixed_decode_shape_and_single_output_slo(tmp_path):
    path = tmp_path / "projection.json"
    weight = Tensor("w", "weight", 128, "bf16")
    op = Op("projection", "matmul", "decode", 128, "bf16", (Access(weight, read_bytes=128),), m=1, n=8, k=8)
    save_workload(Workload("projection", "decode", 1, 1, 1, [op]), path)
    config = {
        "pools": {"accelerator": {"hardware": hardware()}},
        "stages": [{"name": "generate", "pool": "accelerator", "workload": {
            "model": str(path), "precision": {"weights": "bf16", "kv_cache": "bf16", "compute": "bf16"}}}],
        "schedule": {
            "policy": "sequential",
            "slo": {"ttft_s": 1, "tpot_s": 1e-9},
            "requests": {"mix": [{"prompt_tokens": 1, "output_tokens": 1}]},
            "simulation": {"duration_s": 0.025, "arrival_rates_rps": [200], "arrival_process": "regular"},
        },
    }
    point = evaluate_config(config)
    latency = point["latency"]
    assert latency["decode_step_s"] == latency["ttft_s"] > 1e-9
    assert latency["tpot_s"] is None
    assert latency["slo_attainment"] == point["simulation"]["best"]["slo_attainment"] == 1
    config["schedule"]["simulation"]["max_batch_size"] = 2
    with pytest.raises(ValueError, match=r"fixed operation table.*schedule.simulation.max_batch_size"):
        evaluate_config(config)
    config["schedule"]["simulation"]["max_batch_size"] = 1
    workload = config["stages"][0]["workload"]
    workload["precision"]["weights"] = "int4"
    with pytest.raises(ValueError, match=r"workload.precision.weights=.*bf16"):
        evaluate_config(config)
    workload["precision"]["weights"] = "bf16"
    workload["parallelism"] = {"tp": 2}
    with pytest.raises(ValueError, match=r"workload.parallelism.tp=.*operation table"):
        evaluate_config(config)
    del workload["parallelism"]
    config["options"] = {"mapper_options": 3}
    with pytest.raises(ValueError, match=r"options.mapper_options must be a mapping"):
        evaluate_config(config)


def check_queue_latency_and_installed_cost(tmp_path, mapper):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 64,
        "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 64, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False,
    }))
    common = {"model": str(path)}
    config = {
        "options": {"mapper": mapper},
        "pools": {
            "prompt_pool": {"hardware": "fabric_edge"},
            "token_pool": {"hardware": "fabric_hbm", "replicas": 2},
        },
        "stages": [
            {"name": "prepare", "pool": "prompt_pool", "workload": {**common, "phase": "prefill"}},
            {"name": "generate", "pool": "token_pool", "workload": common},
        ],
        "links": {"handoff": {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 45}},
        "transfers": [{"from": "prepare", "to": "generate", "tensor": "kv_cache",
                       "link": "handoff", "overlap": True}],
        "schedule": {
            "policy": "pipeline",
            "requests": {"mix": [
                {"prompt_tokens": 8, "output_tokens": 2}, {"prompt_tokens": 12, "output_tokens": 3},
            ]},
            "slo": {"ttft_s": 0.01, "tpot_s": 0.01, "attainment": 0.8},
            "simulation": {"duration_s": 0.025, "arrival_rates_rps": [200, 1000],
                           "arrival_process": "regular", "max_batch_size": 2},
        },
    }
    result = evaluate_config(config)
    assert sum(row["fraction"] * (row["ttft_s"] + row["tpot_s"] * (row["output_tokens"] - 1))
               for row in result["latency"]["service_classes"]) == pytest.approx(
                   result["schedule"]["expected_request_latency_s"])
    arrival = result["simulation"]
    assert arrival["best"] is not None
    assert arrival["best"]["slo_output_tokens_per_s"] > 0
    assert arrival["best"]["slo_attainment"] >= 0.8
    assert len(arrival["candidates"]) == 2
    assert arrival["profiled_shapes"] >= 4
    cost = result["cost_proxy"]
    assert 0 < cost["total_usd"]["low"] < cost["value"] < cost["total_usd"]["high"]
    assert cost["output_tokens_per_s_per_usd"]["central"] == pytest.approx(
        result["results"]["tokens_per_s"] / cost["value"])
    assert result["slo_cost_proxy"]["output_tokens_per_s_per_usd"]["central"] == pytest.approx(
        arrival["best"]["slo_output_tokens_per_s"] / cost["value"])


def test_queue_latency_and_installed_cost_use_distinct_boundaries(tmp_path):
    check_queue_latency_and_installed_cost(tmp_path, "analytic")


def test_shared_prefill_decode_and_simulated_shapes_use_one_cache_and_checkpoint(model, monkeypatch):
    from noblewoods import serving

    prep, decode = stage(model, "start", "pair", "prefill"), stage(model, "step", "pair", "decode")
    for row in (prep, decode):
        row["workload"].update(batch=1)
        del row["workload"]["context"]
    config = {"pools": {"pair": {"hardware": hardware("fabric_speculative")}}, "stages": [prep, decode],
              "schedule": {"policy": "sequential",
                           "requests": {"mix": [{"prompt_tokens": 4, "output_tokens": 2}]},
                           "simulation": {"duration_s": 0.02, "arrival_rates_rps": [200], "arrival_process": "regular",
                                          "max_batch_size": 2},
                           "slo": {"ttft_s": 10, "tpot_s": 10}}}
    prep["placement"] = [{"class": "kv_cache", "level": "hbm"}]
    captured = []
    score = serving._stage_score

    def capture(st, pool, wl, opts):
        report = score(st, pool, wl, opts)
        captured.append((st.name, wl.batch, wl.seq_len, report, opts.get("provenance") is False))
        return report

    monkeypatch.setattr(serving, "_stage_score", capture)
    result = evaluate_config(config, detail=True)
    assert result["results"]["feasible"]
    assert ("step", 2, 5) in {(name, batch, length) for name, batch, length, _, _ in captured}
    tiers = result["schedule"]["shared_pool_capacity"]["pair"]
    sizes = {False: {}, True: {}}
    residents = {False: [], True: []}
    for _, _, _, report, simulated in captured:
        active = dict(report.options["pool_reserved_bytes"])
        for tensor in report.residency:
            if tensor.cls == "activation" or tensor.is_transient:
                continue
            if tensor.cls == "kv_cache":
                assert tensor.level == "hbm"
            key = tensor.tensor, tensor.cls, tensor.fmt
            level, size = sizes[simulated].get(key, (tensor.level, 0))
            assert level == tensor.level
            sizes[simulated][key] = level, max(tensor.bytes, size)
            active[level] += tensor.bytes
        residents[simulated].append(active)
    for tier, counts in tiers.items():
        for simulated in (False, True):
            persistent = sum(size for level, size in sizes[simulated].values() if tier == level)
            assert all(active[tier] == persistent for active in residents[simulated])
            if not simulated:
                assert persistent == counts["persistent_bytes"]
        assert result["simulation"]["shared_pool_peak_bytes_per_rank"]["pair"][tier] <= counts["capacity_bytes"]
    assert tiers["hbm"]["persistent_bytes"] == 5 * 2 * 128
    assert result["simulation"]["shared_pool_peak_bytes_per_rank"]["pair"]["hbm"] >= 2 * 5 * 2 * 128

    decode["placement"] = [{"class": "kv_cache", "level": "sram"}]
    with pytest.raises(ValueError, match="shared tensor .*no common eligible tier"):
        evaluate_config(config)


def test_shared_pool_retains_the_decode_rotary_slice(model):
    path = Path(model)
    tiny = json.loads(path.read_text())
    tiny.update(hidden_size=32, intermediate_size=64, vocab_size=32)
    path.write_text(json.dumps(tiny))
    config = {
        "pools": {"shared": {"hardware": {"extends": "fabric_hbm", "logic": {"array_count": 12},
                                        "tiers": [{"name": "hbm", "instances": 1}]}}},
        "stages": [{"name": name, "pool": "shared", "workload": {
            "model": model, "context": 4, "phase": phase, "parallelism": {"tp": 4},
        }} for name, phase in (("prepare", "prefill"), ("generate", "decode"))],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2, "prefill_fraction": 1}},
        "options": {"mapper_options": {"coverage": "all"}, "estimate_range": False},
    }
    config["stages"][1]["placement"] = [{
        "tensor": "L0.rope.coefficients[[]4:5]", "level": "sram",
        "slices": [{"start_bytes": 0, "stop_bytes": 16, "stripe_bytes": 16, "regions": [0]}],
    }]
    result = evaluate_config(config, detail=True)
    prepare, generate = result["stages"]
    placement = generate["constraints"]["addressed_sram"]
    slice_row = placement["allocations"]["L0.rope.coefficients[4:5]"]
    assert slice_row["extent_bytes"] == 16
    assert slice_row["bytes_by_region"] == {0: 16}
    assert prepare["constraints"]["addressed_sram"]["occupied_bytes_by_region"]["sram"][0] >= 16
    assert result["results"]["feasible"]


def test_shared_address_map_deduplicates_a_checkpoint_and_checks_bank_capacity(tmp_path):
    from noblewoods.ir import VectorAccess

    extent = 40 * 1024
    backing = Tensor("coefficients", "weight", extent, "bf16")
    output = Tensor("output", "activation", 32, "bf16")
    copy = Op("copy", "vector", "decode", 0, "bf16", (Access(backing, 32), Access(output, write_bytes=32)),
              m=1, n=16, vector_schedule="copy",
              vector_accesses=(VectorAccess(0, "read", "mn"), VectorAccess(1, "write", "mn")))
    paths = [tmp_path / f"{name}.json" for name in ("left", "right")]
    for path in paths:
        save_workload(Workload(path.stem, "decode", 1, 1, 1, [copy]), path)
    hw = hardware()
    hw["tiers"] = [{"name": "table_bank", "technology": "sram", "attachment": "on_die", "host": "logic",
                    "size": "128KiB", "regions": 2, "active_banks_per_region": 1, "classes": ["weight"],
                    "source": "Shared table capacity fixture."}]

    def pin(region):
        return [{"tensor": "coefficients", "level": "table_bank",
                 "slices": [{"start_bytes": 0, "stop_bytes": extent, "stripe_bytes": 16, "regions": [region]}]}]

    first = {"name": "left", "pool": "shared", "workload": {"model": str(paths[0])}, "placement": pin(0)}
    second = {"name": "right", "pool": "shared", "workload": {"model": str(paths[0])}}
    config = {"pools": {"shared": {"hardware": hw}}, "stages": [first, second],
              "schedule": {"policy": "mixed", "requests": {"left": 1, "right": 1}},
              "options": {"mapper_options": {"coverage": "all"}, "estimate_range": False}}

    def addressed(result):
        return [row["constraints"]["addressed_sram"] for row in result["stages"]]

    result = evaluate_config(config)
    for layout in addressed(result):
        assert layout["allocations"]["coefficients"]["base_bytes_by_region"] == {0: 0}
        assert layout["occupied_bytes_by_region"]["table_bank"] == [extent, 0]
    assert result["schedule"]["shared_pool_capacity"]["shared"]["table_bank"]["persistent_bytes"] == extent
    second["placement"] = pin(1)
    with pytest.raises(ValueError, match=r"placement.*coefficients.*conflicting"):
        evaluate_config(config)

    second["workload"]["model"] = str(paths[1])
    result = evaluate_config(config)
    for layout in addressed(result):
        assert layout["occupied_bytes_by_region"]["table_bank"] == [extent, extent]
    second["placement"] = pin(0)
    with pytest.raises(ValueError, match=r"placement.slices.*table_bank.*region 0 needs 81920 B"):
        evaluate_config(config)

    hw["tiers"][0]["size"] = "256KiB"
    left, right = addressed(evaluate_config(config))
    assert left["allocations"]["coefficients"]["base_bytes_by_region"] == {0: 0}
    assert right["allocations"]["coefficients"]["base_bytes_by_region"] == {0: extent}
    assert right["occupied_bytes_by_region"]["table_bank"] == [2 * extent, 0]


def test_independent_mixed_stages_share_only_immutable_checkpoint_data(model, tmp_path):
    # The checkpoint directory and the config reached through its directory alias identify the same weights.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    config_file = Path(model).rename(checkpoint / "config.json")
    alias = tmp_path / "checkpoint"
    alias.symlink_to(checkpoint, target_is_directory=True)
    first = stage(str(alias), "fast", "board", "decode")
    second = stage(str(config_file), "long", "board", "decode")
    first["workload"]["context"] = 2
    second["workload"]["context"] = 9
    for row, tier in ((first, "sram"), (second, "hbm")):
        row["placement"] = [{"class": "kv_cache", "level": tier}]
    cfg = {"pools": {"board": {"hardware": hardware("fabric_speculative")}}, "stages": [first, second],
           "schedule": {"policy": "mixed", "requests": {"fast": 1, "long": 1}}}
    result = evaluate_config(cfg, detail=True)
    assert result["results"]["feasible"]
    immutable, states = {}, {}
    for name, expected in (("fast", "sram"), ("long", "hbm")):
        for t in result["detail"][name]["residency"]:
            if t["is_transient"] or t["cls"] == "activation":
                continue
            if t["cls"] in ("weight", "embedding_table"):
                key = t["tensor"], t["cls"], t["fmt"]
                assert immutable.setdefault(key, (t["level"], t["bytes"])) == (t["level"], t["bytes"])
            else:
                if t["cls"] == "kv_cache":
                    assert t["level"] == expected
                states[name, t["tensor"]] = t["level"], t["bytes"]
    assert states
    for tier, cap in result["schedule"]["shared_pool_capacity"]["board"].items():
        assert cap["persistent_bytes"] == sum(x[1] for x in (*immutable.values(), *states.values()) if x[0] == tier)


def test_distinct_mixed_models_price_shared_pool_spill_and_refuse_conflicting_capacity(tmp_path):
    stages = []
    for name in ("lookup", "lookup.alt"):
        table = Tensor("vectors", "embedding_table", 20 * 2**20, "bf16")
        token = Tensor("row", "activation", 64, "bf16")
        gather = Op("fetch", "gather", "decode", 0, "bf16", (Access(table, read_bytes=64), Access(token, write_bytes=64)),
                    gather_rows=1, gather_row_bytes=64)
        path = tmp_path / f"{name}.json"
        save_workload(Workload(name, "decode", 1, 1, 1, [gather]), path)
        stages.append({"name": name, "pool": "package", "workload": {"model": str(path)},
                       "placement": [{"class": "embedding_table", "level": "sram"}]})
    cfg = {"pools": {"package": {"hardware": hardware("fabric_speculative")}}, "stages": stages,
           "schedule": {"policy": "mixed", "requests": {"lookup": 2, "lookup.alt": 1}}}
    # Each table fits by itself; the two distinct 20 MiB objects cannot coexist in 32 MiB.
    with pytest.raises(ValueError, match="pinned to 'sram'"):
        evaluate_config(cfg)
    stages[1]["placement"] = [{"class": "embedding_table", "levels": ["sram", "hbm"]}]
    result = evaluate_config(cfg, detail=True)
    assert result["results"]["feasible"]
    for st, tier in zip(stages, ("sram", "hbm")):
        entries = result["detail"][st["name"]]["residency"]
        assert next(t["level"] for t in entries if t["tensor"] == "vectors") == tier
        assert result["schedule"]["shared_pool_capacity"]["package"][tier]["persistent_bytes"] == 20 * 2**20
    spilled = result["stages"][1]["constraints"]
    assert spilled["bytes_moved_by_tier"]["hbm"] >= 64
    assert spilled["energy_j_per_rank"]["memory:hbm"] > 0


def test_arrival_distribution_aggregates_work_and_qualifying_output(model, tmp_path, capsys):
    from random import Random

    from noblewoods.cli import main

    decode = stage(model, "step", "pool", "decode")
    decode["workload"].pop("context")
    decode["workload"]["batch"] = 1
    short = {"name": "short", "prompt_tokens": 8, "output_tokens": 1}
    long = {"name": "long", "prompt_tokens": 8, "output_tokens": 9}
    config = {"pools": {"pool": {"hardware": hardware(), "replicas": 2}},
              "stages": [decode], "schedule": {"policy": "pipeline", "requests": {"mix": [short]}}}
    single = evaluate_config(config)
    scalar = {**config, "schedule": {"policy": "pipeline"},
              "stages": [{**decode, "workload": {**decode["workload"], "context": 8}}]}
    scalar_results = evaluate_config(scalar)["results"]
    assert scalar_results == {key: single["results"][key] for key in scalar_results}

    demand = config["schedule"]["requests"]
    demand["mix"] = [long, short]
    config["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1e-12}
    result = evaluate_config(config)
    report = result["schedule"]["request_distribution"]
    batches = report["cohorts"]
    assert [batch["output_tokens"] for batch in batches] == [1, 9]
    assert result["results"]["tokens_per_request"] == 5
    assert result["results"]["tokens_per_s"] == pytest.approx(
        5 / (sum(row["pool_seconds"]["pool"] for row in batches) / 4))
    assert result["results"]["tokens_per_j"] == pytest.approx(5 / (sum(row["energy_j"] for row in batches) / 2))
    assert result["latency"]["slo_attainment"] == 0.5
    assert result["latency"]["slo_output_fraction"] == 0.1
    assert result["latency"]["slo_tokens_per_s"] == pytest.approx(result["results"]["tokens_per_s"] / 10)
    sampled = Random(42).choices(batches, weights=[row["weight_per_batch"] for row in batches], k=20000)
    tokens = sum(row["output_tokens"] for row in sampled)
    elapsed = sum(row["pool_seconds"]["pool"] for row in sampled) / 2
    joules = sum(row["energy_j"] for row in sampled)
    assert tokens / elapsed == pytest.approx(result["results"]["tokens_per_s"], rel=0.01)
    assert tokens / joules == pytest.approx(result["results"]["tokens_per_j"], rel=0.01)

    decode["workload"].pop("batch")
    demand["batches"] = [{"width": 1, "counts": {"short": 1}}, {"width": 3, "counts": {"long": 3}}]
    cohorts = evaluate_config(config)["schedule"]["request_distribution"]
    assert cohorts["mean_requests_per_batch"] == 2
    assert [case["weight"] for case in cohorts["classes"]] == [0.25, 0.75]
    demand["mix"] = [{**short, "weight": 1}, {**long, "weight": 1}]
    with pytest.raises(ValueError, match=r"schedule.requests.mix weights.*size-weighted"):
        evaluate_config(config)
    demand["batches"] = [{"width": 2, "counts": {"short": 1, "long": 1}}]
    mixed = evaluate_config(config)["schedule"]["request_distribution"]["cohorts"][0]
    assert mixed["padded_decode_positions"] == 8
    assert mixed["output_tokens"] == 10

    config_file = tmp_path / "design.json"
    demand["mix"] = "requests.yaml"
    config_file.write_text(json.dumps(config))
    mix_file = tmp_path / "requests.yaml"
    mix_file.write_text("mix:\n  - {name: short, prompt_tokens: 8, prompt_tokens: 9, output_tokens: 1}\n")
    assert main(["design", str(config_file)]) == 2
    error = capsys.readouterr().err
    assert "schedule.requests.mix" in error and "duplicate key" in error and "Traceback" not in error
    mix_file.write_text(json.dumps({"mix": [long, short]}))
    expected = evaluate_config(config_file)["results"]
    mix_file.write_text(json.dumps({"mix": [short, long]}))
    renamed_model = tmp_path / "renamed.json"
    renamed_model.write_text(Path(model).read_text())
    decode["name"] = "advance"
    decode["pool"] = "replica"
    decode["workload"]["model"] = str(renamed_model)
    config["pools"] = {"replica": config["pools"]["pool"]}
    config_file.write_text(json.dumps(config))
    output = tmp_path / "metrics.json"
    assert main(["design", str(config_file), "--json-out", str(output)]) == 0
    assert json.loads(output.read_text())["results"] == expected


def test_exogenous_cohorts_reconcile_batch_and_request_units(model, tmp_path, capsys):
    from noblewoods.cli import main

    prefill = stage(model, "prepare", "front", "prefill")
    decode = stage(model, "advance", "back", "decode")
    for row in (prefill, decode):
        del row["workload"]["batch"], row["workload"]["context"]
    base = {"pools": {name: {"hardware": hardware()} for name in ("front", "back")},
            "links": {"route": link()}, "stages": [prefill, decode],
            "transfers": [{"from": "prepare", "to": "advance", "tensor": "kv_cache", "link": "route"}]}
    classes = [{"name": "short", "prompt_tokens": 4, "output_tokens": 2},
               {"name": "long", "prompt_tokens": 8, "output_tokens": 4}]

    def scalar(batch, prompt, output):
        stages = [{**row, "workload": {**row["workload"], "batch": batch, "context": prompt}}
                  for row in base["stages"]]
        return evaluate_config({**base, "stages": stages, "schedule": {
            "policy": "pipeline", "requests": {"decode_tokens": output}}})

    # Independently priced complete scalar routes at the two padded shapes.
    references = [scalar(1, 4, 2), scalar(3, 8, 4)]
    config = {**base, "schedule": {"policy": "pipeline", "requests": {"mix": classes, "batches": [
        {"width": 1, "counts": {"short": 1}}, {"width": 3, "counts": {"short": 1, "long": 2}},
    ]}}}
    config_file, output_file = tmp_path / "cohorts.json", tmp_path / "result.json"
    config_file.write_text(json.dumps(config))
    assert main(["design", str(config_file), "--detail", "--json-out", str(output_file)]) == 0
    console = capsys.readouterr().out
    result = json.loads(output_file.read_text())
    metrics, schedule = result["results"], result["schedule"]
    mean_joules = sum(point["results"]["energy_j_per_request"] for point in references) / 2
    assert metrics["tokens_per_batch"] == 6
    assert metrics["tokens_per_request"] == 3
    assert metrics["energy_j_per_batch"] == pytest.approx(mean_joules)
    assert metrics["energy_j_per_request"] == pytest.approx(mean_joules / 2)
    assert metrics["tokens_per_j"] == pytest.approx(6 / mean_joules)
    for kind in ("pool", "link"):
        per_batch = schedule[f"{kind}_seconds_per_batch"]
        for key, value in per_batch.items():
            assert value == pytest.approx(sum(r["schedule"][f"{kind}_seconds_per_request"][key] for r in references) / 2)
            assert schedule[f"{kind}_seconds_per_request"][key] == pytest.approx(value / 2)
    binding = max(*schedule["pool_seconds_per_batch"].values(), *schedule["link_seconds_per_batch"].values())
    assert metrics["tokens_per_s"] == pytest.approx(6 / binding)
    assert result["cost_proxy"]["output_tokens_per_s"] == metrics["tokens_per_s"]
    expected_latency = (references[0]["latency"]["ttft_s"] + references[0]["latency"]["tpot_s"]
                        + 3 * references[1]["latency"]["ttft_s"] + 7 * references[1]["latency"]["tpot_s"]) / 4
    assert schedule["expected_request_latency_s"] == pytest.approx(expected_latency)
    for stage_row in result["stages"]:
        assert stage_row["calls_per_batch"] == 2 * stage_row["calls_per_request"]
        assert stage_row["service_seconds_per_batch"] == 2 * stage_row["service_seconds_per_request"]
        assert stage_row["energy_j_per_batch"] == 2 * stage_row["energy_j_per_request"]
    transfer, = result["transfers"]
    assert transfer["seconds_per_batch"] == 2 * transfer["seconds_per_request"]
    assert transfer["energy_j_per_batch"] == 2 * transfer["energy_j_per_request"]
    for prefix in ("wire_hold_s", "wire_completion_delay_s"):
        expected = sum(point["transfers"][0][f"{prefix}_per_request"] for point in references) / 2
        assert transfer[f"{prefix}_per_batch"] == pytest.approx(expected)
        assert transfer[f"{prefix}_per_request"] == pytest.approx(expected / 2)
    assert "3 output tokens/request" in console and console.count("ms/batch") == 3 and "ms/request" not in console
    cohorts = schedule["request_distribution"]["cohorts"]
    assert [row["padded_decode_positions"] for row in cohorts] == [0, 2]
    assert [row["active_decode_positions"] for row in cohorts] == [2, 10]
    profiles = result["detail"]["cohorts"]
    assert [row["counts"] for row in profiles] == [row["counts"] for row in cohorts]
    for profile in profiles:
        assert profile["stages"].keys() == {"prepare", "advance"}
        assert all(row["ops"] for row in profile["stages"].values())


@pytest.mark.parametrize("context_policy", ["final", "growing"])
def test_routed_decode_accepts_equivalent_scalar_and_mix(model, context_policy):
    decode = stage(model, "next", "mesh", "decode", tp=2)
    decode["workload"]["parallelism"]["pp"] = 2
    decode["workload"].update(batch=1, context=6)
    config = {"pools": {"mesh": {"hardware": "fabric_sram_mesh"}}, "stages": [decode],
              "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "context_policy": context_policy}}}
    scalar = evaluate_config(config)
    del decode["workload"]["context"]
    requests = config["schedule"]["requests"]
    del requests["decode_tokens"]
    requests["mix"] = [{"prompt_tokens": 6, "output_tokens": 3}]
    mixed = evaluate_config(config)
    for key, expected in scalar["results"].items():
        assert mixed["results"][key] == expected
    for key in ("ttft_s", "tpot_s"):
        assert mixed["latency"][key] == pytest.approx(scalar["latency"][key])
    assert mixed["schedule"]["physical_paths"] == scalar["schedule"]["physical_paths"]
    cohort, = mixed["schedule"]["request_distribution"]["cohorts"]
    assert cohort["physical_paths"] and cohort["physical_paths"] == scalar["schedule"]["physical_paths"]
    if context_policy == "growing":
        assert cohort["decode_trajectory"] == scalar["schedule"]["decode_trajectory"]
        assert cohort["decode_trajectory"]["profile_count"] == 3


@pytest.mark.parametrize("batching", ["static", "continuous"])
def test_finished_rows_at_position_limit_use_legal_dummy_slots(model, batching):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "max_position_embeddings": 8}))
    stages = [stage(model, "load", "engine", "prefill"), stage(model, "step", "engine", "decode")]
    for row in stages:
        row["workload"].update(batch=1)
        del row["workload"]["context"]
    cases = [{"name": "edge", "prompt_tokens": 8, "output_tokens": 1},
             {"name": "multi", "prompt_tokens": 2, "output_tokens": 4}]
    config = {"pools": {"engine": {"hardware": {**hardware(), "clock_domains": {"mode": "shared"}}}}, "stages": stages,
              "schedule": {"policy": "pipeline", "requests": {"mix": cases, "context_policy": "growing"},
                           "slo": {"ttft_s": 1, "tpot_s": 1}, "simulation": {
                               "arrival_rates_rps": [20_000], "arrival_process": "regular",
                               "duration_s": 0.003, "warmup_s": 0.001, "max_batch_size": 2,
                               "batch_wait_s": 0.0002, "batching": batching}}}
    result = evaluate_config(config)
    candidate, = result["simulation"]["candidates"]
    assert candidate["completed_requests"] > 0
    physical = sum(width * count for width, count in candidate["batch_width_counts_by_stage"]["step"].items())
    padding = candidate["inactive_positions_by_stage"]["step"]
    assert (padding > 0) == (batching == "static")
    assert candidate["peak_resident_requests_per_replica"] == {"pool:engine": 2}
    # Starts and emissions use different events. At either window edge the
    # single replica can have at most one width-two decode still in flight.
    assert abs(physical - padding - candidate["emitted_output_tokens"]) <= 2
    config["schedule"].pop("simulation")
    for row in stages:
        del row["workload"]["batch"]
    config["schedule"]["requests"]["batches"] = [{"width": 2, "counts": {"edge": 1, "multi": 1}}]
    cohort, = evaluate_config(config)["schedule"]["request_distribution"]["cohorts"]
    assert cohort["peak_decode_context"] == 8
    assert cohort["decode_trajectory"]["context_stop_inclusive"] == 5
    assert cohort["padded_decode_positions"] == 3


def test_serving_power_throttle_names_the_profile_and_effective_clock(model, tmp_path, capsys):
    from noblewoods.cli import main

    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "num_hidden_layers": 1, "vocab_size": 128}))
    decode = stage(model, "step", "engine", "decode")
    decode["workload"].update(batch=1)
    del decode["workload"]["context"]
    control = {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}}
    config = {"pools": {"engine": {"hardware": control}}, "stages": [decode],
              "schedule": {"policy": "pipeline", "requests": {
                  "mix": [{"prompt_tokens": 5, "output_tokens": 3}], "context_policy": "growing"}}}
    nominal = evaluate_config(config)
    config["pools"]["engine"]["hardware"] = {**control, "power_limit_w": 8.92}
    design, output = tmp_path / "cap.json", tmp_path / "result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    throttled = json.loads(output.read_text())
    assert throttled["results"]["feasible"]
    assert throttled["results"]["tokens_per_s"] < nominal["results"]["tokens_per_s"]
    row, = throttled["stages"]
    assert "power limit" in row["constraints"]["clock_limited_by"]
    profiles = row["clock_profiles_by_cohort"]
    assert {p["context"] for p in profiles} == {5, 6, 7}
    assert all(p["effective_clock_ghz"] for p in profiles)
    assert "power limit" in console and "context 5" in console and "GHz" in console


def test_refused_chunked_service_suppresses_latency_in_json_and_console(model, tmp_path, capsys):
    from noblewoods.cli import main

    cfg = _width_one_handoff(model)
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 5, "output_tokens": 3}], prompt_chunk_tokens=4)
    config, output = tmp_path / "graph.json", tmp_path / "result.json"
    points = []
    refusal_cap = 7
    for cap, exit_code in ((160, 0), (refusal_cap, 2)):
        for pool in cfg["pools"].values():
            pool["hardware"]["power_limit_w"] = cap
        config.write_text(json.dumps(cfg))
        assert main(["design", str(config), "--json-out", str(output)]) == exit_code
        points.append(json.loads(output.read_text()))
        console = capsys.readouterr()
    normal, refused = points
    for metric in ("ttft_s", "tpot_s"):
        assert normal["latency"][metric] > 0
        assert refused["latency"][metric] is None
        assert refused["latency"]["service_classes"][0][metric] is None
    assert refused["results"]["feasible"] is False and refused["results"]["tokens_per_s"] is None
    assert refused["schedule"]["expected_response_latency_s_per_arrival"] is None
    assert "simulation" not in refused
    assert all(not any(row["latency"].values()) for row in (*refused["stages"], *refused["transfers"]))
    assert "static power" in console.err and f"{refusal_cap} W board limit" in console.err
    assert "TTFT" not in console.out and "TPOT" not in console.out


@pytest.mark.parametrize("context_policy", ["final", "growing"])
def test_cohorts_share_checkpoint_tiers_and_price_calls_at_those_homes(model, context_policy):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "max_position_embeddings": 256, "vocab_size": 96}))
    rules = [{"class": "kv_cache", "level": "sram"},
             {"class": "weight", "levels": ["sram", "hbm"], "optional": True}]
    pool = {"hardware": hardware(), "placement": rules}
    pool["hardware"]["tiers"] = [{"name": "sram", "size": "48KiB", "regions": 1, "active_banks_per_region": 1,
                                 "classes": ["weight", "embedding_table", "kv_cache"]}]
    cfg = {"pools": {"engine": pool}, "stages": [{"name": "step", "pool": "engine",
           "workload": {"model": model, "phase": "decode"}}], "schedule": {"policy": "pipeline", "requests": {
               "mix": [{"name": name, "prompt_tokens": prompt, "output_tokens": 2}
                       for name, prompt in (("short", 4), ("long", 160))], "context_policy": context_policy}},
           "options": {"mapper_options": {"coverage": "all"}}}

    def weights(report):
        return {row["tensor"]: row["level"] for row in report["residency"]
                if row["cls"] in ("weight", "embedding_table") and not row["is_transient"]
                and "rotary_position_range" not in row}

    point = evaluate_config(cfg, detail=True)
    short, long = [weights(row["stages"]["step"]) for row in point["detail"]["cohorts"]]
    assert short == long
    assert set(long.values()) == {"hbm", "sram"}
    rotary = [row for cohort in point["detail"]["cohorts"] for row in cohort["stages"]["step"]["residency"]
              if "rotary_position_range" in row]
    assert {row["rotary_position_range"][0] for row in rotary} == {4, 160}
    pool["placement"] = [{"tensor": name, "level": tier} for name, tier in long.items()] + rules
    pinned = evaluate_config(cfg)
    for field in ("tokens_per_s", "tokens_per_j", "energy_j_per_batch"):
        assert point["results"][field] == pytest.approx(pinned["results"][field], rel=1e-12)


def test_simulation_idle_reference_uses_admitted_width(model):
    cfg = _width_one_handoff(model)
    for row in cfg["stages"]:
        row["workload"]["batch"] = 2
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 8, "output_tokens": 2}], prompt_chunk_tokens=4)
    point = evaluate_config(cfg)
    assert point["schedule"]["request_distribution"]["mean_requests_per_batch"] == 2
    sim = point["simulation"]
    assert sim["cohort_source"] == "endogenous scheduler batches"
    assert sim["admission"]["slots_per_replica"] == {"pool:north": 1, "pool:south": 1}
    candidate, = sim["candidates"]
    assert candidate["emitted_output_tokens"] > 0
    assert all(set(widths) == {1} for widths in candidate["batch_width_counts_by_stage"].values())


def test_simulated_wire_uses_each_boards_own_power_budget(model):
    cfg = _width_one_handoff(model)
    for pool in cfg["pools"].values():
        pool["hardware"] = {**hardware(ranks=4), "power_limit_w": 40}
    for row in cfg["stages"]:
        row["workload"].pop("parallelism")
    cfg["links"]["wire"].update(lanes=8, lane_gbps=40)
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 8, "output_tokens": 2}], prompt_chunk_tokens=4)
    point = evaluate_config(cfg)
    assert point["results"]["feasible"]
    candidate, = point["simulation"]["candidates"]
    assert candidate["output_emissions_by_stage"]["step"] > 0
    busy = candidate["resource_busy_seconds"]
    assert 0 < busy["link:wire"] < min(busy["pool:north"], busy["pool:south"])
    assert candidate["energy_j"] == pytest.approx(candidate["service_energy_j"] + candidate["idle_energy_j"])
    cfg["transfers"][0]["overlap"] = True
    overlapped, = evaluate_config(cfg)["simulation"]["candidates"]
    assert candidate["emitted_output_tokens"] == overlapped["emitted_output_tokens"]
    assert candidate["service_energy_j"] > overlapped["service_energy_j"]
    assert candidate["energy_j"] == pytest.approx(overlapped["energy_j"], rel=1e-12)


@pytest.mark.parametrize("cached", [False, True])
def test_unreachable_handoff_reserves_standby_only(model, cached, integration_mapper):
    cfg = _width_one_handoff(model)
    cfg["options"] = {"mapper": integration_mapper}
    cfg["schedule"].pop("simulation")
    cfg["links"]["wire"].update(lanes=32, lane_gbps=45)
    for pool in cfg["pools"].values():
        # Leave room for installed standby, but not the concurrent 4.32 W wire budget.
        pool["hardware"] = {"extends": "fabric_hbm", "power_limit_w": 11, "clock_domains": {"mode": "shared"}}
    for row in cfg["stages"]:
        row["workload"].pop("parallelism")
        row["workload"]["context"] = 16
    demand = cfg["schedule"]["requests"]
    if cached:
        demand.update(prefill_fraction=0, decode_tokens=2)
    else:
        demand.update(prefill_fraction=1, decode_tokens=1, prompt_chunk_tokens=4)
    control = evaluate_config(cfg)
    cfg["transfers"][0]["overlap"] = True
    point = evaluate_config(cfg)
    assert point["results"]["feasible"] and control["results"] == point["results"]
    assert not any(point["schedule"]["link_seconds_per_batch"].values())
    assert not any(row["calls_per_batch"] for row in point["transfers"])
    # A live handoff at the same lane rate must reserve concurrent wire watts.
    demand.update(prefill_fraction=1, decode_tokens=2)
    point = evaluate_config(cfg)
    assert not point["results"]["feasible"]
    assert any("static power and serving transport reserve" in row
               for row in point["results"]["infeasibility_reasons"])


def test_simulation_charges_installed_idle_pool_without_admitting_its_route(model):
    cfg = _width_one_handoff(model)
    cfg["pools"]["south"]["replicas"] = 3
    demand = cfg["schedule"]["requests"]
    demand.update(mix=[{"prompt_tokens": 8, "output_tokens": 1}], prompt_chunk_tokens=4)
    cfg["schedule"]["simulation"].update(seed=43)
    terminal = evaluate_config(cfg)
    demand["mix"].append({"prompt_tokens": 8, "output_tokens": 2, "weight": 1e-12})
    rare = evaluate_config(cfg)
    assert terminal["cost_proxy"]["total_usd"] == rare["cost_proxy"]["total_usd"]
    no_route, = terminal["simulation"]["candidates"]
    no_arrivals, = rare["simulation"]["candidates"]
    assert no_route["arrivals"] > 0 and no_route["emitted_output_tokens"] == no_route["arrivals"]
    for key in ("arrivals", "emitted_output_tokens", "service_energy_j", "idle_energy_j", "energy_j",
                "resource_busy_seconds", "output_tokens_per_j"):
        assert no_route[key] == no_arrivals[key]
    assert no_route["resource_busy_seconds"]["pool:south"] == 0
    assert no_route["resource_busy_seconds"]["link:wire"] == 0
    assert "pool:south" not in terminal["simulation"]["admission"]["slots_per_replica"]
    assert "pool:south" not in no_route["peak_resident_requests_per_replica"]
    assert no_arrivals["peak_resident_requests_per_replica"]["pool:south"] == 0


@pytest.mark.parametrize("policy", [[], {}, False, "other"])
def test_serving_policy_type_reports_its_field(model, tmp_path, capsys, policy):
    from noblewoods.cli import main

    cfg = _width_one_handoff(model)
    cfg["schedule"]["policy"] = policy
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(cfg))
    assert main(["design", str(path)]) == 2
    error = capsys.readouterr().err.strip().splitlines()
    assert error == ["noblewoods design: error: schedule.policy must be sequential, pipeline, "
                     "layer_pipeline, mixed or speculative"]


def test_exact_sum_reports_physical_cohort_and_width_one_request(model, tmp_path, capsys):
    from noblewoods.cli import main

    cfg = _width_one_handoff(model)
    for row in cfg["stages"]:
        row["workload"].pop("batch")
    cfg["schedule"].pop("simulation")
    cfg["schedule"]["requests"].update(
        prompt_chunk_tokens=4, validate_context_sum=True,
        mix=[{"name": "small", "prompt_tokens": 4, "output_tokens": 1},
             {"name": "large", "prompt_tokens": 8, "output_tokens": 3}],
        batches=[{"width": 1, "counts": {"large": 1}},
                 {"width": 2, "counts": {"small": 1, "large": 1}}])
    design, output = tmp_path / "sum.json", tmp_path / "result.json"
    design.write_text(json.dumps(cfg))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    assert "Full request sum across 2 decode calls" in console
    assert "Full cohort sum (width 2) across 2 decode calls" in console
    assert "J/cohort exact" in console
    point = json.loads(output.read_text())
    distribution = point["schedule"]["request_distribution"]
    transfer, = point["transfers"]
    for cohort in distribution["cohorts"]:
        width = cohort["width"]
        validation = cohort["decode_trajectory"]["exact_sum_validation"]
        is_batch = width > 1
        summary = validation["cohort" if is_batch else "request"]
        assert ("request" in validation) != is_batch
        assert summary["width"] == width
        assert summary["energy_basis"] == ("full physical cohort" if is_batch else "full request")
        assert summary["exact_energy_j"] == pytest.approx(cohort["energy_j"], rel=1e-12)
        # Non-overlapped endpoints each book the shared wire during occupancy.
        seconds = sum(cohort["pool_seconds"].values()) - sum(cohort["link_seconds"].values())
        assert summary["exact_seconds"] == pytest.approx(seconds + transfer["latency_s"], rel=1e-12)


@pytest.mark.parametrize(("scope", "cap", "diagnostic"), [
    ("step", 7, "static power and serving transport reserve"),
    ("step", 13, "memory copy"),
    ("kernel", 160, "no per-kernel power breakdown"),
])
def test_split_pool_power_checks_the_transport_boundary(model, tmp_path, capsys, scope, cap, diagnostic):
    from noblewoods.cli import main

    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "max_position_embeddings": 256, "vocab_size": 96}))
    cfg = _width_one_handoff(model)
    cfg["schedule"].pop("simulation")
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 192, "output_tokens": 2}], prompt_chunk_tokens=192)
    cfg["links"]["wire"].update(lanes=32, lane_gbps=45)
    for pool in cfg["pools"].values():
        pool["hardware"] = {**hardware(), "power_limit_w": cap, "clock_domains": {"mode": "shared"}}
        if scope == "kernel":
            pool["hardware"]["power_limit_scope"] = scope
        pool["placement"] = [{"class": "kv_cache", "level": "hbm"}]
    for row in cfg["stages"]:
        row["workload"].pop("parallelism")

    design, output = tmp_path / "power.json", tmp_path / "result.json"
    design.write_text(json.dumps(cfg))
    assert main(["design", str(design), "--json-out", str(output)]) == 2
    point = json.loads(output.read_text())
    assert point["results"]["tokens_per_s"] is None and point["latency"]["ttft_s"] is None
    assert point["schedule"]["throughput_interval_s"] is None
    assert any(diagnostic in reason and f"{cap} W" in reason for reason in point["results"]["infeasibility_reasons"])
    assert diagnostic in capsys.readouterr().err


def test_scalar_and_one_class_width_two_use_the_same_batch_and_arrival_units(model, tmp_path, capsys):
    from noblewoods.cli import main

    cfg = _width_one_handoff(model)
    cfg["schedule"].pop("simulation")
    for stage in cfg["stages"]:
        stage["workload"].update(batch=2, context=8)
    cfg["schedule"]["requests"] = {"decode_tokens": 3}
    path, output = tmp_path / "graph.json", tmp_path / "result.json"

    def render():
        path.write_text(json.dumps(cfg))
        assert main(["design", str(path), "--json-out", str(output)]) == 0
        console = capsys.readouterr().out
        assert console.count("ms/batch") == 3 and "ms/request" not in console
        return json.loads(output.read_text())

    scalar = render()
    for stage in cfg["stages"]:
        stage["workload"].pop("context")
    cfg["schedule"]["requests"] = {"mix": [{"prompt_tokens": 8, "output_tokens": 3}]}
    mix = render()
    for key in ("tokens_per_s", "tokens_per_j", "tokens_per_batch", "tokens_per_arrival",
                "energy_j_per_batch", "energy_j_per_arrival"):
        assert scalar["results"][key] == pytest.approx(mix["results"][key], rel=1e-12)
    assert scalar["results"]["tokens_per_request"] == scalar["results"]["tokens_per_batch"] == 6
    assert mix["results"]["tokens_per_request"] == mix["results"]["tokens_per_arrival"] == 3
    assert scalar["schedule"]["legacy_per_request_basis"] == "batch"
    assert mix["schedule"]["legacy_per_request_basis"] == "arrival"
    for key in ("ttft_s", "tpot_s"):
        assert scalar["latency"][key] == pytest.approx(mix["latency"][key])
    for unit in ("batch", "arrival"):
        for key in ("pool_seconds", "link_seconds"):
            assert scalar["schedule"][f"{key}_per_{unit}"] == pytest.approx(mix["schedule"][f"{key}_per_{unit}"])
        for collection in ("stages", "transfers"):
            for left, right in zip(scalar[collection], mix[collection]):
                assert left[f"calls_per_{unit}"] == right[f"calls_per_{unit}"]
                assert left[f"energy_j_per_{unit}"] == pytest.approx(right[f"energy_j_per_{unit}"])
    assert scalar["schedule"]["expected_response_latency_s_per_arrival"] == pytest.approx(
        mix["schedule"]["expected_response_latency_s_per_arrival"])

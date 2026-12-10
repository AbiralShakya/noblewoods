"""End-to-end checks for named pool schedules and physical data transfer costs."""

import json
import math
from pathlib import Path

import pytest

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
    result = evaluate_config(data)
    transfer, = result["transfers"]
    # Two layers, two queues, three positions, two KV heads of width 16, K and V, BF16.
    bytes_per_layer = 2 * 3 * 2 * 16 * 2 * 2
    payload = 2 * bytes_per_layer
    assert transfer["bytes_per_call"] == payload
    assert transfer["link_seconds_per_request"] == pytest.approx(
        (transfer["latency_s"] + payload / transfer["bandwidth_bytes_per_s"]) * 0.5)
    assert transfer["link_energy_j_per_request"] == pytest.approx(payload * 8 * transfer["energy_pj_per_bit"] * 1e-12 * 0.5)
    # The target pays each opened DRAM page as well as the incremental write and path.
    tier = next(m for m in load_hw("fabric_direct_dram").memory if m.name == "dram")
    dram_hw = load_hw("fabric_direct_dram")
    write_per_bit = tier.write_energy_pj_per_bit + sum(dram_hw.link(name).energy_pj_per_bit for name in tier.link)
    # The configured single-bank SeDRAM channels each open a page for their stripe.
    assert tier.channel_interleave_bytes < tier.activation_page_bytes
    opened_pages = 2 * math.ceil(bytes_per_layer / tier.channel_interleave_bytes)
    expected_write = (payload * 8 * write_per_bit + opened_pages * tier.activation_energy_pj_per_page) * 0.5e-12
    assert transfer["target_buffer_j_per_request"] == pytest.approx(expected_write, rel=1e-6)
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
            "requests": {"decode_tokens": 1, "mix": [{"prompt_tokens": 1, "output_tokens": 1}]},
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


def test_queue_latency_and_installed_cost_use_distinct_boundaries(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 64,
        "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 64, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False,
    }))
    common = {"model": str(path), "context": 8}
    config = {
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
            "requests": {"decode_tokens": 2, "mix": [
                {"prompt_tokens": 8, "output_tokens": 2}, {"prompt_tokens": 12, "output_tokens": 3},
            ]},
            "slo": {"ttft_s": 0.01, "tpot_s": 0.01, "attainment": 0.8},
            "simulation": {"duration_s": 0.025, "arrival_rates_rps": [200, 1000],
                           "arrival_process": "regular", "max_batch_size": 2},
        },
    }
    result = evaluate_config(config)
    assert result["latency"]["ttft_s"] + result["latency"]["tpot_s"] == pytest.approx(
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


def test_shared_prefill_decode_and_simulated_shapes_use_one_cache_and_checkpoint(model, monkeypatch):
    from noblewoods import serving

    prep, decode = stage(model, "start", "pair", "prefill"), stage(model, "step", "pair", "decode")
    for row in (prep, decode):
        row["workload"].update(batch=1, context=2)
    config = {"pools": {"pair": {"hardware": hardware("fabric_speculative")}}, "stages": [prep, decode],
              "schedule": {"policy": "sequential",
                           "requests": {"decode_tokens": 2, "mix": [{"prompt_tokens": 4, "output_tokens": 2}]},
                           "simulation": {"duration_s": 0.02, "arrival_rates_rps": [200], "arrival_process": "regular",
                                          "max_batch_size": 2},
                           "slo": {"ttft_s": 10, "tpot_s": 10}}}
    prep["placement"] = [{"class": "kv_cache", "level": "hbm"}]
    captured = []
    score = serving._stage_score

    def capture(st, pool, wl, opts):
        report = score(st, pool, wl, opts)
        captured.append((st.name, wl.batch, wl.seq_len, report))
        return report

    monkeypatch.setattr(serving, "_stage_score", capture)
    result = evaluate_config(config, detail=True)
    assert result["results"]["feasible"]
    assert ("step", 2, 5) in {(name, batch, length) for name, batch, length, _ in captured}
    tiers = result["schedule"]["shared_pool_capacity"]["pair"]
    sizes = {}
    for _, _, _, report in captured:
        assert "pool_reserved_bytes" in report.options
        active = {}
        for t in report.residency:
            if t.cls == "activation" or t.is_transient:
                continue
            if t.cls == "kv_cache":
                assert t.level == "hbm"
            key = t.tensor, t.cls, t.fmt
            if key in sizes:
                assert sizes[key][0] == t.level
            sizes[key] = t.level, max(t.bytes, sizes.get(key, (None, 0))[1])
            active[t.level] = active.get(t.level, 0) + t.bytes
        for tier, counts in tiers.items():
            assert active.get(tier, 0) + report.options["pool_reserved_bytes"][tier] == counts["persistent_bytes"]
    for tier, counts in tiers.items():
        assert sum(size for level, size in sizes.values() if tier == level) == counts["persistent_bytes"]
        assert result["simulation"]["shared_pool_peak_bytes_per_rank"]["pair"][tier] <= counts["capacity_bytes"]

    decode["placement"] = [{"class": "kv_cache", "level": "sram"}]
    with pytest.raises(ValueError, match="shared tensor .*no common eligible tier"):
        evaluate_config(config)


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

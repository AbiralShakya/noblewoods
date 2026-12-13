"""End-user diagnostics, tokenizer evidence and report accounting."""

import json
import re
from pathlib import Path

import pytest
import yaml

from model_fixtures import integration_mapper
from noblewoods.cli import main
from noblewoods.design import references
from noblewoods.ir import Precision, Scenario
from noblewoods.presets import HW_DIR
from noblewoods.run import ModelSource
from noblewoods.tokenizer import verify_tokenizers
from workloads.hf import config_from_dict

pytestmark = pytest.mark.usefixtures("compact_package_mesh", "hotspot_default")


def test_run_discloses_and_reprices_package_assumptions(tmp_path, capsys):
    from test_evaluate_helpers import TOY, gemm, wl_of

    from noblewoods.default_assumptions import replaying_defaults
    from noblewoods.run import run, save_workload

    compute = [{**unit, "leakage_w": 0.1} for unit in TOY["compute"]]
    compute[0]["weight_load_pj_per_pe"] = {"bf16": 0.02}
    memory = [{**tier, "link": "wire", "io_included": False, "leakage_w": 0.1} for tier in TOY["memory"]]
    raw = {**TOY, "tech": "45nm", "compute": compute, "memory": memory,
           "clock_domains": {"mode": "shared"},
           "links": {"wire": {"lanes": 8, "derive": {"kind": "hybrid_bond_3d", "pitch_um": 4}}}}
    design = tmp_path / "hardware.yaml"
    design.write_text(yaml.safe_dump(raw))
    model = tmp_path / "ops.json"
    save_workload(wl_of([gemm("projection", 8, 32, 32)]), model)
    result = tmp_path / "run.json"
    assert main(["run", "--hw", str(design), "--model", str(model), "--sensitivity", "--json-out", str(result)]) == 0
    field = "fabric.package_wires.hybrid_bond.ground_ff"
    assert f"Default assumption {field}" in capsys.readouterr().out
    scenario, = json.loads(result.read_text())["results"]
    assert scenario["evidence_status"] == "conditional"
    row = scenario["default_assumptions"][field]
    assert row["kind"] == "default assumption"
    lower, upper = row["sensitivity"]
    assert lower["change_percent"]["tokens_per_j"] > 0 > upper["change_percent"]["tokens_per_j"]

    with replaying_defaults():
        modeled, = run(design, str(model), [], options={"link_activity": "derived"})["results"]
    activity = modeled["default_assumptions"]["workload.link_activity.weight.bf16"]
    assert activity["conditional"]
    lower, upper = activity["sensitivity"]
    assert lower["change_percent"]["tokens_per_j"] > 0 > upper["change_percent"]["tokens_per_j"]


def _model(path, *, eos=2, limit=128, layers=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64,
        "intermediate_size": 128, "num_hidden_layers": layers, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 64, "max_position_embeddings": limit,
        "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": eos, "tie_word_embeddings": False,
    }
    path.write_text(json.dumps(data))
    return path


def _tokenizer(path, token="!"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": {"type": "BPE", "vocab": {token: 0, "</s>": 2}, "merges": []}}))


def _config(tmp_path, workload, hardware="fabric_hbm"):
    path = tmp_path / "design.yaml"
    path.write_text(yaml.safe_dump({"hardware": hardware, "workload": workload}))
    return path


def _command(path, *args):
    return main(["design", str(path), *args])


def _small_fabric(preset):
    # Keep the memory devices and independent clocks. One active SRAM port per
    # region needs fewer installed FIFO lanes than the full-width presets.
    return {"extends": preset, "tiers": [
        {"name": name, "active_banks_per_region": 1,
         "source": "Design: one active SRAM macro port per region for a small decoder."}
        for name in ("local", "sram")
    ]}


def _tied_inkling():
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text", "torch_dtype": "bfloat16",
            "hidden_size": 256, "num_hidden_layers": 1, "vocab_size": 64,
            "tie_word_embeddings": True, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "local_layer_ids": [], "sliding_window_size": 32, "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 1, "n_routed_experts": 2, "num_experts_per_tok": 1,
            "intermediate_size": 64, "loop_config": {
                "core_start": 0, "core_end": 1, "num_passes": 1, "gate_rank": 16,
            },
        },
    }


def test_design_rejects_score_width_above_tied_embedding_rows(tmp_path, capsys):
    model = _tied_inkling()
    model["text_config"]["unpadded_vocab_size"] = 80
    (tmp_path / "model.json").write_text(json.dumps(model))
    path = _config(tmp_path, {"model": "model.json", "phase": "decode", "context": 8, "batch": 1})
    out = tmp_path / "result.json"
    assert _command(path, "--json-out", str(out)) == 2
    console = capsys.readouterr()
    assert ("text_config.unpadded_vocab_size must be a positive integer no greater than "
            "text_config.vocab_size (64); got 80") in console.err
    assert "Traceback" not in console.err
    assert not out.exists()


@pytest.mark.parametrize("field,value", [
    ("unpadded_vocab_size", 0), ("unpadded_vocab_size", -1), ("unpadded_vocab_size", 32.5),
    ("unpadded_vocab_size", "32"), ("unpadded_vocab_size", True), ("unpadded_vocab_size", None),
    ("vocab_size", 0), ("vocab_size", 64.5), ("vocab_size", False),
])
def test_config_rejects_invalid_vocabulary_widths(field, value):
    model = _tied_inkling()
    model["text_config"][field] = value
    with pytest.raises(ValueError, match=rf"text_config\.{field} must be a positive integer"):
        config_from_dict(model, strict=True)


@pytest.mark.parametrize("unpadded,expected", [(48, 48), (None, 64)])
def test_tied_head_scores_only_valid_rows_of_stored_table(tmp_path, unpadded, expected):
    model = _tied_inkling()
    if unpadded is not None:
        model["text_config"]["unpadded_vocab_size"] = unpadded
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    source = ModelSource(str(path))
    assert source.model_config().score_vocab_size == expected
    work = source.workload(Scenario("decode", 1, 8, precision=Precision(weights="int8")))
    head = next(op for op in work.ops if op.name == "lm_head")
    weight = next(access for access in head.accesses if access.tensor.name == "embed_tokens")
    assert head.n == work.meta["sampling"]["vocabulary"] == expected
    assert weight.tensor.bytes == 64 * 256
    assert weight.read_bytes == expected * 256


def test_prefill_only_rejects_partial_requests_and_reports_prompt_denominator(tmp_path, capsys):
    _model(tmp_path / "model.json", layers=1)
    path, out = tmp_path / "design.yaml", tmp_path / "full.json"
    cfg = {
        "pools": {"front": {"hardware": "fabric_edge"}},
        "stages": [{"name": "prepare", "pool": "front", "workload": {
            "model": "model.json", "phase": "prefill", "context": 32, "batch": 1,
        }}],
        "schedule": {"policy": "pipeline", "requests": {"prefill_fraction": 1},
                     "slo": {"ttft_s": 0.01}},
    }
    path.write_text(yaml.safe_dump(cfg))
    assert _command(path, "--json-out", str(out)) == 0
    data = json.loads(out.read_text())
    latency = data["latency"]
    stage, = data["stages"]
    thermal = stage["constraints"]["thermal"]
    assert thermal["source"]["backend"] == "hotspot"
    assert thermal["status"] == "within modeled junction limit"
    assert thermal["board_power_w_per_rank"] < 60
    # Each crossing carries min(MXU operand intake, SRAM port supply); the supply
    # is the smaller term here. Eight regions of 32 (local) or 64 (sram) 64-bit
    # ports at 0.512 GHz give 1048.6 or 2097.2 GB/s. One 8 B lane at the 0.39 GHz
    # consumer clock carries 3.12 GB/s, so 337 and 673 lanes are installed. Idle
    # payload words are gated, so the catalog preset stays within its 60 W board.
    def sram_fifo_widths(stage):
        return {bank["endpoints"][1]: (bank["word_bytes"], bank["parallel_words"])
                for bank in stage["constraints"]["clock_domains"]["crossings"]
                if bank["endpoints"][0] == "compute:mxu" and bank["style"] == "pipelined_async_fifo"
                and bank["endpoints"][1] in ("controller:local", "controller:sram")}

    assert sram_fifo_widths(stage) == {"controller:local": (8, 337), "controller:sram": (8, 673)}
    assert latency["ttft_s"] == stage["seconds_per_call"]
    assert latency["service_classes"] == [
        {"name": "modeled request", "fraction": 1, "ttft_s": latency["ttft_s"], "tpot_s": None, "meets_slo": True}
    ]
    assert data["results"]["tokens_per_request"] == 32
    assert data["results"]["tokens_per_s"] == 32 / stage["seconds_per_call"]
    assert latency["slo_tokens_per_s"] == data["results"]["tokens_per_s"]
    assert latency["slo_token_kind"] == data["results"]["token_kind"] == "prompt"
    assert not latency["first_token_includes_prefill_and_handoff"]
    console = capsys.readouterr().out
    assert f"TTFT {latency['ttft_s'] * 1000:.3f} ms ({latency['ttft_basis']})" in console
    match = re.search(r"SLO-constrained throughput ([\d,.]+) prompt tokens/s", console)
    assert match and float(match[1].replace(",", "")) == pytest.approx(latency["slo_tokens_per_s"], abs=0.00501)

    for fraction in (0.5, 0):
        cfg["schedule"]["requests"]["prefill_fraction"] = fraction
        path.write_text(yaml.safe_dump(cfg))
        rejected = tmp_path / "rejected.json"
        assert _command(path, "--json-out", str(rejected)) == 2
        assert "schedule.requests.prefill_fraction must be 1 for a prefill-only graph" in capsys.readouterr().err
        assert not rejected.exists()


def test_fresh_and_cached_slo_uses_conditional_service_times(tmp_path, capsys, integration_mapper):
    _model(tmp_path / "model.json", layers=1)
    path, out = tmp_path / "design.yaml", tmp_path / "result.json"
    cfg = {
        "options": {"mapper": integration_mapper},
        "pools": {"front": {"hardware": _small_fabric("fabric_edge")},
                  "back": {"hardware": _small_fabric("fabric_hbm")}},
        "stages": [
            {"name": name, "pool": pool, "workload": {"model": "model.json", "phase": phase, "context": 8}}
            for name, pool, phase in (("prompt", "front", "prefill"), ("generate", "back", "decode"))
        ],
        "links": {"wire": {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 20, "length_mm": 100}},
        "transfers": [{"from": "prompt", "to": "generate", "tensor": "kv_cache", "link": "wire"}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "prefill_fraction": 1}},
    }

    def run():
        path.write_text(yaml.safe_dump(cfg))
        assert _command(path, "--json-out", str(out)) == 0
        return json.loads(out.read_text()), capsys.readouterr().out

    full, _ = run()
    prefill, decode = full["stages"]
    assert prefill["feasible"] is decode["feasible"] is True
    for stage, budget in ((prefill, 60), (decode, 160)):
        thermal = stage["constraints"]["thermal"]
        assert thermal["source"]["backend"] == "hotspot"
        assert thermal["board_power_w_per_rank"] < budget
    assert full["results"]["feasible"] is None
    assert full["thermal"]["status"] == "unqualified joint schedule"
    handoff, = full["transfers"]
    cached_ttft = decode["seconds_per_call"]
    fresh_ttft = cached_ttft + prefill["seconds_per_call"] + handoff["seconds_per_request"]
    assert handoff["seconds_per_request"] > 0
    assert full["latency"]["ttft_s"] == pytest.approx(fresh_ttft)

    for fraction in (0.5, 1e-16):
        cfg["schedule"]["requests"]["prefill_fraction"] = fraction
        cfg["schedule"]["slo"] = {"ttft_s": cached_ttft + 0.75 * (fresh_ttft - cached_ttft)}
        result, console = run()
        latency = result["latency"]
        fresh, cached = latency["service_classes"]
        assert fresh["name"] == "fresh prompt" and cached["name"] == "cached prefix"
        assert (fresh["fraction"], cached["fraction"]) == (fraction, 1 - fraction)
        assert fresh["ttft_s"] == pytest.approx(fresh_ttft)
        assert cached["ttft_s"] == pytest.approx(cached_ttft)
        assert latency["ttft_s"] == pytest.approx(fraction * fresh_ttft + (1 - fraction) * cached_ttft)
        assert latency["ttft_s"] < cfg["schedule"]["slo"]["ttft_s"]
        assert cached["ttft_s"] < cfg["schedule"]["slo"]["ttft_s"] < fresh["ttft_s"]
        assert fresh["meets_slo"] is None and cached["meets_slo"] is None
        assert latency["slo_attainment"] is None
        assert latency["slo_tokens_per_s"] is None
        assert f"TTFT {latency['ttft_s'] * 1000:.3f} ms" in console
        assert f"({latency['ttft_basis']})" in console
        assert "SLO-constrained throughput unverified" in console
        assert latency["slo_token_kind"] == "output"

    cfg["schedule"]["requests"]["prefill_fraction"] = 0.5
    cfg["schedule"]["slo"]["attainment"] = 0.75
    result, _ = run()
    assert result["latency"]["slo_attainment"] is None
    assert result["latency"]["slo_tokens_per_s"] is None
    assert result["latency"]["slo_eligible"] is None

    cfg["schedule"]["requests"]["prefill_fraction"] = 0
    result, _ = run()
    latency = result["latency"]
    only, = latency["service_classes"]
    assert only["name"] == "cached prefix" and only["fraction"] == 1
    assert only["ttft_s"] == pytest.approx(cached_ttft)
    assert latency["slo_attainment"] is None


def test_normal_design_outputs_physical_paths_and_model_context(tmp_path, capsys, monkeypatch, compact_package_mesh):
    from noblewoods.thermal_stack import DEFAULTS

    # These assertions concern the exposed ledgers and sensitivities. A four-cell
    # starting mesh allows HotSpot to refine the grid in the qualification solve.
    _, basis = DEFAULTS["grid_short_side"]
    monkeypatch.setitem(DEFAULTS, "grid_short_side", (4, basis))
    _model(tmp_path / "model.json", layers=1)
    cfg = _config(tmp_path, {"model": "model.json", "context": 8, "parallelism": {"tp": 2}},
                  _small_fabric("fabric_hbm"))
    out = tmp_path / "result.json"
    assert _command(cfg, "--sensitivity", "--json-out", str(out)) == 0
    result = json.loads(out.read_text())
    console = capsys.readouterr().out
    assert "batch 1 | context 8 | 2/4 ranks" in console
    assert "tokens/s" in console
    assert "inter-package link per rank" in console
    assert "unverified at the declared process nodes" in console
    assert result["hardware"]["link_circuits"]["fabric_between"]["reference_requirements"]["reach_mm"] == 1000
    assert "Clock domain @compute:mxu" in console and "Clock domain @compute:vpu" in console
    domains = result["constraints"]["clock_domains"]["domains"]
    assert any(row["binding_resources"] for row in domains.values())
    assert "compute.vpu.pipeline_depth_cycles" in console
    assert "compute.vpu.pipeline_depth_cycles" in result["fixed_operation_time"]["pipeline_fill_drain"]["missing"]
    issue = result["hardware"]["logic"]["exponential_issue"]
    assert f"Exponential issue per chip  {issue['operations_per_s_per_rank'] / 1e9:,.2f} Gexp/s" in console
    constraints = result["constraints"]
    assert constraints["collective_path_per_rank"]["fabric_between"]["energy_j"] > 0
    key = "attachments.scaleup_board.endpoint_budget.latency_ns"
    assumption = result["default_assumptions"][key]
    assert assumption["kind"] == "default assumption" and assumption["basis"] in console
    assert result["results"]["evidence_status"] == "conditional"
    low, high = assumption["sensitivity"]
    assert (low["value"], high["value"]) == (500, 2000)
    assert low["change_percent"]["tokens_per_s"] > 0
    assert high["change_percent"]["tokens_per_s"] < 0
    energy = result["default_assumptions"]["attachments.scaleup_board.endpoint_budget.energy"]
    assert energy["basis"] in console
    assert [arm["value"] for arm in energy["sensitivity"]] == [1.5, 6]
    assert energy["sensitivity"][0]["change_percent"]["tokens_per_j"] > 0
    cheaper, dearer = result["default_assumptions"]["cost.wafers.45.wafer_cost_usd"]["sensitivity"]
    assert cheaper["change_percent"]["installed_usd"] < 0 < dearer["change_percent"]["installed_usd"]
    assert cheaper["change_percent"]["tokens_per_s"] == dearer["change_percent"]["tokens_per_s"] == 0
    for name, cap in constraints["capacity_bytes"].items():
        assert cap["used"] == sum(constraints["resident_bytes_by_class"].get(name, {}).values())
        assert cap["required"] == cap["used"] + cap["reserved_scratch"] + cap["reserved_staging"]


def test_infeasible_power_refuses_console_rates_but_records_reason(tmp_path, capsys):
    _model(tmp_path / "model.json")
    cfg = _config(tmp_path, {"model": "model.json", "context": 8},
                  hardware={"extends": "fabric_hbm", "power_limit_w": 1})
    out = tmp_path / "result.json"
    assert _command(cfg, "--json-out", str(out)) == 2
    read = capsys.readouterr()
    assert not read.out
    assert "operating point unverified after clock search" in read.err
    assert "static power" in read.err and "1 W" in read.err
    assert "at the tested shared clock" in read.err
    result = json.loads(out.read_text())
    assert not result["results"]["feasible"]
    assert result["results"]["metrics_scope"] == "nominal counterfactual"
    assert result["constraints"]["thermal"]["operating_point_qualification"] == "unverified search"
    assert result["constraints"]["infeasibility_reasons"]


def test_yaml_parser_reports_file_line_and_column(tmp_path, capsys):
    path = tmp_path / "malformed.yaml"
    path.write_text("hardware: [\n")
    assert _command(path) == 2
    out = capsys.readouterr()
    assert "malformed.yaml:2:1" in out.err and "Traceback" not in out.err


@pytest.mark.parametrize(
    "change, field",
    [({"batch": 1.9}, "batch"), ({"context": 99.9}, "context"), ({"parallelism": {"tp": 4.9}}, "parallelism.tp")],
)
def test_fractional_workload_fields_are_not_truncated(tmp_path, capsys, change, field):
    _model(tmp_path / "model.json")
    cfg = _config(tmp_path, {"model": "model.json", "context": 8, **change})
    assert _command(cfg) == 2
    assert f"workload.{field} must be a positive integer" in capsys.readouterr().err


def test_context_limit_is_enforced_without_emitting_a_warning(tmp_path, capsys):
    _model(tmp_path / "model.json", limit=16)
    cfg = _config(tmp_path, {"model": "model.json", "context": 17})
    assert _command(cfg) == 2
    out = capsys.readouterr()
    assert not out.out
    assert "workload.context requests 17 tokens" in out.err and "supports 16" in out.err
    assert "RuntimeWarning" not in out.err


def test_routing_file_is_relative_to_design_and_changes_expert_selection(tmp_path, capsys):
    folder = tmp_path / "cases"
    model = _model(folder / "model.json")
    config = json.loads(model.read_text())
    config.update(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], num_experts=4,
                  num_experts_per_tok=1, moe_intermediate_size=32, head_dim=16)
    model.write_text(json.dumps(config))
    (folder / "router.yaml").write_text("0: [0.05, 0.05, 0.2, 0.7]\n")
    cfg = _config(folder, {"model": "./model.json", "context": 8, "build": {"expert_probs": "router.yaml"}},
                  hardware={"extends": "fabric_hbm", "tiers": [{"name": "sram", "classes": ["weight"]}]})
    data = yaml.safe_load(cfg.read_text())
    data["placement"] = [
        {"tensor": "L0.moe.experts.*", "experts": "hot:1", "level": "sram"},
        {"tensor": "L0.moe.experts.*", "experts": "cold:1", "level": "hbm"},
    ]
    cfg.write_text(yaml.safe_dump(data))
    out = tmp_path / "result.json"
    assert _command(cfg, "--detail", "--json-out", str(out)) == 0
    result = json.loads(out.read_text())
    assert "supplied routing probabilities" in result["workload"]["expert_routing"]
    assert "Routed layer-expert placements" in capsys.readouterr().out
    hot = [record for record in result["report"]["residency"]
           if record["level"] == "sram" and "#expert=" in record["tensor"]]
    assert hot and all(record["tensor"].endswith("#expert=3") for record in hot)
    assert result["constraints"]["expert_layer_assignments_by_tier"] == {"sram": 1, "hbm": 3}


def test_explicit_placement_cannot_override_physical_class(tmp_path, capsys):
    _model(tmp_path / "model.json")
    cfg = _config(tmp_path, {"model": "model.json", "context": 8})
    data = yaml.safe_load(cfg.read_text())
    data["hardware"] = {"extends": "fabric_hbm",
                        "tiers": [{"name": "sram", "classes": ["activation", "kv_cache", "recurrent_state"]}]}
    data["placement"] = [{"class": "weight", "level": "sram"}]
    cfg.write_text(yaml.safe_dump(data))
    assert _command(cfg) == 2
    assert "eligible" in capsys.readouterr().err
    data["placement"] = [{"class": "weight", "levels": ["sram", "hbm"]}]
    cfg.write_text(yaml.safe_dump(data))
    out = tmp_path / "result.json"
    assert _command(cfg, "--json-out", str(out)) == 0
    result = json.loads(out.read_text())
    assert result["constraints"]["resident_bytes_by_class"].get("sram", {}).get("weight", 0) == 0
    assert result["constraints"]["resident_bytes_by_class"]["hbm"]["weight"] > 0


@pytest.mark.parametrize("mode", ["--list", "--catalog"])
def test_catalog_groups_match_installed_systems_and_console(mode, tmp_path, capsys):
    path = tmp_path / "catalog.json"
    assert main(["design", mode, "--json-out", str(path)]) == 0
    catalog = json.loads(path.read_text())
    output = capsys.readouterr().out
    ref_text, example_text = output.split("Exploratory examples\n")
    example_text = example_text.partition("Memory technology and supported attachments")[0]
    ref_rows = [line.split()[0] for line in ref_text.splitlines() if line.startswith("  ")]
    example_rows = [line.split()[1] for line in example_text.splitlines() if line.startswith("  Template ")]
    assert ref_rows == references() == sorted(catalog["reference_systems"])
    assert example_rows == sorted(catalog["exploratory_examples"])
    assert set(ref_rows).isdisjoint(example_rows)
    assert "fabric_hbm" in ref_rows and "fabric_speculative" in example_rows

    for config_path in HW_DIR.glob("fabric_*.yaml"):
        config = yaml.safe_load(config_path.read_text())
        group = {"reference": "reference_systems", "exploratory": "exploratory_examples"}
        assert catalog[group[config.get("classification", "reference")]][config_path.stem] == config
    assert set(ref_rows + example_rows) == {p.stem for p in HW_DIR.glob("fabric_*.yaml")}
    if mode == "--catalog":
        assert "hbm4_36gb" in output and "banked_45nm" in output


@pytest.mark.parametrize("name,classification", [("fabric_hbm", "reference"), ("fabric_speculative", "exploratory")])
def test_catalog_systems_remain_copyable_and_resolvable(name, classification, tmp_path, capsys):
    assert main(["design", "--show", name]) == 0
    config = yaml.safe_load(capsys.readouterr().out)
    assert config["name"] == name and config.get("classification", "reference") == classification
    path = _config(tmp_path, {"model": "unused"}, hardware={"extends": name})
    result_path = tmp_path / "inspection.json"
    assert _command(path, "--inspect", "--json-out", str(result_path)) == 0
    assert json.loads(result_path.read_text())["fabric"]["classification"] == classification


def test_full_acceptance_uses_catchup_branch_for_console_and_json(tmp_path, capsys):
    _model(tmp_path / "model.json")
    _model(tmp_path / "drafter" / "model.json")
    _tokenizer(tmp_path / "tokenizer.json")
    draft_tokenizer = tmp_path / "drafter" / "tokenizer.json"
    _tokenizer(draft_tokenizer)
    tokenizer = draft_tokenizer.read_text()
    mismatched = json.loads(tokenizer)
    mismatched["model"]["vocab"]["!"] = 3
    draft_tokenizer.write_text(json.dumps(mismatched))
    cfg = tmp_path / "design.yaml"
    cfg.write_text(yaml.safe_dump({
        "pools": {"paired": {"hardware": "fabric_speculative", "parallelism": {"tp": 2}}},
        "stages": [
            {"name": "propose", "pool": "paired",
             "workload": {"model": "drafter/model.json", "context": 8},
             "placement": [{"class": "weight", "level": "sram"}]},
            {"name": "check", "pool": "paired",
             "workload": {"model": "model.json", "context": 8}},
        ],
        "schedule": {"policy": "speculative", "draft": "propose", "verifier": "check",
                     "lookahead": 2, "acceptance": 1},
    }))
    out = tmp_path / "result.json"
    args = ("--detail", "--json-out", str(out))
    assert _command(cfg, *args) == 2
    diagnostic = capsys.readouterr().err
    assert diagnostic.startswith("noblewoods design: error: speculative tokenizer mismatch:")
    assert "different IDs" in diagnostic
    assert len(diagnostic.splitlines()) == 1
    assert not out.exists()

    draft_tokenizer.write_text(tokenizer)
    assert _command(cfg, *args) == 0
    result = json.loads(out.read_text())
    assert result["schedule"]["tokenizer"]["status"] == "verified"
    assert result["schedule"]["catchup_probability"] == 1
    rates = result["results"]
    assert rates["energy_j_per_request"] == pytest.approx(
        result["detail"]["draft_with_catchup"]["system_energy_j"] + result["detail"]["verify"]["system_energy_j"])
    assert rates["tokens_per_j"] is None
    assert rates["energy_j_per_request"] == pytest.approx(rates["tokens_per_request"] / rates["nominal_tokens_per_j"])
    assert result["stages"][0]["constraints"]["resident_bytes_by_class"]["sram"]["weight"] > 0
    console = capsys.readouterr().out
    assert "Serving graph" in console and "propose on paired" in console
    branches = result["stages"][0]["constraints"]["physical_floor"]["branches"]
    assert set(branches) == {"with_catchup"}
    branch = branches["with_catchup"]
    assert branch["time_unit"] == "draft branch"
    assert branch["calls_in_branch"] == 3
    assert 0 < branch["seconds"] <= branch["evaluated_seconds"] == result["detail"]["draft_with_catchup"]["step_time_s"]
    assert f"{branch['seconds']:.9g} s per draft branch" in console


def test_unknown_tokenizer_requires_conditional_assertion(tmp_path):
    draft = ModelSource(str(_model(tmp_path / "draft" / "config.json")))
    target = ModelSource(str(_model(tmp_path / "target" / "config.json")))
    with pytest.raises(ValueError, match="tokenizer identity unavailable"):
        verify_tokenizers(draft, target)
    assert verify_tokenizers(draft, target, assume_compatible=True)["status"] == "asserted"


@pytest.mark.parametrize("different_asset", [True, False])
def test_known_tokenizer_mismatch_cannot_be_overridden(tmp_path, different_asset):
    draft = ModelSource(str(_model(tmp_path / "draft" / "config.json")))
    target = ModelSource(str(_model(tmp_path / "target" / "config.json", eos=2 if different_asset else 9)))
    _tokenizer(tmp_path / "draft" / "tokenizer.json")
    _tokenizer(tmp_path / "target" / "tokenizer.json", token="?" if different_asset else "!")
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        verify_tokenizers(draft, target, assume_compatible=True)


def test_inspect_graph_lists_each_pool_and_its_capacity(tmp_path, capsys):
    design = tmp_path / "graph.yaml"
    design.write_text(yaml.safe_dump({
        "pools": {"prompt": {"hardware": "fabric_hbm"}, "decode": {"hardware": "fabric_edge"}},
        "stages": [], "schedule": {"policy": "pipeline"},
    }))
    out = tmp_path / "hardware.json"
    assert _command(design, "--inspect", "--json-out", str(out)) == 0
    hardware = json.loads(out.read_text())
    assert set(hardware["pools"]) == {"prompt", "decode"}
    assert {"hbm", "lpddr"} <= {name for pool in hardware["pools"].values() for name in pool["fabric"]["memory"]}
    console = capsys.readouterr().out
    assert "Pool prompt" in console and "Pool decode" in console
    assert "Pin peak" in console and "Intake" in console and "Binding limit" in console


def test_direct_dram_assumptions_agree_between_console_and_json(tmp_path, capsys):
    _model(tmp_path / "model.json")
    config = _config(tmp_path, {"model": "model.json", "context": 8}, "fabric_direct_dram")
    json_path = tmp_path / "report.json"
    inspected = _command(config, "--inspect", "--json-out", str(json_path))
    assert inspected == 0
    inspection = json.loads(json_path.read_text())
    inspection_console = capsys.readouterr().out
    assert _command(config, "--json-out", str(json_path)) == 0
    evaluated = json.loads(json_path.read_text())
    evaluation_console = capsys.readouterr().out
    thermal = evaluated["constraints"]["thermal"]
    assert evaluated["results"]["feasible"] is True
    assert thermal["source"]["backend"] == "hotspot"
    assert thermal["board_power_w_per_rank"] < 160
    assert inspection["fabric"]["classification"] == evaluated["hardware"]["classification"] == "exploratory"
    assert "Design classification  exploratory" in inspection_console
    assert "Design classification  exploratory" in evaluation_console
    for console in (inspection_console, evaluation_console):
        assert "forwarded clock" in console and "receiver deskew" in console
    for key in ("memory.bonded_dram.organization.component_density_gib",
                "attachments.hybrid_sedram.lumped_endpoint.load_ff",
                "memory.energy_budgets.core.read_pj_per_dq_bit"):
        inspected_row = inspection["default_assumptions"][key]
        evaluated_row = evaluated["default_assumptions"][key]
        for field in ("value", "unit", "basis"):
            assert inspected_row[field] == evaluated_row[field]
        line = (f"Default assumption {key} = {inspected_row['value']:g} "
                f"{inspected_row['unit']}. {inspected_row['basis']}")
        assert line in inspection_console and line in evaluation_console

def test_serving_graph_cli_exposes_stages_transfer_and_binding(tmp_path, capsys):
    _model(tmp_path / "model.json")
    workload = {"model": "model.json", "context": 8}
    design = tmp_path / "graph.yaml"
    design.write_text(yaml.safe_dump({
        "pools": {"prompt": {"hardware": "fabric_hbm"}, "generate": {"hardware": "fabric_hbm"}},
        "stages": [{"name": "prefill", "pool": "prompt", "workload": {**workload, "phase": "prefill"}},
                   {"name": "decode", "pool": "generate", "workload": {**workload, "phase": "decode"}}],
        "links": {"cache": {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 45, "length_mm": 50}},
        "transfers": [{"from": "prefill", "to": "decode", "tensor": "kv_cache", "link": "cache"}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2}},
    }))
    out = tmp_path / "result.json"
    assert _command(design, "--json-out", str(out)) == 0
    result = json.loads(out.read_text())
    console = capsys.readouterr().out
    assert result["kind"] == "serving_graph"
    assert result["results"]["tokens_per_request"] == 2
    assert result["transfers"][0]["bytes_per_call"] > 0
    assert "prefill → decode over cache" in console
    assert "Binding resource" in console and result["binding"] in console
    assert "Pool prompt (replicas: 1)" in console and "Pool generate (replicas: 1)" in console
    for pool in result["hardware"]["pools"].values():
        band = pool["fabric"]["memory"]["hbm"]["bandwidth"]
        assert f"logic intake {band['weight_port_bytes_per_s'] / 1e9:,.1f} GB/s" in console


def test_rejects_nested_nonfinite_report_before_writing(tmp_path, capsys, monkeypatch):
    from noblewoods import design

    monkeypatch.setattr(design, "evaluate_config", lambda *args, **kwargs: {"schedule": {"times": [float("inf")]}})
    out = tmp_path / "result.json"
    out.write_text("{}")
    assert _command(tmp_path / "design.yaml", "--json-out", str(out)) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "result.schedule.times[0]: number must be finite" in captured.err
    assert out.read_text() == "{}"


@pytest.mark.parametrize(("suffix", "config"), [
    ("yaml", "hardware: fabric_hbm\noptions: {mapper_options: {values: [.nan]}}\n"),
    ("json", '{"hardware": "fabric_hbm", "options": {"mapper_options": {"values": [1e999]}}}'),
])
def test_rejects_nonfinite_nested_config_with_or_without_output(tmp_path, capsys, suffix, config):
    path = tmp_path / f"design.{suffix}"
    path.write_text(config)
    out = tmp_path / "result.json"
    for extra in ((), ("--json-out", str(out)), ("--detail", "--json-out", str(out))):
        assert _command(path, *extra) == 2
        captured = capsys.readouterr()
        assert not captured.out and not out.exists()
        assert "options.mapper_options.values[0]: number must be finite" in captured.err


def test_speculation_preserves_unpriced_energy(tmp_path):
    from noblewoods.design import evaluate_config

    model = _model(tmp_path / "model.json")
    profile = Path(__file__).resolve().parents[1] / "validation/gpu/design/a100_pcie_80gb.yaml"
    workload = {"model": str(model), "batch": 1, "context": 8,
                "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
    result = evaluate_config({
        "pools": {"paired": {"hardware": str(profile)}},
        "stages": [{"name": name, "pool": "paired", "workload": workload} for name in ("propose", "check")],
        "schedule": {"policy": "speculative", "draft": "propose", "verifier": "check",
                     "lookahead": 2, "acceptance": 0.5, "assume_compatible_tokenizers": True},
    }, detail=True)
    assert result["results"]["tokens_per_s"] > 0
    assert result["results"]["energy_j_per_request"] is None
    constraints = result["stages"][0]["constraints"]
    assert constraints["energy_j_per_rank"] is None
    assert set(constraints["branches"]) == {"with_catchup", "without_catchup"}
    assert all(branch["energy_j_per_rank"] is None for branch in constraints["branches"].values())
    assert result["detail"]["draft_round"]["system_energy_j"] is None


def test_speculative_cli_reports_committed_tokens_and_tiny_rates(capsys):
    from noblewoods.cli import _print_serving_result

    _print_serving_result({
        "results": {"feasible": True, "token_kind": "output", "tokens_per_s": 0.000123,
                    "tokens_per_j": 0.000034, "tokens_per_request": 4.25},
        "schedule": {"policy": "speculative", "expected_request_latency_s": 100,
                     "sequences_per_round": 2, "catchup_probability": 0.0625},
        "binding": "stage verify", "stages": [], "transfers": [],
    })
    console = capsys.readouterr().out
    assert "0.000123 tokens/s (output tokens)" in console and "3.4e-05 tokens/J" in console
    assert "4.2500 tokens/round across 2 sequences" in console and "6.2500%" in console


def test_unknown_intake_keeps_timing_tier_weight_eligible(capsys):
    from noblewoods.cli import _print_weight_delivery

    _print_weight_delivery({"gddr": {"bandwidth": {"device_peak_bytes_per_s": 2e9,
        "device_stream_bytes_per_s": 1e9, "weight_port_bytes_per_s": None,
        "effective_weight_bytes_per_s": None, "binding": "end-to-end limit unknown"}}})
    console = capsys.readouterr().out
    assert "gddr weight delivery" in console and "logic intake unavailable" in console
    assert "effective rate unavailable" in console and "weight placement ineligible" not in console


def test_speculative_floor_prints_each_branch_mapped_time(capsys):
    from noblewoods.cli import _print_floor_constraints

    branches = {
        "normal": {"seconds": 0.002, "evaluated_seconds": 0.003,
                   "limiting_resource": "memory:sram", "resources": {}},
        "with_catchup": {"seconds": 0.004, "evaluated_seconds": 0.006,
                         "limiting_resource": "memory:sram", "resources": {}},
    }
    _print_floor_constraints({"physical_floor": {"branches": branches}}, mapped_seconds=0.005)
    text = capsys.readouterr().out
    for label, branch in branches.items():
        label = label.replace("_", " ")
        assert f"Mapped call ({label})    {branch['evaluated_seconds']:.9g} s" in text
        assert f"Physical floor ({label}) {branch['seconds']:.9g} s" in text
    assert "Mapped call    0.005" not in text


def test_worker_pool_process_warnings_stay_out_of_design_diagnostics(monkeypatch):
    import warnings
    from pathlib import Path

    import joblib

    from noblewoods import design

    tracker = Path(joblib.__file__).parent / "externals" / "loky" / "backend" / "resource_tracker.py"

    def evaluate(data, root, detail):
        warnings.warn_explicit("resource_tracker: process died unexpectedly", UserWarning, str(tracker), 1)
        warnings.warn("declared input outside its characterized range", UserWarning)
        return {"kind": "inference", "results": {"feasible": True}}

    monkeypatch.setattr(design, "_evaluate_config", evaluate)
    result = design.evaluate_config({"hardware": "fabric_hbm"})
    assert result["diagnostics"] == ["declared input outside its characterized range"]

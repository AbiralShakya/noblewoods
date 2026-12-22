"""Training boundary checks through the shared design evaluator."""
import json
import math
from pathlib import Path

import pytest
import yaml

from vlsr.cli import main
from priced_inputs import priced
from vlsr.design import evaluate_config
from vlsr.mappers.accelforge import accelforge_available

try:
    from vlsr.engine_behaviour import ENGINE_BEHAVIOUR
except ImportError:       # an engine without the version module predates every numbered change
    ENGINE_BEHAVIOUR = 1

# Since engine behaviour 5 a residual add's backward hands one gradient to both inputs. The training reference has two
# adds in each of two layers, and each microbatch holds 1 sequence x 16 tokens x 256 wide x 2 bytes.
SHARED_RESIDUAL_BYTES = 4 * (1 * 16 * 256 * 2) if ENGINE_BEHAVIOUR >= 5 else 0

DESIGNS = Path(__file__).resolve().parents[1] / "examples" / "design"


def declaration(tmp_path, **changes):
    data = json.loads((DESIGNS / "models" / "dense_training.json").read_text())
    data.update(hidden_size=16, intermediate_size=24, vocab_size=33, **changes)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(data))
    return {"hardware": "fabric_hbm", "workload": {"model": str(path), "phase": "train", "optimizer": "adamw",
            "batch": 2, "context": 1, "build": {"attention_impl": "dense_masked"}}}


def write_design(tmp_path, cfg):
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("build,field", [
    ({"score_fmt": []}, "score_fmt"), ({"score_fmt": "int64"}, "score_fmt"), ({"score_fmt": None}, "score_fmt"),
    ({"attention_impl": []}, "attention_impl"), ({"muon_ns_iterations": True}, "muon_ns_iterations"),
])
def test_validate_build_before_evaluation(tmp_path, build, field, monkeypatch):
    cfg = declaration(tmp_path)
    cfg["workload"]["build"] = build
    monkeypatch.setattr("vlsr.design.run_point", lambda *args, **kwargs: pytest.fail("entered evaluator"))
    with pytest.raises(ValueError, match=rf"workload\.build\.{field}"):
        evaluate_config(cfg)


@pytest.mark.parametrize("change,field", [
    ({"num_key_value_heads": 3}, "workload.model.num_key_value_heads"),
    ({"num_key_value_heads": 0}, "workload.model.num_key_value_heads"),
    ({"head_dim": 3}, "workload.model.head_dim"),
    ({"head_dim": []}, "workload.model.head_dim"),
    ({"partial_rotary_factor": .75}, "workload.model.head_dim"),
    ({"torch_dtype": "int8"}, "workload.model.torch_dtype"),
])
def test_invalid_geometry_and_resolved_formats(tmp_path, change, field, monkeypatch):
    cfg = declaration(tmp_path, **change)
    monkeypatch.setattr("vlsr.design.run_point", lambda *args, **kwargs: pytest.fail("entered evaluator"))
    with pytest.raises(ValueError, match=field):
        evaluate_config(cfg)


@pytest.mark.parametrize("role", ["weights", "activations", "compute", "optimizer"])
def test_unsupported_training_precision(tmp_path, role, monkeypatch):
    cfg = declaration(tmp_path)
    cfg["workload"]["precision"] = {role: "int8"}
    monkeypatch.setattr("vlsr.design.run_point", lambda *args, **kwargs: pytest.fail("entered evaluator"))
    with pytest.raises(ValueError, match=rf"workload\.precision\.{role}"):
        evaluate_config(cfg)


def test_fixed_forward_cannot_claim_a_training_update(tmp_path, monkeypatch):
    data = json.loads((DESIGNS / "causal_attention.json").read_text())
    data["phase"] = "train"
    for op in data["ops"]:
        op["phase"] = "train_fwd"
    path = tmp_path / "forward.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr("vlsr.design.run_point", lambda *args, **kwargs: pytest.fail("entered evaluator"))
    with pytest.raises(ValueError, match="workload.model: training requires a generated model graph"):
        evaluate_config({"hardware": "fabric_hbm", "workload": {"model": str(path)}})


def test_stage_errors_identify_policy_and_declaring_path(tmp_path, capsys):
    workload = declaration(tmp_path)["workload"]
    workload["model"] = "./missing.json"
    graph = {"pools": {"group": {"hardware": "fabric_hbm"}},
             "stages": [{"name": "update", "pool": "group", "workload": workload}],
             "schedule": {"policy": "training"}}
    path = write_design(tmp_path, graph)
    assert main(["design", str(path), "--offline"]) == 2
    error = capsys.readouterr().err
    assert "stages.update.workload.model" in error and "Traceback" not in error
    graph["schedule"]["policy"] = "sequential"
    assert main(["design", str(write_design(tmp_path, graph)), "--offline"]) == 2
    assert "stages.update.workload.phase: training requires schedule.policy training" in capsys.readouterr().err


def actual_rounds(result):
    return [row for row in result["report"]["ops"] if row["kind"] == "collective"]


def test_adjacent_rank_pair_respects_single_link_and_stage_floor(tmp_path):
    cfg = declaration(tmp_path)
    content = Path(cfg["workload"]["model"])
    content.write_text(json.dumps(json.loads(content.read_text()) | {"vocab_size": 8192}))
    cfg["workload"].update(phase="train_bwd", parallelism={"dp": 2})
    result = evaluate_config(cfg, detail=True)
    params = 2 * 8192 * 16 + 16 + 2 * (32 + 3 * 16**2 + 3 * 16 * 24)
    wire = 4 * params
    from vlsr.run import load_hw

    single_link = load_hw("fabric_hbm").links["fabric_between"].bandwidth_bytes_per_s
    path = result["constraints"]["collective_path_per_rank"]["fabric_between"]
    assert path["wire_bytes"] == wire
    assert path["seconds"] >= wire / single_link
    rounds = actual_rounds(result)
    assert len(rounds) == 2
    for op in rounds:
        assert op["physical_floor"]["seconds"] >= (wire / 2 / single_link)
        assert op["time_s"] >= op["physical_floor"]["seconds"]
    floor = result["constraints"]["physical_floor"]
    ring = floor["resources"]["transport:grad_sync.dense"]
    # The ring's serial ceiling is the installed port's delivered rate, never above the link's.
    assert ring["required_work"] == wire and ring["ceiling_per_s"] <= single_link
    assert ring["ceiling_per_s"] == pytest.approx(single_link, rel=1e-4)
    assert ring["seconds"] == pytest.approx(wire / ring["ceiling_per_s"])
    assert result["results"]["step_time_s"] >= floor["seconds"] >= wire / single_link


@pytest.mark.usefixtures("board_test_transport")
@pytest.mark.usefixtures("compact_package_mesh")
def test_staged_gradient_rounds_charge_reserved_endpoint(tmp_path):
    cfg = declaration(tmp_path)
    cfg["workload"].update(batch=4, parallelism={"dp": 4})
    cfg["hardware"] = priced("fabric_hbm", transport=True)
    baseline = evaluate_config(cfg, detail=True)
    cfg["hardware"] = priced(yaml.safe_load((DESIGNS / "staged_hbm_decode.yaml").read_text())["hardware"],
                             transport=True)
    staged = evaluate_config(cfg, detail=True)
    staged_capacity = staged["constraints"]["capacity_bytes"]["sram"]
    assert staged_capacity["reserved_staging"] == 2**20
    # 4,976 FP32 gradients, spread over four equally sized ring chunks.
    chunk_bytes = 4976 * 4 // 4
    assert len(actual_rounds(staged)) == 6
    for expected, actual in zip(actual_rounds(baseline), actual_rounds(staged)):
        assert expected["bytes_by_level"] == {"hbm": 2 * chunk_bytes}
        assert actual["bytes_by_level"] == {"hbm": 2 * chunk_bytes, "sram": 4 * chunk_bytes}
        assert "memory:sram" not in expected["energy_by_component"]
        assert actual["energy_by_component"]["memory:sram"] > 0
    assert staged["schedule"]["phase_service"]["gradient_sync"]["kernels"] == 11


def test_package_rank_stripes_share_outer_link_and_bind_rounds(tmp_path):
    cfg = declaration(tmp_path)
    cfg["hardware"] = "fabric_hbm_in_package"
    cfg["workload"].update(batch=4, parallelism={"dp": 4})
    result = evaluate_config(cfg, detail=True)
    paths = result["constraints"]["collective_path_per_rank"]
    assert paths["fabric_within"]["wire_bytes"] == 19904
    assert paths["fabric_between"]["wire_bytes"] == 9952
    assert paths["fabric_between"]["seconds"] >= 2 * 9952 / 45e9
    assert len(actual_rounds(result)) == 4


@pytest.mark.usefixtures("board_test_transport")
@pytest.mark.parametrize("preset,ranks,ports", [
    ("fabric_hbm", 2, {"between": 1}),
    ("fabric_hbm_in_package", 4, {"within": 1, "between": 2}),
])
@pytest.mark.usefixtures("compact_package_mesh")
def test_explicit_gradient_rounds_price_dependent_clock_messages(tmp_path, preset, ranks, ports):
    from math import ceil

    cfg = declaration(tmp_path)
    content = Path(cfg["workload"]["model"])
    content.write_text(json.dumps(json.loads(content.read_text()) | {"vocab_size": 8192}))
    cfg["workload"].update(phase="train_bwd", parallelism={"dp": ranks}, batch=ranks)
    steps = []
    for clock in (0.25, 0.5):
        # Per-word handshake service and energy are the subject.
        cfg["hardware"] = priced({"extends": preset, "system": {role: {"transfer_clock_ghz": clock} for role in ports},
                                  "clock_domains": {"crossing": "four_phase_handshake"}}, transport=True)
        result = evaluate_config(cfg, detail=True)
        steps.append(result["results"]["step_time_s"])
        bridges = result["constraints"]["clock_domains"]["crossings"]
        for op in actual_rounds(result):
            link, = op["collective_by_link"]
            stripes = ports[link.removeprefix("fabric_")]
            bridge, = (row for row in bridges if set(row["endpoints"]) == {"compute:mxu", f"link:{link}"})
            component = "clock crossing " + " ↔ ".join(bridge["endpoints"])
            words = 2 * ceil(op["collective_by_link"][link]["wire_bytes"] / bridge["word_bytes"])
            assert op["terms_s"][component] == pytest.approx(
                stripes * ceil(words / bridge["parallel_words"]) * bridge["service_s_per_word"])
            assert op["energy_by_component"][component] == pytest.approx(words * bridge["energy_pj_per_word"] * 1e-12)
    assert steps[0] != steps[1]


def test_reference_hardware_and_optimizer_denominators_are_visible(tmp_path, capsys):
    example = yaml.safe_load((DESIGNS / "transformer_training.yaml").read_text())
    hardware = example["pools"]["accelerator"]["hardware"]
    cfg = declaration(tmp_path)
    cfg["hardware"] = hardware
    cfg["workload"].update(phase="optimizer", precision={"weights": "fp32", "optimizer": "fp32"})
    out = tmp_path / "result.json"
    assert main(["design", str(write_design(tmp_path, cfg)), "--offline", "--json-out", str(out)]) == 0
    rendered = capsys.readouterr().out
    result = json.loads(out.read_text())
    schedule = result["schedule"]
    assert schedule["hardware_evidence"] == {"status": "estimated", "proxy_inputs": False,
                                             "memory_completion": "complete"}
    assert schedule["parameter_storage_formats"] == {"matrix": ["fp32"], "vector": ["bf16"]}
    assert schedule["loss_tokens_per_system_step"] is None
    assert schedule["host_submission_s"] is schedule["update_wall_s"] is None
    assert "associated training tokens per update" in rendered and "ms/update" in rendered
    assert "Hardware evidence  estimated" in rendered and "host submission" in rendered


def training_reference():
    cfg = yaml.safe_load((DESIGNS / "transformer_training.yaml").read_text())
    workload = cfg["stages"][0]["workload"]
    workload["model"] = str(DESIGNS / workload["model"])
    return cfg


INDEPENDENT_DOMAINS = {
    "core": {"members": ["compute:mxu", "memory:local", "controller:local"]},
    "sram": {"members": ["compute:vpu", "memory:sram", "controller:sram"]}}


def test_training_reference_independent_clocks_refuse_default_fifo_lanes_by_die_area(tmp_path, capsys):
    _check_training_reference_clock_area(tmp_path, capsys, crossing=None)


def test_training_reference_independent_clocks_refuse_handshake_area(tmp_path, capsys):
    _check_training_reference_clock_area(tmp_path, capsys, crossing="four_phase_handshake")


def _check_training_reference_clock_area(tmp_path, capsys, crossing):
    # The reference installs three Gemmini meshes, the most whose arrays fit the 840 mm2
    # logic die. When the SRAM and the vector unit run on their own clock, the matrix unit
    # reaches SRAM across an asynchronous boundary. The default pipelined FIFO sizes each
    # direction's lanes to that consumer's own stream. A four-phase handshake sizes its request
    # lanes at rate x round time. Either crossing set fits in what the meshes leave, so the design is
    # evaluated. The die budget books the installed crossings at their upper-bound lanes; lanes
    # sized from the mapped traffic, which the evaluation reports, never exceed that area.
    from vlsr.run import load_hw

    config = training_reference()
    hardware = config["pools"]["accelerator"]["hardware"]
    clock_domains = {"domains": INDEPENDENT_DOMAINS, **({"crossing": crossing} if crossing else {})}
    shared = load_hw({**hardware, "clock_domains": {"mode": "shared"}})
    independent = load_hw({**hardware, "clock_domains": clock_domains})
    hardware["clock_domains"] = clock_domains
    output = tmp_path / "independent.json"
    assert main(["design", str(write_design(tmp_path, config)), "--offline", "--json-out", str(output)]) == 0
    assert "Traceback" not in capsys.readouterr().err
    result = json.loads(output.read_text())
    assert result["results"]["feasible"] is True
    crossings = result["constraints"]["clock_domains"]["crossings"]
    assert ("compute:mxu", "controller:sram") in {tuple(row["endpoints"]) for row in crossings}
    assert all(row["host"] == "logic" and row["on_logic_die"] for row in crossings)
    assert {row["style"] for row in crossings} == {crossing or "pipelined_async_fifo"}
    installed = independent.meta["_clock_bridges"].values()
    assert all(bridge.host == "logic" for bridge in installed)
    area_mm2 = math.fsum(bridge.area_mm2 for bridge in installed)
    assert math.fsum(row["area_mm2"] for row in crossings) <= area_mm2
    (die,), (base,) = (hw.meta["fabric"]["dies"] for hw in (independent, shared))
    budget = die["placement_budget"]
    assert "clock_handoffs_mm2" not in base["placement_budget"]
    assert budget["clock_handoffs_mm2"] == pytest.approx(area_mm2, rel=1e-12, abs=0)
    assert budget["die_used_mm2"] == pytest.approx(base["placement_budget"]["die_used_mm2"] + area_mm2,
                                                   rel=1e-12, abs=0)
    assert budget["die_used_mm2"] <= die["area_mm2"] == 840

    # Tighten the declared die to the next whole mm² above the shared-clock
    # footprint. The shared-clock hardware still fits, but its remaining area
    # cannot hold either style of asynchronous crossing.
    hardware["dies"][0]["area_mm2"] = math.ceil(base["placement_budget"]["die_used_mm2"])
    tight = load_hw({**hardware, "clock_domains": {"mode": "shared"}})
    tight_die, = tight.meta["fabric"]["dies"]
    assert tight_die["placement_budget"]["die_used_mm2"] < tight_die["area_mm2"]
    assert main(["design", str(write_design(tmp_path, config)), "--offline"]) == 2
    error = capsys.readouterr().err
    assert "hardware.clock_domains: clock handoffs need" in error
    assert "mm² on logic, which has" in error and "fewer clock domains" in error
    assert ("four_phase_handshake" in error) == (crossing is None)
    assert "Traceback" not in error


@pytest.mark.parametrize(("clock_mode", "sram_reserved", "local_reserved"), [("shared", 0, 81_920)])
def test_training_reference_completes_materialized_memory_paths(tmp_path, capsys, clock_mode, sram_reserved, local_reserved):
    output = tmp_path / "reference.json"
    config = training_reference()
    hardware = config["pools"]["accelerator"]["hardware"]
    hardware["clock_domains"] = {"mode": "shared"}
    path = write_design(tmp_path, config)
    assert main(["design", str(path), "--offline", "--detail", "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())
    console = capsys.readouterr().out
    hardware, report = result["hardware"], result["report"]
    assert result["results"]["feasible"] is True
    assert set(hardware["memory"]) == {"local", "sram"}
    assert {tier["attachment"] for tier in hardware["memory"].values()} == {"on_die"}
    assert hardware["logic"]["vector"]["recipes"]["exp"]["instructions"]["fma"] > 0
    assert hardware["logic"]["vector"]["recipes"]["log_positive_sum"]["instructions"]["div"] == 1
    assert result["schedule"]["hardware_evidence"]["proxy_inputs"] is False
    assert report["memory_completion"]["status"] == "complete"
    assert report["memory_completion"]["missing"] == []
    assert all(row["kind"] != "fused" for row in report["ops"])
    assert result["constraints"]["physical_floor"]["seconds"] <= report["step_time_s"]
    crossings = {tuple(row["endpoints"]) for row in (result["constraints"].get("clock_domains") or {}).get("crossings", ())}
    assert (("compute:mxu", "controller:sram") in crossings) is (clock_mode == "independent")
    model = result["workload"]
    assert (model["vocab_size"], model["hidden_size"], model["num_layers"]) == (2048, 256, 2)
    assert (model["batch"], model["context"], model["tie_word_embeddings"]) == (2, 16, False)
    assert model["intermediate_sizes"] == [768]
    assert (model["attention_heads"], model["kv_heads"], model["head_sizes"]) == ([4], [2], [64])
    scope = result["constraints"]["capacity_scope"]
    # Serial kernels share workspace. Placement and reuse can differ with the
    # clock configuration and the selected mesh geometry.
    reserved_total = 0
    for name, resident, capacity in (("sram", 48_247_940 - SHARED_RESIDUAL_BYTES, 56_623_104), ("local", 0, 2_097_152)):
        row = scope["on_die_per_rank"][name]
        assert row["resident_bytes"] == resident and row["available_bytes"] == capacity
        peak = max((plan["reserved_bytes"].get(name, 0)
                    for op in report["ops"] for plan in op["tile_plans"].values()), default=0)
        assert peak <= row["reserved_bytes"] <= capacity - resident
        reserved_total += row["reserved_bytes"]
    if accelforge_available():  # the analytic mapper makes no tile plans and reserves no workspace
        assert reserved_total > 0
    assert "vocabulary 2,048 | hidden 256 | 2 layers | untied embeddings" in console
    assert "FFN width 768" in console and "query heads 4" in console and "KV heads 2" in console
    sram_reserved = scope["on_die_per_rank"]["sram"]["reserved_bytes"]
    assert f"sram {(48_247_940 - SHARED_RESIDUAL_BYTES) / 1e6:.2f} MB required + {sram_reserved / 1e6:.2f} MB reserved / 56.62 MB available" in console
    for probe, (vocab, required, tensor) in zip(scope["vocabulary_probes"],
            [(3072, 57_848_964, "embed_tokens"), (4096, 67_449_988, "lm_head.exp_avg")], strict=True):
        required = (required - SHARED_RESIDUAL_BYTES) / 1e6
        assert probe["vocab_size"] == vocab and probe["status"] == "refused for capacity"
        assert probe["tensor"] == tensor and probe["eligible_tiers"] == {"sram": 56_623_104}
        assert probe["required_resident_bytes"] / 1e6 == pytest.approx(required, abs=0.005)
        assert f"Larger vocabulary {vocab:,} refused for capacity" in console
        assert f"First refused tensor {tensor}" in console
        assert f"{required:.2f} MB resident required per chip / 56.62 MB available in sram" in console


def test_capacity_disclosure_follows_resolved_tied_model(tmp_path, capsys):
    cfg = training_reference()
    workload = cfg["stages"][0]["workload"]
    model = json.loads(Path(workload["model"]).read_text())
    path = tmp_path / "tied.json"
    path.write_text(json.dumps(model | {"vocab_size": 4096, "tie_word_embeddings": True}))
    workload["model"] = str(path)
    cfg["pools"]["accelerator"]["hardware"]["name"] = "renamed_training_die"
    output = tmp_path / "tied-result.json"
    assert main(["design", str(write_design(tmp_path, cfg)), "--offline", "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["workload"]["vocab_size"] == 4096
    scope = result["constraints"]["capacity_scope"]
    assert scope["on_die_per_rank"]["sram"]["resident_bytes"] == 48_575_620 - SHARED_RESIDUAL_BYTES
    assert scope["vocabulary_probes"] == []
    assert "vocabulary 4,096 | hidden 256 | 2 layers | tied embeddings" in capsys.readouterr().out


def test_qualified_training_prices_unscheduled_fusion_with_a_labelled_coarse_bound():
    cfg = training_reference()
    cfg["pools"]["accelerator"]["hardware"].pop("fusion_patterns")
    cfg["options"] = {"mapper": "analytic"}
    result = evaluate_config(cfg)
    # Without a tile schedule, compute starts at the last operand beat and releases output at
    # completion. The bound is priced, so qualification holds, and the assumption is disclosed.
    assert result["schedule"]["hardware_evidence"]["memory_completion"] == "complete"
    assert "Fused timing without a tile schedule assumes all operands arrive before compute" in json.dumps(result)


@pytest.mark.parametrize("incomplete", ["unpublished_route", "board_client", "disabled"])
def test_qualified_training_refuses_unpriced_paths(incomplete):
    cfg = training_reference()
    pool = cfg["pools"]["accelerator"]
    if incomplete == "unpublished_route":
        # A memory route the vendor does not publish has no basis for an estimate, so the path stays unpriced.
        pool["hardware"] = "tenstorrent_wormhole_n150"
        cfg["stages"][0]["placement"] = [{"class": "weight", "level": "gddr6"}]
        reason = r"memory\.gddr6\.(data|request)_path"
    elif incomplete == "board_client":
        fixture = Path(__file__).parent / "fixtures" / "board_endpoint_range.yaml"
        pool["hardware"] = {**yaml.safe_load(fixture.read_text())["hardware"], "fusion_patterns": ["none"]}
        cfg["stages"][0]["workload"].update(batch=4, parallelism={"dp": 2, "microbatches": 2})
        reason = r"links\.fabric_between\.mac_client"
    else:
        cfg["options"] = {"include_latency": False}
        reason = "memory completion is disabled"
    with pytest.raises(ValueError, match=rf"schedule\.require_memory_completion: .*{reason}"):
        evaluate_config(cfg)


def test_qualified_training_accepts_bonded_phy_at_labeled_estimates():
    cfg = training_reference()
    # A bonded endpoint without a characterized PHY charges labeled strobe and handoff estimates, so the path is
    # priced and the schedule says it rests on estimates.
    cfg["pools"]["accelerator"]["hardware"] = {"extends": "fabric_direct_dram", "fusion_patterns": ["none"]}
    cfg["options"] = {"mapper": "analytic"}
    evidence = evaluate_config(cfg)["schedule"]["hardware_evidence"]
    assert evidence["memory_completion"] == "complete"
    assert evidence["status"] == "estimated"


def test_materialized_attention_uses_the_resolved_operator_mode(tmp_path):
    workload = declaration(tmp_path)["workload"]
    workload.update(context=4)
    graph = {"pools": {"group": {"hardware": "fabric_hbm"}},
             "stages": [{"name": "update", "pool": "group", "workload": workload}],
             "schedule": {"policy": "training", "attention_execution": "materialized_operators"},
             "options": {"mapper": "analytic", "provenance": False, "estimate_range": False}}

    results = []
    for build in ({}, {"attention_impl": "skip_masked"}, {"attention_impl": "dense_masked"}):
        workload["build"] = build
        results.append(evaluate_config(graph, detail=True))
    default, causal, dense = results

    def ledger(result):
        return [(op["ops"], op["name"], op["time_s"], op["bytes_by_level"]) for op in result["report"]["ops"]]

    assert ledger(default) == ledger(causal) != ledger(dense)
    assert default["schedule"]["attention_execution"] == causal["schedule"]["attention_execution"]
    assert causal["schedule"]["attention_execution"]["resolved_attention_impl"] == "skip_masked"
    assert dense["schedule"]["attention_execution"]["resolved_attention_impl"] == "dense_masked"

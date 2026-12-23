"""End-user diagnostics, tokenizer evidence and report accounting."""

import json
import re
from pathlib import Path

import pytest
import yaml

from model_fixtures import integration_mapper
from vlsr.backends import hotspot
from vlsr.cli import main
from vlsr.design import references
from vlsr.ir import Precision, Scenario
from vlsr.presets import HW_DIR
from vlsr.run import ModelSource
from vlsr.tokenizer import verify_tokenizers
from workloads.hf import config_from_dict

pytestmark = pytest.mark.usefixtures("board_test_transport", "compact_package_mesh", "hotspot_default", "int8_formats")


def test_run_discloses_and_reprices_package_assumptions(tmp_path, capsys):
    from test_evaluate_helpers import TOY, gemm, wl_of

    from vlsr.default_assumptions import replaying_defaults
    from vlsr.run import run, save_workload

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


def _package_idle_only(raw):
    """Copy a preset so a package idle value is its only idle input."""
    from copy import deepcopy

    raw = deepcopy(raw)
    for record in (*raw["compute"], *raw["memory"]):
        record.pop("leakage_w", None)
        record.get("evidence", {}).pop("leakage_w", None)
    interconnect = raw["system"]["interconnect"]
    interconnect.pop("idle_w_per_port", None)
    interconnect.get("assumptions", {}).pop("idle_w_per_port", None)
    return raw


@pytest.mark.parametrize("preset", ["toy", "google_tpu_v5e"])
def test_vendor_unpublished_static_power_in_run(tmp_path, capsys, preset):
    from test_evaluate_helpers import TOY, gemm, wl_of

    from vlsr.run import save_workload

    field = "package.static_power_w"
    if preset == "toy":
        mxu, vpu = TOY["compute"]
        raw = {**TOY, "package": {**TOY["package"], "static_on_die_fraction": 0.5},
               "compute": [{**mxu, "weight_load_pj_per_pe": {"bf16": 0.02}}, vpu]}
        raw["unpublished"] = {field: {"source": "https://example.test/package-specification",
                                     "scope": "Accelerator package idle power"}}
    else:
        raw = yaml.safe_load((HW_DIR / f"{preset}.yaml").read_text())
    source = raw["unpublished"][field]["source"]
    scope = raw["unpublished"][field]["scope"]
    hardware, model, result = (tmp_path / name for name in ("hardware.yaml", "ops.json", "run.json"))
    save_workload(wl_of([gemm("projection", 8, 32, 32)]), model)
    args = ["run", "--hw", str(hardware), "--model", str(model), "--json-out", str(result)]
    hardware.write_text(yaml.safe_dump(raw))

    assert main(args) == 0
    report = json.loads(result.read_text())["results"][0]["report"]
    console = capsys.readouterr().out
    assert report["unpublished_inputs"][field] == {
        "classification": "not published by the vendor", "source": source, "scope": scope, "status": "unavailable",
    }
    assert f"{field} [not published by the vendor] {source} | scope {scope} | unavailable" in console
    assert field in report["metric_coverage"]["step_energy"]
    assert report["chip_energy_j"] is report["power_w"] is None
    assert report["step_time_s"] > 0
    energy = report["dynamic_energy"]
    if preset == "google_tpu_v5e":
        assert energy["scope"] == "partial dynamic" and energy["missing"]
        assert "Energy scope partial dynamic" in console
        component_idle = {
            "compute.mxu.leakage_w",
            "compute.vpu.leakage_w",
            "memory.hbm.leakage_w",
            "memory.vmem.leakage_w",
            "system.interconnect.idle_w_per_port",
        }
        assert not component_idle & set(report["metric_coverage"]["step_energy"])
        # Exercise a scoped package estimate for this scenario in place of the component idle estimates.
        raw = _package_idle_only(raw)
        raw["asserted"] = {field: {"value": 4, "scope": "package", "source": "Fixture measurement"}}
        hardware.write_text(yaml.safe_dump(raw))
        assert main(args) == 0
        overridden = json.loads(result.read_text())["results"][0]["report"]
        assert overridden["unpublished_inputs"][field] == {
            **report["unpublished_inputs"][field], "status": "overridden",
        }
        assert f"{field} [not published by the vendor] {source} | scope {scope} | overridden" in capsys.readouterr().out
        idle_fields = {field, "links.hbm_phy.leakage_w_per_lane"}
        excluded = set(report["metric_coverage"]["step_energy"])
        overridden_excluded = set(overridden["metric_coverage"]["step_energy"])
        assert idle_fields <= excluded
        assert overridden_excluded == excluded - idle_fields
    else:
        assert energy["scope"] == "dynamic-only" and energy["chip_energy_j"] > 0, energy
        assert "Energy scope dynamic-only" in console
        raw["asserted"] = {field: {"value": 4, "scope": "package", "source": "Fixture measurement"}}
        hardware.write_text(yaml.safe_dump(raw))
        assert main(args) == 0
        overridden = json.loads(result.read_text())["results"][0]["report"]
        assert overridden["unpublished_inputs"][field]["status"] == "overridden"
        assert overridden["chip_energy_j"] > energy["chip_energy_j"]
        assert "dynamic_energy" not in overridden


def test_schema_closure_vendor_disclosure_is_metadata():
    from vlsr import design
    from vlsr.spec import hardware_from_dict
    from tools.schema_closure import report, trace

    raw = design._hardware("google_tpu_v5e", HW_DIR)
    field = "package.static_power_w"
    graph = trace(raw)
    evidence = {row["path"]: row for row in report(graph)}
    rows = {path: row["status"] for path, row in evidence.items()}
    assert {path: status for path, status in rows.items() if path.startswith("unpublished.")} == {
        f"unpublished.{target}{suffix}": "source_metadata"
        for target in raw["unpublished"]
        for suffix in ("", ".source", ".scope")
    }
    without_disclosure = {key: value for key, value in raw.items() if key != "unpublished"}
    baseline = trace(without_disclosure)
    assert graph.requirements == baseline.requirements
    baseline_rows = {row["path"]: row["status"] for row in report(baseline)}
    group, = (path for path in baseline_rows if path.startswith("@any_of:") and field in path.split("|"))
    assert rows[group] == baseline_rows[group] == "missing_required"
    assert rows["links.hbm_phy.lanes"] == "satisfied"
    assert "links.hbm_phy.lanes" not in group.removeprefix("@any_of:").split("|")
    components = {
        path for path, status in baseline_rows.items()
        if status == "missing_required" and path in group.removeprefix("@any_of:").split("|")
    }
    assert components
    assert all(rows[path] == "missing_required" for path in components)

    entry = raw["unpublished"][field]
    hardware = hardware_from_dict(raw)
    assert hardware.package.static_power_w is None
    assert hardware.meta["unpublished_inputs"][field]["status"] == "unavailable"
    held, = (edge for edge in graph.requirements if edge.guard == "installed idle draw")
    aggregate, = held.alternatives[0].inputs
    assert held.required and not any(branch.complete for branch in held.alternatives)
    assert rows[field] == "optional_alternative" and aggregate.state == "missing"
    group_edge, = evidence[group]["evidence"]
    assert group_edge["consumer"] == "hardware_coverage.coverage"
    assert group_edge["provider"] == ""
    assert all(text in group_edge["detail"] for text in
               (f"unpublished.{field}:", "not published by the vendor", entry["source"], entry["scope"]))

    package_only = _package_idle_only(raw)
    numeric = {**_package_idle_only(without_disclosure), "package": {**raw["package"], "static_power_w": 4}}
    asserted = {**package_only, "asserted": {**raw.get("asserted", {}), field: {
        "value": 4, "source": "Fixture measurement", "scope": "package",
    }}}
    conflict = {**package_only, "package": numeric["package"]}
    assert hardware_from_dict(asserted).meta["unpublished_inputs"][field]["status"] == "overridden"
    for candidate in (numeric, asserted, conflict):
        candidate_graph = trace(candidate)
        installed, = (edge for edge in candidate_graph.requirements if edge.guard == "installed idle draw")
        assert installed.required and installed.alternatives[0].complete
        assert installed.alternatives[0].inputs[0].state == "satisfied"

    for invalid in (
        conflict,
        {**raw, "unpublished": {"memory.no_such_tier.energy_pj_per_bit": entry}},
        {**raw, "unpublished": {field: {**entry, "source": "unknown"}}},
    ):
        rows = {row["path"]: row["status"] for row in report(trace(invalid))}
        assert rows["unpublished"] == "invalid"
        assert all(status != "source_metadata" for path, status in rows.items() if path.startswith("unpublished."))
        if invalid is not conflict:
            assert rows[group] == "missing_required"


def test_vendor_unpublished_indexed_field_and_validation():
    from copy import deepcopy

    from test_evaluate_helpers import TOY, gemm, wl_of

    from vlsr.evaluate import evaluate
    from vlsr.spec import hardware_from_dict

    entry = {"source": "https://example.test/memory-specification", "scope": "SRAM completion and limits"}
    field = "memory.0.write_latency_ns"
    raw = {**TOY, "unpublished": {field: entry, "package.power_limit_w": entry}}
    hw = hardware_from_dict(raw)
    assert hw.memory[0].write_latency_ns is None
    result = evaluate(hw, wl_of([gemm("projection", 8, 32, 32)]), include_latency=True).to_dict()
    assert result["board_power_constraint"]["status"] == "unchecked"
    assert result["board_power_constraint"]["limit_w_per_rank"] is None
    assert result["memory_completion"]["qualification"] == "unavailable"
    assert "memory.sram.write_latency_ns" in result["memory_completion"]["unpublished"]

    raw["asserted"] = {field: {"value": 2, "scope": "memory.sram", "source": "Fixture measurement"}}
    hw = hardware_from_dict(raw)
    assert hw.memory[0].write_latency_ns == 2
    assert hw.meta["unpublished_inputs"]["memory.sram.write_latency_ns"]["status"] == "overridden"
    with pytest.raises(ValueError, match="conflicts with an authored value"):
        hardware_from_dict({**TOY, "unpublished": {"memory.0.energy_pj_per_bit": entry}})
    with pytest.raises(ValueError, match="unknown hardware record"):
        hardware_from_dict({**TOY, "unpublished": {"memory.2.write_latency_ns": entry}})
    with pytest.raises(ValueError, match="no supported hardware field"):
        hardware_from_dict({**TOY, "unpublished": {"memory.0.capacity_bytes": entry}})
    with pytest.raises(ValueError, match="give a URL"):
        hardware_from_dict({**TOY, "unpublished": {field: {**entry, "source": "unknown"}}})
    invalid = deepcopy(TOY)
    invalid["memory"][0]["capacity"] = "broken"
    with pytest.raises(ValueError):
        hardware_from_dict(invalid)

    mxu, vpu = TOY["compute"]
    field = "compute.0.leakage_w"
    hw = hardware_from_dict({**TOY, "compute": [{**mxu, "leakage_w": 0.1}, {**vpu, "name": "0"}],
                             "unpublished": {field: entry}})
    assert tuple(hw.meta["unpublished_inputs"]) == (field,)
    assert hw.meta["unpublished_inputs"][field]["status"] == "unavailable"
    assert hw.compute[0].leakage_w == 0.1


def test_vendor_unpublished_fabric_inspection(tmp_path, capsys):
    from vlsr.spec import hardware_from_dict

    field = "package.static_power_w"
    row = {"source": "https://example.test/fabric-specification", "scope": "Installed package idle power"}
    _model(tmp_path / "model.json")
    config = _config(tmp_path, {"model": "model.json", "context": 8},
                     {"extends": "fabric_direct_dram", "unpublished": {field: row}})
    result = tmp_path / "inspection.json"
    assert _command(config, "--inspect", "--json-out", str(result)) == 0
    disclosure = json.loads(result.read_text())["fabric"]["unpublished_inputs"][field]
    assert disclosure == {**row, "classification": "not published by the vendor", "status": "unavailable"}
    assert f"{field} [not published by the vendor]" in capsys.readouterr().out

    compute_field = "compute.0.leakage_w"
    hardware = yaml.safe_load((HW_DIR / "fabric_direct_dram.yaml").read_text())
    hardware["unpublished"] = {compute_field: row}
    with pytest.raises(ValueError, match=r"unpublished\.compute\.mxu\.leakage_w: conflicts with a compiled value"):
        hardware_from_dict(hardware)


def test_vendor_unpublished_collective_timing():
    from test_evaluate_helpers import TOY, wl_of

    from vlsr.evaluate import EvaluationError, evaluate, format_report
    from vlsr.ir import Op
    from vlsr.spec import hardware_from_dict

    field = "links.phy.latency_ns"
    row = {"source": "https://example.test/link-specification", "scope": "One-way link latency"}
    raw = {**TOY, "links": {"phy": {**TOY["links"]["phy"], "lanes": 4, "lane_rate_gbps": 8,
                                     "wires_per_bit": 1}},
           "system": {"chips": 4, "interconnect": {"topology": "ring", "links_per_chip": 2, "link": "phy"}}}
    op = Op("reduce", "collective", "decode", 0.0, "bf16", collective="all_reduce", collective_bytes=1024)
    workload = wl_of([op], parallelism={"tp": 4},
                     collectives={"reduce": {"axis": "tp", "group_size": 4, "payload_bytes": 1024}})
    with pytest.raises(EvaluationError, match="latency_us"):
        evaluate(hardware_from_dict(raw), workload)

    raw["unpublished"] = {field: row}
    report = evaluate(hardware_from_dict(raw), workload).to_dict()
    assert report["step_time_s"] > 0
    assert report["memory_completion"]["status"] == "incomplete"
    assert report["memory_completion"]["unpublished"] == [field]

    op = Op("gradient", "collective", "decode", 0.0, "bf16", collective="p2p", collective_bytes=1024)
    workload = wl_of([op], parallelism={"dp": 4}, collectives={
        "gradient": {"axis": "dp", "group_size": 4, "payload_bytes": 1024,
                     "ring_scope": "direct", "package_stripes": 1, "sequence": "gradient"},
    })
    result = evaluate(hardware_from_dict(raw), workload)
    assert result.to_dict()["memory_completion"]["unpublished"] == [field]
    assert f"Physical completion timing unavailable. Missing: {field}" in format_report(result)


def test_vendor_unpublished_component_leakage_and_thermal_scope():
    from test_evaluate_helpers import TOY, gemm, wl_of

    from vlsr.evaluate import EvaluationError, evaluate
    from vlsr.spec import hardware_from_dict

    compute = [{**unit, "leakage_w": 0.1} for unit in TOY["compute"]]
    compute[0]["weight_load_pj_per_pe"] = {"bf16": 0.02}
    raw = {**TOY, "thermal": {**TOY["thermal"], "model": "w_per_mm2"},
           "compute": compute, "memory": [{**tier, "leakage_w": 0.1} for tier in TOY["memory"]],
           "links": {"phy": {**TOY["links"]["phy"], "leakage_w_per_lane": 0}}}
    row = {"source": "https://example.test/device-specification", "scope": "Per-engine idle power and limits"}
    workload = wl_of([gemm("projection", 8, 32, 32)])
    raw["unpublished"] = {"thermal.tj_max_c.logic": row}
    assert evaluate(hardware_from_dict(raw), workload).thermal_checked

    area = "package.area_mm2"
    report = evaluate(hardware_from_dict({**raw, "package": {}, "unpublished": {area: row}}), workload).to_dict()
    assert report["thermal_constraint"]["missing"] == [area]
    assert report["power_density_w_mm2"] is None
    with pytest.raises(EvaluationError, match=r"package\.area_mm2 not stated"):
        evaluate(hardware_from_dict({**raw, "package": {}, "thermal": {"model": "w_per_mm2"},
                                     "unpublished": {"thermal.max_w_per_mm2": row}}), workload)

    compute[0].pop("leakage_w")
    raw["unpublished"]["compute.mxu.leakage_w"] = row
    report = evaluate(hardware_from_dict(raw), workload).to_dict()
    assert report["chip_energy_j"] is None
    assert report["dynamic_energy"]["scope"] == "dynamic-only"
    assert report["dynamic_energy"]["chip_energy_j"] > 0
    assert "compute.mxu.leakage_w" in report["thermal_constraint"]["missing"]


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


def _with_between_standby(hardware):
    """Assert inter-package endpoint standby, which 40GBASE-KR4 leaves unspecified.

    For numerical tests that need the board, heat and energy ledgers to close. Tests of the
    unspecified-input path use the presets as shipped.
    """
    from conftest import SYNTHETIC_LINK_STANDBY_W_PER_LANE

    raw = {"extends": hardware} if isinstance(hardware, str) else dict(hardware)
    raw["asserted"] = {**raw.get("asserted", {}), "links.fabric_between.leakage_w_per_lane": {
        "value": SYNTHETIC_LINK_STANDBY_W_PER_LANE, "scope": "links.fabric_between",
        "source": "Synthetic inter-package endpoint standby for numerical design tests.",
    }}
    return raw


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


def test_prefill_only_rejects_partial_requests_and_reports_prompt_denominator(tmp_path, capsys, characterized_test_fabric):
    from vlsr.design import inspect_config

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
    if hotspot.available():
        assert thermal["source"]["backend"] == "hotspot"
        assert thermal["status"] == "within modeled junction limit"
        assert thermal["board_power_w_per_rank"] < 60
    # Inspect a memory-limited variant separately so the prefill latency and
    # thermal checks exercise the catalog design. Eight regions of four or eight
    # 64-bit ports at 0.512 GHz supply 131.1 or 262.1 GB/s. Each 8 B FIFO lane
    # carries 2.548 GB/s at the crossing cadence.
    port_limited = {"extends": "fabric_edge", "tiers": [
        {"name": "local", "active_banks_per_region": 4},
        {"name": "sram", "active_banks_per_region": 8},
    ]}
    limited_domains = inspect_config({"hardware": port_limited})["clock_domains"]
    catalog_domains = inspect_config({"hardware": "fabric_edge"})["clock_domains"]

    def payload_lanes(domains, controller):
        payload, = [bank for bank in domains["crossings"]
                    if tuple(bank["endpoints"]) == ("compute:mxu", controller)
                    and bank.get("traffic", "payload") == "payload"]
        assert payload["style"] == "pipelined_async_fifo"
        assert payload["word_bytes"] == 8
        return payload["lanes_by_direction"]

    # On the catalog design, the 489.5 GB/s operand stream takes 193 read lanes.
    for controller, lanes in (("controller:local", 52), ("controller:sram", 103)):
        catalog_lanes = payload_lanes(stage["constraints"]["clock_domains"], controller)
        assert catalog_lanes == payload_lanes(catalog_domains, controller)
        assert catalog_lanes[f"{controller} -> compute:mxu"] == 193
        assert payload_lanes(limited_domains, controller) == {
            f"{controller} -> compute:mxu": lanes,
            f"compute:mxu -> {controller}": lanes,
        }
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


def test_fresh_and_cached_slo_uses_conditional_service_times(tmp_path, capsys, integration_mapper, characterized_test_fabric):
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
        "links": {"wire": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 20, "length_mm": 100}},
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
    assert full["results"]["feasible"] is True
    if hotspot.available():
        for stage, budget in ((prefill, 60), (decode, 160)):
            thermal = stage["constraints"]["thermal"]
            assert thermal["source"]["backend"] == "hotspot"
            assert thermal["board_power_w_per_rank"] < budget
        # Joint prefill, handoff and decode heat is not solved; the graph publishes under the stated boundary.
        from vlsr.serving_thermal import ASSUMED_BOUNDARY

        assert full["thermal"]["status"] == "assumed package boundary"
        assert full["thermal"]["conditions"] == ASSUMED_BOUNDARY["conditions"]
        assert full["thermal"]["references"] == ASSUMED_BOUNDARY["references"]
        assert full["thermal"]["min_stage_margin_c"] == min(
            stage["constraints"]["thermal"]["margin_c"] for stage in (prefill, decode)) > 0
        assert "unsolved_stage_status" not in full["thermal"]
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
        assert fresh["meets_slo"] is False and cached["meets_slo"] is True
        # The decided screen: only cached-prefix requests meet the TTFT target.
        assert latency["slo_eligible"] is True
        assert latency["slo_attainment"] == pytest.approx(1 - fraction)
        assert latency["slo_tokens_per_s"] == pytest.approx(result["results"]["tokens_per_s"] * (1 - fraction))
        assert f"TTFT {latency['ttft_s'] * 1000:.3f} ms" in console
        assert console.index(f"TTFT {latency['ttft_s'] * 1000:.3f} ms") < console.index("Estimate range")
        assert f"({latency['ttft_basis']})" in console
        assert "SLO-constrained throughput unverified" not in console
        assert f"| {latency['slo_attainment']:.1%} " in console
        assert latency["slo_token_kind"] == "output"

    cfg["schedule"]["requests"]["prefill_fraction"] = 0.5
    cfg["schedule"]["slo"]["attainment"] = 0.75
    result, _ = run()
    # Half the requests pass against a 75% attainment target: a proven miss.
    assert result["latency"]["slo_attainment"] == pytest.approx(0.5)
    assert result["latency"]["slo_tokens_per_s"] == 0
    assert result["latency"]["slo_eligible"] is False

    cfg["schedule"]["requests"]["prefill_fraction"] = 0
    result, _ = run()
    latency = result["latency"]
    only, = latency["service_classes"]
    assert only["name"] == "cached prefix" and only["fraction"] == 1
    assert only["ttft_s"] == pytest.approx(cached_ttft)
    assert only["meets_slo"] is True
    assert latency["slo_attainment"] == 1 and latency["slo_eligible"] is True


def test_normal_design_outputs_physical_paths_and_model_context(tmp_path, capsys, monkeypatch, compact_package_mesh):
    from vlsr.thermal_stack import DEFAULTS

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
    timing = result["results"]["memory_completion"]
    assert "links.fabric_between.actual_endpoint_latency_ns" in timing["estimated"]
    assert not set(timing["estimated"]).intersection(timing["missing"])
    assert "Estimated timing stages: " + ", ".join(timing["estimated"]) in console
    assert "batch 1 | context 8 | 2/4 ranks" in console
    assert "tokens/s" in console
    assert "inter-package link per rank" in console
    circuit = result["hardware"]["link_circuits"]["fabric_between"]
    assert circuit["ethernet"] in console
    assert circuit["channel_status"] in console
    assert f"{circuit['raw_signaling_bytes_per_s'] * 8e-9:g} Gb/s signaling" in console
    assert f"{circuit['mac_bytes_per_s'] * 8e-9:g} Gb/s MAC" in console
    assert f"{circuit['full_frame_payload_bytes_per_s'] * 1e-9:.3f} GB/s full-frame payload" in console
    assert "Clock domain @compute:mxu" in console and "Clock domain @compute:vpu" in console
    domains = result["constraints"]["clock_domains"]["domains"]
    assert any(row["binding_resources"] for row in domains.values())
    bank = result["hardware"]["logic"]["vector"]
    assert f"{bank['operations_per_s_per_rank']['exp'] / 1e9:.4g} Gexp/s/rank" in console
    assert f"{bank['clock_ghz']:.4g} GHz nominal compute clock" in console
    assert "compute.vpu.pipeline_depth_cycles" not in result["fixed_operation_time"]["pipeline_fill_drain"]["missing"]
    constraints = result["constraints"]
    assert constraints["collective_path_per_rank"]["fabric_between"]["energy_j"] > 0
    key = "attachments.scaleup_board_40g_kr4.reference_route_mm"
    assumption = result["default_assumptions"][key]
    assert assumption["kind"] == "default assumption" and assumption["basis"] in console
    low, high = assumption["sensitivity"]
    assert (low["value"], high["value"]) == (125, 375)
    assert low["change_percent"]["tokens_per_s"] > 0
    assert high["change_percent"]["tokens_per_s"] < 0
    cheaper, dearer = result["default_assumptions"]["cost.wafers.45.wafer_cost_usd"]["sensitivity"]
    assert cheaper["change_percent"]["installed_usd"] < 0 < dearer["change_percent"]["installed_usd"]
    assert cheaper["change_percent"]["tokens_per_s"] == dearer["change_percent"]["tokens_per_s"] == 0
    for name, cap in constraints["capacity_bytes"].items():
        assert cap["used"] == sum(constraints["resident_bytes_by_class"].get(name, {}).values())
        assert cap["required"] == cap["used"] + cap["reserved_scratch"] + cap["reserved_staging"]


# The refusal under test comes from the HotSpot clock search.
@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_infeasible_power_refuses_console_rates_but_records_reason(tmp_path, capsys, characterized_test_fabric):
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
    rates = output.split("Rate hardware presets\n")[1].partition("Process nodes")[0]
    assert {line.split()[0] for line in rates.splitlines() if line.strip()} == set(catalog["rate_presets"])
    assert "nvidia_h100_sxm" in catalog["rate_presets"]
    assert set(ref_rows).isdisjoint(example_rows)
    assert "fabric_hbm" in ref_rows and "fabric_speculative" in example_rows

    for config_path in HW_DIR.glob("fabric_*.yaml"):
        config = yaml.safe_load(config_path.read_text())
        group = {"reference": "reference_systems", "exploratory": "exploratory_examples"}
        assert catalog[group[config.get("classification", "reference")]][config_path.stem] == config
    assert set(ref_rows + example_rows) == {p.stem for p in HW_DIR.glob("fabric_*.yaml")}
    if mode == "--catalog":
        assert "hbm4_36gb" in output and "banked_45nm" in output
        timing = catalog["dram_timing"]
        for technologies, geometry, values, standard in (
            (("hbm2", "hbm2e"), "hbm2_pseudochannel", (2, 64, 4, 2), "JESD235D"),
            (("hbm3", "hbm3e"), "hbm3_pseudochannel", (2, 32, 8, 4), "JESD238A"),
            (("ddr5",), "ddr5_bl16", (1, 32, 16, 2), "JESD79-5B"),
        ):
            fields = ("pseudochannels_per_channel", "bits_per_pseudochannel",
                      "prefetch_beats", "pin_transfers_per_clock")
            assert standard in timing["interface_geometries"][geometry]["source"]
            for technology in technologies:
                device = timing["devices"][technology]
                assert device["interface_geometry"] == geometry
                assert tuple(device[field] for field in fields) == values


@pytest.mark.parametrize("name,classification", [("fabric_hbm", "reference"), ("fabric_speculative", "exploratory")])
def test_catalog_systems_remain_copyable_and_resolvable(name, classification, tmp_path, capsys):
    assert main(["design", "--show", name]) == 0
    config = yaml.safe_load(capsys.readouterr().out)
    assert config["name"] == name and config.get("classification", "reference") == classification
    path = _config(tmp_path, {"model": "unused"}, hardware={"extends": name})
    result_path = tmp_path / "inspection.json"
    assert _command(path, "--inspect", "--json-out", str(result_path)) == 0
    assert json.loads(result_path.read_text())["fabric"]["classification"] == classification


def test_full_acceptance_uses_catchup_branch_for_console_and_json(tmp_path, capsys, characterized_test_fabric):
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
    assert diagnostic.startswith("vlsr design: error: speculative tokenizer mismatch:")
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
    assert rates["tokens_per_j"] is not None
    assert rates["energy_j_per_request"] == pytest.approx(rates["tokens_per_request"] / rates["tokens_per_j"])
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
    assert evaluated["results"]["power_w"] > 0
    assert evaluated["results"]["step_time_s"] > 0
    inspected_memory = inspection["fabric"]["memory"]
    evaluated_memory = evaluated["hardware"]["memory"]
    arrays = {tier: row["dram_energy"] for tier, row in inspected_memory.items() if "dram_energy" in row}
    assert len(arrays) == 1
    for tier, energy in arrays.items():
        assert energy == evaluated_memory[tier]["dram_energy"]
        assert energy["status"] == "estimated defaults"
        assert not energy["missing"]
        for console in (inspection_console, evaluation_console):
            assert f"{tier} DRAM energy (estimated defaults)" in console
            for quantity in energy["quantities"].values():
                assert quantity["value"] > 0 and quantity["label"] in console
    assert inspection["fabric"]["classification"] == evaluated["hardware"]["classification"] == "exploratory"
    assert "Design classification  exploratory" in inspection_console
    assert "Design classification  exploratory" in evaluation_console
    for console in (inspection_console, evaluation_console):
        assert "forwarded clock" in console and "receiver deskew" in console
    for key in ("memory.bonded_dram.organization.component_density_gib",
                "attachments.hybrid_sedram.lumped_endpoint.load_ff"):
        inspected_row = inspection["default_assumptions"][key]
        evaluated_row = evaluated["default_assumptions"][key]
        for field in ("value", "unit", "basis"):
            assert inspected_row[field] == evaluated_row[field]
        line = (f"Default assumption {key} = {inspected_row['value']:g} "
                f"{inspected_row['unit']}. {inspected_row['basis']}")
        assert line in inspection_console and line in evaluation_console

def test_bonded_read_window_latency_is_an_explicit_assertion(tmp_path, capsys):
    from vlsr.design import inspect_config

    _model(tmp_path / "model.json")
    config = _config(tmp_path, {"model": "model.json", "context": 8}, "fabric_direct_dram")
    nominal = inspect_config(config)["fabric"]["memory"]["dram"]["read_window"]
    field = "memory.dram.latency_ns"
    declaration = {"value": "80 ns", "scope": "memory.dram",
                   "source": "Hypothetical bonded DRAM device service budget for read-window sizing."}
    authored = yaml.safe_load(config.read_text())
    authored["asserted"] = {field: {**declaration, "scope": "memory.other"}}
    config.write_text(yaml.safe_dump(authored))
    with pytest.raises(ValueError, match=r"asserted\.memory\.dram\.latency_ns\.scope"):
        inspect_config(config)

    authored["asserted"][field] = declaration
    config.write_text(yaml.safe_dump(authored))
    report = tmp_path / "report.json"
    for args, section in ((("--inspect",), "fabric"), ((), "results")):
        assert _command(config, *args, "--json-out", str(report)) == 0
        output = capsys.readouterr().out
        row = json.loads(report.read_text())[section]["asserted"][field]
        assert row["value"] == 80
        assert row["classification"] == "asserted (user)"
        assert row["scope"] == declaration["scope"] and row["source"] == declaration["source"]
        assert "derived_value" not in row
        assert (f"{field} = {row['value']} [{row['classification']}] "
                f"{row['source']} | scope {row['scope']}") in output
        if section == "results":
            assert row["sensitivity"]["value"] == 80

    longer = {**declaration, "value": 2e9 * nominal["nominal_round_trip_s"]}
    authored["asserted"][field] = longer
    config.write_text(yaml.safe_dump(authored))
    tier = inspect_config(config)["fabric"]["memory"]["dram"]
    assert tier["latency_ns"] == longer["value"]
    window = tier["read_window"]
    assert window["reserved_bytes"] > nominal["reserved_bytes"]
    assert "memory.dram.device_array_timing" in window["estimated"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
@pytest.mark.parametrize("covered", [True, False], ids=["covered", "hot-uncovered"])
def test_direct_dram_characterized_circuit_closes_thermal_and_board_power(tmp_path, capsys, monkeypatch, covered):
    from test_dram_energy_paths import _reference_dram_circuit

    _model(tmp_path / "model.json")
    circuit = _reference_dram_circuit()
    circuit["rails_v"] = {"VDDC": 1.1, "VDDQ": 1.1, "VDDQL": 0.4, "VPP": 1.8}
    circuit["refresh"]["all_bank"]["rows_per_bank"] = 1
    hardware = {"extends": "fabric_direct_dram", "asserted": {
        "memory.dram.dram_circuit": {
            "scope": "memory.dram", "value": circuit, "source": "Synthetic bonded array circuit fixture.",
        },
        "links.dram_attachment.leakage_w_per_lane": {
            "scope": "links.dram_attachment", "value": 1e-6, "source": "Synthetic attachment standby fixture.",
        },
    }}
    hardware = _with_between_standby(hardware)
    if not covered:
        hardware.update(power_limit_scope="kernel", power_delivery={
            "die": "logic", "grid": "nangate45_orfs_m1_m4_m7", "pad_kind": "microbump",
            "pad_pitch_um": 50, "pad_spacing_sites": 3, "max_dc_drop_fraction": 1e-6,
            "source": "Synthetic tight rail budget for testing the coverage gate.",
        })
    config = _config(tmp_path, {"model": "model.json", "context": 8}, hardware)
    if not covered:
        from vlsr import power_delivery
        from vlsr.thermal import PackageThermal

        original_assess = PackageThermal.assess
        peak_drop = power_delivery.peak_grid_drop_v
        drop_bounds = []

        def assess_hot(self, power, **kwargs):
            point = original_assess(self, power, **kwargs)
            assert "dram/0" in point.get("tj_c", {}), point.get("reason")
            point["tj_c"]["dram/0"] = 100
            point.update(status="over junction limit", reason="Provisional hot-point junction verdict.",
                         margin_c=-6, max_active_static_w=200)
            return point

        def record_drop_bound(delivery, watts):
            voltage = peak_drop(delivery, watts)
            drop_bounds.append((voltage, delivery["max_dc_drop_v"]))
            return voltage

        monkeypatch.setattr(PackageThermal, "assess", assess_hot)
        monkeypatch.setattr(power_delivery, "peak_grid_drop_v", record_drop_bound)
        config.write_text(yaml.safe_dump({**yaml.safe_load(config.read_text()),
                                         "options": {"thermal_policy": "throttle"}}))

    output = tmp_path / "result.json"
    assert _command(config, "--json-out", str(output)) == 0
    evaluated = json.loads(output.read_text())
    constraints = evaluated["constraints"]
    thermal = constraints["thermal"]
    energy = constraints["energy_j_per_rank"]
    if not covered:
        field = "memory.dram.dram_circuit.standby"
        status = "unqualified DRAM temperature"
        assert evaluated["results"]["feasible"] is None
        assert evaluated["results"]["power_w"] is None
        assert energy is None
        assert constraints["board_power_constraint"]["status"] == "unchecked"
        assert constraints["thermal_constraint"]["status"] == "unchecked"
        assert field in constraints["board_power_constraint"]["missing"]
        assert thermal["status"] == status
        assert thermal["clock_domain"] == {"name": "shared", "factor": 1.0, "binding": []}
        assert thermal["clock_search"]["tested_factors"] == [1.0]
        assert thermal["clock_search"]["trials"] == [
            {"factor": 1.0, "status": status, "board_limit_exceeded": None, "dram_energy_missing": [field]}]
        assert drop_bounds and all(voltage > budget for voltage, budget in drop_bounds)
        assert thermal["power_delivery"]["dc_drop_status"] == "unchecked"
        assert thermal["power_delivery"]["status"] == "unqualified"
        assert "dc_drop_check_v" not in thermal["power_delivery"]
        assert "grid_limit_failure" not in thermal
        assert not {"margin_c", "board_power_w_per_rank", "clock_search_stop"}.intersection(thermal)
        assert not {"thermal limit", "power limit"}.intersection(constraints["clock_limited_by"])
        console = capsys.readouterr().out
        assert field in console and status in console
        for provisional in ("Provisional hot-point junction verdict", "over junction limit",
                            "no qualified clock found", "drop bound", "DC drop check"):
            assert provisional not in console
            assert provisional not in output.read_text()
        return

    assert evaluated["results"]["feasible"] is True
    assert thermal["source"]["backend"] == "hotspot"
    assert 0 < thermal["board_power_w_per_rank"] < 160
    standby = thermal["dram_temperature"]["dram"]
    assert standby["limiting_die"] == "dram/0"
    assert standby["standby_power_delta_w"] > 0
    assert standby["priced_refresh_mode"] == "all_bank"
    assert standby["refresh_energy_j_per_rank"] > 0
    assert energy["memory:dram"] > 0
    assert energy["link:dram_attachment"] > 0
    assert sum(energy.values()) / evaluated["results"]["step_time_s"] == pytest.approx(
        evaluated["results"]["power_w"])

    capsys.readouterr()
    del circuit["act_pre"]["cell_per_bit"]
    _config(tmp_path, {"model": "model.json", "context": 8}, hardware)
    assert _command(config, "--json-out", str(output)) == 2
    error = capsys.readouterr().err
    assert "asserted.memory.dram.dram_circuit.value.act_pre.cell_per_bit: required" in error


def test_serving_graph_cli_exposes_stages_transfer_and_binding(tmp_path, capsys):
    _model(tmp_path / "model.json")
    workload = {"model": "model.json", "context": 8}
    design = tmp_path / "graph.yaml"
    design.write_text(yaml.safe_dump({
        "pools": {"prompt": {"hardware": "fabric_hbm"}, "generate": {"hardware": "fabric_hbm"}},
        "stages": [{"name": "prefill", "pool": "prompt", "workload": {**workload, "phase": "prefill"}},
                   {"name": "decode", "pool": "generate", "workload": {**workload, "phase": "decode"}}],
        "links": {"cache": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 45, "length_mm": 50}},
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
    from vlsr import design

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
    from vlsr.design import evaluate_config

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
    from vlsr.cli import _print_serving_result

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
    from vlsr.cli import _print_weight_delivery

    _print_weight_delivery({"gddr": {"bandwidth": {"device_peak_bytes_per_s": 2e9,
        "device_stream_bytes_per_s": 1e9, "weight_port_bytes_per_s": None,
        "effective_weight_bytes_per_s": None, "binding": "end-to-end limit unknown"}}})
    console = capsys.readouterr().out
    assert "gddr weight delivery" in console and "logic intake unavailable" in console
    assert "effective rate unavailable" in console and "weight placement ineligible" not in console


def test_speculative_floor_prints_each_branch_mapped_time(capsys):
    from vlsr.cli import _print_floor_constraints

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


def test_worker_pool_process_warnings_stay_out_of_design_diagnostics(monkeypatch, tmp_path):
    import sys
    import warnings
    from types import SimpleNamespace

    from vlsr import design

    # joblib is optional (it comes with AccelForge). Only its install location matters to the filter.
    package = tmp_path / "joblib"
    monkeypatch.setitem(sys.modules, "joblib", SimpleNamespace(__file__=str(package / "__init__.py")))
    tracker = package / "externals" / "loky" / "backend" / "resource_tracker.py"

    def evaluate(data, root, detail):
        warnings.warn_explicit("resource_tracker: process died unexpectedly", UserWarning, str(tracker), 1)
        warnings.warn("declared input outside its characterized range", UserWarning)
        return {"kind": "inference", "results": {"feasible": True}}

    monkeypatch.setattr(design, "_evaluate_config", evaluate)
    result = design.evaluate_config({"hardware": "fabric_hbm"})
    assert result["diagnostics"] == ["declared input outside its characterized range"]

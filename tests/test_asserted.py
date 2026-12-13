"""A single physical assertion interface across declaration forms."""

import ast
from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from noblewoods.asserted import LABEL, resolve
from noblewoods.cli import main
from noblewoods.design import evaluate_config, inspect_config
from noblewoods.run import load_hw, save_workload
from test_rate_properties import declaration, workload


ROOT = Path(__file__).resolve().parents[1]
PATH = "compute.vpu.launch_overhead_us"
RECORD = {"value": "2us", "source": "Dispatch trace for one queue.", "scope": "compute.vpu"}


def hardware(form):
    if form == "fabric":
        return "fabric_hbm"
    if form == "mixed":
        raw = yaml.safe_load((ROOT / "examples/design/rate_mixed_attention.yaml").read_text())["hardware"]
        raw["logic"]["compute"][1]["name"] = "vpu"
        return raw
    hw = declaration()
    hw["compute"][0].update(name="vpu", launch_overhead_us=1)
    if form == "tensor":
        hw["compute"].append({"name": "matrix", "kind": "tensor_core", "freq_ghz": 1,
                              "shape": [4, 4, 4], "macs_per_pe_per_cycle": {"bf16": 16}})
    if form == "bare":
        hw.pop("format")
        hw.pop("limitations")
        hw["memory"][0].pop("attachment")
    return hw


@pytest.mark.parametrize("form", ["bare", "rate", "tensor", "fabric", "mixed"])
@pytest.mark.parametrize("encoding", ["yaml", "json"])
def test_same_assertion_across_hardware_forms(tmp_path, capsys, form, encoding):
    raw = hardware(form)
    model = tmp_path / "ops.json"
    save_workload(workload(), model)
    config = {"hardware": raw, "workload": {"model": str(model)}, "asserted": {PATH: RECORD},
              "options": {"exclude_terms": ["thermal"]}}
    path = tmp_path / f"design.{encoding}"
    path.write_text((json.dumps if encoding == "json" else yaml.safe_dump)(config))
    inspected = inspect_config(path)
    assert next(unit for unit in inspected["compute"] if unit["name"] == "vpu")["launch_overhead_us"] == 2
    row = inspected["fabric"]["asserted"][PATH]
    assert row["classification"] == LABEL
    assert row["scope"] == RECORD["scope"] and row["source"] == RECORD["source"]
    if form in {"bare", "rate", "tensor"}:
        assert row["derived_value"] == 1
    result = evaluate_config(path, detail=True)
    assert result["report"]["host_issue_s"] == pytest.approx(2e-6)
    effect = result["results"]["asserted"][PATH]
    assert effect["sensitivity"]["tokens_per_s"] < 0
    assert effect["reference"]["tokens_per_s"] > result["results"]["tokens_per_s"]
    out = tmp_path / "result.json"
    assert main(["design", str(path), "--json-out", str(out)]) == 0
    console = capsys.readouterr().out
    assert LABEL in console and RECORD["scope"] in console and RECORD["source"] in console
    assert "Sensitivity" in console
    assert json.loads(out.read_text())["results"]["asserted"][PATH] == effect


@pytest.mark.parametrize(("path", "change", "culprit"), [
    ("compute.vpu.typo", {}, "compute.vpu.typo"),
    (PATH, {"value": "2GB/s"}, PATH + ".value"),
    (PATH, {"value": -1}, PATH + ".value"),
    (PATH, {"value": True}, PATH + ".value"),
    (PATH, {"value": []}, PATH + ".value"),
    (PATH, {"source": None}, PATH + ".source"),
    (PATH, {"scope": None}, PATH + ".scope"),
    (PATH, {"scope": "memory.store"}, PATH + ".scope"),
    (PATH, {"typo": "unused"}, PATH + ".typo"),
])
@pytest.mark.parametrize("form", ["rate", "fabric"])
def test_bad_assertions_identify_the_field(form, path, change, culprit):
    with pytest.raises(ValueError) as error:
        inspect_config({"hardware": hardware(form), "asserted": {path: {**RECORD, **change}}})
    assert f"asserted.{culprit}" in str(error.value)


def test_scoped_pool_and_hardware_files(tmp_path):
    raw = deepcopy(hardware("rate"))
    raw["asserted"] = {PATH: RECORD}
    file = tmp_path / "hardware.json"
    file.write_text(json.dumps(raw))
    assert load_hw(file).unit("vpu").launch_overhead_us == 2
    model = tmp_path / "ops.json"
    save_workload(workload(), model)
    config = {
        "pools": {"one": {"hardware": str(file)}, "two": {"hardware": hardware("rate")}},
        "stages": [{"name": "decode", "pool": "two", "workload": {"model": str(model)}}],
        "schedule": {"policy": "sequential", "requests": {"decode_tokens": 1}},
        "asserted": {f"pools.two.{PATH}": {**RECORD, "scope": "pools.two", "value": "3us"}},
    }
    inspected = inspect_config(config)
    assert inspected["pools"]["one"]["fabric"]["asserted"][PATH]["value"] == 2
    config["pools"].pop("one")
    result = evaluate_config(config, detail=True)
    assert result["detail"]["decode"]["host_issue_s"] == pytest.approx(3e-6)
    assert result["stages"][0]["constraints"]["asserted"][PATH]["scope"] == "pools.two"


@pytest.mark.parametrize("value", [0.5, 4])
def test_controller_pipeline_and_derived_clock_reach_the_evaluator(value):
    hw = hardware("rate")
    hw["memory"][0].update(latency_ns=2, write_latency_ns=2, request_path=[])
    row = {"source": "Synchronous port allocation.", "scope": "memory.store"}
    ctl = {"clock_ghz": 1, "request_cycles": 3, "response_cycles": 1}
    hw["asserted"] = {
        "memory.controller_pipeline": {**row, "value": ctl},
        "memory.store.latency_ns": {**row, "value": f"{value}ns"},
    }
    result = inspect_config({"hardware": hw})
    assert result["memory"][0]["controller_pipeline"]["clock_ghz"] == 1
    assert result["memory"][0]["latency_ns"] == value
    assert result["fabric"]["asserted"]["memory.store.latency_ns"]["derived_value"] == 2


def test_generic_resolver_has_no_hardware_kind_gate():
    value, evidence = resolve(RECORD, path=PATH, derived=1, scope="compute.vpu",
                              parse=lambda value, _: float(value.removesuffix("us")))
    assert value == 2 and evidence["derived_value"] == 1
    assert resolve(None, path=PATH, derived=1, scope="compute.vpu", parse=float) == (1, None)

    offenders = []
    for file in sorted((ROOT / "noblewoods").rglob("*.py")):
        tree = ast.parse(file.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.If, ast.IfExp)):
                continue
            condition = ast.unparse(node.test).lower()
            acceptance = any(token in condition for token in ("vendor_software", "asserted", "timing_only"))
            discriminates = any(token in condition for token in ("is_gpu", "is_fabric", "timing_validation",
                                                                  "checks_metric_coverage", "characterized", "noblewoods.fabric/",
                                                                  "hw.tech"))
            if ("noblewoods.timing/1" in condition or acceptance and discriminates or
                    file.name in {"asserted.py", "evaluate.py"} and any(token in condition for token in
                                                      ("noblewoods.rates/", "noblewoods.fabric/", "is_gpu"))):
                offenders.append(f"{file.relative_to(ROOT)}:{node.lineno}")
    assert offenders == []


@pytest.mark.parametrize("card", ["a100_pcie_80gb", "rtx3070"])
def test_product_scope_uses_the_same_resolver(card):
    path = ROOT / "validation/gpu/design" / f"{card}.yaml"
    info = inspect_config({"hardware": str(path)})
    comparison = info["fabric"]["asserted"]["compute.cuda_cores.vector_rates.compare"]
    assert comparison["value"] == 64 and comparison["classification"] == LABEL
    assert comparison["scope"] == "compute.cuda_cores"


def test_assertions_survive_other_overrides(tmp_path):
    hw = hardware("rate")
    hw["asserted"] = {PATH: RECORD}
    path = tmp_path / "device.yaml"
    path.write_text(yaml.safe_dump(hw))
    compiled = load_hw(path, overrides={"memory.store.bandwidth": "16GB/s"})
    assert compiled.unit("vpu").launch_overhead_us == 2
    assert compiled.memory[0].bandwidth_bytes_per_s == 16e9
    assert compiled.meta["asserted_inputs"][PATH]["source"] == RECORD["source"]


def test_asserted_coefficient_replaces_a_characterized_link():
    hw = hardware("rate")
    hw["tech"] = "45nm"
    hw["links"] = {"wire": {"lanes": 8, "derive": {"kind": "wire_2d", "length_mm": 0.1}}}
    hw["memory"][0].update(link="wire", io_included=False)
    field = "links.wire.energy_pj_per_bit"
    hw["asserted"] = {field: {"value": "0.2pJ/bit", "source": "Link energy budget.", "scope": "links.wire"}}
    result = inspect_config({"hardware": hw})
    assert result["links"]["wire"]["energy_pj_per_bit"] == 0.2
    assert result["fabric"]["asserted"][field]["derived_value"] != 0.2


@pytest.mark.parametrize("form", ["rate", "fabric"])
def test_design_scoped_host_dispatch_uses_the_same_resolution(tmp_path, form):
    model = tmp_path / "ops.json"
    save_workload(workload(), model)
    field = "dispatch.host_submit_time"
    result = evaluate_config({
        "hardware": hardware(form), "workload": {"model": str(model)},
        "asserted": {field: {"value": "2500ns", "source": "Host issue budget.", "scope": "design"}},
        "options": {"exclude_terms": ["thermal"]},
    }, detail=True)
    assert result["report"]["host_issue_s"] == pytest.approx(2.5e-6)
    assert result["results"]["asserted"][field]["sensitivity"]["tokens_per_s"] < 0
    dispatch = result["fixed_operation_time"]["launch_dispatch"]
    assert dispatch["style"] == "asserted_software_eager"
    assert dispatch["asserted"][field]["source"] == "Host issue budget."
    assert dispatch["stage_seconds"]["host_submission_s"] == pytest.approx(2.5e-6)


@pytest.mark.parametrize("bad", [None, [], "dispatch"])
def test_invalid_serving_assertion_mapping(bad):
    with pytest.raises(ValueError, match=r"asserted: expected a mapping"):
        inspect_config({"pools": {"one": {"hardware": hardware("rate")}}, "asserted": bad})


def test_alternate_spellings_cannot_assert_one_field_twice():
    with pytest.raises(ValueError, match=r"asserted.units.vpu.launch_overhead_us: more than one assertion"):
        inspect_config({"hardware": hardware("rate"), "asserted": {
            PATH: RECORD, "units.vpu.launch_overhead_us": RECORD}})


def test_design_budget_uses_the_shared_assertion_and_is_consumed_before_link_pricing():
    from noblewoods.default_assumptions import inspect_defaults
    from noblewoods.evaluate import apply_overrides, get_path
    from noblewoods.presets import preset_path
    from noblewoods.spec import hardware_from_dict, load_yaml

    field = "attachments.scaleup_board.endpoint_budget.latency_ns"
    raw = load_yaml(preset_path("fabric_hbm_in_package"))
    reference = hardware_from_dict(raw)
    raw["asserted"] = {field: {"value": "0.5 us", "scope": "design", "source": "Independent latency allocation"}}

    result = inspect_defaults(lambda: {"hardware": hardware_from_dict(raw)})
    hw = result["hardware"]
    receipt = hw.meta["asserted_inputs"][field]
    baseline = reference.link("fabric_between").latency_ns
    assert hw.link("fabric_between").latency_ns == pytest.approx(baseline - 500)
    assert field not in result["default_assumptions"]
    assert receipt["classification"] == LABEL and receipt["derived_value"] == 1000
    assert get_path(hw, field) == pytest.approx(500)
    assert apply_overrides(hw, {field: 750}).link("fabric_between").latency_ns == pytest.approx(baseline - 250)
    raw["asserted"][field]["value"] = "100 pJ"
    with pytest.raises(ValueError, match=rf"asserted\.{field}\.value"):
        hardware_from_dict(raw)


def test_dram_budget_assertion_resolves_for_the_named_tier():
    from noblewoods.default_assumptions import inspect_defaults
    from noblewoods.presets import preset_path
    from noblewoods.spec import hardware_from_dict, load_yaml

    field = "memory.hbm.fabric_timing.hbm3.array_budget_ns.tRCD_read"
    raw = load_yaml(preset_path("fabric_hbm"))
    reference = hardware_from_dict(raw)
    raw["asserted"] = {field: {"value": "30 ns", "scope": "memory.hbm", "source": "Independent array budget"}}
    result = inspect_defaults(lambda: {"hardware": hardware_from_dict(raw)})
    timing = next(tier.dram_timing for tier in result["hardware"].memory if tier.name == "hbm")
    original = next(tier.dram_timing for tier in reference.memory if tier.name == "hbm")
    assert timing["timings_ns"]["tRCD_read"] > original["timings_ns"]["tRCD_read"]
    assert timing["timings_ns"]["tRCD_write"] == original["timings_ns"]["tRCD_write"]
    assert result["hardware"].meta["asserted_inputs"][field]["derived_value"] == 20
    assert "memory.fabric_timing.hbm3.array_budget_ns.tRCD_read" not in result["default_assumptions"]
    raw["asserted"][field]["scope"] = "memory.sram"
    with pytest.raises(ValueError, match=rf"asserted\.{field}\.scope"):
        hardware_from_dict(raw)


def test_asserted_package_load_replays_the_derived_reference_and_both_arms():
    from noblewoods.evaluate import evaluate
    from noblewoods.spec import hardware_from_dict

    raw = hardware("rate")
    raw["tech"] = "45nm"
    raw["links"] = {"wire": {"lanes": 8, "derive": {"kind": "hybrid_bond_3d", "pitch_um": 4}}}
    raw["memory"][0].update(link="wire", io_included=False, energy_pj_per_bit=2)
    field = "links.wire.package_wires.hybrid_bond.ground_ff"
    raw["asserted"] = {field: {"value": "4 fF", "scope": "links.wire", "source": "Independent ground load"}}

    result = evaluate(hardware_from_dict(raw), workload(), provenance=True)
    line = result.asserted[field]
    assert line["derived_value"] == 2
    assert line["reference"]["tokens_per_j"] > result.tokens_per_j
    assert line["sensitivity"]["tokens_per_j"] < 0
    arms = line["sensitivity"]["tokens_per_s_change_fraction"]
    assert arms["lower"] > 0 > arms["upper"]


def test_normative_command_minimum_can_be_asserted_for_a_declared_mode():
    from noblewoods.spec import hardware_from_dict

    raw = hardware("rate")
    memory = raw["memory"][0]
    memory.pop("stream_efficiency")
    memory.update(technology="hbm2e", capacity="16GiB", bandwidth="409.6GB/s", data_io_bits=1024,
                  device_io_bits=1024, lane_rate_gbps=3.2)
    field = "memory.store.dram_timing.devices.hbm2e.minimum_cycles.tCCD_S"
    raw["asserted"] = {field: {"value": "3 CK", "scope": "memory.store", "source": "Declared command scheduler"}}
    hw = hardware_from_dict(raw)
    timing = hw.memory[0].dram_timing
    assert timing["timings_ns"]["tCCD_S"] == 3 * timing["clock_ns"]
    assert hw.meta["asserted_inputs"][field]["derived_value"] == 2

"""A single physical assertion interface across declaration forms."""

import ast
from copy import copy, deepcopy
from io import StringIO
import json
from pathlib import Path

import pytest
import yaml

from noblewoods.asserted import LABEL, resolve
from noblewoods.cli import _print_characterized_compute, main
from noblewoods.design import evaluate_config, inspect_config
from noblewoods.run import load_hw, save_workload
from test_rate_properties import declaration, workload


ROOT = Path(__file__).resolve().parents[1]
PATH = "compute.vpu.launch_overhead_us"
RECORD = {"value": "2us", "source": "Dispatch trace for one queue.", "scope": "compute.vpu"}


def test_inline_topology_accounts_for_installed_port_idle():
    from noblewoods.evaluate import _board_static_power, resolved_interconnect
    from noblewoods.hardware_coverage import coverage

    raw = hardware("rate")
    interconnect = {"topology": "ring", "links_per_chip": 2, "link_bandwidth": "25GB/s",
                    "latency_us": 1, "energy_pj_per_bit": 5}
    raw["system"] = {"chips": 4, "interconnect": interconnect}
    unknown = load_hw(raw)
    assert coverage(unknown, (), include_idle=True)["idle_power"] == ["system.interconnect.idle_w_per_port"]
    interconnect["idle_w_per_port"] = 0.5
    installed = load_hw(raw)
    installed.meta.setdefault("fabric", {})["networks"] = {"legacy": {"links_per_chip": 2}}
    rated = resolved_interconnect(installed)
    assert rated.link is None
    assert rated.topology == "ring"
    assert rated.link_bandwidth_bytes_per_s == pytest.approx(25e9)
    assert rated.energy_pj_per_bit == pytest.approx(5)
    assert coverage(installed, (), include_idle=True)["idle_power"] == []
    _, die, total, *_ = _board_static_power(installed, None, True, [])
    assert die["static:interconnect"] == pytest.approx(1)
    assert total == pytest.approx(1)


def test_serving_ethernet_assertions_price_message_and_installed_endpoints():
    from types import SimpleNamespace

    from noblewoods.asserted import compile_serving_links
    from noblewoods.ethernet import link_model, rates
    from noblewoods.range_transport import message_cost_records, message_leg

    mode = "400GBASE-KR4"
    _, mac, bandwidth = rates(mode)
    circuit = link_model({"ethernet": mode, "kind": "test"}, mac, 4, 50, 150)["link_circuits"]
    route = {"ethernet": mode, "length_mm": 50, "link_circuits": circuit,
             "latency_s": circuit["fixed_latency_budget_ns"] * 1e-9, "propagation_s": (50 / 150) * 1e-9,
             "bandwidth_bytes_per_s": bandwidth, "timing_unknown": ("actual_endpoint_latency_ns",),
             "energy_pj_per_bit": None, "phy_idle_power_w": None, "endpoint_bytes_per_s": None,
             "endpoints": dict.fromkeys(("source", "sink"),
                                        SimpleNamespace(effective_bandwidth_bytes_per_s=bandwidth))}
    scope = "links.kv_fabric"
    declared = {f"{scope}.{field}": {"value": value, "source": "Test endpoint characterization", "scope": scope}
                for field, value in {"endpoint_bytes_per_s": "1GB/s", "energy_pj_per_bit": 4,
                                     "phy_idle_power_w": "0.75 W"}.items()}
    assert message_leg(route, 1500, 1).dynamic_j is None
    priced = compile_serving_links({"kv_fabric": route}, declared)["kv_fabric"]
    leg = message_leg(priced, 1500, 1)
    assert leg.hold_s == pytest.approx(1500 / 1e9, abs=1e-12)
    assert leg.dynamic_j == pytest.approx(1500 * 8 * 4e-12)
    assert leg.endpoint_w == {"source": 0.75, "sink": 0.75}
    assert sum(row["installed_w"] for row in message_cost_records(priced, leg, 1, 1).values()) == 1.5
    field = f"{scope}.phy_latency_s"
    latency = {field: {"value": "300ns", "source": "Controlled PHY timing", "scope": scope}}
    timed = compile_serving_links({"kv_fabric": route}, latency)["kv_fabric"]
    receipt = timed["link_circuits"]["characterized_inputs"]["actual_endpoint_latency_ns"]
    assert receipt["value"] == pytest.approx(300)
    assert receipt["scope"] == scope
    assert receipt["source"] == "Controlled PHY timing"
    assert timed["latency_s"] - timed["propagation_s"] == pytest.approx(300e-9)
    assert "actual_endpoint_latency_ns" not in timed["link_circuits"]["unresolved_reasons"]
    assert not timed["timing_unknown"]
    latency[field]["value"] = "2us"
    with pytest.raises(ValueError, match="exceeds the .* ns endpoint allocation"):
        compile_serving_links({"kv_fabric": route}, latency)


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
    if form == "bare":
        baseline = inspect_config({key: value for key, value in config.items() if key != "asserted"})
        baseline_fields = baseline["fabric"]["input_evidence"]["fields"]
        fields = inspected["fabric"]["input_evidence"]["fields"]
        assert {key: value for key, value in fields.items() if key != PATH} == {
            key: value for key, value in baseline_fields.items() if key != PATH
        }
        assert inspected["memory"] == baseline["memory"]
        leaf = fields[PATH]
        assert leaf["kind"] == "asserted"
        assert leaf["value"] == 2
        assert leaf["reason"] == RECORD["source"]
        assert leaf["scope"] == RECORD["scope"]

        inspection = tmp_path / "inspection.json"
        assert main(["design", str(path), "--inspect", "--json-out", str(inspection)]) == 0
        lines = [line.strip() for line in capsys.readouterr().out.splitlines()
                 if line.strip().startswith(f"{PATH} = ")]
        assert lines == [
            f"{PATH} = {leaf['value']} [{label}] {leaf['reason']} | scope {leaf['scope']}"
            for label in ("asserted", LABEL)
        ]
        assert json.loads(inspection.read_text())["fabric"]["input_evidence"]["fields"][PATH] == leaf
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


def test_asserted_compute_clock_scales_the_characterized_shared_domain():
    hardware = {"extends": "fabric_hbm", "logic": {"matrix_rows": 8}, "clock_domains": {"mode": "shared"}}
    baseline = inspect_config({"hardware": hardware})
    original = baseline["fabric"]["logic"]
    clock = original["matrix"]["clock_ghz"] / 2
    assertion = {"value": clock, "source": "Single clock divided by two in this test.", "scope": "compute.vpu"}
    declared = {"compute.vpu.freq_ghz": assertion}
    actual = inspect_config({"hardware": hardware, "asserted": declared})
    logic = actual["fabric"]["logic"]
    assert {unit["freq_ghz"] for unit in actual["compute"]} == {clock}
    assert logic["matrix"]["clock_ghz"] == logic["vector"]["clock_ghz"] == clock
    assert logic["matrix"]["clock_assertion"] == LABEL
    assert logic["matrix"]["clock_binding"] == original["matrix"]["clock_binding"]
    assert logic["ingress"]["peak_bytes_per_s"]["bf16"] == original["ingress"]["peak_bytes_per_s"]["bf16"] / 2
    assert logic["vector"]["operations_per_s_per_rank"]["exp"] == original["vector"]["operations_per_s_per_rank"]["exp"] / 2
    port = "operand_ingress_bytes_per_s_by_format"
    assert actual["compute"][0][port]["bf16"] == baseline["compute"][0][port]["bf16"] / 2
    console = StringIO()
    _print_characterized_compute(actual["fabric"], file=console)
    assert f"Shared clock is {LABEL}" in console.getvalue()
    assert "Vector timing lowers" not in console.getvalue()
    declared["compute.mxu.freq_ghz"] = {**assertion, "value": clock / 2, "scope": "compute.mxu"}
    with pytest.raises(ValueError, match="must share the same clock"):
        inspect_config({"hardware": hardware, "asserted": declared})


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


def test_design_budget_uses_the_shared_assertion_and_is_consumed_before_link_pricing(board_test_transport):
    from noblewoods.default_assumptions import inspect_defaults
    from noblewoods.evaluate import apply_overrides, get_path
    from noblewoods.presets import preset_path
    from noblewoods.spec import hardware_from_dict, load_yaml

    field = "attachments.test_board_transport.endpoint_budget.latency_ns"
    raw = load_yaml(preset_path("fabric_hbm_in_package"))
    between = raw["system"]["between"]
    between.pop("endpoint_characterization", None)
    between["attachment"] = "test_board_transport"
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


def test_assertion_replays_follow_the_selected_report(monkeypatch):
    from noblewoods import asserted
    from noblewoods.evaluate import _PendingAssertions, _evaluate, _selected_assertions, _selected_report_scope, evaluate
    from noblewoods.spec import hardware_from_dict

    raw = hardware("rate")
    raw["tech"] = "45nm"
    raw["links"] = {"wire": {"lanes": 8, "derive": {"kind": "hybrid_bond_3d", "pitch_um": 4}}}
    raw["memory"][0].update(link="wire", io_included=False, energy_pj_per_bit=2)
    field = "links.wire.package_wires.hybrid_bond.ground_ff"
    raw["asserted"] = {field: {"value": "4 fF", "scope": "links.wire", "source": "Independent ground load"}}
    spec = hardware_from_dict(raw)

    immediate = _evaluate(spec, workload(), provenance=True)
    assert immediate.asserted[field]["sensitivity"]["tokens_per_j"] < 0
    assert evaluate(spec, workload(), provenance=True).asserted == immediate.asserted

    replays = []
    replay = asserted.sensitivities
    monkeypatch.setattr(asserted, "sensitivities", lambda *args, **kwargs: replays.append(1) or replay(*args, **kwargs))
    token = _selected_report_scope.set(True)
    try:
        discarded = _evaluate(spec, workload(), provenance=True)
        held = _evaluate(spec, workload(), provenance=True)
    finally:
        _selected_report_scope.reset(token)
    assert isinstance(held.asserted, _PendingAssertions) and not held.asserted and not replays
    # A solver may hand back a copy of the evaluated report: every copy carries the same single replay.
    deep, shallow = deepcopy(held), copy(held)
    sibling = deepcopy(held)
    assert _selected_assertions(deep).asserted == immediate.asserted
    assert sibling.asserted == held.asserted == shallow.asserted == immediate.asserted
    assert sibling.asserted[field] is not held.asserted[field]
    assert len(replays) == 1
    assert _selected_assertions(shallow).asserted == _selected_assertions(held).asserted == immediate.asserted
    assert len(replays) == 1
    assert not discarded.asserted and isinstance(discarded.asserted, _PendingAssertions)

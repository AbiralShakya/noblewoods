"""Exercise exact routed compute through the common rate inputs."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from noblewoods.backends.openroad import matrix_catalog
from noblewoods.backends.openroad_vector import vector_bank
from noblewoods.cli import main
from noblewoods.evaluate import evaluate
from noblewoods.ir import Op, Workload
from noblewoods.mappers.base import EvaluationError
from noblewoods.spec import hardware_from_dict
from test_rate_hardware import _bare, _rates


def _config(unit):
    hardware = _bare()
    hardware.update(tech="freepdk45", compute=[unit])
    hardware["memory"][0].update(energy_pj_per_bit=0.25, leakage_w=0)
    return hardware


def _mesh():
    return _config({
        "name": "mesh", "kind": "systolic", "shape": [8, 8], "count": 2, "freq_ghz": 0.1,
        "assumptions": {"*": "Two instances of the selected routed mesh operate at the declared clock."},
        "characterization": {
            "implementation": "gemmini", "corner": "TypTyp", "format": "int8", "tile_rows": 1,
            "tile_columns": 1, "tile_latency": 0, "output_delay": 0, "mac_pipeline_stages": 0,
        },
    })


def _lanes(arithmetic="fp32_bf16"):
    return _config({
        "name": "lanes", "kind": "vector", "count": 2, "freq_ghz": 0.1,
        "assumptions": {"*": "Two instances of the selected routed bank operate at the declared clock."},
        "characterization": {
            "implementation": "fpnew", "corner": "TypTyp", "vector_lanes": 1,
            "vector_dividers": 1, "vector_pipeline_registers": 3, "vector_arithmetic": arithmetic,
        },
    })


def _mixed_lanes():
    hardware = _lanes("fp32")
    mixed = _lanes()["compute"][0]
    hardware["compute"].append({**mixed, "name": "mixed"})
    return hardware


def _console_manifest(console, unit):
    lines = console.split(f"  compute.{unit} routed capture\n", 1)[1].splitlines()
    manifest = {}
    for line in lines:
        if not line.startswith("    "):
            break
        key, value = line.strip().split(" = ", 1)
        manifest[key] = json.loads(value)
    return manifest


def test_matrix_scope_leakage_and_cli_parity(tmp_path, capsys):
    hardware = _mesh()
    row = hardware["compute"][0]
    bind = row["characterization"]
    capture, = [
        entry for entry in matrix_catalog()["banks"]
        if (entry["rows"], entry["columns"]) == tuple(row["shape"])
        and all(entry[key] == value for key, value in bind.items() if key not in ("implementation", "corner"))
    ]
    hw = hardware_from_dict(_rates(hardware))
    unit = hw.unit("mesh")
    assert hardware_from_dict(hardware).unit("mesh") == unit
    assert unit.peak_macs_per_s("int8") == pytest.approx(2 * 8 * 8 * 0.1e9)
    with pytest.raises(KeyError, match="no rate for format"):
        unit.peak_macs_per_s("bf16")
    assert not unit.operand_ingress_bytes_per_s
    assert unit.energy_pj_per_mac == {"int8": capture["energy_pj_per_mac"]}
    assert unit.stationary_write_energy_pj == {"int8": capture["weight_shift_pj_per_write"]}
    assert unit.leakage_w == pytest.approx(2 * capture["leakage_w"], abs=0)
    assert hw.meta["compute_powered_idle_w"]["mesh"] == pytest.approx(
        2 * 0.1 * capture["idle_pj_per_cycle"] / 1000, abs=0)
    row["operand_ingress_bytes_per_s"] = "8GB/s"
    supplied = hardware_from_dict(_rates(hardware)).unit("mesh")
    assert supplied.operand_ingress_bytes_per_s == 8e9
    assert supplied.peak_macs_per_s("int8") == unit.peak_macs_per_s("int8")

    design, output = tmp_path / "design.json", tmp_path / "inspect.json"
    design.write_text(json.dumps({"hardware": _rates(hardware)}))
    assert main(["design", str(design), "--inspect", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    key = "compute.mesh.energy_pj_per_mac.int8"
    record = fields[key]
    manifest = record["manifest"]
    assert record["value"] == capture["energy_pj_per_mac"]
    assert manifest["capture_sha256"] == capture["capture_sha256"]
    assert f"{key} = {record['value']}" in console
    assert _console_manifest(console, "mesh") == manifest


def test_vector_cli_reports_each_exact_bank(tmp_path, capsys):
    design, output = tmp_path / "design.json", tmp_path / "inspect.json"
    design.write_text(json.dumps({"hardware": _rates(_mixed_lanes())}))
    assert main(["design", str(design), "--inspect", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    manifests = {name: fields[f"compute.{name}.energy_pj_per_vector_op.add"]["manifest"]
                 for name in ("lanes", "mixed")}
    assert manifests["lanes"]["sha256"] == manifests["mixed"]["sha256"]
    assert manifests["lanes"]["capture_sha256"] != manifests["mixed"]["capture_sha256"]
    for name, manifest in manifests.items():
        assert _console_manifest(console, name) == manifest


def test_vector_energy_tracks_the_executed_instruction():
    row, _ = vector_bank(1, 1, 3, "fp32_bf16")
    hw = hardware_from_dict(_rates(_lanes()))
    unit = hw.unit("lanes")
    useful_work = 32
    for fmt, kind, opcode in (("bf16", "add", "bf16_add"), ("fp32", "compare", "compare")):
        op = Op(kind, "vector", "decode", useful_work, fmt, vector_ops={kind: useful_work})
        workload = Workload("test", "decode", 1, 1, 1, [op])
        report = evaluate(hw, workload, include_latency=False)
        expected = useful_work * row["instructions"][opcode]["dynamic_pj"] * 1e-12
        assert report.energy_by_component["compute:lanes"] == pytest.approx(expected, abs=0)
        assert "compute.lanes.leakage_w" not in report.metric_coverage.get("step_energy", ())
    assert unit.leakage_w == pytest.approx(2 * row["leakage_w"], abs=0)


def test_vector_missing_implementations_are_incompatible():
    hw = hardware_from_dict(_rates(_lanes("fp32")))
    op = Op("add", "vector", "decode", 32, "bf16", vector_ops={"add": 32})
    for operation, message in ((op, "bf16.*add"), (replace(op, compute_fmt="fp32", vector_ops={}), "untyped FLOPs")):
        with pytest.raises(EvaluationError, match=message):
            evaluate(hw, Workload("test", "decode", 1, 1, 1, [operation]), include_latency=False)


def test_vector_route_selects_bank_at_operation_precision():
    hw = hardware_from_dict(_rates(_mixed_lanes()))
    fp32 = Op("compare", "vector", "decode", 32, "fp32", vector_ops={"compare": 32})
    bf16 = Op("add", "vector", "decode", 32, "bf16", vector_ops={"add": 32})
    report = evaluate(hw, Workload("test", "decode", 1, 1, 1, [fp32, bf16]), include_latency=False)
    for unit, opcode in (("lanes", "compare"), ("mixed", "bf16_add")):
        expected = 32 * hw.unit(unit).energy_pj_per_vector_op[opcode] * 1e-12
        assert report.energy_by_component[f"compute:{unit}"] == pytest.approx(expected, abs=0)
    with pytest.raises(EvaluationError, match="bf16.*add"):
        evaluate(hw, Workload("test", "decode", 1, 1, 1, [bf16]),
                 include_latency=False, unit_for={"vector": "lanes"})


def test_vector_dependency_selects_a_clocked_bank():
    hardware = _lanes()
    hardware["compute"].insert(0, {
        "name": "throughput", "kind": "vector", "vector_ops_per_s": {"add:fp32": "1Gop/s"},
        "assertion": "One billion independent additions per second.",
    })
    hw = hardware_from_dict(_rates(hardware))
    add = Op("add", "vector", "decode", 32, "fp32", vector_ops={"add": 32})
    workload = Workload("test", "decode", 1, 1, 1, [add])
    assert evaluate(hw, workload, include_latency=False).ops[0].units == ["throughput"]
    dependent = replace(workload, ops=[replace(add, vector_dependency=("add",))])
    cost = evaluate(hw, dependent, include_latency=False).ops[0]
    bank = hw.unit("lanes")
    assert cost.units == ["lanes"]
    assert cost.terms_s["vector_dependency"] == pytest.approx(bank.vector_instructions["add"] / 0.1e9)
    with pytest.raises(EvaluationError, match="dependent issue latency needs a clocked compute unit"):
        evaluate(hw, dependent, include_latency=False, unit_for={"vector": "throughput"})


def test_scaled_cast_selects_a_bank_for_both_instructions():
    hardware = _lanes()
    hardware["compute"].insert(0, {
        "name": "caster", "kind": "vector", "freq_ghz": 1, "vector_rates": {"convert:fp32": 1},
        "assertion": "One conversion per cycle.",
    })
    hw = hardware_from_dict(_rates(hardware))
    cast = Op("cast", "vector", "decode", 0, "fp32", vector_ops={"convert": 32},
              vector_conversions=(("fp32", "bf16", 32, True),))
    workload = Workload("test", "decode", 1, 1, 1, [cast])
    cost = evaluate(hw, workload, include_latency=False).ops[0]
    bank = hw.unit("lanes")
    expected = 32 * sum(bank.energy_pj_per_vector_op[opcode] for opcode in ("mul", "float_to_bf16")) * 1e-12
    assert cost.units == ["lanes"]
    assert cost.energy_by_component["compute:lanes"] == pytest.approx(expected, abs=0)
    with pytest.raises(EvaluationError, match="unit 'caster' has no positive 'mul' rate at fp32"):
        evaluate(hw, workload, include_latency=False, unit_for={"vector": "caster"})
    hardware["compute"][0]["vector_rates"]["mul:fp32"] = 1
    dependent = replace(workload, ops=[replace(cast, vector_dependency=("convert",))])
    cost = evaluate(hardware_from_dict(_rates(hardware)), dependent, include_latency=False).ops[0]
    assert cost.units == ["caster"]
    assert cost.terms_s["vector_dependency"] == pytest.approx(2 / 1e9)


def test_scaled_cast_rejects_a_clockless_bank_with_both_rates():
    hardware = _lanes()
    hardware["compute"].insert(0, {
        "name": "throughput", "kind": "vector",
        "vector_ops_per_s": {"mul:fp32": "1Gop/s", "convert:fp32": "1Gop/s"},
        "assertion": "Independent multiply and conversion throughput.",
    })
    hw = hardware_from_dict(_rates(hardware))
    cast = Op("cast", "vector", "decode", 0, "fp32", vector_ops={"convert": 32},
              vector_conversions=(("fp32", "bf16", 32, True),))
    workload = Workload("test", "decode", 1, 1, 1, [cast])
    cost = evaluate(hw, workload, include_latency=False).ops[0]
    bank = hw.unit("lanes")
    expected = 32 * sum(bank.energy_pj_per_vector_op[opcode] for opcode in ("mul", "float_to_bf16")) * 1e-12
    assert cost.units == ["lanes"]
    assert cost.energy_by_component["compute:lanes"] == pytest.approx(expected, abs=0)
    with pytest.raises(EvaluationError, match="dependent issue latency needs a clocked compute unit"):
        evaluate(hw, workload, include_latency=False, unit_for={"vector": "throughput"})


def test_scaled_cast_cannot_split_its_recipe_across_clocked_banks():
    hardware = _config({
        "name": "caster", "kind": "vector", "freq_ghz": 1, "vector_rates": {"convert:fp32": 1},
        "assertion": "One conversion per cycle.",
    })
    hardware["compute"].append({
        "name": "multiplier", "kind": "vector", "freq_ghz": 1, "vector_rates": {"mul:fp32": 1},
        "assertion": "One multiply per cycle.",
    })
    cast = Op("cast", "vector", "decode", 0, "fp32", vector_ops={"convert": 32},
              vector_conversions=(("fp32", "bf16", 32, True),))
    workload = Workload("test", "decode", 1, 1, 1, [cast])
    with pytest.raises(EvaluationError, match="scaled conversion needs one clocked bank"):
        evaluate(hardware_from_dict(_rates(hardware)), workload, include_latency=False)

    hardware["compute"][1]["vector_rates"]["convert:fp32"] = 1
    hardware["compute"][1]["energy_pj_per_vector_op"] = {"mul": 2, "convert": 3}
    hw = hardware_from_dict(_rates(hardware))
    cost = evaluate(hw, workload, include_latency=False).ops[0]
    assert cost.units == ["multiplier"]
    multiply_energy_j = 32 * 2 * 1e-12
    conversion_energy_j = 32 * 3 * 1e-12
    assert cost.energy_by_component["compute:multiplier"] == multiply_energy_j + conversion_energy_j


def test_class_routing_respects_unit_for():
    hardware = _config({
        "name": "arith", "kind": "vector", "freq_ghz": 1, "vector_rates": {"add:fp32": 1},
        "assertion": "One addition per cycle.",
    })
    hardware["compute"].append({
        "name": "comparator", "kind": "vector", "freq_ghz": 1, "vector_rates": {"compare:fp32": 1},
        "assertion": "One comparison per cycle.",
    })
    hw = hardware_from_dict(_rates(hardware))
    op = Op("class split", "vector", "decode", 32, "fp32", vector_ops={"add": 32, "compare": 32})
    workload = Workload("test", "decode", 1, 1, 1, [op])
    assert evaluate(hw, workload, include_latency=False).ops[0].units == ["arith", "comparator"]
    with pytest.raises(EvaluationError, match="unit 'arith' has no positive 'compare' rate at fp32"):
        evaluate(hw, workload, include_latency=False, unit_for={"vector": "arith"})


def test_vector_opcodes_and_overrides_match_precision():
    hw = hardware_from_dict(_rates(_lanes()))
    raw = Op("integer product", "vector", "decode", 32, "int32", vector_ops={"int_mul": 32})
    report = evaluate(hw, Workload("test", "decode", 1, 1, 1, [raw]), include_latency=False)
    expected = 32 * hw.unit("lanes").energy_pj_per_vector_op["int_mul"] * 1e-12
    assert report.energy_by_component["compute:lanes"] == pytest.approx(expected, abs=0)
    for operation, message in (
        (replace(raw, compute_fmt="fp32"), "fp32.*int_mul"),
        (replace(raw, vector_ops={"fma": 32}), "int32.*fma"),
        (replace(raw, compute_fmt="fp32", vector_ops={"bf16_add": 32},
                 vector_storage_lowered=True), "fp32.*bf16_add"),
        (replace(raw, compute_fmt="fp32", vector_ops={"mul": 32},
                 vector_implementation={"mul": {"int_mul": 1}}), "override differs"),
    ):
        with pytest.raises(EvaluationError, match=message):
            evaluate(hw, Workload("test", "decode", 1, 1, 1, [operation]), include_latency=False)



def test_int64_vector_work_needs_a_characterized_64_bit_instruction():
    # A routed bank has 32-bit integer lanes. A 64-bit add is never priced as one lane add, which
    # would drop its carry and high word, even when an override names that instruction.
    add = Op("wide add", "vector", "decode", 32, "int64", vector_ops={"add": 32})
    routed = hardware_from_dict(_rates(_lanes()))
    for operation in (add, replace(add, vector_implementation={"add": {"int_add": 1}})):
        with pytest.raises(EvaluationError, match="no measured int64 add instruction on 'lanes'"):
            evaluate(routed, Workload("test", "decode", 1, 1, 1, [operation]), include_latency=False)

    hardware = _config({
        "name": "wide", "kind": "vector", "freq_ghz": 1, "vector_rates": {"i64_add": 2},
        "vector_instructions": {"i64_add": 3}, "energy_pj_per_vector_op": {"i64_add": 5},
        "assertion": "Two 64-bit adds issue per cycle with a three-cycle result latency.",
    })
    clocked = hardware_from_dict(_rates(hardware))
    with pytest.raises(EvaluationError, match="no characterized int64 add instruction on 'wide'"):
        evaluate(clocked, Workload("test", "decode", 1, 1, 1, [add]), include_latency=False)
    native = replace(add, vector_implementation={"add": {"i64_add": 1}})
    report = evaluate(clocked, Workload("test", "decode", 1, 1, 1, [native]), include_latency=False)
    assert report.ops[0].units == ["wide"]
    assert report.energy_by_component["compute:wide"] == pytest.approx(32 * 5e-12, abs=0)
    # Independent adds: 16 issue cycles cover the three-cycle result latency.
    assert report.ops[0].terms_s["compute:wide"] == pytest.approx(max(32 / 2, 3) / 1e9, abs=0)

def test_mismatched_implementation_is_rejected():
    base = _mesh()
    for section, field, value, error in (
        ("compute", "dataflow", "output_stationary", "dataflow conflicts"),
        ("compute", "energy_pj_per_mac", {"int8": 0}, "energy_pj_per_mac conflicts"),
        ("compute", "freq_ghz", 100, "routed capture"),
        ("characterization", "format", "fp16", "requires format"),
        ("characterization", "corner", "SlowSlow", "TypTyp"),
    ):
        point = deepcopy(base)
        item = point["compute"][0]
        (item if section == "compute" else item["characterization"])[field] = value
        with pytest.raises(ValueError, match=error):
            hardware_from_dict(point)
    base["package"] = {"static_power_w": 1}
    with pytest.raises(ValueError, match="overlap the package static"):
        hardware_from_dict(base)

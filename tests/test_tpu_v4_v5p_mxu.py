import json
from dataclasses import replace

import pytest

from noblewoods.cli import main
from noblewoods.ir import FORMAT_BITS, Access, Op, Tensor
from noblewoods.mappers.builtin import AnalyticMapper
from noblewoods.run import load_hw
from test_evaluate_helpers import gemm


@pytest.mark.parametrize("preset", ["google_tpu_v4", "google_tpu_v5p"])
def test_tpu_bf16_mxu_spill_and_evidence(preset, tmp_path, capsys):
    hardware = load_hw(preset)
    mxu = next(unit for unit in hardware.compute if unit.name == "mxu")
    assert mxu.accumulator_fmt["bf16"] == "fp32"

    op = gemm("folded", 16, 32, 256)
    hbm = next(level for level in hardware.memory if level.name == "hbm")
    homes = {access.tensor.name: hbm for access in op.accesses}
    mapper = AnalyticMapper()
    wide = mapper.map(op, mxu, hardware, homes).accesses
    bf16_mxu = replace(mxu, accumulator_fmt={"bf16": "bf16"})
    narrow = mapper.map(op, bf16_mxu, hardware, homes).accesses
    # Two K folds give one partial-sum read and write in VMEM, which holds the accumulator scratch,
    # and the BF16 output write to its HBM home.
    assert (wide["vmem"]["folded.y"].read_bytes, wide["vmem"]["folded.y"].write_bytes) == (2048, 2048)
    assert (narrow["vmem"]["folded.y"].read_bytes, narrow["vmem"]["folded.y"].write_bytes) == (1024, 1024)
    for traffic in (wide[hbm.name]["folded.y"], narrow[hbm.name]["folded.y"]):
        assert (traffic.read_bytes, traffic.write_bytes) == (0, 1024)

    config = tmp_path / "device.yaml"
    config.write_text(f"hardware: {preset}\n", encoding="utf-8")
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    console = capsys.readouterr().out
    rate_path = "compute.mxu.macs_per_pe_per_cycle.bf16"
    rate = fields[rate_path]
    assert rate["kind"] == "derived"
    assert rate["source"] == "https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm#tpu-chip"
    assert rate["value"] == 1
    assert f"{rate_path} = 1 [derived] {rate['source']} | inputs {', '.join(rate['inputs'])}" in console


@pytest.mark.parametrize(
    ("preset", "fmt"),
    [("google_tpu_v4", "int8"), ("google_tpu_v5p", "int4"), ("google_tpu_v5p", "int8")],
)
def test_tpu_integer_mxu_spill(preset, fmt, tmp_path, capsys):
    hardware = load_hw(preset)
    mxu = hardware.unit("mxu")
    assert mxu.accumulator_fmt[fmt] == "int32"

    m, n, k = 16, 32, 256
    operand_bytes = FORMAT_BITS[fmt] / 8
    weights = Tensor("weights", "weight", k * n * operand_bytes, fmt)
    inputs = Tensor("inputs", "activation", m * k * operand_bytes, fmt)
    outputs = Tensor("outputs", "activation", m * n * operand_bytes, fmt)
    op = Op(
        "folded", "matmul", "decode", 2.0 * m * n * k, fmt,
        (Access(weights, weights.bytes), Access(inputs, inputs.bytes), Access(outputs, 0, outputs.bytes)),
        m=m, n=n, k=k,
    )
    hbm = next(level for level in hardware.memory if level.name == "hbm")
    homes = {access.tensor.name: hbm for access in op.accesses}
    mapper = AnalyticMapper()
    wide = mapper.map(op, mxu, hardware, homes).accesses
    narrower_mxu = replace(mxu, accumulator_fmt={fmt: fmt})
    narrow = mapper.map(op, narrower_mxu, hardware, homes).accesses

    # INT32 partial sums of the two K folds stay in VMEM; only the final output reaches HBM.
    assert (wide["vmem"][outputs.name].read_bytes, wide["vmem"][outputs.name].write_bytes) == (2048, 2048)
    assert (narrow["vmem"][outputs.name].read_bytes, narrow["vmem"][outputs.name].write_bytes) == (
        outputs.bytes, outputs.bytes)
    for traffic in (wide[hbm.name][outputs.name], narrow[hbm.name][outputs.name]):
        assert (traffic.read_bytes, traffic.write_bytes) == (0, outputs.bytes)

    if preset == "google_tpu_v4":
        config = tmp_path / "device.yaml"
        config.write_text(f"hardware: {preset}\n", encoding="utf-8")
        output = tmp_path / "inspection.json"
        assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
        fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
        path = "compute.mxu.accumulator_fmt.int8"
        record = fields[path]
        assert (record["value"], record["kind"]) == ("int32", "derived")
        assert f"{path} = int32 [derived] {record['source']}" in capsys.readouterr().out

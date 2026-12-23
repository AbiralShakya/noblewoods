"""A100 preset: 32-bit integer vector rates (Qwen4 n-gram hashing) and the fp32 (no-TF32) FFMA matmul rate (Qwen4
indexer scores) are stated, at the CUDA guide's compute-capability 8.0 throughputs."""
import json

from vlsr.cli import main


def _fields(tmp_path):
    config = tmp_path / "design.yaml"
    config.write_text("hardware: nvidia_a100_sxm4_80gb\n")
    report = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(report)]) == 0
    return json.loads(report.read_text())["fabric"]["input_evidence"]["fields"]


def test_int32_and_fp32_rates(tmp_path):
    f = _fields(tmp_path)
    for op in ("int_add", "int_sub", "int_compare", "int_min", "int_max", "int_and", "int_shift_left", "int_mul"):
        assert f[f"compute.sm_fp32.vector_rates.{op}"]["value"] == 64
    assert f["compute.sm_fp32.vector_rates.int_to_float"]["value"] == 16
    # fp32 FFMA runs on sm_fp32 (64 FMA/clk/SM = 19.5 TFLOP/s on 108 SMs at 1.41 GHz), not padded to Tensor Core tiles
    assert f["compute.sm_fp32.macs_per_pe_per_cycle.fp32"]["value"] == 64
    assert "compute.sm_tensor.macs_per_pe_per_cycle.fp32" not in f

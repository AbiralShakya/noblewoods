import pytest

from noblewoods.design import _read_mapping
from noblewoods.ir import Access, Op, Tensor, format_bytes
from noblewoods.mappers import make_mapper
from noblewoods.presets import resolve_hardware_path
from noblewoods.rate_evidence import field_evidence
from noblewoods.run import load_hw


@pytest.mark.parametrize(
    "fmt,acc_fmt,peak_ops_per_s,document_suffix",
    [
        ("bf16", "fp32", 197e12, "/system-architecture-tpu-vm#tpu-chip"),
        ("int8", "int32", 393e12, "/accurate-quantized-training-aqt-for-tpu-v5e"),
    ],
)
def test_tpu_v5e_mxu_peak_and_partial_sum_format(fmt, acc_fmt, peak_ops_per_s, document_suffix):
    preset = "google_tpu_v5e"
    hardware = load_hw(preset)
    mxu = next(unit for unit in hardware.compute if unit.name == "mxu")
    raw = _read_mapping(resolve_hardware_path(preset))
    authored = next(unit for unit in raw["compute"] if unit["name"] == "mxu")
    assert mxu.count == 4
    assert tuple(mxu.shape) == (128, 128)
    assert field_evidence(authored, "count")["kind"] == "published"
    assert field_evidence(authored, "shape.0")["kind"] == "published"
    assert field_evidence(authored, "freq_ghz")["kind"] == "derived"
    assert field_evidence(authored, f"macs_per_pe_per_cycle.{fmt}")["kind"] == "derived"
    assert 2 * mxu.peak_macs_per_s(fmt) == pytest.approx(peak_ops_per_s, abs=0.5e12)
    assert mxu.accumulator_fmt[fmt] == acc_fmt
    evidence = field_evidence(authored, f"accumulator_fmt.{fmt}")
    assert evidence["kind"] == "published"
    assert evidence["source"]["document"].endswith(document_suffix)

    m, n, k = 8, 16, 256
    x = Tensor("x", "activation", format_bytes(m * k, fmt), fmt)
    w = Tensor("w", "weight", format_bytes(k * n, fmt), fmt)
    y = Tensor("y", "activation", format_bytes(m * n, acc_fmt), acc_fmt)
    accesses = (Access(x, read_bytes=x.bytes), Access(w, read_bytes=w.bytes), Access(y, write_bytes=y.bytes))
    op = Op("gemm", "matmul", "prefill", 2 * m * n * k, fmt, accesses, m=m, n=n, k=k)
    homes = {tensor.name: hardware.memory[0] for tensor in (x, w, y)}
    mapped = make_mapper("analytic").map(op, mxu, hardware, homes)
    output_traffic = [traffic["y"] for traffic in mapped.accesses.values() if "y" in traffic]
    assert sum(entry.read_bytes for entry in output_traffic) == m * n * 4
    assert sum(entry.write_bytes for entry in output_traffic) == y.bytes + m * n * 4

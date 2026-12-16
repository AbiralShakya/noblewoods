from dataclasses import replace

from noblewoods.backends.presets_real import raw
from noblewoods.ir import Access, Op, Tensor, format_bytes
from noblewoods.mappers import make_mapper
from noblewoods.rate_evidence import field_evidence
from noblewoods.run import load_hw


def test_tpu_v6e_bf16_accumulator_controls_fold_traffic():
    hardware = load_hw("google_tpu_v6e")
    mxu = next(unit for unit in hardware.compute if unit.name == "mxu")
    assert mxu.accumulator_fmt["bf16"] == "fp32"
    authored = next(unit for unit in raw("google_tpu_v6e")["compute"] if unit["name"] == "mxu")
    evidence = field_evidence(authored, "accumulator_fmt.bf16")
    assert evidence["kind"] == "published"
    assert evidence["source"]["document"].endswith("/system-architecture-tpu-vm#tpu-chip")

    m, n, k = 8, 16, 512
    x = Tensor("x", "activation", format_bytes(m * k, "bf16"), "bf16")
    w = Tensor("w", "weight", format_bytes(k * n, "bf16"), "bf16")
    y = Tensor("y", "activation", format_bytes(m * n, "bf16"), "bf16")
    op = Op("gemm", "matmul", "prefill", 2 * m * n * k, "bf16",
            (Access(x, read_bytes=x.bytes), Access(w, read_bytes=w.bytes), Access(y, write_bytes=y.bytes)),
            m=m, n=n, k=k)
    homes = {tensor.name: hardware.memory[0] for tensor in (x, w, y)}
    mapper = make_mapper("analytic")
    published = mapper.map(op, mxu, hardware, homes)
    narrower = mapper.map(op, replace(mxu, accumulator_fmt={"bf16": "bf16"}), hardware, homes)

    # Compare modeled partial-sum bytes across represented levels.
    published_output = [traffic["y"] for traffic in published.accesses.values() if "y" in traffic]
    narrower_output = [traffic["y"] for traffic in narrower.accesses.values() if "y" in traffic]
    assert sum(t.read_bytes for t in published_output) == m * n * 4
    assert sum(t.write_bytes for t in published_output) == y.bytes + m * n * 4
    assert sum(t.read_bytes for t in narrower_output) == m * n * 2
    assert sum(t.write_bytes for t in narrower_output) == y.bytes + m * n * 2

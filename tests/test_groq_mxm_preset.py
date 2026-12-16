"""Check the published MXM formats on the analytic partial-sum path."""

from noblewoods.backends import presets_real
from noblewoods.ir import Access, FORMAT_BITS, Op, Tensor
from noblewoods.mappers.builtin import AnalyticMapper


def test_groq_mxm_accumulator_formats_size_partial_sum_traffic():
    hw = presets_real.load("groq_tsp")
    mxm = next(unit for unit in hw.compute if unit.name == "mxm")
    sram = next(level for level in hw.memory if level.name == "mem_sram")
    mapper = AnalyticMapper()
    # One output element and two K folds exercise one partial-sum read and write.
    k = mxm.shape[0] + 1
    for input_fmt, accumulator_fmt in {"fp16": "fp32", "int8": "int32"}.items():
        assert mxm.accumulator_fmt[input_fmt] == accumulator_fmt
        operand_bytes = k * FORMAT_BITS[input_fmt] / 8
        output_bytes = FORMAT_BITS[input_fmt] / 8
        lhs = Tensor("lhs", "activation", operand_bytes, input_fmt)
        rhs = Tensor("rhs", "weight", operand_bytes, input_fmt)
        out = Tensor("out", "activation", output_bytes, input_fmt)
        op = Op(
            "two_fold_gemm", "matmul", "prefill", 2 * k, input_fmt,
            (Access(lhs, read_bytes=lhs.bytes), Access(rhs, read_bytes=rhs.bytes),
             Access(out, write_bytes=out.bytes)),
            m=1, n=1, k=k,
        )
        mapped = mapper.map(op, mxm, hw, {tensor.name: sram for tensor in (lhs, rhs, out)})
        traffic = mapped.accesses[sram.name][out.name]
        accumulator_bytes = FORMAT_BITS[accumulator_fmt] / 8
        assert traffic.read_bytes == accumulator_bytes
        assert traffic.write_bytes == out.bytes + accumulator_bytes

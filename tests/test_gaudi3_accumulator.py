from noblewoods.mappers.timeloop import partial_sum_bits
from noblewoods.run import load_hw


def test_gaudi3_mme_partial_sum_width():
    mme = load_hw("intel_gaudi3").unit("mme")
    assert set(mme.accumulator_fmt) == set(mme.macs_per_pe_per_cycle)
    for fmt in mme.macs_per_pe_per_cycle:
        assert partial_sum_bits(mme, fmt, out_bits=16, option=None) == 32

"""Keep Trainium2 device command geometry outside service characterization."""

from noblewoods.run import load_hw


def test_trainium2_hbm_service_granularity_is_unknown():
    hw = load_hw("aws_trainium2")
    hbm = next(level for level in hw.memory if level.name == "hbm")
    assert hbm.access_granularity_bytes is None
    assert hbm.indexed_read_issue_ns is None
    assert hbm.energy_pj_per_bit is None

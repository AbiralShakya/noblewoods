"""The evaluator's warning for operations without an energy input."""

from noblewoods.evaluate import missing_energy_warning


def test_no_missing_energy_gives_no_warning():
    assert missing_energy_warning(set(), {"dynamic_energy": ["memory.hbm.energy_pj_per_bit"]}) is None


def test_recorded_dynamic_gap_reports_energy_unavailable():
    coverage = {"dynamic_energy": ["memory.hbm.energy_pj_per_bit"], "step_energy": ["memory.hbm.energy_pj_per_bit"]}
    warning = missing_energy_warning({"memory.hbm.energy_pj_per_bit"}, coverage)
    assert warning == "energy unavailable: missing memory.hbm.energy_pj_per_bit"


def test_other_recorded_gaps_without_a_dynamic_gap_count_the_operation_as_zero():
    """Coverage that records only idle or power-delivery gaps must not be read as a dynamic-energy record."""
    coverage = {"idle_power": ["package.static_power_w"], "board_power": ["hardware.power_delivery: unavailable"]}
    warning = missing_energy_warning({"compute.vpu.energy_pj_per_vector_op.exp", "links.nvlink.energy_pj_per_bit"},
                                     coverage)
    assert warning == ("no energy given for: compute.vpu.energy_pj_per_vector_op.exp, links.nvlink.energy_pj_per_bit"
                       " (counted as 0 J)")


def test_untracked_coverage_counts_the_operation_as_zero():
    assert missing_energy_warning({"x"}, {}) == "no energy given for: x (counted as 0 J)"
    assert missing_energy_warning({"x"}, None) == "no energy given for: x (counted as 0 J)"

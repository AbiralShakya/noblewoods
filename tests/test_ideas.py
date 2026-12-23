"""Ideas as edits (vlsr/ideas): the books balance, and nothing leaks into ordinary runs."""
import pytest

from vlsr.ideas import Idea, compare, each, fuse, touch

SMALL = dict(phase="train_fwd", batch=1, context=1024)


def test_an_idea_that_changes_nothing_changes_nothing():
    for chip in ("nvidia_a100_sxm4_80gb", "nw45_final_fast"):
        found = compare(Idea("nothing", step=lambda s: each(s, lambda op: op)), "smollm2_135m", chip, batch=1, context=512)
        assert all(row["before"] == row["after"] for row in found.rows())


def test_fusing_removes_exactly_the_bytes_that_no_longer_travel():
    found = compare(Idea("epilogue", step=lambda s: fuse(s, "o_proj", "attn_residual_add", "post_attn_norm")), "smollm2_135m", "nvidia_a100_sxm4_80gb", **SMALL)
    # Per layer two reads: the attention output, and the sum the norm reads. Both are still written, since the backward pass is not in this step. 30 layers, 576 wide, bf16.
    saved = 30 * 2 * 1024 * 576 * 2
    hbm = next(row for row in found.rows() if row["part"] == "hbm" and row["what"] == "bytes_per_step")
    assert hbm["before"] - hbm["after"] == pytest.approx(saved, rel=1e-6)


def test_a_chip_idea_goes_through_the_chip_file():
    def one_stack(spec):
        spec["memory"]["hbm"]["stacks"] = 1
        return spec
    found = compare(Idea("one stack", chip=one_stack), "smollm2_135m", "nw45_vlsr_realistic", batch=1, context=512)
    power = {row["what"]: row for row in found.rows() if row["part"] == "step"}
    assert power["step_energy_j"]["after"] < power["step_energy_j"]["before"]


def test_a_wrong_name_is_an_error_and_not_a_silent_nothing():
    with pytest.raises(ValueError, match="no layer has an operation"):
        compare(Idea("typo", step=lambda s: fuse(s, "o_porj", "attn_residual_add")), "smollm2_135m", "nvidia_a100_sxm4_80gb", **SMALL)

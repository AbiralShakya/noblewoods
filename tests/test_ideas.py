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


def test_the_page_shows_both_sides_and_no_folder(tmp_path):
    import json
    from vlsr.ideas.view import trace
    found = compare(Idea("<b>& fused", step=lambda s: fuse(s, "o_proj", "attn_residual_add", "post_attn_norm")), "smollm2_135m", "nvidia_a100_sxm4_80gb",
                    phase="train_fwd", batch=1, context=1024)
    page = found.save(tmp_path / "out")
    text, data = page.read_text(), json.loads((tmp_path / "out" / "trace.json").read_text())
    assert "/" not in data["point"]["model"] and "/Users/" not in text and "/home/" not in text and "<b>&" not in text
    assert "http" not in text.split('id="data"')[0]                                   # nothing is fetched
    # What the page draws is what the engine reported.
    for side, own in (("before", found.before), ("after", found.after)):
        assert data[side]["summary"]["step_time_s"] == own.report["summary"]["step_time_s"]
        assert data[side]["idle_s"] + sum(o["time"] for o in data[side]["operations"]) == pytest.approx(own.report["summary"]["step_time_s"], rel=1e-9)
    # Only the two operations that stopped reading differ, in each of the 30 layers.
    assert sorted({n.split(".", 1)[1] for n in data["changed"]}) == ["attn_residual_add", "post_attn_norm"] and len(data["changed"]) == 60
    assert {p.name for p in (tmp_path / "out").iterdir()} >= {"index.html", "trace.json", "operations.csv", "resources.csv", "comparison.csv"}
    assert trace(found)["changed"] == data["changed"]


def test_the_error_comes_from_measurements_of_that_chip_and_phase_or_is_absent():
    from vlsr.ideas.view import measured
    from types import SimpleNamespace
    eager = SimpleNamespace(meta={"build_options": {"execution_style": "eager"}})
    at = lambda chip, phase, chips=1, fmt="bf16", step=eager: measured({"chip": chip, "phase": phase, "chips": chips, "summary": {"step_time_s": 1.0}},
                                                                       {"report": {"ops": [{"kind": "matmul", "compute_fmt": fmt}]}}, step)
    found = at("a100_train_eager", "train_fwd")
    assert len(found["errors"]) == 6 and found["blind"]
    low, high = found["step_time_s"]                                     # every past forward pass was predicted too fast, so the real step is longer
    assert 1.0 < low < high and low == pytest.approx(42.8 / 42.1, abs=2e-4) and high == pytest.approx(179.6 / 165.4, abs=2e-4)
    assert at("nw45_vlsr_realistic", "decode")["step_time_s"] is None      # one array in Verilog says nothing about a whole step
    # The error belongs to the file and the options it was found with: the bare preset prices a compiled step, a third of this one's time.
    assert at("nvidia_a100_sxm4_80gb", "train_fwd") == {} and at("a100_train_eager", "train_fwd", step=None) == {}
    assert at("a100_train_eager", "train_fwd", 4) == {} and at("nvidia_h100_sxm5", "train_fwd") == {} and at("nw45_vlsr_realistic", "train_bwd") == {}
    # Measured in BF16: says nothing about a step whose weights are INT8.
    assert at("a100_vllm_graph", "prefill")["errors"] and at("a100_vllm_graph", "prefill", fmt="int8") == {} and at("nvidia_a100_sxm4_80gb", "prefill") == {}


def test_the_forward_pass_we_measured_comes_with_its_error():
    """Qwen3-0.6B, 1 x 2,048 tokens: 42.8 ms measured. The calibrated file with eager kernels, and the bare preset without."""
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    same, point = Idea("nothing", step=lambda s: s), dict(phase="train_fwd", batch=1, context=2048)
    eager = compare(same, "qwen3_0p6b", str(root / "examples/systems/calibrated/a100_train_eager.yaml"), build={"execution_style": "eager"}, **point)
    from vlsr.ideas.view import trace
    said = trace(eager)["before"]["measured"]
    assert eager.before.report["summary"]["step_time_s"] == pytest.approx(42.8e-3, rel=0.03) and said["step_time_s"][0] <= 42.9e-3 <= said["step_time_s"][1]
    bare = compare(same, "qwen3_0p6b", "nvidia_a100_sxm4_80gb", **point)
    assert bare.before.report["summary"]["step_time_s"] < 0.4 * 42.8e-3 and trace(bare)["before"]["measured"] == {}

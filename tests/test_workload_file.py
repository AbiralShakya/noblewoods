"""vlsr/workload_file.py: what is written is what is read, both price it as the model itself, and the page about it cannot be changed alone."""
import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from vlsr import estimate, roofline
from vlsr import workload_file as wf

ROOT = Path(__file__).resolve().parents[1]
CHIP = {**yaml.safe_load((ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text()), "options": {"mapper": "analytic"}}
SIX = ("qwen4_35b_a3b", "qwen3_8b", "mixtral_8x7b", "nemotron_cascade3_30b_a3b", "qwen3_5_2b", "llama3_1_8b")
PHASES = {"decode": 16, "prompt": 1, "train_fwd": 1, "train_bwd": 1}


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("model", SIX)
def test_what_is_read_is_what_was_written_and_the_estimate_agrees_to_the_digit(tmp_path, model, phase):
    made = wf.write(model, tmp_path / "step.json", CHIP, phase, PHASES[phase], 2048)
    back = wf.read(tmp_path / "step.json")
    assert back.ops == made.ops and back.tensors() == made.tensors()
    assert (back.phase, back.batch, back.seq_len, back.tokens_per_step) == (made.phase, made.batch, made.seq_len, made.tokens_per_step)
    mine, own = wf.Estimate(CHIP).price(back), estimate.estimate(CHIP, model, phase, PHASES[phase], 2048)
    assert (mine["step_s"], mine["energy_j"]) == (own["step_s"], own["energy_j"])
    page = json.loads((tmp_path / "step.json").read_text())["about"]
    assert sum(r["times"] for r in page["operations"]) == len(made.ops) and sum(r["flops"] * r["times"] for r in page["operations"]) == pytest.approx(made.total_flops())
    assert sum(t["bytes"] * t["times"] for t in page["tensors"]) >= made.resident_bytes() * (1 - 1e-12)


@pytest.mark.parametrize("model, chip, phase, users", [("qwen3_5_2b", CHIP, "decode", 16), ("smollm2_135m", CHIP, "train_bwd", 1), ("smollm2_135m", CHIP, "train_fwd", 1), ("smollm2_135m", CHIP, "prompt", 1), ("smollm2_135m", "nvidia_a100_sxm4_80gb", "decode", 4)])
def test_the_engine_gives_a_file_what_it_gives_the_model_to_the_digit(tmp_path, model, chip, phase, users):
    wf.write(model, tmp_path / "step.json", chip, phase, users, 2048)
    mine = wf.Engine(chip).price(wf.read(tmp_path / "step.json"))
    name = {"prompt": "prefill"}.get(phase, phase)
    _, own, _, _ = roofline._evaluate_one(str(ROOT / "data/models" / model / "config.json"), chip, name, users, 2048, None, None, None)
    assert (mine["step_s"], mine["energy_j"]) == (own["report"]["step_time_s"], own["report"]["chip_energy_j"])


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    path = tmp_path_factory.mktemp("w") / "step.json"
    wf.write("qwen3_5_2b", path, CHIP, "decode", 16, 2048)
    return path


def test_a_file_whose_halves_disagree_is_refused(small, tmp_path):
    whole = json.loads(small.read_text())
    for change, name in ((lambda d: d["ops"][3].update(flops=1.0), "operations"), (lambda d: d["about"]["tensors"][0].update(kept="step"), "tensors"), (lambda d: d["about"].update(version="x/9"), "about.version"), (lambda d: d.update(format="x/9"), "format")):
        bad = copy.deepcopy(whole)
        change(bad)
        (tmp_path / "bad.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=name):
            wf.read(tmp_path / "bad.json")
    del whole["about"]                                        # an operation table of before: it still reads
    (tmp_path / "old.json").write_text(json.dumps(whole))
    assert wf.read(tmp_path / "old.json").ops == wf.read(small).ops


def test_the_page_says_how_long_a_tensor_stays_and_what_a_product_sums_over(small):
    page = json.loads(small.read_text())["about"]
    kept = {t["name"]: t["kept"] for t in page["tensors"]}
    assert (kept["gdn_state"], kept["kv"], kept["embed_tokens"], kept["buf.block_in"]) == ("request", "request", "always", "step")
    product = next(r for r in page["operations"] if r["name"] == "mlp.down")
    assert product["index"] == "Y[m,n] += A[m,k] B[k,n]" and product["sums_over"] == "k" and set(product["extents"]) == {"m", "n", "k"}
    assert any(g["members"] and "softmax" in g["members"] for g in page["launch_groups"]) and page["synchronize"] == []


def test_a_split_names_what_every_reduction_waits_for():
    share = wf.build("qwen3_5_2b", CHIP, "decode", 16, 2048, split="tp", chips=8)
    waits = {w["name"]: w for w in wf.about(share)["synchronize"]}
    assert waits["attn.tp_allreduce"]["waits_for"] == "o_proj on all 8 chips" and waits["attn.tp_allreduce"]["what"] == "all_reduce"
    with pytest.raises(ValueError, match="share of a split step"):
        wf.Engine(CHIP).price(share)
    assert wf.Estimate(CHIP).price(share)["step_s"] == estimate.estimate(CHIP, "qwen3_5_2b", "decode", 16, 2048, split="tp", chips=8)["chip_s"]


class Toy:
    """Two terms: arithmetic of 2 s and 1 s, and a boundary that both wait for, 4 s and 3 s today."""
    kind, boundaries = "test", ("bus",)

    def price(self, wl, bus=1.0):
        work, wait = wl
        return {"step_s": max(work, wait / bus), "arithmetic_s": work}


def test_the_bandwidth_that_recovers_an_advantage_by_hand():
    # Twice as fast needs max(2, 4 / x) >= 2 max(1, 3 / x): at x = 3 the first is at its arithmetic and the second just reaches its own.
    assert wf.recover((2.0, 4.0), (1.0, 3.0), Toy(), "bus", 2.0, close=0.001) == pytest.approx(3.0, rel=0.002)
    assert wf.recover((2.0, 4.0), (1.0, 3.0), Toy(), "bus", 2.1) is None
    assert wf.recover((2.0, 0.5), (1.0, 0.5), Toy(), "bus", 2.0, close=0.001) == pytest.approx(0.5, rel=0.002)          # has it today, down to half


def test_two_files_are_compared(small):
    before = wf.read(small)
    after = replace(before, ops=[op for op in before.ops if not op.name.endswith("mlp.down")])
    found = wf.compare(before, after, wf.Estimate(CHIP))
    gone, = found["contractions"]["gone"]
    assert gone["name"] == "mlp.down" and gone["times"] == 24 and not found["contractions"]["added"]
    assert found["gain"] > 1 and found["advantage"] > 1 and found["resident_bytes"]["after"]["fits"]
    text = wf.page(found)
    assert "Contractions, gone: 24 x `mlp.down`" in text and "a tile serves" in text
    with pytest.raises(ValueError, match="this machine scales"):
        wf.Estimate(CHIP).price(before, hbm2=2)

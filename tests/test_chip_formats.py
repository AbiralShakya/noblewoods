"""An unstated number format is the checkpoint's own on every chip, and a chip that does not multiply it widens the weights and says so."""
from pathlib import Path

import pytest

from vlsr.design import evaluate_config

MODEL = str(Path(__file__).resolve().parents[1] / "data/models/smollm2_135m/config.json")


def point(chip, **workload):
    return {"hardware": {"extends": chip}, "options": {"mapper": "analytic"},
            "workload": {"model": MODEL, "phase": "decode", "batch": 2, "context": 256,
                         "build": {"sampling_implementation": "gumbel_max"}, **workload}}


@pytest.mark.parametrize("chip", ["intel_gaudi3", "aws_trainium2", "nvidia_b200", "fabric_hbm"])
def test_an_unstated_format_is_the_checkpoints(chip):
    result = evaluate_config(point(chip))
    assert result["workload"]["precision"] == dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")
    stated = evaluate_config(point(chip, precision=dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")))
    assert stated["results"]["step_time_s"] == result["results"]["step_time_s"]


def test_every_entry_point_prices_the_same_format(tmp_path):
    """The command line, Python, the roofline, the tables, a rack, an idea's comparison and the workbench: one step."""
    import json

    import vlsr
    from vlsr import rack, ui_engine
    from vlsr.cli import main
    from vlsr.compare import price
    from vlsr.ideas import Idea, compare

    chip, at = "nvidia_h100_sxm", dict(batch=2, context=256)
    card = vlsr.run("smollm2_135m", chip, **at)
    assert card.formats == "bf16" and "bf16" in str(card).splitlines()[0]
    assert main(["run", "--hw", chip, "--model", MODEL, "--phase", "decode", "--batch", "2", "--seq", "256", "--exclude-term", "launch", "--json-out", str(tmp_path / "run.json")]) == 0
    line = json.loads((tmp_path / "run.json").read_text())["results"][0]
    shown = ui_engine.run_point({"hardware": {"extends": chip}, "workload": {"model": MODEL, "phase": "decode", **at}}, "fast", ".")
    idea = compare(Idea("nothing"), "smollm2_135m", chip, phase="decode", **at)
    steps = {"vlsr run": line["report"]["step_time_s"], "roofline": idea.before.report["summary"]["step_time_s"], "workbench": shown["step_time_s"],
             "tables": sum(row["time_s"] for row in vlsr.tables("smollm2_135m", chip, **at)["operations"]), "rack": rack.chip_baseline(MODEL, chip, phase="decode", **at)["step_s"],
             "compare": price((MODEL, chip, "decode", 2, 256))["step_s"]}
    assert steps == pytest.approx(dict.fromkeys(steps, card.step_time_s), rel=1e-9)


def test_a_released_format_the_chip_does_not_multiply_is_widened():
    """Inkling ships NVFP4 and MXFP8 experts. A B200 multiplies them; an A100 widens them to BF16 first, stores them as they are, and says so."""
    import vlsr
    new, old = (vlsr.run("inkling_2_mini", chip, batch=1, context=256, detail=True) for chip in ("nvidia_b200", "nvidia_a100_sxm4_80gb"))
    assert new.feasible and old.feasible and new.formats == old.formats and "nvfp4" in old.formats
    names = [{op["name"] for op in card.result["report"]["ops"]} for card in (new, old)]
    assert not any(name.endswith(".dequant") for name in names[0]) and any("dequant" in name or "experts" in name for name in names[1])
    said = [text for text in old.result["results"]["warnings"] if "does not multiply" in text]
    assert len(said) == 1 and "nvfp4" in said[0] and not any("does not multiply" in text for text in new.result["results"]["warnings"])


def test_an_unsupported_format_that_was_asked_for_is_still_refused():
    with pytest.raises(ValueError, match="int8"):
        evaluate_config(point("intel_gaudi3", precision={"compute": "int8"}))


@pytest.mark.parametrize("technology", ["rdl_interposer", "si_bridge", "si_interposer_hbm"])
def test_a_chip_file_can_name_its_package_wiring(technology):
    """The report compiles the hardware once more beside the step; it did so without the technology and refused."""
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import hardware_spec

    chip = compile_chip({"chip": "t", "base": "design:interposer_25d", "package": {"kind": "interposer_25d", "technology": technology}})
    assert any(link.kind == "interposer_25d" for link in hardware_spec(chip, MODEL, 1, 256).links.values())


def test_a_config_that_states_no_format_is_priced_in_bf16_and_says_it_was_assumed(tmp_path):
    import json
    from pathlib import Path
    from vlsr.roofline import roofline_report
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "data/models/smollm2_135m/config.json").read_text())
    stated = {**config, "torch_dtype": "bfloat16"}
    bare = {k: v for k, v in config.items() if k not in ("torch_dtype", "dtype")}
    speed = {}
    for name, data in (("stated", stated), ("bare", bare)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(data))
        speed[name] = roofline_report(str(tmp_path / name / "config.json"), "nvidia_a100_sxm4_80gb", batch=1, context=512)
    assert speed["bare"]["summary"]["tokens_per_s"] == speed["stated"]["summary"]["tokens_per_s"]
    said = lambda r: any("states no number format" in line for line in r["assumptions"])
    assert said(speed["bare"]) and not said(speed["stated"])

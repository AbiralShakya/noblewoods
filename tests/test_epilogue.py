"""A product and the activation function after it, in one kernel or apart (vlsr/epilogue.py)."""
import pytest
import yaml

from vlsr import ROOT
from vlsr.chipspec import ChipSpecError, compile_chip

CHIP = ROOT / "examples/chips/nw45_vlsr_realistic.yaml"
pytest.importorskip("accelforge", reason="without it both forms have the same planner")


def step(tmp_path, choice, phase="decode", batch=16):
    from vlsr.roofline import roofline_report
    spec = yaml.safe_load(CHIP.read_text())
    if choice:
        spec["choices"]["epilogue"] = choice
    path = tmp_path / f"{choice}_{phase}.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return roofline_report(str(ROOT / "data/models/smollm2_135m/config.json"), str(path), phase=phase, batch=batch, context=512)["summary"]["step_time_s"]


@pytest.mark.parametrize("phase,batch", [("decode", 16), ("train_fwd", 1)])
def test_the_faster_form_is_never_slower_and_the_default_is_fused(tmp_path, phase, batch):
    default, fused, faster = (step(tmp_path, c, phase, batch) for c in (None, "fused", "faster"))
    assert default == fused and faster <= fused


def test_a_forward_pass_gains_since_its_sums_get_the_ports_to_themselves(tmp_path):
    """BF16: 32 columns make 256 bytes of sums a clock and 32 ports carry 256. Activations through the same ports make it 384, one and a half times as long."""
    assert 1.05 < step(tmp_path, "fused", "train_fwd", 1) / step(tmp_path, "faster", "train_fwd", 1) < 1.5


def test_another_word_is_refused():
    spec = yaml.safe_load(CHIP.read_text())
    spec["choices"]["epilogue"] = "slower"
    with pytest.raises(ChipSpecError, match="epilogue"):
        compile_chip(spec)

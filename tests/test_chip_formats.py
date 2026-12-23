"""The default number format on a chip that does not multiply in it."""
from pathlib import Path

import pytest

from vlsr.design import evaluate_config

MODEL = str(Path(__file__).resolve().parents[1] / "data/models/smollm2_135m/config.json")


def point(chip, **workload):
    return {"hardware": {"extends": chip}, "options": {"mapper": "analytic"},
            "workload": {"model": MODEL, "phase": "decode", "batch": 2, "context": 256,
                         "build": {"sampling_implementation": "gumbel_max"}, **workload}}


@pytest.mark.parametrize("chip", ["intel_gaudi3", "aws_trainium2"])
def test_chips_without_int8_take_an_8_bit_float_by_default(chip):
    result = evaluate_config(point(chip))
    assert result["workload"]["precision"]["compute"] == "fp8_e4m3"
    assert any("multiplies in no int8" in text for text in result["results"]["warnings"])
    stated = evaluate_config(point(chip, precision=dict.fromkeys(("weights", "activations", "compute"), "bf16")))
    assert stated["workload"]["precision"]["compute"] == "bf16"


def test_an_unsupported_format_that_was_asked_for_is_still_refused():
    with pytest.raises(ValueError, match="int8"):
        evaluate_config(point("intel_gaudi3", precision={"compute": "int8"}))

"""One pass of training, split by layers, needs no --optimizer: no update is in it, and naming one changes nothing."""
import json

import pytest

from vlsr import cli


@pytest.mark.parametrize("phase", ["train_fwd", "train_bwd"])
def test_a_pass_split_by_layers_runs_without_an_optimizer(phase, tmp_path, capsys):
    rows = []
    for i, named in enumerate(([], ["--optimizer", "adamw"])):
        out = tmp_path / f"{i}.json"
        assert cli.main(["rack", "qwen3_0p6b", "nvidia_b200", "--gpus", "4", "--strategy", "pp", "--phase", phase, "--batch", "1", "--context", "512", "--formats", "chip", "--no-cache", "--json-out", str(out), *named]) == 0
        rows.append(json.loads(out.read_text())[0])
    assert rows[0]["step_s"] == rows[1]["step_s"] > 0 and rows[0]["energy_j_per_step"] == rows[1]["energy_j_per_step"]
    assert not (rows[0]["phases"] or {}).get("optimizer", {}).get("compute_s")

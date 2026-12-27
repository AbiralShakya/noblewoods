"""What five people on clean installs ran into (docs/results/five_users.md): each refusal says what to do next, and nothing is priced as something else than was asked."""
import json
import re
from pathlib import Path

import pytest
import yaml

from vlsr import cli, cli_input, follow

ROOT = Path(__file__).resolve().parents[1]
MEMORY = "dp on 72 chips: each chip needs 806.2 GB of hbm and has 193.3 GB"
STEP = {"one": {"chip": "x", "feasible": True, "infeasible": None, "phase": "train_bwd", "step_s": 0.1, "tokens_per_step": 4096, "energy_j_per_step": 50.0, "static_w": 100.0, "power_w": 500.0,
                "activation_format": "bf16", "formats": None, "training": None, "memory": None},
        "idle_w": 100.0, "operations": [{"name": "attention", "count": 36, "time_s": 0.04, "energy_j": 20.0, "bound_by": "memory:hbm"}, {"name": "mlp.down", "count": 36, "time_s": 0.06, "energy_j": 25.0, "bound_by": "compute:mxu"}]}


@pytest.fixture
def one(monkeypatch):
    monkeypatch.setattr(follow, "_simulate_all", lambda jobs, workers=None: [json.loads(json.dumps(STEP)) for _ in jobs])


@pytest.mark.parametrize("message, way", [
    ("tp: 64 chips > 32 attention heads", "goes to 32 chips at most"), ("pp: 64 stages > 36 layers", "goes to 36 chips at most"), (MEMORY, "Fewer sequences (--batch)"),
    ("logic needs 848.9 mm² for compute, SRAM, controllers and routing, only 840.0 mm² available (logic 586.6)", "8.9 mm² too large"),
    ("1024 macro accesses per cycle requested but only 512 macros x 1 port(s) exist", "one a macro"),
    ("chip spec: overrides.hardware.tiers.local.ports: 'ports' does not exist in the base description (supported: regions, size)", "regions x active_banks_per_region"),
    ("workload.precision.weights must specify floating-point weights for a quantized model", "--precision weights=bf16"), ("model_type 'olmo9' is not supported; supported families: Llama", "vlsr layer")])
def test_a_limit_is_followed_by_the_way_on_once(message, way):
    said = cli_input.with_hint(message)
    assert said.startswith(message) and way in said
    assert cli_input.with_hint(said) == said


def test_the_messages_the_hints_look_for_are_the_ones_the_engine_gives(tmp_path):
    from vlsr import rack
    from vlsr.bundled import model
    shape = rack.model_shape(str(Path(model("qwen3_8b"))))
    for split, chips in (("tp", 64), ("pp", 64)):
        with pytest.raises(ValueError) as refused:
            rack.traffic(shape, split, chips, 4096, "decode", {})
        assert cli_input.ways_on(str(refused.value)), refused.value
    from vlsr.chipspec import compile_chip
    chip = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text())
    with pytest.raises(ValueError) as refused:
        compile_chip({**chip, "overrides": {"hardware.tiers.local.ports": 512}})
    assert cli_input.ways_on(str(refused.value)), refused.value
    from workloads.hf import SUPPORTED_FAMILIES
    assert SUPPORTED_FAMILIES in (ROOT / "docs/OVERVIEW.md").read_text()


def test_a_bare_number_is_not_taken_for_twenty_times(one):
    with pytest.raises(ValueError, match="20% or 20x"):
        follow.answer("attention", faster="20", chip="nvidia_b200")
    assert follow.gain("20%") == pytest.approx(1.2) and follow.gain("x1.2") == follow.gain("1.2x") == 1.2


def test_the_next_command_is_about_the_same_step(one, capsys):
    typed = ["--chip", "nvidia_b200", "--phase", "backward", "--batch", "2", "--chips", "64"]
    assert cli.main(["follow", *typed]) == 0
    out = capsys.readouterr().out
    then = re.search(r"Next: vlsr (follow .*)", out)[1]
    assert then == "follow attention --faster 20% " + " ".join(typed), "and no circuit: a published chip's blocks are not published"
    assert "goes to 32 chips at most" in out
    assert cli.main(then.split()) == 0
    assert "Next: vlsr follow attention --faster 20%, or a circuit: vlsr follow mac:bf16" in follow.text(follow.answer(chips=[8]))


def test_nothing_that_can_run_is_a_refusal_and_not_an_empty_table(one, monkeypatch, capsys):
    monkeypatch.setattr(follow, "_rows", lambda model, chip, found, chips, splits, *more: {(s, n): {"gpus": n, "skipped": MEMORY} for s in splits for n in chips})
    for what in ([], ["attention", "--faster", "20%"]):
        assert cli.main(["follow", *what, "--chip", "nvidia_b200", "--phase", "training", "--batch", "16"]) == 3
        out, err = capsys.readouterr()
        assert "Fewer sequences (--batch)" in out and "--recompute layers" in out and "Next:" not in out and "the step  " not in out and "1 chips" not in out
        assert "infeasible" in err
    assert cli.main(["follow", "--chip", "nvidia_b200", "--json"]) == 3


@pytest.mark.parametrize("options, said", [(["--topology", "gb200"], "nvl72"), (["--phase", "train_bwd", "--recompute", "layers"], "add --phase train"), (["--zero"], "add --phase train")])
def test_rack_says_which_options_go_together(options, said, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["rack", "qwen3_8b", "nvidia_b200", "--gpus", "8", *options])
    assert stopped.value.code == 2 and said in capsys.readouterr().err


def test_the_chip_in_the_catalog_page_compiles_and_has_twice_the_ports():
    from vlsr.chipspec import compile_chip
    page = (ROOT / "examples/chips/README.md").read_text()
    lines = re.search(r"```yaml\n(    weight_load:.*?)```", page, re.S)[1].splitlines()
    text = (ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text()
    text = re.sub(r"^    weight_load: .*$", lines[0], text, flags=re.M) + "\n" + lines[1] + "\n"
    chip = yaml.safe_load(text)
    assert chip["compute"]["arrays"]["weight_load"]["rows_per_cycle"] == 16
    over = chip["overrides"]
    assert over["hardware.tiers.local.regions"] * over["hardware.tiers.local.active_banks_per_region"] == 512 == 2 * 8 * 32
    compile_chip(chip)


def test_a_circuit_is_answered_in_tokens_and_millijoules_too():
    from vlsr import circuit_answer
    row = {"step": "Generating text, 16 users", "refused": None, "speed": 0.36, "energy": 1.924, "energy_same_traffic": 1.015, "energy_range": [], "least_energy": 0.687, "most_speed": 1.216,
           "before": {"tokens_per_s": 260.96, "j_per_token": 0.24116}, "after": {"tokens_per_s": 94.01, "j_per_token": 0.46396}}
    refused = {**row, "step": "Forward pass", "refused": "too large", "after": {}}
    found = {"name": "mine", "block": "mac:bf16", "chip": "c", "model": "m", "is": "a cell", "ours": {}, "yours": {}, "steps": [row, refused], "error": 0, "note": "", "clock_before": {"ns": 6.0, "set_by": "mac:bf16"}, "clock_after": {"ns": 10.7, "set_by": "mac:bf16"}}
    said = circuit_answer.text(found)
    assert re.search(r"Generating text, 16 users +261\.0 +94\.0 +241\.2 +464\.0", said) and "the faster one waits" in said


def test_a_silent_command_says_on_a_terminal_that_it_is_working(monkeypatch):
    import os
    import signal
    import sys
    import time
    written = []
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(os, "write", lambda where, what: written.append((where, what.decode())))
    before = signal.getsignal(signal.SIGALRM)
    with cli._still_working("compare", first=0.05, every=0.05):
        time.sleep(0.2)
    seen = len(written)
    time.sleep(0.12)
    assert seen >= 2 and len(written) == seen and written[0] == (2, "vlsr compare: still working, 0 s so far\n")
    assert signal.getsignal(signal.SIGALRM) == before
    with cli._still_working("doctor", first=0.01):
        time.sleep(0.03)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: False, raising=False)
    with cli._still_working("compare", first=0.01):
        time.sleep(0.03)
    assert len(written) == seen


def test_a_training_step_that_does_not_fit_names_the_two_options_that_help(monkeypatch, capsys):
    from vlsr import rack

    def refused(argv):
        Path(argv[argv.index("--json-out") + 1]).write_text(json.dumps([{"gpus": 72, "skipped": MEMORY}]))
        return 3
    monkeypatch.setattr(rack, "main", refused)
    for phase, helped in (("train", True), ("train_bwd", False)):
        assert cli.main(["rack", "qwen3_8b", "nvidia_b200", "--gpus", "72", "--strategy", "dp", "--phase", phase]) == 3
        said = capsys.readouterr().err
        assert "Fewer sequences (--batch)" in said and ("--recompute layers" in said and "--zero" in said) == helped

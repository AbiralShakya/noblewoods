"""`vlsr run MODEL CHIP` routes to the first-answer path, prints the card and writes JSON and the figure."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_model_chip_writes_card(tmp_path, monkeypatch, capsys):
    from vlsr.cli import main
    monkeypatch.setenv("VLSR_CACHE", str(ROOT / "tests/data/firstanswer/anchor_cache"))
    rc = main(["run", str(ROOT / "examples/chips/qwen4_35b_a3b_config.json"), str(ROOT / "examples/chips/nw45_final.yaml"),
               "--batch", "1,16", "--context", "8192", "--out", str(tmp_path), "--no-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "batch 16, context 8192  [anchor (full simulator)]" in out and "where a token's energy goes" in out
    card = json.loads((tmp_path / "card.json").read_text())
    assert [(p["batch"], p["context"]) for p in card["points"]] == [(1, 8192), (16, 8192)]
    assert (tmp_path / "grid.json").exists()


def test_bad_chip_spec_is_a_clear_error(tmp_path, capsys):
    from vlsr.cli import main
    bad = tmp_path / "bad.yaml"
    bad.write_text("chip: x\nbase: design:interposer_25d\ndie: {clock_ghz: 2.0}\n")
    assert main(["run", str(ROOT / "examples/chips/qwen4_35b_a3b_config.json"), str(bad), "--no-run"]) == 2
    out, err = capsys.readouterr()
    assert "die.clock_ghz" in err and not out


def test_run_model_chip_with_a_named_mapper_reads_that_mappers_anchors(tmp_path, monkeypatch, capsys):
    # Anchors are keyed by contraction mapper: name the analytic one and use its stored set.
    import yaml

    from vlsr.cli import main
    monkeypatch.setenv("VLSR_CACHE", str(ROOT / "tests/data/firstanswer/anchor_cache"))
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_final.yaml").read_text())
    spec["options"] = {"mapper": "analytic"}
    thermal = json.loads((ROOT / "tests/data/firstanswer/nw45_stored_sweep.analytic.json").read_text()).get("spec_thermal")
    if thermal:      # a fast-mode stored sweep (fixed 25 C junction): its anchors were run with the same spec
        spec["thermal"] = thermal
    chip = tmp_path / "nw45_final_analytic.yaml"
    chip.write_text(yaml.safe_dump(spec))
    rc = main(["run", str(ROOT / "examples/chips/qwen4_35b_a3b_config.json"), str(chip),
               "--batch", "1,16", "--context", "8192", "--out", str(tmp_path), "--no-run"])
    assert rc == 0
    assert "nw45_final" in capsys.readouterr().out

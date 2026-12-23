"""A chip file says how ideal it is, and one word turns the corrections on."""
import copy

import pytest
import yaml

from vlsr import accuracy, bundled


def chip(name):
    with open(bundled.chip(name)) as handle:
        return yaml.safe_load(handle)


def test_one_word_stands_for_every_correction_and_a_stated_one_wins():
    assert accuracy.check("corrected") == accuracy.corrected(45)
    assert accuracy.check({"use": "corrected", "corner": "library"}) == {**accuracy.corrected(45), "corner": "library"}
    assert accuracy.check("corrected", 7)["bus_cross_section"] == "asap7_m9"
    for name, value in {**accuracy.corrected(45), **accuracy.corrected(7)}.items():
        assert value in accuracy.OPTIONS[name][0]
    for wrong in ("realistic", {"use": "all"}, ["corner"]):
        with pytest.raises(ValueError, match="corrected"):
            accuracy.check(wrong)


def test_the_word_compiles_to_the_same_chip_as_the_list():
    from vlsr.chipspec import compile_chip
    spec = chip("nw45_vlsr_realistic")
    word, named = copy.deepcopy(spec), copy.deepcopy(spec)
    word["accuracy"], named["accuracy"] = "corrected", accuracy.corrected(45)
    assert compile_chip(word).design_edits["accuracy"] == compile_chip(named).design_edits["accuracy"]


def test_what_is_ideal_is_said():
    assert set(accuracy.ideal(chip("nw45_vlsr"))) == set(accuracy.corrected(45))
    for ours in ("nw45_vlsr_realistic", "nw45_vlsr_realistic_128", "nw45_vlsr2"):          # the chips the documentation quotes leave nothing ideal that has a switch
        assert accuracy.ideal(chip(ours)) == {}, ours
    but_one = {name: value for name, value in accuracy.corrected(45).items() if name != "sram_bitline"}
    assert set(accuracy.ideal({"accuracy": but_one})) == {"sram_bitline"}
    assert accuracy.ideal({"accuracy": "corrected"}) == {} and set(accuracy.ideal({"accuracy": {"use": "corrected", "hbm_data": "zeros"}})) == {"hbm_data"}
    assert accuracy.node_of({"process": {"node": "asap7"}}) == 7 and accuracy.node_of({}) == 45


def test_the_command_line_says_it_once_and_only_beside_the_report(capsys):
    from vlsr.cli import _say_what_is_ideal
    _say_what_is_ideal(["qwen3_0p6b", "nw45_vlsr", "--batch", "1"])
    out, err = capsys.readouterr()
    assert out == "" and err.count("ideal hardware in 14 places") == 1 and "docs/IDEAL.md" in err
    _say_what_is_ideal(["qwen3_0p6b", "nw45_vlsr2", "fabric_hbm"])
    assert capsys.readouterr() == ("", "")


def test_a_published_chip_comes_with_its_record(capsys):
    import json
    from pathlib import Path
    from vlsr.api import preset_names
    from vlsr.cli import _say_what_is_ideal
    root = Path(__file__).resolve().parents[1]
    chips = json.loads((root / "vlsr" / "track_record.json").read_text())["chips"]
    for chip, rows in chips.items():
        assert chip in preset_names()
        for row in rows:
            assert (root / row["record"]).is_file() and row["phase"] in ("decode", "prefill", "train_fwd", "train_bwd")
    said = lambda *words: (_say_what_is_ideal(words), capsys.readouterr())[1]
    assert "about 200 times too fast" in said("llama3_1_8b", "cerebras_wse3").err
    both = said("qwen3_0p6b", "nvidia_a100_sxm4_80gb", "--phase", "train").err
    assert "forward" in both and "backward" in both and both.count("vlsr:") == 1
    out, err = said("qwen3_8b", "tenstorrent_wormhole_n150")
    assert out == "" and "no answer for tenstorrent_wormhole_n150 in decode has been compared with a measurement" in err
    assert said("qwen3_8b", "nvidia_h100_sxm", "--phase=prefill").err.endswith("there are comparisons for decode.\n")

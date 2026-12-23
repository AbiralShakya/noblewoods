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
    assert set(accuracy.ideal(chip("nw45_vlsr_realistic"))) == {"sum_readback", "hbm_refresh_gap", "sram_bitline"}
    assert set(accuracy.ideal(chip("nw45_vlsr2"))) == {"sram_bitline"}
    assert accuracy.ideal({"accuracy": "corrected"}) == {} and set(accuracy.ideal({"accuracy": {"use": "corrected", "hbm_data": "zeros"}})) == {"hbm_data"}
    assert accuracy.node_of({"process": {"node": "asap7"}}) == 7 and accuracy.node_of({}) == 45


def test_the_command_line_says_it_once_and_only_beside_the_report(capsys):
    from vlsr.cli import _say_what_is_ideal
    _say_what_is_ideal(["qwen3_0p6b", "nw45_vlsr", "--batch", "1"])
    out, err = capsys.readouterr()
    assert out == "" and err.count("ideal hardware in 14 places") == 1 and "docs/IDEAL.md" in err
    _say_what_is_ideal(["qwen3_0p6b", "nw45_vlsr2"])
    assert "in 1 place the engine can correct: sram_bitline." in capsys.readouterr().err
    _say_what_is_ideal(["qwen3_0p6b", "nvidia_a100_sxm4_80gb"])
    assert capsys.readouterr() == ("", "")

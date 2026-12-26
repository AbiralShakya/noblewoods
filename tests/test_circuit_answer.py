"""``vlsr circuit``: a circuit of yours in place of ours, and the most any circuit there could do."""
import json

import pytest

from vlsr import circuit_answer as c
from vlsr.circuit_parts import PartError
from vlsr.cli import main

SMALL = dict(model="qwen3_0p6b", steps=["generating"])


@pytest.mark.parametrize("text, want", [("x0.5", ("factor", 0.5)), ("-30%", ("factor", 0.7)), ("+10%", ("factor", 1.1)), ("7.1", ("number", 7.1)), ("3e-9", ("number", 3e-9))])
def test_values(text, want):
    kind, number = c.value(text)
    assert kind == want[0] and number == pytest.approx(want[1])


@pytest.mark.parametrize("text", ["fast", "-3", "x-1", "-130%", "", "nan"])
def test_values_that_say_nothing_are_refused(text):
    with pytest.raises(PartError):
        c.value(text)


def test_half_the_energy_of_an_sram_is_half_to_read_and_half_to_write():
    from vlsr import bundled
    from vlsr.ideas.circuits import installed
    own = installed(bundled.chip(c.CHIP))["sram"]
    mine = c.part(own, "sram", {"energy": "x0.5"})
    assert mine["energy_pj"] == pytest.approx(own["energy_pj"] / 2) and mine["write_pj"] == pytest.approx(own["write_pj"] / 2) and mine["leakage_w"] == own["leakage_w"]
    assert c.part(own, "sram", {"energy": "x0.5", "write_energy": "x1"})["write_pj"] == pytest.approx(own["write_pj"])


def test_the_saving_is_linear_in_the_energy_and_never_more_than_the_limit():
    """Qwen3-0.6B, 16 users: SRAM sets no time, so a quarter off its energy saves a quarter of what all of it would."""
    half, quarter, none = (c.answer("sram", {"energy": e}, **SMALL)["steps"][0] for e in ("x0.5", "x0.75", "x0"))
    assert half["speed"] == pytest.approx(1, abs=1e-9)
    assert 1 - half["energy"] == pytest.approx(2 * (1 - quarter["energy"]), rel=1e-4) == pytest.approx((1 - none["energy"]) / 2, rel=1e-4)
    assert half["least_energy"] < none["energy"] < half["energy"] < 1          # the limit has no leakage either


def test_a_faster_multiplier_stops_at_the_next_block():
    """The BF16 cell sets a clock of 6.025 ns and the lane comes next at 4.923: under 1.224 times, since HBM does not speed up with the clock, and no more for an instant cell."""
    found = c.answer("mac:bf16", {"period": "x0.5"}, **SMALL)
    assert found["clock_before"]["set_by"] == "mac:bf16" and found["clock_after"]["set_by"] == "lane"
    assert 1.15 < found["steps"][0]["speed"] < 6.025 / 4.923
    assert found["steps"][0]["speed"] == pytest.approx(found["steps"][0]["most_speed"], abs=1e-6)


def test_the_command_answers_in_json_and_saves(capsys, tmp_path):
    args = ["circuit", "sram", "--energy", "x0.5", "--model", "qwen3_0p6b", "--step", "generating", "--error", "0.2"]
    assert main([*args, "--save", str(tmp_path / "a"), "--json"]) == 0
    row = json.loads(capsys.readouterr().out)["steps"][0]
    assert row["energy_range"][0] < row["energy"] < row["energy_range"][1] < 1
    assert {p.name for p in (tmp_path / "a").iterdir()} == {"answer.json", "answer.csv", "answer.txt"}


@pytest.mark.parametrize("args, says", [(["adder", "--energy", "x0.5"], "one of mac:int8"), (["sram"], "say what is different"), (["bus", "--energy", "3"], "give a factor"),
                                        (["sram", "--idle-energy", "x0.5"], "has no idle energy"), (["--energy", "x0.5"], "say which block")])
def test_a_mistake_gets_one_plain_line(args, says, capsys):
    assert main(["circuit", *args]) == 2
    err = capsys.readouterr().err.strip()
    assert says in err and "\n" not in err

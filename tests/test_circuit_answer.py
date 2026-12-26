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


def test_every_block_takes_a_factor_and_ours_put_back_changes_nothing():
    from vlsr.ideas.circuits import _resolved, _spec, installed, runs
    model, where = _resolved("qwen3_0p6b", c.CHIP)
    spec, have, point = _spec(where), installed(where), c.STEPS[0][1]
    blocks = ["mac:bf16", "mac:int8", "sram", "lane", "bus", "hbm_phy"]
    pairs = [c.put(spec, have, b, {"energy": "x0.5"}) for b in blocks]
    (plain, _), *seen = runs([(model, chip, None, point) for chip in [spec, *(p[0] for p in pairs), *(p[-1] for p in pairs)]], 6)
    for block, (ours, why), (half, refused) in zip(blocks, seen[:6], seen[6:]):
        assert ours and half, (block, why, refused)
        assert ours["j_per_token"] == pytest.approx(plain["j_per_token"], rel=4e-4 if block in ("bus", "hbm_phy") else 1e-6), block
        assert 0.8 < half["j_per_token"] / ours["j_per_token"] < 0.9999, block
        assert ours["tokens_per_s"] == pytest.approx(plain["tokens_per_s"], rel=1e-9) == pytest.approx(half["tokens_per_s"], rel=1e-9), block


def test_a_multiplier_s_energy_is_that_of_a_multiply_add():
    from vlsr import bundled
    from vlsr.ideas.circuits import installed
    own = installed(bundled.chip(c.CHIP))["mac:bf16"]
    mine = c.part(own, "mac:bf16", {"energy": "-30%"})
    assert mine["energy_pj"] == pytest.approx(0.7 * own["energy_pj"]) and mine["write_pj"] == own["write_pj"] and mine["idle_pj"] == own["idle_pj"]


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


def test_the_workbench_gives_the_command_s_answer():
    """The form on the Circuits tab, for the bus: the block that has to be stated whole before a part of it can change."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from vlsr.stack import fixed_data, install
    for hosted, status in ((False, 200), (True, 403)):
        app = FastAPI()
        install(app, hosted=hosted)
        with TestClient(app) as client:
            body = {"spec": fixed_data()["spec"], "model": "qwen3_0p6b", "phase": "decode", "batch": 16, "context": 4096, "block": "bus", "energy": 0.5}
            got = client.post("/api/stack/circuit", json=body)
            assert got.status_code == status
            if hosted:
                continue
            assert client.post("/api/stack/circuit", json={**body, "block": "adder"}).status_code == 422
            step = got.json()["steps"][0]
    assert step["energy"] == pytest.approx(c.answer("bus", {"energy": "x0.5"}, **SMALL)["steps"][0]["energy"], rel=1e-9)


def test_tpu_v1_power_is_as_the_page_says():
    """docs/results/tpu_v1_power.md, by the zeros in the data. A better cell should change this test and the page together."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("tpu_v1_power", Path(__file__).resolve().parents[1] / "repro" / "tpu_v1_power.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    off = module.table()["off"]
    assert [round(r["total"], 2) for r in off] == [1.24, 1.34, 0.91, 0.99, 0.81, 0.88] and [round(r["idle"], 2) for r in off] == [0.68, 0.73] * 3
    assert [round(r["work"], 1) for r in off] == [2.5, 2.8, 1.5, 1.6, 1.1, 1.2] and [round(r["work_by_slope"], 1) for r in off[2:4]] == [3.3, 3.6]


def test_zeros_in_the_data_make_an_int8_multiply_add_cheaper_and_nothing_else():
    from vlsr.array_corrections import zeros_factor
    assert zeros_factor("no_zeros") == (1.0, 1.0)
    for less, more in (("quarter_zeros", "half_zeros"), ("half_zeros", "three_quarters_zeros"), ("half_zeros", "half_relu"), ("half_relu", "three_quarters_relu")):
        assert all(0 < b < a < 1 for a, b in zip(zeros_factor(less), zeros_factor(more)))
    from vlsr import accuracy
    from vlsr.ideas.circuits import _spec, installed
    from vlsr import bundled
    spec = _spec(bundled.chip(c.CHIP))
    plain, zeros = installed(spec), installed({**spec, "accuracy": {"use": "corrected", "int8_zeros": "half_relu"}})
    assert zeros["mac:int8"]["energy_pj"] == pytest.approx(0.55 * plain["mac:int8"]["energy_pj"], rel=0.02)
    assert zeros["mac:int8"]["idle_pj"] == plain["mac:int8"]["idle_pj"] and dict(zeros["mac:bf16"].values) == dict(plain["mac:bf16"].values)
    assert accuracy.choice("int8_zeros") is None


def test_an_install_without_the_planner_says_so():
    """Without AccelForge the same SRAM saves 0.57% of a decode step, not 0.71: the answer has to say why."""
    found = {"block": "sram", "is": "", "name": "n", "chip": "c", "model": "m", "ours": {}, "yours": {}, "steps": [], "error": 0, "clock_before": {"ns": 1.0, "set_by": "sram"},
             "clock_after": {"ns": 1.0, "set_by": "sram"}, "note": c.MODELLED, "warning": "AccelForge is not installed"}
    assert "AccelForge is not installed" in c.text(found) and "AccelForge" not in c.text({**found, "warning": None})


def test_null_takes_one_correction_out_of_corrected():
    from vlsr import accuracy
    everything = accuracy.corrected(45)
    assert accuracy.check({"use": "corrected", "sram_clock": None}) == {k: v for k, v in everything.items() if k != "sram_clock"}
    assert accuracy.check({"use": "corrected", "corner": "library"}) == {**everything, "corner": "library"}
    with pytest.raises(ValueError):
        accuracy.check({"use": "corrected", "sram_clok": None})


def test_a_change_in_percent_is_a_value_on_every_python():
    """Before 3.14 argparse read -30% as an option and refused the first example of the README."""
    from vlsr.cli import build_parser
    args = build_parser().parse_args(["circuit", "mac:bf16", "--energy", "-30%", "--period", "-2.5%", "--area", "-.5%"])
    assert (args.energy, args.period, args.area) == ("-30%", "-2.5%", "-.5%")


def test_bf16_against_published_chips_is_as_the_page_says():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("bf16_published", Path(__file__).resolve().parents[1] / "repro" / "bf16_published.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ours, rows = module.table()
    assert round(ours, 1) == 14.6 and [round(row[-1], 2) for row in rows[:5]] == [0.99, 0.86, 1.08, 0.89, 1.61] and [round(row[-1], 1) for row in rows[5:]] == [7.0, 6.2]


def test_no_circuit_beats_its_row():
    """A multiplier that costs nothing and takes no time: the limit has to count the standby a faster step saves as well."""
    row = c.answer("mac:bf16", {"energy": "x0", "write_energy": "x0", "idle_energy": "x0", "leakage": "x0", "period": "x0.001"}, **SMALL)["steps"][0]
    assert row["least_energy"] <= row["energy"] + 1e-6 and row["most_speed"] >= row["speed"] - 1e-9

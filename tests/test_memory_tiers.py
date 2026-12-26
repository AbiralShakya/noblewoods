"""``vlsr memory``: the KV cache in HBM, in the server's memory or in CXL memory."""
import importlib.util
import json
import statistics
from pathlib import Path

import pytest

from vlsr import memory_tiers as m
from vlsr.cli import main

ROOT = Path(__file__).resolve().parents[1]
CXL = m.shipped()["tiers"]["cxl"]


def test_latency_starts_at_the_unloaded_value_and_only_rises():
    at = [m.loaded_latency(CXL, u / 100) for u in range(100)]
    assert at[0]["mean_s"] == pytest.approx(214e-9)
    assert all(a["mean_s"] < b["mean_s"] and a["p99_s"] <= b["p99_s"] for a, b in zip(at, at[1:])) and all(a["p99_s"] > a["mean_s"] for a in at)
    with pytest.raises(ValueError, match="below 1"):
        m.loaded_latency(CXL, 1.0)


def test_the_measured_cxl_devices_are_as_far_off_as_the_page_and_the_command_say():
    """docs/results/memory_tiers.md. A better model should change this test, the page and the command's note together."""
    spec = importlib.util.spec_from_file_location("cxl", ROOT / "repro" / "cxl_loaded_latency.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    errors = [r["error"] for r in module.rows() if r["scored"] and r["used"] >= 0.5]
    assert len(errors) == 9 and statistics.median(map(abs, errors)) == pytest.approx(0.066, abs=5e-4)
    assert (min(errors), max(errors)) == (pytest.approx(-0.144, abs=5e-3), pytest.approx(0.447, abs=5e-3))


def test_a_layer_takes_the_longer_of_its_work_and_the_next_layer_s_arrival():
    own = {"layers": [(1.0, 10.0), (5.0, 30.0), (2.0, 20.0)], "outside_s": 0.5}
    got = m.streamed(own, {"bytes_per_s": 10.0, "first_byte_s": 0.0, "first_byte_p99_s": 0.1}, 1.0)
    assert got["seconds"] == pytest.approx(0.5 + 3 + 5 + 2) and got["worst_s"] == pytest.approx(0.5 + 3.1 + 5 + 2) and got["crossed"] == 60
    assert m.streamed(own, {"bytes_per_s": 1e9, "first_byte_s": 0.0, "first_byte_p99_s": 0.0}, 1.0)["seconds"] == pytest.approx(8.5)


@pytest.fixture(scope="module")
def crowded():
    return m.answer(contexts=[32768], users=16, workers=1)["contexts"][0]


def test_a_crowd_is_refused_in_hbm_and_served_in_turns(crowded):
    rows = {r["placement"]: r for r in crowded["rows"]}
    assert "room for 14" in rows["HBM"]["refused"] and crowded["best"] == "HBM in turns, host"
    # by hand: 16 caches of 32,768 x 36 layers x 2 x 8 heads x 128 x 2 bytes over 0.776 of 31.5 GB/s
    cache = 32768 * 36 * 2 * 8 * 128 * 2
    assert crowded["cache_bytes_a_user"] == cache
    assert 16 / rows["host"]["tokens_per_s"] == pytest.approx(16 * cache / (0.776 * 31.5e9), rel=1e-3)
    assert rows["HBM in turns, host"]["pause_s"] == pytest.approx(3 * cache / (0.776 * 31.5e9))
    split = next(r for name, r in rows.items() if name.startswith("HBM 8") and "host" in name)
    assert rows["host"]["tokens_per_s"] < split["tokens_per_s"] < rows["HBM in turns, host"]["tokens_per_s"]


def test_without_a_tier_the_answer_is_the_simulator_s_own_step():
    """And nothing of the simulator knows this module, so no other result can move because of it."""
    from vlsr.ideas.circuits import _resolved
    from vlsr.split_step import StepEdit, priced_report
    model, chip = _resolved("qwen3_0p6b", m.CHIP)
    whole = priced_report(model, chip, phase="decode", batch=4, context=4096, edit=StepEdit())["summary"]
    row = m.answer(model="qwen3_0p6b", contexts=[4096], users=4)["contexts"][0]["rows"][0]
    assert row["tokens_per_s"] == pytest.approx(whole["tokens_per_s"], rel=1e-12) and row["j_per_token"] == pytest.approx(whole["j_per_token"], rel=1e-12)
    users = [p.name for p in (ROOT / "vlsr").rglob("*.py") if p.name != "memory_tiers.py" and "memory_tiers" in p.read_text()]
    assert users == ["cli.py"]


def test_the_command_answers_in_json(capsys):
    assert main(["memory", "--model", "qwen3_0p6b", "--context", "4096", "--users", "2", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert [r["placement"] for r in found["contexts"][0]["rows"]] == ["HBM", "host", "cxl"] and found["contexts"][0]["best"] == "HBM"


@pytest.mark.parametrize("args, says", [(["--chip", "nw45_vlsr_realistic"], "nobody states a host link"), (["--model", "qwen4_35b_a3b", "--context", "4096"], "Moving the cache does not help"),
                                        (["--context", "0"], "positive")])
def test_what_cannot_work_is_refused_with_the_reason(args, says, capsys):
    try:
        code = main(["memory", *args])
    except SystemExit as stop:
        code = stop.code
    assert code == 2 and says in capsys.readouterr().err


def test_a_tier_that_leaves_something_out_is_refused(tmp_path):
    (tmp_path / "t.yaml").write_text("tiers: {mine: {capacity_bytes: 1.0e+12, read_bytes_per_s: 50.0e+9}}")
    with pytest.raises(ValueError, match="does not say latency_s"):
        m.answer(tiers=tmp_path / "t.yaml")


def test_every_number_of_a_tier_says_where_it_comes_from():
    data = m.shipped()
    for key, tier in data["tiers"].items():
        for name, row in tier.items():
            if isinstance(row, dict):
                assert row["basis"] in ("measured", "published", "derived", "assumed") and row["source"] in data["sources"], (key, name)

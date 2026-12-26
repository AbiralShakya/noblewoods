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
    assert at[0]["mean_s"] == pytest.approx(239e-9)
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


def test_the_other_memories_are_as_far_off_as_the_page_and_the_command_say():
    spec = importlib.util.spec_from_file_location("mess", ROOT / "repro" / "loaded_latency_mess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = list(module.rows())
    low, high = [r["error"] for r in rows if r["used"] <= 0.8], [r["error"] for r in rows if r["used"] > 0.8]
    assert len(low) == 25 and max(map(abs, low)) < 0.05 and max(high) == pytest.approx(0.935, abs=5e-3) and statistics.median(high) > 0.15
    assert {r["system"] for r in rows} == set(module.SYSTEMS)


def test_loads_under_vllm_are_as_far_off_as_the_page_and_the_command_say():
    spec = importlib.util.spec_from_file_location("load", ROOT / "repro" / "kv_loaded_from_host.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = json.loads((ROOT / "data" / "validation" / "kv_loaded_from_host.json").read_text())
    longer = {k: seen["first_token_ms"][f"{k}K"] / (1e3 * sum(module.first_token(k).values())) - 1 for k in (10, 50, 100)}
    assert (longer[10], longer[50], longer[100]) == (pytest.approx(0.275, abs=5e-3), pytest.approx(0.088, abs=5e-3), pytest.approx(0.128, abs=5e-3))
    assert module.tokens_per_s() / seen["tokens_per_s_all_hits"] - 1 == pytest.approx(-0.018, abs=2e-3)
    by = {int(k) / 100: v for k, v in seen["tokens_per_s_by_hit_percent"].items()}
    assert all(1 / ((1 - a) / by[0] + a / by[1]) / v == pytest.approx(1, abs=0.075) for a, v in by.items())          # loading and computing in turn


def test_a_drive_answers_between_its_two_published_points():
    flash = m.shipped()["tiers"]["flash"]
    idle, full = m.loaded_latency(flash, 0), m.loaded_latency(flash, 1)
    assert (idle["mean_s"], idle["p99_s"], full["mean_s"]) == (pytest.approx(60e-6), pytest.approx(72e-6), pytest.approx(155e-6))
    seen = m.reach(flash, m.link_of(m.CHIP))
    assert seen["bytes_per_s"] == 14e9 and seen["set_by"] == "the memory" and seen["picks_per_s"] <= 3.3e6 * 4096


def test_bytes_that_arrive_take_their_time_in_the_chip_s_memory():
    own = {"layers": [dict(seconds=1.0, whole=10.0, picked=0.0)] * 2, "outside_s": 0.0, "landing_s": 0.05}
    seen = {"bytes_per_s": 100.0, "first_byte_s": 0.0, "first_byte_p99_s": 0.0}
    assert m.streamed(own, seen, 1.0)["seconds"] == pytest.approx(3.0) and m.streamed(own, seen, 0.5)["seconds"] == pytest.approx(2.5)


def test_the_served_model_is_as_far_off_as_the_page_and_the_command_say():
    spec = importlib.util.spec_from_file_location("kv", ROOT / "repro" / "kv_in_host_memory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    measured = json.loads((ROOT / "data" / "validation" / "kv_in_host_memory.json").read_text())["seconds_a_token"]["Layer-offload"]
    longer = {k: v / module.predicted(module.CONTEXTS[k])["in_host_s"] - 1 for k, v in measured.items()}
    assert all(0.225 < longer[k] < 0.265 for k in ("100K", "200K", "400K")) and all(0.595 < longer[k] < 0.685 for k in ("10K", "20K")) and 0.32 < longer["40K"] < 0.34


def test_a_layer_takes_the_longer_of_its_work_and_the_next_layer_s_arrival():
    own = {"layers": [dict(seconds=t, whole=b, picked=0.0) for t, b in ((1.0, 10.0), (5.0, 30.0), (2.0, 20.0))], "outside_s": 0.5}
    got = m.streamed(own, {"bytes_per_s": 10.0, "first_byte_s": 0.0, "first_byte_p99_s": 0.1}, 1.0)
    assert got["seconds"] == pytest.approx(0.5 + 3 + 5 + 2) and got["worst_s"] == pytest.approx(0.5 + 3.1 + 5 + 2) and got["crossed"] == 60
    assert m.streamed(own, {"bytes_per_s": 1e9, "first_byte_s": 0.0, "first_byte_p99_s": 0.0}, 1.0)["seconds"] == pytest.approx(8.5)


def test_tokens_a_sparse_layer_picks_are_waited_for():
    own = {"layers": [dict(seconds=1.0, whole=50.0, picked=20.0)] * 2, "outside_s": 3.0, "sparse": True}
    got = m.streamed(own, {"bytes_per_s": 10.0, "picks_per_s": 5.0, "first_byte_s": 0.25, "first_byte_p99_s": 0.5}, 0.5)
    assert (got["seconds"], got["worst_s"], got["crossed"]) == (5 + 2 * 2.25, 5 + 2 * 2.5, 20)


@pytest.mark.parametrize("fit, users", [(14, 16), (3, 16), (2, 3)])
def test_the_turns_played_event_by_event_give_the_same_pause(fit, users):
    """One place loads for 1 s; the longest-running user leaves when a load ends. After a few rounds: how long is each user away, and how many run?"""
    running, waiting, away, seen, runs = list(range(fit - 1)), list(range(fit - 1, users)), {}, [], []
    for second in range(20 * users):
        arrives = waiting.pop(0)                       # its load runs from `second` to `second + 1`
        runs.append(len(running))
        leaves = running.pop(0)
        running.append(arrives)
        waiting.append(leaves)
        if arrives in away:
            seen.append(second + 1 - away[arrives])
        away[leaves] = second + 1
    turn = m.in_turns(fit, users, 7.0, 7.0)
    assert set(seen[users:]) == {turn["pause_s"]} and set(runs) == {turn["active"]} and turn["pause_s"] + turn["turn_s"] == turn["round_s"]


@pytest.fixture(scope="module")
def crowded():
    return m.answer(contexts=[32768], users=16, workers=1)


def test_a_crowd_is_refused_in_hbm_and_served_in_turns(crowded):
    at = crowded["contexts"][0]
    rows = {r["placement"]: r for r in at["rows"]}
    assert "room for 14" in rows["HBM"]["refused"] and at["best"] == "HBM in turns, host"
    cache = 32768 * 36 * 2 * 8 * 128 * 2               # by hand, as on docs/results/memory_tiers.md
    assert at["cache_bytes_a_user"] == cache
    assert 16 / rows["host"]["tokens_per_s"] == pytest.approx(16 * cache / 24.8e9, rel=1e-3)
    assert rows["HBM in turns, host"]["pause_s"] == pytest.approx(0.5845, abs=1e-4) and rows["HBM in turns, host"]["pause_s"] == pytest.approx(3 * cache / 24.8e9)
    split = next(r for name, r in rows.items() if name.startswith("HBM 8") and "host" in name)
    assert rows["host"]["tokens_per_s"] < split["tokens_per_s"] < rows["HBM in turns, host"]["tokens_per_s"]
    assert rows["HBM in turns, host"]["tokens_per_s"] == pytest.approx(290.36 * (1 - 0.01419), rel=1e-3)          # the loads take 1.4% of HBM's time
    stall = rows["HBM in turns, host"]["stall"]
    assert stall["tokens_per_s"] == pytest.approx(290.36 / 2, rel=1e-3) and stall["pause_s"] == pytest.approx(5 * cache / 24.8e9)          # two changes of a load and as much work, and one load
    assert "lpddr" not in rows["HBM"]["placement"] and "soldered beside a Grace" in m.text(crowded) and "lasts 1.3 years" in m.text(crowded)
    assert "as host" in m.text(crowded) and m.text(crowded).count("in turns, cxl") == 0


def test_a_sparse_cache_is_read_in_place_and_128k_only_changes_what_is_kept():
    at = {c["context"]: c for c in m.answer(model="qwen4_35b_a3b", contexts=[8192, 131072], users=16, workers=2)["contexts"]}
    short, long = at[8192], at[131072]
    assert short["best"] == "HBM" and long["best"].startswith("HBM 31% + host") and long["tables_in_host"]
    grown = 131072 - 8192
    assert long["cache_bytes_a_user"] - short["cache_bytes_a_user"] == pytest.approx(21120 * grown) and long["read_bytes_a_token"] - short["read_bytes_a_token"] == pytest.approx(640 * grown)
    speed = {c: next(r["tokens_per_s"] for r in at[c]["rows"] if r["placement"] == "host, index in HBM") for c in at}
    assert speed[131072] == pytest.approx(speed[8192], rel=0.02)


def test_a_layer_without_a_cache_gives_the_next_load_its_time():
    """Qwen3.5-2B keeps a cache in one layer of four; the others only lengthen the time in which it can arrive."""
    from vlsr.ideas.circuits import _resolved
    own = m.step(*_resolved("qwen3_5_2b", m.CHIP), 4, 4096)
    assert len(own["layers"]) == 6 and own["state_bytes"] > 0 and not own["sparse"]
    assert sum(r["seconds"] for r in own["layers"]) > 0.7 * own["seconds"] and own["outside_s"] >= 0


def test_copies_from_cxl_memory_are_as_the_page_says():
    host, cxl = (m.shipped()["tiers"][k] for k in ("host", "cxl"))
    rates = lambda link: [m.reach(t, link)["bytes_per_s"] / 1e9 for t in (host, cxl)]
    assert rates(m.link_of("nvidia_h100_sxm")) == pytest.approx([50, 46.8]) and rates({"name": "theirs", "bytes_per_s": 27e9}) == pytest.approx([27, 27])


def test_a_link_nobody_measured_says_so():
    link = m.link_of("nvidia_b200")
    assert link["basis"] == "derived" and m.link_of(m.CHIP)["basis"] == "measured" and m.link_of("nw45_vlsr_realistic") is None
    found = {"model": "m", "chip": "nvidia_b200", "users": 1, "contexts": [], "tiers": {"host": m.shipped()["tiers"]["host"]}, "link": link, "reach": {"host": m.reach(m.shipped()["tiers"]["host"], link)}}
    assert "not measured" in m.text(found)


def test_an_h100_beside_a_grace_reads_its_lpddr_and_says_that_nobody_states_the_energy():
    found = m.answer(chip="nvidia_h100_sxm", contexts=[32768], users=16, tiers=ROOT / "examples" / "memory_tiers" / "h100_beside_grace.yaml", workers=1)
    rows = {r["placement"]: r for r in found["contexts"][0]["rows"]}
    split = next(r for name, r in rows.items() if name.startswith("HBM 8"))
    assert list(found["reach"]) == ["lpddr"] and split["tokens_per_s"] > rows["HBM in turns, lpddr"]["tokens_per_s"] > rows["lpddr"]["tokens_per_s"] and split["j_per_token"] != split["j_per_token"]


def test_a_longer_context_than_the_config_changes_nothing_but_the_limit(tmp_path):
    from vlsr.ideas.circuits import _resolved
    model, chip = _resolved("qwen3_8b", m.CHIP)
    assert m._longer(model, 40960, str(tmp_path)) == model
    longer = m._longer(model, 131072, str(tmp_path))
    from vlsr.split_step import StepEdit, priced_report
    a, b = (priced_report(path, chip, phase="decode", batch=2, context=8192, edit=StepEdit())["summary"]["step_time_s"] for path in (model, longer))
    assert a == b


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
    assert [r["placement"] for r in found["contexts"][0]["rows"]] == ["HBM", "host", "cxl", "flash", "lpddr"] and found["contexts"][0]["best"] == "HBM"


@pytest.mark.parametrize("args, says", [(["--chip", "nw45_vlsr_realistic"], "nobody states a host link"), (["--model", "llama3_1_70b", "--context", "4096"], "Moving the cache does not help"),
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
                assert row["basis"] in ("measured", "published", "derived", "assumed") and (row["basis"] == "assumed" or row["source"] in data["sources"]), (key, name)

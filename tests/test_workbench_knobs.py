"""Every knob of the workbench is wired, and a refusal offers a change that works."""
import copy

import pytest

from vlsr import workbench as W


def test_no_change_is_the_chip_file_itself_and_changes_nothing():
    for chip in W.names():
        s = W.read({"chip": chip})
        assert W.chip_file(s) == W.base_file(chip)
        same = W.read({"chip": chip, "set": W.values(W.base_file(chip))})
        assert W.chip_file(same) == W.base_file(chip), "a knob at the baseline's value is no change"


@pytest.mark.parametrize("knob", [k for k in W.KNOBS if k.get("estimate", True)], ids=lambda k: k["id"])
def test_every_knob_reaches_the_chip_file_and_the_estimate(knob):
    """At one of a few steps it must move a number of the table: a knob that moves none is not wired."""
    at = W.values(W.base_file(W.DEFAULT["chip"]))[knob["id"]]
    tries = [0.5, 1.5] if knob["kind"] == "factor" else [2.0] if knob["kind"] == "gain" else [v for v in (knob["choices"] if "choices" in knob else [knob["min"], at * 2, at + knob["step"]]) if v not in (None, at)]
    room = {"shared.size": 4} if knob["id"] != "shared.size" else {}
    plain = W.estimate({"set": room})
    moved = []
    for value in tries:
        try:
            state = W.read({"set": {**room, knob["id"]: value}})
        except W.Refused:
            continue
        said = W.estimate(state)
        if said["ok"]:
            moved.append(any(abs(a["after"] / b["after"] - 1) > 1e-6 for a, b in zip(said["rows"], plain["rows"])))
    assert any(moved), f"{knob['id']} changes no number"


@pytest.mark.parametrize("state", [{"set": {"array.count": 12}}, {"set": {"local.ports": 1024}}, {"set": {"lanes.banks": 40}}, {"set": {"array.rows": 16, "array.load_rows": 32}}, {"set": {"array.count": 0}},
                                   {"set": {"local.ports": 300}}, {"set": {"shared.size": 3}}, {"model": "nope"}, {"phase": "sleep"}, {"users": 0}, {"chip": "nw99"}], ids=str)
def test_a_refusal_has_a_reason_and_every_fix_works(state):
    said = W.estimate(state)
    assert not said["ok"] and len(said["reason"]) > 10 and said["fix"]
    for fix in said["fix"]:
        tried = copy.deepcopy(state)
        tried.update({k: v for k, v in fix.items() if k not in ("label", "set")})
        tried["set"] = {k: v for k, v in {**state.get("set", {}), **fix["set"]}.items() if v is not None}
        assert W.prepared(tried)[3] is None, (fix, W.prepared(tried)[3])


def test_an_unknown_name_is_refused_by_its_name():
    for state, name in (({"set": {"local.portz": 1}}, "local.portz"), ({"colour": 1}, "colour"), ({"format": {"weigths": "int4"}}, "weigths")):
        assert name in W.estimate(state)["reason"]


def test_a_model_from_outside_is_taken_as_text_or_as_a_path(tmp_path):
    from pathlib import Path
    text = (Path(__file__).parent / "fixtures/hf_configs/qwen3_0p6b/config.json").read_text()
    (tmp_path / "config.json").write_text(text)
    speed = [next(r["after"] for r in W.estimate({"model": m, "context": 512})["rows"] if r["id"] == "chip.tokens_per_s") for m in ("qwen3_0p6b", text, str(tmp_path / "config.json"), str(tmp_path))]
    assert speed == [speed[0]] * 4
    for bad in ("{not json", '{"model_type": "nothing"}', str(tmp_path / "none.json")):
        said = W.estimate({"model": bad})
        assert not said["ok"] and said["fix"]


def test_the_overview_is_made_of_the_tables_own_rows():
    state = {"set": {"local.ports": 512}}
    table, stack = W.estimate(state), W.stack(state)
    rows = {r["name"]: r for r in table["rows"]}
    shown = {r["name"]: r for r in stack["rows"]}
    for name in ("Experts", "Attention", "Dense products", "8 chips, experts spread over the chips", "64 chips, experts spread over the chips"):
        assert shown[name]["time_ms"] == rows[name]["after"] and shown[name]["limit"] == rows[name]["limit_after"]
    assert [r["level"] for r in stack["rows"]] == sorted((r["level"] for r in stack["rows"]), key=("circuit", "array", "die", "model", "step", "scale").index), "in physical order"
    assert sum(bool(r.get("limits_token")) for r in stack["rows"]) == 1
    assert all(n["kind"] in ("estimate", "layout", "design", "simulation") for r in stack["rows"] for n in r["numbers"])


def test_formats_the_chip_file_can_state_are_in_it():
    state = W.read({"format": {"weights": "bf16", "activations": "bf16", "products": "bf16"}})
    assert W.chip_file(state)["overrides"] == {"workload.precision.weights": "bf16", "workload.precision.activations": "bf16", "workload.precision.compute": "bf16"}
    assert W.request(state, W.chip_file(state))["format"] is None
    other = W.read({"format": {"weights": "int4"}})
    assert W.request(other, W.chip_file(other))["format"]["weights"] == "int4"
    said = W.estimate({"format": {"weights": "int4"}})
    assert not said["ok"] and said["engine_can"]


def test_the_routes_answer(monkeypatch):
    pytest.importorskip("fastapi")
    from starlette.testclient import TestClient

    from vlsr import ui_server
    with TestClient(ui_server.create_app(hosted=False, warm=False), base_url="http://localhost") as client:
        knobs = client.get("/api/workbench/knobs").json()
        assert [level["id"] for level in knobs["levels"]] == [id for id, _ in W.LEVELS] and all(level["knobs"] for level in knobs["levels"])
        assert all(k["help"] and k["name"] and k["path"] for level in knobs["levels"] for k in level["knobs"])
        said = client.post("/api/workbench/estimate", json={"state": {"set": {"local.ports": 512}}}).json()
        assert said["ok"] and said["kind"] == "estimate"
        assert client.post("/api/workbench/estimate", json={"state": {"set": {"array.count": 12}}}).json()["fix"]
        assert client.post("/api/workbench/stack", json={"state": {}}).json()["sentence"]
        text = client.get("/api/workbench/chipfile", params={"state": '{"set": {"local.ports": 512}}'}).text
        assert "active_banks_per_region: 64" in text
        monkeypatch.setattr(client.app.state.stack_runner, "run", lambda q, viewer, program: {"superseded": True} if viewer.startswith("workbench:") else {"ok": False, "reason": "x"})
        assert client.post("/api/workbench/run", json={"state": {"set": {"local.ports": 512}}, "viewer": "me"}).json() == {"superseded": True}


def test_compare_with_another_chip_and_with_the_design_as_it_was():
    speed = lambda said: next(r for r in said["rows"] if r["id"] == "chip.tokens_per_s")
    plain, ports = W.estimate({}), W.estimate({"set": {"local.ports": 512}})
    other = speed(W.estimate({"chip": "nw45_vlsr3", "base": "nw45_vlsr_realistic"}))
    assert other["before"] == speed(plain)["before"] and other["after"] > other["before"]
    kept = speed(W.estimate({"set": {"local.ports": 512, "shared.size": 4}, "compare": {"set": {"local.ports": 512}}}))
    assert kept["before"] == speed(ports)["after"]
    assert "nw99" in W.estimate({"base": "nw99"})["reason"]


def test_an_assumed_gain_saves_time_and_standing_power_and_is_no_change_of_the_chip():
    state = W.read({"set": {"faster.attention": 1.5}})
    assert W.chip_file(state) == W.base_file(W.DEFAULT["chip"])
    rows = {r["id"]: r for r in W.estimate({"set": {"faster.attention": 1.5}})["rows"]}
    assert rows["layer.attention"]["ratio"] > 1.3 and rows["layer.experts"]["ratio"] == 1 and 1 < rows["chip.tokens_per_s"]["ratio"] < rows["layer.attention"]["ratio"]
    assert rows["chip.mj_same_traffic"]["ratio"] == pytest.approx(1, abs=2e-3), "the work is the same"
    wire = {r["id"]: r["ratio"] for r in W.estimate({"set": {"faster.network": 2}})["rows"]}
    assert wire["chip.tokens_per_s"] == 1 and wire["scale.64"] > wire["scale.8"] > 1
    dense = {k["id"] for level in W.knobs(model="qwen3_8b")["levels"] for k in level["knobs"]}
    assert "faster.attention" in dense and "faster.experts" not in dense, "a part the model does not have is no knob"


def test_a_measured_cell_becomes_the_knobs_of_the_cell_it_replaces():
    """Our own cell, given back: every ratio is one. Another one: what vlsr circuit --rtl puts into the chip."""
    from vlsr import rtl_part
    ours = {**rtl_part.ours("mac:bf16"), "zeros": 0.0, "clock_ns": 3.138}
    same = W.as_knobs("mac:bf16", ours, W.DEFAULT["chip"])["set"]
    assert all(v == pytest.approx(1) for k, v in same.items() if not k.endswith("registers")) and same["mac_bf16.registers"] == 2
    seen = {**ours, "area_um2": 1.1 * ours["area_um2"], "period_ns": 0.8 * ours["period_ns"], "registers": ours["registers"] + 1}
    made = W.as_knobs("mac:bf16", seen, W.DEFAULT["chip"])["set"]
    assert (made["mac_bf16.area"], made["mac_bf16.period"], made["mac_bf16.registers"]) == (pytest.approx(1.1), pytest.approx(0.8), 3)
    part = W.chip_file(W.read({"set": {**made, "array.count": 7}}))["circuits"]["parts"]["mac:bf16"]
    own = W._installed(W.base_file(W.DEFAULT["chip"]))["mac:bf16"]
    want = rtl_part.carried("mac:bf16", own, seen, 0.42, 0.42)
    assert part["registers"] == want["registers"] and part["area_um2"] == pytest.approx(want["area_um2"]) and part["energy_pj"] == pytest.approx(want["energy_pj"])


def test_verilog_that_cannot_be_laid_out_says_why():
    layouts = W.Layouts()
    assert "vlsr circuit lane" in layouts.start({"block": "lane", "files": {"a.v": ""}})["reason"]
    assert "files" in layouts.start({"block": "mac:int8", "files": {"../a.v": "x"}})["reason"]
    assert layouts.look("nothing")["done"]


def test_a_model_without_experts_is_split_another_way_and_a_split_it_cannot_have_says_so():
    rows = {r["name"]: r for r in W.stack({"model": "qwen3_8b"})["rows"] if r["level"] == "scale"}
    assert rows["8 chips, every matrix cut over the chips"]["time_ms"] and "heads" in rows["64 chips, every matrix cut over the chips"]["refused"], "32 heads cannot be cut for 64 chips, and the row says so"
    asked = W.estimate({"model": "qwen3_8b", "split": "ep"})
    assert asked["split"] == "tp" and "no experts" in asked["split_note"], "a split it cannot have is replaced and said"
    assert W.estimate({"split": "ep"})["split_note"] is None


def test_the_head_of_the_overview_does_not_mix_two_sources():
    said = W.stack({"model": "qwen3_8b"})
    ops = W.estimated(W.request(W.read({"model": "qwen3_8b"}), W.base_file(W.DEFAULT["chip"])))["ops"]
    waits = W._waits(ops)
    longest = max(waits, key=waits.get)
    assert f"{longest} in {100 * waits[longest] / sum(waits.values()):.0f}%" in said["sentence"] and "times" not in said["sentence"]
    assert "times" not in W.helps({"model": "qwen3_8b"}), "the estimate chooses the step; only the engine puts a number on it"
    assert W.helps({"model": "qwen3_8b"}, 1.28).endswith("1.28 times as fast.")


def test_a_model_imported_from_hugging_face_runs_in_the_stack(tmp_path, monkeypatch):
    """It gave numbers in the comparison and "not a bundled model" in the stack above it."""
    from pathlib import Path

    from vlsr import model_import
    config = Path(__file__).parent / "fixtures/hf_configs/qwen3_0p6b/config.json"
    (tmp_path / "config.json").write_text(config.read_text())
    monkeypatch.setattr(model_import, "cached_directory", lambda ref: tmp_path if ref.repo_id == "somebody/small" else None)
    name = "somebody/small@" + "a" * 40
    assert W.read({"model": name})["model"] == name
    of = lambda said: next(r["after"] for r in said["rows"] if r["id"] == "chip.tokens_per_s")
    assert of(W.estimate({"model": name})) == of(W.estimate({"model": "qwen3_0p6b"}))
    other = W.estimate({"model": "somebody/else@" + "b" * 40})
    assert not other["ok"] and "Import it first" in other["reason"]


def test_a_tile_has_its_share_of_the_bus():
    """The expert tile of the Fed chip said 4 clocks and the loader, and its experts waited for the bus."""
    rows = {r["id"]: r for r in W.estimate({"chip": "nw45_vlsr3"})["rows"]}
    tile, experts = rows["tile.expert"], rows["layer.experts"]
    assert tile["limit_after"] == experts["limit_after"] == "bus across the die" and tile["terms"]["bus"] == tile["after"] > tile["terms"]["loader"]
    from vlsr import estimate
    q = W.request(s := W.read({"chip": "nw45_vlsr3"}), W.chip_file(s))
    found = next(o for o in estimate.estimate(q["spec"], W.model_file(q["model"]), "decode", 16, 4096)["ops"] if o["name"].startswith("experts.gate_up"))
    assert tile["terms"]["bus"] == pytest.approx(found["tile"]["bus"], rel=0.02), "the same tile, in the estimate's own words"


def test_the_products_format_sets_the_columns_of_a_tile():
    bf16 = {"weights": "bf16", "activations": "bf16", "products": "bf16"}
    one, two = ({r["id"]: r for r in W.estimate({"model": "qwen3_8b", "format": f})["rows"]}["tile.dense"]["terms"] for f in ({}, bf16))
    assert two["sum_ports"] == one["sum_ports"] / 2 and two["bus"] == one["bus"], "half the columns, twice the bytes of a weight"


def test_a_loss_is_looked_for_from_the_tile_that_gained_and_not_where_nothing_was_gained():
    loader = W.estimate({"set": {"array.load_rows": 16, "shared.size": 4}})
    assert loader["lost"][0]["from"] == "tile.expert" and loader["most_lost"]["to"] == "step.decode", "most of it goes inside the chip"
    ports = W.estimate({"set": {"local.ports": 512}})
    assert ports["most_lost"]["to"] == "step.decode" and ports["most_lost"]["ratio"] == min(x["ratio"] for x in ports["lost"])
    worse = W.estimate({"set": {"array.load_rows": 4}})
    assert worse["lost"] == [] and worse["most_lost"] is None


def test_every_row_of_the_stack_says_what_its_numbers_are():
    s = W.read({"model": "smollm2_135m", "context": 512, "split": "dp"})
    q = W.request(s, W.chip_file(s))
    engine = {**W.estimated(q), "ops": [{**o} for o in W.estimated(q)["ops"]]}
    rows = {r["name"].split(",")[0]: r["kind"] for r in W.stack(s, engine)["rows"] if r["level"] in ("step", "scale")}
    assert rows["One new token for each user"] == "simulation" and rows["Forward pass"] == rows["Reading the prompts"] == rows["8 chips"] == "estimate"
    passes = {"forward": W.estimated(W.request({**s, "phase": "forward", "users": 1}, W.chip_file(s))), "backward": {"ok": False, "reason": "no room"}}
    rows = {r["name"].split(",")[0]: r for r in W.stack(s, engine, passes)["rows"] if r["level"] == "step"}
    assert rows["Forward pass"]["kind"] == "simulation" and rows["Reading the prompts"]["kind"] == "estimate" and rows["Backward pass"]["refused"] == "no room"

"""The front end's HTTP endpoints return exactly what the package's own API returns for the same input.

Each test starts web.server's handler on a free local port and compares the endpoint's numbers with a direct call
(vlsr.firstanswer.grid / _levers, vlsr.chipspec.schema, the validation and link files): equal, not
approximately. Anchors come from the first-answer anchor cache; a missing isothermal anchor of the 45 nm spec is run
(about 15 s each on this Mac, docs/predictions/frontend.md).
"""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("web.server", reason="the front-end server package (web/) is not in this checkout")

REPO = Path(__file__).resolve().parents[1]
CHIP = "examples/chips/nw45_final.yaml"
MODEL = "examples/chips/qwen4_35b_a3b_config.json"
MODE = "isothermal"


@pytest.fixture(scope="module")
def srv():
    from web import server
    from web.jobs import MODES
    from vlsr.chipspec import compile_chip
    from vlsr.firstanswer import grid
    chip = compile_chip(str(REPO / CHIP))
    grid(chip, str(REPO / MODEL), run_missing=True, log=lambda *a, **k: None, exclude_terms=MODES[MODE])  # anchors
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _get(base, path):
    return json.load(urllib.request.urlopen(base + path))


def _post(base, path, **body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def _req(**extra):
    return dict(yaml=(REPO / CHIP).read_text(), source=CHIP, model=MODEL, mode=MODE, **extra)


def _direct_grid():
    from web.jobs import MODES
    from web.server import _grid
    from vlsr.chipspec import compile_chip
    return _grid(compile_chip(str(REPO / CHIP)), str((REPO / MODEL).resolve()), MODE)[0]


def test_spec_schema_is_the_code_schema(srv):
    from vlsr.chipspec import load_spec
    from vlsr.chipspec.schema import schema
    r = _post(srv, "/api/spec", yaml=(REPO / CHIP).read_text(), source=CHIP)
    assert r["ok"]
    assert r["schema"] == json.loads(json.dumps(schema(load_spec(str(REPO / CHIP)))))


def test_result_cells_equal_the_engine_grid(srv):
    r = _post(srv, "/api/result", **_req())
    assert r["ready"] and r["cells"]
    g = _direct_grid()
    direct = {(c["batch"], c["context"]): c for c in g["cells"]}
    assert len(r["cells"]) == len(direct)
    for c in r["cells"]:
        d = direct[(c["batch"], c["context"])]
        for k in ("tokens_per_s", "step_time_s", "energy_j_per_token", "source", "infeasible"):
            assert c.get(k) == d.get(k), (c["batch"], c["context"], k)
    assert r["diagnostic"] == g["diagnostic"]


def test_anatomy_at_an_anchor_equals_the_anchor_ledger(srv):
    g = _direct_grid()
    a = next(x for x in g["anchors"] if x.get("feasible"))
    r = _post(srv, "/api/anatomy", **_req(batch=a["batch"], context=a["context"]))
    assert r["source"] == "anchor (full simulator)"
    assert r["step_time_s"] == a["step_time_s"]
    assert dict(map(tuple, r["time_by_op"])) == {k: v["time_s"] for k, v in a["by_op"].items()}


def test_levers_equal_the_levers_report(srv):
    from vlsr.chipspec import compile_chip
    from vlsr.firstanswer import _levers, nearest_anchor
    g = _direct_grid()
    a = nearest_anchor(g["anchors"], 16, 8192)
    r = _post(srv, "/api/levers", **_req(batch=16, context=8192))
    assert r["anchor"] == [a["batch"], a["context"]]
    direct = _levers(compile_chip(str(REPO / CHIP)), str((REPO / MODEL).resolve()), a, g["anchor_key"])
    assert r["levers"] == json.loads(json.dumps(direct))


def test_validation_and_links_are_the_files(srv):
    assert _get(srv, "/api/validation") == json.loads((REPO / "data/validation/a100_vllm_graph.json").read_text())
    links = _get(srv, "/api/links")
    for f in ("data/serdes/boundary_table.json", "data/serdes/sourced_links.json"):
        assert links[f] == json.loads((REPO / f).read_text())


def test_held_out_badge_only_in_the_mode_it_was_checked_in():
    """The held-out A100 predictions ran with the thermal term on (validation/a100_prod/predict_heldout/*.json:
    options.exclude_terms [launch] only), so only thermal (Full) mode carries 'validated'."""
    from vlsr.chipspec import compile_chip
    from web.server import validated_for, validation_doc
    doc = validation_doc()
    chip = compile_chip(str(REPO / doc["chip_spec"]))
    model = str(REPO / "tests/fixtures/hf_configs/qwen3_5_2b/config.json")
    assert validated_for(chip, model, "isothermal") is None
    v = validated_for(chip, model, "thermal")
    assert v is not None and v["name"] == "held-out"


def test_validated_badge_only_inside_the_measured_span():
    """The A100 checks measured batch 1-128 and context 4k-32k (min/max of data/validation's points). A Full-mode
    cell of the validated spec inside that span is 'validated'; at 128k context or batch 256 it is 'extrapolated'."""
    from web.server import badge, validated_range, validation_doc
    pts = [p for s in validation_doc()["sets"] for p in s["points"]]
    r = validated_range()
    assert r == {"batch": [min(p["batch"] for p in pts), max(p["batch"] for p in pts)],
                 "context": [min(p["context"] for p in pts), max(p["context"] for p in pts)]}
    assert r == {"batch": [1, 128], "context": [4096, 32768]}       # what the two runs measured
    val = {"name": "held-out"}
    assert badge("anchor (full simulator)", val, 16, 8192) == "model, validated"
    assert badge("re-timed", val, 32, 16384) == "model, validated, re-timed"
    assert badge("anchor (full simulator)", val, 1, 131072) == "model, extrapolated"
    assert badge("anchor (full simulator)", val, 256, 1024) == "model, extrapolated"
    assert badge("re-timed", val, 64, 1024) == "model, extrapolated"      # context 1k is below the measured 4k
    assert badge("anchor (full simulator)", None, 16, 8192) == "model"   # not the validated spec/model/mode


def test_catalog_lists_each_model_config_once():
    from web.server import catalog
    ms = catalog()["models"]
    assert len({m["sha256"] for m in ms}) == len(ms)
    assert len({m["label"] for m in ms}) == len(ms)


def test_resolved_values_are_the_compiled_hardware():
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.schema import resolved
    hw = compile_chip(str(REPO / "examples/chips/a100_class.yaml")).hardware
    r = resolved(str(REPO / "examples/chips/a100_class.yaml"))
    hbm = next(m for m in hw["memory"] if m["name"] in ("hbm", "hbm3", "hbm3e"))
    assert r["memory.hbm.bandwidth"]["value"] == hbm["bandwidth"]
    assert r["memory.hbm.capacity"]["value"] == hbm["capacity"]
    assert r["die.clock_ghz"]["value"] == hw["compute"][0]["freq_ghz"]
    assert r["compute.arrays.count"]["value"] == hw["compute"][0]["count"]


def test_usd_per_mtok_is_the_dollar_model_on_engine_cost_and_power():
    from vlsr.chipspec import compile_chip
    from vlsr.dollar_model import serving_cost
    from web.server import installed_cost, usd_per_mtok
    chip = compile_chip(str(REPO / CHIP))
    cost = installed_cost(chip, str(REPO / MODEL))
    tot = cost["cost_proxy"]["total_usd"]
    tok_s, j_tok = 181.0, 0.398      # any cell's numbers; the function must only combine them
    got = usd_per_mtok(cost, tok_s, j_tok)
    assert got["central"] == serving_cost(tot["central"], tok_s, j_tok * tok_s, "central")["usd_per_mtok"]
    assert got["optimistic"] == serving_cost(tot["low"], tok_s, j_tok * tok_s, "optimistic")["usd_per_mtok"]
    assert got["pessimistic"] == serving_cost(tot["high"], tok_s, j_tok * tok_s, "pessimistic")["usd_per_mtok"]
    assert usd_per_mtok(cost, tok_s, None) is None          # Fast mode: no energy, no dollars


def test_cancel_kills_the_running_worker_and_its_marker(tmp_path, monkeypatch):
    """A job for a spec nobody has cached (vector lanes 384, Fast mode): once an anchor's worker is running, cancel
    must kill its process group within seconds and leave no .running marker."""
    import os
    import time as _t
    import yaml as _yaml
    from vlsr.chipspec import cache as _cache
    from vlsr.chipspec import compile_chip, load_spec
    from web.jobs import Jobs
    monkeypatch.setenv("VLSR_CACHE", str(tmp_path))
    spec = _yaml.safe_load((REPO / CHIP).read_text())
    spec["compute"]["vector"]["lanes"] = 384
    spec["_source"] = str(REPO / CHIP)
    spec = load_spec(spec)
    chip = compile_chip(spec)
    model = str((REPO / MODEL).resolve())
    J = Jobs(workers=2)
    job = J.submit(spec, chip.hash, model, _cache.model_hash(model), "isothermal")
    deadline = _t.time() + 60
    while _t.time() < deadline and not any(a.get("pid") for a in job["anchors"]):
        _t.sleep(0.2)
    pids = [a["pid"] for a in job["anchors"] if a.get("pid")]
    assert pids, "no worker started"
    _t.sleep(2)                                             # let it get into the simulator
    J.cancel(job["id"])
    assert job["state"] == "cancelled"
    _t.sleep(1.5)
    for pid in pids:
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
        assert not alive, f"worker {pid} still running after cancel"
    assert not list(tmp_path.rglob("*.running"))


def test_trace_is_the_stored_ledger_in_chrome_trace_format(srv):
    """GET /api/trace: op slices sum to the step time the KPI shows for that anchor cell, and each resource thread's
    busy time equals the sum of the engine's per-op terms_s in the stored ledger."""
    import urllib.parse
    from vlsr.chipspec import cache as _cache
    q = urllib.parse.urlencode({"spec": (REPO / CHIP).read_text(), "source": CHIP, "model": MODEL, "mode": MODE,
                                "batch": 16, "ctx": 8192})
    tr = _get(srv, "/api/trace?" + q)
    res = _post(srv, "/api/result", **_req())
    kpi = next(c for c in res["cells"] if (c["batch"], c["context"]) == (16, 8192))
    ops = [e for e in tr["traceEvents"] if e["ph"] == "X" and e["tid"] == 1 and e.get("cat") not in ("step", "layer")]
    # the engine's op times (each slice's args) sum to the KPI's step time (float summation only) ...
    assert abs(sum(e["args"]["op_time_s"] for e in ops) - kpi["step_time_s"]) <= 1e-12 * kpi["step_time_s"]
    # ... and the drawn slices, whose boundaries sit on whole nanoseconds (Perfetto's clock), add up to it within 1 ns
    assert abs(sum(e["dur"] for e in ops) / 1e6 - kpi["step_time_s"]) <= 1e-9
    g = _direct_grid()
    ledger = _cache.load(_cache.path(g["anchor_key"], str((REPO / MODEL).resolve()), "decode", 16, 8192), with_ops=True)
    engine = {}
    for o in ledger["ops"]:
        for k, v in (o.get("terms_s") or {}).items():
            engine[k] = engine.get(k, 0.0) + v
    names = {e["tid"]: e["args"]["name"] for e in tr["traceEvents"] if e["ph"] == "M" and e["name"] == "thread_name"}
    got = {}
    for e in tr["traceEvents"]:
        if e["ph"] == "X" and e.get("cat") == "busy":
            r = e["args"]["resource"]
            got[r] = got.get(r, 0.0) + e["args"]["busy_s"]
    assert set(got) == set(engine)
    for k in engine:
        assert abs(got[k] - engine[k]) <= 1e-12 + 1e-9 * engine[k], k
    assert tr["otherData"]["A"]["exact_anchor"] is True


def test_step_is_the_stored_ledger_column_by_column(srv):
    """POST /api/step (the timeline's data): op times sum to the step time the KPI shows for that anchor cell, ops are
    back to back, and each resource's busy column equals the engine's per-op terms_s in the stored ledger."""
    from vlsr.chipspec import cache as _cache
    s = _post(srv, "/api/step", **_req(batch=16, context=8192))
    res = _post(srv, "/api/result", **_req())
    kpi = next(c for c in res["cells"] if (c["batch"], c["context"]) == (16, 8192))
    assert s["exact"] and s["anchor"] == [16, 8192]
    assert abs(sum(s["dur"]) - kpi["step_time_s"]) <= 1e-12 * kpi["step_time_s"]
    assert all(abs(s["start"][i + 1] - (s["start"][i] + s["dur"][i])) <= 1e-15 for i in range(s["n"] - 1))
    g = _direct_grid()
    ops = _cache.load(_cache.path(g["anchor_key"], str((REPO / MODEL).resolve()), "decode", 16, 8192), with_ops=True)["ops"]
    assert s["names"] == [o["name"] for o in ops]
    for r in s["resources"]:
        col = [(o.get("terms_s") or {}).get(r["id"], 0.0) for o in ops]
        assert s["busy"][r["id"]] == col
        assert r["busy_total_s"] == sum(col)


# ------------------------------------------------------------------ block cards

def _mesh_card(fields):
    return {"card": "gemmini_mesh_45nm", "kind": "compute", "replaces": "mxu", "node": "45nm",
            "source": "engine-compiled Gemmini mesh numbers of nw45_final", "fields": fields}


def test_block_card_equal_to_the_45nm_mesh_gives_identical_results(tmp_path, monkeypatch):
    """A card re-specifying the 45 nm Gemmini mesh with the engine's own compiled numbers runs through the engine's
    assertion path and changes nothing: same step time and the same time and terms for every op (prediction:
    docs/predictions/block_cards.md). Small model, one point, isothermal, to keep it short."""
    import yaml as _yaml
    from vlsr.chipspec import compile_chip
    from web.server import chip_blocks, resolve_model
    monkeypatch.setenv("VLSR_CACHE", str(tmp_path))
    m = resolve_model("tests/fixtures/hf_configs/smollm2_135m/config.json")
    base = compile_chip(str(REPO / CHIP))
    mxu = next(b for b in chip_blocks(base, m) if b["name"] == "mxu")
    keys = ["count", "freq_ghz", "area_mm2", "leakage_w", "energy_pj_per_mac", "macs_per_pe_per_cycle",
            "weight_load_pj_per_pe", "weight_load_rows_per_cycle"]
    spec = _yaml.safe_load((REPO / CHIP).read_text())
    spec["_source"] = str(REPO / CHIP)
    spec["blocks"] = [_mesh_card({k: mxu["fields"][k] for k in keys})]
    carded = compile_chip(spec)
    a = base.evaluate(m, 1, 1024, keep_ops=True, exclude_terms=("thermal",))
    b = carded.evaluate(m, 1, 1024, keep_ops=True, exclude_terms=("thermal",))
    assert a["step_time_s"] == b["step_time_s"]
    assert [(o["name"], o["time_s"], o["terms_s"]) for o in a["ops"]] == [(o["name"], o["time_s"], o["terms_s"]) for o in b["ops"]]
    assert {f"compute.mxu.{k}" for k in ("count", "leakage_w")} <= set(b["provenance"]["asserted"])


def test_block_card_plausibility_warns_on_an_implausible_card_only():
    """0.05 pJ per int8 MAC at 45 nm is 0.043x the characterized Gemmini mesh (1.15 pJ): outside 4x, a warning.
    The mesh's own numbers as a card raise none."""
    from web.server import card_check
    bad = card_check(_mesh_card({"energy_pj_per_mac": {"int8": 0.05}}))
    assert bad["ok"] and [w["field"] for w in bad["warnings"]] == ["energy_pj_per_mac:int8"]
    assert 0.04 < bad["warnings"][0]["ratio"] < 0.05
    good = card_check(_mesh_card({"energy_pj_per_mac": {"int8": 1.1503291366111141}}))
    assert good["ok"] and good["warnings"] == []


def test_block_card_shape_errors():
    from web.server import card_check
    assert "source" in card_check({**_mesh_card({"leakage_w": 1}), "source": ""})["error"]
    assert "not a field" in card_check(_mesh_card({"made_up_field": 1}))["error"]
    new = {"card": "x", "kind": "compute", "type": "systolic", "node": "45nm", "source": "estimate", "fields": {"count": 1}}
    assert "needs" in card_check(new)["error"]


def test_run_with_an_implausible_card_needs_acknowledgement(srv):
    import yaml as _yaml
    spec = _yaml.safe_load((REPO / CHIP).read_text())
    spec["blocks"] = [_mesh_card({"energy_pj_per_mac": {"int8": 0.05}})]
    r = _post(srv, "/api/run", yaml=_yaml.safe_dump(spec), source=CHIP, model=MODEL, mode=MODE)
    assert r["state"] == "needs_ack" and r["warnings"][0]["field"] == "energy_pj_per_mac:int8"


# ------------------------------------------------------------------ links and boundaries

def test_links_view_is_the_data_files(srv):
    from vlsr import serdes_links as sl
    v = _get(srv, "/api/links_view")
    assert len(v["published"]) == len(sl.load_rows()) and len(v["boundaries"]) == len(sl.boundary_table())
    by_id = {r["id"]: r for r in sl.load_rows()}
    for r in v["published"]:
        assert r["energy_pj_per_bit"] == sl.energy_pj_per_bit(by_id[r["id"]])
        assert r["source"]["doi"] == by_id[r["id"]]["doi"]
    assert v["fit"]["params"] == sl.load_fit()["params"]
    assert all(r["class"] != "other" for r in v["published"] + v["boundaries"])


def test_boundary_rows_are_the_engine_floor_and_ledger(srv):
    """Each data-movement row: bytes and ceiling from the anchor's physical floor (shared direction), busy time the
    sum of the stored per-op terms, energy floor = bytes x 8 x the compiled energy per bit."""
    from vlsr.chipspec import cache as _cache
    rep = _post(srv, "/api/boundaries", **_req(batch=16, context=8192))
    g = _direct_grid()
    full = _cache.load(_cache.path(g["anchor_key"], str((REPO / MODEL).resolve()), "decode", 16, 8192), with_ops=True)
    res = full["provenance"]["physical_floor"]["resources"]
    busy = {}
    for o in full["ops"]:
        for k, v in (o.get("terms_s") or {}).items():
            busy[k] = busy.get(k, 0.0) + v
    hbm = next(r for r in rep["boundaries"] if r.get("resource") == "memory:hbm")
    assert hbm["bytes_per_step"] == res["memory:hbm:shared"]["required_work"]
    assert hbm["bandwidth_bytes_per_s"] == res["memory:hbm:shared"]["ceiling_per_s"]
    assert hbm["time_floor_s"] == res["memory:hbm:shared"]["seconds"]
    assert hbm["actual_time_s"] == busy["memory:hbm"]
    if hbm["energy_per_bit_j"] is not None:
        assert hbm["energy_floor_j"] == hbm["bytes_per_step"] * 8 * hbm["energy_per_bit_j"]
    assert rep["summary"]["time_floor_s"] == full["provenance"]["physical_floor"]["seconds"]
    from vlsr.roofline_schema import LEVELS     # register to rack, as the engine's schema orders them
    assert [r["level"] for r in rep["boundaries"]] == sorted((r["level"] for r in rep["boundaries"]), key=LEVELS.index)


def test_rack_view_is_rack_report_on_the_one_chip_report(srv):
    """/api/rack: every N > 1 is vlsr.roofline.rack_report on the cell's one-chip roofline report (the one the
    endpoint names), and N = 1 is that report's own step."""
    from vlsr import rack as R
    from vlsr.chipspec import compile_chip
    from vlsr.roofline import rack_report
    from web.server import roofline
    v = _post(srv, "/api/rack", **_req(batch=16, context=8192, topology="dgx_h100_nvswitch", strategy="tp", algorithm="ring"))
    one = roofline(compile_chip(str(REPO / CHIP)), str((REPO / MODEL).resolve()), MODE, 16, 8192)
    assert v["one_chip_via"] == one["via"]
    assert v["rows"][0]["gpus"] == 1 and v["rows"][0]["step_s"] == one["summary"]["step_time_s"]
    base = {k: x for k, x in one.items() if k not in ("via", "anchor", "exact", "mode", "report_state", "report_error")}
    for row in v["rows"][1:]:
        if "skipped" in row:
            continue
        rr = rack_report(base, str((REPO / MODEL).resolve()), chips=row["gpus"],
                         topology=R.topology_for(row["gpus"], "dgx_h100_nvswitch"), strategy="tp", algorithm="ring")
        for k in ("step_s", "compute_s", "comm_s", "tokens_per_s", "scaling_efficiency", "j_per_token", "rack_power_w"):
            assert row[k] == rr["rack"][k], (row["gpus"], k)
        net = {x["name"]: x for x in rr["boundaries"] if x["level"] in ("chip_to_chip", "scale_up", "scale_out")}
        assert {k: x["evidence"] for k, x in row["levels"].items()} == {k: x["evidence"] for k, x in net.items()}

def test_ladder_is_the_stored_rungs(srv):
    """/api/ladder: every rung's points are the stored files' numbers; rung b is rung a with the bus clock ratio set."""
    L = _get(srv, "/api/ladder")
    files = {p.stem: json.loads(p.read_text()) for p in (REPO / "docs/results/hbm_ladder").glob("*.json")}
    assert {r["id"] for r in L["rungs"]} == set(files)
    for r in L["rungs"]:
        for b, pt in r["points"].items():
            for k in ("feasible", "tokens_per_s", "energy_j_per_token", "step_time_s", "bound_s", "energy_j_per_token_by_component"):
                assert pt[k] == files[r["id"]][b][k], (r["id"], b, k)
    b = next(r for r in L["rungs"] if r["id"] == "b")
    assert b["parent"] == "a" and [c["path"] for c in b["changes"]] == ["floorplan.bus_clock_ratio"]


def test_one_knob_on_rung_a_is_rung_b_and_its_point_is_the_stored_run(srv):
    """Compare's click path: rung a's spec with floorplan.bus_clock_ratio 2 compiles to rung b's spec, and the exact
    point (/api/point) of each equals the stored ladder run number for number."""
    import yaml
    from web.jobs import run_anchor
    L = _get(srv, "/api/ladder")
    R = {r["id"]: r for r in L["rungs"]}
    d = yaml.safe_load(R["a"]["yaml"])
    d.setdefault("floorplan", {})["bus_clock_ratio"] = 2
    edited = yaml.safe_dump(d, sort_keys=False)
    assert _post(srv, "/api/spec", yaml=edited, source=CHIP)["spec_hash"] == R["b"]["spec_hash"]
    for rid, text in (("a", R["a"]["yaml"]), ("b", edited)):
        body = dict(yaml=text, source=CHIP, model=L["model"], mode=L["mode"], batch=1, context=L["context"])
        p = _post(srv, "/api/point", **body)
        if p["state"] != "done":    # not cached yet: one engine run, then the endpoint reads it
            run_anchor(yaml.safe_load(text), str((REPO / L["model"]).resolve()), 1, L["context"], L["mode"])
            p = _post(srv, "/api/point", **body)
        assert p["state"] == "done" and p["ladder"]["rung"] == rid
        # Stored with this engine's behaviour: the live point is the stored run, number for number. Stored with an
        # earlier behaviour (before a regeneration): the endpoint must say the numbers are not expected to match.
        assert p["ladder"]["exact"] == (L["stored_behaviour"] == L["engine_behaviour"])
        if L["exact"]:
            stored = R[rid]["points"]["1"]
            for k in ("tokens_per_s", "energy_j_per_token", "step_time_s", "bound_s", "energy_j_per_token_by_component"):
                assert p[k] == stored[k], (rid, k)
        else:
            assert L["stored_behaviour"] < L["engine_behaviour"] and L["since"]


def test_scenario_sentence_is_read_by_rules_and_says_where_each_field_came_from(srv):
    """/api/parse: chip by its catalog name, model by its full name (qwen3 8b is the 8B config, not the 0.6B one), the
    phase, batch and context by their words; each parsed field names the words it came from; nothing is guessed."""
    r = _post(srv, "/api/parse", text="Qwen4-35B-A3B decode on nw45_final, batch 16, 4k context")
    assert r["chip"].endswith("examples/chips/nw45_final.yaml")
    assert Path(r["model"]).name == "qwen4_35b_a3b_config.json"
    assert (r["phase"], r["batch"], r["context"]) == ("decode", 16, 4096)
    assert {p["field"] for p in r["parsed"]} == {"chip", "model", "phase", "batch", "context"}
    assert all(p["from"] for p in r["parsed"])
    q = _post(srv, "/api/parse", text="something unrelated")
    assert not any(k in q for k in ("chip", "model", "batch", "context")) and q["parsed"] == []


def test_package_levels_are_the_memory_table_of_the_point_hardware_under_concurrent_requests(srv):
    """/api/package: the memory levels are vlsr.derivations.memory_table.hardware_table on the HardwareSpec this
    point builds (runner.hardware_spec), equal. hardware_spec patches module state for the chip's edits, so four
    requests at once must each see the same hardware (logic die area and levels), as one request alone does."""
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import hardware_spec
    from vlsr.derivations.memory_table import hardware_table
    chip = compile_chip(str(REPO / CHIP))
    hw = hardware_spec(chip, str((REPO / MODEL).resolve()), 16, 8192, "decode")
    tiers = hardware_table(hw, label=chip.name)["tiers"]
    out = [None] * 4

    def go(i):
        out[i] = _post(srv, "/api/package", **_req(batch=16, context=8192))
    ts = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for p in out:
        assert p["logic_die_mm2"] == out[0]["logic_die_mm2"]
        assert [m["tier"] for m in p["memory"]] == [t.get("tier") or t.get("name") for t in tiers]
        assert [m["capacity_bytes"] for m in p["memory"]] == [t.get("capacity_bytes") for t in tiers]
        assert [m["installed_bytes_per_s"] for m in p["memory"]] == [(t.get("bandwidth") or {}).get("installed_bytes_per_s") for t in tiers]


def test_report_endpoint_is_the_engine_report_at_that_point_and_rack_report_above_one_chip(srv):
    """/api/report (the one-screen viewer), Fast mode: the engine's roofline report at exactly this batch and context
    for the Fast spec (web.server.to_fast), as roofline_status caches it (vlsr.roofline.roofline_report in a
    worker), unchanged; above one chip, vlsr.roofline.rack_report on that one-chip report with the request's
    topology, strategy and algorithm."""
    import time
    from web.server import rack_at, resolve_model, roofline_status, parse_spec, to_fast
    from vlsr.chipspec import compile_chip
    body = dict(_req(batch=16, context=8192), mode="fast")
    for _ in range(120):                                   # one Fast report run, then cached
        r = _post(srv, "/api/report", **body)
        if r["state"] not in ("running", "waiting"):
            break
        time.sleep(5)
    assert r["state"] == "done", r
    chip = compile_chip(parse_spec(to_fast((REPO / CHIP).read_text(), CHIP), CHIP))
    model = resolve_model(MODEL)
    st = roofline_status(chip, model, "thermal", 16, 8192, start=False)
    assert r["report"] == json.loads(json.dumps(st["report"], default=str))
    k = _post(srv, "/api/report", **body, chips=8, topology="nvl72", strategy="tp", algorithm="ring")
    want = rack_at(st["report"], model, 8, "nvl72", "tp", "ring")
    assert k["report"]["rack"] == json.loads(json.dumps(want["rack"], default=str))

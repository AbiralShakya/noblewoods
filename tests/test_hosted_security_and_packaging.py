"""Installed-package data, worker-pool recovery, the hosted guardrails, command-line counts and the ids the MCP server
shares with the browser UI (QA report 6)."""
import ast
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from vlsr import cli, mcp_server, ui_compiler, ui_engine, ui_extract, ui_server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ("hardware: {extends: fabric_hbm}\n"
          "workload: {model: llama3_2_1b, phase: decode, batch: 1, context: 4096, parallelism: {tp: 4}}\n")
SLOW_CONTEXT = 1111
SLOW_S = 5.0


def stand_in_point(cfg, thermal_mode, root, *, memory_table=False, floorplan=False):
    """Replaces the evaluator in a worker: instant, except at one context."""
    if cfg["workload"]["context"] == SLOW_CONTEXT:
        time.sleep(SLOW_S)
    return {"ok": True, "feasible": False, "error_type": "StandIn", "refusal_reason": f"stand-in {os.getpid()}"}


def body(context=4096, **extra):
    return {"config_yaml": CONFIG.replace("4096", str(context)), "include_sensitivity": False, **extra}


@pytest.fixture()
def engine(monkeypatch):
    monkeypatch.setattr(ui_engine, "run_point", stand_in_point)
    eng = ui_engine.Engine(workers=1)
    yield eng
    eng.shutdown()


@pytest.fixture()
def hosted(engine, tmp_path):
    with TestClient(ui_server.create_app(hosted=True, engine=engine, static_dir=tmp_path)) as c:
        yield c


@pytest.fixture()
def local(engine, tmp_path):
    with TestClient(ui_server.create_app(hosted=False, engine=engine, presets_dir=tmp_path, static_dir=tmp_path)) as c:
        yield c


def worker_pid(engine):
    return engine.run(os.getpid).result(timeout=60)


def until(condition, timeout=30):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out waiting"
        time.sleep(0.05)


# ----------------------------------------------------------------------------------------------------------------
# Installed package
# ----------------------------------------------------------------------------------------------------------------

def _literal(source: Path, name: str):
    tree = ast.parse(source.read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and node.targets[0].id == name)


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    """The tree a wheel installs: the packages, their declared package data, and setup.py's resources in vlsr/_data."""
    tomllib = pytest.importorskip("tomllib")
    site = tmp_path_factory.mktemp("site-packages")
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    files = {path: path for package in ("vlsr", "silicon", "arch", "workloads")
             for path in (ROOT / package).rglob("*.py")}
    files.update({path: path for package, patterns in declared.items() for pattern in patterns
                  for path in (ROOT / package).glob(pattern) if "ui_static" not in path.parts})
    # Listed as sources by setup.py, so setuptools installs the ones that lie inside a package (the transistor cards).
    files.update({ROOT / name: name for name in _literal(ROOT / "setup.py", "SOURCE_CHECK_FILES")
                  if name.startswith("silicon/")})
    targets = {path: site / path.relative_to(ROOT) for path in files}
    targets.update({path: site / "vlsr" / "_data" / path.relative_to(ROOT)
                    for pattern in _literal(ROOT / "setup.py", "RESOURCE_PATTERNS") for path in ROOT.glob(pattern)})
    # setup.py adds the stock SRAM characterization (W64_CHARACTERIZATION) separately, when the tree holds it.
    targets.update({path: site / "vlsr" / "_data" / path.relative_to(ROOT)
                    for path in (ROOT / "data" / "openram").glob("freepdk45_w64_d512_b1_1rw_*")})
    for path, target in targets.items():
        if path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    return site


def run_installed(site, code):
    env = {**os.environ, "PYTHONPATH": str(site), "HOME": str(site.parent)}
    done = subprocess.run([sys.executable, "-c", code], cwd=site.parent, env=env, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_every_chip_spec_compiles_from_an_installed_package(installed):
    specs = len(list((ROOT / "examples" / "chips").glob("*.yaml")))
    out = run_installed(installed, """
import json, vlsr
from vlsr import bus_clock, doctor, ui_engine
from vlsr._resources import RESOURCE_ROOT
count, broken = doctor._chip_specs(RESOURCE_ROOT / "examples" / "chips")
print(json.dumps({"root": str(RESOURCE_ROOT), "count": count, "broken": broken,
                  "status": doctor.check_packaged_data().status, "ratio": bus_clock.option(2)["ratio"],
                  "chips": {p["id"]: p["compatibility_note"] for p in ui_engine.chip_presets()}}))
""")
    assert Path(out["root"]).resolve() == (installed / "vlsr" / "_data").resolve()
    assert out["count"] == specs and out["broken"] == [] and out["status"] == "ok"
    assert out["ratio"] == 2
    assert out["chips"] == {"chip:nw45_vlsr_realistic": None, "chip:nw45_vlsr2": None, "chip:nw7_vlsr": None}


def test_a_reference_chip_evaluates_from_an_installed_package(installed):
    """nw45_vlsr sets bus_clock_ratio, whose table is read only when a point runs."""
    out = run_installed(installed, """
import json
from vlsr import ui_engine as E
cfg = E.evaluation_config(E.resolve(E.parse_config(
    "hardware: {extends: 'chip:nw45_vlsr'}\\nworkload: {model: llama3_2_1b}"))[0], hosted=True, local_dir=None)
point = E.run_point(cfg, "fast", str(E.repo_root()))
print(json.dumps({k: point.get(k) for k in ("feasible", "refusal_reason", "tokens_per_s")}))
""")
    assert out["feasible"] is True, out["refusal_reason"]
    assert out["tokens_per_s"] > 0


def test_rack_and_serdes_inputs_load_from_an_installed_package(installed):
    """vlsr rack and vlsr roofline --chips N read the components file, the NV4 system YAML and the SerDes fits."""
    out = run_installed(installed, """
import json
from vlsr import rack, serdes_energy, serdes_links
print(json.dumps({"roots": sorted({str(m.ROOT) for m in (rack, serdes_energy, serdes_links)}),
                  "source": rack.measured_terms()["source"], "reach": rack.copper_reach_m(),
                  "copper": rack.copper_pj_per_bit(), "optical": rack.optical_pj_per_bit(),
                  "mac": serdes_energy.mac_pj(), "adcs": len(serdes_energy.survey_rows())}))
""")
    from vlsr import rack, serdes_energy
    assert [Path(root).resolve() for root in out["roots"]] == [(installed / "vlsr" / "_data").resolve()]
    assert out["source"] == rack.measured_terms()["source"] and out["reach"] == list(rack.copper_reach_m())
    assert (out["copper"], out["optical"]) == (rack.copper_pj_per_bit(), rack.optical_pj_per_bit())
    assert out["mac"] == serdes_energy.mac_pj() and out["adcs"] == len(serdes_energy.survey_rows())


def test_unknown_chip_spec_names_the_catalog():
    from vlsr.chipspec import ChipSpecError, load_spec

    with pytest.raises(ChipSpecError, match="did you mean .*nw45_final.yaml"):
        load_spec("nw45_finl.yaml")


# ----------------------------------------------------------------------------------------------------------------
# Worker pool
# ----------------------------------------------------------------------------------------------------------------

def test_evaluations_recover_from_a_killed_worker(local, engine):
    assert local.post("/api/evaluate", json=body(1024)).status_code == 200
    os.kill(worker_pid(engine), signal.SIGKILL)
    for context in (1025, 1026):
        response = local.post("/api/evaluate", json=body(context))
        assert response.status_code == 200 and "stand-in" in response.json()["refusal_reason"]
    health = local.get("/api/health")
    assert health.status_code == 200 and health.json()["worker_pool"] == {"state": "ok", "restarts": 1}
    assert local.post("/api/extract-doc", data={"text": "Memory Bandwidth 3 TB/s HBM3\nBF16 900 TFLOPS"}
                      ).status_code == 200


def test_work_in_flight_when_a_worker_dies_is_run_again(engine):
    pid = worker_pid(engine)
    running = engine.run(time.sleep, 2)
    waiting = engine.run(os.getpid)
    time.sleep(0.5)
    os.kill(pid, signal.SIGKILL)
    assert running.result(timeout=60) is None
    assert waiting.result(timeout=60) != pid


def test_health_notices_an_idle_pool_that_died(local, engine):
    os.kill(worker_pid(engine), signal.SIGKILL)
    until(lambda: getattr(engine.pool, "_broken", False))
    first = local.get("/api/health").json()
    assert first["ok"] is True and first["worker_pool"] == {"state": "recovering", "restarts": 1}
    until(lambda: local.get("/api/health").json()["worker_pool"]["state"] == "ok")


def test_health_fails_while_workers_keep_dying_and_then_clears(local, engine):
    for _ in range(2):      # each kills its worker on both of its attempts
        with pytest.raises(ui_engine.WorkerCrashed, match="out of memory"):
            engine.run(os._exit, 1).result(timeout=60)
    response = local.get("/api/health")
    assert response.status_code == 503
    assert response.json()["ok"] is False and response.json()["worker_pool"]["state"] == "failing"
    until(lambda: local.get("/api/health").status_code == 200)
    assert local.post("/api/evaluate", json=body()).status_code == 200


def test_an_evaluation_that_kills_its_workers_is_a_503_not_a_500(local, monkeypatch):
    monkeypatch.setattr(ui_engine, "run_point", exit_worker)
    response = local.post("/api/evaluate", json=body())
    assert response.status_code == 503 and "out of memory" in response.json()["error"]


def exit_worker(*args, **kwargs):
    os._exit(1)


# ----------------------------------------------------------------------------------------------------------------
# Timeouts
# ----------------------------------------------------------------------------------------------------------------

needs_timers = pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs POSIX interval timers")


@needs_timers
def test_abandoned_work_gives_its_worker_back(engine):
    worker_pid(engine)
    long, queued = engine.run(time.sleep, 120), engine.run(time.sleep, 120)
    time.sleep(0.3)
    assert long.cancel() and queued.cancel()
    started = time.monotonic()
    worker_pid(engine)
    assert time.monotonic() - started < 20
    assert engine.health() == {"state": "ok", "restarts": 0}        # stopped in place, not by killing the pool


def test_one_caller_leaving_does_not_cancel_the_others(engine):
    cfg = {"workload": {"context": SLOW_CONTEXT}}
    first = engine.submit("same", cfg, "fast")
    second = engine.submit("same", cfg, "fast")
    assert first is not second
    first.cancel()
    assert second.result(timeout=60)["refusal_reason"].startswith("stand-in")
    assert engine.submit("same", cfg, "fast").result(timeout=1)["cached"] is True


@needs_timers
def test_a_timeout_does_not_fail_another_visitors_identical_request(engine, tmp_path):
    """A gives up at 4 s; B asked for the same point 2.5 s later and still gets the answer at 5 s."""
    app = ui_server.create_app(hosted=True, engine=engine, static_dir=tmp_path)
    state = app.state.vlsr
    state.request_timeout = state.eval_timeout = 4.0
    worker_pid(engine)

    async def visit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def ask(delay):
                await asyncio.sleep(delay)
                return await client.post("/api/evaluate", json=body(SLOW_CONTEXT), timeout=60)

            a, b = await asyncio.gather(ask(0), ask(2.5))
            after = await client.post("/api/evaluate", json=body(2048), timeout=60)
            return a, b, after

    a, b, after = asyncio.run(visit())
    assert a.status_code == 504 and "exceeded" in a.json()["error"]
    assert b.status_code == 200, b.text
    assert after.status_code == 200


@needs_timers
def test_a_timed_out_request_leaves_nothing_running(engine, hosted):
    state = hosted.app.state.vlsr
    worker_pid(engine)
    state.request_timeout = state.eval_timeout = 0.5
    response = hosted.post("/api/evaluate", json=body(SLOW_CONTEXT, include_sensitivity=True))
    assert response.status_code == 504
    state.request_timeout = state.eval_timeout = 60
    until(lambda: not engine._inflight and len(engine._slots) == engine.TASK_SLOTS, timeout=SLOW_S - 1)
    assert hosted.post("/api/evaluate", json=body(2048)).status_code == 200


# ----------------------------------------------------------------------------------------------------------------
# Hosted guardrails
# ----------------------------------------------------------------------------------------------------------------

def test_hosted_visitors_cannot_reach_each_others_browsers(hosted):
    before = ui_server._sse_seq
    assert hosted.post("/api/ui/command", json={"action": "inspect", "config_yaml": CONFIG}).status_code == 403
    events = hosted.get("/api/ui/events")
    assert events.status_code == 403 and events.json()["ok"] is False
    assert ui_server._sse_seq == before and hosted.get("/api/ui/status").json()["subscribers"] == 0


def test_the_bridge_still_works_locally(local):
    assert local.post("/api/ui/command", json={"action": "compare", "chips": ["fabric_hbm"]}).json()["ok"] is True


def test_hosted_json_bodies_are_bounded(hosted):
    big = json.dumps({"config_yaml": "#" * ui_server.HOSTED_JSON_BYTES})
    headers = {"content-type": "application/json"}
    declared = hosted.post("/api/evaluate", content=big, headers=headers)
    chunked = hosted.post("/api/evaluate", content=iter([big[:1000].encode(), big[1000:].encode()]), headers=headers)
    assert declared.status_code == chunked.status_code == 413 and declared.json()["ok"] is False
    small = json.dumps(body()).encode()
    assert hosted.post("/api/evaluate", content=iter([small[:20], small[20:]]), headers=headers).status_code == 200


def test_oversized_uploads_are_refused(hosted):
    limit = ui_server.MAX_UPLOAD_BYTES
    for size in (limit + 1, limit + 10 * ui_server.MULTIPART_OVERHEAD_BYTES):
        response = hosted.post("/api/extract-doc", files={"file": ("a.txt", b"x" * size)})
        assert response.status_code == 413


def test_long_prompts_are_refused_and_reports_stay_small(hosted):
    refused = hosted.post("/api/compile-prompt", json={"prompt": "1 " * 15000, "provider": "rules"})
    assert refused.status_code == 400 and "bytes" in refused.json()["error"]
    prompt = ("1 " * ui_compiler.MAX_PROMPT_BYTES)[:ui_compiler.MAX_PROMPT_BYTES]
    accepted = hosted.post("/api/compile-prompt", json={"prompt": prompt, "provider": "rules", "validate": False})
    assert accepted.status_code == 200 and len(accepted.content) < 50_000
    rows = accepted.json()["unmodeled_constraints"]
    assert rows[-1]["label"] == "Unrecognized settings"     # the rest are counted, not dropped
    assert rows[-1]["text"] == f"{ui_compiler.MAX_PROMPT_BYTES // 2 - ui_compiler.MAX_LEFTOVERS} more numbers"


@pytest.mark.parametrize("unit", ["1", "1,", "1.", "9-", "1x", "a1 ", "batch ", "v1", "111,", "pipelin"])
def test_hostile_prompts_compile_quickly(unit):
    prompt = (unit * ui_compiler.MAX_PROMPT_BYTES)[:ui_compiler.MAX_PROMPT_BYTES]
    started = time.perf_counter()
    ui_compiler.compile_prompt(prompt, None, provider="rules")
    assert time.perf_counter() - started < 5        # 10 KB of digits took 17 s


def test_prompt_numbers_are_read_whole_or_reported():
    def compiled(prompt):
        out = ui_compiler.compile_prompt(prompt, None, provider="rules")
        return out["config"]["workload"], out["unmodeled_constraints"]

    workload, rows = compiled("Qwen3-8B  decode,\n batch 16, 8k context, tp 4")
    assert (workload["batch"], workload["context"], workload["parallelism"]["tp"]) == (16, 8192, 4) and rows == []
    assert compiled("Llama 1B decode batch 1,024")[0]["batch"] == 1024
    workload, rows = compiled("Llama 1B decode batch " + "9" * 400)
    assert workload["batch"] == 1 and rows[0]["label"] == "Unrecognized setting"


@pytest.mark.parametrize("unit", ["<", "<a ", "<br ", "</td"])
def test_hostile_markup_is_stripped_in_linear_time(unit):
    started = time.perf_counter()
    ui_extract.document_text((unit * 400_000)[:400_000].encode(), "x.html")
    assert time.perf_counter() - started < 5        # 80 KB of "<" took 2.3 s, 400 KB about a minute


def test_markup_still_becomes_table_rows():
    text, _ = ui_extract.document_text(b"<table><tr><td class='a'>TDP</td><td>700 W</td></tr></table>", "x.html")
    assert [cell.strip() for cell in text.strip().split("|")][:2] == ["TDP", "700 W"]


@pytest.mark.parametrize("name, text, message", [
    ("x.txt", "a " * 1_100_000, "characters of text"),
    ("x.json", '{"hidden_size": 1, "a": ' + "[" * 200 + "]" * 200 + "}", "levels deep"),
    ("x.json", '{"ops": [' + ",".join(["{}"] * 6000) + "]}", "6000 operations"),
])
def test_documents_that_expand_are_refused(hosted, name, text, message):
    response = hosted.post("/api/extract-doc", files={"file": (name, text.encode())})
    assert response.status_code == 422 and message in response.json()["error"]


def test_a_kernel_with_too_many_operations_says_what_it_left_out():
    result = ui_extract.extract(b"y = a @ b\n" * 3000, "k.py")
    assert len(json.dumps(result)) < 1_000_000
    assert any("Only the first" in note for note in result["unmodeled_notes"])


def _aliases(level):
    lines = ["a0: &a0 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]"]
    lines += [f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 10)}]" for i in range(1, level)]
    return "\n".join(lines)


@pytest.mark.parametrize("extra, message", [
    (_aliases(8), "expands to more than"),
    ("m0: &m0 {x: 1}\n" + "\n".join(f"m{i}: &m{i} {{<<: [{', '.join([f'*m{i - 1}'] * 10)}]}}" for i in range(1, 8)),
     "expands to more than"),
    ("a: &a [*a]", "refers to itself"),
    ("a: &a {b: *a}", "refers to itself"),
    ("a: " + "[" * 3000 + "]" * 3000, "nested"),
    ("a: " + "[" * 100 + "]" * 100, "nested"),
], ids=["aliases", "merge-keys", "recursive-list", "recursive-map", "deep", "over-the-limit"])
def test_yaml_that_expands_is_refused(hosted, extra, message):
    started = time.perf_counter()
    response = hosted.post("/api/evaluate", json={"config_yaml": CONFIG + extra})
    assert response.status_code == 400 and message in response.json()["error"]
    assert time.perf_counter() - started < 5


def test_ordinary_aliases_still_load():
    config = ui_engine.parse_config(CONFIG + "x: &x {weights: bf16}\ny: *x\nz: {<<: *x, compute: bf16}\n")
    assert config["y"] == {"weights": "bf16"} and config["z"] == {"weights": "bf16", "compute": "bf16"}


def test_frontier_chip_count_is_bounded(hosted):
    response = hosted.post("/api/frontier", json={"chips": [f"bogus{i}" for i in range(1500)]})
    assert response.status_code == 400 and "at most 12 chips" in response.json()["error"]


# ----------------------------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["roofline", "m.json", "c.yaml", "--chips", "-2"], ["roofline", "m.json", "c.yaml", "--chips", "0"],
    ["roofline", "m.json", "c.yaml", "--ctx", "0"], ["roofline", "m.json", "c.yaml", "--context", "-1"],
    ["roofline", "m.json", "c.yaml", "--batch", "0"], ["roofline", "m.json", "c.yaml", "--batch", "1.5"],
    ["rack", "m.json", "c.yaml", "--gpus", "-8"], ["rack", "m.json", "c.yaml", "--gpus", "0"],
    ["rack", "m.json", "c.yaml", "--gpus=1,0,8"], ["rack", "m.json", "c.yaml", "--gpus", ","],
    ["rack", "m.json", "c.yaml", "--batch", "0"], ["rack", "m.json", "c.yaml", "--context", "0"],
    ["run", "--hw", "h", "--model", "m", "--tp", "0"], ["run", "--hw", "h", "--model", "m", "--batch", ","],
    ["run", "--hw", "h", "--model", "m", "--seq", "128,0"], ["run", "m.json", "c.yaml", "--batch", "0"],
    ["run", "m.json", "c.yaml", "--context", "x"],
])
def test_counts_below_one_are_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    out, err = capsys.readouterr()
    assert stop.value.code == 2 and out == ""
    assert "positive integer" in err and "Traceback" not in err


def test_valid_counts_reach_the_commands(monkeypatch):
    import vlsr.rack

    seen = []

    def rack(argv):
        seen.append(argv[:-1])
        Path(argv[-1]).write_text('[{"gpus": 1}]')      # the rows, at the --json-out the command line adds
        return 0
    monkeypatch.setattr(vlsr.rack, "main", rack)
    argv = [str(ROOT / "data/models/smollm2_135m/config.json"), "nvidia_b200", "--gpus", "1, 8,72", "--strategy", "tp"]
    assert cli.main(["rack", *argv]) == 0 and seen == [[*argv, "--json-out"]]
    args = cli.build_parser().parse_args(["run", "--hw", "h", "--model", "m", "--batch", "1, 8", "--tp", "2"])
    assert cli._csv_ints(args.batch) == [1, 8] and args.tp == 2


# ----------------------------------------------------------------------------------------------------------------
# MCP ids
# ----------------------------------------------------------------------------------------------------------------

@pytest.fixture()
def pushed(monkeypatch):
    payloads = []
    monkeypatch.setattr(mcp_server, "_push_to_ui", lambda payload: payloads.append(payload) or {"synced": False})
    return payloads


CHIP = "hardware: {extends: 'chip:nw45_vlsr'}\nworkload: {model: llama3_2_1b}\n"


def test_mcp_evaluates_the_uis_chip_and_model_ids(pushed):
    answer = mcp_server.vlsr_design(CHIP)
    assert answer["ok"] is True and answer["status"] == "feasible", answer
    assert (answer["phase"], answer["batch"], answer["seq_len"]) == ("decode", 1, 4096)
    assert answer["thermal_mode"] == {"mode": "fast", "applied": True, "model": "fixed_junction", "junction_c": 25}
    assert pushed == [{"action": "inspect", "config_yaml": CHIP}]
    cfg = ui_engine.evaluation_config(ui_engine.resolve(ui_engine.parse_config(CHIP))[0], hosted=False, local_dir=None)
    shown = ui_engine.run_point(cfg, "fast", str(ui_engine.repo_root()))
    assert answer["tokens_per_s"] == pytest.approx(shown["tokens_per_s"])
    assert answer["j_per_token"] == pytest.approx(shown["j_per_token"])


def test_mcp_passes_bundled_models_as_paths(monkeypatch, pushed, tmp_path):
    import vlsr.design

    seen = []
    monkeypatch.setattr(vlsr.design, "evaluate_config",
                        lambda data, config_dir: seen.append(data["workload"]["model"]) or {"results": {}})
    text = "hardware: {extends: fabric_hbm}\nworkload: {model: %s}\n"
    for model in ("qwen3_8b", "llama3_2_1b", "Qwen/Qwen3-8B"):
        assert mcp_server.vlsr_design(text % model, config_dir=str(tmp_path))["ok"] is True
    (tmp_path / "qwen3_8b").mkdir()         # a file of the user's own keeps its meaning
    mcp_server.vlsr_design(text % "qwen3_8b", config_dir=str(tmp_path))
    assert seen == [str(ui_engine.model_path("qwen3_8b")), str(ui_engine.model_path("llama3_2_1b")), "Qwen/Qwen3-8B",
                    "qwen3_8b"]
    assert pushed[0]["config_yaml"] == text % "qwen3_8b"        # nothing to rewrite
    assert str(tmp_path.resolve() / "qwen3_8b") in pushed[-1]["config_yaml"]     # the browser resolves elsewhere


def test_mcp_sweeps_reference_chips(monkeypatch, pushed):
    seen = []

    def evaluate(data, root, thermal_mode=None):
        seen.append(data)
        return {"results": {"feasible": True}}

    monkeypatch.setattr(mcp_server, "_evaluate", evaluate)
    monkeypatch.setattr(mcp_server, "_evaluate_chip", evaluate)
    assert mcp_server.vlsr_sweep(CHIP, "workload.batch", [1, 4])["ok"] is True      # batch is a filled-in default
    assert [data["workload"]["batch"] for data in seen] == [1, 4]
    seen.clear()
    mcp_server.vlsr_sweep("hardware: {extends: fabric_hbm}\nworkload: {model: qwen3_8b}\n", "hardware.extends",
                          ["fabric_hbm", "chip:nw45_final"])
    assert seen[0]["hardware"]["thermal"] == {"model": "w_per_mm2"}
    assert seen[1]["hardware"] == {"extends": "chip:nw45_final"}


def test_mcp_inspects_and_shows_reference_chips(pushed):
    answer = mcp_server.vlsr_validate_and_inspect(CHIP)
    assert answer["ok"] is True and answer["hardware"] == "chip:nw45_vlsr" and answer["compute"] and answer["memory"]
    assert "chip: nw45_vlsr" in mcp_server.vlsr_show_preset("chip:nw45_vlsr")["yaml"]
    listed = mcp_server.vlsr_list_presets()
    assert {row["name"] for row in listed["reference_chips"]} == {p["id"] for p in ui_engine.chip_presets()}
    assert {row["id"] for row in listed["models"]} == set(ui_engine.MODEL_IDS)


@pytest.mark.parametrize("text, message", [
    ("hardware: {extends: 'chip:nope'}\nworkload: {model: qwen3_8b}\n", "chip:nw45_final"),
    ("hardware: {extends: 'chip:nw45_final'}\nworkload: {model: nope}\n", "qwen3_8b"),
    ("hardware: {extends: 'chip:nw45_final'}\n", "workload.model is required"),
    ("hardware: 'chip:nw45_final'\nworkload: {model: qwen3_8b, batch: 0}\n", "workload.batch"),
    ("hardware: {extends: 'chip:nw45_final', logic: {array_count: 2}}\nworkload: {model: qwen3_8b}\n",
     "not a setting of a reference chip"),
])
def test_mcp_names_what_a_chip_configuration_needs(pushed, text, message):
    answer = mcp_server.vlsr_design(text)
    assert answer["ok"] is False and message in answer["error"]["message"]

"""Packaging entry points, ``vlsr doctor``, ``vlsr ui``/``vlsr mcp`` launch checks and the MCP tools."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "examples" / "design"

from vlsr import cli, doctor, mcp_server  # noqa: E402
from vlsr.cli import main  # noqa: E402


def run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(list(args))
    return rc, out.getvalue(), err.getvalue()


def strict_json(value):
    """Every tool answer must be plain JSON: no NaN or infinity, no objects."""
    return json.loads(json.dumps(value, allow_nan=False))


# Packaging

def _project():
    import tomllib

    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_both_console_scripts_point_at_the_same_entry_point():
    scripts = _project()["project"]["scripts"]
    assert scripts["vlsr"] == scripts["vlsr"] == "vlsr.cli:main"


def test_core_dependencies_are_pure_python_wheels_and_mapping_is_optional():
    project = _project()["project"]
    core = " ".join(project["dependencies"])
    assert "accelforge" not in core and " @ " not in core       # no Git builds in a plain install
    extras = project["optional-dependencies"]
    assert any(req.startswith("accelforge @ git+") for req in extras["mapping"])
    assert {"fastapi", "uvicorn", "python-multipart", "httpx"} <= {
        req.split(">")[0].split("=")[0].split(" ")[0] for req in extras["ui"]}
    assert any(req.startswith("mcp") for req in extras["mcp"])


def test_ui_static_assets_ship_when_present():
    data = _project()["tool"]["setuptools"]["package-data"]["vlsr"]
    assert "ui_static/**/*" in data


def test_accelforge_hint_names_the_mapping_extra():
    from vlsr.mappers.base import MISSING_DEFAULT_HINT

    assert "vlsr[mapping]" in MISSING_DEFAULT_HINT["accelforge"]


# Command line

def test_existing_commands_still_parse():
    parser = cli.build_parser()
    for argv in (["design", "--list"], ["sweep", "x.yaml"], ["pareto", "x.json"],
                 ["run", "--hw", "h", "--model", "m"], ["calibrate", "--hw", "h", "--model", "m", "--trace", "t",
                                                         "--map", "m"]):
        assert parser.parse_args(argv).command == argv[0]


def test_new_commands_parse_with_defaults():
    parser = cli.build_parser()
    ui = parser.parse_args(["ui"])
    assert (ui.host, ui.port, ui.no_browser) == ("127.0.0.1", 8000, False)
    ui = parser.parse_args(["ui", "--host", "0.0.0.0", "--port", "9001", "--no-browser"])
    assert (ui.host, ui.port, ui.no_browser) == ("0.0.0.0", 9001, True)
    assert parser.parse_args(["doctor", "--json"]).json is True
    assert parser.parse_args(["mcp"]).command == "mcp"


def test_program_name_follows_the_installed_script(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["/env/bin/vlsr", "doctor"])
    assert cli.build_parser().prog == "vlsr"
    monkeypatch.setattr(sys, "argv", ["/env/bin/vlsr", "doctor"])
    assert cli.build_parser().prog == "vlsr"


def _hide_modules(monkeypatch, *hidden):
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        return None if name in hidden else real(name, *args, **kwargs)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_ui_without_the_extra_prints_the_install_hint(monkeypatch):
    _hide_modules(monkeypatch, "fastapi")
    rc, out, err = run_cli("ui", "--no-browser")
    assert rc == 2 and out == ""
    assert 'pip install "vlsr[ui]"' in err and "fastapi" in err


def test_ui_launches_uvicorn_on_the_app(monkeypatch, tmp_path):
    pytest.importorskip("uvicorn")
    monkeypatch.setenv("HOME", str(tmp_path))       # the server announces itself in ~/.vlsr
    import uvicorn

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "vlsr.ui_server" else real(name, *a, **k))
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    opened = []
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    rc, _, err = run_cli("ui", "--port", "8123", "--no-browser")
    assert rc == 0 and not opened
    assert calls == [("vlsr.ui_server:app", {"host": "127.0.0.1", "port": 8123, "log_level": "info"})]
    assert "http://127.0.0.1:8123/" in err


def test_ui_rejects_an_impossible_port(monkeypatch):
    pytest.importorskip("uvicorn")
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "vlsr.ui_server" else real(name, *a, **k))
    rc, _, err = run_cli("ui", "--port", "70000", "--no-browser")
    assert rc == 2 and "--port must be between 1 and 65535" in err


def test_ui_without_the_interface_module_says_so(monkeypatch):
    pytest.importorskip("uvicorn")
    _hide_modules(monkeypatch, "vlsr.ui_server")
    rc, _, err = run_cli("ui", "--no-browser")
    assert rc == 1 and "no web interface module" in err


def test_mcp_without_the_extra_prints_the_install_hint(monkeypatch):
    _hide_modules(monkeypatch, "mcp")
    rc, out, err = run_cli("mcp")
    assert rc == 2 and out == ""
    assert 'pip install "vlsr[mcp]"' in err


# Doctor

EXPECTED_CHECKS = {"Python", "Core evaluator", "Packaged data", "HotSpot", "AccelForge", "Ramulator tables",
                   "ngspice", "Web interface", "MCP server"}


def test_doctor_reports_every_check_as_json():
    rc, out, _ = run_cli("doctor", "--json")
    report = json.loads(out)
    names = {check["name"] for check in report["checks"]}
    assert names == EXPECTED_CHECKS
    assert {check["status"] for check in report["checks"]} <= {"ok", "optional", "warn", "fail"}
    failed = any(check["status"] == "fail" for check in report["checks"])
    assert report["ok"] is (not failed) and rc == (1 if failed else 0)
    by_name = {check["name"]: check for check in report["checks"]}
    assert by_name["Python"]["status"] == "ok"
    assert by_name["Packaged data"]["status"] == "ok"
    for check in report["checks"]:
        if check["status"] in ("optional", "warn"):
            assert check["hint"], check


def test_doctor_table_shows_hints_for_missing_tools(monkeypatch):
    _hide_modules(monkeypatch, "mcp")
    rc, out, _ = run_cli("doctor")
    assert "MCP server" in out and 'pip install "vlsr[mcp]"' in out
    assert out.strip().splitlines()[-1] in ("Core evaluator ready.",
                                            "1 check(s) failed: the core evaluator cannot run.")


def test_doctor_fails_only_on_core_failures(monkeypatch):
    monkeypatch.setattr(doctor, "CHECKS", [lambda: doctor.Check("A", doctor.OPTIONAL, "absent", "add it"),
                                           lambda: doctor.Check("B", doctor.WARN, "partial", "fix it")])
    assert doctor.main(as_json=True) == 0
    monkeypatch.setattr(doctor, "CHECKS", [*doctor.CHECKS, lambda: doctor.Check("C", doctor.FAIL, "broken")])
    with contextlib.redirect_stdout(io.StringIO()):
        assert doctor.main() == 1


def test_a_crashing_probe_is_reported_not_raised(monkeypatch):
    def check_broken():
        raise RuntimeError("probe exploded")
    monkeypatch.setattr(doctor, "CHECKS", [check_broken])
    result, = doctor.run_checks()
    assert result.status == doctor.FAIL and "probe exploded" in result.detail


def test_doctor_reports_accelforge_fallback(monkeypatch):
    import vlsr.mappers.accelforge as accelforge

    monkeypatch.setattr(accelforge, "accelforge_available", lambda: False)
    monkeypatch.setattr(doctor, "_version", lambda name: None)
    check = doctor.check_accelforge()
    assert check.status == doctor.OPTIONAL and "analytic mapper" in check.detail
    assert "vlsr[mapping]" in check.hint


# MCP tools

def test_list_presets_names_every_installed_preset():
    from vlsr.design import _rate_paths, system_paths

    answer = strict_json(mcp_server.vlsr_list_presets())
    assert answer["ok"] is True and answer["count"] == len(answer["presets"])
    names = {row["name"] for row in answer["presets"]}
    assert names == set(system_paths()) | set(_rate_paths())
    kinds = {row["name"]: row["kind"] for row in answer["presets"]}
    assert kinds["fabric_hbm"] == "reference"
    assert set(kinds.values()) <= {"reference", "exploratory", "rate"}


def test_show_preset_returns_parseable_yaml():
    answer = mcp_server.vlsr_show_preset("fabric_hbm")
    assert answer["ok"] is True
    assert yaml.safe_load(answer["yaml"])["name"] == "fabric_hbm"


def test_show_unknown_preset_is_a_structured_error():
    answer = strict_json(mcp_server.vlsr_show_preset("fabric_hb"))
    assert answer["ok"] is False and answer["error"]["type"] == "UnknownPreset"
    assert "fabric_hbm" in answer["error"]["message"]


@pytest.mark.parametrize("text, message", [
    ("hardware: [1", "invalid YAML: line 1"),
    ("a: 1\na: 2\n", "duplicate key"),
    ("- 1\n- 2\n", "expected a mapping"),
    ("   ", "config_yaml is empty"),
    ("x: .nan\n", "must be finite"),
])
@pytest.mark.parametrize("tool", ["vlsr_validate_and_inspect", "vlsr_design", "vlsr_floorplan_svg"])
def test_bad_configuration_text_never_crashes(tool, text, message):
    answer = strict_json(getattr(mcp_server, tool)(text))
    assert answer["ok"] is False
    assert message in answer["error"]["message"]


def test_non_string_configuration_is_a_structured_error():
    answer = strict_json(mcp_server.vlsr_design(None))
    assert answer["ok"] is False and "config_yaml is empty" in answer["error"]["message"]


def test_invalid_configuration_is_a_structured_error():
    answer = strict_json(mcp_server.vlsr_validate_and_inspect("hardware:\n  extends: no_such_fabric\n"))
    assert answer["ok"] is False and answer["error"]["message"]


def test_missing_config_dir_is_a_structured_error():
    answer = mcp_server.vlsr_design("hardware: {extends: fabric_hbm}\n", config_dir="/no/such/directory")
    assert answer["ok"] is False and "not a directory" in answer["error"]["message"]


def test_unknown_thermal_mode_is_rejected():
    answer = mcp_server.vlsr_design((DESIGN / "hbm_decode.yaml").read_text(), thermal_mode="slow",
                                    config_dir=str(DESIGN))
    assert answer["ok"] is False and "thermal_mode must be one of" in answer["error"]["message"]


def test_thermal_mode_sets_the_model_on_inline_hardware():
    data = {"hardware": {"extends": "fabric_hbm"}}
    applied = mcp_server._apply_thermal_mode(data, "fast")
    assert data["hardware"]["thermal"]["model"] == "w_per_mm2" and applied["applied"]
    data = {"hardware": {"extends": "fabric_hbm", "thermal": {"model": "w_per_mm2"}}}
    assert mcp_server._apply_thermal_mode(data, "hotspot")["configured_model"] == "w_per_mm2"
    assert data["hardware"]["thermal"]["model"] == "hotspot"
    data = {"hardware": {"extends": "fabric_hbm"}}
    assert mcp_server._apply_thermal_mode(data, "as_configured") == {"mode": "as_configured", "applied": False}
    assert "thermal" not in data["hardware"]
    assert mcp_server._apply_thermal_mode({"pools": {}}, "fast")["applied"] is False


def test_set_path_addresses_list_items_by_name_or_index():
    data = {"hardware": {"tiers": [{"name": "local", "size": 1}, {"name": "hbm", "instances": 2}]},
            "workload": {"batch": 1}}
    mcp_server._set_path(data, "workload.batch", 8)
    mcp_server._set_path(data, "hardware.tiers.hbm.instances", 4)
    mcp_server._set_path(data, "hardware.tiers.0.size", 3)
    assert data["workload"]["batch"] == 8
    assert data["hardware"]["tiers"] == [{"name": "local", "size": 3}, {"name": "hbm", "instances": 4}]
    for path, message in (("workload.batchsize", "not in the configuration"), ("hardware.tiers.sram.size", "no item"),
                          ("hardware.tiers.9.size", "out of range"), ("workload..batch", "dotted path"),
                          ("workload.batch.x", "cannot descend")):
        with pytest.raises(ValueError, match=message):
            mcp_server._set_path(data, path, 1)


def test_sweep_rejects_bad_requests_before_evaluating(monkeypatch):
    monkeypatch.setattr(mcp_server, "_evaluate", lambda *a: pytest.fail("evaluated a rejected sweep"))
    text = "hardware: {extends: fabric_hbm}\nworkload: {batch: 1}\n"
    for kwargs, message in (({"param": "workload.batch", "values": []}, "non-empty list"),
                            ({"param": "workload.batch", "values": list(range(40))}, "at most 32"),
                            ({"param": "workload.beam", "values": [1]}, "not in the configuration")):
        answer = strict_json(mcp_server.vlsr_sweep(text, **kwargs))
        assert answer["ok"] is False and message in answer["error"]["message"]


def test_sweep_reports_each_point_and_survives_a_failing_one(monkeypatch):
    seen = []

    def fake_evaluate(data, root):
        batch = data["workload"]["batch"]
        seen.append((batch, data["hardware"]["thermal"]["model"]))
        if batch == 0:
            raise ValueError("workload.batch must be positive")
        return {"kind": "design", "hardware": {"name": "fabric_hbm"},
                "results": {"feasible": batch < 64, "tokens_per_s": float(batch), "power_w": float("nan"),
                            "infeasibility_reasons": [] if batch < 64 else ["capacity"]}}
    monkeypatch.setattr(mcp_server, "_evaluate", fake_evaluate)
    text = "hardware: {extends: fabric_hbm}\nworkload: {batch: 1}\n"
    answer = strict_json(mcp_server.vlsr_sweep(text, "workload.batch", [1, 0, 64]))
    assert answer["ok"] is True and answer["thermal_mode"]["model"] == "w_per_mm2"
    assert seen == [(1, "w_per_mm2"), (0, "w_per_mm2"), (64, "w_per_mm2")]
    first, bad, big = answer["points"]
    assert first["status"] == "feasible" and first["tokens_per_s"] == 1.0 and first["power_w"] is None
    assert bad["ok"] is False and "must be positive" in bad["error"]["message"]
    assert big["status"] == "infeasible" and big["infeasibility_reasons"] == ["capacity"]


def test_tools_keep_stdout_clean(monkeypatch):
    def noisy(data, root):
        print("evaluator chatter")
        return {"kind": "design", "results": {"feasible": True}}
    monkeypatch.setattr(mcp_server, "_evaluate", noisy)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        answer = mcp_server.vlsr_design("hardware: {extends: fabric_hbm}\nworkload: {batch: 1}\n")
    assert answer["ok"] is True and out.getvalue() == ""


def test_validate_and_inspect_a_floorplanned_design():
    text = (DESIGN / "hbm_floorplan_decode.yaml").read_text()
    answer = strict_json(mcp_server.vlsr_validate_and_inspect(text, config_dir=str(DESIGN)))
    assert answer["ok"] is True and answer["valid"] is True
    assert answer["compute"] and answer["memory"]
    assert "fabric" not in answer      # the full fabric is large; the summary carries the derived quantities


def test_floorplan_svg_draws_a_supplied_floorplan():
    text = (DESIGN / "hbm_floorplan_decode.yaml").read_text()
    answer = mcp_server.vlsr_floorplan_svg(text, config_dir=str(DESIGN))
    assert answer["ok"] is True, answer
    assert "<svg" in answer["svg"] and answer["bytes"] == len(answer["svg"].encode())


def test_floorplan_svg_without_a_floorplan_is_a_structured_error():
    answer = strict_json(mcp_server.vlsr_floorplan_svg((DESIGN / "hbm_decode.yaml").read_text(),
                                                       config_dir=str(DESIGN)))
    assert answer["ok"] is False and "hardware.floorplan" in answer["error"]["message"]


def test_design_evaluates_a_reference_example():
    answer = strict_json(mcp_server.vlsr_design((DESIGN / "hbm_decode.yaml").read_text(), config_dir=str(DESIGN)))
    assert answer["ok"] is True, answer
    assert answer["status"] in ("feasible", "infeasible", "unverified")
    assert answer["tokens_per_s"] > 0 and answer["step_time_s"] > 0
    assert answer["thermal_mode"] == {"mode": "fast", "applied": True, "model": "w_per_mm2",
                                      "configured_model": None}


# Server

def test_server_registers_its_tools_with_typed_inputs():
    pytest.importorskip("mcp")
    import asyncio

    tools = {tool.name: tool for tool in asyncio.run(mcp_server.build_server().list_tools())}
    assert set(tools) == {fn.__name__ for fn in mcp_server.TOOLS} == {
        "vlsr_list_presets", "vlsr_show_preset", "vlsr_validate_and_inspect", "vlsr_design", "vlsr_sweep",
        "vlsr_floorplan_svg", "vlsr_show_in_ui", "vlsr_compare", "vlsr_roofline"}
    schema = lambda name: getattr(tools[name], "input_schema", None) or getattr(tools[name], "inputSchema")
    assert schema("vlsr_sweep")["required"] == ["config_yaml", "param", "values"]
    assert schema("vlsr_design")["properties"]["thermal_mode"]["default"] == "fast"


def test_stdio_server_answers_the_protocol():
    pytest.importorskip("mcp")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    proc = subprocess.Popen([sys.executable, "-m", "vlsr.cli", "mcp"], cwd=ROOT, env=env, text=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def call(message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline()) if "id" in message else None
    try:
        init = call({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}})
        assert init["result"]["serverInfo"]["name"] == "vlsr"
        call({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = call({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert len(listed["result"]["tools"]) == len(mcp_server.TOOLS)
        reply = call({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "vlsr_design", "arguments": {"config_yaml": "hardware: [1"}}})
        content = reply["result"].get("structuredContent") or json.loads(reply["result"]["content"][0]["text"])
        assert content["ok"] is False and "invalid YAML" in content["error"]["message"]
        reply = call({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "vlsr_show_preset", "arguments": {"name": "fabric_hbm"}}})
        content = reply["result"].get("structuredContent") or json.loads(reply["result"]["content"][0]["text"])
        assert content["ok"] is True and "fabric_hbm" in content["yaml"]
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)

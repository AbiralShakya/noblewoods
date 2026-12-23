"""The MCP tools as a coding assistant uses and misuses them: every tool, valid and hostile inputs, error and path
hygiene, answer sizes, parity with the command line and the workbench, concurrency, and the stdio server itself.

Every test runs in an empty working directory and fails if a tool leaves anything in it."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from vlsr import mcp_server, ui_engine

ROOT = Path(__file__).resolve().parents[1]
NO_UI = "http://127.0.0.1:9"        # nothing listens there: tests never reach a workbench the developer has open

CHIP = "hardware: {extends: 'chip:nw45_vlsr'}\nworkload: {model: llama3_2_1b, phase: decode, batch: 1, context: 512}\n"
FABRIC = ("hardware: {extends: fabric_hbm}\n"
          "workload: {model: llama3_2_1b, phase: decode, batch: 1, context: 512, parallelism: {tp: 4}}\n")
B200 = ("hardware: {extends: nvidia_b200}\n"
        "workload: {model: llama3_2_1b, phase: decode, batch: 1, context: 512, parallelism: {tp: 1},\n"
        "  precision: {weights: bf16, activations: bf16, kv_cache: bf16, compute: bf16}}\n")
CONFIG_TOOLS = ("vlsr_validate_and_inspect", "vlsr_design", "vlsr_roofline", "vlsr_floorplan_svg")


@pytest.fixture(autouse=True)
def empty_cwd(tmp_path_factory, monkeypatch):
    cwd = tmp_path_factory.mktemp("cwd")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("VLSR_UI_URL", NO_UI)
    mcp_server._ui_url_cache.update(url=None, ts=0)
    yield cwd
    assert list(cwd.iterdir()) == [], "a tool wrote to the working directory"


def edited(text: str, **changes) -> str:
    """The configuration with dotted settings changed (``workload__batch=4``)."""
    config = yaml.safe_load(text)
    for path, value in changes.items():
        *parents, last = path.split("__")
        node = config
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    return yaml.safe_dump(config, sort_keys=False)


def private_names():
    return {str(ROOT), str(ui_engine.repo_root()), str(Path.home()), os.getcwd(), str(Path.cwd().resolve())}


def checked(answer, limit=mcp_server.MAX_ANSWER_BYTES):
    """Every answer is strict JSON of bounded size that names no local directory."""
    text = json.dumps(answer, allow_nan=False)
    assert len(text) <= limit, len(text)
    for name in private_names():
        assert name not in text, text[max(0, text.find(name) - 100):][:300]
    assert isinstance(answer["ok"], bool)
    if not answer["ok"]:
        assert set(answer["error"]) == {"type", "message"} and answer["error"]["message"]
        assert len(answer["error"]["message"]) <= 1501 and "Traceback" not in answer["error"]["message"]
    return answer


_ANSWERS = {}


def ask(tool, *args, **kwargs):
    """One checked answer per distinct question, so tests that look at the same design evaluate it once."""
    key = json.dumps([tool, args, kwargs], sort_keys=True, default=str)
    if key not in _ANSWERS:
        _ANSWERS[key] = checked(getattr(mcp_server, tool)(*args, **kwargs))
    return json.loads(json.dumps(_ANSWERS[key]))


# ---- what a client sees before calling anything ----

@pytest.fixture(scope="module")
def registered():
    pytest.importorskip("mcp")
    import asyncio

    return {tool.name: tool.model_dump(by_alias=True, exclude_none=True)
            for tool in asyncio.run(mcp_server.build_server().list_tools())}


def test_every_tool_and_parameter_is_described(registered):
    assert set(registered) == {tool.__name__ for tool in mcp_server.TOOLS}
    for name, tool in registered.items():
        assert len(tool["description"]) > 60 and tool["title"] == mcp_server.TITLES[name]
        assert len(json.dumps(tool)) < 4000, name       # every client pays for the schemas in every conversation
        for parameter, schema in tool["inputSchema"]["properties"].items():
            assert schema.get("description"), f"{name}.{parameter}"
        assert tool["annotations"]["readOnlyHint"] is True and tool["annotations"]["destructiveHint"] is False


def test_schemas_state_the_choices(registered):
    choices = {(name, parameter): schema["enum"] for name, tool in registered.items()
               for parameter, schema in tool["inputSchema"]["properties"].items() if "enum" in schema}
    assert choices["vlsr_design", "thermal_mode"] == list(mcp_server.THERMAL_MODES)
    assert choices["vlsr_show_in_ui", "mode"] == ["compare", "inspect"]
    from vlsr.cli import build_parser

    roofline = next(a for a in build_parser()._actions if a.dest == "command").choices["roofline"]
    options = {action.dest: action.choices for action in roofline._actions}
    for name in ("topology", "strategy", "algorithm"):
        assert set(choices["vlsr_roofline", name]) == set(options[name])


def test_instructions_name_only_tools_that_exist():
    import re

    names = {tool.__name__ for tool in mcp_server.TOOLS}
    for text in (mcp_server.INSTRUCTIONS, *(tool.__doc__ for tool in mcp_server.TOOLS)):
        assert set(re.findall(r"\bvlsr_\w+", text)) <= names


# ---- presets and models ----

def test_presets_say_what_can_be_evaluated():
    answer = ask("vlsr_list_presets")
    rows = {row["name"]: row for row in answer["presets"]}
    assert set(rows) == {p["id"] for p in ui_engine.hardware_presets()}
    for preset in ui_engine.hardware_presets():
        assert rows[preset["id"]]["evaluable"] is preset["llm_ready"]
        assert preset["llm_ready"] or rows[preset["id"]]["note"]
    assert "hbm3e" in rows["nvidia_b200"]["memory_technologies"] and "nvfp4" in rows["nvidia_b200"]["formats"]
    assert set(answer["optional_tools"]) == {"hotspot", "accelforge"}
    assert len(json.dumps(answer)) < 10_000


def test_every_preset_shows_in_a_readable_size():
    listed = ask("vlsr_list_presets")
    for row in [*listed["presets"], *listed["reference_chips"]]:
        answer = checked(mcp_server.vlsr_show_preset(row["name"]), limit=30_000)
        shown = yaml.safe_load(answer["yaml"])
        assert isinstance(shown, dict)
        full = checked(mcp_server.vlsr_show_preset(row["name"], full=True))
        assert "abridged" not in full
        original = yaml.safe_load(full["yaml"])
        assert shown == (mcp_server._without_prose(original) if answer.get("abridged") else original)


@pytest.mark.parametrize("name, hint", [("fabric_hb", "fabric_hbm"), ("b200", "nvidia_b200"), ("NVIDIA_B20", "nvidia_b200"),
                                        ("../../etc/passwd", ""), ("", ""), (None, ""), ("x" * 1_000_000, "")])
def test_unknown_presets_are_answered_briefly(name, hint):
    answer = checked(mcp_server.vlsr_show_preset(name), limit=1000)
    assert answer["error"]["type"] == "UnknownPreset" and hint in answer["error"]["message"]


# ---- hostile text ----

BOMB = "a: &a [1,1,1,1,1,1,1,1,1,1]\n" + "".join(
    f"{chr(98 + i)}: &{chr(98 + i)} [{','.join(['*' + chr(97 + i)] * 10)}]\n" for i in range(9))
BAD_TEXT = {
    "empty": ("", "empty"), "blank": (" \n\t\n", "empty"), "none": (None, "empty"), "number": (42, "empty"),
    "list": (["hardware"], "empty"), "scalar": ("just words", "expected a mapping"),
    "unclosed": ("hardware: {extends: [", "invalid YAML: line 1"), "tab": ("hardware:\n\textends: x", "invalid YAML: line 2"),
    "duplicate": ("hardware: 1\nhardware: 2\n", "duplicate key"), "two documents": ("a: 1\n---\nb: 2\n", "invalid YAML"),
    "tag": ("a: !!python/object/apply:os.system ['true']\n", "invalid YAML"), "control": ("a: \x00\x07\n", "invalid YAML"),
    "infinite": ("a: .inf\n", "must be finite"), "bomb": (BOMB, "expands to more than"),
    "self-reference": ("a: &a [*a]\n", "refers to itself"), "deep": ("a: " + "[" * 5000 + "]" * 5000, "nested"),
    "long": ("# " + "x" * mcp_server.MAX_CONFIG_BYTES + "\na: 1\n", "at most"),
}


@pytest.mark.parametrize("tool", CONFIG_TOOLS)
@pytest.mark.parametrize("case", BAD_TEXT)
def test_hostile_text_is_refused_quickly_and_briefly(tool, case):
    text, message = BAD_TEXT[case]
    started = time.perf_counter()
    answer = checked(getattr(mcp_server, tool)(text), limit=1000)
    assert answer["ok"] is False and message in answer["error"]["message"]
    assert time.perf_counter() - started < 20


@pytest.mark.parametrize("case", ["empty", "unclosed", "bomb", "scalar"])
def test_compare_and_sweep_name_the_bad_text(case):
    text, message = BAD_TEXT[case]
    answer = checked(mcp_server.vlsr_compare(CHIP, text), limit=1000)
    assert answer["ok"] is False and answer["error"]["message"].startswith("candidate_yaml: ")
    assert message in answer["error"]["message"]
    assert message in checked(mcp_server.vlsr_compare(text, CHIP))["error"]["message"]
    assert message in checked(mcp_server.vlsr_sweep(text, "workload.batch", [1]))["error"]["message"]


# ---- settings the evaluator refuses ----

@pytest.mark.parametrize("base", [CHIP, FABRIC], ids=["chip", "fabric"])
@pytest.mark.parametrize("path, value", [
    ("workload__batch", -4), ("workload__batch", 0), ("workload__batch", 1.5), ("workload__batch", "lots"),
    ("workload__batch", True), ("workload__context", -1), ("workload__context", 0), ("workload__context", 10**15),
    ("workload__phase", "decoding"), ("workload__model", "no_such_model"), ("workload__model", 7),
    ("workload__bogus", 1), ("hardware__bogus", 1), ("hardware__extends", "no_such_chip"),
])
def test_wrong_settings_are_structured_errors(base, path, value):
    for tool in ("vlsr_design", "vlsr_roofline"):
        answer = checked(getattr(mcp_server, tool)(edited(base, **{path: value})), limit=2000)
        assert answer["ok"] is False or answer["status"] == "infeasible", answer
        assert "in {'" not in json.dumps(answer), "an error repeats the whole configuration"


def test_missing_sections_are_structured_errors():
    for text in ("workload: {model: qwen3_8b}\n", "hardware: {extends: fabric_hbm}\n",
                 "hardware: {extends: fabric_hbm}\nworkload: [1, 2]\n", "hardware: 3\nworkload: {model: qwen3_8b}\n"):
        for tool in ("vlsr_design", "vlsr_roofline"):
            message = checked(getattr(mcp_server, tool)(text), limit=1500)["error"]["message"]
            assert "--" not in message, message         # no command-line flags: the caller has tools


@pytest.mark.parametrize("text, category, says", [
    (edited(FABRIC, workload__batch=10**12), "memory", "Out of memory"),
    (edited(CHIP, workload__batch=10**9), "memory", "Out of memory"),
    (edited(FABRIC, hardware__extends="fabric_sram_mesh", workload__parallelism={"tp": 1}), "memory", "Out of memory"),
    (edited(FABRIC, workload__parallelism={"tp": 3}), "topology", "does not divide the model's 32 attention heads"),
    (edited(FABRIC, workload__parallelism={"tp": 512}), "topology", "Needs 512 chips, but the hardware has 4"),
    (edited(B200, workload__precision=dict.fromkeys(ui_engine.PRECISION_ROLES, "nvfp4"),
            hardware__extends="nvidia_a100_sxm4_80gb"), "precision", "FP4"),
    (edited(FABRIC, hardware__logic={"array_count": 10000}), "geometry", "mm² available"),
    (edited(FABRIC, hardware__thermal={"max_w_per_mm2": 0.0001}), "thermal", "thermal budget"),
])
def test_an_infeasible_design_says_which_limit_it_hit(text, category, says):
    answer = checked(mcp_server.vlsr_design(text), limit=8000)
    assert answer["ok"] is True and answer["feasible"] is False and answer["status"] == "infeasible"
    assert answer["infeasible_category"] == category and says in answer["infeasible_reason"]
    assert len(answer["infeasible_reason"]) <= 200 and answer["infeasibility_reasons"]


def test_a_preset_without_the_needed_figure_answers_with_a_range():
    """An unpublished rate used to make the answer unavailable. It is priced at the slow end now, and the answer names it."""
    text = edited(B200, hardware__extends="google_tpu_v5e")
    answer = checked(mcp_server.vlsr_design(text))
    assert answer["ok"] is True and answer["feasible"] is True and answer["tokens_per_s"] > 0
    assert any("random_access_efficiency is not published: priced at" in line for line in answer["warnings"])
    assert checked(mcp_server.vlsr_roofline(text))["ok"] is True


# ---- paths and optional tools ----

def test_errors_name_no_local_directory(tmp_path):
    odd = tmp_path / "a folder with spaces"
    odd.mkdir()
    for answer in (mcp_server.vlsr_design(edited(FABRIC, workload__model=str(odd / "config.json"))),
                   mcp_server.vlsr_design(edited(FABRIC, workload__model="missing.json"), config_dir=str(odd)),
                   mcp_server.vlsr_design(FABRIC, config_dir=str(odd / "nowhere")),
                   mcp_server.vlsr_design(FABRIC, config_dir="\0"), mcp_server.vlsr_design(FABRIC, config_dir="x" * 5000),
                   mcp_server.vlsr_validate_and_inspect(edited(FABRIC, hardware__extends=str(odd / "mine.yaml"))),
                   mcp_server.vlsr_design(edited(CHIP, workload__model="missing.json"), config_dir=str(odd))):
        message = checked(answer, limit=2000)["error"]["message"]
        assert str(tmp_path) not in message
    # A bundled model is named by its id, not by the file it is read from.
    assert "'llama3_2_1b'" in checked(mcp_server.vlsr_design(edited(FABRIC, workload__context=10**9)))["error"]["message"]


def test_a_known_directory_is_removed_from_any_text(monkeypatch):
    monkeypatch.setattr(mcp_server, "_evaluate", lambda data, root: {
        "kind": "design", "results": {"feasible": True, "warnings": [f"read {ROOT}/data/x.json", f"cache {Path.home()}/.y"]}})
    assert checked(mcp_server.vlsr_design(FABRIC))["warnings"] == ["read data/x.json", "cache ~/.y"]


def test_missing_optional_tools_say_what_to_do_instead(monkeypatch):
    from vlsr.mappers import accelforge

    monkeypatch.setenv("VLSR_HOTSPOT", "/nonexistent/hotspot")
    answer = checked(mcp_server.vlsr_design(FABRIC, thermal_mode="hotspot"))
    assert answer["error"]["type"] == "MissingTool" and "thermal_mode 'fast'" in answer["error"]["message"]
    if not accelforge.accelforge_available():
        answer = checked(mcp_server.vlsr_design(FABRIC + "options: {mapper: accelforge}\n"))
        assert answer["error"]["type"] == "MissingTool" and "options.mapper: analytic" in answer["error"]["message"]


@pytest.mark.parametrize("error, kind", [
    (urllib.error.HTTPError("https://huggingface.co/x", 404, "Not Found", {}, None), "ModelNotFound"),
    (urllib.error.HTTPError("https://huggingface.co/x", 401, "Unauthorized", {}, None), "ModelNotFound"),
    (urllib.error.URLError("no route to host"), "HubUnavailable"), (TimeoutError(), "HubUnavailable"),
])
def test_hub_failures_name_the_model(monkeypatch, error, kind):
    import vlsr.design

    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(vlsr.design, "evaluate_config", fail)
    text = edited(FABRIC, workload__model="some-org/some-model", workload__parallelism={"tp": 1})
    for tool in ("vlsr_design", "vlsr_roofline"):
        answer = checked(getattr(mcp_server, tool)(text))
        assert answer["error"]["type"] == kind and "some-org/some-model" in answer["error"]["message"]


@pytest.mark.parametrize("error", [RuntimeError("boom"), MemoryError(), RecursionError(), KeyError("hbm"), SystemExit(3),
                                   AssertionError(), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")])
def test_no_exception_escapes_a_tool(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(mcp_server, "_evaluate", fail)
    assert checked(mcp_server.vlsr_design(FABRIC))["ok"] is False
    monkeypatch.undo()
    assert mcp_server.vlsr_show_preset("fabric_hbm")["ok"] is True      # and the lock was released


def test_an_oversized_answer_becomes_an_error(monkeypatch):
    monkeypatch.setattr(mcp_server, "_evaluate", lambda data, root: {
        "kind": "design", "results": {"feasible": True, "metric_coverage": {"x": "y" * 2 * mcp_server.MAX_ANSWER_BYTES}}})
    assert checked(mcp_server.vlsr_design(FABRIC), limit=1000)["error"]["type"] == "AnswerTooLarge"


# ---- valid answers: size, content and parity ----

def shown_by_workbench(text):
    config = ui_engine.evaluation_config(ui_engine.resolve(ui_engine.parse_config(text))[0], hosted=False, local_dir=None)
    from vlsr import backends

    before = backends.DEFAULT_THERMAL_MODEL
    try:
        return ui_engine.run_point(config, "fast", str(ui_engine.repo_root())), config
    finally:
        backends.DEFAULT_THERMAL_MODEL = before


@pytest.mark.parametrize("text", [CHIP, FABRIC], ids=["chip", "fabric"])
def test_design_matches_the_workbench(text):
    answer = ask("vlsr_design", text)
    summary, config = shown_by_workbench(text)
    assert answer["status"] == "feasible" and len(json.dumps(answer)) < 6000
    for key in ("tokens_per_s", "j_per_token", "step_time_s", "power_w", "system_power_w"):
        assert answer[key] == pytest.approx(summary[key], rel=1e-6), key
    chain = ui_engine.binding_chain(summary, config)
    assert [row["label"] for row in answer["bottlenecks"]] == [row["label"] for row in chain[:4]]
    assert answer["bottlenecks"][0]["share_pct"] == pytest.approx(chain[0]["share_pct"], abs=0.02)
    # Folding the small components keeps the totals.
    for key in ("time_by_component", "energy_by_component"):
        assert len(answer[key]) <= 15
        assert sum(answer[key].values()) == pytest.approx(sum(v for v in summary[key].values() if v), rel=1e-5)


def test_design_matches_the_command_line(tmp_path):
    from vlsr.cli import main

    config = edited(FABRIC, workload__model=str(ui_engine.model_path("llama3_2_1b")), hardware__thermal={"model": "w_per_mm2"})
    (tmp_path / "design.yaml").write_text(config)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        assert main(["design", str(tmp_path / "design.yaml"), "--json"]) == 0
    results = json.loads(out.getvalue())["results"]
    answer = ask("vlsr_design", FABRIC)
    for key in ("tokens_per_s", "j_per_token", "step_time_s", "power_w"):
        assert answer[key] == pytest.approx(results[key], rel=1e-6), key


def test_a_preset_named_without_extends_gets_the_same_answer():
    short = edited(FABRIC, hardware="fabric_hbm")
    assert mcp_server._apply_thermal_mode(yaml.safe_load(short), "fast")["applied"] is True
    assert ask("vlsr_design", short)["tokens_per_s"] == ask("vlsr_design", FABRIC)["tokens_per_s"]


@pytest.mark.parametrize("preset", ["fabric_hbm", "fabric_wafer_sram", "nvidia_b200", "amd_mi300x", "chip:nw45_vlsr"])
def test_inspection_is_brief_unless_asked(preset):
    text = f"hardware: {{extends: '{preset}'}}\nworkload: {{model: llama3_2_1b}}\n"
    brief = checked(mcp_server.vlsr_validate_and_inspect(text), limit=16_000)
    detail = checked(mcp_server.vlsr_validate_and_inspect(text, detail=True))
    assert brief["valid"] is True and brief["compute"] and brief["memory"]
    assert len(json.dumps(detail)) > 1.5 * len(json.dumps(brief))
    rows = brief["memory"] if isinstance(brief["memory"], list) else list(brief["memory"].values())
    full = detail["memory"] if isinstance(detail["memory"], list) else list(detail["memory"].values())
    for row, whole in zip(rows, full, strict=True):
        assert row["capacity_bytes"] == whole["capacity_bytes"] and "source" not in row


def test_compare_reports_the_candidate_over_the_baseline():
    candidate = edited(CHIP, workload__batch=8)
    answer = ask("vlsr_compare", CHIP, candidate)
    a, b = ask("vlsr_design", CHIP), ask("vlsr_design", candidate)
    assert answer["candidate_over_baseline"]["tokens_per_s"] == pytest.approx(b["tokens_per_s"] / a["tokens_per_s"], rel=1e-6)
    assert answer["candidate_over_baseline"]["j_per_token"] == pytest.approx(b["j_per_token"] / a["j_per_token"], rel=1e-6)
    assert answer["changes"] == ["- workload.batch: 1", "+ workload.batch: 8"]
    assert answer["baseline"]["bottleneck"]["label"] == a["bottlenecks"][0]["label"] and len(json.dumps(answer)) < 3000


def test_compare_answers_for_the_side_that_runs():
    answer = ask("vlsr_compare", CHIP, edited(FABRIC, workload__parallelism={"tp": 3}))
    assert answer["ok"] is True and answer["baseline"]["feasible"] is True
    assert answer["candidate"]["infeasible_category"] == "topology" and answer["candidate_over_baseline"] == {}
    answer = ask("vlsr_compare", edited(CHIP, workload__batch=-1), CHIP)
    assert answer["ok"] is True and answer["baseline"]["ok"] is False and answer["candidate_over_baseline"] == {}
    bad = edited(CHIP, workload__batch=-1)
    assert ask("vlsr_compare", bad, bad)["error"]["type"] == "BothFailed"


def test_sweep_answers_every_value_in_order():
    values = [4, 1, 4, 10**9, -1, "x", None, {"a": 1}]
    answer = ask("vlsr_sweep", CHIP, "workload.batch", values)
    points = answer["points"]
    assert [point["value"] for point in points] == values
    assert [point.get("status") for point in points[:4]] == ["feasible", "feasible", "feasible", "infeasible"]
    assert points[3]["infeasible_category"] == "memory" and all(point["ok"] is False for point in points[4:])
    assert points[0] == points[2]
    assert points[1]["tokens_per_s"] == ask("vlsr_design", CHIP)["tokens_per_s"]
    assert "time_by_component" not in points[0] and points[0]["bottleneck"]["label"]


def test_sweep_varies_a_setting_the_design_left_to_its_default():
    text = "hardware: {extends: fabric_hbm}\nworkload: {model: llama3_2_1b, context: 512}\n"
    points = ask("vlsr_sweep", text, "workload.parallelism.tp", [4, 3])["points"]
    assert points[0]["tokens_per_s"] == ask("vlsr_design", FABRIC)["tokens_per_s"]
    assert points[1]["infeasible_category"] == "topology"


@pytest.mark.parametrize("param, values", [
    ("workload.batch", []), ("workload.batch", None), ("workload.batch", 5), ("workload.batch", list(range(33))),
    ("workload.beam", [1]), ("", [1]), ("..", [1]), (None, [1]), ("a." * 5000, [1]), ("workload.model.x", [1]),
    ("workload.model", ["x" * 100_000]),
])
def test_impossible_sweeps_are_refused_before_evaluating(monkeypatch, param, values):
    monkeypatch.setattr(mcp_server, "_evaluate", lambda *a: pytest.fail("evaluated a rejected sweep"))
    assert checked(mcp_server.vlsr_sweep(FABRIC, param, values), limit=1000)["ok"] is False


def test_a_full_sweep_stays_readable(monkeypatch):
    big = {"kind": "design", "results": {
        "feasible": True, "tokens_per_s": 1 / 3, "step_time_s": 1.0, "warnings": ["w" * 5000] * 50,
        "time_by_component": {f"clock crossing {i}": 0.1 for i in range(200)}}}
    monkeypatch.setattr(mcp_server, "_evaluate", lambda data, root: big)
    answer = checked(mcp_server.vlsr_sweep(FABRIC, "workload.batch", list(range(1, 33))), limit=12_000)
    assert len(answer["points"]) == 32
    checked(mcp_server.vlsr_design(FABRIC), limit=8000)


def test_roofline_reports_the_evaluated_step():
    answer = ask("vlsr_roofline", CHIP)
    design = ask("vlsr_design", CHIP)
    assert answer["status"] == "evaluated" and answer["chips"] == 1 and len(json.dumps(answer)) < 8000
    assert answer["summary"]["step_time_s"] == pytest.approx(design["step_time_s"], rel=1e-6)
    assert answer["summary"]["j_per_token"] == pytest.approx(design["j_per_token"], rel=1e-6)
    assert answer["model"] == "llama3_2_1b" and answer["hardware"] == "chip:nw45_vlsr"
    assert answer["compute"] and answer["boundaries"]
    for row in [*answer["boundaries"], *answer["compute"]]:
        if row.get("time_floor_s") and row.get("actual_time_s"):
            assert row["time_floor_s"] <= row["actual_time_s"] * 1.001, row


def test_roofline_scales_to_a_rack():
    from vlsr.roofline import roofline_report

    answer = ask("vlsr_roofline", B200, chips=8)
    assert answer["chips"] == 8 and 0 < answer["rack"]["scaling_efficiency"] <= 1 and answer["rack"]["rack_power_w"] > 0
    assert any(row["level"] in ("scale_up", "chip_to_chip") for row in answer["boundaries"])
    config = {**yaml.safe_load(B200)}
    config["hardware"]["thermal"] = {"model": "w_per_mm2"}
    report = roofline_report(str(ui_engine.model_path("llama3_2_1b")), config, batch=1, context=512, chips=8)
    assert answer["summary"]["tokens_per_s"] == pytest.approx(report["summary"]["tokens_per_s"], rel=1e-6)


@pytest.mark.parametrize("kwargs", [{"chips": 0}, {"chips": -8}, {"chips": 10**12}, {"chips": "8"}, {"chips": True},
                                    {"topology": "nope"}, {"strategy": "all"}, {"algorithm": None}, {"thermal_mode": "x"}])
def test_roofline_refuses_wrong_choices(monkeypatch, kwargs):
    import vlsr.roofline

    monkeypatch.setattr(vlsr.roofline, "roofline_report", lambda *a, **k: pytest.fail("evaluated"))
    assert checked(mcp_server.vlsr_roofline(B200, **kwargs), limit=1000)["ok"] is False


def test_relative_files_start_from_config_dir(tmp_path):
    (tmp_path / "mine.json").write_text(ui_engine.model_path("llama3_2_1b").read_text())
    (tmp_path / "chip.yaml").write_text("extends: nvidia_b200\n")
    text = edited(B200, workload__model="mine.json", hardware__extends="chip.yaml")
    assert ask("vlsr_design", text, config_dir=str(tmp_path))["tokens_per_s"] == ask("vlsr_design", B200)["tokens_per_s"]
    answer = ask("vlsr_roofline", text, config_dir=str(tmp_path))
    assert answer["ok"] is True, answer
    assert answer["summary"]["tokens_per_s"] == pytest.approx(ask("vlsr_design", B200)["tokens_per_s"], rel=1e-6)


def test_floorplans_are_svg_of_a_bounded_size():
    svg = ask("vlsr_floorplan_svg", CHIP)["svg"]
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    folder = ROOT / "examples" / "design"
    answer = ask("vlsr_floorplan_svg", (folder / "hbm_floorplan_decode.yaml").read_text(), config_dir=str(folder))
    assert "<svg" in answer["svg"] and answer["bytes"] == len(answer["svg"].encode())


# ---- the browser bridge ----

@pytest.mark.parametrize("kwargs", [
    {"mode": "x" * 10_000}, {"mode": None}, {"chips": ["b200"]}, {"chips": ["nvidia_b200", 3]}, {"model": "gpt"},
    {"phase": "train"}, {"context": -1}, {"context": "4k"}, {"mode": "inspect", "config_yaml": "a: ["},
    {"mode": "inspect", "config_yaml": BOMB}, {"custom_chip_yaml": "a: 1"}, {"custom_chip_name": "Mine"},
    {"mode": "inspect", "sweep_param": "workload.batch"}, {"mode": "inspect", "sweep_values": [1]},
])
def test_the_workbench_is_never_sent_nonsense(monkeypatch, kwargs):
    monkeypatch.setattr(mcp_server, "_push_to_ui", lambda payload: pytest.fail("sent"))
    assert checked(mcp_server.vlsr_show_in_ui(**kwargs), limit=2500)["ok"] is False


def test_showing_without_a_workbench_says_so():
    answer = ask("vlsr_show_in_ui", mode="compare", chips=["nvidia_b200", "chip:nw45_vlsr"], model="qwen3_8b")
    assert answer["ok"] is True and answer["ui_sync"] == {"synced": False} and "vlsr ui" in answer["note"]


# ---- concurrency and the server process ----

def test_concurrent_calls_do_not_disturb_each_other():
    expected = {name: ask("vlsr_design", text) for name, text in (("chip", CHIP), ("fabric", FABRIC))}
    out = io.StringIO()
    with contextlib.redirect_stdout(out), ThreadPoolExecutor(8) as pool:
        designs = [(name, pool.submit(mcp_server.vlsr_design, text))
                   for name, text in (("chip", CHIP), ("fabric", FABRIC), ("chip", CHIP))]
        others = [pool.submit(mcp_server.vlsr_show_preset, "fabric_hbm") for _ in range(8)]
        broken = [pool.submit(mcp_server.vlsr_design, "a: [") for _ in range(8)]
        for name, future in designs:
            assert json.loads(json.dumps(future.result())) == expected[name]
        assert all(future.result()["ok"] for future in others)
        assert not any(future.result()["ok"] for future in broken)
    assert out.getvalue() == ""


class Server:
    """``vlsr mcp`` as a client starts it: its own process, in an empty directory, with an empty home."""

    def __init__(self, cwd: Path, home: Path):
        env = {**os.environ, "HOME": str(home), "VLSR_UI_URL": NO_UI, "PYTHONPATH": str(ROOT)}
        self.process = subprocess.Popen([sys.executable, "-m", "vlsr.cli", "mcp"], cwd=cwd, env=env, text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lines, self.replies, self.arrived = [], {}, threading.Condition()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            with self.arrived:
                self.lines.append(line)
                with contextlib.suppress(ValueError):
                    self.replies[json.loads(line).get("id")] = json.loads(line)
                self.arrived.notify_all()

    def send(self, message):
        self.process.stdin.write((message if isinstance(message, str) else json.dumps(message)) + "\n")
        self.process.stdin.flush()

    def call(self, number, tool, **arguments):
        self.send({"jsonrpc": "2.0", "id": number, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})

    def reply(self, number, timeout=120):
        with self.arrived:
            assert self.arrived.wait_for(lambda: number in self.replies, timeout), f"no reply to {number}"
            return self.replies[number]


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="needs the mcp extra")
def test_the_stdio_server_survives_a_careless_client(tmp_path):
    cwd, home = tmp_path / "cwd", tmp_path / "home"
    cwd.mkdir(), home.mkdir()
    server = Server(cwd, home)
    try:
        server.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}})
        assert server.reply(1)["result"]["instructions"] == mcp_server.INSTRUCTIONS
        server.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        server.call(2, "vlsr_design", config_yaml=CHIP)
        server.send({"jsonrpc": "2.0", "id": 3, "method": "ping"})
        server.reply(3)
        assert 2 not in server.replies, "the server answers nothing else while it evaluates"
        server.send("this is not JSON")
        server.send('{"jsonrpc": "2.0", "id": 4}')
        server.call(5, "no_such_tool")
        server.call(6, "vlsr_design")
        server.call(7, "vlsr_roofline", config_yaml=CHIP, chips="many")
        server.call(8, "vlsr_design", config_yaml=BOMB)
        server.call(9, "vlsr_show_preset", name="fabric_hbm")
        for number in (5, 6, 7):
            reply = server.reply(number)
            assert "error" in reply or reply["result"]["isError"] is True

        def content(number):
            result = server.reply(number)["result"]
            return result.get("structuredContent") or json.loads(result["content"][0]["text"])
        assert content(2)["status"] == "feasible" and content(2)["tokens_per_s"] == ask("vlsr_design", CHIP)["tokens_per_s"]
        assert content(8)["ok"] is False and content(9)["ok"] is True
        assert server.process.poll() is None
    finally:
        server.process.stdin.close()
        code = server.process.wait(timeout=30)
        server.reader.join(timeout=5)
    assert code == 0
    for line in server.lines:
        assert json.loads(line)["jsonrpc"] == "2.0"         # nothing but the protocol on stdout
        assert str(ROOT) not in line and str(tmp_path) not in line
    assert list(cwd.iterdir()) == []

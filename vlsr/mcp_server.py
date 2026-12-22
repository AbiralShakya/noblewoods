"""Model Context Protocol server for VLSR over stdio (``vlsr mcp``).

Nine deterministic tools, each returning a JSON object:

* ``vlsr_list_presets()``: hardware presets, reference chips and bundled models by name, and which can be evaluated.
* ``vlsr_show_preset(name, full)``: the YAML of one preset or reference chip.
* ``vlsr_validate_and_inspect(config_yaml, detail)``: validate a configuration and report derived quantities.
* ``vlsr_design(config_yaml, thermal_mode)``: evaluate a system and workload.
* ``vlsr_compare(baseline_yaml, candidate_yaml, thermal_mode)``: evaluate two designs and report B against A.
* ``vlsr_sweep(config_yaml, param, values)``: evaluate one configuration over values of one setting.
* ``vlsr_roofline(config_yaml, chips, topology)``: itemize one step by every boundary data crosses, up to the rack.
* ``vlsr_floorplan_svg(config_yaml)``: draw the configuration's floorplan as SVG.
* ``vlsr_show_in_ui(...)``: point an open browser workbench at a design or comparison.

Every tool answers ``{"ok": true, ...}`` or ``{"ok": false, "error": {"type", "message"}}``; bad YAML,
invalid configurations and evaluator errors come back as structured errors, never as a crash. An
infeasible design is a successful evaluation with ``"feasible": false``, its reasons, and an ``infeasible_category``.

Answers are sized for a model's context (``MAX_ANSWER_BYTES``), name no local directory, and nothing is written to the
working directory. The tool functions are plain Python and are usable without the ``mcp`` package; only :func:`main`
and :func:`build_server` need it (``pip install "vlsr[mcp]"``).
"""

from __future__ import annotations

import contextlib
import copy
import functools
import math
import re
import sys
import tempfile
import threading
import json as _json
import os as _os
import time as _time
import urllib.error as _urllib_error
import urllib.request as _urllib_request
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, Iterator, List, Mapping, Optional

THERMAL_MODES = ("fast", "hotspot", "as_configured")
TOPOLOGIES = ("nvl72", "dgx_h100_nvswitch", "nv4_a100")
STRATEGIES = ("tp", "ep", "pp", "dp")
ALGORITHMS = ("ring", "tree", "in_switch")
MAX_SWEEP_POINTS = 32
MAX_CONFIG_BYTES = 256 * 1024       # several times the largest packaged preset
MAX_ANSWER_BYTES = 120_000          # the most any tool answers with; the default answers are far smaller
MAX_PRESET_BYTES = 16_000           # a longer preset is shown without its sourcing notes unless asked for in full
MAX_ROOFLINE_CHIPS = 100_000
INSTALL_HINT = 'the MCP server needs the mcp extra: pip install "vlsr[mcp]"'

# MCP → browser-UI bridge (best-effort, never fails a tool call)

_ui_url_cache: Dict[str, Any] = {"url": None, "ts": 0.0}


def _discover_ui_url() -> Optional[str]:
    env = _os.environ.get("VLSR_UI_URL")
    if env:
        return env.rstrip("/")
    try:
        disco = Path.home() / ".vlsr" / "ui_server.json"
        if disco.is_file():
            info = _json.loads(disco.read_text(encoding="utf-8"))
            url = info.get("url", "").rstrip("/")
            if url:
                return url
    except Exception:
        pass
    for port in (8042, 8000):
        candidate = f"http://127.0.0.1:{port}"
        try:
            req = _urllib_request.Request(f"{candidate}/api/ui/status", method="GET")
            with _urllib_request.urlopen(req, timeout=0.5) as resp:
                if resp.status == 200:
                    return candidate
        except Exception:
            continue
    return None


def _push_to_ui(payload: Dict[str, Any]) -> Dict[str, Any]:
    now = _time.monotonic()
    url = _ui_url_cache.get("url")
    if not url or now - _ui_url_cache.get("ts", 0) > 30:
        url = _discover_ui_url()
        _ui_url_cache["url"] = url
        _ui_url_cache["ts"] = now
    if not url:
        return {"synced": False}
    try:
        body = _json.dumps(payload).encode("utf-8")
        req = _urllib_request.Request(f"{url}/api/ui/command", data=body, method="POST",
                                      headers={"Content-Type": "application/json"})
        with _urllib_request.urlopen(req, timeout=0.5) as resp:
            result = _json.loads(resp.read())
        return {"synced": True, "url": url, "subscribers": result.get("subscribers", 0)}
    except Exception:
        _ui_url_cache["url"] = None
        _ui_url_cache["ts"] = 0
        return {"synced": False}


# The evaluator keeps module-level state (caches, the last prefetch plan), so tool calls run one at a time.
_LOCK = threading.Lock()

_SUMMARY_KEYS = (
    "feasible", "tokens_per_s", "tokens_per_j", "j_per_token", "step_time_s", "power_w", "power_on_die_w",
    "power_density_w_mm2", "throttle_factor", "effective_clock_ghz", "thermal_checked", "phase", "batch",
    "seq_len", "chips", "infeasibility_reasons", "clock_limited_by", "time_by_component", "energy_by_component",
    "warnings", "metric_coverage",
)
_INSPECT_KEYS = ("compute", "memory", "links", "cost_proxy", "cost_missing", "cost_unpublished")


# JSON

class ToolError(ValueError):
    """An error a tool words itself, with the ``type`` the caller sees."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _json_safe(value: Any) -> Any:
    """A JSON-serializable copy: non-finite numbers become null, other objects their text."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):        # numpy scalars
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def _local_roots() -> List[tuple]:
    """(directory, what to write instead) for the directories an answer must not name, longest first."""
    from vlsr.ui_engine import MODEL_IDS, model_path, repo_root

    roots = {str(model_path(model)): model for model in MODEL_IDS}      # an evaluator names a bundled model by its file
    roots.update({str(Path(__file__).resolve().parents[1]): "", str(repo_root()): "", tempfile.gettempdir(): "<tmp>"})
    for find, shown in ((Path.cwd, ""), (Path.home, "~")):
        with contextlib.suppress(OSError, RuntimeError):
            roots.setdefault(str(find()), shown)
    roots.update({str(Path(root).resolve()): shown for root, shown in list(roots.items())})
    return sorted(((r, shown) for r, shown in roots.items() if len(r) > 1), key=lambda row: -len(row[0]))


def _portable(value: Any, roots: List[tuple]) -> Any:
    """The answer with local directories taken out of its text. What the caller sent (``value``) is echoed as it was."""
    if isinstance(value, str):
        for root, shown in roots:
            if root in value:
                value = value.replace(root + "/", f"{shown}/" if shown else "").replace(root, shown or ".")
        return value
    if isinstance(value, dict):
        return {key: item if key == "value" else _portable(item, roots) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item, roots) for item in value]
    return value


def _rounded(value: Any) -> Any:
    """Eight significant digits: more than the model's accuracy, about half the characters of a double."""
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.8g}")
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value


def _short(text: Any, limit: int = 300) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


# The evaluator words some refusals for the command line; a tool caller has tools and YAML settings instead.
_TOOL_WORDING = tuple((re.compile(pattern), text) for pattern, text in (
    (r"--floorplan-svg needs a supplied hardware\.floorplan",
     "this configuration has no hardware.floorplan to draw; give one, or draw a reference chip (chip:<name>)"),
    (r"Use --inspect to check", "Use vlsr_validate_and_inspect to check"),
    (r"opt out explicitly with --mapper analytic", "set options.mapper: analytic"),
    (r"^fabric fields missing", "configuration fields missing"),
))
_HOTSPOT_MISSING = ("HotSpot, the junction-temperature solver, is not installed. Use thermal_mode 'fast' for the "
                    "power-density screen, or install HotSpot (third_party/hotspot/install.sh in the source tree, or the "
                    "vlsr:full Docker image) and set VLSR_HOTSPOT")


def _error(error: BaseException | str, kind: Optional[str] = None) -> Dict[str, Any]:
    from vlsr.ui_engine import plain_error

    if isinstance(error, BaseException):
        kind = kind or getattr(error, "kind", None) or type(error).__name__
        error = error if str(error) else kind
    message = str(error)
    if "HotSpot binary not found" in message:
        return {"ok": False, "error": {"type": "MissingTool", "message": _HOTSPOT_MISSING}}
    if "its backend is not available here" in message:
        kind = "MissingTool"
    # Known directories first: the general pattern stops at a space, which a directory name can contain.
    shown = plain_error(KeyError(*error.args)) if type(error) is KeyError else plain_error(_portable(message, _local_roots()))
    for pattern, text in _TOOL_WORDING:
        shown = pattern.sub(text, shown)
    if unknown := re.search(r"unknown hardware reference '([^']*)'", shown):
        shown += _similar(unknown[1], _presets()) + ". vlsr_list_presets names them all"
    if unknown := re.search(r"workload\.model: model file '([^']*)' does not exist", shown):
        from vlsr.ui_engine import MODEL_IDS

        shown += _similar(unknown[1], MODEL_IDS) + (". Give a bundled model id (vlsr_list_presets), a Hugging Face id "
                                                    "(organization/name) or a config.json path")
    return {"ok": False, "error": {"type": kind or "error", "message": _short(shown, 1500)}}


def _similar(name: str, known) -> str:
    import difflib

    names = list(known)
    close = [n for n in names if name and name.lower() in n.lower()] or \
        difflib.get_close_matches(name.lower()[:80], names, 5, 0.5)
    return f"; similar: {', '.join(close[:8])}" if close else ""


def _guarded(fn: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    """Run a tool with stdout kept off the protocol stream and every exception returned as data."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _LOCK, contextlib.redirect_stdout(sys.stderr):
            try:
                answer = _portable(_json_safe(fn(*args, **kwargs)), _local_roots())
                size = len(_json.dumps(answer, ensure_ascii=False).encode("utf-8", "replace"))
                if size > MAX_ANSWER_BYTES:
                    return _error(f"the answer is {size:,} bytes, above the limit of {MAX_ANSWER_BYTES:,}; ask about a "
                                  "smaller design, fewer values, or without the full or detail option", "AnswerTooLarge")
                return answer
            except SystemExit as error:     # argparse-style exits from inner helpers
                return _error(f"stopped: {error}", "SystemExit")
            except RecursionError:
                return _error("the input is nested too deeply", "ValueError")
            except Exception as error:      # noqa: BLE001 (a tool never crashes the server)
                return _json_safe(_error(error))
    return wrapper


# Inputs

def _parse_config(config_yaml: str) -> Dict[str, Any]:
    """Parse configuration text exactly as the design command reads a file (duplicate keys refused)."""
    import yaml

    from vlsr.design import _DesignLoader, _check_finite_numbers
    from vlsr.ui_engine import ConfigError, _check_yaml_nodes

    if not isinstance(config_yaml, str) or not config_yaml.strip():
        raise ValueError("config_yaml is empty; give a system and workload configuration as YAML text")
    if (size := len(config_yaml.encode("utf-8", "replace"))) > MAX_CONFIG_BYTES:
        raise ValueError(f"the configuration is {size:,} bytes; at most {MAX_CONFIG_BYTES:,} are read. Name a preset "
                         "with hardware.extends and state only what differs")
    loader = None
    try:
        loader = _DesignLoader(config_yaml)
        node = loader.get_single_node()
        if node is not None:
            _check_yaml_nodes(node)         # before building it: a few aliases can expand to gigabytes
        data = None if node is None else loader.construct_document(node)
    except ConfigError as exc:
        raise ValueError(str(exc)) from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"line {mark.line + 1}, column {mark.column + 1}: " if mark is not None else ""
        raise ValueError(f"invalid YAML: {where}{getattr(exc, 'problem', None) or exc}") from None
    finally:
        if loader is not None:
            loader.dispose()
    if not isinstance(data, dict):
        raise ValueError("expected a mapping at the top level of the configuration")
    _check_finite_numbers(data, "configuration")
    return data


def _config_dir(config_dir: Optional[str]) -> Path:
    try:
        root = Path(config_dir).expanduser() if config_dir else Path.cwd()
        if not root.is_dir():
            raise ValueError("config_dir is not a directory on this machine")
        return root.resolve()
    except (OSError, RuntimeError, TypeError) as error:      # a name too long, a null byte, no such user
        raise ValueError("config_dir is not a directory on this machine") from error


def _checked(name: str, value: Any, allowed: tuple) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}; got {_short(repr(value), 80)}")


def _hardware_mapping(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if isinstance(data.get("hardware"), dict):
        return data["hardware"]
    if "format" in data or "extends" in data or "compute" in data:
        return data
    return None


def _apply_thermal_mode(data: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Set the thermal model the run uses; returns what was applied, for the answer."""
    _checked("thermal_mode", mode, THERMAL_MODES)
    if mode == "as_configured":
        return {"mode": mode, "applied": False}
    if _is_chip(data):      # its spec carries the thermal model (see _compiled_chip)
        from vlsr.ui_engine import FAST_CHIP_THERMAL

        return {"mode": mode, "applied": True, **(
            {"model": "fixed_junction", "junction_c": FAST_CHIP_THERMAL["junction_c"]} if mode == "fast" else
            {"model": "as the chip spec states (HotSpot)"})}
    if isinstance(data.get("hardware"), str) and data["hardware"] in _presets():
        data["hardware"] = {"extends": data["hardware"]}
    hardware = _hardware_mapping(data)
    if hardware is None:
        return {"mode": mode, "applied": False,
                "reason": "the configuration names its hardware by reference or uses pools; thermal model unchanged"}
    thermal = hardware.get("thermal")
    if thermal is None:
        thermal = hardware["thermal"] = {}
    if not isinstance(thermal, dict):
        raise ValueError("hardware.thermal must be a mapping")
    stated = thermal.get("model")
    thermal["model"] = "w_per_mm2" if mode == "fast" else "hotspot"
    return {"mode": mode, "applied": True, "model": thermal["model"], "configured_model": stated}


def _set_path(data: Dict[str, Any], path: str, value: Any) -> None:
    """Set a dotted path that already exists. List items are addressed by index or by their ``name``."""
    parts = [part for part in str(path).split(".")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"param {path!r} must be a dotted path such as workload.batch")
    current: Any = data
    for depth, part in enumerate(parts):
        last = depth == len(parts) - 1
        where = ".".join(parts[:depth + 1])
        if isinstance(current, list):
            if part.lstrip("-").isdigit():
                index = int(part)
                if not -len(current) <= index < len(current):
                    raise ValueError(f"{where}: index out of range (list has {len(current)} items)")
            else:
                named = [i for i, item in enumerate(current) if isinstance(item, dict) and item.get("name") == part]
                if not named:
                    names = ", ".join(str(item.get("name")) for item in current if isinstance(item, dict))
                    raise ValueError(f"{where}: no item named {part!r} (items: {names or 'unnamed'})")
                index = named[0]
            if last:
                current[index] = value
                return
            current = current[index]
        elif isinstance(current, dict):
            if part not in current:
                keys = ", ".join(map(str, current)) or "none"
                raise ValueError(f"{where}: not in the configuration (keys here: {keys})")
            if last:
                current[part] = value
                return
            current = current[part]
        else:
            raise ValueError(f"{where}: cannot descend into a {type(current).__name__}")


def _set_setting(data: Dict[str, Any], path: str, value: Any) -> None:
    """:func:`_set_path`, which also states a common workload setting the configuration left to its default."""
    from vlsr.ui_engine import get_path, set_path

    parent = path.rpartition(".")[0]
    if (path in _OPTIONAL_SETTINGS and value is not None and get_path(data, path) is None
            and isinstance(data.get("workload"), dict) and isinstance(get_path(data, parent, {}), dict)):
        set_path(data, path, value)
    else:
        _set_path(data, path, value)


_OPTIONAL_SETTINGS = ("workload.phase", "workload.batch", "workload.context", "workload.parallelism.tp",
                      "workload.parallelism.pp", *(f"workload.precision.{role}" for role in
                                                   ("weights", "activations", "kv_cache", "compute")))


# Workbench ids: the browser UI names bundled models (``qwen3_8b``) and reference chips (``chip:nw45_final``) by id.

def _is_chip(data: Mapping[str, Any]) -> bool:
    from vlsr.ui_engine import is_chip

    return is_chip(data)


def _with_model_path(data: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """The configuration with a bundled model id replaced by its path. A file of that name under ``root`` wins."""
    from vlsr.ui_engine import MODEL_IDS, model_path

    workload = data.get("workload")
    model = workload.get("model") if isinstance(workload, dict) else None
    if isinstance(model, str) and model in MODEL_IDS and not (root / model).exists():
        return {**data, "workload": {**workload, "model": str(model_path(model))}}
    return data


def _with_chip_defaults(data: Dict[str, Any]) -> Dict[str, Any]:
    """A reference-chip configuration with the UI's workload defaults filled in; other configurations unchanged."""
    if not _is_chip(data):
        return data
    from vlsr.ui_engine import DEFAULT_WORKLOAD, resolve

    workload = data.get("workload")
    if not isinstance(workload, dict) or not isinstance(workload.get("model"), str):
        raise ValueError(f"workload.model is required with a reference chip (a bundled model id or a config.json path); "
                         f"{', '.join(DEFAULT_WORKLOAD)} default to {', '.join(map(str, DEFAULT_WORKLOAD.values()))}")
    return resolve(data)[0]


def _compiled_chip(data: Dict[str, Any], root: Path, thermal_mode: str):
    """The compiled reference chip a configuration names, and its workload with the model as an existing path."""
    from vlsr import ui_engine as E
    from vlsr.chipspec import compile_chip, load_spec

    try:
        E._check_chip_config(data)
    except E.ConfigError as error:
        raise ValueError(f"{error} (reference chips: {', '.join(E.CHIP_PREFIX + c['spec'] for c in E.CHIP_SPECS)})"
                         ) from None
    workload = _with_model_path(data, root)["workload"]
    model = root / Path(workload["model"]).expanduser()
    if not model.exists():
        raise ValueError(f"workload.model: {workload['model']!r} is neither a bundled model id "
                         f"({', '.join(E.MODEL_IDS)}) nor a file under config_dir. A reference chip takes no Hugging "
                         "Face id")
    path = E.chip_spec_path(E._chip_name(data))
    spec = E._fast_chip_spec(path) if thermal_mode == "fast" else load_spec(str(path))
    return compile_chip(spec), {**workload, "model": str(model)}


def _evaluate_chip(data: Dict[str, Any], root: Path, thermal_mode: str) -> Dict[str, Any]:
    """Evaluate a reference chip as the browser UI does; the answer has the shape of :func:`_evaluate`'s."""
    from vlsr.chipspec import runner

    chip, workload = _compiled_chip(_with_chip_defaults(data), root, thermal_mode)
    for key in ("batch", "context"):
        if type(workload[key]) is not int or workload[key] < 1:
            raise ValueError(f"workload.{key} must be a positive integer; got {workload[key]!r}")
    if workload["phase"] not in ("prefill", "decode"):
        raise ValueError(f"workload.phase must be prefill or decode; got {workload['phase']!r}")
    row = runner.evaluate(chip, workload["model"], workload["batch"], workload["context"], workload["phase"],
                          keep_result=True)
    if row.get("result"):
        return row["result"]
    reason = row.get("error") or "the evaluator refused this point"
    return {"kind": "infeasible", "results": {"feasible": False, "infeasibility_reasons": [reason]}, "infeasible": {}}


def _absolute_files(value: Any, root: Path, key: str = "") -> Any:
    """The configuration with the files it names under ``root`` given by their full path."""
    from vlsr.ui_engine import _FILE_KEYS

    if isinstance(value, dict):
        return {name: _absolute_files(item, root, str(name)) for name, item in value.items()}
    if isinstance(value, list):
        return [_absolute_files(item, root, key) for item in value]
    if isinstance(value, str) and key in _FILE_KEYS and not Path(value).is_absolute():
        if (root / value).is_file() or (key == "model" and (root / value).is_dir()):
            return str(root / value)
    return value


def _ui_yaml(config_yaml: str, root: Path) -> str:
    """The configuration to show in the browser, whose server resolves relative files elsewhere: files found under
    ``root`` are named by their full path. The text is passed on as written when it names none."""
    import yaml

    from vlsr import ui_engine as E

    if root == E.repo_root().resolve():
        return config_yaml
    data = _parse_config(config_yaml)
    shown = _absolute_files(data, root)
    return config_yaml if shown == data else yaml.safe_dump(shown, sort_keys=False, allow_unicode=True)


# Outputs

def _finite(value: Any) -> Optional[float]:
    """The value as a float when it is a finite real number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Headline metrics of one evaluation, with the same keys for single-rank and pipelined (PP > 1) runs.

    A pipelined run publishes system totals (``system_energy_j``, ``energy_by_component_j``, the critical-path
    seconds in its constraints and the workload shape under ``workload``); they are mapped onto the single-rank
    keys here. ``power_w`` is always per active rank and ``system_power_w`` the installed system's draw, with
    ``power_scope`` / ``energy_scope`` saying which boundary each covers, so ``power_w`` reconciles with
    ``j_per_token``: ``system_power_w * step_time_s / tokens_per_step_system == j_per_token``.
    """
    metrics = _dict(result.get("results"))
    workload = _dict(result.get("workload"))
    constraints = _dict(result.get("constraints"))
    thermal = _dict(metrics.get("thermal_detail"))
    out = {key: metrics[key] for key in _SUMMARY_KEYS if key in metrics}
    hardware = result.get("hardware")
    out["kind"] = result.get("kind")
    if isinstance(hardware, dict) and hardware.get("name"):
        out["hardware"] = hardware["name"]

    # Workload shape: pipelined results carry it under "workload" rather than in the metrics.
    for key, source in (("phase", "phase"), ("batch", "batch"), ("seq_len", "context")):
        if out.get(key) is None and workload.get(source) is not None:
            out[key] = workload[source]
    if out.get("chips") is None and workload.get("active_ranks") is not None:
        out["chips"] = workload["active_ranks"]
    parallelism = _dict(workload.get("parallelism")) or _dict(metrics.get("parallelism"))
    pp = parallelism.get("pp") if isinstance(parallelism.get("pp"), int) else None
    if parallelism:
        out["parallelism"] = {key: parallelism[key] for key in ("tp", "pp", "dp", "ep") if key in parallelism}
    for key in ("infeasibility_reasons", "warnings", "clock_limited_by"):
        if key not in out and key in constraints:
            out[key] = constraints[key]

    # Time and energy breakdowns: a pipelined run reports the system ledger under other names.
    if out.get("energy_by_component") is None and isinstance(metrics.get("energy_by_component_j"), dict):
        out["energy_by_component"] = metrics["energy_by_component_j"]
    if out.get("time_by_component") is None:
        timing = constraints.get("critical_path_seconds") or constraints.get("work_time_seconds")
        if isinstance(timing, dict):
            out["time_by_component"] = timing
    if "metric_coverage" not in out and isinstance(constraints.get("metric_coverage"), dict):
        out["metric_coverage"] = constraints["metric_coverage"]

    step = _finite(metrics.get("step_time_s"))
    tokens = _finite(metrics.get("tokens_per_step_system"))
    if tokens is not None:
        out["tokens_per_step_system"] = tokens
    tokens_per_j = _finite(metrics.get("tokens_per_j"))
    if out.get("j_per_token") is None and tokens_per_j:
        out["j_per_token"] = 1.0 / tokens_per_j

    # Installed-system power: stated, else the system energy over the step, else J/token times the token rate.
    system_power = _finite(metrics.get("system_power_w"))
    system_energy = _finite(metrics.get("system_energy_j"))
    if system_power is None and system_energy is not None and step:
        system_power = system_energy / step
    j_per_token = _finite(out.get("j_per_token"))
    if system_power is None and j_per_token is not None and tokens and step:
        system_power = j_per_token * tokens / step
    idle = _dict(thermal.get("installed_idle"))
    installed_idle_w = _finite(idle.get("power_w"))
    installed_chips = idle.get("installed_rank_slots", workload.get("installed_ranks"))
    active = out.get("chips") if isinstance(out.get("chips"), int) else None
    power = _finite(out.get("power_w"))
    if system_power is None and power is not None and active:
        system_power = power * active + (installed_idle_w or 0.0)
    pipelined = pp is not None and pp > 1 or "pipeline" in metrics and "power_w" not in metrics
    if "power_w" not in metrics and system_power is not None and active:
        # Pipelined runs publish no per-rank power; report the mean over the active ranks.
        out["power_w"] = (system_power - (installed_idle_w or 0.0)) / active
    if system_power is not None:
        out["system_power_w"] = system_power
    if installed_idle_w is not None:
        out["installed_idle_w"] = installed_idle_w
    if isinstance(installed_chips, int) and not isinstance(installed_chips, bool):
        out["installed_chips"] = installed_chips

    if "power_w" in out:
        out["power_scope"] = (
            "mean per active rank over the pipelined step (stages differ); system_power_w covers the system"
            if pipelined and "power_w" not in metrics else
            "per active rank (one chip), averaged over the step; system_power_w covers all installed chips")
    stated = metrics.get("energy_scope") or _dict(result.get("comparison_scope")).get("energy_boundary")
    if stated or "j_per_token" in out or "energy_by_component" in out:
        out["energy_scope"] = stated or "system: all active ranks over the step"
    if thermal.get("power_scope"):
        out["thermal_power_scope"] = thermal["power_scope"]

    if metrics.get("dynamic_energy") is not None:
        out["dynamic_energy"] = metrics["dynamic_energy"]
    if result.get("option_overrides"):
        out["option_overrides"] = result["option_overrides"]
    return out


@contextlib.contextmanager
def _hub_errors(data: Mapping[str, Any]) -> Iterator[None]:
    """Name the model when its config cannot be read from the Hugging Face Hub."""
    model = _short(repr(_dict(data.get("workload")).get("model")), 120)
    try:
        yield
    except _urllib_error.HTTPError as error:
        raise ToolError("ModelNotFound", f"workload.model {model}: the Hugging Face Hub answered HTTP {error.code}. Check "
                                         "the id (organization/name); a private or gated model needs its config.json as a "
                                         "local file. vlsr_list_presets names the bundled models") from None
    except (_urllib_error.URLError, ConnectionError, TimeoutError):
        from vlsr import bundled

        named = str(_dict(data.get("workload")).get("model"))
        row = bundled.model_for_repo(named.partition("@")[0])
        use = f"the bundled copy, workload.model: {row['id']}," if row else "a bundled model (vlsr_list_presets)"
        raise ToolError("HubUnavailable", f"workload.model {model}: the Hugging Face Hub could not be reached. Use {use} "
                                          "or a local config.json") from None


# Refusals that are answers about the design. The others are mistakes in the configuration, or unexplained.
_PHYSICAL = ("memory", "thermal", "power", "geometry", "topology", "precision")


def _physical_refusal(error: ValueError) -> Optional[Dict[str, Any]]:
    """An ``infeasible`` result for a refusal about what the hardware can hold, split, cool or compute, else None."""
    from vlsr.ui_engine import infeasible_category, plain_error

    category = infeasible_category(plain_error(error), type(error).__name__)
    if isinstance(error, ToolError) or category not in _PHYSICAL:
        return None
    return {"kind": "infeasible", "results": {"feasible": False, "infeasibility_reasons": [plain_error(error)]},
            "infeasible": {"error_type": type(error).__name__}}


def _evaluate(data: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """Evaluate one configuration. A design that cannot hold the workload, or that the evaluator cannot price
    with the stated inputs, is an answer rather than an error: capacity and collective-feasibility refusals
    come back as ``kind: infeasible``, process-capability and missing-characterization refusals as
    ``kind: unavailable``. Malformed configurations still raise."""
    from vlsr.design import evaluate_config
    from vlsr.mappers.base import CapacityError, MemoryCharacterizationError
    from vlsr.network_collectives import BufferCapacityError, CollectiveFeasibilityError
    from vlsr.process_nodes import ProcessCapabilityError

    try:
        with _hub_errors(data):
            return evaluate_config(_with_model_path(data, root), config_dir=root)
    except ProcessCapabilityError as error:
        return {"kind": "unavailable", "results": {"feasible": None},
                "unavailable": {"field": error.field, "reason": error.reason, "error_type": type(error).__name__}}
    except MemoryCharacterizationError as error:
        completion = getattr(error, "memory_completion", None)
        return {"kind": "unavailable", "results": {"feasible": None},
                "unavailable": {"field": None, "reason": str(error) or type(error).__name__,
                                "error_type": type(error).__name__,
                                **({"memory_completion": completion} if completion else {})}}
    except (CapacityError, BufferCapacityError, CollectiveFeasibilityError) as error:
        reason = str(error) or type(error).__name__
        detail: Dict[str, Any] = {"error_type": type(error).__name__}
        for key in ("tensor", "required_resident_bytes"):
            if getattr(error, key, None) is not None:
                detail[key] = getattr(error, key)
        tiers = getattr(error, "eligible_tiers", None)
        if tiers:
            detail["eligible_tiers"] = list(tiers)
        return {"kind": "infeasible", "results": {"feasible": False, "infeasibility_reasons": [reason]},
                "infeasible": detail}
    except ValueError as error:
        if (refusal := _physical_refusal(error)) is None:
            raise
        return refusal


def _infeasibility(reasons: Any, error_type: Optional[str] = None) -> Dict[str, Any]:
    from vlsr.ui_engine import infeasibility

    return infeasibility((reasons or ["the evaluator refused this design"])[0], error_type)


def _folded(rows: Any, keep: int = 14) -> Any:
    """A breakdown by component, largest first, with the small rest in one row: the total is unchanged."""
    if not isinstance(rows, dict) or not all(_finite(v) is not None for v in rows.values()):
        return rows
    ordered = sorted(rows.items(), key=lambda item: -abs(item[1]))
    if len(ordered) > keep + 1:
        rest = ordered[keep:]
        ordered = [*ordered[:keep], (f"other ({len(rest)} smaller components)", sum(v for _, v in rest))]
    return dict(ordered)


def _bottlenecks(result: Dict[str, Any], times: Any, config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The parts that set the step time, named as the browser workbench names them."""
    from vlsr.ui_engine import binding_chain, summarize

    if not isinstance(times, dict) or not times:
        return []
    chain = binding_chain({**summarize(result), "time_by_component": times}, config)
    return [{key: row[key] for key in ("label", "component", "share_pct", "time_ms")} for row in chain[:4]]


def _design_answer(result: Dict[str, Any], config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    if result.get("kind") == "unavailable":
        return {"ok": True, "feasible": None, "status": "unavailable", **result["unavailable"]}
    if result.get("kind") == "infeasible":
        reasons = _dict(result.get("results")).get("infeasibility_reasons") or []
        detail = _dict(result.get("infeasible"))
        return {"ok": True, "feasible": False, "status": "infeasible", "kind": "infeasible",
                **_infeasibility(reasons, detail.get("error_type")), "infeasibility_reasons": reasons, **detail}
    summary = _summary(result)
    feasible = summary.get("feasible")
    status = "feasible" if feasible else "infeasible" if feasible is False else "unverified"
    if chain := _bottlenecks(result, summary.get("time_by_component"), config or {}):
        summary["bottlenecks"] = chain
    for key in ("time_by_component", "energy_by_component"):
        if key in summary:
            summary[key] = _folded(summary[key])
    for key in ("warnings", "infeasibility_reasons"):
        if isinstance(summary.get(key), list):
            summary[key] = [_short(text, 400) for text in summary[key][:10]]
    refused = _infeasibility(summary.get("infeasibility_reasons")) if feasible is False else {}
    return _rounded({"ok": True, "status": status, **refused, **summary})


def _evaluate_point(data: Dict[str, Any], root: Path, thermal_mode: str) -> Dict[str, Any]:
    """The answer for one configuration whose thermal mode is already applied."""
    result = _evaluate_chip(data, root, thermal_mode) if _is_chip(data) else _evaluate(data, root)
    return _design_answer(result, data)


_HEADLINE_KEYS = ("ok", "error", "status", "feasible", "infeasible_category", "infeasible_reason", "infeasibility_reasons",
                  "field", "reason", "hardware", "tokens_per_s", "j_per_token", "step_time_s", "power_w",
                  "system_power_w", "power_density_w_mm2", "throttle_factor", "chips", "installed_chips")


def _headline(answer: Dict[str, Any]) -> Dict[str, Any]:
    """The numbers of one point beside others; vlsr_design has its breakdowns and scopes."""
    row = {key: answer[key] for key in _HEADLINE_KEYS if key in answer and answer[key] != []}
    if answer.get("bottlenecks"):
        row["bottleneck"] = {key: answer["bottlenecks"][0][key] for key in ("label", "share_pct")}
    return row


_HEADLINE_SCOPE = ("power_w is per active chip; system_power_w and j_per_token cover the installed system; ask "
                   "vlsr_design about one point for its breakdowns, warnings and exact scopes")


# Tools

def _param(kind: Any, description: str, enum: Optional[tuple] = None) -> Any:
    """A parameter type whose description, and choices, appear in the tool's JSON schema. The choices are checked by the
    tool, so a wrong one is answered like every other error."""
    try:
        from pydantic import Field
    except ImportError:         # the tools stay plain functions without the mcp extra
        return kind
    return Annotated[kind, Field(description=description, **({"json_schema_extra": {"enum": list(enum)}} if enum else {}))]


ConfigYaml = _param(str, "The design as YAML text (not a file name): a hardware section, usually {extends: <preset>}, and a "
                         "workload section")
ConfigDir = _param(Optional[str], "Directory that relative file names inside the YAML start from. Default: the server's "
                                  "working directory")
ThermalMode = _param(str, "fast: power-density screen. hotspot: HotSpot junction temperatures (must be installed; "
                          "slower). as_configured: what the YAML states", THERMAL_MODES)


def _presets() -> Dict[str, Path]:
    from vlsr.design import _rate_paths, system_paths

    return {**system_paths(), **_rate_paths()}


@_guarded
def vlsr_list_presets() -> Dict[str, Any]:
    """List what a design can name: hardware presets and reference chips (hardware.extends) and bundled models
    (workload.model). Start here.

    ``evaluable: false`` marks a preset whose datasheet lacks a figure the evaluation needs (see its ``note``).
    ``formats`` are the number formats its matrix units compute in, for workload.precision. ``optional_tools`` says
    which solvers this installation has. workload.model also takes a Hugging Face id, whose config is downloaded.
    """
    from vlsr import ui_engine
    from vlsr.backends import hotspot
    from vlsr.design import _read_mapping, system_paths
    from vlsr.mappers.accelforge import accelforge_available

    fabrics = system_paths()
    known = {row["id"]: row for row in ui_engine.hardware_presets()}
    rows: List[Dict[str, Any]] = []
    for name, path in sorted(_presets().items()):
        try:
            config = _read_mapping(path)
        except ValueError as error:
            rows.append({"name": name, "error": str(error)})
            continue
        if name in fabrics:
            kind = "exploratory" if config.get("classification") == "exploratory" else "reference"
        else:
            kind = "rate"
        levels = [technology for _, technology in ui_engine._memory_levels(name) if technology]
        meta = known.get(name, {})
        row = {"name": name, "kind": kind, "title": meta.get("name"), "memory_technologies": list(dict.fromkeys(levels)),
               "installed_chips": meta.get("installed_chips"), "formats": meta.get("supported_formats") or None,
               "evaluable": meta.get("llm_ready"), "note": meta.get("compatibility_note")}
        rows.append({key: value for key, value in row.items() if value is not None})
    chips = [{"name": chip["id"], "kind": "chip", "summary": chip["summary"],
              **({} if chip["llm_ready"] else {"error": chip["compatibility_note"]})}
             for chip in ui_engine.chip_presets()]
    models = [{key: model[key] for key in ("id", "name", "params_b", "is_moe")} for model in ui_engine.model_list()]
    return {"ok": True, "count": len(rows), "presets": rows, "reference_chips": chips, "models": models,
            "optional_tools": {"hotspot": hotspot.available(), "accelforge": accelforge_available()}}


# Sourcing prose of a preset, which is most of a product's file and no part of its numbers.
_PROSE_KEYS = ("source", "sources", "assumptions", "evidence", "limitations", "omitted", "notes", "basis", "quote", "quotes")


def _without_prose(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_prose(item) for key, item in value.items() if key not in _PROSE_KEYS}
    return [_without_prose(item) for item in value] if isinstance(value, list) else value


@_guarded
def vlsr_show_preset(name: _param(str, "A name from vlsr_list_presets, e.g. fabric_hbm or chip:nw45_vlsr"),
                     full: _param(bool, "Include every comment, source and assumption of a long preset (up to about "
                                        "100 KB)") = False) -> Dict[str, Any]:
    """Return the YAML of one hardware preset or reference chip, to see which settings a design can override.

    A long preset comes without its comments and sourcing notes, marked ``abridged``; ``full`` returns the file as it
    is. To use a preset, name it with hardware.extends rather than pasting its YAML.
    """
    import yaml

    from vlsr.ui_engine import CHIP_PREFIX, CHIP_SPECS, chip_spec_path

    presets = _presets()
    presets.update({CHIP_PREFIX + chip["spec"]: chip_spec_path(chip["spec"]) for chip in CHIP_SPECS})
    path = presets.get(str(name))
    if path is None:
        return _error(f"unknown preset {_short(repr(name), 80)}{_similar(str(name), presets)}", "UnknownPreset")
    text = path.read_text(encoding="utf-8")
    size = len(text.encode("utf-8"))
    if full or size <= MAX_PRESET_BYTES:
        return {"ok": True, "name": name, "yaml": text}
    text = yaml.safe_dump(_without_prose(yaml.safe_load(text)), sort_keys=False, allow_unicode=True, width=120)
    return {"ok": True, "name": name, "yaml": text, "abridged": True, "full_bytes": size,
            "omitted": f"comments and {', '.join(_PROSE_KEYS)}; full: true returns them"}


# Inspected fields that describe where a number comes from or how a solver uses it; ``detail`` returns them.
_DETAIL_FIELDS = {*_PROSE_KEYS, "dram_timing", "internal_energy_fraction", "controller_pipeline", "latency_scope",
                  "request_path", "gemm_tiling", "work_group", "energy_basis", "field_sources"}


def _brief(row: Any) -> Any:
    """One inspected unit, level or link without its provenance and unset fields. Unstated area and leakage stay null."""
    if not isinstance(row, dict):
        return row
    return {key: _short(value, 160) if isinstance(value, str) else value for key, value in row.items()
            if key not in _DETAIL_FIELDS and (value not in (None, {}, [], "") or key in _UNSTATED_ZERO_FIELDS)
            and len(_json.dumps(value, default=str)) <= 700}


def _brief_inspection(out: Dict[str, Any]) -> Dict[str, Any]:
    for section in ("compute", "memory", "links"):
        rows = out.get(section)
        if isinstance(rows, dict):
            out[section] = {name: _brief(row) for name, row in rows.items()}
        elif isinstance(rows, list):
            out[section] = [_brief(row) for row in rows]
    cost = out.get("cost_proxy")
    if isinstance(cost, dict):
        out["cost_proxy"] = {key: cost[key] for key in ("value", "unit", "basis", "total_usd") if cost.get(key) is not None}
    return {key: value for key, value in out.items() if value not in ({}, [])}


@_guarded
def vlsr_validate_and_inspect(
        config_yaml: ConfigYaml,
        config_dir: ConfigDir = None,
        detail: _param(bool, "Include timing tables, assumptions and the source of each value (up to about 50 KB)") = False,
) -> Dict[str, Any]:
    """Validate a hardware configuration without running a workload, and report its compute units, memory levels, links
    and cost estimate. Fast; use it to check custom YAML before vlsr_design.

    ``area_mm2`` and ``leakage_w`` are null where the hardware leaves them unstated. ``default_assumptions`` names the
    values the model filled in.
    """
    from vlsr.default_assumptions import inspect_defaults
    from vlsr.design import inspect_config

    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    if _is_chip(data):
        from vlsr.chipspec import runner

        chip, workload = _compiled_chip(_with_chip_defaults(data), root, "fast")
        out = {"ok": True, "valid": True, "hardware": _hardware_reference(data), "base": str(chip.spec["base"]),
               **runner.inspect(chip, workload["model"]), "package_area_mm2": None}
        return _rounded(out if detail else _brief_inspection(out))
    data = _with_model_path(data, root)
    result = inspect_defaults(lambda: inspect_config(data, config_dir=root))
    declared = _declared_hardware(data, root)
    out: Dict[str, Any] = {"ok": True, "valid": True}
    fabric = result.get("fabric")
    name = fabric.get("name") if isinstance(fabric, dict) else None
    name = name or declared.get("name") or _hardware_reference(data)
    if name:
        out["hardware"] = name
    out.update({key: result[key] for key in _INSPECT_KEYS if key in result})
    for section in ("compute", "memory"):
        if section in out:
            out[section] = _unstated_as_null(out[section], declared.get(section))
    package = _dict(declared.get("package"))
    area = _finite(package.get("area_mm2"))
    out["package_area_mm2"] = area if area else None
    defaults = result.get("default_assumptions")
    if isinstance(defaults, dict):
        out["default_assumptions"] = sorted(defaults)
    return _rounded(out if detail else _brief_inspection(out))


_UNSTATED_ZERO_FIELDS = ("area_mm2", "leakage_w")


def _hardware_reference(data: Dict[str, Any]) -> Optional[str]:
    hardware = data.get("hardware")
    if isinstance(hardware, str):
        return hardware
    mapping = _hardware_mapping(data)
    if mapping is not None and isinstance(mapping.get("extends"), str):
        return mapping["extends"]
    return None


def _declared_hardware(data: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """The configuration's hardware mapping with every ``extends`` resolved, or {} for serving graphs."""
    if "pools" in data:
        return {}
    try:
        from vlsr.design import _hardware_config

        return _dict(_hardware_config(data, root))
    except Exception:       # noqa: BLE001 (inspection already validated; this only refines the report)
        return {}


def _declared_rows(declared: Any) -> Dict[str, Dict[str, Any]]:
    if isinstance(declared, list):
        return {str(row["name"]): row for row in declared if isinstance(row, dict) and "name" in row}
    if isinstance(declared, dict):
        return {str(name): row for name, row in declared.items() if isinstance(row, dict)}
    return {}


def _unstated_as_null(rows: Any, declared: Any) -> Any:
    """Report ``area_mm2`` / ``leakage_w`` as null where the hardware leaves them unstated.

    The hardware model fills unstated values with 0.0; reported as 0 they read as a measured zero. A 0 the
    configuration states explicitly is kept.
    """
    stated = _declared_rows(declared)

    def clean(row: Any, name: Optional[str]) -> Any:
        if not isinstance(row, dict):
            return row
        source = stated.get(str(name or row.get("name")), {})
        row = dict(row)
        for field in _UNSTATED_ZERO_FIELDS:
            if field in row and (row[field] is None or row[field] == 0) and field not in source:
                row[field] = None
        return row

    if isinstance(rows, list):
        return [clean(row, None) for row in rows]
    if isinstance(rows, dict):
        return {name: clean(row, name) for name, row in rows.items()}
    return rows


@_guarded
def vlsr_design(config_yaml: ConfigYaml, thermal_mode: ThermalMode = "fast",
                config_dir: ConfigDir = None) -> Dict[str, Any]:
    """Evaluate one AI chip design on one workload: throughput, energy per token, power, bottlenecks and feasibility.
    Typically takes seconds, up to a minute or two for large models.

    Configuration schema::

        hardware: {extends: <preset or chip:<name> from vlsr_list_presets>}
        workload: {model: <bundled model id, HF id or path>, phase: prefill|decode, batch: <int>, context: <tokens>,
          parallelism: {tp: <int>, pp: <int>}, precision: {weights: bf16, activations: bf16, kv_cache: bf16, compute: bf16}}

    Beside extends, the hardware section can override any setting vlsr_show_preset shows, or describe a chip of its own.
    A reference chip (chip:<name>) is one fixed chip and takes only model, phase, batch and context.

    ``status`` is ``feasible``, ``infeasible``, ``unverified``, or ``unavailable`` (the stated inputs cannot price the
    design; see ``reason``). An infeasible design states ``infeasible_reason`` and ``infeasible_category``: memory (out
    of memory), thermal, power, geometry (area), topology (chip count or head split), precision (unsupported format).
    ``power_w`` is per active chip (``power_scope``); ``system_power_w`` and ``j_per_token`` cover the system
    named by ``energy_scope``.
    """
    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    thermal = _apply_thermal_mode(data, thermal_mode)
    answer = _evaluate_point(data, root, thermal_mode)
    answer["thermal_mode"] = thermal
    sync = _push_to_ui({"action": "inspect", "config_yaml": _ui_yaml(config_yaml, root)})
    if sync["synced"]:
        answer["ui_sync"] = sync
    return answer


@_guarded
def vlsr_compare(baseline_yaml: _param(str, "Design A, the baseline, as YAML text (schema: see vlsr_design)"),
                 candidate_yaml: _param(str, "Design B, compared against A, as YAML text"),
                 thermal_mode: ThermalMode = "fast", config_dir: ConfigDir = None) -> Dict[str, Any]:
    """Evaluate two designs (A/B) and report how the candidate differs from the baseline: another chip, a changed
    hardware setting, another precision or parallelism.

    ``candidate_over_baseline`` holds B divided by A for each metric: above 1 is better for tokens_per_s, below 1 is
    better for j_per_token, step_time_s and power. It is empty when either design does not run. ``changes`` lists the
    settings that differ. To compare many presets, sweep hardware.extends with vlsr_sweep.
    """
    from vlsr.ui_engine import diff_lines

    root = _config_dir(config_dir)
    parsed = []
    for label, text in (("baseline_yaml", baseline_yaml), ("candidate_yaml", candidate_yaml)):
        try:
            parsed.append(_parse_config(text))
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from None
    changes = diff_lines(*parsed)
    rows, applied = [], []
    for data in parsed:
        applied.append(_apply_thermal_mode(data, thermal_mode))
        try:
            rows.append(_headline(_evaluate_point(data, root, thermal_mode)))
        except Exception as error:      # noqa: BLE001 (the other design still has an answer)
            rows.append(_error(error))
    baseline, candidate = rows
    ratios = {}
    if all(row.get("feasible") is not False for row in rows):
        for key in ("tokens_per_s", "j_per_token", "step_time_s", "power_w", "system_power_w"):
            a, b = _finite(baseline.get(key)), _finite(candidate.get(key))
            if a and b is not None:
                ratios[key] = b / a
    return _rounded({"ok": any(row.get("ok") for row in rows), "baseline": baseline, "candidate": candidate,
                     "candidate_over_baseline": ratios, "changes": [_short(line, 200) for line in changes[:40]],
                     "scope": _HEADLINE_SCOPE, "thermal_mode": applied[0],
                     **({} if applied[0] == applied[1] else {"candidate_thermal_mode": applied[1]}),
                     **({} if any(row.get("ok") for row in rows) else {"error": {
                         "type": "BothFailed", "message": "neither design could be evaluated; see baseline.error and "
                                                          "candidate.error"}})})


@_guarded
def vlsr_sweep(config_yaml: ConfigYaml,
               param: _param(str, "Dotted path of the setting to vary, e.g. workload.batch, workload.parallelism.tp, "
                                  "hardware.extends or hardware.tiers.hbm.instances"),
               values: _param(List[Any], f"Values to try, 1 to {MAX_SWEEP_POINTS}, e.g. [1, 4, 16]"),
               thermal_mode: ThermalMode = "fast", config_dir: ConfigDir = None) -> Dict[str, Any]:
    """Evaluate one design at each value of one setting: batch, context, chip count, precision, preset or any number in
    the configuration. Takes about as long as vlsr_design for each value.

    Configuration schema (as for vlsr_design)::

        hardware: {extends: <preset or chip:<name> from vlsr_list_presets>}
        workload: {model: <bundled model id, HF id or path>, phase: prefill|decode, batch: <int>, context: <tokens>,
          parallelism: {tp: <int>, pp: <int>}, precision: {weights: bf16, activations: bf16, kv_cache: bf16, compute: bf16}}

    List items in the path are addressed by index or by name. Each point reports its own status, headline numbers and
    main bottleneck; one failing point does not stop the others.
    """
    base = _with_chip_defaults(_parse_config(config_yaml))
    root = _config_dir(config_dir)
    if not isinstance(values, list) or not values:
        return _error("values must be a non-empty list", "ValueError")
    if len(values) > MAX_SWEEP_POINTS:
        return _error(f"at most {MAX_SWEEP_POINTS} values per sweep; got {len(values)}", "ValueError")
    if not isinstance(param, str) or len(param) > 200:
        return _error("param must be a dotted path such as workload.batch", "ValueError")
    if len(_json.dumps(values, default=str)) > MAX_ANSWER_BYTES // 4:
        return _error("the values are too long to sweep; vary one number or name at a time", "ValueError")
    _set_setting(copy.deepcopy(base), param, values[0])     # reject an unknown path before evaluating anything
    stated = copy.deepcopy(base)
    thermal = _apply_thermal_mode(base, thermal_mode)
    points = []
    for value in values:
        data = copy.deepcopy(base)
        try:
            _set_setting(data, param, value)
            if _is_chip(data):      # a chip takes the thermal mode from its spec, not from hardware.thermal
                data = copy.deepcopy(stated)
                _set_setting(data, param, value)
            point = _headline(_evaluate_point(data, root, thermal_mode))
        except Exception as error:      # noqa: BLE001 (one bad point is reported, the sweep continues)
            point = _error(error)
        points.append({"value": value, **point})
    answer = {"ok": True, "param": param, "thermal_mode": thermal, "scope": _HEADLINE_SCOPE, "points": points}
    sync = _push_to_ui({"action": "inspect", "config_yaml": _ui_yaml(config_yaml, root), "stage_tab": "sweep",
                         "sweep": {"param": param, "values": values}})
    if sync["synced"]:
        answer["ui_sync"] = sync
    return answer


_BOUNDARY_KEYS = ("name", "level", "bytes_per_step", "bandwidth_bytes_per_s", "energy_per_bit_j", "time_floor_s",
                  "actual_time_s", "energy_floor_j", "actual_energy_j", "evidence")
_COMPUTE_KEYS = ("unit", "format", "fmt", "flops_per_step", "peak_flops_per_s", "energy_per_flop_j", "time_floor_s",
                 "actual_time_s", "energy_floor_j", "actual_energy_j", "evidence")


def _brief_roofline(report: Mapping[str, Any]) -> Dict[str, Any]:
    def rows(section, keys):
        return [{key: row[key] for key in keys if row.get(key) is not None} for row in report[section]
                if row.get("present", True) and any(row.get(key) is not None for key in ("time_floor_s", "actual_time_s",
                                                                                        "actual_energy_j"))]
    background = {key: report["background"].get(key) for key in ("static_w", "energy_j", "step_time_s")}
    out = {**{key: report[key] for key in ("phase", "batch", "context", "chips", "tokens_per_step")},
           "summary": {key: value for key, value in report["summary"].items()
                       if value is not None and key != "time_bound_by_row_s"},
           "boundaries": rows("boundaries", _BOUNDARY_KEYS), "compute": rows("compute", _COMPUTE_KEYS),
           "background": {key: value for key, value in background.items() if value is not None}}
    if report.get("rack"):
        out["rack"] = {key: value for key, value in report["rack"].items()
                       if key not in ("source", "phases", "memory_per_chip") and value is not None}
    out["assumptions"] = [_short(text, 220) for text in report["assumptions"][:8]]
    return out


@_guarded
def vlsr_roofline(config_yaml: ConfigYaml,
                  chips: _param(int, "Chips sharing the step. Above 1, the one-chip design is put on a rack and the "
                                     "network levels are added") = 1,
                  topology: _param(str, "Network for chips above 1", TOPOLOGIES) = "nvl72",
                  strategy: _param(str, "How the model is divided over the chips: tensor, expert, pipeline or data "
                                        "parallel", STRATEGIES) = "tp",
                  algorithm: _param(str, "Collective algorithm for chips above 1", ALGORITHMS) = "ring",
                  thermal_mode: ThermalMode = "fast", config_dir: ConfigDir = None) -> Dict[str, Any]:
    """Explain one step with a roofline: for every boundary data crosses (SRAM, on-die wires, memory interface, chip
    links, rack) and every compute unit, the time and energy floor from its peak rate beside what the step was charged.
    Use it to see why a design is slow or power-hungry, and for rack scale (``chips`` above 1: scaling efficiency, rack
    power, network time per level).

    The configuration is that of vlsr_design. For ``chips`` above 1 give a one-chip design (workload.parallelism all 1,
    or left out). ``summary.floor_limited_by`` names the row with the largest time floor and ``summary.time_bound_by``
    the one that sets the charged time.
    """
    from vlsr.roofline import roofline_report

    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    if type(chips) is not int or not 1 <= chips <= MAX_ROOFLINE_CHIPS:
        raise ValueError(f"chips must be a whole number from 1 to {MAX_ROOFLINE_CHIPS:,}; got {_short(repr(chips), 40)}")
    for name, value, allowed in (("topology", topology, TOPOLOGIES), ("strategy", strategy, STRATEGIES),
                                 ("algorithm", algorithm, ALGORITHMS)):
        _checked(name, value, allowed)
    thermal = _apply_thermal_mode(data, thermal_mode)
    if _is_chip(data):
        from vlsr import ui_engine as E
        from vlsr.chipspec import load_spec

        _, workload = _compiled_chip(_with_chip_defaults(data), root, thermal_mode)
        path = E.chip_spec_path(E._chip_name(data))
        hardware = E._fast_chip_spec(path) if thermal_mode == "fast" else load_spec(str(path))
    else:
        if "pools" in data or _hardware_mapping(data) is None or not isinstance(data.get("workload"), dict):
            raise ValueError("a roofline needs a hardware section and a workload section with one model")
        hardware = _absolute_files(_with_model_path(data, root), root)
        workload = {"phase": "decode", "batch": 1, "context": 4096, **hardware["workload"]}
        if not isinstance(workload.get("model"), str):
            raise ValueError("workload.model is required (a bundled model id, a Hugging Face id or a config.json path)")
    for key in ("batch", "context"):
        if type(workload[key]) is not int or workload[key] < 1:
            raise ValueError(f"workload.{key} must be a positive integer; got {_short(repr(workload[key]), 40)}")
    names = {"hardware": _hardware_reference(data) or _dict(_hardware_mapping(data)).get("name"),
             "model": data["workload"].get("model")}
    try:
        with _hub_errors(data):
            report = roofline_report(workload["model"], hardware, phase=workload["phase"], batch=workload["batch"],
                                     context=workload["context"], chips=chips, topology=topology, strategy=strategy,
                                     algorithm=algorithm)
    except ValueError as error:
        from vlsr.ui_engine import infeasible_category

        if (refusal := _physical_refusal(error)) is not None:
            return {**_design_answer(refusal), **names, "thermal_mode": thermal}
        if infeasible_category(str(error), type(error).__name__) == "unavailable" and "HotSpot binary" not in str(error):
            return {"ok": True, "feasible": None, "status": "unavailable", "field": None, "reason": _short(error, 600),
                    "error_type": type(error).__name__, **names, "thermal_mode": thermal}
        raise
    return _rounded({"ok": True, "status": "evaluated", **names, **_brief_roofline(report), "thermal_mode": thermal})


@_guarded
def vlsr_floorplan_svg(config_yaml: ConfigYaml, config_dir: ConfigDir = None) -> Dict[str, Any]:
    """Draw a design's floorplan as SVG text. The configuration must state hardware.floorplan, which is drawn with its
    path lengths, or name a reference chip (chip:<name>), which is evaluated first and drawn as a package schematic."""
    from vlsr.cli import _floorplan_svg_result
    from vlsr.default_assumptions import inspect_defaults
    from vlsr.design import inspect_config

    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    if _is_chip(data):
        from vlsr import ui_engine

        result = _evaluate_chip(data, root, "fast")
        if result["kind"] in ("infeasible", "unavailable"):
            return _design_answer(result)
        svg = ui_engine._floorplan_svg(result, ui_engine.summarize(result))
    else:
        data = _with_model_path(data, root)
        result = inspect_defaults(lambda: inspect_config(data, config_dir=root))
        result.setdefault("hardware", result.get("fabric"))
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "floorplan.svg"
            _floorplan_svg_result(path, result)
            svg = path.read_text(encoding="utf-8")
    answer = {"ok": True, "svg": svg, "bytes": len(svg.encode("utf-8"))}
    sync = _push_to_ui({"action": "inspect", "config_yaml": _ui_yaml(config_yaml, root), "stage_tab": "floorplan"})
    if sync["synced"]:
        answer["ui_sync"] = sync
    return answer


UI_MODES = ("compare", "inspect")
UI_PHASES = ("decode", "prefill")


@_guarded
def vlsr_show_in_ui(
        mode: _param(str, "compare: the overview of several chips. inspect: one design", UI_MODES) = "compare",
        chips: _param(Optional[List[str]], "compare: preset names to show side by side") = None,
        model: _param(Optional[str], "compare: a bundled model id") = None,
        phase: _param(Optional[str], "compare: decode or prefill") = None,
        context: _param(Optional[int], "compare: context length in tokens") = None,
        lens: _param(Optional[str], "The view to open, e.g. performance, energy, area, thermal or memory") = None,
        y_metric: _param(Optional[str], "compare: the metric on the chart's vertical axis") = None,
        config_yaml: _param(Optional[str], "inspect: the design to open, as YAML text") = None,
        stage_tab: _param(Optional[str], "inspect: the analysis tab to open, e.g. sweep or floorplan") = None,
        sweep_param: _param(Optional[str], "inspect: the setting to sweep, with sweep_values") = None,
        sweep_values: _param(Optional[List[Any]], "inspect: the values to sweep") = None,
        custom_chip_name: _param(Optional[str], "compare: a name for custom_chip_yaml") = None,
        custom_chip_yaml: _param(Optional[str], "compare: a hardware section to add to the comparison") = None,
) -> Dict[str, Any]:
    """Show something to the user in their open VLSR browser workbench (started with ``vlsr ui``): a comparison of chips,
    or one design with an analysis tab. It returns no numbers. ``ui_sync.synced`` is false when no workbench is open.
    The other tools already show the design they evaluate."""
    from vlsr.ui_engine import MODEL_IDS, preset_ids

    if mode not in UI_MODES:
        return _error(f"mode must be 'compare' or 'inspect', got {_short(repr(mode), 80)}", "ValueError")
    if chips:
        known = preset_ids()
        unknown = [chip for chip in chips if chip not in known and not str(chip).startswith("local:")]
        if unknown:
            return _error(f"unknown preset {_short(repr(unknown[0]), 80)}{_similar(str(unknown[0]), known)}", "UnknownPreset")
    if model is not None and model not in MODEL_IDS:
        return _error(f"model must be a bundled model id ({', '.join(MODEL_IDS)}); got {_short(repr(model), 80)}", "ValueError")
    if phase is not None and phase not in UI_PHASES:
        return _error(f"phase must be decode or prefill; got {_short(repr(phase), 80)}", "ValueError")
    if context is not None and (type(context) is not int or context < 1):
        return _error(f"context must be a positive integer; got {_short(repr(context), 80)}", "ValueError")
    for text in (config_yaml, custom_chip_yaml):
        if text is not None:
            _parse_config(text)
    if bool(custom_chip_name) != bool(custom_chip_yaml):
        return _error("custom_chip_name and custom_chip_yaml go together", "ValueError")
    if (sweep_param is None) != (not sweep_values):
        return _error("sweep_param and sweep_values go together", "ValueError")
    payload: Dict[str, Any] = {"action": mode}
    if config_yaml is not None:
        payload["config_yaml"] = config_yaml
    if stage_tab is not None:
        payload["stage_tab"] = stage_tab
    if sweep_param is not None and sweep_values:
        payload["sweep"] = {"param": sweep_param, "values": sweep_values}
    if chips:
        payload["chips"] = chips
    if model is not None:
        payload["model"] = model
    if phase is not None:
        payload["phase"] = phase
    if context is not None:
        payload["context"] = context
    if lens is not None:
        payload["lens"] = lens
    if y_metric is not None:
        payload["y_metric"] = y_metric
    if custom_chip_name and custom_chip_yaml:
        payload["custom_chip"] = {"name": custom_chip_name, "yaml": custom_chip_yaml}
    sync = _push_to_ui(payload)
    return {"ok": True, "mode": mode, "ui_sync": sync,
            **({} if sync["synced"] else {"note": "no open workbench was found; start one with: vlsr ui"})}


TOOLS = (vlsr_list_presets, vlsr_show_preset, vlsr_validate_and_inspect, vlsr_design, vlsr_compare, vlsr_sweep,
         vlsr_roofline, vlsr_floorplan_svg, vlsr_show_in_ui)
TITLES = {"vlsr_list_presets": "List chips and models", "vlsr_show_preset": "Show a hardware preset",
          "vlsr_validate_and_inspect": "Validate hardware YAML", "vlsr_design": "Evaluate a chip design",
          "vlsr_compare": "Compare two designs", "vlsr_sweep": "Sweep one setting",
          "vlsr_roofline": "Roofline of one step", "vlsr_floorplan_svg": "Draw a floorplan",
          "vlsr_show_in_ui": "Show in the browser workbench"}


def _server_class():
    try:
        from mcp.server.mcpserver import MCPServer      # mcp 2.x
        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP          # mcp 1.x
        return FastMCP


def _version() -> str:
    from importlib import metadata

    try:
        return metadata.version("vlsr")
    except metadata.PackageNotFoundError:
        return "source"


CONFIG_SCHEMA = (
    "hardware: {extends: <preset or chip:<name> from vlsr_list_presets>}\n"
    "workload: {model: <bundled model id, HF id or path>, phase: prefill|decode, batch: <int>, context: <tokens>,\n"
    "  parallelism: {tp: <int>, pp: <int>}, precision: {weights: bf16, activations: bf16, kv_cache: bf16, "
    "compute: bf16}}"
)

INSTRUCTIONS = ("VLSR: time and energy of AI workloads on hardware described in YAML. Start with "
                "vlsr_list_presets and vlsr_show_preset; give vlsr_design a configuration with hardware and "
                "workload sections, for example:\n" + CONFIG_SCHEMA + "\n"
                "power_w is per active chip; system_power_w and j_per_token cover the system named by "
                "energy_scope. A design that cannot run answers status 'infeasible' with infeasible_reason and "
                "infeasible_category (memory, thermal, power, geometry, topology or precision); one the "
                "inputs cannot price answers status 'unavailable'. A failed call answers ok false with error.message. "
                "vlsr_compare answers A/B questions, vlsr_sweep varies one setting, and vlsr_roofline explains a step by "
                "boundary and scales it to a rack. "
                "Relative paths in a configuration resolve against config_dir. "
                "Tool calls automatically update an open VLSR browser UI; use vlsr_show_in_ui to switch "
                "comparisons, lenses, and inspector tabs.")


def build_server():
    """The MCP server with every tool registered. Raises ImportError without the mcp package."""
    cls = _server_class()
    try:
        server = cls(name="vlsr", instructions=INSTRUCTIONS, version=_version())
    except TypeError:       # releases whose constructor takes no version
        server = cls(name="vlsr", instructions=INSTRUCTIONS)
    for tool in TOOLS:
        try:
            from mcp.types import ToolAnnotations

            # Every tool computes and returns; an open browser workbench only changes what it shows. Those that evaluate
            # a workload may download its model's config from the Hugging Face Hub.
            server.tool(title=TITLES[tool.__name__], annotations=ToolAnnotations(
                title=TITLES[tool.__name__], readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                openWorldHint=tool in (vlsr_validate_and_inspect, vlsr_design, vlsr_compare, vlsr_sweep, vlsr_roofline,
                                       vlsr_floorplan_svg)))(tool)
        except (ImportError, TypeError):        # releases without titles or annotations
            server.tool()(tool)
    return server


def main(argv: Optional[List[str]] = None) -> int:
    try:
        server = build_server()
    except ImportError as error:        # absent, or a release that does not import beside this pydantic
        print(f"vlsr mcp: {INSTALL_HINT} ({error})", file=sys.stderr)
        return 2
    server.run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Model Context Protocol server for VLSR over stdio (``vlsr mcp``).

Six deterministic tools, each returning a JSON object:

* ``vlsr_list_presets()``: installed hardware presets, reference chips and bundled models by name.
* ``vlsr_show_preset(name)``: the YAML of one preset or reference chip.
* ``vlsr_validate_and_inspect(config_yaml)``: validate a configuration and report derived quantities.
* ``vlsr_design(config_yaml, thermal_mode)``: evaluate a system and workload.
* ``vlsr_sweep(config_yaml, param, values)``: evaluate one configuration over values of one setting.
* ``vlsr_floorplan_svg(config_yaml)``: draw the configuration's floorplan as SVG.

Every tool answers ``{"ok": true, ...}`` or ``{"ok": false, "error": {"type", "message"}}``; bad YAML,
invalid configurations and evaluator errors come back as structured errors, never as a crash. An
infeasible design is a successful evaluation with ``"feasible": false`` and its reasons.

The tool functions are plain Python and are usable without the ``mcp`` package; only :func:`main`
and :func:`build_server` need it (``pip install "vlsr[mcp]"``).
"""

from __future__ import annotations

import contextlib
import copy
import functools
import math
import sys
import tempfile
import threading
import json as _json
import os as _os
import time as _time
import urllib.error as _urllib_error
import urllib.request as _urllib_request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

THERMAL_MODES = ("fast", "hotspot", "as_configured")
MAX_SWEEP_POINTS = 32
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


def _error(error: BaseException | str, kind: Optional[str] = None) -> Dict[str, Any]:
    if isinstance(error, BaseException):
        kind = kind or type(error).__name__
        message = str(error) or kind
    else:
        message = error
    return {"ok": False, "error": {"type": kind or "error", "message": message}}


def _guarded(fn: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    """Run a tool with stdout kept off the protocol stream and every exception returned as data."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _LOCK, contextlib.redirect_stdout(sys.stderr):
            try:
                return _json_safe(fn(*args, **kwargs))
            except SystemExit as error:     # argparse-style exits from inner helpers
                return _error(f"stopped: {error}", "SystemExit")
            except Exception as error:      # noqa: BLE001 (a tool never crashes the server)
                return _json_safe(_error(error))
    return wrapper


# Inputs

def _parse_config(config_yaml: str) -> Dict[str, Any]:
    """Parse configuration text exactly as the design command reads a file (duplicate keys refused)."""
    import yaml

    from vlsr.design import _DesignLoader, _check_finite_numbers

    if not isinstance(config_yaml, str) or not config_yaml.strip():
        raise ValueError("config_yaml is empty; give a system and workload configuration as YAML text")
    try:
        data = yaml.load(config_yaml, Loader=_DesignLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"line {mark.line + 1}, column {mark.column + 1}: " if mark is not None else ""
        raise ValueError(f"invalid YAML: {where}{getattr(exc, 'problem', None) or exc}") from None
    if not isinstance(data, dict):
        raise ValueError("expected a mapping at the top level of the configuration")
    _check_finite_numbers(data, "configuration")
    return data


def _config_dir(config_dir: Optional[str]) -> Path:
    root = Path(config_dir).expanduser() if config_dir else Path.cwd()
    if not root.is_dir():
        raise ValueError(f"config_dir {config_dir!r} is not a directory")
    return root.resolve()


def _hardware_mapping(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if isinstance(data.get("hardware"), dict):
        return data["hardware"]
    if "format" in data or "extends" in data or "compute" in data:
        return data
    return None


def _apply_thermal_mode(data: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Set the thermal model the run uses; returns what was applied, for the answer."""
    if mode not in THERMAL_MODES:
        raise ValueError(f"thermal_mode must be one of {', '.join(THERMAL_MODES)}; got {mode!r}")
    if mode == "as_configured":
        return {"mode": mode, "applied": False}
    if _is_chip(data):      # its spec carries the thermal model (see _compiled_chip)
        from vlsr.ui_engine import FAST_CHIP_THERMAL

        return {"mode": mode, "applied": True, **(
            {"model": "fixed_junction", "junction_c": FAST_CHIP_THERMAL["junction_c"]} if mode == "fast" else
            {"model": "as the chip spec states (HotSpot)"})}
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
                         f"({', '.join(E.MODEL_IDS)}) nor a file under {root}")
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


def _ui_yaml(config_yaml: str, root: Path) -> str:
    """The configuration to show in the browser, whose server resolves relative files elsewhere: files found under
    ``root`` are named by their full path. The text is passed on as written when it names none."""
    import yaml

    from vlsr import ui_engine as E

    def absolute(value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            return {name: absolute(item, str(name)) for name, item in value.items()}
        if isinstance(value, list):
            return [absolute(item, key) for item in value]
        if isinstance(value, str) and key in E._FILE_KEYS and not Path(value).is_absolute():
            if (root / value).is_file() or (key == "model" and (root / value).is_dir()):
                return str(root / value)
        return value

    if root == E.repo_root().resolve():
        return config_yaml
    data = _parse_config(config_yaml)
    shown = absolute(data)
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


def _design_answer(result: Dict[str, Any]) -> Dict[str, Any]:
    if result.get("kind") == "unavailable":
        return {"ok": True, "feasible": None, "status": "unavailable", **result["unavailable"]}
    if result.get("kind") == "infeasible":
        reasons = _dict(result.get("results")).get("infeasibility_reasons") or []
        return {"ok": True, "feasible": False, "status": "infeasible", "kind": "infeasible",
                "infeasibility_reasons": reasons, **_dict(result.get("infeasible"))}
    summary = _summary(result)
    feasible = summary.get("feasible")
    status = "feasible" if feasible else "infeasible" if feasible is False else "unverified"
    return {"ok": True, "status": status, **summary}


# Tools

def _presets() -> Dict[str, Path]:
    from vlsr.design import _rate_paths, system_paths

    return {**system_paths(), **_rate_paths()}


@_guarded
def vlsr_list_presets() -> Dict[str, Any]:
    """List installed hardware presets (fabric reference classes, exploratory templates and rate presets), the
    reference chips (hardware.extends: chip:<name>) and the bundled models (workload.model ids)."""
    from vlsr import ui_engine
    from vlsr.design import _read_mapping, system_paths

    fabrics = system_paths()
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
        technologies = [tier.get("technology") for tier in config.get("tiers", []) if isinstance(tier, dict)]
        rows.append({"name": name, "kind": kind, "source": config.get("source"),
                     "memory_technologies": list(dict.fromkeys(t for t in technologies if t))})
    chips = [{"name": chip["id"], "kind": "chip", "summary": chip["summary"],
              **({} if chip["llm_ready"] else {"error": chip["compatibility_note"]})}
             for chip in ui_engine.chip_presets()]
    models = [{key: model[key] for key in ("id", "name", "params_b", "is_moe")} for model in ui_engine.model_list()]
    return {"ok": True, "count": len(rows), "presets": rows, "reference_chips": chips, "models": models}


@_guarded
def vlsr_show_preset(name: str) -> Dict[str, Any]:
    """Return the YAML of one preset or reference chip by name (see vlsr_list_presets)."""
    from vlsr.ui_engine import CHIP_PREFIX, CHIP_SPECS, chip_spec_path

    presets = _presets()
    presets.update({CHIP_PREFIX + chip["spec"]: chip_spec_path(chip["spec"]) for chip in CHIP_SPECS})
    path = presets.get(str(name))
    if path is None:
        close = [known for known in presets if str(name).lower() in known.lower()]
        hint = f"; similar: {', '.join(close[:8])}" if close else ""
        return _error(f"unknown preset {name!r}{hint}", "UnknownPreset")
    return {"ok": True, "name": name, "yaml": path.read_text(encoding="utf-8")}


@_guarded
def vlsr_validate_and_inspect(config_yaml: str, config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Validate a system configuration (YAML text) and report its derived compute, memory, links and cost.

    Relative file references in the configuration resolve against ``config_dir`` (default: the server's
    working directory).
    """
    from vlsr.default_assumptions import inspect_defaults
    from vlsr.design import inspect_config

    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    if _is_chip(data):
        from vlsr.chipspec import runner

        chip, workload = _compiled_chip(_with_chip_defaults(data), root, "fast")
        return {"ok": True, "valid": True, "hardware": _hardware_reference(data), "base": str(chip.spec["base"]),
                **runner.inspect(chip, workload["model"]), "package_area_mm2": None}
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
    return out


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
def vlsr_design(config_yaml: str, thermal_mode: str = "fast", config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate a system and workload configuration (YAML text): throughput, energy, power and feasibility.

    Configuration schema::

        hardware: {extends: <preset or chip:<name> from vlsr_list_presets>}
        workload: {model: <bundled model id, HF id or path>, phase: prefill|decode, batch: <int>, context: <tokens>,
          parallelism: {tp: <int>, pp: <int>}, precision: {weights: bf16, activations: bf16, kv_cache: bf16, compute: bf16}}

    ``thermal_mode``: ``fast`` uses the power-density screen (thermal.model w_per_mm2), ``hotspot`` requires
    the HotSpot junction model, ``as_configured`` keeps the configuration's own choice.

    ``status`` is ``feasible``, ``infeasible`` (e.g. the model does not fit; see ``infeasibility_reasons``),
    ``unverified``, or ``unavailable`` (the stated inputs cannot price the design; see ``reason``).
    ``power_w`` is per active chip (``power_scope``); ``system_power_w`` and ``j_per_token`` cover the system
    named by ``energy_scope``.
    """
    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    thermal = _apply_thermal_mode(data, thermal_mode)
    answer = _design_answer(_evaluate_chip(data, root, thermal_mode) if _is_chip(data) else _evaluate(data, root))
    answer["thermal_mode"] = thermal
    sync = _push_to_ui({"action": "inspect", "config_yaml": _ui_yaml(config_yaml, root)})
    if sync["synced"]:
        answer["ui_sync"] = sync
    return answer


@_guarded
def vlsr_sweep(config_yaml: str, param: str, values: List[Any], thermal_mode: str = "fast",
               config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate one configuration at each value of one setting (a dotted path such as workload.batch).

    Configuration schema (as for vlsr_design)::

        hardware: {extends: <preset or chip:<name> from vlsr_list_presets>}
        workload: {model: <bundled model id, HF id or path>, phase: prefill|decode, batch: <int>, context: <tokens>,
          parallelism: {tp: <int>, pp: <int>}, precision: {weights: bf16, activations: bf16, kv_cache: bf16, compute: bf16}}

    List items in the path are addressed by index or by name, e.g. hardware.tiers.hbm.instances. Each point
    reports its own status; one failing point does not stop the others.
    """
    base = _with_chip_defaults(_parse_config(config_yaml))
    root = _config_dir(config_dir)
    if not isinstance(values, list) or not values:
        return _error("values must be a non-empty list", "ValueError")
    if len(values) > MAX_SWEEP_POINTS:
        return _error(f"at most {MAX_SWEEP_POINTS} values per sweep; got {len(values)}", "ValueError")
    _set_path(copy.deepcopy(base), param, values[0])     # reject an unknown path before evaluating anything
    stated = copy.deepcopy(base)
    thermal = _apply_thermal_mode(base, thermal_mode)
    points = []
    for value in values:
        data = copy.deepcopy(base)
        try:
            _set_path(data, param, value)
            if _is_chip(data):      # a chip takes the thermal mode from its spec, not from hardware.thermal
                data = copy.deepcopy(stated)
                _set_path(data, param, value)
                point = _design_answer(_evaluate_chip(data, root, thermal_mode))
            else:
                point = _design_answer(_evaluate(data, root))
        except Exception as error:      # noqa: BLE001 (one bad point is reported, the sweep continues)
            point = _error(error)
        points.append({"value": value, **point})
    answer = {"ok": True, "param": param, "thermal_mode": thermal, "points": points}
    sync = _push_to_ui({"action": "inspect", "config_yaml": _ui_yaml(config_yaml, root), "stage_tab": "sweep",
                         "sweep": {"param": param, "values": values}})
    if sync["synced"]:
        answer["ui_sync"] = sync
    return answer


@_guarded
def vlsr_floorplan_svg(config_yaml: str, config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Draw the configuration's supplied floorplan (hardware.floorplan) as SVG text, with path lengths. A reference
    chip is evaluated first and drawn as the browser UI draws it."""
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


@_guarded
def vlsr_show_in_ui(mode: str = "compare", chips: Optional[List[str]] = None,
                    model: Optional[str] = None, phase: Optional[str] = None,
                    context: Optional[int] = None, lens: Optional[str] = None,
                    y_metric: Optional[str] = None, config_yaml: Optional[str] = None,
                    stage_tab: Optional[str] = None, sweep_param: Optional[str] = None,
                    sweep_values: Optional[List[Any]] = None,
                    custom_chip_name: Optional[str] = None,
                    custom_chip_yaml: Optional[str] = None) -> Dict[str, Any]:
    """Push a command to the open VLSR browser UI: switch comparison view, inspector tab, or lens."""
    if mode not in ("compare", "inspect"):
        return _error(f"mode must be 'compare' or 'inspect', got {mode!r}", "ValueError")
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
    return {"ok": True, "mode": mode, "ui_sync": sync}


TOOLS = (vlsr_list_presets, vlsr_show_preset, vlsr_validate_and_inspect, vlsr_design, vlsr_sweep,
         vlsr_floorplan_svg, vlsr_show_in_ui)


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
                "energy_scope. A design that cannot hold the workload answers status 'infeasible'; one the "
                "inputs cannot price answers status 'unavailable'. "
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

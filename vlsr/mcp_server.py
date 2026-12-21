"""Model Context Protocol server for VLSR over stdio (``vlsr mcp``).

Six deterministic tools, each returning a JSON object:

* ``vlsr_list_presets()``: installed hardware presets by name.
* ``vlsr_show_preset(name)``: the YAML of one preset.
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


# Outputs

def _summary(result: Dict[str, Any]) -> Dict[str, Any]:
    metrics = result.get("results")
    metrics = metrics if isinstance(metrics, dict) else {}
    out = {key: metrics[key] for key in _SUMMARY_KEYS if key in metrics}
    hardware = result.get("hardware")
    out["kind"] = result.get("kind")
    if isinstance(hardware, dict) and hardware.get("name"):
        out["hardware"] = hardware["name"]
    if metrics.get("dynamic_energy") is not None:
        out["dynamic_energy"] = metrics["dynamic_energy"]
    if result.get("option_overrides"):
        out["option_overrides"] = result["option_overrides"]
    return out


def _evaluate(data: Dict[str, Any], root: Path) -> Dict[str, Any]:
    from vlsr.design import evaluate_config
    from vlsr.process_nodes import ProcessCapabilityError

    try:
        return evaluate_config(data, config_dir=root)
    except ProcessCapabilityError as error:
        return {"kind": "unavailable", "results": {"feasible": None},
                "unavailable": {"field": error.field, "reason": error.reason}}


def _design_answer(result: Dict[str, Any]) -> Dict[str, Any]:
    if result.get("kind") == "unavailable":
        return {"ok": True, "feasible": None, "status": "unavailable", **result["unavailable"]}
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
    """List installed hardware presets: fabric reference classes, exploratory templates and rate presets."""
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
    return {"ok": True, "count": len(rows), "presets": rows}


@_guarded
def vlsr_show_preset(name: str) -> Dict[str, Any]:
    """Return the YAML of one preset by name (see vlsr_list_presets)."""
    presets = _presets()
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
    result = inspect_defaults(lambda: inspect_config(data, config_dir=root))
    out: Dict[str, Any] = {"ok": True, "valid": True}
    fabric = result.get("fabric")
    if isinstance(fabric, dict):
        out["hardware"] = fabric.get("name")
    out.update({key: result[key] for key in _INSPECT_KEYS if key in result})
    defaults = result.get("default_assumptions")
    if isinstance(defaults, dict):
        out["default_assumptions"] = sorted(defaults)
    return out


@_guarded
def vlsr_design(config_yaml: str, thermal_mode: str = "fast", config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate a system and workload configuration (YAML text): throughput, energy, power and feasibility.

    ``thermal_mode``: ``fast`` uses the power-density screen (thermal.model w_per_mm2), ``hotspot`` requires
    the HotSpot junction model, ``as_configured`` keeps the configuration's own choice.
    """
    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    thermal = _apply_thermal_mode(data, thermal_mode)
    answer = _design_answer(_evaluate(data, root))
    answer["thermal_mode"] = thermal
    sync = _push_to_ui({"action": "inspect", "config_yaml": config_yaml})
    if sync["synced"]:
        answer["ui_sync"] = sync
    return answer


@_guarded
def vlsr_sweep(config_yaml: str, param: str, values: List[Any], thermal_mode: str = "fast",
               config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate one configuration at each value of one setting (a dotted path such as workload.batch).

    List items in the path are addressed by index or by name, e.g. hardware.tiers.hbm.instances. Each point
    reports its own status; one failing point does not stop the others.
    """
    base = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    if not isinstance(values, list) or not values:
        return _error("values must be a non-empty list", "ValueError")
    if len(values) > MAX_SWEEP_POINTS:
        return _error(f"at most {MAX_SWEEP_POINTS} values per sweep; got {len(values)}", "ValueError")
    _set_path(copy.deepcopy(base), param, values[0])     # reject an unknown path before evaluating anything
    thermal = _apply_thermal_mode(base, thermal_mode)
    points = []
    for value in values:
        data = copy.deepcopy(base)
        try:
            _set_path(data, param, value)
            point = _design_answer(_evaluate(data, root))
        except Exception as error:      # noqa: BLE001 (one bad point is reported, the sweep continues)
            point = _error(error)
        points.append({"value": value, **point})
    answer = {"ok": True, "param": param, "thermal_mode": thermal, "points": points}
    sync = _push_to_ui({"action": "inspect", "config_yaml": config_yaml, "stage_tab": "sweep",
                         "sweep": {"param": param, "values": values}})
    if sync["synced"]:
        answer["ui_sync"] = sync
    return answer


@_guarded
def vlsr_floorplan_svg(config_yaml: str, config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Draw the configuration's supplied floorplan (hardware.floorplan) as SVG text, with path lengths."""
    from vlsr.cli import _floorplan_svg_result
    from vlsr.default_assumptions import inspect_defaults
    from vlsr.design import inspect_config

    data = _parse_config(config_yaml)
    root = _config_dir(config_dir)
    result = inspect_defaults(lambda: inspect_config(data, config_dir=root))
    result.setdefault("hardware", result.get("fabric"))
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "floorplan.svg"
        _floorplan_svg_result(path, result)
        svg = path.read_text(encoding="utf-8")
    answer = {"ok": True, "svg": svg, "bytes": len(svg.encode("utf-8"))}
    sync = _push_to_ui({"action": "inspect", "config_yaml": config_yaml, "stage_tab": "floorplan"})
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


INSTRUCTIONS = ("VLSR: time and energy of AI workloads on hardware described in YAML. Start with "
                "vlsr_list_presets and vlsr_show_preset; give vlsr_design a configuration with hardware and "
                "workload sections. Relative paths in a configuration resolve against config_dir. "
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
    except ImportError:
        print(f"vlsr mcp: {INSTALL_HINT}", file=sys.stderr)
        return 1
    server.run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

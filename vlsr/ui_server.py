"""The workbench server: a FastAPI app behind the local ``ui`` command and the hosted demo.

Run locally with ``python -m vlsr.ui_server`` (or the ``ui`` command), or serve ``vlsr.ui_server:app``
with any ASGI server. ``VLSR_HOSTED=1`` turns on the hosted guardrails: a per-request time limit, smaller
request limits, no local preset storage, no MCP-to-browser bridge (its commands reach every open page), no file
references outside the bundled data, and heavy verification only where its tools are installed.

Environment:
  VLSR_HOSTED            1 for the hosted demo
  VLSR_REQUEST_TIMEOUT_S hosted per-request limit in seconds (default 120)
  VLSR_WORKERS           evaluation worker processes (default min(12, cores - 1))
  VLSR_PRESETS_DIR       where local presets are saved (default ~/.vlsr/presets)
  VLSR_NO_DISCOVERY      1 leaves ~/.vlsr/ui_server.json alone, so CLI and MCP commands do not find this server
  VLSR_CORS_ORIGINS      comma-separated extra origins allowed to call the API (a dev server)
  OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY  optional language-model keys for the prompt and extractors
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import importlib.util
import json
import math
import yaml
import os
import re
import shutil
import signal
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, List, Optional
import threading as _threading

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from vlsr import overview
from vlsr import model_import, ui_engine as E
from vlsr._resources import distribution_version
from vlsr.ui_compiler import compile_prompt, llm_configured, llm_json, provider_for
from vlsr.ui_extract import ExtractError, extract, merge_llm_values, safe_filename
from vlsr.user_state import discovery_file as _discovery_file, live_server as _live_server
from workloads.hub import HubReferenceError, parse_hub_reference

STATIC_DIR = Path(__file__).resolve().parent / "ui_static"
DOCKER_COMMAND = "docker build --target full -t vlsr:full . && docker run --rm -p 127.0.0.1:8000:8000 vlsr:full ui"
CLI_NAME = "vlsr"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024
HOSTED_JSON_BYTES = 256 * 1024      # a JSON request body on the hosted workbench; a configuration is a few KB
EXTRACT_TIMEOUT_S = 60
IMPORT_TIMEOUT_S = 75               # a model import makes at most three bounded requests
HOSTED_BODY_TIMEOUT_S = 60          # to receive one request body, plus the time its size limit takes at the rate below;
HOSTED_BODY_BYTES_PER_S = 64 * 1024     # a slower sender holds a connection and its memory


def _carriable(value: Any) -> Any:
    """``value`` as JSON can carry it: a number that is not finite is null, broken Unicode is replaced."""
    if isinstance(value, dict):
        return {_carriable(k) if isinstance(k, str) else k: _carriable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_carriable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value.bit_length() <= 1024 else None
    return value.encode("utf-8", "replace").decode("utf-8") if isinstance(value, str) else value


class SafeJSONResponse(JSONResponse):
    """JSON that echoes a request's odd values (NaN, an unpaired surrogate) without failing."""

    def render(self, content: Any) -> bytes:
        try:
            return super().render(content)
        except ValueError:          # includes UnicodeEncodeError
            return super().render(_carriable(content))


# ----------------------------------------------------------------------------------------------------------------
# Starter scenes: each evaluates offline against the bundled models (checked by the test suite).
# ----------------------------------------------------------------------------------------------------------------

STARTER_SCENES: List[Dict[str, Any]] = [
    {
        "id": "flagship_qwen3_decode",
        "title": "Qwen3-8B Decode: HBM3 vs Direct-Bonded DRAM",
        "prompt": "Compare HBM3 vs direct-bonded DRAM for Qwen3-8B decode across batch 1 to 64",
        "description": "See where memory bandwidth, logic intake, and thermal limits bind as batch grows.",
        "config_yaml": ("hardware:\n  extends: fabric_hbm\nworkload:\n  model: qwen3_8b\n  phase: decode\n"
                        "  batch: 1\n  context: 4096\n  parallelism:\n    tp: 4\n"),
        "compare_config_yaml": ("hardware:\n  extends: fabric_direct_dram\nworkload:\n  model: qwen3_8b\n"
                                "  phase: decode\n  batch: 1\n  context: 4096\n  parallelism:\n    tp: 4\n"),
        "sweep_param": "workload.batch",
        "sweep_values": [1, 2, 4, 8, 16, 32, 64],
    },
    {
        "id": "moe_speculative_prefetch",
        "title": "Qwen4-35B-A3B MoE: Speculative Expert Prefetch",
        "prompt": "Qwen4 MoE decode on HBM with speculative expert prefetch at hit rate 80%, batch 8",
        "description": "Prefetch routed experts into SRAM ahead of use; wasted bytes still occupy HBM time.",
        "config_yaml": ("hardware:\n  extends: fabric_hbm\nworkload:\n  model: qwen4_35b_a3b\n  phase: decode\n"
                        "  batch: 8\n  context: 4096\n  parallelism:\n    tp: 4\noptions:\n  weight_prefetch:\n"
                        "    speculate_gathers: true\n    hit_rate: 0.8\n"),
        "sweep_param": "options.weight_prefetch.hit_rate",
        "sweep_values": [0.6, 0.8, 1.0],
    },
    {
        "id": "bf16_folded_mesh_prefill",
        "title": "BF16 64×64 Gemmini Mesh: Fold Pipelining",
        "prompt": "Llama 1B prefill on a BF16 64x64 mesh with 4 arrays and pipelined folds",
        "description": "How much of the array's fold overhead pipelining recovers, and what binds next.",
        "config_yaml": ("hardware:\n  extends: fabric_hbm\n  logic:\n    array_count: 4\n    formats: [bf16]\n"
                        "    matrix_rows: 64\n    matrix_columns: {bf16: 64}\n    fold_pipelining: pipelined\n"
                        "workload:\n  model: llama3_2_1b\n  phase: prefill\n"
                        "  precision: {weights: bf16, activations: bf16, kv_cache: bf16, compute: bf16}\n"
                        "  batch: 1\n  context: 512\n  parallelism:\n    tp: 4\n"),
        "sweep_param": "hardware.logic.fold_pipelining",
        "sweep_values": ["none", "double_buffered", "pipelined"],
    },
    {
        "id": "wafer_sram_decode",
        "title": "Llama-3.2-1B on Wafer-Scale SRAM",
        "prompt": "Llama 1B decode on a wafer-scale SRAM fabric, context 1024",
        "description": "Weights live in SRAM: the binding limit moves from memory pins to the wafer network.",
        "config_yaml": ("hardware:\n  extends: fabric_wafer_sram\nworkload:\n  model: llama3_2_1b\n"
                        "  phase: decode\n  batch: 1\n  context: 1024\n  parallelism:\n    tp: 4\n"),
        "sweep_param": "workload.context",
        "sweep_values": [512, 1024, 2048, 4096],
    },
]


# ----------------------------------------------------------------------------------------------------------------
# SSE event bus for MCP-to-browser bridge
# ----------------------------------------------------------------------------------------------------------------

_sse_subscribers: List[asyncio.Queue] = []
_sse_lock = _threading.Lock()
_sse_seq = 0


# A command reaches every open page, so a server with visitors who do not know each other has no bridge.
BRIDGE_DISABLED = "the live UI bridge is disabled on the hosted workbench; run the workbench locally to use it"


def _sse_publish(event: Dict[str, Any]) -> int:
    global _sse_seq
    with _sse_lock:
        _sse_seq += 1
        seq = _sse_seq
    payload = json.dumps(_carriable({**event, "seq": seq}))
    with _sse_lock:
        for q in _sse_subscribers:
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass
    return seq


class UICommand(BaseModel):
    action: str
    config_yaml: Optional[str] = None
    stage_tab: Optional[str] = None
    sweep: Optional[Dict[str, Any]] = None
    chips: Optional[List[str]] = None
    model: Optional[str] = None
    phase: Optional[str] = None
    context: Optional[int] = None
    lens: Optional[str] = None
    y_metric: Optional[str] = None
    custom_chip: Optional[Dict[str, str]] = None
    title: Optional[str] = None


# ----------------------------------------------------------------------------------------------------------------
# Request models
# ----------------------------------------------------------------------------------------------------------------

class EvaluateRequest(BaseModel):
    config_yaml: str
    field_origins: Dict[str, str] = Field(default_factory=dict)
    include_sensitivity: bool = True
    include_floorplan: bool = True
    include_memory_table: bool = True
    thermal_mode: str = "fast"
    # Evaluate the fixes offered for an infeasible design and keep only those that make it run.
    check_fixes: bool = False
    previous_config_yaml: Optional[str] = None




# The comparison's designs when the engine cannot evaluate the reference chips (see default_frontier_chips).
FALLBACK_FRONTIER_CHIPS = [
    {"id": "fabric_hbm", "name": "HBM3 Fabric (45 nm)", "short": "HBM3 Fabric"},
    {"id": "fabric_direct_dram", "name": "Direct-Bonded DRAM (45 nm)", "short": "Direct DRAM"},
    {"id": "fabric_hbm_hybrid_cache", "name": "HBM3 + Hybrid Cache (45 nm)", "short": "HBM3 + Cache"},
    {"id": "fabric_edge", "name": "Edge LPDDR Fabric (45 nm)", "short": "Edge LPDDR"},
    {"id": "amd_mi300x", "name": "AMD Instinct MI300X", "short": "MI300X"},
]
# Our reference chips stand for the 45 nm node by default: the fabric_* templates load one weight row per cycle and have
# one vector bank per array, which made every 45 nm card look bound by its matrix arrays whatever its memory was.
DEFAULT_REFERENCE_CHIPS = ("chip:nw45_vlsr_realistic", "chip:nw45_vlsr2", "chip:nw45_vlsr3")


def default_frontier_chips() -> List[Dict[str, str]]:
    """The reference 45 nm chips this engine can evaluate plus the MI300X; the fabric templates when it has none."""
    ready = {p["id"]: p for p in E.chip_presets() if p["llm_ready"]}
    chips = [{k: ready[c][k] for k in ("id", "name", "short")} for c in DEFAULT_REFERENCE_CHIPS if c in ready]
    return chips + FALLBACK_FRONTIER_CHIPS[-1:] if chips else list(FALLBACK_FRONTIER_CHIPS)


# The number formats a design of ours can be shown in, as ``chip:NAME@FORMAT``: names of vlsr.number_formats.CHOICES, with what the app calls them.
CHIP_FORMATS = {"bf16": "BF16 weights and activations", "mxfp8": "MXFP8 weights and activations", "fp8": "FP8 weights and activations", "int4": "INT4 weights, INT8 activations",
                "nvfp4": "NVFP4 weights and activations", "mxfp4": "MXFP4 weights and activations"}
QUALITY_MODEL = "qwen4_35b_a3b"         # the model every statement in vlsr.number_formats.QUALITY is about


def chip_formats() -> List[Dict[str, Any]]:
    """The formats with what is known of a model's quality in each: measured, the reference, or not verified. The first is the one the chip files state."""
    from vlsr.number_formats import QUALITY

    def known(name):
        text = QUALITY[name]
        return {"status": next((s for s in ("measured", "reference") if text.startswith(s)), "unverified"), "text": text, "model": QUALITY_MODEL}
    return [{"id": "", "label": "INT8 weights and activations", "quality": known("baseline")}] + [{"id": k, "label": v, "quality": known(k)} for k, v in CHIP_FORMATS.items()]


def run_format_point(cfg: Dict[str, Any], choice: str, root: str) -> Dict[str, Any]:
    """One of our chips in another number format, by vlsr.number_formats. Runs inside a worker process, one task at a time.

    A block format holds a fraction of a bit for its scales and the tile mapper takes whole bits, so its result is the one with the bits rounded up, beside the one with them rounded down."""
    import dataclasses

    from vlsr import number_formats as F
    fmts = F.CHOICES[choice][1]

    def at(f):
        F.LAST.clear()
        with F.scope(f):
            return E.run_point(cfg, "fast", root)
    if fmts.cells not in F.BLOCK or choice == "fp8":            # FP8 has one scale for a tensor: whole bits already
        out = at(fmts)
    else:
        out, low = at(dataclasses.replace(fmts, block_bits="ceil")), at(dataclasses.replace(fmts, block_bits="floor"))
        if out.get("feasible") is not False and low.get("feasible") is not False:
            out["format_other"] = {"tokens_per_s": low["tokens_per_s"], "j_per_token": low["j_per_token"]}
    mesh = dict(F.LAST)
    if mesh and out.get("feasible") is not False:
        arrays = (E.design_snapshot(out).get("area_breakdown") or {}).get("array_count")
        if arrays:
            out["format_array_mm2"] = arrays * (mesh["mesh_area_mm2_per_array"] - mesh["baseline"]["area_mm2"])
    return out


async def evaluate_format(state: "State", config_yaml: str, choice: str) -> Dict[str, Any]:
    """The answer of ``evaluate_config`` for one of our chips in another number format."""
    def launch():
        _, resolved, filled, resolved_yaml, cfg = _prepare(state, config_yaml)
        key = f"{E.cache_key(resolved_yaml, 'fast')}@{choice}"
        known = state.engine.cached(key)
        return resolved, filled, key, known, None if known else _track(state.engine._start(run_format_point, (cfg, choice, str(E.repo_root())), {}, key=key))
    resolved, filled, key, summary, future = await asyncio.to_thread(launch)
    if summary is None:
        summary = await _await(future, state.eval_timeout)
    return {**await asyncio.to_thread(build_response, summary, resolved, filled, None, {}, "fast", key), "format_other": summary.get("format_other"), "format_array_mm2": summary.get("format_array_mm2")}


def known_results() -> List[Dict[str, Any]]:
    """Results of past engine runs kept in the repository: the app shows them until its own run is done, and says so. Our chips from the evidence bundles, while the chip file
    is still the one that was run; chips for sale from the record behind docs/results/headline_numbers.md, each in the format its model was released in."""
    from vlsr._resources import resource_path
    out = []
    for path in sorted(resource_path("bundles").glob("*/bundle.json")):
        try:
            b = json.loads(path.read_text(encoding="utf-8"))
            of, value = b["experiment"], {q["quantity"]: q["value"] for q in b["quantities"]}
            chip = resource_path("examples", "chips", f"{of['chip']}.yaml")
            if chip.read_bytes() != (path.parent / b["chip"]["file"]).read_bytes():
                continue
            out.append({"chip": E.CHIP_PREFIX + of["chip"], "model": of["model"], "phase": of["phase"], "context": of["context"], "batch": of["batch"], "tokens_per_s": value["tokens_per_s"],
                        "j_per_token": value["j_per_token"], "power_w": value["power_w"], "die_area_mm2": b["area"][0]["area_mm2"], "formats": E.formats_label(b["model"]["formats"])})
        except (OSError, ValueError, KeyError, IndexError):
            continue
    try:
        for key, r in json.loads(resource_path("repro", "headline_gpus.json").read_text(encoding="utf-8")).items():
            chip, model, phase, batch, context = key.split("|")
            if phase in ("decode", "prefill"):
                out.append({"chip": chip, "model": model, "phase": phase, "context": int(context), "batch": int(batch), "tokens_per_s": r["tokens_per_s"], "j_per_token": r["j_per_token"],
                            "power_w": r["power_w"], "die_area_mm2": None, "formats": E.formats_label(r["formats"])})
    except (OSError, ValueError, KeyError):
        pass
    return out


def __getattr__(name: str):
    # Resolved on first use, not at import: it compiles the chip specs, and every spawned worker imports this module.
    if name == "DEFAULT_FRONTIER_CHIPS":
        return default_frontier_chips()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FrontierRequest(BaseModel):
    model: str = "qwen3_8b"
    phase: str = "decode"
    context: int = 4096
    tp: int = 4
    batches: List[int] = Field(default_factory=lambda: [1, 4, 16, 64])
    chips: Optional[List[str]] = None
    custom_chip_name: Optional[str] = None
    custom_chip_yaml: Optional[str] = None


class SweepRequest(BaseModel):
    config_yaml: str
    param: str
    values: List[Any]
    compare_config_yaml: Optional[str] = None
    thermal_mode: str = "fast"


class CompileRequest(BaseModel):
    prompt: str
    current_config_yaml: Optional[str] = None
    provider: str = "auto"
    api_key: Optional[str] = None
    model: Optional[str] = None
    validate_config: bool = Field(True, alias="validate")


class VerifyRequest(BaseModel):
    config_yaml: str
    backend: str = "hotspot"


class ImportModelRequest(BaseModel):
    source: str = Field(max_length=4096)


class ImportConfigRequest(BaseModel):
    text: str = Field(max_length=1_000_000)
    name: str = Field("", max_length=200)


VERILOG = "This is Verilog: a circuit, not a chip. In Circuits it goes into a multiply-add cell, is laid out and measured, and the chip is priced with it"


def _is_verilog(name: str, data: bytes) -> bool:
    text = data[:200_000].decode("utf-8", "replace")
    return bool(re.search(r"\.s?vh?$", name, re.I) or re.search(r"^\s*(module|package|interface)\s+\w+[\s\S]*^\s*end\1\b", text, re.M))


class LocalPresetRequest(BaseModel):
    name: str
    kind: str = "hardware"
    yaml: Optional[str] = None
    content: Optional[str] = None


# ----------------------------------------------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------------------------------------------

class State:
    def __init__(self, *, hosted: bool, engine: Optional[E.Engine], presets_dir: Optional[Path],
                 static_dir: Optional[Path]):
        self.hosted = hosted
        self.engine = engine or E.Engine()
        self.presets_dir = None if hosted else (presets_dir or Path(
            os.environ.get("VLSR_PRESETS_DIR") or Path.home() / ".vlsr" / "presets"))
        self.static_dir = static_dir or STATIC_DIR
        self.request_timeout = float(os.environ.get("VLSR_REQUEST_TIMEOUT_S") or 120)
        self.eval_timeout = self.request_timeout if hosted else float(os.environ.get("VLSR_EVAL_TIMEOUT_S") or 900)
        self.max_sweep = 12 if hosted else 32
        self.max_chips = 12 if hosted else 64
        self.max_json_bytes = HOSTED_JSON_BYTES if hosted else MAX_UPLOAD_BYTES
        self._backends: Optional[Dict[str, bool]] = None
        # Calls to a language model wait on somebody else's server, so they do not take the threads evaluations need.
        self.llm_threads = cf.ThreadPoolExecutor(max_workers=8, thread_name_prefix="vlsr-llm")

    def backends(self) -> Dict[str, bool]:
        if self._backends is None:
            status = {"core": True, "hotspot": False, "accelforge": False, "ramulator": False,
                      "ngspice": shutil.which("ngspice") is not None}
            try:
                from vlsr import backends

                status["hotspot"] = bool(backends.hotspot_installed())
                status["ramulator"] = bool(backends.is_available("memory", "ramulator"))
            except Exception:
                pass
            try:
                status["accelforge"] = importlib.util.find_spec("accelforge") is not None
            except (ImportError, ValueError):
                status["accelforge"] = False
            self._backends = status
        return self._backends


def _error(status: int, message: str, **extra) -> JSONResponse:
    return SafeJSONResponse(status_code=status, content={"ok": False, "error": E.plain_error(message), **extra})


class _RequestWork:
    """The pool work one request started. Closing it, when the request is answered or timed out, stops what is left."""

    def __init__(self) -> None:
        self._futures: List[cf.Future] = []
        self._lock = _threading.Lock()
        self.closed = False

    def add(self, future: cf.Future) -> cf.Future:
        with self._lock:
            self._futures.append(future)
            closed = self.closed
        if closed:          # submitted from a thread that outlived the request
            future.cancel()
        return future

    def close(self) -> None:
        with self._lock:
            self.closed = True
            futures, self._futures = self._futures, []
        for future in futures:
            future.cancel()


_WORK: ContextVar[Optional[_RequestWork]] = ContextVar("vlsr_request_work", default=None)


def _track(future: cf.Future) -> cf.Future:
    work = _WORK.get()
    return future if work is None else work.add(future)


async def _await(future: cf.Future, timeout: float, what: str = "evaluation"):
    """The result of this request's own future; giving up on it leaves other requests for the same point alone."""
    try:
        return await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)
    except asyncio.CancelledError:
        work = _WORK.get()
        if work is None or not work.closed:
            raise           # this task itself was cancelled
    except (asyncio.TimeoutError, E.EvaluationStopped):
        future.cancel()
    except E.WorkerCrashed as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    raise HTTPException(status_code=504, detail=f"{what} exceeded {timeout:.0f} s; run it locally with "
                                                f"'{CLI_NAME} design' or narrow the request")


class _BodyLimit:
    """Refuse an oversized request body with 413, and one that arrives too slowly with 408, before a handler sees it."""

    def __init__(self, app, limit_for, timeout_s: Optional[float] = None):
        self.app, self.limit_for, self.timeout_s = app, limit_for, timeout_s

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        limit = self.limit_for(scope["path"])
        refused = _error(413, f"request body larger than {limit // 1024:,} KB")
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            return await refused(scope, receive, send)
        body, more = bytearray(), True
        loop = asyncio.get_running_loop()
        allowed_s = None if self.timeout_s is None else self.timeout_s + limit / HOSTED_BODY_BYTES_PER_S
        deadline = None if allowed_s is None else loop.time() + allowed_s
        while more:         # a chunked body declares no length
            try:
                message = await asyncio.wait_for(receive(), None if deadline is None else deadline - loop.time())
            except asyncio.TimeoutError:
                return await _error(408, f"the request body took more than {allowed_s:.0f} s to arrive")(
                    scope, receive, send)
            if message["type"] == "http.disconnect":
                return None
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > limit:
                return await refused(scope, receive, send)
        whole: Optional[Dict[str, Any]] = {"type": "http.request", "body": bytes(body), "more_body": False}

        async def replay():
            nonlocal whole
            message, whole = whole, None
            return message if message is not None else await receive()

        return await self.app(scope, replay, send)


def _prepare(state: State, config_yaml: str):
    config = E.parse_config(config_yaml)
    resolved, filled = E.resolve(config)
    resolved_yaml = E.dump_yaml(resolved)
    cfg = E.evaluation_config(resolved, hosted=state.hosted, local_dir=state.presets_dir)
    return config, resolved, filled, resolved_yaml, cfg


def _submit(state: State, resolved_yaml: str, cfg, thermal_mode: str, **flags) -> cf.Future:
    return _track(state.engine.submit(E.cache_key(resolved_yaml, thermal_mode), cfg, thermal_mode, **flags))


def _submit_perturbations(state: State, resolved, thermal_mode: str) -> List[Any]:
    perturbed = []
    for path, value, note in E.perturbations(resolved):
        variant = E.with_value(resolved, path, value)
        variant_yaml = E.dump_yaml(variant)
        try:
            variant_cfg = E.evaluation_config(variant, hosted=state.hosted, local_dir=state.presets_dir)
        except E.ConfigError:
            continue
        perturbed.append((path, note, _submit(state, variant_yaml, variant_cfg, thermal_mode)))
    return perturbed


def _launch_evaluation(state: State, req: EvaluateRequest):
    """Parse, resolve and submit one evaluation (and its sensitivity variants).

    This is synchronous CPU work (YAML parsing, preset resolution, and on a cache upgrade the memory table and
    floorplan rendering inside ``Engine.submit``), so callers run it off the event loop.
    """
    _, resolved, filled, resolved_yaml, cfg = _prepare(state, req.config_yaml)
    key = E.cache_key(resolved_yaml, req.thermal_mode)
    main = _submit(state, resolved_yaml, cfg, req.thermal_mode, memory_table=req.include_memory_table,
                   floorplan=req.include_floorplan)
    perturbed = _submit_perturbations(state, resolved, req.thermal_mode) if req.include_sensitivity else []
    return resolved, filled, key, main, perturbed


def _previous_resolved(previous_config_yaml: Optional[str]):
    if not previous_config_yaml:
        return None
    try:
        return E.resolve(E.parse_config(previous_config_yaml))[0]
    except E.ConfigError:
        return None


async def evaluate_config(state: State, req: EvaluateRequest) -> Dict[str, Any]:
    """Evaluate one request without blocking the event loop.

    Preparation, submission and response building run in worker threads (``asyncio.to_thread``) and the
    evaluation itself in the engine's pool, so ``/api/ui/status`` and ``/api/ui/command`` stay responsive while a
    frontier of evaluations is in flight.
    """
    if req.thermal_mode not in E.THERMAL_MODES:
        raise E.ConfigError(f"thermal_mode must be one of {E.THERMAL_MODES}")
    started = time.perf_counter()
    resolved, filled, key, main, perturbed = await asyncio.to_thread(_launch_evaluation, state, req)
    summary = await _await(main, state.eval_timeout)
    sensitivity: Dict[str, Any] = {}
    if summary.get("feasible") is not False:
        for path, note, future in perturbed:
            try:
                other = await _await(future, state.eval_timeout)
            except HTTPException:
                continue
            category = other.get("infeasible_category")
            pct, label = E.impact(summary.get("tokens_per_s"), other.get("tokens_per_s"),
                                  other.get("feasible") is not False, category)
            sensitivity[path] = (pct, f"{note}: {label}", category)
    else:
        for _, _, future in perturbed:
            future.cancel()

    def respond():
        previous = _previous_resolved(req.previous_config_yaml)
        return build_response(summary, resolved, filled, req.field_origins, sensitivity, req.thermal_mode,
                              key, previous)

    response = await asyncio.to_thread(respond)
    if req.check_fixes and response["feasibility_fixes"]:
        response["feasibility_fixes"] = await _working_fixes(state, resolved, summary, req.thermal_mode)
    response["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    return response


async def _working_fixes(state: State, resolved, summary, thermal_mode: str) -> List[Dict[str, Any]]:
    """For each kind of change, the smallest step that makes the design run. Their results stay cached for the click."""
    def launch():
        runs = []
        for steps in E.fix_candidates(resolved, summary):
            row = []
            for fix in steps:
                variant = E.with_patch(resolved, fix["patch"])
                try:
                    cfg = E.evaluation_config(variant, hosted=state.hosted, local_dir=state.presets_dir)
                except E.ConfigError:
                    continue
                row.append((fix, _submit(state, E.dump_yaml(variant), cfg, thermal_mode)))
            runs.append(row)
        return runs

    async def first_working(row):
        for fix, future in row:
            try:
                result = await _await(future, state.eval_timeout)
            except HTTPException:
                continue
            if result.get("feasible") is not False:
                return fix
        return None

    fixes = await asyncio.gather(*(first_working(row) for row in await asyncio.to_thread(launch)))
    return [fix for fix in fixes if fix]


def _cli_command(resolved: Dict[str, Any]) -> str:
    if not E.is_chip(resolved):
        return f"{CLI_NAME} design config.yaml --offline"
    workload = E.cli_config(resolved)["workload"]
    spec = resolved["hardware"]["extends"][len(E.CHIP_PREFIX):]
    return (f"{CLI_NAME} roofline {workload['model']} examples/chips/{spec}.yaml --phase {workload['phase']} "
            f"--batch {workload['batch']} --context {workload['context']}")


def build_response(summary, resolved, filled, field_origins, sensitivity, thermal_mode, key, previous=None):
    feasible = summary.get("feasible")
    origins = {**{p: "inferred" for p in filled}, **(field_origins or {})}
    response: Dict[str, Any] = {
        "ok": True,
        "cache_key": key,
        "cached": bool(summary.get("cached")),
        "elapsed_ms": summary.get("elapsed_ms"),
        "evaluator_ms": summary.get("elapsed_ms"),
        "thermal_mode": thermal_mode,
        "feasible": feasible is not False,
        "refusal_reason": summary.get("refusal_reason") if feasible is False else None,
        "infeasible_reason": summary.get("infeasible_reason") if feasible is False else None,
        "infeasible_category": summary.get("infeasible_category") if feasible is False else None,
        "error_type": summary.get("error_type"),
        "feasibility_fixes": E.feasibility_fixes(resolved, summary),
        "resolved_yaml": E.dump_yaml(resolved),
        "diff_lines": E.diff_lines(previous, resolved) if previous is not None else [
            f"+ {p}: {E._fmt(E.get_path(resolved, p))}" for p in filled],
        "cli_command": _cli_command(resolved),
        "cli_yaml": E.dump_yaml(E.cli_config(resolved)),
        "field_origins": origins,
    }
    if feasible is False:
        response.update(headline=None, binding_chain=[], energy_breakdown=[],
                        assumptions_card=E.assumptions_card(resolved, origins, summary, {}, filled),
                        precision=E.precision_card(resolved, summary), provenance=[], floorplan_svg=None, memory_table=summary.get("memory_table") or [],
                        raw_summary={k: summary.get(k) for k in ("error_type", "infeasible_reason", "infeasible_category")})
        return response
    response.update(
        headline=E.headline(summary, thermal_mode),
        binding_chain=E.binding_chain(summary, resolved),
        energy_breakdown=E.energy_breakdown(summary, resolved),
        precision=E.precision_card(resolved, summary),
        assumptions_card=E.assumptions_card(resolved, origins, summary, sensitivity, filled),
        provenance=E.provenance(summary, resolved),
        floorplan_svg=summary.get("floorplan_svg"),
        thermal_svg=summary.get("thermal_svg"),
        memory_table=summary.get("memory_table") or [],
        raw_summary={k: summary.get(k) for k in (
            "tokens_per_s", "j_per_token", "power_w", "system_power_w", "installed_chips", "installed_power_w", "installed_j_per_token", "power_on_die_w", "power_density_w_mm2", "step_time_s",
            "throttle_factor", "chips", "batch", "seq_len", "phase", "time_by_component", "thermal",
            "cost_usd", "metrics_scope", "evidence_status", "warnings", "diagnostics", "memory_residency",
            "logic", "dies", "package_area_mm2", "memory", "has_floorplan", "floorplan_geometry",
            "network_topology")} | ({"memory_note": summary["memory_note"]} if summary.get("memory_note") else {}) | (
                {"sampler_note": summary["sampler_note"]} if summary.get("sampler_note") else {}) | {
            "snapshot": E.design_snapshot(summary),
            "cost_basis": "Installed hardware cost amortized over 3 years at full utilization plus "
                          "electricity at USD 0.10/kWh; an estimate for comparing designs.",
        },
    )
    return response


# ----------------------------------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------------------------------

def _hostname(authority: str) -> str:
    from urllib.parse import urlsplit
    try:
        return (urlsplit(f"//{authority}").hostname or "").lower()
    except ValueError:
        return ""


def _is_address(name: str) -> bool:
    from ipaddress import ip_address
    try:
        ip_address(name)
        return True
    except ValueError:
        return False


class _OwnPagesOnly:
    """On your own machine the workbench answers its own page and programs, not other web sites open in the same browser.

    A site can point a name of its own at 127.0.0.1 and then read and write here as if it were this page, so a request must name this machine: localhost, an IP address, or a
    name in VLSR_ALLOWED_HOSTS (comma separated, for a proxy). And a site can send a request without reading the answer, so one that a browser says comes from another
    origin is refused too."""

    def __init__(self, app, origins=frozenset()):
        self.app, self.origins = app, origins
        self.names = {"localhost", "testserver"} | {n.strip().lower() for n in os.environ.get("VLSR_ALLOWED_HOSTS", "").split(",") if n.strip()}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host, origin = headers.get("host", ""), headers.get("origin")
        name = _hostname(host)
        why = None
        if not (name in self.names or _is_address(name)):
            why = f"this workbench does not answer to the name {name[:80] or 'given'}: open it as localhost, or name it in VLSR_ALLOWED_HOSTS"
        elif origin and origin not in self.origins and origin.split("://", 1)[-1].lower() != host.lower():
            why = "the request comes from another web site"
        if why:
            return await _error(403, why)(scope, receive, send)
        return await self.app(scope, receive, send)


def create_app(*, hosted: Optional[bool] = None, engine: Optional[E.Engine] = None,
               presets_dir: Optional[Path] = None, static_dir: Optional[Path] = None,
               warm: bool = False) -> FastAPI:
    hosted = (os.environ.get("VLSR_HOSTED", "") not in ("", "0", "false")) if hosted is None else hosted
    state = State(hosted=hosted, engine=engine, presets_dir=presets_dir, static_dir=static_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warm:
            state.engine.warm()
            await asyncio.to_thread(E.all_presets)          # it compiles our chip files, two seconds that the first page would wait for
            app.state.workbench.warm()
        yield
        app.state.stack_runner.stop()
        app.state.workbench.stop()
        state.engine.shutdown()

    app = FastAPI(title="VLSR Workbench", version=distribution_version(), lifespan=lifespan,
                  default_response_class=SafeJSONResponse)
    app.state.vlsr = state
    origins = [o.strip() for o in os.environ.get("VLSR_CORS_ORIGINS", "").split(",") if o.strip()]
    if not hosted:
        origins += ["http://localhost:5173", "http://127.0.0.1:5173"]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # The verification stream outlives this function and stops its own work.
        if not request.url.path.startswith("/api/") or request.url.path == "/api/verify":
            return await call_next(request)
        work = _RequestWork()
        token = _WORK.set(work)
        try:
            return await asyncio.wait_for(call_next(request), timeout=state.request_timeout if hosted else None)
        except asyncio.TimeoutError:
            return _error(504, f"request exceeded the hosted limit of {state.request_timeout:.0f} s; run the "
                               f"workbench locally for long jobs: {DOCKER_COMMAND}")
        finally:
            _WORK.reset(token)
            work.close()

    if not hosted:
        app.add_middleware(_OwnPagesOnly, origins=frozenset(origins))

    app.add_middleware(_BodyLimit, limit_for=lambda path: (
        MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES if path == "/api/extract-doc" else state.max_json_bytes),
        timeout_s=HOSTED_BODY_TIMEOUT_S if hosted else None)

    @app.exception_handler(E.ConfigError)
    async def config_error(request: Request, exc: E.ConfigError):
        return _error(400, str(exc))

    @app.exception_handler(StarletteHTTPException)      # also the framework's own: 404, 405, a malformed upload
    async def http_error(request: Request, exc: StarletteHTTPException):
        response = _error(exc.status_code, str(exc.detail))
        response.headers.update(exc.headers or {})
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # The framework's own answer quotes the request body, and that can hold the visitor's API key.
        rows = [{"type": row["type"], "loc": [str(part)[:100] for part in row["loc"]], "msg": row["msg"]}
                for row in exc.errors()[:20]]
        fields = "; ".join(f"{'.'.join(p for p in row['loc'][1:] if row['type'] != 'json_invalid') or 'request body'}: "
                           f"{row['msg']}" for row in rows)
        return _error(422, f"the request is not valid: {fields}", detail=rows)

    @app.exception_handler(RecursionError)
    async def too_deep(request: Request, exc: RecursionError):
        return _error(400, "the request is nested too deeply")

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):     # the traceback goes to the server's log
        return _error(500, "the workbench hit an unexpected error on this request")

    from vlsr import stack      # the Circuits tab: routes of its own, engine runs in processes of their own
    stack.install(app, hosted=hosted)
    from vlsr import workbench
    workbench.install(app, hosted=hosted)

    @app.get("/api/health")
    async def health():
        backends = await asyncio.get_running_loop().run_in_executor(None, state.backends)
        pool = await asyncio.to_thread(state.engine.health)
        ok = pool["state"] != "failing"
        return JSONResponse(status_code=200 if ok else 503, content={
            "ok": ok, "version": distribution_version(), "hosted": hosted, "backends": backends,
            "llm_configured": llm_configured(), "workers": state.engine.workers, "worker_pool": pool,
            "pdf_extraction": importlib.util.find_spec("pypdf") is not None or shutil.which("pdftotext") is not None,
            **({} if ok else {"error": "the evaluation workers keep stopping; evaluations are failing"})})

    @app.get("/api/presets")
    async def presets():
        hardware = await asyncio.to_thread(E.all_presets)
        defaults = await asyncio.to_thread(default_frontier_chips)
        return {"hardware_presets": hardware, "default_compare_chips": [c["id"] for c in defaults],
                "local_presets": _local_presets(state), "chip_formats": await asyncio.to_thread(chip_formats), "known_results": await asyncio.to_thread(known_results),
                "models": E.model_list(), "starter_scenes": STARTER_SCENES}

    @app.get("/api/chip-files")
    async def chip_files():
        """The chip files of our designs, as the Circuits page takes them."""
        def read():
            return [{"id": p["id"], "name": p["name"], "facts": p["facts"], "proposal": p["proposal"], "spec": re.sub(r"\A(#.*\n)+", "", E.chip_spec_path(p["id"][len(E.CHIP_PREFIX):]).read_text())}
                    for p in E.chip_presets() if p["llm_ready"]]
        return {"chips": await asyncio.to_thread(read)}

    @app.get("/api/models")
    async def models():
        return {"models": E.model_list()}

    @app.post("/api/import-model")
    async def import_model_endpoint(req: ImportModelRequest):
        """Read a Hugging Face model's configuration by name or link and add it to the models of this server."""
        if hosted:      # no outbound requests for visitors; a bundled model still answers to its Hub name
            try:
                known = model_import.bundled_model(parse_hub_reference(req.source), E.MODELS)
            except HubReferenceError as error:
                return _error(error.status, str(error), code=error.code, retryable=False)
            if known is None:
                return _error(403, f"Importing models is off on the hosted workbench; run it locally: {DOCKER_COMMAND}",
                              code="hosted", retryable=False)
            return {"ok": True, "model": dict(known)}
        try:
            model = await asyncio.wait_for(asyncio.to_thread(model_import.import_model, req.source, E.MODELS),
                                           timeout=IMPORT_TIMEOUT_S)
        except model_import.ModelImportError as error:
            return _error(error.status, str(error), code=error.code, retryable=error.retryable)
        except asyncio.TimeoutError:
            return _error(503, "Hugging Face took too long to answer; try again", code="unavailable", retryable=True)
        return {"ok": True, "model": model}

    @app.post("/api/import-config")
    async def import_config(req: ImportConfigRequest):
        """A config.json given as text: added to the models of this server, as one read from Hugging Face is."""
        if hosted:
            return _error(403, f"Importing models is off on the hosted workbench; run it locally: {DOCKER_COMMAND}", code="hosted", retryable=False)

        def add():
            from vlsr import workbench
            config = json.loads(req.text)
            if not isinstance(config, dict):
                raise ValueError("expected one JSON object")
            name = re.sub(r"(\.config)?\.json$", "", Path(req.name).name) if req.name else ""
            config.setdefault("_name_or_path", name if name and name != "config" else f"Your {config.get('model_type') or 'model'}")
            return model_import.import_model(workbench._model(json.dumps(config)), E.MODELS)
        try:
            return {"ok": True, "model": await asyncio.to_thread(add)}
        except model_import.ModelImportError as error:
            return _error(error.status, str(error), code=error.code, retryable=error.retryable)
        except ValueError as error:
            return _error(422, str(error)[:500], code="config", retryable=False)

    @app.get("/api/ui/events")
    async def ui_events():
        if hosted:
            return _error(403, BRIDGE_DISABLED)
        async def stream():
            # Subscribed here, not before the response: a reader that leaves before the first byte never starts this
            # generator, so its ``finally`` could not take the subscription back.
            q: asyncio.Queue = asyncio.Queue(maxsize=256)
            with _sse_lock:
                _sse_subscribers.append(q)
            try:
                yield ": connected\n\n"
                while True:
                    try:
                        payload = await asyncio.wait_for(q.get(), timeout=15)
                        if payload is None:         # the server is stopping
                            return
                        yield f"event: ui_command\ndata: {payload}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            except asyncio.CancelledError:
                pass
            finally:
                with _sse_lock:
                    try:
                        _sse_subscribers.remove(q)
                    except ValueError:
                        pass

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/ui/status")
    async def ui_status():
        with _sse_lock:
            return {"ok": True, "subscribers": len(_sse_subscribers), "seq": _sse_seq}

    @app.post("/api/ui/command")
    async def ui_command(cmd: UICommand):
        if hosted:
            return _error(403, BRIDGE_DISABLED)
        if cmd.action not in ("inspect", "compare"):
            return _error(400, f"action must be 'inspect' or 'compare', got {cmd.action!r}")
        payload = cmd.model_dump(exclude_none=True)
        seq = _sse_publish(payload)
        with _sse_lock:
            n = len(_sse_subscribers)
        return {"ok": True, "subscribers": n, "seq": seq}

    @app.post("/api/evaluate")
    async def evaluate(req: EvaluateRequest):
        return await evaluate_config(state, req)

    @app.post("/api/data")
    async def data(req: EvaluateRequest):
        """Every table of one step as CSV and JSON, zipped: the files of ``vlsr roofline --data``."""
        if req.thermal_mode not in E.THERMAL_MODES:
            raise E.ConfigError(f"thermal_mode must be one of {E.THERMAL_MODES}")
        cfg = (await asyncio.to_thread(_prepare, state, req.config_yaml))[-1]
        try:
            held = await _await(_track(state.engine.run(E.data_archive, cfg, req.thermal_mode, str(E.repo_root()))), state.eval_timeout)
        except ValueError as error:         # a step that does not run has no tables
            return _error(422, str(error))
        return Response(held, media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="vlsr-step.zip"'})

    @app.post("/api/sensitivity")
    async def sensitivity_endpoint(req: EvaluateRequest):
        if req.thermal_mode not in E.THERMAL_MODES:
            raise E.ConfigError(f"thermal_mode must be one of {E.THERMAL_MODES}")
        def launch():
            _, resolved, filled, resolved_yaml, cfg = _prepare(state, req.config_yaml)
            main = _submit(state, resolved_yaml, cfg, req.thermal_mode)
            perturbed = _submit_perturbations(state, resolved, req.thermal_mode)
            return resolved, filled, E.cache_key(resolved_yaml, req.thermal_mode), main, perturbed

        resolved, filled, key, main, perturbed = await asyncio.to_thread(launch)
        summary = await _await(main, state.eval_timeout)
        sensitivity: Dict[str, Any] = {}
        if summary.get("feasible") is not False:
            for path, note, future in perturbed:
                try:
                    other = await _await(future, state.eval_timeout)
                except HTTPException:
                    continue
                category = other.get("infeasible_category")
                pct, label = E.impact(summary.get("tokens_per_s"), other.get("tokens_per_s"),
                                      other.get("feasible") is not False, category)
                sensitivity[path] = (pct, f"{note}: {label}", category)
        else:
            for _, _, future in perturbed:
                future.cancel()
        origins = {**{p: "inferred" for p in filled}, **(req.field_origins or {})}
        return {
            "ok": True,
            "cache_key": key,
            "assumptions_card": E.assumptions_card(resolved, origins, summary, sensitivity, filled),
        }


    @app.post("/api/frontier")
    async def api_frontier(req: FrontierRequest) -> JSONResponse:
        defaults = await asyncio.to_thread(default_frontier_chips)
        chip_ids = req.chips or [c["id"] for c in defaults]
        if len(chip_ids) > state.max_chips:
            raise E.ConfigError(f"at most {state.max_chips} chips per comparison; got {len(chip_ids)}")
        batches = [int(b) for b in req.batches[:6]]
        # Reading the presets is synchronous file and YAML work (cached after the first call); keep it off the loop.
        preset_map = {p["id"]: p for p in await asyncio.to_thread(E.all_presets)}
        default_map = {c["id"]: c for c in [*FALLBACK_FRONTIER_CHIPS, *defaults]}

        # Build (chip_id, chip_name, chip_short, batch, config_yaml) tasks
        tasks = []
        for cid in chip_ids:
            of, _, number_format = cid.partition("@")
            if number_format and (number_format not in CHIP_FORMATS or not of.startswith(E.CHIP_PREFIX)):
                raise E.ConfigError(f"{cid}: a number format after @ is one of {', '.join(CHIP_FORMATS)}, on a design of ours")
            pmeta = preset_map.get(of) or {}
            dmeta = default_map.get(cid)
            cname = dmeta["name"] if dmeta else (pmeta.get("name") or cid.replace("_", " "))
            cshort = dmeta["short"] if dmeta else pmeta.get("short") or cname.replace(" (45 nm)", "").replace("NVIDIA ", "").replace("AMD Instinct ", "").replace("Intel ", "").replace("Google ", "").replace("Tenstorrent ", "")
            if number_format:
                cname, cshort = (f"{n}, {CHIP_FORMATS[number_format].split()[0]}" for n in (cname, cshort))
            is_fabric = pmeta.get("category") == "fabric" or cid.startswith("fabric_")
            chip_tp = int(pmeta.get("default_tp") or (req.tp if is_fabric else 1))
            if is_fabric and pmeta.get("installed_chips"):
                chip_tp = min(int(req.tp), int(pmeta["installed_chips"]))
            for b in batches:
                wl: Dict[str, Any] = {
                    "model": req.model,
                    "phase": req.phase,
                    "batch": b,
                    "context": int(req.context),
                    # a reference chip runs as the single chip its spec states
                    **({} if cid.startswith(E.CHIP_PREFIX) else {"parallelism": {"tp": chip_tp}}),
                }
                cfg = {"hardware": {"extends": of}, "workload": wl}
                tasks.append((cid, cname, cshort, b, yaml.safe_dump(cfg, sort_keys=False)))

        custom_error = None
        if req.custom_chip_yaml:
            cname = req.custom_chip_name or "Custom Chip"
            try:
                hw_obj = await asyncio.to_thread(_custom_hardware, req.custom_chip_yaml)
            except E.ConfigError as error:
                custom_error = [{"chip_id": "__custom", "chip_name": cname, "chip_short": cname, "batch": b,
                                 "feasible": False, "refusal_reason": str(error), **E.infeasibility(error, "ConfigError"),
                                 "config_yaml": ""} for b in batches]
            else:
                cname = req.custom_chip_name or str(hw_obj.get("name") or "Custom Chip")
                # A reference chip states its own chip count and refuses another one.
                on_chip = E.is_chip({"hardware": hw_obj})
                for b in batches:
                    cfg = {
                        "hardware": hw_obj,
                        "workload": {
                            "model": req.model,
                            "phase": req.phase,
                            "batch": b,
                            "context": int(req.context),
                            **({} if on_chip else {"parallelism": {"tp": int(req.tp)}}),
                        },
                    }
                    tasks.append(("__custom", cname, cname, b, yaml.safe_dump(cfg, sort_keys=False)))

        async def _eval_one(cid: str, cname: str, cshort: str, b: int, cyaml: str):
            try:
                number_format = cid.partition("@")[2]
                if number_format:
                    res = await evaluate_format(state, cyaml, number_format)
                    point = overview.point_of(res, cid, cname, cshort, b, cyaml)
                    if point["feasible"]:
                        point["formats"] = CHIP_FORMATS[number_format]
                    return {**point, "format_other": res["format_other"], "format_array_mm2": res["format_array_mm2"]}
                res = await evaluate_config(
                    state,
                    EvaluateRequest(
                        config_yaml=cyaml,
                        include_sensitivity=False,
                        include_floorplan=True,
                        include_memory_table=True,
                        thermal_mode="fast",
                    ),
                )
                return overview.point_of(res, cid, cname, cshort, b, cyaml)
            except Exception as exc:
                return {
                    "chip_id": cid,
                    "chip_name": cname,
                    "chip_short": cshort,
                    "batch": b,
                    "feasible": False,
                    "refusal_reason": E.plain_error(exc),
                    **E.infeasibility(getattr(exc, "detail", exc), type(exc).__name__),
                    "config_yaml": cyaml,
                }

        def _another_format(rows):
            """The same rows in INT8, or else BF16, for a chip that cannot take the format the model was released in. None where the rows already state one."""
            configs = [yaml.safe_load(row[4]) for row in rows]
            if any("precision" in c["workload"] or E.is_chip(c) for c in configs):
                return None
            formats = E.matrix_formats(configs[0])
            wanted = E.INT8_PRECISION if "int8" in formats else dict.fromkeys(E.PRECISION_ROLES, "bf16") if "bf16" in formats else None
            if wanted is None:
                return None
            for c in configs:
                c["workload"]["precision"] = dict(wanted)
            return [(*row[:4], yaml.safe_dump(c, sort_keys=False)) for row, c in zip(rows, configs)]

        async def _eval_chip(rows):
            """Every batch on one design. An accelerator sold as a node (8 GPUs, say) that is too small for the model
            alone runs it on the fewest of its installed chips that hold it."""
            points = await asyncio.gather(*(_eval_one(*t) for t in rows))
            pmeta = preset_map.get(rows[0][0]) or {}
            installed = min(int(pmeta.get("installed_chips") or 1), E.MAX_NODE_TP)
            if all(p.get("infeasible_category") == "precision" for p in points) and (other := _another_format(rows)):
                why = points[0]["infeasible_reason"]
                return [{**p, "format_note": why} for p in await _eval_chip(other)]
            if pmeta.get("category") != "real" or not all(E.refused_for_capacity(p) for p in points):
                return points

            def on(tp, row):
                cfg = yaml.safe_load(row[4])
                cfg["workload"]["parallelism"]["tp"] = tp
                return (*row[:4], yaml.safe_dump(cfg, sort_keys=False))

            smallest = min(rows, key=lambda row: row[3])
            tp = 2
            while tp <= installed:
                first = await _eval_one(*on(tp, smallest))
                if first["feasible"]:
                    return await asyncio.gather(*(_eval_one(*on(tp, row)) for row in rows))
                tp *= 2
            return points

        by_design: Dict[str, List[tuple]] = {}
        for task in tasks:
            by_design.setdefault(task[0], []).append(task)
        async def _known_or_eval(cid, rows):
            kept = await asyncio.to_thread(overview.find, cid, req.model, req.phase, int(req.context), batches, int(req.tp)) if cid != "__custom" else None
            if kept is None:
                return await _eval_chip(rows)
            return [{**k, "chip_name": rows[0][1], "chip_short": rows[0][2]} for k in kept]        # a stored row has the name the chip had when it was made

        evaluated = await asyncio.gather(*(_known_or_eval(cid, rows) for cid, rows in by_design.items()))
        results = [*(row for points in evaluated for row in points), *(custom_error or [])]
        by_chip: Dict[str, Dict[str, Any]] = {}
        for row in results:
            cid = row["chip_id"]
            if cid not in by_chip:
                by_chip[cid] = {
                    "id": cid,
                    "name": row["chip_name"],
                    "short": row["chip_short"],
                    "points": [],
                }
            by_chip[cid]["points"].append(row)

        series = list(by_chip.values())
        for s_item in series:
            s_item["points"].sort(key=lambda r: r["batch"])
        return SafeJSONResponse({
            "ok": True,
            "model": req.model,
            "phase": req.phase,
            "context": req.context,
            "tp": req.tp,
            "series": series,
        })


    @app.post("/api/sweep")
    async def sweep(req: SweepRequest):
        if not req.values:
            raise E.ConfigError("values is empty")
        if len(req.values) > state.max_sweep:
            raise E.ConfigError(f"at most {state.max_sweep} sweep values per request")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+", req.param):
            raise E.ConfigError("param must be a dotted YAML path such as workload.batch")
        E.check_values(req.values, "values")

        def launch(config_yaml):        # parses and prepares every point, so it runs off the event loop
            config = E.resolve(E.parse_config(config_yaml))[0]
            rows = []
            for value in req.values:
                try:
                    variant = E.with_value(config, req.param, value)
                    cfg = E.evaluation_config(variant, hosted=hosted, local_dir=state.presets_dir)
                except E.ConfigError as error:      # one value that cannot be read leaves the others standing
                    rows.append((value, None, error))
                else:
                    rows.append((value, variant, _submit(state, E.dump_yaml(variant), cfg, req.thermal_mode)))
            return rows

        main = await asyncio.to_thread(launch, req.config_yaml)
        if all(isinstance(outcome, E.ConfigError) for _, _, outcome in main):
            raise main[0][2]        # it is the setting or the design that is wrong
        other = await asyncio.to_thread(launch, req.compare_config_yaml) if req.compare_config_yaml else None
        points = [await _point(state, value, variant, fut) for value, variant, fut in main]
        compare_points = [await _point(state, v, var, f) for v, var, f in other] if other else None
        return {"ok": True, "param": req.param, "param_label": E.KNOB_LABELS.get(req.param, req.param),
                "points": points, "compare_points": compare_points, "crossover": _crossover(points),
                "compare_crossover": _crossover(compare_points) if compare_points else None}

    def llm_model(requested: Optional[str], api_key: Optional[str]) -> Optional[str]:
        """A hosted visitor chooses the language model only on their own key, not on the operator's."""
        return requested if api_key or not hosted else None

    @app.post("/api/compile-prompt")
    async def compile_route(req: CompileRequest):
        current = (await asyncio.to_thread(E.parse_config, req.current_config_yaml) if req.current_config_yaml
                   else None)
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(state.llm_threads, lambda: compile_prompt(
                req.prompt, current, provider=req.provider, api_key=req.api_key, model=llm_model(req.model, req.api_key),
                current_yaml=req.current_config_yaml or ""))
        except E.ConfigError:
            raise
        except ValueError as error:
            raise E.ConfigError(str(error)) from error
        config = result.pop("config")
        config_yaml = E.dump_yaml(config)
        validation: Dict[str, Any] = {"checked": False}
        unmodeled = list(result["unmodeled_constraints"])
        if req.validate_config:
            try:
                cfg = E.evaluation_config(config, hosted=hosted, local_dir=state.presets_dir)
                summary = await _await(_submit(state, config_yaml, cfg, "fast"), state.eval_timeout)
                validation = {"checked": True, "feasible": summary.get("feasible") is not False,
                              "refusal_reason": summary.get("refusal_reason"),
                              "infeasible_reason": summary.get("infeasible_reason"),
                              "infeasible_category": summary.get("infeasible_category"),
                              "tokens_per_s": summary.get("tokens_per_s"),
                              "feasibility_fixes": E.feasibility_fixes(config, summary)}
                if summary.get("feasible") is False:
                    unmodeled.append({"text": "configuration", "label": "Infeasible as compiled",
                                      "reason": summary.get("refusal_reason") or "the evaluator refused it"})
            except E.ConfigError as error:
                validation = {"checked": True, "feasible": False, "refusal_reason": str(error),
                              **E.infeasibility(error, "ConfigError")}
                unmodeled.append({"text": "configuration", "label": "Invalid", "reason": str(error)})
            except HTTPException as error:
                validation = {"checked": False, "reason": str(error.detail)}
        compare_yaml = None
        if result.get("compare_patch"):
            compared = config
            for path, value in result["compare_patch"].items():
                compared = E.with_value(compared, path, value)
            compare_yaml = E.dump_yaml(compared)
        return {"ok": True, "config_yaml": config_yaml, **{k: v for k, v in result.items() if k != "compare_patch"},
                "unmodeled_constraints": unmodeled, "compare_config_yaml": compare_yaml, "validation": validation}

    @app.post("/api/extract-doc")
    async def extract_doc(file: Optional[UploadFile] = File(None), text: Optional[str] = Form(None),
                          kind: str = Form("auto"), api_key: Optional[str] = Form(None),
                          provider: str = Form("auto"), model: Optional[str] = Form(None)):
        if file is not None:
            data = await file.read(MAX_UPLOAD_BYTES + 1)
            filename = safe_filename(file.filename)
        elif text:
            data, filename = text.encode("utf-8", "replace"), "pasted.txt"
        else:
            raise E.ConfigError("upload a file or paste text")
        if len(data) > MAX_UPLOAD_BYTES:
            return _error(413, f"document larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        if _is_verilog(filename, data):
            return _error(422, VERILOG, code="verilog")
        if kind not in ("auto", "hardware", "kernel"):
            raise E.ConfigError("kind must be auto, hardware or kernel")
        loop = asyncio.get_running_loop()
        # Documents are read in a worker process: no document can hold up the server, and reading one has a time limit.
        try:
            result = await _await(_track(state.engine.run(extract, data, filename, kind)), EXTRACT_TIMEOUT_S,
                                  "document extraction")
        except ExtractError as error:
            return _error(422, str(error))
        result["used_llm"] = False
        chosen, key = provider_for(provider, api_key)
        if chosen and result["detected_kind"] == "hardware":
            try:
                from vlsr.ui_extract import document_text

                doc_text = (await _await(_track(state.engine.run(document_text, data, filename)),
                                         EXTRACT_TIMEOUT_S, "document extraction"))[0][:60000]
                rows = await loop.run_in_executor(state.llm_threads, lambda: llm_json(
                    "Extract accelerator specifications. Reply with JSON {\"values\": [{\"field\", \"label\", "
                    "\"value\", \"quote\"}]} where quote is copied verbatim from the document. Fields: compute "
                    "rates per format, memory capacity/bandwidth/technology, TDP, process node, die area, clock, core "
                    "count, on-chip SRAM, scale-up link bandwidth. Omit anything the document does not state.",
                    doc_text, chosen, key, llm_model(model, api_key)))
                result["llm_added"] = merge_llm_values(result, rows.get("values") or [], doc_text)
                result["used_llm"] = True
            except Exception as error:
                result["unmodeled_notes"].append(f"Language-model extraction failed ({type(error).__name__}); "
                                                 f"the rule-based extraction is shown.")
        result["validation"] = await _validate_extraction(state, result)
        return result

    @app.post("/api/verify")
    async def verify(req: VerifyRequest):
        backend = req.backend.lower()
        try:
            config, resolved, filled, resolved_yaml, cfg = await asyncio.to_thread(_prepare, state, req.config_yaml)
        except E.ConfigError as error:
            return _error(400, str(error))
        available = state.backends()

        async def stream():
            def event(payload):
                return f"data: {json.dumps(payload, default=str)}\n\n"

            if backend not in ("hotspot", "accelforge"):
                yield event({"stage": "unavailable", "message": f"Backend {backend!r} has no heavy verification "
                             f"path in the workbench; run '{CLI_NAME} design config.yaml' locally."})
                return
            if not available.get(backend):
                where = ("HotSpot not installed on the hosted workbench" if hosted
                         else f"{'HotSpot' if backend == 'hotspot' else 'AccelForge'} not installed locally")
                hint = ("third_party/hotspot/install.sh" if backend == "hotspot"
                        else "Python 3.12+ with the accelforge extra")
                yield event({"stage": "unavailable", "message": f"{where}. Run: {DOCKER_COMMAND}",
                             "docker_command": DOCKER_COMMAND, "install_hint": hint})
                return
            label = "HotSpot thermal solve" if backend == "hotspot" else "AccelForge mapping search"
            yield event({"stage": "started", "message": f"Starting {label}...", "progress": 0.1})
            run_cfg = cfg
            thermal = "full" if backend == "hotspot" else "fast"
            if backend == "accelforge":
                run_cfg = E.with_value(cfg, "options.mapper", "accelforge")
            future = await asyncio.to_thread(
                _submit, state, E.dump_yaml(run_cfg) if backend == "accelforge" else resolved_yaml, run_cfg,
                thermal, memory_table=True, floorplan=True)
            started = time.perf_counter()
            limit = state.request_timeout * 5 if hosted else state.eval_timeout
            try:
                while not future.done():
                    elapsed = time.perf_counter() - started
                    if elapsed > limit:
                        yield event({"stage": "error", "ok": False,
                                     "message": f"verification exceeded {limit:.0f} s"})
                        return
                    yield event({"stage": "running", "message": f"{label} running ({elapsed:.0f} s)",
                                 "progress": min(0.9, 0.1 + elapsed / 120)})
                    await asyncio.sleep(1.5)
            finally:
                future.cancel()     # past the limit, or the reader went away; no effect once it is done
            try:
                summary = future.result()
            except Exception as error:
                yield event({"stage": "error", "ok": False, "message": E.plain_error(f"{type(error).__name__}: {error}")})
                return
            result = await asyncio.to_thread(build_response, summary, resolved, filled, {}, {}, thermal,
                                             E.cache_key(resolved_yaml, thermal))
            yield event({"stage": "done", "ok": True, "result": result})

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/local-presets")
    async def save_local_preset(req: LocalPresetRequest):
        if hosted or state.presets_dir is None:
            return _error(403, "saving local presets is disabled on the hosted workbench; run it locally: "
                               f"{DOCKER_COMMAND}")
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", req.name):
            raise E.ConfigError("name: letters, digits, '_' and '-' only (at most 64)")
        body = req.yaml if req.yaml is not None else req.content
        if not body or not body.strip():
            raise E.ConfigError("yaml (or content) is required")
        if req.kind not in ("hardware", "kernel", "model"):
            raise E.ConfigError("kind must be hardware, kernel or model")
        state.presets_dir.mkdir(parents=True, exist_ok=True)
        if req.kind == "hardware":
            data = E.load_yaml(body)
            check = await _validate_hardware(state, data.get("hardware", data) if isinstance(data, dict) else data)
            if not check.get("ok"):
                return _error(422, f"hardware does not validate: {check.get('error')}", validation=check)
            path = state.presets_dir / f"{req.name}.yaml"
        else:
            try:
                data = json.loads(body)
            except ValueError as error:
                raise E.ConfigError(f"kernel/model presets are JSON: {error}") from error
            E.check_values(data, "yaml")
            suffix = ".workload.json" if isinstance(data, dict) and "ops" in data else ".config.json"
            path = state.presets_dir / f"{req.name}{suffix}"
        path.write_text(body if body.endswith("\n") else body + "\n", encoding="utf-8")
        reference = f"local:{req.name}"
        return {"ok": True, "id": req.name, "kind": req.kind, "reference": reference,
                "usage": f"hardware: {{extends: {reference}}}" if req.kind == "hardware"
                else f"workload: {{model: {reference}}}"}

    @app.get("/api/local-presets")
    async def list_local_presets():
        if hosted:
            return _error(403, "local presets are disabled on the hosted workbench")
        return {"ok": True, "local_presets": _local_presets(state)}

    index = state.static_dir / "index.html"
    if index.is_file():
        assets = state.static_dir / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            if path.startswith("api/"):
                return _error(404, "unknown API route")
            try:
                candidate = (state.static_dir / path).resolve()
                served = bool(path) and candidate.is_file() and state.static_dir.resolve() in candidate.parents
            except (OSError, ValueError):       # a null byte, or a name no file can have
                served = False
            if served:
                from fastapi.responses import FileResponse

                return FileResponse(candidate)
            return HTMLResponse(index.read_text(encoding="utf-8"))
    else:
        @app.get("/", include_in_schema=False)
        async def placeholder():
            return HTMLResponse(_PLACEHOLDER)

    return app


_PLACEHOLDER = """<!doctype html><html><head><meta charset="utf-8"><title>VLSR Workbench</title>
<style>body{font-family:system-ui,sans-serif;max-width:640px;margin:4rem auto;color:#172938;line-height:1.5}
code{background:#eef2f6;padding:.1rem .3rem;border-radius:4px}</style></head><body>
<h1>VLSR Workbench</h1><p>The API is running, but the interface has not been built yet.</p>
<p>Build it with <code>cd ui &amp;&amp; npm install &amp;&amp; npm run build</code>; the output goes to
<code>vlsr/ui_static/</code>. Meanwhile the API is at <a href="/docs">/docs</a> and
<a href="/api/health">/api/health</a>.</p></body></html>"""


def _local_presets(state: State) -> List[Dict[str, Any]]:
    if state.hosted or state.presets_dir is None or not state.presets_dir.is_dir():
        return []
    rows = []
    for path in sorted(state.presets_dir.iterdir()):
        name = path.name
        if name.endswith(".hardware.yaml"):
            continue
        if name.endswith(".config.json"):
            kind, pid = "model", name[:-len(".config.json")]
        elif name.endswith(".workload.json"):
            kind, pid = "kernel", name[:-len(".workload.json")]
        elif name.endswith(".yaml"):
            kind, pid = "hardware", name[:-len(".yaml")]
        else:
            continue
        try:
            body = path.read_text(encoding="utf-8")
        except OSError:
            continue
        rows.append({"id": pid, "name": pid.replace("_", " "), "kind": kind, "reference": f"local:{pid}",
                     "yaml": body})
    return rows


def _custom_hardware(text: str) -> Dict[str, Any]:
    """The hardware section of a pasted custom chip: a full configuration, a hardware mapping, or a preset name."""
    try:
        data = E.load_yaml(text)
    except E.ConfigError as error:
        raise E.ConfigError(f"Custom chip: {error}") from error
    hardware = data.get("hardware", data) if isinstance(data, dict) else data
    if isinstance(hardware, str):
        return {"extends": hardware}
    if not isinstance(hardware, dict) or not ({"extends", "name", "format"} & set(hardware)):
        raise E.ConfigError("Custom chip: needs a hardware section that extends a preset or names its own hardware")
    return hardware


async def _point(state: State, value, variant, outcome) -> Dict[str, Any]:
    """One swept value; ``outcome`` is its evaluation, or the ``ConfigError`` that kept it from being evaluated."""
    if isinstance(outcome, E.ConfigError):
        return {"value": value, "feasible": False, "refusal_reason": E.plain_error(outcome),
                **E.infeasibility(outcome, "ConfigError")}
    try:
        s = await _await(outcome, state.eval_timeout)
    except HTTPException as error:
        return {"value": value, "feasible": False, "error": E.plain_error(error.detail),
                **E.infeasibility(error.detail)}
    feasible = s.get("feasible") is not False
    chain = E.binding_chain(s, variant) if feasible else []
    top = chain[0] if chain else {}
    jpt, step = s.get("j_per_token"), s.get("step_time_s")
    return {"value": value, "feasible": feasible, "tokens_per_s": s.get("tokens_per_s"),
            "step_time_ms": step * 1e3 if step else None,
            "energy_mj_per_token": jpt * 1e3 if jpt else None, "power_w": s.get("power_w"),
            "system_power_w": s.get("system_power_w"),
            "binding_label": top.get("label"), "binding_category": top.get("category"),
            "refusal_reason": None if feasible else s.get("refusal_reason"),
            "infeasible_reason": None if feasible else s.get("infeasible_reason"),
            "infeasible_category": None if feasible else s.get("infeasible_category")}


def _crossover(points: Optional[List[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Where along the swept values the bottleneck changes. Names, such as models, have no order to change along."""
    if not points or any(isinstance(point["value"], (str, bool)) for point in points):
        return None
    previous = None
    for point in points:
        label = point.get("binding_label")
        if not point.get("feasible") or not label:
            continue
        if previous is not None and label != previous:
            return {"at_value": point["value"], "from": previous, "to": label}
        previous = label
    return None


def _validate_hardware_worker(hw, root: str) -> Dict[str, Any]:
    import warnings

    from vlsr.design import _hardware, _load_design_hardware

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            spec = _load_design_hardware(_hardware(hw, Path(root)))
        except Exception as error:
            return {"ok": False, "error": E.plain_error(f"{type(error).__name__}: {error}")[:1000]}
    return {"ok": True, "name": getattr(spec, "name", None), "compute_units": len(spec.compute),
            "memory_levels": [m.name for m in spec.memory]}


async def _validate_hardware(state: State, hw) -> Dict[str, Any]:
    future = _track(state.engine.run(_validate_hardware_worker, hw, str(E.repo_root())))
    try:
        return await _await(future, 60, "validation")
    except HTTPException as error:
        return {"ok": False, "error": str(error.detail) if error.status_code != 504 else "validation timed out"}


async def _validate_extraction(state: State, result: Dict[str, Any]) -> Dict[str, Any]:
    if result["detected_kind"] == "hardware":
        import yaml as _yaml

        if any(g.get("default_value") is None and g.get("impact_label") == "sets compute-bound time"
               for g in result["gaps"]):
            return {"ok": False, "checked": True, "error": "no compute rate found; the document cannot be evaluated"}
        check = await _validate_hardware(state, _yaml.safe_load(result["config_yaml"]))
        return {"checked": True, "scope": "hardware schema and resolution", **check}
    sub = result.get("subkind")
    if sub == "hf_config":
        missing = [g["field"] for g in result["gaps"] if g.get("impact_label") == "required"]
        return {"checked": True, "scope": "model config shape", "ok": not missing,
                **({"error": f"missing {', '.join(missing)}"} if missing else {})}
    ops = json.loads(result["config_yaml"]).get("ops") or []
    return {"checked": True, "scope": "workload skeleton", "ok": bool(ops),
            **({} if ops else {"error": "no operations recognized"})}


app = create_app(warm=True)


# ----------------------------------------------------------------------------------------------------------------
# Discovery file: where the CLI and the MCP server find the running workbench
# ----------------------------------------------------------------------------------------------------------------

def _claim_discovery(path: Path, url: str) -> Optional[Dict[str, Any]]:
    """Record this server in ``path``, unless another live one is recorded there: that one is returned instead."""
    from vlsr.rack import _sole_writer, write_atomic

    path.parent.mkdir(parents=True, exist_ok=True)
    with _sole_writer(path.parent):     # two servers starting together: one of them wins
        other = _live_server(path)
        if other is None:
            write_atomic(path, json.dumps({"url": url, "pid": os.getpid()}))
        return other


def _release_discovery(path: Path) -> None:
    """Remove ``path`` if it names this process. It takes no lock, so a signal handler can call it."""
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError, AttributeError):
        pass


@contextmanager
def _discoverable(url: str):
    """Announce this server for as long as the block runs, through a normal exit, an error, Ctrl-C or SIGTERM."""
    path = _discovery_file()
    previous = None

    def on_sigterm(signum, frame):
        # uvicorn shuts down first, then raises the signal again under the handler it found: this one.
        _release_discovery(path)
        signal.signal(signum, previous if previous is not None else signal.SIG_DFL)
        signal.raise_signal(signum)

    handled = _threading.current_thread() is _threading.main_thread()
    if handled:
        previous = signal.signal(signal.SIGTERM, on_sigterm)
    try:
        try:
            other = _claim_discovery(path, url)
            if other:
                print(f"Another workbench is running at {other['url']}; CLI and MCP commands keep going there. "
                      f"Set VLSR_UI_URL={url} to send them here.")
        except OSError:
            pass        # an unwritable home directory: the server runs, undiscovered
        yield
    finally:
        _release_discovery(path)
        if handled:
            signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)


def serve(application, *, host: str, port: int) -> None:
    """Run the server until Ctrl+C or a signal. An open page holds its event stream and an evaluation its request: both end first, so that the server can."""
    import uvicorn

    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            for reader in list(_sse_subscribers):
                try:
                    reader.put_nowait(None)
                except asyncio.QueueFull:
                    pass
            _threading.Thread(target=self.stop_work, daemon=True).start()
            super().handle_exit(sig, frame)

        def stop_work(self):
            state = self.config.loaded_app_state
            if hasattr(state, "vlsr"):
                state.stack_runner.stop()
                state.vlsr.engine.shutdown()

    config = uvicorn.Config(application, host=host, port=port, log_level="info", timeout_graceful_shutdown=8)
    config.loaded_app_state = application.state
    try:
        Server(config).run()
    except KeyboardInterrupt:       # uvicorn raises Ctrl+C again once it has stopped
        pass


def _switched_on(variable: str) -> bool:
    return os.environ.get(variable, "").strip().lower() not in ("", "0", "false", "no")


def announced(port: int, *, hosted: bool = False):
    """The context a local server runs in: discoverable, unless it is hosted or VLSR_NO_DISCOVERY says otherwise."""
    private = hosted or _switched_on("VLSR_HOSTED") or _switched_on("VLSR_NO_DISCOVERY")
    return nullcontext() if private else _discoverable(f"http://127.0.0.1:{port}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog=f"{CLI_NAME} ui", description="Run the workbench in a browser")
    parser.add_argument("--host", default=os.environ.get("VLSR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT") or os.environ.get("VLSR_PORT") or 8000))
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    parser.add_argument("--hosted", action="store_true", help="turn on the hosted guardrails")
    args = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        print("the workbench needs the ui extra: pip install '.[ui]'")
        return 2
    if args.hosted:
        os.environ["VLSR_HOSTED"] = "1"
    application = create_app(warm=True, hosted=True if args.hosted else None)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    if not args.no_browser and not args.hosted:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"VLSR workbench at {url}")
    with announced(args.port, hosted=args.hosted):
        serve(application, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

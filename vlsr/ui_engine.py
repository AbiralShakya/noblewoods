"""Evaluation engine behind the workbench server (``vlsr.ui_server``).

A workbench configuration is a design YAML (``hardware:`` + ``workload:`` + optional ``options:``), the same file
``vlsr design`` reads, with two conveniences: ``workload.model`` may name one of the bundled models by id
(``qwen3_8b``), and ``hardware.extends`` may name a saved local preset (``local:<name>``).

Every evaluation runs the real evaluator (:func:`vlsr.design.evaluate_config`) in a pool of worker processes,
so a slow point never blocks the server and a sweep runs in parallel. Results are cached in memory, keyed by the
SHA-256 of the resolved YAML and the thermal mode. ``thermal_mode="fast"`` takes the power-density screen (the
evaluator's behaviour with ``VLSR_DEFAULT_THERMAL_MODEL=none``) inside the worker only; ``"full"`` keeps the
default thermal model (HotSpot where it is installed).
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import datetime
import functools
import hashlib
import json
import math
import multiprocessing
import os
import re
import signal
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from vlsr._resources import resource_path
from vlsr.model_import import (bundled_model, cached_directory, hub_reference, imported_models, model_directory)
from vlsr.running_chips import running
from vlsr.safe_yaml import UniqueKeyLoader, YamlLimitError, check_nodes, load as load_checked
from vlsr.study_records import _FILESYSTEM
from workloads.hub import HubError, HubReferenceError, looks_like_url

THERMAL_MODES = ("fast", "full")
DEFAULT_WORKLOAD = {"phase": "decode", "batch": 1, "context": 4096}

# These three were bundled before the catalog and keep their paths, which saved configurations and CLI lines name. The
# files are identical to the catalog's.
_MODEL_PATHS = {"qwen3_8b": "tests/fixtures/hf_configs/qwen3_8b",
                "qwen4_35b_a3b": "tests/fixtures/hf_configs/qwen4_35b_a3b",
                "llama3_2_1b": "examples/models/Llama-3.2-1B.config.json"}


def _catalog_models() -> Tuple[Dict[str, Any], ...]:
    """Bundled models a configuration may name by id, from data/models/catalog.json. Paths are relative to the resource
    root (source checkout or the installed package's data), so no model needs the network."""
    catalog = json.loads(resource_path("data", "models", "catalog.json").read_text(encoding="utf-8"))
    return tuple({**{k: m[k] for k in ("id", "name", "lab", "params_b", "active_params_b", "is_moe", "kind", "featured",
                                       "aliases", "hf_repo", "revision")},
                  "path": _MODEL_PATHS.get(m["id"], m["path"])} for m in catalog["models"])


MODELS: Tuple[Dict[str, Any], ...] = _catalog_models()
MODEL_IDS = {m["id"]: m for m in MODELS}
# Prefill with linear attention (Gated DeltaNet, Kimi Delta Attention) needs a chunk length the model files do not state;
# the reference kernels use 64.
GDN_CHUNK_PATH, GDN_CHUNK_SIZE = "workload.build.gdn_chunk_size", 64

# Number formats the workbench offers, widest first, and the shorthand names it accepts for them.
FORMAT_LABELS = {"bf16": "BF16", "fp16": "FP16", "fp8_e4m3": "FP8 (E4M3)", "int8": "INT8", "nvfp4": "FP4 (NVFP4)",
                 "mxfp4": "FP4 (MXFP4)", "int4": "INT4"}
FORMAT_ALIASES = {"fp8": "fp8_e4m3", "fp4": "nvfp4"}
PRECISION_ROLES = ("weights", "activations", "kv_cache", "compute")
INT8_PRECISION = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}      # an option: unstated, a step runs in the checkpoint's formats

# Knobs the workbench explains. Labels are what the interface shows; paths are YAML paths in the design file.
KNOB_LABELS = {
    "hardware.extends": "Hardware preset",
    "workload.model": "Model",
    "workload.phase": "Phase",
    "workload.batch": "Batch size",
    "workload.context": "Context length",
    "workload.parallelism.tp": "Tensor parallel ranks",
    "workload.parallelism.pp": "Pipeline stages",
    "workload.precision.weights": "Weight precision",
    "workload.precision.activations": "Activation precision",
    "workload.precision.kv_cache": "KV-cache precision",
    "workload.precision.compute": "Compute precision",
    GDN_CHUNK_PATH: "Linear-attention chunk length",
    "hardware.logic.array_count": "Matrix arrays per die",
    "hardware.logic.matrix_rows": "Matrix array rows",
    "hardware.logic.fold_pipelining": "Array fold pipelining",
    "hardware.logic.weight_load_mode": "Weight load mode",
    "hardware.logic.weight_load_rows_per_cycle": "Weight load rows per cycle",
    "hardware.logic.partial_sum_unit": "Partial-sum unit",
    "hardware.logic.vector_banks_per_array": "Vector banks per array",
    "hardware.logic.split_reduction": "Split reduction",
    "options.weight_prefetch": "Weight prefetch",
    "options.weight_prefetch.speculate_gathers": "Speculative expert prefetch",
    "options.weight_prefetch.hit_rate": "Prefetch hit rate",
    "options.weight_prefetch.speculation": "Speculation mode",
    "options.weight_prefetch.staging_bytes": "Prefetch staging bytes",
}
LOGIC_KNOBS = ("fold_pipelining", "weight_load_mode", "weight_load_rows_per_cycle", "partial_sum_unit",
               "vector_banks_per_array", "split_reduction")
LOGIC_DEFAULTS = {"fold_pipelining": "none", "weight_load_mode": "shift_chain", "weight_load_rows_per_cycle": 1,
                  "partial_sum_unit": "vpu", "vector_banks_per_array": 1, "split_reduction": False}
LOGIC_OPTIONS = {"fold_pipelining": ["none", "double_buffered", "pipelined"],
                 "weight_load_mode": ["shift_chain", "broadcast"],
                 "weight_load_rows_per_cycle": [1, 2, 4, 8, 16],
                 "partial_sum_unit": ["vpu", "accumulator"],
                 "vector_banks_per_array": [1, 2, 4],
                 "split_reduction": [False, True]}
PREFETCH_KNOBS = ("options.weight_prefetch.speculate_gathers", "options.weight_prefetch.hit_rate",
                  "options.weight_prefetch.speculation")
POWERS_OF_TWO = [1, 2, 4, 8, 16, 32, 64]
CONTEXTS = [512, 1024, 2048, 4096, 8192, 16384, 32768]

# Cost-per-token basis: installed hardware cost over a three-year straight-line life at full utilization, plus
# electricity at USD 0.10 per kWh. An estimate for comparison between designs, not a price.
AMORTIZATION_S = 3 * 365 * 86400
USD_PER_KWH = 0.10


class ConfigError(ValueError):
    """A configuration the workbench cannot evaluate as written (bad YAML, unknown model, refused path)."""


class WorkerCrashed(RuntimeError):
    """The worker process running this died (typically out of memory), and so did the one that retried it."""


class EvaluationStopped(RuntimeError):
    """The evaluation was stopped before it finished, because nothing was waiting for it or the engine shut down."""


# ----------------------------------------------------------------------------------------------------------------
# Presets and models
# ----------------------------------------------------------------------------------------------------------------

def repo_root() -> Path:
    return resource_path()


def model_path(model_id: str) -> Path:
    return resource_path(MODEL_IDS[model_id]["path"])


def model_list() -> List[Dict[str, Any]]:
    """Every model the workbench can name: the bundled ones, then those imported since the server started."""
    return [dict(m) for m in MODELS if model_path(m["id"]).exists()] + imported_models()


def _known_file(model: Any) -> Optional[Path]:
    """The configuration behind ``workload.model`` when it can be read without the network."""
    if model in MODEL_IDS:
        return model_path(model)
    try:
        ref = hub_reference(model)
    except HubReferenceError:
        return None
    if ref is not None and not (repo_root() / model).exists():
        bundled = bundled_model(ref, MODELS)
        return model_path(bundled["id"]) if bundled else cached_directory(ref)
    path = Path(model).expanduser() if isinstance(model, str) and model.endswith(".json") else None
    return path if path is not None and path.is_file() else None


@functools.lru_cache(maxsize=256)
def _model_traits(path: str) -> Dict[str, bool]:
    """What the workbench asks of a model file: whether it routes experts, and whether it has linear attention."""
    import warnings

    from workloads.describe import is_moe, uses_linear_attention
    from workloads.hf import load_config

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = load_config(path)
    except (ValueError, OSError, NotImplementedError):      # the evaluation reports it
        return {"moe": False, "linear_attention": False}
    return {"moe": is_moe(cfg), "linear_attention": uses_linear_attention(cfg)}


def model_traits(model: Any) -> Dict[str, bool]:
    path = _known_file(model) if isinstance(model, str) else None
    return _model_traits(str(path)) if path is not None else {"moe": False, "linear_attention": False}


_PRESET_NAMES = {
    "fabric_hbm": "HBM3 Fabric (45 nm)",
    "fabric_direct_dram": "Direct-Bonded DRAM Fabric (45 nm)",
    "fabric_sram_mesh": "SRAM Mesh Fabric (45 nm)",
    "fabric_wafer_sram": "Wafer-Scale SRAM Fabric (45 nm)",
    "fabric_hbm_hybrid_cache": "HBM3 + Hybrid Cache Fabric (45 nm)",
    "fabric_hbm_in_package": "In-Package HBM Fabric (45 nm)",
    "fabric_speculative": "Speculative-Decode Fabric (45 nm)",
    "fabric_edge": "Edge Fabric (45 nm)",
    "nvidia_a100_sxm4_80gb": "NVIDIA A100 SXM4 80GB",
    "nvidia_h100_sxm": "NVIDIA H100 SXM",
    "nvidia_b200": "NVIDIA B200",
    "amd_mi300x": "AMD Instinct MI300X",
    "aws_trainium2": "AWS Trainium2",
    "cerebras_wse3": "Cerebras WSE-3",
    "google_tpu_v4": "Google TPU v4",
    "google_tpu_v5e": "Google TPU v5e",
    "google_tpu_v5p": "Google TPU v5p",
    "google_tpu_v6e": "Google TPU v6e",
    "groq_tsp": "Groq TSP",
    "intel_gaudi3": "Intel Gaudi 3",
    "tenstorrent_blackhole_p150": "Tenstorrent Blackhole p150",
    "tenstorrent_wormhole_n150": "Tenstorrent Wormhole n150",
}


# Names people type for a preset. The first is what the prompt bar completes to.
_PRESET_ALIASES = {
    "fabric_hbm": ["HBM3 fabric", "HBM3"],
    "fabric_direct_dram": ["Direct DRAM", "Direct-bonded DRAM"],
    "fabric_sram_mesh": ["SRAM mesh"],
    "fabric_wafer_sram": ["Wafer-scale SRAM", "Wafer SRAM"],
    "fabric_hbm_hybrid_cache": ["Hybrid cache"],
    "fabric_hbm_in_package": ["In-package HBM"],
    "fabric_speculative": ["Speculative fabric"],
    "fabric_edge": ["Edge fabric"],
    "nvidia_a100_sxm4_80gb": ["A100"],
    "nvidia_h100_sxm": ["H100"],
    "nvidia_b200": ["B200"],
    "amd_mi300x": ["MI300X"],
    "aws_trainium2": ["Trainium2"],
    "cerebras_wse3": ["WSE-3", "Cerebras"],
    "google_tpu_v4": ["TPU v4"],
    "google_tpu_v5e": ["TPU v5e"],
    "google_tpu_v5p": ["TPU v5p"],
    "google_tpu_v6e": ["TPU v6e"],
    "groq_tsp": ["Groq"],
    "intel_gaudi3": ["Gaudi 3", "Gaudi3"],
    "tenstorrent_blackhole_p150": ["Blackhole"],
    "tenstorrent_wormhole_n150": ["Wormhole"],
}


def _summary_of(path: Path) -> str:
    """First sentence of a preset's own description (its ``source`` field or its leading comment)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        data = {}
    summary = ""
    if isinstance(data, dict):
        source = data.get("source")
        if isinstance(source, str):
            summary = source
    if not summary:
        comments = [line.lstrip("# ").strip() for line in text.splitlines()[:6] if line.startswith("#")]
        summary = " ".join(c for c in comments if c)
    summary = re.sub(r"\s+", " ", summary).strip()
    first = re.split(r"(?<=[.;])\s", summary, maxsplit=1)[0]
    return first[:240]


def _matrix_formats(hardware: Mapping[str, Any]) -> List[str]:
    """Formats the matrix units of a rate-described hardware compute in."""
    formats: Dict[str, None] = {}
    for unit in hardware.get("compute") or []:
        if isinstance(unit, dict) and unit.get("kind") in ("tensor_core", "systolic", "matmul", "matrix", "mxu"):
            rates = unit.get("macs_per_pe_per_cycle") or unit.get("macs_per_s") or {}
            if isinstance(rates, dict):
                formats.update(dict.fromkeys(map(str, rates)))
    return list(formats)


def _preset_meta(path: Path, category: str) -> Dict[str, Any]:
    """Truthful compatibility and topology metadata read directly from a preset YAML."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace")) or {}
    except yaml.YAMLError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    system = data.get("system") or {}
    installed = system.get("packages") or system.get("chips") or 1
    try:
        installed_chips = max(1, int(installed))
    except (TypeError, ValueError):
        installed_chips = 1
    is_fabric = data.get("format") == "vlsr.fabric/1" or category == "fabric"
    topo = str(((system.get("between") or {}).get("topology") if isinstance(system.get("between"), dict) else "") or "").lower()
    default_pp = 1
    if is_fabric and installed_chips >= 16 and topo in ("torus2d", "mesh2d"):
        mesh_side = max(1, math.isqrt(installed_chips))
        default_tp = min(16, mesh_side)
        default_pp = min(16, mesh_side)
    elif is_fabric and installed_chips >= 64:
        default_tp = min(64, installed_chips)
    else:
        default_tp = min(4, installed_chips) if is_fabric else 1

    supported_formats = _matrix_formats(data)

    llm_ready = True
    compatibility_note: Optional[str] = None
    if not is_fabric:
        missing_rae: List[str] = []
        for mem in data.get("memory") or []:
            if not isinstance(mem, dict):
                continue
            mname = str(mem.get("name") or "")
            loc = str(mem.get("location") or "").lower()
            holds = {str(h).lower() for h in (mem.get("holds") or [])}
            needs_gather = (
                loc != "on_die"
                or mname.lower() in ("hbm", "hbm3", "dram", "ddr", "ddr5", "lpddr", "gddr", "gddr6", "vmem", "memoryx")
                or bool(holds & {"weights", "kv_cache", "embedding", "embeddings"})
            )
            if not needs_gather:
                continue
            has_dram_timing = bool(mem.get("dram_timing"))
            has_issue_ns = mem.get("indexed_read_issue_ns") is not None
            ev_rae = (mem.get("evidence") or {}).get("random_access_efficiency") if isinstance(mem.get("evidence"), dict) else None
            scoped_row = ev_rae.get("row_bytes") if isinstance(ev_rae, dict) else None
            has_general_rae = (
                mem.get("random_access_efficiency") is not None
                and (scoped_row is None or mem.get("random_row_max_bytes") is not None)
            )
            if not (has_dram_timing or has_issue_ns or has_general_rae):
                missing_rae.append(mname or "memory")
        if missing_rae:        # it runs: the rate nobody publishes is taken at the slow end of its range (vlsr/lookup_bound.py)
            tiers = ", ".join(dict.fromkeys(missing_rae))
            compatibility_note = f"{tiers.upper()} random-read rate is not published; its slow end is used"

    return {
        "installed_chips": installed_chips,
        "default_tp": default_tp,
        "default_pp": default_pp,
        "supported_formats": supported_formats,
        "llm_ready": llm_ready,
        "compatibility_note": compatibility_note,
    }


_PRESETS_ROOT = Path(__file__).resolve().parent / "presets" / "hw"
_PRESETS_LOCK = threading.Lock()
_PRESETS_CACHE: Dict[str, Any] = {"signature": None, "rows": None}


def _presets_signature(paths: Sequence[Path]) -> Tuple[Tuple[str, int, int], ...]:
    signature = []
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        signature.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


def hardware_presets() -> List[Dict[str, Any]]:
    """Every installed hardware preset with its display metadata.

    Parsing the preset YAMLs is the slow part, so rows are cached and rebuilt only when a preset file is added,
    removed or modified (path, mtime and size). Callers get their own copy.
    """
    paths = sorted(_PRESETS_ROOT.rglob("*.yaml"))
    signature = _presets_signature(paths)
    with _PRESETS_LOCK:
        if _PRESETS_CACHE["signature"] == signature and _PRESETS_CACHE["rows"] is not None:
            return copy.deepcopy(_PRESETS_CACHE["rows"])
    rows = _load_hardware_presets(paths)
    with _PRESETS_LOCK:
        _PRESETS_CACHE["signature"] = signature
        _PRESETS_CACHE["rows"] = rows
    return copy.deepcopy(rows)


def _what_it_is(name: str, category: str) -> Dict[str, Any]:
    """Whether it was built, its main figures (scripts/chip_facts.py reads them from the preset), and how far past answers for it were from measurements."""
    here = Path(__file__).resolve().parent
    if category == "fabric":
        return {"status": "template", "facts": None, "record": {}}
    facts = json.loads((here / "presets" / "chip_facts.json").read_text(encoding="utf-8")).get(name)
    past = json.loads((here / "track_record.json").read_text(encoding="utf-8"))["chips"].get(name, [])
    return {"status": "built", "facts": facts, "record": {r["phase"]: r.get("short") or r["found"] for r in past}}


def clear_hardware_presets_cache() -> None:
    with _PRESETS_LOCK:
        _PRESETS_CACHE["signature"] = None
        _PRESETS_CACHE["rows"] = None
        _CHIPS_CACHE.update(signature=None, rows=None)


def _load_hardware_presets(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows = []
    for path in paths:
        name = path.stem
        category = "fabric" if name.startswith("fabric_") else "real"
        meta = _preset_meta(path, category)
        rows.append({"id": name, "name": _PRESET_NAMES.get(name, name.replace("_", " ")), "category": category,
                     "aliases": _PRESET_ALIASES.get(name, []), "summary": _summary_of(path), **meta, **_what_it_is(name, category)})
    rows.sort(key=lambda r: (r["category"] != "fabric", r["id"] != "fabric_hbm", not r["llm_ready"], r["name"]))
    return rows


# Our reference chips: one-page chip specs (examples/chips/<name>.yaml, compiled by vlsr.chipspec) that a configuration
# names as ``hardware: {extends: chip:<name>}``. They carry the characterized 45 / 7 nm settings (multi-row weight load,
# pipelined folds, their own vector banks) that the fabric_* templates leave at one row per cycle and one bank.
CHIP_PREFIX = "chip:"
CHIP_WORKLOAD_KEYS = ("model", "phase", "batch", "context")
CHIP_SPECS: Tuple[Dict[str, Any], ...] = (
    {"spec": "nw45_vlsr_realistic", "name": "Baseline chip, 45 nm", "short": "Baseline 45 nm",
     "summary": "45 nm: eight 64x64 arrays, 8 weight rows loaded a clock, 64 vector banks, 16 MiB of shared SRAM, two HBM4 stacks; one slow corner for logic and SRAM.",
     "facts": "45 nm · 8 arrays of 64 × 64 · 16 MiB of shared SRAM · 2 HBM4 stacks, 4.1 TB/s"},
    {"spec": "nw45_vlsr2", "name": "Five tall arrays, 45 nm", "short": "Tall arrays 45 nm",
     "summary": "45 nm: five 128x64 arrays, 16 weight rows loaded a clock, 60 vector banks, 2 MiB of shared SRAM, two HBM4 stacks; the same corrections as nw45_vlsr_realistic.",
     "facts": "45 nm · 5 arrays of 128 × 64 · 2 MiB of shared SRAM · 2 HBM4 stacks, 4.1 TB/s"},
    {"spec": "nw45_vlsr3", "name": "Fed chip, 45 nm", "short": "Fed 45 nm",
     "summary": "45 nm, a proposal: eight 64x64 arrays with twice the ports for partial sums, 16 weight rows loaded a clock, 160 vector banks, 2 MiB of shared SRAM, two HBM4 stacks.",
     "facts": "45 nm · 8 arrays of 64 × 64, twice the partial-sum ports · 2 MiB of shared SRAM · 2 HBM4 stacks, 4.1 TB/s",
     # docs/results/fixed_area.md and the_chip.md
     "proposal": "Gain for 8-bit weights: 1.46 to 1.62 times the baseline chip's speed, 1.33 in BF16 (Qwen4-35B-A3B, 16 users, simulated). Arrays drawn about twice too large, see docs/results/array_area.md"},
    {"spec": "nw7_vlsr_realistic", "name": "Baseline chip, 7 nm", "short": "Baseline 7 nm",
     "summary": "nw45_vlsr_realistic on ASAP7, an open predictive 7 nm kit: the same eight arrays, SRAM and HBM4 and the same corrections.",
     "facts": "7 nm, ASAP7 · 8 arrays of 64 × 64 · 16 MiB of shared SRAM · 2 HBM4 stacks, 4.1 TB/s",
     "record": "Only its parts were compared. ASAP7 is a predictive kit, not a foundry's"},
    {"spec": "nw5_vlsr_realistic", "name": "Baseline chip, 5 nm", "short": "Baseline 5 nm",
     "summary": "nw45_vlsr_realistic at 5 nm, an estimate on ASAP5, an open predictive kit without a cell library: the same eight arrays, SRAM and HBM4 and the same corrections.",
     "facts": "5 nm, ASAP5, an estimate · 8 arrays of 64 × 64 · 16 MiB of shared SRAM · 2 HBM4 stacks, 4.1 TB/s",
     "record": "An estimate on an open predictive kit, compared with nothing. Its clock is an assumption: 0.67 of the period at 7 nm"},
    {"spec": "nw7_vlsr", "name": "nw7_vlsr (7 nm, predictive)", "short": "nw7_vlsr", "replaced_by": "nw7_vlsr_realistic",
     "summary": "nw45_vlsr on the predictive 7 nm library, two HBM4 stacks; without the corrections of nw45_vlsr_realistic."},
    # Replaced by the first two. Not listed; a saved configuration or a prompt that names one still runs.
    {"spec": "nw45_vlsr", "name": "nw45_vlsr (45 nm)", "short": "nw45_vlsr", "replaced_by": "nw45_vlsr_realistic",
     "summary": "45 nm: 32-row weight load, 8 vector banks per array, two HBM4 stacks."},
    {"spec": "nw45_final", "name": "nw45_final (45 nm)", "short": "nw45_final", "replaced_by": "nw45_vlsr_realistic",
     "summary": "45 nm: 16-row weight load, pipelined folds, two HBM4 stacks."},
)
# Fast mode for a chip spec: every die held at one junction temperature, no HotSpot solve (as
# examples/chips/nw45_final_fast.yaml states it). The packaging bases state no W/mm² limit, so the density screen the
# fabrics use cannot price them.
FAST_CHIP_THERMAL = {"mode": "fixed", "junction_c": 25}
_CHIPS_CACHE: Dict[str, Any] = {"signature": None, "rows": None}


def is_chip(config: Mapping[str, Any]) -> bool:
    hw = config.get("hardware")
    extends = hw.get("extends") if isinstance(hw, Mapping) else hw
    return isinstance(extends, str) and extends.startswith(CHIP_PREFIX)


def _chip_name(config: Mapping[str, Any]) -> str:
    hw = config["hardware"]
    return (hw["extends"] if isinstance(hw, Mapping) else hw)[len(CHIP_PREFIX):]


def chip_spec_path(name: str) -> Path:
    path = resource_path("examples", "chips", f"{name}.yaml")
    if name not in {c["spec"] for c in CHIP_SPECS} or not path.is_file():
        raise ConfigError(f"hardware.extends: no chip spec named {name!r}")
    return path


def _fast_chip_spec(path: Path) -> Dict[str, Any]:
    from vlsr.chipspec import load_spec

    spec = load_spec(str(path))
    return spec if (spec.get("thermal") or {}).get("mode") == "fixed" else {**spec, "thermal": dict(FAST_CHIP_THERMAL)}


def _chip_problem(path: Path) -> Optional[str]:
    """Why this installation's engine cannot evaluate a chip spec in fast mode, or None when it can."""
    import inspect

    try:
        from vlsr.chipspec import compile_chip, runner
        from vlsr.spec import ThermalSpec

        if not hasattr(ThermalSpec, "fixed_junction_c") or "keep_result" not in inspect.signature(
                runner.evaluate).parameters:
            return "this engine has no fixed-junction mode for chip specs"
        compile_chip(_fast_chip_spec(path))
    except Exception as error:  # an older or partial engine: list the chip as unavailable, never break the presets
        return f"this engine cannot compile the chip spec ({type(error).__name__}: {error})"[:300]
    return None


def chip_presets() -> List[Dict[str, Any]]:
    """The listed reference chips as preset rows (category ``fabric``: our own designs), cached by file state."""
    listed = [c for c in CHIP_SPECS if "replaced_by" not in c]
    paths = {c["spec"]: resource_path("examples", "chips", f"{c['spec']}.yaml") for c in listed}
    signature = _presets_signature(list(paths.values()))
    with _PRESETS_LOCK:
        if _CHIPS_CACHE["signature"] == signature and _CHIPS_CACHE["rows"] is not None:
            return copy.deepcopy(_CHIPS_CACHE["rows"])
    rows = []
    for chip in listed:
        path = paths[chip["spec"]]
        if not path.is_file():
            continue
        problem = _chip_problem(path)
        rows.append({"id": CHIP_PREFIX + chip["spec"], "name": chip["name"], "short": chip["short"],
                     "aliases": [chip["spec"]], "category": "fabric", "kind": "chip", "summary": chip["summary"], "status": "design", "facts": chip["facts"], "proposal": chip.get("proposal"),
                     "record": dict.fromkeys(("decode", "prefill"), chip.get("record", "Only its parts were compared, with published circuits")), "installed_chips": 1,
                     "default_tp": 1, "default_pp": 1, "supported_formats": [], "llm_ready": problem is None,
                     "compatibility_note": f"Unavailable: {problem}" if problem else None})
    with _PRESETS_LOCK:
        _CHIPS_CACHE.update(signature=signature, rows=rows)
    return copy.deepcopy(rows)


def all_presets() -> List[Dict[str, Any]]:
    """The reference chips, then every preset under ``presets/hw``, each with the sizes of the error a comparison gives it (vlsr.compare)."""
    from vlsr.compare import side_sizes
    return [{**p, "side_errors": side_sizes(p["status"] != "built")} for p in chip_presets() + hardware_presets()]


def preset_ids() -> set:
    """Every id a configuration may name, the replaced reference chips among them."""
    return {p["id"] for p in all_presets()} | {CHIP_PREFIX + c["spec"] for c in CHIP_SPECS}


def _check_chip_config(cfg: Mapping[str, Any]) -> None:
    """A chip spec runs as the one chip it states: refuse the settings it would otherwise silently ignore."""
    chip_spec_path(_chip_name(cfg))
    hw = cfg["hardware"]
    extra = [f"hardware.{k}" for k in hw if k != "extends"] if isinstance(hw, Mapping) else []
    workload = cfg["workload"]
    extra += [f"workload.{k}" for k in workload if k not in (*CHIP_WORKLOAD_KEYS, "parallelism")]
    extra += [f"workload.parallelism.{k}" for k, v in (workload.get("parallelism") or {}).items() if v not in (None, 1)]
    extra += [k for k in cfg if k not in ("hardware", "workload") and cfg[k]]
    if extra:
        raise ConfigError(f"{extra[0]}: not a setting of a reference chip, which runs as the single chip its spec "
                          f"states (examples/chips/{_chip_name(cfg)}.yaml); change the model, phase, batch or context")


# ----------------------------------------------------------------------------------------------------------------
# Configuration handling
# ----------------------------------------------------------------------------------------------------------------

class _StrictLoader(UniqueKeyLoader):
    """How a configuration from a request is read: a repeated key would make the editor and the result differ."""

    REPEATED = "{key!r} is set twice"


def _yaml_error(error: yaml.YAMLError) -> str:
    """One line with the position, instead of PyYAML's excerpt of the text."""
    mark = getattr(error, "problem_mark", None) or getattr(error, "context_mark", None)
    problem = getattr(error, "problem", None) or getattr(error, "context", None) or str(error).splitlines()[0]
    if "'\\t'" in problem:
        problem = "a tab is not allowed here; indent with spaces"
    where = f"line {mark.line + 1}, column {mark.column + 1}: " if mark else ""
    return f"{where}{problem}"


MAX_ERROR_CHARS = 4000


def plain_error(message: Any) -> str:
    """An evaluator or schema error for the reader of the workbench: no server paths and no dump of the whole input."""
    # Bounded first: a message can quote a whole request, and the patterns below take more than linear time.
    text = re.sub(r"\s+", " ", str(message)[:MAX_ERROR_CHARS]).strip()
    if isinstance(message, KeyError):
        text = f"the configuration is missing {text}"
    fields = re.match(r"(.*?)\bfabric fields missing \[([^\]]*)\], unknown \[([^\]]*)\] in [\[{'\"]", text)
    if fields:
        prefix, missing, unknown = fields.groups()
        parts = ([f"unknown setting {unknown}"] if unknown else []) + ([f"missing setting {missing}"] if missing else [])
        text = prefix + "; ".join(parts)
    text = re.sub(r"(model file '[^']*' does not exist) at (?:<[^>]*>|\S+)", r"\1",
                  text.replace("; see vlsr design --list", ""))
    return _FILESYSTEM.sub(lambda path: re.split(r"[\\/]", path.group().rstrip("\\/"))[-1], text)[:2000]


# Why a design cannot run, for a reader that must not guess from the wording. ``memory`` is the only out-of-memory one;
# ``unavailable`` designs were not evaluated (missing characterization or solver), so they are not known to be infeasible.
INFEASIBLE_CATEGORIES = ("memory", "thermal", "power", "geometry", "topology", "timing", "precision", "configuration",
                         "unavailable", "other")
_CATEGORY_BY_ERROR = {"CapacityError": "memory", "BufferCapacityError": "memory", "CollectiveFeasibilityError": "topology",
                      "MemoryCharacterizationError": "unavailable", "GatherMemoryCharacterizationError": "unavailable",
                      "ProcessCapabilityError": "unavailable", "HubCacheMiss": "unavailable",
                      "ConfigError": "configuration"}
# Tried in order. A reason can name several subjects ("static power alone exceeds the thermal budget", "logic needs N mm²
# for compute, SRAM ..."), so each pattern matches what was exceeded, not every word that appears.
_CATEGORY_PATTERNS = tuple((category, re.compile(pattern, re.I)) for category, pattern in (
    ("unavailable", r"missing random-read parameters|states a positive vector_rates|lacks characterization|\bnot installed\b|binary not found|"
                    r"not available here|\bunavailable\b|\bunchecked\b|not in the local cache|timed out|"
                    r"worker stopped unexpectedly|evaluation was stopped"),
    ("memory", r"fits in no (?:memory|placement) level|out of memory|needs [\d.,e+]+ [KMGT]?B\b|\bB free\b|"
               r"exceeds .{0,40}capacity|cannot hold allocated tensors"),
    ("configuration", r"must be (?:an? )?(?:\w+ )?(?:positive|finite|mapping|list|string|number|integer|one of)\b|\bunknown (?:setting|field|hardware|workload)|"
                      r"\bmissing (?:setting|')|does not exist|not a setting|requests \d+ tokens|HTTP Error 40\d|"
                      r"is required|has no memory level|not valid YAML|needs a hardware section"),
    ("precision", r"no matmul unit supports|computes in '|\bconverter\b|unsupported format|no characterized conversion"),
    ("power", r"\bboard (?:power|limit)|power limit|\bdraws [\d.,e+]+ W\b"),
    ("thermal", r"\bthermal\b|\bjunction\b|\btemperature\b|W/mm|\bcooling\b"),
    ("timing", r"Gb/s per lane|\btiming\b"),
    ("geometry", r"mm²|\bmm2\b|\breticle|\boverlap"),
    ("topology", r"cannot be split|must divide|divisible by|(?:requires|needs|runs on) \d+ (?:ranks|chips)|"
                 r"topology does not hold"),
    ("memory", r"\bcapacity\b"),
))
_TENSOR_CLASSES = {"kv_cache": "KV cache", "weight": "weights", "embedding_table": "embedding table",
                   "activation": "activations", "state": "recurrent state"}
_REASON_LIMIT = 180


def infeasible_category(reason: Any, error_type: Optional[str] = None) -> str:
    """One of ``INFEASIBLE_CATEGORIES`` for a refusal's text and, where the evaluator raised one, its error class."""
    if error_type in _CATEGORY_BY_ERROR:
        return _CATEGORY_BY_ERROR[error_type]
    text = str(reason or "")
    return next((category for category, pattern in _CATEGORY_PATTERNS if pattern.search(text)), "other")


def _bytes_text(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if value < 1000 or unit == "PB":
            return f"{value:.3g} {unit}"
        value /= 1000
    raise AssertionError


def _short_memory_reason(text: str) -> Optional[str]:
    tensor = re.search(r"tensor '([^']+)' \((?:(\w+), )?([\d.e+]+) B", text)
    if not tensor:
        return None
    name, cls, size = tensor.groups()
    what = f"{_TENSOR_CLASSES.get(cls, (cls or 'tensor').replace('_', ' '))} {name} ({_bytes_text(float(size))})"
    levels = [(float(total), float(free), level) for level, free, total in re.findall(r"(\w+): ([\d.e+]+)/([\d.e+]+) B free", text)]
    if levels:
        total, free, level = max(levels)
        level = next((kind.upper() for kind in ("hbm", "gddr", "lpddr", "sram", "dram") if kind in level.lower()), level)
        if float(size) > total:
            return f"Does not fit: {what} alone is more than the chip's {_bytes_text(total)} of {level}"
        return f"Does not fit in the chip's {_bytes_text(total)} of {level}: {_bytes_text(free)} were left when {what} came"
    return f"Does not fit in the chip's memory: no room for {what}"


def infeasible_reason(reason: Any, category: Optional[str] = None) -> Optional[str]:
    """One sentence for a badge or tooltip; ``refusal_reason`` keeps the evaluator's full text."""
    text = plain_error(reason) if reason else ""
    if not text:
        return None
    category = category or infeasible_category(text)
    if category == "memory" and (short := _short_memory_reason(text)):
        return short
    if m := re.search(r"(num_\w*heads)=(\d+) cannot be split over tp=(\d+)", text):
        heads = "key/value heads" if "key_value" in m[1] else "attention heads"
        return f"Tensor parallel {m[3]} does not divide the model's {m[2]} {heads}"
    if m := re.search(r"\btp: (\d+) (attention|key/value) heads cannot be split over (\d+) chips", text):
        return f"Tensor parallel {m[3]} does not divide the model's {m[1]} {m[2]} heads"
    if m := re.search(r"(?:requires|needs|runs on) (\d+) (?:ranks|chips) but .*?(?:installs |system\.chips=)(\d+)", text):
        return f"Needs {m[1]} chips, but the hardware has {m[2]}"
    if m := re.search(r"computes in '(\w+)' but no matmul unit supports it", text):
        return f"Part of this model computes in {FORMAT_LABELS.get(m[1], m[1].upper())}, and no matrix unit of this chip does"
    if m := re.search(r"needs '(\w+)' element-ops but no vector unit on '[^']*' states a positive", text):
        return f"The chip's file states no rate for {m[1].replace('int_', 'integer ').replace('_', ' ')}, which this model needs"
    if m := re.search(r"no characterized conversion from (\w+) to (\w+)", text):
        return f"The weights are {FORMAT_LABELS.get(m[1], m[1].upper())}, and this chip has no unit that turns them into {FORMAT_LABELS.get(m[2], m[2].upper())}"
    if m := re.search(r"workload\.context requests (\d+) tokens, but .* supports (\d+)", text):
        return f"Context of {int(m[1]):,} tokens exceeds the model's {int(m[2]):,}"
    if m := re.search(r"from memory level '(\w+)' .*missing random-read parameters: (.+)", text):
        return f"The hardware does not state how memory level {m[1]} serves random reads (missing {m[2]})"[:_REASON_LIMIT]
    if m := re.match(r"HTTP Error (\d+)", text):
        return f"The model could not be read from the Hugging Face Hub (HTTP {m[1]})"
    text = re.sub(r"\s*\([^()]*(?:\([^()]*\)[^()]*)*\)\s*$", "", re.split(r"; |\. (?=[A-Z])", text)[0]) or text
    if len(text) > _REASON_LIMIT:
        text = text[:_REASON_LIMIT].rsplit(" ", 1)[0] + "…"
    return text if re.match(r"\w+[._]", text) else text[:1].upper() + text[1:]


def infeasibility(reason: Any, error_type: Optional[str] = None) -> Dict[str, Optional[str]]:
    """The payload fields that say why a design does not run; both null for one that does (no reason)."""
    if not reason:
        return {"infeasible_reason": None, "infeasible_category": None}
    category = infeasible_category(plain_error(reason), error_type)
    return {"infeasible_reason": infeasible_reason(reason, category), "infeasible_category": category}


MAX_YAML_NODES = 20_000         # counted with every alias expanded, as the evaluator and the responses expand them
MAX_YAML_DEPTH = 64


MAX_INTEGER = 10 ** 30          # above every quantity a design states; larger ones only cost time and break JSON


def _check_yaml_nodes(root: yaml.Node) -> None:
    """Refuse a document whose aliases expand past the node limit, recurse, or nest too deeply, before building it."""
    try:
        check_nodes(root, MAX_YAML_NODES, MAX_YAML_DEPTH)
    except YamlLimitError as error:
        raise ConfigError(str(error)) from None


def check_values(value: Any, path: str = "") -> None:
    """Refuse values from a request that no field takes and that JSON, YAML or a file name cannot carry."""
    pending, count = [(value, path, 1)], 0
    while pending:
        item, where, depth = pending.pop()
        count += 1
        problem = None
        if count > MAX_YAML_NODES:
            raise ConfigError(f"the configuration holds more than {MAX_YAML_NODES:,} values")
        if depth > MAX_YAML_DEPTH:
            raise ConfigError(f"the configuration is nested more than {MAX_YAML_DEPTH} levels deep")
        if isinstance(item, Mapping):
            for key, child in item.items():
                pending += [(key, f"{where} key" if where else "key", depth + 1),
                            (child, f"{where}.{str(key)[:40]}" if where else str(key)[:40], depth + 1)]
        elif isinstance(item, list):
            pending += [(child, f"{where}[{index}]", depth + 1) for index, child in enumerate(item)]
        elif isinstance(item, float):
            problem = None if math.isfinite(item) else "must be a finite number"
        elif isinstance(item, int):
            problem = None if abs(item) <= MAX_INTEGER else "is too large a number"
        elif isinstance(item, str):
            if "\0" in item or any("\ud800" <= c <= "\udfff" for c in item):
                problem = "contains a null byte or an unpaired surrogate"
        elif item is not None and not isinstance(item, datetime.date):
            problem = f"must be plain text, a number, a list or a mapping, not a YAML {type(item).__name__}"
        if problem:
            raise ConfigError(f"{where or 'the value'} {problem}".encode("utf-8", "replace").decode())


def load_yaml(text: str) -> Any:
    """Strict, size-bounded ``yaml.safe_load`` for text from a request."""
    try:
        data = load_checked(text, _StrictLoader, max_nodes=MAX_YAML_NODES, max_depth=MAX_YAML_DEPTH)
    except YamlLimitError as error:
        raise ConfigError(str(error)) from None
    except yaml.YAMLError as error:
        raise ConfigError(f"The configuration is not valid YAML: {_yaml_error(error)}") from error
    check_values(data)
    return data


def parse_config(text: str) -> Dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ConfigError("config_yaml is empty")
    data = load_yaml(text)
    if not isinstance(data, dict):
        raise ConfigError("config_yaml must be a mapping with hardware: and workload: sections")
    if "hardware" not in data:
        raise ConfigError("config_yaml needs a hardware: section (e.g. hardware: {extends: fabric_hbm})")
    if "workload" not in data or not isinstance(data["workload"], dict):
        raise ConfigError("config_yaml needs a workload: mapping (model, phase, batch, context)")
    if "model" not in data["workload"]:
        raise ConfigError("workload.model is required (a bundled model id such as qwen3_8b, or a config path)")
    _check_model(data["workload"]["model"])
    return data


def dump_yaml(data: Mapping[str, Any]) -> str:
    return yaml.safe_dump(_plain(data), sort_keys=False, allow_unicode=True, default_flow_style=False)


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def resolve(config: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """The configuration with workbench defaults filled in, and a list of the fields that were filled."""
    resolved = copy.deepcopy(dict(config))
    if isinstance(resolved["hardware"], str):
        resolved["hardware"] = {"extends": resolved["hardware"]}
    workload = resolved["workload"]
    filled = []
    for key, value in DEFAULT_WORKLOAD.items():
        if key not in workload:
            workload[key] = value
            filled.append(f"workload.{key}")
    return resolved, filled + _complete_workload(resolved)


def _complete_workload(cfg: Dict[str, Any]) -> List[str]:
    """Spell format shorthands (``fp8``) out as the evaluator names them, and state the chunk length that prefill of a
    linear-attention model needs. Returns the paths that were filled in."""
    workload = cfg["workload"]
    precision = workload.get("precision")
    if isinstance(precision, dict):
        workload["precision"] = {role: FORMAT_ALIASES.get(fmt, fmt) if isinstance(fmt, str) else fmt
                                 for role, fmt in precision.items()}
    if workload.get("phase") == "prefill" and not is_chip(cfg) and get_path(cfg, GDN_CHUNK_PATH) is None \
            and isinstance(workload.get("build", {}), dict) \
            and model_traits(workload.get("model"))["linear_attention"]:
        set_path(cfg, GDN_CHUNK_PATH, GDN_CHUNK_SIZE)
        return [GDN_CHUNK_PATH]
    return []


def get_path(data: Mapping[str, Any], path: str, default=None):
    node: Any = data
    for part in path.split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        else:
            return default
    return node


def set_path(data: Dict[str, Any], path: str, value) -> Dict[str, Any]:
    parts = path.split(".")
    node = data
    for part in parts[:-1]:
        if isinstance(node.get(part), str) and part == "hardware":
            node[part] = {"extends": node[part]}
        if not isinstance(node.get(part), dict):
            node[part] = {} if node.get(part) in (None, True) else node[part]
            if not isinstance(node[part], dict):
                raise ConfigError(f"cannot set {path}: {part} is not a mapping")
        node = node[part]
    if value is None:
        node.pop(parts[-1], None)
    else:
        node[parts[-1]] = value
    return data


@functools.lru_cache(maxsize=None)
def _memory_levels(preset: str) -> Tuple[Tuple[str, str], ...]:
    """(name, technology) of each memory level a packaged preset declares, innermost first; empty for other hardware."""
    path = next((p for p in _PRESETS_ROOT.rglob(f"{preset}.yaml")), None) if re.fullmatch(r"\w+", preset) else None
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    return tuple((str(row["name"]), str(row.get("technology") or "").lower())
                 for row in data.get("tiers") or data.get("memory") or [] if isinstance(row, dict) and row.get("name"))


def retarget_prefetch(config: Dict[str, Any]) -> bool:
    """Point ``options.weight_prefetch`` at memory levels the preset has; its defaults (hbm into sram) are one design's.

    Returns False when the preset has no memory outside its SRAM to prefetch from; the option is then left as it is.
    """
    hw, prefetch = config.get("hardware"), get_path(config, "options.weight_prefetch")
    levels = _memory_levels(str(hw.get("extends") if isinstance(hw, Mapping) else hw))
    if prefetch in (None, False) or not levels or (isinstance(hw, Mapping) and ({"tiers", "memory"} & set(hw))):
        return True
    stated = dict(prefetch) if isinstance(prefetch, Mapping) else {}
    names = [name for name, _ in levels]
    if stated.get("source", "hbm") in names and stated.get("staging", "sram") in names:
        return True
    sram = [name for name, technology in levels if technology == "sram"]
    outer = [name for name, technology in levels if technology != "sram"]
    if not sram or not outer:
        return False
    set_path(config, "options.weight_prefetch",
             {**stated, "source": outer[-1], "staging": "sram" if "sram" in sram else sram[-1]})
    return True


def _drop_prefetch(config: Dict[str, Any]) -> None:
    config["options"].pop("weight_prefetch", None)
    if not config["options"]:
        del config["options"]


def with_value(config: Mapping[str, Any], path: str, value) -> Dict[str, Any]:
    out = copy.deepcopy(dict(config))
    if path == "hardware.extends" and str(value).startswith(CHIP_PREFIX):
        # A reference chip takes its hardware, options, precision and chip count from its spec.
        workload = out.get("workload") or {}
        return {"hardware": {"extends": value},
                "workload": {k: v for k, v in workload.items() if k in CHIP_WORKLOAD_KEYS}}
    if path == "hardware.extends" and isinstance(out.get("hardware"), dict):
        hw = out["hardware"]
        out["hardware"] = {**hw, "extends": value}
        if not retarget_prefetch(out):
            _drop_prefetch(out)
        return out
    set_path(out, path, value)
    if path in ("options.weight_prefetch", *PREFETCH_KNOBS):
        retarget_prefetch(out)
    return out


def flatten(data: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(data, Mapping):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, Mapping) and value:
                out.update(flatten(value, path))
            else:
                out[path] = value
    else:
        out[prefix] = data
    return out


def diff_lines(before: Mapping[str, Any], after: Mapping[str, Any]) -> List[str]:
    a, b = flatten(before), flatten(after)
    lines = []
    for path in sorted(set(a) | set(b)):
        if path in a and path not in b:
            lines.append(f"- {path}: {_fmt(a[path])}")
        elif path in b and path not in a:
            lines.append(f"+ {path}: {_fmt(b[path])}")
        elif a[path] != b[path]:
            lines.append(f"- {path}: {_fmt(a[path])}")
            lines.append(f"+ {path}: {_fmt(b[path])}")
    return lines


def _fmt(value) -> str:
    if isinstance(value, (dict, list)):
        return yaml.safe_dump(_plain(value), default_flow_style=True).strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def cache_key(resolved: Any, thermal_mode: str) -> str:
    """SHA-256 of the resolved configuration (canonical form, so key order does not matter) and the thermal mode."""
    data = yaml.safe_load(resolved) if isinstance(resolved, str) else resolved
    canonical = json.dumps(_plain(data), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{canonical}\n--thermal:{thermal_mode}".encode()).hexdigest()


_FILE_KEYS = {"model", "floorplan", "extends", "characterization", "thermal_stack", "file", "process"}


# Settings of the evaluator that also name a file or a directory, checked like the ones above on the hosted workbench.
_HOSTED_FILE_KEYS = _FILE_KEYS | {"stack", "link_activity", "link_miller", "expert_probs", "expert_routing", "tech",
                                  "macro_manifest", "tokenizer_file", "timeloop_search_budget_file", "document"}
# Settings that choose where the server writes, or how much of the machine one search takes.
_HOSTED_REFUSED_KEYS = {"timeloop_cache_dir", "timeloop_keep_workdir", "timeloop_threads"}


def _leaves_bundled_data(value: str, names_file: bool) -> bool:
    parts = re.split(r"[\\/]", value)
    if value.startswith(("/", "~", "\\")) or re.match(r"[A-Za-z]:[\\/]|\s*file:", value, re.I) or ".." in parts:
        return True
    # A bundled file is never hidden (.env, .git/config) and never a URL.
    return names_file and ("://" in value or any(part.startswith(".") and part != "." for part in parts))


def _check_paths(value, path: str = "") -> None:
    """Hosted mode: refuse file references that leave the bundled data (absolute paths, home, parent dirs, URLs)."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            where = f"{path}.{key}" if path else str(key)
            if key in _HOSTED_REFUSED_KEYS:
                raise ConfigError(f"{where}: not available on the hosted workbench; run it locally to set it")
            _check_paths(item, where)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            _check_paths(item, f"{path}[{index}]")
    elif isinstance(value, str):
        last = path.rsplit(".", 1)[-1].split("[")[0]
        # A citation (source.document) may be a web address.
        names_file = last in _HOSTED_FILE_KEYS and not (last == "document" and re.match(r"https?://", value))
        if (names_file or "/" in value or "\\" in value or value[:5].lower() == "file:") \
                and _leaves_bundled_data(value, names_file):
            raise ConfigError(f"{path[:200]}: file references outside the bundled data are not allowed on the hosted "
                              f"workbench; run it locally to use your own files")


def _check_model(model: Any) -> None:
    if model is not None and not isinstance(model, str):
        raise ConfigError("workload.model must be a bundled model id such as qwen3_8b, or a config path")


def _hub_model(workload: Mapping[str, Any], *, hosted: bool) -> Optional[Path]:
    """The file of a model named by its Hugging Face id or link, downloaded here because workers have no network."""
    model = workload.get("model")
    if not isinstance(model, str) or model in MODEL_IDS or model.startswith("local:"):
        return None
    try:
        ref = hub_reference(model, workload.get("revision"))
        if ref is None or (not looks_like_url(model) and (repo_root() / model).exists()):
            return None
        bundled = bundled_model(ref, MODELS)
        if bundled is not None:
            return model_path(bundled["id"])
        # The hosted workbench makes no request; its workers read what the image has cached.
        return cached_directory(ref) if hosted else model_directory(ref)
    except HubError as error:
        raise ConfigError(str(error)) from None
    except (OSError, ValueError) as error:
        raise ConfigError(f"workload.model: {error}") from None


def evaluation_config(resolved: Mapping[str, Any], *, hosted: bool, local_dir: Optional[Path]) -> Dict[str, Any]:
    """The mapping handed to the evaluator: bundled model ids and local preset names become file paths."""
    if hosted:
        _check_paths(resolved)
    cfg = copy.deepcopy(dict(resolved))
    imported = _hub_model(cfg["workload"], hosted=hosted)
    _complete_workload(cfg)     # a sweep changes the phase or a format after the configuration was resolved
    model = cfg["workload"].get("model")
    if imported is None:
        _check_model(model)
    if imported is not None:
        cfg["workload"]["model"] = str(imported)
        cfg["workload"].pop("revision", None)       # the file is that revision
    elif isinstance(model, str) and model in MODEL_IDS:
        cfg["workload"]["model"] = str(model_path(model))
    elif isinstance(model, str) and model.startswith("local:"):
        if hosted or local_dir is None:
            raise ConfigError("local models are not available on the hosted workbench")
        name = model.split(":", 1)[1]
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", name):
            raise ConfigError(f"workload.model: invalid local preset name {name!r}")
        for suffix in (".config.json", ".workload.json"):
            if (local_dir / f"{name}{suffix}").is_file():
                cfg["workload"]["model"] = str(local_dir / f"{name}{suffix}")
                break
        else:
            raise ConfigError(f"workload.model: no local model or workload named {name!r}")
    if is_chip(cfg):
        _check_chip_config(cfg)
        return cfg
    hw = cfg.get("hardware")
    extends = hw.get("extends") if isinstance(hw, dict) else hw
    if isinstance(extends, str) and extends.startswith("local:"):
        if hosted or local_dir is None:
            raise ConfigError("local presets are not available on the hosted workbench")
        name = extends.split(":", 1)[1]
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", name):
            raise ConfigError(f"hardware.extends: invalid local preset name {name!r}")
        path = local_dir / f"{name}.yaml"
        if not path.is_file():
            raise ConfigError(f"hardware.extends: no local preset named {name!r}")
        stored = load_yaml(path.read_text(encoding="utf-8")) or {}
        stored_hw = stored.get("hardware", stored) if isinstance(stored, dict) else stored
        if isinstance(stored_hw, dict) and stored_hw.get("format") == "vlsr.rates/1" and isinstance(hw, dict) \
                and set(hw) == {"extends"}:
            cfg["hardware"] = stored_hw
        else:
            hw_path = path if not (isinstance(stored, dict) and "hardware" in stored) else _hardware_only(path, stored)
            if isinstance(hw, dict):
                cfg["hardware"] = {**hw, "extends": str(hw_path)}
            else:
                cfg["hardware"] = str(hw_path)
    return cfg


def cli_config(resolved: Mapping[str, Any]) -> Dict[str, Any]:
    """The configuration as a file the command line reads from the repository root (bundled ids become paths)."""
    cfg = copy.deepcopy(dict(resolved))
    model = get_path(cfg, "workload.model")
    if isinstance(model, str) and model in MODEL_IDS:
        cfg["workload"]["model"] = "./" + MODEL_IDS[model]["path"]
    return cfg


def _hardware_only(path: Path, stored: Mapping[str, Any]) -> Path:
    target = path.with_suffix(".hardware.yaml")
    target.write_text(dump_yaml(stored["hardware"]))
    return target


# ----------------------------------------------------------------------------------------------------------------
# Worker side
# ----------------------------------------------------------------------------------------------------------------

_ORIGINAL_THERMAL: Any = "unset"


_ABANDONED: Any = None      # in a worker: one flag per task slot, set by the server when nobody waits any more
ABANDON_CHECK_S = 0.25


class _Abandoned(BaseException):
    """Ends an abandoned task inside its worker. Not an Exception, so no evaluator handler takes it for a refusal."""


def _run_task(slot: Optional[int], fn: Callable, args: tuple, kwargs: Mapping[str, Any]):
    """Run one task in a worker, giving the worker back soon after the last caller stops waiting.

    A process pool cannot cancel a running call, so a timer looks at the task's flag from the worker's main thread and
    unwinds the call. Platforms without interval timers run the call to its end.
    """
    if slot is None or _ABANDONED is None or not hasattr(signal, "setitimer"):
        return fn(*args, **kwargs)

    def check(signum=None, frame=None):
        if _ABANDONED[slot]:
            signal.setitimer(signal.ITIMER_REAL, 0)     # once: the unwinding must not be interrupted again
            raise _Abandoned()

    check()
    previous = signal.signal(signal.SIGALRM, check)
    signal.setitimer(signal.ITIMER_REAL, ABANDON_CHECK_S, ABANDON_CHECK_S)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _worker_init(abandoned: Any = None) -> None:
    global _ABANDONED
    if abandoned is not None:
        _ABANDONED = abandoned
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    import warnings

    warnings.simplefilter("ignore")
    import vlsr.design  # noqa: F401  (warm the imports once per worker)
    from vlsr.process_tuning import relax_garbage_collector

    relax_garbage_collector()


def _set_thermal_mode(mode: str) -> None:
    """Fast mode: the power-density screen for designs that state no thermal model. Process-local to the worker."""
    global _ORIGINAL_THERMAL
    from vlsr import backends

    if _ORIGINAL_THERMAL == "unset":
        _ORIGINAL_THERMAL = backends.DEFAULT_THERMAL_MODEL
    backends.DEFAULT_THERMAL_MODEL = None if mode == "fast" else _ORIGINAL_THERMAL


def _run_chip(cfg: Mapping[str, Any], thermal_mode: str, root: str) -> Dict[str, Any]:
    """The full evaluator result of a reference chip at one point."""
    from vlsr.chipspec import compile_chip, load_spec, runner

    path = chip_spec_path(_chip_name(cfg))
    compiled = compile_chip(_fast_chip_spec(path) if thermal_mode == "fast" else load_spec(str(path)))
    workload = cfg["workload"]
    model = Path(root) / str(workload["model"])
    if not model.exists():      # said here, while the name is still the one the design gives
        raise FileNotFoundError(f"workload.model: model file {str(workload['model'])!r} does not exist")
    row = runner.evaluate(compiled, str(model), int(workload["batch"]), int(workload["context"]), workload["phase"],
                          keep_result=True, options=dict(cfg.get("options") or {}))
    if not row.get("feasible") or not row.get("result"):
        raise ValueError(row.get("error") or "the evaluator refused this point")
    return row["result"]


def run_point(cfg: Mapping[str, Any], thermal_mode: str, root: str, *, memory_table: bool = False,
              floorplan: bool = False) -> Dict[str, Any]:
    """Evaluate one configuration and return a compact, JSON-ready summary. Runs inside a worker process."""
    import warnings

    from vlsr.design import _PrivateDesignMapping, evaluate_config

    _set_thermal_mode(thermal_mode)
    # This copy is never shared, so memory pricing need not re-check it for caller edits on every lookup.
    cfg = _PrivateDesignMapping(copy.deepcopy(dict(cfg)))
    if thermal_mode == "fast":
        options = cfg.setdefault("options", {}) if isinstance(cfg.get("options", {}), dict) else cfg["options"]
        if isinstance(options, dict):
            options.setdefault("estimate_range", False)
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = (_run_chip(cfg, thermal_mode, root) if is_chip(cfg)
                      else evaluate_config(cfg, config_dir=Path(root)))
        except Exception as error:  # a refused or infeasible design is an answer, not a crash
            return {"ok": True, "feasible": False, "error_type": type(error).__name__,
                    "refusal_reason": plain_error(error), **infeasibility(error, type(error).__name__),
                    "elapsed_ms": _ms(started)}
    summary = summarize(result)
    summary["elapsed_ms"] = _ms(started)
    if is_chip(cfg) and thermal_mode == "fast":
        # The junction was held at a stated temperature, not solved: report no solver, no peak and no temperature map.
        summary["thermal"].update(model="fixed_junction", fixed_junction_c=float(FAST_CHIP_THERMAL["junction_c"]),
                                  peak_temp_c=None, block_temperature_c={}, layer_temperatures_c=[])
    if memory_table:
        summary["memory_table"] = _memory_table(cfg, root)
    if floorplan:
        summary["floorplan_svg"] = _floorplan_svg(result, summary)
    summary["thermal_svg"] = thermal_svg(summary)
    return summary


def data_archive(cfg: Mapping[str, Any], thermal_mode: str, root: str) -> bytes:
    """The step on screen as tables: the files ``vlsr roofline --data`` writes, zipped, with the configuration. Runs inside a worker process."""
    import warnings

    from vlsr import export

    _set_thermal_mode(thermal_mode)
    workload = dict(cfg["workload"])
    model = Path(root) / str(workload["model"])
    point = dict(phase=workload["phase"], batch=int(workload["batch"]), context=int(workload["context"]))
    if is_chip(cfg):
        path = chip_spec_path(_chip_name(cfg))
        chip = _fast_chip_spec(path) if thermal_mode == "fast" else str(path)
    else:
        chip = {**copy.deepcopy(dict(cfg)), "options": {"estimate_range": False, **(cfg.get("options") or {})}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report, result = export.capture(str(model), chip, **point)
    return export.archive(report, result, {"configuration.yaml": dump_yaml(cfg)})


def _ms(started: float) -> int:
    return int(round((time.perf_counter() - started) * 1000))


def _num(value) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def summarize(result: Mapping[str, Any]) -> Dict[str, Any]:
    res = result.get("results", result) or {}
    hw = result.get("hardware") if isinstance(result.get("hardware"), dict) else {}
    feasible = res.get("feasible")
    reasons = res.get("infeasibility_reasons") or []
    thermal = dict(res.get("thermal_detail") or {})
    constraint_thermal = (result.get("constraints") or {}).get("thermal") or {}
    cost = result.get("cost_proxy") or {}
    dies = [{k: d.get(k) for k in ("name", "role", "node", "area_mm2", "count")}
            for d in (hw.get("dies") or []) if isinstance(d, dict)]
    memory = {}
    for name, row in (hw.get("memory") or {}).items() if isinstance(hw.get("memory"), dict) else []:
        if isinstance(row, dict):
            memory[name] = {k: row.get(k) for k in ("technology", "attachment", "host", "instances", "delivery")}
    logic = hw.get("logic") if isinstance(hw.get("logic"), dict) else {}
    evidence = ((hw.get("input_evidence") or {}).get("fields") or {}) if isinstance(hw.get("input_evidence"), dict) \
        else {}
    evidence_rows = {}
    for path, row in evidence.items():
        if isinstance(row, dict):
            source = row.get("source") or row.get("reason") or row.get("basis") or ""
            evidence_rows[path] = {"kind": row.get("kind"), "value": _jsonable(row.get("value")),
                                   "source": re.sub(r"\s+", " ", str(source))[:300]}
    defaults = []
    for row in res.get("default_assumptions") or []:
        if not isinstance(row, dict):
            continue
        sens = (row.get("sensitivity") or {}) if isinstance(row.get("sensitivity"), dict) else {}
        tps = sens.get("tokens_per_s_change_fraction") or {}
        tpj = sens.get("tokens_per_j_change_fraction") or {}
        defaults.append({"path": row.get("path"), "value": _jsonable(row.get("value")),
                         "basis": re.sub(r"\s+", " ", str(row.get("basis") or ""))[:300],
                         "source_class": row.get("source_class"),
                         "tokens_per_s_change": {k: _num(v) for k, v in tps.items()} if tps else None,
                         "tokens_per_j_change": {k: _num(v) for k, v in tpj.items()} if tpj else None})
    peak = _peak_temperature(constraint_thermal) if isinstance(constraint_thermal, dict) else None
    constraints = result.get("constraints") if isinstance(result.get("constraints"), Mapping) else {}
    unchecked_limit = constraints.get("thermal_constraint") if isinstance(constraints.get("thermal_constraint"), Mapping) else {}
    unpublished = hw.get("unpublished_inputs") if isinstance(hw.get("unpublished_inputs"), Mapping) else {}
    thermal_missing = [str(p) for p in (thermal.get("missing") or constraint_thermal.get("missing")
                                        or unchecked_limit.get("missing") or []) if p]
    thermal_reason = thermal.get("reason") or constraint_thermal.get("reason")
    board_limit_w, board_limit_status = _board_limit(constraints)
    return {
        "ok": True,
        "feasible": bool(feasible) if feasible is not None else None,
        "refusal_reason": "; ".join(map(plain_error, reasons)) or None if feasible is False else None,
        **infeasibility((reasons or ["the evaluator refused this design"])[0] if feasible is False else None),
        "error_type": None,
        "kind": result.get("kind"),
        "tokens_per_s": _num(res.get("tokens_per_s")),
        "power_w": _num(res.get("power_w")),
        **running(res, result.get("workload") if isinstance(result.get("workload"), Mapping) else None),
        "power_on_die_w": _num(res.get("power_on_die_w")),
        "power_density_w_mm2": _num(res.get("power_density_w_mm2")),
        "step_time_s": _num(res.get("step_time_s")),
        "throttle_factor": _num(res.get("throttle_factor")),
        "chips": res.get("chips"),
        "batch": res.get("batch"),
        "seq_len": res.get("seq_len"),
        "phase": res.get("phase"),
        "time_by_component": {k: _num(v) for k, v in (res.get("time_by_component") or {}).items()},
        "energy_by_component": {k: _num(v) for k, v in (res.get("energy_by_component") or {}).items()},
        # Bytes one active chip moves in a step, per memory tier and over its chip-to-chip links.
        "traffic": {"memory": {k: _num(v) for k, v in (constraints.get("bytes_moved_by_tier") or {}).items()},
                    "network": sum(_num(path.get("wire_bytes")) or 0.0 for path in
                                   (constraints.get("collective_path_per_rank") or {}).values()
                                   if isinstance(path, Mapping))},
        "precision": dict((result.get("workload") or {}).get("precision") or {}),
        "thermal": {"model": thermal.get("model") or constraint_thermal.get("model"),
                    "status": constraint_thermal.get("status"),
                    "reason": constraint_thermal.get("reason"),
                    "screen_status": thermal.get("screen_status") or constraint_thermal.get("screen_status"),
                    "w_per_mm2": _num(thermal.get("w_per_mm2")),
                    # The stated density limit, also when the screen could not run (the evaluator still records it).
                    "max_w_per_mm2": _num(thermal.get("max_w_per_mm2")) if _num(thermal.get("max_w_per_mm2")) is not None
                    else _num(unchecked_limit.get("limit_w_per_mm2")),
                    "area_mm2": _num(thermal.get("area_mm2")),
                    "peak_temp_c": peak,
                    "stack": thermal.get("stack") or constraint_thermal.get("stack"),
                    "cooler": thermal.get("cooler") or constraint_thermal.get("cooler"),
                    # Only a junction limit the hardware states (HotSpot tj_max_c); never a made-up default.
                    "limit_c": _num(thermal.get("limit_c") or constraint_thermal.get("limit_c"))
                    or _junction_limit(thermal) or _junction_limit(constraint_thermal),
                    "missing": thermal_missing,
                    "unchecked_reason": plain_thermal_reason(thermal_reason, thermal_missing, unpublished)
                    if thermal_reason or thermal_missing else None,
                    "unchecked_detail": _unpublished_scope(thermal_missing, unpublished),
                    "board_limit_w": board_limit_w,
                    "board_limit_scope": "per chip" if board_limit_w is not None else None,
                    "board_limit_status": board_limit_status,
                    # 0 °C is a stated ambient, not a missing one.
                    "ambient_c": next((t for t in (_num(row.get("ambient_c")) for row in (thermal, constraint_thermal)
                                                   if isinstance(row, Mapping)) if t is not None), 25.0),
                    "block_temperature_c": _extract_block_temps(
                        thermal, constraint_thermal,
                        die=next((d["name"] for d in dies if (d.get("role") or "logic") == "logic"), None)),
                    "layer_temperatures_c": _extract_layer_temps(thermal, constraint_thermal)},
        "dies": dies,
        "package_area_mm2": _package_area(hw, evidence),
        "memory": memory,
        "logic": _logic_summary(logic),
        "has_floorplan": bool(hw.get("floorplan")),
        "floorplan_geometry": _extract_floorplan_geometry(hw),
        "network_topology": ((hw.get("network") or {}).get("topology") if isinstance(hw.get("network"), Mapping) else None),
        "cost_usd": {k: _num(v) for k, v in (cost.get("total_usd") or {}).items()},
        "cost_basis": cost.get("basis"),
        "evidence": evidence_rows,
        "default_assumptions": defaults,
        "metrics_scope": res.get("metrics_scope"),
        "evidence_status": res.get("evidence_status"),
        "warnings": [str(w) for w in (res.get("warnings") or [])][:20],
        # A table this step reads from host memory, because the chip's own memory does not hold it (vlsr.lookup_tables).
        **({"memory_note": res["lookup_tables"]["text"]} if res.get("lookup_tables") else {}),
        # A GPU step that the default sampler sets (vlsr.gpu_sampler): the row must not be read as the GPU's speed.
        **({"sampler_note": res["sampler_note"]} if res.get("sampler_note") else {}),
        "diagnostics": [str(d) for d in (result.get("diagnostics") or [])][:20],
        "memory_residency": {k: _num(v) for k, v in (res.get("residency_by_level") or {}).items()},
    }



MAX_DRAWN_BLOCKS = 256      # presentation: blocks per die sent to the drawing; the rest are counted, not dropped silently

_BLOCK_KIND_ROLES = {"array": "mxu", "sram": "sram", "phy": "wire", "bond": "wire", "collective": "wire", "serving": "wire"}
_BLOCK_WORD_ROLES = ((("array", "mxu", "pe"), "mxu"), (("sram", "cache", "buf", "buffer"), "sram"),
                     (("vec", "vector", "vpu"), "vpu"), (("phy", "io", "noc", "bus", "router"), "wire"))


def _block_role(name: str) -> str:
    """What a floorplan block is drawn as. A compiled block ID states its kind first (``sram/<tier>/0/0``), and that
    decides, whatever the tier is called; other names are read by whole words."""
    low = name.lower()
    if role := _BLOCK_KIND_ROLES.get(low.split("/", 1)[0]):
        return role
    words = {w for w in re.split(r"[^a-z]+", low) if w}
    return next((role for keys, role in _BLOCK_WORD_ROLES if words & set(keys)), "logic")


def _mm(value: float) -> float:
    """Millimetres to the micron; a smaller nonzero length keeps its own digits instead of rounding to nothing."""
    return round(value, 3) or float(f"{value:.3g}")


def _repeat(array: Mapping[str, Any], key: str) -> int:
    n = _num(array.get(key))
    return int(n) if n is not None and n >= 1 else 1


def _die_blocks(blocks: Mapping[str, Any]) -> Tuple[List[Tuple[Dict[str, Any], tuple]], int, List[str]]:
    """The die's blocks (row, exact box), how many are left out past the drawing cap, and those that have no box."""
    out, omitted, issues = [], 0, []
    for bid, spec in blocks.items():
        spec = spec if isinstance(spec, Mapping) else {}
        x, y, w, h = (_num(spec.get(k)) for k in ("x_mm", "y_mm", "width_mm", "height_mm"))
        if x is None or y is None or w is None or h is None or w <= 0 or h <= 0:
            issues.append(f"block {bid} is not drawn: it has no finite position and positive size")
            continue
        array = spec["array"] if isinstance(spec.get("array"), Mapping) else {}
        rows, cols = _repeat(array, "rows"), _repeat(array, "columns")
        pitch = array.get("pitch_mm")
        px, py = (_num(v) or 0.0 for v in (pitch if isinstance(pitch, (list, tuple)) and len(pitch) == 2 else (0, 0)))
        room = MAX_DRAWN_BLOCKS - len(out)
        for i in range(min(rows * cols, room)):
            r, c = divmod(i, cols)
            box = (x + c * px, y + r * py, w, h)
            out.append(({"id": str(bid) if rows * cols == 1 else f"{bid}[{r},{c}]", "base_id": str(bid),
                         "role": _block_role(str(bid)), "x_mm": round(box[0], 3), "y_mm": round(box[1], 3),
                         "width_mm": _mm(w), "height_mm": _mm(h)}, box))
        omitted += max(0, rows * cols - max(room, 0))
    return out, omitted, issues


def _placement_issues(blocks: Sequence[Tuple[Dict[str, Any], tuple]], width: float, height: float) -> List[str]:
    """Blocks that leave the die or cover each other, in words. A compiled floorplan has none."""
    eps = 1e-6      # mm, for abutting edges
    issues = []
    for i, (row, (x, y, w, h)) in enumerate(blocks):
        if x < -eps or y < -eps or x + w > width + eps or y + h > height + eps:
            issues.append(f"block {row['id']} extends past the die edge")
        for other, (ox, oy, ow, oh) in blocks[i + 1:]:
            dx, dy = min(x + w, ox + ow) - max(x, ox), min(y + h, oy + oh) - max(y, oy)
            if dx > eps and dy > eps:
                issues.append(f"blocks {row['id']} and {other['id']} overlap by {dx * dy:.3g} mm²")
    return issues


def _extract_floorplan_geometry(hw: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The placed dies and their blocks for the drawing. A die carries ``issues`` only when a block could not be
    drawn, leaves the die or overlaps another, and ``blocks_omitted`` only past the drawing cap."""
    fp = hw.get("floorplan")
    dies_raw = fp.get("dies") if isinstance(fp, Mapping) else None
    if not isinstance(dies_raw, Mapping):
        return None
    dies_out = []
    for die_name, die_spec in dies_raw.items():
        if not isinstance(die_spec, Mapping):
            continue
        w, h = _num(die_spec.get("width_mm")), _num(die_spec.get("height_mm"))
        if w is None or h is None or w <= 0 or h <= 0:
            continue
        raw = die_spec.get("blocks")
        blocks, omitted, issues = _die_blocks(raw if isinstance(raw, Mapping) else {})
        issues += _placement_issues(blocks, w, h)
        dies_out.append({"name": str(die_name), "width_mm": _mm(w), "height_mm": _mm(h),
                         "blocks": [row for row, _ in blocks],
                         **({"blocks_omitted": omitted} if omitted else {}),
                         **({"issues": issues[:20]} if issues else {})})
    return {"dies": dies_out} if dies_out else None


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value if not isinstance(value, float) or math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value][:32]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in list(value.items())[:32]}
    return str(value)


def _peak_temperature(thermal: Mapping[str, Any]) -> Optional[float]:
    best = None
    stack = [thermal]
    while stack:
        node = stack.pop()
        if isinstance(node, Mapping):
            for key, value in node.items():
                k = str(key).lower()
                if isinstance(value, (Mapping, list)):
                    stack.append(value)
                elif ("peak" in k or "max_temp" in k or k in ("tj_c", "junction_c")) and k.endswith("_c") \
                        and "margin" not in k and "limit" not in k and _num(value) is not None:
                    best = float(value) if best is None else max(best, float(value))
        elif isinstance(node, list):
            stack.extend(node)
    return best


def _junction_limit(thermal: Mapping[str, Any]) -> Optional[float]:
    """The binding junction limit a HotSpot solve states (tj_max_c at its limiting die), else None."""
    if not isinstance(thermal, Mapping):
        return None
    limits = thermal.get("tj_max_c")
    if isinstance(limits, Mapping):
        limiting = thermal.get("limiting")
        if limiting in limits and _num(limits[limiting]) is not None:
            return _num(limits[limiting])
        values = [v for v in (_num(x) for x in limits.values()) if v is not None]
        return min(values) if values else None
    return _num(limits)


def _board_limit(constraints: Mapping[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    """The per-chip board power limit the evaluator applied ('checked'), or declared but could not apply."""
    evaluated = constraints.get("evaluated_limits") if isinstance(constraints.get("evaluated_limits"), Mapping) else {}
    row = evaluated.get("package.power_limit_w")
    if isinstance(row, Mapping) and _num(row.get("limit_w_per_rank")) is not None:
        return _num(row["limit_w_per_rank"]), "checked"
    board = constraints.get("board_power_constraint")
    if isinstance(board, Mapping) and board.get("status") == "unchecked":
        return _num(board.get("limit_w_per_rank")), "unchecked"
    return None, None


# Plain-English names for the inputs a thermal screen can need. Matched on the dotted path (exact, then by the
# final field) so a raw "missing meta.x.y" never reaches the interface.
_THERMAL_INPUT_PHRASES = {
    "meta.thermal_attribution.link_die_fraction":
        "how much chip-to-chip link and interconnect energy is dissipated on the compute dies",
    "meta.thermal_attribution.package_static_residual": "where the rest of the package idle power is dissipated",
    "package.static_on_die_fraction": "how much of the package idle power is dissipated on the compute dies",
    "package.static_power_w": "the package idle power",
    "package.area_mm2": "the compute-die area",
    "package.die_temp_c": "the die temperature that sets temperature-dependent leakage",
    "package.power_limit_w": "the board power limit",
    "thermal.max_w_per_mm2": "the cooling limit (W/mm²)",
    "thermal.model": "a thermal model",
}
_THERMAL_FIELD_PHRASES = {
    "energy_pj_per_bit": "energy per bit", "energy_pj_per_mac": "energy per multiply-accumulate",
    "energy_pj_per_vector_op": "energy per vector operation", "weight_load_pj_per_pe": "weight-load energy",
    "leakage_w": "idle (leakage) power", "leakage_w_per_lane": "idle power per lane",
    "idle_w_per_port": "idle power per port", "links_per_chip": "link count per chip",
    "tj_max_c": "junction temperature limit", "access_granularity_bytes": "access granularity",
}


def _plain_input(path: str) -> str:
    path = str(path).removeprefix("hardware.")
    for prefix, phrase in _THERMAL_INPUT_PHRASES.items():
        if path == prefix or path.startswith(prefix + "."):
            return phrase
    if path.startswith("hardware.power_delivery") or path.startswith("power_delivery"):
        return "power-delivery losses"
    parts = path.split(".")
    if parts[0] == "thermal" and len(parts) > 1 and parts[1] == "tj_max_c":
        return "the junction temperature limit"
    for i, part in enumerate(parts):
        if part in _THERMAL_FIELD_PHRASES:
            owner = parts[i - 1] if i > 0 else ""
            if parts[:2] == ["system", "interconnect"]:
                owner = "chip-to-chip interconnect"
            owner = owner.replace("_", " ")
            return f"the {_THERMAL_FIELD_PHRASES[part]} of {owner}" if owner else f"the {_THERMAL_FIELD_PHRASES[part]}"
    return "the " + parts[-1].replace("_", " ")


_DOTTED_PATH = re.compile(r"\b(?:hardware\.)?[a-z][a-z0-9_]*(?:\.[a-z0-9_*]+)+\b")


def plain_thermal_reason(reason: Any, missing: Sequence[str] = (),
                         unpublished: Optional[Mapping[str, Any]] = None) -> str:
    """Why the thermal screen did not run, in plain English (no raw input paths)."""
    unpublished = unpublished or {}
    if missing:
        unpub = [p for p in missing if p in unpublished]
        other = [p for p in missing if p not in unpublished]
        clauses = []
        if unpub:
            clauses.append("the vendor does not publish " + _join(dict.fromkeys(_plain_input(p) for p in unpub)))
        if other:
            clauses.append(_join(dict.fromkeys(_plain_input(p) for p in other)) + " "
                           + ("is" if len(set(map(_plain_input, other))) == 1 else "are") + " not stated")
        return "; ".join(clauses)
    text = re.sub(r"^\s*thermal unchecked:\s*", "", str(reason or "")).strip()
    if "hotspot not installed" in text.lower():
        return "the HotSpot thermal solver is not installed on this server"
    if "exclude_terms" in text:
        return "the thermal check is excluded by the configuration options"
    if text.endswith("applies no limit"):
        return "the hardware states no cooling limit"
    if text.startswith("missing "):
        return plain_thermal_reason(None, [p.strip() for p in text[len("missing "):].split(",") if p.strip()], unpublished)
    text = _DOTTED_PATH.sub(lambda m: _plain_input(m.group(0)), text)
    text = text.replace(" not stated", " is not stated")
    return text or "the inputs for the thermal screen are incomplete"


def _join(items) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _unpublished_scope(missing: Sequence[str], unpublished: Mapping[str, Any]) -> Optional[str]:
    """The vendor-scope statement for each unpublished input that blocks the screen (already plain prose)."""
    rows = [unpublished[p] for p in missing if isinstance(unpublished.get(p), Mapping)]
    scopes = [re.sub(r"\s+", " ", str(r.get("scope") or "")).strip() for r in rows]
    text = " ".join(dict.fromkeys(s for s in scopes if s))
    return text[:600] or None


def _logic_summary(logic: Mapping[str, Any]) -> Dict[str, Any]:
    if not logic:
        return {}
    matrix = logic.get("matrix") if isinstance(logic.get("matrix"), dict) else {}
    meshes = {}
    for fmt, mesh in (matrix.get("meshes") or {}).items():
        if isinstance(mesh, dict):
            meshes[fmt] = {k: _jsonable(mesh.get(k)) for k in ("rows", "columns", "extrapolated", "composed",
                                                                  "energy_pj_per_mac", "fmax_ghz", "area_mm2")}
            for key in ("characterized", "characterization", "implementation", "record"):
                if key in mesh:
                    meshes[fmt][key] = _jsonable(mesh[key]) if not isinstance(mesh[key], Mapping) else True
    return {"array_count": logic.get("array_count"), "formats": logic.get("formats"),
            "profile": logic.get("name"), "meshes": meshes,
            **{k: _jsonable(matrix.get(k)) for k in LOGIC_KNOBS if k in matrix}}


def _chip_memory_tables(cfg: Mapping[str, Any], root: str) -> List[Dict[str, Any]]:
    """Tabled from the hardware the chip's evaluation builds, with the spec's per-point settings applied."""
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import hardware_spec
    from vlsr.derivations.memory_table import hardware_table

    workload = cfg["workload"]
    compiled = compile_chip(_fast_chip_spec(chip_spec_path(_chip_name(cfg))))
    return [hardware_table(hardware_spec(compiled, str(Path(root) / workload["model"]), int(workload["batch"]),
                                         int(workload["context"]), workload["phase"]), label=compiled.name)]


def _memory_table(cfg: Mapping[str, Any], root: str) -> List[Dict[str, Any]]:
    try:
        if is_chip(cfg):
            tables = _chip_memory_tables(cfg, root)
        else:
            from vlsr.derivations.memory_table import config_tables
            from vlsr.design import _hardware

            hardware = _hardware(copy.deepcopy(cfg["hardware"]), Path(root))
            tables = config_tables({"hardware": hardware}, label="configuration")
    except Exception as error:
        return [{"tier": "unavailable", "note": f"memory table unavailable: {error}"[:300]}]
    rows = []
    for table in tables:
        for tier in table.get("tiers", []):
            bandwidth = tier.get("bandwidth") or {}
            energy = tier.get("energy") or {}
            latency = tier.get("latency") or {}
            read = bandwidth.get("read") if isinstance(bandwidth.get("read"), dict) else {}
            capacity = _num(tier.get("capacity_bytes"))
            rows.append({
                "tier": tier.get("tier") or tier.get("name"),
                "class": tier.get("class"),
                "technology": tier.get("technology"),
                "location": (tier.get("placement") or {}).get("location") if isinstance(tier.get("placement"), Mapping)
                else None,
                "scope": tier.get("scope"),
                "capacity_gb": capacity / 1e9 if capacity is not None else None,
                "capacity_bytes": capacity,
                "bandwidth_gb_s": _gb(bandwidth.get("installed_bytes_per_s")) if isinstance(bandwidth, dict) else None,
                "effective_read_gb_s": _gb(read.get("bytes_per_s")),
                "binding": read.get("binding"),
                "energy_pj_per_bit": _path_num(energy, "read.pj_per_bit", "device_read_pj_per_bit",
                                               "write.pj_per_bit", "device_write_pj_per_bit"),
                "device_energy_pj_per_bit": _path_num(energy, "device_read_pj_per_bit", "device_write_pj_per_bit"),
                "latency_ns": _path_num(latency, "read.first_beat_ns", "device_read_ns", "tile_load_ns"),
                "area_mm2": _num(tier.get("area_mm2")),
                "leakage_w": _num(tier.get("leakage_w")),
            })
    return rows


def _path_num(node, *paths) -> Optional[float]:
    for path in paths:
        value = get_path(node, path) if isinstance(node, Mapping) else None
        if _num(value) is not None:
            return _num(value)
    return None


def _gb(value) -> Optional[float]:
    v = _num(value)
    return v / 1e9 if v is not None else None


def _floorplan_svg(result: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    hw = result.get("fabric") or result.get("hardware") or {}
    if isinstance(hw, dict) and hw.get("floorplan"):
        try:
            from vlsr.floorplan_export import write_svg

            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "floorplan.svg"
                write_svg(path, [("", hw)])
                return path.read_text(encoding="utf-8")
        except Exception:
            pass
    return schematic_svg(summary)


_NOT_XML = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
MAX_SIDE_STACKS = 8         # presentation: stacks drawn on each side of the die; the rest are counted in words


def _stack_tiers(memory: Any) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    """(name, technology, instances) of the on-die tiers and of the stacks beside the die."""
    on_die, off_die = [], []
    for name, row in (memory.items() if isinstance(memory, Mapping) else ()):
        if not isinstance(row, Mapping):
            continue
        attach = str(row.get("attachment") or row.get("delivery") or "").lower()
        tech = str(row.get("technology") or name)
        entry = (str(name), tech, _repeat(row, "instances"))
        on = "on_die" in attach or tech.lower() == "sram" or str(name).lower() in ("local", "sram")
        (on_die if on else off_die).append(entry)
    return on_die, off_die


def _drawn_stacks(off_die: Sequence[Tuple[str, str, int]]) -> Tuple[List[Tuple[str, str]], int]:
    """(label, technology) of each stack drawn, and how many more there are than the drawing has room for."""
    total = sum(n for _, _, n in off_die)
    room = 2 * MAX_SIDE_STACKS
    rows = []
    for name, tech, n in off_die:
        rows += [(f"{name.upper()} {k + 1}" if n > 1 else name.upper(), tech) for k in range(min(n, room - len(rows)))]
    return rows, total - len(rows)


def _drawn_dies(summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    dies = [d for d in summary.get("dies") or [] if (_num(d.get("area_mm2")) or 0) > 0]
    if dies:
        return dies
    area = _num((summary.get("thermal") or {}).get("area_mm2")) or 0
    return [{"name": "logic", "role": "logic", "area_mm2": area if area > 0 else 400.0, "count": 1}]


def _more_stacks(more: int, x: float, y: float) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="end" font-size="10" fill="#8D8175">+{more} more stacks</text>'
            if more else "")


def _esc(text: Any) -> str:
    text = _NOT_XML.sub("\ufffd", str(text))      # control characters are not allowed in SVG, escaped or not
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def schematic_svg(summary: Mapping[str, Any]) -> str:
    """Warm-white and rust-orange to-scale architectural package schematic."""
    logic = _drawn_dies(summary)[0]
    area = float(logic["area_mm2"])
    side_mm = math.sqrt(area)
    node = str(logic.get("node") or "").replace("freepdk", "").replace("nm", "")
    node_label = f"{node} nm" if node.isdigit() else (str(logic.get("node") or ""))

    # Separate on-die tiers vs off-die package stacks
    on_die_tiers, off_die_stacks = _stack_tiers(summary.get("memory"))
    drawn, more = _drawn_stacks(off_die_stacks)
    total_stacks = len(drawn)
    left_n = (total_stacks + 1) // 2

    W, H = 680, 360
    die_size = 188.0
    die_x = (W - die_size) / 2.0
    die_y = (H - die_size) / 2.0 + 4.0

    # Package / interposer substrate frame
    sub_pad_x = 126.0 if total_stacks > 0 else 56.0
    sub_pad_y = 34.0
    sub_x = die_x - sub_pad_x
    sub_y = die_y - sub_pad_y
    sub_w = die_size + 2 * sub_pad_x
    sub_h = die_size + 2 * sub_pad_y

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, sans-serif">',
        '<title>Package &amp; Die Schematic</title>',
        # Outer interposer / package substrate
        f'<rect x="{sub_x:.1f}" y="{sub_y:.1f}" width="{sub_w:.1f}" height="{sub_h:.1f}" rx="20" '
        f'fill="#F5EFE6" stroke="#D6C8B6" stroke-width="1.4"/>',
        f'<text x="{sub_x + 18:.1f}" y="{sub_y + sub_h - 12:.1f}" font-size="10" font-weight="600" '
        f'fill="#8D8175" letter-spacing="0.06em">PACKAGE SUBSTRATE</text>',
        # Dimension line above logic die
        f'<line x1="{die_x:.1f}" y1="{die_y - 12:.1f}" x2="{die_x + die_size:.1f}" y2="{die_y - 12:.1f}" '
        f'stroke="#C2532A" stroke-width="1" stroke-dasharray="3 3" opacity="0.65"/>',
        f'<text x="{W / 2:.1f}" y="{die_y - 16:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" '
        f'fill="#C2532A" font-family="JetBrains Mono, monospace">{side_mm:.3g} × {side_mm:.3g} mm · {area:.3g} mm²</text>'
        if area < 1 else
        f'<text x="{W / 2:.1f}" y="{die_y - 16:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" '
        f'fill="#C2532A" font-family="JetBrains Mono, monospace">{side_mm:.1f} × {side_mm:.1f} mm · {area:.0f} mm²</text>',
        _more_stacks(more, sub_x + sub_w - 18, sub_y + sub_h - 12),
    ]

    # Logic die body
    parts.append(
        f'<rect x="{die_x:.1f}" y="{die_y:.1f}" width="{die_size:.1f}" height="{die_size:.1f}" rx="12" '
        f'fill="#FFFFFF" stroke="#C2532A" stroke-width="2"/>'
    )

    # Subtle 4x3 compute tile array inside logic die
    cols, rows_g = 4, 3
    tile_pad = 14.0
    gap = 6.0
    sram_h = 28.0 if on_die_tiers else 0.0
    avail_w = die_size - 2 * tile_pad
    avail_h = die_size - 2 * tile_pad - sram_h - (10.0 if sram_h else 0.0) - 22.0
    tw = (avail_w - (cols - 1) * gap) / cols
    th = (avail_h - (rows_g - 1) * gap) / rows_g
    grid_y0 = die_y + 28.0
    for r_i in range(rows_g):
        for c_i in range(cols):
            tx = die_x + tile_pad + c_i * (tw + gap)
            ty = grid_y0 + r_i * (th + gap)
            parts.append(
                f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{tw:.1f}" height="{th:.1f}" rx="4" '
                f'fill="#FBECE5" stroke="#EBC8B8" stroke-width="0.9"/>'
            )

    # Logic die header label
    title_str = f'{_esc(str(logic.get("name") or "Logic Die").upper())}' + (f' · {_esc(node_label)}' if node_label else '')
    parts.append(
        f'<text x="{die_x + 14:.1f}" y="{die_y + 19:.1f}" font-size="10.5" font-weight="700" '
        f'fill="#1F1A17" letter-spacing="0.04em">{title_str}</text>'
    )

    # On-die SRAM strip at bottom of logic die
    if on_die_tiers:
        sy = die_y + die_size - tile_pad - sram_h
        sram_label = _esc(" · ".join(name.upper() for name, _, _ in on_die_tiers[:2]))
        parts.append(
            f'<rect x="{die_x + tile_pad:.1f}" y="{sy:.1f}" width="{avail_w:.1f}" height="{sram_h:.1f}" rx="6" '
            f'fill="#F3EDE4" stroke="#D6C8B6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{W / 2:.1f}" y="{sy + 17.5:.1f}" text-anchor="middle" font-size="10" font-weight="600" '
            f'fill="#5C5248" font-family="JetBrains Mono, monospace">ON-DIE {sram_label}</text>'
        )

    # Flanking off-die memory stacks (left & right of logic die)
    flat_stacks = []
    for label, tech in drawn:
        short = tech.replace("_", " ").upper()
        flat_stacks.append((label, short if len(short) <= 12 else label.rsplit(" ", 1)[0]))

    def draw_side(items, is_left: bool):
        if not items:
            return
        n = len(items)
        sw = 78.0
        sh = min(68.0, (die_size - (n - 1) * 10.0) / max(n, 1))
        total_h = n * sh + (n - 1) * 10.0
        y0 = die_y + (die_size - total_h) / 2.0
        sx = die_x - 24.0 - sw if is_left else die_x + die_size + 24.0
        for idx_s, (lbl, sub) in enumerate(items):
            sy = y0 + idx_s * (sh + 10.0)
            # Interconnect bus traces to die edge
            lx1 = sx + sw if is_left else die_x + die_size
            lx2 = die_x if is_left else sx
            cy = sy + sh / 2.0
            for dy in (-6, 0, 6):
                parts.append(
                    f'<line x1="{lx1:.1f}" y1="{cy + dy:.1f}" x2="{lx2:.1f}" y2="{cy + dy:.1f}" '
                    f'stroke="#DC7D48" stroke-width="1.3" stroke-dasharray="2 2"/>'
                )
            parts.append(
                f'<rect x="{sx:.1f}" y="{sy:.1f}" width="{sw:.1f}" height="{sh:.1f}" rx="9" '
                f'fill="#FDF4EE" stroke="#DC7D48" stroke-width="1.4"/>'
            )
            parts.append(
                f'<text x="{sx + sw / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" font-size="10.5" '
                f'font-weight="700" fill="#1F1A17">{_esc(lbl)}</text>'
            )
            parts.append(
                f'<text x="{sx + sw / 2:.1f}" y="{cy + 12:.1f}" text-anchor="middle" font-size="9" '
                f'fill="#8D8175" font-family="JetBrains Mono, monospace">{_esc(sub)}</text>'
            )

    draw_side(flat_stacks[:left_n], True)
    draw_side(flat_stacks[left_n:], False)

    parts.append("</svg>")
    return "".join(parts)




def _extract_block_temps(*objs: Mapping[str, Any], die: Optional[str] = None) -> Dict[str, float]:
    """Every solved block's temperature, hottest first. The drawing colors each block it finds here, so one left out
    would look unsolved.

    The solver numbers its blocks (``block0``, ...). Where its record says which floorplan block of the drawn ``die``
    a number is, that block's own name is listed too, at the hottest of its parts: a bonded stack splits blocks and
    shifts the numbers, so the drawing cannot match them by order."""
    out: Dict[str, float] = {}

    def add(name: str, value: Any) -> None:
        n = _num(value)
        if n is not None and n > -273.15:
            out[name] = max(out.get(name, n), n)

    stack = [o for o in objs if isinstance(o, Mapping)]
    while stack:
        node = stack.pop()
        bt = node.get("block_temperature_c")
        if isinstance(bt, Mapping):
            assigned = node.get("block_assignments")
            assigned = assigned if isinstance(assigned, Mapping) else {}
            for k, v in bt.items():
                add(str(k), v)
                row = assigned.get(k)
                for key in (row.get("inputs") or ()) if die is not None and isinstance(row, Mapping) else ():
                    if str(key).startswith(f"endpoint:{die}:"):
                        add(str(key)[len(f"endpoint:{die}:"):], v)
        for v in node.values():
            if isinstance(v, Mapping):
                stack.append(v)
            elif isinstance(v, list):
                stack.extend(x for x in v if isinstance(x, Mapping))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _extract_layer_temps(*objs: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    stack = [o for o in objs if isinstance(o, Mapping)]
    while stack:
        node = stack.pop()
        for key in ("layers", "dies"):
            grp = node.get(key)
            if isinstance(grp, Mapping):
                for name, stats in grp.items():
                    if isinstance(stats, Mapping) and _num(stats.get("peak_c")) is not None:
                        rows[str(name)] = {
                            "name": str(name),
                            "kind": "die" if key == "dies" else "layer",
                            "peak_c": _num(stats.get("peak_c")),
                            "mean_c": _num(stats.get("mean_c")),
                        }
        for v in node.values():
            if isinstance(v, Mapping):
                stack.append(v)
            elif isinstance(v, list):
                stack.extend(x for x in v if isinstance(x, Mapping))
    return sorted(rows.values(), key=lambda r: -(r["peak_c"] or 0.0))[:16]


def _temp_color(temp_c: float, lo: float = 25.0, hi: float = 85.0) -> str:
    t = max(0.0, min(1.0, (temp_c - lo) / max(hi - lo, 1.0)))
    stops = [
        (0.0, (250, 244, 236)),
        (0.35, (245, 212, 184)),
        (0.7, (220, 125, 72)),
        (1.0, (168, 52, 30)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            f = (t - t0) / max(t1 - t0, 1e-6)
            r = int(round(c0[0] + (c1[0] - c0[0]) * f))
            g = int(round(c0[1] + (c1[1] - c0[1]) * f))
            b = int(round(c0[2] + (c1[2] - c0[2]) * f))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#a8341e"


def thermal_svg(summary: Mapping[str, Any]) -> Optional[str]:
    """The solved temperature map, or None when no junction temperature was solved: a map is never estimated."""
    th = summary.get("thermal") or {}
    peak_c = _num(th.get("peak_temp_c"))
    if peak_c is None:
        return None
    ambient_c = 25.0 if _num(th.get("ambient_c")) is None else _num(th["ambient_c"])
    limit_c = 85.0 if _num(th.get("limit_c")) is None else _num(th["limit_c"])
    block_temps = {str(k).lower(): _num(v) for k, v in (th.get("block_temperature_c") or {}).items()
                   if _num(v) is not None}

    def hottest(*names: str) -> Optional[float]:
        return max((t for block, t in block_temps.items() if any(n in block for n in names)), default=None)

    def fill(temp_c: Optional[float]) -> str:
        return _temp_color(temp_c, ambient_c, limit_c) if temp_c is not None else "#FFFFFF"

    sram_t, hbm_t = hottest("sram"), hottest("hbm", "dram")

    drawn, more = _drawn_stacks(_stack_tiers(summary.get("memory"))[1])
    total_stacks = len(drawn)
    left_n = (total_stacks + 1) // 2

    W, H = 680, 340
    die_size = 176.0
    die_x = (W - die_size) / 2.0
    die_y = 54.0
    sub_pad_x = 122.0 if total_stacks > 0 else 56.0
    sub_x, sub_y = die_x - sub_pad_x, die_y - 26.0
    sub_w, sub_h = die_size + 2 * sub_pad_x, die_size + 52.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, sans-serif">',
        '<defs><linearGradient id="vlsrThermalScale" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#FAF4EC"/>'
        '<stop offset="35%" stop-color="#F5D4B8"/>'
        '<stop offset="70%" stop-color="#DC7D48"/>'
        '<stop offset="100%" stop-color="#A8341E"/>'
        '</linearGradient></defs>',
        f'<rect x="{sub_x:.1f}" y="{sub_y:.1f}" width="{sub_w:.1f}" height="{sub_h:.1f}" rx="20" '
        f'fill="#F5EFE6" stroke="#D6C8B6" stroke-width="1.3"/>',
        f'<rect x="{die_x:.1f}" y="{die_y:.1f}" width="{die_size:.1f}" height="{die_size:.1f}" rx="12" '
        f'fill="{fill(peak_c)}" stroke="#C2532A" stroke-width="1.8"/>',
    ]

    cols, rows_g = 4, 3
    tile_pad, gap, sram_h = 12.0, 5.0, 26.0
    avail_w = die_size - 2 * tile_pad
    avail_h = die_size - 2 * tile_pad - sram_h - 32.0
    tw = (avail_w - (cols - 1) * gap) / cols
    th_h = (avail_h - (rows_g - 1) * gap) / rows_g
    bt_vals = list(block_temps.values())
    for r_i in range(rows_g):
        for c_i in range(cols):
            idx_t = r_i * cols + c_i
            cell_t = bt_vals[idx_t] if idx_t < len(bt_vals) else None      # one solved block per tile, never repeated
            tx = die_x + tile_pad + c_i * (tw + gap)
            ty = die_y + 26.0 + r_i * (th_h + gap)
            parts.append(
                f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{tw:.1f}" height="{th_h:.1f}" rx="4" '
                f'fill="{fill(cell_t)}" stroke="rgba(31,26,23,0.14)" stroke-width="0.8"/>'
            )

    parts.append(
        f'<text x="{die_x + 12:.1f}" y="{die_y + 18:.1f}" font-size="10.5" font-weight="700" fill="#1F1A17">LOGIC DIE</text>'
        f'<text x="{die_x + die_size - 12:.1f}" y="{die_y + 18:.1f}" text-anchor="end" font-size="10.5" font-weight="700" '
        f'fill="#1F1A17" font-family="JetBrains Mono, monospace">{peak_c:.1f} °C</text>'
    )

    sy = die_y + die_size - tile_pad - sram_h
    parts.append(
        f'<rect x="{die_x + tile_pad:.1f}" y="{sy:.1f}" width="{avail_w:.1f}" height="{sram_h:.1f}" rx="6" '
        f'fill="{fill(sram_t)}" stroke="rgba(31,26,23,0.16)" stroke-width="0.9"/>'
        f'<text x="{W / 2:.1f}" y="{sy + 16.5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" '
        f'fill="#1F1A17" font-family="JetBrains Mono, monospace">ON-DIE SRAM{" · " + f"{sram_t:.1f} °C" if sram_t is not None else ""}</text>'
    )

    flat_stacks = [(label, hbm_t) for label, _ in drawn]
    parts.append(_more_stacks(more, sub_x + sub_w - 18, sub_y + sub_h - 10))

    def draw_side(items, is_left: bool):
        if not items:
            return
        n = len(items)
        sw = 78.0
        sh = min(64.0, (die_size - (n - 1) * 10.0) / max(n, 1))
        total_h = n * sh + (n - 1) * 10.0
        y0 = die_y + (die_size - total_h) / 2.0
        sx = die_x - 22.0 - sw if is_left else die_x + die_size + 22.0
        for idx_s, (lbl, st) in enumerate(items):
            yy = y0 + idx_s * (sh + 10.0)
            cy = yy + sh / 2.0
            parts.append(
                f'<rect x="{sx:.1f}" y="{yy:.1f}" width="{sw:.1f}" height="{sh:.1f}" rx="9" '
                f'fill="{fill(st)}" stroke="#DC7D48" stroke-width="1.3"/>'
                f'<text x="{sx + sw / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#1F1A17">{_esc(lbl)}</text>'
                f'<text x="{sx + sw / 2:.1f}" y="{cy + 12:.1f}" text-anchor="middle" font-size="9.5" fill="#5C5248" font-family="JetBrains Mono, monospace">'
                f'{f"{st:.1f} °C" if st is not None else ""}</text>'
            )

    draw_side(flat_stacks[:left_n], True)
    draw_side(flat_stacks[left_n:], False)

    bar_w, bar_x, bar_y = 320.0, (W - 320.0) / 2.0, H - 36.0
    parts.append(
        f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="8" rx="4" fill="url(#vlsrThermalScale)" stroke="#D6C8B6" stroke-width="0.8"/>'
        f'<text x="{bar_x:.1f}" y="{bar_y + 22:.1f}" font-size="10" fill="#8D8175" font-family="JetBrains Mono, monospace">{ambient_c:.0f} °C</text>'
        f'<text x="{bar_x + bar_w / 2:.1f}" y="{bar_y + 22:.1f}" text-anchor="middle" font-size="10" fill="#5C5248">'
        f'HotSpot 7.0</text>'
        f'<text x="{bar_x + bar_w:.1f}" y="{bar_y + 22:.1f}" text-anchor="end" font-size="10" fill="#C2532A" font-family="JetBrains Mono, monospace">{limit_c:.0f} °C limit</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


# ----------------------------------------------------------------------------------------------------------------
# Engine: pool + cache
# ----------------------------------------------------------------------------------------------------------------

class _Task:
    """One call in the pool and the callers waiting for it, each on a future of its own."""

    def __init__(self, fn: Callable, args: tuple, kwargs: Mapping[str, Any], slot: Optional[int], key: Optional[str]):
        self.fn, self.args, self.kwargs, self.slot, self.key = fn, args, kwargs, slot, key
        self.waiters: List[cf.Future] = []
        self.inner: Optional[cf.Future] = None
        self.attempts = 0
        self.abandoned = False


_RETIRED: List[cf.ProcessPoolExecutor] = []       # broken pools still cleaning up


def retire(pool: cf.ProcessPoolExecutor) -> None:
    """Keep a broken pool until its manager thread has ended. That thread cleans up under the pool's lock, and in Python
    3.12 dropping the last reference meanwhile takes the same lock again in the same thread: it never ends, and neither
    does the interpreter, which joins it at exit."""
    _RETIRED[:] = [old for old in _RETIRED if (thread := getattr(old, "_executor_manager_thread", None)) and thread.is_alive()]
    if pool not in _RETIRED:
        _RETIRED.append(pool)


def _workers_that_fit() -> int:
    """A worker grows to about 2 GB in use, and the server, the browser and the system want 3."""
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 12
    return max(1, int((memory / 2**30 - 3) / 2))


class Engine:
    """The worker pool and the result cache.

    Every caller gets its own future. Cancelling it (which timing out on it does) affects nobody else; the work itself
    stops, queued or running, once its last caller has gone. A pool that loses a worker is replaced, and the work it
    held runs once more.
    """

    MAX_ATTEMPTS = 2        # runs of a task whose worker dies
    FAILING_AFTER = 3       # pools lost in a row, with nothing finishing in between, before health reports a failure
    TASK_SLOTS = 4096
    STOP_S = 3.0            # what a worker gets to finish when the server stops

    def __init__(self, workers: Optional[int] = None, cache_size: int = 256):
        self.workers = workers or int(os.environ.get("VLSR_WORKERS") or max(1, min(12, (os.cpu_count() or 2) - 1, _workers_that_fit())))
        self.cache_size = cache_size
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._inflight: Dict[str, _Task] = {}
        self._lock = threading.Lock()       # never held while calling into the pool: its callbacks take it
        self._pool: Optional[cf.ProcessPoolExecutor] = None
        self._context = multiprocessing.get_context("spawn")
        self._abandoned = self._context.Array("b", self.TASK_SLOTS, lock=False)
        self._slots = list(range(self.TASK_SLOTS))
        self._restarts = 0
        self._lost_in_a_row = 0
        self._probing = False

    @property
    def pool(self) -> cf.ProcessPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = cf.ProcessPoolExecutor(max_workers=self.workers, mp_context=self._context,
                                                    initializer=_worker_init, initargs=(self._abandoned,))
            return self._pool

    def warm(self) -> None:
        for _ in range(self.workers):
            self.run(_worker_init)

    def shutdown(self) -> None:
        # Wait outside the lock: evaluations that finish meanwhile need it to store their results.
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is None:
            return
        for slot in range(self.TASK_SLOTS):         # work under way stops at its next check
            self._abandoned[slot] = 1
        pool.stopped = True
        workers = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        end = time.monotonic() + self.STOP_S
        for worker in workers:
            worker.join(max(0.0, end - time.monotonic()))
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        pool.shutdown(wait=True)

    def health(self) -> Dict[str, Any]:
        """The worker pool's state: ``idle`` (not started), ``ok``, ``recovering`` (a worker died; the pool is being
        replaced) or ``failing`` (its replacements die too). Asking replaces a pool found dead and tests the new one."""
        with self._lock:
            pool = self._pool
        if pool is not None and getattr(pool, "_broken", False):
            self._discard(pool)
        with self._lock:
            lost = self._lost_in_a_row
            state = ("failing" if lost >= self.FAILING_AFTER else "recovering" if lost else
                     "ok" if self._pool is not None else "idle")
            report = {"state": state, "restarts": self._restarts}
            probe = bool(lost) and not self._probing
            self._probing = self._probing or probe
        if probe:       # a task that finishes is what ends the recovering or failing state
            self.run(_worker_init).add_done_callback(lambda _: setattr(self, "_probing", False))
        return report

    def run(self, fn: Callable, *args, **kwargs) -> cf.Future:
        """Run ``fn(*args, **kwargs)`` in the pool, uncached."""
        return self._start(fn, args, kwargs)

    def _start(self, fn: Callable, args: tuple, kwargs: Mapping[str, Any], key: Optional[str] = None) -> cf.Future:
        waiter: cf.Future = cf.Future()
        with self._lock:
            slot = self._slots.pop() if self._slots else None
            if slot is not None:
                self._abandoned[slot] = 0
            task = _Task(fn, args, kwargs, slot, key)
            task.waiters.append(waiter)
            if key is not None:
                self._inflight[key] = task
        waiter.add_done_callback(lambda _: self._left(task))
        self._dispatch(task)
        return waiter

    def _dispatch(self, task: _Task) -> None:
        while True:
            pool = self.pool
            try:
                inner = pool.submit(_run_task, task.slot, task.fn, task.args, task.kwargs)
                break
            except BrokenProcessPool:
                self._discard(pool)
            except Exception as error:      # no process can be started, or the engine is shutting down
                self._resolve(task, error=error)
                return
        with self._lock:
            task.inner = inner
            task.attempts += 1
            abandoned = task.abandoned
        inner.add_done_callback(lambda done: self._finished(task, pool, done))
        if abandoned:
            inner.cancel()

    def _discard(self, pool: cf.ProcessPoolExecutor) -> None:
        """Forget a pool that lost a worker, so that the next task starts a new one. A broken pool cleans up itself."""
        with self._lock:
            retire(pool)
            if self._pool is pool:
                self._pool = None
                self._restarts += 1
                self._lost_in_a_row += 1

    def _left(self, task: _Task) -> None:
        """One of the task's futures is done. If every caller cancelled, stop the work."""
        with self._lock:
            if task.abandoned or not all(waiter.cancelled() for waiter in task.waiters):
                return
            task.abandoned = True
            if self._inflight.get(task.key) is task:        # a later request for the same point starts afresh
                del self._inflight[task.key]
            if task.slot is not None:
                self._abandoned[task.slot] = 1
            inner = task.inner
        if inner is not None:
            inner.cancel()

    def _finished(self, task: _Task, pool: cf.ProcessPoolExecutor, inner: cf.Future) -> None:
        if inner.cancelled():
            self._resolve(task, error=EvaluationStopped("the evaluation was stopped before it ran"))
            return
        error = inner.exception()
        if isinstance(error, BrokenProcessPool) and getattr(pool, "stopped", False):
            error = EvaluationStopped("the server is stopping")
        elif isinstance(error, BrokenProcessPool):
            self._discard(pool)
            if task.attempts < self.MAX_ATTEMPTS and not task.abandoned:
                self._dispatch(task)
                return
            error = WorkerCrashed("the evaluation worker stopped unexpectedly, probably out of memory; the workers "
                                  "have been restarted. Try again, or try a smaller model, batch or context")
        else:
            with self._lock:
                self._lost_in_a_row = 0
        if isinstance(error, _Abandoned):
            error = EvaluationStopped("the evaluation was stopped because nothing was waiting for it")
        self._resolve(task, error=error, result=None if error is not None else inner.result())

    def _resolve(self, task: _Task, *, error: Optional[BaseException] = None, result: Any = None) -> None:
        with self._lock:
            if self._inflight.get(task.key) is task:
                del self._inflight[task.key]
            if task.slot is not None:
                self._slots.append(task.slot)
                task.slot = None
            if error is None and task.key is not None:
                self._cache[task.key] = result
                self._cache.move_to_end(task.key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            waiters = list(task.waiters)
        for waiter in waiters:
            try:
                waiter.set_exception(error) if error is not None else waiter.set_result(result)
            except cf.InvalidStateError:        # this caller had already gone
                pass

    def cached(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def submit(self, key: str, cfg: Mapping[str, Any], thermal_mode: str, *, memory_table: bool = False,
               floorplan: bool = False) -> cf.Future:
        """A future for the summary of ``cfg``; a cached or in-flight evaluation with the same key is reused."""
        full_key = f"{key}:{int(memory_table)}{int(floorplan)}"
        upgrade_base: Optional[Dict[str, Any]] = None
        task: Optional[_Task] = None
        with self._lock:
            hit = self._cache.get(full_key)
            if hit is not None:
                self._cache.move_to_end(full_key)
                done: cf.Future = cf.Future()
                done.set_result({**hit, "cached": True})
                return done
            # Reuse any cached evaluation of the exact same (resolved_yaml, thermal_mode)
            # instead of re-running the full physics evaluator just for memory_table or floorplan_svg.
            candidates = [v for k, v in self._cache.items() if k.startswith(key + ":")]
            if candidates:
                # Prefer a candidate that already has the requested optional fields.
                candidates.sort(
                    key=lambda v: (
                        bool(v.get("floorplan_svg")) if floorplan else True,
                        bool(v.get("memory_table")) if memory_table else True,
                    ),
                    reverse=True,
                )
                base = candidates[0]
                if (
                    base.get("feasible") is False
                    or ((not memory_table or "memory_table" in base) and (not floorplan or "floorplan_svg" in base))
                ):
                    done = cf.Future()
                    done.set_result({**base, "cached": True})
                    return done
                upgrade_base = dict(base)
            elif full_key in self._inflight:
                task = self._inflight[full_key]
            elif not memory_table and not floorplan:
                task = next((t for k, t in self._inflight.items() if k.startswith(key + ":")), None)
            if task is not None:
                joined: cf.Future = cf.Future()
                task.waiters.append(joined)
        if task is not None:
            joined.add_done_callback(lambda _: self._left(task))
            return joined

        if upgrade_base is not None:
            if memory_table and "memory_table" not in upgrade_base:
                upgrade_base["memory_table"] = _memory_table(cfg, str(repo_root()))
            if floorplan and "floorplan_svg" not in upgrade_base:
                upgrade_base["floorplan_svg"] = schematic_svg(upgrade_base)
            with self._lock:
                self._cache[full_key] = upgrade_base
                self._cache.move_to_end(full_key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            done = cf.Future()
            done.set_result({**upgrade_base, "cached": True})
            return done

        return self._start(run_point, (cfg, thermal_mode, str(repo_root())),
                           {"memory_table": memory_table, "floorplan": floorplan}, key=full_key)


# ----------------------------------------------------------------------------------------------------------------
# Response building (server side)
# ----------------------------------------------------------------------------------------------------------------

def _tier_label(name: str, summary: Mapping[str, Any]) -> Tuple[str, str]:
    row = (summary.get("memory") or {}).get(name) or {}
    tech = str(row.get("technology") or name)
    pretty = {"hbm3_12high": "HBM3", "hbm3": "HBM3", "hbm3e": "HBM3e", "hbm4": "HBM4", "hbm4_declared": "HBM4", "sram": "SRAM",
              "bonded_dram": "Bonded DRAM"}
    # Interface parts are named standard_rate_width, e.g. lpddr5_6400_x16.
    part = re.fullmatch(r"((?:lp|g)?ddr\d\w?)_(\d+)_x\d+", tech.lower())
    t = f"{part[1].upper()}-{part[2]}" if part else pretty.get(
        tech.lower(), tech.upper() if len(tech) <= 6 else tech.replace("_", " "))
    return t, tech


_SRAM_TIERS = {"local": "Local SRAM", "sram_local": "Local SRAM", "sram": "Shared SRAM"}


def _sram_name(name: str, summary: Mapping[str, Any]) -> Optional[str]:
    """Which SRAM, on a chip with more than one: two rows called "SRAM bandwidth" do not say which one sets the time."""
    memory = summary.get("memory") or {}
    same = [tier for tier, row in memory.items() if str((row or {}).get("technology") or tier).lower() == "sram"]
    return _SRAM_TIERS.get(name, f"SRAM ({name.replace('_', ' ')})") if name in same and len(same) > 1 else None


def _humanize_endpoint(raw: str) -> str:
    tok = raw.strip()
    exact = {
        "compute:mxu": "Matrix array",
        "compute:vpu": "Vector unit",
        "compute:tensor": "Tensor core",
        "compute:matrix": "Matrix array",
        "router:wafer_stitch": "Wafer stitch",
        "router:noc": "On-die NoC",
        "router:mesh": "On-die mesh",
        "memory:sram": "On-die SRAM",
        "memory:local": "Local SRAM",
        "memory:sram_local": "Local SRAM",
        "memory:hbm": "HBM",
        "memory:dram": "DRAM",
        "memory:ddr5": "DDR5",
        "memory:lpddr": "LPDDR5X",
    }
    if tok.lower() in exact:
        return exact[tok.lower()]
    if ":" in tok:
        prefix, rest = tok.split(":", 1)
        tok = rest or prefix
    tok = tok.replace("_", " ").strip()
    for abbr in ("hbm3e", "hbm3", "hbm", "sram", "dram", "ddr5", "lpddr5x", "lpddr", "mxu", "vpu", "noc", "tsv", "pcie", "fifo", "phy"):
        tok = re.sub(rf"\b{abbr}\b", abbr.upper(), tok, flags=re.IGNORECASE)
    return tok[:1].upper() + tok[1:] if tok else "Component"


def _humanize_crossing(rest: str) -> str:
    s = rest.strip()
    for sep in ("↔", "<->", "->", "—", "-"):
        if sep in s:
            a, b = s.split(sep, 1)
            return f"Clock crossing ({_humanize_endpoint(a)} ↔ {_humanize_endpoint(b)})"
    return f"Clock crossing ({_humanize_endpoint(s)})" if s else "Clock-domain crossing"


_VECTOR_OP_LABELS: Dict[str, Tuple[str, str]] = {
    "div": ("Vector unit division", "Elementwise FP division (softmax & RMSNorm scaling)"),
    "sqrt": ("Vector unit square root", "Square-root normalization operations"),
    "rsqrt": ("Vector unit reciprocal sqrt", "RMSNorm / LayerNorm inverse-sqrt scaling"),
    "mul": ("Vector unit multiply", "Elementwise vector multiplication & gating"),
    "exp": ("Vector unit exponential", "Softmax exponentiation"),
    "max": ("Vector unit reduction", "Max / sum reductions across attention scores"),
    "add": ("Vector unit addition", "Residual & bias additions"),
    "int_add": ("Vector unit integer add", "Index & address integer additions"),
    "int8_to_float": ("Vector unit dequantize", "INT8-to-float format conversion"),
    "compare": ("Vector unit masking", "Causal mask & threshold comparisons"),
    "select": ("Vector unit select", "Conditional masking & routing selection"),
}


def binding_component(component: str, summary: Mapping[str, Any], config: Mapping[str, Any]) -> Dict[str, Any]:
    """Interface label, category and the YAML knobs that move one timed component."""
    parts = component.split(":")
    is_moe = _is_moe(config)
    prefetch = list(PREFETCH_KNOBS) if is_moe else ["options.weight_prefetch"]
    fabric = _is_fabric(config)
    ours = fabric or is_chip(config)
    logic = [f"hardware.logic.{k}" for k in LOGIC_KNOBS] if fabric else []
    if parts[0] == "compute":
        unit = parts[1] if len(parts) > 1 else "compute"
        op = parts[2] if len(parts) > 2 else None
        if unit in ("mxu",) or "tensor" in unit or "matrix" in unit:
            label = "Matrix arrays" if ours else f"Matrix arrays ({unit.replace('_', ' ')})"
            detail = "45 nm systolic array (MXU) matmul & weight folding" if fabric else "Systolic array (MXU) matmul & weight folding" if ours else f"Matrix compute unit ({unit.replace('_', ' ')})"
            knobs = (["hardware.logic.array_count", "hardware.logic.fold_pipelining", "hardware.logic.weight_load_mode",
                      "hardware.logic.weight_load_rows_per_cycle", "hardware.logic.split_reduction",
                      "hardware.logic.partial_sum_unit"] if fabric else []) + ["workload.batch",
                                                                              "workload.parallelism.tp"]
        else:
            if op and op in _VECTOR_OP_LABELS:
                base_label, detail = _VECTOR_OP_LABELS[op]
                label = base_label + (f" ({unit})" if unit != "vpu" else "")
            elif op:
                pretty_op = op.replace("_", " ")
                label = f"Vector unit {pretty_op}" + (f" ({unit})" if unit != "vpu" else "")
                detail = f"Elementwise vector operation ({pretty_op})"
            else:
                label = "Vector unit" + (f" ({unit})" if unit != "vpu" else "")
                detail = "Non-matmul elementwise & normalization ops"
            knobs = (["hardware.logic.vector_banks_per_array", "hardware.logic.partial_sum_unit",
                      "hardware.logic.split_reduction"] if fabric else []) + ["workload.context", "workload.batch"]
        return {"id": component.replace(":", "_"), "label": label, "detail": detail, "category": "compute", "related_knobs": knobs}
    if parts[0] == "memory":
        tier = parts[1] if len(parts) > 1 else "memory"
        pretty, tech = _tier_label(tier, summary)
        pretty = _sram_name(tier, summary) or pretty
        dram = any(t in tech.lower() for t in ("hbm", "dram", "ddr", "gddr"))
        label = f"{pretty} pin rate" if dram else f"{pretty} bandwidth"
        attachment = ((summary.get("memory") or {}).get(tier) or {}).get("attachment")
        where = "Bonded" if "bonded" in tech.lower() else "Off-die" if dram else \
            "On-die" if attachment in (None, "on_die") else "Stacked"
        name = pretty.removeprefix("Bonded ")
        detail = f"{where} {name} {'bandwidth transfer' if dram else 'read/write transfer'} time"
        knobs = ["workload.batch", "workload.context", "workload.parallelism.tp", "workload.precision.weights"]
        if dram:
            knobs += prefetch
        return {"id": f"{tier}_bandwidth", "label": label, "detail": detail, "category": "memory", "related_knobs": knobs}
    if parts[0] in ("interconnect", "link", "network", "collective"):
        name = parts[1] if len(parts) > 1 else ""
        scope = _link_scope(name) if parts[0] == "link" else "chip"
        product = _chip_link_name(config)
        over = f" over {product}" if product != CHIP_LINKS else ""
        return {"id": component.replace(":", "_"), "label": f"Interconnect ({name.replace('_', ' ')})" if name
                else "Chip-to-chip interconnect",
                "detail": _LINK_DETAILS.get(scope) or f"All-reduce & inter-chip collective communication{over}",
                "category": "memory" if scope == "memory" else "network",
                "related_knobs": ["workload.parallelism.tp", "workload.parallelism.pp", "workload.batch"]}
    if component.startswith("clock crossing"):
        return {"id": re.sub(r"[^A-Za-z0-9_]", "_", component)[:64],
                "label": _humanize_crossing(component[len("clock crossing"):]),
                "detail": "Asynchronous FIFO handoff between clock domains",
                "category": "clock",
                "related_knobs": ["workload.batch", "workload.parallelism.tp"] + (
                    ["hardware.logic.array_count"] if fabric else [])}
    if component.startswith("memory_completion") or component.startswith("memory_controller"):
        return {"id": component.replace(":", "_"), "label": "Memory request completion",
                "detail": "Controller scheduling & bank turnaround overhead", "category": "memory",
                "related_knobs": ["workload.batch", "workload.context"] + prefetch}
    if "launch" in component or "host" in component or "dispatch" in component or "min_kernel" in component:
        return {"id": component.replace(":", "_"), "label": "Kernel launch / host",
                "detail": "Host dispatch & kernel launch latency floor", "category": "host",
                "related_knobs": ["workload.batch"]}
    return {"id": re.sub(r"[^A-Za-z0-9_]", "_", component), "label": _humanize_endpoint(component),
            "detail": "Component execution time", "category": "other",
            "related_knobs": ["workload.batch"]}


def binding_chain(summary: Mapping[str, Any], config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    times = {k: v for k, v in (summary.get("time_by_component") or {}).items() if v and v > 0}
    # Roll the per-operation vector entries into their unit only when the unit total is absent.
    total = sum(times.values()) or 1.0
    rows = []
    for component, seconds in sorted(times.items(), key=lambda kv: -kv[1]):
        row = binding_component(component, summary, config)
        row.update(share_pct=round(100 * seconds / total, 2), time_ms=seconds * 1e3, component=component)
        rows.append(row)
    return rows[:12]


_MATRIX_UNIT = re.compile(r"compute:(?:mxu|mme|mxm|fpu|\w*tensor\w*|\w*matrix\w*)\b")
_ENERGY_GROUPS = (
    ("Vector units", "compute", ("compute",)),
    ("Clock tree (always on)", "static", ("clock:",)),
    ("Clock-domain crossings", "static", ("clock crossing",)),
    ("Static (leakage, standby)", "static", ("static",)),
    ("Memory controllers", "memory", ("memory_controller",)),
    ("On-die SRAM", "memory", ("memory:sram", "memory:local", "memory:sram_local", "memory:smem", "memory:l1",
                               "memory:l2")),
)
# What the evaluator's named links span. ``link:<name>`` is a path inside one package; ``interconnect`` joins chips.
_MEMORY_LINK = re.compile(r"hbm|dram|ddr|_dq|_ca\b|phy|attachment")
_CHIP_LINK = re.compile(r"serdes|offchip|optic|_between\b|nvlink")
_DIE_LINK = re.compile(r"bond|bridge|iod|d2d|die_to_die|microbump|tsv|chiplet|interposer")
_LINK_LABELS = {"memory": ("Memory interface (PHY)", "link"), "wafer": ("Reticle stitch wires", "link"),
                "die": ("Die-to-die links", "link"), "on_die": ("On-die wires", "link")}
_LINK_DETAILS = {"memory": "Transfer over the memory interface (PHY, data and command pins)",
                 "wafer": "Transfer between reticles across the wafer",
                 "die": "Transfer between dies inside the package",
                 "on_die": "Transfer over on-die wires (controllers, crossbar, NoC)"}
# The chip-to-chip links each product preset describes. Fabrics and hardware of the user's own keep the general name.
CHIP_LINKS = "Chip-to-chip links"
_PRODUCT_LINKS = (("nvidia_", "NVLink"), ("amd_", "Infinity Fabric links"), ("google_tpu", "ICI links"),
                  ("aws_trainium", "NeuronLink"), ("intel_gaudi", "Ethernet (RoCE) links"),
                  ("tenstorrent_", "Ethernet links"), ("groq_", "C2C links"))


def _link_scope(name: str) -> str:
    """What one named link spans: ``memory``, ``wafer``, ``chip``, ``die`` or ``on_die``."""
    if _MEMORY_LINK.search(name) and "noc" not in name:
        return "memory"
    return "wafer" if "stitch" in name else "chip" if _CHIP_LINK.search(name) else \
        "die" if _DIE_LINK.search(name) else "on_die"


def _chip_link_name(config: Optional[Mapping[str, Any]]) -> str:
    """The product's name for its chip-to-chip links, unless the configuration replaces them."""
    if get_path(config or {}, "hardware.system.interconnect") is not None:
        return CHIP_LINKS
    hardware = (config or {}).get("hardware")
    preset = str(hardware.get("extends") if isinstance(hardware, Mapping) else hardware or "")
    return next((label for prefix, label in _PRODUCT_LINKS if preset.startswith(prefix)), CHIP_LINKS)


def _energy_group(key: str, summary: Mapping[str, Any], chip_links: str) -> Tuple[str, str]:
    """(row label, kind) of one energy component. ``chip_links`` names the chip-to-chip links."""
    if key.startswith("interconnect"):
        return chip_links, "network"
    if key.startswith("link"):
        return _LINK_LABELS.get(_link_scope(key.partition(":")[2]), (chip_links, "network"))
    if key.startswith("grid_loss"):
        return "Power-grid loss", "static"
    if _MATRIX_UNIT.match(key):
        return "Matrix arrays", "compute"
    row = (summary.get("memory") or {}).get(key.partition(":")[2]) if key.startswith("memory:") else None
    if isinstance(row, Mapping) and row.get("technology") == "sram" and row.get("attachment"):
        return ("On-die SRAM" if row["attachment"] == "on_die" else "Stacked SRAM"), "memory"
    for label, kind, prefixes in _ENERGY_GROUPS:
        if key.startswith(prefixes):
            return label, kind
    if key.startswith("memory:"):
        return f"{_tier_label(key.split(':', 1)[1], summary)[0]} devices", "memory"
    return "Other", "other"


def energy_breakdown(summary: Mapping[str, Any], config: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """Energy per token by subsystem, summing to ``j_per_token``: the chips that run the step, whose components the evaluator itemizes for one of them."""
    by = {k: v for k, v in (summary.get("energy_by_component") or {}).items() if v}
    jpt = summary.get("j_per_token")
    total = sum(by.values())
    if not total or not jpt:
        return []
    chip_links = _chip_link_name(config)
    chips = _num(summary.get("chips")) or 1.0
    tokens = (_num(summary.get("step_time_s")) or 0.0) * (_num(summary.get("tokens_per_s")) or 0.0)
    per_token = chips / tokens if tokens else jpt / total
    rest = jpt - total * per_token
    if rest < -0.005 * jpt:     # components and total disagree on scope: only their shares are meaningful
        per_token, rest = jpt / total, 0.0
    rows: Dict[str, Dict[str, Any]] = {}

    def add(label: str, kind: str, joules: float) -> Dict[str, Any]:
        row = rows.setdefault(label, {"label": label, "kind": kind, "mj_per_token": 0.0})
        row["mj_per_token"] += joules * 1e3
        return row

    traffic = summary.get("traffic") or {}
    for key, joules in by.items():
        label, kind = _energy_group(key, summary, chip_links)
        row = add(label, kind, joules * per_token)
        moved = traffic.get("network") if kind == "network" else \
            (traffic.get("memory") or {}).get(key.split(":", 1)[1]) if key.startswith("memory:") else None
        if moved and tokens:
            row["bytes_per_token"] = row.get("bytes_per_token", 0.0) + moved * per_token
    if rest > 0.005 * jpt:
        add("Not itemized", "other", rest)
    for row in rows.values():
        row["share_pct"] = round(100 * row["mj_per_token"] / (jpt * 1e3), 2)
    return sorted(rows.values(), key=lambda r: -r["mj_per_token"])


def matrix_formats(config: Mapping[str, Any]) -> List[str]:
    """Formats the configured hardware can compute matrix products in; empty when it does not state them."""
    hw = config.get("hardware")
    hw = hw if isinstance(hw, Mapping) else {"extends": hw}
    if _is_fabric(config):
        return list(get_path(hw, "logic.formats") or ("bf16", "int8"))
    stated = _matrix_formats(hw)
    return stated or next((p["supported_formats"] for p in hardware_presets() if p["id"] == hw.get("extends")), [])


def precision_card(config: Mapping[str, Any], summary: Mapping[str, Any]) -> Dict[str, Any]:
    """The number formats in effect, and the ones this hardware can switch to."""
    stated = get_path(config, "workload.precision")
    stated = stated if isinstance(stated, Mapping) else {}
    values = {role: str(stated.get(role) or (summary.get("precision") or {}).get(role) or "bf16")
              for role in PRECISION_ROLES}
    # A checkpoint released in several formats: "mxfp4+fp8_e4m3+bf16".
    labels = {**FORMAT_LABELS, **{fmt: " + ".join(FORMAT_LABELS.get(part, part.upper()) for part in fmt.split("+")) for fmt in values.values() if "+" in fmt}}
    if is_chip(config):
        return {"values": values, "text": formats_label(values), "fixed": True, "options": {}, "presets": [], "labels": labels}
    compute = [f for f in FORMAT_LABELS if f in (matrix_formats(config) or ("bf16", "int8"))]
    # The characterized fabrics have no converter from block floating point.
    storage = [f for f in FORMAT_LABELS if f in compute or f == "int4" or not _is_fabric(config)]
    presets = [{"label": FORMAT_LABELS[f], "values": dict.fromkeys(PRECISION_ROLES, f)} for f in compute]
    if "int8" in compute:
        presets.append({"label": "INT8 · BF16 KV cache", "values": dict(INT8_PRECISION)})
    if "bf16" in compute:
        presets.append({"label": "INT4 weights · BF16", "values": {**dict.fromkeys(PRECISION_ROLES, "bf16"),
                                                                   "weights": "int4"}})
    return {"values": values, "text": formats_label(values), "fixed": False, "presets": presets, "labels": labels,
            "options": {"weights": [*([values["weights"]] if "+" in values["weights"] else []), *storage], "activations": compute, "kv_cache": storage, "compute": compute}}


def formats_label(values: Mapping[str, str]) -> str:
    """The step's number formats in a few words: "BF16", or "INT8, BF16 cache"."""
    def name(fmt):
        return "+".join(re.sub(r" \(E4M3\)|FP4 \((\w+)\)", r"\1", FORMAT_LABELS.get(part, part.upper())) for part in fmt.split("+"))

    products, weights, cache = values["compute"], values["weights"], values["kv_cache"]
    return ", ".join([name(products), *([f"{name(weights)} weights"] if weights != products else []), *([f"{name(cache)} cache"] if cache != products else [])])


def headline(summary: Mapping[str, Any], thermal_mode: str) -> Dict[str, Any]:
    tps, jpt, power = summary.get("tokens_per_s"), summary.get("j_per_token"), summary.get("power_w")
    thermal = summary.get("thermal") or {}
    status, label = thermal_status(thermal, summary, thermal_mode)
    area = die_area(summary)
    cost = cost_per_million(summary)
    return {"tokens_per_s": tps, "energy_j_per_token": jpt, "energy_mj_per_token": jpt * 1e3 if jpt else None,
            "power_w": power, "system_power_w": summary.get("system_power_w"), "installed_power_w": summary.get("installed_power_w"),
            "installed_j_per_token": summary.get("installed_j_per_token"), "installed_chips": summary.get("installed_chips"), "peak_temp_c": thermal.get("peak_temp_c"), "thermal_status": status,
            "thermal_label": label, "cost_per_million_tokens_usd": cost, "die_area_mm2": area,
            "step_time_ms": summary["step_time_s"] * 1e3 if summary.get("step_time_s") else None,
            "chips": summary.get("chips")}


def thermal_status(thermal: Mapping[str, Any], summary: Mapping[str, Any], mode: str) -> Tuple[str, str]:
    density, limit = thermal.get("w_per_mm2"), thermal.get("max_w_per_mm2")
    throttle = summary.get("throttle_factor")
    if thermal.get("fixed_junction_c") is not None:
        return "fixed_junction", (f"Junction held at {thermal['fixed_junction_c']:g} °C for pricing; "
                                  "cooling not checked in fast mode")
    if thermal.get("peak_temp_c") is not None:
        return "hotspot_solved", f"HotSpot peak junction {thermal['peak_temp_c']:.1f} °C"
    # A density screen that ran in place of an unavailable HotSpot solve is still a screen.
    screen_ran = density is not None and thermal.get("screen_status") != "unchecked"
    if thermal.get("status") == "unchecked" and not screen_ran:
        why = thermal.get("unchecked_reason") or plain_thermal_reason(thermal.get("reason"), thermal.get("missing") or ())
        power, board = _num(summary.get("power_w")), _num(thermal.get("board_limit_w"))
        if power is not None and board and thermal.get("board_limit_status") == "checked":
            # The evaluator applied the published board limit even though on-die density could not be screened.
            over = power > board * (1 + 1e-6)
            throttled = throttle is not None and throttle < 1.0
            head = f"Board power {power:.0f} W of {board:g} W limit ({100 * power / board:.0f}%)"
            if throttled:
                head += f", clocks lowered to {throttle:.0%} to fit"
            return ("board_power_over" if over else "board_power_ok"), \
                f"{head} · on-die power density not screened: {why}"
        return "unchecked", f"Thermal screen not run: {why}"
    if density is not None:
        over = (limit is not None and density > limit) or (throttle is not None and throttle < 1.0)
        prefix = "fast_screen" if mode == "fast" else "power_density"
        if over:
            note = f", clocks throttled to {throttle:.0%}" if throttle is not None and throttle < 1.0 else ""
            versus = f" > {limit:g}" if limit is not None else ""
            return f"{prefix}_over", f"Power-density screen over budget ({density:.2f} W/mm²{versus}{note})"
        limit_note = f" of {limit:g}" if limit is not None else ""
        return f"{prefix}_ok", f"Power-density screen OK ({density:.2f} W/mm²{limit_note})"
    return "not_modelled", "No thermal screen for this hardware"


ON_DIE_MEMORY_NAMES = ("sram", "local", "sram_local", "l1", "l2", "smem", "vmem")


def _memory_areas(summary: Mapping[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Memory area on the compute die, and the area of memory off it (HBM stacks, bonded DRAM, SRAM on a carrier die).

    A level is on the compute die when it is attached ``on_die`` to a logic die; its name decides only where the
    hardware states no attachment. Only the installed total ``memory.<level>.area_mm2`` counts, never the
    ``memory.<level>.per_instance.area_mm2`` it is built from.
    """
    memory = summary.get("memory") or {}
    other_dies = {d.get("name") for d in summary.get("dies") or [] if d.get("role") not in ("logic", None)}
    on_die: List[float] = []
    off_die: List[float] = []
    for path, row in (summary.get("evidence") or {}).items():
        match = re.fullmatch(r"memory\.([^.]+)\.area_mm2", path)
        area = _num(row.get("value")) if match and isinstance(row, Mapping) else None
        if area is None:
            continue
        level = memory.get(match.group(1))
        level = level if isinstance(level, Mapping) else {}
        if level.get("attachment"):
            is_on_die = level["attachment"] == "on_die" and level.get("host") not in other_dies
        else:
            is_on_die = match.group(1) in ON_DIE_MEMORY_NAMES
        (on_die if is_on_die else off_die).append(area)
    return sum(on_die) if on_die else None, sum(off_die) if off_die else None


def design_snapshot(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract real clock, power-budget, cooling, area, and silicon-element metrics from an evaluator summary."""
    evidence = summary.get("evidence") or {}
    thermal = summary.get("thermal") or {}
    logic = summary.get("logic") or {}
    memory = summary.get("memory") or {}
    total_die = die_area(summary)

    def _ev(key: str) -> Optional[float]:
        row = evidence.get(key)
        val = row.get("value") if isinstance(row, dict) else None
        return float(val) if isinstance(val, (int, float)) else None

    freq_ghz = _ev("compute.mxu.freq_ghz")
    if freq_ghz is None:
        for k, row in evidence.items():
            if k.startswith("compute.") and k.endswith(".freq_ghz") and isinstance(row, dict):
                v = row.get("value")
                if isinstance(v, (int, float)):
                    freq_ghz = float(v)
                    break

    mxu_area = _ev("compute.mxu.area_mm2") or 0.0
    vpu_area = _ev("compute.vpu.area_mm2") or 0.0
    compute_mm2 = (mxu_area + vpu_area) if (mxu_area or vpu_area) else None

    sram_mm2, off_die_memory_mm2 = _memory_areas(summary)

    # The remainder of the die: memory PHYs, on-chip network, control and unplaced area. Off-die memory never enters it.
    other_mm2 = None
    if total_die and (compute_mm2 is not None or sram_mm2 is not None):
        other_mm2 = max(0.0, total_die - (compute_mm2 or 0.0) - (sram_mm2 or 0.0))

    array_count = logic.get("array_count")
    if array_count is None:
        c = _ev("compute.mxu.count")
        array_count = int(c) if c is not None else None
    vpu_count = _ev("compute.vpu.count")

    mem_bw_gb_s = None
    mem_cap_gb = None
    mem_tech = None
    for mname, mrow in memory.items():
        if not isinstance(mrow, dict):
            continue
        if mname in ("hbm", "hbm3", "dram", "ddr", "ddr5", "lpddr", "gddr", "gddr6", "memoryx"):
            bw = (
                mrow.get("bandwidth_gb_s")
                or mrow.get("bandwidth_bytes_per_s")
                or mrow.get("bandwidth")
                or _ev(f"memory.{mname}.bandwidth_bytes_per_s")
                or _ev(f"memory.{mname}.bandwidth")
            )
            if isinstance(bw, (int, float)) and bw > 0:
                mem_bw_gb_s = float(bw) / 1e9 if bw > 1e6 else float(bw)
            cap = (
                mrow.get("capacity_gb")
                or mrow.get("capacity_bytes")
                or mrow.get("capacity")
                or _ev(f"memory.{mname}.capacity_bytes")
                or _ev(f"memory.{mname}.capacity")
            )
            if isinstance(cap, (int, float)) and cap > 0:
                mem_cap_gb = float(cap) / 1e9 if cap > 1e6 else float(cap)
            mem_tech = str(mrow.get("technology") or mname)
            break
    if mem_bw_gb_s is None and "sram" in memory and isinstance(memory["sram"], dict):
        mrow = memory["sram"]
        bw = (
            mrow.get("bandwidth_gb_s")
            or mrow.get("bandwidth_bytes_per_s")
            or mrow.get("bandwidth")
            or _ev("memory.sram.bandwidth_bytes_per_s")
            or _ev("memory.sram.bandwidth")
        )
        if isinstance(bw, (int, float)) and bw > 0:
            mem_bw_gb_s = float(bw) / 1e9 if bw > 1e6 else float(bw)
        cap = (
            mrow.get("capacity_gb")
            or mrow.get("capacity_bytes")
            or mrow.get("capacity")
            or _ev("memory.sram.capacity_bytes")
            or _ev("memory.sram.capacity")
        )
        if isinstance(cap, (int, float)) and cap > 0:
            mem_cap_gb = float(cap) / 1e9 if cap > 1e6 else float(cap)
        mem_tech = "SRAM"
    if mem_bw_gb_s is None:
        for row in summary.get("memory_table") or []:
            if not isinstance(row, dict):
                continue
            t = str(row.get("tier") or "").lower()
            if any(k in t for k in ("hbm", "dram", "ddr", "lpddr", "gddr", "memoryx")):
                if isinstance(row.get("bandwidth_gb_s"), (int, float)):
                    mem_bw_gb_s = float(row["bandwidth_gb_s"])
                if isinstance(row.get("capacity_gb"), (int, float)):
                    mem_cap_gb = float(row["capacity_gb"])
                mem_tech = str(row.get("technology") or row.get("tier"))
                break
        if mem_bw_gb_s is None:
            # Fall back to the largest-capacity non-register memory tier (covers wafer SRAM, hybrid caches, etc.)
            candidates = [
                row for row in (summary.get("memory_table") or [])
                if isinstance(row, dict)
                and "register" not in str(row.get("tier") or "").lower()
                and isinstance(row.get("bandwidth_gb_s"), (int, float))
            ]
            if candidates:
                best = max(candidates, key=lambda r: float(r.get("capacity_gb") or 0))
                mem_bw_gb_s = float(best["bandwidth_gb_s"])
                if isinstance(best.get("capacity_gb"), (int, float)):
                    mem_cap_gb = float(best["capacity_gb"])
                mem_tech = str(best.get("technology") or best.get("tier"))

    return {
        "freq_ghz": round(freq_ghz, 3) if freq_ghz is not None else None,
        "power_on_die_w": summary.get("power_on_die_w"),
        "power_density_w_mm2": thermal.get("w_per_mm2") if thermal.get("w_per_mm2") is not None else summary.get("power_density_w_mm2"),
        "max_w_per_mm2": thermal.get("max_w_per_mm2"),
        "cooling_limit_c": thermal.get("limit_c"),
        "throttle_factor": summary.get("throttle_factor"),
        "chips": summary.get("chips"),
        "memory_bw_gb_s": round(mem_bw_gb_s, 1) if mem_bw_gb_s is not None else None,
        "memory_cap_gb": round(mem_cap_gb, 2) if mem_cap_gb is not None else None,
        "memory_tech": mem_tech,
        "area_breakdown": {
            "compute_mm2": round(compute_mm2, 1) if compute_mm2 is not None else None,
            "sram_mm2": round(sram_mm2, 1) if sram_mm2 is not None else None,
            "other_mm2": round(other_mm2, 1) if other_mm2 is not None else None,
            "total_die_mm2": round(total_die, 1) if total_die is not None else None,
            # Memory beside, above or below the compute die: not one of its regions, and not in total_die_mm2.
            "off_die_memory_mm2": round(off_die_memory_mm2, 1) if off_die_memory_mm2 is not None else None,
            "array_count": int(array_count) if array_count is not None else None,
            "vpu_count": int(vpu_count) if vpu_count is not None else None,
        },
    }


def _package_area(hw: Mapping[str, Any], evidence: Optional[Mapping[str, Any]] = None) -> Optional[float]:
    """The declared ``package.area_mm2`` (compute-die footprint), or None when the hardware does not state it."""
    package = hw.get("package") if isinstance(hw, Mapping) else None
    if isinstance(package, Mapping):
        area = _num(package.get("area_mm2"))
        if area:
            return area
    row = (evidence or {}).get("package.area_mm2")
    if isinstance(row, Mapping):
        area = _num(row.get("value"))
        if area:
            return area
    return None


def die_area(summary: Mapping[str, Any]) -> Optional[float]:
    dies = summary.get("dies") or []
    logic = [d for d in dies if isinstance(d, Mapping) and d.get("role") in ("logic", None) and _num(d.get("area_mm2"))]
    if logic:
        return sum(float(d["area_mm2"]) * int(d.get("count") or 1) for d in logic)
    area = _num((summary.get("thermal") or {}).get("area_mm2"))
    if area:
        return area
    # Rate presets state the compute-die footprint only as package.area_mm2 (MI300X 880, B200 1600).
    area = _num(summary.get("package_area_mm2"))
    if area:
        return area
    hardware = summary.get("hardware") if isinstance(summary.get("hardware"), Mapping) else summary
    evidence = summary.get("evidence") if isinstance(summary.get("evidence"), Mapping) else None
    return _package_area(hardware, evidence)


def cost_per_million(summary: Mapping[str, Any]) -> Optional[float]:
    # Cost covers the installed hardware, so its electricity does too: idle chips included, not one active chip.
    tps, power = summary.get("tokens_per_s"), summary.get("installed_power_w") or summary.get("system_power_w") or summary.get("power_w") or 0.0
    capex = (summary.get("cost_usd") or {}).get("central")
    if not tps or capex is None:
        return None
    per_s = capex / AMORTIZATION_S + power * USD_PER_KWH / 3.6e6
    return per_s / tps * 1e6


def _is_moe(config: Mapping[str, Any]) -> bool:
    model = get_path(config, "workload.model")
    if isinstance(model, str) and model in MODEL_IDS:
        return bool(MODEL_IDS[model]["is_moe"])
    return isinstance(model, str) and (model_traits(model)["moe"] or
                                       bool(re.search(r"moe|a3b|mixtral|expert", model, re.I)))


def _is_fabric(config: Mapping[str, Any]) -> bool:
    hw = config.get("hardware")
    extends = hw.get("extends") if isinstance(hw, dict) else hw
    if isinstance(hw, dict) and (hw.get("format") == "vlsr.fabric/1" or "logic" in hw):
        return True
    return isinstance(extends, str) and extends.startswith("fabric_")


def sweepable_knobs(config: Mapping[str, Any]) -> List[str]:
    knobs = [f"workload.{key}" for key in CHIP_WORKLOAD_KEYS]
    if is_chip(config):
        return knobs
    knobs.append("workload.parallelism.tp")
    if _is_fabric(config):
        knobs += ["hardware.logic.array_count"] + [f"hardware.logic.{k}" for k in LOGIC_KNOBS]
    if _is_moe(config) or get_path(config, "options.weight_prefetch") is not None:
        knobs += ["options.weight_prefetch.hit_rate"]
    return knobs


def knob_options(path: str, value) -> Tuple[str, Optional[list]]:
    if path == "workload.batch":
        return "enum", POWERS_OF_TWO + [128]
    if path == "workload.context":
        return "enum", CONTEXTS
    if path == "workload.parallelism.tp":
        return "enum", [1, 2, 4, 8, 16]
    if path == "workload.phase":
        return "enum", ["decode", "prefill"]
    if path == "hardware.extends":
        return "enum", sorted(p["id"] for p in all_presets())
    if path == "workload.model":
        return "enum", [m["id"] for m in model_list()]
    if path.startswith("hardware.logic."):
        key = path.rsplit(".", 1)[-1]
        if key == "array_count":
            return "enum", [1, 2, 4, 8, 16]
        if key in LOGIC_OPTIONS:
            return ("bool" if key == "split_reduction" else "enum"), LOGIC_OPTIONS[key]
    if path == "options.weight_prefetch.hit_rate":
        return "number", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    if path == "options.weight_prefetch.speculate_gathers":
        return "bool", [False, True]
    if path == "options.weight_prefetch.speculation":
        return "enum", ["overfetch", "demand"]
    if isinstance(value, bool):
        return "bool", [False, True]
    if isinstance(value, (int, float)):
        return "number", None
    return "text", None


def knob_category(path: str) -> str:
    if path.startswith("workload."):
        return "workload"
    if path.startswith("options."):
        return "options"
    return "hardware"


def perturbations(config: Mapping[str, Any], limit: int = 5) -> List[Tuple[str, Any, str]]:
    """Fast one-sided perturbations (path, new value, description) over the knobs that usually move the answer."""
    out: List[Tuple[str, Any, str]] = []
    batch, context = get_path(config, "workload.batch", 1), get_path(config, "workload.context", 4096)
    if type(batch) is not int or type(context) is not int or batch < 1 or context < 1:
        return []       # the evaluator refuses the design and says why; there is nothing to vary around
    tp = get_path(config, "workload.parallelism.tp")
    out.append(("workload.batch", batch * 2, f"batch {batch}→{batch * 2}"))
    out.append(("workload.context", context * 2 if context < 65536 else context // 2,
                f"context {context}→{context * 2 if context < 65536 else context // 2}"))
    if is_chip(config):
        return out[:limit]
    if isinstance(tp, int) and tp >= 1:
        new_tp = tp * 2 if tp < 16 else tp // 2
        out.append(("workload.parallelism.tp", new_tp, f"TP {tp}→{new_tp}"))
    if _is_fabric(config):
        fold = get_path(config, "hardware.logic.fold_pipelining", "none")
        if fold != "pipelined":
            out.append(("hardware.logic.fold_pipelining", "pipelined", f"fold pipelining {fold}→pipelined"))
        mode = get_path(config, "hardware.logic.weight_load_mode", "shift_chain")
        out.append(("hardware.logic.weight_load_mode", "broadcast" if mode == "shift_chain" else "shift_chain",
                    f"weight load {mode}→{'broadcast' if mode == 'shift_chain' else 'shift_chain'}"))
    if _is_moe(config):
        hit = get_path(config, "options.weight_prefetch.hit_rate")
        if hit is None:
            out.append(("options.weight_prefetch", {"speculate_gathers": True, "hit_rate": 0.8},
                        "speculative expert prefetch on (hit rate 0.8)"))
        elif isinstance(hit, (int, float)):
            new = round(max(0.5, float(hit) - 0.2), 2) if float(hit) > 0.6 else 1.0
            out.append(("options.weight_prefetch.hit_rate", new, f"prefetch hit rate {hit}→{new}"))
    return out[:limit]


def impact(base: Optional[float], new: Optional[float], feasible: bool,
           category: Optional[str] = None) -> Tuple[Optional[float], str]:
    if category == "unavailable" and not feasible:
        return None, "not evaluated"
    if not feasible:
        return None, "becomes infeasible" + (": out of memory" if category == "memory" else "")
    if not base or new is None:
        return None, "n/a"
    ratio = new / base
    pct = abs(ratio - 1.0) * 100.0
    if ratio >= 1.995 or ratio <= 0.5:
        label = f"{ratio:.2g}× tok/s"
    else:
        label = f"{(ratio - 1) * 100:+.0f}% tok/s"
    return round(pct, 2), label


def provenance(summary: Mapping[str, Any], config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Where each number that sets the answer comes from: characterized baseline, extrapolated, estimate or
    asserted (user-supplied constant)."""
    rows: List[Dict[str, Any]] = []
    asserted = config.get("asserted") if isinstance(config.get("asserted"), dict) else {}
    logic = summary.get("logic") or {}
    if _is_fabric(config) and logic:
        meshes = logic.get("meshes") or {}
        extrapolated = any(m.get("extrapolated") for m in meshes.values())
        for key in LOGIC_KNOBS:
            user = get_path(config, f"hardware.logic.{key}")
            value = user if user is not None else logic.get(key, LOGIC_DEFAULTS[key])
            if f"logic.{key}" in asserted or f"hardware.logic.{key}" in asserted:
                status, source = "asserted", "User-asserted constant"
            elif user is None or user == LOGIC_DEFAULTS[key]:
                status, source = "characterized", "NanGate45 routed Gemmini baseline"
            else:
                status = "extrapolated"
                source = "Composed from routed Gemmini blocks beyond the characterized baseline setting"
            rows.append({"path": f"hardware.logic.{key}", "label": KNOB_LABELS[f"hardware.logic.{key}"],
                         "value": value, "status": status, "source": source, "overridable_as_asserted": True})
        for fmt, mesh in meshes.items():
            rows.append({"path": f"hardware.logic.meshes.{fmt}",
                         "label": f"{fmt.upper()} mesh {mesh.get('rows')}×{mesh.get('columns')}",
                         "value": mesh.get("energy_pj_per_mac"),
                         "status": "extrapolated" if mesh.get("extrapolated") else "characterized",
                         "source": ("Assembled from routed 8×8 Gemmini blocks; inter-block wires and clock tree "
                                    "priced analytically" if mesh.get("extrapolated") or mesh.get("composed")
                                    else "Post-layout characterized implementation"),
                         "overridable_as_asserted": True})
        del extrapolated
    prefetch = get_path(config, "options.weight_prefetch")
    if prefetch is not None:
        for key in ("speculate_gathers", "hit_rate", "speculation"):
            value = prefetch.get(key) if isinstance(prefetch, dict) else None
            rows.append({"path": f"options.weight_prefetch.{key}", "label": KNOB_LABELS[f"options.weight_prefetch.{key}"],
                         "value": value, "status": "estimate" if value is not None else "default",
                         "source": "User-chosen scheduling option (no silicon characterization)",
                         "overridable_as_asserted": False})
    kind_map = {"published": "characterized", "measured": "characterized", "derived": "derived",
                "asserted": "asserted", "default_assumption": "estimate", "default assumption": "estimate",
                "estimate": "estimate", "extrapolated": "extrapolated", "characterized": "characterized"}
    priority = ("compute.", "memory.", "links.", "package.", "thermal.")
    evidence = summary.get("evidence") or {}
    for path in sorted(evidence, key=lambda p: (next((i for i, x in enumerate(priority) if p.startswith(x)), 9), p)):
        row = evidence[path]
        kind = str(row.get("kind") or "")
        status = kind_map.get(kind, "estimate" if "assum" in kind else kind or "unknown")
        if path in asserted:
            status = "asserted"
        rows.append({"path": f"hardware.{path}", "label": path.replace("_", " "), "value": row.get("value"),
                     "status": status, "source": row.get("source") or kind,
                     "overridable_as_asserted": status != "asserted"})
        if len(rows) >= 60:
            break
    return rows


def assumptions_card(config: Mapping[str, Any], field_origins: Mapping[str, str], summary: Mapping[str, Any],
                     sensitivity: Mapping[str, Tuple[Optional[float], str, Optional[str]]],
                     filled: Sequence[str]) -> List[Dict]:
    """The design's settings. ``sensitivity`` holds, for each one that was tried one step further, the change in
    throughput, its description and, where that step does not run, its ``infeasible_category``."""
    rows: List[Dict[str, Any]] = []
    sweepable = sweepable_knobs(config)
    paths = ["hardware.extends", "workload.model", "workload.phase", "workload.batch", "workload.context",
             "workload.parallelism.tp", GDN_CHUNK_PATH]
    paths += [p for p in sweepable if p not in paths]
    for path in sensitivity:
        if path not in paths:
            paths.append(path)
    for path in paths:
        value = get_path(config, path)
        if value is None and path.startswith("hardware.logic.") and _is_fabric(config):
            value = (summary.get("logic") or {}).get(path.rsplit(".", 1)[-1], LOGIC_DEFAULTS.get(path.rsplit(".", 1)[-1]))
            origin_default = "default"
        else:
            origin_default = "inferred" if path in filled else ("explicit" if value is not None else "default")
        if value is None and path not in sensitivity:
            continue
        kind, options = knob_options(path, value)
        imp = sensitivity.get(path)
        origin = field_origins.get(path, origin_default)
        rows.append({"path": path, "label": KNOB_LABELS.get(path, path), "value": value, "origin": origin,
                     "provenance": "user" if origin in ("explicit", "inferred") else
                     ("preset" if origin == "preset" else "default"),
                     "impact_pct": imp[0] if imp else None, "impact_label": imp[1] if imp else None,
                     "impact_category": imp[2] if imp else None,
                     "kind": kind, "options": options, "sweepable": path in sweepable,
                     "category": knob_category(path)})
    for row in summary.get("default_assumptions") or []:
        change = row.get("tokens_per_s_change") or {}
        values = [abs(v) for v in change.values() if v is not None]
        if not values:
            continue
        pct = max(values) * 100
        rows.append({"path": f"hardware.{row['path']}" if row.get("path") else None, "label": row.get("path"),
                     "value": row.get("value"), "origin": "default", "provenance": "estimate",
                     "impact_pct": round(pct, 3), "impact_label": f"±{pct:.2g}% tok/s (fixed plan)",
                     "kind": "number", "options": None, "sweepable": False, "category": "assumption",
                     "basis": row.get("basis")})
    rows.sort(key=lambda r: (r["impact_pct"] is None, -(r["impact_pct"] or 0)))
    return rows


MAX_NODE_TP = 64       # most chips of one installed system the workbench tries on its own


def refused_for_capacity(summary: Mapping[str, Any]) -> bool:
    """Whether a design was refused because the model does not fit in its memory."""
    if summary.get("feasible") is not False:
        return False
    reason = (summary.get("refusal_reason") or "").lower()
    return summary.get("error_type") == "CapacityError" or "capacity" in reason or bool(
        re.search(r"fits in no (memory|placement) level", reason))


def _larger_systems(config: Mapping[str, Any], tp: int) -> List[Dict[str, Any]]:
    """Steps past the chips an accelerator ships with, on the same interconnect; for models no single node holds."""
    preset = next((p for p in all_presets() if p["id"] == get_path(config, "hardware.extends")), None)
    if not preset or preset.get("category") != "real":
        return []
    chips = get_path(config, "hardware.system.chips") or preset.get("installed_chips") or 1
    if not isinstance(chips, int) or chips >= MAX_NODE_TP:
        return []
    steps = [{"label": f"All {chips} chips (TP {tp}→{chips})", "patch": {"workload.parallelism.tp": chips}}] \
        if tp < chips and chips & (chips - 1) == 0 else []
    return steps + [{"label": f"Larger system ({n} chips, TP {n})",
                     "patch": {"hardware.system.chips": n, "workload.parallelism.tp": n}}
                    for n in (16, 32, 64) if n > chips]


def fix_candidates(config: Mapping[str, Any], summary: Mapping[str, Any]) -> List[List[Dict[str, Any]]]:
    """Changes that could make a refused design run. Each inner list is one kind of change, smallest step first."""
    if summary.get("feasible") is not False:
        return []
    category = summary.get("infeasible_category") or infeasible_category(summary.get("refusal_reason"),
                                                                         summary.get("error_type"))
    fixes: List[List[Dict[str, Any]]] = []
    tp = get_path(config, "workload.parallelism.tp") or 1
    batch = get_path(config, "workload.batch") or 1
    chip = is_chip(config)

    def shard(steps):
        return [{"label": f"Shard over more chips (TP {tp}→{n})", "patch": {"workload.parallelism.tp": n}} for n in steps]

    def smaller_batch(steps):
        return [{"label": f"Smaller batch ({batch}→{n})", "patch": {"workload.batch": n}} for n in steps]

    if category == "memory" or refused_for_capacity(summary):
        if isinstance(tp, int):
            fixes.append(shard([n for n in (tp * 4, tp * 16) if tp < 64 and n <= 256]) + _larger_systems(config, tp))
        context = get_path(config, "workload.context") or 4096
        shorter = dict.fromkeys(max(256, context // k) for k in (4, 16)) if isinstance(context, int) else ()
        fixes.append([{"label": f"Shorter context ({context}→{n})", "patch": {"workload.context": n}}
                      for n in shorter if n < context])
        if isinstance(batch, int):
            fixes.append(smaller_batch(dict.fromkeys(max(1, batch // k) for k in (4, 16) if batch > 1)))
        if (get_path(config, "workload.precision.weights") or "bf16") in ("bf16", "fp16"):
            narrow = {f"workload.precision.{role}": "int8" for role, fmt in INT8_PRECISION.items() if fmt == "int8"}
            fixes.append([{"label": "INT8", "patch": narrow}] if "int8" in matrix_formats(config) else [{"label": "INT8 weights", "patch": {"workload.precision.weights": "int8"}}])
        if get_path(config, "hardware.extends") != "fabric_hbm":
            # A reference chip states no chip count, so the fabric would otherwise start as a single chip.
            sizes = dict.fromkeys([tp, 4, 16] if isinstance(tp, int) and not chip else [4, 16])
            fixes.append([{"label": "Switch to the HBM3 fabric" + (f" ({n} chips)" if n != tp else ""),
                           "patch": {"hardware.extends": "fabric_hbm",
                                     **({"workload.parallelism.tp": n} if n != tp else {})}} for n in sizes])
    elif category in ("thermal", "power"):
        if isinstance(batch, int) and batch > 1:
            fixes.append(smaller_batch([max(1, batch // 2)]))
        fixes.append(shard([tp * 2]))
    elif category == "precision":       # a checkpoint released in a format this chip's matrix units do not multiply
        fixes += [[{"label": FORMAT_LABELS[fmt], "patch": {f"workload.precision.{role}": fmt for role in PRECISION_ROLES}}]
                  for fmt in ("bf16", "fp8_e4m3", "int8") if fmt in matrix_formats(config)][:2]
    elif category == "topology":
        fixes.append([{"label": "Tensor parallel 4", "patch": {"workload.parallelism.tp": 4}}])
    if chip:     # a reference chip takes only these settings (see _check_chip_config); a fabric takes its chip count too
        allowed = {"workload.batch", "workload.context"}
        fixes = [[f for f in steps if "hardware.extends" in f["patch"] or set(f["patch"]) <= allowed] for steps in fixes]
    return [steps for steps in fixes if steps]


def with_patch(config: Mapping[str, Any], patch: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(dict(config))
    for path, value in patch.items():
        out = with_value(out, path, value)
    return out


def feasibility_fixes(config: Mapping[str, Any], summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The smallest step of each kind of change. Not evaluated: see ``ui_server._working_fixes`` for ones that are."""
    return [steps[0] for steps in fix_candidates(config, summary)]

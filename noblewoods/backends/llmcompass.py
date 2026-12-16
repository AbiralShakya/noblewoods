"""Optional vector-op / all-reduce cross-check backend: LLMCompass (Zhang et al., ISCA 2024).

The default vector backend is ``noblewoods/backends/vector_roofline.py``; this module is the
optional, labelled cross-check.

``vector_op_cost(op, unit, hw, home_levels) -> dict(time_s, energy_j=None, bound, source, ...)``
    Drives LLMCompass's own Softmax / LayerNorm / GeLU simulators at the pinned commit through
    ``third_party/llmcompass/nw_llmcompass_worker.py``, run in LLMCompass's pinned Python 3.9 venv
    (Noble Woods needs Python >= 3.10, so they never share an interpreter). LLMCompass has no
    energy model. Ops it cannot represent raise ``NotImplementedError`` (``MAPPING_LIMITS``).
``collective_time(op, nbytes, npus, interconnect, ...)``
    LLMCompass's ring all-reduce on a ring or fully-connected interconnect.
``hw_to_llmcompass(hw)``
    HardwareSpec -> LLMCompass's hardware template, with the derivation of every number.

Operator identity is structural, never from names: ``exp`` with ``compare``
(row max) is softmax; ``rsqrt`` is a normalization (LayerNorm when it has ``add`` for the mean,
RMSNorm-like otherwise, flagged); ``exp`` without ``compare`` is an elementwise activation,
costed as LLMCompass's tanh-GELU (flagged). ``op.m`` = rows, ``op.n`` = row length,
``op.count`` instances; ``op.vector_ops`` are totals (ir.py).
Nothing here substitutes a number for a missing input.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from noblewoods.backends.vector_roofline import (HomeLevels, check_vector_op, level, rate_key, route_class,
                                                 runs_vector, streaming_bandwidth)
from noblewoods.ir import FORMAT_BITS, Op
from noblewoods.spec import ComputeUnit, HardwareSpec, Interconnect

LLMCOMPASS_REPO = "https://github.com/PrincetonUniversity/LLMCompass"
LLMCOMPASS_COMMIT = "2e015fd2ee750e6cad8d7152df52551e5b41ef20"
LLMCOMPASS_SOURCE = f"LLMCompass@{LLMCOMPASS_COMMIT[:7]}"

_REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = _REPO_ROOT / "third_party" / "llmcompass" / "nw_llmcompass_worker.py"
LOCK_PATH = _REPO_ROOT / "third_party" / "llmcompass" / "requirements.lock"
DEFAULT_PREFIX = Path.home() / ".cache" / "noblewoods" / "third_party" / "llmcompass"

# HardwareSpec / IR content that LLMCompass's vector and collective models cannot express.
# vector_op_cost raises for structural ones; the rest are simply not seen by LLMCompass.
MAPPING_LIMITS: Dict[str, str] = {
    "ComputeUnit.vector_rates": "one vector rate (total_vector_flops_per_cycle) for every element-op, plus "
                                "'flops_per_exp' for exp/tanh; per-class rates (rsqrt, div, compare, convert, "
                                "rotate, reduce) collapse onto the single rate",
    "ComputeUnit (several vector units)": "one vector unit per core: an SFU's exp rate is folded into flops_per_exp "
                                          "and its concurrency with the ALUs is lost",
    "ComputeUnit.energy_pj_per_vector_op / energy_pj_per_flop": "no energy model (energy_j is None)",
    "ComputeUnit.concurrent_with / efficiency / launch_overhead_us / leakage_w / area_mm2": "not modelled",
    "ComputeUnit (vector lanes)": "LLMCompass needs vector_width and vector_count (lane structure), which the "
                                  "spec does not have; they come from meta.llmcompass or arguments",
    "MemoryLevel (count)": "exactly three levels: per-core local buffer, global buffer (L2), main memory; a "
                           "2-level spec maps level 2 to the global buffer and main memory to infinite "
                           "bandwidth (LLMCompass's own TPUv3 convention, io_module.py:9); more levels raise",
    "MemoryLevel.energy_pj_per_bit / latency_ns / access_granularity_bytes / random_access_efficiency / "
    "location / leakage_w": "not modelled",
    "home_levels": "inputs are always read from, and outputs written to, LLMCompass's main memory (its global "
                   "buffer for 2-level specs); an op homed anywhere else raises",
    "LinkModel": "only as a bandwidth cap folded into the level bandwidth here; no link energy or latency",
    "FusionSpec (patterns, overlap)": "no fusion and a fixed overlap per operator: softmax and LayerNorm add "
                                      "read + compute + write per L2 tile, GELU takes max(compute, DRAM + L2)",
    "IR formats": "one word size (bytes per element) for every tensor of an op; block-scale formats are passed "
                  "as fractional word sizes; compute precision is not modelled separately",
    "IR vector ops": "only Softmax (online, row-wise), LayerNorm (row-wise) and tanh-GELU (elementwise). RMSNorm "
                     "is costed as LayerNorm, SiLU/SwiGLU as GELU on the same element count (flagged in the "
                     "result); residual add/mul, RoPE, convert/quantize, top-k raise NotImplementedError",
    "Interconnect.topology": "all-reduce only, on 'fully_connected' or 'ring'; torus/mesh/switch raise",
    "Interconnect (packets)": "needs flit size, max payload, header size and links per device, which the spec "
                              "does not have; they must be passed explicitly",
    "kernel launch overhead": "outside LLMCompass's operator models (its AE scripts add measured constants per "
                              "op and device, compute_module.py:112-114); not added here",
}


class LLMCompassUnavailable(RuntimeError):
    """LLMCompass (pinned commit + venv + worker) is not available; the message says why."""


class LLMCompassError(RuntimeError):
    """LLMCompass ran and failed."""


# ======================================================================================
# Install discovery
# ======================================================================================

def llmcompass_prefix() -> Path:
    return Path(os.environ.get("LLMCOMPASS_PREFIX", str(DEFAULT_PREFIX)))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _install_check(prefix: Optional[Path] = None) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """(reason it is unavailable or None, INSTALLED.json contents)."""
    prefix = Path(prefix) if prefix else llmcompass_prefix()
    if not WORKER_PATH.exists():
        return (f"the LLMCompass worker script {WORKER_PATH} is not present (Noble Woods installed without its "
                f"source tree, e.g. from a wheel); configure the optional LLMCompass worker"), None
    info_path = prefix / "INSTALLED.json"
    py = prefix / "venv" / "bin" / "python"
    if not info_path.exists() or not py.exists() or not (prefix / "src").is_dir():
        return (f"LLMCompass is not installed at {prefix} ("
                f"or set LLMCOMPASS_PREFIX)"), None
    info = json.loads(info_path.read_text())
    if info.get("commit") != LLMCOMPASS_COMMIT:
        return f"LLMCompass at {prefix} was installed at commit {info.get('commit')}, Noble Woods pins {LLMCOMPASS_COMMIT}", info
    if LOCK_PATH.exists() and info.get("requirements_lock_sha256") != _sha256(LOCK_PATH):
        return (f"LLMCompass venv at {prefix} was built from a different requirements.lock "
                f"({info.get('requirements_lock_sha256')} vs {_sha256(LOCK_PATH)}); re-run install.sh"), info
    try:
        head = subprocess.run(["git", "-C", str(prefix / "src"), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(prefix / "src"), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True)
    except FileNotFoundError:
        return "git is needed to verify the LLMCompass checkout and was not found", info
    if head.returncode != 0 or head.stdout.strip() != LLMCOMPASS_COMMIT:
        return (f"LLMCompass checkout {prefix / 'src'} is at {head.stdout.strip() or '?'} "
                f"({head.stderr.strip() or 'wrong commit'}), not {LLMCOMPASS_COMMIT}"), info
    if dirty.returncode != 0 or dirty.stdout.strip():
        return (f"LLMCompass checkout {prefix / 'src'} has local modifications: "
                f"{dirty.stdout.strip()[:200] or dirty.stderr.strip()}"), info
    return None, info


def llmcompass_unavailable_reason(prefix: Optional[Path] = None) -> Optional[str]:
    """Why LLMCompass cannot be used here, or None when it can."""
    return _install_check(prefix)[0]


def llmcompass_available(prefix: Optional[Path] = None) -> bool:
    return llmcompass_unavailable_reason(prefix) is None


def llmcompass_install_info(prefix: Optional[Path] = None) -> Dict[str, Any]:
    """Provenance written by install.sh; raises LLMCompassUnavailable with the reason otherwise."""
    reason, info = _install_check(prefix)
    if reason is not None:
        raise LLMCompassUnavailable(reason)
    return info


# ======================================================================================
# Worker process
# ======================================================================================

class LLMCompassWorker:
    """One long-lived LLMCompass process (JSON lines). Results are cached by request."""

    def __init__(self, prefix: Optional[Path] = None):
        self.prefix = Path(prefix) if prefix else llmcompass_prefix()
        self.info = llmcompass_install_info(self.prefix)
        self._proc: Optional[subprocess.Popen] = None
        self._errf = None                  # worker stderr goes to a file so a full pipe can never block it
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._version: Optional[Dict[str, Any]] = None

    def _start(self) -> None:
        py = self.prefix / "venv" / "bin" / "python"
        self._errf = tempfile.TemporaryFile(mode="w+")
        self._proc = subprocess.Popen(
            [str(py), "-I", str(WORKER_PATH), "--src", str(self.prefix / "src")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errf, text=True)
        hello = self._proc.stdout.readline()
        if not hello:
            raise LLMCompassError("LLMCompass worker exited at start: " + self._stderr())
        msg = json.loads(hello)
        if not msg.get("ok"):
            raise LLMCompassError("LLMCompass worker failed at start:\n" + msg.get("error", ""))

    def _stderr(self) -> str:
        if self._errf is None:
            return ""
        self._errf.flush()
        self._errf.seek(0)
        return self._errf.read()

    def request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        key = json.dumps(req, sort_keys=True)
        if key in self._cache:
            return self._cache[key]
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        if not line:
            raise LLMCompassError("LLMCompass worker died: " + self._stderr())
        msg = json.loads(line)
        if not msg.get("ok"):
            raise LLMCompassError("LLMCompass failed on request " + key + ":\n" + msg.get("error", ""))
        self._cache[key] = msg["result"]
        return msg["result"]

    def version(self) -> Dict[str, Any]:
        if self._version is None:
            self._version = dict(self.request({"cmd": "version"}), commit=LLMCOMPASS_COMMIT, repo=LLMCOMPASS_REPO,
                                 requirements_lock_sha256=self.info.get("requirements_lock_sha256"))
        return self._version

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait(timeout=30)
            self._proc = None


_DEFAULT_WORKER: Optional[LLMCompassWorker] = None


def default_worker() -> LLMCompassWorker:
    global _DEFAULT_WORKER
    if _DEFAULT_WORKER is None:
        _DEFAULT_WORKER = LLMCompassWorker()
    return _DEFAULT_WORKER


# ======================================================================================
# HardwareSpec -> LLMCompass hardware template
# ======================================================================================

def _word_bytes(fmt: str) -> float:
    w = FORMAT_BITS[fmt] / 8.0
    return int(w) if float(w).is_integer() else w


def hw_to_llmcompass(hw: HardwareSpec, unit_name: Optional[str] = None, *, word_size: Optional[float] = None,
                     vector_width: Optional[int] = None, vector_count: Optional[int] = None,
                     flops_per_exp: Optional[float] = None, fmt: Optional[str] = None,
                     levels: Optional[Tuple[Union[str, int], ...]] = None) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Translate a HardwareSpec (one vector unit + its memory path) into LLMCompass's template.

    Returns ``(device, derivation)``: ``device`` is the explicit-parameter dict the worker
    builds an LLMCompass ``Device`` from; ``derivation`` says where every number came from.

    * Unit: ``unit_name``, else the hardware's only vector unit that is not just an SFU
      (a unit listing only exp/rsqrt); ambiguous raises.
    * cores = ``unit.count``; clock = ``unit.freq_ghz``.
    * total_vector_flops_per_cycle (per core) = ``unit.flops_per_cycle`` (FMA = 2 FLOPs), required.
    * flops_per_exp = total_vector_flops_per_cycle / the exp rate (``"exp:fmt"`` or ``"exp"``) of the
      unit that executes ``exp`` for this unit (itself or its SFU, ``vector_roofline.route_class``),
      scaled to per-core, unless given.
    * vector_width, vector_count (LLMCompass's lane structure) and the word size have no spec
      field: arguments, else ``meta.llmcompass {vector_width, vector_count, vector_dtype}``.
    * levels = (local, global[, main]) memory levels, default ``hw.memory`` (2 or 3 levels).
      Local buffer capacity is per core; global buffer streaming bandwidth
      (bandwidth x stream_efficiency) becomes bytes/cycle at the unit clock; main memory
      streaming bandwidth (capped by its link) becomes LLMCompass's IO bandwidth. With two
      levels, main memory is infinite-bandwidth as in LLMCompass's own TPUv3 description.
    """
    if any(unit.vector_instructions for unit in hw.compute):
        raise ValueError("LLMCompass cannot schedule a routed instruction bank; use the roofline vector backend")
    meta = (hw.meta or {}).get("llmcompass", {})
    if unit_name is None:
        vec = [u for u in hw.compute if runs_vector(u) and not set(u.vector_rates) <= {"exp", "rsqrt"}]
        if len(vec) != 1:
            raise ValueError(f"hardware {hw.name!r} has {len(vec)} vector units that are not SFUs; name one")
        unit_name = vec[0].name
    vector_width = vector_width if vector_width is not None else meta.get("vector_width")
    vector_count = vector_count if vector_count is not None else meta.get("vector_count")
    if fmt is None:
        fmt = meta.get("vector_dtype")
    if word_size is None and fmt is not None:
        word_size = _word_bytes(fmt)
    if vector_width is None or vector_count is None or word_size is None:
        raise ValueError(f"hardware {hw.name!r}: LLMCompass needs vector_width, vector_count and a word size "
                         f"(arguments or meta.llmcompass {{vector_width, vector_count, vector_dtype}})")
    unit = hw.unit(unit_name)
    if unit.freq_ghz <= 0 or unit.count <= 0:
        raise ValueError(f"compute unit {unit.name!r} needs freq_ghz and count")
    hz = unit.freq_ghz * 1e9
    der: Dict[str, str] = {}
    if not unit.flops_per_cycle or unit.flops_per_cycle <= 0:
        raise ValueError(f"unit {unit.name!r}: LLMCompass needs flops_per_cycle (FMA = 2 FLOPs)")
    tvf = float(unit.flops_per_cycle)
    der["total_vector_flops_per_cycle"] = f"{unit.name}.flops_per_cycle"
    if flops_per_exp is None:
        eu = route_class("exp", unit, hw, fmt)
        ek = rate_key(eu, "exp", fmt)
        if eu.freq_ghz != unit.freq_ghz:
            raise NotImplementedError(f"exp unit {eu.name!r} runs at a different clock than {unit.name!r}; "
                                      f"LLMCompass has one clock per core")
        # per core; written so that equal counts leave the rate untouched (no float round-off, which
        # LLMCompass's ceil() calls would turn into whole extra cycles)
        exp_per_core = (eu.vector_rates[ek] if eu.count == unit.count
                        else eu.vector_rates[ek] * eu.count / unit.count)
        flops_per_exp = tvf / exp_per_core
        der["flops_per_exp"] = (f"total_vector_flops_per_cycle / ({eu.name}.vector_rates[{ek!r}] x {eu.name}.count "
                                f"/ {unit.name}.count)" + ("" if eu is unit else
                                                           " (SFU folded into one vector unit; its concurrency is lost)"))
    else:
        der["flops_per_exp"] = "explicit argument"
    if levels is None:
        if len(hw.memory) not in (2, 3):
            raise NotImplementedError(f"LLMCompass has 3 memory levels; hardware {hw.name!r} has "
                                      f"{len(hw.memory)}: pass levels=(local, global, main)")
        levels = tuple(range(len(hw.memory)))
    if len(levels) not in (2, 3):
        raise NotImplementedError("levels must name 2 or 3 memory levels (local, global[, main])")
    _, local = level(hw, levels[0])
    _, glob = level(hw, levels[1])
    gbw, gby = streaming_bandwidth(hw, glob, instances=unit.count)
    if len(levels) == 3:
        _, main = level(hw, levels[2])
        mbw, mby = streaming_bandwidth(hw, main, instances=unit.count)
        io_bw: Union[float, str] = mbw
        mem_cap: Union[float, str] = main.capacity_bytes
        # LLMCompass stores IOModule.latency but none of its vector or collective models reads it
        # (only commented-out lines in matmul.py do); a level without a stated latency passes None.
        io_lat = None if main.latency_ns is None else main.latency_ns * 1e-9
        der["io_bandwidth"] = f"{mby} bandwidth x stream_efficiency"
        der["memory_capacity"] = f"memory {main.name}.capacity_bytes"
    else:
        io_bw, mem_cap, io_lat = "inf", "inf", None
        der["io_bandwidth"] = "inf: no main-memory level (LLMCompass TPUv3 convention, io_module.py:9)"
        der["memory_capacity"] = "inf (same convention, memory_module.py:5)"
    der.update({
        "core_count": f"{unit.name}.count", "clock_hz": f"{unit.name}.freq_ghz",
        "local_buffer_bytes": f"memory {local.name}.capacity_bytes",
        "l2_bytes": f"memory {glob.name}.capacity_bytes",
        "l2_bytes_per_cycle": f"{gby} bandwidth x stream_efficiency / {unit.name} clock",
        "vector_width": "argument or meta.llmcompass", "vector_count": "argument or meta.llmcompass",
        "word_size": "bytes per element of the op's tensors (ir.FORMAT_BITS), or meta.llmcompass.vector_dtype",
    })
    device = {
        "core_count": unit.count, "clock_hz": hz,
        "local_buffer_bytes": local.capacity_bytes,
        "l2_bytes": glob.capacity_bytes, "l2_bytes_per_cycle": gbw / hz,
        "io_bandwidth": io_bw, "io_latency_s": io_lat, "memory_capacity": mem_cap,
        "vector": {"total_vector_flops_per_cycle": tvf, "flops_per_exp": flops_per_exp,
                   "vector_width": int(vector_width), "vector_count": int(vector_count)},
        "word_size": word_size,
    }
    return device, der


def classify_vector_op(op: Op) -> Tuple[str, Optional[str]]:
    """LLMCompass operator for an IR vector op, from its class counts only.

    Returns (llmcompass_type, substitution_note). Raises NotImplementedError for ops
    LLMCompass has no model of.
    """
    cls = {c for c, n in op.vector_ops.items() if n}
    if "exp" in cls and "compare" in cls:
        return "softmax", None
    if "rsqrt" in cls:
        if "add" not in cls:
            return "layernorm", "normalization without mean subtraction (RMSNorm-like) costed as LLMCompass LayerNorm"
        return "layernorm", None
    if "exp" in cls:
        return "gelu", ("elementwise activation costed as LLMCompass tanh-GELU on the same element count "
                        "(LLMCompass has no SiLU/SwiGLU)")
    raise NotImplementedError(f"LLMCompass has no model for a vector op with classes {sorted(cls)} "
                              f"(only softmax, layernorm and GELU)")


def vector_op_cost(op: Op, unit: ComputeUnit, hw: HardwareSpec, home_levels: HomeLevels, *,
                   vector_width: Optional[int] = None, vector_count: Optional[int] = None,
                   compile_mode: Optional[str] = None, flops_per_exp: Optional[float] = None,
                   levels: Optional[Tuple[Union[str, int], ...]] = None,
                   worker: Optional[LLMCompassWorker] = None) -> Dict[str, Any]:
    """Cost one vector op with LLMCompass's simulator (time only; energy_j is None).

    The LLMCompass-only parameters have no HardwareSpec field. They are taken from the
    arguments, else from the hardware YAML's ``meta.llmcompass`` block
    (``{vector_width, vector_count, compile_mode[, flops_per_exp, levels]}``), else the call
    raises. ``compile_mode`` is LLMCompass's LayerNorm mapper heuristic ("heuristic-GPU" or
    "heuristic-TPU"); LLMCompass picks it per platform.
    """
    check_vector_op(op, unit)
    meta = (hw.meta or {}).get("llmcompass", {})
    vector_width = vector_width if vector_width is not None else meta.get("vector_width")
    vector_count = vector_count if vector_count is not None else meta.get("vector_count")
    compile_mode = compile_mode if compile_mode is not None else meta.get("compile_mode")
    flops_per_exp = flops_per_exp if flops_per_exp is not None else meta.get("flops_per_exp")
    if levels is None and meta.get("levels") is not None:
        levels = tuple(meta["levels"])
    if vector_width is None or vector_count is None or compile_mode is None:
        raise ValueError(f"hardware {hw.name!r}: LLMCompass needs vector_width, vector_count and compile_mode "
                         f"(arguments or meta.llmcompass in the hardware YAML)")
    if compile_mode not in ("heuristic-GPU", "heuristic-TPU"):
        raise ValueError("compile_mode must be 'heuristic-GPU' or 'heuristic-TPU'")
    kind, note = classify_vector_op(op)
    fmts = {a.tensor.fmt for a in op.accesses}
    if len(fmts) != 1:
        raise NotImplementedError(f"LLMCompass uses one word size per op; op {op.name!r} touches formats {sorted(fmts)}")
    fmt = fmts.pop()
    word = _word_bytes(fmt)
    device, der = hw_to_llmcompass(hw, unit.name, word_size=word, vector_width=vector_width,
                                   vector_count=vector_count, flops_per_exp=flops_per_exp, fmt=op.compute_fmt,
                                   levels=levels)
    lv = levels if levels is not None else tuple(range(len(hw.memory)))
    _, outer = level(hw, lv[-1])
    for a in op.accesses:
        if a.tensor.name not in home_levels:
            raise KeyError(f"op {op.name!r}: tensor {a.tensor.name!r} has no home level")
        _, m = level(hw, home_levels[a.tensor.name])
        if m.name != outer.name:
            raise NotImplementedError(
                f"LLMCompass reads/writes operator tensors only in {outer.name!r}; tensor {a.tensor.name!r} "
                f"of op {op.name!r} is homed in {m.name!r}")
    if op.m <= 0 or (kind != "gelu" and op.n <= 0):
        raise ValueError(f"op {op.name!r}: LLMCompass needs op.m (rows) and op.n (row length) for {kind}")
    if kind == "gelu":
        M = op.m * (op.n if op.n > 0 else 1) * max(op.count, 1)
        N = None
        ir_bytes = op.read_bytes + op.write_bytes
        llmc_bytes = 2.0 * M * word        # gelu.py:74: one read + one write per element
        if abs(ir_bytes - llmc_bytes) > 1e-9 * max(ir_bytes, 1.0):
            note = (note or "") + (f"; the op moves {ir_bytes:.6g} B but LLMCompass's GELU charges "
                                   f"{llmc_bytes:.6g} B (ratio {llmc_bytes / ir_bytes:.3f})")
    else:
        M, N = op.m * max(op.count, 1), op.n
    w = worker or default_worker()
    dev = {k: v for k, v in device.items() if k != "word_size"}
    req = {"cmd": "vector", "device": dev, "compile_mode": compile_mode,
           "op": {"type": kind, "M": M, "N": N, "dtype": {"name": fmt, "word_size": word}}}
    res = w.request(req)
    comp = res["components"]
    if kind == "gelu":
        bound = "compute" if comp["compute_s"] >= comp["io_s"] else f"memory:{outer.name}"
    elif dev["io_bandwidth"] == "inf":
        # Two-level spec: LLMCompass's L2-tile IO is free and the global-buffer traffic is
        # charged inside its per-core tile loop, summed with compute (softmax.py:220-230,
        # layernorm.py:222-232), so the two cannot be separated.
        bound = "serial"
    else:
        mem = comp["read_s"] + comp["write_s"]
        bound = "compute" if comp["compute_s"] >= mem else f"memory:{outer.name}"
    return {
        "time_s": res["time_s"],
        "energy_j": None,
        "bound": bound,
        "source": LLMCOMPASS_SOURCE + f":{kind}",
        "llmcompass_op": kind,
        "substitution": note,
        "components_s": comp,
        "mapping": res["mapping"],
        "device": dev,
        "derivation": der,
        "compile_mode": compile_mode,
        "overlap": "none: LLMCompass adds read + compute + write per L2 tile" if kind != "gelu"
                   else "max(compute, DRAM + L2 transfer time)",
        "excludes": ["kernel launch overhead (outside LLMCompass's operator models)", "energy"],
    }


# ======================================================================================
# Collectives (cross-check)
# ======================================================================================

def collective_time(op: Op, nbytes: float, npus: int, interconnect: Interconnect, *, flit_size: int,
                    max_payload_size: int, header_size: int, word_size: int,
                    worker: Optional[LLMCompassWorker] = None) -> float:
    """LLMCompass ring all-reduce time for an ``nbytes`` buffer (nccl-tests "size") on ``npus`` devices.

    Each of the chip's ``links_per_chip`` links is one LLMCompass link of
    ``link_bandwidth_bytes_per_s`` per direction and twice that both ways (full duplex);
    ``latency_us`` (per hop) is required and must be > 0. Packet sizes have no spec field and
    must be given (LLMCompass uses 16/256/16 B for NVLink, interconnect.py:29). With 25 GB/s x 12
    links, 8.92 us and 4 devices fully connected this is LLMCompass's own NVLinkV3_FC_4
    (tests/test_backend_llmcompass.py checks equality from 4 KiB to 1 GiB).
    """
    if op.kind != "collective" or op.collective != "all_reduce":
        raise NotImplementedError("LLMCompass models all-reduce only")
    if npus is None or int(npus) < 2:
        raise ValueError(f"all-reduce needs at least 2 participants, got npus={npus}")
    topo = {"fully_connected": "FC", "ring": "RING"}.get(interconnect.topology)
    if topo is None:
        raise NotImplementedError(f"LLMCompass all-reduce has no {interconnect.topology!r} topology")
    if not interconnect.link_bandwidth_bytes_per_s or interconnect.link_bandwidth_bytes_per_s <= 0:
        raise ValueError("interconnect link_bandwidth not given")
    if not interconnect.links_per_chip or interconnect.links_per_chip <= 0:
        raise ValueError("interconnect links_per_chip not given")
    if interconnect.latency_us is None or interconnect.latency_us <= 0:
        raise ValueError(f"interconnect latency_us must be stated and > 0 (got {interconnect.latency_us!r}); "
                         f"LLMCompass charges it on every ring step")
    if nbytes is None or nbytes <= 0:
        raise ValueError("nbytes must be > 0")
    ic = {"device_count": int(npus), "topology": topo,
          "bandwidth_per_direction": interconnect.link_bandwidth_bytes_per_s,
          "bandwidth_both_direction": 2.0 * interconnect.link_bandwidth_bytes_per_s,
          "latency_s": interconnect.latency_us * 1e-6, "flit_size": flit_size,
          "max_payload_size": max_payload_size, "header_size": header_size,
          "link_count_per_device": int(interconnect.links_per_chip),
          "internal_link_bandwidth_per_direction": "inf"}
    w = worker or default_worker()
    return w.request({"cmd": "allreduce", "interconnect": ic, "data_bytes": float(nbytes),
                      "word_size": int(word_size)})["time_s"]

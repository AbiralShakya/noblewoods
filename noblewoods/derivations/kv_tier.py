"""Where the KV cache of a sparse-attention model should live, by context length.

The derivation is docs/derivations/kv_tier.md; this module produces every number in it.

``measure`` builds the decode fetch stream of the model's sparse attention layers
(:mod:`noblewoods.sparse_kv_stream`), replays it through exact LRU caches, prices
the same stream on each software-placed tier with ``noblewoods design`` and writes
``data/derivations/kv_tier.json``. ``report`` prints the tables from that file and
draws the figure. ``haystack-request`` writes small streams with their replay
counts for the symbolic counter to reproduce.

Tier options per token (batch 1, every sparse layer):

* ``hbm``: compressed keys and K/V in HBM, no cache.
* ``pinned index``: compressed keys pinned in on-die SRAM sized to hold them,
  K/V in HBM.
* ``lru cache C``: everything in HBM behind a write-back, write-allocate LRU
  cache of capacity C that only the sparse layers use (the most favourable
  sharing), and the same cache when the per-token recurrent state also passes
  through it.
* ``on-die``: all of it in on-die SRAM, which the design check accepts or
  rejects on die area.

The cache's tag-compare, way-select and LRU-update control logic has no
characterized source in this repository. Its energy, latency and leakage are
excluded, so the cache options are lower bounds on cost.
"""
from __future__ import annotations

import argparse
from base64 import urlsafe_b64encode
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
from io import BytesIO
import json
from math import ceil, log2
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import warnings

import numpy as np

from noblewoods.sparse_kv_stream import (REFERENCE, RecordedSelection, SelectionModel, SparseKVGeometry,
                                         decode_stream, expand, extents, span_bytes, tensor_names)

REPO = Path(__file__).resolve().parents[2]
MODEL_CONFIG = REPO / "tests" / "fixtures" / "hf_configs" / "qwen4_35b_a3b" / "config.json"
JSON_PATH = REPO / "data" / "derivations" / "kv_tier.json"
HAYSTACK_PATH = REPO / "data" / "derivations" / "kv_tier_haystack_cases.json"
REPLAY_PIN = REPO / "data" / "derivations" / "kv_tier_replay_pin.json"
TRACE_PATH = REPO / "data" / "derivations" / "kv_tier_trace.npz"
FIGURE = REPO / "docs" / "figures" / "fig_kv_tier"
DOC = REPO / "docs" / "derivations" / "kv_tier.md"
BEGIN, END = "<!-- kv_tier generated: begin -->", "<!-- kv_tier generated: end -->"

CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)
SELECTION = (SelectionModel(0.0), SelectionModel(1.0))
CACHE_MIB = (16, 64)        # larger caches exceed the preset's die area
# Modulo set indexing makes hits depend on where the allocations sit relative to the set span. Every cache arm
# is replayed with the allocations spaced by these fractions of the set span (in lines) and reported as a range.
PLACEMENT_FRACTIONS = (0, 1 / 8, 1 / 4, 3 / 8)
LINE_BYTES = 128            # design choice for the cache arms
WAYS = 16                   # design choice for the cache arms
MEASURED_STEPS = 4          # one compressed-group cycle at compress_ratio 4
MAX_WARMUP_STEPS = 32
SEED = 0
HARDWARE = "fabric_hbm"     # the FreePDK45 HBM3 fabric preset that prices every tier
TECH = "freepdk45"
SRAM_TIER = "sram"
HBM_TIER = "hbm"
CACHE_BANK_SETS = 512
CACHE_CLOCK_GHZ = 0.5       # at or below the OpenRAM macro limit (characterize checks it)


# ---------------------------------------------------------------------------------------------- geometry

def model_geometry():
    from workloads.hf import load_config

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_config(str(MODEL_CONFIG))
    return SparseKVGeometry.from_model(model), model


def recurrent_state_bytes(model):
    """Per-token read of the linear-attention recurrent state (read and rewritten every token)."""
    from noblewoods.ir import FORMAT_BITS

    total = 0
    for layer in model.layers:
        mixer = layer.mixer
        if hasattr(mixer, "n_v_heads") and hasattr(mixer, "k_head_dim"):
            total += mixer.n_v_heads * mixer.k_head_dim * mixer.v_head_dim * FORMAT_BITS[mixer.state_fmt] / 8
    return int(total)


# ---------------------------------------------------------------------------------------------- replay

class ReplayProvenanceError(RuntimeError):
    """The simulator installation cannot be identified for a generated result."""


def _replay_provenance():
    pin = json.loads(REPLAY_PIN.read_text())
    install_hint = "use the hashed source installation in docs/derivations/kv_tier.md"
    try:
        installed = distribution(pin["distribution"])
    except PackageNotFoundError as error:
        raise ReplayProvenanceError(f'{pin["distribution"]} is required; {install_hint}') from error
    installed_name = installed.metadata.get("Name", "").lower()
    if installed_name != pin["distribution"]:
        raise ReplayProvenanceError(f"mismatched installed simulator distribution; {install_hint}")
    if installed.version != pin["version"]:
        raise ReplayProvenanceError(f'expected {pin["distribution"]}=={pin["version"]}, '
                                    f'found {installed.version}; {install_hint}')
    try:
        origin = json.loads(installed.read_text("direct_url.json") or "{}")
        archive = origin.get("archive_info", {})
        source_hash = archive.get("hashes", {}).get("sha256")
        legacy_hash = archive.get("hash", "")
        if source_hash is None and legacy_hash.startswith("sha256="):
            source_hash = legacy_hash.split("=", 1)[1]
    except (AttributeError, OSError, ValueError) as error:
        raise ReplayProvenanceError(f"invalid simulator installation metadata; {install_hint}") from error
    if source_hash != pin["sdist_sha256"]:
        raise ReplayProvenanceError(f"missing or mismatched simulator source hash; {install_hint}")

    try:
        import cachesim
        from cachesim import backend, cache
    except ImportError as error:
        raise ReplayProvenanceError(f"cannot load the cache simulator; {install_hint}") from error

    records = {item.locate().resolve(): item.hash for item in installed.files or ()}
    hashes = {}
    for name, module in (("package", cachesim), ("cache", cache), ("backend", backend)):
        path = Path(module.__file__).resolve()
        record = records.get(path)
        digest = sha256(path.read_bytes())
        wheel_hash = urlsafe_b64encode(digest.digest()).decode("ascii").rstrip("=")
        if record is None or record.mode != "sha256" or record.value != wheel_hash:
            raise ReplayProvenanceError(f"loaded simulator {name} differs from the installed build; {install_hint}")
        hashes[name] = digest.hexdigest()
    return {"distribution": installed_name, "version": installed.version,
            "sdist_sha256": source_hash, "installed_sha256": hashes, "python": sys.version.split()[0],
            "python_abi": sysconfig.get_config_var("SOABI"),
            "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


def _bind_replay_output(data, provenance, command):
    """Bind the payload and observed build before writing the result."""
    data["replay_provenance"] = {**provenance, "command": command}
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    data["replay_provenance"]["record_sha256"] = sha256(canonical.encode("ascii")).hexdigest()
    return data


def _bases(sizes, line, gap_lines=0):
    """Disjoint line-aligned allocations in declared order, ``gap_lines`` empty lines apart."""
    bases, cursor = {}, 0
    for name, size in sizes.items():
        bases[name] = cursor
        cursor += (ceil(size / line) + gap_lines) * line
    return bases, cursor


def _class(tensor):
    return "index" if tensor.endswith(".index_k") else "other" if tensor == "other" else "kv"


def replay(geometry, model, context, capacity, *, line=LINE_BYTES, ways=WAYS, seed=SEED, other_bytes=0,
           measured=MEASURED_STEPS, warmup=None, gap_lines=0):
    """Exact LRU line counts of the measured decode steps, per class and direction.

    The cache first sees the prefill writing every cached position, then
    ``warmup`` decode steps, then ``measured`` steps that are counted. With
    ``other_bytes`` a fixed allocation of that size (the per-token recurrent state)
    is read and rewritten before each step.
    """
    from cachesim import Cache, CacheSimulator, MainMemory

    step_bytes = sum(r for r, _ in span_bytes(_one_step(geometry, model, context, seed)).values())
    if warmup is None:
        warmup = min(MAX_WARMUP_STEPS, ceil(capacity / step_bytes) + 1)
    rng = np.random.default_rng(seed)
    programs, positions = decode_stream(geometry, model, context, warmup + measured, rng)
    sizes = extents(geometry, positions)
    if other_bytes:
        sizes["other"] = other_bytes
    bases, _ = _bases(sizes, line, gap_lines)
    sets = capacity // (line * ways)
    if sets < 1 or capacity % (line * ways):
        raise ValueError("kv_tier: capacity must hold whole sets")
    memory = MainMemory()
    cache = Cache("tier", sets, ways, line, "LRU")
    memory.load_to(cache)
    memory.store_from(cache)
    sim = CacheSimulator(cache, memory)
    # Prefill writes every cached position of every layer once, layer by layer.
    prefill = context - warmup - measured
    for layer in range(geometry.layers):
        k, v, index = tensor_names(layer)
        for tensor in (k, v):
            for head in range(geometry.kv_heads):
                start = bases[tensor] + head * positions * geometry.row_bytes
                sim.store(start, length=prefill * geometry.row_bytes)
        groups = prefill // geometry.compress_ratio
        if groups:
            sim.store(bases[index], length=groups * geometry.group_key_bytes)
    counts = {}
    for step, program in enumerate(programs):
        counted = step >= warmup
        if other_bytes:
            for write in (False, True):
                before = cache.stats()["MISS_count"]
                (sim.store if write else sim.load)(bases["other"], length=other_bytes)
                if counted:
                    _add(counts, "other", write, ceil(other_bytes / line), cache.stats()["MISS_count"] - before)
        for tensor, offset, size, write in expand(program):
            address = bases[tensor] + offset
            before = cache.stats()["MISS_count"]
            (sim.store if write else sim.load)(address, length=size)
            if counted:
                lines = (address + size - 1) // line - address // line + 1
                _add(counts, _class(tensor), write, lines, cache.stats()["MISS_count"] - before)
    before = cache.stats()["EVICT_count"]
    return {"warmup_steps": warmup, "measured_steps": measured, "line_bytes": line, "ways": ways, "sets": sets,
            "capacity_bytes": capacity, "other_bytes": other_bytes, "counts": counts,
            "dirty_evictions": before}


def _add(counts, cls, write, requests, misses):
    row = counts.setdefault(f"{cls}.{'write' if write else 'read'}", {"requests": 0, "misses": 0})
    row["requests"] += requests
    row["misses"] += misses


def _one_step(geometry, model, context, seed):
    programs, _ = decode_stream(geometry, model, context, 1, np.random.default_rng(seed))
    return programs[0]


# ---------------------------------------------------------------------------------------------- pricing

def fetch_workload(geometry, program, positions, context, keep):
    """Op-table workload of one step's reads of the tensors ``keep`` selects, as ordered spans."""
    sizes = {name: size for name, size in extents(geometry, positions).items() if keep(name)}
    ops = []
    for layer in range(geometry.layers):
        names = [name for name in tensor_names(layer) if name in sizes]
        spans, totals = [], {}
        for tensor, offset, size, write in expand(program):
            if write or tensor not in names:
                continue
            spans.append({"tensor": tensor, "offset_bytes": offset, "size_bytes": size, "direction": "read"})
            totals[tensor] = totals.get(tensor, 0) + size
        if spans:
            ops.append({"name": f"sparse{layer}.fetch", "kind": "gather", "phase": "decode", "compute_fmt": "bf16",
                        "flops": 0, "gather_rows": sum(totals.values()) / geometry.row_bytes,
                        "gather_row_bytes": geometry.row_bytes,
                        "accesses": [{"tensor": t, "read_bytes": b} for t, b in totals.items()],
                        "ordered_spans": spans})
    fmt = {2: "bf16", 1: "int8"}[geometry.kv_bytes]
    return {"name": "sparse attention fetch", "phase": "decode", "batch": 1, "seq_len": context,
            "tokens_per_step": 1,
            "meta": {"precision": {"weights": fmt, "activations": fmt, "kv_cache": fmt, "compute": fmt}},
            "tensors": [{"name": n, "cls": "kv_cache", "fmt": fmt, "bytes": b} for n, b in sizes.items()],
            "ops": ops}


def design(workload, sram_bytes):
    """Run ``noblewoods design`` with the sparse tensors on HBM (``sram_bytes`` None) or on-die SRAM."""
    tiers = (f"[{{name: {SRAM_TIER}, auto_classes: []}}]" if sram_bytes is None else
             f"[{{name: {SRAM_TIER}, size: {sram_bytes}B, auto_classes: [kv_cache]}}]")
    with tempfile.TemporaryDirectory(prefix="kv-tier-") as folder:
        folder = Path(folder)
        (folder / "w.json").write_text(json.dumps(workload))
        (folder / "c.yaml").write_text(f"hardware:\n  extends: {HARDWARE}\n  tiers: {tiers}\n"
                                       f"workload:\n  model: w.json\n")
        run = subprocess.run([sys.executable, "-m", "noblewoods.cli", "design", str(folder / "c.yaml"),
                              "--json-out", str(folder / "o.json")], capture_output=True, text=True, cwd=REPO)
        if run.returncode:
            return {"feasible": False, "error": (run.stderr or run.stdout).strip().splitlines()[-1]}
        out = json.loads((folder / "o.json").read_text())
    res, mem = out["results"], out["hardware"]["memory"]
    tier = mem[HBM_TIER if sram_bytes is None else SRAM_TIER]
    dynamic = {k: v for k, v in res["energy_by_component"].items() if not k.startswith(("static", "clock:"))}
    return {"feasible": True, "dynamic_j": sum(dynamic.values()), "dynamic_by_component_j": dynamic,
            "step_time_s": res["step_time_s"], "time_by_component_s": res["time_by_component"],
            "tier_stream_bytes_per_s": tier["bandwidth"]["device_stream_bytes_per_s"] * tier.get("instances", 1)
            if sram_bytes is None else tier["bandwidth"]["device_stream_bytes_per_s"],
            "tier_area_mm2": tier["area_mm2"], "tier_source": tier["source"],
            "die_area_mm2": out["hardware"]["dies"][0]["area_mm2"], "local_sram_area_mm2": mem["local"]["area_mm2"],
            "binding": max(res["time_by_component"], key=res["time_by_component"].get, default=None)}


MODEL_PARALLELISM = "{tp: 2, ep: 2}"   # the smallest split of the preset's ranks that holds the model


def model_token_period(context):
    """Decode step time of the whole model at batch 1 on the same fabric (``noblewoods design``)."""
    with tempfile.TemporaryDirectory(prefix="kv-tier-model-") as folder:
        folder = Path(folder)
        (folder / "model.config.json").write_text(MODEL_CONFIG.read_text())
        (folder / "c.yaml").write_text(f"hardware:\n  extends: {HARDWARE}\nworkload:\n  model: ./model.config.json\n"
                                       f"  phase: decode\n  batch: 1\n  context: {context}\n"
                                       f"  parallelism: {MODEL_PARALLELISM}\n")
        run = subprocess.run([sys.executable, "-m", "noblewoods.cli", "design", str(folder / "c.yaml"), "--offline",
                              "--json-out", str(folder / "o.json")], capture_output=True, text=True, cwd=REPO)
        if run.returncode:
            raise RuntimeError(f"kv_tier: model decode at {context} did not evaluate: {run.stderr.strip()[-300:]}")
        res = json.loads((folder / "o.json").read_text())["results"]
    return {"step_time_s": res["step_time_s"], "chips": res["chips"], "parallelism": MODEL_PARALLELISM,
            "binding": max(res["time_by_component"], key=res["time_by_component"].get, default=None)}


def sram_size(nbytes):
    """Smallest whole-MiB SRAM tier holding ``nbytes``."""
    return max(1, ceil(nbytes / 2**20)) * 2**20


def sram_leakage_w(capacity):
    """Idle leakage of the tier's OpenRAM macros (the 512 x 64 b macro the fabric's SRAM tier uses)."""
    from noblewoods.backends import openram

    macro = openram.macro(TECH, 512, 64, 1, "1rw")
    return capacity / macro["capacity_bytes"] * macro["leakage_w"], macro


def cache_arrays(capacity, backing_bytes, line=LINE_BYTES, ways=WAYS):
    """OpenRAM data, tag and LRU-state arrays of the cache, control logic excluded."""
    from noblewoods.cache_tier import CacheGeometry, characterize

    tiny = 1e-30   # characterize requires a positive control budget; its contribution is removed below
    # Banks of CACHE_BANK_SETS sets each: the 512-word macro depth of the fabric's SRAM tier.
    banks = max(1, capacity // (line * ways) // CACHE_BANK_SETS)
    config = CacheGeometry(line, ways, banks, 1, "lru", "write_back", True, "non_inclusive", HBM_TIER)
    raw = {"clock_ghz": CACHE_CLOCK_GHZ, "address_bits": ceil(log2(backing_bytes)), "data_word_bits": 64,
           "tag_word_bits": 64, "control": {"area_mm2": tiny, "leakage_w": tiny, "energy_pj_per_request": tiny,
                                            "latency_ns": tiny, "source": "excluded: no characterized source"}}
    arrays = characterize(config, capacity, raw, TECH, "kv_tier.cache")
    detail = arrays["cache_array"]
    return {"lookup_pj": detail["lookup_pj"] - tiny, "read_pj_per_bit": arrays["energy_pj_per_bit"],
            "write_pj_per_bit": arrays["write_energy_pj_per_bit"], "leakage_w": arrays["leakage_w"] - tiny,
            "area_mm2": arrays["area_mm2"] - tiny, "bandwidth_bytes_per_s": arrays["bandwidth_bytes_per_s"],
            "capture_pj": detail["line_buffers"]["energy_pj_per_capture"]}


def cache_cost(counts, arrays, hbm_pj_per_byte, line, steps):
    """Per-token dynamic energy (J) and HBM bytes of the LRU arm from its line counts."""
    requests = sum(row["requests"] for key, row in counts.items() if not key.startswith("other"))
    misses = sum(row["misses"] for key, row in counts.items() if not key.startswith("other"))
    hits = requests - misses
    bits = line * 8
    energy_pj = (requests * arrays["lookup_pj"] + hits * bits * arrays["read_pj_per_bit"]
                 + misses * (line * hbm_pj_per_byte + bits * arrays["write_pj_per_bit"]
                             + bits * arrays["read_pj_per_bit"] + 2 * arrays["capture_pj"]))
    return {"requests": requests / steps, "hits": hits / steps, "misses": misses / steps,
            "hit_rate": hits / requests if requests else 0.0, "dynamic_j": energy_pj * 1e-12 / steps,
            "hbm_bytes": misses * line / steps}


# ---------------------------------------------------------------------------------------------- measure

def recorded_selections(path=TRACE_PATH):
    """The recorded real-text selections and their shuffled-token control, when the trace is present."""
    try:
        payload = Path(path).read_bytes()
    except FileNotFoundError:
        return (), None
    with np.load(BytesIO(payload)) as trace:
        meta = json.loads(str(trace["meta"]))
        # The archive hash identifies the exact consumed bytes without publishing its local model directory.
        meta.pop("model_dir", None)
        meta["trace_sha256"] = sha256(payload).hexdigest()
        models = []
        for stream, label in (("text", "recorded text"), ("shuffled", "recorded shuffled control")):
            windows = {int(key.split("_")[1]): trace[key] for key in trace.files if key.startswith(stream + "_")}
            if windows:
                models.append(RecordedSelection(label, windows))
    return tuple(models), meta


def measure(contexts=CONTEXTS, cache_mib=CACHE_MIB, selection=None):
    provenance = _replay_provenance()
    geometry, model = model_geometry()
    recorded, trace_meta = recorded_selections()
    selection = selection if selection is not None else SELECTION + recorded
    if recorded:
        contexts = tuple(c for c in contexts if all(c in m.windows for m in recorded))
    state = recurrent_state_bytes(model)
    rows = []
    for context in contexts:
        program = _one_step(geometry, selection[0], context, SEED)
        positions = ceil(context / geometry.compress_ratio) * geometry.compress_ratio
        reads = {t: r for t, (r, _) in span_bytes(program).items()}
        index_bytes = sum(r for t, r in reads.items() if t.endswith(".index_k"))
        kv_bytes = sum(r for t, r in reads.items() if not t.endswith(".index_k"))
        footprint = geometry.footprint_bytes(positions)
        index_footprint = geometry.layers * ceil(positions / geometry.compress_ratio) * geometry.group_key_bytes
        priced, hbm_pj_per_byte = {}, {}
        for sel in selection:
            # Each selection model is priced on its own stream: DRAM row locality differs between them.
            stream = _one_step(geometry, sel, context, SEED)
            arms = priced[sel.label] = {}
            for name, keep, sram in (
                ("hbm", lambda t: True, None),
                ("hbm_kv_only", lambda t: not t.endswith(".index_k"), None),
                ("sram_index", lambda t: t.endswith(".index_k"), sram_size(index_footprint)),
                ("sram_all", lambda t: True, sram_size(footprint)),
            ):
                arms[name] = design(fetch_workload(geometry, stream, positions, context, keep), sram)
                arms[name]["sram_bytes"] = sram
            hbm_pj_per_byte[sel.label] = arms["hbm"]["dynamic_j"] / (index_bytes + kv_bytes) * 1e12
        index_leak, _ = sram_leakage_w(sram_size(index_footprint))
        caches = []
        for mib in cache_mib:
            capacity = mib * 2**20
            arrays = cache_arrays(capacity, 48 * 2**30)
            for sel in selection:
                for other in (0, state):
                    placements = []
                    for fraction in PLACEMENT_FRACTIONS:
                        gap = round(fraction * capacity // (LINE_BYTES * WAYS))
                        counted = replay(geometry, sel, context, capacity, other_bytes=other, gap_lines=gap)
                        cost = cache_cost(counted["counts"], arrays, hbm_pj_per_byte[sel.label], LINE_BYTES,
                                          MEASURED_STEPS)
                        placements.append({"gap_lines": gap, "replay": counted, **cost})
                    caches.append({"capacity_mib": mib, "selection": sel.label, "local_fraction": sel.local_fraction,
                                   "shared_with_state": bool(other), "arrays": arrays, "placements": placements})
            print(f"context {context}: cache {mib} MiB done", file=sys.stderr)
        rows.append({"context": context, "model_token": model_token_period(context),
                     "index_read_bytes": index_bytes, "kv_read_bytes": kv_bytes,
                     "footprint_bytes": footprint, "index_footprint_bytes": index_footprint,
                     "hbm_pj_per_byte": hbm_pj_per_byte, "priced": priced,
                     "pinned_index_leakage_w": index_leak, "caches": caches})
    data = {"model_config": str(MODEL_CONFIG.relative_to(REPO)), "reference": REFERENCE,
            "geometry": asdict(geometry), "recurrent_state_bytes": state, "hardware": HARDWARE,
            "line_bytes": LINE_BYTES, "ways": WAYS, "measured_steps": MEASURED_STEPS, "seed": SEED,
            "selection_models": [{"label": s.label, "local_fraction": s.local_fraction} for s in selection],
            "trace": trace_meta, "rows": rows}
    return _bind_replay_output(data, provenance, "measure")


# ---------------------------------------------------------------------------------------------- report

def options(row, selection_label, placement="worst"):
    """Per-token dynamic energy, service time and standing leakage of every tier option.

    A cache arm takes its ``worst`` or ``best`` allocation placement (by dynamic energy) and carries the
    hit-rate range over all placements.
    """
    p = row["priced"][selection_label]
    total = row["index_read_bytes"] + row["kv_read_bytes"]
    hbm_rate = p["hbm"]["tier_stream_bytes_per_s"]
    out = [{"option": "hbm", "feasible": True, "dynamic_j": p["hbm"]["dynamic_j"], "time_s": total / hbm_rate,
            "leakage_w": 0.0, "area_mm2": 0.0}]
    pin = p["sram_index"]
    if pin["feasible"]:
        out.append({"option": "pinned index", "feasible": True,
                    "dynamic_j": pin["dynamic_j"] + p["hbm_kv_only"]["dynamic_j"],
                    "time_s": row["index_read_bytes"] / pin["tier_stream_bytes_per_s"] + row["kv_read_bytes"] / hbm_rate,
                    "leakage_w": row["pinned_index_leakage_w"], "area_mm2": pin["tier_area_mm2"]})
    else:
        out.append({"option": "pinned index", "feasible": False, "reason": pin["error"]})
    for cache in row["caches"]:
        if cache["selection"] != selection_label:
            continue
        arrays = cache["arrays"]
        ranked = sorted(cache["placements"], key=lambda item: item["dynamic_j"])
        chosen = ranked[-1] if placement == "worst" else ranked[0]
        hit_range = (min(item["hit_rate"] for item in ranked), max(item["hit_rate"] for item in ranked))
        cache = {**cache, **chosen}
        hit_bytes = cache["hits"] * LINE_BYTES
        name = f"lru {cache['capacity_mib']} MiB" + (" + state" if cache["shared_with_state"] else "")
        room = p["hbm"]["die_area_mm2"] - p["hbm"]["local_sram_area_mm2"]
        if arrays["area_mm2"] > room:
            out.append({"option": name, "feasible": False, "hit_rate": cache["hit_rate"], "hit_range": hit_range,
                        "reason": f"cache arrays {arrays['area_mm2']:.1f} mm² exceed the {room:.1f} mm² the die leaves "
                                  f"beside its local SRAM"})
            continue
        out.append({"option": name, "feasible": True, "dynamic_j": cache["dynamic_j"], "hit_rate": cache["hit_rate"],
                    "hit_range": hit_range, "dynamic_range_j": (ranked[0]["dynamic_j"], ranked[-1]["dynamic_j"]),
                    "time_s": max(cache["hbm_bytes"] / hbm_rate, (hit_bytes + cache["hbm_bytes"]) / arrays["bandwidth_bytes_per_s"]),
                    "leakage_w": arrays["leakage_w"], "area_mm2": arrays["area_mm2"]})
    whole = p["sram_all"]
    out.append({"option": "on-die", "feasible": whole["feasible"], "reason": whole.get("error"),
                **({"dynamic_j": whole["dynamic_j"], "time_s": total / whole["tier_stream_bytes_per_s"],
                    "leakage_w": sram_leakage_w(whole["sram_bytes"])[0], "area_mm2": whole["tier_area_mm2"]}
                   if whole["feasible"] else {})})
    period = row["model_token"]["step_time_s"]
    for option in out:
        if option["feasible"]:
            option["total_j"] = option["dynamic_j"] + option["leakage_w"] * period
        if option["feasible"] and option["option"] != "hbm":
            saved = out[0]["dynamic_j"] - option["dynamic_j"]
            option["break_even_token_s"] = saved / option["leakage_w"] if option["leakage_w"] and saved > 0 else 0.0
    return out


def flips(data, selection_label, measure="dynamic_j", placement="worst"):
    """First context at which each option stops beating ``hbm`` on ``measure`` (None: beats it throughout)."""
    names, table = [], {}
    for row in data["rows"]:
        rows = options(row, selection_label, placement)
        for option in rows[1:]:
            if option["option"] not in names:
                names.append(option["option"])
            wins = option["feasible"] and option[measure] < rows[0][measure]
            if option["option"] not in table and not wins:
                table[option["option"]] = (row["context"], "infeasible" if not option["feasible"] else "costlier")
    return {name: table.get(name) for name in names}


def _basis(selection):
    if selection["local_fraction"] is None:
        return "recorded from the reference indexer"
    return f"assumed, local_fraction {selection['local_fraction']:g}"


def _hit(option):
    if "hit_range" not in option:
        return ""
    low, high = option["hit_range"]
    return f"{low:.2f}" if abs(high - low) < 0.005 else f"{low:.2f}-{high:.2f}"


def _energy(option):
    if "dynamic_range_j" not in option:
        return f"{option['dynamic_j'] * 1e6:.1f}"
    low, high = option["dynamic_range_j"]
    return f"{high * 1e6:.1f}" if high - low < 0.05e-6 else f"{high * 1e6:.1f} ({low * 1e6:.1f})"


def report(data):
    lines = []
    g = data["geometry"]
    lines.append(f"Sparse attention fetch per token, {g['layers']} layers, batch 1, {data['hardware']} "
                 f"(dynamic energy, service time, standing leakage)")
    for selection in data["selection_models"]:
        label = selection["label"]
        lines.append(f"\nSelection model: {label} ({_basis(selection)})")
        lines.append(f"{'context':>8} {'option':<20} {'hit':>9} {'uJ/token':>16} {'us/token':>9} "
                     f"{'leak W':>8} {'area mm2':>9} {'break-even token':>17} {'model token':>12} {'total mJ':>9}")
        for row in data["rows"]:
            for option in options(row, label):
                if not option["feasible"]:
                    lines.append(f"{row['context']:>8} {option['option']:<20} {_hit(option):>9} infeasible: "
                                 f"{option['reason']}")
                    continue
                even = option.get("break_even_token_s")
                even = "" if even is None else ("never" if even == 0 else f"{even * 1e3:.3g} ms")
                lines.append(f"{row['context']:>8} {option['option']:<20} {_hit(option):>9} {_energy(option):>16} "
                             f"{option['time_s'] * 1e6:>9.1f} {option['leakage_w']:>8.3f} {option['area_mm2']:>9.1f} "
                             f"{even:>17} {row['model_token']['step_time_s'] * 1e3:>9.1f} ms {option['total_j'] * 1e3:>9.3f}")
        for measure, title in (("dynamic_j", "dynamic energy"), ("total_j", "energy at the model's token period")):
            lines.append(f"Flip (first context where the option no longer saves {title} over hbm; "
                         f"worst | best cache placement):")
            worst, best = flips(data, label, measure, "worst"), flips(data, label, measure, "best")
            for name in worst:
                cells = ["saves at every context" if flip is None else f"from {flip[0]} ({flip[1]})"
                         for flip in (worst[name], best[name])]
                lines.append(f"  {name:<20} " + (cells[0] if cells[0] == cells[1] else " | ".join(cells)))
    return "\n".join(lines)


def derived(data):
    """Closed-form quantities of the token's reads from the config geometry."""
    g = SparseKVGeometry(**data["geometry"])
    index_per_position = g.layers * g.group_key_bytes / g.compress_ratio
    kv_budget = g.layers * g.budget_tokens * g.token_bytes
    resident_per_position = g.layers * (g.token_bytes + g.group_key_bytes / g.compress_ratio)
    return {"index_bytes_per_context_token": index_per_position, "kv_bytes_at_budget": kv_budget,
            "scan_equals_fetch_context": kv_budget / index_per_position,
            "resident_bytes_per_context_token": resident_per_position,
            "recurrent_state_bytes": data["recurrent_state_bytes"]}


def markdown(data):
    """The generated block of docs/derivations/kv_tier.md: derived quantities, tables and flips."""
    d = derived(data)
    g = data["geometry"]
    out = [BEGIN, "",
           f"Geometry from `{data['model_config']}`: {g['layers']} sparse layers, {g['kv_heads']} KV heads of "
           f"{g['head_dim']}, compressed keys of {g['index_kv_heads']} x {g['index_head_dim']}, "
           f"$r = {g['compress_ratio']}$, $K = {g['budget_tokens']}$ tokens, {g['kv_bytes']} B elements.", "",
           "| quantity | value |", "|---|---|",
           f"| compressed-key scan per context token, all layers | {d['index_bytes_per_context_token']:g} B |",
           f"| selected K/V at the budget, all layers | {d['kv_bytes_at_budget'] / 2**20:g} MiB |",
           f"| context where the scan equals the fetch, $S_\\times$ | {d['scan_equals_fetch_context']:g} tokens |",
           f"| resident K/V and compressed keys per context token | {d['resident_bytes_per_context_token']:g} B |",
           f"| recurrent state read and rewritten per token | {d['recurrent_state_bytes'] / 2**20:g} MiB |", "",
           f"Model token period (`noblewoods design`, whole model, batch 1, `{data['hardware']}`, "
           f"`parallelism: {data['rows'][0]['model_token']['parallelism']}`):", "",
           "| context | step time | binding |", "|---:|---:|---|"]
    out += [f"| {row['context']} | {row['model_token']['step_time_s'] * 1e3:.1f} ms | {row['model_token']['binding']} |"
            for row in data["rows"]]
    out += [""]
    for selection in data["selection_models"]:
        label = selection["label"]
        out += [f"**Selection model: {label}** ({_basis(selection)})", "",
                "| context | option | hit rate | dynamic µJ/token, worst (best) placement | service µs/token | leakage W | area mm² | "
                "break-even token period | energy at model token, mJ |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in data["rows"]:
            for option in options(row, label):
                if not option["feasible"]:
                    out.append(f"| {row['context']} | {option['option']} | {_hit(option)} | infeasible: "
                               f"{option['reason'].replace('noblewoods design: error: ', '')} | | | | | |")
                    continue
                even = option.get("break_even_token_s")
                even = "" if even is None else ("never" if even == 0 else f"{even * 1e3:.3g} ms")
                out.append(f"| {row['context']} | {option['option']} | {_hit(option)} | {_energy(option)} | "
                           f"{option['time_s'] * 1e6:.1f} | {option['leakage_w']:.3f} | {option['area_mm2']:.1f} | "
                           f"{even} | {option['total_j'] * 1e3:.3f} |")
        out += ["", "Flip points: first context at which the option stops saving energy over `hbm` "
                "(cache arms at their worst and best allocation placement).", "",
                "| option | dynamic, worst | dynamic, best | at model token period, worst | at model token period, best |",
                "|---|---|---|---|---|"]
        table = [flips(data, label, measure, end) for measure in ("dynamic_j", "total_j") for end in ("worst", "best")]

        def cell(flip):
            return "never in range" if flip is None else f"from {flip[0]} ({flip[1]})"
        for name in table[0]:
            out.append(f"| `{name}` | " + " | ".join(cell(column[name]) for column in table) + " |")
        out.append("")
    out += ["Takeaways computed from these tables:", ""] + [f"- {line}" for line in takeaways(data)] + [""]
    out += ["![Bytes read per token and dynamic energy per token by tier option](../figures/fig_kv_tier.svg)", "", END]
    return "\n".join(out)


def takeaways(data):
    """One-line conclusions computed from the measurement."""
    lines = []
    periods = [row["model_token"]["step_time_s"] for row in data["rows"]]
    for selection in data["selection_models"][:1]:
        label = selection["label"]
        evens = [o["break_even_token_s"] for row in data["rows"] for o in options(row, label)
                 if o["feasible"] and o.get("break_even_token_s")]
        if evens:
            lines.append(f"Every on-die option that saves dynamic energy breaks even only below a token period of "
                         f"{min(evens) * 1e3:.2g} to {max(evens) * 1e3:.2g} ms; the model's own token period on this "
                         f"fabric is {min(periods) * 1e3:.0f} to {max(periods) * 1e3:.0f} ms, so leakage decides.")
    pinned = [(row["context"], o) for row in data["rows"] for o in options(row, data["selection_models"][0]["label"])
              if o["option"] == "pinned index"]
    fits = [c for c, o in pinned if o["feasible"]]
    if fits:
        saving = [1 - o["dynamic_j"] / options(row, data["selection_models"][0]["label"])[0]["dynamic_j"]
                  for row in data["rows"] for o in options(row, data["selection_models"][0]["label"])
                  if o["option"] == "pinned index" and o["feasible"]]
        beyond = [c for c, o in pinned if not o["feasible"]]
        lines.append(f"Pinning the compressed keys saves {min(saving):.0%} to {max(saving):.0%} of the dynamic energy "
                     f"from {min(fits)} to {max(fits)} tokens"
                     + (f"; from {min(beyond)} tokens they no longer fit the die." if beyond else "."))
    for selection in data["selection_models"]:
        caches = {}
        for row in data["rows"]:
            for o in options(row, selection["label"]):
                if o["option"].startswith("lru") and o["feasible"]:
                    caches.setdefault(o["option"], []).append((row["context"], *o["hit_range"]))
        for name, points in caches.items():
            every = [c for c, low, high in points if low >= 0.9]
            some = [c for c, low, high in points if high >= 0.9]
            if not some:
                text = f"never reaches a hit rate of 0.9 (at most {max(high for _, _, high in points):.2f})"
            else:
                text = (f"reaches a hit rate of 0.9 at {', '.join(map(str, some))} tokens for some placement"
                        + (f" and at {', '.join(map(str, every))} for every placement" if every else
                           ", never for every placement"))
            lines.append(f"Under the {selection['label']} assumption `{name}` {text}.")
    return lines


def write_doc(data, path=DOC):
    text = path.read_text()
    start, stop = text.index(BEGIN), text.index(END) + len(END)
    path.write_text(text[:start] + markdown(data) + text[stop:])


SVG_METADATA = {"Date": None, "Creator": None, "Title": "Sparse-attention KV tier",
                "Description": "Bytes a Qwen4 decode token reads in its sparse attention layers, and the dynamic "
                               "energy per token of each KV tier option, by context length."}


def figure(data, path=FIGURE):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "kv_tier"   # stable element ids: the same data gives the same file
    import matplotlib.pyplot as plt

    contexts = [row["context"] for row in data["rows"]]
    fig, axes = plt.subplots(1, 1 + len(data["selection_models"]), figsize=(14, 4.2))
    axis = axes[0]
    axis.plot(contexts, [row["index_read_bytes"] / 2**20 for row in data["rows"]], marker="o", label="compressed-key scan")
    axis.plot(contexts, [row["kv_read_bytes"] / 2**20 for row in data["rows"]], marker="o", label="selected K/V fetch")
    axis.axvline(derived(data)["scan_equals_fetch_context"], color="grey", linestyle=":", linewidth=1)
    axis.set_title("The scan overtakes the fetch at long context", fontsize=10)
    axis.set_ylabel("MiB read per token")
    axis.legend(fontsize=8)
    for axis, selection in zip(axes[1:], data["selection_models"]):
        series = {}
        for row in data["rows"]:
            for option in options(row, selection["label"]):
                if option["feasible"]:
                    series.setdefault(option["option"], []).append((row["context"], option["dynamic_j"] * 1e3))
        for name, points in series.items():
            xs, ys = zip(*points)
            axis.plot(xs, ys, marker="o", label=name, linewidth=2.5 if name == "hbm" else 1.2,
                      color="black" if name == "hbm" else None)
        axis.set_yscale("log")
        basis = "recorded" if selection["local_fraction"] is None else "assumed"
        axis.set_title(f"Dynamic energy, {selection['label']} ({basis})", fontsize=9)
        axis.set_ylabel("mJ per token")
        axis.legend(fontsize=7)
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xlabel("context (tokens)")
        axis.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    for suffix in (".svg", ".png"):
        fig.savefig(str(path) + suffix, dpi=150, metadata=SVG_METADATA if suffix == ".svg" else None)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- HayStack cases

def haystack_cases():
    """Small streams of the same generator with their exact replay counts (fully associative)."""
    from noblewoods.cache_stream import compile_program

    provenance = _replay_provenance()
    small = SparseKVGeometry(layers=2, kv_heads=2, head_dim=16, kv_bytes=2, index_kv_heads=1, index_head_dim=16,
                             index_bytes=2, compress_ratio=4, budget_tokens=16)
    cases = []
    for context, sel, capacity in ((64, SelectionModel(0.0), 2048), (64, SelectionModel(1.0), 2048),
                                   (128, SelectionModel(0.0), 4096), (128, SelectionModel(1.0), 1024)):
        programs, positions = decode_stream(small, sel, context, 3, np.random.default_rng(SEED))
        sizes = extents(small, positions)
        warm = tuple(node for program in programs[:-1] for node in program)
        compile_program(programs[-1], sizes, 64, warmup=warm)   # the stream must lower to a SCoP
        counted = _replay_flat(programs, sizes, capacity, 64)
        cases.append({"context": context, "selection": sel.label, "capacity_bytes": capacity, "line_bytes": 64,
                      "program": [_node(n) for n in programs[-1]], "warmup": [_node(n) for n in warm],
                      "extents": sizes, "replay_misses": counted})
    return _bind_replay_output({"geometry": asdict(small), "cases": cases}, provenance, "haystack-request")


def _replay_flat(programs, sizes, capacity, line):
    """Fully associative exact LRU over the given programs, misses of the last program by class."""
    from cachesim import Cache, CacheSimulator, MainMemory

    bases, _ = _bases(sizes, line)
    memory, cache = MainMemory(), Cache("tier", 1, capacity // line, line, "LRU")
    memory.load_to(cache)
    memory.store_from(cache)
    sim = CacheSimulator(cache, memory)
    misses = {}
    for step, program in enumerate(programs):
        for tensor, offset, size, write in expand(program):
            before = cache.stats()["MISS_count"]
            (sim.store if write else sim.load)(bases[tensor] + offset, length=size)
            if step == len(programs) - 1:
                key = _class(tensor)
                misses[key] = misses.get(key, 0) + cache.stats()["MISS_count"] - before
    return misses


def _program(nodes):
    from noblewoods.cache_stream import Affine, Repeat, Scan

    return tuple(Repeat(n["repeat"], _program(n["body"])) if "repeat" in n else
                 Scan(n["tensor"], Affine(n["constant"], tuple(n["coefficients"])), n["bytes"], write=n["write"])
                 for n in nodes)


def haystack_check(cases, budget_s=600.0):
    """Symbolic HayStack counts of each case next to its exact replay; every class must agree."""
    from noblewoods import cache_stream

    cache_stream.QUERY_BUDGET_SECONDS = budget_s   # offline cross-check, not a design query
    rows, agree = [], True
    for case in cases["cases"]:
        demands = cache_stream.count_affine(_program(case["program"]), case["extents"],
                                            capacity=case["capacity_bytes"], line_bytes=case["line_bytes"],
                                            warmup=_program(case["warmup"]))
        if not demands:
            raise SystemExit("haystack-check: set NOBLEWOODS_HAYSTACK to the pinned HayStack executable")
        symbolic = {}
        for demand in demands:
            key = _class(demand.tensor)
            symbolic[key] = symbolic.get(key, 0) + demand.compulsory + demand.capacity
        same = symbolic == case["replay_misses"]
        agree &= same
        rows.append({"context": case["context"], "selection": case["selection"], "capacity_bytes": case["capacity_bytes"],
                     "haystack_misses": symbolic, "replay_misses": case["replay_misses"], "agree": same})
    return {"agree": agree, "cases": rows}


def _node(node):
    from noblewoods.cache_stream import Repeat

    if isinstance(node, Repeat):
        return {"repeat": node.count, "body": [_node(n) for n in node.body]}
    return {"tensor": node.tensor, "constant": node.start.constant, "coefficients": list(node.start.coefficients),
            "bytes": node.nbytes, "write": node.write}


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m noblewoods.derivations.kv_tier")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("measure", help="replay and price the stream; writes data/derivations/kv_tier.json")
    sub.add_parser("report", help="print the tables, draw docs/figures/fig_kv_tier.{svg,png} and rewrite the "
                                  "generated block of docs/derivations/kv_tier.md")
    sub.add_parser("haystack-request", help="write the HayStack cross-check cases")
    sub.add_parser("haystack-check", help="count the cases with NOBLEWOODS_HAYSTACK and compare with the replay")
    args = parser.parse_args(argv)
    if args.command in {"measure", "haystack-request"}:
        path, generate = (JSON_PATH, measure) if args.command == "measure" else (HAYSTACK_PATH, haystack_cases)
        try:
            data = generate()
            with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as folder:
                pending = Path(folder) / path.name
                pending.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
                pending.replace(path)
        except (ReplayProvenanceError, OSError) as error:
            parser.exit(1, f"kv_tier: {error}\n")
    elif args.command == "haystack-check":
        result = haystack_check(json.loads(HAYSTACK_PATH.read_text()))
        print(json.dumps(result, indent=1))
        raise SystemExit(0 if result["agree"] else 1)
    else:
        data = json.loads(JSON_PATH.read_text())
        print(report(data))
        figure(data)
        write_doc(data)


if __name__ == "__main__":
    main()

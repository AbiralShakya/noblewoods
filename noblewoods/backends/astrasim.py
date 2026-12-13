"""Collective backend: ASTRA-sim 2.0 (analytical network) and alpha-beta models.

Slot: ``collective``. Mappers/backends COUNT, Noble Woods PRICES: this module
returns collective *time* and, for energy, the bytes each rank injects
(:func:`wire_bytes`) and the mean number of links each injected byte crosses
(:func:`hops`). The evaluator multiplies ``npus * wire_bytes * hops * 8 *
pJ/bit`` with its own link energy.

Every time carries its ``source``:

* ``alpha-beta:<algorithm>`` -- :func:`alpha_beta_time`, closed forms.
* ``astrasim:<backend>`` -- ASTRA-sim was run for this exact call (``run=True``
  and a compatible ASTRA-sim installation is present).
* ``astrasim-cache-interpolated:<backend>`` -- interpolated from the committed
  sweep in ``astrasim_data/collectives_sweep.json`` (package data); outside the
  swept grid this raises instead of extrapolating.

:func:`collective_time` with ``backend="auto"`` picks per (topology, op) the
model whose assumptions hold (:func:`pick_model`): ASTRA-sim where it is
faithful (switch and fully connected collectives, all-to-all on a ring, where
link contention decides the time), closed forms where it is not (ring and torus
collectives, which real systems run in both directions on every axis at once,
while ASTRA-sim's ring sends one way and handles one torus dimension at a time;
all-to-all on a switch or torus; mesh2d and p2p, which ASTRA-sim cannot express).

Size convention (``bytes``): the per-participant buffer, as nccl-tests and
``ir.Op.collective_bytes`` define it:

==============  ==============================================================
all_reduce      buffer on each rank (input size = output size)
all_gather      gathered *output* on each rank (each rank contributes n/p)
reduce_scatter  *input* on each rank (each rank ends with n/p)
all_to_all      send buffer on each rank (n/p to every rank, itself included)
p2p             the message
==============  ==============================================================

ASTRA-sim's Chakra ``comm_size`` differs for all_gather (it is the per-rank
*input* shard, n/p: ``Ring.cc`` sets ``final_data_size = data_size *
nodes_in_ring``); the conversion is done here.

Link parameters: ``link_bandwidth_bytes_per_s`` is per modelled link, per
direction; ``link_latency_s`` is the one-way latency of one link traversal
(``spec.Interconnect.latency_us``). A switched route is two traversals
(chip->switch->chip). :func:`link_params` derives both from a
``spec.Interconnect`` and the system's chip count; nothing has a default.

Running this file as a script (``python -I astrasim.py write-et spec.json``) is
how the Chakra execution traces are written: it runs under the ASTRA-sim
install's own Python venv, which has the protobuf runtime matching the
``protoc`` that compiled Chakra's ``et_def.proto``, so the Noble Woods
environment itself needs no protobuf. This module imports only the standard library.
"""

from __future__ import annotations

import bisect
import copy
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from noblewoods.marginal_trace import preserve

OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all")      # what ASTRA-sim runs here
IR_COLLECTIVES = OPS + ("p2p",)                                          # what ir.Op.collective allows
TOPOLOGIES = ("ring", "switch", "fully_connected", "torus2d", "torus3d", "mesh2d")
ASTRA_TOPOLOGIES = ("ring", "switch", "fully_connected", "torus2d", "torus3d")
BACKENDS = ("congestion_aware", "congestion_unaware")
MODELS = ("alpha-beta",) + BACKENDS

DATA_DIR = Path(__file__).resolve().parent / "astrasim_data"

# astra-network-analytical (common/NetworkFunction.cpp at e8c5119) converts its YAML
# bandwidth with `bw_GBps * (1 << 30) / (1'000'000'000)` into bytes per tick: its "GB/s"
# is GiB/s. Its ticks are integers (EventTime = uint64_t) that it calls ns, and every
# message time is truncated to a whole tick. Every run here feeds latency in ps and
# bandwidth in bytes per ps, so one tick is TICK_S = 1 ps: truncation and the 1-tick
# endpoint delay below shrink to 1 ps per message. System-layer knobs that ASTRA-sim
# denominates in ns (`local-mem-bw`, `peak-perf`) would be mis-scaled and are not used.
ASTRA_BYTES_PER_GB = float(1 << 30)
TICK_S = 1e-12

# The ASTRA-sim system layer used for every run unless ``system=`` is passed.
# These are simulator/algorithm knobs, not hardware constants; each choice is a
# modelling decision stated here and recorded in every result:
SINGLE_CHUNK_SYSTEM: Dict[str, Any] = {
    # Only one collective is in flight per run, so the policy has nothing to order.
    "scheduling-policy": "LIFO",
    # Ticks (1 ps) charged per message by the system layer. 0 aborts the simulator
    # (EventQueue.cpp:33 assertion `get_event_time() > current_time`, checked at
    # ASTRA-sim 4ce9ecf), so the smallest tick is used.
    "endpoint-delay": 1,
    # One chunk in flight per dimension: in congestion_unaware, concurrent chunks
    # on the same links are NOT bandwidth-shared, so >1 would double-count links.
    "active-chunks-per-dimension": 1,
    # Whole message as one chunk, as the alpha-beta closed forms assume (chunking
    # multiplies the latency term by the split count; see the docs).
    "preferred-dataset-splits": 1,
    # all_reduce over several dimensions = RS dim0 -> ... -> AR last -> ... -> AG dim0.
    "collective-optimization": "localBWAware",
    "boost-mode": 0,
}

# Physical topology -> ASTRA-sim building block per dimension.
_ASTRA_BLOCK = {"ring": "Ring", "switch": "Switch", "fully_connected": "FullyConnected",
                "torus2d": "Ring", "torus3d": "Ring"}
_NDIMS = {"ring": 1, "switch": 1, "fully_connected": 1, "torus2d": 2, "torus3d": 3, "mesh2d": 2}
_WRAP = {"ring": True, "torus2d": True, "torus3d": True, "mesh2d": False}   # axis kinds


def _algorithm(topology: str, op: str) -> str:
    """ASTRA-sim algorithm: ring on rings, torus axes and switches (NCCL-style), direct
    (every peer at once) on fully connected networks and for every all-to-all."""
    if op == "all_to_all" or topology == "fully_connected":
        return "direct"
    return "ring"


class AstraSimError(RuntimeError):
    """ASTRA-sim is missing, not at the pinned commit, failed, or produced unparseable output."""


# --------------------------------------------------------------------------------------
# Argument normalisation
# --------------------------------------------------------------------------------------

def _op_name(op: Any) -> str:
    """Accept 'all_reduce' etc., or an ``ir.Op`` with ``kind == 'collective'``."""
    name = getattr(op, "collective", op)
    if name not in IR_COLLECTIVES:
        raise ValueError(f"unknown collective {name!r}; supported: {IR_COLLECTIVES}")
    return name


def _check_topology(topology: Optional[str]) -> str:
    if topology is None:
        raise ValueError("topology not stated")
    if topology not in TOPOLOGIES:
        raise ValueError(f"unknown topology {topology!r}; supported: {TOPOLOGIES}")
    return topology


def default_dims(npus: int, topology: str) -> Tuple[int, ...]:
    """Derived torus/mesh shape when the spec does not give one: the factorisation of
    ``npus`` into ``ndims`` factors >= 2 with the smallest largest factor, then the
    largest smallest factor (most square), ascending. 1-D topologies return ``(npus,)``."""
    _check_topology(topology)
    nd = _NDIMS[topology]
    if nd == 1:
        return (int(npus),)
    best: Optional[Tuple[int, ...]] = None

    def rec(rem: int, k: int, lo: int, acc: Tuple[int, ...]):
        nonlocal best
        if k == 1:
            if rem >= lo:
                cand = acc + (rem,)
                if best is None or (max(cand), -min(cand)) < (max(best), -min(best)):
                    best = cand
            return
        f = lo
        while f * f <= rem:
            if rem % f == 0:
                rec(rem // f, k - 1, f, acc + (f,))
            f += 1

    rec(int(npus), nd, 2, ())
    if best is None:
        raise ValueError(f"{npus} NPUs cannot be shaped as a {nd}-D {topology} with every dimension >= 2")
    return best


def _dims(npus: int, topology: str, dims: Optional[Sequence[int]]) -> Tuple[int, ...]:
    _check_topology(topology)
    if npus < 2:
        raise ValueError("a collective needs at least 2 NPUs")
    if dims is None:
        return default_dims(npus, topology)
    d = tuple(int(x) for x in dims)
    if len(d) != _NDIMS[topology]:
        raise ValueError(f"{topology} needs {_NDIMS[topology]} dims, got {d}")
    if math.prod(d) != npus:
        raise ValueError(f"dims {d} multiply to {math.prod(d)}, not npus={npus}")
    if any(k < 2 for k in d):
        raise ValueError(f"every dimension must be >= 2, got {d}")
    return d


def _check_link(bw: Optional[float], lat: Optional[float]) -> None:
    if bw is None or not bw > 0:
        raise ValueError("link_bandwidth_bytes_per_s is required and must be > 0 (no default)")
    if lat is None or lat < 0:
        raise ValueError("link_latency_s is required and must be >= 0 (no default)")


# --------------------------------------------------------------------------------------
# Alpha-beta models
# --------------------------------------------------------------------------------------

def alpha_beta_time(op: Any, bytes: float, npus: int, topology: str,
                    link_bandwidth_bytes_per_s: float, link_latency_s: float,
                    dims: Optional[Sequence[int]] = None, *, ring_directions: int = 1,
                    concurrent_axes: bool = False, p2p_hops: Optional[int] = None) -> Dict[str, Any]:
    """Closed-form time of one collective. n = ``bytes`` (module convention), p = ``npus``,
    B = per-link per-direction bandwidth, a = one-way latency per link traversal.

    ring / torus / mesh2d, all-reduce (AR), all-gather (AG), reduce-scatter (RS):
      sequential axes (default, = ASTRA-sim's algorithm): per axis i of k_i chips, data
        shrinking n_i = n / prod_{j<i} k_j: RS = sum_i (k_i-1)/k_i n_i/(B r_i) + h_i a;
        AG mirrors RS; AR = RS + AG. With r_i = 1, h_i = k_i-1 (one direction); with
        ``ring_directions=2`` on a wraparound axis r_i = 2, h_i = floor(k_i/2) (both
        directions, each covering half the ring). A mesh axis has no wraparound: its end
        chips have one link, so both directions cannot help: r_i = 1, h_i = k_i-1.
      ``concurrent_axes=True`` (TPU-style: every axis and direction busy at once):
        AG, RS = (p-1)/p n / (L B) + sum_i h_i a, AR twice that, with L the links of the
        least-connected chip: 2d on a torus with both directions (d without), d on a mesh
        (corner chips). This is the bound the scaling-book formulas use.
    switch: ring algorithm, each step crosses 2 links (latency 2a, cut-through):
        AR 2(p-1)/p n/B + 2(p-1)2a; RS, AG (p-1)/p n/B + (p-1)2a. One uplink per chip, so
        directions and axes do not apply.
    fully connected, direct (all peers at once, one link per pair):
        RS, AG, A2A a + (n/p)/B; AR 2a + 2(n/p)/B.
    all-to-all (A2A), direct with minimal routing, bound by the busiest link (= the
        bisection bound for uniform traffic) or by injection:
        switch: 2a + (p-1)/p n/B (exact for a non-blocking switch);
        torus/ring: max_i n floor(k_i^2/4)/(2 k_i) vs (p-1)/p n/(2d), latency sum_i floor(k_i/2) a;
        mesh: max_i n floor(k_i^2/4)/k_i vs (p-1)/p n/d, latency sum_i (k_i-1) a.
    p2p: h a + n/B with h = ``p2p_hops`` (default: neighbours, 2 on a switch, else 1,
        flagged in the result).
    """
    name = _op_name(op)
    _check_topology(topology)
    _check_link(link_bandwidth_bytes_per_s, link_latency_s)
    if ring_directions not in (1, 2):
        raise ValueError("ring_directions must be 1 or 2")
    n, p, B, a = float(bytes), int(npus), preserve(link_bandwidth_bytes_per_s), float(link_latency_s)
    if n <= 0:
        raise ValueError("bytes must be > 0")

    if name == "p2p":
        if p2p_hops is None:
            h, assumed = (2 if topology == "switch" else 1), True
        else:
            h, assumed = int(p2p_hops), False
        out = _ab_result(name, topology, (p,), h * a, n / B, f"{h}a + n/B", "p2p")
        out["p2p_hops"], out["p2p_hops_assumed"] = h, assumed
        return out

    d = _dims(npus, topology, dims)
    if name == "all_to_all":
        if topology == "fully_connected":
            return _ab_result(name, topology, d, a, (n / p) / B, "a + (n/p)/B", "direct")
        if topology == "switch":
            return _ab_result(name, topology, d, 2 * a, (p - 1) / p * n / B, "2a + (p-1)/p n/B", "direct")
        wrap = _WRAP[topology]
        per_dir = 2 if wrap else 1
        link_load = max(n * (k * k // 4) / (per_dir * k) for k in d)
        inject = (p - 1) / p * n / (per_dir * len(d))
        lat = sum((k // 2) if wrap else (k - 1) for k in d) * a
        formula = ("diameter*a + max(max_i n*floor(k_i^2/4)/(%sk_i), (p-1)/p*n/(%sd)) / B"
                   % (("2", "2") if wrap else ("", "")))
        return _ab_result(name, topology, d, lat, max(link_load, inject) / B, formula, "direct")

    if topology == "fully_connected":
        steps = 2 if name == "all_reduce" else 1
        return _ab_result(name, topology, d, steps * a, steps * (n / p) / B,
                          f"{steps}a + {steps}(n/p)/B", "direct")

    passes = 2 if name == "all_reduce" else 1
    if topology == "switch":
        bw = passes * (p - 1) / p * n / B
        lat = passes * (p - 1) * 2 * a
        return _ab_result(name, topology, d, lat, bw, f"{passes}(p-1)/p n/B + {passes}(p-1) 2a", "ring")

    wrap = _WRAP[topology]
    r = ring_directions if wrap else 1
    hop = sum((k // 2) if (wrap and r == 2) else (k - 1) for k in d) * a
    if concurrent_axes:
        links = (2 * len(d) if r == 2 else len(d)) if wrap else len(d)
        bw = passes * (p - 1) / p * n / (links * B)
        algo = "bidirectional_all_axes" if (wrap and r == 2) else "all_axes"
        formula = f"{passes}[(p-1)/p n/({links}B) + sum_i h_i a]"
    else:
        bw = 0.0
        if name in ("reduce_scatter", "all_reduce"):
            size = n
            for k in d:
                bw += (k - 1) / k * size / (B * r)
                size /= k
        if name in ("all_gather", "all_reduce"):
            size = n / p
            for k in reversed(d):
                size *= k
                bw += (k - 1) / k * size / (B * r)
        algo = "bidirectional_rings" if r == 2 else ("ring" if wrap else "line")
        formula = f"{passes}[sum_i (k_i-1)/k_i n_i/({r}B) + sum_i h_i a], axes one after another"
    return _ab_result(name, topology, d, passes * hop, bw, formula, algo)


def _ab_result(op, topology, d, lat, bw, formula, algorithm) -> Dict[str, Any]:
    return {"time_s": lat + bw, "latency_s": lat, "bandwidth_s": bw, "source": f"alpha-beta:{algorithm}",
            "op": op, "topology": topology, "dims": list(d), "algorithm": algorithm, "formula": formula}


def realistic_alpha_beta_time(op: Any, bytes: float, npus: int, topology: str,
                              link_bandwidth_bytes_per_s: float, link_latency_s: float,
                              dims: Optional[Sequence[int]] = None, **kw) -> Dict[str, Any]:
    """:func:`alpha_beta_time` as real systems run each topology: rings, tori and meshes
    in both directions on every axis at once (``ring_directions=2, concurrent_axes=True``),
    everything else as in :func:`alpha_beta_time`."""
    if topology in _WRAP and _op_name(op) in ("all_reduce", "all_gather", "reduce_scatter"):
        kw = {"ring_directions": 2, "concurrent_axes": True, **kw}
    return alpha_beta_time(op, bytes, npus, topology, link_bandwidth_bytes_per_s, link_latency_s, dims, **kw)


# --------------------------------------------------------------------------------------
# Energy accounting: bytes injected and links crossed (the evaluator prices them)
# --------------------------------------------------------------------------------------

def wire_bytes(op: Any, bytes: float, npus: int, topology: str,
               dims: Optional[Sequence[int]] = None) -> float:
    """Bytes each rank injects into the network: 2(p-1)/p n for all-reduce, (p-1)/p n for
    all-gather, reduce-scatter and all-to-all (whichever ring, direct or bidirectional
    schedule moves them), n for p2p."""
    name = _op_name(op)
    if name == "p2p":
        return float(bytes)
    _dims(npus, topology, dims)
    p = int(npus)
    factor = 2.0 if name == "all_reduce" else 1.0
    return factor * (p - 1) / p * float(bytes)


def hops(op: Any, npus: int, topology: str, dims: Optional[Sequence[int]] = None,
         p2p_hops: Optional[int] = None) -> float:
    """Mean number of physical links one injected byte crosses. Ring-type schedules send
    to a neighbour (1 link; 2 through a switch: chip->switch->chip). Direct on fully
    connected: 1. Direct all-to-all with minimal routing: mean shortest-path distance to
    the other p-1 ranks (torus/ring axis: floor(k^2/4) summed per node; mesh axis:
    (k^2-1)/3 per node). p2p: ``p2p_hops`` (default neighbours).

    Wire energy = npus * wire_bytes(...) * hops(...) * 8 * pJ/bit (the evaluator's).
    For torus all-to-all this describes the direct algorithm, not ASTRA-sim's
    dimension-by-dimension one."""
    name = _op_name(op)
    _check_topology(topology)
    if name == "p2p":
        return float(p2p_hops if p2p_hops is not None else (2 if topology == "switch" else 1))
    d = _dims(npus, topology, dims)
    p = int(npus)
    if topology == "switch":
        return 2.0
    if topology == "fully_connected" or name != "all_to_all":
        return 1.0
    if _WRAP[topology]:
        total = sum((p // k) * (k * k // 4) for k in d)            # distances to all others
    else:
        total = sum((p // k) * (k * k - 1) / 3 for k in d)          # mean over sources
    return total / (p - 1)


# --------------------------------------------------------------------------------------
# ASTRA-sim install discovery and the pin
# --------------------------------------------------------------------------------------

def install_prefix() -> Path:
    """ASTRA-sim installation directory (override with
    NOBLEWOODS_ASTRASIM_PREFIX)."""
    env = os.environ.get("NOBLEWOODS_ASTRASIM_PREFIX")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "noblewoods" / "astrasim"


def pins() -> Dict[str, Any]:
    """The pinned versions (package data ``astrasim_data/versions.json``, which
    install.sh also reads). Raises if the file is missing: an install cannot be checked."""
    f = DATA_DIR / "versions.json"
    if not f.is_file():
        raise AstraSimError(f"pin file {f} missing: the ASTRA-sim install cannot be checked "
                            f"(ship noblewoods/backends/astrasim_data as package data)")
    return json.loads(f.read_text())


def pinned_commit() -> str:
    return pins()["ASTRA_SIM_COMMIT"]


def _install_info(prefix: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    prefix = prefix or install_prefix()
    f = prefix / "install.json"
    if not f.is_file():
        return None
    info = json.loads(f.read_text())
    info["prefix"] = str(prefix)
    return info


def _binary(info: Mapping[str, Any], backend: str) -> Path:
    name = {"congestion_aware": "AstraSim_Analytical_Congestion_Aware",
            "congestion_unaware": "AstraSim_Analytical_Congestion_Unaware"}[backend]
    return Path(info["prefix"]) / "astra-sim" / "build" / "astra_analytical" / "build" / "bin" / name


def astrasim_available(prefix: Optional[Path] = None) -> bool:
    """True when an install (install.json, both binaries, the venv) is present. Whether it
    is at the pinned commit is checked by :func:`astrasim_version` before any run."""
    info = _install_info(prefix)
    if info is None:
        return False
    py = Path(info["prefix"]) / "venv" / "bin" / "python"
    return all(_binary(info, b).is_file() for b in BACKENDS) and py.is_file()


def astrasim_version(prefix: Optional[Path] = None) -> Dict[str, Any]:
    """install.json of the install; raises if absent or not at the pinned commit
    (results from another ASTRA-sim version are not comparable with the committed sweep)."""
    info = _install_info(prefix)
    if info is None:
        raise AstraSimError(f"ASTRA-sim is not installed at {prefix or install_prefix()} "
                            f"(configure NOBLEWOODS_ASTRASIM_PREFIX)")
    pin, have = pinned_commit(), info.get("astra_sim", {}).get("commit")
    if have != pin:
        raise AstraSimError(f"ASTRA-sim at {info['prefix']} is commit {have}, pinned {pin}: "
                            f"use the ASTRA-sim build from the recorded upstream revision")
    return info


# --------------------------------------------------------------------------------------
# Chakra execution traces
# --------------------------------------------------------------------------------------

_COMM_TYPES = {"all_reduce": "ALL_REDUCE", "all_gather": "ALL_GATHER",
               "reduce_scatter": "REDUCE_SCATTER", "all_to_all": "ALL_TO_ALL"}


def _astra_op(op: Any) -> str:
    name = _op_name(op)
    if name not in OPS:
        raise ValueError(f"ASTRA-sim runs {OPS} here; {name} goes through alpha_beta_time")
    return name


def astra_sim_bytes(bytes: float, npus: int) -> int:
    """The size ASTRA-sim is given: the nearest multiple of ``npus`` (at least ``npus``),
    so every per-rank piece is whole bytes. ASTRA-sim divides sizes with integer division
    (``Ring.cc``: ``msg_size = data_size / nodes_in_ring``) and would otherwise drop the
    remainder silently; results record both sizes."""
    if bytes <= 0:
        raise ValueError("bytes must be > 0")
    return int(npus) * max(1, int(round(float(bytes) / npus)))


def astra_comm_size(op: str, bytes: float, npus: int) -> int:
    """Chakra ``comm_size`` for ASTRA-sim from the nccl-tests size n (rounded by
    :func:`astra_sim_bytes`): n/p for all_gather (per-rank input shard), n otherwise."""
    name = _astra_op(op)
    n = astra_sim_bytes(bytes, npus)
    return n // npus if name == "all_gather" else n


def nccl_bytes_from_ir(op: Any, npus: int) -> float:
    """``bytes`` for this module from an ``ir.Op`` collective: the IR contract makes
    ``Op.collective_bytes`` the nccl-tests per-participant size, i.e. this module's
    ``bytes`` unchanged; ``npus`` is only checked."""
    _op_name(op)
    if npus < 2:
        raise ValueError("a collective needs at least 2 NPUs")
    b = float(op.collective_bytes)
    if b <= 0:
        raise ValueError(f"op {getattr(op, 'name', op)!r} has no collective_bytes")
    return b


def comm_node(node_id: int, op: str, comm_size: int, name: Optional[str] = None,
              deps: Sequence[int] = (), involved_dims: Optional[Sequence[bool]] = None) -> Dict[str, Any]:
    """One collective node of a Chakra trace (``comm_size`` already in ASTRA-sim's convention)."""
    node = {"id": int(node_id), "name": name or op, "type": "COMM_COLL_NODE",
            "comm_type": _COMM_TYPES[_astra_op(op)], "comm_size": int(comm_size), "data_deps": list(deps)}
    if involved_dims is not None:
        node["involved_dim"] = [bool(x) for x in involved_dims]
    return node


def comp_node(node_id: int, name: str, duration_us: int, deps: Sequence[int] = ()) -> Dict[str, Any]:
    """A compute node with a given duration (Chakra's ``duration_micros``, whole microseconds)."""
    return {"id": int(node_id), "name": name, "type": "COMP_NODE",
            "duration_micros": int(duration_us), "data_deps": list(deps)}


def trace_from_ir(ops: Sequence[Any], npus: int) -> List[Dict[str, Any]]:
    """Chakra nodes for the collective ops of a Workload, in list order.

    Dependencies follow the IR rule (``Op.deps`` by name, or the previous op when empty)
    through every op, so a collective waits for the collectives behind any non-collective
    ops it depends on. Non-collective ops become no nodes (this trace times communication
    only); ``p2p`` ops are passed through the same way with a warning. An unknown name in
    ``deps`` raises. A repeated op name refers to its latest definition."""
    nodes: List[Dict[str, Any]] = []
    upstream: Dict[str, frozenset] = {}      # op name -> collective node ids it waits for
    prev: Optional[str] = None
    skipped_p2p = 0
    for op in ops:
        dep_names = tuple(op.deps) if op.deps else ((prev,) if prev is not None else ())
        for dn in dep_names:
            if dn not in upstream:
                raise ValueError(f"op {op.name!r} depends on {dn!r}, which no earlier op defines")
        waits = frozenset().union(*(upstream[dn] for dn in dep_names)) if dep_names else frozenset()
        if getattr(op, "kind", None) == "collective" and op.collective != "p2p":
            name = _astra_op(op)
            n = nccl_bytes_from_ir(op, npus)
            node = comm_node(len(nodes), name, astra_comm_size(name, n, npus), name=op.name, deps=sorted(waits))
            nodes.append(node)
            upstream[op.name] = frozenset((node["id"],))
        else:
            if getattr(op, "kind", None) == "collective":
                skipped_p2p += 1
            upstream[op.name] = waits
        prev = op.name
    if skipped_p2p:
        warnings.warn(f"trace_from_ir: {skipped_p2p} p2p op(s) left out of the Chakra trace "
                      f"(time them with collective_time / alpha_beta_time)", RuntimeWarning)
    return nodes


def write_chakra_trace(nodes: Sequence[Mapping[str, Any]], npus: int, prefix: Union[str, Path],
                       info: Optional[Mapping[str, Any]] = None) -> List[Path]:
    """Write ``<prefix>.<rank>.et`` for every rank (the same node list on each: the
    collectives here are symmetric). Runs the ET writer under the install's venv."""
    info = info or astrasim_version()
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    spec = {"schema_dir": str(Path(info["prefix"]) / "astra-sim" / "extern" / "graph_frontend"
                              / "chakra" / "schema" / "protobuf"),
            "prefix": str(prefix), "npus": int(npus), "nodes": list(nodes)}
    spec_path = prefix.parent / (prefix.name + ".spec.json")
    spec_path.write_text(json.dumps(spec))
    py = Path(info["prefix"]) / "venv" / "bin" / "python"
    proc = subprocess.run([str(py), "-I", str(Path(__file__).resolve()), "write-et", str(spec_path)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise AstraSimError(f"Chakra ET writer failed: {proc.stderr[-2000:]}")
    return [Path(f"{prefix}.{r}.et") for r in range(npus)]


def _write_et_main(spec_path: str) -> None:
    """Script entry (ASTRA-sim venv): write Chakra ET files from a JSON spec."""
    spec = json.loads(Path(spec_path).read_text())
    sys.path.insert(0, spec["schema_dir"])
    import et_def_pb2 as pb  # generated by ASTRA-sim's build from Chakra's et_def.proto
    from google.protobuf.internal.encoder import _VarintBytes

    def enc(f, msg):
        data = msg.SerializeToString()
        f.write(_VarintBytes(len(data)))
        f.write(data)

    for rank in range(spec["npus"]):
        with open(f"{spec['prefix']}.{rank}.et", "wb") as f:
            enc(f, pb.GlobalMetadata(version="0.0.4"))
            for nd in spec["nodes"]:
                node = pb.Node()
                node.id = nd["id"]
                node.name = nd["name"]
                node.type = getattr(pb, nd["type"])
                node.data_deps.extend(nd.get("data_deps", []))
                node.attr.append(pb.AttributeProto(name="is_cpu_op", bool_val=False))
                if nd["type"] == "COMM_COLL_NODE":
                    node.attr.append(pb.AttributeProto(name="comm_type", int64_val=getattr(pb, nd["comm_type"])))
                    node.attr.append(pb.AttributeProto(name="comm_size", int64_val=nd["comm_size"]))
                    if "involved_dim" in nd:
                        node.attr.append(pb.AttributeProto(
                            name="involved_dim", bool_list=pb.BoolList(values=nd["involved_dim"])))
                elif nd["type"] == "COMP_NODE":
                    node.duration_micros = nd["duration_micros"]
                enc(f, node)


# --------------------------------------------------------------------------------------
# Running ASTRA-sim
# --------------------------------------------------------------------------------------

def network_config(topology: str, dims: Sequence[int], link_bandwidth_bytes_per_s: float,
                   link_latency_s: float) -> str:
    """astra-network-analytical YAML in ticks of TICK_S: 'GB/s' (GiB per 1e9 ticks) and
    latency in ticks."""
    if topology not in ASTRA_TOPOLOGIES:
        raise ValueError(f"ASTRA-sim's analytical backend has no {topology} (Ring, Switch, FullyConnected only)")
    block = _ASTRA_BLOCK[topology]
    n = len(dims)
    bw = link_bandwidth_bytes_per_s * TICK_S * 1e9 / ASTRA_BYTES_PER_GB
    lat = link_latency_s / TICK_S
    return (f"topology: [ {', '.join([block] * n)} ]\n"
            f"npus_count: [ {', '.join(str(int(k)) for k in dims)} ]\n"
            f"bandwidth: [ {', '.join([repr(float(bw))] * n)} ]  # GiB per 1e9 ticks; 1 tick = {TICK_S} s\n"
            f"latency: [ {', '.join([repr(float(lat))] * n)} ]  # ticks per link\n")


_IMPL_KEYS = {"all_reduce": "all-reduce-implementation", "all_gather": "all-gather-implementation",
              "reduce_scatter": "reduce-scatter-implementation", "all_to_all": "all-to-all-implementation"}


def system_config(topology: str, ndims: int, system: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """ASTRA-sim system JSON: ``system`` (default SINGLE_CHUNK_SYSTEM) plus, for any
    collective whose implementation it does not name, this module's algorithm choice."""
    cfg = dict(SINGLE_CHUNK_SYSTEM if system is None else system)
    for op, key in _IMPL_KEYS.items():
        # ASTRA-sim needs exactly one entry per dimension: with a mismatch it
        # exits without simulating (checked at 4ce9ecf), which run_astrasim reports.
        cfg.setdefault(key, [_algorithm(topology, op)] * ndims)
    return cfg


_FINISHED = re.compile(r"sys\[(\d+)\] finished, (\d+) cycles, exposed communication (\d+) cycles")


def run_astrasim(op: Any, bytes: float, npus: int, topology: str, link_bandwidth_bytes_per_s: float,
                 link_latency_s: float, dims: Optional[Sequence[int]] = None, *, backend: str,
                 system: Optional[Mapping[str, Any]] = None, et_prefix: Optional[Union[str, Path]] = None,
                 nodes: Optional[Sequence[Mapping[str, Any]]] = None, timeout_s: Optional[float] = None,
                 keep_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Run ASTRA-sim once and return the finishing time of the slowest rank.

    ``nodes`` replaces the single-collective trace with a whole Chakra node list
    (see :func:`comm_node`, :func:`comp_node`); ``et_prefix`` reuses traces already
    written by :func:`write_chakra_trace`. Raises AstraSimError on any failure."""
    name = _astra_op(op)
    if topology not in ASTRA_TOPOLOGIES:
        raise ValueError(f"ASTRA-sim cannot model {topology}; use alpha_beta_time")
    d = _dims(npus, topology, dims)
    _check_link(link_bandwidth_bytes_per_s, link_latency_s)
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if backend == "congestion_aware" and len(d) > 1:
        raise ValueError("congestion_aware supports 1-D topologies only")
    info = astrasim_version()
    binary = _binary(info, backend)
    if not binary.is_file():
        raise AstraSimError(f"missing binary {binary}")

    work = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="nw_astrasim_"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        if et_prefix is None:
            if nodes is None:
                nodes = [comm_node(0, name, astra_comm_size(name, bytes, npus))]
            write_chakra_trace(nodes, npus, work / "et" / "trace", info)
            et_prefix = work / "et" / "trace"
        net = network_config(topology, d, link_bandwidth_bytes_per_s, link_latency_s)
        sysc = system_config(topology, len(d), system)
        (work / "network.yml").write_text(net)
        (work / "system.json").write_text(json.dumps(sysc, indent=1))
        (work / "memory.json").write_text(json.dumps({"memory-type": "NO_MEMORY_EXPANSION"}))
        cmd = [str(binary), f"--workload-configuration={et_prefix}",
               f"--system-configuration={work / 'system.json'}",
               f"--remote-memory-configuration={work / 'memory.json'}",
               f"--network-configuration={work / 'network.yml'}",
               f"--logging-folder={work / 'log'}"]
        t0 = time.time()
        with open(work / "stdout.txt", "w") as out:
            proc = subprocess.run(cmd, cwd=work, stdout=out, stderr=subprocess.STDOUT, timeout=timeout_s)
        wall = time.time() - t0
        finished: Dict[int, Tuple[int, int]] = {}
        with open(work / "stdout.txt") as f:
            for line in f:
                m = _FINISHED.search(line)
                if m:
                    finished[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
        if proc.returncode != 0 or len(finished) != npus:
            tail = (work / "stdout.txt").read_text()[-1500:]
            raise AstraSimError(f"ASTRA-sim {backend} exit {proc.returncode}, {len(finished)}/{npus} ranks "
                                f"finished; cmd: {' '.join(cmd)}\n{tail}")
        ticks = max(v[0] for v in finished.values())
        return {"time_s": ticks * TICK_S, "ticks": ticks, "tick_s": TICK_S, "source": f"astrasim:{backend}",
                "backend": backend, "op": name, "topology": topology, "dims": list(d), "npus": npus,
                "bytes": float(bytes), "simulated_bytes": astra_sim_bytes(bytes, npus),
                "algorithm": _algorithm(topology, name),
                "link_bandwidth_bytes_per_s": link_bandwidth_bytes_per_s, "link_latency_s": link_latency_s,
                "network_config": net, "system_config": sysc, "command": cmd, "wall_s": wall,
                "astrasim_commit": info.get("astra_sim", {}).get("commit"), "install_prefix": info["prefix"],
                "exposed_comm_s": max(v[1] for v in finished.values()) * TICK_S}
    finally:
        if keep_dir is None:
            shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Cached sweep
# --------------------------------------------------------------------------------------

def default_cache_path() -> Path:
    return DATA_DIR / "collectives_sweep.json"


_CACHE: Dict[str, Dict[str, Any]] = {}
_LIVE_MEMO: Dict[str, Dict[str, Any]] = {}   # collective_time(run=True) results within this process


def load_cache(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    p = Path(path) if path else default_cache_path()
    key = str(p.resolve())
    if key not in _CACHE:
        if not p.is_file():
            raise LookupError(f"no cached ASTRA-sim sweep at {p}: install the pinned ASTRA-sim build under "
                              f"NOBLEWOODS_ASTRASIM_PREFIX (default ~/.local/share/noblewoods/astrasim) for live runs, "
                              f"or use alpha_beta_time")
        raw = json.loads(p.read_text())
        cols = raw["fits"]["columns"]
        index: Dict[Tuple, List[Tuple[float, float, float]]] = {}
        for row in raw["fits"]["rows"]:
            r = dict(zip(cols, row))
            k = (r["backend"], r["op"], r["topology"], tuple(r["dims"]))
            index.setdefault(k, []).append((r["bytes"], r["c_alpha"], r["c_beta"]))
        for v in index.values():
            v.sort()
        vcols = raw["interp_validation"]["columns"]
        err = {}
        for row in raw["interp_validation"]["rows"]:
            r = dict(zip(vcols, row))
            err[(r["backend"], r["op"], r["topology"], tuple(r["dims"]))] = r
        raw["_index"], raw["_err"] = index, err
        _CACHE[key] = raw
    return _CACHE[key]


def cached_time(op: Any, bytes: float, npus: int, topology: str, link_bandwidth_bytes_per_s: float,
                link_latency_s: float, dims: Optional[Sequence[int]] = None, *, backend: str,
                cache: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Interpolate a time from the committed ASTRA-sim sweep.

    The sweep ran every (backend, op, topology, shape, size) at three link points (two
    cited points and their geometric mean). With one chunk, an ASTRA-sim time is a sum of
    per-message latency and serialisation terms on the critical path, so the sweep fits
    T = c_alpha * a + c_beta * n / B per grid size (least squares over the three points).
    A query uses c_alpha, c_beta interpolated linearly in log2(size) between the two
    neighbouring grid sizes. The result carries the measured errors of both steps for
    this group. Raises LookupError outside the grid; never extrapolates."""
    name = _astra_op(op)
    d = _dims(npus, topology, dims)
    _check_link(link_bandwidth_bytes_per_s, link_latency_s)
    raw = load_cache(cache)
    key = (backend, name, topology, d)
    grid = raw["_index"].get(key)
    advice = ("install the pinned ASTRA-sim build under NOBLEWOODS_ASTRASIM_PREFIX (default "
              "~/.local/share/noblewoods/astrasim) for a live run, or use alpha_beta_time / backend='alpha-beta'")
    if not grid:
        have = sorted({k[3] for k in raw["_index"] if k[0] == backend and k[1] == name and k[2] == topology})
        raise LookupError(f"no cached ASTRA-sim {backend} {name} on {topology}{list(d)} (cached shapes: "
                          f"{have}); {advice}")
    sizes = [g[0] for g in grid]
    n = float(bytes)
    if n < sizes[0] * (1 - 1e-12) or n > sizes[-1] * (1 + 1e-12):
        raise LookupError(f"size {n} B outside the cached range [{sizes[0]}, {sizes[-1]}] B; not "
                          f"extrapolating; {advice}")
    i = bisect.bisect_left(sizes, n)
    if i < len(sizes) and abs(sizes[i] - n) <= 1e-9 * n:
        ca, cb = grid[i][1], grid[i][2]
        how = "grid size"
    else:
        (n0, a0, b0), (n1, a1, b1) = grid[i - 1], grid[i]
        w = (math.log2(n) - math.log2(n0)) / (math.log2(n1) - math.log2(n0))
        ca, cb = a0 + w * (a1 - a0), b0 + w * (b1 - b0)
        how = f"log2-size interpolation between {n0:g} and {n1:g} B"
    t = ca * link_latency_s + cb * n / link_bandwidth_bytes_per_s
    pts = raw["param_points"]
    warns = []
    bws = [pt["bandwidth_bytes_per_s"] for pt in pts.values()]
    lats = [pt["latency_s"] for pt in pts.values()]
    if not (min(bws) <= link_bandwidth_bytes_per_s <= max(bws)) or not (min(lats) <= link_latency_s <= max(lats)):
        warns.append("link point outside the swept bandwidth/latency box: the linear-in-(a, 1/B) model "
                     "was only checked inside it")
    err = raw["_err"].get(key, {})
    return {"time_s": t, "source": f"astrasim-cache-interpolated:{backend}", "backend": backend,
            "op": name, "topology": topology, "dims": list(d), "npus": npus, "bytes": n,
            "c_alpha": ca, "c_beta": cb, "interpolation": how,
            "measured_interp_error": {k: err.get(k) for k in ("point_loo_max_rel_err", "size_loo_max_rel_err")},
            "cache": str(Path(cache) if cache else default_cache_path()),
            "cache_provenance": raw.get("provenance", {}).get("astrasim"), "warnings": warns}


# --------------------------------------------------------------------------------------
# Software stacks: measured bandwidth efficiency and per-operation floor
# --------------------------------------------------------------------------------------

def load_stacks(path: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    """Measured software stacks (package data ``astrasim_data/measured_stacks.json``, made by the
    collective stack derivation under validation/astrasim): per (op, npus) the fraction of the link model's
    bandwidth the stack reached and its per-operation time floor, each with its source."""
    p = Path(path) if path else DATA_DIR / "measured_stacks.json"
    if not p.is_file():
        raise LookupError(f"no measured stacks at {p}")
    return json.loads(p.read_text())["stacks"]


def stack_terms(stack: Mapping[str, Any], op: str, npus: int) -> Tuple[float, float]:
    """(bandwidth_efficiency, fixed_latency_s) a stack measured for ``op`` on ``npus`` chips.
    Raises where it was not measured: nothing is carried over from other ops or sizes."""
    name = _op_name(op)
    eff = stack.get("bandwidth_efficiency", {}).get(name, {}).get(str(int(npus)))
    t0 = stack.get("fixed_latency_s", {}).get(name, {}).get(str(int(npus)))
    if eff is None or t0 is None:
        have = {k: sorted(v) for k, v in stack.get("bandwidth_efficiency", {}).items()}
        raise ValueError(f"stack {stack.get('name')!r} has no measured {name} on {npus} chips (measured: {have}); "
                         f"pass a stack that states one, with its source or assumption")
    if not 0 < eff <= 1:
        raise ValueError(f"stack {stack.get('name')!r}: bandwidth efficiency {eff} outside (0, 1]")
    return float(eff), float(t0)


# --------------------------------------------------------------------------------------
# Model choice and the slot function
# --------------------------------------------------------------------------------------

_RING_TORUS_WARNING = ("ASTRA-sim's ring sends each chunk one way and handles torus dimensions one after "
                       "another; real ring/torus collectives (TPU ICI, multi-channel NCCL rings) use both "
                       "directions on every axis at once, so bandwidth-bound times here are up to 2d x "
                       "too long (d = axes); see alpha_beta_bidirectional_s")


def pick_model(op: Any, topology: str, npus: Optional[int] = None) -> Tuple[str, str]:
    """The ``backend='auto'`` choice and its reason: one of MODELS."""
    name = _op_name(op)
    _check_topology(topology)
    if name == "p2p":
        return "alpha-beta", "p2p is one message; ASTRA-sim's collective traces here do not carry it"
    if topology == "mesh2d":
        return "alpha-beta", "ASTRA-sim's analytical backend has no mesh (no-wraparound) building block"
    if topology in ("ring", "torus2d", "torus3d"):
        if name == "all_to_all" and topology == "ring" and npus == 2:
            return "alpha-beta", ("2-chip ring: ASTRA-sim's congestion_aware Ring connects the pair twice and "
                                  "aborts (Device.cpp:51 `!connected(id)`)")
        if name == "all_to_all" and topology == "ring":
            return "congestion_aware", "direct all-to-all shares ring links: contention decides the time"
        if name == "all_to_all":
            return "alpha-beta", ("ASTRA-sim's only multi-dimensional backend runs torus all-to-all one axis "
                                  "at a time without link contention (0.02x..6x of the link-load bound)")
        return "alpha-beta", ("real ring/torus collectives use both directions on every axis at once, which "
                              "ASTRA-sim's ring algorithm does not")
    if topology == "switch":
        if name == "all_to_all":
            return "alpha-beta", ("uniform all-to-all on a non-blocking switch is uplink-bound, which the closed "
                                  "form gives exactly; ASTRA-sim's aware backend adds message-granularity "
                                  "store-and-forward, its unaware backend ignores the uplink limit")
        return "congestion_unaware", ("ring steps never share a link, so contention adds nothing; avoids the aware "
                                      "backend's whole-message store-and-forward on the 2-link route")
    return "congestion_unaware", "one link per pair: both backends and the closed form agree"


def collective_time(op: Any, bytes: float, npus: int, topology: str,
                    link_bandwidth_bytes_per_s: float, link_latency_s: float,
                    dims: Optional[Sequence[int]] = None, run: bool = True, *,
                    backend: str = "auto", system: Optional[Mapping[str, Any]] = None,
                    cache: Optional[Union[str, Path]] = None, timeout_s: Optional[float] = None,
                    alternatives: bool = False, p2p_hops: Optional[int] = None,
                    stack: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Collective time on a multi-chip network, with its source.

    ``stack`` (one entry of :func:`load_stacks`, or a dict of the same shape) adds what the
    software stack costs: the links run at ``bandwidth_efficiency`` of their stated bandwidth
    and every operation pays ``fixed_latency_s`` (launch, synchronisation, dispatch), both
    measured per (op, npus). Without it the time is the network's alone, which the result's
    warnings say. A stack's floor was measured end to end on its system, so it already
    contains that system's link latency: pass ``link_latency_s=0`` there rather than count it twice.

    ``backend='auto'`` applies :func:`pick_model`; ``'alpha-beta'`` forces the closed form
    real systems run (:func:`realistic_alpha_beta_time`); ``'congestion_aware'`` /
    ``'congestion_unaware'`` force ASTRA-sim. An ASTRA-sim time is a live run when
    ``run=True`` and the pinned install is present, else the committed sweep interpolated
    (labelled, with a warning when a live run was asked for). Every result carries
    ``alpha_beta_s`` (the closed form of ASTRA-sim's own algorithm) and, on ring, torus and
    mesh, ``alpha_beta_bidirectional_s``; ``alternatives=True`` adds the other models' times
    (ASTRA-sim from a live run or the cache, when it can model the case)."""
    name = _op_name(op)
    _check_topology(topology)
    _check_link(link_bandwidth_bytes_per_s, link_latency_s)
    if stack is not None:
        eff, t0 = stack_terms(stack, name, npus)
        out = collective_time(name, bytes, npus, topology, link_bandwidth_bytes_per_s * eff, link_latency_s, dims,
                              run, backend=backend, system=system, cache=cache, timeout_s=timeout_s,
                              alternatives=alternatives, p2p_hops=p2p_hops)
        out["warnings"] = [w for w in out["warnings"] if not w.startswith("network only")]
        out["network_s"] = out["time_s"]
        out["time_s"] = out["network_s"] + t0
        out["software_floor_s"], out["bandwidth_efficiency"] = t0, eff
        out["stack"] = {"name": stack.get("name"), "source": stack.get("source")}
        out["source"] = f"{out['source']}+stack:{stack.get('name')}"
        return out
    d = (int(npus),) if name == "p2p" else _dims(npus, topology, dims)
    why = "given by caller"
    if backend == "auto":
        model, why = pick_model(name, topology, npus)
    elif backend in MODELS:
        model = backend
    else:
        raise ValueError(f"backend must be 'auto' or one of {MODELS}")
    warns: List[str] = []
    if model in BACKENDS and (name == "p2p" or topology == "mesh2d"):
        warns.append(f"ASTRA-sim cannot model {name if name == 'p2p' else topology}: closed form used instead")
        model, why = "alpha-beta", why + "; ASTRA-sim cannot model this case"
    args = (name, bytes, npus, topology, link_bandwidth_bytes_per_s, link_latency_s)
    ab = alpha_beta_time(*args, None if name == "p2p" else d, p2p_hops=p2p_hops)
    real = realistic_alpha_beta_time(*args, None if name == "p2p" else d, p2p_hops=p2p_hops)

    if model == "alpha-beta":
        out = dict(real)
        if real.get("p2p_hops_assumed"):
            warns.append(f"p2p assumed between neighbouring chips ({real['p2p_hops']} link traversals); "
                         f"pass p2p_hops for other placements")
    else:
        out = _astrasim_time(name, bytes, npus, topology, link_bandwidth_bytes_per_s, link_latency_s, d,
                             model, run, system, cache, timeout_s)
        warns += out.pop("warnings", [])
        if topology in ("ring", "torus2d", "torus3d") and name != "all_to_all":
            warns.append(_RING_TORUS_WARNING)
        if topology in ("torus2d", "torus3d") and name == "all_to_all":
            warns.append("ASTRA-sim torus all-to-all runs one axis at a time without link contention; "
                         "hops()/wire_bytes() describe the direct algorithm instead")
    warns.append("network only: no per-operation software floor, links at 100% of their stated bandwidth "
                 "(pass stack= from load_stacks() for an end-to-end time)")
    out["model"], out["model_reason"], out["warnings"] = model, why, warns
    out["alpha_beta_s"] = ab["time_s"]
    if topology in _WRAP:
        out["alpha_beta_bidirectional_s"] = real["time_s"]
    if alternatives:
        alt: Dict[str, Any] = {"alpha-beta:" + ab["algorithm"]: ab["time_s"],
                               "alpha-beta:" + real["algorithm"]: real["time_s"]}
        if name in OPS and topology in ASTRA_TOPOLOGIES:
            for be in BACKENDS:
                if be == model or (be == "congestion_aware" and len(d) > 1):
                    continue
                try:
                    r = _astrasim_time(name, bytes, npus, topology, link_bandwidth_bytes_per_s, link_latency_s,
                                       d, be, run, system, cache, timeout_s)
                    alt[r["source"]] = r["time_s"]
                except (LookupError, AstraSimError) as e:
                    alt["astrasim:" + be] = f"unavailable: {str(e).splitlines()[0][:200]}"
        out["alternatives"] = alt
    return out


def _astrasim_time(name, bytes, npus, topology, bw, lat, d, backend, run, system, cache, timeout_s):
    if run and astrasim_available():
        info = astrasim_version()
        memo_key = json.dumps([info["prefix"], info.get("astra_sim", {}).get("commit"), name, float(bytes),
                               int(npus), topology, float(bw), float(lat), list(d), backend, system],
                              sort_keys=True)
        if memo_key not in _LIVE_MEMO:   # same inputs -> same deterministic simulation
            _LIVE_MEMO[memo_key] = run_astrasim(name, bytes, npus, topology, bw, lat, d, backend=backend,
                                                system=system, timeout_s=timeout_s)
        out = copy.deepcopy(_LIVE_MEMO[memo_key])
        out["warnings"] = []
        if out["simulated_bytes"] != float(bytes):
            out["warnings"].append(f"ASTRA-sim simulated {out['simulated_bytes']} B (a multiple of {npus}), "
                                   f"not {bytes:g} B ({(out['simulated_bytes'] - bytes) / bytes:+.2%})")
        return out
    if system is not None:
        raise ValueError("a custom ASTRA-sim system config needs a live run; the cache holds "
                         "SINGLE_CHUNK_SYSTEM results only")
    out = cached_time(name, bytes, npus, topology, bw, lat, d, backend=backend, cache=cache)
    if run:
        out["warnings"].insert(0, f"ASTRA-sim not installed at {install_prefix()}: cached sweep "
                                  f"interpolated instead of a live run")
    return out


# --------------------------------------------------------------------------------------
# From the hardware spec
# --------------------------------------------------------------------------------------

def modelled_links_per_chip(topology: str, chips: int) -> int:
    """Links per chip in this module's network models for a system of ``chips`` chips:
    one into a switch, two ring neighbours, two per torus axis (each mesh axis also has
    two, edges aside), one per peer when fully connected (chips - 1)."""
    _check_topology(topology)
    if topology == "fully_connected":
        return int(chips) - 1
    return {"switch": 1, "ring": 2, "torus2d": 4, "torus3d": 6, "mesh2d": 4}[topology]


def link_params(spec: Any, npus: int, chips: Optional[int] = None) -> Tuple[float, float]:
    """(link_bandwidth_bytes_per_s, link_latency_s) for this module from a
    ``spec.Interconnect`` (or a ``spec.SystemSpec``, which also gives ``chips``):
    ``link_bandwidth_bytes_per_s`` is one physical link, one direction; ``links_per_chip``;
    ``latency_us`` is one link traversal.

    A chip's physical links are bundled evenly into the links the topology model has, for
    the whole system: an H100's 18 NVLinks at 25 GB/s become its one 450 GB/s link into the
    NVSwitch fabric; on a fully connected system of ``chips`` chips each pair gets
    links_per_chip / (chips - 1) links, whatever the collective's ``npus`` (Gaudi 3: 21
    ports over 7 peers = 3 x 25 GB/s = 75 GB/s per pair, also for a TP=4 group). A
    collective over a subset of a torus gets the same per-link figures; its shape is
    passed as ``dims``. Missing numbers or links that do not split evenly raise."""
    ic = getattr(spec, "interconnect", spec)
    chips = getattr(spec, "chips", None) if chips is None and hasattr(spec, "interconnect") else chips
    if getattr(ic, "topology", None) is None:
        raise ValueError("interconnect topology not stated")
    topo = _check_topology(ic.topology)
    bw = getattr(ic, "link_bandwidth_bytes_per_s", None)
    links = getattr(ic, "links_per_chip", None)
    lat_us = getattr(ic, "latency_us", None)
    if not bw or bw <= 0:
        raise ValueError("interconnect link_bandwidth (one link, one direction) not stated")
    if not links:
        raise ValueError("interconnect links_per_chip not stated: needed to bundle links into the topology model")
    if lat_us is None:
        raise ValueError("interconnect latency_us (one link traversal) not stated: a collective time needs it")
    if topo == "fully_connected":
        if not chips or chips < 2:
            raise ValueError("fully connected: the system's chip count is needed (links per pair = "
                             "links_per_chip / (chips - 1)); pass chips= or a SystemSpec")
        if npus > chips:
            raise ValueError(f"collective over {npus} chips in a {chips}-chip system")
    model = modelled_links_per_chip(topo, chips or npus)
    if links % model:
        raise ValueError(f"{links} links per chip do not split evenly over the {model} links per chip "
                         f"that the {topo} model has")
    return preserve(bw) * links / model, float(lat_us) * 1e-6


def interconnect_args(spec: Any, npus: int, chips: Optional[int] = None) -> Dict[str, Any]:
    """Keyword arguments for :func:`collective_time` / :func:`alpha_beta_time` from a
    ``spec.Interconnect`` or ``spec.SystemSpec``, for a collective over ``npus`` chips:
    ``collective_time(op, n, npus, **interconnect_args(hw.system, npus))``.
    ``Interconnect.dims`` is used when it describes exactly these chips; a collective over
    a subset of a torus/mesh must pass its own ``dims`` (its shape depends on placement)."""
    bw, lat = link_params(spec, npus, chips)
    ic = getattr(spec, "interconnect", spec)
    dims = getattr(ic, "dims", None)
    if dims:
        dims = tuple(int(k) for k in dims)
        if math.prod(dims) != npus:
            raise ValueError(f"interconnect dims {dims} describe {math.prod(dims)} chips, the collective spans "
                             f"{npus}: pass the group's own dims")
    return {"topology": ic.topology, "link_bandwidth_bytes_per_s": bw, "link_latency_s": lat,
            "dims": dims or None}


def provenance() -> Dict[str, Any]:
    """Platform facts recorded next to generated data."""
    return {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": platform.platform(), "python": sys.version.split()[0],
            "host_cpus": os.cpu_count()}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "write-et":
        _write_et_main(sys.argv[2])
    else:
        sys.exit("usage: python -I astrasim.py write-et spec.json")

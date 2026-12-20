"""Opt-in per-op fixed cost for a hardware sequencer, in cycles (options.kernel_dispatch_cycles).

The B300 run (validation/gpu_blackwell/RESULTS.md section 4) showed that per-kernel fixed cost, not bytes or FLOPs,
sets every small kernel. On the GPU presets that cost is ComputeUnit.min_kernel_us (an overlap floor,
t = max(t0, modelled), which fit the B300 best). On our die it is additive: each op waits for the sequencer.

Hand derivation for the in-order sequencer, cycles of the unit clock:
* issue: done-to-start handshake across the die. The done/start wires span the 7.25 mm quadrant-controller distance,
  about 1 ns each way with repeaters (1 cycle each); a 3-level AND-tree barrier over the 8 arrays adds 2 cycles. Total
  4. The descriptor (8 x 32-bit words) is prefetched into shadow registers behind the previous op: 0 exposed. A naive
  fetch-then-start sequencer exposes 8 + 8 more (issue 20).
* vector_fill: a dependent op on the vector bank refills its FMA pipeline, 3-4 stages (FPnew FMA latency): 4.
  The array's fill and drain (m + n + k - 2) is already charged by the mapper, so it is not added here.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

_CFG: Optional[dict] = None


def configure(hw, spec: Optional[Mapping[str, Any]]):
    global _CFG
    if not spec:
        _CFG = None
        return
    spec = dict(spec)
    units = {u.name: float(u.freq_ghz) for u in hw.compute}
    vec = {u.name for u in hw.compute if u.kind in ("vector", "scalar")}
    _CFG = {"issue": float(spec.get("issue", 0.0)), "vector_fill": float(spec.get("vector_fill", 0.0)),
            "ghz": units, "vector_units": vec, "default_ghz": min(units.values()) if units else 1.0}


def active() -> bool:
    return _CFG is not None


def _units(terms) -> set:
    return {k.split(":")[1] for k in terms if isinstance(k, str) and k.startswith("compute:") and k.count(":") >= 1}


def seconds(terms, f: float = 1.0) -> float:
    """Fixed time of one kernel with these terms at clock factor f."""
    if _CFG is None:
        return 0.0
    us = _units(terms)
    ghz = min((_CFG["ghz"][u] for u in us if u in _CFG["ghz"]), default=_CFG["default_ghz"])
    cyc = _CFG["issue"] + (_CFG["vector_fill"] if us & _CFG["vector_units"] else 0.0)
    return cyc / (ghz * 1e9 * (f or 1.0))

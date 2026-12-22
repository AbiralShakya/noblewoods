"""Opt-in clock gating of the matrix arrays (``hardware.logic.array_clock_gating``).

VLSR charges each array's routed idle capture (valid held, zero operands: the clock tree and every flop's
clock pin) for every cycle of the step, busy or not (``logic.powered_idle_w``, energy key ``clock:<matrix unit>``).
With this option the gateable part of that power is paid in full only on cycles the array has valid data, and at
the measured gated residual otherwise.

Declaration::

    hardware:
      logic:
        array_clock_gating:
          granularity: pe              # pe: one gate per PE's flop cluster, busy = the kernel's array term;
                                       # array: one gate per array, busy = every kernel that uses the array
          gateable_fraction: 0.93      # share of the array idle capture under the gates (routed blocks; not the
                                       # analytic top-level tree and edge registers, which stay ungated)
          enabled_fj_per_cycle: 1124.7 # per gated cluster, clock passing (gate + local tree + flops), transistor level
          gated_fj_per_cycle: 132.5    # per gated cluster, enable low (includes the gate's own 5.3 fJ)
          gates: 49152                 # clock gates on the die
          area_um2_per_gate: 4.0       # CLKGATETST_X1
          leakage_w_per_gate: 5.9e-8   # optional, added to the matrix unit's leakage
          source: "..."

Model (each rule a policy of this option, reported under ``Report.options['array_clock_gating']``):

1. **Activity.** An array has valid data for the scheduled ``compute:<matrix unit>`` time of each kernel; the busy
   fraction is that sum over the step (capped at 1). Fill, drain and partial occupancy inside a kernel count as
   busy (an upper bound on clocked cycles).
2. **Energy.** ``clock = E_idle x [g x (b + (1 - b) x r) + (1 - g)]`` with ``b`` the busy fraction, ``g`` the
   gateable fraction and ``r = gated / enabled`` from the transistor-level measurement. The gated residual includes
   the gate's own clock load, so the enable logic's clock cost is inside ``r``. Leakage is unchanged (charged
   elsewhere); the gate's leakage is in the measured residual.
3. **Silicon.** ``gates x area_um2_per_gate`` is added to the logic area estimate.
4. **Not modeled.** The cooler die (less clock power, so less leakage at the HotSpot temperature) is not fed back;
   the enable timing (one cycle ahead of valid) is assumed met.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

from vlsr.spec import check_option

LAST: Dict[str, Any] = {}
_REQ = ("granularity", "gateable_fraction", "enabled_fj_per_cycle", "gated_fj_per_cycle", "gates",
        "area_um2_per_gate", "source")


def parse(spec: Mapping[str, Any] | None) -> Dict[str, Any] | None:
    if not spec:
        return None
    check_option(spec, "logic.array_clock_gating", (*_REQ[1:-1], "leakage_w_per_gate"))
    missing = [k for k in _REQ if k not in spec]
    if missing:
        raise ValueError(f"logic.array_clock_gating needs {', '.join(missing)}")
    extra = set(spec) - set(_REQ) - {"leakage_w_per_gate"}
    if extra:
        raise ValueError(f"logic.array_clock_gating: unknown key(s) {sorted(extra, key=str)}")
    c = dict(spec)
    if c["granularity"] not in ("pe", "array"):
        raise ValueError(f"logic.array_clock_gating.granularity must be pe or array, got {c['granularity']!r}")
    if not 0 <= float(c["gateable_fraction"]) <= 1:
        raise ValueError("logic.array_clock_gating.gateable_fraction must be in [0, 1]")
    if not 0 < float(c["gated_fj_per_cycle"]) <= float(c["enabled_fj_per_cycle"]):
        raise ValueError("logic.array_clock_gating: need 0 < gated_fj_per_cycle <= enabled_fj_per_cycle")
    if int(c["gates"]) <= 0 or float(c["area_um2_per_gate"]) < 0:
        raise ValueError("logic.array_clock_gating: gates must be positive and area nonnegative")
    if float(c.get("leakage_w_per_gate", 0.0)) < 0:
        raise ValueError("logic.array_clock_gating.leakage_w_per_gate must be nonnegative")
    return c


def gated_clock_energy(e_idle: float, busy_fraction: float, cfg: Mapping[str, Any]) -> float:
    b = min(1.0, max(0.0, busy_fraction))
    g = float(cfg["gateable_fraction"])
    r = float(cfg["gated_fj_per_cycle"]) / float(cfg["enabled_fj_per_cycle"])
    return e_idle * (g * (b + (1.0 - b) * r) + (1.0 - g))


def apply(energy: Dict[str, float], all_terms: Sequence[Mapping[str, float]], span: float, unit: str,
          cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Rewrite ``energy['clock:<unit>']`` in place from the schedule's busy time. Returns a summary."""
    key = f"clock:{unit}"
    if cfg.get("granularity") == "array":
        # Coarse gating: an array's clock runs for the whole of every kernel that uses it, and stops only during
        # kernels with no array work (the gate sits at the array's clock root, enable = kernel uses the array).
        busy = sum(max([v for k, v in t.items() if k != "memory_completion"] + [0.0]) + t.get("memory_completion", 0.0)
                   for t in all_terms if t.get(f"compute:{unit}", 0.0) > 0)
    else:
        busy = sum(t.get(f"compute:{unit}", 0.0) for t in all_terms)
    b = min(1.0, busy / span) if span > 0 else 0.0
    old = energy.get(key, 0.0)
    energy[key] = gated_clock_energy(old, b, cfg)
    LAST.clear()
    LAST.update(dict(unit=unit, busy_s=busy, span_s=span, busy_fraction=b, clock_j_ungated=old,
                     clock_j_gated=energy[key], gates=int(cfg["gates"]),
                     area_mm2=int(cfg["gates"]) * float(cfg["area_um2_per_gate"]) * 1e-6,
                     ratio_gated=float(cfg["gated_fj_per_cycle"]) / float(cfg["enabled_fj_per_cycle"]),
                     gateable_fraction=float(cfg["gateable_fraction"]), source=cfg["source"]))
    return dict(LAST)

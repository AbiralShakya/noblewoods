"""Opt-in array power modes beyond clock gating (``hardware.logic.array_power_modes``), used with
``hardware.logic.array_clock_gating``. Two strategies for the cycles an array has no work, compared on one schedule:

* ``race_to_idle``: the array runs at the nominal clock and voltage while it has data, is clock-gated otherwise, and
  is **power-gated** over every idle stretch longer than ``t_breakeven_s``; its supply is restored
  ``wake_s`` ahead of the next busy kernel (the schedule is static, so the wake is hidden and costs no time). A gated
  stretch saves the array's leakage times ``(1 - off_ratio)`` and pays one wake, ``E_wake = P_leak x t_breakeven``
  (the definition of the break-even time). Its clock is off for the stretch.
* ``dvfs``: inside every kernel whose array work is not on the critical path (``compute:<mxu>`` shorter than the
  kernel), the array runs slower, at ``f' = f x busy / duration`` and the lowest voltage whose delay meets it
  (alpha-power law ``d(V) ~ V / (V - Vt)^alpha``, floored at ``v_min``), so it finishes exactly when the kernel does.
  Its MAC, weight-load and clock energy scale as ``(V'/V)^2`` (the clock's cycles fall by f'/f, but its duration
  rises by the same factor). Its leakage scales as ``exp(-sigma (V - V') / (n v_T))`` during the kernel. Kernels
  with no array work stay clock-gated, as in race-to-idle; no power gating.

Neither changes the step: the array is never made the kernel's bound.

Declaration::

    hardware:
      logic:
        array_power_modes:
          mode: race_to_idle | dvfs
          t_breakeven_s: 3.27e-7     # power gating: measured header break-even
          wake_s: 3.1e-7
          off_ratio: 6.0e-4          # gated leakage / on leakage
          header_area_um2_per_array: 80
          v_nom: 1.1
          vt: 0.35
          alpha: 1.3
          v_min: 0.7
          dibl_sigma: 0.1
          n_vt: 0.039                # n x kT/q at the junction, V
          source: "..."
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

from vlsr.spec import check_option

LAST: Dict[str, Any] = {}
_REQ = ("mode", "t_breakeven_s", "wake_s", "off_ratio", "header_area_um2_per_array", "v_nom", "vt", "alpha",
        "v_min", "dibl_sigma", "n_vt", "source")


def parse(spec):
    if not spec:
        return None
    check_option(spec, "logic.array_power_modes", _REQ[1:-1])
    missing = [k for k in _REQ if k not in spec]
    if missing:
        raise ValueError(f"logic.array_power_modes needs {', '.join(missing)}")
    if set(spec) - set(_REQ):
        raise ValueError(f"logic.array_power_modes: unknown key(s) {sorted(set(spec) - set(_REQ), key=str)}")
    if spec["mode"] not in ("race_to_idle", "dvfs"):
        raise ValueError("logic.array_power_modes.mode must be race_to_idle or dvfs")
    if not 0 < float(spec["vt"]) < float(spec["v_min"]) <= float(spec["v_nom"]):
        raise ValueError("logic.array_power_modes: need 0 < vt < v_min <= v_nom")
    if not float(spec["n_vt"]) > 0:
        raise ValueError("logic.array_power_modes.n_vt must be positive")
    for key in ("t_breakeven_s", "wake_s", "off_ratio", "header_area_um2_per_array"):
        if float(spec[key]) < 0:
            raise ValueError(f"logic.array_power_modes.{key} must be nonnegative")
    return dict(spec)


def delay(v, c):
    return v / (v - float(c["vt"])) ** float(c["alpha"])


def voltage_for_slowdown(s, c):
    """Lowest V in [v_min, v_nom] with delay(V) <= delay(v_nom) / s, for s = f'/f in (0, 1]."""
    v0, lo = float(c["v_nom"]), float(c["v_min"])
    target = delay(v0, c) / max(s, 1e-9)
    if delay(lo, c) <= target:
        return lo
    hi = v0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if delay(mid, c) <= target else (mid, hi)
    return hi


def leak_scale(v, c):
    return math.exp(-float(c["dibl_sigma"]) * (float(c["v_nom"]) - v) / float(c["n_vt"]))


def idle_stretches(durs: Sequence[float], busy: Sequence[float]):
    """Serial schedule: each kernel's array is busy first, then idle; idle tails and array-free kernels merge."""
    out, run = [], 0.0
    for d, b in zip(durs, busy):
        if b > 0:
            if run > 0:
                out.append(run)
            run = max(0.0, d - b)
        else:
            run += d
    if run > 0:
        out.append(run)
    return out


def apply(energy: Dict[str, float], kernel_energy: Sequence[Mapping[str, float]], durs: Sequence[float],
          all_terms: Sequence[Mapping[str, float]], span: float, unit: str, leak_w: float,
          clock_w_ungated: float, gate_ratio: float, gateable: float, arrays: int, cfg: Mapping[str, Any]):
    """Rewrite energy['clock:<unit>'], energy['compute:<unit>'] and energy['static'] in place."""
    busy = [t.get(f"compute:{unit}", 0.0) for t in all_terms]
    ck, mac = f"clock:{unit}", f"compute:{unit}"
    tb, off = float(cfg["t_breakeven_s"]), float(cfg["off_ratio"])
    old = {k: energy.get(k, 0.0) for k in (ck, mac, "static")}
    p_g = clock_w_ungated * gateable                    # gateable clock power, all arrays
    p_ng = clock_w_ungated - p_g
    idle_total = max(0.0, span - sum(busy))
    summary = dict(mode=cfg["mode"], busy_s=sum(busy), span_s=span, idle_s=idle_total)
    if cfg["mode"] == "race_to_idle":
        st = idle_stretches(durs, busy)
        long_ = [s for s in st if s > tb]
        gated_long = sum(long_)
        clock = p_ng * span + p_g * (sum(busy) + gate_ratio * (idle_total - gated_long))
        saved_leak = leak_w * (1 - off) * gated_long - len(long_) * leak_w * tb
        energy[ck] = clock
        energy["static"] = old["static"] - max(0.0, saved_leak)
        summary.update(stretches=len(st), gated_stretches=len(long_), power_gated_s=gated_long,
                       leak_saved_j=max(0.0, saved_leak), wakes=len(long_), waiting_saves_w=leak_w * (1 - off))
    else:
        clock = p_ng * span + p_g * gate_ratio * idle_total
        d_mac = d_leak = 0.0; vs = []
        for d, b, e in zip(durs, busy, kernel_energy):
            if b <= 0:
                continue
            s = min(1.0, b / d) if d > 0 else 1.0
            v = voltage_for_slowdown(s, cfg); r2 = (v / float(cfg["v_nom"])) ** 2
            clock += p_g * b * r2                                      # busy cycles at V', stretched to d
            # the stretched part of the kernel is no longer idle: remove its gated residual charged above
            clock -= p_g * gate_ratio * (d - b)
            d_mac += e.get(mac, 0.0) * (r2 - 1.0)
            d_leak += leak_w * d * (leak_scale(v, cfg) - 1.0)
            vs.append((v, d))
        energy[ck] = clock
        energy[mac] = old[mac] + d_mac
        energy["static"] = old["static"] + d_leak
        summary.update(mean_v=(sum(v * d for v, d in vs) / sum(d for _, d in vs)) if vs else None,
                       mac_saved_j=-d_mac, leak_saved_j=-d_leak)
    summary.update({f"{k}_old_j": v for k, v in old.items()},
                   **{f"{k}_new_j": energy.get(k, 0.0) for k in (ck, mac, "static")},
                   header_area_mm2=arrays * float(cfg["header_area_um2_per_array"]) * 1e-6)
    LAST.clear(); LAST.update(summary)
    return summary

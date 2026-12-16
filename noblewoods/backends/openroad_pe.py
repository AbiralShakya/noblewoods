"""OpenROAD backend: MAC-array energy/area from our own RTL placed and routed with OpenROAD.

Numbers come from data/openroad/<platform>_characterization.json, which
physical/openroad/scripts/collect.py builds from routed designs (OpenROAD-flow-scripts,
OpenRCX parasitics) and gate-level switching activity on real Qwen3-0.6B operands or uniform
random operands. Nothing here is typed in: if a platform/format/activity was not run, the
functions raise when required characterization is unavailable.

Public functions (for the evaluator / presets). `pe` selects the PE micro-architecture where a
format has more than one: "single_cycle" (multiply and accumulate in one cycle: the INT8 MAC, or for
FP a HardFloat fused multiply-add) or "pipelined" (ML-accelerator style: multiply, then a separately
rounded FP32 add in the next stage). With two variants and no `pe`, the functions raise.

  load_pe_characterization(platform, fmt, activity="real", pe=None) -> dict
      energy_pj_per_mac      energy per MAC of one PE inside the largest characterized array,
                             total power (dynamic + leakage) / (PEs * f) at the stated clock
      energy_pj_per_mac_dynamic, leakage_uw_per_pe, area_um2_per_pe (placed core area per PE
      at the routed utilization), area_um2_per_pe_cells (standard-cell area only), fmax_ghz,
      freq_ghz (clock the energy was measured at), array (rows, cols), parasitics, source, and,
      where measured, weight_shift_pj_per_pe (energy per PE per shadow-chain shift: an R x C
      weight tile load costs about R*C*R times this, plus the unmeasured swap)

  array_estimate(platform, fmt, rows, cols, freq_ghz, activity="real", pe=None) -> dict
      area_mm2, energy_pj_per_mac, leakage_w, fmax_ghz, source, extrapolated (bool),
      fit_max_rel_error (when a fit was used)

  python -m noblewoods.backends.openroad_pe emit-yaml --platform nangate45 --fmt int8 \
         --array 256x256 --freq-ghz 0.6 [--activity real] [--pe pipelined]
      prints a ComputeUnit YAML fragment (noblewoods/spec.py) with the sources.

Energy at a clock other than the measured one: dynamic energy per MAC is taken as
frequency-independent and leakage is charged per unit time, E(f) = E_dyn + P_leak / (PEs * f).
This is only valid for clocks the routed design meets: freq_ghz above fmax raises.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from noblewoods._resources import resource_path

DATA_DIR = resource_path("data", "openroad")
ACTIVITIES = ("real", "random")


class CharacterizationMissing(KeyError):
    """The requested platform/format/activity has no OpenROAD characterization on disk."""


@lru_cache(maxsize=None)
def _load(platform: str, data_dir: Optional[str] = None) -> Dict[str, Any]:
    path = Path(data_dir or DATA_DIR) / f"{platform}_characterization.json"
    if not path.exists():
        raise CharacterizationMissing(
            f"no OpenROAD characterization for platform {platform!r} ({path} missing); "
            "supply a routed characterization table")
    table = json.loads(path.read_text())
    identity = table.get("platform") if isinstance(table, dict) else None
    if identity != platform:
        raise ValueError(f"OpenROAD table {path.name}: expected {platform!r}, got {identity!r}")
    return table


# PE micro-architectures. "single_cycle": multiply and accumulate in one cycle (INT8 MAC; for FP a
# HardFloat fused multiply-add). "pipelined": ML-accelerator style, multiply then a separately
# rounded FP32 add in the next stage (data keys "<fmt>ma").
PE_VARIANTS = ("single_cycle", "pipelined")


def _data_key(fmt: str, pe: str) -> str:
    return fmt if pe == "single_cycle" else fmt + "ma"


def _resolve_pe(d: Dict[str, Any], platform: str, fmt: str, pe: Optional[str]) -> str:
    have = [v for v in PE_VARIANTS if _data_key(fmt, v) in d["formats"]]
    if not have:
        raise CharacterizationMissing(
            f"platform {platform!r} has no characterization for format {fmt!r}; have "
            f"{sorted(d['formats'])} (keys ending in 'ma' are the pipelined PEs)")
    if pe is None:
        if len(have) > 1:
            raise ValueError(f"{platform}/{fmt} has PE variants {have}: pass pe= explicitly "
                             "(the energies differ by about 2x, so there is no default)")
        return have[0]
    if pe not in PE_VARIANTS:
        raise ValueError(f"pe must be one of {PE_VARIANTS}, got {pe!r}")
    if pe not in have:
        raise CharacterizationMissing(f"{platform}/{fmt}: no {pe!r} PE characterized; have {have}")
    return pe


def _fmt_block(platform: str, fmt: str, data_dir: Optional[str], pe: Optional[str] = None) -> Dict[str, Any]:
    d = _load(platform, data_dir)
    return d["formats"][_data_key(fmt, _resolve_pe(d, platform, fmt, pe))]


def _source(d: Dict[str, Any], what: str) -> str:
    p = d.get("provenance", {})
    return (f"OpenROAD P&R ({what}); {p.get('flow', 'OpenROAD-flow-scripts')} image "
            f"{p.get('orfs_image', '?')}, OpenROAD {p.get('openroad_version', '?')}, "
            f"Yosys {p.get('yosys_version', '?')}; data/openroad/{d.get('platform')}_characterization.json")


def load_pe_characterization(platform: str, fmt: str, activity: str = "real",
                             data_dir: Optional[str] = None, pe: Optional[str] = None) -> Dict[str, Any]:
    if activity not in ACTIVITIES:
        raise ValueError(f"activity must be one of {ACTIVITIES}, got {activity!r}")
    d = _load(platform, data_dir)
    variant = _resolve_pe(d, platform, fmt, pe)
    blk = _fmt_block(platform, fmt, data_dir, variant)
    rec = blk.get("per_pe", {}).get(activity)
    if rec is None:
        raise CharacterizationMissing(f"{platform}/{fmt}: no '{activity}' activity characterization")
    out = dict(rec)
    out["pe"] = variant
    out["source"] = _source(d, f"{fmt} {variant} PE, {rec['array'][0]}x{rec['array'][1]} array, {activity} "
                               f"operands, {rec['freq_ghz']:.4g} GHz, {d.get('corner', '?')}; parasitics: "
                               f"{rec.get('parasitics', 'OpenRCX')}")
    return out


def _fit_eval(fit: Dict[str, Any], rows: int, cols: int) -> float:
    """fit: {"terms": ["rc", "c", "1"], "coef": [...]} -> value."""
    basis = {"rc": rows * cols, "c": cols, "r": rows, "1": 1.0}
    return sum(c * basis[t] for t, c in zip(fit["terms"], fit["coef"]))


def _internal_fraction(act: Dict[str, Any]) -> Optional[float]:
    split = act.get("power_w_split")
    if not split:
        return None
    return split["internal"] / (split["internal"] + split["switching"])


def _internal_energy_fit(blk: Dict[str, Any], activity: str, rows: int, cols: int) -> Optional[float]:
    """Cell-internal dynamic energy per cycle, fitted over the same routed arrays and terms."""
    fit = blk["fit"][f"dynamic_energy_pj_per_cycle_{activity}"]
    if not fit.get("points"):
        return None
    basis, values = [], []
    for point in fit["points"]:
        act = blk.get("arrays", {}).get(f"{point['rows']}x{point['cols']}", {}).get("activity", {}).get(activity)
        split = (act or {}).get("power_w_split")
        if not split:
            return None
        per_cycle_pj = act["period_ns"] * 1e3
        if not math.isclose((split["internal"] + split["switching"]) * per_cycle_pj, point["value"], rel_tol=1e-6):
            return None
        basis.append([{"rc": point["rows"] * point["cols"], "c": point["cols"], "r": point["rows"], "1": 1.0}[t]
                      for t in fit["terms"]])
        values.append(split["internal"] * per_cycle_pj)
    # Least squares through the normal equations; the fit has at most a few terms.
    n = len(fit["terms"])
    matrix = [[math.fsum(row[i] * row[j] for row in basis) for j in range(n)]
              + [math.fsum(row[i] * v for row, v in zip(basis, values))] for i in range(n)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda k: abs(matrix[k][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        if not matrix[i][i]:
            return None
        for k in range(n):
            if k != i:
                factor = matrix[k][i] / matrix[i][i]
                matrix[k] = [a - factor * b for a, b in zip(matrix[k], matrix[i])]
    coef = [matrix[i][n] / matrix[i][i] for i in range(n)]
    return _fit_eval({"terms": fit["terms"], "coef": coef}, rows, cols)


def array_estimate(platform: str, fmt: str, rows: int, cols: int, freq_ghz: float,
                   activity: str = "real", data_dir: Optional[str] = None,
                   pe: Optional[str] = None) -> Dict[str, Any]:
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    if freq_ghz <= 0:
        raise ValueError("freq_ghz is required and must be positive")
    if activity not in ACTIVITIES:
        raise ValueError(f"activity must be one of {ACTIVITIES}, got {activity!r}")
    d = _load(platform, data_dir)
    variant = _resolve_pe(d, platform, fmt, pe)
    blk = _fmt_block(platform, fmt, data_dir, variant)
    key = f"{rows}x{cols}"
    measured = blk.get("arrays", {}).get(key)
    act = (measured or {}).get("activity", {}).get(activity) if measured else None
    if measured is not None and act is not None:
        fmax = measured["fmax_ghz"]
        if freq_ghz > fmax * (1 + 1e-9):
            raise ValueError(f"{platform}/{fmt} {key}: {freq_ghz} GHz exceeds routed fmax {fmax:.4g} GHz")
        pes = rows * cols
        e_dyn = act["energy_pj_per_mac_dynamic"]
        p_leak = act["leakage_w"]
        return {
            "area_mm2": measured["area_um2"]["core"] / 1e6,
            "area_mm2_cells": measured["area_um2"]["std_cells"] / 1e6,
            "energy_pj_per_mac": e_dyn + p_leak / (pes * freq_ghz * 1e9) * 1e12,
            "energy_pj_per_mac_dynamic": e_dyn,
            "internal_energy_fraction": _internal_fraction(act),
            "leakage_w": p_leak,
            "fmax_ghz": fmax,
            "extrapolated": False,
            "pe": variant,
            "source": _source(d, f"{fmt} {variant} PE, {key} routed array, {activity} operands; parasitics: "
                                 f"{measured.get('parasitics', 'OpenRCX')}"),
        }
    fit = blk.get("fit", {})
    need = ("core_area_um2", f"dynamic_energy_pj_per_cycle_{activity}", "leakage_w")
    if any(k not in fit for k in need):
        raise CharacterizationMissing(f"{platform}/{fmt}: no {key} run and no fit for {activity} activity")
    if len(fit.get("range", {}).get("sizes", [])) < 2:
        raise CharacterizationMissing(
            f"{platform}/{fmt}: {key} was not routed and only {fit.get('range', {}).get('sizes')} was, "
            "so there is no size fit to evaluate; route more sizes with physical/openroad")
    fmax = fit["fmax_ghz_min"]
    if freq_ghz > fmax * (1 + 1e-9):
        raise ValueError(f"{platform}/{fmt}: {freq_ghz} GHz exceeds the lowest routed fmax {fmax:.4g} GHz "
                         "of the fitted arrays")
    pes = rows * cols
    e_cyc = _fit_eval(fit[f"dynamic_energy_pj_per_cycle_{activity}"], rows, cols)
    p_leak = _fit_eval(fit["leakage_w"], rows, cols)
    rng = fit["range"]
    extrap = not (rng["min"] <= rows <= rng["max"] and rng["min"] <= cols <= rng["max"])
    errs = [fit[k].get("max_rel_error") for k in need]
    err = float("nan") if any(e is None or e != e for e in errs) else max(errs)
    return {
        "area_mm2": _fit_eval(fit["core_area_um2"], rows, cols) / 1e6,
        "area_mm2_cells": (_fit_eval(fit["std_cell_area_um2"], rows, cols) / 1e6
                           if "std_cell_area_um2" in fit else None),
        "energy_pj_per_mac": e_cyc / pes + p_leak / (pes * freq_ghz * 1e9) * 1e12,
        "energy_pj_per_mac_dynamic": e_cyc / pes,
        "internal_energy_fraction": (None if (internal := _internal_energy_fit(blk, activity, rows, cols)) is None
                                     else internal / e_cyc),
        "leakage_w": p_leak,
        "fmax_ghz": fmax,
        "extrapolated": extrap,
        "fit_max_rel_error": err,
        "fit_range": rng,
        "pe": variant,
        "source": _source(d, f"{fmt} {variant} PE, linear fit over routed {rng['sizes']} arrays, {activity} operands"
                             + (f" (parasitics: {', '.join(f'{k} {v}' for k, v in rng['parasitics'].items())})"
                                if rng.get("parasitics") else "")
                             + ("; EXTRAPOLATED beyond the characterized sizes" if extrap else "")),
    }


def emit_yaml(platform: str, fmt: str, rows: int, cols: int, freq_ghz: float, activity: str = "real",
              name: Optional[str] = None, data_dir: Optional[str] = None, pe: Optional[str] = None) -> str:
    """ComputeUnit YAML fragment. Per the spec contract, `source` covers every numeric field
    except those listed under `assumptions` (the clock, which is the caller's choice, and any
    number that comes from extrapolating the size fit)."""
    est = array_estimate(platform, fmt, rows, cols, freq_ghz, activity, data_dir, pe)
    d = _load(platform, data_dir)
    nm = name or f"mxu_{fmt}_{rows}x{cols}" + ("_pipelined" if est["pe"] == "pipelined" else "")
    src = est["source"].replace('"', "'")
    assumptions = {
        "freq_ghz": (f"Clock chosen by the caller of emit-yaml, not measured at this value: the routed "
                     f"{fmt} design(s) close timing up to {est['fmax_ghz']:.4g} GHz at {d.get('corner', '?')}; "
                     "energy is re-evaluated here as E_dyn + P_leak/(PEs*f). To replace: route the array with "
                     "this clock as the flow target."),
    }
    if est["extrapolated"]:
        rng = est["fit_range"]
        err = est["fit_max_rel_error"]
        err_txt = (f"in-sample max relative error {err:.3g}" if err == err else
                   "in-sample max relative error unavailable")
        why = (f"Linear least-squares fit (terms rows*cols and cols) over routed {', '.join(rng['sizes'])} slices, "
               f"evaluated at {rows}x{cols}, outside the routed range; {err_txt}. "
               "Does not capture clock-tree depth or global-wire growth beyond "
               f"{rng['max']}x{rng['max']}. To replace: route a >= 64x64 slice (or the full array) with "
               "physical/openroad.")
        for f in ("energy_pj_per_mac", "area_mm2", "leakage_w"):
            assumptions[f] = why
    lines = [
        f"# generated by: python -m noblewoods.backends.openroad_pe emit-yaml --platform {platform} "
        f"--fmt {fmt} --pe {est['pe']} --array {rows}x{cols} --freq-ghz {freq_ghz} --activity {activity}",
        f"# extrapolated: {str(est['extrapolated']).lower()}"
        + (f" (size fit over {est['fit_range']['sizes']}, max in-sample relative error "
           f"{est['fit_max_rel_error']:.3g})" if "fit_max_rel_error" in est and est["fit_max_rel_error"] == est["fit_max_rel_error"]
           else (f" (size fit over {est['fit_range']['sizes']}, residual unavailable)" if "fit_max_rel_error" in est else "")),
        f"- name: {nm}",
        "  kind: systolic",
        "  count: 1",
        f"  shape: [{rows}, {cols}]",
        f"  freq_ghz: {freq_ghz}",
        "  dataflow: weight_stationary",
        # nw_sa_pe double-buffers weights (shadow chain loads during compute) but swaps with a broadcast,
        # so each fold still fills and drains the array: spec's "double_buffered"
        "  fold_pipelining: double_buffered",
        f"  macs_per_pe_per_cycle: {{{fmt}: 1}}",
        f"  energy_pj_per_mac: {{{fmt}: {est['energy_pj_per_mac']:.6g}}}",
        f"  area_mm2: {est['area_mm2']:.6g}",
        f"  leakage_w: {est['leakage_w']:.6g}",
        f"  source: \"{src}\"",
        "  assumptions:",
    ]
    for k, v in assumptions.items():
        lines.append(f"    {k}: \"{v.replace(chr(34), chr(39))}\"")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m noblewoods.backends.openroad_pe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit-yaml", help="print a ComputeUnit YAML fragment")
    e.add_argument("--platform", required=True)
    e.add_argument("--fmt", required=True)
    e.add_argument("--array", required=True, help="ROWSxCOLS, e.g. 256x256")
    e.add_argument("--freq-ghz", type=float, required=True)
    e.add_argument("--activity", default="real", choices=ACTIVITIES)
    e.add_argument("--name", default=None)
    e.add_argument("--pe", default=None, choices=PE_VARIANTS,
                   help="PE micro-architecture; required when the format has more than one")
    s = sub.add_parser("show", help="print the per-PE characterization")
    s.add_argument("--platform", required=True)
    s.add_argument("--fmt", required=True)
    s.add_argument("--activity", default="real", choices=ACTIVITIES)
    s.add_argument("--pe", default=None, choices=PE_VARIANTS)
    a = ap.parse_args(argv)
    if a.cmd == "emit-yaml":
        r, c = (int(v) for v in a.array.lower().split("x"))
        sys.stdout.write(emit_yaml(a.platform, a.fmt, r, c, a.freq_ghz, a.activity, a.name, pe=a.pe))
    else:
        print(json.dumps(load_pe_characterization(a.platform, a.fmt, a.activity, pe=a.pe), indent=1))


if __name__ == "__main__":
    main()

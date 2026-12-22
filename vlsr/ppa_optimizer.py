"""PPA optimizer over stored VLSR per-op ledgers: search and root-finding only (no LLM, no simulator run).

THE MODEL (every approximation stated)
--------------------------------------
Base ledgers (stored evaluator runs, per op: time_s, terms_s, energy_by_component, bytes). They are not part of the
distribution: the folder that holds them is named by the VLSR_PPA_LEDGERS environment variable (default: the
data/ppa_ledgers folder of the checkout), and without them every function here that needs one raises
``LedgersUnavailable``:
  * ``redesign``   dossier/data/mbu_ops_pf_b{1,16}.json        (Gated DeltaNet state on the vector lanes)
  * vector class cycles per kernel: qwen4_circuits/data/vclass_prof_eng_b{1,16}.json (div and cast shares)
A design re-times every op of the base:
  time(op) = max over its terms of the scaled term + memory_completion            (the evaluator's own per-op rule)
  * compute:mxu            x 8 / arrays                     (A1: array time scales as 1/count; no other limit moves)
  * compute:vpu            split by the op's class cycles into divide, casts and the rest:
                           rest x 1/vl; casts x 1/vl, or 0 with operand-port converters (A2: casts leave the lanes);
                           divide x (iterative 64 units at 12 cycles = 5.33 results/cycle x vl) / (divider rate):
                           pipelined n units = n results/cycle (A3: divide time is issue-rate bound)
  * logic_ingress:vpu      x 1/vl                           (A4: operand ports scale with the lanes)
  * link:logic_controller_to_bank x 2 with the shielded low-swing bus (A6: shields halve the tracks)
  * everything else (HBM, SRAM, attachment) unchanged.
  step = sum of op times (the stored runs' serial schedule; A8: no overlap is modelled)
Energy per step = dynamic events + power x step:
  * dynamic: the base ledger's per-op energy, with link:logic_controller_to_bank x 305/799 for low swing (A9: the
    measured per-bit ratio at equal length)
  * clock: arrays x 3.396 W (always on) or gated: coarse = x (fraction of the step in array kernels),
    per-PE = x (busy + (1 - busy) x 132.5/1124.7)  (A12: ngspice gate measurement; busy from the re-timed ops)
    + vector bank clocks 0.832 W x vl
  * static: HBM standby + refresh 21.59 W + controllers 3.28 W + arrays 0.639 W each + vector 0.0840 W x vl
    (32 four-lane FPnew banks x 0.002625 W, data/openroad/nangate45_fpnew_characterization.json at its corner)
    + SRAM 1.79 W (VTL cell) or x 1.6e-4 (published 1.9 pW/bit low-leakage cell)
    + dividers 0.48 mW and converters 0.05 mW each (A13: array and SRAM leakage at the solved ~40 C, from the b16
    thermal solution; its 0.311 W vector term already held the dividers, converters, exp unit and removed GDN engine)
  * power gating: arrays' leakage and gated-clock residual removed over idle stretches longer than 327 ns, minus one
    wake (8.5 nJ) per stretch (A14: ppa_levers/power_gate.json)
Area (mm^2 over the redesign): vector +11.0 per extra 128 lanes; arrays 57.7 each; divider 0.0373 per unit; converter 0.00414 per unit; per-PE gating 0.196;
  power gating 0.0074; low swing 0 die area (it spends routing tracks).
Constraints: area budget; package power <= 150 W (assumed limit); rule-outs from vlsr.circuit_options (bond and
  microbump links are not in this 2.5D design space: the controller-to-bank wire stays on die; the stacked SRAM is
  priced separately and is a wash at realistic leakage); the recurrent state stays fp32 on the vector lanes.
"""
from __future__ import annotations

import itertools
import json
import math
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vlsr._resources import resource_path

R = Path(os.environ.get("VLSR_PPA_LEDGERS") or resource_path("data", "ppa_ledgers")).expanduser()
BASES = {"redesign": "dossier/data/mbu_ops_pf_b{b}.json"}
CLASSES = "qwen4_circuits/data/vclass_prof_eng_b{b}.json"
P = dict(clock_w_per_array=27.17 / 8, clock_vpu_w=0.832, hbm_static_w=21.592, ctrl_static_w=3.277, array_leak_w=5.114 / 8,
         vpu_leak_w=None, sram_leak_w=1.793, sram_lowleak_factor=1.9e-3 / 11.9, div_leak_w=0.000484,
         cvt_leak_w=0.0000503, gate_ratio=132.5 / 1124.7, pg_breakeven_s=3.27e-7, pg_off=6e-4, pg_wake_j=8.51e-9,
         ls_ratio=305 / 799, iter_div_rate=64 / 12,
         area_vl=11.0, area_array=57.709, area_div=2.39 / 64, area_cvt=0.53 / 128, area_pepg=0.196,
         area_pg=0.0074, power_limit_w=150.0)


def _fpnew_bank_leakage_w() -> float:
    """Vector leakage per 128 lanes: the FPnew bank's own characterized leakage times its 32 four-lane banks."""
    from vlsr.backends.openroad_vector import vector_bank
    bank, _ = vector_bank()
    return bank["leakage_w"] * (128 // bank["vector_lanes"])


P["vpu_leak_w"] = _fpnew_bank_leakage_w()
STATUS_UNC = {"recomputed-and-matches": 0.10, "measured-only": 0.15, "asserted": 0.50, "known-unrealistic": None}


class LedgersUnavailable(FileNotFoundError):
    """The stored per-op ledgers the optimizer re-times are not installed."""

    def __str__(self):
        return str(self.args[0]) if self.args else "the optimizer's stored per-op ledgers are not installed"


def _load(path):
    try:
        return json.loads((R / path).read_text())
    except (FileNotFoundError, NotADirectoryError):
        raise LedgersUnavailable(f"the optimizer's stored per-op ledgers are not installed (no {path}); set "
                                 "VLSR_PPA_LEDGERS to the folder that holds them") from None


@contextmanager
def _constants_restored():
    """Put the model constants back however a search over them ends."""
    keep = dict(P)
    try:
        yield keep
    finally:
        P.update(keep)


@lru_cache(maxsize=None)
def ledger(base: str, b: int):
    """Vectorized ledger: arrays per term, class shares per op."""
    ops = _load(BASES[base].format(b=b))
    cc = _load(CLASSES.format(b=b))
    n = len(ops)
    if not n or not sum(op["time_s"] for op in ops) > 0:
        raise ValueError(f"PPA ledger {base} b{b}: no timed operations")
    keys = ["compute:mxu", "compute:vpu", "logic_ingress:vpu", "logic_ingress:mxu",
            "link:logic_controller_to_bank", "memory:hbm", "other"]
    T = {k: np.zeros(n) for k in keys}
    comp = np.zeros(n); div = np.zeros(n); cast = np.zeros(n)
    e_link = np.zeros(n); e_rest = np.zeros(n)
    for i, op in enumerate(ops):
        t = op.get("terms_s") or {}
        for k, v in t.items():
            if k == "memory_completion":
                comp[i] = v
            elif k in T:
                T[k][i] = v
            else:
                T["other"][i] = max(T["other"][i], v)
        c = cc.get(op["name"])
        if c and c.get("total_cycles"):
            tot = c["total_cycles"]; cl = c["class_cycles"]
            div[i] = cl.get("div", 0.0) / tot
            cast[i] = sum(v for k, v in cl.items() if "to_" in k) / tot
        elif str(op.get("bound_by", "")).endswith(":div"):
            div[i] = 0.92                     # levers_report's default share where no class record exists
        e = op.get("energy_by_component") or {}
        e_link[i] = e.get("link:logic_controller_to_bank", 0.0)
        e_rest[i] = sum(v for k, v in e.items() if k != "link:logic_controller_to_bank")
    times = np.array([op["time_s"] for op in ops])
    serial = np.zeros(n, bool)
    mxu_ph = np.maximum(T["compute:mxu"], T["logic_ingress:mxu"]); vpu_ph = np.maximum(T["compute:vpu"], T["logic_ingress:vpu"])
    both = (T["compute:mxu"] > 0) & (T["compute:vpu"] > 0)
    serial = both & (np.abs(times - comp - (mxu_ph + vpu_ph)) < 1e-12 + 1e-9 * times)
    out = dict(T=T, comp=comp, div=div, cast=cast, e_link=e_link, e_rest=e_rest, n=n, times=times, serial=serial,
               step=float(times.sum()))
    out["resid"] = times - comp - _rule(out, T["compute:mxu"], T["compute:vpu"], T["logic_ingress:vpu"],
                                       T["logic_ingress:mxu"], T["link:logic_controller_to_bank"], T["memory:hbm"])
    return out


def _rule(L, mxu, vpu, ing, ing_m, link, hbm):
    """Per-op time rule (A0): kernels that use both arrays and vector lanes in sequence (the stored time equals the sum
    of the two phases) run their array phase then their vector phase; every other kernel is the max of its terms.
    Whatever the stored time holds beyond this rule is kept as a fixed per-op residual, so the base ledger reproduces
    exactly and only the modelled terms move."""
    T = L["T"]
    mx = np.maximum.reduce([mxu, vpu, ing, ing_m, link, hbm, T["other"]])
    ser = np.maximum(np.maximum(mxu, ing_m) + np.maximum(vpu, ing), np.maximum.reduce([link, hbm, T["other"]]))
    return np.where(L["serial"], ser, mx)


DEFAULT = dict(vl=1, arrays=8, div=0, cvt=0, link="full", gating="none", pg=False, sram="vtl")
MAX_UNITS = 10**9
CHOICES = dict(link=("full", "low"), gating=("none", "coarse", "pe"), pg=(False, True), sram=("vtl", "low"))


def _checked(design: Dict[str, Any]) -> Dict[str, Any]:
    """The full design, or a ValueError naming the field: a misspelt or impossible one must not price as the default."""
    unknown = sorted(set(design) - set(DEFAULT), key=str)
    if unknown:
        raise ValueError(f"PPA design: unknown field {unknown[0]!r} (fields: {', '.join(DEFAULT)})")
    d = {**DEFAULT, **design}
    for key, low in (("vl", 1), ("arrays", 1), ("div", 0), ("cvt", 0)):
        v = d[key]
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < low:
            raise ValueError(f"PPA design: {key} must be a whole number of at least {low}, got {v!r}")
        if v > MAX_UNITS:
            raise ValueError(f"PPA design: {key} is above the {MAX_UNITS:,} units this model covers")
    for key, allowed in CHOICES.items():
        if d[key] not in allowed:
            raise ValueError(f"PPA design: {key} must be one of {', '.join(map(str, allowed))}, got {d[key]!r}")
    return d


def _budget(area_mm2: float) -> float:
    if isinstance(area_mm2, bool) or not isinstance(area_mm2, (int, float, np.number)) or not math.isfinite(area_mm2):
        raise ValueError(f"PPA optimizer: the area budget must be a finite number of mm^2, got {area_mm2!r}")
    return float(area_mm2)


def _infeasible(budget_mm2: float, tried: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """No design meets the constraints: which one binds, and how close the nearest design comes."""
    fits = [ev for ev in tried if ev["area_mm2"] <= budget_mm2 + 1e-9]
    limit = P["power_limit_w"]
    if fits:
        least = min(ev["power_w"] for ev in fits)
        category, reason = "power", (f"no design within {budget_mm2:g} mm^2 meets the {limit:g} W package limit; the "
                                     f"lowest draws {least:.1f} W")
    elif tried:
        least = min(ev["area_mm2"] for ev in tried)
        category, reason = "area", (f"no design fits a budget of {budget_mm2:g} mm^2 over the base; the smallest "
                                    f"considered needs {least:.1f} mm^2")
    else:
        category, reason = "search", "no array count satisfies the search limits (min_arrays, array_choices)"
    return dict(feasible=False, infeasible_category=category, infeasible_reason=reason, budget_mm2=budget_mm2,
                power_limit_w=limit)


def evaluate(design: Dict[str, Any], b: int) -> Dict[str, Any]:
    d = _checked(design)
    L = ledger("redesign", b); T = L["T"]
    vl = d["vl"]
    div_rate_base = P["iter_div_rate"]
    div_rate = d["div"] if d["div"] > 0 else P["iter_div_rate"] * vl
    rest = 1.0 - L["div"] - L["cast"]
    vpu = T["compute:vpu"] * (rest / vl + L["cast"] * (0.0 if d["cvt"] > 0 else 1.0 / vl) + L["div"] * div_rate_base / div_rate)
    mxu = T["compute:mxu"] * 8.0 / d["arrays"]
    ing = T["logic_ingress:vpu"] / vl
    hbm = T["memory:hbm"]
    link = T["link:logic_controller_to_bank"] * (2.0 if d["link"] == "low" else 1.0)
    t = _rule(L, mxu, vpu, ing, T["logic_ingress:mxu"], link, hbm) + L["comp"] + L["resid"]
    step = float(t.sum())
    # energy
    e_dyn = float(L["e_rest"].sum() + L["e_link"].sum() * (P["ls_ratio"] if d["link"] == "low" else 1.0))
    busy = float(mxu.sum()) / step
    f_k = float(t[mxu > 0].sum()) / step
    clk = P["clock_w_per_array"] * d["arrays"]
    g = {"none": 1.0, "coarse": f_k, "pe": busy + (1 - busy) * P["gate_ratio"]}[d["gating"]]
    clk_w = clk * g
    leak_arr = P["array_leak_w"] * d["arrays"]
    static = (P["hbm_static_w"] + P["ctrl_static_w"] + leak_arr + P["vpu_leak_w"] * vl
              + P["sram_leak_w"] * (1.0 if d["sram"] == "vtl" else P["sram_lowleak_factor"])
              + P["div_leak_w"] * d["div"] + P["cvt_leak_w"] * d["cvt"])
    e_time = (clk_w + P["clock_vpu_w"] * vl + static) * step
    pg_saved = 0.0
    if d["pg"]:
        idle = np.where(mxu > 0, t - mxu, t)
        # contiguous idle: sum idle runs between array kernels
        runs, run = [], 0.0
        for has, ti, idl in zip(mxu > 0, t, idle):
            if has:
                run += 0.0
                if run > 0:
                    runs.append(run)
                run = float(idl)
            else:
                run += float(ti)
        if run > 0:
            runs.append(run)
        runs = np.array(runs); long_ = runs[runs > P["pg_breakeven_s"]]
        per_s = leak_arr * (1 - P["pg_off"]) + (clk_w / max(g, 1e-12)) * P["gate_ratio"] * (d["gating"] == "pe")
        pg_saved = float(per_s * long_.sum() - len(long_) * P["pg_wake_j"] * d["arrays"])
        pg_saved = max(0.0, pg_saved)
    E = e_dyn + e_time - pg_saved
    area = (P["area_vl"] * (vl - 1) + P["area_array"] * (d["arrays"] - 8)
            + P["area_div"] * d["div"] + P["area_cvt"] * d["cvt"] + (P["area_pepg"] if d["gating"] == "pe" else 0.0)
            + (P["area_pg"] if d["pg"] else 0.0))
    power = E / step
    numerics_ok, numerics = True, "n/a (state on the vector lanes, fp32)"
    return dict(design=d, tok_s=b / step, j_tok=E / b, area_mm2=area, power_w=power, step_s=step, busy=busy,
                feasible=power <= P["power_limit_w"], numerics_ok=numerics_ok, numerics=numerics,
                parts=dict(dyn=e_dyn / b, clock=clk_w * step / b, static=static * step / b, pg_saved=pg_saved / b))


# ------------------------------------------------------------------ (a) balance
STEPS = dict(vl=(1, 1, 8), arrays=(1, 8, 12), div=(64, 0, 512), cvt=(128, 0, 1024))


def _cost(design):
    return evaluate(design, 1)["area_mm2"] if False else _area(design)


def _area(d):
    return evaluate({**d}, 16)["area_mm2"]


def _moves(d):
    """Single-unit moves: +-1 step of each unit."""
    out = []
    for k, (inc, lo, hi) in STEPS.items():
        for s in (+1, -1):
            v = d[k] + s * inc
            if lo <= v <= hi:
                out.append({**d, k: v})
    return out


def _greedy_fill(d, budget_mm2, b, units=("vl", "div", "cvt", "arrays"), min_arrays=8):
    path = []
    while True:
        cur = evaluate(d, b); best = None
        for k in units:
            inc, lo, hi = STEPS[k]
            nd = {**d, k: d[k] + inc}
            if nd[k] > hi:
                continue
            ev = evaluate(nd, b); da = ev["area_mm2"] - cur["area_mm2"]
            if da <= 0 or not ev["feasible"] or ev["area_mm2"] > budget_mm2 + 1e-9 or ev["tok_s"] <= cur["tok_s"] * (1 + 1e-6):
                continue
            score = (ev["tok_s"] - cur["tok_s"]) / da
            if best is None or score > best[0]:
                best = (score, k, nd, ev)
        if best is None:
            return d, path
        path.append(dict(step=best[1], design=dict(best[2]), tok_s=best[3]["tok_s"], area=best[3]["area_mm2"],
                         marginal_toks_per_mm2=best[0]))
        d = best[2]


def balance(budget_mm2: float, b: int, fixed: Optional[Dict[str, Any]] = None, min_arrays: int = 8,
            array_choices: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Branch on the lumpy unit (array count if allowed), then fill the divisible units (vector lanes in 128-lane
    steps, dividers in 64s, converters in 128s) greedily by marginal tok/s per mm^2, inside the area budget and the
    package power limit. When nothing meets both, the result has ``feasible: False`` with the reason and no design. Default constraint: arrays >= 8, because prefill is array-bound (A16); `min_arrays` lowers it."""
    budget_mm2 = _budget(budget_mm2)
    best, tried = None, []
    arrays = array_choices or [a for a in (6, 7, 8, 9, 10) if a >= min_arrays]
    for A in arrays:
        d = {**DEFAULT, **(fixed or {}), "arrays": A}
        start = evaluate(d, b)
        tried.append(start)
        if not start["feasible"] or start["area_mm2"] > budget_mm2 + 1e-9:
            continue
        d2, path = _greedy_fill(d, budget_mm2, b, min_arrays=min_arrays)
        ev = evaluate(d2, b)
        if best is None or ev["tok_s"] > best["result"]["tok_s"]:
            best = dict(feasible=True, design=d2, result=ev, path=path, branch=dict(arrays=A))
    if best is None:
        return dict(_infeasible(budget_mm2, tried), design=None, result=None, path=[], branch=None, marginal={},
                    greedy_from_redesign=[])
    best["marginal"] = marginals(best["design"], b)
    # the pure greedy path from the redesign (no branching): what marginal analysis alone buys first
    best["greedy_from_redesign"] = _greedy_fill({**DEFAULT, **(fixed or {})}, budget_mm2, b)[1]
    return best


def marginals(d: Dict[str, Any], b: int) -> Dict[str, Any]:
    cur = evaluate(d, b); out = {}
    for k, (inc, lo, hi) in STEPS.items():
        row = {}
        if d[k] + inc <= hi:
            nd = {**d, k: d[k] + inc}
            ev = evaluate(nd, b); da = ev["area_mm2"] - cur["area_mm2"]
            row["add"] = (ev["tok_s"] - cur["tok_s"]) / da if da > 0 else None
        if d[k] - inc >= lo:
            nd = {**d, k: d[k] - inc}
            ev = evaluate(nd, b); da = cur["area_mm2"] - ev["area_mm2"]
            row["remove"] = (cur["tok_s"] - ev["tok_s"]) / da if da > 0 else None
        out[k] = row
    return out


def exhaustive(budget_mm2: float, b: int, fixed: Optional[Dict[str, Any]] = None, min_arrays: int = 8) -> Dict[str, Any]:
    """Coarse-grid exhaustive search (exactness check for the greedy), under the same area and power constraints."""
    budget_mm2 = _budget(budget_mm2)
    best, tried = None, []
    for vl, arrays, div, cvt in itertools.product((1, 2, 3, 4, 5, 6, 7), [a for a in (6, 7, 8, 9) if a >= min_arrays],
                                                  (0, 64, 128, 256), (0, 128, 512)):
        d = {**DEFAULT, **(fixed or {}), "vl": vl, "arrays": arrays, "div": div, "cvt": cvt}
        ev = evaluate(d, b)
        tried.append(ev)
        if ev["feasible"] and ev["area_mm2"] <= budget_mm2 + 1e-9 and (best is None or ev["tok_s"] > best["tok_s"]):
            best = ev
    return best if best is not None else dict(_infeasible(budget_mm2, tried), design=None, tok_s=None, j_tok=None)


# ------------------------------------------------------------------ (b) Pareto
def pareto(b: int, area_cap: float = 60.0) -> List[Dict[str, Any]]:
    rows = []
    for vl, arrays, div, cvt, link, gating, pg, sram in itertools.product(
            (1, 2, 4), (8,), (0, 64, 256), (0, 128), ("full", "low"), ("none", "coarse", "pe"),
            (False, True), ("vtl", "low")):
        d = dict(vl=vl, arrays=arrays, div=div, cvt=cvt, link=link, gating=gating, pg=pg, sram=sram)
        ev = evaluate(d, b)
        if ev["area_mm2"] <= area_cap and ev["feasible"]:
            rows.append(ev)
    front = []
    for r in rows:
        dom = any((o["tok_s"] >= r["tok_s"] and o["j_tok"] <= r["j_tok"] and o["area_mm2"] <= r["area_mm2"]) and
                  (o["tok_s"] > r["tok_s"] or o["j_tok"] < r["j_tok"] or o["area_mm2"] < r["area_mm2"]) for o in rows)
        if not dom:
            front.append(r)
    return sorted(front, key=lambda r: (r["area_mm2"], -r["tok_s"]))


# ------------------------------------------------------------------ (c) targets
NUMBERS = {   # name: (how it enters, registry status)
    "array clock energy per cycle": ("clock", "known-unrealistic"),
    "HBM standby + refresh power": ("hbm_static", "asserted"),
    "SRAM leakage": ("sram_leak", "known-unrealistic"),
    "array leakage": ("array_leak", "measured-only"),
    "HBM + controller pJ per byte (dynamic)": ("dyn", "asserted"),
    "vector lane issue rate": ("vpu_rate", "measured-only"),
    "array MAC rate (tile cadence)": ("mxu_rate", "measured-only"),
    "HBM bandwidth": ("hbm_bw", "asserted"),
}


def _scaled(design, b, which, k):
    """Evaluate with one number scaled by k (energy numbers linear; time numbers through the per-op max)."""
    keep = dict(P)
    try:
        if which == "clock":
            P["clock_w_per_array"] = keep["clock_w_per_array"] * k
        elif which == "hbm_static":
            P["hbm_static_w"] = keep["hbm_static_w"] * k
        elif which == "sram_leak":
            P["sram_leak_w"] = keep["sram_leak_w"] * k
        elif which == "array_leak":
            P["array_leak_w"] = keep["array_leak_w"] * k
        elif which in ("vpu_rate", "mxu_rate", "hbm_bw", "dyn"):
            L = ledger("redesign", b)
            key = {"vpu_rate": "compute:vpu", "mxu_rate": "compute:mxu", "hbm_bw": "memory:hbm"}.get(which)
            if which == "dyn":
                old = L["e_rest"].copy(); L["e_rest"] *= k
                try:
                    return evaluate(design, b)
                finally:
                    L["e_rest"][:] = old
            old = L["T"][key].copy(); L["T"][key] /= k
            try:
                return evaluate(design, b)
            finally:
                L["T"][key][:] = old
        return evaluate(design, b)
    finally:
        P.update(keep)


def targets(design: Dict[str, Any], b: int, tok_s: float, j_tok: float) -> List[Dict[str, Any]]:
    out = []
    for name, (which, status) in NUMBERS.items():
        row = dict(number=name, status=status)
        for metric, target, better in (("tok_s", tok_s, "up"), ("j_tok", j_tok, "down")):
            f = lambda k: _scaled(design, b, which, k)[metric]
            lo, hi = 1e-3, 1e3
            v_lo, v_hi = f(lo), f(hi)
            ok = (min(v_lo, v_hi) <= target <= max(v_lo, v_hi))
            if not ok:
                row[metric] = "cannot be reached by this number alone"
                continue
            a, c = math.log(lo), math.log(hi)
            for _ in range(60):
                m = (a + c) / 2
                vm = f(math.exp(m))
                if (vm - target) * (f(math.exp(a)) - target) <= 0:
                    c = m
                else:
                    a = m
            row[metric] = f"x{math.exp((a + c) / 2):.3g} of today's value"
        out.append(row)
    return out


# ------------------------------------------------------------------ (d) flip points
def flip_points(b: int = 16) -> List[Dict[str, Any]]:
    """For each recommendation, the value of each uncertain constant at which the decision changes."""
    with _constants_restored():
        return _flip_points(b)


def _flip_points(b: int) -> List[Dict[str, Any]]:
    out = []
    # 1 per-PE clock gating vs none: flips when the gate overhead ratio makes it not pay; energy-only
    base = dict(vl=4, div=64, cvt=128)
    e_none = evaluate({**base, "gating": "coarse"}, b)["j_tok"]; e_pe = evaluate({**base, "gating": "pe"}, b)["j_tok"]
    keep = P["gate_ratio"]
    lo, hi = keep, 1.0
    for _ in range(50):
        m = (lo + hi) / 2; P["gate_ratio"] = m
        (lo, hi) = (m, hi) if evaluate({**base, "gating": "pe"}, b)["j_tok"] < e_none else (lo, m)
    P["gate_ratio"] = keep
    out.append(dict(recommendation="per-PE clock gating on top of coarse gating", constant="gated/enabled clock energy ratio",
                    value=keep, flips_at=lo, status="measured-only", band=f"+-{STATUS_UNC['measured-only']*100:.0f} %",
                    robust=lo > keep * 1.15))
    # 2 power gating: flips when wake energy x stretches exceeds leakage saved -> scale wake energy
    keep = P["pg_wake_j"]; e_off = evaluate({**base, "gating": "pe", "pg": False}, b)["j_tok"]
    k = 1.0
    while k < 1e6 and evaluate({**base, "gating": "pe", "pg": True}, b)["j_tok"] < e_off:
        k *= 2; P["pg_wake_j"] = keep * k
    P["pg_wake_j"] = keep
    out.append(dict(recommendation="race-to-idle power gating", constant="wake energy per stretch", value=keep,
                    flips_at=f"> {keep * k / 2:.3g} J (x{k/2:g})", status="measured-only", band="+-15 %", robust=k / 2 > 1.15))
    # 3 low swing vs full swing: energy gain vs the time cost of halved tracks
    r_full = evaluate({**base, "gating": "pe", "link": "full"}, b); r_low = evaluate({**base, "gating": "pe", "link": "low"}, b)
    out.append(dict(recommendation="keep the full-swing controller-to-bank bus (do not switch to shielded low swing)",
                    constant="tracks lost to shields (low swing's 0.382 energy ratio is not the deciding number)",
                    value="half the tracks", effect=dict(d_tok_s_pct=100 * (r_low["tok_s"] / r_full["tok_s"] - 1),
                                                         d_j_pct=100 * (r_low["j_tok"] / r_full["j_tok"] - 1)),
                    flips_at="only if shields cost no signal tracks (e.g. extra routing layers); at any energy ratio the "
                             "halved bandwidth costs more step time than the bus energy saves", status="recomputed-and-matches",
                    band="+-10 %", robust=True))
    return out


# ------------------------------------------------------------------ validation against stored runs
STORED = [  # (name, design, batch, stored tok/s, source tag)
    ("redesign", dict(), 1, 110.67, "pf_b1"), ("redesign", dict(), 16, 185.63, "pf_b16"),
    ("x4 vector lanes", dict(vl=4), 1, 165.47, "vl4_pf_b1"), ("x4 vector lanes", dict(vl=4), 16, 394.36, "vl4_pf_b16"),
    ("4 arrays", dict(arrays=4), 1, 85.32, "a4_pf_b1"), ("4 arrays", dict(arrays=4), 16, 157.87, "a4_pf_b16"),
]


def validate() -> List[Dict[str, Any]]:
    out = []
    for name, d, b, stored, tag in STORED:
        ev = evaluate(d, b)
        out.append(dict(name=name, batch=b, tag=tag, stored=stored, model=ev["tok_s"], err_pct=100 * (ev["tok_s"] / stored - 1)))
    return out

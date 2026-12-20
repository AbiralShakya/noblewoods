"""Opt-in ``levers`` report: which circuit optimization is worth doing for a design, computed deterministically from the
evaluator's stored per-op ledger (``Report.ops`` records: name, time_s, terms_s, bound_by, energy_by_component,
bytes_by_level, start_s) and the run's per-token energy by component, without rerunning the evaluator.

Three parts:

(a) **Limits.** Per kernel, the term that sets its time (the largest of ``terms_s`` other than ``memory_completion``),
    its limit class (compute cycles, memory bandwidth, link bandwidth, operand ingress, unit clock, dependency chain)
    and the slack to the next term. For the step, the serial-schedule gap: the serial sum of kernel times against the
    busiest unit's total (the bound an overlapped schedule would reach).
(b) **Sensitivities.** Exact first-order d ln(tok/s) / d ln(x) and d ln(J/token) / d ln(x) for every circuit-derived
    number x. Energy is linear in each per-event energy (events x energy) and in each power (power x step), so its
    sensitivity is that component's share of the token, plus the time-paid power times the step change. Time
    sensitivity of a term is the time of the kernels it binds, divided by the step, counting only the part above the
    kernel's next term (first order: a tie gives zero for a decrease).
(c) **Candidates.** For the largest terms, the class of circuit change that addresses each, priced from a measured
    circuit library (``LIBRARY`` below, overridable): per-PE clock gating, power gating with break-even, low swing or
    bond, more tracks, a pipelined divider, pipelining a recurrent unit (with
    the loop-length check). Ranking: levers that raise tok/s first, by tok/s gain; then energy-only levers, by J/token.

A ``numerics`` field lists each tensor class's stored format and whether it is verified (a measured run named in the
library), passes static rules (``~/noblewoods-report/numerics/rules.py`` if present, ``check(tensor_class, fmt,
info)``), or is unverified.
"""
from __future__ import annotations

import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

LIBRARY: Dict[str, Any] = {
    "clock": {"ghz": 0.3187},
    "clock_gate": {"enabled_fj": 1124.7, "gated_fj": 132.5, "gateable_fraction": 0.9954, "area_mm2": 0.196,
                   "source": "vlsi_report/scripts/out/clockgate.json (ngspice CLKGATETST_X1 + 98 DFF_X1, TT 27 C)"},
    "power_gate": {"t_breakeven_s": 3.27e-7, "off_ratio": 6.0e-4, "array_leak_w": 5.114,
                   "source": "ppa_levers/power_gate.json (VTL header, 20 ns ramp); arrays' leakage at 40 C (diag run)"},
    "bus": {"full_swing_pj_per_bit": 0.965, "low_swing_pj_per_bit": 0.291,
            "source": "effective ledger full swing (case studies) vs shielded 300 mV low swing (ppa_levers s9)"},
    "bond": {"pj_per_bit": 0.00375, "sram_leak_w_per_mib": 0.0997,
             "source": "measured bond 3.75 fJ/bit; OpenRAM FreePDK45 VTL SRAM 1.595 W / 16 MiB (pessimistic)"},
    "divider": {"old_issue_cycles": 12, "new_issue_cycles": 1, "div_share_default": 0.92, "area_mm2": 2.39,
                "pj": 79.5, "source": "qwen4_circuits/div (routed fdiv, 64 units)"},
    "recurrent_units": [],
    "verified_formats": {
        "divide": {"fmt": "fp32 RNE", "evidence": "qwen4_circuits/div check_div.json (1.61 M real operands, bit-exact)"},
        "casts": {"fmt": "bf16/int8 <-> fp32", "evidence": "qwen4_circuits/cvt (200 k words, bit-exact)"},
    },
}

TIME_PAID = ("clock:", "static")


def limit_class(term: str) -> str:
    if term.startswith("compute:"):
        return "compute cycles"
    if term.startswith("memory:"):
        return "memory bandwidth"
    if term.startswith("link:"):
        return "link bandwidth"
    if term.startswith("logic_ingress"):
        return "operand ingress"
    if term == "vector_dependency":
        return "dependency chain"
    return "other"


def _terms(op):
    t = {k: v for k, v in (op.get("terms_s") or {}).items() if k != "memory_completion" and v > 0}
    return t


def kernel_limits(ops: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = []
    busy = defaultdict(float)
    for op in ops:
        t = _terms(op)
        for k, v in t.items():
            busy[k] += v
        if not t:
            rows.append(dict(name=op["name"], time_s=op["time_s"], binds="memory_completion", limit="latency", slack=None))
            continue
        order = sorted(t.items(), key=lambda kv: -kv[1])
        top, second = order[0], (order[1] if len(order) > 1 else (None, 0.0))
        cls = op.get("bound_by") or top[0]
        rows.append(dict(name=op["name"], time_s=op["time_s"], binds=cls, limit=limit_class(top[0]),
                         next=second[0], slack=(top[1] - second[1]) / top[1] if top[1] else None))
    step = sum(op["time_s"] for op in ops)
    units = defaultdict(float)
    for k, v in busy.items():
        units[k.split(":")[0] + ":" + k.split(":")[1] if ":" in k else k] += v
    busiest = max(units.items(), key=lambda kv: kv[1]) if units else (None, 0.0)
    by_limit = defaultdict(float)
    for r in rows:
        by_limit[r["limit"]] += r["time_s"]
    return dict(kernels=rows, step_s=step, by_limit_s=dict(by_limit), unit_busy_s=dict(units),
                serial_schedule={"serial_step_s": step, "busiest_unit": busiest[0], "busiest_unit_s": busiest[1],
                                 "overlap_bound_speedup": step / busiest[1] if busiest[1] else None})


def _time_share(ops, match) -> float:
    """First-order step change per unit ln change of the terms that `match` selects: sum over kernels whose binding term
    matches of (bind - next) capped at the bind term itself, i.e. the part of the kernel time that the term alone sets."""
    s = 0.0
    for op in ops:
        t = _terms(op)
        if not t:
            continue
        order = sorted(t.items(), key=lambda kv: -kv[1])
        if match(order[0][0], op):
            s += order[0][1]
    return s


SENS_NUMBERS = [
    # name, energy components (exact linear share), time-term matcher or None
    ("array clock energy per cycle", ["clock:mxu"], None),
    ("vector bank clock energy", ["clock:vpu"], None),
    ("static power (leakage + HBM standby + controller)", ["static"], None),
    ("HBM pJ/bit", ["memory:hbm"], None),
    ("HBM controller pJ", ["memory_controller:hbm"], None),
    ("on-die bus fJ/bit", ["link:logic_controller_to_bank"], None),
    ("HBM attachment fJ/bit", ["link:hbm_attachment"], None),
    ("array MAC / weight-load pJ", ["compute:mxu"], None),
    ("vector lane pJ", ["compute:vpu"], None),
    ("SRAM pJ/byte", ["memory:sram", "memory:local"], None),
    ("array tile cadence (cycles per tile)", [], lambda k, op: k == "compute:mxu"),
    ("vector lane issue (all classes)", [], lambda k, op: k == "compute:vpu" and not str(op.get("bound_by", "")).endswith(":div")),
    ("divider issue", [], lambda k, op: k == "compute:vpu" and str(op.get("bound_by", "")).endswith(":div")),
    ("HBM bandwidth", [], lambda k, op: k.startswith("memory:hbm")),
    ("on-die bus bandwidth", [], lambda k, op: k == "link:logic_controller_to_bank"),
    ("vector operand ingress", [], lambda k, op: k.startswith("logic_ingress")),
]


def sensitivities(ops, comp_j_tok: Mapping[str, float], tokens_per_step: float) -> Dict[str, Any]:
    step = sum(op["time_s"] for op in ops)
    J = sum(comp_j_tok.values())
    p_time = sum(v for k, v in comp_j_tok.items() if k.startswith(TIME_PAID)) * tokens_per_step / step
    out = {}
    for name, comps, match in SENS_NUMBERS:
        dE = sum(comp_j_tok.get(c, 0.0) for c in comps)                         # J/token per unit ln x
        dt = _time_share(ops, match) if match else 0.0                           # s per unit ln x (increase)
        dJ = dE + p_time * dt / tokens_per_step
        out[name] = {"dlnJ_dlnx": dJ / J, "dln_toks_dlnx": -dt / step,
                     "per_10pct": {"J_pct": 10 * dJ / J, "tok_s_pct": -10 * dt / step}}
    return dict(step_s=step, j_tok=J, time_paid_w=p_time, numbers=out)


def _idle_stretches(ops, unit="compute:mxu"):
    out, run = [], 0.0
    for op in sorted(ops, key=lambda o: o.get("start_s", 0.0)):
        b = (op.get("terms_s") or {}).get(unit, 0.0)
        if b > 0:
            if run > 0:
                out.append(run)
            run = max(0.0, op["time_s"] - b)
        else:
            run += op["time_s"]
    if run > 0:
        out.append(run)
    return out


def recurrence_check(loop_cycles: int, chains: int, period_ns: float, extra_stages: int, period_ns_after: float):
    """Throughput of a recurrent unit: one result per chain per max(1, loop/chains) cycles. A pipeline stage inside the
    loop lengthens it; it pays only if the clock gain beats the stall."""
    def rate(loop, period):
        return min(1.0, chains / loop) / period
    before, after = rate(loop_cycles, period_ns), rate(loop_cycles + extra_stages, period_ns_after)
    return dict(throughput_ratio=after / before, verdict="loss" if after < before else "gain",
                why=f"loop {loop_cycles}->{loop_cycles + extra_stages} cycles against {chains} independent chains; "
                    f"clock {period_ns}->{period_ns_after} ns")


def candidates(ops, comp_j_tok, tokens_per_step, lib=None, class_cycles: Optional[Mapping[str, Mapping[str, float]]] = None,
               applied: Iterable[str] = (), speed_threshold_pct: float = 2.0):
    lib = {**LIBRARY, **(lib or {})}
    applied = set(applied)
    step = sum(op["time_s"] for op in ops)
    B = tokens_per_step
    J = sum(comp_j_tok.values())
    p_time = sum(v for k, v in comp_j_tok.items() if k.startswith(TIME_PAID)) * B / step
    out = []

    def add(name, cls, dt, dE_step, area, src, note=""):
        new_step = step - dt
        Jn = J - (p_time * dt + dE_step) / B
        out.append(dict(lever=name, addresses=cls, d_tok_s_pct=100 * (step / new_step - 1), d_j_tok_pct=100 * (Jn / J - 1),
                        dt_s=dt, area_mm2=area, source=src, note=note))

    # 1 divider -> pipelined divider
    if "divider" not in applied:
        dv = lib["divider"]; dt = 0.0
        for op in ops:
            if not str(op.get("bound_by", "")).endswith(":div"):
                continue
            t = _terms(op)
            comp = t.get("compute:vpu", 0.0)
            share = dv["div_share_default"]
            if class_cycles and op["name"] in class_cycles:
                cc = class_cycles[op["name"]]; tot = sum(cc.values()) or 1.0
                share = cc.get("div", 0.0) / tot
            new_comp = comp * (1 - share + share * dv["new_issue_cycles"] / dv["old_issue_cycles"])
            others = max([v for k, v in t.items() if k != "compute:vpu"] + [0.0])
            dt += max(0.0, op["time_s"] - max(new_comp, others) - (op["time_s"] - max(t.values())))
        if dt > 0:
            add("pipelined divider", "divider issue on the critical path", dt, 0.0, dv["area_mm2"], dv["source"],
                "div share per kernel from class cycles" if class_cycles else f"div share {dv['div_share_default']} (default)")
    # 2 array clock -> per-PE clock gating
    if "clock_gating" not in applied:
        cg = lib["clock_gate"]
        b = min(1.0, sum((op.get("terms_s") or {}).get("compute:mxu", 0.0) for op in ops) / step)
        E_clk = comp_j_tok.get("clock:mxu", 0.0) * B
        r = cg["gated_fj"] / cg["enabled_fj"]
        add("per-PE array clock gating", "always-on array clock energy", 0.0, E_clk * cg["gateable_fraction"] * (1 - b) * (1 - r),
            cg["area_mm2"], cg["source"], f"arrays busy {100*b:.0f} % of the step")
    # 3 idle leakage -> power gating (applies after clock gating)
    if "power_gating" not in applied:
        pg = lib["power_gate"]
        st_ = [s for s in _idle_stretches(ops) if s > pg["t_breakeven_s"]]
        saved = pg["array_leak_w"] * ((1 - pg["off_ratio"]) * sum(st_) - len(st_) * pg["t_breakeven_s"])
        # with the supply off the gated clock residual stops too (clock gating assumed in place, as it must be)
        cg = lib["clock_gate"]
        saved += comp_j_tok.get("clock:mxu", 0.0) * B / step * cg["gateable_fraction"] * cg["gated_fj"] / cg["enabled_fj"] * sum(st_)
        add("array power gating (race to idle)", "idle array leakage", 0.0, max(0.0, saved), 0.0074, pg["source"],
            f"{len(st_)} idle stretches longer than {pg['t_breakeven_s']*1e9:.0f} ns, {100*sum(st_)/step:.0f} % of the step")
    # 4 link energy -> low swing
    bus = lib["bus"]
    E_bus = comp_j_tok.get("link:logic_controller_to_bank", 0.0) * B
    if E_bus > 0 and "low_swing" not in applied:
        # the shielded low-swing bus needs a shield per signal track: half the tracks, so the bus term doubles
        pen = 0.0
        for op in ops:
            t = _terms(op)
            v = t.get("link:logic_controller_to_bank", 0.0)
            if v > 0:
                pen += max(0.0, 2 * v - max(t.values()))
        add("low-swing on-die bus", "link energy", -pen, E_bus * (1 - bus["low_swing_pj_per_bit"] / bus["full_swing_pj_per_bit"]),
            None, bus["source"], "shields halve the tracks: the bus term doubles where it binds" if pen > 0 else "")
    # 5 link bandwidth -> 2x tracks (or a bond)
    dt = 0.0
    for op in ops:
        t = _terms(op)
        if not t:
            continue
        k, v = max(t.items(), key=lambda kv: kv[1])
        if k == "link:logic_controller_to_bank":
            others = max([x for kk, x in t.items() if kk != k] + [0.0])
            dt += v - max(v / 2, others)
    if dt > 0:
        add("2x bus tracks (or a bonded path)", "link bandwidth on the critical path", dt, 0.0, None, "bus bandwidth x2")
    # 6 recurrent-unit pipelining check
    checks = [dict(unit=u["name"], **recurrence_check(u["loop_cycles"], u["chains"], u["period_ns"], u["extra_stages"],
                                                      u["period_ns_after"]), source=u["source"])
              for u in lib.get("recurrent_units", [])]
    speed = sorted([c for c in out if c["d_tok_s_pct"] >= speed_threshold_pct], key=lambda c: -c["d_tok_s_pct"])
    energy = sorted([c for c in out if c["d_tok_s_pct"] < speed_threshold_pct], key=lambda c: c["d_j_tok_pct"])
    # The measured circuit library (noblewoods.circuit_options, when installed): for each candidate's bottleneck, the
    # measured circuit / packaging / interconnect options with their verdicts; the lever's own option is "chosen",
    # options whose verdict rules them out ("do not use", "misses", "loses") are listed as ruled out.
    try:
        from noblewoods import circuit_options as _co  # type: ignore
    except Exception:
        _co = None
    if _co is not None:
        BOTTLENECK = {"pipelined divider": ("slow_unit", "vpu.divider_pipelined"),
                      "per-PE array clock gating": ("array_clock_energy", "gating.clock_gate"),
                      "array power gating (race to idle)": ("idle_leakage", "gating.power_gate"),
                      "low-swing on-die bus": ("link_energy", "bus.lowswing.shielded"),
                      "2x bus tracks (or a bonded path)": ("link_bandwidth", "bus.fullswing.resized")}
        RULED = ("do not use", "misses the", "ruled out")
        for c in out:
            bn, own = BOTTLENECK.get(c["lever"], (None, None))
            if bn is None:
                continue
            try:
                opts = _co.recommend(bn, length_mm=14.49, bits_per_token=comp_j_tok.get("link:logic_controller_to_bank", 0.0)
                                     / (lib["bus"]["full_swing_pj_per_bit"] * 1e-12) if bn.startswith("link") else 0.0)
                c["circuit_options"] = {
                    "bottleneck": bn, "chosen": own,
                    "chosen_verdict": next((o["verdict"] for o in opts if o["id"] == own), None),
                    "ruled_out": [{"name": o["id"], "why": o["verdict"]} for o in opts
                                  if o["id"] != own and not str(o["verdict"]).lower().startswith("chosen")
                                  and any(w in str(o["verdict"]).lower() for w in RULED)],
                    "alternatives": [{"name": o["id"], "why": o["verdict"]} for o in opts
                                     if o["id"] != own and not any(w in str(o["verdict"]).lower() for w in RULED)]}
            except Exception as e:
                c["circuit_options"] = {"status": f"circuit_options failed: {type(e).__name__}: {e}"}
    makespan = max((op.get("start_s", 0.0) + op["time_s"] for op in ops), default=step)
    caveat = None
    if makespan < 0.999 * step:
        caveat = (f"kernels overlap (makespan {makespan*1e3:.3f} ms against serial sum {step*1e3:.3f} ms): gains are priced on "
                  "the serial sum, so a kernel's saving counts fully only if it is on the critical path (upper bound)")
    return dict(ranked=speed + energy, recurrence_checks=checks, schedule_caveat=caveat,
                ranking_rule=f"levers that raise tok/s by >= {speed_threshold_pct:g} % first (by tok/s gain), "
                             "then the rest by J/token")


def numerics(tensor_formats: Mapping[str, str], lib=None, rules_path: Optional[str] = None, infos=None):
    lib = {**LIBRARY, **(lib or {})}
    rules = None
    source = None
    for mod in ("numerics_contract", "numerics_rules"):   # contract first, then the static rules (both: check(cls, fmt, info) -> (ok, why))
        try:
            rules = __import__(f"noblewoods.{mod}", fromlist=["check"]); source = f"noblewoods.{mod}"
            break
        except Exception:
            rules = None
    p = Path(rules_path or Path.home() / "noblewoods-report/numerics/rules.py")
    if rules is None and p.exists():
        spec = importlib.util.spec_from_file_location("nw_numerics_rules", p)
        rules = importlib.util.module_from_spec(spec); spec.loader.exec_module(rules); source = str(p)
    out = {}
    for cls, fmt in tensor_formats.items():
        v = lib["verified_formats"].get(cls)
        if v:
            out[cls] = dict(fmt=fmt, status="verified", evidence=v["evidence"])
        elif rules is not None and hasattr(rules, "check"):
            ok, why = rules.check(cls, fmt, (infos or {}).get(cls, {}))
            out[cls] = dict(fmt=fmt, status="passes static rules" if ok else "fails or not covered by static rules",
                            evidence=why, rules=source)
        else:
            out[cls] = dict(fmt=fmt, status="unverified", evidence="no measured run; numerics/rules.py not present" if rules is None else "no rule")
    return out


def levers(ops, comp_j_tok, tokens_per_step, *, tensor_formats=None, lib=None, class_cycles=None, applied=()):
    return dict(limits=kernel_limits(ops), sensitivities=sensitivities(ops, comp_j_tok, tokens_per_step),
                candidates=candidates(ops, comp_j_tok, tokens_per_step, lib, class_cycles, applied),
                numerics=numerics(tensor_formats or {}, lib))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="levers report from a stored per-op ledger")
    ap.add_argument("ops"); ap.add_argument("row"); ap.add_argument("--tag"); ap.add_argument("--classes")
    ap.add_argument("--applied", default=""); ap.add_argument("--out")
    a = ap.parse_args(argv)
    ops = json.loads(Path(a.ops).read_text())
    rows = json.loads(Path(a.row).read_text())
    row = next(r for r in rows if r["tag"] == a.tag) if isinstance(rows, list) else rows
    B = row.get("tokens_per_step") or row["params"]["b"]
    cc = json.loads(Path(a.classes).read_text()) if a.classes else None
    cc = {k: v["class_cycles"] for k, v in cc.items()} if cc else None
    fmts = {"weights": "int8", "activations": "bf16/int8", "kv_cache": "bf16", "recurrent_state": "fp32",
            "divide": "fp32 RNE", "casts": "bf16/int8 <-> fp32", "indexer": "fp32 (3x bf16 split)"}
    rep = levers(ops, row["energy_j_per_token_by_component"], B, tensor_formats=fmts, class_cycles=cc,
                 applied=[x for x in a.applied.split(",") if x])
    rep["limits"].pop("kernels") if not a.out else None
    s = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(s)
    return rep


if __name__ == "__main__":
    main()

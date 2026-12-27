"""First answer for a (model, chip) pair: a few full simulator anchor runs, then a per-op re-timing model fills the
batch x context grid in seconds.

The re-timing model, per op type k (layer indices stripped) and per energy component c:
    t_k(b, n) = a0 + a1 b + a2 sqrt(b) + a3 n + a4 b n          (non-negative least squares over the anchors)
    a constant weight read (a0), per-token work (a1), expert slices touched (sqrt b: unique experts grow sublinearly
    with batch), per-context state (a3) and the KV / indexer reads (b n).
The step is the serial sum of the op types (the simulator's schedule for these designs). Each prediction is then
corrected by the anchors' own residuals, weighted by inverse squared distance in (log b, log n / 2), so the model is
exact at every anchor. A cell outside the anchors' hull in (log b, log n) is marked extrapolated. Memory need
(weights, tables, KV and recurrent state) comes from the workload IR; a cell needing more than the largest feasible
anchor is marked "unverified fit". Error elsewhere is stated by leave-one-anchor-out prediction.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vlsr.chipspec import cache as _cache

DEFAULT_BATCH = (1, 4, 16, 64, 256)
DEFAULT_CONTEXT = (1024, 8192, 32768, 131072)
TIME_PAID = ("static", "clock")
STEP_OVERHEAD = "(launch and step overhead)"
DEFAULT_ANCHORS = ((1, 1024), (1, 131072), (16, 131072), (256, 1024), (16, 8192))
GROUPS = (("compute", ("compute",)), ("on-die SRAM", ("memory:sram", "memory:local", "memory:sram_local")),
          ("HBM devices", ("memory:hbm",)), ("memory controllers", ("memory_controller",)),
          ("links and buses", ("link",)), ("clock (always on)", ("clock",)), ("static (leakage, standby)", ("static",)))


def basis(b: float, n: float) -> np.ndarray:
    return np.array([1.0, b, math.sqrt(b), n / 1e4, b * n / 1e4])


def nnls(A: np.ndarray, y: np.ndarray, iters: int = 200) -> np.ndarray:
    """Lawson-Hanson non-negative least squares (small problems)."""
    m, k = A.shape
    x = np.zeros(k); P: List[int] = []
    w = A.T @ (y - A @ x)
    for _ in range(iters):
        Z = [j for j in range(k) if j not in P]
        if not Z or max(w[j] for j in Z) <= 1e-12 * (abs(w).max() + 1e-30):
            break
        P.append(max(Z, key=lambda j: w[j]))
        while True:
            s = np.zeros(k)
            s[P] = np.linalg.lstsq(A[:, P], y, rcond=None)[0]
            if all(s[j] > 0 for j in P):
                x = s; break
            alpha = min((x[j] / (x[j] - s[j]) if x[j] != s[j] else 0.0) for j in P if s[j] <= 0)
            x = x + alpha * (s - x)
            P = [j for j in P if x[j] > 1e-15]
        w = A.T @ (y - A @ x)
    return x


def _dist(a, c):
    return math.hypot(math.log(c[0] / a[0]), math.log(c[1] / a[1]) / 2)


class Retimer:
    """Fit on anchor summaries (each with by_op, energy_j_per_token_by_component, step_time_s, batch, context)."""

    def __init__(self, anchors: Sequence[dict]):
        self.anchors = [a for a in anchors if a.get("feasible")]
        if len(self.anchors) < 2:
            why = [f"batch {a.get('batch')}, context {a.get('context'):,}: {str(a.get('error') or 'no reason given')[:240]}" for a in anchors if not a.get("feasible")]
            raise ValueError(f"{len(self.anchors)} of {len(anchors)} trial points could run on this chip, and this answer needs two. "
                             + ("The first that could not: " + why[0] + ". " if why else "") + "Try --exact with one batch and context, or a smaller model")
        self.pts = [(a["batch"], a["context"]) for a in self.anchors]
        A = np.array([basis(*p) for p in self.pts])
        ops = sorted(set().union(*[set(a.get("by_op") or {}) for a in self.anchors]))
        T = {k: np.array([(a.get("by_op") or {}).get(k, {}).get("time_s", 0.0) for a in self.anchors]) for k in ops}
        # step time outside the ops (host launches, synchronization): its own term, when the anchors show one
        over = np.array([a["step_time_s"] - sum(v["time_s"] for v in (a.get("by_op") or {}).values()) for a in self.anchors])
        if (over > 0).any():
            T[STEP_OVERHEAD] = np.clip(over, 0.0, None)
        self.time_coef = {k: nnls(A, y) for k, y in T.items()}
        comps = sorted(set().union(*[set(a.get("energy_j_per_token_by_component") or {}) for a in self.anchors]))
        E = lambda a, c: (a.get("energy_j_per_token_by_component") or {}).get(c, 0.0) * a["batch"]
        # time-paid components (leakage, standby, always-on clocks) are power x step time: interpolate their power
        self.time_paid = [c for c in comps if c.startswith(TIME_PAID)]
        self.power = {c: {p: E(a, c) / a["step_time_s"] for p, a in zip(self.pts, self.anchors)} for c in self.time_paid}
        self.energy_coef = {c: nnls(A, np.array([E(a, c) for a in self.anchors])) for c in comps if c not in self.time_paid}
        self.res_t = {p: math.log(a["step_time_s"] / max(self._raw_step(p), 1e-30)) for p, a in zip(self.pts, self.anchors)}
        self.res_e = {p: math.log(sum((a.get("energy_j_per_token_by_component") or {}).values()) * a["batch"]
                                  / max(self._raw_energy(p), 1e-30))
                      for p, a in zip(self.pts, self.anchors) if a.get("energy_j_per_token_by_component")}

    def _raw_step(self, p):
        x = basis(*p)
        return sum(float(c @ x) for c in self.time_coef.values())

    def _idw(self, p, vals):
        d = {a: _dist(a, p) for a in vals}
        near = min(d, key=d.get)
        if d[near] < 1e-9:
            return vals[near]
        w = {a: 1.0 / d[a] ** 4 for a in vals}
        return sum(w[a] * vals[a] for a in vals) / sum(w.values())

    def _components(self, p, step):
        x = basis(*p)
        comp = {c: float(k @ x) for c, k in self.energy_coef.items()}
        comp.update({c: self._idw(p, self.power[c]) * step for c in self.time_paid})
        return comp

    def _raw_energy(self, p):
        a = self.anchors[self.pts.index(p)] if p in self.pts else None
        step = a["step_time_s"] if a else self._raw_step(p) * self._corr(p, self.res_t)
        return sum(self._components(p, step).values())

    def _corr(self, p, res):
        if not res:
            return 1.0
        d = {a: _dist(a, p) for a in res}
        near = min(d, key=d.get)
        if d[near] < 1e-9:
            return math.exp(res[near])
        w = {a: 1.0 / d[a] ** 4 for a in res}
        return math.exp(sum(w[a] * res[a] for a in res) / sum(w.values()))

    def op_times(self, p) -> Dict[str, float]:
        x = basis(*p)
        return {k: float(c @ x) for k, c in self.time_coef.items()}

    def predict(self, b: int, n: int) -> Dict[str, Any]:
        p = (b, n)
        step = self._raw_step(p) * self._corr(p, self.res_t)
        out = {"batch": b, "context": n, "step_time_s": step, "tokens_per_s": b / step}
        if self.energy_coef or self.time_paid:
            comp = self._components(p, step)
            scale = self._corr(p, self.res_e)
            out["energy_j_per_token"] = sum(comp.values()) * scale / b
            out["energy_j_per_token_by_component"] = {c: v * scale / b for c, v in comp.items()}
        return out

    def inside(self, b, n) -> bool:
        """In the convex hull of the anchors in (log b, log n)."""
        P = np.array([(math.log(x), math.log(y)) for x, y in self.pts])
        q = np.array([math.log(b), math.log(n)])
        hull = _hull(P)
        if len(hull) < 3:
            return False
        for i in range(len(hull)):
            a, c = hull[i], hull[(i + 1) % len(hull)]
            if (c[0] - a[0]) * (q[1] - a[1]) - (c[1] - a[1]) * (q[0] - a[0]) < -1e-9:
                return False
        return True


def _hull(P):
    pts = sorted(map(tuple, P))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def leave_one_out(anchors: Sequence[dict]) -> List[dict]:
    rows = []
    feas = [a for a in anchors if a.get("feasible")]
    for i, a in enumerate(feas):
        rest = feas[:i] + feas[i + 1:]
        if len(rest) < 2:
            continue
        p = Retimer(rest).predict(a["batch"], a["context"])
        r = {"batch": a["batch"], "context": a["context"], "tok_s_err_pct": 100 * (p["tokens_per_s"] / a["tokens_per_s"] - 1),
             "interior": Retimer(rest).inside(a["batch"], a["context"]) if len(rest) >= 3 else False}
        if a.get("energy_j_per_token") and p.get("energy_j_per_token"):
            r["j_tok_err_pct"] = 100 * (p["energy_j_per_token"] / a["energy_j_per_token"] - 1)
        rows.append(r)
    return rows


def memory_need_bytes(model: str, b: int, n: int) -> float:
    from vlsr.ir import Scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config
    cfg = load_config(str(model))
    wl = build_workload(cfg, Scenario("decode", int(b), int(n)), BuildOptions())
    seen = {}
    for o in wl.ops:
        for a in o.accesses:
            t = a.tensor
            if t.cls in ("weight", "embedding_table", "kv_cache", "recurrent_state", "ngram_table") and not t.transient:
                seen[t.name] = t.bytes
    return float(sum(seen.values()))


def max_context(model) -> Optional[int]:
    from workloads.hf import load_config
    try:
        return getattr(load_config(str(model)), "max_position_embeddings", None)
    except Exception:
        return None


def fit_to_model(model, contexts, anchors):
    """Clamp the grid and the anchors to the model's maximum context (a longer one is not a valid workload)."""
    m = max_context(model)
    if not m:
        return tuple(contexts), tuple(anchors)
    cs = tuple(sorted({c for c in contexts if c <= m} | ({m} if any(c > m for c in contexts) else set())))
    an = tuple(dict.fromkeys((b, min(n, m)) for b, n in anchors))
    return cs, an


def anchor_key(chip, exclude_terms=()) -> str:
    """Cache key of a chip's anchors: its spec hash, plus the run-time excluded terms (e.g. "-x-thermal" for
    isothermal runs), the contraction mapper ("-m-accelforge"), and the engine behaviour version with the effective
    lowering choices ("-v2-l<hash>", vlsr.engine_behaviour), so runs that differ in any of them never share an
    entry; entries made before an engine default changed simply miss."""
    from vlsr.engine_behaviour import effective_choices, tag
    extra = sorted(set(exclude_terms) - set(getattr(chip, "exclude_terms", ())))
    # Anchors are keyed by the contraction mapper that made them (AccelForge and analytic results differ).
    mapper = getattr(chip, "mapper", None) or "accelforge"
    choices = getattr(chip, "lowering", None) or effective_choices()
    return chip.hash + "".join(f"-x-{t}" for t in extra) + f"-m-{mapper}" + tag(choices)


def grid(chip, model, batches=DEFAULT_BATCH, contexts=DEFAULT_CONTEXT, anchors=DEFAULT_ANCHORS,
         run_missing: bool = True, log=print, exclude_terms=()) -> Dict[str, Any]:
    """Load (or run) the anchors, fit, fill the grid. Returns cells, anchors, the fit's stated error.
    ``exclude_terms`` is passed to every anchor run (``("thermal",)``: isothermal)."""
    contexts, anchors = fit_to_model(model, contexts, anchors)
    key = anchor_key(chip, exclude_terms)
    rows = []
    for b, n in anchors:
        p = _cache.path(key, model, "decode", b, n)
        row = _cache.load(p)
        if row is None:
            if not run_missing:
                raise FileNotFoundError(f"anchor b={b} n={n} not cached ({p}); run without --no-run")
            log(f"  anchor b={b} context={n}: running the full simulator (minutes) ...")
            row = chip.evaluate(model, b, n, keep_ops=True, exclude_terms=exclude_terms)
            _cache.save(p, row)
        rows.append(row)
    if any(r.get("unverified") for r in rows) and not any(r.get("feasible") for r in rows):
        # Every anchor is unverified (the evaluator could not certify the operating point, e.g. the thermal term
        # excluded): fit the nominal step times only, no energy, and label every cell as a diagnostic.
        rows = [dict(r, feasible=True, tokens_per_s=r["nominal_tokens_per_s"], energy_j_per_token=None,
                     energy_j_per_token_by_component=None, diagnostic=True) if r.get("unverified") else r for r in rows]
    diagnostic = any(r.get("diagnostic") for r in rows)
    rt = Retimer(rows)
    needs = {}
    feasible_needs = [memory_need_bytes(model, r["batch"], r["context"]) for r in rows if r.get("feasible")]
    cells = []
    for b in batches:
        for n in contexts:
            sim = next((r for r in rows if (r["batch"], r["context"]) == (b, n)), None)
            need = needs.setdefault((b, n), memory_need_bytes(model, b, n))
            if sim is not None and sim.get("feasible"):
                c = {k: sim.get(k) for k in ("batch", "context", "step_time_s", "tokens_per_s", "energy_j_per_token",
                                             "energy_j_per_token_by_component")}
                c["source"] = "anchor (full simulator)"
            elif sim is not None:
                c = {"batch": b, "context": n, "source": "anchor (full simulator)", "infeasible": sim.get("error")}
            else:
                fits, why = (True, None)
                if not feasible_needs or need > max(feasible_needs):
                    fits, why = _fits_cached(chip, model, b, n, key)
                if not fits:
                    c = {"batch": b, "context": n, "source": "residency check (simulator)", "infeasible": why}
                else:
                    c = rt.predict(b, n)
                    c["source"] = "re-timed" + ("" if rt.inside(b, n) else ", extrapolated")
            if diagnostic and not c.get("infeasible"):
                c["source"] += ", unverified (diagnostic)"
            c["memory_need_gb"] = need / 1e9
            cells.append(c)
    return {"chip": chip.name, "spec_hash": chip.hash, "anchor_key": key, "model": str(model), "anchors": rows,
            "diagnostic": diagnostic,
            "cells": cells, "leave_one_out": leave_one_out(rows), "retimer": rt}


def _fits_cached(chip, model, b, n, key=None):
    """The simulator's residency planner at (b, n), stopped once it succeeds; cached beside the anchors."""
    p = _cache.path(key or anchor_key(chip), model, "decode", b, n).with_name(f"residency_b{int(b)}_n{int(n)}.json")
    if p.exists():
        r = json.loads(p.read_text()); return r["fits"], r.get("why")
    from vlsr.chipspec.runner import residency_fits
    fits, why = residency_fits(chip, model, b, n)
    _cache.write_atomic(p, json.dumps({"fits": fits, "why": why}).encode())
    return fits, why


def nearest_anchor(rows, b, n):
    feas = [r for r in rows if r.get("feasible")]
    return min(feas, key=lambda r: _dist((r["batch"], r["context"]), (b, n)))


def energy_groups(comp: Dict[str, float]) -> List[Tuple[str, float]]:
    tot = sum(comp.values()) or 1.0
    out = []
    for name, prefixes in GROUPS:
        v = sum(x for k, x in comp.items() if k.startswith(prefixes))
        if v > 0:
            out.append((name, v / tot))
    rest = 1.0 - sum(v for _, v in out)
    if rest > 1e-3:
        out.append(("other", rest))
    return out


LIMIT_CLASS = (("compute", ("compute",)), ("memory bandwidth", ("memory:",)), ("links", ("link", "interconnect")),
               ("dependency chains", ("vector_dependency", "dependency")), ("access latency", ("memory_completion",)),
               ("fixed per-kernel cost", ("min_kernel", "launch", "kernel_fixed", "op_fixed", "dispatch")))


def limit_groups(bound_s: Dict[str, float]) -> List[Tuple[str, float]]:
    tot = sum(bound_s.values()) or 1.0
    out = {}
    for k, v in bound_s.items():
        name = next((n for n, pre in LIMIT_CLASS if k.startswith(pre)), "other")
        out[name] = out.get(name, 0.0) + v / tot
    return sorted(out.items(), key=lambda kv: -kv[1])


def card(chip, model, g: Dict[str, Any], points: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    cells = {(c["batch"], c["context"]): c for c in g["cells"]}
    out = {"chip": chip.name, "spec_hash": chip.hash, "model": str(model), "points": [], "anchors": [],
           "leave_one_out": g["leave_one_out"]}
    for b, n in points:
        c = cells.get((b, n)) or dict(g["retimer"].predict(b, n), source="re-timed (off grid)")
        a = nearest_anchor(g["anchors"], b, n)
        comp = c.get("energy_j_per_token_by_component") or a.get("energy_j_per_token_by_component") or {}
        pt = {"batch": b, "context": n, "tokens_per_s": c.get("tokens_per_s"), "energy_j_per_token": c.get("energy_j_per_token"),
              "source": c.get("source"), "infeasible": c.get("infeasible"), "memory_unverified": c.get("memory_unverified"),
              "energy_split": energy_groups(comp) if comp else [],
              "limits": limit_groups(a.get("bound_s") or {}), "limits_from_anchor": [a["batch"], a["context"]]}
        pt["levers"] = _levers(chip, model, a, g.get("anchor_key"))
        out["points"].append(pt)
    for r in g["anchors"]:
        out["anchors"].append({k: r.get(k) for k in ("batch", "context", "feasible", "tokens_per_s", "energy_j_per_token",
                                                    "wall_s", "error")})
    out["flip_points"] = _flips(chip, points)
    if chip.kind == "design":
        from vlsr.node_scaling import provenance
        prov = provenance(chip.design_edits.get("node_nm"), chip.design_edits.get("clock_basis"),
                                       (chip.design_edits.get("accuracy") or {}).get("node_chain"))
        if prov:
            out["process"] = prov
    return out


def _levers(chip, model, anchor, key=None) -> List[dict]:
    p = _cache.path(key or anchor_key(chip), model, "decode", anchor["batch"], anchor["context"])
    full = _cache.load(p, with_ops=True)
    ops = (full or {}).get("ops")
    comp = anchor.get("energy_j_per_token_by_component")
    if not ops or not comp:
        return [{"note": "no per-op ledger or energy at the nearest anchor; levers need a design with energy"}]
    try:
        from vlsr.levers_report import levers
        e = getattr(chip, "design_edits", {}) or {}
        applied = ["divider"] if (e.get("vector_circuits") or {}).get("pipelined_divider") else []
        rep = levers(ops, comp, anchor["batch"], applied=applied)
        return [{k: c.get(k) for k in ("lever", "addresses", "d_tok_s_pct", "d_j_tok_pct", "area_mm2", "note")}
                for c in rep["candidates"]["ranked"][:5]]
    except Exception as e:  # report, do not hide
        return [{"note": f"levers report failed: {type(e).__name__}: {e}"}]


def _flips(chip, points):
    if chip.kind != "design":
        return {"note": "flip points are fitted for the 45 nm design family only (vlsr.ppa_optimizer)"}
    try:
        from vlsr import ppa_optimizer as po
        bs = sorted({b for b, _ in points if b in (1, 16)}) or [16]
        return {str(b): po.flip_points(int(b)) for b in bs}
    except po.LedgersUnavailable as e:
        return {"note": f"not computed: {e}"}
    except Exception as e:
        return {"note": f"ppa_optimizer unavailable: {type(e).__name__}: {e}"}


def render(cd: Dict[str, Any], model_name: str) -> str:
    L = [f"VLSR first answer: {model_name} on {cd['chip']} (spec {cd['spec_hash']})", ""]
    for pt in cd["points"]:
        L.append(f"batch {pt['batch']}, context {pt['context']}  [{pt['source']}]")
        if pt.get("infeasible"):
            L += [f"  infeasible: {str(pt['infeasible'])[:200]}", ""]
            continue
        j = pt.get("energy_j_per_token")
        L.append(f"  speed  {pt['tokens_per_s']:.1f} tok/s" + (f"   energy  {j:.4f} J/token" if j else "   energy  not modelled for this chip"))
        if pt.get("memory_unverified"):
            L.append(f"  note: {pt['memory_unverified']}")
        if pt["energy_split"]:
            L.append("  where a token's energy goes: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in pt["energy_split"]))
        if pt["limits"]:
            L.append(f"  what limits it (anchor b={pt['limits_from_anchor'][0]}, n={pt['limits_from_anchor'][1]}): "
                     + ", ".join(f"{k} {100 * v:.0f} %" for k, v in pt["limits"][:4]))
        lv = [x for x in pt["levers"] if x.get("lever")]
        if lv:
            L.append("  what to change:")
            for x in lv[:4]:
                L.append(f"    {x['lever']}: {x['d_tok_s_pct'] or 0:+.1f} % tok/s, {x['d_j_tok_pct'] or 0:+.1f} % J/token"
                         + (f", {x['area_mm2']:.1f} mm2" if x.get("area_mm2") else ""))
        elif pt["levers"]:
            L.append(f"  what to change: {pt['levers'][0].get('note')}")
        L.append("")
    fp = cd.get("flip_points") or {}
    if isinstance(fp, dict) and "note" not in fp:
        L.append("flip points (when the best design changes):")
        for b, rows in fp.items():
            for r in (rows or [])[:4]:
                L.append(f"  batch {b}: " + "; ".join(f"{k} {v}" for k, v in (r.items() if isinstance(r, dict) else [("", r)]))[:160])
        L.append("")
    elif isinstance(fp, dict):
        L += [f"flip points: {fp['note']}", ""]
    loo = cd.get("leave_one_out") or []
    if loo:
        inner = [r for r in loo if r.get("interior")]; outer = [r for r in loo if not r.get("interior")]
        fmt = lambda rs: ", ".join(f"b{r['batch']} n{r['context']} {r['tok_s_err_pct']:+.0f} %" for r in rs)
        if inner:
            L.append(f"model error, leave one interior anchor out (an interpolation): tok/s {fmt(inner)}")
        if outer:
            L.append(f"  hull-corner anchors left out become extrapolations (an upper bound): {fmt(outer)}")
    if cd.get("measured_error"):
        L.append(f"model error against a stored full sweep: {cd['measured_error']}")
    L.append("how to confirm: re-run any point on the full simulator with  vlsr run MODEL CHIP --exact --batch B --context N")
    L.append("anchors (full simulator): " + "; ".join(
        f"b{a['batch']} n{a['context']}: " + (f"{a['tokens_per_s']:.1f} tok/s" if a.get("feasible") else "infeasible")
        for a in cd["anchors"]))
    return "\n".join(L) + "\n"


def regime_figure(g: Dict[str, Any], path: Path, title: str) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    B = sorted({c["batch"] for c in g["cells"]}); N = sorted({c["context"] for c in g["cells"]})
    Z = np.full((len(N), len(B)), np.nan)
    fig, ax = plt.subplots(figsize=(1.3 * len(B) + 2, 0.9 * len(N) + 1.5))
    for c in g["cells"]:
        i, j = N.index(c["context"]), B.index(c["batch"])
        if c.get("tokens_per_s") and not c.get("infeasible"):
            Z[i, j] = math.log10(c["tokens_per_s"])
    im = ax.imshow(Z, origin="lower", cmap="viridis", aspect="auto")
    for c in g["cells"]:
        i, j = N.index(c["context"]), B.index(c["batch"])
        if c.get("infeasible"):
            txt, col = "does not fit", "0.4"
        else:
            txt = f"{c['tokens_per_s']:.0f}" + (f"\n{c['energy_j_per_token']:.3f} J" if c.get("energy_j_per_token") else "")
            col = "white"
            if "anchor" in c["source"]:
                txt = "● " + txt
            elif "extrapolated" in c["source"]:
                txt = txt + "\n(extrap.)"
        ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=col)
    ax.set_xticks(range(len(B)), [str(b) for b in B]); ax.set_yticks(range(len(N)), [f"{n // 1024}k" for n in N])
    ax.set_xlabel("batch"); ax.set_ylabel("context (tokens)")
    ax.set_title(title + "\ntok/s (color: log10); ● = full-simulator anchor", fontsize=9)
    fig.colorbar(im, ax=ax, label="log10 tok/s")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def model_name(model) -> str:
    p = Path(model)
    return p.parent.name if p.name == "config.json" else p.stem.removesuffix("_config")


def _energy_text(row) -> str:
    """J/token, or N/A for a chip whose maker publishes no energy constants (a B300): the simulator then leaves its
    energy unpriced, it does not price it at zero."""
    j = row.get("energy_j_per_token")
    if not isinstance(j, (int, float)) or not math.isfinite(j):
        return "N/A J/token (energy not modelled for this chip)"
    return f"{j:.4f} J/token"


def run_cli(model: str, chip_path: str, batches=None, contexts=None, out: Optional[str] = None, exact: bool = False,
            anchors=None, no_run: bool = False, announce: bool = True) -> int:
    """``announce=False``: say nothing of the files, which the caller keeps to itself."""
    from vlsr import strict_json
    from vlsr.chipspec import compile_chip
    chip = compile_chip(chip_path)
    model = str(Path(model).expanduser().resolve())
    batches = tuple(batches or DEFAULT_BATCH); contexts = tuple(contexts or DEFAULT_CONTEXT)
    grid_b = tuple(sorted(set(DEFAULT_BATCH) | set(batches))); grid_n = tuple(sorted(set(DEFAULT_CONTEXT) | set(contexts)))
    outdir = Path(out or f"results/{chip.name}_{model_name(model)}")
    outdir.mkdir(parents=True, exist_ok=True)
    if exact:
        rows = [chip.evaluate(model, b, n) for b in batches for n in contexts]
        for r in rows:
            print(f"b{r['batch']} n{r['context']}: " + (f"{r['tokens_per_s']:.2f} tok/s, {_energy_text(r)}"
                                                         if r.get("feasible") else f"infeasible: {str(r.get('error'))[:160]}"))
        from vlsr.node_scaling import provenance_lines
        for line in provenance_lines(next((r["process"] for r in rows if r.get("process")), None)):
            print(line)
        (outdir / "exact.json").write_text(strict_json.dumps(rows, indent=1))
        return 0
    print(f"chip {chip.name} ({chip.kind}, spec {chip.hash}); anchors cached under {_cache.root()}")
    g = grid(chip, model, grid_b, grid_n, anchors or DEFAULT_ANCHORS, run_missing=not no_run)
    pts = [(b, n) for b in (batches if batches != DEFAULT_BATCH else (1, 16))
           for n in fit_to_model(model, contexts if contexts != DEFAULT_CONTEXT else (8192,), ())[0]]
    cd = card(chip, model, g, pts)
    if chip.name == "nw45_final" and "qwen4" in str(model).lower():
        cd["measured_error"] = ("10 re-timed cells of the stored Qwen4 decode sweep: tok/s mean 1.8 %, max 3.9 %; "
                                "J/token mean 2.4 %, max 5.4 % (tests/test_firstanswer_e2e.py)")
    text = render(cd, model_name(model))
    print(text)
    g2 = {k: v for k, v in g.items() if k != "retimer"}
    for r in g2["anchors"]:
        r.pop("ops", None)
    (outdir / "card.json").write_text(strict_json.dumps(cd, indent=1))
    (outdir / "card.txt").write_text(text)
    (outdir / "grid.json").write_text(strict_json.dumps(g2, indent=1))
    fig = regime_figure(g, outdir / "regime_map.png", f"{chip.name}: {model_name(model)}")
    if announce:
        print(f"wrote {outdir}/card.json, grid.json, card.txt" + (f", {fig.name}" if fig else " (matplotlib missing: no figure)"))
    return 0

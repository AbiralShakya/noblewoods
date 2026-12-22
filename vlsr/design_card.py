"""One "design card" per design point: tokens/s and J/token under the serial and the concurrent schedule, the same
against the fair baseline, the top levers with predicted gains (``levers_report``), the numerics contract, and the
share of J/token by provenance status (``vlsr.explain``, when installed).

It reads stored runs only (rows as written by the study harnesses: ``tokens_per_s``, ``energy_j_per_token``,
``energy_j_per_token_by_component``, ``step_time_s``, ``params``; per-op ledgers as ``Report.ops`` records).

    python -m vlsr.design_card CARD.json      # CARD.json names the runs; see nw_build/cards/*.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from vlsr.levers_report import levers

FORMATS = {"weights": "int8", "activations": "bf16", "kv_cache": "bf16", "recurrent_state": "fp32",
           "divide": "fp32 RNE", "casts": "bf16/int8 <-> fp32", "accumulator": "int32"}


def _row(path, tag) -> Optional[Dict[str, Any]]:
    if not path or not tag:
        return None
    rows = json.loads(Path(path).expanduser().read_text())
    return next((r for r in rows if r.get("tag") == tag and r.get("feasible", True)), None)


def provenance_shares(row: Mapping[str, Any]):
    """J/token by provenance status from vlsr.explain (status_shares(run) on the stored run record)."""
    try:
        from vlsr import explain  # type: ignore
    except Exception:
        return {"status": "vlsr.explain not installed"}
    try:
        shares = explain.status_shares(dict(row))
        tot = sum(shares.values()) or 1.0
        return {k: {"j_tok": v, "share": v / tot} for k, v in shares.items()}
    except Exception as e:  # report, do not hide
        return {"status": f"explain.status_shares failed: {type(e).__name__}: {e}"}


def card(spec: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"design": spec["design"], "batch": spec["batch"], "schedules": {}}
    for label in ("serial", "concurrent", "fair_serial", "fair_concurrent"):
        r = _row(spec.get("runs"), spec.get(label))
        if r is None:
            out["schedules"][label] = None
            continue
        tok, J = r["tokens_per_s"], r["energy_j_per_token"]
        out["schedules"][label] = {"tag": r["tag"], "tok_s": tok, "j_tok": J, "w_avg": tok * J,
                                   "run_tok_s": r["tokens_per_s"], "run_j_tok": r["energy_j_per_token"]}
    base = _row(spec.get("runs"), spec.get("serial"))
    if spec.get("ops") and base:
        ops = json.loads(Path(spec["ops"]).expanduser().read_text())
        rep = levers(ops, base["energy_j_per_token_by_component"], base["params"]["b"], tensor_formats=FORMATS,
                     applied=spec.get("applied", []))
        out["levers"] = [{k: c.get(k) for k in ("lever", "addresses", "d_tok_s_pct", "d_j_tok_pct", "area_mm2", "note",
                                                 "circuit_options")} for c in rep["candidates"]["ranked"][:5]]
        out["recurrence_checks"] = rep["candidates"]["recurrence_checks"]
        out["numerics"] = rep["numerics"]
        out["serial_schedule_gap"] = rep["limits"]["serial_schedule"]
    out["provenance"] = provenance_shares(base) if base else None
    out["optimum"] = optimum(spec.get("budget_mm2"), spec["batch"])
    return out


def optimum(budget_mm2, b):
    """The PPA optimum for this batch and area budget (vlsr.ppa_optimizer, when installed): balanced design,
    its modelled tok/s and J/token, the marginal tok/s per mm^2 of each unit, and the flip points."""
    if budget_mm2 is None:
        return None
    try:
        from vlsr import ppa_optimizer as po  # type: ignore
    except Exception:
        return {"status": "vlsr.ppa_optimizer not installed"}
    try:
        best = po.balance(float(budget_mm2), int(b))
        if not best["feasible"]:
            return {"budget_mm2": budget_mm2, "status": f"infeasible: {best['infeasible_reason']}"}
        res = best["result"]
        flips = po.flip_points(int(b))
        return {"budget_mm2": budget_mm2, "design": best["design"],
                "tok_s": res.get("tok_s"), "j_tok": res.get("j_tok"), "area_mm2": res.get("area_mm2"),
                "marginal_tok_s_per_mm2": best.get("marginal"), "flip_points": flips}
    except po.LedgersUnavailable as e:
        return {"status": f"not computed: {e}"}
    except Exception as e:
        return {"status": f"ppa_optimizer failed: {type(e).__name__}: {e}"}


def render(c: Mapping[str, Any]) -> str:
    L = [f"# Design card: {c['design']}, batch {c['batch']}", "", "| schedule | tok/s | J/token | W |", "|---|---:|---:|---:|"]
    for k, v in c["schedules"].items():
        L.append(f"| {k.replace('_', ' ')} | " + (f"{v['tok_s']:.1f} | {v['j_tok']:.4f} | {v['w_avg']:.1f} |" if v else "not run | | |"))
    if c.get("levers"):
        L += ["", "| top levers (predicted) | addresses | Δ tok/s | Δ J/token |", "|---|---|---:|---:|"]
        L += [f"| {x['lever']} | {x['addresses']} | {x['d_tok_s_pct']:+.1f} % | {x['d_j_tok_pct']:+.1f} % |" for x in c["levers"]]
    for x in c.get("levers") or []:
        co = x.get("circuit_options")
        if isinstance(co, dict) and ("chosen" in co or "ruled_out" in co):
            L.append(f"\n{x['lever']}: chosen **{co.get('chosen')}**; ruled out: "
                     + "; ".join(f"{r.get('name', r) if isinstance(r, dict) else r} ({r.get('why', '') if isinstance(r, dict) else ''})"
                                 for r in co.get("ruled_out", [])))
        elif co:
            L.append(f"\n{x['lever']}: circuit options: {json.dumps(co, default=str)[:300]}")
    for r in c.get("recurrence_checks", []):
        L.append(f"\nRecurrence check, {r['unit']}: **{r['verdict']}** ({r['throughput_ratio']:.3f}x; {r['why']}).")
    if c.get("numerics"):
        L += ["", "| tensor class | format | status | evidence |", "|---|---|---|---|"]
        L += [f"| {k} | {v['fmt']} | {v['status']} | {str(v['evidence'])[:110]} |" for k, v in c["numerics"].items()]
    L += ["", f"Provenance of J/token: {json.dumps(c.get('provenance'), default=str)[:600]}"]
    o = c.get("optimum")
    if o and "design" in o:
        L += ["", f"**PPA optimum at +{o['budget_mm2']} mm^2** (ppa_optimizer, modelled): {o['tok_s']:.1f} tok/s, "
                  f"{o['j_tok']:.4f} J/token, {o['area_mm2']:.1f} mm^2; design {json.dumps(o['design'])}",
              "", "| unit | marginal tok/s per mm^2: add | remove |", "|---|---:|---:|"]
        for k, v in (o.get("marginal_tok_s_per_mm2") or {}).items():
            fa = lambda x: "" if x is None else f"{x:.2f}"
            L.append(f"| {k} | {fa(v.get('add'))} | {fa(v.get('remove'))} |")
        L += ["", "| flip point | constant | today | flips at |", "|---|---|---|---|"]
        for f in o.get("flip_points") or []:
            vals = list(f.values()) if isinstance(f, dict) else [f]
            L.append("| " + " | ".join(str(x)[:70] for x in vals[:4]) + " |")
    elif o:
        L += ["", f"PPA optimum: {o}"]
    return "\n".join(L) + "\n"


def main(argv=None):
    argv = argv or sys.argv[1:]
    spec = json.loads(Path(argv[0]).read_text())
    c = card(spec)
    out = Path(spec.get("out", Path(argv[0]).with_suffix("")))
    out.with_suffix(".card.json").write_text(json.dumps(c, indent=1, default=str))
    out.with_suffix(".card.md").write_text(render(c))
    print(render(c))


if __name__ == "__main__":
    main()

"""Explain a stored Noble Woods run: trace an output back to counts, constants and their provenance.

    python -m noblewoods.explain RUN.json FIELD [--tag TAG] [--top N]

RUN.json is a stored run record (a dict) or a list of them (pick one with --tag). FIELD is one of
energy_j_per_token, tokens_per_s, step_time_s, or an energy component name (e.g. clock:mxu, memory:hbm, static).

The chain printed:
  energy_j_per_token = sum of energy_j_per_token_by_component       (checked to 1e-9 relative, and against energy_check)
  work component     = sum over ops of the op's E_<component> / tokens_per_step   (checked to 1e-9 relative)
                       each op: count x (bytes or ops) x constant; the implied constant (J per bit) is printed
  time component     = power x step_time_s / tokens_per_step   (power is read back from the run; its derivation from
                       the registry is printed with its residual)
  tokens_per_s       = tokens_per_step / step_time_s; step_time_s = sum over ops of time_s (serial schedule)
Every constant in the chain is looked up in constants_registry.json (beside this file) with its source and status.
Anything that does not reproduce raises ExplainError: nothing is silently approximated."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REGISTRY_PATH = Path(__file__).with_name("constants_registry.json")
TOL = 1e-9
TIME_COMPONENTS = ("clock:mxu", "clock:vpu", "static", "grid_loss:logic", "static:grid_loss:logic")
BYTE_KEY = {"memory:hbm": "bytes_hbm", "memory_controller:hbm": "bytes_hbm", "link:hbm_attachment": "bytes_hbm",
            "link:logic_controller_to_bank": "bytes_hbm", "memory:sram": "bytes_sram", "memory:local": "bytes_local"}


class ExplainError(RuntimeError):
    """A stored total could not be reproduced from its parts, or a constant has no registry entry."""


def load_registry(path: Path = REGISTRY_PATH) -> Dict[str, Any]:
    reg = json.loads(Path(path).read_text())
    reg["by_id"] = {e["id"]: e for e in reg["entries"]}
    return reg


def load_run(path: str, tag: Optional[str] = None) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        if tag is None:
            tags = [r.get("tag") for r in data]
            raise ExplainError(f"{path} holds {len(data)} runs; pick one with --tag (one of {tags})")
        hits = [r for r in data if r.get("tag") == tag]
        if len(hits) != 1:
            raise ExplainError(f"tag {tag!r}: {len(hits)} runs in {path}")
        return hits[0]
    return data


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOL * max(abs(a), abs(b), 1e-300)


def _need(run: Dict[str, Any], key: str):
    if key not in run or run[key] is None:
        raise ExplainError(f"run {run.get('tag')}: field {key!r} is missing; cannot explain")
    return run[key]


def component_chain(run: Dict[str, Any], comp: str, reg: Dict[str, Any], top: int = 5) -> Dict[str, Any]:
    """Explain one energy component (J per token)."""
    comps = _need(run, "energy_j_per_token_by_component")
    if comp not in comps:
        raise ExplainError(f"component {comp!r} not in this run ({sorted(comps)})")
    stored = comps[comp]
    tps = _need(run, "tokens_per_step"); step = _need(run, "step_time_s")
    ids = reg["component_constants"].get(comp)
    if not ids:
        raise ExplainError(f"component {comp!r} has no registry mapping")
    missing = [i for i in ids if i not in reg["by_id"]]
    if missing:
        raise ExplainError(f"component {comp!r}: constants {missing} have no registry entry")
    out: Dict[str, Any] = dict(component=comp, stored_j_per_token=stored, constants=[reg["by_id"][i] for i in ids])
    if comp in TIME_COMPONENTS:
        power = stored * tps / step
        out.update(kind="time", power_w=power, step_time_s=step, tokens_per_step=tps,
                   recomputed_j_per_token=power * step / tps)
        if comp == "static":
            split = reg["static_split_w"]; tot = sum(split.values())
            out["static_split"] = [dict(id=k, w=w, share=w / tot, j_per_token=stored * w / tot,
                                        status=reg["by_id"][k]["status"]) for k, w in split.items()]
            out["static_split_residual_w"] = power - tot
            out["static_split_note"] = ("split by the b16 thermal solution's terms, scaled to this run's static power; "
                                        f"the terms sum to {tot:.3f} W against {power:.3f} W here")
        if comp == "clock:mxu":
            e = reg["by_id"]["compute.mxu.idle_clock_pj_per_cycle"]["value"]
            out["registry_power_w"] = e["nominal_w"]
            out["registry_note"] = ("8 arrays x 0.3187 GHz x 10,895 pJ/cycle at 25 C; the run re-evaluates the blocks' internal "
                                    "share at the solved junction temperature")
    else:
        ops = _need(run, "by_op"); key = "E_" + comp
        rows = []
        for name, o in ops.items():
            if key in o:
                rows.append(dict(op=name, count=o.get("count"), energy_j=o[key], time_s=o.get("time_s"),
                                 bits=(o.get(BYTE_KEY[comp], 0) * 8) if comp in BYTE_KEY else None))
        total = sum(r["energy_j"] for r in rows)
        rec = total / tps
        if not _close(rec, stored):
            raise ExplainError(f"{comp}: sum over {len(rows)} ops / tokens_per_step = {rec!r} but the run stores {stored!r}")
        rows.sort(key=lambda r: -r["energy_j"])
        bits = sum(r["bits"] or 0 for r in rows) if comp in BYTE_KEY else None
        out.update(kind="work", ops=len(rows), recomputed_j_per_token=rec, top_ops=rows[:top],
                   implied_pj_per_bit=(total / bits * 1e12) if bits else None, bits_per_step=bits)
    return out


def explain(run: Dict[str, Any], field: str, reg: Optional[Dict[str, Any]] = None, top: int = 5) -> Dict[str, Any]:
    reg = reg or load_registry()
    if field == "energy_j_per_token":
        comps = _need(run, "energy_j_per_token_by_component")
        total = sum(comps.values()); stored = _need(run, "energy_j_per_token")
        if not _close(total, stored):
            raise ExplainError(f"sum of components {total!r} != stored energy_j_per_token {stored!r}")
        chk = run.get("energy_check", {})
        if chk and not _close(chk.get("sum_of_components_j_per_token", total), stored):
            raise ExplainError("the run's own energy_check disagrees with its total")
        chains = [component_chain(run, c, reg, top) for c in comps]
        return dict(field=field, stored=stored, recomputed=total, components=chains)
    if field in ("tokens_per_s", "step_time_s"):
        ops = _need(run, "by_op"); step = _need(run, "step_time_s"); tps = _need(run, "tokens_per_step")
        t = sum(o["time_s"] for o in ops.values())
        if not _close(t, step):
            raise ExplainError(f"sum of op times {t!r} != stored step_time_s {step!r}")
        tok = tps / step
        if field == "tokens_per_s" and not _close(tok, _need(run, "tokens_per_s")):
            raise ExplainError(f"tokens_per_step / step_time_s = {tok!r} != stored tokens_per_s {run['tokens_per_s']!r}")
        rows = sorted(({"op": n, "time_s": o["time_s"], "count": o.get("count")} for n, o in ops.items()), key=lambda r: -r["time_s"])
        return dict(field=field, stored=run[field], recomputed=tok if field == "tokens_per_s" else t, step_time_s=step,
                    tokens_per_step=tps, top_ops=rows[:top], bound_s=run.get("bound_s"), bottleneck=run.get("bottleneck"),
                    note="serial schedule: the step is the sum of the ops' times; each op's time is its binding resource's time")
    return dict(field=field, **component_chain(run, field, reg, top))


def status_shares(run: Dict[str, Any], reg: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """J/token by provenance status. A component resting on several constants is split evenly between them except
    static, which is split by power; compute:vpu is charged to the vector-op entry (its divider, converter and engine
    entries share its status)."""
    reg = reg or load_registry()
    comps = _need(run, "energy_j_per_token_by_component")
    shares = {s: 0.0 for s in reg["statuses"]}
    for c, j in comps.items():
        ch = component_chain(run, c, reg)
        if c == "static":
            for s in ch["static_split"]:
                shares[s["status"]] += s["j_per_token"]
        else:
            ids = reg["component_constants"][c]
            st = {reg["by_id"][i]["status"] for i in ids}
            if len(st) != 1:
                raise ExplainError(f"{c}: constants with mixed statuses {st}; define the split")
            shares[st.pop()] += j
    if not _close(sum(shares.values()), _need(run, "energy_j_per_token")):
        raise ExplainError("status shares do not sum to the stored total")
    return shares


def _fmt_const(e: Dict[str, Any]) -> str:
    h = e.get("hand")
    hs = ""
    if h:
        hs = f"; hand {h.get('value', h.get('value_pj_per_bit', ''))} (gap {h.get('gap_pct')} %{', ' + h['cause'] if h.get('cause') else ''})"
    return (f"[{e['status']}] {e['id']} = {json.dumps(e['value'], default=float)[:90]} {e.get('unit', '')}\n"
            f"        tool: {e.get('tool')}\n        read at: {e.get('simulator_key')}{hs}"
            + (f"\n        note: {e['note']}" if e.get("note") else ""))


def render(ex: Dict[str, Any], run: Dict[str, Any]) -> str:
    L = [f"run {run.get('tag')}: {run.get('label')}, {run.get('phase')} batch {run.get('batch')}, context {run.get('context')}"]
    f = ex["field"]
    if f == "energy_j_per_token":
        L.append(f"energy_j_per_token = {ex['stored']:.9g} J = sum of {len(ex['components'])} components (recomputed {ex['recomputed']:.9g}, exact)")
        for c in sorted(ex["components"], key=lambda c: -c["stored_j_per_token"]):
            L.append(f"  {c['component']:30s} {c['stored_j_per_token']*1e3:9.3f} mJ  ({c['stored_j_per_token']/ex['stored']*100:5.1f} %)  "
                     + (f"time: {c['power_w']:.3f} W x {c['step_time_s']*1e3:.3f} ms / {c['tokens_per_step']} tok" if c["kind"] == "time"
                        else f"work: {c['ops']} ops" + (f", {c['implied_pj_per_bit']:.3f} pJ/bit implied" if c.get('implied_pj_per_bit') else ""))
                     + "  <- " + ", ".join(f"{k['id']} [{k['status']}]" for k in c["constants"]))
        return "\n".join(L)
    if f in ("tokens_per_s", "step_time_s"):
        L.append(f"{f} = {ex['stored']:.9g}; tokens_per_step {ex['tokens_per_step']} / step_time_s {ex['step_time_s']:.9g} "
                 f"(= sum of op times, exact)")
        L.append(f"  bottleneck: {ex.get('bottleneck')}")
        for r in ex["top_ops"]:
            L.append(f"  op {r['op']:32s} {r['time_s']*1e6:10.2f} us  ({r['time_s']/ex['step_time_s']*100:5.1f} % of step)")
        return "\n".join(L)
    c = ex
    L.append(f"{f} = {c['stored_j_per_token']*1e3:.6f} mJ/token ({c['kind']}-paid)")
    if c["kind"] == "time":
        L.append(f"  = {c['power_w']:.6f} W x step {c['step_time_s']*1e3:.6f} ms / {c['tokens_per_step']} tokens")
        if c.get("registry_power_w"):
            L.append(f"  registry power {c['registry_power_w']:.3f} W ({c['registry_note']}); run {c['power_w']:.3f} W, "
                     f"residual {(c['power_w']/c['registry_power_w']-1)*100:+.2f} %")
        for s in c.get("static_split", []):
            L.append(f"    {s['id']:34s} {s['w']:7.3f} W  {s['j_per_token']*1e3:8.3f} mJ/token  [{s['status']}]")
        if c.get("static_split"):
            L.append(f"    ({c['static_split_note']})")
    else:
        L.append(f"  = sum over {c['ops']} ops of E_{f} / {run.get('tokens_per_step')} tokens per step (exact)"
                 + (f"; {c['bits_per_step']:.4g} bits per step, {c['implied_pj_per_bit']:.4f} pJ/bit implied" if c.get("implied_pj_per_bit") else ""))
        for r in c["top_ops"]:
            L.append(f"    op {r['op']:30s} count {r['count']:<6g} {r['energy_j']*1e6:10.3f} uJ"
                     + (f"  {r['bits']:.4g} bits -> {r['energy_j']/r['bits']*1e12:.4f} pJ/bit" if r.get("bits") else ""))
    L.append("  constants:")
    for k in c["constants"]:
        L.append("    " + _fmt_const(k))
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m noblewoods.explain", description=__doc__.splitlines()[0])
    ap.add_argument("run"); ap.add_argument("field"); ap.add_argument("--tag"); ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="print the chain as JSON")
    ap.add_argument("--registry", default=str(REGISTRY_PATH))
    a = ap.parse_args(argv)
    try:
        reg = load_registry(Path(a.registry))
        run = load_run(a.run, a.tag)
        ex = explain(run, a.field, reg, a.top)
    except ExplainError as e:
        print(f"explain: CANNOT EXPLAIN: {e}", file=sys.stderr)
        return 2
    print(json.dumps(ex, indent=1, default=float) if a.json else render(ex, run))
    return 0


if __name__ == "__main__":
    sys.exit(main())

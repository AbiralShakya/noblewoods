"""A step's data as plain tables, for a notebook or a spreadsheet: ``vlsr roofline MODEL CHIP --data DIR`` or ``vlsr.tables(MODEL, CHIP)``.

operations  one row for every operation of the step, in the order it runs: time, energy, FLOPs, bytes from HBM, what it waited for,
            the mapper that planned it and why it was not the default one, its tile, ``bytes_<boundary>`` at every memory and link,
            and ``t_<resource>_s``, the time it asks of each resource. ``time_s`` adds up to the step.
resources   one row for every boundary and compute unit: load, peak rate, energy a bit or an operation, floor and busy time, and where the rate comes from.
background  watts that no operation owns: leakage, standby, clocks.
traffic, occupancy, working_set, mapping: what a memory architect asks for (vlsr/memory_views.py).
Units are SI. Nothing is rounded.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

FIRST = ("operation", "layer", "kind", "time_s", "energy_j", "flops", "hbm_bytes", "bound_by")


def capture(model: str, chip: Any, **point: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The roofline report of one chip and the simulator's result behind it, from one evaluation."""
    from vlsr import roofline, step_memo
    step_memo.clear()                    # a remembered step has the report but not its operations
    seen: List[Any] = []
    inner = roofline._evaluate_one

    def watch(*args, **kwargs):
        out = inner(*args, **kwargs)
        seen.append(out[1])
        return out

    from vlsr.evaluate import traffic_log
    roofline._evaluate_one = watch
    log: Dict[str, Any] = {}
    token = traffic_log.set(log)
    try:
        report = roofline.roofline_report(model, chip, **point)
    finally:
        traffic_log.reset(token)
        roofline._evaluate_one = inner
    return report, {**seen[-1], "traffic_log": log}


FELL_BACK = ": analytical fallback ("


def planning(result: Mapping[str, Any]) -> Dict[str, Tuple[str, str, str]]:
    """Operation -> (mapper that planned it, why it was not the default one, its tile). A fused kernel carries its members' reasons."""
    declined: Dict[str, str] = {}
    for line in (((result.get("constraints") or {}).get("mapping") or {}).get("fallback_messages") or ()):
        name, found, why = line.partition(FELL_BACK)
        if found:
            declined[name] = why.rstrip(")")
    default = result.get("contraction_mapper")
    default = default.get("*") if isinstance(default, Mapping) else default
    out = {}
    for op in (result.get("report") or {}).get("ops") or []:
        used = op.get("mapper") or ("analytic" if op.get("units") else "")
        why = ""
        if used and used != default:
            why = "; ".join(dict.fromkeys(declined[name] for name in (op["name"], *(op.get("ops") or ())) if name in declined))
        plans = op.get("tile_plans") or {}
        if plans:
            tile = "; ".join(dict.fromkeys(" x ".join(f"{k}={v}" for k, v in plan["tile"].items()) for plan in plans.values() if plan.get("tile")))
        else:                                   # the analytic mapper states its folds in words
            tile = "; ".join(dict.fromkeys(note for note in op.get("notes") or () if "output tiles across" in note))
        out[op["name"]] = (used, why, tile)
    return out


def _bytes_at_each(op: Mapping[str, Any]) -> Dict[str, float]:
    out = {f"bytes_{re.sub(r'[^A-Za-z0-9]+', '_', k)}": v for k, v in (op.get("bytes_by_level") or {}).items()}
    for link, ways in (op.get("bytes_by_link") or {}).items():
        out[f"bytes_{re.sub(r'[^A-Za-z0-9]+', '_', link)}"] = sum(ways.values()) if isinstance(ways, Mapping) else ways
    return out


def rows(report: Mapping[str, Any], result: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    ops = (result.get("report") or {}).get("ops") or []
    terms = sorted({term for op in ops for term in (op.get("terms_s") or {})})
    planned = planning(result)
    at = {op["name"]: _bytes_at_each(op) for op in ops}
    boundaries = sorted({k for held in at.values() for k in held})
    operations = []
    for op in ops:
        layer = re.match(r"^L(\d+)\.", op["name"])
        operations.append({"operation": op["name"], "layer": int(layer.group(1)) if layer else None, "kind": op.get("kind"), "time_s": op.get("time_s"),
                           "energy_j": op.get("energy_j"), "flops": op.get("flops"), "hbm_bytes": (op.get("bytes_by_level") or {}).get("hbm"),
                           "bound_by": op.get("bound_by"),
                           "planned_by": planned[op["name"]][0], "why_not_default": planned[op["name"]][1], "tile": planned[op["name"]][2],
                           **{k: at[op["name"]].get(k) for k in boundaries}, **{f"t_{re.sub(r'[^A-Za-z0-9]+', '_', t)}_s": (op.get("terms_s") or {}).get(t) for t in terms}})
    # Time of the step that no operation holds, such as an A100's kernel launches: a row of its own, so that time_s still adds up.
    outside = report["summary"]["step_time_s"] - sum(op["time_s"] or 0.0 for op in operations)
    if operations and abs(outside) > 1e-9 * report["summary"]["step_time_s"]:
        owned = {op["bound_by"] for op in operations}
        times = (result.get("results") or {}).get("time_by_component") or {}
        name = max((k for k in times if k not in owned), key=times.get, default="between operations")
        operations.append({**dict.fromkeys(operations[0]), "operation": f"({name})", "kind": "outside operations", "time_s": outside, "bound_by": name})
    resources = [{"resource": b["name"], "type": "boundary", "load": b["bytes_per_step"], "load_unit": "B", "peak_per_s": b["bandwidth_bytes_per_s"],
                  "energy_per_unit_j": b["energy_per_bit_j"], "energy_unit": "bit", "floor_s": b["time_floor_s"], "busy_s": b["actual_time_s"],
                  "energy_j": b["actual_energy_j"], "evidence": b.get("evidence"), "source": b.get("bandwidth_source"), "note": b.get("note")}
                 for b in report["boundaries"] if b.get("bytes_per_step") is not None]
    resources += [{"resource": c["unit"], "type": "compute", "load": c["flops_per_step"], "load_unit": "FLOP", "peak_per_s": c["peak_flops_per_s"],
                   "energy_per_unit_j": c["energy_per_op_j"], "energy_unit": "FLOP", "floor_s": c["time_floor_s"], "busy_s": c["actual_time_s"],
                   "energy_j": c["actual_energy_j"], "evidence": c.get("evidence"), "source": c.get("peak_source"), "note": c.get("note")} for c in report["compute"]]
    background = [{"part": k, "power_w": v, "energy_j": v * report["background"]["step_time_s"]} for k, v in (report["background"].get("by_component_w") or {}).items()]
    from vlsr import memory_views
    return {"operations": operations, "resources": resources, "background": background, **memory_views.views(result)}


def tables(model: str, chip: Any, *, batch: int = 1, context: int = 4096, phase: str = "decode") -> Dict[str, List[Dict[str, Any]]]:
    """``{"operations": [...], "resources": [...], "background": [...], "traffic": [...], ...}``, each a list of rows that ``pandas.DataFrame`` takes."""
    from vlsr import bundled, cli_input
    return rows(*capture(cli_input.check_model(bundled.model(str(model))), bundled.chip(chip) if isinstance(chip, str) else chip, batch=batch, context=context, phase=phase))


def files(report: Mapping[str, Any], result: Mapping[str, Any]) -> Dict[str, str]:
    """Name to text: a CSV for every table, ``tables.json`` with all of them, and ``report.json``, the roofline report."""
    tables_, out = rows(report, result), {}
    for name, table in tables_.items():
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=list(table[0]) if table else [])
        writer.writeheader()
        writer.writerows(table)
        out[f"{name}.csv"] = text.getvalue()
    out["tables.json"] = json.dumps(tables_, indent=1, default=float) + "\n"
    out["report.json"] = json.dumps(report, indent=1, default=float) + "\n"
    return out


def write(folder: Any, report: Mapping[str, Any], result: Mapping[str, Any]) -> List[Path]:
    """``files`` in a folder. Returns the paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in files(report, result).items():
        written.append(folder / name)
        with written[-1].open("w", newline="", encoding="utf-8") as handle:
            handle.write(text)
    return written


def archive(report: Mapping[str, Any], result: Mapping[str, Any], extra: Mapping[str, str] = {}) -> bytes:
    """``files``, and ``extra`` ones, as a zip: what the workbench's Data button gives."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w", zipfile.ZIP_DEFLATED) as out:
        for name, text in {**files(report, result), **extra}.items():
            out.writestr(name, text)
    return held.getvalue()

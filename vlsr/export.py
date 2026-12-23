"""A step's data as plain tables, for a notebook or a spreadsheet: ``vlsr roofline MODEL CHIP --data DIR`` or ``vlsr.tables(MODEL, CHIP)``.

operations  one row for every operation of the step, in the order it runs: time, energy, FLOPs, bytes from HBM, what it waited for,
            and ``t_<resource>_s``, the time it asks of each resource. ``time_s`` adds up to the step.
resources   one row for every boundary and compute unit: load, peak rate, energy a bit or an operation, floor and busy time, and where the rate comes from.
background  watts that no operation owns: leakage, standby, clocks.
traffic, occupancy, working_set, mapping: what a memory architect asks for (vlsr/memory_views.py).
Units are SI. Nothing is rounded.
"""
from __future__ import annotations

import csv
import json
import re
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


def rows(report: Mapping[str, Any], result: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    ops = (result.get("report") or {}).get("ops") or []
    terms = sorted({term for op in ops for term in (op.get("terms_s") or {})})
    operations = []
    for op in ops:
        layer = re.match(r"^L(\d+)\.", op["name"])
        operations.append({"operation": op["name"], "layer": int(layer.group(1)) if layer else None, "kind": op.get("kind"), "time_s": op.get("time_s"),
                           "energy_j": op.get("energy_j"), "flops": op.get("flops"), "hbm_bytes": (op.get("bytes_by_level") or {}).get("hbm"),
                           "bound_by": op.get("bound_by"), **{f"t_{re.sub(r'[^A-Za-z0-9]+', '_', t)}_s": (op.get("terms_s") or {}).get(t) for t in terms}})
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


def write(folder: Any, report: Mapping[str, Any], result: Mapping[str, Any]) -> List[Path]:
    """The tables as CSV files and the whole report as JSON."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in rows(report, result).items():
        path = folder / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            out = csv.DictWriter(handle, fieldnames=list(table[0]) if table else [])
            out.writeheader()
            out.writerows(table)
        written.append(path)
    written.append(folder / "report.json")
    written[-1].write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    return written

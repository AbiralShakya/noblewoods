"""One page with the same step before and after an idea: what changed, when each part is busy, which tensors move, and what sets each rate.

``Comparison.save(folder)`` writes ``index.html`` (no server, no network), ``trace.json`` and the tables as CSV. The page holds data, units and sources.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

_ROW = ("load", "load_unit", "peak_per_s", "floor_s", "busy_s", "energy_per_unit_j", "energy_unit", "energy_j", "evidence", "source")


def _side(side: Any) -> Dict[str, Any]:
    summary = side.report["summary"]
    ops = [{"name": o["name"], "layer": o.get("layer"), "kind": o.get("kind"), "start": o.get("start_s"), "time": o.get("time_s"), "energy": o.get("energy_j"),
            "flops": o.get("flops"), "limit": o.get("bound_by"), "terms": {k: v for k, v in (o.get("terms_s") or {}).items() if v}, "bytes": o.get("bytes_by_level") or {}}
           for o in (side.result.get("report") or {}).get("ops") or []]
    moves = [{"op": op.name, "layer": op.layer, "tensor": a.tensor.name, "class": a.tensor.cls, "format": a.tensor.fmt, "read": a.read_bytes, "write": a.write_bytes}
             for op in (side.step.ops if side.step is not None else ()) for a in op.accesses if a.read_bytes or a.write_bytes]
    resources = {r["resource"]: {k: r[k] for k in _ROW} for r in side.tables()["resources"]}
    idle = max(0.0, summary["step_time_s"] - sum(o["time"] or 0.0 for o in ops)) if ops else None
    return {"idle_s": idle, "summary": {k: summary.get(k) for k in ("step_time_s", "step_energy_j", "tokens_per_s", "j_per_token", "power_w", "time_floor_s", "time_bound_by")},
            "operations": ops, "moves": moves, "resources": resources}


def _name(path: Any) -> str:
    """A model's or a chip's name, never the folder it was read from."""
    path = Path(str(path))
    return path.parent.name if path.name == "config.json" else path.stem if path.suffix in (".yaml", ".yml", ".json") else path.name


def _changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> List[str]:
    """Operations whose time, limit or traffic differs, and those only one side has."""
    def table(side):
        seen = {o["name"]: [o["time"], o["limit"], o["flops"], sorted(o["bytes"].items())] for o in side["operations"]}
        for m in side["moves"]:
            seen.setdefault(m["op"], []).append([m["tensor"], m["read"], m["write"]])
        return seen
    b, a = table(before), table(after)
    return [n for n in dict.fromkeys([*b, *a]) if b.get(n) != a.get(n)]


def measured(report: Mapping[str, Any], result: Mapping[str, Any], step: Any = None) -> Dict[str, Any]:
    """Past predictions of this chip in this phase against measurements, and the time this step would take if it were wrong by as much. Empty where nobody measured, or measured another number format, chip file or way of running the step."""
    built = (getattr(step, "meta", None) or {}).get("build_options") or {}
    formats = {part for op in (result.get("report") or {}).get("ops") or [] if op.get("kind") == "matmul" for part in str(op.get("compute_fmt")).split("/")}
    for score in json.loads(Path(__file__).with_name("measured.json").read_text(encoding="utf-8"))["scores"]:
        if score["chip"] == _name(report["chip"]) and score["phase"] == report["phase"] and report.get("chips") in (None, 1) and score.get("format") in (None, *formats) and (not score.get("format") or len(formats) == 1) \
                and all(built.get(k) == want for k, want in (score.get("build") or {}).items()):
            low, high = min(score["errors"]), max(score["errors"])
            time = report["summary"]["step_time_s"]
            return {**score, "least": low, "most": high, "step_time_s": None if score.get("part") else sorted((time / (1 + high), time / (1 + low)))}
    return {}


def trace(found: Any) -> Dict[str, Any]:
    """Everything the page draws, in SI units, unrounded."""
    before, after = _side(found.before), _side(found.after)
    r = found.before.report
    return {"idea": found.idea.name, "source": found.idea.source, "assumes": list(found.idea.assumes),
            "point": {"model": _name(r["model"]), "chip": _name(r["chip"]), **{k: r.get(k) for k in ("phase", "batch", "context", "chips")}},
            "chip_after": _name(found.after.report["chip"]),
            "changed": _changed(before, after), "before": {**before, "measured": measured(r, found.before.result, found.before.step)}, "after": {**after, "measured": measured(found.after.report, found.after.result, found.after.step)}}


def page(found: Any) -> str:
    data = json.dumps(trace(found), default=float).replace("<", "\\u003c")
    return _PAGE.replace("__TITLE__", html.escape(found.idea.name)).replace("__DATA__", data)


def save(found: Any, folder: Any) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "trace.json").write_text(json.dumps(trace(found), default=float) + "\n", encoding="utf-8")
    for name, rows in found.tables().items():
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            out = csv.DictWriter(handle, fieldnames=keys)
            out.writeheader()
            out.writerows(rows)
    index = folder / "index.html"
    index.write_text(page(found), encoding="utf-8")
    return index


_PAGE = (Path(__file__).with_name("view.html")).read_text(encoding="utf-8")

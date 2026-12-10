"""Read measured link toggle probabilities for the evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from noblewoods._resources import resource_path

JSON_PATH = resource_path("data", "derivations", "link_activity.json")


def table_from_json(path: Path = JSON_PATH) -> Dict[str, Dict[str, float]]:
    """``{class: {fmt: activity}}`` from the published JSON."""
    d = json.loads(Path(path).read_text())
    return {cls: {fmt: float(v["value"]) for fmt, v in per.items()} for cls, per in d["evaluator"]["by_class_fmt"].items()}


def activity_map(wl: Any, table: Optional[Mapping[str, Mapping[str, float]]] = None,
                 strict: bool = False) -> Dict[str, float]:
    """The evaluator's ``link_activity`` for workload ``wl``: ``{tensor name: toggle probability}`` from
    each tensor's class and format (``table``: :func:`table_from_json` by default). Classes or formats the
    table has no measurement for are left out (charged at the link's characterized activity), or raise
    with ``strict``. recurrent_state (DeltaNet/SSM state) is not measured and is left out."""
    table = table if table is not None else table_from_json()
    out: Dict[str, float] = {}
    for op in wl.ops:
        for a in op.accesses:
            t = a.tensor
            v = table.get(t.cls, {}).get(t.fmt)
            if v is None:
                if strict:
                    raise KeyError(f"no measured link activity for {t.name} ({t.cls}, {t.fmt})")
                continue
            out[t.name] = float(v)
    return out

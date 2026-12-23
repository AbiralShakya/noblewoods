"""Power and energy per token of the chips that run a step, apart from the idle rest of the box a preset describes.

A preset may describe a server of eight. The evaluator's ``j_per_token`` and ``system_power_w`` cover every installed chip, idle ones included, and
``power_w`` is one chip's. A headline is about the chips that run the model, as ``vlsr roofline`` prices them; the box is said beside it."""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def running(res: Mapping[str, Any], workload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``system_power_w`` and ``j_per_token`` of the chips that run the step, and ``installed_chips``. Where some are idle, ``installed_power_w`` and
    ``installed_j_per_token`` as well, the evaluator's own numbers for the box. ``res`` is a result's ``results``."""
    detail = res.get("thermal_detail") if isinstance(res.get("thermal_detail"), Mapping) else {}
    idle = detail.get("installed_idle") if isinstance(detail.get("installed_idle"), Mapping) else {}
    active = _num(res.get("chips"))
    installed = _num(idle.get("installed_rank_slots")) or _num((workload or {}).get("installed_ranks")) or active
    power, jpt, tps = _num(res.get("system_power_w")), _num(res.get("j_per_token")), _num(res.get("tokens_per_s"))
    chip, idle_w = _num(res.get("power_w")), _num(idle.get("power_w"))
    if power is None:
        if jpt is not None and tps is not None:
            power = jpt * tps
        elif chip is not None and active:
            power = chip * active + (idle_w or 0.0)
    out = {"system_power_w": power, "j_per_token": jpt, "installed_chips": int(installed) if installed else None}
    if power is not None and active and installed and active < installed:
        own = power - idle_w if idle_w is not None else chip * active if chip is not None else None
        out.update(installed_power_w=power, installed_j_per_token=jpt, system_power_w=own, j_per_token=own / tps if jpt is not None and own is not None and tps else None)      # energy withheld stays withheld
    return out


def box_note(row: Mapping[str, Any], active: Any) -> Optional[str]:
    """What the idle chips add, or None when every installed chip runs."""
    if row.get("installed_power_w") is None:
        return None
    idle = row["installed_chips"] - int(active)
    energy = f", {row['installed_j_per_token']:.4g} J/token" if row.get("installed_j_per_token") else ""
    return f"the preset installs {row['installed_chips']} chips; with the {idle} idle one{'s' if idle > 1 else ''}: {row['installed_power_w']:,.1f} W{energy}"

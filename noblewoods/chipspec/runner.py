"""Run the full simulator for a compiled chip at one (batch, context) point and summarize the result.

Design bases apply the study runners' die edits (dossier/scripts/mbu_run.py, qwen4_circuits/scripts/qc_run.py) inside
a scope: the logic-generator overrides are installed for the call and removed afterwards, so nothing leaks into other
evaluations in the same process. The summary keeps per-op-type aggregates (time, energy by component), energy per
token by component, time by limiting class, and optionally the per-op ledger.
"""
from __future__ import annotations

import copy
import json
import re
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent


def short(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", "", re.sub(r"^L\d+\.", "", name))


def _ops(report) -> list:
    out = []
    for o in report.get("ops") or []:
        terms = o.get("terms_s") or {}
        out.append(dict(name=o["name"], kind=o.get("kind"), time_s=o["time_s"], bound_by=o.get("bound_by"),
                        terms_s={k: v for k, v in terms.items() if isinstance(v, (int, float)) and v > 0},
                        bytes_by_level=o.get("bytes_by_level"), energy_j=o.get("energy_j"),
                        energy_by_component=o.get("energy_by_component"), ops=o.get("ops")))
    return out


def summarize(ops) -> Dict[str, Any]:
    by_op = defaultdict(lambda: defaultdict(float)); bound = defaultdict(float)
    for o in ops:
        agg = by_op[short(o["name"])]
        agg["time_s"] += o["time_s"]; agg["count"] += 1
        for k, v in (o.get("energy_by_component") or {}).items():
            agg[f"E_{k}"] += v
        bound[str(o.get("bound_by"))] += o["time_s"]
    return {"by_op": {k: dict(v) for k, v in by_op.items()}, "bound_s": dict(bound)}


@contextmanager
def _design_scope(edits: Dict[str, Any]):
    """Install the redesign's logic-generator edits for the duration of one evaluation."""
    import noblewoods.logic as lg
    hand = json.loads((HERE / "data/ch4_hand_022.json").read_text())
    exp = json.loads((HERE / "data/ch4_exp_unit.json").read_text())["simulator_inputs"]
    arrays = int(edits.get("array_count", 8)); vmul = int(edits.get("vector_multiple", 1))
    vb0, lp0 = lg.vector_bank, lg.logic_profile

    def vb(*a, **k):
        row, src = vb0(*a, **k)
        row = copy.deepcopy(row)
        banks = 32 * vmul // arrays            # FPnew banks per array: 128 x vmul lanes over the die
        for f in ("vector_lanes", "vector_dividers"):
            row[f] *= banks
        for f in ("core_area_um2", "cell_area_um2", "leakage_w", "idle_pj_per_cycle", "idle_internal_pj_per_cycle"):
            row[f] *= banks
        for rec in row["recipes"].values():
            rec["ideal_results_per_cycle"] *= banks
        if edits.get("exp_unit"):
            lanes = row["vector_lanes"]
            row["instructions"]["exp"] = {"resource": "lanes", "issue_cycles": 1, "result_latency_cycles": exp["latency_cycles"],
                                          "dynamic_pj": exp["energy_pj_per_result"]}
            row["recipes"].pop("exp", None)
            row["core_area_um2"] += lanes * exp["area_um2"]; row["cell_area_um2"] += lanes * exp["area_um2"]
            row["leakage_w"] += lanes * exp["leakage_w"]
        return row, src

    def lp(*a, **k):
        p = lp0(*a, **k)
        m = p["compute"][0]
        if edits.get("fold_pipelined"):
            m["fold_pipelining"] = "pipelined"; m["partial_sum_unit"] = None
        if edits.get("accumulator_hand"):
            m["area_mm2"] += m["count"] * hand["accumulator"]["area_mm2_per_array"]
            p["logic_area_estimate_mm2"] += m["count"] * hand["accumulator"]["area_mm2_per_array"]
        n = edits.get("weight_load_rows")
        if n:
            clk = p["matrix"]["clock_ghz"] * 1e9; rows = m["shape"][0]
            m["weight_load_rows_per_cycle"] = n; m["weight_load_mode"] = "broadcast"
            ing = p["ingress"]; ing["rows_per_cycle"] = n; ing["tile_load_cycles"] = rows // n
            ing["per_array_bytes_per_s"] = {f: v * n for f, v in ing["per_array_bytes_per_s"].items()}
            ing["peak_bytes_per_s"] = {f: v * n for f, v in ing["peak_bytes_per_s"].items()}
            cnt = m["count"]
            byfmt = {f: cnt * (ing["per_array_bytes_per_s"][f] + rows * {"int8": 1, "bf16": 2}[f] * clk)
                     for f in ing["per_array_bytes_per_s"]}
            m["operand_ingress_bytes_per_s_by_format"] = byfmt; m["operand_ingress_bytes_per_s"] = max(byfmt.values())
            bc = hand["broadcast"]
            w = {f: bc["write_pj_per_weight"][f] for f in m["stationary_write_energy_pj"]}
            m["stationary_write_energy_pj"] = dict(w); m["weight_load_pj_per_pe"] = dict(w)
            m["area_mm2"] += cnt * bc["area_mm2_per_array"][str(n)]
            p["logic_area_estimate_mm2"] += cnt * bc["area_mm2_per_array"][str(n)]
        return p

    lg.vector_bank, lg.logic_profile = vb, lp
    try:
        yield
    finally:
        lg.vector_bank, lg.logic_profile = vb0, lp0


def _mutate(d, chip, model):
    from noblewoods.chipspec import _set_path
    e = chip.design_edits
    d["workload"]["model"] = str(model)
    if d["workload"].get("phase") == "decode" and _CONTEXT.get("decode"):
        d["workload"]["context"] = int(_CONTEXT["decode"])
    hw = d["hardware"]
    if "hbm_stacks" in e:
        next(t for t in hw["tiers"] if t["name"] == "hbm")["instances"] = e["hbm_stacks"]
    if "controller_length_mm" in e:
        hw["dies"][0]["controller_length_mm"] = e["controller_length_mm"]
    if "array_count" in e:
        hw["logic"]["array_count"] = e["array_count"]
    if e.get("weight_prefetch"):
        d.setdefault("options", {})["weight_prefetch"] = {"source": "hbm", "staging": "sram"}
    if e.get("vector_circuits"):
        hw["logic"]["vector_circuits"] = copy.deepcopy(e["vector_circuits"])
    for path, v in (e.get("overrides") or {}).items():
        _set_path(d, path, v, "overrides")


_CONTEXT: Dict[str, Any] = {}


def evaluate(chip, model, batch: int, context: int, phase: str = "decode", keep_ops: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    _CONTEXT["decode"] = context if phase == "decode" else None
    model = str(Path(model).expanduser().resolve())
    captured: Dict[str, Any] = {}
    if chip.kind == "design":
        import noblewoods.design as design_mod
        import noblewoods.packaging_compare as pc
        path = chip.base_path.with_name(f"{chip.design_edits.get('package_kind', chip.base_path.stem)}.yaml")
        orig_eval, orig_design = design_mod.evaluate_config, pc._design

        def ev(*a, **k):
            r = orig_eval(*a, **k); captured["result"] = r; return r

        def _design(*a, **k):
            d = orig_design(*a, **k); _mutate(d, chip, model); return d
        design_mod.evaluate_config, pc._design = ev, _design
        try:
            with _design_scope(chip.design_edits):
                row = pc.evaluate_point(str(path), phase, "shared", context if phase == "prefill" else None, batch)
        finally:
            design_mod.evaluate_config, pc._design = orig_eval, orig_design
        out = {"feasible": bool(row.get("feasible")), "tokens_per_s": row.get("tokens_per_s"),
               "energy_j_per_token": row.get("energy_j_per_token"), "step_time_s": row.get("step_time_s"),
               "energy_j_per_token_by_component": row.get("energy_j_per_token_by_component"),
               "error": row.get("error")}
    else:
        from noblewoods.design import evaluate_config
        from noblewoods.mappers.base import EvaluationError
        wl = {"model": model, "phase": phase, "batch": int(batch), "context": int(context),
              "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
        try:
            r = evaluate_config({"hardware": copy.deepcopy(chip.hardware), "workload": wl}, detail="operation_times",
                                config_dir=chip.base_path.parent)
            captured["result"] = r
            res = r["results"]
            out = {"feasible": bool(res.get("feasible", True)), "tokens_per_s": res.get("tokens_per_s"),
                   "energy_j_per_token": res.get("energy_j_per_token") or res.get("j_per_token"),
                   "step_time_s": res.get("step_time_s"), "energy_j_per_token_by_component": None, "error": None}
        except (EvaluationError, ValueError) as e:
            out = {"feasible": False, "error": f"{type(e).__name__}: {e}"}
    res = captured.get("result")
    if out.get("feasible") and res is not None and "report" in res:
        ops = _ops(res["report"])
        out.update(summarize(ops))
        if keep_ops:
            out["ops"] = ops
    out.update(batch=int(batch), context=int(context), phase=phase, wall_s=time.time() - t0, chip=chip.name,
               spec_hash=chip.hash)
    return out


class _ResidencyPassed(BaseException):
    """Raised (and caught here) once the simulator's own residency planner has placed every tensor."""


def residency_fits(chip, model, batch: int, context: int, phase: str = "decode"):
    """Capacity check by the simulator's residency planner, stopped as soon as it succeeds (seconds, not minutes).
    Returns (True, None) or (False, reason)."""
    import noblewoods.evaluate as ev
    orig = ev.plan_residency

    def probe(*a, **k):
        out = orig(*a, **k)
        raise _ResidencyPassed()
    ev.plan_residency = probe
    try:
        row = evaluate(chip, model, batch, context, phase)
    except _ResidencyPassed:
        return True, None
    finally:
        ev.plan_residency = orig
    if row.get("feasible"):
        return True, None      # the planner was not on this path; the full run passed
    return False, row.get("error")

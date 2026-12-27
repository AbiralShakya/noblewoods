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

from vlsr.accuracy import alone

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
    import vlsr.logic as lg
    hand = json.loads((HERE / "data/ch4_hand_022.json").read_text())
    exp = json.loads((HERE / "data/ch4_exp_unit.json").read_text())["simulator_inputs"]
    sfu = json.loads((HERE / "data/sfu.json").read_text())["simulator_inputs"] if edits.get("sfu") else None
    arrays = int(edits.get("array_count", 8)); vmul = int(edits.get("vector_multiple", 1))
    vb0, lp0 = lg.vector_bank, lg.logic_profile

    def vb(*a, **k):
        row, src = vb0(*a, **k)
        row = copy.deepcopy(row)
        # Each array's share of the die's FPnew banks (32 x vmul banks, 128 x vmul lanes). The share is fractional when
        # the arrays do not divide the banks, so the die keeps its stated lanes, area and leakage at any array count.
        banks, rest = divmod(32 * vmul, arrays)
        banks += rest / arrays if rest else 0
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
        if sfu:
            # One SFU per FPnew bank, its own issue port: reciprocal and rsqrt leave the iterative divider (whose
            # recipes they were: div, and sqrt + div); true divisions stay there.
            units = banks * sfu["units_per_bank"]
            row["sfu_units"] = units
            for op, pj in sfu["energy_pj_per_result"].items():       # recip, rsqrt, and log2 / exp2 if measured
                row["instructions"][op] = {"resource": "sfu", "issue_cycles": sfu["issue_cycles"],
                                           "result_latency_cycles": sfu["latency_cycles"], "dynamic_pj": pj}
                row["recipes"].pop(op, None)
            # natural log and (without the exp unit) exp then run as vector_recipes.SFU_RECIPES on the SFU and lanes
            from vlsr.vector_recipes import SFU_RECIPES, steps_for
            for name in SFU_RECIPES:
                if name not in row["instructions"] and steps_for(name, row["instructions"]) is SFU_RECIPES[name]:
                    row["recipes"].pop(name, None)
            row["core_area_um2"] += units * sfu["area_um2"]; row["cell_area_um2"] += units * sfu["cell_area_um2"]
            row["leakage_w"] += units * sfu["leakage_w"]
            row["idle_pj_per_cycle"] += units * sfu["idle_pj_per_cycle"]    # its clock tree and registers, idle
        return row, src

    def lp(*a, **k):
        p = lp0(*a, **k)
        m = p["compute"][0]
        if edits.get("fold_pipelined"):
            m["fold_pipelining"] = "pipelined"; m["partial_sum_unit"] = None
        if edits.get("accumulator_hand"):
            m["area_mm2"] += m["count"] * hand["accumulator"]["area_mm2_per_array"]
            p["logic_area_estimate_mm2"] += m["count"] * hand["accumulator"]["area_mm2_per_array"]
        if edits.get("sums_per_block"):
            added = m["count"] * area_mm2(m["shape"], edits["sums_per_block"])
            m["area_mm2"] += added
            p["logic_area_estimate_mm2"] += added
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

    from vlsr.accuracy import scope as accuracy
    from vlsr.mappers.online_stripes import folds
    from vlsr.mappers.score_buffers import buffers
    from vlsr import epilogue, working_room
    from vlsr.mappers import sum_home
    from vlsr.mappers.sum_readback import area_mm2, sums as separate_sums
    lg.vector_bank, lg.logic_profile = vb, lp
    from vlsr.array_design import scope as _array_design          # opt-in compute.arrays shape / dataflow / buffer
    from vlsr.circuit_parts import installed as circuits
    try:
        with _array_design(edits.get("array_design")), folds(edits.get("attention_folds")), \
                buffers(edits.get("score_buffers")), separate_sums(edits.get("sums_per_block")), \
                sum_home.scope(sum_home.SumHome(**edits["sums_in"]) if edits.get("sums_in") else None), working_room.scope(edits.get("placement_order")), epilogue.scope(edits.get("epilogue")), \
                accuracy(edits.get("accuracy"), hbm_stacks=int(edits.get("hbm_stacks", 4))), \
                circuits(edits.get("circuits"), edits.get("accuracy"), edits.get("bus_clock_ratio")):       # the base package has 4 stacks
            yield
    finally:
        lg.vector_bank, lg.logic_profile = vb0, lp0


def _asap7_power_gate():
    """Break-even time of the array power gate solved for ASAP7 (data/techpacks/asap7.yaml), over one 64x64 int8 array at 27 C."""
    from vlsr._resources import resource_path
    from vlsr.spec import load_yaml
    stack, found = [load_yaml(resource_path("data", "techpacks", "asap7.yaml"))], None
    while stack and found is None:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("id") == "lever.power_gate_header.sram.TT_0.7V_27C":
                found = node["value"]
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return {"t_breakeven_s": found["breakeven_cycles_1ghz"] * 1e-9,
            "source": "ASAP7 PMOS header, ngspice, 0.7 V 27 C: break-even 5,895 ns (data/techpacks/asap7.yaml). Wake time, off ratio and "
                      "header area are still the 45 nm ones."}


def _set_hbm_device(tier, device):
    """Pin rate, height and die size of an HBM tier that states its rates (chip spec: memory.hbm). The footprint and the pins stay."""
    from vlsr.spec import parse_bytes
    rates = tier["rates"]
    old_dice = tier["stack_dice"]
    dice = device.get("stack_dice", old_dice)
    gibit = device.get("die_gibit", round(parse_bytes(rates["capacity"]) * 8 / old_dice / (1 << 30)))
    rate = device.get("pin_rate_gbps", rates["lane_rate_gbps"])
    tier["stack_dice"] = dice
    rates.update(capacity=f"{dice * gibit // 8}GiB", lane_rate_gbps=rate, bandwidth=f"{rates['data_io_bits'] * rate / 8000:.10g}TB/s")
    rates["assumptions"] = {**(rates.get("assumptions") or {}),
                            "capacity": f"Chip spec: {dice} dice of {gibit} Gibit in a stack.",
                            "bandwidth": f"Chip spec: {rates['data_io_bits']} DQ signals at {rate:g} Gb/s."}


def _mutate(d, chip, model):
    from vlsr.chipspec import _set_path
    e = chip.design_edits
    d["workload"]["model"] = str(model)
    if d["workload"].get("phase") == "decode" and _CONTEXT.get("decode"):
        d["workload"]["context"] = int(_CONTEXT["decode"])
    hw = d["hardware"]
    if e.get("asserted"):
        # block cards re-specifying the design's blocks: the engine's own user-assertion path (vlsr.asserted)
        d["asserted"] = {**(d.get("asserted") or {}), **e["asserted"]}
    if "hbm_stacks" in e:
        next(t for t in hw["tiers"] if t["name"] == "hbm")["instances"] = e["hbm_stacks"]
    if "hbm_device" in e:
        _set_hbm_device(next(t for t in hw["tiers"] if t["name"] == "hbm"), e["hbm_device"])
    if "controller_length_mm" in e:
        hw["dies"][0]["controller_length_mm"] = e["controller_length_mm"]
    if "outline_mm" in e:
        hw["dies"][0].update(outline_mm=list(e["outline_mm"]), area_mm2=e["outline_mm"][0] * e["outline_mm"][1])
    if "bus_clock_ratio" in e:
        hw["dies"][0]["bus_clock_ratio"] = e["bus_clock_ratio"]
    if "array_count" in e:
        hw["logic"]["array_count"] = e["array_count"]
    if "vector_banks_per_array" in e:
        hw["logic"]["vector_banks_per_array"] = e["vector_banks_per_array"]
    for key in ("bank_mapping", "wide_io"):
        if f"hbm_{key}" in e:
            next(t for t in hw["tiers"] if t["name"] == "hbm")[key] = copy.deepcopy(e[f"hbm_{key}"])
    if e.get("hbm_column_spacing") or e.get("hbm_controller_slice"):
        tier = next(t for t in hw["tiers"] if t["name"] == "hbm")
        if e.get("hbm_column_spacing"):
            tier["column_spacing"] = e["hbm_column_spacing"]
        if e.get("hbm_controller_slice"):
            tier["controller_slice"] = e["hbm_controller_slice"]
    if e.get("placement"):
        d["placement"] = [*(d.get("placement") or []), *copy.deepcopy(e["placement"])]
    if "fixed_junction_c" in e:
        hw["thermal"] = {**(hw.get("thermal") or {}), "fixed_junction_c": e["fixed_junction_c"]}
    if e.get("package_technology"):
        # vlsr.design activates it for the whole evaluation (silicon.tech.load_tech overlay).
        hw.setdefault("package", {})["technology"] = e["package_technology"]
    if e.get("gdn_qk_l2norm"):           # separate_pass: the GDN q/k l2norm lowering of runs before Dec 20 2026
        d["workload"].setdefault("build", {})["gdn_qk_l2norm"] = e["gdn_qk_l2norm"]
    for name in ("recurrent_replay_window", "recurrent_replay_products"):       # ReplaySSM decode, off unless stated
        if e.get(name):
            d["workload"].setdefault("build", {})[name] = e[name]
    if e.get("fp32_matmul_lowering"):    # legacy_resplit: the fp32-matmul lowering of runs before Dec 20 2026
        d["workload"].setdefault("build", {})["fp32_matmul_lowering"] = e["fp32_matmul_lowering"]
    if e.get("sampling"):      # the decode step's token sampler (workloads/sampling.py), over the base's choice
        impl, policy = {"gumbel_max": ("gumbel_max", "categorical"), "streaming": ("streaming", "categorical"),
                        "greedy": ("gumbel_max", "greedy")}[e["sampling"]]
        build = d["workload"].setdefault("build", {})
        build["sampling_implementation"], build["sampling_policy"] = impl, policy
    if e.get("power"):         # chip spec power: block -> the engine's opt-in idle-power options (data/power_modes.json)
        card = json.loads((HERE / "data/power_modes.json").read_text())
        pw, logic = e["power"], hw["logic"]
        if "arrays" in pw.get("clock_gating", ""):
            logic["array_clock_gating"] = dict(card["array_clock_gating"])
        if "vector" in pw.get("clock_gating", ""):
            logic["vector_clock_gating"] = dict(card["vector_clock_gating"])
        if pw.get("power_gating") == "race_to_idle":
            logic["array_power_modes"] = dict(card["array_power_modes"], mode="race_to_idle")
            if (e.get("accuracy") or {}).get("power_gate_breakeven") and e.get("node_nm") == 7:
                logic["array_power_modes"].update(_asap7_power_gate())
        if pw.get("dram_states"):
            logic["memory_power_states"] = dict(card["memory_power_states"][pw["dram_states"]])
        if pw.get("dvfs") == "array_kernels":
            logic["array_power_modes"] = dict(card["array_power_modes"], mode="dvfs", **card.get("dvfs_law", {}))
    if e.get("array_design"):
        from vlsr.array_design import edit_design
        edit_design(hw, e["array_design"], int(hw["logic"]["array_count"]))
    if e.get("weight_prefetch"):
        d.setdefault("options", {})["weight_prefetch"] = {"source": "hbm", "staging": "sram"}
    if e.get("vector_circuits"):
        hw["logic"]["vector_circuits"] = copy.deepcopy(e["vector_circuits"])
    stated_mapper = (chip.spec.get("options") or {}).get("mapper")
    if stated_mapper:
        d.setdefault("options", {})["mapper"] = stated_mapper
    if _CONTEXT.get("exclude_terms"):
        opts = d.setdefault("options", {})
        opts["exclude_terms"] = list(dict.fromkeys([*(opts.get("exclude_terms") or []), *_CONTEXT["exclude_terms"]]))
    for path, v in (e.get("overrides") or {}).items():
        _set_path(d, path, v, "overrides")
    if e.get("arrays_wired"):               # compute.arrays.in_use, on the sizes the chip file ends up with
        from vlsr.chipspec.arrays_in_use import wire
        wire(hw["tiers"], e["arrays_wired"])


_CONTEXT: Dict[str, Any] = {}


@alone
def design_document(chip, model, batch: int, context: int, phase: str = "decode") -> Dict[str, Any]:
    """The design mapping a design-base chip's point is evaluated on: its packaging design with the comparison's
    shared clock, then the spec's design edits (stacks, controller route, arrays, vector banks, HBM knobs,
    placement, prefetch, thermal mode). The logic-generator edits of ``_design_scope`` are not in the mapping:
    evaluated on its own (``vlsr design``), it runs the logic generator's defaults."""
    import vlsr.packaging_compare as pc
    if chip.kind != "design":
        raise ValueError("design_document: only design-base chips have a design mapping")
    model = str(Path(model).expanduser().resolve())
    path = chip.base_path.with_name(f"{chip.design_edits.get('package_kind', chip.base_path.stem)}.yaml")
    d = pc._design(str(path), phase, "shared", context if phase == "prefill" else None, batch)
    saved = dict(_CONTEXT)
    _CONTEXT.update(decode=context if phase == "decode" else None, exclude_terms=getattr(chip, "exclude_terms", ()))
    try:
        _mutate(d, chip, model)
    finally:
        _CONTEXT.clear(); _CONTEXT.update(saved)
    return copy.deepcopy(dict(d))


PROVENANCE_KEYS = ("assumptions_used", "default_assumptions", "asserted", "model_status", "validation_status",
                   "excludes", "terms", "term_coverage", "warnings", "energy_by_component", "time_by_component",
                   "power_w", "throttle_factor", "effective_clock_ghz", "clock_limited_by", "kernels_per_step",
                   "residency_by_level")


def provenance(result) -> Dict[str, Any]:
    """What the evaluator says about where a result's numbers come from: its assumptions, asserted inputs, model and
    validation status per term, excluded terms, the physical floor and the thermal operating point."""
    res = (result or {}).get("results") or {}
    out = {k: res[k] for k in PROVENANCE_KEYS if k in res}
    floor = (result or {}).get("physical_floor") or ((result or {}).get("constraints") or {}).get("physical_floor")
    if floor is not None:
        out["physical_floor"] = floor
    th = res.get("thermal_detail") or ((result or {}).get("constraints") or {}).get("thermal")
    if th:
        out["thermal"] = {k: v for k, v in th.items() if isinstance(v, (str, int, float, bool)) or v is None}
    return json.loads(json.dumps(out, default=str))


def _find(tree, key):
    """The first value stored under ``key`` anywhere in a nested result (None when absent)."""
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get(key) is not None:
                return node[key]
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


def _dies(hardware):
    """The evaluated dies (name, role, node, area and any process-node scaling record), found in the described
    hardware of an evaluation result."""
    stack = [hardware]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            rows = node.get("dies")
            if isinstance(rows, list) and rows and all(isinstance(d, dict) and "area_mm2" in d for d in rows):
                return [{k: d.get(k) for k in ("name", "role", "node", "area_mm2", "outline_mm", "node_scaling") if k in d}
                        for d in rows]
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


@alone
def evaluate(chip, model, batch: int, context: int, phase: str = "decode", keep_ops: bool = False,
             exclude_terms=(), keep_result: bool = False, options=None) -> Dict[str, Any]:
    if chip.design_edits.get("arrays_in_use") == "best":
        from vlsr.chipspec.arrays_in_use import best

        return best(evaluate, chip, model, batch, context, phase, keep_ops=keep_ops, exclude_terms=exclude_terms,
                    keep_result=keep_result, options=options)
    t0 = time.time()
    _CONTEXT["decode"] = context if phase == "decode" else None
    excluded = tuple(dict.fromkeys((*getattr(chip, "exclude_terms", ()), *exclude_terms)))
    _CONTEXT["exclude_terms"] = excluded
    model = str(Path(model).expanduser().resolve())
    captured: Dict[str, Any] = {}
    if chip.kind == "design":
        import vlsr.design as design_mod
        import vlsr.packaging_compare as pc
        path = chip.base_path.with_name(f"{chip.design_edits.get('package_kind', chip.base_path.stem)}.yaml")
        orig_eval, orig_design = design_mod.evaluate_config, pc._design

        def ev(*a, **k):
            r = orig_eval(*a, **k); captured["result"] = r; return r

        def _design(*a, **k):
            d = orig_design(*a, **k); _mutate(d, chip, model)
            if options:
                d.setdefault("options", {}).update(options)
            return d
        design_mod.evaluate_config, pc._design = ev, _design
        from vlsr import node_scaling
        try:
            with _design_scope(chip.design_edits), node_scaling.use(chip.design_edits.get("node_nm"), clock_basis=chip.design_edits.get("clock_basis")):
                row = pc.evaluate_point(str(path), phase, "shared", context if phase == "prefill" else None, batch)
        finally:
            design_mod.evaluate_config, pc._design = orig_eval, orig_design
        out = {"feasible": bool(row.get("feasible")), "tokens_per_s": row.get("tokens_per_s"),
               "energy_j_per_token": row.get("energy_j_per_token"), "step_time_s": row.get("step_time_s"),
               "energy_j_per_token_by_component": row.get("energy_j_per_token_by_component"),
               "error": row.get("error")}
        if row.get("feasible") is None and row.get("nominal_tokens_per_s"):
            # The evaluator left the point unverified (e.g. the thermal term excluded: no static power, no step
            # energy). Keep its nominal rate and step time, labelled, for diagnostic (isothermal) use.
            out.update(unverified=list(row.get("unverified_reasons") or [row.get("error")]),
                       nominal_tokens_per_s=row.get("nominal_tokens_per_s"), step_time_s=row.get("step_time_s"))
        prov = node_scaling.provenance(chip.design_edits.get("node_nm"), chip.design_edits.get("clock_basis"),
                                       (chip.design_edits.get("accuracy") or {}).get("node_chain"))
        if prov:
            out["process"] = prov
    else:
        from vlsr.design import evaluate_config
        from vlsr.mappers.base import EvaluationError
        wl = {"model": model, "phase": phase, "batch": int(batch), "context": int(context),
              "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
        cfg = {"hardware": copy.deepcopy(chip.hardware), "workload": wl}
        if excluded:
            cfg["options"] = {"exclude_terms": list(excluded)}
        if (chip.spec.get("options") or {}).get("mapper"):
            cfg.setdefault("options", {})["mapper"] = chip.spec["options"]["mapper"]
        if options:
            cfg.setdefault("options", {}).update(options)
        try:
            r = evaluate_config(cfg, detail="operation_times", config_dir=chip.base_path.parent)
            captured["result"] = r
            res = r["results"]
            # As the design rows (packaging_compare.evaluate_point): the mapped chip's own components, static included,
            # per token. The simulator's j_per_token also holds the GPUs the preset's board installs beside this one.
            jpt, per_step = res.get("energy_j_per_token") or res.get("j_per_token"), res.get("energy_by_component")
            comp = None
            if jpt and per_step:
                from vlsr.api import step_tokens
                scale = int(res.get("chips") or 1) / step_tokens(res, int(batch), int(context), phase)
                comp = {name: joules * scale for name, joules in per_step.items()}
                jpt = sum(comp.values())
            feasible = bool(res.get("feasible", True))
            # An infeasible point can still carry its nominal rates (a board over its power limit), so say why.
            out = {"feasible": feasible, "tokens_per_s": res.get("tokens_per_s"),
                   "energy_j_per_token": jpt, "step_time_s": res.get("step_time_s"),
                   "energy_j_per_token_by_component": comp,
                   "error": None if feasible else "; ".join(map(str, res.get("infeasibility_reasons") or ()))
                            or "the evaluator refused this point"}
        except (EvaluationError, ValueError) as e:
            out = {"feasible": False, "error": f"{type(e).__name__}: {e}"}
    res = captured.get("result")
    if (out.get("feasible") or out.get("unverified")) and res is not None and "report" in res:
        ops = _ops(res["report"])
        out.update(summarize(ops))
        if keep_ops:
            out["ops"] = ops
    if res is not None:
        out["provenance"] = provenance(res)
        dies = _dies(res.get("hardware"))
        if dies:
            out["dies"] = dies
        outline = _find(res.get("hardware"), "interposer_outline_mm2")
        if outline is not None:
            out["interposer_outline_mm2"] = outline
        import vlsr.packaging_compare as pc
        out["thermal"] = pc.thermal_summary(res)
        if keep_result:
            out["result"] = res          # the full simulator result (vlsr.roofline reads it)
        out["contraction_mapper"] = res.get("contraction_mapper")
        out["precision"] = dict((res.get("workload") or {}).get("precision") or {})
    from vlsr.engine_behaviour import provenance as _behaviour
    out.update(batch=int(batch), context=int(context), phase=phase, wall_s=time.time() - t0, chip=chip.name,
               spec_hash=chip.hash, exclude_terms=list(excluded),
               engine_behaviour=_behaviour(getattr(chip, "lowering", None)))
    return out


def inspect(chip, model) -> Dict[str, Any]:
    """The evaluator's inspection of the compiled hardware without simulating a point (vlsr.design.inspect_config):
    the compiled compute units, memory levels and links, its installed-cost proxy (vlsr.design_cost.cost_proxy, priced from the physical inventory and
    vlsr.cost's sourced price ranges) and the cost inputs it could not price."""
    from vlsr.design import inspect_config
    model = str(Path(model).expanduser().resolve())
    if chip.kind == "design":
        import vlsr.packaging_compare as pc
        path = chip.base_path.with_name(f"{chip.design_edits.get('package_kind', chip.base_path.stem)}.yaml")
        from vlsr import node_scaling
        with _design_scope(chip.design_edits), node_scaling.use(chip.design_edits.get("node_nm"), clock_basis=chip.design_edits.get("clock_basis")):
            d = pc._design(str(path), "decode", "shared", None, 1)
            _mutate(d, chip, model)
            r = inspect_config(d, config_dir=path.parent)
    else:
        r = inspect_config({"hardware": copy.deepcopy(chip.hardware)}, config_dir=chip.base_path.parent)
    return json.loads(json.dumps({k: r.get(k) for k in ("cost_proxy", "cost_missing", "cost_unpublished",
                                                         "compute", "memory", "links")}, default=str))


class _ResidencyPassed(BaseException):
    """Raised (and caught here) once the simulator's own residency planner has placed every tensor."""


@alone
def residency_fits(chip, model, batch: int, context: int, phase: str = "decode"):
    """Capacity check by the simulator's residency planner, stopped as soon as it succeeds (seconds, not minutes).
    Returns (True, None) or (False, reason)."""
    import vlsr.evaluate as ev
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


@alone
def hardware_spec(chip, model, batch: int, context: int, phase: str = "decode"):
    """The HardwareSpec an evaluation of this point builds (its rates, energies per bit and sources), for reports
    that need the declared constants beside the result (vlsr.roofline)."""
    from vlsr.design import _hardware, _hardware_config, _load_design_hardware
    if chip.design_edits.get("arrays_in_use"):
        from vlsr.chipspec.arrays_in_use import chosen
        chip = chosen(chip, model, batch, context, phase)
    if chip.kind == "design":
        import vlsr.packaging_compare as pc
        path = chip.base_path.with_name(f"{chip.design_edits.get('package_kind', chip.base_path.stem)}.yaml")
        _CONTEXT["decode"] = context if phase == "decode" else None
        _CONTEXT["exclude_terms"] = tuple(getattr(chip, "exclude_terms", ()))
        from vlsr import node_scaling, package_technology
        with _design_scope(chip.design_edits), node_scaling.use(chip.design_edits.get("node_nm"), clock_basis=chip.design_edits.get("clock_basis")), \
                package_technology.active(chip.design_edits.get("package_technology")):
            d = pc._design(str(path), phase, "shared", context if phase == "prefill" else None, batch)
            _mutate(d, chip, str(Path(model).expanduser().resolve()))
            return _load_design_hardware(_hardware_config(d, path.parent))
    return _load_design_hardware(_hardware(copy.deepcopy(chip.hardware), chip.base_path.parent))

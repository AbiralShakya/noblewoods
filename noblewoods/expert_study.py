"""Standards-based device organization and scoped budgets for expert experiments."""

from dataclasses import replace
from functools import lru_cache
from math import isfinite

from noblewoods.presets import HW_DIR
from noblewoods.spec import load_yaml


_BUDGET_VARIATION = 0.5
_BUDGET_FACTORS = (1 - _BUDGET_VARIATION, 1 + _BUDGET_VARIATION)
_PERCENT_SCALE = 100


@lru_cache
def study_catalog():
    result = load_yaml(HW_DIR.parent / "fabric" / "expert_study.yaml")
    for name, row in result["defaults"].items():
        value = row["value"]
        if (row["source_class"] != "design_budget" or not row["source"].startswith("Design: ")
                or type(value) not in (float, int) or not isfinite(value) or value <= 0):
            raise ValueError(f"expert study default {name}: expected a positive design budget with a basis")
    return result


def study_memory(name):
    record = study_catalog()["memory"].get(name)
    return {**record, "study_memory": True} if record else None


def study_budget(name):
    record = study_catalog()["defaults"][name]
    return {"name": name, "status": "default assumption", "basis": record["source"], **record}


def scope_exchange(hardware):
    """Select the joint exchange's wire-only traversal with the installed energy."""
    rates = hardware.meta.get("expert_wire_propagation_ns", {})
    if not rates or hardware.meta.get("expert_exchange_scoped"):
        return hardware
    idle = study_budget("wire_idle_w_per_port")
    startup = hardware.meta.get("range_network", {})
    links = dict(hardware.links)
    for name, propagation in rates.items():
        link = links[name]
        missing = (*link.timing_unknown, "phy_and_protocol_endpoint")
        delay = startup[name][1] if name in startup else float()
        links[name] = replace(link, latency_ns=propagation + delay, timing_unknown=tuple(dict.fromkeys(missing)),
                              leakage_w_per_lane=idle["value"] / link.lanes,
                              assumptions={**link.assumptions, "leakage_w_per_lane": idle["basis"]})
    hierarchy = hardware.system.collective_hierarchy
    if hierarchy and "fabric_within" in rates:
        link = links["fabric_within"]
        hierarchy = {**hierarchy, "within": {**hierarchy["within"], "latency_us": link.latency_ns / 1000,
                                             "energy_pj_per_bit": link.energy_pj_per_bit}}
    return replace(hardware, links=links, system=replace(hardware.system, collective_hierarchy=hierarchy),
                   meta={**hardware.meta, "expert_exchange_scoped": True})


def budget_inputs(hardware):
    """The physical coefficients affected by each named study assumption."""
    fabric = hardware.meta.get("fabric", {})
    result = {}
    for name in hardware.meta.get("expert_wire_propagation_ns", {}):
        result.setdefault("wire_idle_w_per_port", []).append(f"links.{name}.leakage_w_per_lane")
    for tier, record in fabric.get("memory", {}).items():
        if record.get("study_memory"):
            result.setdefault("hbm_array_energy_pj_per_bit", []).extend(
                (f"memory.{tier}.energy_pj_per_bit", f"memory.{tier}.write_energy_pj_per_bit"))
            result.setdefault("hbm_idle_w_per_stack", []).append(f"memory.{tier}.leakage_w")
    return result


def _budget_points(evaluate, report, options, vary, factors=_BUDGET_FACTORS):
    """Evaluate each perturbation through the same complete call as the baseline."""
    from noblewoods.fixed_plan import isolated_diagnostic
    from noblewoods.mappers import EvaluationError

    trial_options = {**options, "assumption_sensitivity": False, "provenance": False}
    points = []
    for factor in factors:
        try:
            hardware, workload = vary(factor)
            trial = isolated_diagnostic(evaluate, hardware, workload, **trial_options)
            changes = {}
            for metric in ("tokens_per_s", "tokens_per_j"):
                base, value = getattr(report, metric), getattr(trial, metric)
                if report.expert_routing and trial.expert_routing:
                    base = report.expert_routing.get(f"nominal_{metric}", base)
                    value = trial.expert_routing.get(f"nominal_{metric}", value)
                changes[metric] = _PERCENT_SCALE * (value / base - 1) if base and value is not None else None
            points.append({"factor": factor, "change_percent": changes, "feasibility_status": trial.feasible,
                           **({"scope": trial.expert_routing["nominal_scope"]}
                              if trial.expert_routing and "nominal_scope" in trial.expert_routing else {})})
        except (EvaluationError, ValueError) as error:
            points.append({"factor": factor, "unavailable": str(error)})
    return points


def identifier_points(hardware, context, options, evaluate, report):
    """Rebuild each whole-byte width so storage and mapping follow the packet format."""
    from workloads.builders import build_workload

    width = context.expert_identifier_bytes
    factors = [max(1, round(width * factor)) / width for factor in _BUDGET_FACTORS]

    def vary(factor):
        return hardware, build_workload(context.cfg, context.sc, context.opt,
                                        _expert_identifier_bytes=round(width * factor))

    return _budget_points(evaluate, report, options, vary, factors)


def budget_effects(hardware, scoring_workload, options, evaluate, report, inputs):
    """Compare the composed call after perturbing all leaves of each hardware budget together."""
    from noblewoods.evaluate import _scaled, expand_param

    effects = []
    for name, paths in inputs.items():
        entry = study_budget(name)
        if options["assumption_sensitivity"]:
            leaves = [leaf for path in paths for leaf in expand_param(hardware, path)]

            def vary(factor):
                return _scaled(hardware, leaves, factor), scoring_workload

            entry["effect"] = {"points": _budget_points(evaluate, report, options, vary)}
        effects.append(entry)
    return effects

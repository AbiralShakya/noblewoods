"""Disclose resolved scenario defaults and reprice them on a captured plan."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from noblewoods.fixed_plan import capture_product, product_plan_active
from noblewoods.mappers.base import EvaluationError


@dataclass
class _AssumptionRun:
    values: dict = field(default_factory=dict)
    override: tuple | None = None


_active: ContextVar[_AssumptionRun | None] = ContextVar("design_assumptions", default=None)
_assertions = ContextVar("design_assumption_assertions", default=None)
_scope = ContextVar("design_assumption_scope", default=None)
_replays = ContextVar("design_default_replays", default=False)


@contextmanager
def replaying_defaults(enabled=True):
    """Price each disclosed default by fixed-plan replay, as the design and run commands do."""
    token = _replays.set(enabled)
    try:
        yield
    finally:
        _replays.reset(token)


@contextmanager
def compiling_defaults(assertions):
    """Route physical defaults to the shared resolver during compilation."""
    token = _assertions.set(assertions)
    try:
        yield
    finally:
        _assertions.reset(token)



@contextmanager
def default_scope(owner):
    """Bind instance-local budget declarations to their compiled owner."""
    token = _scope.set(owner)
    try:
        yield
    finally:
        _scope.reset(token)


def isolated_default_diagnostic(call, *args, **kwargs):
    """Reprice assertion references outside nominal assumption collection."""
    token = _active.set(None)
    try:
        return call(*args, **kwargs)
    finally:
        _active.reset(token)



def assertable_quantity(key, value, unit, *, bounds=None):
    """Use the shared assertion resolver for a physical quantity at compilation."""
    assertions = _assertions.get()
    if assertions is None:
        return value, False
    return assertions.resolve_default(key, value, unit, bounds=bounds, owner=_scope.get())


def use_default(key, value, unit, basis, *, sensitivity=None, relative_sensitivity=False, bounds=None,
                conditional=False, limitation=None):
    """Return a default at its point of use, with an optional pair of trial values."""
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError(f"{key}: default assumption requires a stated basis")
    resolved, asserted = assertable_quantity(key, value, unit, bounds=bounds)
    if asserted:
        return resolved
    run = _active.get()
    if run is None:
        return value
    if run.override and run.override[0] == key:
        return run.override[1]
    if relative_sensitivity:
        half = value / 2
        sensitivity = (value - half, value + half)
    if bounds is not None and sensitivity is not None:
        sensitivity = (max(bounds[0], sensitivity[0]), min(bounds[1], sensitivity[1]))
    record = {"kind": "default assumption", "value": value, "unit": unit, "basis": basis,
              "conditional": conditional, "trial_values": sensitivity}
    if limitation:
        record["replay_limitation"] = limitation
    if run.values.setdefault(key, record) != record:
        raise ValueError(f"{key}: inconsistent resolutions of the same default assumption")
    return value


def _metrics(result):
    summary = result["results"]
    metrics = {key: summary[key] for key in ("tokens_per_s", "tokens_per_j") if summary.get(key) is not None}
    latency = result.get("latency") or {}
    metrics.update({key: latency[key] for key in ("ttft_s", "tpot_s", "slo_tokens_per_s") if latency.get(key) is not None})
    if cost := result.get("cost_proxy"):
        metrics["installed_usd"] = cost["value"]
    return metrics


def _dram_witnesses(result, key):
    if "dram_timing" not in key and "fabric_timing" not in key:
        return {}
    constraints = result.get("constraints", {})
    groups = {"": constraints, **{f"{stage['name']}.": stage.get("constraints", {})
                                  for stage in result.get("stages", ())}}
    return {f"{prefix}{tier}": {"charged_service_s": timing["charged_service_s"], "binding": timing["binding"]}
            for prefix, group in groups.items() for tier, timing in group.get("dram_timing", {}).items()}


def _response(plan, base, key, value):
    token = _active.set(_AssumptionRun(override=(key, value)))
    try:
        economic = key.startswith("cost.")
        result = plan.replay(recompile=not economic, reuse_evaluations=economic, _pricing_only=True)
    except (EvaluationError, ValueError) as error:
        return {"value": value, "status": "unavailable", "reason": str(error)}
    finally:
        _active.reset(token)
    metrics = _metrics(result)
    pct = {metric: (metrics[metric] / nominal - 1) * 100 for metric, nominal in base.items()
           if nominal and metric in metrics}
    return {"value": value, "status": "priced", "metrics": metrics, "change_percent": pct,
            "feasible": result["results"]["feasible"],
            **({"dram_service": witnesses} if (witnesses := _dram_witnesses(result, key)) else {})}


@contextmanager
def collect_defaults():
    """Collect the defaults used while capturing a nominal evaluation."""
    assumptions = _AssumptionRun()
    token = _active.set(assumptions)
    try:
        yield assumptions
    finally:
        _active.reset(token)


def disclose_defaults(result, plan, assumptions):
    """Attach responses from the same nominal product plan."""
    if not assumptions.values:
        return result
    base = _metrics(result)
    replay = _replays.get()
    for key, record in assumptions.values.items():
        trials = record.pop("trial_values")
        if not replay:
            record["sensitivity"] = []
            record["replay"] = "not requested"
            if trials:
                record["sensitivity_values"] = trials
            continue
        nominal = {"value": record["value"], "status": "priced", "metrics": base,
                   "change_percent": {metric: float() for metric in base},
                   "feasible": result["results"]["feasible"]}
        record["sensitivity"] = [
            nominal if value == record["value"] else _response(plan, base, key, value)
            for value in trials or ()
        ]
    result["default_assumptions"] = assumptions.values
    if any(record["conditional"] for record in assumptions.values.values()):
        result["results"]["evidence_status"] = "conditional"
    return result



def price_defaults(call, *args, with_plan=False):
    """Run an ordinary design and attach replay results for its resolved assumptions."""
    if product_plan_active() and not with_plan:
        return call(*args)
    with collect_defaults() as assumptions:
        result, plan = capture_product(call, *args)
    disclose_defaults(result, plan, assumptions)
    return (result, plan) if with_plan else result


def inspect_defaults(call):
    """Collect physical defaults while compiling hardware without a workload."""
    assumptions = _AssumptionRun()
    token = _active.set(assumptions)
    try:
        result = call()
    finally:
        _active.reset(token)
    if assumptions.values:
        for record in assumptions.values.values():
            record.pop("trial_values")
            record["sensitivity"] = []
        result["default_assumptions"] = assumptions.values
    return result

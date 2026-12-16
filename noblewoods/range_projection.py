"""Price nominal serving metrics at the schedule's batch or speculative-round boundary."""

from collections import defaultdict
from math import fsum, isclose, isfinite

from noblewoods.hardware_coverage import active_constraints


class ProjectionUnavailable(ValueError):
    """The priced serving ledger cannot substantiate the projection."""


def _quantity(value, field, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < 0 or (positive and not value)):
        raise ProjectionUnavailable(f"{field}: requires a finite {'positive' if positive else 'nonnegative'} value")
    return value


def _reconcile(priced, calculated, field):
    if not isclose(_quantity(priced, field), calculated):
        raise ProjectionUnavailable(f"{field}: does not reconcile with scheduled work")


def _reconcile_resources(priced, calculated, field):
    if priced.keys() != calculated.keys():
        raise ProjectionUnavailable(f"{field}: resources do not match scheduled work")
    for name, seconds in calculated.items():
        _reconcile(priced[name], seconds, f"{field}.{name}")


def _serving_ledger(result):
    raw, schedule = result["results"], result["schedule"]
    policy = schedule["policy"]
    round_basis = policy == "speculative" and schedule.get("legacy_per_request_basis") == "speculative round"
    if not round_basis and schedule.get("throughput_interval_basis") != "batch":
        raise ProjectionUnavailable("schedule: serving interval has no batch or speculative-round basis")
    basis = "speculative round" if round_basis else "batch"
    suffix = "per_request" if round_basis else "per_batch"
    token_field = f"tokens_{suffix}"
    tokens = _quantity(raw.get(token_field), f"results.{token_field}", positive=True)
    kind = raw.get("token_kind")
    if kind not in {"output", "prompt", "query"}:
        raise ProjectionUnavailable("results.token_kind: no serving token boundary")
    if (distribution := schedule.get("request_distribution")) and kind == "output":
        cohort_tokens = fsum(_quantity(row["weight_per_batch"], "cohort weight")
                             * _quantity(row["output_tokens"], "cohort output tokens")
                             for row in distribution["cohorts"])
        _reconcile(tokens, cohort_tokens, f"results.{token_field}")

    def amount(row, key):
        field = f"{key}_{suffix}"
        return _quantity(row.get(field), field)

    pool_seconds, link_seconds = defaultdict(float), defaultdict(float)
    stages, transfers = [], []
    for row in result["stages"]:
        calls = amount(row, "calls")
        nominal = (row.get("nominal_feasible")
                   or row.get("constraints", {}).get("expert_routing", {}).get("nominal_feasible"))
        if calls and (row.get("precision_status") == "unverified" or row["feasible"] is False
                      or (row["feasible"] is None and not nominal)):
            raise ProjectionUnavailable(f"stage {row['name']}: no usable nominal service for the active call")
        seconds = amount(row, "service_seconds")
        pool_seconds[row["pool"]] += seconds
        stages.append({"name": row["name"], "pool": row["pool"], "calls": calls, "seconds": seconds,
                       "energy_j": row.get(f"energy_j_{suffix}")})
    if not any(row["calls"] for row in stages):
        raise ProjectionUnavailable("stages: no active call supports the projected output")

    for row in result["transfers"]:
        link, wire = row["link"], amount(row, "link_seconds")
        link_seconds[link] += wire
        occupancy = {}
        for side in ("source", "target"):
            pool = row[f"{side}_pool"]
            copy = amount(row, f"{side}_copy_s")
            # A streaming endpoint retains its measured occupancy under overlap.
            # Other endpoints hold the wire only for nonoverlapped transfers.
            hold_field = f"{side}_wire_block_s_{suffix}"
            hold = _quantity(row.get(hold_field, 0.0 if row["overlap"] else wire), hold_field)
            occupancy[side] = {"pool": pool, "copy_s": copy, "wire_hold_s": hold}
            pool_seconds[pool] += copy + hold
        transfers.append({"from": row["from"], "to": row["to"], "tensor": row["tensor"],
                          "link": link, "calls": amount(row, "calls"),
                          "seconds": amount(row, "seconds"), "link_seconds": wire, "endpoints": occupancy,
                          "energy_j": row.get(f"energy_j_{suffix}")})

    pools = result["hardware"]["pools"]
    replica_counts = {name: _quantity(pools[name]["replicas"], f"pools.{name}.replicas", positive=True)
                      for name in pool_seconds}
    for name, calculated in (("pool", pool_seconds), ("link", link_seconds)):
        field = f"{name}_seconds_{suffix}"
        _reconcile_resources(schedule[field], calculated, f"schedule.{field}")
    completion = fsum(row["seconds"] for row in (*stages, *transfers))
    interval = completion
    binding = result["binding"]
    if policy in {"pipeline", "layer_pipeline", "mixed"}:
        resources = {**{f"pool {name}": seconds / replica_counts[name] for name, seconds in pool_seconds.items()},
                     **{f"link {name}": seconds for name, seconds in link_seconds.items()}}
        interval = max(resources.values())
        _reconcile(resources[binding], interval, "schedule.binding")
    elif policy not in {"sequential", "speculative"}:
        raise ProjectionUnavailable(f"schedule.policy: no serving projection for {policy!r}")
    interval_field = "throughput_interval_s" if round_basis else "throughput_interval_s_per_batch"
    if (reported := schedule.get(interval_field)) is not None:
        _reconcile(reported, interval, f"schedule.{interval_field}")
    _quantity(interval, f"schedule.{interval_field}", positive=True)
    energy_adjustments = {
        "external_standby_j": {name: row["local_added_j"] for name, row in result.get("range_port_costs", {}).items()},
        "installed_adapter_idle_j": {name: row["energy_j_per_request"] - row["in_stage_energy_j_per_request"]
                                     for name, row in result.get("placed_adapter_idle", {}).items()},
    }
    return {"basis": basis, "tokens": tokens, "token_kind": kind, "interval_s": interval,
            "ledger": {"policy": policy, "binding": binding, "replicas": replica_counts,
                       "completion_s": completion, "pool_seconds": dict(pool_seconds), "link_seconds": dict(link_seconds),
                       "stages": stages, "transfers": transfers, **energy_adjustments}}


def _missing_bounds(result, point, captured, resolved_fields):
    raw = result["results"]
    missing = dict(point["omitted"])

    def record(field, reasons):
        if reasons:
            missing[field] = "; ".join(dict.fromkeys(reasons))

    for field in ("infeasibility_reasons", "unverified_reasons", "precision_reasons"):
        record(f"results.{field}", raw.get(field))
    for name, paths in raw.get("metric_coverage", {}).items():
        record(f"results.metric_coverage.{name}", paths)

    def timing(prefix, current, prior, pool=None):
        fixed = current.get("fixed_operation_time") or {}
        captured_fixed = prior.get("fixed_operation_time") or {}
        fallback = ["Incomplete timing coverage."]
        for term in dict.fromkeys((*fixed, *captured_fixed)):
            row = fixed.get(term, {})
            old = captured_fixed.get(term, {})
            reasons = (row.get("missing") or fallback) if row.get("status") == "incomplete" else []
            retained = []
            covered = row.get("status") in ("charged", "conservative bound") and row.get("missing") == []
            if old.get("status") == "incomplete" and not covered:
                for path in old.get("missing") or fallback:
                    scoped = f"pools.{pool}.{path}" if pool is not None else path
                    if path not in reasons and scoped not in resolved_fields:
                        retained.append(f"{path} (captured coverage)")
            record(f"{prefix}fixed_operation_time.{term}", (*reasons, *retained))

    def checks(prefix, constraints):
        for name, row in constraints.items():
            if isinstance(row, dict) and not {"missing", "reason", "field"} & row.keys():
                checks(f"{prefix}{name}.", row)
            elif isinstance(row, dict):
                reasons = list(row.get("missing") or ())
                if row.get("reason"):
                    reasons.append(row["reason"])
                record(prefix + name, reasons or [row.get("field") or "No physical qualification evidence."])
            elif row:
                missing[prefix + name] = str(row)

    timing("", result, captured)
    captured_stages = {stage["name"]: stage for stage in captured.get("stages", ())}
    for stage in result.get("stages", ()):
        if not stage["calls_per_request"]:
            continue
        prefix = f"stages.{stage['name']}."
        constraints = stage.get("constraints", {})
        completion = constraints.get("memory_completion") or {}
        record(prefix + "memory_completion", completion.get("missing"))
        if (stage.get("layer_pipeline") or {}).get("completion_status") == "incomplete":
            missing.setdefault(prefix + "memory_completion", "Layer completion timing is incomplete.")
        checks(prefix, active_constraints(constraints))
        for name, paths in constraints.get("metric_coverage", {}).items():
            record(prefix + f"metric_coverage.{name}", paths)
        timing(prefix, stage, captured_stages.get(stage["name"], {}), stage["pool"])
        for name in ("infeasibility_reasons", "unverified_reasons", "precision_reasons"):
            record(prefix + name, stage.get(name))
        thermal = constraints.get("thermal") or {}
        if thermal.get("reason") and stage["feasible"] is None:
            missing[prefix + "thermal"] = thermal["reason"]
    for index, transfer in enumerate(result.get("transfers", ())):
        if not transfer["calls_per_request"]:
            continue
        identity = ".".join(transfer[key] for key in ("from", "to", "tensor", "link"))
        prefix = f"transfers.{index}.{identity}."
        record(prefix + "memory_completion", (transfer.get("memory_completion") or {}).get("missing"))
        for key in ("power_unverified_reasons", "power_infeasibility_reasons"):
            record(prefix + key, transfer.get(key))
        for side, paths in transfer.get("missing_energy", {}).items():
            record(prefix + side + ".energy", paths)
    thermal = result.get("thermal") or {}
    if reason := thermal.get("request_energy_unavailable_reason"):
        missing["thermal.request_energy"] = reason
    if result["results"]["feasible"] is None and thermal.get("scope"):
        missing["thermal.schedule"] = thermal.get("reason") or thermal["scope"]
    latency = result.get("latency") or {}
    if latency.get("slo_tokens_per_s") is None:
        missing["latency.slo_tokens_per_s"] = latency.get("slo_status") or (
            "SLO goodput unavailable for this schedule." if latency.get("slo") is not None else "No SLO declared.")
    simulation = point.get("simulation") or {}
    if simulation.get("status") == "unavailable":
        missing["simulation.goodput"] = simulation["reason"] or "Simulated goodput is unavailable."
    dispatch = result.get("simulation") or {}
    if reason := dispatch.get("objective_unavailable_reason"):
        missing["simulation.objective"] = reason
    joint = dispatch.get("joint_thermal") or {}
    record("simulation.joint_thermal", joint.get("missing"))
    if reason := joint.get("request_energy_unavailable_reason"):
        missing["simulation.joint_thermal.request_energy"] = reason
    return missing


def serving_projection(result, point, evaluation, *, captured_result=None, resolved_fields=()):
    """Return a nominal rate with its own physical denominator and missing bounds."""
    raw = result["results"]
    projection = unavailable_projection(point, evaluation)
    projection["missing_bounds"].update(_missing_bounds(result, point, captured_result or {}, resolved_fields))
    if projection.get("sram_temperature_failures"):
        return projection
    try:
        if raw["feasible"] is False:
            raise ProjectionUnavailable("The modeled schedule violates a physical limit.")
        if not evaluation["physical_calls"]:
            raise ProjectionUnavailable("No physical calls were priced for the serving schedule.")
        priced = _serving_ledger(result)
        rate = _quantity(priced["tokens"] / priced["interval_s"], "projection.tokens_per_s", positive=True)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        projection["missing_bounds"]["projection"] = str(exc)
        return projection

    projection.update(priced, status="projected")
    projection["metrics"]["tokens_per_s"] = rate
    latency = result.get("latency") or {}
    for metric in ("ttft_s", "tpot_s"):
        if (seconds := latency.get(metric)) is not None:
            try:
                projection["metrics"][metric] = _quantity(seconds, f"latency.{metric}")
            except ValueError as exc:
                projection["missing_bounds"][f"projection.{metric}"] = str(exc)

    ledger = projection["ledger"]
    field = "energy_j_per_batch" if projection["basis"] == "batch" else "energy_j_per_request"
    try:
        joules = _quantity(raw.get(field), f"results.{field}", positive=True)
        if (raw.get("metric_coverage", {}).get("request_energy")
                or "thermal.request_energy" in projection["missing_bounds"]):
            raise ProjectionUnavailable("The request energy budget has incomplete coverage.")
        work = [_quantity(row["energy_j"], "scheduled work energy") for row in (*ledger["stages"], *ledger["transfers"])]
        _reconcile(joules, fsum((*work, *ledger["external_standby_j"].values(),
                                *ledger["installed_adapter_idle_j"].values())), f"results.{field}")
        efficiency = _quantity(projection["tokens"] / joules, "projection.tokens_per_j", positive=True)
    except (TypeError, ValueError, OverflowError) as exc:
        projection["missing_bounds"]["projection.energy"] = str(exc)
    else:
        projection["energy_j"] = joules
        projection["metrics"]["tokens_per_j"] = efficiency
    return projection


def unavailable_projection(point, evaluation, reason=None):
    from noblewoods.thermal import sram_temperature_status

    missing = dict(point["omitted"])
    qualification = sram_temperature_status((point,))
    hard_reasons = point.get("infeasibility_reasons", ())
    if qualification and hard_reasons:
        missing["results.infeasibility_reasons"] = "; ".join(hard_reasons)
    for row in qualification.get("sram_temperature_failures", ()):
        key = f"thermal.{row['component']}.qualification"
        details = [row["reason"], *(f"Failed qualification at {corner['temperature_c']:g} °C. {corner['reason']}"
                                    for corner in row["failed_corners"])]
        missing[key] = " ".join(dict.fromkeys(filter(None, (missing.get(key), *details))))
    if reason:
        missing["projection"] = reason
    return {"status": "unavailable", **qualification,
            **({"infeasibility_reasons": hard_reasons} if qualification and hard_reasons else {}),
            "qualification_status": "withheld" if point["metrics"]["tokens_per_s"] is None else "rate_emitted",
            "feasible": point["feasible"],
            "metrics": dict.fromkeys(("tokens_per_s", "tokens_per_j", "ttft_s", "tpot_s")),
            "energy_j": None, "evaluation": evaluation, "missing_bounds": missing}


def reconciles(left, right):
    """Compare independent ledger values up to floating-point summation error."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(reconciles(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(reconciles(a, b) for a, b in zip(left, right))
    if isinstance(left, float) or isinstance(right, float):
        return isinstance(left, (int, float)) and isinstance(right, (int, float)) and isclose(left, right)
    return left == right

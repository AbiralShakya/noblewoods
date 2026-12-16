"""Conditional resource responses from evaluator replay."""

from contextlib import nullcontext
from dataclasses import dataclass
import math
from math import isclose, isfinite, nextafter, ulp
from time import perf_counter

from noblewoods.fixed_plan import ReplayUnavailable, UNCHANGED_RATE
from noblewoods.mappers.base import CapacityError, link_path
from noblewoods.marginal_cache import active_cache, pricing_cache
from noblewoods.marginal_priority import check_takeover
from noblewoods.marginal_resources import hardware_resources, serving_resources
from noblewoods.marginal_response import NEAR_ZERO, SLOPE_TOLERANCE, Sample, summarize
from noblewoods.marginal_trace import Number, Trace, affine


_VIEWS = ("fixed_clock", "policy_resolved")
_fma = getattr(math, "fma", lambda a, b, c: a * b + c)
_RELATIVE_DOMAIN = (0.25, 4.0)
_MAX_EVENTS = 24
_DISCRETE_EVENTS = 4
_ENDPOINT_STEP = 0.01
_ROUNDING_ULPS = 8
_REFINEMENT_RATIO = 1.15
_LEADING_RATES = 3
_DEFINITION = (
    "Fixed-plan response holds the workload, mapping, tile plans, tensor homes, workspace, operation order "
    "and scheduler policy fixed. One physical service rate changes and its consumers are repriced. "
    "The fixed_clock view holds the base global, off-core and per-kernel clocks. The policy_resolved view "
    "solves the installed board power and thermal policy again. Re-mapped probes may gain or lose service."
)


def marginal_options(value):
    """The same opt-in and step validator for designs and sweeps."""
    if type(value) is bool:
        return {} if value else None
    if not isinstance(value, dict):
        raise ValueError("options.marginal must be a boolean or a mapping with steps")
    if any(not isinstance(key, str) for key in value):
        raise ValueError("options.marginal keys must be strings. The supported field is steps.")
    if extra := value.keys() - {"steps"}:
        raise ValueError(f"options.marginal.{sorted(extra)[0]} is unknown; supported field: steps")
    if type(value.get("steps", False)) is not bool:
        raise ValueError("options.marginal.steps must be true or false")
    return value


@dataclass(frozen=True)
class Metric:
    seconds: float | None
    tokens: float | None = None
    feasible: bool = True
    scope: str | None = None
    binding: str | None = None
    missing: tuple = ()
    label: str | None = None


@dataclass(frozen=True)
class Branch:
    seconds: float | None
    slope: float | None
    binding: tuple
    tokens: float | None
    feasible: bool
    scope: str | None
    kernel_dependencies: frozenset = frozenset()

    def at(self, offset):
        if self.seconds is None or self.slope is None:
            return self.seconds
        return _fma(self.slope, offset, self.seconds)


def _floor_metrics(floors, key, floor, label):
    if not floor:
        return
    if "seconds" in floor:
        floors[key] = Metric(floor.get("seconds"), scope=floor.get("scope"),
                             binding=floor.get("limiting_resource"), label=label,
                             missing=tuple(name for name, row in floor.get("resources", {}).items()
                                           if row["seconds"] is None))
    for index, (branch, result) in enumerate(floor.get("branches", {}).items()):
        _floor_metrics(floors, f"{key}:branch:{index}", result, f"{label} / {branch}")


def _latency_metrics(values, latency, feasible, *, call_phase=None, step=None):
    for name in ("ttft", "tpot"):
        seconds = latency.get(name + "_s")
        if seconds is None and not feasible and (call_phase == "decode" or call_phase and name == "ttft"):
            seconds = step
        if seconds is not None:
            values[name] = Metric(seconds, feasible=feasible, scope=latency.get("scope"))


def metrics(result):
    """Read each objective from the ordinary evaluator or graph aggregation."""
    if not isinstance(result, dict):
        from noblewoods.design import _single_call_latency

        rep = result
        keys = {"throughput": Metric(rep.step_time_s, rep.tokens_per_step, rep.feasible)}
        _floor_metrics(keys, "floor", rep.physical_floor, "floor")
        if rep.phase in {"decode", "prefill"}:
            latency = _single_call_latency({"step_time_s": rep.step_time_s, "feasible": rep.feasible}, rep.phase, None)
            _latency_metrics(keys, latency, rep.feasible, call_phase=rep.phase, step=rep.step_time_s)
        return keys
    headline = result["results"]
    feasible = headline["feasible"]
    if result["kind"] == "serving_graph":
        schedule = result["schedule"]
        interval = schedule["throughput_interval_s"]
        if interval is None and feasible is False:
            if schedule["policy"] in {"pipeline", "layer_pipeline", "mixed"}:
                replicas = {stage["pool"]: stage["replicas"] for stage in result["stages"]}
                pool = schedule["pool_seconds_per_batch"]
                links = schedule["link_seconds_per_batch"]
                interval = max([*(seconds / replicas[name] for name, seconds in pool.items()), *links.values()])
            else:
                interval = sum(stage["service_seconds_per_batch"] for stage in result["stages"]) + sum(
                    row["seconds_per_batch"] for row in result["transfers"])
        values = {"throughput": Metric(interval, headline.get("tokens_per_batch", headline["tokens_per_request"]),
                                       feasible)}
        for index, stage in enumerate(result["stages"]):
            label = f"floor / stage / {stage['name']}"
            key = f"floor:stage:{index}"
            constraints = stage["constraints"]
            _floor_metrics(values, key, constraints.get("physical_floor"), label)
            for part, nested in enumerate(constraints.get("stage_constraints", ())):
                _floor_metrics(values, f"{key}:partition:{part}", nested["constraints"].get("physical_floor"),
                               f"{label} / partition {part + 1}")
        for index, transfer in enumerate(result["transfers"]):
            label = f"floor / transfer / {transfer['link']} / {transfer['from']} → {transfer['to']} / {transfer['tensor']}"
            _floor_metrics(values, f"floor:transfer:{index}", transfer.get("physical_floor"), label)
        _latency_metrics(values, result["latency"], feasible)
    else:
        values = {"throughput": Metric(headline["step_time_s"], headline["tokens_per_step_system"], feasible)}
        constraints = result["constraints"]
        _floor_metrics(values, "floor", constraints.get("physical_floor"), "floor")
        for index, stage in enumerate(constraints.get("stage_constraints", ())):
            _floor_metrics(values, f"floor:stage:{index}", stage["constraints"].get("physical_floor"),
                           f"floor / stage {index + 1}")
        _latency_metrics(values, result["latency"], feasible, call_phase=result["workload"]["phase"],
                         step=headline["step_time_s"])
    return values


def _branch(metric):
    if metric.seconds is None:
        return Branch(None, None, (), metric.tokens, metric.feasible, metric.scope)
    slope, labels = affine(metric.seconds)
    dependencies = frozenset(label for label in labels if isinstance(label, tuple))
    names = {label for label in labels if isinstance(label, str)} | {kernel for kernel, _ in dependencies}
    if not names and metric.binding:
        names.add(metric.binding)
    return Branch(float(metric.seconds), slope, tuple(sorted(names)), metric.tokens, metric.feasible, metric.scope,
                  dependencies)


def _slope(branch, value, installed, view):
    if branch.seconds is None or branch.slope is None:
        return {}
    derivative = -branch.slope * installed / value**2
    gain = None
    elasticity = None
    if branch.seconds and (branch.feasible or view == "fixed_clock"):
        gain = -derivative * branch.tokens / branch.seconds**2 if branch.tokens is not None else -derivative
        elasticity = -derivative * value / branch.seconds
    return {"seconds": branch.seconds, "d_seconds_d_unit": derivative,
            "gain_per_unit": gain, "percent_per_plus_one_percent": elasticity,
            "binding_path": list(branch.binding), "feasible": branch.feasible,
            "scope": branch.scope}


def _jump_size(switch, tokens, before, after):
    attained = switch["attained_seconds"]
    seconds = before.get("seconds"), after.get("seconds")
    switch["delta_seconds"] = seconds[1] - seconds[0] if None not in seconds else None
    if tokens is not None and all(seconds) and all(point.get("feasible") for point in (before, after)):
        switch["delta_tokens_per_s"] = tokens / seconds[1] - tokens / seconds[0]
    if tokens is not None and attained and switch["attained_feasible"]:
        switch["attained_tokens_per_s"] = tokens / attained


def _evaluate(pricer, reciprocal, side, base):
    with Trace(reciprocal, side) as trace:
        try:
            evaluated = pricer(reciprocal, trace)
            values = {key: _branch(evaluated.get(key, Metric(None, value.tokens, False, value.scope)))
                      for key, value in base.items()}
        except CapacityError as error:
            values = {key: Branch(None, None, (str(error),), value.tokens, False, value.scope)
                      for key, value in base.items()}
    return values, trace


def _difference(left, right):
    """Distinguish a real change from an ambiguous rounding neighborhood."""
    if left == right:
        return "same"
    if left is None or right is None:
        return "different"
    # A knot is obtained from arithmetic on binary64 operands and
    # re-anchoring can round the same expression differently. Withhold a
    # certificate if the event cannot be distinguished from that error.
    if abs(left - right) <= _ROUNDING_ULPS * max(ulp(left), ulp(right)):
        return "rounding"
    return "different"


def _different(left, right, left_limit, *, continuous=False):
    time = (_difference(left_limit, right.seconds)
            if not continuous and left_limit is not None and right.seconds is not None else "same")
    slope = (_difference(left.slope, right.slope)
             if left.slope is not None and right.slope is not None else "same")
    change = (time == "different" or slope == "different" or
              (left.feasible, left.binding) != (right.feasible, right.binding))
    return change, time == "different", "rounding" in (time, slope)


def _plain(price, x):
    try:
        return price(x, None)
    except CapacityError:
        return {}


def _endpoint(rate, x, metric):
    return {"installed": rate, "relative_reciprocal_rate": x,
            "seconds": metric.seconds if metric else None, "feasible": metric.feasible if metric else False}


def _side_probe(center, direction, width):
    delta = min(width / 2, max(_ROUNDING_ULPS * ulp(center), center * 1e-6))
    target = center + direction * delta
    return target if delta and target != center else nextafter(center, center + direction)


def _switch_replays(price, at, prior, following, side, *, after=None):
    # Use points strictly within the adjacent certified ranges. At the last
    # representable beat boundary the nearest float is the only useful probe.
    positions = (_side_probe(at, -side, abs(at - prior)), _side_probe(after or at, side, following))
    return [(x, _plain(price, x)) for x in positions]


def _outgoing_branch(pricer, at, side, limit, base, *, continuous):
    anchor = at
    branches, trace = _evaluate(pricer, anchor, side, base)
    closer = "comparison crossing is closer than a representable reciprocal-rate step"
    # Comparisons of repeated layers can re-anchor the same continuous
    # switch to neighboring binary64 values. Walk each resulting interval
    # before reporting the outgoing slope around the group.
    while continuous:
        if trace.unsupported - {closer} or trace.unrepresentable - {"continuous comparison"}:
            break
        if closer in trace.unsupported:
            following = nextafter(anchor, limit)
        elif trace.events == {"continuous comparison"}:
            following = anchor + side * trace.distance
        else:
            break
        if following == anchor or (following - limit) * side > 0:
            break
        if abs(following - at) > _ROUNDING_ULPS * ulp(at):
            break
        anchor = following
        branches, trace = _evaluate(pricer, anchor, side, base)
    if not continuous and closer in trace.unsupported:
        beyond = nextafter(anchor, limit)
        if beyond != anchor:
            anchor = beyond
            branches, trace = _evaluate(pricer, anchor, side, base)
    return anchor, branches, trace


def walk(pricer, base, resource, view, side, start=UNCHANGED_RATE, *, domain=_RELATIVE_DOMAIN,
         event_budget=_MAX_EVENTS, initial=None, leading=frozenset(), stop_after_leading=False, history=None):
    """Walk trace intervals and record the first objective change on this side."""
    installed = resource.value
    rate = lambda x: installed / x
    x = start
    current, trace = initial if initial is not None else _evaluate(pricer, x, side, base)
    if history is not None:
        history[x] = current, trace
    slope_samples = dict(current)
    local_certified = not trace.unsupported
    result = {}
    internal = []
    direction = "decrease" if side > 0 else "increase"
    limit = domain[1] if side > 0 else domain[0]

    for name, local in current.items():
        chosen = _branch(base[name])
        if local.seconds is None and chosen.seconds is None:
            result[name] = {"status": "unavailable", "reason": "No rate or applicable objective is stated.",
                            "missing": list(base[name].missing)}
            continue
        time = _difference(local.seconds, chosen.seconds)
        feasibility_changed = chosen.feasible != local.feasible
        if local_certified and (time == "different" or feasibility_changed):
            result[name] = {"status": "jump" if time == "different" else "exact", "holds_until": rate(x),
                            "switch": {"installed": rate(x), "attained_seconds": chosen.seconds,
                                       "attained_feasible": chosen.feasible,
                                       "side_limit_seconds": local.seconds, "from_binding": list(chosen.binding),
                                       "then_limited_by": list(local.binding),
                                       "feasibility_changed": feasibility_changed}}
        elif time == "rounding":
            trace.unsupported.add("the base point and one-sided value differ within binary64 rounding")
    local_certified = local_certified and not trace.unsupported
    local_edge = min(domain[1], max(domain[0], start + side * trace.distance))
    while True:
        pending = set(current) - result.keys()
        if not pending or trace.unsupported:
            break
        next_x = x + side * trace.distance
        leading_pending = pending & leading
        if next_x == x and leading_pending:
            trace.unsupported.add("comparison crossing is closer than a representable reciprocal-rate step")
            break
        if not isfinite(next_x) or (next_x - limit) * side > 0 or next_x == x:
            endpoints = _plain(pricer, limit) if leading_pending else {}
            for name in pending:
                result[name] = {"status": "exact", "holds_until": rate(limit),
                                "flat_through": rate(limit) if current[name].slope == 0 else None,
                                "switch": None, "first_switch": "none_in_domain"}
                if name in leading:
                    endpoint = _endpoint(rate(limit), limit, endpoints.get(name))
                    expected = current[name].at(limit - x)
                    observed = endpoint["seconds"]
                    if (endpoint["feasible"] != current[name].feasible or
                            not (observed == expected or observed is not None and expected is not None
                                 and isclose(observed, expected))):
                        result[name] = {"status": "bracketed", "first_switch": "unresolved",
                                        "certified_through": rate(x) if x != start else None,
                                        "reason": "Ordinary float replay differs from the traced branch at the domain limit.",
                                        "sample_interval": [rate(x), rate(limit)]}
                    result[name]["endpoint"] = endpoint
            break
        # A change to an internal comparison can leave a leading objective
        # untouched. Continue until its branch changes or the trace cannot proceed.
        if not leading_pending and (len(internal) >= event_budget or (stop_after_leading and leading)):
            break
        internal.append({"installed": rate(next_x), "events": sorted(trace.events)})
        if "roundoff-sensitive comparison" in trace.events:
            trace.unsupported.add("near-parallel comparisons leave the switch inside a binary64 uncertainty interval")
            break
        continuous = trace.events == {"continuous comparison"}
        anchor, onward, next_trace = _outgoing_branch(pricer, next_x, side, limit, base, continuous=continuous)
        if history is not None:
            history[anchor] = onward, next_trace
        grouped = continuous and anchor != next_x
        if grouped:
            internal[-1]["through_installed"] = rate(anchor)
        attained_at_knot = None
        replays = None
        for name in current:
            if name not in pending:
                continue
            before = current[name]
            sample = onward[name]
            after = Branch(sample.at(next_x - anchor), sample.slope, sample.binding, sample.tokens,
                           sample.feasible, sample.scope, sample.kernel_dependencies)
            limit_before = before.at(next_x - x)
            change, jumped, ambiguous = _different(before, after, limit_before, continuous=continuous)
            # A continuous selection with identical affine slopes and
            # bindings leaves the objective unchanged across the knot.
            if continuous and before.slope == after.slope and not change:
                continue
            if attained_at_knot is None:
                attained_at_knot = _plain(pricer, next_x)
            attained = attained_at_knot.get(name)
            attained_feasible = attained.feasible if attained else False
            attained_time = attained.seconds if attained else None
            attained_differences = (_difference(limit_before, attained_time),
                                    _difference(after.seconds, attained_time))
            isolated = ((attained_feasible not in (before.feasible, after.feasible)) or
                        (not continuous and attained_time is not None and limit_before is not None
                         and after.seconds is not None and attained_differences == ("different", "different")))
            jumped |= isolated
            if not (change or isolated):
                if ambiguous or ("same" not in attained_differences and "rounding" in attained_differences):
                    result[name] = {"status": "bracketed", "first_switch": "unresolved",
                                    "certified_through": rate(x), "attained_seconds": attained_time,
                                    "sample_interval": [rate(x), rate(next_x)],
                                    "reason": "The event differs within binary64 rounding."}
                    if name in leading:
                        candidate = _endpoint(rate(next_x), next_x, attained)
                        result[name].update(certified_through=rate(next_x), endpoint=candidate,
                                            candidate_limits={
                                                "before": {"seconds": limit_before, "reciprocal_slope": before.slope},
                                                "after": {"seconds": after.seconds, "reciprocal_slope": after.slope},
                                            })
                continue
            if next_trace.unsupported and not (jumped or before.feasible != after.feasible):
                continue
            if replays is None:
                replays = _switch_replays(pricer, next_x, x, next_trace.distance, side, after=anchor)
            checks = {}
            for key, (probe, replay), branch, seconds in zip(
                    ("before", "after"), replays, (before, after), (limit_before, after.seconds)):
                trial = replay.get(name)
                expected = seconds + branch.slope * (probe - next_x) if (
                    seconds is not None and branch.slope is not None) else None
                edge = (x, next_x) if key == "before" else (anchor, min(domain[1], max(
                    domain[0], anchor + side * next_trace.distance)))
                checks[key] = {"installed": rate(probe), "relative_reciprocal_rate": probe,
                               "reciprocal_interval": sorted(edge), "seconds": trial.seconds if trial else None,
                               "affine_seconds": expected, "feasible": trial.feasible if trial else False,
                               "expected_feasible": branch.feasible}
            for check in checks.values():
                predicted, observed = check["affine_seconds"], check["seconds"]
                time_differs = ((predicted is None) != (observed is None) or
                                (predicted is not None and not isclose(predicted, observed)))
                if time_differs or check["feasible"] != check["expected_feasible"]:
                    result[name] = {
                        "status": "bracketed", "first_switch": "unresolved", "certified_through": rate(x),
                        "reason": "Ordinary float replay differs from the proposed branch near the switch.",
                        "float_replays": checks,
                        "sample_interval": [checks["before"]["installed"], checks["after"]["installed"]],
                    }
                    if name in leading:
                        probe, observed = replays[1]
                        result[name]["endpoint"] = _endpoint(rate(probe), probe, observed.get(name))
                    break
            if name in result:
                continue
            sides = {}
            for label, at, seconds in (("before", before, limit_before), ("after", after, after.seconds)):
                value = Branch(seconds, at.slope, at.binding, at.tokens, at.feasible, at.scope)
                sides[label] = _slope(value, rate(next_x), installed, view)
            prior_dependencies = {(kernel, dependency) for kernel, dependencies in before.kernel_dependencies
                                  for dependency in dependencies}
            next_dependencies = {dependency for kernel, dependencies in after.kernel_dependencies
                                 for dependency in dependencies if (kernel, dependency) not in prior_dependencies}
            result[name] = {
                "status": "jump" if jumped else "bracketed" if grouped else "exact",
                "holds_until": rate(next_x),
                "switch": {"installed": rate(next_x), "relative_reciprocal_rate": next_x,
                           "attained_seconds": attained_time,
                           "attained_feasible": attained_feasible,
                           "causes": internal[-1]["events"],
                           "limits": sides, "float_replays": checks, "then_limited_by": list(after.binding),
                           "newly_binding": sorted(next_dependencies),
                           "feasibility_changed": len({before.feasible, attained_feasible, after.feasible}) > 1},
            }
            if jumped:
                _jump_size(result[name]["switch"], before.tokens, sides["before"], sides["after"])
            if grouped:
                result[name]["switch"]["installed_interval"] = sorted((rate(next_x), rate(anchor)))
                result[name]["reason"] = "Adjacent continuous comparisons within rate rounding"
        current, trace, x = onward, next_trace, anchor
    pending = set(current) - result.keys()
    if pending:
        boundary = x + side * trace.distance
        through = min(domain[1], max(domain[0], boundary)) if not trace.unsupported else x
        probe_x = min(domain[1], max(domain[0], through * (1 + side * _ENDPOINT_STEP)))
        # Endpoints are always ordinary float replays, including quantized or opaque pricing.
        interval = trace.uncertain_interval
        if interval is not None:
            probe_x = min(domain[1], max(domain[0], interval[1]))
        # Preserve one ordinary price beyond the certified open interval.
        endpoints = _plain(pricer, probe_x)
        for name in pending:
            certified = (min(domain[1], max(domain[0], interval[0])) if name in leading and interval is not None
                         and "roundoff-sensitive comparison" in trace.events else through)
            if trace.unsupported:
                reason = "; ".join(sorted(trace.unsupported))
            elif stop_after_leading and leading:
                reason = "First switches of the leading objectives were resolved before this objective."
            else:
                reason = f"Trace event budget ({len(internal)}) reached before the first switch."
            edge = endpoints.get(name)
            endpoint = _endpoint(rate(probe_x), probe_x, edge) if name in leading else {
                "installed": rate(probe_x), "seconds": float(edge.seconds) if edge and edge.seconds else None,
                "feasible": edge.feasible if edge else False}
            result[name] = {"status": "unavailable" if slope_samples[name].slope is None else "bracketed",
                            "first_switch": "unresolved", "certified_through": rate(certified) if certified != start else None,
                            "reason": reason}
            if trace.unsupported:
                result[name]["trace_refusals"] = sorted(trace.unsupported)
            result[name].update(endpoint=endpoint,
                                sample_interval=[rate(interval[0] if interval else through), rate(probe_x)])
            if slope_samples[name].slope == 0 and through != start:
                result[name]["flat_through"] = rate(through)
    for name, details in result.items():
        if name in leading:
            details["leading"] = True
        # A trace stopped later still certifies the local branch if the first
        # pass succeeded.
        if local_certified and slope_samples[name].seconds is not None:
            details.update(_slope(slope_samples[name], rate(start), installed, view))
            details["local_through"] = rate(local_edge)
        if resource.rate_per_mm2 and details.get("gain_per_unit") is not None:
            details["gain_per_mm2"] = details["gain_per_unit"] * resource.rate_per_mm2
    return {"side": direction, "objectives": result, "internal_trace_events": internal}


def _installed_switches(price, resource, base, view, directions, initial):
    """Check both sides of installed jumps, including knots at adjacent binary64 rates."""
    names = ("increase", "decrease")
    arms = [directions[name]["objectives"] for name in names]
    if not any("side_limit_seconds" in (outcome.get("switch") or {})
               for results in arms for outcome in results.values()):
        return
    start = UNCHANGED_RATE
    probes = {}
    for name, sign in zip(names, (-1, 1)):
        branches, trace = initial[sign]
        anchor = start
        if trace.distance <= _ROUNDING_ULPS * ulp(start):
            # A mathematical branch between adjacent floats has no interior
            # replay. Price outside the rounded cluster and report its extent.
            anchor += sign * _ROUNDING_ULPS * ulp(start)
            branches, trace = _evaluate(price, anchor, sign, base)
        x = _side_probe(anchor, sign, trace.distance)
        edge = _RELATIVE_DOMAIN[1 if sign > 0 else 0]
        through = min(edge, anchor + trace.distance) if sign > 0 else max(edge, anchor - trace.distance)
        probes[name] = anchor, x, through, branches, trace, _plain(price, x)

    for objective, metric in base.items():
        for direction, arm in zip(names, arms):
            outcome = arm[objective]
            switch = outcome.get("switch") or {}
            if "side_limit_seconds" not in switch:
                continue
            sides, checks = {}, {}
            for label, name in (("before", names[1] if direction == names[0] else names[0]), ("after", direction)):
                anchor, x, through, branches, trace, observed = probes[name]
                branch = branches[objective]
                actual = observed.get(objective, Metric(None, feasible=False))
                expected = branch.at(x - anchor)
                verified = not trace.unsupported and actual.feasible == branch.feasible and (
                    actual.seconds == expected or actual.seconds is not None and expected is not None
                    and isclose(actual.seconds, expected))
                details = _slope(branch, resource.value / anchor, resource.value, view) if verified else {}
                if anchor != start or not verified:
                    local = directions[name]["objectives"][objective]
                    for field in ("d_seconds_d_unit", "gain_per_unit", "percent_per_plus_one_percent",
                                  "gain_per_mm2", "local_through"):
                        local.pop(field, None)
                    local["reason"] = "There is no verified affine interval on this side of the installed rate."
                sides[label] = (details if details else {"seconds": actual.seconds, "feasible": actual.feasible})
                checks[label] = {"installed": resource.value / x, "relative_reciprocal_rate": x,
                                 "reciprocal_interval": sorted((anchor, through)) if verified else None,
                                 "seconds": actual.seconds, "affine_seconds": expected if verified else actual.seconds,
                                 "feasible": actual.feasible, "expected_feasible": branch.feasible if verified
                                 else actual.feasible}
            interval = sorted(resource.value / probe[0] for probe in probes.values())
            if interval[0] != interval[1]:
                switch["installed_interval"] = interval
                switch["causes"] = ["adjacent events within rate rounding"]
            switch.update(limits=sides, float_replays=checks, relative_reciprocal_rate=start,
                          then_limited_by=sides["after"].get("binding_path", []),
                          side_limit_seconds=sides["after"]["seconds"])
            _jump_size(switch, metric.tokens, sides["before"], sides["after"])


def _pricer(plan, resource, view):
    def price(reciprocal, trace):
        factor = 1.0 / reciprocal
        if trace is not None:
            # Timed device service frequently re-anchors after comparing
            # very similar burst and stream timings.
            amplitude = UNCHANGED_RATE if resource.kind == "device_service" and resource.floor_reason else None
            factor = Number(factor, 0, factor, rate=amplitude)
        cache = active_cache()
        # The vector-rate ceiling can select a different limit on each side of the same rate.
        if cache is None or (trace is not None and resource.kind == "vector_issue"):
            replacement = resource.apply(factor)
        else:
            replacement = cache.sample_hardware((resource.knob, resource.pool, reciprocal, trace is not None),
                                                lambda: resource.apply(factor))
        work = "trace_replays" if trace is not None else "endpoint_replays"
        with cache.measure(work) if cache is not None else nullcontext():
            if resource.kind in {"serving_link", "serving_adapter"}:
                result = plan.replay(links=replacement, view=view, _pricing_only=True)
            elif hasattr(plan, "evaluations"):
                result = plan.replay(hardware={resource.pool: replacement}, view=view, _pricing_only=True)
            else:
                result = plan.replay(replacement, view=view, _pricing_only=True)
        return metrics(result)
    return price


def _junction(plan, resource, view, base):
    """Opaque thermal backends supply exact endpoint prices in degrees Celsius."""
    probes = {}
    for delta in (-1.0, 1.0):
        changed = resource.apply(delta)
        result = (plan.replay(hardware={resource.pool: changed}, view=view)
                  if hasattr(plan, "evaluations") else plan.replay(changed, view=view))
        probes["increase" if delta > 0 else "decrease"] = {
            "installed": resource.value + delta, "objectives": {
                k: {"seconds": m.seconds, "feasible": m.feasible} for k, m in metrics(result).items()
            }}
    return {"status": "bracketed", "first_switch": "unresolved", "probes": probes,
            "reason": "The thermal backend computes junction temperature outside affine pricing."}



def _transfer_uses_link(name, pool, hw, transfers):
    for transfer in transfers:
        if not transfer["calls_per_request"] or not transfer["bytes_per_call"]:
            continue
        floor = transfer["physical_floor"]["resources"]
        for side in ("source", "target"):
            if transfer[f"{side}_pool"] != pool:
                continue
            prefix = f"{side}:"
            used = {row["resource"].removeprefix(prefix) for row in floor.values()
                    if row["required_work"] and row["resource"].startswith(prefix)}
            tiers = [tier for tier in hw.memory if f"memory:{tier.name}" in used]
            if not tiers or f"link:{name}" in used:
                return True
            if any(name in (*link_path(tier), *(tier.request_path or ())) for tier in tiers):
                return True
    return False


def _unused(resource, calls, paths, transfers):
    kind, name = resource.kind, resource.physical_id
    if kind.startswith("serving") or kind.endswith("limit") or not calls:
        return False
    if kind == "vector_issue":
        prefix = f"compute.{name}."
        key = resource.knob.removeprefix(prefix)
        key = "flop" if key in {"flops_per_cycle", "flops_per_s"} else key.split(".", 1)[1]
        return all(key not in call.activity.get("vector", {}).get(name, ()) for call in calls)
    if kind in {"controller_route", "attachment"}:
        key = f"link:{name}"
        return (all(key not in call.activity.get("resources", ()) for call in calls)
                and not _transfer_uses_link(name, resource.pool, calls[0].hardware, transfers))
    if kind in {"carrier", "link", "wafer_stitch"}:
        return False
    if kind not in {"matrix_service", "operand_intake"} and any(
            resource.pool in path["pools"] for path in paths.values()):
        return False
    tags = {"device_service": f"memory:{name}", "matrix_service": f"compute:{name}",
            "operand_intake": f"logic_ingress:{name}"}
    key = tags.get(kind, f"link:{name}")
    if kind == "operand_intake":
        # Analytical mappers fold compulsory intake into compute service.
        key = f"compute:{name}"
    if kind == "collective_link":
        return all(not ({"interconnect", key} & call.activity.get("resources", set())) for call in calls)
    return all(key not in call.activity.get("resources", ()) for call in calls)


def _flat(resource, base):
    views = {}
    high, low = resource.value / _RELATIVE_DOMAIN[0], resource.value / _RELATIVE_DOMAIN[1]
    for view in _VIEWS:
        views[view] = {}
        for side, until in (("increase", high), ("decrease", low)):
            outcomes = {key: {**_slope(_branch(metric), resource.value, resource.value, view),
                              "status": "exact", "holds_until": until, "flat_through": until,
                              "reason": "Installed but no active consumer uses this resource."}
                        for key, metric in base.items() if not key.startswith("floor")}
            views[view][side] = {"side": side, "objectives": outcomes, "internal_trace_events": []}
    return views

def analyze(plan, base_result, options, *, purchases=None):
    started = perf_counter()
    hardware = plan.hardware if hasattr(plan, "evaluations") else {None: plan.hardware}
    calls = plan.evaluations if hasattr(plan, "evaluations") else [plan]
    unavailable = None
    if any("floorplan_branches" in hw.meta for hw in hardware.values()):
        unavailable = "Fixed-plan rate changes require repricing the physical branches of the supplied floorplan."
    elif getattr(plan, "has_expert_routing", False) or any(call.workload.expert_program for call in calls):
        unavailable = "Rank-resolved expert routing does not expose a fixed-plan repricer."
    with pricing_cache() as cache:
        rows, base = _analyze_rates(plan, base_result, hardware, unavailable=unavailable)
    return {
        "definition": _DEFINITION,
        "rate_domain_relative_to_installed": [1 / _RELATIVE_DOMAIN[1], 1 / _RELATIVE_DOMAIN[0]],
        "maximum_trace_events_per_direction": _MAX_EVENTS,
        "trace_event_budget_scope": "The event budget applies only while no leading service objective is pending.",
        "designer_thresholds": {"installed_slope_relative_tolerance": SLOPE_TOLERANCE,
                                "near_zero_percent_per_plus_one_percent": NEAR_ZERO},
        "slo_scope": "SLO eligibility is discrete. These sensitivities cover isolated TTFT and TPOT "
                     "and modeled throughput; simulated attainment has no slope.",
        "rows": rows,
        "simulation": ({"status": "unavailable", "reason": "Analytical replay holds call shapes fixed. "
                        "Request arrivals, batching and SLO eligibility need a same-seed simulation."}
                       if isinstance(base_result, dict) and "simulation" in base_result else None),
        "base": {name: {"seconds": metric.seconds, "tokens": metric.tokens, "scope": metric.scope,
                        "feasible": metric.feasible, "missing": list(metric.missing),
                        **({"label": metric.label} if metric.label is not None else {})}
                 for name, metric in base.items()},
        "steps": purchases(options) if not unavailable and purchases is not None and options.get("steps") else [],
        "pricing_work": dict(cache.work),
        "pricing_seconds": dict(cache.work_seconds),
        "elapsed_s": perf_counter() - started,
    }


def _price_views(plan, resource, evaluations):
    fixed = _pricer(plan, resource, "fixed_clock")
    resolved = _pricer(plan, resource, "policy_resolved")
    if any(call.operating_point.clock != UNCHANGED_RATE or call.operating_point.kernel_caps is not None
           or "package.power_limit_w" in call.limits and call.hardware.package.power_limit_scope == "kernel"
           or call.limits["thermal_checked"] and call.report.thermal_detail.get("model") != "w_per_mm2"
           for call in evaluations):
        return fixed, resolved
    samples = {}
    def shared(x, trace, *, policy=False):
        key = (x, trace.side if trace is not None else None)
        if key not in samples:
            cache = active_cache()
            cache.fixed_clock_agrees = True
            if trace is None:
                value, part = resolved(x, None), None
            else:
                with Trace(x, trace.side) as part:
                    value = resolved(x, part)
            samples[key] = value, part, cache.fixed_clock_agrees
        value, part, agrees = samples[key]
        # The resolved trace includes the guards that keep the clocks nominal.
        if not policy and not agrees:
            return fixed(x, trace)
        if trace is not None:
            trace.include(part)
        return value
    return shared, lambda x, trace: shared(x, trace, policy=True)


def _local_prices(resources, plan, base, calls):
    prices, rankings = {}, {}
    for resource in resources:
        active_cache().begin_resource(resource, floor_unchanged=bool(resource.floor_reason))
        views = _price_views(plan, resource, calls)
        initial = {}
        try:
            for view, price in zip(_VIEWS, views):
                values, trace = initial[view, -1] = _evaluate(price, UNCHANGED_RATE, -1, base)
                reverse = trace.reverse()
                initial[view, 1] = ((values, reverse) if reverse is not None
                                    else _evaluate(price, UNCHANGED_RATE, 1, base))
                for side in (-1, 1):
                    branches, branch_trace = initial[view, side]
                    if branch_trace.unsupported:
                        continue
                    for objective, branch in branches.items():
                        if objective.startswith("floor"):
                            continue
                        value = _slope(branch, resource.value, resource.value, view).get("percent_per_plus_one_percent")
                        if value is not None:
                            rankings.setdefault((view, side, objective), []).append((value, resource))
            prices[resource.knob, resource.pool] = views, initial, None
        except ReplayUnavailable as error:
            prices[resource.knob, resource.pool] = views, {}, str(error)
    focused, leading = {}, {}
    for (view, side, objective), ranked in rankings.items():
        ranked.sort(key=lambda item: -item[0])
        for index, (gain, resource) in enumerate(ranked[:_LEADING_RATES]):
            if gain <= 0:
                continue
            key = resource.knob, resource.pool, view
            leading.setdefault((*key, side), set()).add(objective)
            if side < 0 and index == 0:
                focused.setdefault(key, set()).add(objective)
    return prices, focused, leading, rankings


def _designer_response(resource, view, directions, history, downward, evaluate, *, focus, refine):
    increase = directions["increase"]["objectives"]
    active = [name for name, entry in increase.items() if entry.get("percent_per_plus_one_percent")]
    if not active:
        return
    limit = _RELATIVE_DOMAIN[0]

    def through(x, trace):
        return x if trace.unsupported else max(limit, x - trace.distance)

    def attach():
        ordered = sorted(history, reverse=True)
        branches, trace = downward
        edge = min(_RELATIVE_DOMAIN[1], 1.0 + trace.distance) if not trace.unsupported else 1.0
        for name in active:
            down = Sample(1.0, branches[name], edge)
            samples = [Sample(x, history[x][0][name], max(through(x, history[x][1]), following),
                              not history[x][1].unsupported)
                       for x, following in zip(ordered, [*ordered[1:], limit])]
            increase[name]["design_response"] = summarize(samples, resource.value, view, down)

    last = min(history)
    if focus and through(last, history[last][1]) > limit:
        history[limit] = evaluate(limit)
    attach()

    # Tighten broad brackets on the visible service objectives. Every extra
    # anchor prices all objectives together and retains any certified interval.
    def broadest():
        widest = _REFINEMENT_RATIO
        anchor = None
        for name in active:
            if name.startswith("floor") or abs(increase[name]["percent_per_plus_one_percent"]) < NEAR_ZERO:
                continue
            response = increase[name]["design_response"]
            for key in ("slope_range", "saturation"):
                entry = response.get(key)
                if entry and entry["status"] == "bracketed" and (span := entry.get("rate_interval")):
                    low, high = span
                    if high / low > widest:
                        widest = high / low
                        anchor = resource.value / min(math.sqrt(low * high), low * _REFINEMENT_RATIO)
        return anchor

    if refine:
        anchor = broadest()
        if anchor is not None and anchor not in history:
            history[anchor] = evaluate(anchor)
            attach()


def _event_budget(large, resource, initial):
    if not large:
        return _MAX_EVENTS
    if resource.kind in {"wafer_stitch", "operating_limit"}:
        return _DISCRETE_EVENTS
    # A zero local derivative can still end at a beat or packet jump.
    return int("integer rounding" in initial[1].events)


def _analyze_rates(plan, base_result, hardware, *, unavailable):
    base = metrics(base_result)
    rows = []
    inventory = [row for pool, hw in hardware.items() for row in hardware_resources(pool, hw)]
    paths = plan.decisions.get("serving routes", ((), {}))[1]
    inventory += list(serving_resources(paths))
    if unavailable:
        return [{**resource.row(), "status": "unavailable", "reason": unavailable} for resource in inventory], base
    evaluations = plan.evaluations if hasattr(plan, "evaluations") else [plan]
    transfers = base_result.get("transfers", ()) if isinstance(base_result, dict) else ()
    large = sum(len(call.kernels) for call in evaluations) > _MAX_EVENTS
    nominal = all(call.operating_point.clock == UNCHANGED_RATE and call.operating_point.kernel_caps is None
                  for call in evaluations)
    pool_calls = {pool: [call for call in evaluations if call.hardware is hw] for pool, hw in hardware.items()}
    unused = {(resource.pool, resource.knob) for resource in inventory if not resource.reason
              and _unused(resource, pool_calls.get(resource.pool, ()), paths, transfers)}
    candidates = [resource for resource in inventory if not resource.reason and resource.kind != "junction_limit"
                  and (resource.pool, resource.knob) not in unused]
    local, winners, leaders, ranked = _local_prices(candidates, plan, base, evaluations)
    for resource in inventory:
        active_cache().begin_resource(resource, floor_unchanged=bool(resource.floor_reason))
        row = resource.row()
        calls = pool_calls.get(resource.pool, ())
        if resource.kind in {"operating_limit", "junction_limit"}:
            margins = {str(i): call.limits[resource.knob] for i, call in enumerate(calls)
                       if resource.knob in call.limits}
            row["headroom"] = min(margins.values(), default=None)
            row["headroom_by_call"] = margins
        if resource.reason:
            row.update(status="unavailable", reason=resource.reason)
        elif (resource.pool, resource.knob) in unused:
            row.update(status="exact", unused=True, reason="Installed but unused in the captured workload.",
                       views=_flat(resource, base), floor_status={"status": "unused", "reason": "No required work."})
        else:
            try:
                row["views"] = {}
                key = resource.knob, resource.pool
                views, initial, reason = local[key] if key in local else (
                    _price_views(plan, resource, evaluations), {}, None)
                if reason:
                    raise ReplayUnavailable(reason)
                paired_prices = {}
                for view, price in zip(_VIEWS, views):
                    if resource.kind == "junction_limit":
                        row["views"][view] = _junction(plan, resource, view, base)
                    else:
                        focal = winners.get((*key, view))
                        history = {}
                        directions = {
                            name: walk(price, base, resource, view, side, initial=initial.get((view, side)),
                                       event_budget=_event_budget(large, resource, initial[view, side]),
                                       leading=leaders.get((*key, view, side), frozenset()), stop_after_leading=large,
                                       history=history if side < 0 else None)
                            for name, side in (("increase", -1), ("decrease", 1))}
                        service_ranks = [ranked.get((view, -1, objective), ())
                                         for objective in ("throughput", "ttft", "tpot")]
                        refine = any(other is resource for entries in service_ranks
                                     for _, other in entries[:_LEADING_RATES])
                        focus = refine or any(other is resource and gain >= NEAR_ZERO
                                              for entries in service_ranks for gain, other in entries)
                        _designer_response(resource, view, directions, history, initial[view, 1],
                                           lambda x: _evaluate(price, x, -1, base), focus=focus, refine=refine)
                        if focal and "throughput" in focal:
                            service = directions["increase"]["objectives"]["throughput"]
                            check_takeover(plan, resource, view, service, candidates, ranked[view, -1, "throughput"],
                                           lambda x: _plain(price, x), metrics, paired_prices, nominal=nominal,
                                           maximum_rate=resource.value / _RELATIVE_DOMAIN[0])
                        _installed_switches(price, resource, base, view, directions,
                                            {side: initial[view, side] for side in (-1, 1)})
                        row["views"][view] = directions
                row["status"] = row["views"]["policy_resolved"].get("status") or (
                    row["views"]["policy_resolved"]["increase"]["objectives"]["throughput"]["status"])
            except ReplayUnavailable as error:
                row.update(status="unavailable", reason=str(error))
                row.pop("views", None)
        if resource.floor_reason:
            row["floor_status"] = {"status": "service-only" if resource.kind == "device_service" else "held fixed",
                                   "reason": resource.floor_reason}
        rows.append(row)
    return rows, base

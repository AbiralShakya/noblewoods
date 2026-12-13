"""Check marginal output against full binary64 replay of each captured design."""

import json
import math
from pathlib import Path
import sys

from noblewoods.design import _evaluate_design, _read_design
from noblewoods.fixed_plan import ReplayUnavailable, capture_product
from noblewoods.mappers.base import CapacityError
from noblewoods.mappers.native_plan_cache import native_plan_scope
from noblewoods.marginal import metrics
from noblewoods.marginal_resources import hardware_resources, serving_resources


VIEWS = ("fixed_clock", "policy_resolved")
DIRECTIONS = ("increase", "decrease")
SERVICE = {"throughput", "ttft", "tpot"}
PROBE = 1e-6


def _price(plan, resource, factor, view, competitor=None, step=1):
    """Compose physical edits and run the ordinary path without accelerated pricing."""
    paths = plan.decisions.get("serving routes", (None, {}))[1]
    hardware, links = {}, {}
    if competitor is resource:
        factor *= step
        competitor = None
    for row, scale in ((resource, factor), (competitor, step)):
        if row is None or scale == 1:
            continue
        if row.kind.startswith("serving"):
            updated = {name: {**path, **links.get(name, {})} for name, path in paths.items()}
            current = next(item for item in serving_resources(updated) if item.knob == row.knob)
            for name, changes in current.apply(scale).items():
                links[name] = {**links.get(name, {}), **changes}
        else:
            hw = hardware.get(row.pool, plan.hardware[row.pool])
            current = next(item for item in hardware_resources(row.pool, hw) if item.knob == row.knob)
            hardware[row.pool] = current.apply(scale)
    try:
        return metrics(plan.replay(hardware=hardware, links=links, view=view))
    except (CapacityError, ReplayUnavailable):
        return {}


def _close(expected, actual, rel=1e-9, absolute=0):
    return expected == actual or (expected is not None and actual is not None
                                  and math.isclose(expected, actual, rel_tol=rel, abs_tol=absolute))


def _probe(x, edge):
    offset = min(abs(x - edge) * .5, x * PROBE)
    trial = x + math.copysign(offset, edge - x)
    return trial if x != trial else math.nextafter(x, edge)


def _identity(row):
    return row["pool"], row["knob"]


def verify(plan, block):
    """Probe the physical inventory and verify service slopes, first switches and rankings."""
    routes = plan.decisions.get("serving routes", (None, {}))[1]
    inventory = [row for pool, hw in plan.hardware.items() for row in hardware_resources(pool, hw)]
    inventory.extend(serving_resources(routes))
    resources = {(r.pool, r.knob): r for r in inventory}
    reported = {_identity(row): row for row in block["rows"]}
    rows = [reported.get(_identity(resource.row()), resource.row()) for resource in inventory if resource.apply]
    prices = {}

    def price(row, view, x, objective, competitor=None, step=1):
        resource = resources[_identity(row)]
        # The installed plain trajectory is shared across every resource.
        key = (None if x == 1 else _identity(row), view, x, competitor, step)
        if key not in prices:
            prices[key] = _price(plan, resource, 1 / x, view, resources.get(competitor), step)
        result = prices[key].get(objective)
        return (result.seconds, result.feasible) if result else (None, False)

    def slope(row, view, objective, x, peer, expected, *, anchor=None):
        time, feasible = price(row, view, x, objective)
        other, peer_feasible = price(row, view, peer, objective)
        if x == peer or time is None or other is None:
            return {"observed": None, "agree": False, "reason": "No distinct feasible finite difference."}
        time = time if anchor is None else anchor
        dx = peer - x
        derivative = -(other - time) / dx * x**2 / row["installed"]
        rounding = 128 * max(math.ulp(time), math.ulp(other)) / abs(dx) * x**2 / row["installed"]
        return {"observed": derivative, "rounding_bound": rounding,
                "agree": feasible == peer_feasible and _close(expected, derivative, 3e-5, rounding)}

    def side(row, view, objective, point, *, switch=False, gain=None):
        rate = point["installed" if switch else "rate"]
        x = point.get("relative_reciprocal_rate", row["installed"] / rate)
        seconds, feasible = price(row, view, x, objective)
        predicted = point["seconds"]
        out = {"rate": rate, "seconds": seconds, "predicted_s": predicted, "feasible": feasible,
               "agree": feasible == point["feasible"] and _close(predicted, seconds)}
        if switch:
            out["agree"] &= _close(point["affine_seconds"], seconds)
        elif (elasticity := point.get("gain_percent")) is not None and predicted:
            gain = -elasticity * predicted / rate
        interval = point.get("reciprocal_interval")
        if interval and gain is not None and seconds is not None:
            inside = [edge for edge in interval if abs(edge - x) > 256 * math.ulp(x)]
            if inside:
                peer = _probe(x, max(inside, key=lambda edge: abs(edge - x)))
                out["slope"] = slope(row, view, objective, x, peer, gain)
                out["agree"] &= out["slope"]["agree"]
            else:
                out["slope_scope"] = "The reported interval has insufficient finite difference span."
        return out

    def ranking(row, view, point):
        rate = point["rate"]
        step = point["relative_probe"] or PROBE
        x = row["installed"] / rate
        baseline, _ = price(row, view, x, "throughput")
        observed = []
        for item in point["ranking"]:
            identity = _identity(item)
            trial, _ = price(row, view, x, "throughput", identity, 1 + step)
            gain = (baseline / trial - 1) / step if baseline and trial else None
            observed.append({**item, "observed": gain,
                             "agree": _close(gain, item["gain_percent"], 3e-5, 5e-8)})
        return {"rate": rate, "ranking": observed,
                "agree": _close(baseline, point["seconds"]) and all(item["agree"] for item in observed)}

    def first_switch(row, view, objective, sign, report, checked):
        installed = row["installed"]
        end = installed * 4 if sign < 0 else installed / 4
        if checked is not None:
            return {"status": "switch", "agree": checked["agree"]}
        endpoint = report.get("endpoint") or {}
        rate = endpoint.get("installed")
        observed = False
        if rate is not None and min(end, installed) <= rate <= max(end, installed):
            x = endpoint.get("relative_reciprocal_rate", installed / rate)
            actual, feasible = price(row, view, x, objective)
            observed = (_close(rate, installed / x) and _close(actual, endpoint.get("seconds"))
                        and feasible == endpoint.get("feasible"))
        if report.get("first_switch") == "unresolved":
            reason = report.get("reason", "")
            frontier = report.get("certified_through")
            refusals = report.get("trace_refusals") or ()
            math_limit = reason in {"The event differs within binary64 rounding.",
                                    "Ordinary float replay differs from the proposed branch near the switch.",
                                    "Ordinary float replay differs from the traced branch at the domain limit."}
            agreed = (observed and rate != installed and not reason.startswith("Trace event budget")
                      and (math_limit or bool(refusals) and reason == "; ".join(refusals)))
            if frontier is not None:
                if (rate is None or (installed / frontier - 1) * sign <= 0
                        or (installed / rate - installed / frontier) * sign < 0):
                    return {"status": "unresolved", "reason": reason, "agree": False}
                x = _probe(installed / frontier, 1)
                if not (min(1, installed / frontier) < x < max(1, installed / frontier)):
                    agreed &= abs(1 - installed / frontier) <= math.ulp(1.0)
                else:
                    actual, feasible = price(row, view, x, objective)
                    predicted = report["seconds"] - report["d_seconds_d_unit"] * installed * (x - 1)
                    agreed &= _close(actual, predicted) and feasible == report["feasible"]
            return {"status": "unresolved", "reason": reason, "certified_through": frontier, "agree": agreed}
        if report.get("first_switch") == "none_in_domain" and report.get("holds_until") == end:
            predicted = report["seconds"] - report["d_seconds_d_unit"] * installed * (installed / end - 1)
            return {"status": "through", "rate": end,
                    "agree": (observed and rate == end and _close(endpoint["seconds"], predicted)
                              and endpoint["feasible"] == report["feasible"])}
        return {"status": "missing", "agree": False}

    evidence = {name: [] for name in ("slopes", "leading", "switches", "rankings")}
    for view in VIEWS:
        for direction in DIRECTIONS:
            sign = -1 if direction == "increase" else 1
            ranked = {}
            for row in rows:
                arm = row.get("views", {}).get(view, {}).get(direction, {})
                installed_key = (None, view, 1, None, 1)
                price(row, view, 1, "throughput")
                objectives = arm.get("objectives", {})
                for objective, baseline in prices[installed_key].items():
                    report = objectives.get(objective, {})
                    key = {"view": view, "direction": direction, "objective": objective,
                           "knob": row["knob"], "pool": row["pool"]}
                    derivative = report.get("d_seconds_d_unit")
                    check = first = None
                    if derivative is not None:
                        rate = row["installed"]
                        edge = rate / (report.get("local_through") or report.get("holds_until") or rate)
                        peer = _probe(1, edge if (edge - 1) * sign > 0 else 1 + sign * PROBE)
                        jump_at_start = (report.get("switch") or {}).get("side_limit_seconds") is not None
                        probe = slope(row, view, objective, 1, peer, derivative,
                                      anchor=report["seconds"] if jump_at_start else None)
                        check = {**key, "rate": rate, "peer_rate": rate / peer, "derivative": derivative, **probe}
                        evidence["slopes"].append(check)
                    elif baseline.seconds and (baseline.feasible or view == "fixed_clock"):
                        # Measure within this side so an installed jump cannot masquerade as a derivative.
                        x, peer = 1 + sign * PROBE, 1 + sign * PROBE / 2
                        probe = slope(row, view, objective, x, peer, 0.0)
                        if probe["observed"] is not None and not _close(
                                probe["observed"], 0.0, absolute=probe["rounding_bound"]):
                            check = {**key, **probe, "rate": row["installed"], "peer_rate": row["installed"] / peer,
                                     "derivative": None, "agree": False, "reason": "Missing active local slope."}
                            evidence["slopes"].append(check)
                    switch = report.get("switch")
                    if switch:
                        if probes := switch.get("float_replays"):
                            sides = {name: side(row, view, objective, probes[name], switch=True,
                                                gain=switch["limits"][name].get("d_seconds_d_unit"))
                                     for name in ("before", "after")}
                        else:
                            # A discontinuity at the installed point uses the two
                            # directional results as its branch limits.
                            sides = {}
                            for name, sign_for_side in (("decrease", 1), ("increase", -1)):
                                limit = switch["limits"][name]
                                peer = 1 + sign_for_side * PROBE
                                actual, feasible = price(row, view, peer, objective)
                                expected = limit["seconds"]
                                if expected is not None and limit.get("d_seconds_d_unit") is not None:
                                    expected += limit["d_seconds_d_unit"] * (row["installed"] / peer - row["installed"])
                                sides[name] = {"seconds": actual, "predicted_s": expected,
                                               "agree": _close(expected, actual) and feasible == limit["feasible"]}
                        knot = switch["installed"]
                        actual, feasible = price(row, view,
                                                 switch.get("relative_reciprocal_rate", row["installed"] / knot),
                                                 objective)
                        attained = _close(actual, switch["attained_seconds"]) and feasible == switch["attained_feasible"]
                        first = {**key, "kind": "first_switch", "boundary": knot, "sides": sides, "attained": attained,
                                 "agree": attained and all(side["agree"] for side in sides.values())}
                        evidence["switches"].append(first)
                    if check and objective in SERVICE and baseline.seconds and check["observed"] is not None:
                        gain = -check["observed"] * row["installed"] / (report.get("seconds") or baseline.seconds)
                        if gain > check["rounding_bound"] * row["installed"] / baseline.seconds:
                            ranked.setdefault(objective, []).append((gain, check, row, report, first))
                    response = report.get("design_response") or {}
                    for kind in ("slope_range", "saturation", "next_binding"):
                        event = response.get(kind) or {}
                        if "before" not in event and "after" not in event:
                            continue
                        sides = {name: side(row, view, objective, event[name]) for name in ("before", "after")}
                        evidence["switches"].append({**key, "kind": kind, "boundary": event.get("rate_interval")
                                                     or event.get("rate"), "sides": sides,
                                                     "agree": all(side["agree"] for side in sides.values())})
                    if event := response.get("takeover"):
                        observations = [ranking(row, view, point) for point in event["observations"]]
                        agreed = all(point["agree"] for point in observations)
                        if event["status"] == "bracketed":
                            measured = observations[-1]["ranking"]
                            winner_gain = next(item["observed"] for item in measured
                                               if _identity(item) == _identity(event["alternative"]))
                            incumbent_gain = next(item["observed"] for item in measured
                                                  if _identity(item) == _identity(row))
                            agreed &= winner_gain > incumbent_gain and all(
                                item["observed"] <= winner_gain + 5e-8 for item in measured)
                            assert not event["after"]["unpriced"]
                        evidence["rankings"].append({**key, "status": event["status"],
                                                      "observations": observations, "agree": agreed})
            for objective, ranked_rows in ranked.items():
                for gain, check, row, report, first in sorted(ranked_rows, key=lambda item: -item[0])[:3]:
                    verified = (first_switch(row, view, objective, sign, report, first)
                                if check["derivative"] is not None else {"status": "missing", "agree": False})
                    evidence["leading"].append({**check, "gain_percent": gain, "first_switch": verified,
                                                "agree": check["agree"] and verified["agree"]})
    evidence["unique_replays"] = len(prices)
    return evidence


def verify_reference(config, output):
    data, root = _read_design(config)
    with native_plan_scope():
        _, plan = capture_product(_evaluate_design, data, root, False)
    evidence = verify(plan, json.loads(output.read_text())["marginal_value"])
    evidence["config"] = str(config)
    return evidence


if __name__ == "__main__":
    checks = verify_reference(*map(Path, sys.argv[1:]))
    print(json.dumps(checks, indent=2))
    sys.exit(not all(check["agree"] for key in ("slopes", "leading", "switches", "rankings") for check in checks[key]))

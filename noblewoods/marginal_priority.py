"""Rank every applicable rate by replay at the tested operating point."""

from noblewoods.fixed_plan import ReplayUnavailable
from noblewoods.mappers.base import CapacityError
from noblewoods.marginal_cache import active_cache
from noblewoods.marginal_resources import hardware_resources, serving_resources


_PROBE = 1e-6
_SWITCH_GUARD = 4 * _PROBE
_COMPUTE_RATES = {"matrix_service", "operand_intake", "vector_issue"}


def _price(plan, primary, factor, challenger, view, metrics):
    hardware, links = {}, {}
    product = hasattr(plan, "evaluations")
    paths = plan.decisions.get("serving routes", ((), {}))[1] if product else {}

    # Some interventions set a multiplier relative to the installed hardware.
    # Apply one combined factor when measuring the incumbent at its revised rate.
    interventions = (((primary, factor * (1 + _PROBE)),) if challenger is primary else
                     ((primary, factor), (challenger, 1 + _PROBE)))
    for resource, scale in interventions:
        if scale == 1:
            continue
        if resource.kind in {"serving_link", "serving_adapter"}:
            current = {name: {**path, **links.get(name, {})} for name, path in paths.items()}
            row = next(row for row in serving_resources(current) if row.knob == resource.knob)
            for name, change in row.apply(scale).items():
                links[name] = {**links.get(name, {}), **change}
        else:
            original = plan.hardware[resource.pool] if product else plan.hardware
            row = next(row for row in hardware_resources(resource.pool, hardware.get(resource.pool, original))
                       if row.knob == resource.knob)
            hardware[resource.pool] = row.apply(scale)

    cache = active_cache()
    state = cache.resources, cache.kind, cache.floor_unchanged, cache.fixed_clock_agrees
    kinds = {primary.kind, challenger.kind}
    compute = kinds <= _COMPUTE_RATES
    cache.resources = (primary, challenger) if compute else ()
    cache.kind = ("matrix_service" if "matrix_service" in kinds else challenger.kind) if compute else None
    cache.floor_unchanged = cache.fixed_clock_agrees = True
    try:
        with cache.measure("ranking_replays"):
            if product:
                result = plan.replay(hardware=hardware, links=links, view=view, _pricing_only=True)
            else:
                result = plan.replay(hardware.get(None), view=view, _pricing_only=True)
        return metrics(result), cache.fixed_clock_agrees
    except (CapacityError, ReplayUnavailable):
        return {}, False
    finally:
        cache.resources, cache.kind, cache.floor_unchanged, cache.fixed_clock_agrees = state


def check_takeover(plan, primary, view, result, candidates, installed_rank, price_primary, metrics, cache, *,
                   nominal, maximum_rate):
    """Bracket an observed loss of leadership using complete endpoint rankings."""
    response = result.get("design_response")
    if not response or len(candidates) < 2:
        return

    def rank(rate):
        factor = rate / primary.value
        baseline = price_primary(1 / factor).get("throughput")
        if not baseline or not baseline.seconds or not baseline.feasible and view != "fixed_clock":
            return None
        ranked, unpriced = [], []
        for other in candidates:
            key = (other.pool, other.knob, factor)
            if ("policy_resolved", key) not in cache:
                cache["policy_resolved", key] = _price(plan, primary, factor, other, "policy_resolved", metrics)
            values, agrees = cache["policy_resolved", key]
            if view == "fixed_clock" and not (nominal and agrees):
                if (view, key) not in cache:
                    cache[view, key] = _price(plan, primary, factor, other, view, metrics)
                values, _ = cache[view, key]
            trial = values.get("throughput")
            if not trial or not trial.seconds or not trial.feasible and view != "fixed_clock":
                unpriced.append({"pool": other.pool, "knob": other.knob})
                continue
            gain = (baseline.seconds / trial.seconds - 1) / _PROBE
            ranked.append((gain, other))
        return baseline.seconds, sorted(ranked, key=lambda item: -item[0]), unpriced

    def point(rate, seconds, ranking, unpriced, probe):
        return {"rate": rate, "seconds": seconds, "relative_probe": probe, "unpriced": unpriced,
                "ranking": [{"pool": row.pool, "knob": row.knob, "gain_percent": gain} for gain, row in ranking]}

    # A changed dependency is a natural place to check for an overtake.
    # If it leaves the leader in place, also check the end of the search domain.
    places = [response.get(name, {}).get("after", {}).get("rate")
              for name in ("next_binding", "saturation", "slope_range") if response.get(name)]
    first = next((rate for rate in places if rate and rate > primary.value), maximum_rate)
    priced_at_installation = {id(row) for _, row in installed_rank}
    unpriced_at_installation = [{"pool": row.pool, "knob": row.knob} for row in candidates
                                if id(row) not in priced_at_installation]
    installed = point(primary.value, result["seconds"], installed_rank, unpriced_at_installation, None)
    observations = [installed]
    for rate in sorted({min(first * (1 + _SWITCH_GUARD), maximum_rate), maximum_rate}):
        priced = rank(rate)
        if priced is None:
            continue
        seconds, ranking, unpriced = priced
        high = point(rate, seconds, ranking, unpriced, _PROBE)
        observations.append(high)
        own_gain = next((gain for gain, row in ranking if row is primary), None)
        if unpriced or own_gain is None or not ranking:
            continue
        best_gain, best = ranking[0]
        if best is primary or best_gain <= own_gain:
            continue
        high.update(own_gain_percent=own_gain, alternative_gain_percent=best_gain)
        response["takeover"] = {
            "status": "bracketed", "alternative": best.row(),
            "rate_interval": [installed["rate"], rate], "before": installed, "after": high,
            "observations": observations,
            "scope": "The bracket ends at the first sampled loss of leadership. The ranking may change inside it.",
        }
        return
    response["takeover"] = {"status": "sampled", "through_rate": observations[-1]["rate"],
                            "observations": observations}

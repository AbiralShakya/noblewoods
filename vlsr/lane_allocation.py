"""Whole-lane feasibility for a shared set of routing planes."""

from collections import defaultdict, deque
from math import ceil, floor, inf, nextafter, ulp

_ROUNDING_ULPS = 16


def _round_up(value):
    return ceil(nextafter(value, -inf))


def _round_down(value):
    return floor(nextafter(value, inf))


def trim_to_demand(routes, rates, targets, counts):
    """Release redundant automatic stripes while keeping each satisfied demand."""
    trimmed = counts.copy()
    for (_, indices, fixed), target in zip(routes, targets):
        if fixed is not None:
            continue
        installed = sum(trimmed[i] * rates[i] for i in indices)
        for i in reversed(indices):
            excess = max(0, _round_down((installed - target) / rates[i]))
            released = min(excess, trimmed[i])
            trimmed[i] -= released
            installed -= released * rates[i]
    return trimmed


def _feasible(bounds, rows, preferred):
    """Find integer counts satisfying sparse linear inequalities by interval propagation.

    A row is a nonnegative sum constrained from above (tracks) or below
    (service). Each interval branch partitions all remaining possibilities.
    """
    affected = [[] for _ in bounds]
    for r, (_, terms, _) in enumerate(rows):
        for i, _ in terms:
            affected[i].append(r)
    stack = [(bounds, range(len(rows)))]
    while stack:
        limits, pending = stack.pop()
        queue = deque(pending)
        queued = set(queue)
        while queue:
            r = queue.popleft()
            queued.remove(r)
            cap, terms, minimum = rows[r]
            side = int(minimum)
            contributions = [limits[i][side] * cost for i, cost in terms]
            total = sum(contributions)
            slack = (total - cap) if minimum else (cap - total)
            tolerance = _ROUNDING_ULPS * ulp(max(abs(total), abs(cap)))
            if slack < -tolerance:
                break
            for (i, cost), used in zip(terms, contributions):
                low, high = limits[i]
                if minimum:
                    low = max(low, _round_up((used - max(0.0, slack) - tolerance) / cost))
                else:
                    high = min(high, _round_down((used + max(0.0, slack) + tolerance) / cost))
                if (low, high) != limits[i]:
                    limits[i] = low, high
                    for rr in affected[i]:
                        if rr not in queued:
                            queue.append(rr)
                            queued.add(rr)
        else:
            # Use the incumbent where it is still in range. Split a variable
            # from a violated row, preferring the most constrained interval.
            candidate = [min(high, max(low, n)) for (low, high), n in zip(limits, preferred)]
            for cap, terms, minimum in rows:
                value = sum(candidate[i] * cost for i, cost in terms)
                tolerance = _ROUNDING_ULPS * ulp(max(abs(value), abs(cap)))
                if (value < cap - tolerance) if minimum else (value > cap + tolerance):
                    choices = (i for i, _ in terms if
                               (candidate[i] < limits[i][1] if minimum else candidate[i] > limits[i][0]))
                    i = min(choices, key=lambda i: (limits[i][1] - limits[i][0], -len(affected[i])))
                    break
            else:
                return candidate
            low, high = limits[i]
            middle = (low + high) // 2
            other = limits.copy()
            left, right = (low, middle), (middle + 1, high)
            limits[i], other[i] = (right, left) if minimum else (left, right)
            stack.append((other, affected[i]))
            stack.append((limits, affected[i]))
    return None


def maximize_minimum(routes, rates, constraints, targets, incumbent, epsilon, *, bootstrap=False):
    """Maximize the lowest normalized service up to each route's demand.

    Declared counts stay fixed. The greedy placement supplies a feasible
    lower bound; feasibility trials can move any automatic lane to another
    allowed plane. Track reservations are already subtracted from capacities.
    """
    auto = [(wire.share, tuple(indices), target)
            for (wire, indices, fixed), target in zip(routes, targets) if fixed is None]
    if not auto:
        return incumbent
    active = {i for _, indices, _ in auto for i in indices}
    bounds = [(n, n) if i not in active else (0, 0) for i, n in enumerate(incumbent)]
    for _, indices, target in auto:
        for i in indices:
            bounds[i] = 0, max(1, _round_up(target / rates[i]))
    rows = [(cap + epsilon, tuple(costs.items()), False) for _, _, cap, costs in constraints if costs]

    # A plane-local bound cannot see the total across both planes. Adding
    # corresponding edge/cut budgets supplies that bound before searching
    # individual stripe assignments.
    by_boundary = defaultdict(list)
    for _, label, capacity, costs in constraints:
        if costs and (label.startswith("edge access") or label == "track area"):
            by_boundary[label].append((capacity + epsilon, costs))
    aggregates = [(sum(cap for cap, _ in parts), {i: c for _, row in parts for i, c in row.items()})
                  for parts in by_boundary.values() if len(parts) > 1]

    def trial(level, preferred):
        demands = [min(level * share, target) for share, _, target in auto]
        for cap, costs in aggregates:
            required = 0.0
            for demand, (_, indices, _) in zip(demands, auto):
                if not all(i in costs for i in indices):
                    continue
                if len({rates[i] for i in indices}) == 1:
                    required += max(1, _round_up(demand / rates[indices[0]])) * min(costs[i] for i in indices)
                else:
                    required += demand * min(costs[i] / rates[i] for i in indices)
            required += sum(incumbent[i] * cost for i, cost in costs.items() if i not in active)
            if required > cap + epsilon:
                return None
        required_rows = []
        for demand, (_, indices, _) in zip(demands, auto):
            required_rows.append((max(min(rates[i] for i in indices), demand),
                                  tuple((i, rates[i]) for i in indices), True))
        witness = _feasible(bounds.copy(), required_rows + rows, preferred)
        if witness is None:
            return None
        # Meeting the minimum may redistribute a branch across planes and
        # leave extra lanes behind. A demand-satisfied branch keeps only the
        # lanes it needs, releasing the rest for other branches.
        return trim_to_demand(routes, rates, targets, witness)

    def score(counts):
        ceiling = max(target / share for share, _, target in auto)
        for share, indices, target in auto:
            installed = sum(counts[i] * rates[i] for i in indices)
            if installed < target - _ROUNDING_ULPS * ulp(target):
                ceiling = min(ceiling, installed / share)
        return ceiling

    best = trial(0.0, incumbent) if bootstrap else incumbent
    if best is None:
        return None
    low = score(best)
    high = max(target / share for share, _, target in auto)
    # Whole-lane candidate events are discrete. Once all remaining floating
    # point levels are adjacent, there is no other representable service.
    while low + 2 * _ROUNDING_ULPS * ulp(low) < high:
        middle = (low + high) / 2
        witness = trial(middle, best)
        if witness is None:
            high = middle
        else:
            achieved = score(witness)
            if achieved <= low + 2 * _ROUNDING_ULPS * ulp(low):
                high = middle
            else:
                low, best = achieved, witness
    return best

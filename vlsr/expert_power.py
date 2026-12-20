"""Power certification for the constant-rate expert exchange."""

from collections import Counter, defaultdict
from math import fsum, ulp


def _forced_overload(undivided, headroom):
    """Assign each unsplit rank-to-rank leg's watts to its two available endpoints.

    A residual flow reroutes earlier allocations when an endpoint runs out of
    headroom. Every cut must have enough headroom for the links internal to it.
    """
    if not undivided:
        return False
    source, sink = object(), object()
    residual = defaultdict(Counter)

    def connect(src, dst, watts):
        residual[src][dst] += watts
        residual[dst][src] += 0.0

    for pair, watts in undivided.items():
        connect(source, pair, watts)
        for rank in pair:
            connect(pair, rank, watts)
    for rank, watts in headroom.items():
        connect(rank, sink, watts)
    total = fsum(undivided.values())
    # Roundoff in the residual sum at the equality boundary does not prove overload.
    tolerance = ulp(total) * len(undivided)
    while fsum(residual[source].values()) > tolerance:
        parent = {source: None}
        queue = [source]
        for node in queue:
            if sink in parent:
                break
            for peer, capacity in residual[node].items():
                if capacity > 0 and peer not in parent:
                    parent[peer] = node
                    queue.append(peer)
        if sink not in parent:
            return True
        path = []
        node = sink
        while node is not source:
            previous = parent[node]
            path.append((previous, node))
            node = previous
        watts = min(residual[a][b] for a, b in path)
        for a, b in path:
            residual[a][b] -= watts
            residual[b][a] += watts
    return False


def check_exchange_power(exchange, static, cap, context, failures):
    seconds = exchange.active_seconds
    if cap is None or not seconds:
        return
    headroom = {}
    uncertain = False
    for rank, upper_j in exchange.endpoint_energy_upper_bound_j.items():
        lowest = static[rank] + exchange.endpoint_energy_lower_bound_j.get(rank, 0.0) / seconds
        highest = static[rank] + upper_j / seconds
        headroom[rank] = max(0.0, cap - lowest)
        if lowest > cap:
            failures.add(f"{context}: rank {rank} exceeds the {cap:g} W package power limit at the lowest endpoint load")
        uncertain |= highest > cap
    if uncertain and _forced_overload(
            {pair: joules / seconds for pair, joules in exchange.undivided_rank_energy_j.items()}, headroom):
        failures.add(f"{context}: no endpoint energy split can share the link power within the {cap:g} W package power limit")

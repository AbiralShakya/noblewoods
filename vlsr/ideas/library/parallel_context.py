"""Context parallelism: seven ways to give each chip the keys it needs, each written as a schedule that a reader can check line by line.

Every function takes the attention layer and the cluster and returns a ``Schedule``; ``Schedule.backward()`` is its backward pass. ``n`` tokens live on each chip, in order."""
from __future__ import annotations

from typing import List

from vlsr.ideas.schedule import Attend, Attention, Cluster, Phase, Schedule, Send, Tokens


def _shards(layer: Attention, chips: int) -> List[range]:
    if layer.tokens % chips:
        raise ValueError(f"{layer.tokens} tokens do not divide over {chips} chips")
    n = layer.tokens // chips
    return [range(r * n, (r + 1) * n) for r in range(chips)]


def _needed(layer: Attention, own: List[range], r: int) -> List[tuple]:
    """(owner, tokens) of the earlier keys that rank ``r``'s first query sees, cut at the shards."""
    first, n = max(0, own[r].start - layer.reach), len(own[r])
    return [(a, range(max(first, own[a].start), own[a].stop)) for a in range(first // n, r)]


def _one_call(layer: Attention, own: List[range]) -> List[Attend]:
    """Each rank attends once, to the keys it fetched and its own."""
    return [Attend(r, own[r], range(max(0, own[r].start - layer.reach), own[r].stop)) for r in range(len(own))]


def point_to_point(layer: Attention, machine: Cluster) -> Schedule:
    """Every rank fetches the keys its window covers straight from the ranks that own them."""
    own = _shards(layer, machine.chips)
    fetch = [Send(a, r, "kv", tokens) for r in range(len(own)) for a, tokens in _needed(layer, own, r)]
    return Schedule("point-to-point", layer, own, [Phase("fetch", fetch), Phase("attend", work=_one_call(layer, own))])


def all_gather(layer: Attention, machine: Cluster) -> Schedule:
    """Every rank receives the keys of the whole sequence: each shard crosses to every node once, on its own rail, and the node passes it round while it arrives."""
    own, k = _shards(layer, machine.chips), machine.per_node
    rails = [Send(a, m * k + machine.rail(a), "kv", own[a], over="rail") for a in range(len(own)) for m in range(machine.nodes) if m != machine.node(a)]
    inside = [Send(m * k + machine.rail(a), m * k + p, "kv", own[a]) for a in range(len(own)) for m in range(machine.nodes) for p in range(k) if p != machine.rail(a)]
    return Schedule("all-gather", layer, own, [Phase("gather", [*rails, *inside], stream=True, collective="all_gather"), Phase("attend", work=_one_call(layer, own))])


def ring(layer: Attention, machine: Cluster, striped: bool = False) -> Schedule:
    """Keys move one rank a round, beside the attention to the block a rank already has. ``striped``: rank ``r`` owns tokens r, r + P, r + 2P, ... (arXiv:2311.09431)."""
    P = machine.chips
    own = [range(r, layer.tokens, P) for r in range(P)] if striped else _shards(layer, P)
    # In order and with a window, or causal and in order, a rank stops when no earlier block is left to see.
    rounds = P if striped or layer.window is None else min(P, 1 + -(-layer.reach // len(own[0])))
    wraps = striped                                                                 # the first ranks need the last ones only when tokens are interleaved
    return rotate("striped ring" if striped else "ring", layer, own, rounds, wraps)


def rotate(name: str, layer: Attention, own: List[Tokens], rounds: int, wraps: bool) -> Schedule:
    """In round ``j`` rank ``r`` attends to the keys of rank ``r - j`` and passes them on. ``wraps``: rank 0 needs the last rank's."""
    P = len(own)
    phases = []
    for j in range(rounds):
        work = [Attend(r, own[r], own[(r - j) % P]) for r in range(P) if wraps or r >= j]
        on = [Send(r, (r + 1) % P, "kv", own[(r - j) % P]) for r in range(P) if (wraps or (r >= j and r + 1 < P))] if j + 1 < rounds else []
        phases.append(Phase(f"round {j}", on, work))
    return Schedule(name, layer, own, phases)


def all_to_all(layer: Attention, machine: Cluster) -> Schedule:
    """Trade tokens for heads: each rank attends over the whole sequence in its share of the query heads, then the outputs go home (arXiv:2309.14509). With fewer key-value heads than
    ranks, ranks that share one each get a copy."""
    own, P = _shards(layer, machine.chips), machine.chips
    if layer.heads % P:
        raise ValueError(f"all-to-all: {layer.heads} query heads do not divide over {P} ranks")
    h = layer.heads // P
    part = [range(r * h, (r + 1) * h) for r in range(P)]
    plan = Schedule("all-to-all", layer, own, [])
    pairs = [(a, b) for a in range(P) for b in range(P) if a != b]
    there = [s for a, b in pairs for s in (Send(a, b, "q", own[a], part[b], "nic" if machine.node(a) != machine.node(b) else None),
                                           Send(a, b, "kv", own[a], plan.kv_heads(part[b]), "nic" if machine.node(a) != machine.node(b) else None))]
    home = [Send(b, a, "out", own[a], part[b], "nic" if machine.node(a) != machine.node(b) else None) for a, b in pairs]
    everything = range(layer.tokens)
    plan.phases = [Phase("to heads", there, collective="all_to_all"), Phase("attend", work=[Attend(r, everything, everything, part[r]) for r in range(P)]), Phase("to tokens", home, collective="all_to_all")]
    return plan


def short(layer: Attention, machine: Cluster) -> Schedule:
    """Between nodes, cut what crosses in as many pieces as the node has cards: deal them out over the links, send all pieces at once, each on its rail, and gather them at the reader.
    Transfers inside a node run beside the rails, without the piece the reader was already dealt."""
    own, k = _shards(layer, machine.chips), machine.per_node
    deal, rails, inside, gather = {}, {}, [], []
    needed = [(a, r, tokens) for r in range(len(own)) for a, tokens in _needed(layer, own, r)]
    for a, r, tokens in needed:
        here, there = machine.node(a) * k, machine.node(r) * k
        if here == there:
            continue
        if len(tokens) % k:
            raise ValueError(f"short: {len(tokens)} tokens do not cut into {k} pieces")
        for i in range(k):
            piece = tokens[i * len(tokens) // k:(i + 1) * len(tokens) // k]
            if here + i != a:
                deal[here + i, a, piece] = Send(a, here + i, "kv", piece)
            rails[here + i, there + i, piece] = Send(here + i, there + i, "kv", piece, over="rail")
            if there + i != r:
                gather.append(Send(there + i, r, "kv", piece))
    for a, r, tokens in needed:
        if machine.node(a) == machine.node(r):
            has = [piece for (to, of, piece) in deal if (to, of) == (r, a)]
            inside.append(Send(a, r, "kv", _without(tokens, has)))
    return Schedule("short", layer, own, [Phase("deal", list(deal.values())), Phase("rails", [*rails.values(), *inside]), Phase("gather", gather), Phase("attend", work=_one_call(layer, own))])


def _without(tokens: range, pieces: List[range]):
    """``tokens`` with some pieces cut out."""
    left, at = [], tokens.start
    for p in sorted(pieces, key=lambda p: p.start):
        if p.stop > at and p.start < tokens.stop:
            left += [range(at, p.start)] if p.start > at else []
            at = p.stop
    left += [range(at, tokens.stop)] if at < tokens.stop else []
    return left[0] if len(left) == 1 else tuple(left)


def long(layer: Attention, machine: Cluster) -> Schedule:
    """Each shard goes once to every later node that reads it, on its own rail. The node's readers then take it over the links."""
    own, k = _shards(layer, machine.chips), machine.per_node
    rails, inside = {}, []
    for r in range(len(own)):
        for a, _ in _needed(layer, own, r):
            holder = machine.node(r) * k + machine.rail(a)
            if holder != a:
                rails[a, holder] = Send(a, holder, "kv", own[a], over="rail")
            if holder != r:
                inside.append(Send(holder, r, "kv", own[a]))
    return Schedule("long", layer, own, [Phase("rails", list(rails.values())), Phase("inside", inside), Phase("attend", work=_one_call(layer, own))])


METHODS = {"ring": ring, "all-gather": all_gather, "all-to-all": all_to_all, "point-to-point": point_to_point, "short": short, "long": long}

"""Heads inside a node, window between nodes: named as future work by learningmachine.ai/blog/cross-node-context-parallelism (22 December 2026) and, as far as we found, not measured by anyone.

The recipe is "Write your own schedule" in docs/results/ideas_parallel.md: who owns which tokens, three phases of sends, one of work. ``check`` finds what is missing or sent twice."""
from vlsr.ideas.schedule import Attend, Attention, Cluster, Phase, Schedule, Send


def heads_in_node(layer: Attention, machine: Cluster) -> Schedule:
    k, chips = machine.per_node, machine.chips
    if layer.kv_heads % k:
        raise ValueError(f"heads in node: {layer.kv_heads} key-value heads do not divide over the {k} chips of a node")
    n, q, kv = layer.tokens // chips, layer.heads // k, layer.kv_heads // k
    own = [range(r * n, (r + 1) * n) for r in range(chips)]
    node = [range(m * k * n, (m + 1) * k * n) for m in range(machine.nodes)]
    heads, kv_heads = [range(p * q, (p + 1) * q) for p in range(k)], [range(p * kv, (p + 1) * kv) for p in range(k)]
    inside = [(m * k + a, m * k + b, b) for m in range(machine.nodes) for a in range(k) for b in range(k) if a != b]
    to_heads = [s for a, b, p in inside for s in (Send(a, b, "q", own[a], heads[p]), Send(a, b, "kv", own[a], kv_heads[p]))]
    rails, work = [], []
    for m in range(machine.nodes):
        first = max(0, node[m].start - layer.reach)
        for p in range(k):
            for earlier in range(m):
                need = range(max(first, node[earlier].start), node[earlier].stop)
                if len(need):
                    rails.append(Send(earlier * k + p, m * k + p, "kv", need, kv_heads[p], over="rail"))
            work.append(Attend(m * k + p, node[m], range(first, node[m].stop), heads[p]))
    to_tokens = [Send(b, a, "out", own[a], heads[p]) for a, b, p in inside]
    return Schedule("heads in node", layer, own, [Phase("to heads", to_heads), Phase("rails", rails), Phase("attend", work=work), Phase("to tokens", to_tokens)])

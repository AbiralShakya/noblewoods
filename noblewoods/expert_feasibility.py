"""Admissible local mapper shapes and exchange power for sampled expert routing."""

from collections import Counter
from itertools import combinations, islice

from noblewoods.ir import Parallelism

# Limit mapper work independently of the number of Monte Carlo draws.
_LOCAL_SHAPE_LIMIT = 512


def assignments(groups, ep, parts, expert_tp=Parallelism().tp, layout=None):
    """Preserve source ownership in the message matrix, and integer rows in each expert."""
    matrix = Counter()
    group_size = ep * expert_tp
    rows = [[0] * parts for _ in range(len(groups) * group_size)]
    slots = None if layout is None else {expert: (lane, i) for lane, owned in enumerate(layout)
                                         for i, expert in enumerate(owned)}
    for group, tokens in enumerate(groups):
        start = group * group_size
        stride = len(tokens) // group_size
        for i, subset in enumerate(tokens):
            source = start + i // stride
            for expert in subset:
                owner, slot = divmod(expert, parts) if slots is None else slots[expert]
                for shard in range(expert_tp):
                    destination = start + owner * expert_tp + shard
                    matrix[source, destination] += 1
                    rows[destination][slot] += 1
    return matrix, tuple(tuple(n) for n in rows)


def _token_projections(law, owned):
    if law.subsets:
        subsets = (tuple(e for e in subset if e in owned) for subset, _ in law.subsets)
    else:
        support = law.support
        inside = sorted(support.intersection(owned))
        outside = len(support) - len(inside)
        subsets = (choice for k in range(max(0, law.top_k - outside), min(law.top_k, len(inside)) + 1)
                   for choice in combinations(inside, k))
    if not law.subsets:
        # These combinations are already distinct.
        subsets = islice(subsets, _LOCAL_SHAPE_LIMIT + 1)
    return {tuple(int(e in subset) for e in owned) for subset in subsets}


def _iid_shapes(site, ep, lane):
    parts = site.experts_per_rank
    projections = _token_projections(site.law, site.owned_experts(lane))
    tokens = ep * site.expert_tp * site.source_tokens
    if len(projections) == 1:
        rows, = projections
        return {(tuple(n * tokens for n in rows), sum(rows) * site.source_tokens)}
    if len(projections) > _LOCAL_SHAPE_LIMIT:
        return None
    shapes = {((0,) * parts, 0)}
    for token in range(tokens):
        owned = token < site.source_tokens
        updated = set()
        for rows, diagonal in shapes:
            for draw in projections:
                updated.add((tuple(a + b for a, b in zip(rows, draw)),
                             diagonal + sum(draw) if owned else diagonal))
                # Appending any fixed valid suffix preserves distinct states.
                if len(updated) > _LOCAL_SHAPE_LIMIT:
                    return None
        shapes = updated
    return shapes


def local_shapes(site, ep):
    """Project the legal group population onto each lane's rows and diagonal bytes.

    Local mapper inputs have no dependency on other groups or the remote source
    of an expert row. For IID tokens all shards of one lane have the same support.
    """
    if not site.law.joint_tokens:
        return [_iid_shapes(site, ep, lane) for lane in range(ep)]
    shapes = [set() for _ in range(ep)]
    for tokens, _ in site.law.joint_tokens:
        matrix, rows = assignments((tokens,), ep, site.experts_per_rank, site.expert_tp, site.layout)
        for rank, expert_rows in enumerate(rows):
            shapes[rank // site.expert_tp].add((expert_rows, matrix[rank, rank]))
    return shapes


def reachable_pairs(site, ep, replicas):
    """Produce the source/destination support for the entire installed exchange."""
    group_size = ep * site.expert_tp
    if site.law.joint_tokens:
        pairs = set()
        for tokens, _ in site.law.joint_tokens:
            matrix, _ = assignments((tokens,), ep, site.experts_per_rank, site.expert_tp, site.layout)
            pairs.update(matrix)
    else:
        lanes = {lane for lane in range(ep) if site.law.support.intersection(site.owned_experts(lane))}
        pairs = {(src, lane * site.expert_tp + shard) for src in range(group_size)
                 for lane in lanes for shard in range(site.expert_tp)}
    return [(group * group_size + src, group * group_size + dst)
            for group in range(replicas) for src, dst in sorted(pairs) if src != dst]

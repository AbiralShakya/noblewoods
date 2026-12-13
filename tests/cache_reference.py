"""Independent line-by-line LRU replay of an ordered cache program.

The test replay expands every loop of a small program into explicit line
addresses and runs exact write-back, write-allocate LRU per set. It uses
the counter's public contract: per-reference requests, compulsory misses and
other misses, with warm-up references excluded from the result.
"""
from collections import Counter, OrderedDict, defaultdict

from noblewoods.cache_stream import Demand, Repeat


def expand(program, line_bytes):
    """Yield (node, line number) in issue order for each scan's touched lines."""
    def visit(nodes, indices):
        for node in nodes:
            if isinstance(node, Repeat):
                for index in range(node.count):
                    yield from visit(node.body, (*indices, index))
                continue
            units = 8 if node.bits else 1
            start = node.start.constant + sum(c * i for c, i in zip(node.start.coefficients, indices))
            first, last = start // (line_bytes * units), (start + node.nbytes - 1) // (line_bytes * units)
            for line in range(first, last + 1):
                yield node, line
    return visit(program, ())


def replay(program, extents, *, capacity, line_bytes, sets=1, warmup=(), allocation_bases=None,
           allocation_gap_lines=0, events=None):
    """Return Demand rows in first-appearance order of each emitted scan."""
    bases, address = {}, 0
    for name, size in extents.items():
        bases[name] = address if allocation_bases is None else allocation_bases[name]
        address = max(address, bases[name] + -(-size // line_bytes) * line_bytes
                      + allocation_gap_lines * line_bytes)
    ways = capacity // sets // line_bytes
    state = defaultdict(OrderedDict)
    seen = set()
    rows = OrderedDict()
    for warm, nodes in ((True, warmup), (False, program)):
        for node, line in expand(nodes, line_bytes):
            physical = bases[node.tensor] // line_bytes + line
            lru = state[physical % sets]
            counts = rows.setdefault(id(node), (node, Counter()))[1] if not warm else Counter()
            counts["requests"] += 1
            hit = physical in lru
            if hit:
                lru.move_to_end(physical)
                lru[physical] |= node.write
            else:
                counts["compulsory" if physical not in seen else "capacity"] += 1
                if len(lru) == ways:
                    victim, dirty = lru.popitem(last=False)
                    if events is not None and dirty and not warm:
                        events.append(("evict", victim))
                lru[physical] = node.write
            seen.add(physical)
    if events is not None:
        events.extend(("drain", line) for lru in state.values() for line, dirty in lru.items() if dirty)
    result = []
    for node, counts in rows.values():
        repeats = counts["requests"]
        result.append(Demand(node.tensor, node.write, repeats, counts["compulsory"], counts["capacity"],
                             node.useful_bytes * _trips(program, node)))
    return tuple(result)


def _trips(program, target, repetitions=1):
    total = 0
    for node in program:
        if isinstance(node, Repeat):
            total += _trips(node.body, target, repetitions * node.count)
        elif node is target:
            total += repetitions
    return total


def byte_reads(program, tensor, *, write=False):
    """Count how many times each byte of one tensor is requested by its scans."""
    counts = Counter()

    def visit(nodes, indices):
        for node in nodes:
            if isinstance(node, Repeat):
                for index in range(node.count):
                    visit(node.body, (*indices, index))
            elif node.tensor == tensor and node.write == write and not node.bits:
                start = node.start.constant + sum(c * i for c, i in zip(node.start.coefficients, indices))
                counts.update(range(start, start + node.nbytes))
    visit(program, ())
    return counts



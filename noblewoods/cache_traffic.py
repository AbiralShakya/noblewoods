"""Translate eligible affine requests into array and backing-memory service."""
from collections import ChainMap, Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from math import ceil, gcd, isfinite

from noblewoods.cache_stream import (QUERY_BUDGET_SECONDS, QUERY_LAUNCH_SECONDS, QUERY_SECONDS_PER_REFERENCE_PAIR, Affine,
                                     AffineAnalysisBudgetExhausted, AffineAnalysisTimeout, AffineCounterError,
                                     AnalysisBudget, Repeat, Scan, _check_budget, _engine, affine_line_demand,
                                     analysis_budget, count_affine, rename_program)
from noblewoods.cache_tier import geometry
from noblewoods.dram_timing import logical_access_bytes, memory_access_directions
from noblewoods.mappers.base import LevelTraffic, level_bandwidth


# Projected HayStack seconds (cache_stream.projected_query_seconds) per call, not elapsed time.
MAPPING_ANALYSIS_SECONDS = 10.0
SELECTED_ANALYSIS_SECONDS = 20.0
QUERY_OVER_BUDGET = "HayStack query projected over the per-query analysis budget"
BUDGET_EXHAUSTED = "whole-call projected analysis budget exhausted"
OTHER_HISTORY = {"full": "capacity", "capacity": "full"}
# Window query outcomes of one evaluation, shared by its repricing trials and sizing passes.
window_outcomes = ContextVar("cache_window_outcomes", default=None)


def _frozen(value):
    """A hashable value equal to ``value``'s contents: containers by their frozen items, records by their fields."""
    if isinstance(value, (set, frozenset, type({}.keys()))):
        return frozenset(_frozen(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _frozen(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(item) for item in value)
    if hasattr(value, "__dataclass_fields__"):
        return (type(value).__name__, tuple(_frozen(getattr(value, f.name)) for f in fields(value)))
    return value


@contextmanager
def window_outcome_scope():
    """Query each cache window once per evaluation. A window's outcome, a refusal or timeout included, depends
    on its program, address space, history, cache geometry and the call's analysis budget, not on temperature
    or clock, so repricing trials and sizing passes of the same evaluation reuse it with its budget charge."""
    if window_outcomes.get() is not None:
        yield
        return
    token = window_outcomes.set({})
    try:
        yield
    finally:
        window_outcomes.reset(token)


@dataclass
class CacheTraffic:
    read_requests: int = field(default_factory=int)
    write_requests: int = field(default_factory=int)
    cold_misses: int = field(default_factory=int)
    capacity_misses: int = field(default_factory=int)
    replacement_misses: int = field(default_factory=int)
    fill_reads: int = field(default_factory=int)
    fill_for_store: int = field(default_factory=int)
    writebacks: int = field(default_factory=int)
    writebacks_lower_bound: int = field(default_factory=int)
    dirty_evictions_lower_bound: int = field(default_factory=int)
    dirty_evictions_upper_bound: int = field(default_factory=int)
    terminal_dirty_lower_bound: int = field(default_factory=int)
    terminal_dirty_upper_bound: int = field(default_factory=int)
    covered_read_bytes: int = field(default_factory=int)
    covered_write_bytes: int = field(default_factory=int)
    bounded_read_bytes: int = field(default_factory=int)
    bounded_write_bytes: int = field(default_factory=int)
    bounded_read_requests: int = field(default_factory=int)
    bounded_write_requests: int = field(default_factory=int)
    bounded_fill_lower: int = field(default_factory=int)
    bounded_backing_bytes_lower: float = field(default_factory=float)
    bounded_backing_bytes_upper: float = field(default_factory=float)
    array_read_bytes: int = field(default_factory=int)
    array_write_bytes: int = field(default_factory=int)
    uncovered_read_bytes: float = field(default_factory=float)
    uncovered_write_bytes: float = field(default_factory=float)
    bypass_backing_bytes: float = field(default_factory=float)
    cache_backing_bytes: float = field(default_factory=float)
    bypass_backing_read_bytes: float = field(default_factory=float)
    bypass_backing_write_bytes: float = field(default_factory=float)
    cache_backing_read_bytes: float = field(default_factory=float)
    cache_backing_write_bytes: float = field(default_factory=float)

    def add(self, other, *, scale=1):
        for field in fields(self):
            name = field.name
            setattr(self, name, getattr(self, name) + scale * getattr(other, name))

    def report(self):
        reads = self.read_requests
        writes = self.write_requests
        return {**vars(self), "read_hits": reads - self.fill_reads, "write_hits": writes - self.fill_for_store,
                "read_hit_rate": (reads - self.fill_reads) / reads if reads else None,
                "write_hit_rate": (writes - self.fill_for_store) / writes if writes else None,
                "signed_index_miss_delta": (None if self.bounded_read_requests or self.bounded_write_requests
                                            else self.replacement_misses - self.capacity_misses),
                "traffic_saved_bytes": self.bypass_backing_bytes - self.cache_backing_bytes}


def _program_bytes(nodes, repetitions=1, result=None):
    if result is None:
        result = defaultdict(int)
    for node in nodes:
        if isinstance(node, Repeat):
            _program_bytes(node.body, repetitions * node.count, result)
        else:
            result[node.tensor, node.write] += node.useful_bytes * repetitions
    return result


def declared_scans(op, traffic):
    """Use an ordered one-pass scan only when the mapped extent is complete."""
    if op.kind in ("gather", "collective"):
        return ()
    scans = []
    for access in op.accesses:
        tensor = access.tensor
        item = traffic.get(tensor.name)
        if item is None or item.staged or item.random or not float(tensor.bytes).is_integer():
            continue
        extent = int(tensor.bytes)
        if extent <= 0:
            continue
        if item.read_bytes == extent == access.read_bytes:
            scans.append(Scan(tensor.name, Affine(0), extent))
        if item.write_bytes == extent == access.write_bytes:
            scans.append(Scan(tensor.name, Affine(0), extent, write=True))
    return tuple(scans)


def _declared_spans(op):
    return tuple(Repeat(span.count, (Scan(span.tensor, Affine(span.offset_bytes, (span.stride_bytes,)),
                                          span.size_bytes, write=span.direction == "write"),))
                 for span in op.ordered_spans)


def _project(nodes, names, *, writes_only=False):
    projected = []
    for node in nodes:
        if isinstance(node, Repeat):
            body = _project(node.body, names, writes_only=writes_only)
            if body:
                projected.append(Repeat(node.count, body))
        elif node.tensor in names and (node.write or not writes_only):
            projected.append(node)
    return tuple(projected)


def _port_bytes(level, traffic):
    (_, wire), = memory_access_directions(level, (traffic,))
    return wire


def _ordered_dram_bypass(op, name, backing, traffic, bases):
    """Round independently issued declared spans at their actual burst offsets."""
    burst = backing.dram_timing["organization"]["burst_bytes"]
    requests = defaultdict(Counter)
    for span in op.ordered_spans:
        if span.tensor != name:
            continue
        period = burst // gcd(burst, span.stride_bytes)
        cycles, tail = divmod(span.count, period)
        for base in bases:
            for index in range(min(span.count, period)):
                copies = (cycles + (index < tail)) / len(bases)
                residue = (base + span.offset_bytes + index * span.stride_bytes) % burst
                if residue and span.size_bytes > burst - residue:
                    first = burst - residue
                    requests[first][span.direction] += copies
                    requests[span.size_bytes - first][span.direction] += copies
                else:
                    requests[span.size_bytes][span.direction] += copies
    useful = logical_access_bytes(backing, traffic)
    return LevelTraffic(useful.read_bytes, useful.write_bytes,
                        independent_lines=tuple((size, counts["read"], counts["write"])
                                                for size, counts in sorted(requests.items())))


@dataclass
class CacheWindow:
    """Allocation address space and clean residency of one ordered rank program."""
    history: dict = field(default_factory=dict)
    allocations: dict = field(default_factory=dict)
    next_address: dict = field(default_factory=dict)
    next_displacement_address: dict = field(default_factory=dict)

    def fork(self):
        """Price a speculative kernel without advancing the selected address space."""
        return CacheWindow(history=self.history.copy(),
                           allocations={tier: ChainMap({}, locations) for tier, locations in self.allocations.items()},
                           next_address=self.next_address.copy(),
                           next_displacement_address=self.next_displacement_address.copy())


@dataclass(frozen=True)
class CacheHistory:
    program: tuple = ()
    names: frozenset = frozenset()
    truncated: bool = False
    opaque: bool = False

    def append(self, program, names):
        # Repeating the same suffix leaves first-touch membership and each
        # set's LRU order unchanged. Every operation's demand is still priced.
        if self.program[-len(program):] == program:
            return self
        return replace(self, program=self.program + program, names=self.names | names)

    def warmup_for(self, names):
        """Keep the history that can affect the current query's LRU counts."""
        if self.names.isdisjoint(names):
            return (), frozenset()

        def tensors(nodes):
            for node in nodes:
                _check_budget()
                if isinstance(node, Repeat):
                    yield from tensors(node.body)
                else:
                    yield node.tensor

        # A line's first touch or reuse distance depends on prior references
        # to that line and on distinct intervening lines. Before the first
        # reference to any queried allocation, neither can be changed.
        for index, node in enumerate(self.program):
            if not names.isdisjoint(tensors((node,))):
                if not index:
                    return self.program, self.names
                warmup = self.program[index:]
                return warmup, frozenset(tensors(warmup))
        return (), frozenset()


def _bounded_estimate(program, extents, line, prior, capacity_lines):
    """Price the upper traffic endpoint, retaining a proved lower sensitivity endpoint."""
    estimates = defaultdict(CacheTraffic)
    distinct_touched, distinct_written = defaultdict(int), defaultdict(int)
    for scan, requests, distinct, size in affine_line_demand(program, extents, line):
        name = scan.tensor
        counts = estimates[name]
        distinct_touched[name] = max(distinct_touched[name], distinct)
        if scan.write:
            counts.write_requests += requests
            counts.covered_write_bytes += size
            distinct_written[name] = max(distinct_written[name], distinct)
        else:
            counts.read_requests += requests
            counts.covered_read_bytes += size
    for name, counts in estimates.items():
        counts.bounded_read_requests = counts.fill_reads = counts.read_requests
        counts.bounded_write_requests = counts.fill_for_store = counts.writebacks = counts.write_requests
        counts.bounded_read_bytes = counts.covered_read_bytes
        counts.bounded_write_bytes = counts.covered_write_bytes
        if not (prior.truncated or prior.opaque or name in prior.names):
            counts.bounded_fill_lower = distinct_touched[name]
        counts.writebacks_lower_bound = distinct_written[name]
        counts.terminal_dirty_upper_bound = min(counts.write_requests, capacity_lines)
        counts.dirty_evictions_lower_bound = max(0, counts.writebacks_lower_bound - capacity_lines)
        counts.dirty_evictions_upper_bound = counts.write_requests
    return estimates


class CacheAccounting:
    def __init__(self, hw, tensors, *, window=None, namespace=None, shared_allocations=None, ranks=1, plan=None):
        levels = {level.name: level for level in hw.memory}
        self.hw = hw
        self.tiers = {}
        self.tensors = tensors
        window = CacheWindow() if window is None else window
        shared_allocations = shared_allocations or {}
        self.history = window.history
        self.allocations = window.allocations
        self.window = window
        self.producers = {}
        self.aliases = {name: shared_allocations[name][0] if name in shared_allocations else
                        f"{namespace}/{name}" if namespace is not None else name for name in tensors}
        self.has_aliases = any(name != physical for name, physical in self.aliases.items())
        if len(set(self.aliases.values())) != len(self.aliases):
            raise ValueError("cache address space requires one descriptor per shared physical allocation")
        self.warm_tensors = set()
        self.totals = defaultdict(lambda: defaultdict(CacheTraffic))
        self.terminal_tag_sets = defaultdict(int)
        self.timed_out = defaultdict(int)
        self.candidate_timeouts = defaultdict(int)
        self.analysis_reasons = defaultdict(lambda: defaultdict(int))
        self.bounded_reasons = defaultdict(Counter)
        self.affine_windows = defaultdict(Counter)
        self.opaque_history_windows = Counter()
        self.truncated_history_windows = Counter()
        self.analysis_seconds = {True: SELECTED_ANALYSIS_SECONDS, False: MAPPING_ANALYSIS_SECONDS}
        # Distinct queries already charged in this call; a repeat reuses its counts at no charge.
        self.charged_queries = set()
        self.sequence = 0
        self.capture_windows = self.comparison_windows = None
        self.fixed_pricing_comparison = bool(plan and plan.cache_comparison and plan.pricing_only)
        if plan is not None:
            if not plan.replaying:
                self.capture_windows = plan.plan.decisions.setdefault("cache policy windows", {})
            elif plan.cache_comparison or plan.range_metrics:
                self.comparison_windows = plan.plan.decisions.get("cache policy windows", {})
            if plan.cache_windows is not None:
                self.capture_windows = plan.cache_windows
        for cache in hw.memory:
            if cache.kind != "cache":
                continue
            config = geometry(cache.cache, cache.capacity_bytes, f"hardware.memory.{cache.name}.cache")
            self.tiers[cache.name] = cache, levels[config.next_tier], config
            installed = hw.meta["chips_per_package"] if cache.scope == "per_package" else 1
            if ranks > installed and ranks % installed:
                raise ValueError(f"hardware.memory.{cache.name}.scope: shared package service needs equal active rank groups")
            copies = min(ranks, installed)
            # Each compiled rank owns its own tensor allocations. Merge their
            # requests at the cache by operation and then by rank issue order.
            self.producers[cache.name] = tuple({
                name: physical if copies == 1 else f"{rank}/{physical}" for name, physical in self.aliases.items()
            } for rank in range(copies))
            extent_and_base = self.allocations.setdefault(cache.name, {})
            address = window.next_address.get(cache.name, 0)
            for name, tensor in tensors.items():
                if isfinite(tensor.bytes) and tensor.bytes > 0:
                    extent = ceil(shared_allocations.get(name, (None, tensor.bytes))[1])
                    for producer in self.producers[cache.name]:
                        physical = producer[name]
                        prior = self.history.get(cache.name)
                        if prior and physical in prior.names:
                            self.warm_tensors.add(name)
                        if physical in extent_and_base:
                            if extent > extent_and_base[physical][0]:
                                raise ValueError(f"cache allocation {physical!r} exceeds its reserved shared extent")
                        else:
                            extent_and_base[physical] = (extent, address)
                            address += (-(-extent // config.line_bytes) + config.allocation_gap_lines) * config.line_bytes
            window.next_address[cache.name] = address

    def _estimate(self, cache, config, program, prior, proven, allocations):
        line = config.line_bytes
        installed = int(cache.capacity_bytes)
        sets = config.sets(installed)
        warmup, warm_names = prior.warmup_for(proven)
        names = proven | warm_names
        extents = {name: allocations[name][0] for name in sorted(names, key=lambda key: allocations[key][1])}
        options = {"warmup": warmup} if warmup else {}
        reference = count_affine(program, extents, capacity=installed, line_bytes=line, **options)
        if not reference:
            return {}
        measured = reference
        if sets > 1:
            if config.indexing == "unknown":
                # A reuse seeing fewer distinct lines than the way count hits
                # under every fixed index: no set can see more competitors
                # than the entire stream. This is an upper bound on misses.
                measured = count_affine(program, extents, capacity=config.ways * line, line_bytes=line, **options)
            else:
                bases = {name: allocations[name][1] for name in extents}
                measured = count_affine(program, extents, capacity=installed, line_bytes=line, sets=sets,
                                        allocation_bases=bases, **options)
        estimates = defaultdict(CacheTraffic)
        unique_writes = defaultdict(int)
        for row in reference:
            estimates[row.tensor].capacity_misses += row.capacity
            if row.write:
                unique_writes[row.tensor] += row.compulsory
        for row in measured:
            counts = estimates[row.tensor]
            fills = row.compulsory + row.capacity
            counts.cold_misses += row.compulsory
            counts.replacement_misses += row.capacity
            if row.write:
                counts.write_requests += row.requests
                counts.fill_for_store += fills
                counts.covered_write_bytes += row.useful_bytes
            else:
                counts.read_requests += row.requests
                counts.fill_reads += fills
                counts.covered_read_bytes += row.useful_bytes
        repeated_or_warm_stores = {name for name, counts in estimates.items()
                                  if counts.write_requests > unique_writes[name]}
        if repeated_or_warm_stores:
            stores = _project(program, repeated_or_warm_stores, writes_only=True)
            for name in repeated_or_warm_stores:
                unique_writes[name] = 0
            for row in count_affine(stores, extents, capacity=line, line_bytes=line):
                unique_writes[row.tensor] += row.compulsory
        capacity_lines = installed // line
        fills = sum(counts.fill_reads + counts.fill_for_store for counts in estimates.values())
        eviction_limit = fills if warmup or sets > 1 else max(0, fills - capacity_lines)
        for name, counts in estimates.items():
            distinct = unique_writes[name]
            counts.writebacks_lower_bound = distinct
            # One first dirty residency per written line, plus at most
            # one further dirty residency after each noncompulsory fill.
            counts.writebacks = min(counts.write_requests, distinct + counts.replacement_misses)
            counts.terminal_dirty_lower_bound = max(0, distinct - eviction_limit)
            counts.terminal_dirty_upper_bound = min(distinct, capacity_lines)
            counts.dirty_evictions_lower_bound = max(0, distinct - counts.terminal_dirty_upper_bound)
            counts.dirty_evictions_upper_bound = min(eviction_limit, counts.writebacks - counts.terminal_dirty_lower_bound)
        return estimates

    def apply(self, op, accesses, program=(), *, record, run_affine=True, trial_window=None):
        """Return the same ledger for candidate ranking and selected mappings."""
        if not self.tiers:
            return accesses, {}
        if record:
            self.sequence += 1
        result = dict(accesses)
        control = {}
        explicit = op is not None and bool(op.ordered_spans)
        if explicit:
            program = _declared_spans(op)
        window = self.window if trial_window is None else trial_window
        update_history = record or trial_window is not None
        for tier, (cache, backing, config) in self.tiers.items():
            original = accesses.get(backing.name, {})
            if not any(item.bytes and not item.staged for item in original.values()):
                continue
            line = config.line_bytes
            allocations = window.allocations[tier]
            fallback = not program
            if fallback:
                candidate = declared_scans(op, original) if op is not None else ()
            else:
                candidate = _project(program, original)
            sizes = _program_bytes(candidate)
            proven = set()
            for name, item in original.items():
                if not any(p.get(name) in allocations for p in self.producers[tier]) or item.staged or (
                    item.random and not explicit
                ):
                    continue
                useful = logical_access_bytes(backing, item) if explicit else item
                if (sizes[name, False], sizes[name, True]) == (useful.read_bytes, useful.write_bytes):
                    proven.add(name)
            candidate = _project(candidate, proven)
            estimates = {}
            reason = "opaque or unsupported address order"
            prior = window.history.get(tier, CacheHistory())
            if (candidate and run_affine
                    and all(not item.bytes or item.staged or name in proven for name, item in original.items())):
                if record:
                    self.affine_windows[tier]["eligible"] += 1
                producers = self.producers[tier]
                physical = {producer[name]: name for producer in producers for name in proven}
                if self.has_aliases or len(producers) > 1:
                    program_by_address = tuple(node for producer in producers
                                               for node in rename_program(candidate, producer))
                else:
                    program_by_address = candidate
                # Match the actual input stream, its physical address space,
                # and the history that reached this operation.
                key = (tier, self.sequence, cache.capacity_bytes, config.line_bytes,
                       config.ways, config.allocation_gap_lines, config.history_retention)
                provenance = None
                if record and (self.capture_windows is not None or self.comparison_windows is not None):
                    provenance = (prior, program_by_address,
                                  tuple((name, allocations[name]) for name in sorted(prior.names | physical.keys())))
                if record and self.comparison_windows is not None:
                    nominal = self.comparison_windows.get(key)
                else:
                    nominal = None
                if nominal and nominal[4] == provenance and (
                        nominal[0] == config.indexing or nominal[2] != "symbolic"):
                    _, estimated, method, reason, _ = nominal
                else:
                    estimated, method, reason = self._estimate_window(tier, cache, config, program_by_address,
                                                                      prior, physical, record, allocations)
                    if (self.fixed_pricing_comparison and nominal and nominal[4] == provenance
                            and nominal[0] != config.indexing and nominal[2] == "symbolic" and method != "symbolic"):
                        from noblewoods.fixed_plan import ReplayUnavailable

                        raise ReplayUnavailable(f"the alternate index could not resolve cache window {self.sequence} ({reason})")
                    if record and self.comparison_windows is not None and nominal is None:
                        other_key = (*key[:-1], OTHER_HISTORY[config.history_retention])
                        other = self.comparison_windows.get(other_key)
                        if other is not None and other[2] != method:
                            from noblewoods.fixed_plan import ReplayUnavailable

                            raise ReplayUnavailable("the alternate history policy resolves different operation windows")
                if record:
                    if self.capture_windows is not None:
                        self.capture_windows[key] = config.indexing, estimated, method, reason, provenance
                    if estimated:
                        self.affine_windows[tier][method] += 1
                        self.opaque_history_windows[tier] += prior.opaque
                        self.truncated_history_windows[tier] += prior.truncated
                    if method == "bounded":
                        self.bounded_reasons[tier][reason] += 1
                estimates = defaultdict(CacheTraffic)
                factor = 1 / len(producers) if len(producers) > 1 else 1
                for name, counts in estimated.items():
                    estimates[physical[name]].add(counts, scale=factor)
            if record and not estimates:
                self.analysis_reasons[tier][reason] += 1
            if update_history:
                if estimates:
                    if config.history_retention == "full":
                        updated = prior.append(program_by_address, physical.keys())
                    else:
                        updated = replace(prior, program=prior.program + program_by_address,
                                          names=prior.names | physical.keys())
                else:
                    program_after, names_after = self._opaque_disturbance(
                        tier, config, op, original, (prior.program, prior.names), window=window
                    ) if prior.program else ((), frozenset())
                    updated = replace(prior, program=program_after, names=names_after, opaque=True)
                if config.history_retention == "capacity" and updated.program:
                    kept, names = self._retain(tier, config, updated.program, window=window)
                    updated = replace(updated, program=kept, names=names,
                                      truncated=updated.truncated or len(kept) < len(updated.program))
                window.history[tier] = updated

            downstream = {}
            array = {}
            lookups = 0
            captures = 0
            writebacks = 0
            for name, before in original.items():
                if before.staged or not before.bytes:
                    downstream[name] = before
                    continue
                counts = estimates.get(name, CacheTraffic())
                direct = before
                if explicit and name in proven and backing.dram_timing:
                    bases = [allocations[producer[name]][1] for producer in self.producers[tier]]
                    direct = _ordered_dram_bypass(op, name, backing, before, bases)
                bypass = _port_bytes(backing, direct)
                counts.bypass_backing_bytes = bypass.bytes
                counts.bypass_backing_read_bytes = bypass.read_bytes
                counts.bypass_backing_write_bytes = bypass.write_bytes
                if counts.read_requests or counts.write_requests:
                    fills = counts.fill_reads + counts.fill_for_store
                    downstream[name] = LevelTraffic(read_bytes=fills * line, write_bytes=counts.writebacks * line,
                                                    independent_lines=((line, fills, counts.writebacks),))
                    counts.array_read_bytes = (counts.read_requests + counts.writebacks) * line
                    counts.array_write_bytes = (counts.write_requests + fills) * line
                    array[name] = LevelTraffic(read_bytes=counts.array_read_bytes,
                                               write_bytes=counts.array_write_bytes)
                    lookups += counts.read_requests + counts.write_requests
                    captures += fills + counts.writebacks
                    writebacks += counts.writebacks
                else:
                    # Opaque traffic follows the same backing route with no
                    # locality credit. Report the uncovered boundary by direction.
                    useful = logical_access_bytes(backing, before)
                    counts.uncovered_read_bytes += useful.read_bytes
                    counts.uncovered_write_bytes += useful.write_bytes
                    downstream[name] = direct
                transmitted = _port_bytes(backing, downstream[name])
                counts.cache_backing_bytes = transmitted.bytes
                counts.cache_backing_read_bytes = transmitted.read_bytes
                counts.cache_backing_write_bytes = transmitted.write_bytes
                if counts.bounded_read_requests or counts.bounded_write_requests:
                    reads = counts.bounded_fill_lower
                    writes = counts.writebacks_lower_bound
                    lower = LevelTraffic(read_bytes=reads * line, write_bytes=writes * line,
                                         independent_lines=((line, reads, writes),))
                    counts.bounded_backing_bytes_lower = _port_bytes(backing, lower).bytes
                    counts.bounded_backing_bytes_upper = transmitted.bytes
                if record:
                    tensor = self.tensors.get(name)
                    self.totals[tier][tensor.cls if tensor is not None else "unresolved"].add(counts)
            result[backing.name] = downstream
            if array:
                result[tier] = array
            circuit = cache.cache_array
            if circuit and lookups:
                banks = config.banks * config.slices if config.port_schedule == "single_bank_bound" else 1
                array_service_adjustment = (banks - 1) * sum(traffic.bytes for traffic in array.values())
                package_multiplier = self.hw.meta["chips_per_package"] if cache.scope == "per_package" else 1
                buffer = circuit.get("line_buffers", {})
                tag_scan_sets = config.sets(cache.capacity_bytes) if writebacks else 0
                if record:
                    self.terminal_tag_sets[tier] += tag_scan_sets
                lookup_visits = lookups + writebacks
                port_service = lookup_visits * circuit["lookup_service_s"] + captures * buffer.get("capture_service_s", 0)
                scan_s = tag_scan_sets * circuit.get("terminal_scan_service_s_per_set", 0)
                scan_pj = tag_scan_sets * circuit.get("terminal_scan_pj_per_set", 0)
                seconds = (port_service * banks * package_multiplier
                           + scan_s * package_multiplier + array_service_adjustment / level_bandwidth(self.hw, cache))
                energy = lookup_visits * circuit["lookup_pj"] + captures * buffer.get("energy_pj_per_capture", 0)
                control[tier] = seconds, energy + scan_pj
        return result, control

    def _retain(self, tier, config, program, *, window=None):
        """Keep the most recent history whose distinct lines already fill the cache.

        The suffix bound sums, per allocation, the largest proved distinct-line
        count of any one of its scans, without expanding loops. Earlier lines
        have been evicted under fully associative LRU. A set-indexed cache may
        still hold them. Truncation also removes evidence of first touches.
        """
        line = config.line_bytes
        capacity = int(self.tiers[tier][0].capacity_bytes) // line
        window = self.window if window is None else window
        extents = {name: extent for name, (extent, _) in window.allocations[tier].items()}
        reach, start = defaultdict(int), 0
        for index in range(len(program) - 1, -1, -1):
            for scan, _, distinct, _ in affine_line_demand((program[index],), extents, line):
                reach[scan.tensor] = max(reach[scan.tensor], distinct)
            if sum(reach.values()) >= capacity:
                start = index
                break
        kept = tuple(program[start:])
        return kept, frozenset(name for name, _ in _program_bytes(kept))

    def _opaque_disturbance(self, tier, config, op, original, prior, *, window=None):
        """Retain state across unaddressed traffic with its worst-case LRU displacement.

        Unaddressed requests reach only lines of their own allocations. Under
        exact LRU, a request to a line not yet resident pushes every other line
        at least as far toward eviction as a request to a resident line does.
        A scan of fresh lines that occupies every set at least as often as the
        actual requests could leaves each retained line at most as recent as
        it really is. One full pass over each touched allocation,
        with the same set residues, is such a scan. A row gather of whole rows
        at row-aligned offsets touches at most the lines of one row span per
        row, and each span meets every set at most ceil(lines / sets) times.
        Bypassed bytes keep their backing charge and the touched allocations
        keep their earlier, now older, retained lines. An access without a
        known allocation discards residency evidence.
        """
        line = config.line_bytes
        sets = config.sets(int(self.tiers[tier][0].capacity_bytes))
        window = self.window if window is None else window
        allocations = window.allocations[tier]
        program, names = list(prior[0]), set(prior[1])
        for name, item in original.items():
            if not item.bytes or item.staged:
                continue
            rows = op.gather_rows if op is not None and op.kind == "gather" else 0
            row_bytes = op.gather_row_bytes if rows else 0
            for producer in self.producers[tier]:
                physical = producer.get(name)
                if physical not in allocations:
                    return (), frozenset()
                extent, base = allocations[physical]
                lines = -(-extent // line)
                residue = base // line % sets
                count = lines
                if (rows and float(rows).is_integer() and float(row_bytes).is_integer() and row_bytes > 0
                        and not item.write_bytes and item.read_bytes <= rows * row_bytes):
                    span = -(-int(row_bytes) // line) + bool(int(row_bytes) % line)
                    if rows * -(-span // sets) * sets < lines:
                        count, residue = int(rows) * -(-span // sets) * sets, 0
                # Reserve separate synthetic offsets. Bounding traffic must
                # not shift the set placement of a later real allocation.
                address = window.next_displacement_address.get(tier, 0) - count * line
                address -= ((address // line - residue) % sets) * line
                dead = f"~{tier}/{address}"
                allocations[dead] = (count * line, address)
                window.next_displacement_address[tier] = address
                program.append(Scan(dead, Affine(0), count * line))
                names.add(dead)
        return tuple(program), frozenset(names)

    def _estimate_window(self, tier, cache, config, program, prior, physical, record, allocations):
        outcomes = window_outcomes.get()
        if outcomes is None:
            return self._query_window(tier, cache, config, program, prior, physical, record, allocations)
        # A warmup allocation can evict a queried line without being queried itself.
        addresses = prior.names | physical.keys()
        window = _frozen((tier, cache.capacity_bytes, config, program, prior, sorted(physical.items()),
                          [(name, allocations[name]) for name in sorted(addresses)], record))
        # Query keys are already immutable. Share one budget snapshot with the recorded charge delta.
        charged_before = frozenset(self.charged_queries)
        key = (window, self.analysis_seconds[record], charged_before, _engine())
        timeouts = self.timed_out if record else self.candidate_timeouts
        if key in outcomes:
            outcome, remaining, charged, timed_out = outcomes[key]
            self.analysis_seconds[record] = remaining
            self.charged_queries |= charged
            timeouts[tier] += timed_out
            return deepcopy(outcome)
        before = timeouts[tier]
        outcome = self._query_window(tier, cache, config, program, prior, physical, record, allocations)
        outcomes[key] = (deepcopy(outcome), self.analysis_seconds[record], self.charged_queries - charged_before,
                         timeouts[tier] - before)
        return outcome

    def _query_window(self, tier, cache, config, program, prior, physical, record, allocations):
        budget = AnalysisBudget(self.analysis_seconds[record], self.charged_queries)
        token = analysis_budget.set(budget)
        try:
            if budget.remaining <= 0:
                reason = BUDGET_EXHAUSTED
            else:
                estimated = self._estimate(cache, config, program, prior, physical.keys(), allocations)
                if estimated:
                    return estimated, "symbolic", None
                return {}, "uncovered", "HayStack executable unavailable"
        except AffineAnalysisBudgetExhausted:
            reason = BUDGET_EXHAUSTED
        except AffineAnalysisTimeout:
            timeouts = self.timed_out if record else self.candidate_timeouts
            timeouts[tier] += 1
            reason = QUERY_OVER_BUDGET
        finally:
            analysis_budget.reset(token)
            self.analysis_seconds[record] = budget.remaining
        if _engine() is None:
            return {}, "uncovered", "HayStack executable unavailable"
        extents = {name: allocations[name][0] for name in physical}
        line = config.line_bytes
        estimated = _bounded_estimate(program, extents, line, prior, int(cache.capacity_bytes) // line)
        return estimated, "bounded", reason

    def report(self):
        result = {}
        for name, (cache, cache_backing, config) in self.tiers.items():
            by_class = self.totals[cache.name]
            covered = any(row.read_requests or row.write_requests for row in by_class.values())
            uncovered = any(row.uncovered_read_bytes or row.uncovered_write_bytes for row in by_class.values())
            hit_rate = None
            if cache.cache_array:
                lookup = cache.cache_array["lookup_service_s"]
                data = config.line_bytes / cache.bandwidth_bytes_per_s
                hit_rate = config.line_bytes / (lookup + data)
            regions = config.banks * config.slices
            result[name] = {
                "next_tier": config.next_tier,
                "backing_location": cache_backing.location,
                "capacity_bytes": cache.capacity_bytes,
                "scope": cache.scope,
                "merged_rank_streams": len(self.producers[name]),
                "line_bytes": config.line_bytes,
                "sets": config.sets(cache.capacity_bytes),
                "ways": config.ways,
                "banks": config.banks,
                "slices": config.slices,
                "installed_data_bytes_per_s": cache.bandwidth_bytes_per_s,
                "lookup_and_data_hit_ceiling_bytes_per_s": hit_rate,
                "single_bank_hit_ceiling_bytes_per_s": hit_rate / regions if hit_rate is not None else None,
                "port_schedule": config.port_schedule,
                "port_schedule_source": "declared" if "port_schedule" in cache.cache else "exploratory default",
                "port_schedule_basis": ("Serialized worst placement at one bank when no per-bank timing is known. "
                                        "Compare balanced service across every bank and slice as the opposite limit."),
                "hit_latency_ns": cache.latency_ns,
                "area_mm2": cache.area_mm2,
                "leakage_w": cache.leakage_w,
                "line_buffers": cache.cache_array.get("line_buffers") if cache.cache_array else None,
                "terminal_tag_sets_scanned": self.terminal_tag_sets[name],
                "analysis_timeouts": self.timed_out[name],
                "candidate_analysis_timeouts": self.candidate_timeouts[name],
                "uncovered_reasons": dict(self.analysis_reasons[name]),
                "affine_windows": dict(self.affine_windows[name]),
                "opaque_history_windows": self.opaque_history_windows[name],
                "truncated_history_windows": self.truncated_history_windows[name],
                "bounded_reasons": dict(self.bounded_reasons[name]),
                **({"bounded_analysis": {
                    "basis": ("Exact line demand from affine residue classes. The charged upper endpoint "
                              "misses on every demand and writes back every store. The lower endpoint retains "
                              "proved distinct-line first touches for cold allocations and mandatory dirty drains. "
                              "Symbolic windows are held fixed in this backing-traffic sensitivity."),
                    "backing_bytes_lower": sum(row.bounded_backing_bytes_lower for row in by_class.values()),
                    "backing_bytes_upper": sum(row.bounded_backing_bytes_upper for row in by_class.values()),
                }} if self.bounded_reasons[name] else {}),
                "analysis_limits_seconds": {"query": QUERY_BUDGET_SECONDS, "all_candidate_queries": MAPPING_ANALYSIS_SECONDS,
                                             "all_selected_queries": SELECTED_ANALYSIS_SECONDS},
                "analysis_limits_basis": (f"Projected HayStack seconds, never elapsed time: {QUERY_LAUNCH_SECONDS:g} s "
                                          f"plus {QUERY_SECONDS_PER_REFERENCE_PAIR:g} s per pair of emitted references, "
                                          "charged before each distinct query in the call."),
                "window": ("shared cache state at call entry; unaddressed traffic displaces retained lines"
                           if self.warm_tensors else
                           "cold at call entry; clean lines carry across ordered operations and unaddressed traffic "
                           "displaces them"),
                "producer_order": ("operation then rank, with disjoint mapped rank allocations and mean traffic per rank"
                                   if cache.scope == "per_package" else "mapped operations and local panel issue order"),
                "writeback_boundary": "each operation materializes dirty data; repeated-store upper bound when needed",
                "indexing": config.indexing,
                "history_retention": config.history_retention,
                "indexing_source": "declared" if "indexing" in cache.cache else "exploratory default",
                "indexing_basis": ("Line address modulo the installed set count, with packed line-aligned allocations "
                                   "unless a gap is declared." if config.indexing == "modulo" else
                                   "Ways-only reuse gives the guaranteed hits under every fixed set assignment."),
                "hit_count_kind": ("lower bound" if config.indexing == "unknown" or self.bounded_reasons[name]
                                   or self.opaque_history_windows[name]
                                   or (config.sets(cache.capacity_bytes) > 1 and (
                                       config.history_retention == "capacity" or self.truncated_history_windows[name]))
                                   else "exact for declared index and address order"),
                "control_assumption": (cache.cache_array or {}).get("control"),
                "allocation_gap_lines": config.allocation_gap_lines,
                "status": "first-order-unvalidated",
                "coverage": ("partial" if uncovered else "modeled") if covered else (
                    "uncovered" if uncovered else "idle"),
                "comparison": "same chosen mapping and backing device with cache bypassed; physical bytes at backing port",
                "limitations": (
                    "HayStack counts ordered LRU demand. Modulo indexing uses packed line-aligned allocations "
                    "with the declared gap. Unknown indexing charges the all-index miss upper bound at ways-only "
                    "capacity; the equal-capacity fully associative count is a sensitivity reference. "
                    "Opaque requests bypass; prefetching and coherence are unresolved."
                ),
                "by_tensor_class": {cls: row.report() for cls, row in by_class.items()},
            }
        return result

    def port_floor(self):
        """Minimum occupied service for the traffic that reached each serial cache."""
        rows = {}
        for name, (cache, _, config) in self.tiers.items():
            counts = self.totals[name].values()
            demand = sum(row.read_requests + row.write_requests for row in counts)
            if not demand:
                continue
            data = demand * config.line_bytes
            circuit = cache.cache_array or {}
            instances = len(self.producers[name])
            seconds = instances * (data / cache.bandwidth_bytes_per_s + demand * circuit.get("lookup_service_s", float()))
            key = f"cache_port:{name}"
            rows[key] = {"resource": f"memory:{name}", "direction": "lookup and data",
                         "required_work": demand, "charged_work": demand, "boundary_credit": float(),
                         "work_unit": "mapped line requests", "ceiling_per_s": demand / seconds,
                         "seconds": seconds, "scope": "Mapped cache port service at installed balance."}
        return rows


def cache_lines(summary):
    def energy(value):
        return f"{value:g} J" if value is not None else "unavailable"

    def scenario_metrics(point):
        return (f"{point['step_seconds']:g} s, {point['backing_bytes']:g} backing B, "
                f"{point['fills']:g} fills, {point['billed_writebacks']:g} billed write-backs "
                f"({point['writebacks_lower_bound']:g} lower bound), "
                f"{energy(point['cache_energy_j'])} cache dynamic, {energy(point['step_energy_j'])} step energy")

    for name, cache in summary.items():
        yield f"  Hardware-managed cache {name} → {cache['next_tier']} ({cache['coverage']}, {cache['window']})"
        yield (f"    Index {cache['indexing']} ({cache['indexing_source']}); {cache['hit_count_kind']}. "
               f"{cache['indexing_basis']}")
        yield f"    History retention {cache['history_retention']}."
        if cache["opaque_history_windows"]:
            yield f"    {cache['opaque_history_windows']} priced windows carry conservative opaque history."
        if cache["truncated_history_windows"]:
            yield f"    {cache['truncated_history_windows']} priced windows carry capacity-truncated history."
        yield f"    Port schedule {cache['port_schedule']} ({cache['port_schedule_source']}). {cache['port_schedule_basis']}"
        hit_rate = cache["lookup_and_data_hit_ceiling_bytes_per_s"]
        if hit_rate is not None:
            data_rate = cache["installed_data_bytes_per_s"]
            yield f"    Rated data port {data_rate:g} B/s, tag plus data hit service ceiling {hit_rate:g} B/s"
            single = cache["single_bank_hit_ceiling_bytes_per_s"]
            if single != hit_rate:
                yield f"    Single-bank hit ceiling {single:g} B/s, service assumption {cache['port_schedule']}"
        for cls, row in cache["by_tensor_class"].items():
            hits = [
                f"{direction} hits {row[f'{direction}_hits']:g}/{row[f'{direction}_requests']:g}"
                for direction in ("read", "write") if row[f"{direction}_requests"]
            ]
            hit_text = ", ".join(hits) if hits else "hit rates unavailable"
            coverage = row["uncovered_read_bytes"] + row["uncovered_write_bytes"]
            fills = row["fill_reads"] + row["fill_for_store"]
            writebacks = f"{row['writebacks']:g} write-backs"
            if row["writebacks_lower_bound"] != row["writebacks"]:
                writebacks += f" charged ({row['writebacks_lower_bound']:g} to {row['writebacks']:g} modeled interval)"
            yield (f"    {cls}: {hit_text}, {fills:g} fills, {writebacks}, "
                   f"{row['traffic_saved_bytes']:+g} B backing traffic saved, {coverage:g} B uncovered")
        yield f"    {cache['limitations']}"
        for reason, count in cache["uncovered_reasons"].items():
            action = " Set NOBLEWOODS_HAYSTACK to the pinned patched executable." if reason == "HayStack executable unavailable" else ""
            yield f"    {count} operation windows bypassed: {reason}.{action}"
        if cache["candidate_analysis_timeouts"]:
            yield (f"    Candidate analysis exceeded the projected per-query budget in "
                   f"{cache['candidate_analysis_timeouts']} trials.")
        if bound := cache.get("bounded_analysis"):
            windows = cache["affine_windows"]
            symbolic = windows.get("symbolic") or 0
            yield (f"    {windows['bounded']} bounded and {symbolic} symbolic windows "
                   f"of {windows['eligible']} eligible. {bound['basis']}")
            for reason, count in cache["bounded_reasons"].items():
                yield f"    {count} operation windows priced with bounds after {reason.lower()}."
            yield (f"    Bounded-window backing sensitivity {bound['backing_bytes_lower']:g} to "
                   f"{bound['backing_bytes_upper']:g} B, charged at the upper endpoint.")
        if cache["control_assumption"]:
            control = cache["control_assumption"]
            yield (f"    Exploratory control budget {control['latency_ns']:g} ns and "
                   f"{control['energy_pj_per_request']:g} pJ per visit. {control['source']}")
        if any("reason" not in alternative for alternative in cache.get("sensitivity", ())):
            yield f"    Fixed mapping baseline: {scenario_metrics(cache['sensitivity_base'])}."
        for alternative in cache.get("sensitivity", ()):
            if "reason" in alternative:
                yield f"    Fixed mapping, {alternative['scenario']} sensitivity unavailable: {alternative['reason']}"
            else:
                yield f"    Fixed mapping, {alternative['scenario']}: {scenario_metrics(alternative)}."


def add_cache_sensitivity(plan, report, *, view="policy_resolved"):
    """Reprice scenario endpoints through the same fixed-plan and route ledgers."""
    from noblewoods.clock_domains import isolate_mapped_reports
    from noblewoods.fixed_plan import ReplayUnavailable

    def metrics(point, tier):
        cache = point.hardware_cache[tier]
        counts = cache["by_tensor_class"].values()
        billed_writebacks = sum(row["writebacks"] for row in counts)
        return {"step_seconds": point.step_time_s,
                "backing_bytes": sum(row["cache_backing_bytes"] for row in counts),
                "fills": sum(row["fill_reads"] + row["fill_for_store"] for row in counts),
                "writebacks": billed_writebacks,
                "billed_writebacks": billed_writebacks,
                "writebacks_lower_bound": sum(row["writebacks_lower_bound"] for row in counts),
                "cache_energy_j": (point.energy_by_component or {}).get(f"memory:{tier}"),
                "step_energy_j": point.chip_energy_j,
                "covered_bytes": sum(row["covered_read_bytes"] + row["covered_write_bytes"] for row in counts),
                "bounded_windows": cache["affine_windows"].get("bounded") or 0}

    hw = plan.hardware
    for slot, level in enumerate(hw.memory):
        if level.kind != "cache":
            continue
        result = report.hardware_cache[level.name]
        base = metrics(report, level.name)
        scenarios = []
        history = OTHER_HISTORY[result["history_retention"]]
        scenarios.append((f"within-call history {history}",
                          replace(level, cache={**level.cache, "history_retention": history})))
        if result["sets"] > 1:
            other = "modulo" if result["indexing"] == "unknown" else "unknown"
            scenarios.append((f"index {other}", replace(level, cache={**level.cache, "indexing": other})))
        if result["banks"] * result["slices"] > 1:
            other = "balanced" if result["port_schedule"] == "single_bank_bound" else "single_bank_bound"
            scenarios.append((f"ports {other}", replace(level, cache={**level.cache, "port_schedule": other})))
        if control := result["control_assumption"]:
            regions = result["banks"] * result["slices"]
            delay = control["latency_ns"]
            pj = control["energy_pj_per_request"]
            circuit = dict(level.cache_array)
            circuit["lookup_service_s"] += delay * 1e-9 / regions
            circuit["terminal_scan_service_s_per_set"] += delay * 1e-9 / regions
            circuit["lookup_pj"] += pj
            circuit["terminal_scan_pj_per_set"] += pj
            scenarios.append(("twice the control latency and energy budgets",
                              replace(level, cache_array=circuit, latency_ns=level.latency_ns + delay,
                                      write_latency_ns=level.write_latency_ns + delay)))
        result["sensitivity_base"] = base
        result["sensitivity"] = trials = []
        for label, changed in scenarios:
            reason = None
            if not base["covered_bytes"]:
                reason = "the base call has no priced affine analysis"
            elif label.startswith("index ") and not result["affine_windows"].get("symbolic"):
                reason = "the traffic envelope holds for either index and no window resolved symbolically"
                if result["bounded_reasons"]:
                    reason += f" ({', '.join(sorted(result['bounded_reasons']))})"
            elif label.startswith("within-call history ") and not result["affine_windows"].get("symbolic"):
                reason = "no window resolved symbolically"
            else:
                memory = list(hw.memory)
                memory[slot] = changed
                try:
                    with isolate_mapped_reports():
                        trial = plan.replay(replace(hw, memory=memory), view=view, _pricing_only=True,
                                            _cache_comparison=True)
                    alternative = metrics(trial, level.name)
                    if (alternative["covered_bytes"] == base["covered_bytes"]
                            and alternative["bounded_windows"] == base["bounded_windows"]):
                        trials.append({"scenario": label, **alternative})
                        continue
                    reason = "the alternate policy has different addressed coverage"
                except ReplayUnavailable as error:
                    reason = str(error)
                except AffineCounterError as error:
                    if not label.startswith("within-call history "):
                        raise
                    reason = str(error)
            trials.append({"scenario": label, "reason": reason})


def aggregate_cache_rows(rows):
    """Expected per-request event totals from proportional stage invocations."""
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(CacheTraffic)))
    for pool, multiplier, tiers in rows:
        for tier, cache in tiers.items():
            for cls, values in cache["by_tensor_class"].items():
                total = totals[pool][tier][cls]
                for field_info in fields(total):
                    key = field_info.name
                    setattr(total, key, getattr(total, key) + multiplier * values[key])
    return {pool: {tier: {cls: traffic.report() for cls, traffic in by_class.items()}
                   for tier, by_class in tiers.items()} for pool, tiers in totals.items()}

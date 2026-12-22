"""Reuse physical pricing for identical traffic and unchanged rate inputs."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from vlsr.marginal_trace import Number, Trace, active_trace

_active = ContextVar("marginal_pricing_cache", default=None)


@contextmanager
def pricing_cache():
    token = _active.set(PricingCache())
    try:
        yield _active.get()
    finally:
        _active.reset(token)


def active_cache():
    return _active.get()


def varies(*values):
    return any(isinstance(value, Number) and not value.constant for value in values)


def numeric(value):
    if isinstance(value, Number):
        return (float(value), value.numerator, value.denominator, value.labels, value.opaque, value.rate, value.reciprocal)
    return value


def traffic_key(traffic):
    return tuple((t.read_bytes, t.write_bytes, t.random, t.staged, t.row_bytes, t.gather_reads,
                  t.independent_lines, getattr(t, "dram_extents", ()))
                 for t in traffic)


class PricingCache:
    def __init__(self):
        self.work = Counter()
        self.work_seconds = Counter()
        self.identities = {}
        self.stable = {}
        self.sample_key = None
        self.sample = {}
        self.components = {}
        self.kernel_traffic = {}
        self.hardware_samples = {}
        self.floor_unchanged = False
        self.resource = None
        self.resources = ()
        self.kind = None
        self.fixed_clock_agrees = True
        self.path_variation = {}

    @contextmanager
    def measure(self, work):
        self.work[work] += 1
        started = perf_counter()
        try:
            yield
        finally:
            self.work_seconds[work] += perf_counter() - started

    @staticmethod
    def supports_memory(backend):
        from vlsr.backends.builtin import Fields

        return backend is None or type(backend) is Fields

    def identity(self, item):
        """Retain a reference for as long as the identity can occur in a key."""
        key = id(item)
        self.identities[key] = item
        return key

    def memory(self, hw, name, *, paths=False):
        from vlsr.fixed_plan import dram_service_multiplier
        from vlsr.mappers.base import level_bandwidth, level_by_name, link_path

        key = (id(hw), name, paths)
        if key in self.components:
            return self.components[key]
        self.identity(hw)
        tier = level_by_name(hw, name)
        names = link_path(tier)
        if paths:
            names = tuple(dict.fromkeys((*names, *(tier.request_path or ()))))
        links = tuple(hw.link(link) for link in names)
        rates = (level_bandwidth(hw, tier), dram_service_multiplier(hw, name),
                 *(link.lane_rate_gbps for link in links))
        # The only changed fields on these objects are rate fields. Identity
        # also distinguishes otherwise similar tiers on different pools.
        signature = (self.identity(tier), tuple(self.identity(link) for link in links),
                     tuple(map(numeric, rates)))
        varying = varies(*rates)
        if paths and tier.staged_through:
            stages = [self.memory(hw, stage) for stage in tier.staged_through]
            signature += (tuple(item[0] for item in stages),)
            varying |= any(item[1] for item in stages)
        self.components[key] = (signature, varying)
        return signature, varying

    def begin_resource(self, resource, *, floor_unchanged):
        self.resource = resource
        self.resources = (resource,)
        self.kind = resource.kind
        self.floor_unchanged = floor_unchanged
        self.sample_key = None
        self.sample.clear()

    def sample_hardware(self, key, create):
        # Fixed-clock and resolved views share the same physical interventions.
        # Restrict changed-hardware identities to the current resource.
        if key not in self.hardware_samples:
            self.hardware_samples[key] = create()
        return self.hardware_samples[key]

    def get(self, key, compute, *, varying=False):
        trace = active_trace()
        store = self.stable
        if varying and trace is not None:
            point = trace.origin
            if point != self.sample_key:
                self.sample_key = point
                self.sample.clear()
            store = self.sample
            previous = store.get((key, -trace.side))
            key = (key, trace.side)
            if key not in store and previous is not None and (reverse := previous[1].reverse()) is not None:
                store[key] = previous[0], reverse
        else:
            key = (trace is not None, key)
        if key not in store:
            if trace is None or not varying:
                store[key] = compute(), None
            else:
                with Trace(trace.origin, trace.side) as part:
                    value = compute()
                store[key] = value, part
        value, part = store[key]
        if part is not None:
            trace.include(part)
        return value


def _kernel_traffic_signature(kernel):
    names = {}

    def alias(name):
        return names.setdefault(name, len(names))

    def access_key(accesses):
        return tuple((tier, tuple((alias(name), traffic_key((traffic,))[0])
                                  for name, traffic in tensors.items()))
                     for tier, tensors in accesses.items())

    access = access_key(kernel.access)
    staging_homes = tuple(
        (alias(name), name.rpartition("@")[2])
        for tensors in kernel.access.values() for name, traffic in tensors.items()
        if traffic.staged and name.rpartition("@")[0] and name.rpartition("@")[2] in kernel.access
    )
    banked = tuple((tier, banks, regions, tuple(
        tuple((access_key({tier: traffic}), repetitions) for traffic, repetitions in panels)
        for panels in phases))
        for tier, (banks, regions, phases) in kernel.banked_memory_accesses.items())
    links = tuple((name, banks, tuple(
        tuple((tuple((tier, alias(tensor), volume) for (tier, tensor), volume in volumes.items()), repetitions)
              for volumes, repetitions in panels) for panels in phases))
        for name, (_, banks, phases) in kernel.banked_link_payloads.items())
    return access, staging_homes, banked, links


def kernel_signature(cache, kernel):
    """Timing inputs in tensor-use order, retaining staging and bank aliases."""
    layout = (cache.identity(kernel.access), cache.identity(kernel.banked_memory_accesses),
              tuple((name, banks, cache.identity(phases))
                    for name, (_, banks, phases) in kernel.banked_link_payloads.items()))
    if layout not in cache.kernel_traffic:
        cache.kernel_traffic[layout] = _kernel_traffic_signature(kernel)
    rates = tuple(numeric(rate) for rate, _, _ in kernel.banked_link_payloads.values())

    def operands(values):
        return tuple((item.member, item.role, cache.identity(item.path), item.entry, item.arithmetic_entry,
                      item.array_input, item.terminal_input) for item in values)

    def wave(item):
        barrier = item.post_array
        return (operands(item.reads), operands(item.writes), item.banks, numeric(item.array_s),
                numeric(item.arithmetic_s), item.post_array_member,
                None if barrier is None else (operands(barrier.writes), operands(barrier.reads)))

    boundaries = tuple((tuple(map(wave, phase.first_wave)), tuple(map(wave, phase.last_wave)),
                        numeric(phase.array_s), numeric(phase.arithmetic_s), phase.wave_count)
                       for phase in kernel.mapped_boundaries)
    return (
        cache.kernel_traffic[layout], rates, boundaries,
        tuple((name, numeric(value)) for name, value in kernel.comp_cycles_s.items()),
        tuple((name, numeric(value)) for name, value in kernel.comp_only_s.items()),
        tuple((name, numeric(value["seconds"])) for name, value in kernel.operand_ingress.items()),
        tuple((name, numeric(value)) for name, value in kernel.mapped_vector_phases_s.items()),
        tuple((name, numeric(value)) for name, value in kernel.mapped_post_array_s.items()),
        tuple(kernel.floor_s.items()), tuple(cache.identity(path) for path in kernel.memory_paths),
        tuple(kernel_signature(cache, phase) for phase in kernel.ordered_memory),
        kernel.includes_memory_time, bool(kernel.tile_plans), kernel.fused, kernel.overlap,
        kernel.entry_read_tiers, kernel.serial_service, kernel.overlap_units, frozenset(kernel.home_levels),
        kernel.joined_service, kernel.joined_waves, kernel.joined_workspace, kernel.joined_matrix,
        kernel.compute_eff, kernel.bw_fraction, kernel.min_kernel_s, kernel.fixed_s,
        numeric(kernel.net_s), numeric(kernel.wafer_s), kernel.vector_dependency_s,
    )

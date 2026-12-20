"""Capture the evaluator's planning decisions and replay its pricing path."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any, Callable

from noblewoods.mappers.base import CapacityError, EvaluationError, level_capacity, link_path


UNCHANGED_RATE = 1.0


class ReplayUnavailable(EvaluationError):
    """An intervention cannot be priced from the retained decisions."""


@dataclass(frozen=True)
class OperatingPoint:
    """Global, off-core and per-kernel clock factors."""

    clock: float
    off_core: float | None
    kernel_caps: tuple[float, ...] | None


@dataclass
class EvaluationPlan:
    """One workload call's decisions, captured at their pricing boundaries."""

    hardware: Any
    workload: Any
    options: dict
    decisions: dict = field(default_factory=dict)
    operating_point: OperatingPoint | None = None
    baseline: Any = None
    range_capture: bool = False
    memory_paths: dict = field(default_factory=dict)
    dram_service: dict = field(default_factory=dict)
    transfer_service: dict = field(default_factory=dict)
    nominal_refresh_horizons: dict | None = None
    activity: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    report: Any = None
    kernels: tuple = ()
    floor_inputs: tuple = ()

    def replay(self, hardware=None, *, view="policy_resolved", _pricing_only=False, _cache_comparison=False):
        """Price this workload with the captured decisions and the selected clock policy."""
        from noblewoods.evaluate import evaluate

        _check_view(view)
        with _memory_timing_context(self, {}, None):
            return evaluate(hardware if hardware is not None else self.hardware, self.workload,
                            **_snapshot_options(self.options), _fixed_plan=PlanUse(
                                self, view, True, pricing_only=_pricing_only, cache_comparison=_cache_comparison))


@dataclass
class PlanUse:
    plan: EvaluationPlan
    view: str
    replaying: bool
    range_metrics: bool = False
    credit_roundtrips: dict = field(default_factory=dict)
    pricing_only: bool = False
    cache_comparison: bool = False
    cache_windows: dict | None = None

    def decision(self, key, choose, *, immutable=False):
        if self.replaying:
            if key not in self.plan.decisions:
                raise ReplayUnavailable(f"fixed plan has no decision for {key!r}")
            value = self.plan.decisions[key]
            return value if immutable else self._copy_decision(key, value)
        result = choose()
        self.plan.decisions[key] = self._copy_decision(key, result)
        return result

    def _copy_decision(self, key, value):
        if self.plan.range_capture and isinstance(key, tuple):
            if key[0] == "mapping":
                mapping, fallback = value
                return _copy_traffic(mapping), fallback
            if key[0] == "joined mapping" and value[0] is not None:
                group, fallback = value
                return replace(group, members=tuple(_copy_traffic(member) for member in group.members)), fallback
        return deepcopy(value)

    def capture(self, key, value):
        if not self.replaying:
            self.plan.decisions[key] = deepcopy(value)

    @property
    def clocks(self):
        return self.plan.operating_point if self.replaying and self.view == "fixed_clock" else None


def _copy_traffic(mapping):
    """Keep plan geometry shared and copy traffic that downstream pricing can edit."""
    return replace(mapping, accesses={tier: {name: replace(row) for name, row in traffic.items()}
                                      for tier, traffic in mapping.accesses.items()})


@dataclass
class ProductPlan:
    """Ordered plans for a product call, including each reachable graph branch."""

    call: Callable
    args: tuple
    kwargs: dict
    evaluations: list[EvaluationPlan] = field(default_factory=list)
    decisions: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    profiled: dict = field(default_factory=dict)
    observations: list | None = None

    def replay(self, *, hardware=None, links=None, view="policy_resolved", observations=None,
               recompile=False, reuse_evaluations=False, reprice_unchanged=False, _pricing_only=False):
        """Replay captured work, optionally evaluating calls whose inputs are unchanged."""
        _check_view(view)
        if reuse_evaluations and (hardware or links or recompile or reprice_unchanged or view != "policy_resolved"):
            raise ValueError("reuse_evaluations requires unchanged hardware, links and policy")
        state = _ProductUse(self, view, iter(self.evaluations), hardware or {}, links or {},
                            observations=observations, pricing_only=_pricing_only, recompile=recompile,
                            reuse_evaluations=reuse_evaluations, reprice_unchanged=reprice_unchanged)
        token = _active.set(state)
        try:
            result = self.call(*self.args, **self.kwargs)
            if next(state.evaluations, None) is not None:
                raise ReplayUnavailable("fixed product plan did not replay all workload calls")
            return result
        finally:
            _active.reset(token)


@dataclass
class _ProductUse:
    plan: ProductPlan
    view: str
    evaluations: Any = None
    hardware: dict = field(default_factory=dict)
    links: dict = field(default_factory=dict)
    observations: list | None = None
    retain_if: Callable | None = None
    retain: bool = True
    pricing_only: bool = False
    recompile: bool = False
    reuse_evaluations: bool = False
    reprice_unchanged: bool = False
    mapping_calls: dict = field(default_factory=dict)

    @property
    def replaying(self):
        return self.evaluations is not None


_active: ContextVar[_ProductUse | None] = ContextVar("fixed_product_plan", default=None)


def _check_view(view):
    if view not in {"fixed_clock", "policy_resolved"}:
        raise ValueError("fixed-plan view must be fixed_clock or policy_resolved")


def _snapshot_options(options):
    saved = dict(options)
    saved.pop("_mapping_selection", None)
    if saved.get("_cache_window") is not None:
        saved["_cache_window"] = deepcopy(saved["_cache_window"])
    return saved


def capture_plan(hw, workload, **options):
    """Return (report, plan) for one evaluator call, including its original work."""
    from noblewoods.evaluate import evaluate

    active = _active.get()
    if active is not None and not active.replaying:
        captured = []
        result = evaluate(hw, workload, _capture_evaluation_plan=captured, **options)
        return result, captured[0]
    plan = EvaluationPlan(hw, workload, _snapshot_options(options))
    result = evaluate(hw, workload, **options, _fixed_plan=PlanUse(plan, "policy_resolved", False))
    plan.report = result
    return result, plan


def capture_product(call, *args, observe=False, retain_if=None, inputs=None, **kwargs):
    """Return (result, plan) for one ordinary design or serving graph call."""
    from noblewoods.memory_pricing import compiled_declaration_routes, disable_compiled_routes

    disable_compiled_routes()
    with compiled_declaration_routes(False):
        return _capture_product(call, *args, observe=observe, retain_if=retain_if, inputs=inputs, **kwargs)


def _capture_product(call, *args, observe=False, retain_if=None, inputs=None, **kwargs):
    plan = ProductPlan(call, args, kwargs, inputs=dict(inputs or {}))
    if observe:
        plan.observations = []
    token = _active.set(_ProductUse(plan, "policy_resolved", observations=plan.observations, retain_if=retain_if))
    try:
        return call(*args, **kwargs), plan
    finally:
        _active.reset(token)


def product_active():
    return _active.get() is not None


def range_replaying():
    active = _active.get()
    return active is not None and active.replaying and active.observations is not None


def range_capturing():
    active = _active.get()
    return active is not None and active.plan.observations is not None


def product_pricing():
    """Use the reduced ledger for a marginal rate objective."""
    state = _active.get()
    return state is not None and state.pricing_only and not (state.recompile or state.reuse_evaluations)


def product_repricing():
    """Omit optional nested diagnostics while repricing a product."""
    state = _active.get()
    return state is not None and state.pricing_only


def product_plan_active():
    return _active.get() is not None


@contextmanager
def _outside_product_plan():
    token = _active.set(None)
    try:
        yield
    finally:
        _active.reset(token)


def isolated_diagnostic(call, *args, **kwargs):
    """Evaluate a diagnostic outside the product plan and crossing observations."""
    from noblewoods.clock_domains import isolate_mapped_reports

    with _outside_product_plan(), isolate_mapped_reports():
        return call(*args, **kwargs)


def product_replays_diagnostics():
    state = _active.get()
    return state is not None and state.replaying and not state.pricing_only


def product_hardware(scope, hardware):
    active = _active.get()
    if active is not None and active.replaying:
        if scope in active.hardware:
            return active.hardware[scope]
        return hardware() if active.recompile else active.plan.hardware[scope]
    result = hardware()
    if active is not None:
        active.plan.hardware[scope] = result
    return result


def product_links(paths):
    """Apply service interventions after the physical serving paths are selected."""
    active = _active.get()
    if active is None or not active.links:
        return paths
    changed = {}
    for name, link in paths.items():
        path = {**link, **active.links.get(name, {})}
        path["effective_bandwidth_bytes_per_s"] = min(
            path["bandwidth_bytes_per_s"], *(route.bandwidth_bytes_per_s for route in path["endpoints"].values()))
        changed[name] = path
    return changed


_profile_key = ContextVar("fixed_profile_key", default=None)
# Evaluations made so far in the current visit of a serving profile. A profile such as a
# layer-pipelined stage makes several calls; each keeps its own plan at its ordinal.
_profile_calls = ContextVar("fixed_profile_calls", default=None)
_call_weight = ContextVar("fixed_call_weight", default=int(True))
_memory_replay = ContextVar("fixed_memory_replay", default=None)


def fixed_memory_replay():
    return _memory_replay.get()


@contextmanager
def _memory_timing_context(plan, changes, cache):
    from noblewoods.range_refresh import refresh_horizons, visit_horizons

    token = _memory_replay.set(cache)
    horizons = refresh_horizons.set(visit_horizons(plan.baseline) if not plan.hardware.meta.get(
        "nominal_operation_timing") and any(
        kind == "first_refresh" for kind, _, _ in changes) else {})
    try:
        yield
    finally:
        refresh_horizons.reset(horizons)
        _memory_replay.reset(token)


@contextmanager
def product_call_weight(weight, *, nested=False):
    """Attach the product's expected number of calls to its work observation."""
    token = _call_weight.set(_call_weight.get() * weight if nested else weight)
    try:
        yield
    finally:
        _call_weight.reset(token)


@contextmanager
def product_profile(key, *, nested=False):
    """A cached serving profile can be reached in a different dispatch order."""
    if nested:
        parent = _profile_key.get()
        key = (*parent, key) if parent is not None else None
    token = _profile_key.set(key)
    calls = _profile_calls.set([0])
    try:
        yield
        active = _active.get()
        if key is not None and active is not None and active.replaying:
            expected = len(active.plan.profiled.get(key, ()))
            if _profile_calls.get()[0] < expected:
                raise ReplayUnavailable(f"fixed product plan has unused calls for profile {key!r}")
    finally:
        _profile_calls.reset(calls)
        _profile_key.reset(token)


@contextmanager
def independent_evaluation():
    """Keep independent probes out of a captured product's work and decisions."""
    token = _active.set(None)
    memory = _memory_replay.set(None)
    try:
        yield
    finally:
        _memory_replay.reset(memory)
        _active.reset(token)


def product_decision(key, choose, *, immutable=False, recompile=False):
    active = _active.get()
    if active is None:
        return choose()
    if active.replaying:
        if active.recompile and recompile:
            with _outside_product_plan():
                return choose()
        if key not in active.plan.decisions:
            if isinstance(key, tuple) and key[0] == "shared stage options":
                _, stage, batch, context = key[:4]
                raise ReplayUnavailable(f"stage {stage}: uncaptured shared-residency batch {batch}, context {context}")
            raise ReplayUnavailable(f"fixed product plan has no decision for {key!r}")
        value = active.plan.decisions[key]
        return value if immutable else deepcopy(value)
    with independent_evaluation():
        value = choose()
    active.plan.decisions[key] = value if immutable else deepcopy(value)
    return value


def product_mapping_decision(key, choose):
    """Retain each mapping decision under its ordered stage call."""
    active = _active.get()
    if active is None:
        return choose()
    scope = _profile_key.get(), key
    ordinal = active.mapping_calls.get(scope, 0)
    active.mapping_calls[scope] = ordinal + 1
    return product_decision((scope, ordinal), choose, immutable=True)


def product_input(key, load, *, missing=None):
    """Share an immutable workload input across evaluations of the same product."""
    active = _active.get()
    if active is None:
        return load()
    if key not in active.plan.inputs:
        if active.replaying:
            raise ReplayUnavailable(missing or f"fixed product plan has no input for {key!r}")
        with independent_evaluation():
            active.plan.inputs[key] = load()
    return active.plan.inputs[key]


def _unchanged_range_call(hw, plan):
    if hw == plan.hardware:
        return True
    changes = hw.meta.get("range_memory_delays", {})
    if (not changes or hw.memory != plan.hardware.memory or hw.meta.get("range_network") or hw.meta.get("range_operation_issue")
            or hw.meta.get("range_wafer_router") or hw.meta.get("range_memory_standby")
            or hw.meta.get("range_read_credits")):
        return False
    active_tiers = {row.name for row in plan.baseline.levels if row.bytes_moved}
    tier_costs = {"crossing_phase", "controller_stage", "first_refresh", "first_row_conflict"}
    return all(kind in tier_costs and name not in active_tiers for kind, name, _ in changes)


def _unchanged_call(plan, hw):
    if hw is plan.hardware:
        return True
    from noblewoods.marginal_cache import active_cache

    cache = active_cache()
    if cache is None or cache.kind != "device_service" or not cache.floor_unchanged:
        return False
    # Charged DRAM service leaves the physical floor and reservations fixed.
    # Calls without traffic on this tier retain their time and power state.
    return any(level.name == cache.resource.physical_id and level.bytes_moved == 0
               for level in plan.report.levels)


def fixed_evaluation(evaluate):
    """Thread the correct subplan through each product-level evaluator entry."""
    @wraps(evaluate)
    def wrapped(hw, wl, *, _capture_evaluation_plan=None, **options):
        active = _active.get()
        # Expert dispatch prices the individual rank and outcome calls.
        # The wrapper captures those calls so each keeps its own plan.
        if active is None or "_fixed_plan" in options or wl.expert_program:
            if _capture_evaluation_plan is not None:
                plan = EvaluationPlan(hw, wl, _snapshot_options(options))
                _capture_evaluation_plan.append(plan)
                result = evaluate(hw, wl, **options, _fixed_plan=PlanUse(plan, "policy_resolved", False))
                plan.report = result
                return result
            return evaluate(hw, wl, **options)
        profile = _profile_key.get()
        ordinal = None
        if profile is not None:
            counter = _profile_calls.get()
            ordinal = counter[0]
            counter[0] += 1
        if not active.replaying and active.retain_if is not None:
            active.retain = active.retain_if(active.plan)
            active.retain_if = None
        if not active.retain and _capture_evaluation_plan is None:
            result = evaluate(hw, wl, **options)
            if active.observations is not None:
                active.observations.append((hw, _call_weight.get(), result, profile))
            return result
        if active.replaying:
            if profile is None:
                plan = next(active.evaluations, None)
            else:
                calls = active.plan.profiled.get(profile)
                if calls is None:
                    raise ReplayUnavailable(f"stage {profile[0]}: uncaptured batch {profile[1]}, context {profile[2]}")
                plan = calls[ordinal] if ordinal < len(calls) else None
            if plan is None or (wl.name, len(wl.ops)) != (plan.workload.name, len(plan.workload.ops)):
                raise ReplayUnavailable(f"fixed product plan has no matching call for {wl.name!r}")
            if active.reuse_evaluations:
                return deepcopy(plan.report)
            from noblewoods.marginal_cache import numeric

            reserve = options.get("_board_power_reserve_w")
            reserve_unchanged = numeric(reserve) == numeric(plan.options.get("_board_power_reserve_w"))
            cache_window = any(level.kind == "cache" for level in hw.memory)
            activity = options.get("link_activity", plan.options.get("link_activity"))
            unchanged = (hw == plan.hardware and activity == plan.options.get("link_activity")
                         if active.recompile else _unchanged_call(plan, hw))
            if (active.pricing_only and not active.reprice_unchanged and not cache_window
                    and unchanged and reserve_unchanged
                    and (active.view == "policy_resolved" or plan.operating_point == OperatingPoint(1.0, None, None))):
                return copy(plan.report)
            if active.recompile and "link_activity" in options:
                plan = replace(plan, options={**plan.options, "link_activity": activity})
            if active.recompile and plan.range_capture:
                # The same replay can revisit a physical path many times. Its
                # nominal mapping remains fixed, while service caches are local
                # to the perturbed hardware and cannot return nominal prices.
                plan = replace(plan, memory_paths={}, dram_service={}, transfer_service={})
            routed = (options.get("backend_options") or {}).get("collective")
            shared_window = {key: options[key] for key in ("_cache_window", "_cache_namespace",
                                                           "_cache_shared_allocations") if key in options}
            options = {**plan.options, **shared_window, "_fixed_plan": PlanUse(
                plan, active.view, True, pricing_only=active.pricing_only and not active.recompile,
                range_metrics=active.observations is not None and not active.reprice_unchanged,
                cache_comparison=active.recompile)}
            if reserve is not None:
                options["_board_power_reserve_w"] = reserve
            else:
                options.pop("_board_power_reserve_w", None)
            if routed is not None:
                # The product rebuilds the physical route on the replay hardware.
                # Keep the captured mapping while using its current transport.
                options["backend_options"] = {**(options.get("backend_options") or {}), "collective": routed}
            cache_diagnostics = (not active.pricing_only and plan.report is not None
                                 and any("sensitivity" in row for row in plan.report.hardware_cache.values()))
            if cache_diagnostics:
                cache_options = _snapshot_options({**plan.options, **shared_window})
                options["_fixed_plan"].cache_windows = {}
        else:
            plan = EvaluationPlan(hw, wl, _snapshot_options(options),
                                  range_capture=active.retain and active.observations is not None)
            if active.retain:
                if profile is None:
                    active.plan.evaluations.append(plan)
                else:
                    # A later visit of the same profile replaces the earlier one call by call.
                    calls = [] if ordinal == 0 else active.plan.profiled.setdefault(profile, [])
                    if len(calls) != ordinal:
                        raise RuntimeError(f"fixed product plan captured profile {profile!r} out of order")
                    calls.append(plan)
                    active.plan.profiled[profile] = calls
            if _capture_evaluation_plan is not None:
                _capture_evaluation_plan.append(plan)
            options["_fixed_plan"] = PlanUse(plan, active.view, False)
        if (active.replaying and not active.recompile and not active.reprice_unchanged
                and plan.baseline is not None and reserve_unchanged
                and not cache_window
                and (options.get("backends") or {}).get("collective") not in {"routed_mesh", "scheduled_pipeline"}
                and _unchanged_range_call(hw, plan)):
            result = plan.baseline
        else:
            changes = hw.meta.get("range_memory_delays", {})
            use = options["_fixed_plan"]
            supported = {"crossing_phase", "controller_stage", "first_refresh", "first_row_conflict"}
            network = hw.meta.get("range_network", {})
            shared_route = network and any(
                name in network for tier in hw.memory for name in (*link_path(tier), *(tier.request_path or ())))
            eligible = (plan.range_capture and not active.reprice_unchanged
                        and (not active.pricing_only or active.recompile)
                        and not hw.meta.get("fabric", {}).get("wafer_stitch") and not shared_route
                        and (hw.memory == plan.hardware.memory or not hw.meta.get("declared_controller_scenarios"))
                        and all(kind in supported and (kind != "controller_stage" or side == "request")
                                for kind, _, side in changes))
            cache = (use, changes, {}) if eligible else None
            with _memory_timing_context(plan, changes, cache):
                result = evaluate(hw, plan.workload, **options)
        if not active.replaying and active.observations is not None:
            plan.baseline = result
        if active.observations is not None:
            active.observations.append((hw, _call_weight.get(), result, profile))
        if not active.replaying:
            plan.report = result
        elif cache_diagnostics and result.hardware_cache:
            from noblewoods.cache_traffic import add_cache_sensitivity

            decisions = {**plan.decisions, "cache policy windows": options["_fixed_plan"].cache_windows}
            add_cache_sensitivity(replace(plan, hardware=hw, options=cache_options,
                                          decisions=decisions, report=result), result, view=active.view)
        return result
    return wrapped


def check_layout(base, hardware):
    """A replay can resize capacity but keeps topology and bank assignments."""
    def shape(hw):
        # A tagged tier's crossing carries one line per word. Its line width is
        # cache geometry that replay reprices, like the tier's access granule.
        lines = {f"controller:{tier.name}" for tier in hw.memory if tier.kind == "cache"}
        return (
            tuple((unit.name, unit.kind, unit.count, unit.shape, unit.concurrent_with) for unit in hw.compute),
            tuple((tier.name, tier.kind, tier.technology, tier.scope, tier.location, tier.link, tier.staged_through,
                   tier.staging_directions,
                   tier.access_granularity_bytes if tier.kind != "cache" else None, tier.staging_buffer_bytes,
                   tier.cache["next_tier"] if tier.kind == "cache" else None,
                   tier.dram_timing.get("organization") if tier.dram_timing else None) for tier in hw.memory),
            tuple((name, link.kind, link.lanes, link.wires_per_bit) for name, link in hw.links.items()),
            hw.fusion, hw.system.chips, hw.system.interconnect.topology,
            hw.system.interconnect.dims, hw.system.interconnect.links_per_chip,
            hw.meta.get("residency", {}).get("bank_regions"),
            hw.meta.get("residency", {}).get("bank_stripe_bytes"),
            hw.meta.get("fabric", {}).get("wafer_stitch", {}).get("reticles"),
            tuple(sorted((name, clock.domain) for name, clock in hw.meta.get("_clock_domains", {}).items())),
            tuple(sorted((endpoints, None if lines.intersection(endpoints) else bridge.word_bytes,
                          bridge.style, bridge.reverse, bridge.lane_count(False), bridge.lane_count(True))
                         for endpoints, bridge in hw.meta.get("_clock_bridges", {}).items())),
        )

    if shape(base) != shape(hardware):
        raise ReplayUnavailable("fixed plan requires unchanged topology, fusion, bank geometry, rank layout and clock handoffs")


def check_capacity(hw, used, staging, scratch, peers, regional_excess):
    from noblewoods.evaluate import _REL_TOL

    queues = hw.meta.get("residency", {}).get("controller_buffer_bytes", {})
    for level in hw.memory:
        name = level.name
        required = sum(ledger.get(name, 0.0) for ledger in (used, staging, scratch, peers, regional_excess))
        capacity = level_capacity(hw, level)
        if required > capacity + _REL_TOL:
            queue = queues.get(name, 0.0)
            raise CapacityError(f"memory.{name}.capacity_bytes: fixed plan requires {required:g} B per rank "
                                f"including {queue:g} B of controller read windows, with {capacity:g} B available")


def reprice_mapping(base, hardware, unit, op, result, mapper, *, joined):
    """Rebuild rate-dependent mapper terms with unchanged traffic and tiles."""
    from dataclasses import replace

    from noblewoods.mappers.base import MATRIX_KINDS, ideal_cycles, operand_ingress_cycles
    from noblewoods.marginal_trace import Number, maximum

    before = base.unit(unit.name)
    matrix = op.kind == "matmul" and unit.kind in MATRIX_KINDS
    rates = ("macs_per_pe_per_cycle", "vector_rates", "flops_per_cycle", "macs_per_s", "vector_ops_per_s",
             "flops_per_s")
    def changes_rate(field):
        values = getattr(unit, field)
        candidates = values.values() if isinstance(values, dict) else (values,)
        return any(isinstance(value, Number) for value in candidates) or getattr(before, field) != values

    issue_changed = any(changes_rate(field) for field in rates)
    ingress_changed = (matrix and (before.operand_ingress_bytes_per_s, before.freq_ghz)
                       != (unit.operand_ingress_bytes_per_s, unit.freq_ghz))
    ingress_changed |= matrix and isinstance(unit.operand_ingress_bytes_per_s, Number)
    name = result.mapper_name or getattr(mapper, "name", type(mapper).__name__)
    array_scale = array_service_multiplier(hardware, unit.name) if matrix else 1.0
    array_changed = array_scale != 1.0 or type(array_scale) is not float
    if result.includes_memory_time and (base.memory != hardware.memory or base.links != hardware.links
                                        or issue_changed or ingress_changed or array_changed
                                        or base.meta.get("dram_service_rate_multipliers")
                                        != hardware.meta.get("dram_service_rate_multipliers")):
        raise ReplayUnavailable(f"{op.name}: {name} embeds memory service in cycles and supplies no fixed-plan repricer")
    if matrix and unit.direct_rate and (issue_changed or ingress_changed):
        cycles, classes = ideal_cycles(op, unit)
        notes = [note for note in result.notes if not note.startswith("matrix input port")]
        ingress = operand_ingress_cycles(op, unit, notes)
        return replace(result, cycles=maximum(cycles, ingress), cycles_by_class=classes, notes=notes)
    if name == "ideal" and issue_changed:
        cycles, classes = ideal_cycles(op, unit)
        return replace(result, cycles=cycles, cycles_by_class=classes)
    if not matrix and name == "analytic" and issue_changed:
        cycles, classes = ideal_cycles(op, unit)
        return replace(result, cycles=cycles, cycles_by_class=classes)
    if matrix and issue_changed:
        raise ReplayUnavailable(f"{op.name}: changing per-cycle issue changes the mapper's fold or tile geometry")
    if array_changed and (joined or result.plan or name == "ideal"):
        return replace(result, cycles=result.cycles / array_scale)
    if (ingress_changed or array_changed) and not (result.plan or joined or name == "ideal"):
        if result.array_cycles is None:
            raise ReplayUnavailable(f"{op.name}: {name} does not expose cycles before charging operand intake")
        notes = [note for note in result.notes if not note.startswith("matrix input port")]
        ingress = operand_ingress_cycles(op, unit, notes)
        array_cycles = result.array_cycles / array_scale
        if op.m and op.n and op.k and ingress > array_cycles:
            notes.append("matrix input port takes longer than the array cycle model")
        cycles = max(array_cycles, ideal_cycles(op, unit)[0] / array_scale, ingress)
        return replace(result, cycles=cycles, notes=notes)
    return result


def check_read_windows(base, hardware):
    from noblewoods.mappers.base import link_path

    from collections import defaultdict

    # Range replay has accounted for each tier's whole slots and supplies
    # a read-issue constraint when the captured SRAM cannot grow the window.
    # The evaluator still checks all retained allocations against the SRAM.
    if "range_read_windows" in hardware.meta:
        return
    tiers = base.meta.get("fabric", {}).get("memory", {})
    required = defaultdict(float)
    # Installed read windows are sized at the reference refresh. A temperature-priced
    # refresh is an operating state of the same installed tier, as in the base evaluation.
    references = hardware.meta.get("_dram_reference_tiers", {})
    installed = replace(hardware, memory=[references.get(level.name, level) for level in hardware.memory],
                        meta={key: value for key, value in hardware.meta.items()
                              if key not in ("dram_service_rate_multipliers", "_dram_reference_tiers")})
    base_branches = base.meta.get("floorplan_branches", {})
    priced_branches = hardware.meta.get("floorplan_branches", {})
    for level in installed.memory:
        window = tiers.get(level.name, {}).get("read_window")
        if not window or "buffer_tier" not in window:
            continue
        original = next(t for t in base.memory if t.name == level.name)
        needed = window["reserved_bytes"]
        if (level != original or any(
            hardware.link(name) != base.link(name) or priced_branches.get(name) != base_branches.get(name)
            for name in (*link_path(level), *(level.request_path or ()))
        )):
            from noblewoods.fabric import read_window_requirement

            needed, *_ = read_window_requirement(installed, level)
        required[window["buffer_tier"]] += needed
    reservations = hardware.meta.get("residency", {}).get("controller_buffer_bytes", {})
    for buffer, needed in required.items():
        reserved = reservations.get(buffer, 0)
        if needed > reserved:
            raise CapacityError(f"memory.{buffer}.capacity_bytes: installed controller read windows need "
                                f"{needed:g} B at pin rate; the installed reservation is {reserved:g} B")


def dram_service_multiplier(hw, tier):
    return hw.meta.get("dram_service_rate_multipliers", {}).get(tier, UNCHANGED_RATE)


def with_dram_service_rate(hw, tier, multiplier):
    """Change timed DRAM charged service while holding installed DQ and floor ceilings fixed."""
    from math import isfinite

    if not isfinite(multiplier) or multiplier <= 0:
        raise ValueError(f"memory.{tier}.service_rate_multiplier requires a finite positive value")
    if not any(level.name == tier and level.dram_timing for level in hw.memory):
        raise ValueError(f"memory.{tier}.service_rate_multiplier requires a timed DRAM tier")
    rates = {**hw.meta.get("dram_service_rate_multipliers", {}), tier: multiplier}
    return replace(hw, meta={**hw.meta, "dram_service_rate_multipliers": rates})


def array_service_multiplier(hw, unit):
    return hw.meta.get("array_service_rate_multipliers", {}).get(unit, UNCHANGED_RATE)

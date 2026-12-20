"""Price rank-resolved expert routing using the normal local mapper."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
import json
import math
import random

from noblewoods.expert_collectives import ExpertFabric
from noblewoods.expert_feasibility import assignments, local_shapes, reachable_pairs
from noblewoods.expert_power import check_exchange_power
from noblewoods.expert_precision import OutcomeCoverage, within_target
from noblewoods.expert_study import budget_effects, budget_inputs, identifier_points, scope_exchange, study_budget
from noblewoods.fixed_plan import product_repricing
from noblewoods.hardware_coverage import coverage
from noblewoods.ir import Parallelism, RankExchange
from noblewoods.evaluate import US
from noblewoods.mappers import CapacityError, EvaluationError
from noblewoods.memory_completion import collective_completion, completion_stages, completion_summary
from noblewoods.placement import PlacementRule, prepare_placement
from workloads.expert_routing import FIELD, placement_estimate

LOCAL_PHASES = ("pack", "experts", "unpack")
PHASES = ("pack", "dispatch", "experts", "return", "unpack")
ENDPOINT_PHASES = ("dispatch_send", "dispatch_receive", "return_send", "return_receive")
_RANK = Parallelism()
_LOCAL_PHASE_CACHE_SIZE = 512


@dataclass
class Moment:
    mass: float = field(default_factory=float)
    mean: float = field(default_factory=float)
    square: float = field(default_factory=float)

    def add(self, value, mass):
        if mass == 0:
            return
        difference = value - self.mean
        self.mass += mass
        self.mean += difference * mass / self.mass
        self.square += mass * difference * (value - self.mean)

    @property
    def se(self):
        return math.sqrt(max(0, self.square) / (self.mass * (self.mass - 1)))


@dataclass
class LocalCost:
    seconds: float
    energy: dict
    tier_bytes: dict
    flops: float
    expert_gemm_flops: float
    storage_bytes: float = field(default_factory=float)
    mapping: tuple = ()


def _dynamic(report):
    return {name: energy for name, energy in report.energy_by_component.items()
            if name.partition(":")[0] not in ("clock", "static")}


def _local_cost(report, operations):
    coverage = report.provenance.get("operation_coverage", {})
    decisions = report.provenance.get("mapping_decisions", {})
    mapping = []
    for op in operations:
        if op.name not in coverage:
            continue
        record = {**coverage[op.name], "instances": op.count,
                  "domain": [op.m, op.n, op.k]}
        if op.name in decisions:
            record["selected_plan"] = decisions[op.name]
        mapping.append((op.name, json.dumps(record, sort_keys=True), record))
    return LocalCost(report.step_time_s, _dynamic(report), {lv.name: lv.bytes_moved for lv in report.levels},
                     sum(op.flops for op in report.ops),
                     sum(op.flops for op in operations if op.kind == "matmul"),
                     sum(access.read_bytes + access.write_bytes for op in operations for access in op.accesses),
                     tuple(mapping))


def _rank_work(workload, ops, banks=None, *, named_network=False):
    parallel = asdict(_RANK)
    meta = {**workload.meta, "parallelism": parallel, "chips": _RANK.chips,
            "scenario": {**workload.meta["scenario"], "batch": workload.batch, "parallelism": parallel}}
    if named_network and "collectives" in meta:
        names = {op.name for op in ops if op.kind == "collective"}
        meta["collectives"] = {name: row for name, row in meta["collectives"].items() if name in names}
    if banks is not None:
        meta["expert_banks"] = banks
    return replace(workload, ops=list(ops), meta=meta, expert_program=())


def _validate_scope(hw, workload, options):
    if malformed := hw.meta.get("expert_network_input_types"):
        field, actual = next(iter(malformed.items()))
        raise EvaluationError(f"{field}: expected a number, got {actual}")
    if options.get("comm_overlap") or options.get("stack") or options.get("launch_mode") == "graph":
        raise EvaluationError(f"{FIELD}: use synchronous phases without a software stack or graph launch")
    if options.get("_pool_reserved_bytes") or options.get("_pool_partition_banks"):
        raise EvaluationError(f"{FIELD}: shared-pool capacity needs rank-resolved expert residence")
    if options.get("_mapping_observer") or options.get("_wafer_layout_only"):
        raise EvaluationError(f"{FIELD}: mapper observation requires a single rank program")
    hierarchy = hw.system.collective_hierarchy
    expected = ("package_network" if hierarchy.get("levels") else "fabric_hierarchy" if hierarchy else "alpha_beta")
    collective = (options.get("backends") or {}).get("collective", hw.meta.get("backends", {}).get("collective"))
    if collective not in (None, expected):
        raise EvaluationError(f"{FIELD}: use the {expected} collective backend for the declared physical links")
    skip = set(options["exclude_terms"])
    launch = (hw.meta.get("dispatch", {}).get("host_submit_time")
              or hw.fusion.launch_overhead_us or any(unit.launch_overhead_us for unit in hw.compute))
    if launch and "launch" not in skip:
        raise EvaluationError(f"{FIELD}: rank-synchronous host launch scheduling needs explicit support "
                              "(exclude launch for a device-only result)")
    if options.get("chips") not in (None, workload.meta["chips"]):
        raise EvaluationError(f"{FIELD}: active hardware ranks must agree with workload.parallelism")
    return expected


def _envelope(hardware, workload, rules, probabilities, ep, evaluate, options):
    from noblewoods.fixed_plan import product_profile

    reports = []
    matched = set()
    for lane in range(ep):
        banks = {}
        step_fetches = defaultdict(float)
        for site, estimate in zip(workload.expert_program, probabilities):
            application_banks = site.bank_data(lane, estimate.inclusion, estimate.occupancy)
            banks.update(application_banks)
            for bank, details in application_banks.items():
                for expert, row in details["experts"].items():
                    step_fetches[bank, expert] += row["expected_reads"] * site.context.mb
        rank = _rank_work(workload, workload.ops, banks)
        rank, preferred, aliases = prepare_placement(rank, rules, partition_banks=tuple(banks), matched_rules=matched)
        rank.meta["placement_aliases"] = {**rank.meta.get("placement_aliases", {}), **aliases}
        placement_reads, step_reads = {}, {}
        for name, tensor in rank.tensors().items():
            bank, _, expert = name.rpartition("#expert=")
            if bank in banks:
                placement_reads[name] = tensor.bytes * banks[bank]["experts"][expert]["expected_reads"]
                step_reads[name] = tensor.bytes * step_fetches[bank, expert]
        rank.meta["expert_placement_reads"] = placement_reads
        rank.meta["expert_step_reads"] = step_reads
        # The common residency planner sees honest capacity for every bank and every routing buffer.
        # Preserve each rank's first-match and ordered-tier placement in the subsequent outcome maps.
        # Only the first envelope supplies default sensitivities to the composed report.
        rank_options = options if lane == 0 else {**options, "_compute_defaults": False}
        with product_profile(("expert envelope", lane), nested=True):
            report = evaluate(hardware, rank, **rank_options, _expert_preferred=preferred)
        reports.append(report)
    missing = [str(i + 1) for i, rule in enumerate(rules) if i not in matched and not PlacementRule.from_dict(rule).optional]
    if missing:
        raise EvaluationError(f"placement rule(s) {', '.join(missing)} selected no tensor across the expert ranks")
    return reports


def _split_dense(workload, report):
    markers = {site.marker for site in workload.expert_program}
    out = [[]]
    for op in report.ops:
        if op.name in markers:
            out.append([])
        else:
            out[-1].append(op)
    if len(out) != len(markers) + 1:
        raise EvaluationError(f"{FIELD}: an expert barrier was fused into a dense kernel")
    return out


def _fill(out, items, factor=_RANK.chips):
    for key, value in items.items():
        out[key] += value * factor


def _dense_costs(workload, reports, copies, network, tp_pairs):
    by_lane = [_split_dense(workload, rep) for rep in reports]
    phases = []
    energy = defaultdict(float)
    per_lane = []
    tier_bytes = []
    flops = 0.0
    delivery = {}
    for report, segments in zip(reports, by_lane):
        lane = _dynamic(report)
        for op in (op for part in segments for op in part if op.kind == "collective"):
            if op.models.get("collective", {}).get("schedule"):
                continue
            if op.name not in delivery:
                volume = sum(link["wire_bytes"] for link in op.collective_by_link.values())
                delivery[op.name] = network.price(RankExchange(dict.fromkeys(tp_pairs, volume)))
            charges = delivery[op.name]
            lane["on_die_delivery:dense_tp"] = lane.get("on_die_delivery:dense_tp", float()) + (
                sum(charges.delivery_energy_by_rank.values()) / len(tp_pairs))
        moved = defaultdict(float)
        for op in (op for segment in segments for op in segment):
            _fill(moved, op.bytes_by_level)
            flops += op.flops * copies
        per_lane.append(dict(lane))
        tier_bytes.append(dict(moved))
        _fill(energy, lane, copies)
    for group in zip(*by_lane):
        # A TP collective in otherwise dense work is also a dependency barrier.
        steps = []
        for segment in group:
            rank_steps = [0.0]
            index = 0
            while index < len(segment):
                op = segment[index]
                wire = segment[index + 1] if index + 1 < len(segment) else None
                if wire is not None and wire.kind == "collective":
                    receive_index = index + 2
                    destination = segment[receive_index] if receive_index < len(segment) else None
                    if (op.name != f"{wire.name}.send" or destination is None
                            or destination.name != f"{wire.name}.receive"):
                        raise EvaluationError(f"{FIELD}: {wire.name} needs adjacent source and destination storage service")
                    rank_steps += [op.time_s + delivery[wire.name].seconds + destination.time_s, 0.0]
                    index = receive_index + 1
                else:
                    if op.kind == "collective":
                        raise EvaluationError(f"{FIELD}: {op.name} needs source storage service")
                    rank_steps[-1] += op.time_s
                    index += 1
            steps.append(rank_steps)
        phases.append(sum(max(ready) for ready in zip(*steps, strict=True)))
    return phases, energy, per_lane, tier_bytes, flops



class Diagnostics:
    def __init__(self, reports):
        self.warnings = set()
        self.completion = {}
        self.missing_energy = set()
        self.failures = set()
        self.clock_limits = set()
        self.min_clocks = {}
        self.min_factor = 1.0
        for report in reports:
            self.add(report)

    def add(self, report):
        if (completion := report.memory_completion) is not None:
            # Local programs are memoized. Report the union over each distinct
            # priced shape, including those visited by the support envelope,
            # with each rank report's local memory and collective sides.
            stages = completion_stages(completion)
            key = json.dumps(stages, sort_keys=True)
            self.completion[key] = {**stages, "added_kernel_s": float()}
        self.missing_energy.update(report.missing_energy)
        self.missing_energy.update(report.metric_coverage.get("step_energy", ()))
        self.warnings.update(report.warnings)
        self.failures.update(report.infeasibility_reasons)
        self.clock_limits.update(report.clock_limited_by)
        self.min_factor = min(self.min_factor, min((op.clock_factor for op in report.ops
                                                    if op.clock_factor is not None), default=_RANK.chips))
        for unit, clock in report.min_clock_ghz.items():
            self.min_clocks[unit] = min(self.min_clocks.get(unit, clock), clock)


def _memoized_local(evaluate, hardware, workload, reports, probabilities, options, diagnostics, reservations,
                    site_rules):
    from noblewoods.backends import native_registrations as native_backends
    from noblewoods.fixed_plan import product_active, product_profile
    from noblewoods.mappers import native_registrations as native_mappers

    homes = [{res.tensor: res.level for res in report.residency} for report in reports]
    amounts = [{res.tensor: res.charged_bytes for res in report.residency} for report in reports]

    @lru_cache(maxsize=_LOCAL_PHASE_CACHE_SIZE)
    def price(site_number, lane, phase, rows, local_rows):
        site = workload.expert_program[site_number]
        identities = {}
        ops = site.operations(phase, rows, local_rows, lane=lane, identities=identities)
        if not ops:
            return LocalCost(0.0, {}, {}, 0.0, 0.0)
        probs = probabilities[site_number].inclusion
        touched = [0] * site.spec.n_experts
        for i, n in zip(site.owned_experts(lane), rows):
            touched[i] = int(n > 0)
        banks = site.bank_data(lane, probs, touched)
        rank = _rank_work(workload, ops, banks, named_network=bool(hardware.system.collective_hierarchy.get("levels")))
        if identities:
            rank.meta["operation_experts"] = identities
        rank, _, _ = prepare_placement(rank, (), partition_banks=tuple(banks))
        tensors = rank.tensors()
        if missing := tensors.keys() - homes[lane].keys():
            raise EvaluationError(f"{FIELD}: {site.application} {phase} has no reserved home for {min(missing)}")
        pinned = {name: homes[lane][name] for name in tensors}
        present = defaultdict(float)
        for name, level in pinned.items():
            present[level] += amounts[lane][name]
        peer = {level.name: max(0, level.used_bytes - present[level.name]) for level in reports[lane].levels}
        local_options = options
        if options.get("_mapping_rules") is not None:
            local_options = {**options, "_mapping_rules": site_rules.get(site.application, ()) if identities else ()}
        with product_profile(("expert outcome", site_number, lane, phase, rows, local_rows), nested=True):
            report = evaluate(hardware, rank, **local_options, pin=pinned, _pool_reserved_bytes=peer)
        diagnostics.add(report)
        for tier in report.levels:
            old = reservations[lane][tier.name]
            old["staging_bytes"] = max(old["staging_bytes"], tier.reserved_staging_bytes)
            old["scratch_bytes"] = max(old["scratch_bytes"], tier.reserved_scratch_bytes)
            busy = (peer[tier.name] + tier.used_bytes, tier.reserved_staging_bytes, tier.reserved_scratch_bytes)
            if sum(busy) > old["required_bytes"]:
                old["required_bytes"] = sum(busy)
                old["binding_reservation"] = busy
        return _local_cost(report, ops)

    mapper = options.get("mapper")
    native_mapper = mapper is None or type(mapper) is str or (
        type(mapper) is dict and all(type(key) is str and type(value) is str for key, value in mapper.items())
    )
    if (product_active() or options.get("_mapping_selection") is not None or not native_mapper
            or not native_backends() or not native_mappers()):
        return price

    def local(site_number, lane, phase, rows, local_rows):
        # These phases touch only staging buffers. Pack uses the installed
        # source shape, and each endpoint uses only its remote copy count.
        if phase == "pack":
            rows, local_rows = (), 0
        elif phase in ("unpack", "dispatch_send", "return_receive"):
            rows = ()
        elif phase in ("dispatch_receive", "return_send"):
            rows, local_rows = (sum(rows) - local_rows,), 0
        return price(site_number, lane, phase, rows, local_rows)

    return local


def _record_exchange(exchange, name, values, mass):
    for (fabric, src, dst), amount in exchange.wire_bytes.items():
        values[name, "links", fabric, src, dst] += amount * mass
    for rank, amount in exchange.injected_by_rank.items():
        values[name, "injection", rank] += amount * mass
    for rank, amount in exchange.ejected_by_rank.items():
        values[name, "ejection", rank] += amount * mass
    for fabric, amount in exchange.wire_by_fabric.items():
        values[name, "wire", fabric] += amount * mass
    for switch, amount in exchange.switch_buffer_bytes.items():
        values[name, "switch_bytes", switch] += amount * mass
    values[name, "service"] += exchange.service_seconds * mass
    values[name, "propagation"] += exchange.propagation_seconds * mass
    if exchange.binding is not None:
        values[name, "limiting_service", exchange.binding] += mass


def _check_sample_envelope(site_number, site, network, ep, replicas, local, static, cap, failures, switch_peak,
                           pairs):
    unverified = []
    mapper_phases = (*LOCAL_PHASES, *ENDPOINT_PHASES) if pairs and network.require_delivery else LOCAL_PHASES
    local_seconds = {phase: [] for phase in mapper_phases}
    local_energy = {phase: [] for phase in mapper_phases}
    for lane, shapes in enumerate(local_shapes(site, ep)):
        if shapes is None:
            unverified.append(f"{site.application} EP lane {lane}: reachable mapper shapes exceed the certification budget")
            continue
        diagonals = sorted({diagonal for _, diagonal in shapes})
        phases = {"pack": [((), n) for n in diagonals], "experts": sorted(shapes),
                  "unpack": [((), n) for n in diagonals]}
        for phase in mapper_phases:
            inputs = phases.get(phase, sorted(shapes))
            seconds, energy = [], []
            for rows, diagonal in inputs:
                try:
                    cost = local(site_number, lane, phase, rows, diagonal)
                    seconds.append(cost.seconds)
                    energy.append(math.fsum(cost.energy.values()))
                except CapacityError as exc:
                    failures.add(f"{FIELD}: {site.application} EP lane {lane} exceeds capacity "
                                 f"at an admissible {phase} shape: {exc}")
            if seconds:
                local_seconds[phase].append((min(seconds), max(seconds)))
                local_energy[phase].append((min(energy), max(energy)))
    local_complete = not unverified and not failures
    max_rows_per_pair = site.source_tokens * min(site.spec.top_k, site.experts_per_rank)
    exchange_seconds, exchange_energy = [], []
    for name, row_bytes in (("dispatch", site.dispatch_row_bytes), ("return", site.row_bytes)):
        reverse = name == "return"
        paths = [(dst, src) for src, dst in pairs] if reverse else pairs
        if local_complete:
            # Service and energy grow monotonically with each pair's bytes.
            # Different pair maxima need not be attainable in the same draw.
            upper_bytes = dict.fromkeys(paths, max_rows_per_pair * row_bytes)
            exchange = network.price(RankExchange(upper_bytes))
            exchange_seconds.append(exchange.seconds)
            exchange_energy.extend(exchange.energy_by_rank.values())
            exchange_energy.extend(exchange.energy_by_switch.values())
            exchange_energy.extend(exchange.delivery_energy_by_rank.values())
        if cap is not None:
            for rank, power in network.endpoint_power_bound(paths).items():
                if power + static[rank] > cap:
                    unverified.append(f"{site.application} rank {rank}: reachable {name} links bound power at "
                                      f"{power + static[rank]:.6g} W against a {cap:g} W cap")
        for switch, required in network.switch_buffer_bound(pairs, site, row_bytes, reverse=reverse).items():
            switch_peak[name, switch] = required
            capacity = network.switches[switch.split("-", 1)[0]].buffer_bytes
            if required > capacity:
                unverified.append(f"{site.application} {name}: reachable routes bound {switch} buffer at "
                                  f"{required:g} B against {capacity:g} B installed")
    if not local_complete:
        return unverified, None, None
    seconds = (math.fsum(max(low for low, _ in lanes) for lanes in local_seconds.values()),
               math.fsum([*exchange_seconds, *(max(high for _, high in lanes) for lanes in local_seconds.values())]))
    copies = site.expert_tp * replicas
    energy = (math.fsum(low * copies for lanes in local_energy.values() for low, _ in lanes),
              math.fsum([*exchange_energy, *(high * copies for lanes in local_energy.values() for _, high in lanes)]))
    return unverified, seconds, energy

def _route_layer(site_number, site, network, ep, replicas, local, static, cap, failures, *, price_energy=True):
    if cap is not None:
        # Headroom subtracts the much larger idle draw from the cap before
        # allocating link power. Allow the cap's rounding at equality.
        cap = math.nextafter(cap, math.inf)
    settings = site.context.opt.expert_routing
    group_size = ep * site.expert_tp
    tokens = site.source_tokens * group_size
    exact = site.law.exact(tokens, replicas)
    rng = random.Random(f"{settings.seed}:{site.layer}:{site.application}:outcomes")
    samples = exact if exact is not None else (
        (tuple(site.law.group(rng, tokens) for _ in range(replicas)), 1.0)
        for _ in range(settings.max_samples))
    n_ranks = group_size * replicas
    pairs = reachable_pairs(site, ep, replicas)
    for src, dst in pairs:
        # Validate both directions across the declared support, including unsampled routes.
        network.path(src, dst)
        network.path(dst, src)
    mapper_phases = (*LOCAL_PHASES, *ENDPOINT_PHASES) if pairs and network.require_delivery else LOCAL_PHASES
    phases = defaultdict(float)
    energy = defaultdict(float)
    values = defaultdict(float)
    executed = defaultdict(lambda: defaultdict(dict))
    switch_peak = defaultdict(float)
    switch_energy = defaultdict(float)
    switch_phase_energy = defaultdict(float)
    power_lower, power_upper = defaultdict(float), defaultdict(float)
    unverified = set()
    seconds, peak, routed_energy = Moment(), Moment(), Moment()
    converged = False
    coverage = None
    time_interval = energy_interval = None
    minimum_seconds, maximum_seconds, maximum_energy = math.inf, 0.0, 0.0
    if exact is None:
        coverage = OutcomeCoverage(site.law)
        gaps, time_extrema, energy_extrema = _check_sample_envelope(
            site_number, site, network, ep, replicas, local, static, cap, failures, switch_peak, pairs)
        unverified.update(gaps)
    for count, (groups, mass) in enumerate(samples, 1):
        matrix, rows = assignments(groups, ep, site.experts_per_rank, site.expert_tp, site.layout)
        dispatch = network.price(RankExchange({pair: amount * site.dispatch_row_bytes for pair, amount in matrix.items()}))
        returned = network.price(RankExchange({(dst, src): amount * site.row_bytes for (src, dst), amount in matrix.items()}))
        step_energy = []
        timings = {"dispatch": dispatch.seconds, "return": returned.seconds}
        for name, exchange in (("dispatch", dispatch), ("return", returned)):
            _record_exchange(exchange, name, values, mass)
            for rank, joules in exchange.energy_by_rank.items():
                energy[f"interconnect:{name}"] += joules * mass
                values["rank_energy", rank] += joules * mass
                step_energy.append(joules)
            for switch, joules in exchange.energy_by_switch.items():
                switch_energy[switch] += joules * mass
                switch_phase_energy[f"interconnect:{name}"] += joules * mass
                step_energy.append(joules)
            context = f"{FIELD}: {site.application} during {name}"
            for switch, required in exchange.switch_buffer_bytes.items():
                switch_peak[name, switch] = max(switch_peak[name, switch], required)
                capacity = network.switches[switch.split("-", 1)[0]].buffer_bytes
                if required > capacity:
                    failures.add(f"{context}: {switch} requires {required:g} B of forwarding buffer, "
                                 f"but only {capacity:g} B is installed")
            delivery_j = exchange.delivery_energy_by_rank
            values[name, "delivery_service"] += exchange.delivery_seconds * mass
            values[name, "delivery_energy"] += sum(delivery_j.values()) * mass
            for rank, joules in delivery_j.items():
                energy[f"on_die_delivery:{name}"] += joules * mass
                values["rank_energy", rank] += joules * mass
                step_energy.append(joules)
            check_exchange_power(exchange, static, cap, context, failures)
            if hasattr(network, "switch_power_failures"):
                failures.update(network.switch_power_failures(exchange, context))
            if exchange.active_seconds:
                for rank, upper in exchange.endpoint_energy_upper_bound_j.items():
                    lower = exchange.endpoint_energy_lower_bound_j.get(rank, 0.0)
                    power_lower[name, rank] = max(power_lower[name, rank], static[rank] + lower / exchange.active_seconds)
                    high = static[rank] + upper / exchange.active_seconds
                    power_upper[name, rank] = max(power_upper[name, rank], high)
        for name in mapper_phases:
            costs = []
            for rank, expert_rows in enumerate(rows):
                shape = expert_rows if name not in ("pack", "unpack") else ()
                cost = local(site_number, rank % group_size // site.expert_tp, name, shape, matrix[rank, rank])
                costs.append(cost.seconds)
                for op_name, fingerprint, record in cost.mapping:
                    variant = executed[rank][op_name].setdefault(fingerprint, [record, 0.0])
                    variant[1] += mass
                if name in ENDPOINT_PHASES:
                    values[name, "storage", rank] += cost.storage_bytes * mass
                values["rank_busy", rank] += cost.seconds * mass
                values["rank_flops", rank] += cost.flops * mass
                values["rank_gemm_flops", rank] += cost.expert_gemm_flops * mass
                _fill(energy, cost.energy, mass)
                step_energy.extend(cost.energy.values())
                values["rank_energy", rank] += sum(cost.energy.values()) * mass
                for tier, amount in cost.tier_bytes.items():
                    values["tier_bytes", rank, tier] += amount * mass
            if name in ENDPOINT_PHASES:
                exchange, _, _ = name.partition("_")
                timings[exchange] += max(costs)
                values[name, "storage_service"] += max(costs) * mass
            else:
                timings[name] = max(costs)
        _fill(phases, timings, mass)
        for rank, expert_rows in enumerate(rows):
            values["assignments", rank] += sum(expert_rows) * mass
            values["distinct", rank] += sum(n != 0 for n in expert_rows) * mass
            for i, n in enumerate(expert_rows):
                values["expert_rows", rank, i] += n * mass
                if n:
                    values["fetches", rank, i] += mass
        for (src, dst), n in matrix.items():
            values["matrix", src, dst] += n * mass
        measured_seconds, measured_energy = math.fsum(timings.values()), math.fsum(step_energy)
        minimum_seconds = min(minimum_seconds, measured_seconds)
        maximum_seconds = max(maximum_seconds, measured_seconds)
        maximum_energy = max(maximum_energy, measured_energy)
        seconds.add(measured_seconds, mass)
        routed_energy.add(measured_energy, mass)
        peak.add(max(map(sum, rows)), mass)
        if coverage is None:
            continue
        coverage.add(groups, measured_seconds, measured_energy)
        if count == settings.max_samples or (count >= settings.min_samples and count & (count - 1) == 0):
            if time_extrema is not None:
                time_interval = coverage.mean_interval(time_extrema, 1)
                energy_interval = coverage.mean_interval(energy_extrema, 2)
            converged = (within_target(seconds.mean, seconds.se, time_interval, settings.relative_se)
                         and (not price_energy or within_target(
                             routed_energy.mean, routed_energy.se, energy_interval, settings.relative_se)))
            if converged:
                break

    scale = 1 / seconds.mass
    phases = {name: phases[name] * scale for name in PHASES}
    energy = {name: amount * scale for name, amount in energy.items()}
    ranks = [{
        "rank": rank, "ep_rank": rank % group_size // site.expert_tp, "ep_group": rank // group_size,
        "expert_tp_shard": rank % site.expert_tp,
        "token_owner_count": site.source_tokens,
        "expected_assignments": values["assignments", rank] * scale,
        "expected_distinct_experts": values["distinct", rank] * scale,
        "expected_rows_by_expert": {str(expert): values["expert_rows", rank, i] * scale
                                    for i, expert in enumerate(site.owned_experts(rank % group_size // site.expert_tp))},
        "expected_fetches_by_expert": {str(expert): values["fetches", rank, i] * scale
                                       for i, expert in enumerate(site.owned_experts(rank % group_size // site.expert_tp))},
        "expected_local_busy_s": values["rank_busy", rank] * scale,
        "expected_local_flops": values["rank_flops", rank] * scale,
        "expected_expert_gemm_flops": values["rank_gemm_flops", rank] * scale,
        "expected_dynamic_energy_j": values["rank_energy", rank] * scale,
        "expected_bytes_by_tier": {key[2]: amount * scale for key, amount in values.items()
                                   if key[:2] == ("tier_bytes", rank)},
    } for rank in range(n_ranks)]
    for rank, row in enumerate(ranks):
        if rank not in executed:
            continue
        results = {}
        for name, variants in sorted(executed[rank].items()):
            records = [{**record, "expected_invocations_per_microbatch": mass * scale,
                        "expected_instances_per_microbatch": mass * scale * record["instances"]}
                       for _, (record, mass) in sorted(variants.items())]
            modes = {record["mode"] for record in records}
            results[name] = {"kind": records[0]["kind"], "rank": rank, "operation": name,
                             "mode": next(iter(modes)) if len(modes) == 1 else "conditional",
                             "variants": records}
        row["operation_coverage"] = results
    if exact is not None:
        time_interval = (seconds.mean, seconds.mean)
        energy_interval = (routed_energy.mean, routed_energy.mean)
        time_extrema = (minimum_seconds, maximum_seconds)
        energy_extrema = (0.0, maximum_energy)
    if cap is not None:
        for (phase, rank), upper in power_upper.items():
            if power_lower[phase, rank] <= cap < upper:
                unverified.add(f"{site.application} rank {rank} during {phase}: {upper:.6g} W is possible against "
                               f"a {cap:g} W package power limit; declare the endpoint energy split")
    return {
        "physical_layer": site.layer, "law": site.law.name,
        "token_assumption": ("measured ordered tokens within each EP group; independent groups" if site.law.joint_tokens
                             else "independent tokens with a common law at all source ranks"),
        "tokens_per_microbatch": tokens * replicas, "top_k": site.spec.top_k,
        "microbatches": site.context.mb, "rank_layout": ranks,
        "expert_tp": site.expert_tp, "dense_replicas_per_ep_group": site.span, "expert_dp_groups": replicas,
        "expected_peak_assignments": peak.mean,
        "peak_assignments_standard_error": 0.0 if exact is not None else peak.se,
        "expected_assignments_matrix": [[values["matrix", src, dst] * scale for dst in range(n_ranks)]
                                        for src in range(n_ranks)],
        "expected_expert_shard_rows_system": tokens * replicas * site.spec.top_k * site.expert_tp,
        "buffer_bytes_per_rank": {tensor.name: tensor.bytes for tensor in site.buffers},
        "expected_phase_seconds": phases, "expected_seconds": seconds.mean,
        "mean_service_upper_bound_s": time_interval[1] if time_interval else None,
        "mean_service_interval_s": time_interval,
        "mean_dynamic_energy_interval_j": energy_interval,
        "outcome_service_interval_s": time_extrema,
        "outcome_dynamic_energy_upper_bound_j": energy_extrema[1] if energy_extrema else None,
        "expected_dynamic_energy_j": routed_energy.mean,
        "expected_switch_energy_j": {switch: joules * scale for switch, joules in switch_energy.items()},
        "expected_switch_energy_by_phase_j": {phase: joules * scale for phase, joules in switch_phase_energy.items()},
        "estimate": {"method": "exact" if exact is not None else "seeded Monte Carlo",
                     "outcomes": count, "seed": None if exact is not None else settings.seed,
                     "standard_error_s": 0.0 if exact is not None else seconds.se,
                     "energy_standard_error_j": 0.0 if exact is not None else routed_energy.se,
                     "uncredited_probability_upper_bound": coverage.missed_mass_upper() if coverage is not None else 0.0,
                     "relative_se_target": settings.relative_se, "converged": exact is not None or converged},
        "network": {name: {
            "row_bytes": site.dispatch_row_bytes if name == "dispatch" else site.row_bytes,
            "expected_link_bytes": [{"fabric": key[2], "from": key[3], "to": key[4], "bytes": value * scale}
                                    for key, value in values.items() if key[:2] == (name, "links")],
            "expected_wire_bytes_by_fabric": {key[2]: value * scale for key, value in values.items()
                                              if key[:2] == (name, "wire")},
            "expected_payload_bytes": sum(values[name, "injection", i] * scale for i in range(n_ranks)),
            "expected_injected_bytes_by_rank": [values[name, "injection", i] * scale for i in range(n_ranks)],
            "expected_ejected_bytes_by_rank": [values[name, "ejection", i] * scale for i in range(n_ranks)],
            "binding_service_probability": {key[2]: value * scale for key, value in values.items()
                                            if key[:2] == (name, "limiting_service")},
            "expected_service_s": values[name, "service"] * scale,
            "expected_propagation_s": values[name, "propagation"] * scale,
            "endpoint_delivery": {
                "expected_storage_read_bytes_by_rank": [values[f"{name}_send", "storage", i] * scale
                                                        for i in range(n_ranks)],
                "expected_storage_write_bytes_by_rank": [values[f"{name}_receive", "storage", i] * scale
                                                         for i in range(n_ranks)],
                "expected_on_die_tx_bytes_by_rank": [values[name, "injection", i] * scale for i in range(n_ranks)],
                "expected_on_die_rx_bytes_by_rank": [values[name, "ejection", i] * scale for i in range(n_ranks)],
                "expected_send_storage_service_s": values[f"{name}_send", "storage_service"] * scale,
                "expected_receive_storage_service_s": values[f"{name}_receive", "storage_service"] * scale,
                "expected_on_die_service_s": values[name, "delivery_service"] * scale,
                "expected_on_die_energy_j": values[name, "delivery_energy"] * scale,
            },
            "observed_rank_power_bounds_w": {
                str(rank): [power_lower[name, rank], upper]
                for (phase, rank), upper in power_upper.items() if phase == name},
            "switch_forwarding": {
                switch: {"expected_bytes": values[name, "switch_bytes", switch] * scale,
                         "buffer_required_bytes_bound": required,
                         "buffer_capacity_bytes": network.switches[switch.split("-", 1)[0]].buffer_bytes}
                for (phase, switch), required in switch_peak.items() if phase == name},
        } for name in ("dispatch", "return")},
    }, energy, sorted(unverified)


def _without_energy(joint):
    return {
        **joint, "system_energy_j": None, "system_energy_by_component_j": None, "external_switch_energy_j": None,
        "mean_system_energy_interval_j": None, "step_dynamic_energy_upper_bound_j": None,
        "power_scope": "Energy and power are unavailable with the declared inputs",
        "ranks": [{**rank, "energy_j": None} for rank in joint["ranks"]],
        "links": {name: {**link, "energy_pj_per_bit": None} for name, link in joint["links"].items()},
        "layers": {
            name: {**layer, "expected_dynamic_energy_j": None,
                   "mean_dynamic_energy_interval_j": None,
                   "outcome_dynamic_energy_upper_bound_j": None,
                   "expected_switch_energy_j": dict.fromkeys(layer["expected_switch_energy_j"]),
                   "expected_switch_energy_by_phase_j": dict.fromkeys(layer["expected_switch_energy_by_phase_j"]),
                   "rank_layout": [{**rank, "expected_dynamic_energy_j": None} for rank in layer["rank_layout"]],
                   "network": {phase: {**values, "observed_rank_power_bounds_w": None,
                                       **({"endpoint_delivery": {**values["endpoint_delivery"],
                                                                 "expected_on_die_energy_j": None}}
                                          if "endpoint_delivery" in values else {})}
                               for phase, values in layer["network"].items()},
                   "estimate": {**layer["estimate"], "energy_standard_error_j": None}}
            for name, layer in joint["layers"].items()
        },
    }


def evaluate_experts(evaluate, hardware, workload, options):
    from noblewoods.clock_domains import run_time_traffic
    from noblewoods.memory_pricing import compiled_rank_routes

    # The router assigns experts at run time, so the installed crossings serve every assignment.
    with run_time_traffic("expert routing"), compiled_rank_routes():
        return _evaluate_experts(evaluate, hardware, workload, options)


def _evaluate_experts(evaluate, hardware, workload, options):
    collective = _validate_scope(hardware, workload, options)
    hardware = scope_exchange(hardware)
    named = hardware.system.collective_hierarchy.get("levels")
    if hardware.system.collective_hierarchy and not named:
        from noblewoods.fabric_collectives import register

        register()
    chips = workload.meta["chips"]
    ep = workload.meta["parallelism"]["ep"]
    site_rules = {}
    dense_rules, installed_mappings = None, {}
    mapper_options = options.get("mapper_options") or {}
    if "constraints" in mapper_options:
        from noblewoods.mapping_control import compile_expert_mapping, parse_mapping_rules

        workload, site_rules, dense_rules, installed_mappings = compile_expert_mapping(
            workload, hardware, options.get("_mapping_rules") or parse_mapping_rules(mapper_options["constraints"]),
            options.get("_mapping_pool"),
            fmt_fallback=options.get("fmt_fallback"), unit_for=options.get("unit_for"))
    tp = workload.meta["parallelism"]["tp"]
    expert_tp = workload.expert_program[0].expert_tp
    group_size = ep * expert_tp
    replicas = chips // group_size
    copies_per_ep_rank = replicas * expert_tp
    if chips > hardware.system.chips:
        raise EvaluationError(f"{FIELD}: {chips} active ranks exceed the {hardware.system.chips} installed ranks")
    if named:
        from noblewoods.network_exchange import PackageExchange

        network = PackageExchange(hardware, chips, options["include_latency"], options["exclude_terms"])
        hardware = replace(hardware, system=replace(hardware.system, collective_hierarchy={
            **hardware.system.collective_hierarchy, "representative_rank_only": True,
        }))
    else:
        network = ExpertFabric(hardware, chips, enabled=group_size > 1 or tp > 1,
                               include_latency=options["include_latency"], require_delivery=True)
    network.validate_tensor_groups(tp)
    tp_pairs = [(start + src, start + dst) for start in range(0, chips, tp)
                for src, dst in ((0, 1), (1, 0))] if tp > 1 else []
    for pair in tp_pairs:
        network.path(*pair)
    probabilities = []
    by_physical_layer = {}
    context = workload.expert_program[0].context
    settings = context.opt.expert_routing
    for site in workload.expert_program:
        if site.law.joint_tokens:
            # Validate the admitted shape before mapping or placing any buffers.
            site.law.exact(site.source_tokens * group_size, replicas)
        tokens = site.source_tokens * group_size
        key = (site.layer, tokens)
        if key not in by_physical_layer:
            by_physical_layer[key] = placement_estimate(site.law, tokens, settings,
                                                        f"{settings.seed}:{site.layer}:placement")
        probabilities.append(by_physical_layer[key])

    rules = options["placement"] or ()
    pin = options["pin"]
    local_options = {**options, "placement": None, "chips": None, "comm_overlap": False, "floor_boundary": None,
                     "_exclude_collective_latency": not options["include_latency"],
                     "exclude_terms": (*options["exclude_terms"], "thermal"), "assumption_sensitivity": False,
                     "backends": {**(options["backends"] or {}), "collective": collective}}
    for name in ("_expert_preferred", "_pool_reserved_bytes"):
        local_options.pop(name)
    if dense_rules is not None:
        local_options["_mapping_rules"] = dense_rules
    # The schedule composes a safe instantaneous budget on each rank. The local
    # evaluator applies it at kernel granularity; the fabric checks each exchange.
    if hardware.package.power_limit_w is not None:
        hardware = replace(hardware, package=replace(hardware.package, power_limit_scope="kernel"))
    reports = _envelope(hardware, workload, rules, probabilities, ep, evaluate, local_options)
    # The rank envelope supplies the report's default sensitivities. Outcome
    # phases contribute costs and feasibility, so skip their sensitivity trials.
    local_options = {**local_options, "provenance": False, "_compute_defaults": False}
    local_options.pop("pin")
    diagnostics = Diagnostics(reports)
    warnings = diagnostics.warnings
    failures = diagnostics.failures
    reservations = [{tier.name: {"resident_bytes": tier.used_bytes, "staging_bytes": tier.reserved_staging_bytes,
                                 "scratch_bytes": tier.reserved_scratch_bytes, "capacity_bytes": tier.capacity_bytes,
                                 "required_bytes": tier.used_bytes + tier.reserved_staging_bytes + tier.reserved_scratch_bytes,
                                 "binding_reservation": (tier.used_bytes, tier.reserved_staging_bytes,
                                                         tier.reserved_scratch_bytes)}
                     for tier in rep.levels} for rep in reports]
    local = _memoized_local(evaluate, hardware, workload, reports, probabilities, local_options,
                            diagnostics, reservations, site_rules)
    dense, energy, dense_energy, dense_tier_bytes, flops = _dense_costs(workload, reports, copies_per_ep_rank, network, tp_pairs)
    dense_j = math.fsum(energy.values())
    static = [sum(v for k, v in report.energy_by_component.items()
                  if k.partition(":")[0] in ("clock", "static") and k != "static:package_network")
              / report.step_time_s for report in reports for _ in range(expert_tp)] * replicas
    if named:
        static = [value + network.rank_idle_w for value in static]
        static.extend([max(static)] * (hardware.system.chips - chips))
    cap = hardware.package.power_limit_w if "power_limit" not in options["exclude_terms"] else None
    if cap is not None:
        cap -= options.get("_board_power_reserve_w", float())
    phases = defaultdict(float, dense=sum(dense))
    switch_components = defaultdict(float)
    by_layer = {}
    local_coverage = {}
    unverified = []
    if cap is not None and tp > 1:
        for rank, power in network.endpoint_power_bound(tp_pairs).items():
            if power + static[rank] > math.nextafter(cap, math.inf):
                unverified.append(f"{FIELD}: dense TP endpoints on rank {rank} bound power at "
                                  f"{power + static[rank]:.6g} W against a {cap:g} W cap")
    precision_reasons = []
    estimate_variance = 0.0
    price_energy = not (diagnostics.missing_energy or network.missing_energy)
    for i, (site, estimate) in enumerate(zip(workload.expert_program, probabilities)):
        layer, charges, gaps = _route_layer(i, site, network, ep, replicas, local, static, cap, failures,
                                           price_energy=price_energy)
        unverified.extend(gaps)
        layer["inclusion_probabilities"] = estimate.inclusion
        layer["placement_expected_distinct_by_expert"] = estimate.occupancy
        layer["placement_probability_draws"] = estimate.inclusion_draws
        layer["placement_inclusion_standard_errors"] = estimate.inclusion_se
        layer["placement_occupancy_standard_errors"] = estimate.occupancy_se
        layer["placement_distinct_standard_error"] = estimate.distinct_se
        layer["placement_estimate"] = {
            "method": "seeded Monte Carlo" if estimate.groups else "exact",
            "groups": estimate.groups, "seed": settings.seed if estimate.groups else None,
            "converged": estimate.converged, "relative_se_target": settings.relative_se,
            "scope": ("placement uses sampled inclusion and occupancy; tier choices may vary with the seed"
                      if estimate.groups else "placement uses exact inclusion and occupancy"),
        }
        if not estimate.converged:
            precision_reasons.append(f"{FIELD}: {site.application} sampled placement has no certified inclusion "
                                     "and occupancy precision")
        positions = {bank.name for bank in site.banks}
        for rank in layer["rank_layout"]:
            resident = defaultdict(float)
            tier_by_expert = defaultdict(dict)
            for record in reports[rank["ep_rank"]].residency:
                bank, _, expert = record.tensor.rpartition("#expert=")
                if bank in positions:
                    resident[record.level] += record.bytes
                    tier_by_expert[expert][bank.rsplit(".", 1)[-1]] = record.level
            rank["expert_resident_bytes_by_tier"] = dict(resident)
            rank["expert_tiers"] = dict(tier_by_expert)
            if site.layout is not None:
                rank["owned_experts"] = site.owned_experts(rank["ep_rank"])
                key = site.application, rank["ep_rank"]
                decisions = {name: {**decision} for name, decision in installed_mappings.get(key, {}).items()}
                for name, decision in decisions.items():
                    if rank["expected_rows_by_expert"][str(decision["expert"])]:
                        decision["outcome"] = "grouped execution"
                    variants = rank.get("operation_coverage", {}).get(name, {}).get("variants", ())
                    observed = [row["selected_plan"] for row in variants if "selected_plan" in row]
                    if observed:
                        decision.update(observed[0], outcome="executed")
                if decisions:
                    rank["expert_mapping"] = decisions
            for name, row in rank.get("operation_coverage", {}).items():
                local_coverage[f"{site.application}/rank/{rank['rank']}/{name}"] = {
                    **row, "microbatches": site.context.mb}
            flops += rank["expected_local_flops"] * site.context.mb
        by_layer[site.application] = layer
        _fill(phases, layer["expected_phase_seconds"], site.context.mb)
        _fill(energy, charges, site.context.mb)
        _fill(switch_components, layer["expected_switch_energy_by_phase_j"], site.context.mb)
        estimate_variance += (layer["estimate"]["standard_error_s"] * site.context.mb) ** 2
        if not layer["estimate"]["converged"]:
            quantities = "service and dynamic energy" if price_energy else "service"
            precision_reasons.append(f"{FIELD}: {site.application} sampled {quantities} "
                                     "lack a mean certificate within the requested precision")
    span = math.fsum(phases.values())
    idle_watts = sum(static)
    if any(static):
        energy["static"] += idle_watts * span
    if named:
        network_idle = reports[0].energy_by_component.get("static:package_network", float())
        energy["static:package_network"] = network_idle / reports[0].step_time_s * span
    system_components = defaultdict(float, energy)
    _fill(system_components, switch_components)
    system_energy = math.fsum(system_components.values())
    baseline = reports[0]
    ranks = [{"rank": rank, "ep_rank": rank % group_size // expert_tp, "ep_group": rank // group_size,
              "expert_tp_shard": rank % expert_tp,
              "capacity_by_tier": reservations[rank % group_size // expert_tp],
              "energy_j": (sum(dense_energy[rank % group_size // expert_tp].values()) + static[rank] * span
                           + sum(layer["rank_layout"][rank]["expected_dynamic_energy_j"] * layer["microbatches"]
                                 for layer in by_layer.values()))}
             for rank in range(chips)]
    summed_tier_bytes = defaultdict(float)
    for rank in ranks:
        moved = defaultdict(float, dense_tier_bytes[rank["ep_rank"]])
        for layer in by_layer.values():
            _fill(moved, layer["rank_layout"][rank["rank"]]["expected_bytes_by_tier"], layer["microbatches"])
        rank["expected_bytes_by_tier"] = dict(moved)
        _fill(summed_tier_bytes, moved)
        for tier, amount in rank["capacity_by_tier"].items():
            if amount["required_bytes"] > amount["capacity_bytes"]:
                failures.add(f"{FIELD}: rank {rank['rank']} exceeds memory tier {tier!r}")
    # Expert all-to-all stages time transfers between ranks, so they are the collective side.
    if wires := collective_completion(network.missing_latency, network.estimated_latency):
        diagnostics.completion["network"] = wires
    completion = completion_summary(diagnostics.completion.values())
    latency_missing = completion["missing"] if completion and options["include_latency"] else []
    if completion:
        completion["added_kernel_s"] = None
    missing_energy = sorted(diagnostics.missing_energy | network.missing_energy)
    if latency_missing:
        for layer in by_layer.values():
            for field in ("outcome_service_interval_s", "mean_service_interval_s", "mean_service_upper_bound_s"):
                layer[field] = None
        reason = "Physical completion unavailable: " + ", ".join(latency_missing)
        unverified.append(reason)
        precision_reasons.append(reason)
    if missing_energy and cap is not None:
        unverified.append("Package power unavailable: " + ", ".join(missing_energy))
    price_energy = price_energy and not missing_energy
    from noblewoods.backends import physical_design, physical_thermal

    from noblewoods.serving_thermal import assumed_boundary

    thermal_gap = physical_thermal(hardware)
    thermal_reason = "Routed rank, exchange and idle heat loads are not solved jointly."
    thermal_detail = baseline.thermal_detail
    # The local rank evaluations exclude the thermal term, so on the HotSpot path the assumed
    # package boundary applies only when the baseline still carries a solved junction margin.
    rank_heat_solved = isinstance(baseline.thermal_detail.get("margin_c"), (int, float))
    ignored_heat = (options.get("thermal_policy") or hardware.thermal.policy) == "ignore"
    if thermal_gap and rank_heat_solved:
        thermal_detail = assumed_boundary(thermal_reason, [baseline.thermal_detail])
    elif thermal_gap and ignored_heat:
        thermal_detail = {"model": "hotspot", "status": "counterfactual: thermal policy ignore",
                          "reason": "thermal_policy ignore: the routed ranks' package heat is not solved and no "
                                    "junction limit is checked."}
    elif thermal_gap:
        thermal_detail = {"model": "hotspot", "status": "unsolved routed rank heat",
                          "reason": "The routed ranks' package heat is not solved: the local rank evaluations "
                                    "exclude the thermal term, so no stage junction margin exists to state under "
                                    "the assumed package boundary."}
    elif physical_design(hardware):
        # The selected power-density model screens average die load only and
        # publishes the routed result on that basis.
        screened = (options.get("thermal_policy") or hardware.thermal.policy) != "ignore" and (
            hardware.thermal.max_w_per_mm2 is not None)
        thermal_detail = {**baseline.thermal_detail, "model": hardware.thermal.model or "w_per_mm2",
                          "status": "power-density screen" if screened else "unscreened: thermal policy ignore",
                          "reason": "Routed rank, exchange and idle heat loads have no joint thermal qualification."
                                    " Thermal basis: average die power density"
                          + (f" against {hardware.thermal.max_w_per_mm2:g} W/mm²." if screened else
                             ", not screened under thermal policy ignore.")}
    nominal_feasible = not failures and not unverified
    if thermal_detail.get("status") == "unsolved routed rank heat":
        unverified.append(thermal_detail["reason"])
    sampled = any(layer["estimate"]["method"] != "exact" for layer in by_layer.values())
    status = "infeasible" if failures else "unverified" if unverified else "feasible"
    sampled_placement = any(estimate.groups for estimate in probabilities)
    precision = "unverified" if precision_reasons else "converged" if sampled or sampled_placement else "exact"
    publish_rates = status == "feasible" and precision != "unverified"
    step_se = math.sqrt(estimate_variance)
    def step_interval(field):
        if latency_missing:
            return None, None
        intervals = [(layer[field], layer["microbatches"]) for layer in by_layer.values()]
        if any(interval is None for interval, _ in intervals):
            return None, None
        return tuple(math.fsum([phases["dense"], *(bounds[i] * count for bounds, count in intervals)])
                     for i in range(2))

    step_lower, step_bound = step_interval("outcome_service_interval_s")
    if step_bound is not None:
        # The mean and the bound sum service in different orders.
        step_bound = max(step_bound, span)
    mean_lower, mean_upper = step_interval("mean_service_interval_s")
    energy_intervals = [(layer["mean_dynamic_energy_interval_j"], layer["microbatches"])
                        for layer in by_layer.values()]
    mean_energy = (
        tuple(math.fsum([dense_j, idle_watts * mean_time, *(bounds[i] * count for bounds, count in energy_intervals)])
              for i, mean_time in enumerate((mean_lower, mean_upper)))
        if mean_lower is not None and all(bounds is not None for bounds, _ in energy_intervals) else None)
    dynamic_upper = (
        math.fsum([dense_j, *(layer["outcome_dynamic_energy_upper_bound_j"] * layer["microbatches"]
                              for layer in by_layer.values())]) if step_bound is not None else None)
    slo_margin = (max(0.0, step_bound - span)
                  if nominal_feasible and precision != "unverified" and step_bound is not None else None)
    joint = {"layers": by_layer, "ranks": ranks, "system_energy_j": system_energy,
             "system_energy_by_component_j": dict(system_components),
             "external_switch_energy_j": math.fsum(switch_components.values()),
             "mean_system_energy_interval_j": mean_energy, "step_dynamic_energy_upper_bound_j": dynamic_upper,
             "links": {name: {"topology": link.topology, "link": link.link, "ports_per_rank": link.links_per_chip,
                              "port_bandwidth_bytes_per_s": link.link_bandwidth_bytes_per_s,
                              "aggregate_rank_bandwidth_bytes_per_s": link.chip_bandwidth_bytes_per_s,
                              "one_way_latency_s": link.latency_us * US if link.latency_us is not None else None,
                              "energy_pj_per_bit": link.energy_pj_per_bit,
                              "endpoint_energy_split": asdict(network.splits[name]) if name in network.splits else None,
                              **({"switch_forwarding": asdict(network.switches[name])} if name in network.switches else {})}
                       for name, link in network.interconnects.items() if group_size > 1},
             "system_flops": flops, "expected_step_standard_error_s": step_se,
             "step_time_lower_bound_s": step_lower, "step_time_upper_bound_s": step_bound,
             "mean_step_time_interval_s": (mean_lower, mean_upper) if mean_lower is not None else None,
             "slo_service_margin_s": slo_margin,
             "sample_diagnostics_scope": ("Precision covers mean time and modeled dynamic energy. Other sampled "
                                          "expectations describe the draws, conditional on placement."),
             "scope": "barriers between pack, dispatch, expert, return and unpack phases",
             "missing_evidence": {"latency": latency_missing, "energy": missing_energy},
             "endpoint_delivery": ({"link": network.delivery.name,
                                    "bandwidth_bytes_per_s": network.delivery.bandwidth_bytes_per_s,
                                    "energy_pj_per_bit": network.delivery.energy_pj_per_bit,
                                    "latency_ns": network.delivery.latency_ns,
                                    "scope": "Port client at the striped bank controller. Source reads and destination writes "
                                             "complete within each exchange window using reserved rank storage."}
                                   if network.delivery else None),
             "power_scope": "local kernel cap plus rank endpoint power bounds during exchange service",
             "clock_scope": "minimum kernel clocks over mapped ranks and shapes" if sampled else
                            "minimum observed kernel clocks over ranks and evaluated outcomes",
             "network_energy_attribution": "declared split or accounting attribution to the sending or attached rank; "
                                           "switch forwarding charged separately",
             "capacity_scope": ("fixed full-top-k routing buffers; reachable mapper workspace checked where enumerable"
                                if sampled else "fixed full-top-k routing buffers; enumerated mapper workspace"),
             "feasibility_status": status, "unverified_reasons": unverified,
             "precision_status": precision, "precision_reasons": precision_reasons,
             "feasibility_scope": ("enumerated routing outcomes" if not sampled else
                                   "admissible local shapes and reachable exchange power bounds")}
    levels, residence = [], []
    joint["residency_rank_by_tier"] = {}
    for level in baseline.levels:
        # Use the same physical rank for the tier's capacity and tensor ledger.
        tier = level.name
        index = max(range(ep), key=lambda lane: reservations[lane][tier]["required_bytes"])
        amount = reservations[index][tier]
        joint["residency_rank_by_tier"][tier] = index * expert_tp
        occupied, staging, scratch = amount["binding_reservation"]
        resident = amount["resident_bytes"]
        records = [item for item in reports[index].residency if item.level == tier]
        residence.extend(records)
        levels.append(replace(level, used_bytes=resident, reserved_staging_bytes=staging,
                              reserved_scratch_bytes=scratch + occupied - resident,
                              n_tensors=sum(not item.is_transient for item in records),
                              bytes_moved=summed_tier_bytes[tier] / chips,
                              energy_j=energy.get(f"memory:{tier}", 0.0) / chips if price_energy else None))
    model_status = {**baseline.model_status, "schedule": {
        "model": joint["scope"], "status": "first-order-unvalidated"}}
    meta = {**workload.meta, "expert_outcome_work": {
        name: {"expected_expert_gemm_flops_by_rank": [rank["expected_expert_gemm_flops"] for rank in layer["rank_layout"]],
               "expected_rows_by_expert_by_rank": [rank["expected_rows_by_expert"] for rank in layer["rank_layout"]],
               "microbatches": layer["microbatches"]} for name, layer in by_layer.items()}}
    rank_mean_energy = math.fsum(rank["energy_j"] for rank in ranks) / chips
    persistent = tuple(tuple(record for record in report.residency
                             if not record.is_transient and (record.cls != "activation" or record.retained))
                       for report in reports)
    if not price_energy:
        joint = _withhold_joint_energy(joint, missing_energy)
    metric_coverage = coverage(hardware, missing_energy, include_idle="static_power" not in options["exclude_terms"])
    if missing_energy and not metric_coverage:
        metric_coverage = {field: missing_energy for field in ("step_energy", "board_power", "die_power", "power_density")}
    provenance = {**baseline.provenance, "workload_meta": meta}
    if local_coverage:
        provenance["operation_coverage"] = {**provenance.get("operation_coverage", {}), **local_coverage}
    fixed = deepcopy(baseline.fixed_operation_time)
    if fixed:
        for row in fixed.values():
            if row["status"] != "disabled":
                row["status"] = "incomplete"
                row["missing"] = sorted(set(row.get("missing", ())) | {"expert_routing.outcome_weighted_timing"})
                row["scope"] = "Local timing of the first rank envelope. Expected timing across routing outcomes is unresolved."
    report = replace(baseline, fixed_operation_time=fixed, chips=chips, metric_coverage=metric_coverage, batch_system=workload.meta["scenario"]["batch"], dp_replicas=chips // tp,
                   step_time_s=span, tokens_per_s=workload.tokens_per_step / span if publish_rates else None,
                   system_energy_j=system_energy if price_energy else None,
                   chip_energy_j=rank_mean_energy if price_energy else None,
                   tokens_per_j=workload.tokens_per_step / system_energy
                   if price_energy and publish_rates and system_energy > 0 else None,
                   j_per_token=system_energy / workload.tokens_per_step
                   if price_energy and publish_rates and workload.tokens_per_step else None,
                   power_w=rank_mean_energy / span if price_energy else None,
                   system_power_w=system_energy / span if price_energy else None,
                   time_by_component=dict(phases), levels=levels, residency=residence, warnings=sorted(warnings),
                   feasible=None if status == "unverified" else not failures, infeasibility_reasons=sorted(failures),
                   thermal_detail=thermal_detail,
                   provenance=provenance,
                   options={**baseline.options, "chips": chips, "placement": list(rules), "pin": pin or {}},
                   model_status=model_status, ops=[], dram_timing={}, memory_completion=completion,
                   missing_energy=tuple(missing_energy),
                   validation_status={"line": "Rank-resolved device model with outcome-weighted phase costs",
                                      "kernel_time_by_status": {}},
                   energy_by_component={k: v / chips for k, v in energy.items()} if price_energy else None,
                   idle_unused_levels_w=baseline.idle_unused_levels_w if price_energy else {},
                   unit_busy_s={},
                   host_issue_s=float(), gpu_busy_fraction=None, kernels_per_step=None, launch_overhead_s=float(),
                   effective_clock_ghz={}, min_clock_ghz=diagnostics.min_clocks,
                   clock_limited_by=sorted(diagnostics.clock_limits), throttle_factor=diagnostics.min_factor,
                   power_on_die_w=None, power_density_w_mm2=None,
                   physical_floor={"seconds": None, "reason": "The single-rank floor does not compose across expert barriers."},
                   pipeline={**baseline.pipeline, "stage_time_s": span, "token_latency_s": span,
                             "microbatches": workload.meta["parallelism"]["microbatches"]},
                   expert_routing=joint, expert_residency_by_lane=persistent)
    inputs = budget_inputs(hardware)
    study_options = {**options, "assumption_sensitivity": options["assumption_sensitivity"] and not product_repricing()}
    defaults = budget_effects(hardware, workload, study_options, evaluate, report, inputs)
    identifier = {**study_budget("identifier_bytes"), "value": context.expert_identifier_bytes}
    identifier["effect"] = {"wire_bytes_per_extra_id_byte": {
        name: row["network"]["dispatch"]["expected_payload_bytes"] / row["network"]["dispatch"]["row_bytes"]
        for name, row in by_layer.items()}}
    if study_options["assumption_sensitivity"]:
        identifier["effect"]["points"] = identifier_points(hardware, context, study_options, evaluate, report)
    report.expert_routing["default_assumptions"] = [identifier, *defaults]
    report.assumptions_used = [*report.assumptions_used, *[
        {**assumption, "path": f"expert_study.{assumption['name']}", "justification": assumption["basis"]}
        for assumption in report.expert_routing["default_assumptions"]]]
    return report


def _withhold_joint_energy(joint, missing):
    return {
        **joint, "system_energy_j": None, "system_energy_by_component_j": None, "external_switch_energy_j": None,
        "mean_system_energy_interval_j": None, "step_dynamic_energy_upper_bound_j": None,
        "power_scope": "Energy and power unavailable: " + ", ".join(missing),
        "ranks": [{**rank, "energy_j": None} for rank in joint["ranks"]],
        "links": {name: {**link, "energy_pj_per_bit": None} for name, link in joint["links"].items()},
        "layers": {
            name: {**layer, "expected_dynamic_energy_j": None,
                   "mean_dynamic_energy_interval_j": None,
                   "outcome_dynamic_energy_upper_bound_j": None,
                   "expected_switch_energy_j": dict.fromkeys(layer["expected_switch_energy_j"]),
                   "expected_switch_energy_by_phase_j": dict.fromkeys(layer["expected_switch_energy_by_phase_j"]),
                   "rank_layout": [{**rank, "expected_dynamic_energy_j": None} for rank in layer["rank_layout"]],
                   "network": {phase: {**values, "observed_rank_power_bounds_w": None,
                                       **({"endpoint_delivery": {**values["endpoint_delivery"],
                                                                 "expected_on_die_energy_j": None}}
                                          if "endpoint_delivery" in values else {})}
                               for phase, values in layer["network"].items()},
                   "estimate": {**layer["estimate"], "energy_standard_error_j": None}}
            for name, layer in joint["layers"].items()
        },
    }

"""Physical rank placement, routed collectives and stage accounting on declared meshes."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import fsum
from typing import Any

from noblewoods.clock_domains import link_handoff_charges, link_handoffs
from noblewoods.fixed_plan import product_pricing
from noblewoods.marginal_trace import total, tracing
from noblewoods.backends import _register_native_collective
from noblewoods.backends.builtin import default_dims, ring_sent_bytes
from noblewoods.evaluate import BITS_PER_BYTE, INTERCONNECT, PJ, US, _REL_TOL, resolved_interconnect
from noblewoods.fabric_collectives import POINT_TO_POINT_ROUNDS, LinkCost
from noblewoods.hardware_provenance import described_hardware

from noblewoods.floorplan_network import phase_times, port_loads
from noblewoods.ir import Access, Op, Parallelism, Scenario, Tensor, Workload
from noblewoods.mappers.base import CapacityError, EvaluationError, UNVALIDATED
from noblewoods.physical_floor import directed_transfer_resource, summarize
from noblewoods.run import ModelSource, run_point
from noblewoods.serving_transport import idle_board_watts
from noblewoods.spec import HardwareSpec, Interconnect


_BACKEND = "routed_mesh"
_MESH_TOPOLOGIES = {"mesh2d", "torus2d"}
_PAR = Parallelism()
Rank = tuple[int, int]
Edge = tuple[Rank, Rank]


@dataclass(frozen=True)
class MeshPlacement:
    """Contiguous tensor groups on rows of an explicitly reserved rank rectangle."""

    dims: tuple[int, int]
    tp: int
    pp: int
    wraps: bool
    transposed: bool = False

    def __post_init__(self):
        width, height = self.dims
        if not 0 < self.tp <= width or not 0 < self.pp <= height:
            raise EvaluationError(
                f"the contiguous mesh mapping needs width {self.tp} for tensor ranks and "
                f"height {self.pp} for pipeline stages; the installed mesh is {width} × {height}"
            )

    def ranks(self, stage: int) -> tuple[Rank, ...]:
        return tuple((column, stage) for column in range(self.tp))

    def path(self, source: Rank, target: Rank) -> tuple[Edge, ...]:
        """Dimension-ordered routing within the allocated rectangle.

        Wraparound is available only when the placement reserves the full physical axis.
        The remaining installed ranks need no forwarding work for this route.
        """
        out = []
        here = source
        for axis, size in enumerate((self.tp, self.pp)):
            distance = target[axis] - here[axis]
            if self.wraps and size == self.dims[axis]:
                distance = min((distance, distance - size, distance + size), key=abs)
            direction = 1 if distance > 0 else -1
            for _ in range(abs(distance)):
                coordinates = list(here)
                coordinates[axis] = (here[axis] + direction) % size
                there = coordinates[0], coordinates[-1]
                out.append((here, there))
                here = there
        return tuple(out)

    def ring_endpoints(self, stage: int) -> tuple[tuple[Rank, Rank], ...]:
        group = self.ranks(stage)
        return tuple(zip(group, group[1:] + group[:1]))

    def pipeline_endpoints(self, stage: int) -> tuple[tuple[Rank, Rank], ...]:
        return tuple(zip(self.ranks(stage), self.ranks(stage + 1)))

    def rank_id(self, coordinate):
        x, y = coordinate
        return y + x * self.dims[1] if self.transposed else x + y * self.dims[0]


def _edge_costs(hw, layout):
    network = hw.meta.get("fabric", {}).get("networks", {}).get("between", {})
    active = {layout.rank_id(rank): rank for stage in range(layout.pp) for rank in layout.ranks(stage)}
    return {(active[row["from_rank"]], active[row["to_rank"]]): row for row in network.get("directed_edges", ())
            if row["from_rank"] in active and row["to_rank"] in active}


def _round_cost(paths, payload: float, ic: Interconnect, edge_costs=None):
    """Synchronous store-and-forward hops with directed-link serialization.

    Each hop phase sends all current packets. Both directed links and placed port
    branches set completion, and the next phase waits for those arrivals.
    """
    directed_payloads: dict[int, Counter[Edge]] = defaultdict(Counter)
    for route in paths:
        for hop, edge in enumerate(route):
            directed_payloads[hop][edge] += payload
    windows = {}
    if edge_costs:
        for hop, phase in directed_payloads.items():
            directed = []
            times = phase_times([(edge_costs[edge], amount) for edge, amount in phase.items()], directed=directed)
            windows[hop] = (max(times), dict(zip(phase, directed, strict=True)))
        elapsed = sum(seconds for seconds, _ in windows.values())
        priced = [(edge_costs[edge], amount) for phase in directed_payloads.values() for edge, amount in phase.items()]
        return (elapsed, sum(amount for _, amount in priced),
                sum(amount * row["energy_pj_per_bit"] for row, amount in priced),
                sum(amount * row["endpoint_energy_pj_per_bit"] for row, amount in priced), windows)
    latency = ic.latency_us * US
    for hop, phase in directed_payloads.items():
        occupied = {edge: amount / ic.link_bandwidth_bytes_per_s for edge, amount in phase.items()}
        windows[hop] = (latency + max(occupied.values()),
                        {edge: (latency + seconds, seconds, latency + seconds)
                         for edge, seconds in occupied.items()})
    return (
        total(seconds for seconds, _ in windows.values()),
        sum(sum(phase.values()) for phase in directed_payloads.values()),
        None, None,
        windows,
    )


def _routed_round(paths, payload: float, ic: Interconnect, edge_costs=None):
    return _round_cost(paths, payload, ic, edge_costs)[:4]


def _clock_hops(hw, link, paths, chunk, rounds, ranks, carrier_windows=None):
    if hw is None or not hw.meta.get("_clock_bridges"):
        return ()
    if carrier_windows is None:
        carrier_windows = _round_cost(paths, chunk, resolved_interconnect(hw))[-1]
    windows = defaultdict(list)
    for path in paths:
        for hop, (sender, receiver) in enumerate(path):
            launch = link_handoffs(hw, link, outgoing=chunk, include_bank=hop == 0, directed=True)
            capture = link_handoffs(hw, link, incoming=chunk, include_bank=hop + 1 == len(path), directed=True)
            windows[hop].append((sender, launch, receiver, capture, chunk))
    busy, energy = Counter(), Counter()
    for hop, routes in windows.items():
        seconds, directed = carrier_windows[hop]
        delays, by_rank, _ = link_handoff_charges(hw, routes, directed, phase_seconds=seconds)
        busy.update(delays)
        for components in by_rank.values():
            energy.update(components)
    return tuple(LinkCost(component, seconds * rounds, float(), energy[component] * rounds / ranks)
                 for component, seconds in busy.items())


class RoutedMeshCollective:
    name = _BACKEND
    model = "synchronous physical hop phases and directed-link contention on reserved rank coordinates"
    validation = UNVALIDATED
    physical_rank_map = True

    def __init__(self, *, placement: MeshPlacement, stage: int, edge_costs=None, hardware=None):
        self.placement = placement
        self.stage = stage
        self.edge_costs = edge_costs or {}
        self.hardware = hardware

    def link_costs(self, op, payload, ranks, interconnect, system=None, stack=None):
        if stack:
            raise EvaluationError("mesh routing uses the declared physical links without a shared collective stack")
        group = self.placement
        if op.collective == "p2p":
            if op.name != "pp.send" or self.stage + 1 >= group.pp:
                raise EvaluationError("the routed pipeline only supports transfers between adjacent stages")
            pairs = group.pipeline_endpoints(self.stage)
            chunk, rounds = payload, POINT_TO_POINT_ROUNDS
            label = "mesh_pipeline_send"
        else:
            if ranks != group.tp or op.collective not in {"all_reduce", "reduce_scatter", "all_gather"}:
                raise EvaluationError(f"a routed mesh stage cannot embed {op.collective} across {ranks} ranks")
            pairs = group.ring_endpoints(self.stage)
            per_rank = ring_sent_bytes(op.collective, payload, ranks)
            # Moving the combined traffic across each route preserves every NCCL-style chunk.
            # The hop serialization cost is linear in bytes, but there is latency for each
            # reduce-scatter or all-gather step, whose chunk is one rank's share of the payload.
            chunk = payload / ranks
            rounds = round(per_rank / chunk)
            label = "mesh_tensor_collective"
        paths = [group.path(*pair) for pair in pairs]
        duration, traffic, energy, endpoint, windows = _round_cost(paths, chunk, interconnect, self.edge_costs)
        clock = _clock_hops(self.hardware, interconnect.link, paths, chunk, rounds, group.tp, windows)
        seconds, wire = rounds * duration, rounds * traffic
        traversals = rounds * len(windows)
        per_rank_wire = wire / group.tp
        if energy is not None and interconnect.energy_pj_per_bit is not None:
            scale = rounds * BITS_PER_BYTE * PJ / group.tp
            return [LinkCost(label, seconds, per_rank_wire, energy * scale, endpoint_energy_j=endpoint * scale,
                             physical_link=interconnect.link, traversals=traversals), *clock]
        coefficient = interconnect.energy_pj_per_bit
        path = f"links.{interconnect.link}.energy_pj_per_bit" if interconnect.link else (
            "system.interconnect.energy_pj_per_bit")
        energy = per_rank_wire * BITS_PER_BYTE * PJ * coefficient if coefficient is not None else None
        return [LinkCost(label, seconds, per_rank_wire, energy, path if energy is None else None,
                         physical_link=interconnect.link, traversals=traversals), *clock]

    def collective_time(self, op, sent_bytes, npus, interconnect, system=None, stack=None):
        return sum(cost.seconds for cost in self.link_costs(op, sent_bytes, npus, interconnect, system, stack))


def _placement(hw: HardwareSpec, scenario: Scenario) -> MeshPlacement:
    par = scenario.parallelism
    if par.dp != _PAR.dp or par.ep != _PAR.ep or par.microbatches != _PAR.microbatches:
        raise EvaluationError("the routed mesh currently requires unit DP, EP and microbatch counts")
    ranks_per_package = hw.meta.get("fabric", {}).get("ranks_per_package", _PAR.pp)
    if hw.system.collective_hierarchy or ranks_per_package != _PAR.pp:
        raise EvaluationError("the routed mesh requires one chip per package")
    ic = resolved_interconnect(hw)
    if ic.link_bandwidth_bytes_per_s is None or ic.latency_us is None:
        raise EvaluationError("hardware.system.interconnect: the routed mesh needs payload bandwidth and latency "
                              "for its physical links")
    dims = ic.dims or default_dims(hw.system.chips, ic.topology)
    width, height = dims
    if width * height != hw.system.chips:
        raise EvaluationError("mesh dimensions must match the number of installed ranks")
    transposed = (par.tp > width or par.pp > height) and par.tp <= height and par.pp <= width
    if transposed:
        dims = height, width
    return MeshPlacement(dims, par.tp, par.pp, ic.topology == "torus2d", transposed)


def applies(hw: HardwareSpec, scenario: Scenario) -> bool:
    if hw.system.collective_hierarchy.get("levels"):
        return scenario.parallelism.pp > _PAR.pp
    mesh = hw.system.interconnect.topology in _MESH_TOPOLOGIES
    routed = hw.capabilities.has_routed_ranks or hw.system.interconnect.link in hw.links
    if mesh and scenario.parallelism.pp > _PAR.pp and not routed:
        raise EvaluationError("hardware.system.interconnect: mesh pipeline parallelism requires physical "
                              "rank endpoints and forwarding paths")
    return scenario.parallelism.pp > _PAR.pp or (mesh and routed and scenario.parallelism.chips > _PAR.chips)


def uses_layer_schedule(hw: HardwareSpec, scenario: Scenario, pipeline) -> bool:
    return pipeline is not None or (
        scenario.parallelism.pp > _PAR.pp and not hw.system.collective_hierarchy.get("levels"))


def _wave(workload: Workload) -> Workload:
    """Evaluate the actual stage as one rank group, without an inferred multiphase bubble."""
    parallelism = {**workload.meta["parallelism"], "pp": _PAR.pp}
    stage_scenario = {**workload.meta["scenario"], "parallelism": parallelism}
    return replace(workload, meta={**workload.meta, "parallelism": parallelism, "scenario": stage_scenario,
                                   "chips": parallelism["tp"]})


def _boundary(source: Workload, target: Workload, send: Op) -> tuple[Tensor, Tensor]:
    """Find the persistent activation written by the source and consumed by the next stage."""
    receivers, touched = {}, set()
    for op in target.ops:
        for access in op.accesses:
            tensor = access.tensor
            if (tensor.name not in touched and tensor.cls == "activation" and not tensor.transient
                    and access.read_bytes == send.collective_bytes):
                receivers[tensor.name] = tensor
            if access.read_bytes or access.write_bytes:
                touched.add(tensor.name)
    for op in reversed(source.ops):
        for access in op.accesses:
            tensor = access.tensor
            if access.write_bytes != send.collective_bytes or tensor.transient or tensor.cls != "activation":
                continue
            incoming = receivers.get(tensor.name)
            if incoming and (tensor.bytes, tensor.fmt) == (incoming.bytes, incoming.fmt):
                return tensor, incoming
    raise EvaluationError(
        f"pipeline stage {source.meta['per_chip']['pp_stage']} needs a matching materialized "
        f"{send.collective_bytes:g} B activation on the receiving stage"
    )


def _materialize_network_endpoints(stages: list[Workload]) -> list[Workload]:
    """Charge SRAM source reads and destination writes against the actual resident activation."""
    receives, reads = {}, {}
    for index, (src, dst) in enumerate(zip(stages, stages[1:])):
        send = next((op for op in src.ops if op.name == "pp.send"), None)
        if send is None or not send.collective_bytes:
            raise EvaluationError(f"pipeline stage {index} has no valid boundary send")
        outgoing, incoming = _boundary(src, dst, send)
        reads[index] = Op("pp.send.read", "vector", src.phase, float(), outgoing.fmt,
                          accesses=(Access(outgoing, read_bytes=send.collective_bytes),))
        receives[index + 1] = Op("pp.receive", "vector", dst.phase, float(), incoming.fmt,
                                 accesses=(Access(incoming, write_bytes=send.collective_bytes),))
    out = []
    for index, stage in enumerate(stages):
        ops = [receives[index]] if index in receives else []
        for op in stage.ops:
            if op.name == "pp.send":
                ops.append(reads[index])
            ops.append(op)
        out.append(replace(stage, ops=ops))
    return out


def _stage_programs(source, scenario, layout):
    if source.is_fixed or "pp_stage" in source.build:
        raise EvaluationError("a routed mesh run builds each pipeline stage from its model config")
    cfg = source.model_config()
    if cfg.max_position_embeddings and scenario.seq_len > cfg.max_position_embeddings:
        raise EvaluationError(f"workload.context requests {scenario.seq_len} tokens, but "
                              f"the model supports {cfg.max_position_embeddings}")
    stages = []
    for index in range(layout.pp):
        assembler = ModelSource(source.ref, source.revision, {**source.build, "pp_stage": index},
                                base_dir=source.base_dir)
        assembler.cfg = cfg
        stages.append(_wave(assembler.workload(scenario)))
    return _materialize_network_endpoints(stages)


def _physical_rank(hw, layout, coordinate):
    logical = layout.rank_id(coordinate)
    order = hw.system.collective_hierarchy.get("rank_order")
    return order[logical] if order else logical


def _evaluate_stages(hw, source, scenario, stages, placement, options, layout, edge_costs, stage_rules,
                     residence, residence_scenarios):
    if options.get("stack") or options.get("comm_overlap") or (options.get("backends") or {}).get("collective"):
        raise EvaluationError("routed mesh uses the physical link model and ordered communication")
    variants = []
    if residence is not None and not residence:
        variants = [_stage_programs(source, shape, layout) for shape in residence_scenarios if shape != scenario]
    config = hw.system.collective_hierarchy
    named = bool(config.get("levels"))
    if not named:
        _register_native_collective(_BACKEND, RoutedMeshCollective)
    backends = {**(options.get("backends") or {}), "collective": hw.meta["backends"]["collective"] if named else _BACKEND}
    from noblewoods.mappers.rank_execution import pipeline_context, validate_pipeline_storage

    groups = tuple(tuple(_physical_rank(hw, layout, rank) for rank in layout.ranks(i)) for i in range(layout.pp))
    rank_context = pipeline_context(hw, scenario.parallelism, groups, stage_rules)
    reports = []
    for index, stage in enumerate(stages):
        stage_hw = hw
        if hw.meta.get("fabric", {}).get("power_delivery"):
            # The postcheck prices complete edges after the stage call. It
            # cannot assign both ends to their respective supply rails.
            stage_hw = replace(stage_hw, meta={**hw.meta, "_power_delivery_unplaced_transport": True})
        backend_options = (options.get("backend_options") or {}) if named else {**(options.get("backend_options") or {}),
                           "collective": {"placement": layout, "stage": index,
                                          **({"hardware": hw} if hw.meta.get("_clock_bridges") else {}),
                                          **({"edge_costs": edge_costs} if edge_costs else {})}}
        if named:
            offset = layout.rank_id(layout.ranks(index)[0])
            stage_hw = replace(stage_hw, system=replace(hw.system, collective_hierarchy={
                **config, "rank_offset": offset, "participant_world": layout.tp * layout.pp,
            }))
            if index + 1 < layout.pp:
                meta = stage.meta["collectives"]
                meta["pp.send"] = {**meta["pp.send"], "participants": [
                    (layout.rank_id(src), layout.rank_id(dst)) for src, dst in layout.pipeline_endpoints(index)]}
        try:
            mapping = {}
            if stage_rules is not None:
                mapping["_mapping_rules"] = stage_rules[index]
                if rank_context is not None:
                    mapping["_mapping_rank_context"] = rank_context, groups[index]
                if layout.tp == _PAR.tp:
                    mapping["_mapping_rank"], = groups[index]
            stage_options = {**options, **mapping, "backends": backends, "backend_options": backend_options}
            if residence is not None:
                from noblewoods.pool_residency import plan_pool_residence

                rules = placement or ()
                if index not in residence:
                    residence[index] = plan_pool_residence(stage_hw, {index: (stage, rules)}, stage_options,
                                                           variants=((index, (program[index], rules))
                                                                     for program in variants))
                stage_options = residence[index].options(index, stage, rules, stage_options)
            report, _ = run_point(stage_hw, stage, {**stage_options, "placement": placement})
        except CapacityError as exc:
            field = "schedule.requests.context_policy growing: " if residence is not None else ""
            raise CapacityError(f"{field}pipeline stage {index}: {exc}") from exc
        except ValueError as exc:
            if residence is None:
                raise
            raise EvaluationError(f"schedule.requests.context_policy growing: pipeline stage {index}: {exc}") from exc
        reports.append(report)
    validate_pipeline_storage(rank_context, reports)
    return stages, reports


def _node(rank):
    return f"mesh_rank_{rank[0]}_{rank[1]}"


def _physical_stage_paths(stage, index, layout, link, edge_costs):
    paths = {}
    op_payloads = {}
    peak_wire_watts = Counter()
    for op in stage.ops:
        if not op.collective_bytes or op.kind != "collective":
            continue
        if op.collective == "p2p":
            pairs = layout.pipeline_endpoints(index)
            chunk = op.collective_bytes
            rounds = POINT_TO_POINT_ROUNDS
            kind = "pipeline_send"
        else:
            pairs = layout.ring_endpoints(index)
            chunk = op.collective_bytes / layout.tp
            rounds = round(ring_sent_bytes(op.collective, op.collective_bytes, layout.tp) / chunk)
            kind = "tensor_collective"
        phases = defaultdict(Counter)
        payloads = Counter()
        for left, right in pairs:
            for hop, edge in enumerate(layout.path(left, right)):
                phases[hop][edge] += chunk
        for phase in phases.values():
            phase_watts = Counter()
            from noblewoods.ethernet import serialization_seconds

            times = (phase_times([(edge_costs[edge], amount) for edge, amount in phase.items()]) if edge_costs else
                     [link.latency_us * US + serialization_seconds(
                         amount, link.link_bandwidth_bytes_per_s, link.ethernet,
                         endpoint_rate=link.endpoint_bytes_per_s) for amount in phase.values()])
            for ((left, right), amount), seconds in zip(phase.items(), times):
                source, destination = _node(left), _node(right)
                key = f"mesh_{kind}:{source}>{destination}"
                registered = paths.setdefault(key, {
                    "kind": "mesh", "stage": index, "from": source, "to": destination,
                    "seconds": float(), "wire_bytes": float(),
                    "energy_j": float() if link.energy_pj_per_bit is not None else None,
                })
                bytes_sent = amount * rounds
                payloads[(left, right)] += bytes_sent
                price = edge_costs.get((left, right))
                registered["seconds"] += rounds * seconds
                if price is not None:
                    coefficient = price["energy_pj_per_bit"]
                    if coefficient is None:
                        registered["energy_j"] = None
                    elif registered["energy_j"] is not None:
                        registered["energy_j"] += bytes_sent * BITS_PER_BYTE * PJ * coefficient
                    registered.update({key: price[key] for key in ("from_rank", "to_rank", "from_port", "to_port",
                                                                   "latency_ns", "effective_bytes_per_s")})
                elif link.energy_pj_per_bit is not None:
                    registered["energy_j"] += bytes_sent * BITS_PER_BYTE * PJ * link.energy_pj_per_bit
                registered["wire_bytes"] += bytes_sent
                rate = price["effective_bytes_per_s"] if price is not None else link.link_bandwidth_bytes_per_s
                bit_energy = price["energy_pj_per_bit"] if price is not None else link.energy_pj_per_bit
                if bit_energy is not None:
                    watts = rate * BITS_PER_BYTE * PJ * bit_energy
                    phase_watts[source] += watts
                    phase_watts[destination] += watts
            peak_wire_watts |= phase_watts
        op_payloads[op.name] = payloads
    return paths, op_payloads, peak_wire_watts


def _mesh_floor(floor, payloads, link, edge_costs):
    if floor is None or "resources" not in floor:
        return floor
    resources = dict(floor["resources"])
    for (left, right), payload in payloads.items():
        price = edge_costs.get((left, right))
        rate = price["effective_bytes_per_s"] if price else link.link_bandwidth_bytes_per_s
        resources.update(directed_transfer_resource(f"link:{_node(left)}>{_node(right)}", payload, rate))
    if edge_costs:
        loads = port_loads([(edge_costs[edge], amount) for edge, amount in payloads.items()])
        for (rank, port, branch, direction), load in loads.items():
            name = f"collective port:rank/{rank}/port/{port}/{branch}"
            resources.update(directed_transfer_resource(name, load["bytes"], load["rate"], direction=direction))
    return {**floor, **summarize(resources, scope=floor["scope"])}


def _routed_power_failures(index, report, reports, layout, paths, peak_wire_watts, package):
    cap = report.power_limit_w
    if cap is None or not paths or report.metric_coverage.get("board_power") or any(
            row["energy_j"] is None for row in paths.values()):
        return []
    # A link supplies total energy. Assign it in full to each of its two
    # endpoints as an upper limit until separate transmitter and receiver
    # energy is stated. The energy ledger still counts every edge once.
    active = {_node(rank) for rank in layout.ranks(index)}
    passing = (idle_board_watts(reports[index + 1])
               if index + 1 < len(reports) and any(node not in active for node in peak_wire_watts) else 0.0)
    by_rank = Counter()
    for row in paths.values():
        by_rank[row["from"]] += row["energy_j"]
        by_rank[row["to"]] += row["energy_j"]
    failures = []
    limit = cap * (1 + _REL_TOL)
    scope = package.power_limit_scope or "step"
    for node, wire_watts in sorted(peak_wire_watts.items()):
        if node in active and scope == "step":
            interconnect_j = report.energy_by_component.get(INTERCONNECT, 0.0)
            if tracing():
                energy_j = report.chip_energy_j - interconnect_j + by_rank[node]
                if energy_j <= limit * report.step_time_s:
                    continue
                watts = float(energy_j) / float(report.step_time_s)
            else:
                watts = report.power_w - interconnect_j / report.step_time_s + by_rank[node] / report.step_time_s
        else:
            static = idle_board_watts(report) if node in active else passing
            if static is None:
                continue
            # At a fixed temperature, dividing the static energy by the
            # same call duration cancels the rate dependence.
            if tracing() and (package.die_temp_c is not None or not package.static_power_w_per_c):
                static = float(static)
            watts = static + wire_watts
        if watts > limit:
            failures.append(f"{node}: serving refused because routed {scope} power requires up to "
                            f"{watts:.6g} W against the {cap:g} W board limit")
    return failures


def _aggregate(workloads, reports, layout, link, edge_costs, package):
    from noblewoods.design import _constraints
    from noblewoods.hardware_coverage import nullable_sum, scale

    stages = []
    paths = {}
    timing, energy = defaultdict(float), defaultdict(float)
    latency = sum(report.step_time_s for report in reports)
    installed = all(report.thermal_detail.get("energy_balance") for report in reports)
    for index, report in enumerate(reports):
        if link is not None:
            stage_paths, op_payloads, peak_wire_watts = _physical_stage_paths(workloads[index], index, layout, link, edge_costs)
            paths.update(stage_paths)
            stage_payloads = Counter()
            for record in report.ops:
                if record.name in op_payloads:
                    payloads = op_payloads[record.name]
                    stage_payloads.update(payloads)
                    if not product_pricing():
                        record.physical_floor = _mesh_floor(record.physical_floor, payloads, link, edge_costs)
            report.physical_floor = _mesh_floor(report.physical_floor, stage_payloads, link, edge_costs)
            if report.feasible:
                failures = _routed_power_failures(index, report, reports, layout, stage_paths, peak_wire_watts, package)
                if failures:
                    report.feasible = False
                    report.infeasibility_reasons = [*report.infeasibility_reasons, *failures]
                    report.warnings = [*report.warnings, *failures]
        c = _constraints(report)
        for decision in report.provenance.get("mapping_decisions", {}).values():
            move = decision.get("rank_execution")
            if move is None:
                continue
            for name, route in move["directed_paths"].items():
                path = paths.setdefault(name, {**route, "kind": "rank_move", "wire_bytes": float(), "seconds": float(),
                                               "energy_j": float()})
                for field in ("wire_bytes", "seconds", "energy_j"):
                    path[field] = nullable_sum(path[field], route[field])
        if link is None:
            for name, row in c.get("collective_path_per_rank", {}).items():
                path = paths.setdefault(name, defaultdict(float))
                path["seconds"] += row["seconds"]
                for field in ("wire_bytes", "energy_j"):
                    path[field] = nullable_sum(path[field], scale(row[field], layout.tp))
        for term, seconds in report.time_by_component.items():
            timing[term] += seconds
        stage_energy = float()
        for term, joules in (report.energy_by_component or {}).items():
            if term.startswith(("static", "clock:")) and not installed and term != "static:package_network":
                joules *= latency / report.step_time_s
            energy[term] += joules * layout.tp
            stage_energy += joules * layout.tp
        if installed:
            idle_j = report.thermal_detail["energy_balance"]["installed_idle_j"]
            energy["static:installed_idle_ranks"] += idle_j
            stage_energy += idle_j
        stages.append({"stage": index, "ranks": layout.ranks(index), "seconds": report.step_time_s,
                       "energy_j_per_request": None if report.metric_coverage.get("step_energy") else stage_energy,
                       "energy_j_per_call": None if report.metric_coverage.get("step_energy") else stage_energy,
                       "constraints": c,
                       "placement": [{"tensor": row.tensor, "class": row.cls, "tier": row.level,
                                      "bytes": row.bytes} for row in report.residency if not row.is_transient]})
    return stages, dict(timing), dict(energy), paths, installed


def _serial_boundaries(hw, options, reports, layout):
    """Partition control and boundary hand-offs of one microbatch crossing the stages in order."""
    from noblewoods.pipeline_design import boundary_row, boundary_signal, partition_control

    control = partition_control(reports) if layout.pp > 1 else None
    handoffs = []
    for index in range(layout.pp - 1):
        send = next((record.time_s for record in reports[index].ops if record.name == "pp.send"), None)
        receive = next((record.time_s for record in reports[index + 1].ops if record.name == "pp.receive"), None)
        span = None if send is None or receive is None else send + receive
        handoffs.append(boundary_row(
            f"stage {index} → stage {index + 1} activation", 1, layout.tp, span,
            boundary_signal(hw, options, reports[index]),
            [] if span is not None else [f"pipeline stage {index}: boundary send"]))
    return control, handoffs


def evaluate_routed_pipeline(hw: HardwareSpec, source: ModelSource, scenario: Scenario,
                             options: dict[str, Any], placement, *, detail: bool = False, pipeline=None,
                             profile_observer=None, residence=None, residence_scenarios=()) -> dict:
    """Evaluate every pipeline stage, route its messages and combine the request ledger."""
    named = bool(hw.system.collective_hierarchy.get("levels"))
    if named and pipeline is not None:
        raise EvaluationError("workload.pipeline: explicit schedules require routed stage ports")
    if uses_layer_schedule(hw, scenario, pipeline):
        from noblewoods.layer_pipeline import pipeline_spec
        from noblewoods.pipeline_design import evaluate_pipeline

        return evaluate_pipeline(hw, source, scenario, pipeline or pipeline_spec(None, scenario),
                                 options, placement, detail=detail, profile_observer=profile_observer,
                                 residence=residence, residence_scenarios=residence_scenarios)
    return evaluate_routed_call(hw, source, scenario, options, placement, detail=detail,
                                profile_observer=profile_observer, residence=residence,
                                residence_scenarios=residence_scenarios)


def _response_times(response, interval):
    """Keep host occupancy after the final output out of first-token latency."""
    return {"request_latency_s": response, "service_interval_s": interval,
            **({"completion_latency_s": response} if response < interval else {})}


def evaluate_routed_call(hw, source, scenario, options, placement, *, detail=False, profile_observer=None,
                         residence=None, residence_scenarios=()):
    """Evaluate the single-call routing contract for named or declared links."""
    from noblewoods.design import _summary
    from noblewoods.hardware_coverage import active_constraints
    from noblewoods.memory_completion import completion_summary

    from noblewoods.fixed_plan import product_decision

    named = bool(hw.system.collective_hierarchy.get("levels"))
    par = scenario.parallelism
    if named:
        if par.chips > hw.system.chips or par.dp != _PAR.dp or par.ep != _PAR.ep or par.microbatches != _PAR.microbatches:
            raise EvaluationError("workload.parallelism: named pipeline requires installed TP × PP ranks, "
                                  "one DP and EP group and one microbatch")
        layout = MeshPlacement((par.tp, par.pp), par.tp, par.pp, False)
    else:
        layout = product_decision(("mesh placement", hw.name), lambda: _placement(hw, scenario))
    workloads = _stage_programs(source, scenario, layout)
    from noblewoods.mapping_control import pipeline_mapping_rules

    stage_rules = product_decision(("routed stage mapping rules", hw.name),
                                   lambda: pipeline_mapping_rules(workloads, options))
    edge_costs = {} if named else _edge_costs(hw, layout)
    workloads, reports = _evaluate_stages(hw, source, scenario, workloads, placement, options, layout, edge_costs,
                                          stage_rules, residence, residence_scenarios)
    stages, timing, energy, paths, installed = _aggregate(
        workloads, reports, layout, None if named else resolved_interconnect(hw), edge_costs, hw.package)
    if stage_rules is not None:
        for index, stage in enumerate(stages):
            stage["rank_ids"] = tuple(_physical_rank(hw, layout, rank) for rank in layout.ranks(index))
    if profile_observer is not None:
        profile_observer(workloads, reports)
    c = [stage["constraints"] for stage in stages]
    unchecked = {f"stage {index}": decisions for index, row in enumerate(c) if (decisions := active_constraints(row))}
    from noblewoods.pipeline_design import _DECLARED_SIGNAL, annotate_partition_control

    elapsed = uncontrolled = total(stage["seconds"] for stage in stages)
    control, handoffs = _serial_boundaries(hw, options, reports, layout)
    # One microbatch crosses the partitions in order, so each partition's call control and each declared
    # boundary signal lies on the request's path. Every assigned rank stays powered meanwhile.
    if control is not None:
        # The host submits each partition's call from its start; hidden submission time delays only a later
        # partition that needs the host before it is free.
        clock = host_free = 0.0
        for index, (row, stage) in enumerate(zip(control, stages)):
            start = max(clock, host_free)
            host_free = start + row["host_s"]
            clock = start + row["exposed_s"] + stage["seconds"]
            if index < len(handoffs) and handoffs[index].get("signal") == _DECLARED_SIGNAL:
                clock += handoffs[index]["signal_s"]
        # Responses complete at the last partition; a host still submitting holds back the next request.
        response, elapsed = clock, max(clock, host_free)
    else:
        elapsed += fsum(row["signal_s"] for row in handoffs if row.get("signal") == _DECLARED_SIGNAL)
        response = elapsed
    if elapsed > uncontrolled:
        for term in energy:
            if term.startswith(("static", "clock:")):
                energy[term] *= elapsed / uncontrolled
    missing = sorted({path for report in reports for path in report.metric_coverage.get("step_energy", ())})
    joules = None if missing else sum(energy.values())
    active = layout.tp * layout.pp
    widest = {}
    resident = {}
    for tier in c[0]["capacity_bytes"]:
        used = max(c, key=lambda stage: stage["capacity_bytes"][tier]["required"])
        widest[tier] = used["capacity_bytes"][tier]
        resident[tier] = used["resident_bytes_by_class"].get(tier, {})
    stage_fail = any(report.feasible is False for report in reports)
    nominal = all(report.feasible is True for report in reports)
    from noblewoods.serving_thermal import assumed_boundary
    from noblewoods.thermal import sram_temperature_status

    thermal_scope = "Colocated schedule, routed transfer and idle heat are not solved jointly."
    qualification = sram_temperature_status(report.thermal_detail for report in reports)
    feasible = False if stage_fail else True if nominal else None
    reasons = [f"stage {i}: {reason}" for i, report in enumerate(reports) for reason in report.infeasibility_reasons]
    output = reports[-1].tokens_per_step
    constraints = {
        "feasible": feasible, "infeasibility_reasons": reasons, "warnings": reasons, **qualification,
        "thermal": assumed_boundary(thermal_scope, [report.thermal_detail for report in reports]),
        "stage_constraints": stages, "path_costs": paths,
        "memory_completion": completion_summary(report.memory_completion for report in reports),
        "capacity_bytes": widest, "resident_bytes_by_class": resident, "resident_bytes_by_role": {},
        "energy_j_per_rank": None if missing else {term: value / active for term, value in energy.items()},
        "energy_j_system": None if missing else energy,
        **({"metric_coverage": {"step_energy": missing}} if missing else {}),
        **({"unchecked_constraints": unchecked} if unchecked else {}),
        "critical_path_seconds": dict(sorted(timing.items(), key=lambda pair: -pair[1])),
        "collective_path_per_rank": {
            name: {"seconds": path["seconds"], "wire_bytes": path["wire_bytes"] / layout.tp,
                   "energy_j": None if path["energy_j"] is None else path["energy_j"] / layout.tp}
            for name, path in paths.items()
        },
        "clock_limited_by": sorted({lim for report in reports for lim in report.clock_limited_by}),
    }
    if "bandwidth_paths" in c[0]:
        constraints["bandwidth_paths"] = c[0]["bandwidth_paths"]
    if len(c) == 1 and "physical_floor" in c[0]:
        constraints["physical_floor"] = c[0]["physical_floor"]
    if named:
        constraints["collective_schedules"] = {f"stage[{index}].{name}": row
            for index, stage in enumerate(c) for name, row in stage.get("collective_schedules", {}).items()}
        for path in constraints["collective_path_per_rank"].values():
            path["wire_bytes"] /= layout.pp
            if path["energy_j"] is not None:
                path["energy_j"] /= layout.pp
        for stage in stages:
            stage["ranks"] = [_physical_rank(hw, layout, rank) for rank in stage["ranks"]]
    from noblewoods.fixed_operation_time import aggregate

    fixed = aggregate(((1, report.fixed_operation_time) for report in reports), handoffs=handoffs)
    if fixed:
        annotate_partition_control(
            fixed["launch_dispatch"], control, response, uncontrolled, interval=elapsed,
            scope="Dispatch uses a separate queue per routed partition. The serial request charges each partition's "
                  "call control once after its input deposit, and the next request waits for the shared host.")
    summary = {**_summary(source, scenario, hw.system.chips, reports[-1]),
               "parallelism": {"tp": layout.tp, "pp": layout.pp, "ep": _PAR.ep, "dp": _PAR.dp,
                               "microbatches": _PAR.microbatches}, "active_ranks": active}
    result = {
        "hardware": {**described_hardware(hw), "physical_nodes": (
            [rank for stage in stages for rank in stage["ranks"]] if named else [
                _node(rank) for index in range(layout.pp) for rank in layout.ranks(index)])},
        "kind": "inference", "workload": summary, "fixed_operation_time": fixed,
        "results": {
            "feasible": feasible, **qualification,
            "metrics_scope": ("unqualified SRAM temperature" if qualification else
                              "assumed package boundary" if feasible else "nominal counterfactual"),
            "energy_scope": "installed ranks over each scheduled stage" if installed else "assigned ranks over the request",
            **({"unchecked_constraints": unchecked} if unchecked else {}),
            "tokens_per_step_system": output, "step_time_s": elapsed, "system_energy_j": joules,
            "energy_by_component_j": None if missing else energy,
            "tokens_per_s": output / elapsed if feasible else None,
            "tokens_per_j": output / joules if feasible and joules is not None and float(joules) else None,
            "pipeline": {"pp": layout.pp, "mesh_dims": layout.dims,
                         "slowest_stage_time_s": max(stage["seconds"] for stage in stages),
                         **_response_times(response, elapsed),
                         "scope": "single-microbatch request with causal, serial pipeline stages"},
        },
        "constraints": constraints,
        "latency": {"ttft_s": response, "tpot_s": elapsed if scenario.phase == "decode" else None,
                    "scope": "One isolated batch across physically routed pipeline stages."},
        "assumptions": [
            "Ranks forwarding packets are inside the reserved stage rows. Routes synchronize between physical hops.",
            "Per-port time counts that port's active intervals; independent physical ports can operate in parallel.",
            "Electrical power checks use each rank's routed traffic. Transmit and receive rail power each use "
            "the full path energy as an upper limit. Thermal estimates use average rank energy.",
            "Adjacent pipeline stages send one already-materialized activation per corresponding tensor rank. "
            "Source reads and destination writes use the assigned SRAM tiers.",
            ("Each interval charges all installed ranks, including idle peer and package leakage."
             if installed else "The diagnostic energy covers assigned ranks powered over the full request."),
        ],
        **({"reports": [report.to_dict() for report in reports],
            "report": {"residency": [record for tier in widest for record in max(
                reports, key=lambda item: next(level.used_bytes + level.reserved_scratch_bytes
                                              + level.reserved_staging_bytes for level in item.levels
                                              if level.name == tier)).to_dict()["residency"]
                if record["level"] == tier]}} if detail else {}),
    }
    if named:
        result["assumptions"] = [
            "Each stage reserves an ordered wave at the SRAM endpoints, forwarding ranks and switches.",
            "Package and die power use chips, including those that only relay packets.",
            "Each pipeline boundary reads and writes one materialized activation per corresponding tensor rank.",
            "Assigned compute ranks and all installed package-network ports and switches draw standby for the request.",
        ]
    return result

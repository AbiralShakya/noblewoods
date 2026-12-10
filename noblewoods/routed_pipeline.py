"""Physical rank placement, routed collectives and stage accounting for the SRAM mesh."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any

from noblewoods.backends import register_backend
from noblewoods.backends.builtin import default_dims, ring_sent_bytes
from noblewoods.evaluate import BITS_PER_BYTE, PJ, US, resolved_interconnect
from noblewoods.fabric_collectives import LinkCost
from noblewoods.ir import Access, Op, Parallelism, Scenario, Tensor, Workload
from noblewoods.mappers.base import CapacityError, EvaluationError, UNVALIDATED
from noblewoods.physical_floor import directed_transfer_resource, summarize
from noblewoods.run import ModelSource, run_point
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


def _routed_round(paths, payload: float, ic: Interconnect) -> tuple[float, float]:
    """Synchronous store-and-forward hops with directed-link serialization.

    Each hop phase sends all current packets. Its completion is bounded by the
    busiest directed link, and the next phase waits for those arrivals.
    """
    directed_payloads: dict[int, Counter[Edge]] = defaultdict(Counter)
    for route in paths:
        for hop, edge in enumerate(route):
            directed_payloads[hop][edge] += payload
    latency = ic.latency_us * US
    return (
        sum(latency + max(phase.values()) / ic.link_bandwidth_bytes_per_s
            for phase in directed_payloads.values()),
        sum(sum(phase.values()) for phase in directed_payloads.values()),
    )


class RoutedMeshCollective:
    name = _BACKEND
    model = "synchronous physical hop phases and directed-link contention on reserved rank coordinates"
    validation = UNVALIDATED
    physical_rank_map = True

    def __init__(self, *, placement: MeshPlacement, stage: int):
        self.placement = placement
        self.stage = stage

    def link_costs(self, op, payload, ranks, interconnect, system=None, stack=None):
        if stack:
            raise EvaluationError("mesh routing uses the declared physical links without a shared collective stack")
        group = self.placement
        if op.collective == "p2p":
            if op.name != "pp.send" or self.stage + 1 >= group.pp:
                raise EvaluationError("the routed pipeline only supports transfers between adjacent stages")
            pairs = group.pipeline_endpoints(self.stage)
            seconds, wire = _routed_round([group.path(*pair) for pair in pairs], payload, interconnect)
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
            duration, traffic = _routed_round([group.path(*pair) for pair in pairs], chunk, interconnect)
            seconds, wire = rounds * duration, rounds * traffic
            label = "mesh_tensor_collective"
        per_rank_wire = wire / group.tp
        return [LinkCost(label, seconds, per_rank_wire,
                         per_rank_wire * BITS_PER_BYTE * PJ * interconnect.energy_pj_per_bit)]

    def collective_time(self, op, sent_bytes, npus, interconnect, system=None, stack=None):
        return sum(cost.seconds for cost in self.link_costs(op, sent_bytes, npus, interconnect, system, stack))


def _placement(hw: HardwareSpec, scenario: Scenario) -> MeshPlacement:
    par = scenario.parallelism
    if par.dp != _PAR.dp or par.ep != _PAR.ep or par.microbatches != _PAR.microbatches:
        raise EvaluationError("the routed mesh currently requires unit DP, EP and microbatch counts")
    if hw.system.collective_hierarchy or hw.meta["fabric"]["ranks_per_package"] != _PAR.pp:
        raise EvaluationError("the routed mesh requires one physical rank per package")
    ic = resolved_interconnect(hw)
    if ic.link_bandwidth_bytes_per_s is None or ic.latency_us is None or ic.energy_pj_per_bit is None:
        raise EvaluationError("the routed mesh needs stated payload bandwidth, latency and energy for its physical links")
    dims = ic.dims or default_dims(hw.system.chips, ic.topology)
    width, height = dims
    if width * height != hw.system.chips:
        raise EvaluationError("mesh dimensions must match the number of installed ranks")
    if (par.tp > width or par.pp > height) and par.tp <= height and par.pp <= width:
        dims = height, width
    return MeshPlacement(dims, par.tp, par.pp, ic.topology == "torus2d")


def applies(hw: HardwareSpec, scenario: Scenario) -> bool:
    return bool(hw.meta.get("fabric") and hw.system.interconnect.topology in _MESH_TOPOLOGIES
                and scenario.parallelism.chips > _PAR.chips)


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


def _evaluate_stages(hw, source, scenario, placement, options, layout):
    if source.is_fixed or "pp_stage" in source.build:
        raise EvaluationError("a routed mesh run builds each pipeline stage from its model config")
    if options.get("stack") or options.get("comm_overlap") or (options.get("backends") or {}).get("collective"):
        raise EvaluationError("routed mesh uses the physical link model and ordered communication")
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
    stages = _materialize_network_endpoints(stages)
    register_backend("collective", _BACKEND, RoutedMeshCollective)
    backends = {**(options.get("backends") or {}), "collective": _BACKEND}
    reports = []
    for index, stage in enumerate(stages):
        backend_options = {**(options.get("backend_options") or {}),
                           "collective": {"placement": layout, "stage": index}}
        try:
            report, _ = run_point(hw, stage, {**options, "backends": backends, "backend_options": backend_options,
                                             "placement": placement})
        except CapacityError as exc:
            raise CapacityError(f"pipeline stage {index}: {exc}") from exc
        reports.append(report)
    return stages, reports


def _node(rank):
    return f"mesh_rank_{rank[0]}_{rank[1]}"


def _physical_stage_paths(stage, index, layout, link):
    paths = {}
    op_payloads = {}
    for op in stage.ops:
        if not op.collective_bytes or op.kind != "collective":
            continue
        if op.collective == "p2p":
            pairs = layout.pipeline_endpoints(index)
            chunk = op.collective_bytes
            rounds = 1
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
            for (left, right), amount in phase.items():
                source, destination = _node(left), _node(right)
                key = f"mesh_{kind}:{source}>{destination}"
                registered = paths.setdefault(key, {
                    "kind": "mesh", "stage": index, "from": source, "to": destination,
                    "seconds": float(), "wire_bytes": float(), "energy_j": float(),
                })
                bytes_sent = amount * rounds
                payloads[(source, destination)] += bytes_sent
                registered["seconds"] += rounds * (link.latency_us * US + amount / link.link_bandwidth_bytes_per_s)
                registered["wire_bytes"] += bytes_sent
                registered["energy_j"] += bytes_sent * BITS_PER_BYTE * PJ * link.energy_pj_per_bit
        op_payloads[op.name] = payloads
    return paths, op_payloads


def _mesh_floor(floor, payloads, link):
    if floor is None or "resources" not in floor:
        return floor
    resources = dict(floor["resources"])
    for (source, destination), payload in payloads.items():
        resources.update(directed_transfer_resource(f"link:{source}>{destination}", payload,
                                                     link.link_bandwidth_bytes_per_s))
    return {**floor, **summarize(resources, scope=floor["scope"])}


def _aggregate(workloads, reports, layout, link):
    from noblewoods.design import _constraints

    stages = []
    paths = {}
    timing, energy = defaultdict(float), defaultdict(float)
    latency = sum(report.step_time_s for report in reports)
    for index, report in enumerate(reports):
        stage_paths, op_payloads = _physical_stage_paths(workloads[index], index, layout, link)
        paths.update(stage_paths)
        stage_payloads = Counter()
        for record in report.ops:
            if record.name in op_payloads:
                payloads = op_payloads[record.name]
                stage_payloads.update(payloads)
                record.physical_floor = _mesh_floor(record.physical_floor, payloads, link)
        report.physical_floor = _mesh_floor(report.physical_floor, stage_payloads, link)
        c = _constraints(report)
        for term, seconds in report.time_by_component.items():
            timing[term] += seconds
        stage_energy = float()
        for term, joules in report.energy_by_component.items():
            if term.startswith("static"):
                joules *= latency / report.step_time_s
            energy[term] += joules * layout.tp
            stage_energy += joules * layout.tp
        stages.append({"stage": index, "ranks": layout.ranks(index), "seconds": report.step_time_s,
                       "energy_j_per_request": stage_energy, "constraints": c,
                       "placement": [{"tensor": row.tensor, "class": row.cls, "tier": row.level,
                                      "bytes": row.bytes} for row in report.residency if not row.is_transient]})
    return stages, dict(timing), dict(energy), paths


def evaluate_routed_pipeline(hw: HardwareSpec, source: ModelSource, scenario: Scenario,
                             options: dict[str, Any], placement, *, detail: bool = False) -> dict:
    """Evaluate every pipeline stage, route its messages and combine the request ledger."""
    from noblewoods.design import _summary
    from noblewoods.memory_completion import completion_summary

    layout = _placement(hw, scenario)
    workloads, reports = _evaluate_stages(hw, source, scenario, placement, options, layout)
    stages, timing, energy, paths = _aggregate(workloads, reports, layout, resolved_interconnect(hw))
    c = [stage["constraints"] for stage in stages]
    elapsed = sum(stage["seconds"] for stage in stages)
    joules = sum(energy.values())
    active = layout.tp * layout.pp
    widest = {}
    resident = {}
    for tier in c[0]["capacity_bytes"]:
        used = max(c, key=lambda stage: stage["capacity_bytes"][tier]["required"])
        widest[tier] = used["capacity_bytes"][tier]
        resident[tier] = used["resident_bytes_by_class"].get(tier, {})
    feasible = all(report.feasible for report in reports)
    reasons = [f"stage {i}: {reason}" for i, report in enumerate(reports) for reason in report.infeasibility_reasons]
    output = reports[-1].tokens_per_step
    constraints = {
        "feasible": feasible, "infeasibility_reasons": reasons, "warnings": reasons,
        "stage_constraints": stages, "path_costs": paths,
        "memory_completion": completion_summary(report.memory_completion for report in reports),
        "capacity_bytes": widest, "resident_bytes_by_class": resident, "resident_bytes_by_role": {},
        "energy_j_per_rank": {term: value / active for term, value in energy.items()},
        "energy_j_system": energy, "critical_path_seconds": dict(sorted(timing.items(), key=lambda pair: -pair[1])),
        "collective_path_per_rank": {
            name: {"seconds": path["seconds"], "wire_bytes": path["wire_bytes"] / layout.tp,
                   "energy_j": path["energy_j"] / layout.tp}
            for name, path in paths.items()
        },
        "clock_limited_by": sorted({lim for report in reports for lim in report.clock_limited_by}),
    }
    if len(c) == 1 and "physical_floor" in c[0]:
        constraints["physical_floor"] = c[0]["physical_floor"]
    summary = {**_summary(source, scenario, hw.system.chips, reports[-1]),
               "parallelism": {"tp": layout.tp, "pp": layout.pp, "ep": _PAR.ep, "dp": _PAR.dp,
                               "microbatches": _PAR.microbatches}, "active_ranks": active}
    return {
        "hardware": {**hw.meta["fabric"], "physical_nodes": [
            _node(rank) for index in range(layout.pp) for rank in layout.ranks(index)]},
        "kind": "inference", "workload": summary,
        "results": {
            "feasible": feasible, "metrics_scope": "estimated" if feasible else "nominal counterfactual",
            "tokens_per_step_system": output, "step_time_s": elapsed, "system_energy_j": joules,
            "energy_by_component_j": energy,
            "tokens_per_s": output / elapsed if feasible else None,
            "tokens_per_j": output / joules if feasible and joules else None,
            "pipeline": {"pp": layout.pp, "mesh_dims": layout.dims,
                         "slowest_stage_time_s": max(stage["seconds"] for stage in stages),
                         "request_latency_s": elapsed,
                         "scope": "single-microbatch request with causal, serial pipeline stages"},
        },
        "constraints": constraints,
        "latency": {"ttft_s": elapsed, "tpot_s": elapsed if scenario.phase == "decode" else None,
                    "scope": "One isolated batch across physically routed pipeline stages."},
        "assumptions": [
            "Ranks forwarding packets are inside the reserved stage rows. Routes synchronize between physical hops.",
            "Per-port time counts that port's active intervals; independent physical ports can operate in parallel.",
            "Collective path energy is assigned on average to active ranks for stage power checks, rather than "
            "estimating individual forwarder temperatures.",
            "Adjacent pipeline stages send one already-materialized activation per corresponding tensor rank. "
            "Source reads and destination writes use the assigned SRAM tiers.",
            "All assigned ranks are powered for the full request. Installed ranks outside the mapping are idle "
            "and excluded from the active request energy.",
        ],
        **({"reports": [report.to_dict() for report in reports],
            "report": {"residency": [record for tier in widest for record in max(
                reports, key=lambda item: next(level.used_bytes + level.reserved_scratch_bytes
                                              + level.reserved_staging_bytes for level in item.levels
                                              if level.name == tier)).to_dict()["residency"]
                if record["level"] == tier]}} if detail else {}),
    }

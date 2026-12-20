"""Map the layer pipeline, schedule charged visits, and assemble its design ledger."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import fsum

from noblewoods.backends import _register_native_collective, chosen_backend, physical_thermal
from noblewoods.evaluate import BITS_PER_BYTE, ON_DIE_LOCATIONS, ON_STACK_LINK_KINDS, PJ, _REL_TOL
from noblewoods.floorplan_network import port_loads, wire_loads
from noblewoods.hardware_coverage import active_constraints, nullable_sum, scale, unchecked_board_cap
from noblewoods.layer_pipeline import (accumulated_gradients, boundary_transfers, compile_stages,
                                      resident_copies)
from noblewoods.mappers.base import CapacityError, EvaluationError, level_bandwidth, level_capacity
from noblewoods.memory_completion import completion_summary
from noblewoods.physical_floor import directed_transfer_resource, summarize
from noblewoods.pipeline_network import PipelineNetwork, ScheduledCollective
from noblewoods.pipeline_schedule import Visit, saved_slots, schedule_pipeline, stage_order
from noblewoods.run import run_point


@dataclass(frozen=True)
class Wave:
    visits: tuple[Visit, ...]
    records: tuple


def _phase(record):
    if record.phase == "optimizer" or record.name.startswith("grad_sync."):
        return "update"
    return "backward" if record.phase == "train_bwd" else "forward"


_CONTROLLED = {"host_launched", "on_chip_sequencer"}
_DECLARED_SIGNAL = "declared device-visible signal"


def boundary_signal(hw, options, producer):
    """How a consumer partition learns that a boundary message has landed.

    A controller that returns the producing call's completion issues it after the deposit. Otherwise the
    declared device-visible signal applies. Without either the signal stays unpriced.
    """
    from noblewoods.fixed_operation_time import visibility_model

    dispatch = (producer.fixed_operation_time or {}).get("launch_dispatch") or {}
    completion = (dispatch.get("stage_seconds") or {}).get("completion_return_s") if (
        dispatch.get("status") == "charged" and dispatch.get("style") in _CONTROLLED) else None
    if completion:
        return {"signal_s": completion, "signal": "controller completion after the deposit"}
    visibility = visibility_model(options.get("handoff"), hw)
    if visibility is not None:
        return {"signal_s": visibility[0], "signal": _DECLARED_SIGNAL,
                **({"source": visibility[2]} if visibility[2] else {})}
    return {"missing": ["options.handoff.cycles"]}


def boundary_row(direction, microbatches, rank_pairs, span, signal, missing=()):
    row = {"direction": direction, "event_count": microbatches, "rank_pairs": rank_pairs, "transport_s": span,
           **{key: value for key, value in signal.items() if key != "missing"},
           "missing": [*missing, *signal.get("missing", ())]}
    row["local_s"] = microbatches * fsum(value for value in (span, row.get("signal_s")) if value is not None)
    return row


def _boundary_handoffs(hw, options, templates, transfers, reports, microbatches):
    """Price each stage-boundary hand-off from its scheduled transport and its visibility signal.

    The send visit already holds the route and deposits the payload in the destination tier.
    """
    rows = []
    for transfer in transfers:
        source, target = transfer["source_stage"], transfer["destination_stage"]
        phase = "forward" if transfer["kind"] == "activation" else "backward"
        span = next((visit.seconds for visit in templates[source](phase, 0).visits if visit.receiver == target), None)
        missing = [] if span is not None else [f"workload.pipeline.stages[{source}]: scheduled boundary send"]
        row = boundary_row(f"{transfer['source']} → {transfer['destination']} {transfer['kind']}", microbatches,
                           len(transfer["rank_pairs"]), span, boundary_signal(hw, options, reports[source]), missing)
        rows.append({**row, "destination_stage": target, "phase": phase})
    return rows


def partition_control(reports, steady=None):
    """Each partition's modeled call control, or None when no partition runs a controller.

    Start-up is the command chain's first readiness plus any completion return; the rest of the call's
    exposure is issue stall. Host time is the CPU submission the call needs.
    """
    control, controlled = [], False
    for pair in zip(reports, steady or reports):
        rows = [(report.fixed_operation_time or {}).get("launch_dispatch") or {} for report in pair]
        charged = [row for row in rows if row.get("status") == "charged" and row.get("style") in _CONTROLLED]
        controlled = controlled or bool(charged)
        row = max(charged, key=lambda item: item.get("exposed_s") or 0.0, default={})
        exposed = row.get("exposed_s") or 0.0
        startup = min(exposed, (row.get("first_ready_s") or 0.0)
                      + ((row.get("stage_seconds") or {}).get("completion_return_s") or 0.0))
        host = max((item.get("host_busy_s") or 0.0 for item in charged), default=0.0)
        control.append({"exposed_s": exposed, "startup_s": startup, "host_s": host})
    return control if controlled else None


def _controlled_templates(templates, control, signals, orders):
    """Charge partition control and declared boundary signals on the scheduled visits.

    Every wave starts a controlled call segment on its partition after its input deposit: the command chain
    start-up and completion return and the wave's share of the call's issue stalls in proportion to its device
    time; that exposure is the partition's critical-path charge. Separately, the wave holds the pool's shared
    host for its share of the call's host submission time from the same start, which can outlast the exposure
    while device work hides it: later submissions wait for the host, but the hidden time is not billed to the
    partition again. A declared device-visible signal precedes a wave that consumes a boundary message.
    """
    def wrap(select, stage):
        row = control[stage]
        phases = {}
        for phase, wave in orders[stage]:
            phases.setdefault(phase, fsum(visit.seconds for visit in select(phase, wave).visits))
        total = fsum(phases.values())
        charged = {}

        def chosen(phase, wave):
            selected = select(phase, wave)
            key = phase, id(selected)
            if key in charged:
                return charged[key][1]
            share = phases.get(phase, 0.0) / total if total else 1.0 / max(len(phases), 1)
            seconds = row["startup_s"] + (row["exposed_s"] - row["startup_s"]) * share + signals.get((stage, phase), 0.0)
            host = row["host_s"] * share
            added = [Visit(seconds, (stage,), host_s=host)] if seconds or host else []
            charged[key] = selected, Wave((*added, *selected.visits), selected.records) if added else selected
            return charged[key][1]
        return chosen

    return [wrap(select, stage) for stage, select in enumerate(templates)]


def annotate_partition_control(dispatch, control, elapsed, uncontrolled_s, scope, *, interval=None):
    """Record the controlled response completion and the service interval, which also covers any host tail."""
    if control is None or dispatch.get("status") != "charged":
        return
    dispatch.update(
        call_exposed_s=dispatch.get("exposed_s"), exposed_s=elapsed - uncontrolled_s, controlled_elapsed_s=elapsed,
        service_interval_s=elapsed if interval is None else interval,
        partition_control=control, scope=" ".join(filter(None, (dispatch.get("scope"), scope))))


def _floor(floor, loads, network):
    resources = {} if floor is None else dict(floor["resources"])
    transfers = [(network.edges[edge], amount) for edge, amount in loads.items()]
    for conductor, load in wire_loads(transfers).items():
        if isinstance(conductor, str):
            name, direction = f"link:{conductor}", "shared"
        else:
            a, b = conductor
            name, direction = f"link:{network.label(a)}>{network.label(b)}", "send"
        resources.update(directed_transfer_resource(name, load["bytes"], load["rate"], direction=direction))
    for (rank, port, branch, direction), load in port_loads(transfers).items():
        name = f"collective port:rank/{rank}/port/{port}/{branch}"
        resources.update(directed_transfer_resource(name, load["bytes"], load["rate"], direction=direction))
    if floor is not None:
        kept = {key: value for key, value in floor.items() if key != "tied_resources"}
        return {**kept, **summarize(resources, scope=floor["scope"])}
    return summarize(resources, scope="Directed link and shared port service for the entire pipeline step.")


def _charge(network, index, op, workload):
    info = workload.meta["collectives"][op.name]
    return network.charge(index, op, op.collective_bytes, info["group_size"], info)


def _visit_templates(hw, network, workloads, reports, steady, spec, p, options, *, capture_energy=False):
    from dataclasses import replace

    receives = {"pp.receive", "pp.gradient.receive"}
    receipt = [{op.name: op for op in report.ops if op.name in receives} for report in reports]
    static = [sum(report.pipeline_idle_w.values()) for report in reports]
    cap = hw.package.power_limit_w if hw.package.power_limit_scope == "kernel" and (
        "power_limit" not in options.get("exclude_terms", ())) else None
    if cap is not None:
        cap -= options.get("_board_power_reserve_w", 0.0)
    paced = set()
    result = []
    for index, (wl, main, repeated) in enumerate(zip(workloads, reports, steady)):
        ops = {op.name: op for op in wl.ops}
        templates = {}
        for tag, report in (("first", main), ("later", repeated)):
            phases = defaultdict(list)
            for op in report.ops:
                phases[_phase(op)].append(op)
            decisions = report.provenance.get("mapping_decisions", {})
            for phase, records in phases.items():
                visits = []
                # The stage mapper is ordered because layer-pipeline kernels use
                # implicit dependencies and the design disables comm_overlap.
                for record in records:
                    if record.name in receives:
                        continue
                    joules = record.energy_j * network.width if capture_energy else 0.0
                    bound = (record.physical_floor or {}).get("seconds") or 0.0
                    if (move := decisions.get(record.name, {}).get("rank_execution")) is not None:
                        owners = {network.stage_of[shard["destination"]] for shard in move["executed_shards"]}
                        owners.update(network.stage_of[rank] for rank in move["relay_bytes_by_rank"] if rank in network.stage_of)
                        visits.append(Visit(record.time_s, tuple(sorted(owners | {index})), True,
                                            floor_s=bound, dynamic_j=joules))
                        continue
                    if not record.collective_by_link:
                        if visits and not visits[-1].network:
                            previous = visits[-1]
                            visits[-1] = replace(previous, seconds=previous.seconds + record.time_s,
                                                 floor_s=previous.floor_s + bound,
                                                 dynamic_j=previous.dynamic_j + joules)
                        else:
                            visits.append(Visit(record.time_s, (index,), floor_s=bound, dynamic_j=joules))
                        continue
                    op = ops[record.name]
                    charge = _charge(network, index, op, wl)
                    wire = Counter()
                    for edge, amount, _ in charge.transfers:
                        wire[edge] += amount
                    wire_floor = max((load["bytes"] / load["rate"] for load in wire_loads(
                        [(network.edges[edge], amount) for edge, amount in wire.items()]).values()), default=float())
                    bound = max(bound, wire_floor)
                    owners = {network.stage_of[r] for edge, _, _ in charge.transfers
                              for r in edge if r in network.stage_of}
                    peer = None
                    span = record.time_s
                    if cap is not None:
                        minimum = 0.0
                        for rank, rank_joules in network.rank_energy_bound(charge).items():
                            room = cap - static[network.stage_of.get(rank, 0)]
                            if rank_joules and room > 0:
                                minimum = max(minimum, rank_joules / room)
                        if minimum > span:
                            span = minimum
                            paced.add((index, record.name))
                    if op.collective == "p2p":
                        peer = index + (-1 if phase == "backward" else 1)
                        receiver = "pp.gradient.receive" if phase == "backward" else "pp.receive"
                        deposit = receipt[peer][receiver]
                        span += deposit.time_s
                        if capture_energy:
                            joules += deposit.energy_j * network.width
                        bound += (deposit.physical_floor or {}).get("seconds") or 0.0
                    visits.append(Visit(span, tuple(sorted(owners | {index})), True, peer, bound, joules))
                templates[phase, tag] = Wave(tuple(visits) or (Visit(0.0, (index,)),), tuple(records))
        order = stage_order(spec.schedule, index, p.pp, p.microbatches)
        first_backward = next((wave for phase, wave in order if phase == "backward"), 0)

        def select(phase, wave, table=templates, initial=first_backward, stage=index):
            tag = "later" if phase == "backward" and wave != initial else "first"
            return table.get((phase, tag), Wave((Visit(0.0, (stage,)),), ()))

        result.append(select)
    return result, sorted(paced)


def _stage_billing(network, stage, wl, report, template, order, elapsed, copies, *, state_headroom=None, relay_bytes=0):
    from noblewoods.design import _constraints

    records_by_repeat = Counter((phase, id(template(phase, wave))) for phase, wave in order)
    waves = {(phase, id(template(phase, wave))): template(phase, wave) for phase, wave in order}
    energy, nominal, loads, paths = defaultdict(float), defaultdict(float), Counter(), {}
    path_per_rank = defaultdict(lambda: defaultdict(float))
    active_seconds = 0.0
    op_table = {op.name: op for op in wl.ops}
    rank_link_energy, forwarding = Counter(), {}
    relocated_energy, rank_move_energy = Counter(), defaultdict(Counter)
    routed_clock_energy, off_die_clock_energy = Counter(), Counter()
    for key, repetitions in records_by_repeat.items():
        for record in waves[key].records:
            nominal[record.bound_by] += repetitions * record.time_s
            active_seconds += repetitions * record.time_s
            for name, joules in record.energy_by_component.items():
                energy[name] += joules * network.width * repetitions
            for name, stitch in record.path_costs.items():
                key = f"stage_{stage}:{name}"
                row = paths.setdefault(key, {**stitch, "stage": stage, "rank_ids": network.ranks[stage],
                    "level": "wafer_stitch", "wire_bytes": float(), "seconds": float(), "energy_j": float(),
                    "nominal_floor_seconds": float(),
                    "effective_bytes_per_s": stitch["wire_bytes"] / stitch["nominal_floor_seconds"]})
                row["wire_bytes"] += stitch["wire_bytes"] * network.width * repetitions
                row["seconds"] += stitch["seconds"] * repetitions
                row["nominal_floor_seconds"] += stitch["nominal_floor_seconds"] * repetitions
                row["energy_j"] += stitch["energy_j"] * network.width * repetitions
            decision = report.provenance.get("mapping_decisions", {}).get(record.name, {})
            if (move := decision.get("rank_execution")) is not None:
                participants = {rank for shard in move["executed_shards"] for rank in shard.values()}
                participants.update(move["relay_bytes_by_rank"])
                joules = {component: value * network.width * repetitions
                          for component, value in record.energy_by_component.items()}
                # Bound each participating rank with the entire move's work.
                # The system energy ledger still charges each shard and copy once.
                relocated_energy.update(joules)
                for rank in participants:
                    rank_move_energy[rank].update(joules)
                for name, route in move["directed_paths"].items():
                    a, b = route["from_rank"], route["to_rank"]
                    loads[a, b] += route["wire_bytes"] * repetitions
                    row = paths.setdefault(name, {**route, "kind": "rank_move", "wire_bytes": float(),
                                                   "seconds": float(), "energy_j": float()})
                    for field in ("wire_bytes", "seconds", "energy_j"):
                        row[field] = nullable_sum(row[field], scale(route[field], repetitions))
            if not record.collective_by_link:
                continue
            op = op_table[record.name]
            route = _charge(network, stage, op, wl)
            for rank, joules in network.rank_energy_bound(route).items():
                rank_link_energy[rank] += joules * repetitions
            routed_clock_energy.update({key: joules * repetitions for key, joules in route.clock_energy.items()})
            off_die_clock_energy.update({rank: joules * repetitions
                                         for rank, joules in route.rank_off_die_clock_energy.items()})
            op_load = Counter()
            label = ("pipeline_gradient" if record.phase == "train_bwd" else "pipeline_send"
                     ) if op.collective == "p2p" else "tensor_collective"
            label = f"mesh_{label}" if network.mesh else label
            for parts in record.collective_by_link.values():
                for name, amount in parts.items():
                    if not name.startswith("range_"):
                        path_per_rank[label][name] = nullable_sum(path_per_rank[label][name], scale(amount, repetitions))
            for (a, b), payload, seconds in route.transfers:
                amount = payload * repetitions
                edge = network.edges[a, b]
                left, right = network.label(a), network.label(b)
                key = f"{label}:{left}>{right}"
                row = paths.setdefault(key, {
                    "kind": "mesh" if network.mesh else "network", "stage": stage, "from": left, "to": right,
                    "level": edge["level"], "seconds": float(), "wire_bytes": float(), "energy_j": float(),
                    "from_port": edge.get("from_slot", edge["from_port"]),
                    "to_port": edge.get("to_slot", edge["to_port"]),
                    **{field: edge[field] for field in ("from_rank", "to_rank",
                                                        "latency_ns", "effective_bytes_per_s")},
                    **{field: edge[field] for field in ("installed_bytes_per_s", "endpoint_bytes_per_s", "binding")},
                })
                row["seconds"] += seconds * repetitions
                row["wire_bytes"] += amount
                joules = scale(edge["energy_pj_per_bit"], amount * BITS_PER_BYTE * PJ)
                row["energy_j"] = nullable_sum(row["energy_j"], joules)
                op_load[a, b] += payload
                loads[a, b] += amount
            if record.physical_floor is not None:
                record.physical_floor = _floor(record.physical_floor, op_load, network)
            for rank, amount, rounds, joules, seconds in route.relays:
                item = forwarding.setdefault(rank, dict.fromkeys(("buffer_bytes", "forwarded_bytes_per_step",
                                                                   "energy_j", "service_seconds"), float()))
                item["buffer_bytes"] = max(item["buffer_bytes"], amount)
                item["forwarded_bytes_per_step"] += amount * rounds * repetitions
                item["energy_j"] = nullable_sum(item["energy_j"], scale(joules, repetitions))
                item["service_seconds"] += seconds * repetitions
    static = report.pipeline_idle_w
    for name, watts in static.items():
        energy[name] += watts * elapsed * network.width
    constraints = _constraints(report)
    constraints["collective_path_per_rank"] = {name: dict(parts) for name, parts in path_per_rank.items()}
    for tier, level in constraints["capacity_bytes"].items():
        if "pool_reserved" in level:
            reserved = level.pop("pool_reserved")
            forwarding_reserved = reserved
            if state_headroom is not None:
                forwarding_reserved = relay_bytes if tier == network.local_memory.name else 0.0
                state_reserved = state_headroom.get(tier, 0.0)
                level["reserved_persistent_state"] = state_reserved
                level["reserved_other_persistent"] = reserved - forwarding_reserved - state_reserved
            level["reserved_forwarding"] = forwarding_reserved
            level["reserved_scratch"] += forwarding_reserved
            level["required"] = level.pop("pool_required")
    constraints["critical_path_seconds"] = dict(sorted(nominal.items(), key=lambda pair: -pair[1]))
    constraints["work_time_seconds"] = constraints.pop("critical_path_seconds")
    if "physical_floor" in constraints:
        # The design-level network floor charges every visit. The stage floor
        # combines the mapper's representative call with its own wire work.
        once = Counter()
        for op in wl.ops:
            if op.kind == "collective" and op.collective_bytes and wl.meta["collectives"][op.name]["group_size"] > 1:
                for edge, amount, _ in _charge(network, stage, op, wl).transfers:
                    once[edge] += amount
        constraints["physical_floor"] = _floor(constraints["physical_floor"], once, network)
    return {
        "stage": stage, "seconds": active_seconds, "constraints": constraints,
        "energy_j_per_request": fsum(energy.values()), "energy_by_component_j": dict(energy),
        "static_w_per_rank": sum(static.values()), "resident_copies": copies,
        "placement": [{"tensor": row.tensor, "class": row.cls, "tier": row.level, "bytes": row.bytes}
                      for row in report.residency if not row.is_transient],
    }, paths, loads, rank_link_energy, forwarding, routed_clock_energy, off_die_clock_energy, relocated_energy, rank_move_energy


def _power_limits(hw, network, stages, link_energy, routed_clock_energy, off_die_clock_energy, elapsed, options,
                  relocated_energy, rank_move_energy, *, board_reserve_w=0.0):
    reasons, rank_work = [], {}
    limit = hw.package.power_limit_w
    excluded = options.get("exclude_terms", ())
    policy = options.get("thermal_policy", hw.thermal.policy)
    density = hw.thermal.max_w_per_mm2 if chosen_backend(hw, "thermal", options.get("backends")) == "w_per_mm2" else None
    area = hw.package.area_mm2
    thermal_cap = density * area if density is not None and area is not None and area > 0 and "thermal" not in excluded else None
    die_levels = {level.name for level in hw.memory if level.location in ON_DIE_LOCATIONS}
    die_links = {name for name, link in hw.links.items() if link.kind in ON_STACK_LINK_KINDS}
    interval = elapsed
    for rank in sorted(network.active | network.relay_ranks):
        owner = network.stage_of.get(rank)
        stage = stages[owner] if owner is not None else stages[0]
        static = stage["static_w_per_rank"]
        # Routed work is already assigned to its physical ranks in link_energy.
        local = {key: (value - routed_clock_energy[owner].get(key, 0.0) - relocated_energy[owner][key])
                 / network.width
                 for key, value in stage["energy_by_component_j"].items()
                 if owner is not None and not (key.startswith("static") or key == "interconnect")}
        moved = rank_move_energy.get(rank, {})
        board_dynamic = sum(local.values()) + link_energy[rank] + sum(moved.values())
        for component, joules in moved.items():
            local[component] = local.get(component, 0.0) + joules
        die_dynamic = link_energy[rank] - off_die_clock_energy[rank] + sum(
            joules for key, joules in local.items() if key in network.die_clock_components
            or key == "interconnect" or key.startswith("compute:") or key.removeprefix("memory:") in die_levels
            or key.removeprefix("link:") in die_links)
        rank_work[rank] = (static, board_dynamic, die_dynamic)
        for label, cap, joules in (("board", limit if "power_limit" not in excluded else None, board_dynamic),
                                    ("die thermal", thermal_cap if policy != "ignore" else None, die_dynamic)):
            idle = static + board_reserve_w if label == "board" else static
            if cap is None or idle + joules / elapsed <= cap * (1 + _REL_TOL):
                continue
            can_pace = cap > idle and (label == "board" and hw.package.power_limit_scope != "kernel"
                                         or label == "die thermal" and policy == "throttle")
            if can_pace:
                interval = max(interval, joules / (cap - idle))
            else:
                reasons.append(f"rank {rank}: conservative pipeline {label} power bound "
                               f"{idle + joules / elapsed:.4g} W exceeds the {cap:g} W limit")
    ranks = {rank: {"board_power_upper_w": static + board_reserve_w + board / interval,
                    "die_power_upper_w": static + die / interval, "network_energy_upper_j": link_energy[rank]}
             for rank, (static, board, die) in rank_work.items()}
    return ranks, reasons, interval


def _needs_transport_bounds(hw, network, reports, steady):
    """Whether stage calls on supplied dies wait on routed transport they do not place themselves."""
    from noblewoods.power_delivery import JOINT_TRANSPORT_GAP

    fabric = hw.meta.get("fabric", {})
    if not (fabric.get("power_delivery") or fabric.get("pdn_grids")) or network.relay_ranks:
        return False
    return any(JOINT_TRANSPORT_GAP in path for report in (*reports, *steady)
               for path in report.metric_coverage.get("step_energy", ()))


def _route_peak_w(network, route):
    """Upper bound on the power one route draws at each touched stage rank while it moves, or None if unknown.

    All edge transfers of the route that touch a rank are taken to overlap, each at its own timed rate
    (energy over its service seconds). Each endpoint carries its stated share of an edge's energy, or all of
    it when the link states no split. Forwarding at a rank runs at its own service rate. Clock handoff energy
    at a rank is spread over the shortest edge transfer that touches it.
    """
    watts, shortest = Counter(), {}
    for edge, amount, seconds in route.transfers:
        if not amount:
            continue
        touched = [rank for rank in edge if rank in network.stage_of]
        if not touched:
            continue
        link = network.edges[edge]
        coefficient = link["energy_pj_per_bit"]
        if coefficient is None or not seconds > 0:
            return None
        power = amount * BITS_PER_BYTE * PJ * coefficient / seconds
        split = link["endpoint_split"]
        shares = dict(zip(edge, (split.tx_fraction, 1 - split.tx_fraction) if split else (1.0, 1.0)))
        for rank in touched:
            watts[rank] += power * shares[rank]
            shortest[rank] = min(shortest.get(rank, seconds), seconds)
    for rank, _, _, joules, seconds in route.relays:
        if rank not in network.stage_of:
            continue
        if joules is None or joules and not seconds > 0:
            return None
        if joules:
            watts[rank] += joules / seconds
    for rank, joules in route.rank_clock_energy.items():
        if rank not in network.stage_of or not joules:
            continue
        if rank not in shortest:
            return None
        watts[rank] += joules / shortest[rank]
    return watts


def _transport_bounds(network, workloads, reports, steady):
    """Per-stage peak routed endpoint power, in W per rank, that each stage call does not place.

    A stage call places the routes of its own collectives and sends. Routes charged by other stages can still
    terminate on, pass through, or clock handoffs at its ranks. Every routed visit holds the shared fabric in the
    schedule, so one route moves at a time, and the peak at a rank is the largest power any other stage's route
    draws there (see _route_peak_w). It does not depend on how often or when the route runs, so it bounds bursts
    rather than averaging them over busy time. Returns None when any such route has unknown energy or energy with
    no service time, which keeps the joint transport gap open.
    """
    routes = []
    for index, (wl, main, repeated) in enumerate(zip(workloads, reports, steady)):
        ops = {op.name: op for op in wl.ops}
        names = dict.fromkeys(record.name for report in (main, repeated) for record in report.ops
                              if record.collective_by_link)
        for name in names:
            peak = _route_peak_w(network, _charge(network, index, ops[name], wl))
            if peak is None:
                return None
            routes.append((index, peak))
    return {index: max((peak.get(rank, 0.0) for owner, peak in routes if owner != index
                        for rank in network.ranks[index]), default=0.0)
            for index in range(len(workloads))}


def evaluate_pipeline(hw, source, scenario, spec, options, placement=None, *, detail=False, mapped_reports=None,
                      profile_observer=None, residence=None, residence_scenarios=(), visit_observer=None,
                      admission_scenario=None):
    from noblewoods.design import _summary
    from noblewoods.fixed_operation_time import aggregate
    from noblewoods.placement import PlacementRule, prepare_placement

    p = scenario.parallelism
    training = scenario.phase == "train"
    if hw.system.interconnect.topology in {"mesh2d", "torus2d"} and not hw.capabilities.has_routed_ranks:
        raise EvaluationError("hardware.system.interconnect: mesh pipeline parallelism requires physical chip endpoints "
                              "and forwarding paths; use a fabric mesh installation")
    for option in ("stack", "comm_overlap"):
        if options.get(option):
            raise EvaluationError(f"options.{option}: the pipeline schedules ordered physical visits")
    if (options.get("backends") or {}).get("collective"):
        raise EvaluationError("options.backends.collective: the pipeline uses physical chip routes")
    for field in ("expert_probs", "expert_routing"):
        if source.build.get(field) is not None:
            raise EvaluationError(f"workload.build.{field}: pipeline rank ledgers require symmetric expert routing")
    retained_cuts = residence.get("cuts") if residence is not None else None
    compile_spec = replace(spec, stages=retained_cuts) if retained_cuts is not None else spec
    mapping, workloads = compile_stages(source, scenario, compile_spec, hw.system.chips)
    if residence is None:
        from noblewoods.mappers.vector import bind_rotary_tables

        workloads = [bind_rotary_tables(wl, hw, options.get("mapper"), options.get("mapper_options"),
                                        options.get("stack")) for wl in workloads]
    variants = []
    if residence is not None and retained_cuts is None:
        residence["cuts"] = mapping
        variants = [compile_stages(source, shape, replace(spec, stages=mapping), hw.system.chips)[1]
                    for shape in residence_scenarios if shape != scenario]
    admission = None
    if admission_scenario is not None and retained_cuts is None:
        _, admission = compile_stages(source, admission_scenario, replace(spec, stages=mapping), hw.system.chips)
    ranks_per_package = (hw.system.collective_hierarchy.get("ranks_per_package")
                         or hw.meta.get("fabric", {}).get("ranks_per_package"))
    if ranks_per_package and ranks_per_package > 1 and any(level.scope == "per_package" for level in hw.memory):
        raise EvaluationError("hardware.memory: package-shared tiers need a joint residency and port declaration "
                              "for workload.pipeline")
    declared_ranks = [stage.ranks for stage in mapping] if mapping[0].ranks is not None else None
    if spec.relay_ranks is not None and any(rank >= hw.system.chips for rank in spec.relay_ranks):
        raise EvaluationError("workload.pipeline.relay_ranks must use installed rank IDs")
    network = PipelineNetwork(hw, p, declared_ranks, spec.relay_ranks)
    from noblewoods.mapping_control import pipeline_mapping_rules

    stage_rules = pipeline_mapping_rules(workloads, options)
    if spec.relay_ranks and network.active.intersection(spec.relay_ranks):
        raise EvaluationError("workload.pipeline.relay_ranks must name forwarding-only ranks")
    transfers = boundary_transfers(workloads, mapping, network, p.microbatches, training)
    if placement:
        matched = set()
        for workload in workloads:
            prepare_placement(workload, placement, matched_rules=matched)
        missing = [str(i + 1) for i, row in enumerate(placement)
                   if i not in matched and not PlacementRule.from_dict(row).optional]
        if missing:
            raise EvaluationError(f"placement rules {', '.join(missing)} selected no pipeline tensor")
        placement = [{**rule, "optional": True} for rule in placement]
    from noblewoods.mappers.rank_execution import pipeline_context, validate_pipeline_storage

    rank_context = pipeline_context(hw, p, network.ranks, stage_rules, network=network)
    relay_bytes, spare_bytes = Counter(), Counter()
    for index, workload in enumerate(workloads):
        for op in workload.ops:
            if op.kind == "collective" and workload.meta["collectives"][op.name]["group_size"] > 1:
                charge = _charge(network, index, op, workload)
                for rank, amount, _, _, _ in charge.relays:
                    if rank in network.active:
                        owner = network.stage_of[rank]
                        relay_bytes[owner] = max(relay_bytes[owner], amount)
                    elif rank in network.relay_ranks:
                        spare_bytes[rank] = max(spare_bytes[rank], amount)
    local_capacity = level_capacity(hw, network.local_memory)
    for rank, amount in spare_bytes.items():
        if amount > local_capacity:
            raise CapacityError(f"workload.pipeline.relay_ranks: rank {rank} requires {amount:g} B of relay SRAM "
                                f"and installs {local_capacity:g} B")
    _register_native_collective(ScheduledCollective.name, ScheduledCollective)
    backends = {**(options.get("backends") or {}), "collective": ScheduledCollective.name}
    forwarding_headroom = relay_bytes if residence is None or visit_observer is not None else Counter()

    def run_stages(bounds):
        reports, steady, residences = [], [], []
        state_headroom = [Counter() if admission_scenario is not None else None for _ in workloads]
        for index, wl in enumerate(workloads):
            copies = resident_copies(wl, index, spec, p, training)
            if admission_scenario is not None:
                # All waves address slices of one installed batch-sized state allocation.
                copies = dict.fromkeys(copies, 1)
            residences.append(copies)
            opts = {**options, "placement": placement, "backends": backends, "_pipeline_resident_copies": copies,
                    **({"_grid_transport_bound_w": bounds[index]} if bounds is not None else {}),
                    **({"_pool_reserved_bytes": {network.local_memory.name: relay_bytes[index]}} if relay_bytes[index] else {}),
                    "backend_options": {**(options.get("backend_options") or {}),
                                        "collective": {"network": network, "stage": index,
                                                       "collectives": wl.meta["collectives"]}}}
            if stage_rules is not None:
                opts["_mapping_rules"] = stage_rules[index]
                if rank_context is not None:
                    opts["_mapping_rank_context"] = rank_context, network.ranks[index]
                if len(network.ranks[index]) == 1:
                    opts["_mapping_rank"], = network.ranks[index]
            # The evaluator's isolated call is not the powered interval of a pipeline.
            if hw.package.power_limit_scope != "kernel":
                opts["exclude_terms"] = tuple(dict.fromkeys((*opts.get("exclude_terms", ()), "power_limit")))
            try:
                if residence is not None:
                    from noblewoods.pool_residency import plan_pool_residence

                    rules = placement or ()
                    if index not in residence:
                        state_extents = ({index: {name: tensor.bytes for name, tensor in admission[index].tensors().items()
                                                  if name in copies}} if admission is not None else None)
                        residence[index] = plan_pool_residence(hw, {index: (wl, rules)}, opts,
                                                               variants=((index, (program[index], rules))
                                                                         for program in variants),
                                                               extent_floors=state_extents,
                                                               admission_programs={index: (admission[index], rules)}
                                                               if admission is not None else None)
                    opts = residence[index].options(index, wl, rules, opts, state_headroom=state_headroom[index])
                    if forwarding_headroom[index]:
                        reserved = opts["_pool_reserved_bytes"]
                        tier = network.local_memory.name
                        opts["_pool_reserved_bytes"] = {**reserved, tier: reserved.get(tier, 0.0) + forwarding_headroom[index]}
                        if (regional := opts.get("_pool_reserved_regions")) is not None:
                            peers = regional[tier]
                            opts["_pool_reserved_regions"] = {**regional, tier: tuple(
                                amount + forwarding_headroom[index] / len(peers) for amount in peers)}
                report, _ = run_point(hw, wl, opts)
                reports.append(report)
                if training and p.microbatches > 1:
                    replay, _ = run_point(hw, accumulated_gradients(wl), opts)
                else:
                    replay = report
                steady.append(replay)
            except CapacityError as exc:
                context = "schedule.requests.context_policy: " if residence is not None else ""
                raise CapacityError(f"{context}workload.pipeline.stages[{index}] ({mapping[index].name}): {exc}") from exc
        return reports, steady, residences, state_headroom

    reports, steady, residences, state_headroom = run_stages(None)
    bounds = (_transport_bounds(network, workloads, reports, steady)
              if _needs_transport_bounds(hw, network, reports, steady) else None)
    if bounds is not None:
        reports, steady, residences, state_headroom = run_stages(bounds)
        # The bound charged in the second pass must still cover the routes the second pass prices.
        after = _transport_bounds(network, workloads, reports, steady)
        if after is None or any(after[index] > bounds[index] * (1 + _REL_TOL) for index in bounds):
            bounds = None
            reports, steady, residences, state_headroom = run_stages(None)
    storage_reports = reports
    if admission_scenario is not None and rank_context is not None:
        storage_reports = [
            replace(report, levels=[
                replace(level, used_bytes=level.used_bytes + report.options.get("pool_reserved_bytes", {}).get(level.name, 0.0))
                for level in report.levels
            ]) for report in reports
        ]
    validate_pipeline_storage(rank_context, storage_reports, spare_bytes)
    if training:
        validate_pipeline_storage(rank_context, steady, spare_bytes)
    if mapped_reports is not None:
        mapped_reports.extend(reports)
    if profile_observer is not None:
        profile_observer(workloads, reports)
    templates, paced = _visit_templates(hw, network, workloads, reports, steady, spec, p, options,
                                       capture_energy=visit_observer is not None)
    handoffs = _boundary_handoffs(hw, options, templates, transfers, reports, p.microbatches)
    signals = {(row["destination_stage"], row["phase"]): row["signal_s"] for row in handoffs
               if row.get("signal") == _DECLARED_SIGNAL}
    control = partition_control(reports, steady)
    uncontrolled_s = None
    if control is not None or signals:
        uncontrolled_s = schedule_pipeline(spec.schedule, templates, p.microbatches)["step_time_s"]
        orders = [stage_order(spec.schedule, index, p.pp, p.microbatches) for index in range(p.pp)]
        empty = {"exposed_s": 0.0, "startup_s": 0.0, "host_s": 0.0}
        templates = _controlled_templates(templates, control or [empty] * len(templates), signals, orders)
    schedule = schedule_pipeline(spec.schedule, templates, p.microbatches, trace=detail)
    elapsed = schedule["step_time_s"]
    stages, paths, loads, link_energy, energy, forwarding = [], {}, Counter(), Counter(), defaultdict(float), {}
    routed_clock_energy, off_die_clock_energy = [], Counter()
    relocated_energy, rank_move_energy = [], defaultdict(Counter)
    for index, (stage, wl, report, template, copies) in enumerate(zip(mapping, workloads, reports, templates, residences)):
        order = stage_order(spec.schedule, index, p.pp, p.microbatches)
        (row, directed, stage_load, stage_link_energy, stage_forwarding, stage_clocks, off_die_clocks,
         moved, by_rank) = _stage_billing(
            network, index, wl, report, template, order, elapsed, copies,
            state_headroom=state_headroom[index], relay_bytes=forwarding_headroom[index])
        row.update(name=stage.name, layers=stage.layers, ranks=[network.label(rank) for rank in network.ranks[index]],
                   rank_ids=network.ranks[index], stage_busy_s=schedule["stage_busy_s"][index],
                   relay_reserved_bytes_per_rank=forwarding_headroom[index],
                   saved_microbatches=saved_slots(order) if training else 0)
        if forwarding_headroom[index] != relay_bytes[index]:
            row["relay_required_bytes_per_rank"] = relay_bytes[index]
        stages.append(row)
        for name, row_path in directed.items():
            paths[f"{name}:stage_{index}" if name in paths else name] = row_path
        loads.update(stage_load)
        link_energy.update(stage_link_energy)
        routed_clock_energy.append(stage_clocks)
        off_die_clock_energy.update(off_die_clocks)
        relocated_energy.append(moved)
        for rank, work in by_rank.items():
            rank_move_energy[rank].update(work)
        for rank, fields in stage_forwarding.items():
            item = forwarding.setdefault(rank, dict.fromkeys(fields, 0.0))
            for name, value in fields.items():
                item[name] = max(item[name], value) if name == "buffer_bytes" else nullable_sum(item[name], value)
        for key, joules in row["energy_by_component_j"].items():
            energy[key] += joules
    floor = _floor(None, loads, network)
    resources = floor["resources"]
    for name, path in paths.items():
        if path["kind"] == "stitch":
            resources.update(directed_transfer_resource(f"link:{name}", path["wire_bytes"] / network.width,
                                                        path["effective_bytes_per_s"]))
    for rank, item in forwarding.items():
        switch = network.switches.get(rank)
        if switch:
            installed, capacity, volume = (switch.bandwidth_bytes_per_s, switch.buffer_bytes,
                                      item["forwarded_bytes_per_step"])
            rate = installed
        else:
            installed, capacity = level_bandwidth(hw, network.local_memory), local_capacity
            volume = item["forwarded_bytes_per_step"] * len(("read", "write"))
            rate = volume / network.relay_memory_service(item["forwarded_bytes_per_step"])
        item.update(installed_supply_bytes_per_s=installed, consuming_intake_bytes_per_s=rate,
                    effective_bytes_per_s=rate, capacity_bytes=capacity,
                    binding="switch forwarding" if switch else "relay SRAM", owner=network.label(rank))
        resources.update(directed_transfer_resource(f"forwarding:{network.label(rank)}", volume, rate))
    floor.pop("tied_resources", None)
    floor.update(summarize(resources, scope=floor["scope"]))
    causal = schedule["causal_dependency_floor_s"]
    floor["causal_dependency_floor_s"] = causal
    if causal > (floor["seconds"] or 0.0):
        floor["seconds"] = causal
        floor["limiting_resource"] = None
        floor.pop("tied_resources", None)
    coverage_paths = defaultdict(set)
    for report in (*reports, *steady):
        for metric, missing_paths in report.metric_coverage.items():
            coverage_paths[metric].update(missing_paths)
    metric_coverage = {metric: sorted(paths) for metric, paths in coverage_paths.items() if paths}
    missing = metric_coverage.get("step_energy", [])
    unchecked = {stage["name"]: checks for stage in stages
                 if (checks := active_constraints(stage["constraints"]))}
    if missing:
        by_rank, reasons, interval = {}, [], elapsed
        if hw.package.power_limit_w is not None and "power_limit" not in options.get("exclude_terms", ()):
            unchecked["pipeline"] = {"board_power_constraint": unchecked_board_cap(hw.package, missing)}
    else:
        by_rank, reasons, interval = _power_limits(hw, network, stages, link_energy, routed_clock_energy,
                                                  off_die_clock_energy, elapsed, options, relocated_energy, rank_move_energy,
                                                  board_reserve_w=options.get("_board_power_reserve_w", 0.0))
    schedule["transport_power_pacing"] = [{"stage": index, "operation": name} for index, name in paced]
    schedule["cooldown_s"] = interval - elapsed
    schedule["power_limits"] = {"board_w_per_rank": hw.package.power_limit_w,
                                "board_scope": hw.package.power_limit_scope or "step"}
    if visit_observer is not None:
        visit_observer(templates)
    if interval > elapsed:
        for row, report in zip(stages, reports):
            for term, watts in report.pipeline_idle_w.items():
                extra = watts * network.width * (interval - elapsed)
                row["energy_by_component_j"][term] += extra
                row["energy_j_per_request"] += extra
                energy[term] += extra
        schedule.setdefault("completion_latency_s", elapsed)
        schedule["step_time_s"] = interval
        resource_floor = schedule["resource_service_floor_s"]
        schedule["bubble_factor"] = interval / resource_floor
        schedule["stage_idle_fraction"] = 1 - fsum(schedule["stage_busy_s"]) / (p.pp * interval)
        elapsed = interval
    for name, watts in reports[0].pipeline_idle_w.items():
        energy[name] += watts * elapsed * len(network.relay_ranks)
    reasons += list(dict.fromkeys(f"stage {i} ({mapping[i].name}): {reason}"
                                  for report_set in (reports, steady) for i, report in enumerate(report_set)
                                  for reason in report.infeasibility_reasons))
    thermal_gap = physical_thermal(hw)
    from noblewoods.serving_thermal import assumed_boundary
    from noblewoods.thermal import sram_temperature_status

    transport_bounds = [{**record, "stage": index} for index, report in enumerate(reports)
                        if (record := (report.thermal_detail or {}).get("grid_transport_bound"))]

    qualification = sram_temperature_status(report.thermal_detail for report in (*reports, *steady))
    nominal = not reasons
    board_unchecked = any("board_power_constraint" in checks for checks in unchecked.values())
    # The step budget is enforced on the scheduled rank ledger. Individual
    # partitions can exceed it while active and cool down between visits.
    evaluated = {}
    if (hw.package.power_limit_w is not None and "power_limit" not in options.get("exclude_terms", ())
            and not board_unchecked and by_rank and set(by_rank) == network.active | network.relay_ranks):
        evaluated["package.power_limit_w"] = {
            "limit_w_per_rank": hw.package.power_limit_w,
            "scope": hw.package.power_limit_scope or "step",
            "evaluated_ranks": len(by_rank),
            "max_step_average_w_per_rank": max(row["board_power_upper_w"] for row in by_rank.values()),
        }
    if nominal and board_unchecked:
        qualification = {**qualification, "feasibility_status": "unverified",
                         "unverified_reasons": [*qualification.get("unverified_reasons", ()),
                                                "The declared board power limit could not be evaluated."]}
    feasible = None if nominal and qualification else nominal
    joules = None if missing else fsum(energy.values())
    for row in stages:
        if row["constraints"].get("metric_coverage", {}).get("step_energy"):
            row["energy_j_per_request"] = row["energy_by_component_j"] = None
    tokens = reports[-1].tokens_per_step * p.microbatches
    widest = {}
    residents = {}
    for tier in stages[0]["constraints"]["capacity_bytes"]:
        owner = max(stages, key=lambda row: row["constraints"]["capacity_bytes"][tier]["required"])
        widest[tier] = owner["constraints"]["capacity_bytes"][tier]
        residents[tier] = owner["constraints"]["resident_bytes_by_class"].get(tier, {})
    warnings = list(dict.fromkeys(warning for report in (*reports, *steady) for warning in report.warnings))
    completion = completion_summary(r.memory_completion for r in (*reports, *steady))
    fixed = aggregate(((p.microbatches, report.fixed_operation_time) for report in reports),
                      handoffs=[{key: value for key, value in row.items() if key not in ("destination_stage", "phase")}
                                for row in handoffs])
    if fixed:
        annotate_partition_control(
            fixed["launch_dispatch"], control, schedule.get("completion_latency_s", elapsed), uncontrolled_s,
            interval=elapsed,
            scope="The pipeline schedule charges each wave its partition's command chain start-up and completion "
                  "return and its device-time share of the call's issue stalls. Each wave also holds the pool's one "
                  "shared host for its share of host submission time, which other submissions, including the next "
                  "step's, wait for.")
    energy_complete = not any(report.missing_energy for report in (*reports, *steady))
    asserted = hw.meta.get("asserted_inputs")
    summary = {**_summary(source, scenario, hw.system.chips, reports[-1]),
               "batch": scenario.batch, "active_ranks": len(network.active | network.relay_ranks)}
    constraints = {
        "feasible": feasible, "infeasibility_reasons": reasons, "warnings": warnings, **qualification,
        **({"thermal": assumed_boundary("Layer, transfer and idle heat are not solved jointly.",
                                        [report.thermal_detail for report in (*reports, *steady)])}
           if thermal_gap else {}),
        **({"metric_coverage": metric_coverage} if metric_coverage else {}),
        **({"unchecked_constraints": unchecked} if unchecked else {}),
        **({"asserted": asserted} if asserted else {}),
        **({"evaluated_limits": evaluated} if evaluated else {}),
        **({"grid_transport_bounds": transport_bounds} if transport_bounds else {}),
        **({"bandwidth_paths": reports[0].clock_bandwidth_paths} if reports[0].clock_bandwidth_paths else {}),
        "stage_constraints": stages, "physical_floor": floor, "path_costs": paths, "rank_power": by_rank,
        "forwarding": {network.label(rank): item for rank, item in forwarding.items()},
        "relay_ranks": [{"rank": rank, "reserved_bytes": spare_bytes[rank], "capacity_bytes": local_capacity,
                         "idle_w": stages[0]["static_w_per_rank"],
                         "idle_energy_j_per_step": stages[0]["static_w_per_rank"] * elapsed} for rank in sorted(network.relay_ranks)],
        "memory_completion": completion,
        "capacity_bytes": widest, "resident_bytes_by_class": residents, "resident_bytes_by_role": {},
        "energy_j_per_rank": None if missing else {term: value / summary["active_ranks"] for term, value in energy.items()},
        "energy_j_system": None if missing else dict(energy), "critical_path_seconds": {"pipeline step": elapsed},
        "collective_path_per_rank": {},
        "clock_limited_by": sorted({limit for report in (*reports, *steady) for limit in report.clock_limited_by}
                                   | ({"pipeline interval power or thermal limit"} if schedule["cooldown_s"] else set())
                                   | ({"transport kernel power limit"} if paced else set())),
    }
    return {
        "hardware": {**hw.meta.get("fabric", {}), "physical_nodes": [network.label(rank) for rank in sorted(network.active | network.relay_ranks)]},
        "kind": "training" if training else "inference", "workload": summary,
        **({"fixed_operation_time": fixed} if fixed else {}),
        "results": {
            "feasible": feasible, **qualification,
            "metrics_scope": ("unverified board power" if nominal and board_unchecked else
                              "unqualified SRAM temperature" if qualification else
                              "assumed package boundary" if thermal_gap and nominal else
                                                    ("estimated from modeled terms" if completion["status"] == "complete"
                                                     else "conditional nominal service with incomplete timing") if feasible
                                                    else "nominal counterfactual"),
            "tokens_per_step_system": tokens, "step_time_s": elapsed, "system_energy_j": joules,
            "energy_by_component_j": None if missing else dict(energy), "energy_scope": "modeled terms",
            **({"asserted": asserted} if asserted else {}),
            **({"unchecked_constraints": unchecked} if unchecked else {}),
            "tokens_per_s": tokens / elapsed if feasible else None,
            "tokens_per_j": tokens / joules if feasible and energy_complete and joules else None,
            "pipeline": {**schedule, "pp": p.pp, "batch_per_microbatch": scenario.batch // p.microbatches,
                         "tokens_per_step_system": tokens,
                         "placement_policy": "declared layers" if spec.stages else "contiguous minimax forward FLOPs",
                         "transfers": transfers, "completion_status": completion["status"]},
        },
        "constraints": constraints,
        "assumptions": [
            "One pool with distinct stage ranks. The fabric serves one collective or pipeline transfer at a time.",
            "Store-and-forward hops charge directed links and shared port branches. A handoff holds each visited stage "
            "and deposits the message in the destination tier before its consumer starts.",
            "Energy covers stage ranks and selected relay ranks throughout the step, including idle intervals.",
            "Weights and optimizer state stay in place. Inference reserves state for the global batch. Training reserves "
            "saved activations to the local schedule peak and one destination mailbox per microbatch.",
            "Peak rank transport power uses an upper envelope that assigns each edge's complete energy to both "
            "endpoint ranks. System energy charges the edge once.",
            *(["Supplied-die grid loss adds, at each rank of a stage, the largest power any route charged by another "
               "stage draws at that rank while it moves: its overlapping edge transfers at their timed rates, with "
               "forwarding and clock handoffs at their service rates."] if bounds is not None else []),
        ],
        **({"reports": [report.to_dict() for report in reports],
            "accumulating_reports": [report.to_dict() for report in steady] if training and p.microbatches > 1 else [],
            "report": {"residency": [record for tier, cap in widest.items()
                                      for record in max(reports, key=lambda report: next(
                                          lv.used_bytes + lv.reserved_scratch_bytes + lv.reserved_staging_bytes
                                          for lv in report.levels if lv.name == tier)).to_dict()["residency"]
                                      if record["level"] == tier]}} if detail else {}),
    }

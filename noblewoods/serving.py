"""Serving graphs over independently provisioned pools.

Stages use the normal inference evaluator. The schedule states when each stage runs,
which payloads cross the pool boundary, and how completed requests are counted.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import ceil, isfinite, isclose, sqrt
from pathlib import Path
from typing import Any, Mapping

from noblewoods.backends import physical_thermal
from noblewoods.backends.builtin import Fields
from noblewoods.dram_timing import is_dram_attachment, memory_access_directions
from noblewoods.ethernet import validate_electrical_process
from noblewoods.evaluate import BITS_PER_BYTE, DEFAULT_INCLUDE_LATENCY, NS, PJ, _REL_TOL, with_staging, workload_chips
from noblewoods.fabric import (_keys, _layout_edges, _link, _port_rate, _sku, attachment_length,
                              attachment_shoreline_mm, catalog, interposer_budget, layout_default, with_network_energy)
from noblewoods.hardware_coverage import active_constraints, energy_value, nullable_sum, scale
from noblewoods.hardware_provenance import described_hardware
from noblewoods.ir import Access, CallShape, Tensor, format_bytes
from noblewoods.link_endpoint import propagation_velocity
from noblewoods.mappers.base import CapacityError, EvaluationError, LevelTraffic, level_capacity, link_path, transfer_times
from noblewoods.physical_floor import (boundary_credit, boundary_resources, directed_transfer_resource,
                                       merge_resource_max, resident_copy_floor, summarize, transfer_memory_floor)
from noblewoods.marginal_trace import accurate_total as fsum
from noblewoods.marginal_trace import labelled, maximum, total, tracing
from noblewoods.fixed_plan import (product_call_weight, product_decision, product_hardware, product_input, product_links,
                                  product_pricing, product_replays_diagnostics, product_repricing)
from noblewoods.run import ModelSource, run_point
from noblewoods.serving_transport import (
    BufferCopy, TransportPower, adapter_handoff_model, adapter_pipeline, adapter_standby, busiest_standby_report,
    compile_transport_routes,
    streamed_handoff,
    copy_clock_factors, copy_energy_parts, copy_seconds, pace_adapter, price_resident_copy, replica_copy_standby_watts,
    spare_board_bound_w, standby_board_bound_w, wire_power,
)
from noblewoods.memory_completion import (
    charge_paths, collective_completion, completion_summary, endpoint_completion, link_stage_gaps, memory_paths,
)
from noblewoods.thermal import sram_temperature_status


@dataclass
class Pool:
    hardware: Any
    replicas: int
    parallelism: Mapping[str, int]
    placement: tuple
    package: str | None
    control: dict | None = None
    control_path: str = "options.control"
    transport_power: TransportPower | None = None


@dataclass
class Stage:
    name: str
    pool: str
    source: ModelSource
    scenario: Any
    partition: str | None
    placement: tuple
    tokenizer_file: Path | None
    layer_pipeline: Any = None


def _named_rows(rows, label):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must be a nonempty list")
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"each {label} entry must be a mapping")
        name = row.get("name")
        if not isinstance(name, str) or not name or name in result:
            raise ValueError(f"each {label} entry needs a unique name")
        result[name] = row
    return result


def _placements(raw, label):
    if not isinstance(raw, (list, tuple)) or any(not isinstance(rule, dict) for rule in raw):
        raise ValueError(f"{label} placement must be a list of rules")
    return tuple(raw)


def _serving_defaults():
    from noblewoods.design import _design_defaults

    return _design_defaults()["serving"]


def _parse_pools(raw, root, *, assertions=...):
    from noblewoods.design import _hardware, _load_design_hardware, _positive_integer

    if not isinstance(raw, dict) or not raw:
        raise ValueError("pools must be a nonempty mapping")
    from noblewoods.asserted import declarations, pool_assertions

    scoped = pool_assertions({} if assertions is ... else assertions, raw)
    out = {}
    for name, cfg in raw.items():
        if not isinstance(name, str) or not name or not isinstance(cfg, dict):
            raise ValueError("each pool must have a name and a mapping")
        _keys(cfg, ["hardware"], ["replicas", "parallelism", "placement", "package", "asserted", "control"])
        replicas = _positive_integer(cfg.get("replicas", _serving_defaults()["replicas"]), f"pools.{name}.replicas")
        if cfg.get("package") is not None and (not isinstance(cfg["package"], str) or not cfg["package"]):
            raise ValueError(f"pools.{name}.package must be a package group name")
        if "control" in cfg and not isinstance(cfg["control"], dict):
            raise ValueError(f"pools.{name}.control: expected a mapping")

        def declare_pool():
            hardware = _hardware(cfg["hardware"], root)
            if "asserted" in cfg or name in scoped:
                hardware["asserted"] = {**declarations(hardware.get("asserted", {})),
                                        **declarations(cfg.get("asserted", {})), **scoped.get(name, {})}
            return hardware

        declaration = product_decision(("hardware declaration", name), declare_pool)

        def compile_pool():
            return _load_design_hardware(declaration, serving=True, pool=name)

        out[name] = Pool(
            product_hardware(name, compile_pool), replicas, cfg.get("parallelism", {}),
            _placements(cfg.get("placement", ()), f"pools.{name}"), cfg.get("package"), cfg.get("control"),
        )
    _validate_package_groups(out)
    return out



def _resolve_pool_controls(pools, options):
    from noblewoods.dispatch import resolve_control

    launch_mode = options.get("launch_mode", "eager")
    for name, pool in pools.items():
        # Validate both declarations, even when the pool selects a local one.
        if "control" in options:
            resolve_control(options["control"], pool.hardware, launch_mode, use_assertions=pool.control is None)
        if pool.control is not None:
            pool.control_path = f"pools.{name}.control"
            resolve_control(pool.control, pool.hardware, launch_mode, path=pool.control_path)

def _validate_package_groups(pools):
    groups = defaultdict(list)
    for pool in pools.values():
        if pool.package:
            groups[pool.package].append(pool)
    for label, members in groups.items():
        if len(members) < 2:
            continue
        placed = any(pool.hardware.meta.get("fabric", {}).get("floorplan") for pool in members)
        required = float()
        for pool in members:
            fabric = pool.hardware.capabilities.installation
            if not fabric or not fabric.get("dies") or pool.replicas != 1 or fabric["packages"] != 1:
                raise ValueError(f"shared package {label!r} requires each pool to contribute one physical fabric module")
            required += fabric.get("interposer_outline_mm2") or pool.hardware.package.area_mm2
        if placed:
            continue
        budget = interposer_budget()
        if required > budget:
            raise ValueError(f"shared package {label!r} needs at least {required:g} mm² for its installed modules; "
                             f"the silicon interposer budget is {budget:g} mm²")


def _parse_stages(raw, pools, root, *, speculative):
    from noblewoods.design import _TRAINING_PHASES, _input_file, _source_and_scenario
    from noblewoods.layer_pipeline import pipeline_spec

    out = {}
    for index, (name, cfg) in enumerate(_named_rows(raw, "stages").items()):
        _keys(cfg, ["name", "pool", "workload"], ["partition", "placement", "tokenizer_file"])
        if cfg["pool"] not in pools:
            raise ValueError(f"stages.{name} names an unknown pool {cfg['pool']!r}")
        workload = cfg["workload"]
        if not isinstance(workload, dict):
            raise ValueError(f"stages.{name}.workload must contain a model and phase")
        if workload.get("phase") in _TRAINING_PHASES or "optimizer" in workload:
            raise ValueError(f"stages.{name}.workload.phase: training requires schedule.policy training")
        _keys(workload, ["model"], ["revision", "build", "phase", "batch", "context", "precision", "parallelism", "pipeline"])
        partition = cfg.get("partition")
        if partition not in {None, "attention", "ffn"}:
            raise ValueError(f"stages.{name}.partition must be attention or ffn")
        pool = pools[cfg["pool"]]
        source, scenario = _source_and_scenario(
            ("stage source", index), workload, root, hardware=pool.hardware,
            defaults={"parallelism": pool.parallelism}, speculative=speculative)
        if scenario.phase == "train":
            raise ValueError(f"stages.{name}.workload.phase: use a standalone design for a training step")
        pipeline = None
        if "pipeline" in workload:
            if workload["pipeline"] is None:
                raise ValueError(f"stages.{name}.workload.pipeline must be a mapping")
            try:
                pipeline = pipeline_spec(workload["pipeline"], scenario)
            except ValueError as exc:
                raise ValueError(f"stages.{name}.{exc}") from exc
        out[name] = Stage(
            name, cfg["pool"], source, scenario,
            partition, _placements(cfg.get("placement", ()), f"stages.{name}"),
            _input_file(cfg, "tokenizer_file", root), pipeline,
        )
    return out


def _config_identity(src):
    provenance = src.model_config().provenance if not src.is_fixed else {}
    path = src.local_path
    if path.is_dir():
        path = path / "config.json"
    identity = src.ref
    if path.is_file():
        # Local model configs take quantization and checkpoint metadata from their declaring directory.
        identity = path.resolve() if src.is_fixed else (path.parent.resolve(), path.resolve())
    return identity, provenance.get("revision")


def _pool_floor_options(options, hardware):
    boundary = options.get("floor_boundary")
    if not boundary or not boundary.get("resources"):
        return options
    # The serving graph has validated these names across its pools.
    names = boundary_resources(hardware)
    local = {name: amount for name, amount in boundary["resources"].items() if name in names}
    return {**options, "floor_boundary": {**boundary, "resources": local}}


def _stage_rules(stage, pool, options):
    return (*stage.placement, *pool.placement) or options.get("placement", ())


def _stage_score(stage, pool, workload, options):
    options = _stage_options(pool, options)
    if "constraints" in options.get("mapper_options", {}):
        options = {**options, "_mapping_pool": stage.pool}
    rules = _stage_rules(stage, pool, options)
    policy = {**options, "placement": rules} if rules else options
    report, _ = run_point(pool.hardware, workload, policy,
                          cache_sensitivity=not (product_repricing() or product_replays_diagnostics()))
    return report


def _scheduled_mapping_options(options, calls):
    if "constraints" not in options.get("mapper_options", {}):
        return options
    from noblewoods.mapping_control import parse_mapping_rules, validate_scheduled_rules

    return {**options, "_mapping_rules": validate_scheduled_rules(
        parse_mapping_rules(options["mapper_options"]["constraints"]), tuple(calls))}


def _stage_options(pool, options):
    options = _pool_floor_options(options, pool.hardware)
    if pool.control is not None:
        options = {**options, "control": pool.control, "_control_path": pool.control_path}
    if pool.transport_power:
        options = {**options, "_board_power_reserve_w": pool.transport_power.reserve_w}
    return options


def _shared_stage_plans(stages, pools, workloads, options, *, independent_requests, include_single=False,
                        variants=()):
    """Compile each co-resident pool over the workloads its stages can execute."""
    from noblewoods.pool_residency import plan_pool_residence

    by_pool = defaultdict(dict)
    for name, stage in stages.items():
        if stage.source.build.get("expert_routing") is not None:
            # Expert calls reserve their live state per lane in their dedicated pool.
            continue
        rules = _stage_rules(stage, pools[stage.pool], options)
        by_pool[stage.pool][name] = workloads[name], rules
    plans = {}
    for pool_name, members in by_pool.items():
        if len(members) < 2 and not include_single:
            continue
        if len({stages[name].scenario.parallelism for name in members}) != 1:
            raise ValueError("stages sharing a pool require one rank layout; use distinct pools to change parallelism")
        layouts = [[rule for rule in rules if "kv_pages" in rule] for _, rules in members.values()]
        if not independent_requests and any(layout != layouts[0] for layout in layouts[1:]):
            raise ValueError(f"pools.{pool_name}.placement: shared request stages need the same kv_pages layout")
        owners = {}
        for name in members:
            model = _config_identity(stages[name].source)
            owners[name] = model, name if independent_requests else model
        extra = tuple((name, (workload, members[name][1])) for name, workload in variants if name in members)

        def shapes(entries):
            return tuple((name, call.batch, call.seq_len, repr(call.meta.get("call"))) for name, (call, _) in entries)

        key = "shared residence", pool_name, independent_requests, shapes(members.items()), shapes(extra)
        plan = product_input(key, lambda: plan_pool_residence(
            pools[pool_name].hardware, members, options, owners=owners, variants=extra))
        plans.update(dict.fromkeys(members, plan))
    return plans


def _stage_pool_options(plans, stage, pool, workload, options):
    plan = plans.get(stage.name)
    shape = workload.meta.get("call") or {}
    record = ("shared stage options", stage.name, workload.batch, workload.seq_len,
              shape.get("cached_prefix"), shape.get("emit_logits"), id(plan))
    return product_decision(record,
                            lambda: plan.options(stage.name, workload, _stage_rules(stage, pool, options), options)
                            ) if plan else options


def _reserve_pool_capacity(pool, items):
    """Deduplicate matching model tensors on the same pool, reserve maximum shared working space."""
    if len(items) == 1 and items[0][1].expert_routing is not None:
        joint = items[0][1].expert_routing
        rows = {}
        for tier, rank in joint["residency_rank_by_tier"].items():
            usage = joint["ranks"][rank]["capacity_by_tier"][tier]
            rows[tier] = {"rank": rank, "persistent_bytes": usage["resident_bytes"],
                          "workspace_bytes": usage["required_bytes"] - usage["resident_bytes"],
                          "capacity_bytes": usage["capacity_bytes"]}
        return rows
    tensors, used_by_tier, reserved = {}, defaultdict(float), defaultdict(float)
    pool_persistent = defaultdict(float)
    if len({stage.scenario.parallelism for stage, _ in items}) != 1:
        raise ValueError("stages sharing a pool require one rank layout; use distinct pools to change parallelism")
    for stage, r in items:
        identity = _config_identity(stage.source)
        workspace = defaultdict(float)
        persistent = defaultdict(float, r.options.get("pool_reserved_bytes", {}))
        for record in r.residency:
            if record.is_transient:
                continue
            if record.cls == "activation" and not record.retained:
                workspace[record.level] += record.charged_bytes
                continue
            persistent[record.level] += record.bytes
            if "pool_reserved_bytes" in r.options:
                # The compiled pool layout already distinguishes shared objects
                # from independent request state when it computes peer bytes.
                continue
            key = identity, record.tensor, record.cls, record.fmt
            prior = tensors.get(key)
            if prior and prior[0] != record.level:
                raise ValueError(f"pool {stage.pool}: stages place shared tensor {record.tensor} on different tiers; "
                                 "explicit migration within a pool is required")
            tensors[key] = record.level, max(prior[1] if prior else float(), record.bytes)
        for level in r.levels:
            pool_persistent[level.name] = max(pool_persistent[level.name], persistent[level.name])
            # Active slots, staging and mapping workspace coexist within a stage.
            reserved[level.name] = max(reserved[level.name], workspace[level.name] + level.reserved_staging_bytes
                                       + level.reserved_scratch_bytes)
    for tier, size in tensors.values():
        used_by_tier[tier] += size
    busiest = {}
    for _, r in items:
        for level in r.levels:
            if level.busiest_reticle_bytes is not None:
                busiest[level.name] = max(busiest.get(level.name, float()), level.busiest_reticle_bytes)
    rows = {}
    for tier in pool.hardware.memory:
        used_by_tier[tier.name] = max(used_by_tier[tier.name], pool_persistent[tier.name])
        demand = used_by_tier[tier.name] + reserved[tier.name]
        capacity = level_capacity(pool.hardware, tier)
        if demand > capacity + _REL_TOL:
            raise CapacityError(f"pool {items[0][0].pool}: {tier.name} needs {demand:g} B of shared stage residence and "
                             f"workspace per rank, only {capacity:g} B installed")
        rows[tier.name] = {"persistent_bytes": used_by_tier[tier.name], "workspace_bytes": reserved[tier.name],
                           "capacity_bytes": capacity}
        if tier.name in busiest:
            # Each stage's evaluation already rejects a reticle overrun.
            limit = next(level.reticle_capacity_bytes for _, r in items for level in r.levels if level.name == tier.name)
            rows[tier.name].update(busiest_reticle_bytes=busiest[tier.name], reticle_capacity_bytes=limit)
    return rows


def _merge_capacity(target, tiers):
    for tier, sizes in tiers.items():
        prior = target.get(tier)
        footprint = sizes["persistent_bytes"] + sizes["workspace_bytes"]
        if prior is None or footprint > prior["persistent_bytes"] + prior["workspace_bytes"]:
            target[tier] = sizes


def _stage_result(stage, workload, report, pool, uses):
    from noblewoods.design import _constraints

    constraints = ({"physical_floor": report.physical_floor} if product_pricing()
                   else _constraints(report, include_expert_routing=True))
    vector_storage = workload.meta.get("precision", {}).get("vector_weights")
    energy = energy_value(report)
    clock = _clock_profile(report, workload.seq_len)
    return {
        "name": stage.name, "pool": stage.pool, "phase": workload.phase,
        "model": stage.source.ref, "partition": stage.partition,
        **({"sampling": workload.meta["sampling"]} if "sampling" in workload.meta else {}),
        **({"vector_parameter_storage": vector_storage} if vector_storage is not None else {}),
        "seconds_per_call": report.step_time_s, "energy_j_per_call": energy,
        "calls_per_request": uses, "service_seconds_per_request": report.step_time_s * uses,
        "energy_j_per_request": scale(energy, uses), "active_ranks": workload_chips(workload),
        "installed_ranks_per_replica": pool.hardware.system.chips, "replicas": pool.replicas,
        "feasible": report.feasible, "infeasibility_reasons": report.infeasibility_reasons,
        **report.expert_status(),
        **sram_temperature_status((report.thermal_detail,)),
        "constraints": constraints,
        **({"fixed_operation_time": report.fixed_operation_time} if report.fixed_operation_time else {}),
        **({"software_control": report.software_control} if report.software_control else {}),
        **({"clock_profiles": [clock]} if clock else {}),
    }


def _combine_routing_status(row, profiles):
    if not profiles:
        return
    statuses = {profile["precision_status"] for profile in profiles}
    row["precision_status"] = ("unverified" if "unverified" in statuses else
                               "converged" if "converged" in statuses else "exact")
    for key in ("precision_reasons", "unverified_reasons"):
        row[key] = list(dict.fromkeys(reason for profile in profiles for reason in profile[key]))


def _clock_profile(report, context):
    if report.clock_limited_by:
        return {"context": context, "limited_by": report.clock_limited_by,
                "effective_clock_ghz": report.effective_clock_ghz, "thermal_policy": report.thermal_policy}


def _serving_link(name, link, pools, pair, placed, trace, *, asserted=None):
    derived = isinstance(link, dict) and "derive" in link
    if derived:
        from noblewoods.serving_serdes import characterize_port

        common, width, clock = characterize_port(name, link, (pools[p] for p in pair), placed, trace)
        length = trace
        with_network_energy(common, link, f"links.{name}")
        leakage = common["transceiver"]["endpoint_leakage_w"]
    else:
        from noblewoods.link_characterization import apply_endpoint_characterization, apply_kr4_link_default

        _keys(link, ["attachment", "lanes", "lane_gbps"],
              ["length_mm", "endpoint_length_mm", "price_energy", "transfer_clock_ghz", "endpoint_characterization"])
        medium = _sku(link["attachment"], "attachments")
        if isinstance(medium.get("ethernet"), dict):
            raise ValueError(f"link {name!r}: serving requires a placed electro-optic adapter and a MAC client "
                             "transfer boundary; use the Ethernet attachment for hardware.system.between")
        if medium["geometry"] != "edge" or medium["kind"] not in {"interposer_25d", "serdes", "offchip"}:
            raise ValueError(f"link {name!r} requires a lateral or off-package network attachment")
        on_package = medium["kind"] == "interposer_25d" or medium.get("network_scope") == "within"
        if on_package:
            a, b = (pools[p] for p in pair)
            if not a.package or a.package != b.package or any(
                    p.hardware.system.chips != 1 or p.replicas != 1 for p in (a, b)):
                raise ValueError(f"interposer link {name!r} needs two single-chip pools in the same declared package")
            areas = [p.hardware.capabilities.installation.get("interposer_outline_mm2") or
                     p.hardware.package.area_mm2 for p in (a, b)]
            if not all(p.hardware.meta["fabric"].get("floorplan") for p in (a, b)) and (
                    sum(areas) > interposer_budget()):
                raise ValueError(f"interposer link {name!r} exceeds the shared package outline")
        nodes = tuple(sorted({pools[pool].hardware.tech for pool in pair}))
        validate_electrical_process(medium.get("ethernet"), nodes, f"links.{name}.attachment")
        lanes, rate = link["lanes"], link["lane_gbps"]
        if (type(lanes) is not int or lanes <= 0 or type(rate) not in (int, float) or
                not isfinite(rate) or not 0 < rate <= medium["gbps_per_lane"]):
            raise ValueError(f"link {name!r} needs positive lane count and a rate up to "
                             f"{medium['gbps_per_lane']:g} Gb/s per lane")
        if trace is not None and "length_mm" in link:
            raise ValueError(f"links.{name}.length_mm: conflicts with the shared hardware.floorplan geometry")
        declaration = {"length_mm": trace} if trace is not None else link
        length, reach = attachment_length(medium, declaration, f"links.{name}")
        minimum = layout_default("interposer_device_clearance_mm", "mm") if on_package else float()
        if length < minimum or (reach is not None and length > reach):
            ceiling = f" and at most {reach:g} mm" if reach is not None else ""
            raise ValueError(f"link {name!r} length must be at least {minimum:g} mm{ceiling}")
        bw = _port_rate(lanes, rate)
        if "route_circuit" in medium and len(nodes) != 1:
            raise ValueError(f"links.{name}: the routed attachment requires matching endpoint technologies")
        physical_link = _link(medium, bw, length, lanes, nodes=nodes, technology=nodes[0])
        with_network_energy(physical_link, link, f"links.{name}")
        ethernet = physical_link.get("ethernet")
        if "endpoint_characterization" in link and not ethernet:
            raise ValueError(f"links.{name}.endpoint_characterization: requires a MAC client boundary")
        host_node = "freepdk45" if nodes == ("45nm",) else None
        apply_endpoint_characterization(physical_link, link, f"links.{name}", host_node=host_node)
        if ethernet:
            from noblewoods.ethernet import rates

            link_assertions = {quantity for key, quantity in (("energy_pj_per_bit", "energy_pj_per_bit"),
                                                               ("phy_idle_power_w", "leakage_w_per_lane"))
                               if asserted and f"links.{name}.{key}" in asserted}
            apply_kr4_link_default(physical_link, link["attachment"], priced=link.get("price_energy", True),
                                   asserted=link_assertions)
            raw, mac, payload = rates(ethernet)
            bw = payload
        common = {
            "bandwidth_bytes_per_s": bw, "attachment": link["attachment"],
            "latency_s": physical_link["latency_ns"] * NS,
            "propagation_s": length / propagation_velocity(medium) * NS,
            "energy_pj_per_bit": physical_link["energy_pj_per_bit"], "source": physical_link["source"],
            "assumptions": physical_link["assumptions"],
            "timing_unknown": physical_link.get("timing_unknown", ()),
        }
        if ethernet:
            common.update(ethernet=ethernet, raw_signaling_bytes_per_s=raw, mac_bytes_per_s=mac,
                          phy_idle_power_w=(physical_link["leakage_w_per_lane"] * lanes
                                            if physical_link["leakage_w_per_lane"] is not None else None),
                          endpoint_bytes_per_s=physical_link.get("endpoint_bytes_per_s"))
            if common["phy_idle_power_w"] is not None:
                # Installed PHY standby is charged over the service interval whatever supplied it:
                # an assertion, an endpoint characterization or the labeled complete-link estimate.
                common["phy_idle_source_field"] = f"links.{name}.phy_idle_power_w"
            common["assumptions"] = {**common["assumptions"],
                "serving_wire_energy": "Incremental energy across both endpoints per MAC client payload bit.",
                "serving_phy_idle": "Watts per installed endpoint, with matching full-duplex PHYs at the two pools.",
                "serving_endpoint_intake": "MAC client intake per direction at the slower endpoint."}
        if circuits := physical_link.get("link_circuits"):
            common["link_circuits"] = circuits
            if "routed_lane" in circuits:
                common["assumptions"] = {**common["assumptions"],
                    "serving_wire_energy": f"Cross-pool transfer energy covers active wire bits at "
                                           f"{physical_link['activity']:g} activity. Idle power and trace-dependent "
                                           "wire activity are outside the cross-pool transfer ledger."}
        width = attachment_shoreline_mm(medium, _port_rate(lanes, rate), lanes)
        clock = link.get("transfer_clock_ghz", physical_link.get("transfer_clock_ghz"))
        leakage = 0.0
    return {"pools": pair, "length_mm": length, **common}, width, clock, leakage


def _compile_transfers(raw, links, stages, pools, *, asserted=None):
    if not isinstance(raw, list) or not isinstance(links, dict):
        raise ValueError("transfers must be a list and links a mapping")
    from noblewoods.floorplan_serving import distance, endpoint as placed_endpoint, package_groups, shared_traces, shorelines
    from noblewoods.asserted import compile_serving_links, serving_link_declarations

    layout_policy = catalog()["layout"]
    package_groups(pools)
    paths = {}
    used_names, used_pool_ports = set(), defaultdict(list)
    adapter_inputs = defaultdict(dict)
    output = []
    for cfg in raw:
        if not isinstance(cfg, dict):
            raise ValueError("each transfer must be a mapping")
        _keys(cfg, ["from", "to", "tensor", "link"], ["overlap"])
        left, right = cfg["from"], cfg["to"]
        if left not in stages or right not in stages or stages[left].pool == stages[right].pool:
            raise ValueError("transfer endpoints must name stages on two different pools")
        if cfg["tensor"] not in {"kv_cache", "activation", "tokens", "logits"}:
            raise ValueError("transfer tensor must be kv_cache, activation, tokens or logits")
        if cfg["tensor"] == "kv_cache" and any(
            "kv_pages" in rule for key in (left, right)
            for rule in _stage_rules(stages[key], pools[stages[key].pool], {})
        ):
            raise ValueError("transfers: placement.kv_pages needs a co-located cache; split KV handoff is unsupported")
        if not isinstance(cfg.get("overlap", False), bool):
            raise ValueError("transfer.overlap must be a boolean")
        name = cfg["link"]
        pair = frozenset((stages[left].pool, stages[right].pool))
        if name not in links:
            raise ValueError(f"transfer names unknown link {name!r}")
        if name in used_names and paths[name]["pools"] != pair:
            raise ValueError(f"link {name!r} connects only one physical pool pair")
        if name not in used_names:
            for pool in sorted(pair):
                if not pools[pool].hardware.capabilities.installation.get("dies"):
                    raise ValueError(f"pools.{pool}.hardware.dies: provide a physical endpoint for links.{name}")
            link = links[name]
            if isinstance(link, dict) and "endpoint_profile" in link:
                raise ValueError(f"links.{name}.endpoint_profile: unrecognized field")
            for pool_name in sorted(pair):
                fabric = pools[pool_name].hardware.meta.get("fabric", {})
                if not any(die["role"] == "logic" for die in fabric.get("dies", ())):
                    raise ValueError(f"pools.{pool_name}.hardware: links.{name} needs physical adapter placement inventory")
            derived = isinstance(link, dict) and "derive" in link
            placed = {pool: placed_endpoint(pools[pool], pool, name, derive=derived) for pool in sorted(pair)}
            pins = shared_traces(pools, placed)
            traces = [distance(*points.values()) if points else None for points in pins]
            if len(traces) > 1:
                if not derived:
                    raise ValueError(f"links.{name}.derive: replicated interposer ports require a circuit operating point")
                if any(pools[pool].replicas != 1 or pools[pool].hardware.system.chips != len(traces) for pool in pair):
                    raise ValueError(f"links.{name}: place every chip of one replica per pool in the shared package")
            physical = {trace: _serving_link(name, link, pools, pair, placed, trace, asserted=asserted)
                        for trace in dict.fromkeys(traces)}
            physical = [physical[trace] for trace in traces]
            path, width, clock, leakage = physical[0]
            if len(physical) > 1:
                if any(c != clock for _, _, c, _ in physical):
                    raise ValueError(f"links.{name}: chip links need one adapter clock per pool")
                width = max(w for _, w, _, _ in physical)
                leakage = max(idle for _, _, _, idle in physical)
                path = {**path, "adapter_phy_leakage_w_bound": leakage,
                        "chip_links": [{**row, "pins_mm": points, "phy_leakage_w": idle}
                                       for (row, _, _, idle), points in zip(physical, pins, strict=True)]}
            paths[name] = path
            common = path
            trace = traces[0]
            bw = common["bandwidth_bytes_per_s"]
            lengths = link.get("endpoint_length_mm", {})
            if not isinstance(lengths, dict) or set(lengths) - pair:
                raise ValueError(f"link {name!r}: endpoint_length_mm can only name the connected pools")
            if any(placed.values()):
                paths[name]["length_source"] = ("placement" if trace is not None else
                                                "declared scalar" if "length_mm" in link else "catalog scalar")
                paths[name]["endpoint_placements"] = placed
            if "transfer_clock_ghz" in link:
                from noblewoods.clock_domains import validate_handoff_clock

                # The participating adapters apply their own crossing geometry and style.
                validate_handoff_clock(clock, f"links.{name}.transfer_clock_ghz", protocol=True)
            for pool in pair:
                if placed[pool] is not None:
                    if pool in lengths:
                        raise ValueError(f"links.{name}.endpoint_length_mm.{pool}: conflicts with hardware.floorplan")
                    adapter_inputs[pool][name] = {"bandwidth_bytes_per_s": bw,
                                                  "route_length_mm": placed[pool]["length_mm"], "placement": placed[pool],
                                                  "shoreline_mm": width, "transfer_clock_ghz": clock,
                                                  "transfer_clock_is_protocol": not derived and "transfer_clock_ghz" not in link,
                                                  **({"phy_leakage_w": leakage} if leakage else {})}
                    continue
                used_pool_ports[pool].append(width)
                adapter_inputs[pool][name] = {
                    "bandwidth_bytes_per_s": bw, "transfer_clock_ghz": clock,
                    "transfer_clock_is_protocol": "transfer_clock_ghz" not in link,
                    **({"route_length_mm": lengths[pool]} if pool in lengths else {}),
                }
            used_names.add(name)
        if "chip_links" in paths[name]:
            from noblewoods.serving_shards import validate_shard_layout

            if isinstance(stages[left], Stage):
                validate_shard_layout(name, cfg["tensor"], stages[left], stages[right], pools)
        output.append({**cfg, "overlap": cfg.get("overlap", False)})
    if set(links) - used_names:
        raise ValueError("links must be referenced by at least one transfer")
    shorelines(pools, adapter_inputs, layout_policy)
    for pool, extra in used_pool_ports.items():
        compute = next(d for d in pools[pool].hardware.capabilities.installation["dies"] if d["role"] == "logic")
        budget = compute["placement_budget"]
        ports = [*budget["edge_ports"], *({"owner": f"pool {pool} serving link", "mm": width,
                                          "outside_area_mm2": float()} for width in extra)]
        fraction = (compute["edge_fraction"] if "edge_fraction" in compute else
                    layout_default("edge_fraction", "fraction", bounds=(0, 1)))
        _layout_edges(f"pool {pool}", sqrt(compute["area_mm2"]),
                      fraction, ports, layout_default("interposer_device_clearance_mm", "mm"))
    for name, inventory in adapter_inputs.items():
        hw = pools[name].hardware
        adapters = compile_transport_routes(hw, name, inventory)
        for link, adapter in adapters.items():
            paths[link].setdefault("endpoints", {})[name] = adapter
        fabric = hw.meta["fabric"]
        if adapters and fabric.get("power_delivery"):
            # A stage-only load map excludes serialization scheduled
            # outside the stage, even where the adapter has a physical host.
            hw.meta["_power_delivery_unplaced_transport"] = True
        if floorplan := fabric.get("floorplan"):
            from noblewoods.floorplan_fabric import route_families

            hw.meta["serving_adapter_idle_w"] = {link: adapter.idle_w for link, adapter in adapters.items()}
            floorplan["route_families"] = route_families(fabric)
    asserted = serving_link_declarations({} if asserted is None else asserted)
    # Apply a declared operating point independently at each physical trace.
    # In particular, every trace must satisfy its own propagation lower bound.
    for name, path in paths.items():
        if "chip_links" not in path:
            continue
        scoped = {key: value for key, value in asserted.items()
                  if max((candidate for candidate in paths if key.startswith(f"links.{candidate}.")),
                         key=len, default=None) == name}
        for chip, link in enumerate(path["chip_links"]):
            endpoints = {pool: replace(adapter, idle_w=adapter.idle_w - path["adapter_phy_leakage_w_bound"]
                                       + link["phy_leakage_w"]) for pool, adapter in path["endpoints"].items()}
            compiled = {name: {**link, "endpoints": endpoints}}
            compile_serving_links(compiled, scoped)
            path["chip_links"][chip] = compiled[name]
    compile_serving_links(paths, asserted)
    for path in paths.values():
        path["effective_bandwidth_bytes_per_s"] = min(
            path["bandwidth_bytes_per_s"], path.get("endpoint_bytes_per_s") or float("inf"),
            *(adapter.effective_bandwidth_bytes_per_s for adapter in path["endpoints"].values()))
        for name, adapter in path["endpoints"].items():
            idle = pools[name].hardware.meta.get("serving_adapter_idle_w")
            if idle is not None:
                if "chip_links" in path:
                    watts = tuple(link["endpoints"][name].idle_w for link in path["chip_links"])
                    pools[name].hardware.meta.setdefault("serving_adapter_idle_w_by_chip", {})[adapter.name] = watts
                    idle[adapter.name] = max(watts)
                else:
                    idle[adapter.name] = adapter.idle_w
    return output, paths


def _reserve_transport_power(stages, pools, edges, paths, demand, distribution):
    from noblewoods.fixed_plan import ReplayUnavailable
    from noblewoods.range_transport import endpoint_standby_w

    # All installed adapters draw standby. Only a route used by the scored
    # workload can serialize bytes concurrently with compute.
    reachable = True
    if isinstance(demand, dict):
        if "prefill_fraction" in demand:
            reachable = _prefill_fraction(demand, stages) > 0
        if "prompt_chunk_tokens" in demand:
            if distribution is None:
                reachable &= demand.get("decode_tokens", _serving_defaults()["decode_tokens"]) != 1
            else:
                reachable &= any(case.output_tokens > 1 for case in distribution[0].values())
    overlapping = {edge["link"] for edge in edges if reachable and edge["overlap"]}
    for name, pool in pools.items():
        package = pool.hardware.package
        attached = {link: path for link, path in paths.items() if name in path["endpoints"]}
        if attached and package.power_limit_w is not None:
            reserves, unchecked = {}, {}
            for link, path in attached.items():
                if path.get("ethernet") and path["phy_idle_power_w"] is None:
                    unchecked[link] = "installed Ethernet PHY idle power is unavailable"
                if link not in overlapping:
                    continue
                for hop in path.get("chip_links", (path,)):
                    if hop["energy_pj_per_bit"] is None:
                        missing = "payload wire energy is unavailable"
                        unchecked[link] = f"{unchecked[link]}; {missing}" if link in unchecked else missing
                        continue
                    bound = wire_power(hop, path.get("range_costs"))
                    if bound is None:
                        unchecked.setdefault(link, "per-message energy has no per-message occupancy for the power bound")
                        bound = wire_power(hop)
                    reserves[link] = max(reserves.get(link, 0.0), bound)
            standby_w = fsum(endpoint_standby_w(path, name) for path in attached.values())
            if "serving_adapter_idle_w" not in pool.hardware.meta:
                standby_w += fsum(path["endpoints"][name].idle_w for path in attached.values())
            # Bound each board by the full path wire power until endpoint rails are known.
            pool.transport_power = TransportPower(
                package.power_limit_w, package.power_limit_scope or "step", standby_w, reserves, unchecked,
            )


def _payload_kv(src, dst, source, target):
    if _config_identity(src.source) != _config_identity(dst.source):
        raise ValueError("KV transfer requires the same model and revision at both stages")
    if any(t.cls == "recurrent_state" for t in source.tensors().values()):
        raise ValueError("transfers: separate prompt and generation pools need a recurrent or indexed state handoff "
                         "in addition to KV")
    if source.seq_len != target.seq_len:
        raise ValueError("prefill and decode must agree on prompt context and batch for the KV transfer")

    def transferred(stage, workload):
        ranks = stage.scenario.parallelism.tp * stage.scenario.parallelism.dp
        return {t.name: (t.bytes * ranks, t.fmt) for t in workload.tensors().values() if t.cls == "kv_cache"}

    left, right = transferred(src, source), transferred(dst, target)
    if not left:
        raise ValueError("KV transfer found no KV tensors for the source stage")
    if left != right:
        names = left.keys() | right.keys()
        mismatch = next(name for name in sorted(names) if left.get(name) != right.get(name))
        source_bytes, source_fmt = left.get(mismatch, (0, "absent"))
        target_bytes, target_fmt = right.get(mismatch, (0, "absent"))
        raise ValueError(f"KV transfer {src.name} to {dst.name}: {mismatch} occupies {source_bytes:g} B "
                         f"({source_fmt}) at the sender and {target_bytes:g} B ({target_fmt}) at the receiver. "
                         "Use matching KV formats and layouts with equal KV replication; the handoff cannot "
                         "replicate or deduplicate KV heads.")
    return {name: size for name, (size, _) in left.items()}


def _activation_payload(src, dst, partitions):
    if src.name not in partitions or dst.name not in partitions:
        raise ValueError("activation transfers need explicitly partitioned model stages")
    sender, receiver = partitions[src.name], partitions[dst.name]
    payload = []
    if src.scenario.parallelism.dp != dst.scenario.parallelism.dp:
        raise ValueError("activation transfers need one shared data-parallel batch layout")
    if sender.outputs.keys() != receiver.inputs.keys():
        raise ValueError(f"activation boundary applications differ between {src.name} and {dst.name}")
    for layer, values in sender.outputs.items():
        other = receiver.inputs[layer]
        if values.keys() != other.keys():
            raise ValueError(f"activation interfaces differ between {src.name} and {dst.name} at application {layer}")
        for name, t in values.items():
            if t.fmt != other[name].fmt or t.bytes != other[name].bytes:
                raise ValueError(f"activation {name} has different sizes or formats on the two stages")
        payload.append(tuple(values.values()))
    if not payload:
        raise ValueError(f"no activation boundaries connect {src.name} to {dst.name}")
    return payload


def _kv_endpoint(hw, stage, report, sizes, *, writes, floor_resources=None, completions=None,
                 include_rank_peak=False, missing=None, heat_j=None):
    """Price explicit copies from or to the stage's physical KV residence."""
    rank_count = stage.scenario.parallelism.tp * stage.scenario.parallelism.dp
    lanes = getattr(report, "expert_residency_by_lane", ()) or (report.residency,)
    absent = set() if missing is None else missing
    seconds, energy, peak_j = float(), float(), float()
    for records in lanes:
        transfers = defaultdict(dict)
        for record in records:
            if record.cls == "kv_cache" and not record.is_transient and record.tensor in sizes:
                size = sizes[record.tensor] / rank_count
                transfers[record.level][record.tensor] = (LevelTraffic(write_bytes=size) if writes else
                                                           LevelTraffic(read_bytes=size))
        allocated = [tensor for tier in transfers.values() for tensor in tier]
        if not sizes or len(allocated) != len(sizes) or set(allocated) != sizes.keys():
            raise ValueError(f"stage {stage.name} is missing some KV transfer tensors in its physical residence")
        if floor_resources is not None:
            merge_resource_max(floor_resources, transfer_memory_floor(hw, transfers))
        lane_ranks = rank_count / len(lanes)
        elapsed, joules, timing = _kv_rank_copy(
            hw, transfers, report, lane_ranks, absent, label=f"stage {stage.name} KV handoff", heat_j=heat_j)
        if joules is not None:
            peak_j = max(peak_j, joules / lane_ranks)
        seconds = maximum(seconds, elapsed)
        energy = nullable_sum(energy, joules)
        if completions is not None:
            completions.append(timing)
    return (seconds, energy, peak_j if energy is not None else None) if include_rank_peak else (seconds, energy)


def _kv_rank_copy(hw, direct, report, rank_count, missing, *, label, heat_j=None):
    acc = with_staging(hw, direct)
    backend = Fields()
    from noblewoods.serving_transport import price_tensor_wires

    logic, memory = copy_clock_factors(report)
    service, placed_energy_j = price_tensor_wires(hw, acc, backend, heat_j=heat_j, logic=logic, memory=memory)
    energy = rank_count * placed_energy_j
    fabric = hw.meta.get("fabric", {})
    carrier = (fabric.get("carrier_link") or {}).get("from")
    for level in hw.memory:
        for component, node, value in copy_energy_parts(hw, level, acc.get(level.name, {}).values(), backend, missing):
            energy = nullable_sum(energy, rank_count * value * PJ if value is not None else None)
            if heat_j is not None and value:
                if component == "controller":
                    host = fabric.get("memory", {}).get(level.name, {}).get("host")
                    node = carrier if carrier and host == carrier else hw.compute[0].name
                heat_j[node] += value * PJ
    enabled = report.options.get("include_latency", DEFAULT_INCLUDE_LATENCY)
    paths = (charge_paths(memory_paths(hw, acc, backend), service, logic=logic, memory=memory)
             if enabled else ())
    if hw.meta.get("range_memory_delays"):
        from noblewoods.range_transport import require_copy_clock

        require_copy_clock(report, paths, label)
    seconds, timing = endpoint_completion(paths, service, enabled=enabled, logic=logic, memory=memory)
    return seconds, energy, timing


def _transfers(rows, paths, stages, workloads, partitions, requests, *, options,
               proposal_stage=None, lookahead=None, reports=None, pools=None, buffers=None, kv_payload=None,
               pipeline_reports=None, pipeline_chips=None, linked_heat=None, linked_calls=None):
    def endpoint_reports(stage):
        return (pipeline_reports or {}).get(stage.name, (reports[stage.name],))

    def pace(stage, seconds, peak_j, label, *, physical_report=None, record=True):
        if not uses:
            return seconds
        pool = pools[stage.pool]
        report = physical_report if physical_report is not None else busiest_standby_report(endpoint_reports(stage))
        power = pool.transport_power
        reserve = power.reserve_w if power else 0.0
        limit = (power.limit_w if stage.name in (pipeline_reports or {})
                 and power and power.scope == "step" else None)
        paced = copy_seconds(pool.hardware, report, seconds, peak_j, label,
                             additional_idle_w=reserve, board_limit_w=limit)
        if record and paced > seconds:
            throttled.append({"phase": label, "cap_w_per_rank": limit or report.power_limit_w,
                              "added_s_per_call": paced - seconds})
        return paced

    def copy_peak_j(stage, leg):
        pool = pools[stage.pool]
        return leg.peak_rank_energy_j if "serving_adapter_idle_w" in pool.hardware.meta else leg.energy_j

    def kv_leg(stage, sizes, *, writes, floor_resources, completions, missing, ownership=None):
        physical = (pipeline_reports or {}).get(stage.name)
        if physical is None:
            physical = [reports[stage.name]]
        elif pools[stage.pool].hardware.meta.get("fabric", {}).get("wafer_stitch"):
            raise ValueError(f"stages.{stage.name}.workload.pipeline: external KV handoff requires wafer adapter routing")
        seconds, energy, legs = float(), float(), []
        rank_count = stage.scenario.parallelism.tp * stage.scenario.parallelism.dp
        covered = set()
        for index, report in enumerate(physical):
            owned = {record.tensor: sizes[record.tensor] for record in report.residency
                     if record.cls == "kv_cache" and record.tensor in sizes and not record.is_transient}
            if not owned:
                continue
            if covered.intersection(owned):
                raise ValueError(f"stages.{stage.name}.workload.pipeline: duplicate KV handoff ownership")
            covered.update(owned)
            if ownership is not None:
                groups = (pipeline_chips or {}).get(stage.name)
                chips = tuple(groups[index]) if groups else tuple(range(rank_count))
                ownership.update(dict.fromkeys(owned, chips))
            floors = {}
            delay, joules, peak = _kv_endpoint(pools[stage.pool].hardware, stage, report, owned, writes=writes,
                                          floor_resources=floors, completions=completions, missing=missing, include_rank_peak=True)
            label = f"{stage.name} KV {'write' if writes else 'read'}"
            peak = peak if "serving_adapter_idle_w" in pools[stage.pool].hardware.meta else scale(joules, 1 / rank_count)
            paced = pace(stage, delay, peak, label, physical_report=report)
            seconds += paced
            legs.append((paced, peak, report))
            energy = nullable_sum(energy, joules)
            floor_resources.update({f"pipeline-stage-{index}:{key}" if len(physical) > 1 else key: row
                                    for key, row in floors.items()})
        if covered != sizes.keys():
            raise ValueError(f"stages.{stage.name}.workload: physical KV ownership misses a handoff tensor")
        return seconds, energy, legs

    def copy_leg(stage, copies, floors, completions, missing, *, writes, label):
        hw, report = pools[stage.pool].hardware, reports[stage.name]
        leg = price_resident_copy(hw, report, copies, writes=writes, label=label)
        completions.append(leg.memory_completion)
        missing.update(leg.missing_energy)
        merge_resource_max(floors, resident_copy_floor(hw, report, copies, writes=writes))
        return replace(leg, seconds=pace(stage, leg.seconds, leg.peak_rank_energy_j, label))

    output = []
    for cfg in rows:
        source, target = stages[cfg["from"]], stages[cfg["to"]]
        tensor = cfg["tensor"]
        link_name = cfg["link"]
        path = paths[link_name]
        sharded = "chip_links" in path
        chip_messages = None
        source_copy = target_copy = source_energy = target_energy = float()
        source_floor, target_floor = {}, {}
        source_completion, target_completion = [], []
        source_legs, target_legs = [], []
        source_missing, target_missing = set(), set()
        source_heat = Counter() if linked_heat else None
        target_heat = Counter() if linked_heat else None

        throttled = []
        if tensor == "kv_cache":
            from noblewoods.design import _workload

            if source.scenario.phase != "prefill" or target.scenario.phase != "decode":
                raise ValueError("KV transfer must connect prefill to decode")
            sizes = kv_payload
            if sizes is None:
                prefix = workloads[target.name]
                if prefix.seq_len != target.scenario.seq_len:
                    prefix = product_input(("prompt boundary workload", target.name, target.scenario),
                                           lambda: _workload(target.source, _whole_model_scenario(target.scenario)))
                sizes = product_input(("KV transfer payload", source.name, target.name, source.scenario, target.scenario),
                                      lambda: _payload_kv(source, target, workloads[source.name], prefix))
            messages = [sum(sizes.values())]
            uses = requests["prefill_fraction"]
            source_owners, target_owners = {}, {}
            if pipeline_reports:
                source_copy, source_energy, source_legs = kv_leg(
                    source, sizes, writes=False, floor_resources=source_floor,
                    completions=source_completion, missing=source_missing,
                    ownership=source_owners if sharded else None)
                target_copy, target_energy, target_legs = kv_leg(
                    target, sizes, writes=True, floor_resources=target_floor,
                    completions=target_completion, missing=target_missing,
                    ownership=target_owners if sharded else None)
            else:
                source_hw, target_hw = pools[source.pool].hardware, pools[target.pool].hardware
                if linked_heat:
                    source_hw, target_hw = linked_calls[source.name][2], linked_calls[target.name][2]
                source_copy, source_energy, source_peak_j = _kv_endpoint(
                    source_hw, source, reports[source.name], sizes, writes=False,
                    floor_resources=source_floor, completions=source_completion, include_rank_peak=True,
                    missing=source_missing, heat_j=source_heat)
                target_copy, target_energy, target_peak_j = _kv_endpoint(
                    target_hw, target, reports[target.name], sizes, writes=True,
                    floor_resources=target_floor, completions=target_completion, include_rank_peak=True,
                    missing=target_missing, heat_j=target_heat)
                if "serving_adapter_idle_w" not in source_hw.meta:
                    source_peak_j = source_energy
                if "serving_adapter_idle_w" not in target_hw.meta:
                    target_peak_j = target_energy
                source_copy = pace(source, source_copy, source_peak_j, f"{source.name} KV read")
                target_copy = pace(target, target_copy, target_peak_j, f"{target.name} KV write")
                source_legs.append((source_copy, source_peak_j))
                target_legs.append((target_copy, target_peak_j))
            if sharded:
                from noblewoods.serving_shards import kv_chip_messages

                count = len(path["chip_links"])
                if not pipeline_reports:
                    source_owners = target_owners = dict.fromkeys(sizes, tuple(range(count)))
                chip_messages = kv_chip_messages(sizes, source_owners, target_owners, count, link_name)
        elif tensor == "activation":
            boundaries = _activation_payload(source, target, partitions)
            copies = target.scenario.parallelism.dp * target.scenario.parallelism.tp
            per_sender = ceil(target.scenario.parallelism.tp / source.scenario.parallelism.tp)
            messages = [sum(t.bytes for t in values) * copies for values in boundaries]
            if sharded:
                chip_messages = [tuple(size / copies for size in messages)] * copies
            uses = requests["decode_tokens"] if source.scenario.phase == "decode" else requests["prefill_fraction"]
            for tensors in boundaries:
                sent = [BufferCopy(t.name, t.bytes, copies, per_sender) for t in tensors]
                received = [BufferCopy(t.name, t.bytes, copies, 1) for t in tensors]
                read = copy_leg(source, sent, source_floor, source_completion, source_missing, writes=False,
                                label=f"activation from {source.name}")
                write = copy_leg(target, received, target_floor, target_completion, target_missing, writes=True,
                                 label=f"activation to {target.name}")
                source_legs.append((read.seconds, copy_peak_j(source, read)))
                target_legs.append((write.seconds, copy_peak_j(target, write)))
                source_copy += read.seconds
                source_energy = nullable_sum(source_energy, read.energy_j)
                target_copy += write.seconds
                target_energy = nullable_sum(target_energy, write.energy_j)
        elif lookahead is not None:
            uses = _serving_defaults()["transfers_per_speculative_round"]
            if source.name != proposal_stage and tensor == "logits":
                raise ValueError("speculative logits must travel from the proposal stage to verification")
            sent, received, generated = buffers[(source.name, target.name, tensor)]
            read = copy_leg(source, sent, source_floor, source_completion, source_missing, writes=False,
                            label=f"{tensor} from {source.name}")
            write = copy_leg(target, received, target_floor, target_completion, target_missing, writes=True,
                             label=f"{tensor} to {target.name}")
            source_copy, source_energy = read.seconds, read.energy_j
            consume = copy_leg(target, received, target_floor, target_completion, target_missing, writes=False,
                               label=f"{tensor} consume at {target.name}")
            source_legs.append((read.seconds, copy_peak_j(source, read)))
            target_legs.extend((leg.seconds, copy_peak_j(target, leg)) for leg in (write, consume))
            target_copy, target_energy = write.seconds + consume.seconds, nullable_sum(write.energy_j, consume.energy_j)
            if generated:
                materialize = copy_leg(source, generated, source_floor, source_completion, source_missing, writes=True,
                                       label=f"control buffer from {source.name}")
                source_legs.append((materialize.seconds, copy_peak_j(source, materialize)))
                source_copy += materialize.seconds
                source_energy = nullable_sum(source_energy, materialize.energy_j)
            messages = [read.wire_bytes]
        else:
            raise ValueError("tokens and logits transfers require the speculative policy")
        total_bytes = sum(messages)
        from noblewoods.range_transport import endpoint_cost_records, message_cost_records, message_leg

        source_buffer_energy, target_buffer_energy = source_energy, target_energy
        source_adapter = path["endpoints"][source.pool]
        target_adapter = path["endpoints"][target.pool]
        source_idle = adapter_standby(pools[source.pool].hardware, source_adapter, options)
        target_idle = adapter_standby(pools[target.pool].hardware, target_adapter, options)
        shard_rows = []
        if sharded:
            from noblewoods.serving_shards import price_shards

            by_pool = {source.pool: source, target.pool: target}
            reports_by_chip = {
                stage.pool: {chip: report for chips, report in zip(
                    (pipeline_chips or {}).get(stage.name, ()), (pipeline_reports or {}).get(stage.name, ()), strict=True)
                             for chip in chips}
                for stage in (source, target)}

            def pace_chip(pool, chip, seconds, joules):
                stage = by_pool[pool]
                return pace(stage, seconds, joules, f"{stage.name} chip {chip} adapter",
                            physical_report=reports_by_chip[pool].get(chip))

            wire, first, last, shard_rows, range_costs = price_shards(
                path, source.pool, target.pool, chip_messages, pace=pace_chip)
            messages_per_call = sum(row["messages_per_call"] for row in shard_rows)
            range_costs = {term: {key: value if key == "installed_w" else value * uses
                                  for key, value in fields.items()}
                           for term, fields in range_costs.items()}
        else:
            wire = message_leg(path, total_bytes, len(messages), message_sizes=messages)
            first = source_adapter.cost(total_bytes, len(messages), message_sizes=messages)
            last = target_adapter.cost(total_bytes, len(messages), message_sizes=messages)
            # A single rank's adapter may carry the whole payload.
            send_label = f"{source.name} send adapter"
            receive_label = f"{target.name} receive adapter"
            pace(source, first.seconds, first.energy_j, send_label)
            pace(target, last.seconds, last.energy_j, receive_label)
            first = pace_adapter(first, pace(source, 0.0, first.energy_j, send_label, record=False))
            last = pace_adapter(last, pace(target, 0.0, last.energy_j, receive_label, record=False))
            messages_per_call = len(messages)
            range_costs = message_cost_records(path, wire, len(messages), uses)
        time = wire_seconds = labelled(wire.hold_s, f"serving link:{link_name}")
        completion = labelled(wire.completion_s, f"serving link completion:{link_name}")
        energy = wire.dynamic_j
        wire_missing = [f"links.{link_name}.energy_pj_per_bit"] if energy is None else []
        power_failures, power_unverified = [], []
        streaming = not sharded and bool(first.stream_s or last.stream_s)
        from noblewoods.serving_transport import wire_occupancy

        wire_stream = tuple(wire_occupancy(path, size) for size in messages)
        arrival_stream = wire_stream
        if streaming:
            stream_hold, _ = adapter_pipeline(wire_stream, first, last)
            shared, send_boundary, receive_boundary = streamed_handoff(wire_stream, wire.hold_s, first, last)
            time = labelled(shared, f"serving link:{link_name}")
            adapter_startup = send_boundary + receive_boundary
            if wire.trailing_gap_s:
                arrival_stream = (*wire_stream[:-1], wire_occupancy(path, messages[-1], drain=False))
                arrival_hold, _ = adapter_pipeline(arrival_stream, first, last)
                completion = labelled(wire.completion_s + wire.trailing_gap_s + (arrival_hold - stream_hold),
                                      f"serving link completion:{link_name}")

        def pipeline_time(send, receive):
            hold, startup = adapter_pipeline(arrival_stream, send, receive)
            return hold + startup
        if uses:
            for stage, copies, adapter_leg in ((source, source_legs, first), (target, target_legs, last)):
                power = pools[stage.pool].transport_power
                if power is None:
                    continue
                if reason := power.overlap_reason(link_name):
                    power_unverified.append(reason)
                if not reports[stage.name].feasible:
                    continue
                static = standby_board_bound_w(busiest_standby_report(endpoint_reports(stage)))
                label = f"pool {stage.pool}, link {cfg['link']}"
                spare = max(spare_board_bound_w(report) for report in endpoint_reports(stage))
                checks = [power.check(spare, 0.0, 0.0, f"{label} spare board") if spare else None]
                checks.extend(power.check(standby_board_bound_w(physical[0]) if physical else static,
                                          seconds, joules, f"{label} memory copy", memory_copy=True)
                              for seconds, joules, *physical in copies)
                if sharded:
                    side = "source" if stage is source else "target"
                    for row in shard_rows:
                        adapter = row[f"{side}_adapter"]
                        chip = f"{label} chip {row['chip']}"
                        physical = reports_by_chip[stage.pool].get(row["chip"], reports[stage.name])
                        chip_static = standby_board_bound_w(physical)
                        checks.append(power.check(chip_static, adapter["seconds"], adapter["energy_j"], f"{chip} adapter"))
                        if not cfg["overlap"]:
                            checks.append(power.check(chip_static, row["wire_hold_s_per_call"], row["wire_j_per_call"],
                                                      f"{chip} wire", wire=link_name))
                elif adapter_leg.stream_s:
                    if cfg["overlap"] and power.overlap_reason(link_name):
                        checks.append(power.check(static, adapter_leg.seconds, adapter_leg.energy_j, f"{label} adapter"))
                    else:
                        checks.append(power.check_stream(static, adapter_leg, path, f"{label} adapter and wire stream",
                                                         wire=link_name))
                else:
                    checks.append(power.check(static, adapter_leg.seconds, adapter_leg.energy_j, f"{label} adapter"))
                    if not cfg["overlap"]:
                        checks.append(power.check_wire(static, path, messages, f"{label} wire", wire=link_name))
                power_failures.extend(reason for reason in checks if reason)
        send, receive = first.seconds, last.seconds
        source_copy = (labelled(source_copy, f"serving resident copy:{link_name!r}:{source.pool!r}:{source.name!r}:source")
                       + labelled(first.seconds, f"serving adapter:{link_name!r}:{source.pool!r}"))
        target_copy = (labelled(target_copy, f"serving resident copy:{link_name!r}:{target.pool!r}:{target.name!r}:target")
                       + labelled(last.seconds, f"serving adapter:{link_name!r}:{target.pool!r}"))
        adapter_seconds = adapter_startup if streaming else send + receive
        overlap_credit = send + receive - adapter_seconds if streaming else 0.0
        # Saturation reserves each stage separately. Completion reuses the
        # shared stream once, bounded by the slowest member of each message.
        occupied = source_copy + time + target_copy - overlap_credit if streaming else source_copy + time + target_copy
        active = occupied + completion if streaming else source_copy + (time + completion) + target_copy
        def wire_hold(adapter, shared_s):
            if streaming and adapter.stream_s:
                return shared_s - sum(adapter.stream_s)
            return 0.0 if cfg["overlap"] else shared_s

        endpoint_standby_w = {
            side: replica_copy_standby_watts(pools[stage.pool].hardware, endpoint_reports(stage), options)
            for side, stage in (("source", source), ("target", target))
        }
        endpoint_standby = {
            side: tuple(scale(watts, copy_s + wire_hold(adapter, time)) for watts in endpoint_standby_w[side])
            for side, copy_s, adapter in (("source", source_copy, first), ("target", target_copy, last))
        }

        def adapter_visit_standby_energy(send, receive):
            shared_s = streamed_handoff(wire_stream, wire.hold_s, send, receive)[0] if streaming else wire.hold_s
            return sum(sum(watts or 0.0 for watts in endpoint_standby_w[side]) * (leg.seconds + wire_hold(leg, shared_s))
                       for side, leg in (("source", send), ("target", receive)))

        source_adapter_energy = first.energy_j + source_idle * occupied
        source_energy = nullable_sum(source_energy, source_adapter_energy)
        target_adapter_energy = last.energy_j + target_idle * occupied
        target_energy = nullable_sum(target_energy, target_adapter_energy)
        range_wire = {
            "range_retimed_wire": bool(path.get("range_costs")),
            "wire_hold_s_per_request": time * uses,
            "wire_completion_delay_s_per_request": completion * uses,
            "range_costs": range_costs,
        }
        endpoint_costs = endpoint_cost_records((*source_completion, *target_completion), uses)
        if endpoint_costs:
            range_wire.setdefault("range_costs", {}).update(endpoint_costs)
        service_j = (source_energy, target_energy, energy)
        dynamic_transfer_energy = None if None in service_j else total(service_j)
        if linked_heat:
            source_span, _ = source_legs[0]
            target_span, _ = target_legs[0]
            linked_heat.transfer(
                source.pool, target.pool, active, dynamic_transfer_energy, wire, first, last, streaming,
                (source_span, source_buffer_energy, source_heat, source_completion),
                (target_span, target_buffer_energy, target_heat, target_completion),
            )
        standby_j = tuple(joules for components in endpoint_standby.values() for joules in components)
        transfer_energy = nullable_sum(dynamic_transfer_energy, None if None in standby_j else total(standby_j))
        adapter_clock = None if sharded else adapter_handoff_model(active, transfer_energy, {
            "source": (source_adapter, first, source_idle), "target": (target_adapter, last, target_idle)},
            occupied_s=float(occupied), pipeline_time=pipeline_time if streaming else None,
            visit_standby_energy=adapter_visit_standby_energy)
        wire_resource = f"link:{cfg['link']}:{source.pool}>{target.pool}"
        floor_resources = {}
        if sharded:
            for row in shard_rows:
                chip, payload = row["chip"], row["bytes_per_call"]
                floor_resources.update(directed_transfer_resource(
                    f"{wire_resource}:chip/{chip}", payload, row["installed_bytes_per_s"]))
                for side, pool in (("source", source.pool), ("target", target.pool)):
                    floor_resources.update(directed_transfer_resource(
                        f"{side}:adapter:{link_name}:chip/{chip}", payload, row["adapter_bytes_per_s"][pool]))
        else:
            floor_resources.update(directed_transfer_resource(wire_resource, total_bytes, path["bandwidth_bytes_per_s"]))
            for side, stage, adapter in (("source", source, source_adapter), ("target", target, target_adapter)):
                ranks = stage.scenario.parallelism.tp * stage.scenario.parallelism.dp
                floor_resources.update(directed_transfer_resource(f"{side}:adapter:{adapter.name}", total_bytes,
                                                                   ranks * adapter.effective_bandwidth_bytes_per_s))
        for side, buffers_ in (("source", source_floor), ("target", target_floor)):
            floor_resources.update({f"{side}:{name}": {**row, "resource": f"{side}:{row['resource']}"}
                                    for name, row in buffers_.items()})
        transfer_floor = summarize(floor_resources, scope="Lower bound for one transfer call from resident "
                                                          "source to resident destination.")
        timing_enabled = reports[source.name].options.get("include_latency", DEFAULT_INCLUDE_LATENCY)
        timing_unknown, timing_charged = (
            link_stage_gaps(cfg["link"], path["timing_unknown"], path.get("link_circuits")) if timing_enabled
            else ([], []))
        # The wire between pools is the collective side of the transfer: its open stages and the stages its
        # latency charges from labeled estimates. Its endpoint copies are local memory.
        link_completion = collective_completion(timing_unknown, timing_charged) if messages else None
        physical = {key: path[key] for key in (
            "bandwidth_bytes_per_s", "effective_bandwidth_bytes_per_s", "energy_pj_per_bit", "attachment",
            "latency_s", "propagation_s", "length_mm", "source", "assumptions")}
        if path.get("ethernet"):
            physical.update({key: path[key] for key in ("ethernet", "raw_signaling_bytes_per_s", "mac_bytes_per_s",
                                                         "phy_idle_power_w", "endpoint_bytes_per_s")})
        circuits = path.get("link_circuits")
        if sharded:
            from noblewoods.serving_shards import installed_bundle

            physical.update(
                **installed_bundle(path),
                effective_bandwidth_bytes_per_s=total_bytes / active if active else None,
                wire_payload_bytes_per_s=total_bytes / time if time else None,
                energy_pj_per_bit=None if energy is None or not total_bytes else energy / (total_bytes * BITS_PER_BYTE * PJ),
                placed_shards=shard_rows,
            )
        output.append({
            **range_wire, **cfg, "source_pool": source.pool, "target_pool": target.pool, "bytes_per_call": total_bytes,
            "messages_per_call": messages_per_call, "calls_per_request": uses,
            "seconds_per_call": active, "seconds_per_request": active * uses,
            "energy_j_per_request": scale(transfer_energy, uses),
            "link_seconds_per_request": time * uses, "link_energy_j_per_request": scale(energy, uses),
            "source_copy_s_per_request": source_copy * uses, "target_copy_s_per_request": target_copy * uses,
            "adapter_s_per_request": adapter_seconds * uses,
            # A streaming endpoint stays engaged with its message for the whole
            # wire hold, with or without overlap: its FIFO paces it to the
            # slowest member and holds the message until the wire releases it.
            **({"adapter_stream_overlap_s_per_request": overlap_credit * uses,
                **{f"{side}_wire_block_s_per_request": wire_hold(endpoint, time) * uses
                   for side, endpoint in (("source", first), ("target", last)) if endpoint.stream_s},
                "stream_bandwidth_bytes_per_s": total_bytes / stream_hold} if streaming else {}),
            "source_copy_j_per_request": scale(source_energy, uses), "target_copy_j_per_request": scale(target_energy, uses),
            **{f"{side}_{name}_j_per_request": scale(joules, uses)
               for side, components in endpoint_standby.items()
               for name, joules in zip(("clock", "board_standby"), components, strict=True)},
            "source_buffer_j_per_request": scale(source_buffer_energy, uses),
            "target_buffer_j_per_request": scale(target_buffer_energy, uses),
            **({"missing_energy": {side: sorted(paths) for side, paths in
                                   (("source", source_missing), ("target", target_missing), ("wire", wire_missing))
                                   if paths}} if uses and (source_missing or target_missing or wire_missing) else {}),
            "source_adapter_j_per_request": source_adapter_energy * uses,
            "target_adapter_j_per_request": target_adapter_energy * uses,
            **({"adapter_templates": {"source": source_adapter.to_dict(), "target": target_adapter.to_dict()}}
               if sharded else {"source_adapter": source_adapter.to_dict(), "target_adapter": target_adapter.to_dict()}),
            **({"adapter_clock_handoff": adapter_clock} if adapter_clock else {}),
            **({"power_pacing": throttled} if throttled else {}),
            "physical_floor": transfer_floor,
            "memory_completion": completion_summary((*source_completion, *target_completion, link_completion)),
            "endpoint_memory_events": {"source": source_completion, "target": target_completion},
            "unknown_network_stages": dict.fromkeys(timing_unknown),
            **({"power_infeasibility_reasons": list(dict.fromkeys(power_failures))} if power_failures else {}),
            **({"power_unverified_reasons": list(dict.fromkeys(power_unverified))} if power_unverified else {}),
            **physical,
            **({"link_circuits": circuits} if circuits else {}),
            **{key: path[key] for key in ("length_source", "endpoint_placements", "transceiver")
               if key in path and (key != "transceiver" or not sharded)},
        })
    return output


def _finish(policy, stages, transfers, tokens, pools, detail, assumptions, extra=None, *,
            terminal_output=False, adapter_idle_in_stages=None, joint_thermal=None, cohort_results=()):
    pools_busy, links_busy = defaultdict(float), defaultdict(float)
    for stage in stages:
        pools_busy[stage["pool"]] += stage["service_seconds_per_request"]
    for tr in transfers:
        links_busy[tr["link"]] += tr["link_seconds_per_request"]
        for side in ("source", "target"):
            endpoint = tr[f"{side}_pool"]
            pools_busy[endpoint] += tr[f"{side}_copy_s_per_request"]
            # Nonoverlapped DMA also holds each endpoint during wire transfer,
            # and a streaming endpoint is held for its message in either mode.
            pools_busy[endpoint] += tr.get(f"{side}_wire_block_s_per_request",
                                           0.0 if tr["overlap"] else tr["link_seconds_per_request"])
    busy = {
        **{f"pool {p}": seconds / pools[p].replicas for p, seconds in pools_busy.items()},
        **{f"link {name}": seconds for name, seconds in links_busy.items()},
    }
    energy_terms = [row["energy_j_per_request"] for row in (*stages, *transfers)]
    energy = None if None in energy_terms else sum(energy_terms)
    latency = total(s["service_seconds_per_request"] for s in stages) + total(
        t["seconds_per_request"] for t in transfers)
    binding = max(busy, key=busy.get) if policy in {"pipeline", "layer_pipeline", "mixed"} else max(
        [*(("stage " + s["name"], s["service_seconds_per_request"]) for s in stages),
         *(("link " + t["link"], t["seconds_per_request"]) for t in transfers)], key=lambda item: item[1])[0]
    if policy in {"pipeline", "layer_pipeline", "mixed"}:
        service = (maximum(labelled(seconds, name) for name, seconds in busy.items())
                   if tracing() else busy[binding])
    else:
        service = latency
    endpoint_power = {term: row["installed_w"] for tr in transfers for term, row in tr.get("range_costs", {}).items()
                      if row["installed_w"]}
    port_costs = {term: {"installed_w": watts, "event_count": int(True), "local_added_s": float(),
                         "local_added_j": watts * service} for term, watts in endpoint_power.items()}
    if energy is not None and port_costs:
        energy += sum(row["local_added_j"] for row in port_costs.values())
    installed_idle = {}
    for name, pool in pools.items():
        adapters = pool.hardware.meta.get("serving_adapter_idle_w", {})
        if not adapters:
            continue
        watts = sum(adapters.values())
        stage_idle = [stage for stage in stages if stage["pool"] == name
                      and any(term.startswith("static:serving_adapter:")
                              for term in (stage["constraints"].get("energy_j_per_rank") or {}))]
        if not stage_idle and name not in (adapter_idle_in_stages or {}):
            continue
        if adapter_idle_in_stages is None:
            included_active = watts * sum(stage["service_seconds_per_request"] * stage["active_ranks"]
                                           for stage in stage_idle)
            included = included_active
            for stage in stage_idle:
                thermal = stage["constraints"].get("thermal", {})
                idle = thermal.get("installed_idle", {})
                if "adapter_power_w" in idle:
                    included += idle["adapter_power_w"] * stage["service_seconds_per_request"]
                else:
                    included += (thermal.get("energy_balance", {}).get("installed_idle_adapter_j", 0.0)
                                 * stage["calls_per_request"])
        else:
            included = adapter_idle_in_stages.get(name, float())
        per_chip = pool.hardware.meta.get("serving_adapter_idle_w_by_chip", {})
        if per_chip:
            installed = [sum(per_chip[port][chip] if port in per_chip else power for port, power in adapters.items())
                         for chip in range(pool.hardware.system.chips)]
            actual = sum(installed) * pool.replicas * service
        else:
            actual = watts * pool.hardware.system.chips * pool.replicas * service
        installed_idle[name] = {"watts_per_rank": watts, "energy_j_per_request": actual,
                                "in_stage_energy_j_per_request": included,
                                **({"watts_by_chip": installed} if per_chip else {})}
        if energy is not None:
            energy += actual - included
    if installed_idle:
        assumptions = tuple(
            "Energy charges other equipment during modeled service, including board standby on each replica "
            "held by a transfer. "
            "Placed serving adapters stay powered on all installed ranks and replicas for the request interval."
            if item == _serving_assumptions(transfers)[1] else item for item in assumptions)
    active = [stage for stage in stages if stage["calls_per_request"]]
    qualification = sram_temperature_status((*active, joint_thermal or {}, *cohort_results))
    transfer_failures = list(dict.fromkeys(reason for row in transfers
                                          for reason in row.get("power_infeasibility_reasons", ())))
    transfer_unverified = list(dict.fromkeys(reason for row in transfers
                                            for reason in row.get("power_unverified_reasons", ())))
    verified = not qualification and not transfer_unverified and all(stage["feasible"] is not None for stage in active)
    feasible = False if transfer_failures or any(stage["feasible"] is False for stage in active) else True if verified else None
    reasons = [f"{stage['name']}: {reason}" for stage in active
               for reason in stage["infeasibility_reasons"]]
    linked_gap = (joint_thermal is not None and "link" in joint_thermal
                  and joint_thermal["status"] != "within modeled junction limit")
    if linked_gap:
        feasible = False if feasible is False else None
        energy = None
    thermal_gap = (not linked_gap and any(physical_thermal(pool.hardware) for pool in pools.values())
                   and (joint_thermal is None or joint_thermal["status"] != "within modeled junction limit")
                   and (len(active) != 1 or bool(transfers) or active[0]["calls_per_request"] != 1
                        or active[0]["constraints"].get("thermal", {}).get("status") != "within modeled junction limit"))
    nominal_candidate = (not qualification and thermal_gap and feasible is not False and all(
        stage["feasible"] is True or stage.get("nominal_feasible")
        or stage["constraints"].get("expert_routing", {}).get("nominal_feasible")
        for stage in active))
    repeated_thermal = joint_thermal or {}
    if thermal_gap:
        from noblewoods.serving_thermal import assumed_boundary

        joint_evidence = {key: value for key, value in repeated_thermal.items() if key not in ("status", "scope")}
        stage_thermals = []
        for stage in active:
            constraints = stage["constraints"]
            profiles = constraints.get("branches", {}).values() if policy == "speculative" else ()
            stage_thermals.extend(profile.get("thermal") for profile in (profiles or (constraints,)))
        repeated_thermal = assumed_boundary(
            repeated_thermal.get("scope", "Co-resident, repeated, transfer and idle heat loads are not solved jointly."),
            stage_thermals, **{**joint_evidence, **qualification})
        if feasible is None and nominal_candidate and not transfer_unverified:
            feasible = True
    from noblewoods.fixed_operation_time import aggregate

    timing_calls = []
    for row in stages:
        if terms := row.get("fixed_operation_time"):
            dispatch = {**terms["launch_dispatch"], "consumer": {"stage": row["name"], "pool": row["pool"]}}
            timing_calls.append((row.get("timing_weight", row["calls_per_request"]),
                                 {**terms, "launch_dispatch": dispatch}))
    timing = aggregate(timing_calls, transfers)

    missing = [f"stages.{stage['name']}.{path}" for stage in active
               for path in stage.get("constraints", {}).get("metric_coverage", {}).get("step_energy", ())]
    missing.extend(f"transfers.{row['from']}.{row['to']}.{side}.{path}" for row in transfers
                   if row.get("calls_per_request", row.get("seconds_per_request"))
                   for side, paths in row.get("missing_energy", {}).items() for path in paths)
    # Installed endpoints draw standby for the service interval even if this
    # request makes no calls over the link.
    missing_phy_idle = {f"links.{row['link']}.phy_idle_power_w" for row in transfers
                        if "phy_idle_power_w" in row and row["phy_idle_power_w"] is None}
    if missing_phy_idle:
        energy = None
        missing.extend(missing_phy_idle)
    if joint_thermal and (energy_gap := joint_thermal.get("request_energy_unavailable_reason")):
        missing.append(energy_gap)
        assumptions = tuple(
            "The joint ledger resolves scheduled dynamic energy. " + energy_gap
            if item == _serving_assumptions(transfers)[1] else item for item in assumptions)
        if not thermal_gap and "packages" in joint_thermal:
            energy = None
    elif joint_thermal and any(stage["energy_j_per_request"] is None and "isolated_profile_energy_j_per_request" in stage
                               for stage in active):
        # Isolated call prices stand in for leakage over the unsolved repeated cycle, so name that gap.
        from noblewoods.serving_thermal import REQUEST_ENERGY_GAP

        missing.append(REQUEST_ENERGY_GAP)
    expert_status = {}
    precise = True
    if linked_gap or transfer_unverified or any("feasibility_status" in stage for stage in active):
        precision_reasons = [f"{stage['name']}: {reason}" for stage in active
                             for reason in stage.get("precision_reasons", ())]
        completion_gaps = [f"{row['name'] if 'name' in row else row['link']}: physical completion unavailable: "
                           + ", ".join(row.get("constraints", row)["memory_completion"]["missing"])
                           for row in (*active, *transfers) if row["calls_per_request"] and
                           (row.get("constraints", row).get("memory_completion") or {}).get("status") == "incomplete"]
        if completion_gaps and feasible:
            feasible = None
        precision_reasons = list(dict.fromkeys((*precision_reasons, *completion_gaps)))
        precise = not precision_reasons
        sampled = any(stage.get("precision_status") == "converged" for stage in active)
        expert_status = {
            "feasibility_status": "unverified" if feasible is None else "feasible" if feasible else "infeasible",
            "unverified_reasons": list(dict.fromkeys([
                *(f"{stage['name']}: {reason}" for stage in active for reason in stage.get("unverified_reasons", ())
                  if feasible is None or not thermal_gap
                  or reason != (stage["constraints"].get("thermal") or {}).get("reason")),
                *transfer_unverified, *completion_gaps,
                *(joint_thermal["missing"] if linked_gap else ())])),
            "precision_status": "unverified" if not precise else "converged" if sampled else "exact",
            "precision_reasons": precision_reasons,
            **({"metrics_scope": "conditional routing estimate"} if feasible is True and not precise else {}),
        }
    if thermal_gap:
        expert_status.update(feasibility_status="unverified" if feasible is None else
                             "feasible" if feasible else "infeasible")
        if feasible:
            expert_status["metrics_scope"] = (repeated_thermal["status"] if precise
                                              else f"conditional routing estimate, {repeated_thermal['status']}")
        expert_status.setdefault("precision_status", "exact")
        expert_status.setdefault("precision_reasons", [])
    elif joint_thermal and joint_thermal["status"] == "within modeled junction limit":
        expert_status["metrics_scope"] = ("joint thermal throughput with estimated repeated-request energy"
                                          if energy is not None and joint_thermal.get("request_energy") else
                                          "joint thermal throughput with unavailable request energy")
    if qualification:
        energy = None
        expert_status.update(qualification, metrics_scope="unqualified SRAM temperature")
    cache_rows = []
    for stage in active:
        if cache := stage.get("constraints", {}).get("hardware_cache"):
            calls = stage["calls_per_request"]
            if first := stage.get("cache_call_state", {}).get("first_call"):
                cache_rows.append((stage["pool"], stage["active_ranks"], first["hardware_cache"]))
                calls -= 1
            cache_rows.append((stage["pool"], calls * stage["active_ranks"], cache))
    cache_summary = {}
    if cache_rows:
        from noblewoods.cache_traffic import aggregate_cache_rows

        cache_summary = aggregate_cache_rows(cache_rows)
        pool_for_stage = {stage["name"]: stage["pool"] for stage in active}
        for transfer in transfers:
            if any(pool_for_stage.get(transfer[direction]) in cache_summary for direction in ("from", "to")):
                transfer["hardware_cache_boundary"] = "Materialized transfer through backing storage, bypassing cache tags."
    if port_costs:
        assumptions = (*assumptions, "Installed serving-link PHY standby is charged once per endpoint over "
                       "the throughput interval, separately from board standby during transfers.")
    return {
        "kind": "serving_graph", "stages": stages, "transfers": transfers,
        **({"fixed_operation_time": timing} if timing else {}),
        **({"range_port_costs": port_costs} if port_costs else {}),
        **({"thermal": repeated_thermal} if repeated_thermal else {}),
        "schedule": {"policy": policy, "pool_seconds_per_request": dict(pools_busy),
                     "link_seconds_per_request": dict(links_busy), "expected_request_latency_s": latency,
                     **({"timing_scope": "Diagnostic timing at the attempted operating point."} if qualification else {}),
                     "throughput_interval_s": (service if not qualification and (feasible or nominal_candidate
                                               or (product_pricing() and feasible is False)) else None),
                     **(extra or {})},
        **({"placed_adapter_idle": installed_idle} if installed_idle else {}),
        "results": {"tokens_per_s": tokens / service if feasible and precise and service else None,
                    "tokens_per_j": (tokens / energy if feasible and precise and energy is not None
                                     and float(energy) else None),
                    **({"nominal_tokens_per_s": tokens / service if nominal_candidate and precise and service else None,
                        "nominal_tokens_per_j": (tokens / energy if nominal_candidate and precise
                                                 and energy is not None and float(energy) else None)}
                       if thermal_gap and feasible is None else {}),
                    "tokens_per_request": tokens, "energy_j_per_request": energy,
                    **({"metric_coverage": {"request_energy": sorted(set(missing))}} if missing else {}),
                    "token_kind": "output" if terminal_output or any(s["phase"] == "decode" for s in stages) else "prompt",
                    "feasible": feasible, "infeasibility_reasons": reasons + transfer_failures, **expert_status},
        "binding": binding,
        "assumptions": assumptions,
        **({"hardware_cache": cache_summary,
            "hardware_cache_scope": "Counts per request across active ranks and stage calls. "
                                    "Materialized transfers bypass the cache and are charged separately."}
           if cache_summary else {}),
        **({"detail": detail} if detail else {}),
    }


def _serving_assumptions(transfers=()):
    if transfers:
        energy = ("Energy charges active replicas during service and adapter standby during each transfer. "
                  "Each replica held by a transfer draws board standby including its compute clocks. "
                  "Spare replicas and adapter standby outside transfers are outside this energy total.")
    else:
        energy = ("Energy charges active replicas during their service intervals. "
                  "Idle spare replicas and transport idle are excluded.")
    return (
        "A pool replica serves one request batch at a time and follows its own hardware and tensor placement.",
        energy,
        "A link is one provisioned, contention-shared service channel; reverse traffic shares its budget.",
        "KV copies charge a read from the producer's memory and a write to the decoder's memory, plus transport.",
        "Layer activations charge source reads, direct unicast to each receiving TP rank, both on-die adapter legs, "
        "and destination writes; one layer exchange coalesces its copies.",
        "Pipeline throughput is the saturated resource ceiling across independent requests. Request latency includes "
        "causal transfers.",
        "An overlapped transfer can use the communication channel while the endpoints work on another request. "
        "Its causal consumer still waits.",
    )


def _prefill_fraction(requests, stages):
    full = _serving_defaults()["prefill_fraction"]
    fraction = requests.get("prefill_fraction", full)
    if type(fraction) not in (int, float) or not isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("schedule.requests.prefill_fraction must be in [0, 1]")
    if fraction != full and all(stage.scenario.phase == "prefill" for stage in stages.values()):
        raise ValueError("schedule.requests.prefill_fraction must be 1 for a prefill-only graph. "
                         "Include a decode stage to model cached-prefix requests.")
    return fraction


def _prompt_chunk(stage, *, batch, prefix, width, last):
    from noblewoods.design import _workload

    return _workload(stage.source, _prompt_scenario(stage.scenario, batch, prefix, width, last))


def _prompt_scenario(scenario, batch, prefix, width, last):
    call = CallShape(prefix, width, last)
    return replace(scenario, batch=batch, seq_len=call.position_stop, call=call)


def _terminal_prompt(stage, batch, length, chunk):
    width = (length - 1) % chunk + 1
    return _prompt_chunk(stage, batch=batch, prefix=length - width, width=width, last=True)


def _nonterminal_prompt(stage, batch, terminal, chunk):
    prefix = terminal.meta["call"]["cached_prefix"]
    return _prompt_chunk(stage, batch=batch, prefix=prefix - chunk, width=chunk, last=False)


def _handoff_geometry(stage):
    """Build KV byte geometry without requiring a routing law for a synthetic one-slot call."""
    if stage.source.build.get("expert_routing") is None:
        return stage
    source = stage.source
    geometry = ModelSource(source.ref, source.revision,
                           {key: val for key, val in source.build.items() if key != "expert_routing"},
                           base_dir=source.base_dir)
    geometry.cfg = source.model_config()
    return replace(stage, source=geometry)


def _chunk_handoff_prefix(prompt, decode, length, chunk):
    from noblewoods.design import _workload

    def one_group(stage):
        scenario = replace(stage.scenario, parallelism=replace(stage.scenario.parallelism, dp=1, microbatches=1))
        return replace(_handoff_geometry(stage), scenario=scenario)

    prompt, decode = one_group(prompt), one_group(decode)
    width = (length - 1) % chunk + 1
    source = _workload(prompt.source, _prompt_scenario(_whole_model_scenario(prompt.scenario),
                                                      1, length - width, width, True))
    target = _workload(decode.source, replace(_whole_model_scenario(decode.scenario), seq_len=length, batch=1))
    return _payload_kv(prompt, decode, source, target)


def _chunk_handoff_payload(prompt, decode, lengths, chunk):
    sizes = defaultdict(float)
    for length, count in lengths.items():
        for name, size in _chunk_handoff_prefix(prompt, decode, length, chunk).items():
            sizes[name] += size * count
    return dict(sizes)


def _serving_workload(stage, context, chunk):
    from noblewoods.design import _workload

    if chunk and stage.scenario.phase == "prefill":
        return _terminal_prompt(stage, stage.scenario.batch, context, chunk)
    return _workload(stage.source, replace(stage.scenario, seq_len=context))


def _whole_model_scenario(scenario):
    # Logical KV accounting needs every layer even when physical execution is split.
    if scenario.parallelism.pp == 1:
        return scenario
    return replace(scenario, parallelism=replace(scenario.parallelism, pp=type(scenario.parallelism).pp))


def _mapped_pipeline_call(stage, pool, contextual, options, detail, **residence):
    from noblewoods.layer_pipeline import pipeline_spec
    from noblewoods.pipeline_design import evaluate_pipeline

    spec = stage.layer_pipeline or pipeline_spec(None, contextual)
    mapped = []
    point = evaluate_pipeline(pool.hardware, stage.source, contextual, spec,
                              _stage_options(pool, options), _stage_rules(stage, pool, options),
                              detail=detail, mapped_reports=mapped, **residence)
    return point, mapped


def _pipeline_pool_residence(name, members, pool, points, mapped, *, reservations=None):
    """Share persistent tensors on identical rank owners and reuse sequential scratch."""
    layouts = [tuple(tuple(row["rank_ids"]) for row in points[stage.name]["constraints"]["stage_constraints"])
               for stage in members]
    if any(layout != layouts[0] for layout in layouts):
        raise ValueError(f"pools.{name}: shared pipeline stages require the same physical rank ownership")
    result = {}
    for index, ranks in enumerate(layouts[0]):
        kv_owners = [{(row.tensor, row.level, row.fmt) for row in mapped[stage.name][index].residency
                      if row.cls == "kv_cache"} for stage in members]
        if any(owner != kv_owners[0] for owner in kv_owners):
            raise ValueError(f"pools.{name}: KV must retain the same rank ownership and tier between pipeline calls")
        if len(members) > 1 and pool.hardware.meta.get("fabric", {}).get("wafer_stitch"):
            raise ValueError(f"pools.{name}: co-resident wafer pipelines require shared reticle allocation")
        persistent, working = {}, defaultdict(float)
        for stage in members:
            report = mapped[stage.name][index]
            scratch = defaultdict(float)
            for record in report.residency:
                if record.is_transient:
                    continue
                if record.cls == "activation" and not record.retained:
                    scratch[record.level] += record.charged_bytes
                    continue
                key = (_config_identity(stage.source), record.tensor, record.cls, record.fmt)
                size = record.charged_bytes
                if reservations is not None:
                    home = reservations[stage.name][index].homes[index].get(record.tensor)
                    if home is not None:
                        size = home.bytes
                prior = persistent.get(key)
                if prior is not None and prior[0] != record.level:
                    raise ValueError(f"stages.{stage.name}.placement: {record.tensor} changes tiers in shared pool {name}")
                persistent[key] = (record.level, max(prior[1] if prior else float(), size))
            capacities = points[stage.name]["constraints"]["stage_constraints"][index]["constraints"]["capacity_bytes"]
            for tier, cap in capacities.items():
                working[tier] = max(working[tier], scratch[tier] + cap["reserved_scratch"] + cap["reserved_staging"])
        for level in pool.hardware.memory:
            tier = level.name
            used = sum(size for home, size in persistent.values() if home == tier)
            capacity = level_capacity(pool.hardware, level)
            required = used + working[tier]
            if required > capacity + _REL_TOL:
                raise ValueError(f"pools.{name}: ranks {ranks} require {required:g} B in {tier}, {capacity:g} B installed")
            if tier not in result or required > result[tier]["persistent_bytes"] + result[tier]["workspace_bytes"]:
                result[tier] = {"persistent_bytes": used, "workspace_bytes": working[tier],
                                "capacity_bytes": capacity, "rank_ids": ranks}
    return result


def _ordinary(policy, stages, pools, edges, links, raw_schedule, options, detail,
              output_lengths=(), decode_shape=None, handoff_lengths=None, *, pool_plans=None, peak_workloads=None,
              simulation_shapes=None):
    from noblewoods.design import _positive_integer, _workload
    from noblewoods.serving_context import sum_error, validate_context_sum

    requests = raw_schedule.get("requests", {})
    if not isinstance(requests, dict):
        raise ValueError("schedule.requests must be a mapping")
    _keys(requests, [], ["decode_tokens", "prefill_fraction", "context_policy", "prompt_chunk_tokens",
                        "validate_context_sum"])
    context = requests.get("context_policy", "final")
    if context not in ("final", "growing"):
        raise ValueError("schedule.requests.context_policy must be final or growing")
    validate_sum = validate_context_sum(requests, context)
    decode_tokens = _positive_integer(requests.get("decode_tokens", _serving_defaults()["decode_tokens"]), "schedule.requests.decode_tokens")
    fraction = _prefill_fraction(requests, stages)
    chunk = requests.get("prompt_chunk_tokens")
    if "prompt_chunk_tokens" in requests:
        chunk = _positive_integer(chunk, "schedule.requests.prompt_chunk_tokens")
        if (policy not in {"pipeline", "sequential"} or {stage.scenario.phase for stage in stages.values()} !=
                {"prefill", "decode"} or fraction != 1 or any(stage.source.is_fixed for stage in stages.values())):
            raise ValueError("schedule.requests.prompt_chunk_tokens needs a fresh prompt and a complete prefill/decode route")
    requests = {"decode_tokens": decode_tokens, "prefill_fraction": fraction}
    if any(s.partition for s in stages.values()) != (policy == "layer_pipeline"):
        raise ValueError("layer_pipeline requires partitioned attention and FFN stages")
    if policy == "layer_pipeline":
        if ({s.partition for s in stages.values()} != {"attention", "ffn"} or len(stages) != 2
                or len({s.pool for s in stages.values()}) != 2):
            raise ValueError("layer_pipeline requires one attention and one FFN stage on different pools")
        a, b = stages.values()
        if (_config_identity(a.source) != _config_identity(b.source)
                or (a.scenario.phase, a.scenario.batch, a.scenario.seq_len) !=
                   (b.scenario.phase, b.scenario.batch, b.scenario.seq_len)):
            raise ValueError("attention and FFN stages need the same model, phase, batch and context")
        if len(edges) != len(stages) or {(t["from"], t["to"]) for t in edges if t["tensor"] == "activation"} != {
                (a.name, b.name), (b.name, a.name)}:
            raise ValueError("layer_pipeline needs attention-to-FFN and FFN-to-attention activation transfers")
    else:
        ordered = {name: i for i, name in enumerate(stages)}
        if any(ordered[t["from"]] >= ordered[t["to"]] for t in edges):
            raise ValueError("sequential and pipeline transfers must follow the declared stage order")
        if any(t["tensor"] != "kv_cache" for t in edges):
            raise ValueError("prefill/decode pipelines currently use KV-cache transfers")
        prep = [s for s in stages.values() if s.scenario.phase == "prefill"]
        gen = [s for s in stages.values() if s.scenario.phase == "decode"]
        if len(prep) > 1 or len(gen) > 1:
            raise ValueError("sequential and pipeline schedules accept at most one prefill and one decode stage")
        if prep and gen and next(iter(stages)) != prep[0].name:
            raise ValueError("prefill must precede decode")
        expected = {(prep[0].name, gen[0].name)} if prep and gen and prep[0].pool != gen[0].pool else set()
        if {(t["from"], t["to"]) for t in edges} != expected or len(edges) != len(expected):
            raise ValueError("a disaggregated prefill/decode graph needs exactly one KV-cache transfer")
        if prep and gen:
            if (_config_identity(prep[0].source) != _config_identity(gen[0].source)
                    or prep[0].scenario.batch != gen[0].scenario.batch
                    or prep[0].scenario.seq_len != gen[0].scenario.seq_len
                    or prep[0].scenario.precision.kv_cache != gen[0].scenario.precision.kv_cache):
                raise ValueError("prefill and decode must agree on model, batch, prefix and KV precision")

    gen = next((s for s in stages.values() if s.scenario.phase == "decode"), None)
    reachable = {name: stage for name, stage in stages.items()
                 if not chunk or decode_tokens > 1 or stage is not gen}
    live_edges = [edge for edge in edges if edge["from"] in reachable and edge["to"] in reachable]
    rows, workloads, partitions, by_pool, details, reports = [], {}, {}, defaultdict(list), {}, {}
    active, contexts = {}, {}
    from noblewoods.routed_pipeline import uses_layer_schedule

    layer_stages = {name for name, stage in reachable.items()
                    if uses_layer_schedule(pools[stage.pool].hardware, stage.scenario, stage.layer_pipeline)}
    trajectory_report, emission_timing, profile_capacity = {}, {}, {}
    joint_thermal = None
    linked = None
    linked_calls = {}
    if not (layer_stages or chunk or context != "final" or decode_shape is not None
            or fraction != 1 or product_pricing() or any(edge["overlap"] for edge in live_edges)):
        from noblewoods.serving_linked_thermal import linked_heat

        linked = linked_heat(pools, reachable, live_edges, links, options)
    for name, stage in reachable.items():
        end_context = stage.scenario.seq_len
        if stage.scenario.phase == "decode":
            end_context = decode_shape.peak if decode_shape else end_context + decode_tokens - 1
        contexts[name] = replace(stage.scenario, seq_len=end_context)
        if name in layer_stages:
            geometry = _whole_model_scenario(contexts[name])
            if chunk and geometry.phase == "prefill":
                width = (end_context - 1) % chunk + 1
                contexts[name] = _prompt_scenario(contexts[name], geometry.batch, end_context - width, width, True)
                geometry = replace(geometry, call=contexts[name].call)
            workload = _workload(stage.source, geometry)
            workloads[name] = workload
            active[name] = workload
            continue
        workload = peak_workloads[name] if peak_workloads is not None else product_input(
            ("serving workload", name, stage.scenario, end_context, chunk), lambda: _serving_workload(stage, end_context, chunk))
        if stage.source.is_fixed and workload.phase == "decode" and workload.tokens_per_step != stage.scenario.batch:
            raise ValueError(f"stage {name}: serving needs one output token per sequence per decode call. "
                             "Use a matching operation table or a model configuration.")
        workloads[name] = workload
        if stage.partition:
            from noblewoods.stage_workload import partition_workload

            part = product_decision(("stage partition", name, stage.scenario, end_context),
                                    lambda: partition_workload(workload, stage.partition), immutable=True)
            partitions[name] = part
            workload = part.workload
        active[name] = workload
    pipeline_pools = {stages[name].pool for name in layer_stages}
    ordinary = {name: stage for name, stage in reachable.items() if name not in layer_stages}
    for stage in ordinary.values():
        if stage.pool in pipeline_pools:
            raise ValueError(f"stages.{stage.name}.workload.parallelism: a shared pool needs matching layer rank ownership")
    variants = []
    if pool_plans is None or "constraints" in options.get("mapper_options", {}):
        variants = [(name, _nonterminal_prompt(stages[name], stages[name].scenario.batch, workload, chunk))
                    for name, workload in active.items() if chunk and workload.phase == "prefill"
                    and workload.meta["call"]["cached_prefix"]]
    if (pool_plans is None and context == "growing" and gen is not None and gen.name in active
        and gen.name not in layer_stages and not gen.source.is_fixed and not gen.partition):
        from noblewoods.serving_context import DecodeShape, rotary_residence_contexts

        uses = decode_tokens - bool(chunk)
        shape = decode_shape or DecodeShape(((gen.scenario.seq_len, decode_tokens),), bool(chunk))
        peak = active[gen.name].seq_len
        variants.extend((gen.name, _workload(gen.source, replace(gen.scenario, seq_len=length)))
                        for length in rotary_residence_contexts(shape, uses, options, validate_sum) if length != peak)
    calls = ((stages[name].pool, work) for name, work in [*active.items(), *variants]
             if work.phase != "prefill" or fraction)
    options = _scheduled_mapping_options(options, calls)
    if pool_plans is None:
        if simulation_shapes and len({stage.pool for stage in reachable.values()}) < len(reachable):
            for name, (batch, length) in simulation_shapes.items():
                stage = reachable.get(name)
                if stage is not None and (active[name].batch, active[name].seq_len) != (batch, length):
                    scenario = replace(stage.scenario, batch=batch, seq_len=length)
                    variants.append((name, product_input(("shared simulation variant", name, scenario),
                                                         lambda: _workload(stage.source, scenario))))
        pool_plans = _shared_stage_plans(ordinary, pools, active, options, independent_requests=False,
                                        include_single=context == "growing" or bool(chunk), variants=variants)
    points, mapped, pipeline_reservations, pipeline_profiles = {}, {}, {}, {}
    window = None
    if (not layer_stages and not chunk and context == "final"
            and policy == "sequential" and fraction == 1 and (len(stages) > 1 or decode_tokens > 1)
            and len({stage.pool for stage in stages.values()}) == 1
            and not any(workload.expert_program for workload in active.values())
            and any(level.kind == "cache" for level in pools[next(iter(stages.values())).pool].hardware.memory)):
        from noblewoods.cache_traffic import CacheWindow

        window = CacheWindow()
    for name, workload in active.items():
        stage = stages[name]
        pool = pools[stage.pool]
        if name in layer_stages:
            representative = contexts[name]
            uses = decode_tokens - bool(chunk) if workload.phase == "decode" else fraction
            scenarios = []
            if chunk and workload.phase == "prefill":
                scenarios = [_prompt_scenario(representative, representative.batch, prefix, chunk, False)
                             for prefix in range(0, representative.call.cached_prefix, chunk)]
                scenarios.append(representative)
                uses = len(scenarios)
            elif chunk and context == "growing":
                from noblewoods.serving_context import DecodeShape

                shape = decode_shape or DecodeShape(((stage.scenario.seq_len, decode_tokens),), True)
                scenarios = [replace(representative, seq_len=shape.context(index)) for index in range(uses)]
            residence_options = {}
            if chunk:
                pipeline_reservations[name] = {}
                residence_options = dict(residence=pipeline_reservations[name], residence_scenarios=scenarios,
                                         admission_scenario=replace(representative, call=None, parallelism=replace(
                                             representative.parallelism, microbatches=1)))
            point, physical = _mapped_pipeline_call(stage, pool, representative, options, detail, **residence_options)
            points[name], mapped[name] = point, physical
            reports[name] = max(physical, key=lambda report: sum(report.pipeline_idle_w.values()))
            raw = point["results"]
            joules = raw["system_energy_j"]
            row = {"name": name, "pool": stage.pool, "phase": workload.phase,
                   "model": stage.source.ref, "partition": stage.partition,
                   "seconds_per_call": raw["step_time_s"], "energy_j_per_call": joules,
                   "calls_per_request": uses, "service_seconds_per_request": raw["step_time_s"] * uses,
                   "energy_j_per_request": scale(joules, uses), "active_ranks": point["workload"]["active_ranks"],
                   "installed_ranks_per_replica": pool.hardware.system.chips, "replicas": pool.replicas,
                   **sram_temperature_status((raw,)),
                   "feasible": raw["feasible"], "constraints": point["constraints"],
                   "nominal_feasible": raw["feasible"] is True or raw.get("nominal_tokens_per_s") is not None,
                   "infeasibility_reasons": point["constraints"]["infeasibility_reasons"],
                   "layer_pipeline": raw["pipeline"], "evaluated_context": representative.seq_len}
            if scenarios:
                evaluated = {representative: (point, physical)}
                for shape in dict.fromkeys(scenarios):
                    if shape != representative:
                        evaluated[shape] = _mapped_pipeline_call(stage, pool, shape, options, False, **residence_options)
                from noblewoods.fixed_operation_time import aggregate

                pipeline_profiles[name] = evaluated.values()
                timing = aggregate((1, evaluated[shape][0].get("fixed_operation_time")) for shape in scenarios)
                if timing:
                    row.update(fixed_operation_time=timing, timing_weight=1)
                results = [evaluated[shape][0]["results"] for shape in scenarios]
                row.update(sram_temperature_status(results))
                seconds = [result["step_time_s"] for result in results]
                profile_status = [result["feasible"] for result in results]
                row.update(service_seconds_per_request=fsum(seconds),
                           energy_j_per_request=nullable_sum(*(result["system_energy_j"] for result in results)),
                           feasible=False if False in profile_status else None if None in profile_status else True,
                           infeasibility_reasons=list(dict.fromkeys(reason for profile, _ in evaluated.values()
                               for reason in profile["constraints"]["infeasibility_reasons"])))
                if workload.phase == "prefill":
                    row["prompt_chunks"] = [{"cached_prefix": shape.call.cached_prefix,
                                             "query_tokens": shape.call.query_tokens,
                                             "emit_logits": shape.call.emit_logits, "seconds": span} for shape, span in zip(scenarios, seconds, strict=True)]
                else:
                    row["first_decode_seconds"] = seconds[0]
                    emission_timing = {n: fsum(seconds[:n - 1]) / (n - 1) if n > 1 else None
                                       for n in sorted(set(output_lengths or (decode_tokens,)))}
                    trajectory_report = {"method": "exact layer-pipeline profiles", "decode_calls": len(scenarios),
                                         "profile_count": len(set(scenarios)), "evaluated_contexts": len(evaluated),
                                         "contexts": [shape.seq_len for shape in scenarios], "seconds": seconds}
                    if validate_sum:
                        exact = (row["service_seconds_per_request"], row["energy_j_per_request"])
                        trajectory_report["exact_sum_validation"] = {
                            "profile_count": len(scenarios), **sum_error(exact, exact),
                            "segments": [{"step_start": index, "step_stop": index + 1,
                                          **sum_error((span, result["system_energy_j"]),
                                                      (span, result["system_energy_j"]))}
                                         for index, (span, result) in enumerate(zip(seconds, results, strict=True))],
                        }
            if point.get("fixed_operation_time") and not row.get("fixed_operation_time"):
                row["fixed_operation_time"] = point["fixed_operation_time"]
            rows.append(row)
            if detail:
                details[name] = point
            continue
        stage_options = _stage_pool_options(pool_plans, stage, pool, workload, options)
        if window is not None:
            plan = pool_plans.get(name)
            allocations = ({local: (record.tensor, record.bytes) for local, record in plan.homes[name].items()}
                           if plan is not None else {})
            stage_options = {**stage_options, "_cache_window": window, "_cache_namespace": name,
                             "_cache_shared_allocations": allocations}
        uses = decode_tokens - bool(chunk) if workload.phase == "decode" else fraction
        capture_joint = (context == "growing" and workload.phase == "decode" and uses > 1
                         and len(stages) == len(pools) == pool.replicas == 1 and not live_edges
                         and decode_shape is None and not simulation_shapes
                         and not product_pricing() and not workload.expert_program
                         and physical_thermal(pool.hardware))
        if capture_joint:
            from noblewoods.serving_thermal import unqualified, unsupported_growing_decode

            unsupported = unsupported_growing_decode(pool.hardware)
            if unsupported:
                joint_thermal = unqualified(unsupported)
                capture_joint = False
            else:
                stage_options = {**stage_options, "_capture_scheduled_heat": True}
        if linked and linked.ready:
            stage_options = linked.call_options(stage_options)
        # Consecutive identical calls share one cache. The first call starts
        # from the preceding stage's state. Under LRU the state after one more
        # identical call is the state every later call starts from.
        repeated = window is not None and workload.phase == "decode" and uses > 1
        with product_call_weight(1 if repeated else uses, nested=True):
            call = _stage_score(stage, pool, workload, stage_options)
        reports[name] = call
        if linked and linked.ready:
            linked_calls[name] = linked.call(stage.pool, call)
        row = _stage_result(stage, workload, call, pool, uses)
        if repeated:
            with product_call_weight(uses - 1, nested=True):
                steady = _stage_score(stage, pool, workload, stage_options)
            first = row
            row = _stage_result(stage, workload, steady, pool, uses)
            first_energy, steady_energy = first["energy_j_per_call"], row["energy_j_per_call"]
            row.update(sram_temperature_status((first, row)))
            row.update(
                first_decode_seconds=call.step_time_s,
                service_seconds_per_request=call.step_time_s + (uses - 1) * steady.step_time_s,
                energy_j_per_request=nullable_sum(first_energy, scale(steady_energy, uses - 1)),
                feasible=(False if False in (call.feasible, steady.feasible) else
                          None if None in (call.feasible, steady.feasible) else True),
                infeasibility_reasons=list(dict.fromkeys((*call.infeasibility_reasons,
                                                          *steady.infeasibility_reasons))),
                cache_call_state={
                    "first_call": {"seconds": call.step_time_s, "energy_j": first_energy,
                                   "hardware_cache": first["constraints"].get("hardware_cache", {})},
                    "repeated_calls": uses - 1,
                    "basis": ("The first call starts from the preceding stage's cache state. Every later "
                              "call starts from the state after one identical call, which exact LRU repeats "
                              "for each further identical call. Per-call fields give the repeated call."),
                })
        if chunk and workload.phase == "prefill":
            total_s, energy, chunks = call.step_time_s, energy_value(call), []
            profiles = [call]
            failures = list(call.infeasibility_reasons)
            terminal = workload.meta["call"]["cached_prefix"]
            for prefix in range(0, terminal, chunk):
                program = _prompt_chunk(stage, batch=stage.scenario.batch, prefix=prefix, width=chunk, last=False)
                local = _stage_pool_options(pool_plans, stage, pool, program, {**options, "provenance": False})
                report = _stage_score(stage, pool, program, local)
                total_s += report.step_time_s
                energy = nullable_sum(energy, energy_value(report))
                profiles.append(report)
                failures.extend(report.infeasibility_reasons)
                if clock := _clock_profile(report, program.seq_len):
                    row.setdefault("clock_profiles", []).append(clock)
                _merge_capacity(profile_capacity.setdefault(stage.pool, {}),
                                _reserve_pool_capacity(pool, [(stage, report)]))
                chunks.append({**program.meta["call"], "seconds": report.step_time_s})
            chunks.append({**workload.meta["call"], "seconds": call.step_time_s})
            row.update(calls_per_request=len(chunks), service_seconds_per_request=total_s, energy_j_per_request=energy,
                       prompt_chunks=chunks,
                       feasible=False if failures else None if any(p.feasible is None for p in profiles) else True,
                       infeasibility_reasons=list(dict.fromkeys(failures)))
            _combine_routing_status(row, [p.expert_status() for p in profiles if p.expert_routing is not None])
            row.update(sram_temperature_status(p.thermal_detail for p in profiles))
            if call.expert_routing is not None:
                row["slo_service_margin_s"] = sum(p.expert_routing["slo_service_margin_s"] or float()
                                                  for p in profiles)
                row["step_time_lower_bound_s"] = row["seconds_per_call"] + sum(
                    (p.expert_routing["step_time_lower_bound_s"] or p.step_time_s) - p.step_time_s for p in profiles)
        if context == "growing" and workload.phase == "decode" and uses:
            from noblewoods.serving_context import (DecodeShape, context_transitions, decode_trajectory,
                                                    physical_regime, redact_missing_energy)

            if stage.partition or stage.source.is_fixed:
                raise ValueError("schedule.requests.context_policy growing needs a complete model decode stage")
            shape = decode_shape or DecodeShape(((stage.scenario.seq_len, decode_tokens),), bool(chunk))
            rules = _stage_rules(stage, pool, options)
            stripe = pool.hardware.meta.get("fabric", {}).get("wafer_stitch", {}).get("region_stripe_bytes")
            boundaries = context_transitions(shape, uses, workload, rules, stripe)
            bad, regimes, clocks, profiles, joint_calls = [], {}, {}, [], {}
            missing_energy = False
            unresolved_call = False

            def measure(index):
                nonlocal missing_energy, unresolved_call
                length = shape.context(index)
                if length == workload.seq_len:
                    report = call
                else:
                    program = _workload(stage.source, replace(stage.scenario, seq_len=length))
                    profile_options = _stage_pool_options(pool_plans, stage, pool, program,
                                                          {**options, "provenance": False})
                    if capture_joint:
                        profile_options = {**profile_options, "_capture_scheduled_heat": True}
                    report = _stage_score(stage, pool, program, profile_options)
                    _merge_capacity(profile_capacity.setdefault(stage.pool, {}),
                                    _reserve_pool_capacity(pool, [(stage, report)]))
                if capture_joint and hasattr(report, "_scheduled_heat"):
                    joint_calls[index] = report
                row.update(sram_temperature_status((row, report.thermal_detail)))
                unresolved_call |= report.feasible is None
                bad.extend(report.infeasibility_reasons)
                if report.expert_routing is not None:
                    profiles.append(report.expert_status())
                regimes[index] = physical_regime(report)
                if clock := _clock_profile(report, length):
                    clocks[length] = clock
                energy = energy_value(report)
                missing_energy |= energy is None
                return report.step_time_s, energy or float()

            trajectory = decode_trajectory(uses, measure, transitions=boundaries.live_steps | boundaries.rounded_steps,
                                           regime=regimes.__getitem__,
                                           validate_sum=validate_sum)
            seconds, joules = trajectory.total()
            first, _ = trajectory.total(stop=1)
            row.update(service_seconds_per_request=seconds, first_decode_seconds=first,
                       energy_j_per_request=None if missing_energy else joules,
                       feasible=False if bad else None if unresolved_call or any(
                           p["feasibility_status"] == "unverified" for p in profiles) else call.feasible,
                       infeasibility_reasons=list(dict.fromkeys(bad)))
            if capture_joint:
                from noblewoods.serving_thermal import qualify_growing_decode

                if trajectory.evidence["method"] != "exact":
                    joint_thermal = unqualified("Joint qualification needs an exact production service trajectory.")
                elif row["feasible"] is True:
                    if len(joint_calls) == uses:
                        ordered = [joint_calls[index] for index in range(uses)]
                        profile_capacity[stage.pool] = _reserve_pool_capacity(pool, [(stage, item) for item in ordered])
                        joint_thermal = qualify_growing_decode(pool, ordered, seconds)
                    else:
                        joint_thermal = unqualified(
                            "Joint qualification needs a placed heat trace and shared reservations for every call.")
                for report in joint_calls.values():
                    del report._scheduled_heat
                joint_calls.clear()
            _combine_routing_status(row, profiles)
            if clocks:
                row["clock_profiles"] = [clocks[length] for length in sorted(clocks)]
            trajectory_report = {"context_start": shape.context(0), "context_stop_inclusive": shape.context(uses - 1),
                                 "peak_context": workload.seq_len, **trajectory.evidence}
            if joint_thermal:
                from noblewoods.serving_thermal import ISOLATED_ENERGY_BASIS

                row["energy_per_call_basis"] = "Isolated peak-context call at its steady operating point."
                row["isolated_profile_energy_j_per_request"] = row["energy_j_per_request"]
                cycle = joint_thermal.get("request_energy")
                row["energy_j_per_request"] = (cycle["energy_j_per_request"] if cycle and not missing_energy
                                               else None)
                trajectory_report["energy_basis"] = (
                    ISOLATED_ENERGY_BASIS if trajectory.evidence["method"] == "exact"
                    else "Piecewise linear estimate from isolated calls at their respective steady operating points."
                )
                if row["energy_j_per_request"] is not None:
                    row["energy_basis"] = cycle["basis"]
                    if "upper_bound_j" in cycle:
                        row["energy_j_per_request_upper_bound"] = cycle["upper_bound_j"]
            if missing_energy:
                redact_missing_energy(trajectory_report)
            emission_timing = {
                n: trajectory.total(start=0 if chunk else 1, stop=n - bool(chunk))[0] / (n - 1) if n > 1 else None
                for n in sorted(set(output_lengths or (decode_tokens,)))
            }
        rows.append(row)
        by_pool[stage.pool].append((stage, call))
        if detail:
            details[name] = call.to_dict()
    payload = None
    payload_bytes_by_length = {}
    if live_edges and chunk and handoff_lengths is not None:
        prompt = stages[live_edges[0]["from"]]
        # Population compilation assigns each continuing class evenly across DP groups.
        # Its pooled live bytes therefore split evenly across the corresponding chip owners.
        payload = defaultdict(float)
        for length, count in handoff_lengths.items():
            sizes = _chunk_handoff_prefix(prompt, gen, length, chunk)
            payload_bytes_by_length[length] = sum(sizes.values())
            for name, size in sizes.items():
                payload[name] += count * size
    transfer_rows = _transfers(live_edges, links, stages, workloads, partitions, requests,
                               options=options, reports=reports, pools=pools, kv_payload=payload, pipeline_reports=mapped,
                               linked_heat=linked if linked and linked.ready else None, linked_calls=linked_calls,
                               pipeline_chips={name: [row["rank_ids"] for row in point["constraints"]["stage_constraints"]]
                                               for name, point in points.items()})
    if linked:
        if linked.ready and not linked.reasons:
            prompt = next(row for row in rows if row["phase"] == "prefill")
            decode = next(row for row in rows if row["phase"] == "decode")
            prompt_energy, prompt_intervals, _ = linked_calls[prompt["name"]]
            decode_energy, decode_intervals, _ = linked_calls[decode["name"]]
            linked.cycle((prompt["seconds_per_call"], prompt_energy, prompt_intervals),
                         (decode["seconds_per_call"], decode_energy, decode_intervals), decode["calls_per_request"])
        joint_thermal = linked.checks()
    if payload_bytes_by_length:
        transfer_rows[0]["live_bytes_per_sequence_by_prompt_length"] = payload_bytes_by_length
    if validate_sum and (validation := trajectory_report.get("exact_sum_validation")):
        other = [row for row in rows if row["phase"] != "decode"]
        seconds = fsum([row["service_seconds_per_request"] for row in other] +
                       [row["seconds_per_request"] for row in transfer_rows])
        energies = [row["energy_j_per_request"] for row in (*other, *transfer_rows)]
        energy = fsum(energies) if None not in energies and validation["exact_energy_j"] is not None else None
        width = gen.scenario.batch
        validation["request" if width == 1 else "cohort"] = {
            "width": width, "energy_basis": trajectory_report.get(
                "energy_basis", "full request" if width == 1 else "full physical cohort"),
            **sum_error(
                (seconds + validation["exact_seconds"],
                 energy + validation["exact_energy_j"] if energy is not None else None),
                (seconds + validation["estimated_seconds"],
                 energy + validation["estimated_energy_j"] if energy is not None else None),
            ),
        }
    count = gen.scenario.batch * decode_tokens if gen else (
        next(iter(workloads.values())).tokens_per_step * fraction)
    if not count:
        raise ValueError("schedule emits no tokens")
    residence = ({} if product_pricing() else
                 {name: _reserve_pool_capacity(pools[name], items) for name, items in by_pool.items()})
    for pool_name in pipeline_pools:
        members = [stage for stage in stages.values() if stage.pool == pool_name]
        reservations = pipeline_reservations if all(member.name in pipeline_reservations for member in members) else None
        residence[pool_name] = _pipeline_pool_residence(pool_name, members, pools[pool_name], points, mapped,
                                                       reservations=reservations)
        for member in members:
            for point, physical in pipeline_profiles.get(member.name, ()):
                capacity = _pipeline_pool_residence(pool_name, members, pools[pool_name],
                                                    {**points, member.name: point}, {**mapped, member.name: physical},
                                                    reservations=reservations)
                _merge_capacity(residence[pool_name], capacity)
    if context == "growing" and not trajectory_report and not chunk:
        raise ValueError("schedule.requests.context_policy growing needs a decode stage")
    for name, sizes in profile_capacity.items():
        _merge_capacity(residence[name], sizes)
    context_assumption = ("Repeated decode uses its final context as a conservative work and capacity estimate."
                          if not trajectory_report else
                          "Growing decode spends separate service at each mapped or estimated context.")
    if not trajectory_report and any(report.expert_routing is not None for report in reports.values()):
        context_assumption = "Repeated decode uses the final-context call and its timing placement for every output."
    interleaving = {}
    if chunk:
        first = sum(row["service_seconds_per_request"] for row in rows if row["phase"] == "prefill")
        handoff = sum(row["seconds_per_request"] for row in transfer_rows)
        decode = next((row for row in rows if row["phase"] == "decode"), None)
        interleaving = {"prompt_chunk_tokens": chunk, "first_output": "terminal prefill sampling",
                        "ttft_s": first, "handoff_after_first_s": handoff,
                        "tpot_by_output_length_s": {
                            n: (emission_timing.get(n, decode["seconds_per_call"]) + handoff / (n - 1))
                            if n > 1 else None for n in sorted(set(output_lengths or (decode_tokens,)))
                        }}
    return _finish(policy, rows, transfer_rows, count, pools, details,
                   _serving_assumptions(transfer_rows) + (context_assumption,),
                   {"requests": requests, "shared_pool_capacity": residence,
                    **({"decode_trajectory": trajectory_report, "tpot_by_output_length_s": emission_timing}
                       if trajectory_report else {}),
                    **({"interleaving": interleaving} if interleaving else {}),
                  "decode_tokens_per_sequence": decode_tokens if gen else None},
                   terminal_output=bool(chunk), joint_thermal=joint_thermal)


def _declare_buffer(workload, buffer):
    # A zero-access descriptor reserves storage. The physical copy directions
    # are charged explicitly by the link schedule rather than by an invented kernel.
    first, *remaining = workload.ops
    return replace(workload, ops=[replace(first, accesses=(*first.accesses, Access(buffer))), *remaining])


def _spec_buffers(calls, proposal, verification):
    if proposal.scenario.parallelism.dp != verification.scenario.parallelism.dp:
        raise ValueError("split-pool speculation needs matching data-parallel request groups")
    source_ranks = proposal.scenario.parallelism.tp
    target_ranks = verification.scenario.parallelism.tp
    groups = proposal.scenario.parallelism.dp
    batch = proposal.scenario.batch
    if batch % groups:
        raise ValueError("split-pool speculative batch must divide its request groups")
    counts = {
        "candidates": len(calls.draft_calls),
        "check_result": len(("accepted_prefix_length", "next_token")),
    }
    controls = {
        name: Tensor(f"transport.{name}", "activation", format_bytes(batch // groups * words, "int32"), "int32")
        for name, words in counts.items()
    }

    staged_calls = []
    exported = []
    for index, workload in enumerate(calls.draft_calls):
        logits = next((t for t in workload.tensors().values() if t.name.partition("#")[0] == "buf.logits"), None)
        if logits is None:
            raise ValueError(f"stage {proposal.name} has no transfer-ready logits")
        resident = replace(logits, name=f"transport.distribution.{index}", transient=False, scratch=False)
        ops = [
            replace(op, accesses=tuple(replace(access, tensor=resident) if access.tensor == logits else access
                                      for access in op.accesses))
            for op in workload.ops
        ]
        staged_calls.append(replace(workload, ops=ops, meta={**workload.meta,
                                                            "placement_aliases": {resident.name: logits.name}}))
        exported.append(resident)
    for buffer in controls.values():
        staged_calls[-1] = _declare_buffer(staged_calls[-1], buffer)
    imported = Tensor("transport.proposal_distributions", "activation",
                      sum(t.bytes for t in exported) * source_ranks, exported[0].fmt)
    check_call = _declare_buffer(calls.verifier, imported)
    for buffer in controls.values():
        check_call = _declare_buffer(check_call, buffer)

    def control_transfer(buffer, same_source, copies, source_fanout, source_label):
        generated = [BufferCopy(source_label + buffer.name, buffer.bytes, same_source, 1)]
        sent = [BufferCopy(source_label + buffer.name, buffer.bytes, copies, source_fanout)]
        received = [BufferCopy(("" if source_label else "proposal.") + buffer.name, buffer.bytes, copies, 1)]
        return sent, received, generated

    destinations = {
        (proposal.name, verification.name, "tokens"): control_transfer(
            controls["candidates"], source_ranks * groups, target_ranks * groups,
            ceil(target_ranks / source_ranks), "proposal."),
        (verification.name, proposal.name, "tokens"): control_transfer(
            controls["check_result"], target_ranks * groups, source_ranks * groups,
            ceil(source_ranks / target_ranks), ""),
        (proposal.name, verification.name, "logits"): (
            [BufferCopy("proposal." + tensor.name, tensor.bytes, source_ranks * groups, 1)
             for tensor in exported],
            [BufferCopy(imported.name, imported.bytes, groups, 1)],
            [],
        ),
    }
    return tuple(staged_calls), check_call, destinations


def _prefixed_rules(stage, pool, label):
    return [
        {**rule, "tensor": f"{label}.{rule.get('tensor', '*')}"}
        for rule in (*stage.placement, *pool.placement)
    ]


def _round_ledger(normal, catchup, branches):
    if normal is None or catchup is None:
        return None
    normal_weight = branches["without_catchup"][0]
    catchup_weight = branches["with_catchup"][0]
    return {key: nullable_sum(scale(normal.get(key, 0), normal_weight),
                              scale(catchup.get(key, 0), catchup_weight))
            for key in dict.fromkeys((*normal, *catchup))}


def _proposal_constraints(branches, lookahead, *, include_energy):
    from noblewoods.design import _constraints

    branch_floors = {}
    for name, (_, report) in branches.items():
        floor = report.physical_floor
        if floor is None:
            continue
        modeled = floor.get("conditional_workload")
        branch_floors[name] = {
            **floor, "scope": "One completed draft branch, per active rank." +
            (" Conditional on the compiled routing estimates." if modeled else ""),
            "time_unit": "modeled draft branch" if modeled else "draft branch",
            "calls_in_branch": lookahead + (name == "with_catchup"),
            "evaluated_seconds": branches[name][1].step_time_s,
        }
    if product_pricing():
        return {"physical_floor": {"branches": branch_floors}} if branch_floors else {}
    ledgers = {name: _constraints(report) for name, (_, report) in branches.items()}
    for name, floor in branch_floors.items():
        ledgers[name]["physical_floor"] = floor
    constraints = dict(ledgers.get("with_catchup", ledgers.get("without_catchup")))
    if not include_energy:
        constraints["energy_j_per_rank"] = None
    constraints["accounting_scope"] = {
        "costs": "Expected additive quantities per speculative round.",
        "capacity": "Largest required residence and workspace per tier across executed branches.",
        "other_diagnostics": "From the catch-up branch when executed, otherwise the branch without catch-up.",
    }
    constraints["branches"] = {name: {"probability": weight, **ledgers[name]}
                               for name, (weight, _) in branches.items()}
    metrics = {key for ledger in ledgers.values() for key in ledger.get("metric_coverage", {})}
    if metrics:
        constraints["metric_coverage"] = {key: sorted({path for ledger in ledgers.values()
                                                       for path in ledger.get("metric_coverage", {}).get(key, ())})
                                          for key in sorted(metrics)}
    unchecked = {name: decisions for name, ledger in ledgers.items() if (decisions := active_constraints(ledger))}
    if unchecked:
        constraints["unchecked_constraints"] = unchecked
    if branch_floors:
        constraints["physical_floor"] = {"branches": branch_floors}
    if len(ledgers) == 2:
        normal, catchup = ledgers["without_catchup"], ledgers["with_catchup"]
        fields = ("critical_path_seconds", "bytes_moved_by_tier")
        if include_energy:
            fields += ("energy_j_per_rank",)
        for field in fields:
            constraints[field] = _round_ledger(normal[field], catchup[field], branches)
        constraints["critical_path_seconds"] = dict(sorted(
            constraints["critical_path_seconds"].items(), key=lambda kv: -kv[1]))
        first, second = normal["collective_path_per_rank"], catchup["collective_path_per_rank"]
        constraints["collective_path_per_rank"] = {
            name: _round_ledger(first.get(name, {}), second.get(name, {}), branches)
            for name in dict.fromkeys((*first, *second))
        }
        def capacity_key(ledger, tier):
            row = ledger["capacity_bytes"][tier]
            return row.get("pool_required", row["required"]), row["required"]

        peak = {tier: max((catchup, normal), key=lambda ledger: capacity_key(ledger, tier))
                for tier in normal["capacity_bytes"]}
        constraints["capacity_bytes"] = {tier: dict(ledger["capacity_bytes"][tier]) for tier, ledger in peak.items()}
        for tier, row in constraints["capacity_bytes"].items():
            if "busiest_reticle" in row:
                # The fullest reticle may belong to the other branch.
                row["busiest_reticle"] = max(ledger["capacity_bytes"][tier]["busiest_reticle"]
                                             for ledger in (normal, catchup))
        constraints["resident_bytes_by_class"] = {
            tier: ledger["resident_bytes_by_class"][tier] for tier, ledger in peak.items()
            if tier in ledger["resident_bytes_by_class"]}
        constraints["resident_bytes_by_role"] = {
            role: {tier: ledger["resident_bytes_by_role"][role][tier] for tier, ledger in peak.items()
                   if tier in ledger["resident_bytes_by_role"].get(role, {})}
            for role in dict.fromkeys((*normal["resident_bytes_by_role"], *catchup["resident_bytes_by_role"]))}
    return constraints


def _speculative(stages, pools, edges, links, schedule, options, detail):
    from noblewoods.pipeline import compose_pipeline, prepare_speculative, shared_speculative_calls

    draft_name, verify_name = schedule.get("draft"), schedule.get("verifier")
    if len(stages) != 2 or set(stages) != {draft_name, verify_name} or any(s.partition for s in stages.values()):
        raise ValueError("speculative schedule needs two full stages selected by schedule.draft and schedule.verifier")
    draft_stage, verify_stage = stages[draft_name], stages[verify_name]
    draft_pool, verify_pool = pools[draft_stage.pool], pools[verify_stage.pool]
    if options.get("comm_overlap"):
        raise ValueError("speculative rounds use an ordered draft and verifier, without cross-stage compute overlap")
    lookahead, acceptance = schedule.get("lookahead"), schedule.get("acceptance")
    compatible = schedule.get("assume_compatible_tokenizers", False)
    if not isinstance(compatible, bool):
        raise ValueError("schedule.assume_compatible_tokenizers must be a boolean")
    calls = product_decision("speculative workloads", lambda: prepare_speculative(
        draft_stage.source, verify_stage.source, verify_stage.scenario, draft_scenario=draft_stage.scenario,
        proposal_tokens=lookahead, acceptance=acceptance,
        draft_tokenizer=draft_stage.tokenizer_file, target_tokenizer=verify_stage.tokenizer_file,
        assume_compatible_tokenizers=compatible), immutable=True)
    required = ({(draft_name, verify_name, "tokens"), (draft_name, verify_name, "logits"),
                 (verify_name, draft_name, "tokens")} if draft_stage.pool != verify_stage.pool else set())
    if {(t["from"], t["to"], t["tensor"]) for t in edges} != required or len(edges) != len(required):
        raise ValueError("split-pool speculation needs proposal tokens and logits to the verifier and committed "
                         "tokens back to the draft; same-pool stages share token state without a transfer")
    draft_rules = _prefixed_rules(draft_stage, draft_pool, "proposal")
    if edges:
        proposal_calls, verify_call, buffers = product_decision(
            "speculative buffers", lambda: _spec_buffers(calls, draft_stage, verify_stage), immutable=True)
    else:
        proposal_calls, verify_call = product_decision(
            "shared speculative calls", lambda: shared_speculative_calls(calls), immutable=True)
        buffers = {}
    normal = [("proposal", w) for w in proposal_calls]
    draft_options = _stage_options(draft_pool, options)
    catchup = normal + [("proposal", calls.catchup)] if calls.catchup else None
    normal_workload = product_input("compiled proposal", lambda: compose_pipeline(normal))
    catchup_workload = product_input("compiled proposal with catch-up", lambda: compose_pipeline(catchup)) if catchup else None
    normal_options = catchup_options = draft_options
    verify_options = options
    capture_heat = not product_pricing() and any(physical_thermal(pool.hardware) for pool in pools.values())
    if draft_stage.pool == verify_stage.pool:
        from noblewoods.pool_residency import plan_pool_residence

        verify_rules = list(verify_stage.placement) + list(verify_pool.placement) or options.get("placement", ())
        longest = catchup_workload or normal_workload
        placement = product_decision(("speculative residence", draft_stage.pool), lambda: plan_pool_residence(
            draft_pool.hardware, {draft_name: (longest, draft_rules), verify_name: (verify_call, verify_rules)},
            options), immutable=True)
        normal_options = product_decision("normal proposal options", lambda: placement.options(
            draft_name, normal_workload, draft_rules, draft_options), immutable=True)
        catchup_options = product_decision("catch-up proposal options", lambda: placement.options(
            draft_name, longest, draft_rules, draft_options), immutable=True)
        verify_options = product_decision("verification options", lambda: placement.options(
            verify_name, verify_call, verify_rules, options), immutable=True)
    if capture_heat:
        heat_options = {"_capture_scheduled_heat": True}
        if draft_stage.pool != verify_stage.pool:
            # A split pool has no peer stage on the same installed chips.
            heat_options["_pool_reserved_bytes"] = {}
        normal_options = {**normal_options, **heat_options}
        catchup_options = {**catchup_options, **heat_options}
        verify_options = {**verify_options, **heat_options}
    if "constraints" in options.get("mapper_options", {}):
        draft_calls = (longest if draft_stage.pool == verify_stage.pool else catchup_workload or normal_workload)
        scoped = _scheduled_mapping_options(options, ((draft_stage.pool, draft_calls), (verify_stage.pool, verify_call)))
        mapping = {"_mapping_rules": scoped["_mapping_rules"]}
        normal_options = {**normal_options, **mapping, "_mapping_pool": draft_stage.pool}
        catchup_options = {**catchup_options, **mapping, "_mapping_pool": draft_stage.pool}
        verify_options = {**verify_options, **mapping, "_mapping_pool": verify_stage.pool}
    with product_call_weight(calls.catchup_probability):
        catchup_report = run_point(draft_pool.hardware, catchup_workload, {
            **catchup_options, "placement": draft_rules})[0] if catchup_workload else None
    if catchup_report is not None and acceptance < 1 and not product_pricing():
        shared_pool = draft_stage.pool == verify_stage.pool
        # The draft prefix has one physical home before the acceptance count is known.
        homes = {r.tensor: r.level for r in catchup_report.residency if not r.is_transient
                 and (shared_pool or r.cls != "activation" or r.retained)}
        normal_options = {**normal_options, "pin": {**(normal_options.get("pin") or {}), **homes}}

    if acceptance < 1:
        with product_call_weight(calls.no_catchup_probability):
            draft_report, _ = run_point(draft_pool.hardware, normal_workload, {**normal_options, "placement": draft_rules})
    else:
        draft_report = catchup_report
    verify_report = _stage_score(verify_stage, verify_pool, verify_call, verify_options)
    draft_row = _stage_result(draft_stage, calls.draft_calls[-1], draft_report, draft_pool, 1)
    verify_row = _stage_result(verify_stage, calls.verifier, verify_report, verify_pool, 1)
    probability = calls.catchup_probability
    branches = {}
    if acceptance < 1:
        branches["without_catchup"] = calls.no_catchup_probability, draft_report
    if catchup_report is not None:
        branches["with_catchup"] = probability, catchup_report
    draft_energy = nullable_sum(*(scale(energy_value(report), weight) for weight, report in branches.values()))
    branch_feasibility = {report.feasible for _, report in branches.values()}
    draft_feasible = False if False in branch_feasibility else None if None in branch_feasibility else True
    draft_row.update(
        service_seconds_per_request=total(weight * report.step_time_s for weight, report in branches.values()),
        energy_j_per_request=draft_energy,
        feasible=draft_feasible,
        **sram_temperature_status(report.thermal_detail for _, report in branches.values()),
        infeasibility_reasons=list(dict.fromkeys(
            reason for _, report in branches.values() for reason in report.infeasibility_reasons)),
        constraints=_proposal_constraints(branches, lookahead, include_energy=draft_energy is not None),
    )
    draft_row["constraints"].update(feasible=draft_row["feasible"],
                                    infeasibility_reasons=draft_row["infeasibility_reasons"])
    from noblewoods.fixed_operation_time import aggregate

    timing = aggregate((weight, report.fixed_operation_time) for weight, report in branches.values())
    if timing:
        draft_row.update(fixed_operation_time=timing, timing_weight=int(True))
    draft_row["calls_per_request"] = lookahead + probability
    draft_row["seconds_per_call"] = draft_row["service_seconds_per_request"] / draft_row["calls_per_request"]
    draft_row["energy_j_per_call"] = (draft_row["energy_j_per_request"] / draft_row["calls_per_request"]
                                      if draft_row["energy_j_per_request"] is not None else None)
    capacity, transfer_rows = {}, []
    transfer_floors = defaultdict(dict)
    dispatched_transfers = {}
    for branch, (weight, report) in branches.items():
        by_pool = defaultdict(list)
        by_pool[draft_stage.pool].append((draft_stage, report))
        by_pool[verify_stage.pool].append((verify_stage, verify_report))
        for name, items in (by_pool.items() if not product_pricing() else ()):
            for tier, row in _reserve_pool_capacity(pools[name], items).items():
                tiers = capacity.setdefault(name, {})
                previous = tiers.get(tier)
                if previous is None or row["persistent_bytes"] + row["workspace_bytes"] > (
                    previous["persistent_bytes"] + previous["workspace_bytes"]
                ):
                    tiers[tier] = dict(row)
                if previous is not None and "busiest_reticle_bytes" in row:
                    # The fullest reticle may come from either branch.
                    tiers[tier]["busiest_reticle_bytes"] = max(previous["busiest_reticle_bytes"],
                                                               row["busiest_reticle_bytes"])
        rows = _transfers(edges, links, stages, {}, {}, {}, options=options, proposal_stage=draft_name, lookahead=lookahead,
                          reports={draft_name: report, verify_name: verify_report}, pools=pools, buffers=buffers)
        if capture_heat:
            dispatched_transfers[branch] = rows
        for index, row in enumerate(rows):
            transfer_floors[index][branch] = row["physical_floor"]
        if not transfer_rows:
            transfer_rows = [{key: scale(value, weight) if key.endswith("_per_request") else value
                              for key, value in row.items() if key != "range_costs"} for row in rows]
        else:
            for estimate, row in zip(transfer_rows, rows):
                for key, value in row.items():
                    if key.endswith("_per_request"):
                        estimate[key] = nullable_sum(estimate[key], scale(value, weight))
                if failures := row.get("power_infeasibility_reasons"):
                    estimate.setdefault("power_infeasibility_reasons", []).extend(failures)
                if unverified := row.get("power_unverified_reasons"):
                    estimate.setdefault("power_unverified_reasons", []).extend(unverified)
                for side, paths in row.get("missing_energy", {}).items():
                    by_side = estimate.setdefault("missing_energy", {})
                    by_side[side] = sorted(set(by_side.get(side, ())) | set(paths))
        for estimate, row in zip(transfer_rows, rows):
            for term, record in row.get("range_costs", {}).items():
                costs = estimate.setdefault("range_costs", {}).setdefault(term, {})
                for key, value in record.items():
                    costs[key] = value if key == "installed_w" else costs.get(key, float()) + weight * value
    for index, row in enumerate(transfer_rows):
        floors = transfer_floors[index]
        if len(floors) > 1:
            least = min(floors.values(), key=lambda floor: floor["seconds"])
            row["physical_floor"] = {**least, "branches": floors,
                                     "scope": "One materialized transfer call across reachable draft branches."}
    joint_thermal = None
    if capture_heat:
        from noblewoods.serving_speculative_heat import qualify_speculative

        joint_thermal = qualify_speculative(pools, draft_stage, verify_stage, verify_report, branches,
                                           dispatched_transfers, links, buffers, capacity, options)
    if detail:
        detail = {"draft_round": draft_report.to_dict(),
                  "verify": verify_report.to_dict(),
                  **({"draft_with_catchup": catchup_report.to_dict()} if catchup_report else {})}
    assumptions = _serving_assumptions(transfer_rows) + (
        "Accepted run length is modeled using the stated per-position acceptance probability.",
        "The draft executes a full-batch catch-up call whenever at least one sequence accepts every proposal.",
        "Cross-pool exact sampling reserves and transfers the complete draft logits at the emitted score precision.",
        "Model-head token sampling is priced. Acceptance tests, correction-distribution kernels, KV rollback metadata, "
        "and request orchestration are outside the priced operations.",
    )
    result = _finish("speculative", [draft_row, verify_row], transfer_rows, calls.committed_tokens, pools,
                     detail, assumptions, {"lookahead": lookahead, "acceptance": acceptance,
                                           "catchup_probability": probability, "tokenizer": calls.tokenizer,
                                           "shared_pool_capacity": capacity,
                                           "sequences_per_round": draft_stage.scenario.batch},
                     joint_thermal=joint_thermal)
    if joint_thermal and joint_thermal["status"] == "within modeled junction limit":
        metrics = result["results"]
        if joint_thermal.get("request_energy_unavailable_reason"):
            metrics["nominal_energy_j_per_request"] = metrics["energy_j_per_request"]
            metrics["energy_j_per_request"] = None
            metrics["nominal_tokens_per_j"] = metrics["tokens_per_j"]
            metrics["tokens_per_j"] = None
        else:
            metrics["metrics_scope"] = "joint thermal throughput with isolated operating-point energy prices"
        metrics["energy_basis"] = joint_thermal["energy_basis"]
    return result


def _mixed(stages, pools, edges, schedule, options, detail):
    """Independent model requests sharing provisioned resources, with a weighted arrival mix."""
    from noblewoods.design import _workload

    if edges or any(stage.partition for stage in stages.values()):
        raise ValueError("mixed schedules use independent full stages without transfers")
    if len({stage.scenario.phase for stage in stages.values()}) != 1:
        raise ValueError("a mixed schedule needs one token denominator: prompt service or generated output")
    mix = schedule.get("requests")
    if not isinstance(mix, dict) or set(mix) != set(stages):
        raise ValueError("mixed schedule.requests must assign a positive weight to every stage")
    for weight in mix.values():
        if type(weight) not in (int, float) or not isfinite(weight) or weight <= 0:
            raise ValueError("request mix weights must be positive numbers")
    total = sum(mix.values())
    rows, details, by_pool = [], {}, defaultdict(list)
    tokens = float()
    active = {name: product_input(("serving workload", name), lambda: _workload(stage.source, stage.scenario))
              for name, stage in stages.items()}
    plans = _shared_stage_plans(stages, pools, active, options, independent_requests=True)
    options = _scheduled_mapping_options(options, ((stages[name].pool, work) for name, work in active.items()))
    for name, stage in stages.items():
        workload = active[name]
        pool = pools[stage.pool]
        uses = mix[name] / total
        with product_call_weight(uses):
            report = _stage_score(stage, pool, workload, _stage_pool_options(plans, stage, pool, workload, options))
        rows.append(_stage_result(stage, workload, report, pool, uses))
        by_pool[stage.pool].append((stage, report))
        tokens += workload.tokens_per_step * uses
        if detail:
            details[name] = report.to_dict()
    capacity = {name: _reserve_pool_capacity(pools[name], items) for name, items in by_pool.items()}
    return _finish("mixed", rows, [], tokens, pools, details, _serving_assumptions(),
                   {"requests": mix, "shared_pool_capacity": capacity})


def _service_latency(point, slo, population=None):
    """Report isolated service boundaries and a deterministic SLO screen."""
    from noblewoods.design import _screen_service

    policy = point["schedule"]["policy"]
    if policy == "mixed" and slo is not None:
        raise ValueError("independent mixed calls have per-class service latency only. "
                         "Use separate pipeline requests with prompt and output lengths for a TTFT/TPOT SLO.")
    request_time = point["schedule"]["expected_request_latency_s"]
    decode_count = point["schedule"].get("decode_tokens_per_sequence")
    token_kind = point["results"]["token_kind"]
    ttft_basis = "prompt service per call" if token_kind == "prompt" else "first output token"
    decode_step = None
    if decode_count:
        decode_stages = {s["name"] for s in point["stages"] if s["phase"] == "decode"}
        repeated = total(s["service_seconds_per_request"] for s in point["stages"] if s["name"] in decode_stages)
        repeated += total(t["seconds_per_request"] for t in point["transfers"] if t["tensor"] == "activation"
                        and t["from"] in decode_stages)
        decode_step = repeated / decode_count
        tpot = decode_step if decode_count > 1 else None
        ttft = request_time - decode_step * (decode_count - 1)
    elif policy == "speculative":
        sequence_outputs = point["results"]["tokens_per_request"] / point["schedule"]["sequences_per_round"]
        ttft = request_time
        tpot = request_time / sequence_outputs
        ttft_basis = "speculative round"
    else:
        ttft, tpot = request_time, None
    demand = point["schedule"].get("requests", {})
    fresh_fraction = demand.get("prefill_fraction", _serving_defaults()["prefill_fraction"])
    has_prompt = any(s["phase"] == "prefill" for s in point["stages"])
    service_classes = [{"name": "modeled request", "fraction": _serving_defaults()["prefill_fraction"],
                       "ttft_s": ttft, "tpot_s": tpot}]
    if policy == "mixed":
        service_classes = [{"name": row["name"], "fraction": row["calls_per_request"],
                            "ttft_s": row["seconds_per_call"], "tpot_s": None}
                           for row in point["stages"]]
        ttft_basis = "mean service across independent call classes"
    if decode_count and has_prompt:
        prompt_stages = {s["name"]: s["seconds_per_call"] for s in point["stages"] if s["phase"] == "prefill"}
        fresh_service = total(prompt_stages.values()) + total(
            t["seconds_per_call"] for t in point["transfers"] if t["from"] in prompt_stages
        )
        service_classes = [
            {"name": name, "fraction": fraction, "ttft_s": time, "tpot_s": tpot}
            for name, fraction, time in (
                ("fresh prompt", fresh_fraction, decode_step + fresh_service),
                ("cached prefix", 1 - fresh_fraction, decode_step),
            ) if fraction
        ]
        ttft = total(cls["fraction"] * cls["ttft_s"] for cls in service_classes)
        if len(service_classes) > 1:
            ttft_basis = "mean across request classes"
    trajectory = point["schedule"].get("decode_trajectory", {})
    interleaving = point["schedule"].get("interleaving", {})
    if interleaving and population is None:
        ttft = interleaving["ttft_s"]
        tpot = interleaving["tpot_by_output_length_s"][decode_count]
        decode_step = next(row.get("first_decode_seconds", row["seconds_per_call"])
                           for row in point["stages"] if row["phase"] == "decode") if decode_count > 1 else None
        service_classes = [{"name": "fresh prompt", "fraction": 1.0, "ttft_s": ttft, "tpot_s": tpot}]
        ttft_basis = interleaving["first_output"]
    elif trajectory:
        decode_step = sum(row["first_decode_seconds"] for row in point["stages"] if row["phase"] == "decode")
        tpot = point["schedule"]["tpot_by_output_length_s"][decode_count]
        for cls in service_classes:
            cls.update(ttft_s=decode_step + (fresh_service if has_prompt and cls["name"] == "fresh prompt" else 0),
                       tpot_s=tpot)
        ttft = sum(cls["fraction"] * cls["ttft_s"] for cls in service_classes)
    # A routed call reports when its response completes apart from its service interval. The first output
    # waits only for the response; each later output and the throughput keep the full interval.
    tail = fsum(row.get("response_tail_seconds", float()) * (1 if row["phase"] == "decode" else row["calls_per_request"])
                for row in point["stages"])
    if tail and population is None:
        for cls in service_classes:
            cls["ttft_s"] -= tail
        ttft -= tail
    if population is not None:
        service_classes = population
        ttft = fsum(row["fraction"] * row["ttft_s"] for row in population)
        decoding = [row for row in population if row["decode_step_s"] is not None]
        decode_step = (fsum(row["fraction"] * row["decode_step_s"] for row in decoding)
                       / fsum(row["fraction"] for row in decoding)) if decoding else None
        multi = [row for row in population if row["tpot_s"] is not None]
        tpot = (fsum(row["fraction"] * row["tpot_s"] for row in multi)
                / fsum(row["fraction"] for row in multi)) if multi else None
        ttft_basis = interleaving.get("first_output", "mean across request classes")

        def mean_component(key, rows):
            return fsum(row["fraction"] * row[key] for row in rows) / fsum(row["fraction"] for row in rows)
    scope = "Isolated service time, without arrival or queuing delay. Speculative TPOT amortizes a burst."
    if product_pricing():
        # SLO screening and energy efficiency are diagnostics outside the priced objectives.
        point["latency"] = {"ttft_s": ttft, "tpot_s": tpot, "scope": scope}
        return point
    metrics = point["results"]
    layer_calls = [row for row in point["stages"] if "layer_pipeline" in row]
    def completion(row):
        raw = row.get("layer_pipeline", {})
        return raw.get("completion_latency_s", row["seconds_per_call"])

    first_microbatch = ttft
    if layer_calls and not trajectory and not interleaving and population is None:
        decode = next((row for row in point["stages"] if row["phase"] == "decode"), None)
        prompt = next((row for row in point["stages"] if row["phase"] == "prefill"), None)
        decode_step = decode["seconds_per_call"] if decode else None
        tpot = decode_step
        first = completion(decode) if decode else completion(prompt)
        fresh = (completion(prompt) + sum(row["seconds_per_call"] for row in point["transfers"])
                 if decode and prompt else float())
        service_classes = [{"name": name, "fraction": fraction, "ttft_s": first + delay, "tpot_s": tpot}
                           for name, fraction, delay in (
                               ("fresh prompt", fresh_fraction, fresh),
                               ("cached prefix", 1 - fresh_fraction, float()))
                           if fraction] if decode and prompt else [
                               {"name": "modeled request", "fraction": _serving_defaults()["prefill_fraction"],
                                "ttft_s": first, "tpot_s": tpot}]
        ttft = sum(row["fraction"] * row["ttft_s"] for row in service_classes)
        first_microbatch = ((decode or prompt).get("layer_pipeline", {}).get("first_microbatch_s", first)
                            + fresh_fraction * fresh)
        ttft_basis = ("last microbatch in the finite batch" if not (decode and prompt)
                      else "last microbatch in the finite batch, including applicable prompt and handoff")
    completion_incomplete = bool(layer_calls) and any(
        (row.get("constraints", row).get("memory_completion") or {}).get("status") != "complete"
        for row in (*point["stages"], *point["transfers"]) if row["calls_per_request"])
    timing_unavailable = any(
        (row["constraints"].get("memory_completion") or {}).get("unpublished")
        for row in point["stages"] if row["calls_per_request"])
    if (completion_incomplete or timing_unavailable) and metrics["feasible"] and "metrics_scope" not in metrics:
        metrics["metrics_scope"] = "conditional nominal service with incomplete timing"
    eligible = bool(metrics["feasible"])
    unverified = (timing_unavailable or bool(metrics.get("sram_temperature_failures")) or metrics["feasible"] is None
                  or (eligible and metrics.get("precision_status") == "unverified"))
    expert_status = {}
    if "precision_status" in metrics:
        class_margin = {s["name"]: s.get("slo_service_margin_s") or float() for s in point["stages"]}
        class_lower_delta = {s["name"]: s["step_time_lower_bound_s"] - s["seconds_per_call"]
                             for s in point["stages"] if s.get("step_time_lower_bound_s") is not None}
        decode_margin = sum(class_margin[s["name"]] for s in point["stages"]
                            if s["phase"] == "decode")
        prompt_margin = sum(class_margin[s["name"]] for s in point["stages"]
                            if s["phase"] == "prefill")
        decode_lower = sum(class_lower_delta.get(s["name"], 0.0) for s in point["stages"] if s["phase"] == "decode")
        prompt_lower = sum(class_lower_delta.get(s["name"], 0.0) for s in point["stages"] if s["phase"] == "prefill")
        for cls in service_classes:
            first_margin = (prompt_margin if interleaving else class_margin[cls["name"]] if policy == "mixed" else
                            decode_margin if cls["name"] == "cached prefix" else decode_margin + prompt_margin)
            first_lower = (prompt_lower if interleaving else class_lower_delta.get(cls["name"], 0.0) if policy == "mixed" else
                           decode_lower if cls["name"] == "cached prefix" else decode_lower + prompt_lower)
            if unverified:
                cls.update(ttft_slo_service_margin_s=None, tpot_slo_service_margin_s=None,
                           ttft_service_lower_bound_s=None, tpot_service_lower_bound_s=None)
            else:
                cls.setdefault("ttft_slo_service_margin_s", first_margin)
                cls.setdefault("tpot_slo_service_margin_s", decode_margin if cls["tpot_s"] is not None else None)
                cls.setdefault("ttft_service_lower_bound_s", cls["ttft_s"] + first_lower)
                cls.setdefault("tpot_service_lower_bound_s",
                               cls["tpot_s"] + decode_lower if cls["tpot_s"] is not None else None)
        expert_status = {
            "feasibility_status": metrics["feasibility_status"], "precision_status": metrics["precision_status"],
            "ttft_slo_service_margin_s": (None if unverified else sum(c["fraction"] * c["ttft_slo_service_margin_s"]
                                                                     for c in service_classes)),
            "tpot_slo_service_margin_s": (
                mean_component("tpot_slo_service_margin_s", multi) if population is not None and multi else
                decode_margin if tpot is not None else None) if not unverified else None,
        }
    passing_fraction = float(eligible)
    passing_output = passing_fraction
    if slo is not None:
        if not isinstance(slo, dict):
            raise ValueError("schedule.slo must be a mapping")
        _keys(slo, [], ["ttft_s", "tpot_s", "attainment"])
        for label, threshold in slo.items():
            if type(threshold) not in (int, float) or not isfinite(threshold) or threshold <= 0:
                raise ValueError(f"schedule.slo.{label} must be positive")
        if layer_calls and "tpot_s" in slo and tpot is None:
            raise ValueError("schedule.slo.tpot_s requires a decode stage")
        if "attainment" in slo and slo["attainment"] > 1:
            raise ValueError("schedule.slo.attainment must be at most one")
        for cls in service_classes:
            if unverified or not eligible:
                cls["meets_slo"] = None if unverified else False
                continue
            screens = [_screen_service(cls[f"{key}_s"], cls.get(f"{key}_service_lower_bound_s"),
                                       cls.get(f"{key}_slo_service_margin_s"), slo[f"{key}_s"])
                       for key in ("ttft", "tpot") if key + "_s" in slo and cls[f"{key}_s"] is not None]
            cls["meets_slo"] = (False if False in screens else
                                None if None in screens or completion_incomplete else True)
        unverified |= any(cls["meets_slo"] is None for cls in service_classes)
        passing_fraction = sum(cls["fraction"] for cls in service_classes if cls["meets_slo"])
        passing_output = passing_fraction
        if population is not None:
            passing_output = (fsum(row["fraction"] * row["output_tokens"] for row in population if row["meets_slo"])
                              / fsum(row["fraction"] * row["output_tokens"] for row in population))
        eligible &= passing_fraction > 0
        if "attainment" in slo:
            eligible &= passing_fraction >= slo["attainment"] or (
                population is not None and isclose(passing_fraction, slo["attainment"]))
    for stage in point["stages"]:
        if policy == "speculative":
            first_contribution = stage["service_seconds_per_request"]
            token_contribution = first_contribution / sequence_outputs
        else:
            decoding = stage["phase"] == "decode"
            first_contribution = (0.0 if interleaving else stage.get("first_decode_seconds", stage["seconds_per_call"])
                                  ) if decoding else stage["service_seconds_per_request"]
            token_contribution = (tpot if trajectory else first_contribution) if decoding and tpot is not None else None
            if population is not None:
                first_contribution = mean_component("ttft_decode_s" if decoding else "ttft_prefill_s", population)
                token_contribution = mean_component("tpot_decode_s", multi) if decoding and multi else None
            elif interleaving and decoding and tpot is not None:
                token_contribution = tpot - interleaving["handoff_after_first_s"] / (decode_count - 1)
            if population is None and "first_response_seconds" in stage:
                first_contribution = stage["first_response_seconds"]
                if not decoding:
                    first_contribution *= stage["calls_per_request"]
            elif population is None and "layer_pipeline" in stage:
                first_contribution = completion(stage)
                if not decoding:
                    first_contribution *= stage["calls_per_request"]
        stage["latency"] = {"ttft_contribution_s": first_contribution,
                            "tpot_contribution_s": token_contribution}
    if population is not None or interleaving:
        # Supported causal prefill/decode routes have at most one handoff.
        for transfer in point["transfers"]:
            transfer["latency"] = {
                "ttft_contribution_s": mean_component("ttft_handoff_s", population) if population else 0.0,
                "tpot_contribution_s": (mean_component("tpot_handoff_s", multi) if multi else None)
                if population is not None else
                (interleaving["handoff_after_first_s"] / (decode_count - 1) if decode_count > 1 else None),
            }
    rejected = bool(layer_calls) and metrics["feasible"] is False
    if rejected:
        counterfactual = {"ttft_s": ttft, "tpot_s": tpot}
        for cls in service_classes:
            cls["ttft_s"] = cls["tpot_s"] = None
        for stage in point["stages"]:
            stage["latency"] = dict.fromkeys(stage["latency"])
    point["latency"] = {
        "ttft_s": None if rejected else ttft, "tpot_s": None if rejected else tpot,
        "decode_step_s": None if rejected else decode_step,
        **({"counterfactual_service": counterfactual} if rejected else {}),
        **({"timing_status": "incomplete" if completion_incomplete else "complete",
            "first_microbatch_s": first_microbatch if not rejected else None} if layer_calls else {}),
        **({"timing_status": "incomplete"} if timing_unavailable else {}),
        "ttft_basis": ttft_basis,
        "first_token_includes_prefill_and_handoff": bool(
            (decode_count or population) and has_prompt and fresh_fraction and not interleaving),
        **({"first_output_milestone": interleaving["first_output"]} if interleaving else {}),
        "service_classes": service_classes,
        "slo_attainment": passing_fraction if slo is not None and not unverified else None,
        **{f"slo_{field}": None if (unverified or (field == "tokens_per_j" and point["results"]["energy_j_per_request"] is None)
                                    or (expert_status and eligible and point["results"][field] is None))
           else ((point["results"][field] or float()) * passing_output if eligible else float())
           for field in ("tokens_per_s", "tokens_per_j")},
        **({"slo_output_fraction": passing_output if slo is not None and not unverified else None}
           if population is not None else {}),
        "slo_eligible": None if unverified else eligible, "slo": slo,
        **expert_status,
        "slo_token_kind": token_kind,
        "scope": scope,
    }
    trajectories = [trajectory, *(row.get("decode_trajectory", {}) for row in
                                  point["schedule"].get("request_distribution", {}).get("cohorts", ()))]
    estimates = [row for row in trajectories if row.get("method") == "piecewise linear estimate"]
    if metrics["feasible"] is False or metrics.get("sram_temperature_failures"):
        boundary = bool(metrics.get("sram_temperature_failures"))
        if not boundary:
            metrics["metrics_scope"] = "nominal demand for an infeasible graph"
        point["schedule"]["expected_request_latency_s"] = None
        point["schedule"].pop("tpot_by_output_length_s", None)
        if interleaving:
            for key in ("ttft_s", "handoff_after_first_s", "tpot_by_output_length_s"):
                interleaving.pop(key, None)
        for row in service_classes:
            for key in row.keys() & {"ttft_s", "tpot_s", "decode_step_s", "ttft_prefill_s", "ttft_decode_s",
                                     "ttft_handoff_s", "tpot_decode_s", "tpot_handoff_s"}:
                row[key] = None
        for row in (*point["stages"], *point["transfers"]):
            if "latency" in row:
                row["latency"] = dict.fromkeys(row["latency"])
        point["latency"].update(ttft_s=None, tpot_s=None, decode_step_s=None,
                                scope=("Service is unqualified outside the SRAM temperature range." if boundary else
                                       "Service unavailable because the graph is infeasible."))
        if boundary:
            point["latency"].pop("counterfactual_service", None)
            if "timing_status" in point["latency"]:
                point["latency"].update(first_microbatch_s=None, timing_status="unqualified")
    elif estimates:
        unsampled = any(row.get("feasibility_status") for row in estimates)
        if unsampled:
            point["results"]["feasibility_status"] = "unverified between profiles"
        if slo is not None:
            point["latency"].update(slo_attainment=None, slo_tokens_per_s=None, slo_tokens_per_j=None,
                                    slo_eligible=None, slo_status="unverified between profiles" if unsampled else
                                    "unverified for interpolated latency")
            if population is not None:
                point["latency"]["slo_output_fraction"] = None
            for row in service_classes:
                row["meets_slo"] = None
    return point


def evaluate_serving_config(data: Mapping[str, Any], root: Path, *, detail: bool = False):
    """Evaluate the named pools, model stages, physical transfers and serving schedule of one graph."""
    _keys(data, ["pools", "stages", "schedule"], ["links", "transfers", "options", "cost", "asserted"])
    if not isinstance(data["schedule"], dict):
        raise ValueError("schedule must be a mapping")
    schedule = data["schedule"]
    _keys(schedule, ["policy"], ["requests", "draft", "verifier", "lookahead", "acceptance",
                                "assume_compatible_tokenizers", "slo", "simulation"])
    policy = schedule["policy"]
    if not isinstance(policy, str) or policy not in {"sequential", "pipeline", "layer_pipeline", "mixed", "speculative"}:
        raise ValueError("schedule.policy must be sequential, pipeline, layer_pipeline, mixed or speculative")
    if policy == "speculative":
        if "requests" in schedule:
            raise ValueError("speculative policy uses lookahead and acceptance, rather than requests")
        if schedule.get("slo") is not None:
            raise ValueError("schedule.slo is unavailable for speculative rounds because acceptance changes "
                             "both round latency and the number of emitted tokens. Remove schedule.slo for "
                             "expected round metrics or use an ordinary decode schedule for request SLOs.")
    elif set(schedule) - {"policy", "requests", "slo", "simulation"}:
        raise ValueError(f"{policy} policy accepts only schedule.requests")
    pools = _parse_pools(data["pools"], root, assertions=data.get("asserted", {}))
    stages = _parse_stages(data["stages"], pools, root, speculative=policy == "speculative")
    edges, paths = product_decision("serving routes", lambda: _compile_transfers(
        data.get("transfers", []), data.get("links", {}), stages, pools, asserted=data.get("asserted")),
        recompile=True)
    paths = product_links(paths)
    expert_stages = [stage for stage in stages.values() if stage.source.build.get("expert_routing") is not None]
    for stage in expert_stages:
        if (
                stage.partition or any(other.pool == stage.pool and other != stage for other in stages.values())
                or any(edge["tensor"] != "kv_cache" for edge in edges) or policy == "speculative"):
            raise ValueError(f"stages.{stage.name}.workload.build.expert_routing needs a complete call in a "
                             "dedicated pool with only KV stage transfers and no speculation")
    if {stage.pool for stage in stages.values()} != set(pools):
        raise ValueError("every pool must have at least one stage")
    from noblewoods.design import _runtime_options, _scores_prefill_positions, _single_call_latency

    options = _runtime_options(data.get("options", {}), root)
    _resolve_pool_controls(pools, options)
    if "constraints" in options.get("mapper_options", {}):
        from noblewoods.mapping_control import MappingControlError, parse_mapping_rules

        for field, rule, _, _ in parse_mapping_rules(options["mapper_options"]["constraints"]):
            if "pool" in rule and rule["pool"] not in pools:
                raise MappingControlError(f"{field}.pool names an undeclared serving pool {rule['pool']!r}")
            if not rule.get("optional") and not any(
                stage.pool == rule.get("pool", stage.pool)
                and stage.scenario.phase == rule.get("phase", stage.scenario.phase) for stage in stages.values()
            ):
                raise MappingControlError(f"{field} matches no scheduled call in the selected phase and pool")
    if any(pool.hardware.package.power_limit_w is not None for pool in pools.values()) and (
            {"power_limit", "static_power"} & set(options["exclude_terms"])):
        raise ValueError("options.exclude_terms: a serving schedule with a declared power_limit_w needs both "
                         "static_power and power_limit")
    if options["floor_boundary"] is not None:
        boundary_credit(options["floor_boundary"]).validate_hardware(*(pool.hardware for pool in pools.values()))
    if "placement" in options or "pin" in options:
        raise ValueError("put placement rules on a pool or stage")
    from noblewoods.routed_pipeline import applies as needs_pipeline_route, uses_layer_schedule
    from noblewoods.serving_routed import routed_serving

    layer_stages = [stage for stage in stages.values()
                    if uses_layer_schedule(pools[stage.pool].hardware, stage.scenario, stage.layer_pipeline)]
    if layer_stages and policy not in {"sequential", "pipeline"}:
        raise ValueError(f"schedule.policy: {policy} does not compile the input/output boundaries of a layer pipeline")
    if any(stage.partition for stage in layer_stages):
        raise ValueError("stages[].partition: attention/FFN partitioning requires a complete non-layer-pipeline call")
    routed = [stage for stage in stages.values()
              if stage not in layer_stages and stage.source.build.get("expert_routing") is None
              and needs_pipeline_route(pools[stage.pool].hardware, stage.scenario)]
    distribution = None
    population = None
    demand = schedule.get("requests", {})
    single_layer_route = (len(stages) == 1 and len(layer_stages) == 1
                          and layer_stages[0].scenario.parallelism.microbatches == 1
                          and layer_stages[0].scenario.parallelism.dp == 1
                          and layer_stages[0].scenario.parallelism.ep == 1)
    if (single_layer_route and "simulation" not in schedule
            and not (isinstance(demand, dict) and "prompt_chunk_tokens" in demand)):
        routed = layer_stages
    elif layer_stages and isinstance(demand, dict):
        if demand.get("context_policy", "final") != "final" and "prompt_chunk_tokens" not in demand:
            raise ValueError("schedule.requests.context_policy: growing layer pipelines require prompt_chunk_tokens")
        if "batches" in demand:
            raise ValueError("schedule.requests.batches: layer pipelines require a scalar analytical batch")
        if "mix" in demand and "simulation" not in schedule:
            raise ValueError("schedule.requests.mix: layer pipelines use an independent request simulation mix")
    for stage in stages.values():
        if (isinstance(demand, dict) and "prompt_chunk_tokens" in demand and stage.scenario.phase == "prefill"
                and stage.source.build.get("prefill_logits") == "all"):
            raise ValueError(f"stages.{stage.name}.workload.build.prefill_logits: all is incompatible with "
                             "schedule.requests.prompt_chunk_tokens; use last for terminal sampling or "
                             "use a separate scoring call")
    scoring_stage = next((stage for stage in stages.values() if _scores_prefill_positions(stage.source, stage.scenario)),
                         None)
    if scoring_stage:
        field = f"stages.{scoring_stage.name}.workload.build.prefill_logits"
        if policy not in {"sequential", "pipeline"} or len(stages) != 1 or scoring_stage.partition:
            raise ValueError(f"{field}: all requires a separate "
                             "prefill-only scoring call; use last for a serving route")
        if schedule.get("slo") is not None:
            raise ValueError("schedule.slo TTFT and TPOT require autoregressive output; "
                             f"{field}: all scores supplied prompt positions together")
    # Scalar schedules can declare an isolated call separately from the simulator's arrivals.
    mix_exclusions = {"batches", "prompt_chunk_tokens"}
    if not layer_stages:
        mix_exclusions.update(("context_policy", "validate_context_sum"))
    simulation_mix = (
        "simulation" in schedule and isinstance(demand, dict) and "mix" in demand
        and not mix_exclusions & demand.keys()
        and ({"decode_tokens", "prefill_fraction"} & demand.keys() or layer_stages or (expert_stages and not edges))
    )
    if isinstance(demand, dict) and {"mix", "batches"} & demand.keys() and policy != "mixed" and not simulation_mix:
        from noblewoods.serving_demand import parse_population

        _keys(demand, [], ["mix", "batches", "decode_tokens", "prefill_fraction", "context_policy",
                          "prompt_chunk_tokens", "validate_context_sum"])
        if policy not in {"pipeline", "sequential"} or not any(
            stage.scenario.phase == "decode" for stage in stages.values()
        ):
            raise ValueError("schedule.requests.mix requires a sequential or pipeline decode route")
        for row in data["stages"]:
            for key in ("context", "batch") if "batches" in demand else ("context",):
                if key in row["workload"]:
                    raise ValueError(f"stages.{row['name']}.workload.{key} conflicts with schedule.requests."
                                     f"{'mix' if key == 'context' else 'batches'}")
        if len({stage.scenario.batch for stage in stages.values()}) != 1:
            raise ValueError("schedule.requests.mix needs a common analytical batch width across its causal route")
        distribution = parse_population(demand, root, tuple(stages), next(iter(stages.values())).scenario.batch)
    profiles = None
    if "simulation" in schedule:
        from noblewoods.serving_simulation import request_profiles

        if routed or policy not in {"pipeline", "sequential"}:
            raise ValueError("request simulation needs a sequential or pipeline schedule over complete calls or layer visits")
        if simulation_mix:
            from noblewoods.latency import RequestClass

            analytical_fields = ["decode_tokens", "prefill_fraction"]
            if layer_stages:
                analytical_fields += ["context_policy", "validate_context_sum"]
            _keys(demand, ["mix"], analytical_fields)
            if demand.get("prefill_fraction", _serving_defaults()["prefill_fraction"]) != 1:
                raise ValueError("request simulation currently models fresh prompts rather than cached-prefix mixtures")
            if not isinstance(demand["mix"], list) or not demand["mix"]:
                raise ValueError("schedule.simulation requires a nonempty schedule.requests.mix")
            mix_rows, names = [], set()
            for index, case in enumerate(demand["mix"]):
                _keys(case, ["prompt_tokens", "output_tokens"], ["weight", "name"] if layer_stages else ["weight"])
                if "name" in case:
                    name = case["name"]
                    if not isinstance(name, str) or not name or name in names:
                        raise ValueError(f"schedule.requests.mix[{index}].name must be unique and nonempty")
                    names.add(name)
                mix_rows.append(RequestClass(**{key: value for key, value in case.items() if key != "name"}))
            mix = tuple(mix_rows)
            schedule = {**schedule, "requests": {key: val for key, val in demand.items() if key != "mix"}}
        elif distribution is not None:
            mix = tuple(distribution[0].values())
        else:
            raise ValueError("schedule.simulation requires schedule.requests.mix")
        profiles = request_profiles(stages, mix, schedule["simulation"],
                                    demand.get("prompt_chunk_tokens"))
    if routed:
        if len(stages) != 1 or routed[0].partition or edges or policy not in {"sequential", "pipeline"}:
            raise ValueError("pipeline-parallel fabric routing supports a complete one-pool workload. "
                             "Additional graph stages need explicit routed pipeline boundaries.")
        if "constraints" in options.get("mapper_options", {}):
            options = {**options, "_mapping_pool": routed[0].pool}
    if edges:
        _reserve_transport_power(stages, pools, edges, paths, demand, distribution)
    evaluate_cohort = routed_serving if routed else _ordinary
    if policy == "speculative":
        result = _speculative(stages, pools, edges, paths, schedule, options, detail)
    elif policy == "mixed":
        result = _mixed(stages, pools, edges, schedule, options, detail)
    elif distribution is not None:
        from noblewoods.serving_demand import evaluate_population

        result, population = evaluate_population(policy, stages, pools, edges, paths, schedule, options, detail,
                                                  *distribution, routed=bool(routed))
    else:
        shape_options = {"simulation_shapes": profiles[1]} if profiles is not None and not routed else {}
        result = evaluate_cohort(policy, stages, pools, edges, paths, schedule, options, detail, **shape_options)
    if scoring_stage:
        result["results"]["token_kind"] = "query"
        step = result["schedule"]["expected_request_latency_s"]
        result["latency"] = _single_call_latency(
            {"step_time_s": step, "feasible": result["results"]["feasible"]}, "prefill", None, all_prefill_scores=True)
        result["latency"].update(slo_tokens_per_j=None, slo_attainment=None)
        result["schedule"]["expected_request_latency_s"] = None
    else:
        result = _service_latency(result, schedule.get("slo"), population)
    from noblewoods.serving_demand import report_demand_denominators

    report_demand_denominators(result, stages, population)
    result["hardware"] = {"pools": {
        name: {"fabric": described_hardware(pool.hardware), "replicas": pool.replicas}
        for name, pool in pools.items()}}
    if any(pool.hardware.system.collective_hierarchy.get("levels") for pool in pools.values()):
        metrics = result["results"]
        if metrics.get("precision_status") != "unverified" and not metrics.get("sram_temperature_failures"):
            metrics["metrics_scope"] = ("conditional package-network estimate" if metrics["feasible"] else
                                        "unverified" if metrics["feasible"] is None else "nominal counterfactual")
        result["assumptions"] = [
            ("Each scheduled replica charges installed package-network idle during its stage service, including "
             "inactive ranks and external switches. Spare replica compute is outside the request energy boundary.") if text == _serving_assumptions(result["transfers"])[1] else text
            for text in result["assumptions"]]
    if product_pricing():
        return result
    unchecked = {stage["name"]: decisions for stage in result["stages"] if stage["calls_per_request"]
                 if (decisions := active_constraints(stage["constraints"]))}
    if unchecked:
        result["results"]["unchecked_constraints"] = unchecked
    if (result["results"]["feasible"] and "precision_status" not in result["results"]
            and "metrics_scope" not in result["results"]
            and (result["results"]["energy_j_per_request"] is None or unchecked)):
        result["results"]["metrics_scope"] = "nominal timing at stated service ceilings"
    physical_schedule = any(physical_thermal(pool.hardware) for pool in pools.values())
    feasible = result["results"]["feasible"]
    conditional_wire = feasible is None and any(
        transfer.get("power_unverified_reasons") for transfer in result["transfers"])
    if (profiles is not None and not result["results"].get("sram_temperature_failures")
            and (expert_stages or feasible or conditional_wire or (physical_schedule and feasible is None))):
        from noblewoods.fixed_plan import ReplayUnavailable, range_capturing, range_replaying
        from noblewoods.serving_simulation import UnverifiedProfile, simulate_graph, label_assumed_thermal_boundary

        def simulate():
            try:
                return simulate_graph(stages, pools, edges, paths, options, profiles,
                                      schedule["simulation"], schedule.get("slo"),
                                      chunk=demand.get("prompt_chunk_tokens"), analytical_policy=policy)
            except UnverifiedProfile as exc:
                return {**exc.status, "best": None, "candidates": []}

        try:
            if range_replaying() or range_capturing():
                simulation = simulate()
            else:
                simulation = product_decision("load simulation", simulate, recompile=True)
        except (ReplayUnavailable, ValueError) as exc:
            if not range_replaying():
                raise
            result["simulation_unavailable"] = str(exc)
        else:
            if physical_schedule:
                simulation = label_assumed_thermal_boundary(
                    simulation, [stage["constraints"].get("thermal") for stage in result["stages"]
                                 if stage["calls_per_request"]])
            result["simulation"] = simulation
    from noblewoods.design_cost import cost_coverage, serving_cost_proxy

    inventory = {name: (p.hardware, p.replicas, p.package) for name, p in pools.items()}
    simulated = result.get("simulation")
    if simulated:
        best = simulated["best"]
        unverified = "unverified" in (simulated.get("feasibility_status"), simulated.get("precision_status"))
        rate = best["slo_output_tokens_per_s"] if best else float()
        result["slo_cost_proxy"] = None if unverified else serving_cost_proxy(inventory, rate, options=data.get("cost"))
    if population is not None and schedule.get("slo") is not None:
        latency = result["latency"]
        result["isolated_slo_cost_proxy"] = (
            None if latency["slo_eligible"] is None and (
                "precision_status" in latency or latency.get("timing_status") == "incomplete") else
            serving_cost_proxy(inventory, latency["slo_tokens_per_s"], options=data.get("cost")))
    metrics = result["results"]
    if "thermal" in result and metrics.get("nominal_tokens_per_s") is not None:
        result["cost_proxy"] = serving_cost_proxy(inventory, None, options=data.get("cost"),
                                                  token_kind=metrics["token_kind"])
    else:
        result["cost_proxy"] = (None if metrics["feasible"] is None or metrics.get("precision_status") == "unverified" else
                                serving_cost_proxy(inventory, metrics["tokens_per_s"], options=data.get("cost"),
                                                   token_kind=metrics["token_kind"]))
    result.update(cost_coverage({f"pools.{name}.hardware.": pool.hardware for name, pool in pools.items()}))
    return result

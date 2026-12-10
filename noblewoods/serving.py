"""Serving graphs over independently provisioned pools.

Stages use the normal inference evaluator. The schedule states when each stage runs,
which payloads cross the pool boundary, and how completed requests are counted.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite, isclose, sqrt
from pathlib import Path
from typing import Any, Mapping

from noblewoods.backends.builtin import Fields
from noblewoods.dram_timing import is_dram_attachment, memory_access_directions
from noblewoods.evaluate import (BITS_PER_BYTE, DEFAULT_INCLUDE_LATENCY, NS, PJ, _REL_TOL, _level_access_energy_pj,
                                 read_host_share, with_staging, workload_chips)
from noblewoods.fabric import _keys, _layout_edges, _link, _port_rate, _sku, catalog
from noblewoods.fabric_path_timing import apply_phy_timing
from noblewoods.ir import Access, Tensor, format_bytes
from noblewoods.mappers.base import LevelTraffic, level_capacity, link_path, transfer_times
from noblewoods.physical_floor import (boundary_credit, boundary_resources, directed_transfer_resource,
                                       merge_resource_max, resident_copy_floor, summarize, transfer_memory_floor)
from noblewoods.run import ModelSource, load_hw, run_point
from noblewoods.serving_transport import BufferCopy, compile_transport_routes, price_resident_copy
from noblewoods.memory_completion import completion_summary, endpoint_completion, memory_paths


@dataclass
class Pool:
    hardware: Any
    replicas: int
    parallelism: Mapping[str, int]
    placement: tuple
    package: str | None


@dataclass
class Stage:
    name: str
    pool: str
    source: ModelSource
    scenario: Any
    partition: str | None
    placement: tuple
    tokenizer_file: Path | None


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


def _parse_pools(raw, root):
    from noblewoods.design import _hardware, _positive_integer

    if not isinstance(raw, dict) or not raw:
        raise ValueError("pools must be a nonempty mapping")
    out = {}
    for name, cfg in raw.items():
        if not isinstance(name, str) or not name or not isinstance(cfg, dict):
            raise ValueError("each pool must have a name and a mapping")
        _keys(cfg, ["hardware"], ["replicas", "parallelism", "placement", "package"])
        replicas = _positive_integer(cfg.get("replicas", _serving_defaults()["replicas"]), f"pools.{name}.replicas")
        if cfg.get("package") is not None and (not isinstance(cfg["package"], str) or not cfg["package"]):
            raise ValueError(f"pools.{name}.package must be a package group name")
        out[name] = Pool(
            load_hw(_hardware(cfg["hardware"], root)), replicas, cfg.get("parallelism", {}),
            _placements(cfg.get("placement", ()), f"pools.{name}"), cfg.get("package"),
        )
    _validate_package_groups(out)
    return out


def _validate_package_groups(pools):
    groups = defaultdict(list)
    for pool in pools.values():
        if pool.package:
            groups[pool.package].append(pool)
    budget = catalog()["attachments"]["hbm_interposer"]["outline_budget_mm2"]
    for label, members in groups.items():
        if len(members) < 2:
            continue
        required = float()
        for pool in members:
            fabric = pool.hardware.meta.get("fabric")
            if not fabric or pool.replicas != 1 or fabric["packages"] != 1:
                raise ValueError(f"shared package {label!r} requires each pool to contribute one physical fabric module")
            required += fabric.get("interposer_outline_mm2") or pool.hardware.package.area_mm2
        if required > budget:
            raise ValueError(f"shared package {label!r} needs at least {required:g} mm² for its installed modules; "
                             f"the silicon interposer budget is {budget:g} mm²")


def _parse_stages(raw, pools, root, *, speculative):
    from noblewoods.design import _input_file, _scenario_for_source, _source

    out = {}
    for name, cfg in _named_rows(raw, "stages").items():
        _keys(cfg, ["name", "pool", "workload"], ["partition", "placement", "tokenizer_file"])
        if cfg["pool"] not in pools:
            raise ValueError(f"stages.{name} names an unknown pool {cfg['pool']!r}")
        workload = cfg["workload"]
        if not isinstance(workload, dict):
            raise ValueError(f"stages.{name}.workload must contain a model and phase")
        _keys(workload, ["model"], ["revision", "build", "phase", "batch", "context", "precision", "parallelism"])
        partition = cfg.get("partition")
        if partition not in {None, "attention", "ffn"}:
            raise ValueError(f"stages.{name}.partition must be attention or ffn")
        source = _source(workload, root)
        out[name] = Stage(
            name, cfg["pool"], source,
            _scenario_for_source(source, workload, defaults={"parallelism": pools[cfg["pool"]].parallelism},
                                 speculative=speculative),
            partition, _placements(cfg.get("placement", ()), f"stages.{name}"),
            _input_file(cfg, "tokenizer_file", root),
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
    options = _pool_floor_options(options, pool.hardware)
    rules = _stage_rules(stage, pool, options)
    policy = {**options, "placement": rules} if rules else options
    report, _ = run_point(pool.hardware, workload, policy)
    return report


def _shared_stage_plans(stages, pools, workloads, options, *, independent_requests, variants=None):
    """Compile each co-resident pool over the workloads its stages can execute."""
    from noblewoods.pool_residency import plan_pool_residence

    by_pool = defaultdict(dict)
    for name, stage in stages.items():
        rules = _stage_rules(stage, pools[stage.pool], options)
        by_pool[stage.pool][name] = workloads[name], rules
    plans = {}
    for pool_name, members in by_pool.items():
        if len(members) < 2:
            continue
        if len({stages[name].scenario.parallelism for name in members}) != 1:
            raise ValueError("stages sharing a pool require one rank layout; use distinct pools to change parallelism")
        owners = {}
        extra = []
        for name, (_, rules) in members.items():
            model = _config_identity(stages[name].source)
            owners[name] = model, name if independent_requests else model
            if variants and name in variants:
                extra.append((name, (variants[name], rules)))
        plan = plan_pool_residence(pools[pool_name].hardware, members, options, owners=owners, variants=extra)
        plans.update(dict.fromkeys(members, plan))
    return plans


def _stage_pool_options(plans, stage, pool, workload, options):
    plan = plans.get(stage.name)
    return plan.options(stage.name, workload, _stage_rules(stage, pool, options), options) if plan else options


def _reserve_pool_capacity(pool, items):
    """Deduplicate matching model tensors on the same pool, reserve maximum shared working space."""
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
            raise ValueError(f"pool {items[0][0].pool}: {tier.name} needs {demand:g} B of shared stage residence and "
                             f"workspace per rank, only {capacity:g} B installed")
        rows[tier.name] = {"persistent_bytes": used_by_tier[tier.name], "workspace_bytes": reserved[tier.name],
                           "capacity_bytes": capacity}
        if tier.name in busiest:
            # Each stage's evaluation already rejects a reticle overrun.
            limit = next(level.reticle_capacity_bytes for _, r in items for level in r.levels if level.name == tier.name)
            rows[tier.name].update(busiest_reticle_bytes=busiest[tier.name], reticle_capacity_bytes=limit)
    return rows


def _stage_result(stage, workload, report, pool, uses):
    from noblewoods.design import _constraints

    timing_only = "timing" in pool.hardware.meta
    constraints = _constraints(report)
    energy = None if timing_only else report.system_energy_j
    if timing_only:
        constraints["energy_j_per_rank"] = None
    return {
        "name": stage.name, "pool": stage.pool, "phase": workload.phase,
        "model": stage.source.ref, "partition": stage.partition,
        **({"sampling": workload.meta["sampling"]} if "sampling" in workload.meta else {}),
        "seconds_per_call": report.step_time_s, "energy_j_per_call": energy,
        "calls_per_request": uses, "service_seconds_per_request": report.step_time_s * uses,
        "energy_j_per_request": energy * uses if energy is not None else None, "active_ranks": workload_chips(workload),
        "installed_ranks_per_replica": pool.hardware.system.chips, "replicas": pool.replicas,
        "feasible": report.feasible, "infeasibility_reasons": report.infeasibility_reasons,
        "constraints": constraints,
    }


def _stage_detail(pool, report):
    from noblewoods.timing_hardware import timing_results

    detail = report.to_dict()
    return timing_results(detail) if "timing" in pool.hardware.meta else detail


def _compile_transfers(raw, links, stages, pools):
    if not isinstance(raw, list) or not isinstance(links, dict):
        raise ValueError("transfers must be a list and links a mapping")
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
        if not isinstance(cfg.get("overlap", False), bool):
            raise ValueError("transfer.overlap must be a boolean")
        name = cfg["link"]
        pair = frozenset((stages[left].pool, stages[right].pool))
        if name not in links:
            raise ValueError(f"transfer names unknown link {name!r}")
        if name in used_names and paths[name]["pools"] != pair:
            raise ValueError(f"link {name!r} connects only one physical pool pair")
        if name not in used_names:
            link = links[name]
            _keys(link, ["attachment", "lanes", "lane_gbps"], ["length_mm", "endpoint_length_mm"])
            medium = _sku(link["attachment"], "attachments")
            if medium["geometry"] != "edge" or medium["kind"] not in {"interposer_25d", "serdes", "offchip"}:
                raise ValueError(f"link {name!r} requires a lateral or off-package network attachment")
            if medium["kind"] == "interposer_25d":
                a, b = (pools[p] for p in pair)
                if not a.package or a.package != b.package or any(
                        p.hardware.system.chips != 1 or p.replicas != 1 for p in (a, b)):
                    raise ValueError(f"interposer link {name!r} needs two single-rank pools in the same declared package")
                areas = [p.hardware.meta["fabric"].get("interposer_outline_mm2") or
                         p.hardware.package.area_mm2 for p in (a, b)]
                if sum(areas) > catalog()["attachments"]["hbm_interposer"]["outline_budget_mm2"]:
                    raise ValueError(f"interposer link {name!r} exceeds the shared package outline")
            lanes, rate = link["lanes"], link["lane_gbps"]
            if (type(lanes) is not int or lanes <= 0 or type(rate) not in (int, float) or
                    not isfinite(rate) or not 0 < rate <= medium["gbps_per_lane"]):
                raise ValueError(f"link {name!r} needs positive lane count and a rate up to "
                                 f"{medium['gbps_per_lane']:g} Gb/s per lane")
            length = link.get("length_mm", medium["reference_route_mm"])
            minimum = (catalog()["layout"]["interposer_device_clearance_mm"]
                       if medium["kind"] == "interposer_25d" else float())
            if (type(length) not in (int, float) or not isfinite(length)
                    or not minimum <= length <= medium["reach_mm"]):
                raise ValueError(f"link {name!r} length must be within {minimum:g}–{medium['reach_mm']:g} mm")
            bw = _port_rate(lanes, rate)
            common = _link(medium, bw, length, lanes)
            corners = {pools[pool].hardware.meta["fabric"].get("timing_pipeline") for pool in pair}
            if None not in corners:
                corner = "buffered" if "buffered" in corners else "compact"
                apply_phy_timing(common, link["attachment"], medium, length, corner=corner, lane_gbps=rate)
            paths[name] = {
                "pools": pair, "bandwidth_bytes_per_s": bw, "length_mm": length,
                "attachment": link["attachment"], "latency_s": common["latency_ns"] * NS,
                "energy_pj_per_bit": common["energy_pj_per_bit"], "source": common["source"],
                "assumptions": common["assumptions"],
                "timing_unknown": common.get("timing_unknown", ()),
            }
            width = lanes * rate / medium["gbps_per_mm"]
            lengths = link.get("endpoint_length_mm", {})
            if not isinstance(lengths, dict) or set(lengths) - pair:
                raise ValueError(f"link {name!r}: endpoint_length_mm can only name the connected pools")
            for pool in pair:
                used_pool_ports[pool].append(width)
                adapter_inputs[pool][name] = {
                    "bandwidth_bytes_per_s": bw,
                    **({"route_length_mm": lengths[pool]} if pool in lengths else {}),
                }
            used_names.add(name)
        output.append({**cfg, "overlap": cfg.get("overlap", False)})
    if set(links) - used_names:
        raise ValueError("links must be referenced by at least one transfer")
    for pool, extra in used_pool_ports.items():
        compute = next(d for d in pools[pool].hardware.meta["fabric"]["dies"] if d["role"] == "logic")
        budget = compute["placement_budget"]
        ports = [*budget["edge_ports"], *({"owner": f"pool {pool} serving link", "mm": width,
                                          "outside_area_mm2": float()} for width in extra)]
        layout = catalog()["layout"]
        _layout_edges(f"pool {pool}", sqrt(compute["area_mm2"]),
                      compute.get("edge_fraction", layout["edge_fraction"]), ports,
                      layout["interposer_device_clearance_mm"])
    for name, inventory in adapter_inputs.items():
        for link, adapter in compile_transport_routes(pools[name].hardware, name, inventory).items():
            paths[link].setdefault("endpoints", {})[name] = adapter
    for path in paths.values():
        path["effective_bandwidth_bytes_per_s"] = min(
            path["bandwidth_bytes_per_s"], *(adapter.bandwidth_bytes_per_s for adapter in path["endpoints"].values()))
    return output, paths


def _payload_kv(src, dst, source, target):
    if _config_identity(src.source) != _config_identity(dst.source):
        raise ValueError("KV transfer requires the same model and revision at both stages")
    if any(t.cls == "recurrent_state" for t in source.tensors().values()):
        raise ValueError("separate prompt and generation pools need a recurrent-state handoff in addition to KV")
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


def _kv_endpoint(hw, stage, report, sizes, *, writes, floor_resources=None, completions=None):
    """Price explicit copies from or to the stage's physical KV residence."""
    transfers = defaultdict(dict)
    for record in report.residency:
        if record.cls == "kv_cache" and not record.is_transient and record.tensor in sizes:
            transfers[record.level][record.tensor] = sizes[record.tensor]
    if not transfers or not isclose(sum(sizes.values()), sum(sum(t.values()) for t in transfers.values())):
        raise ValueError(f"stage {stage.name} is missing some KV transfer tensors in its physical residence")
    energy = float()
    rank_count = stage.scenario.parallelism.tp * stage.scenario.parallelism.dp
    direct = {
        level: {name: (LevelTraffic(write_bytes=size / rank_count) if writes else
                       LevelTraffic(read_bytes=size / rank_count)) for name, size in tensors.items()}
        for level, tensors in transfers.items()
    }
    if floor_resources is not None:
        floor_resources.update(transfer_memory_floor(hw, direct))
    acc = with_staging(hw, direct)
    backend = Fields()
    for level in hw.memory:
        traffic = acc.get(level.name)
        if not traffic:
            continue
        for t, (useful, dq) in zip(traffic.values(), memory_access_directions(level, traffic.values())):
            read_frac = t.read_bytes / t.bytes
            increment = _level_access_energy_pj(backend, level, t, read_frac, dq_bytes=dq)
            if increment is None:
                raise ValueError(f"stage {stage.name} does not price KV copies on tier {level.name}")
            energy += rank_count * increment * PJ
            for pos, link_id in enumerate(link_path(level)):
                link = hw.links[link_id]
                share = read_host_share(link) if not pos and level.drives_link else None
                carried = dq if is_dram_attachment(level, pos) else useful
                bits = BITS_PER_BYTE * (carried.write_bytes + carried.read_bytes * (1 if share is None else share))
                energy += rank_count * bits * link.energy_pj_per_bit * PJ
    enabled = report.options.get("include_latency", DEFAULT_INCLUDE_LATENCY)
    paths = memory_paths(hw, acc, backend) if enabled else ()
    seconds, timing = endpoint_completion(paths, transfer_times(hw, acc, 1.0, backend), enabled=enabled)
    if completions is not None:
        completions.append(timing)
    return seconds, energy


def _transfers(rows, paths, stages, workloads, partitions, requests, *,
               proposal_stage=None, lookahead=None, reports=None, pools=None, buffers=None):
    def copy_leg(stage, copies, floors, completions, *, writes, label):
        hw, report = pools[stage.pool].hardware, reports[stage.name]
        leg = price_resident_copy(hw, report, copies, writes=writes, label=label)
        completions.append(leg.memory_completion)
        merge_resource_max(floors, resident_copy_floor(hw, report, copies, writes=writes))
        return leg

    output = []
    for cfg in rows:
        source, target = stages[cfg["from"]], stages[cfg["to"]]
        tensor = cfg["tensor"]
        source_copy = target_copy = source_energy = target_energy = float()
        source_floor, target_floor = {}, {}
        source_completion, target_completion = [], []
        if tensor == "kv_cache":
            from noblewoods.design import _workload

            if source.scenario.phase != "prefill" or target.scenario.phase != "decode":
                raise ValueError("KV transfer must connect prefill to decode")
            prefix = workloads[target.name]
            if prefix.seq_len != target.scenario.seq_len:
                prefix = _workload(target.source, target.scenario)
            sizes = _payload_kv(source, target, workloads[source.name], prefix)
            messages = [sum(sizes.values())]
            uses = requests["prefill_fraction"]
            source_copy, source_energy = _kv_endpoint(pools[source.pool].hardware, source, reports[source.name],
                                                      sizes, writes=False, floor_resources=source_floor,
                                                      completions=source_completion)
            target_copy, target_energy = _kv_endpoint(pools[target.pool].hardware, target, reports[target.name],
                                                      sizes, writes=True, floor_resources=target_floor,
                                                      completions=target_completion)
        elif tensor == "activation":
            boundaries = _activation_payload(source, target, partitions)
            copies = target.scenario.parallelism.dp * target.scenario.parallelism.tp
            per_sender = ceil(target.scenario.parallelism.tp / source.scenario.parallelism.tp)
            messages = [sum(t.bytes for t in values) * copies for values in boundaries]
            uses = requests["decode_tokens"] if source.scenario.phase == "decode" else requests["prefill_fraction"]
            for tensors in boundaries:
                sent = [BufferCopy(t.name, t.bytes, copies, per_sender) for t in tensors]
                received = [BufferCopy(t.name, t.bytes, copies, 1) for t in tensors]
                read = copy_leg(source, sent, source_floor, source_completion, writes=False,
                                label=f"activation from {source.name}")
                write = copy_leg(target, received, target_floor, target_completion, writes=True,
                                 label=f"activation to {target.name}")
                source_copy += read.seconds
                source_energy += read.energy_j
                target_copy += write.seconds
                target_energy += write.energy_j
        elif lookahead is not None:
            if source.name != proposal_stage and tensor == "logits":
                raise ValueError("speculative logits must travel from the proposal stage to verification")
            sent, received, generated = buffers[(source.name, target.name, tensor)]
            read = copy_leg(source, sent, source_floor, source_completion, writes=False,
                            label=f"{tensor} from {source.name}")
            write = copy_leg(target, received, target_floor, target_completion, writes=True,
                             label=f"{tensor} to {target.name}")
            source_copy, source_energy = read.seconds, read.energy_j
            consume = copy_leg(target, received, target_floor, target_completion, writes=False,
                               label=f"{tensor} consume at {target.name}")
            target_copy, target_energy = write.seconds + consume.seconds, write.energy_j + consume.energy_j
            if generated:
                materialize = copy_leg(source, generated, source_floor, source_completion, writes=True,
                                       label=f"control buffer from {source.name}")
                source_copy += materialize.seconds
                source_energy += materialize.energy_j
            messages = [read.wire_bytes]
            uses = _serving_defaults()["transfers_per_speculative_round"]
        else:
            raise ValueError("tokens and logits transfers require the speculative policy")
        path = paths[cfg["link"]]
        total_bytes = sum(messages)
        time = len(messages) * path["latency_s"] + total_bytes / path["bandwidth_bytes_per_s"]
        energy = total_bytes * BITS_PER_BYTE * path["energy_pj_per_bit"] * PJ
        source_buffer_energy, target_buffer_energy = source_energy, target_energy
        source_adapter = path["endpoints"][source.pool]
        target_adapter = path["endpoints"][target.pool]
        first = source_adapter.cost(total_bytes, len(messages))
        last = target_adapter.cost(total_bytes, len(messages))
        source_copy += first.seconds
        target_copy += last.seconds
        # The routes are serialized on one shared channel; count one active
        # occupancy interval per port rather than treating both endpoints as free.
        active = source_copy + time + target_copy
        source_energy += first.energy_j + source_adapter.idle_w * active
        target_energy += last.energy_j + target_adapter.idle_w * active
        wire_resource = f"link:{cfg['link']}:{source.pool}>{target.pool}"
        floor_resources = directed_transfer_resource(wire_resource, total_bytes, path["bandwidth_bytes_per_s"])
        for side, stage, adapter, buffers_ in (("source", source, source_adapter, source_floor),
                                                ("target", target, target_adapter, target_floor)):
            ranks = stage.scenario.parallelism.tp * stage.scenario.parallelism.dp
            floor_resources.update(directed_transfer_resource(f"{side}:adapter:{adapter.name}", total_bytes,
                                                               ranks * adapter.bandwidth_bytes_per_s))
            floor_resources.update({f"{side}:{name}": {**row, "resource": f"{side}:{row['resource']}"}
                                    for name, row in buffers_.items()})
        transfer_floor = summarize(floor_resources, scope="One materialized transfer call with overlap across legs.")
        timing_enabled = reports[source.name].options.get("include_latency", DEFAULT_INCLUDE_LATENCY)
        timing_unknown = [f"links.{cfg['link']}.{stage}" for stage in path["timing_unknown"]] if timing_enabled else []
        link_completion = {"status": "incomplete", "missing": timing_unknown,
                           "added_kernel_s": 0.0} if timing_unknown and messages else None
        output.append({
            **cfg, "source_pool": source.pool, "target_pool": target.pool, "bytes_per_call": total_bytes,
            "messages_per_call": len(messages), "calls_per_request": uses,
            "seconds_per_call": active, "seconds_per_request": active * uses,
            "energy_j_per_request": (energy + source_energy + target_energy) * uses,
            "link_seconds_per_request": time * uses, "link_energy_j_per_request": energy * uses,
            "source_copy_s_per_request": source_copy * uses, "target_copy_s_per_request": target_copy * uses,
            "source_copy_j_per_request": source_energy * uses, "target_copy_j_per_request": target_energy * uses,
            "source_buffer_j_per_request": source_buffer_energy * uses,
            "target_buffer_j_per_request": target_buffer_energy * uses,
            "source_adapter_j_per_request": (source_energy - source_buffer_energy) * uses,
            "target_adapter_j_per_request": (target_energy - target_buffer_energy) * uses,
            "source_adapter": asdict(source_adapter), "target_adapter": asdict(target_adapter),
            "physical_floor": transfer_floor,
            "memory_completion": completion_summary((*source_completion, *target_completion, link_completion)),
            "endpoint_memory_events": {"source": source_completion, "target": target_completion},
            "unknown_network_stages": dict.fromkeys(timing_unknown),
            **{key: path[key] for key in ("bandwidth_bytes_per_s", "effective_bandwidth_bytes_per_s",
                                        "energy_pj_per_bit", "attachment",
                                        "latency_s", "length_mm", "source", "assumptions")},
        })
    return output


def _finish(policy, stages, transfers, tokens, pools, detail, assumptions, extra=None):
    pools_busy, links_busy = defaultdict(float), defaultdict(float)
    for stage in stages:
        pools_busy[stage["pool"]] += stage["service_seconds_per_request"]
    for tr in transfers:
        links_busy[tr["link"]] += tr["link_seconds_per_request"]
        for side in ("source", "target"):
            endpoint = tr[f"{side}_pool"]
            pools_busy[endpoint] += tr[f"{side}_copy_s_per_request"]
            if not tr["overlap"]:
                # Nonoverlapped DMA also holds each endpoint during wire transfer.
                pools_busy[endpoint] += tr["link_seconds_per_request"]
    busy = {
        **{f"pool {p}": seconds / pools[p].replicas for p, seconds in pools_busy.items()},
        **{f"link {name}": seconds for name, seconds in links_busy.items()},
    }
    energy_terms = [row["energy_j_per_request"] for row in (*stages, *transfers)]
    energy = None if None in energy_terms else sum(energy_terms)
    latency = sum(s["service_seconds_per_request"] for s in stages) + sum(
        t["seconds_per_request"] for t in transfers)
    binding = max(busy, key=busy.get) if policy in {"pipeline", "layer_pipeline", "mixed"} else max(
        [*(("stage " + s["name"], s["service_seconds_per_request"]) for s in stages),
         *(("link " + t["link"], t["seconds_per_request"]) for t in transfers)], key=lambda item: item[1])[0]
    service = busy[binding] if policy in {"pipeline", "layer_pipeline", "mixed"} else latency
    active = [stage for stage in stages if stage["calls_per_request"]]
    feasible = all(stage["feasible"] for stage in active)
    reasons = [f"{stage['name']}: {reason}" for stage in active
               for reason in stage["infeasibility_reasons"]]
    return {
        "kind": "serving_graph", "stages": stages, "transfers": transfers,
        "schedule": {"policy": policy, "pool_seconds_per_request": dict(pools_busy),
                     "link_seconds_per_request": dict(links_busy), "expected_request_latency_s": latency,
                     "throughput_interval_s": service, **(extra or {})},
        "results": {"tokens_per_s": tokens / service if feasible and service else None,
                    "tokens_per_j": tokens / energy if feasible and energy else None,
                    "tokens_per_request": tokens, "energy_j_per_request": energy,
                    "token_kind": "output" if any(s["phase"] == "decode" for s in stages) else "prompt",
                    "feasible": feasible, "infeasibility_reasons": reasons},
        "binding": binding,
        "assumptions": assumptions,
        **({"detail": detail} if detail else {}),
    }


COMMON_ASSUMPTIONS = (
    "A pool replica serves one request batch at a time and follows its own hardware and tensor placement.",
    "Energy charges active replicas during their service intervals. Idle spare replicas and transport idle are excluded.",
    "A link is one provisioned, contention-shared service channel; reverse traffic shares its budget.",
    "KV copies charge a read from the producer's memory and a write to the decoder's memory, plus transport.",
    "Layer activations charge source reads, direct unicast to each receiving TP rank, both on-die adapter legs, and destination writes; one layer exchange coalesces its copies.",
    "Pipeline throughput is the saturated resource ceiling across independent requests. Request latency includes causal transfers.",
    "An overlapped transfer can use the communication channel while the endpoints work on another request. Its causal consumer still waits.",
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


def _ordinary(policy, stages, pools, edges, links, raw_schedule, options, detail, simulation_shapes):
    from noblewoods.design import _positive_integer, _workload

    requests = raw_schedule.get("requests", {})
    if not isinstance(requests, dict):
        raise ValueError("schedule.requests must be a mapping")
    _keys(requests, [], ["decode_tokens", "prefill_fraction", "mix"])
    decode_tokens = _positive_integer(requests.get("decode_tokens", _serving_defaults()["decode_tokens"]), "schedule.requests.decode_tokens")
    fraction = _prefill_fraction(requests, stages)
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

    rows, workloads, partitions, by_pool, details, reports = [], {}, {}, defaultdict(list), {}, {}
    active = {}
    for name, stage in stages.items():
        end_context = stage.scenario.seq_len + (decode_tokens - 1 if stage.scenario.phase == "decode" else 0)
        workload = _workload(stage.source, replace(stage.scenario, seq_len=end_context))
        if stage.source.is_fixed and workload.phase == "decode" and workload.tokens_per_step != stage.scenario.batch:
            raise ValueError(f"stage {name}: serving needs one output token per sequence per decode call. "
                             "Use a matching operation table or a model configuration.")
        workloads[name] = workload
        if stage.partition:
            from noblewoods.stage_workload import partition_workload

            part = partition_workload(workload, stage.partition)
            partitions[name] = part
            workload = part.workload
        active[name] = workload
    variants = {}
    if simulation_shapes and len({s.pool for s in stages.values()}) < len(stages):
        for name, (batch, length) in simulation_shapes.items():
            stage = stages[name]
            if (active[name].batch, active[name].seq_len) != (batch, length):
                variants[name] = _workload(stage.source, replace(stage.scenario, batch=batch, seq_len=length))
    plans = _shared_stage_plans(stages, pools, active, options, independent_requests=False, variants=variants)
    for name, workload in active.items():
        stage = stages[name]
        pool = pools[stage.pool]
        call = _stage_score(stage, pool, workload, _stage_pool_options(plans, stage, pool, workload, options))
        reports[name] = call
        uses = decode_tokens if workload.phase == "decode" else fraction
        rows.append(_stage_result(stage, workload, call, pool, uses))
        by_pool[stage.pool].append((stage, call))
        if detail:
            details[name] = _stage_detail(pool, call)
    transfer_rows = _transfers(edges, links, stages, workloads, partitions, requests, reports=reports, pools=pools)
    gen = next((s for s in stages.values() if s.scenario.phase == "decode"), None)
    count = gen.scenario.batch * decode_tokens if gen else (
        next(iter(workloads.values())).tokens_per_step * fraction)
    if not count:
        raise ValueError("schedule emits no tokens")
    residence = {name: _reserve_pool_capacity(pools[name], items) for name, items in by_pool.items()}
    return _finish(policy, rows, transfer_rows, count, pools, details,
                   COMMON_ASSUMPTIONS + ("Repeated decode uses its final context as a conservative work and capacity estimate.",),
                   {"requests": requests, "shared_pool_capacity": residence,
                   "decode_tokens_per_sequence": decode_tokens if gen else None}), plans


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
    normal_weight = branches["without_catchup"][0]
    catchup_weight = branches["with_catchup"][0]
    return {key: normal_weight * normal.get(key, 0) + catchup_weight * catchup.get(key, 0)
            for key in dict.fromkeys((*normal, *catchup))}


def _proposal_constraints(branches, lookahead):
    from noblewoods.design import _constraints

    ledgers = {name: _constraints(report) for name, (_, report) in branches.items()}
    branch_floors = {}
    for name, ledger in ledgers.items():
        floor = ledger.get("physical_floor")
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
        ledger["physical_floor"] = branch_floors[name]
    constraints = dict(ledgers.get("with_catchup", ledgers.get("without_catchup")))
    constraints["accounting_scope"] = {
        "costs": "Expected additive quantities per speculative round.",
        "capacity": "Largest required residence and workspace per tier across executed branches.",
        "other_diagnostics": "From the catch-up branch when executed, otherwise the branch without catch-up.",
    }
    constraints["branches"] = {name: {"probability": weight, **ledgers[name]}
                               for name, (weight, _) in branches.items()}
    if branch_floors:
        constraints["physical_floor"] = {"branches": branch_floors}
    if len(ledgers) == 2:
        normal, catchup = ledgers["without_catchup"], ledgers["with_catchup"]
        for field in ("energy_j_per_rank", "critical_path_seconds", "bytes_moved_by_tier"):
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
    from noblewoods.pipeline import evaluate_pipeline, prepare_speculative, shared_speculative_calls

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
    calls = prepare_speculative(
        draft_stage.source, verify_stage.source, verify_stage.scenario, draft_scenario=draft_stage.scenario,
        proposal_tokens=lookahead, acceptance=acceptance,
        draft_tokenizer=draft_stage.tokenizer_file, target_tokenizer=verify_stage.tokenizer_file,
        assume_compatible_tokenizers=compatible)
    required = ({(draft_name, verify_name, "tokens"), (draft_name, verify_name, "logits"),
                 (verify_name, draft_name, "tokens")} if draft_stage.pool != verify_stage.pool else set())
    if {(t["from"], t["to"], t["tensor"]) for t in edges} != required or len(edges) != len(required):
        raise ValueError("split-pool speculation needs proposal tokens and logits to the verifier and committed "
                         "tokens back to the draft; same-pool stages share token state without a transfer")
    draft_rules = _prefixed_rules(draft_stage, draft_pool, "proposal")
    if edges:
        proposal_calls, verify_call, buffers = _spec_buffers(calls, draft_stage, verify_stage)
    else:
        proposal_calls, verify_call = shared_speculative_calls(calls)
        buffers = {}
    normal = [("proposal", w) for w in proposal_calls]
    draft_options = _pool_floor_options(options, draft_pool.hardware)
    catchup = normal + [("proposal", calls.catchup)] if calls.catchup else None
    normal_options = catchup_options = draft_options
    verify_options = options
    if draft_stage.pool == verify_stage.pool:
        from noblewoods.pipeline import compose_pipeline
        from noblewoods.pool_residency import plan_pool_residence

        verify_rules = list(verify_stage.placement) + list(verify_pool.placement) or options.get("placement", ())
        normal_workload = compose_pipeline(normal)
        longest = compose_pipeline(catchup) if catchup else normal_workload
        placement = plan_pool_residence(draft_pool.hardware, {
            draft_name: (longest, draft_rules), verify_name: (verify_call, verify_rules),
        }, options)
        normal_options = placement.options(draft_name, normal_workload, draft_rules, draft_options)
        catchup_options = placement.options(draft_name, longest, draft_rules, draft_options)
        verify_options = placement.options(verify_name, verify_call, verify_rules, options)
    catchup_report = (evaluate_pipeline(draft_pool.hardware, catchup, placement=draft_rules, options=catchup_options)
                      if catchup else None)
    if draft_stage.pool == verify_stage.pool and catchup_report:
        # The shared prefix cannot move tensors after learning which branch occurred.
        normal_options["pin"] = {**normal_options["pin"], **{r.tensor: r.level for r in catchup_report.residency
                                                            if not r.is_transient}}
    draft_report = evaluate_pipeline(draft_pool.hardware, normal, placement=draft_rules, options=normal_options)
    verify_report = _stage_score(verify_stage, verify_pool, verify_call, verify_options)
    draft_row = _stage_result(draft_stage, calls.draft_calls[-1], draft_report, draft_pool, 1)
    verify_row = _stage_result(verify_stage, calls.verifier, verify_report, verify_pool, 1)
    probability = calls.catchup_probability
    branches = {}
    if acceptance < 1:
        branches["without_catchup"] = calls.no_catchup_probability, draft_report
    if catchup_report is not None:
        branches["with_catchup"] = probability, catchup_report
    draft_row.update(
        service_seconds_per_request=sum(weight * report.step_time_s for weight, report in branches.values()),
        energy_j_per_request=sum(weight * report.system_energy_j for weight, report in branches.values()),
        feasible=all(report.feasible for _, report in branches.values()),
        infeasibility_reasons=list(dict.fromkeys(
            reason for _, report in branches.values() for reason in report.infeasibility_reasons)),
        constraints=_proposal_constraints(branches, lookahead),
    )
    draft_row["constraints"].update(feasible=draft_row["feasible"],
                                    infeasibility_reasons=draft_row["infeasibility_reasons"])
    draft_row["calls_per_request"] = lookahead + probability
    draft_row["seconds_per_call"] = draft_row["service_seconds_per_request"] / draft_row["calls_per_request"]
    draft_row["energy_j_per_call"] = draft_row["energy_j_per_request"] / draft_row["calls_per_request"]
    capacity, transfer_rows = {}, []
    transfer_floors = defaultdict(dict)
    for branch, (weight, report) in branches.items():
        by_pool = defaultdict(list)
        by_pool[draft_stage.pool].append((draft_stage, report))
        by_pool[verify_stage.pool].append((verify_stage, verify_report))
        for name, items in by_pool.items():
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
        rows = _transfers(edges, links, stages, {}, {}, {}, proposal_stage=draft_name, lookahead=lookahead,
                          reports={draft_name: report, verify_name: verify_report}, pools=pools, buffers=buffers)
        for index, row in enumerate(rows):
            transfer_floors[index][branch] = row["physical_floor"]
        if not transfer_rows:
            transfer_rows = [{key: value * weight if key.endswith("_per_request") else value
                              for key, value in row.items()} for row in rows]
        else:
            for estimate, row in zip(transfer_rows, rows):
                for key, value in row.items():
                    if key.endswith("_per_request"):
                        estimate[key] += weight * value
    for index, row in enumerate(transfer_rows):
        floors = transfer_floors[index]
        if len(floors) > 1:
            least = min(floors.values(), key=lambda floor: floor["seconds"])
            row["physical_floor"] = {**least, "branches": floors,
                                     "scope": "One materialized transfer call across reachable draft branches."}
    if detail:
        detail = {"draft_round": draft_report.to_dict(), "verify": verify_report.to_dict(),
                  **({"draft_with_catchup": catchup_report.to_dict()} if catchup_report else {})}
    assumptions = COMMON_ASSUMPTIONS + (
        "Accepted run length is modeled using the stated per-position acceptance probability.",
        "The draft executes a full-batch catch-up call whenever at least one sequence accepts every proposal.",
        "Cross-pool exact sampling reserves and transfers the complete draft logits at the emitted score precision.",
        "Model-head token sampling is priced. Acceptance tests, correction-distribution kernels, KV rollback metadata, "
        "and request orchestration are outside the priced operations.",
    )
    return _finish("speculative", [draft_row, verify_row], transfer_rows, calls.committed_tokens, pools,
                   detail, assumptions, {"lookahead": lookahead, "acceptance": acceptance,
                                         "catchup_probability": probability, "tokenizer": calls.tokenizer,
                                         "shared_pool_capacity": capacity,
                                         "sequences_per_round": draft_stage.scenario.batch})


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
    active = {name: _workload(stage.source, stage.scenario) for name, stage in stages.items()}
    plans = _shared_stage_plans(stages, pools, active, options, independent_requests=True)
    for name, stage in stages.items():
        workload = active[name]
        pool = pools[stage.pool]
        report = _stage_score(stage, pool, workload, _stage_pool_options(plans, stage, pool, workload, options))
        uses = mix[name] / total
        rows.append(_stage_result(stage, workload, report, pool, uses))
        by_pool[stage.pool].append((stage, report))
        tokens += workload.tokens_per_step * uses
        if detail:
            details[name] = _stage_detail(pool, report)
    capacity = {name: _reserve_pool_capacity(pools[name], items) for name, items in by_pool.items()}
    return _finish("mixed", rows, [], tokens, pools, details, COMMON_ASSUMPTIONS,
                   {"requests": mix, "shared_pool_capacity": capacity})


def _service_latency(point, slo):
    """Report isolated service boundaries and a deterministic SLO screen."""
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
        repeated = sum(s["service_seconds_per_request"] for s in point["stages"] if s["name"] in decode_stages)
        repeated += sum(t["seconds_per_request"] for t in point["transfers"] if t["tensor"] == "activation"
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
        fresh_service = sum(prompt_stages.values()) + sum(
            t["seconds_per_call"] for t in point["transfers"] if t["from"] in prompt_stages
        )
        service_classes = [
            {"name": name, "fraction": fraction, "ttft_s": time, "tpot_s": tpot}
            for name, fraction, time in (
                ("fresh prompt", fresh_fraction, decode_step + fresh_service),
                ("cached prefix", 1 - fresh_fraction, decode_step),
            ) if fraction
        ]
        ttft = sum(cls["fraction"] * cls["ttft_s"] for cls in service_classes)
        if len(service_classes) > 1:
            ttft_basis = "mean across request classes"
    eligible = point["results"]["feasible"]
    passing_fraction = float(eligible)
    if slo is not None:
        if not isinstance(slo, dict):
            raise ValueError("schedule.slo must be a mapping")
        _keys(slo, [], ["ttft_s", "tpot_s", "attainment"])
        for label, threshold in slo.items():
            if type(threshold) not in (int, float) or not isfinite(threshold) or threshold <= 0:
                raise ValueError(f"schedule.slo.{label} must be positive")
        if "attainment" in slo and slo["attainment"] > 1:
            raise ValueError("schedule.slo.attainment must be at most one")
        for cls in service_classes:
            cls["meets_slo"] = (eligible and cls["ttft_s"] <= slo.get("ttft_s", float("inf"))
                and ("tpot_s" not in slo or cls["tpot_s"] is None or cls["tpot_s"] <= slo["tpot_s"]))
        passing_fraction = sum(cls["fraction"] for cls in service_classes if cls["meets_slo"])
        eligible &= passing_fraction > 0
        if "attainment" in slo:
            eligible &= passing_fraction >= slo["attainment"]
    for stage in point["stages"]:
        if policy == "speculative":
            first_contribution = stage["service_seconds_per_request"]
            token_contribution = first_contribution / sequence_outputs
        else:
            decoding = stage["phase"] == "decode"
            first_contribution = stage["seconds_per_call"] if decoding else stage["service_seconds_per_request"]
            token_contribution = first_contribution if decoding and tpot is not None else None
        stage["latency"] = {"ttft_contribution_s": first_contribution,
                            "tpot_contribution_s": token_contribution}
    point["latency"] = {
        "ttft_s": ttft, "tpot_s": tpot, "decode_step_s": decode_step,
        "ttft_basis": ttft_basis,
        "first_token_includes_prefill_and_handoff": bool(decode_count and has_prompt and fresh_fraction),
        "service_classes": service_classes,
        "slo_attainment": passing_fraction if slo is not None else None,
        "slo_tokens_per_s": (point["results"]["tokens_per_s"] or float()) * passing_fraction if eligible else float(),
        "slo_tokens_per_j": (point["results"]["tokens_per_j"] or float()) * passing_fraction if eligible else float(),
        "slo_eligible": eligible, "slo": slo,
        "slo_token_kind": token_kind,
        "scope": "Isolated service time, without arrival or queuing delay. Speculative TPOT amortizes a burst.",
    }
    return point


def evaluate_serving_config(data: Mapping[str, Any], root: Path, *, detail: bool = False):
    """Evaluate the named pools, model stages, physical transfers and serving schedule of one graph."""
    _keys(data, ["pools", "stages", "schedule"], ["links", "transfers", "options", "cost"])
    if not isinstance(data["schedule"], dict):
        raise ValueError("schedule must be a mapping")
    schedule = data["schedule"]
    _keys(schedule, ["policy"], ["requests", "draft", "verifier", "lookahead", "acceptance",
                                "assume_compatible_tokenizers", "slo", "simulation"])
    policy = schedule["policy"]
    if policy not in {"sequential", "pipeline", "layer_pipeline", "mixed", "speculative"}:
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
    pools = _parse_pools(data["pools"], root)
    timing_pools = {name: pool.hardware.meta["fabric"] for name, pool in pools.items()
                    if "timing" in pool.hardware.meta}
    if timing_pools and (data.get("transfers") or policy == "speculative" or "simulation" in schedule):
        raise ValueError("timing validation pools require local model calls without transfers, speculation or load simulation")
    stages = _parse_stages(data["stages"], pools, root, speculative=policy == "speculative")
    edges, paths = _compile_transfers(data.get("transfers", []), data.get("links", {}), stages, pools)
    if {stage.pool for stage in stages.values()} != set(pools):
        raise ValueError("every pool must have at least one stage")
    from noblewoods.design import _runtime_options

    options = _runtime_options(data.get("options", {}), root)
    if options["floor_boundary"] is not None:
        boundary_credit(options["floor_boundary"]).validate_hardware(*(pool.hardware for pool in pools.values()))
    if "placement" in options or "pin" in options:
        raise ValueError("put placement rules on a pool or stage")
    from noblewoods.routed_pipeline import applies as needs_pipeline_route, evaluate_routed_pipeline

    routed = [stage for stage in stages.values()
              if needs_pipeline_route(pools[stage.pool].hardware, stage.scenario)]
    profiles = None
    if "simulation" in schedule:
        from noblewoods.serving_simulation import request_profiles

        if routed or policy not in {"pipeline", "sequential"}:
            raise ValueError("request simulation needs a sequential or pipeline schedule with complete nonpartitioned pool calls")
        demand = schedule.get("requests", {})
        if not isinstance(demand, dict):
            raise ValueError("schedule.requests must be a mapping")
        if demand.get("prefill_fraction", _serving_defaults()["prefill_fraction"]) != 1:
            raise ValueError("request simulation currently models fresh prompts rather than cached-prefix mixtures")
        profiles = request_profiles(stages, demand.get("mix"), schedule["simulation"])
    if routed:
        if len(stages) != 1 or routed[0].partition or edges or policy not in {"sequential", "pipeline"}:
            raise ValueError("pipeline-parallel fabric routing supports a complete one-pool workload. "
                             "Additional graph stages need explicit routed pipeline boundaries.")
        stage = routed[0]
        pool = pools[stage.pool]
        demand = schedule.get("requests", {})
        if not isinstance(demand, dict):
            raise ValueError("schedule.requests must be a mapping")
        if set(demand) - {"decode_tokens", "prefill_fraction"}:
            raise ValueError("routed pipeline requests support decode_tokens and prefill_fraction")
        from noblewoods.design import _positive_integer

        count = _positive_integer(demand.get("decode_tokens", _serving_defaults()["decode_tokens"]),
                                  "schedule.requests.decode_tokens")
        if stage.scenario.phase == "prefill" and "decode_tokens" in demand:
            raise ValueError("decode_tokens applies to a decode stage")
        uses = count
        fraction = _prefill_fraction(demand, stages)
        if stage.scenario.phase == "prefill":
            uses = fraction
        contextual = replace(stage.scenario, seq_len=stage.scenario.seq_len + count - 1)
        report = evaluate_routed_pipeline(pool.hardware, stage.source, contextual, options,
                                          [*stage.placement, *pool.placement] or None, detail=detail)
        raw = report["results"]
        row = {"name": stage.name, "pool": stage.pool, "phase": stage.scenario.phase,
               "model": stage.source.ref, "partition": stage.partition,
               "seconds_per_call": raw["step_time_s"], "energy_j_per_call": raw["system_energy_j"],
               "calls_per_request": uses, "service_seconds_per_request": raw["step_time_s"] * uses,
               "energy_j_per_request": raw["system_energy_j"] * uses,
               "active_ranks": report["workload"]["active_ranks"],
               "installed_ranks_per_replica": pool.hardware.system.chips, "replicas": pool.replicas,
               "feasible": raw["feasible"], "constraints": report["constraints"],
               "infeasibility_reasons": report["constraints"]["infeasibility_reasons"]}
        result = _finish(policy, [row], [], raw["tokens_per_step_system"] * uses, pools,
                         ({stage.name: report} if detail else {}), tuple(report["assumptions"]),
                         {"decode_tokens_per_sequence": count if stage.scenario.phase == "decode" else None,
                          "physical_paths": report["constraints"]["path_costs"],
                          "shared_pool_capacity": {stage.pool: {
                              key: {"persistent_bytes": c["used"], "workspace_bytes":
                                    c["reserved_staging"] + c["reserved_scratch"], "capacity_bytes": c["total"]}
                              for key, c in report["constraints"]["capacity_bytes"].items()}}})
    elif policy == "speculative":
        result = _speculative(stages, pools, edges, paths, schedule, options, detail)
    elif policy == "mixed":
        result = _mixed(stages, pools, edges, schedule, options, detail)
    else:
        result, plans = _ordinary(policy, stages, pools, edges, paths, schedule, options, detail,
                                  profiles[1] if profiles else None)
    result = _service_latency(result, schedule.get("slo"))
    result["hardware"] = {"pools": {
        name: {"fabric": pool.hardware.meta["fabric"], "replicas": pool.replicas}
        for name, pool in pools.items()}}
    if timing_pools:
        from noblewoods.timing_hardware import SCOPE

        result["timing_validation"] = timing_pools
        result["results"]["metrics_scope"] = SCOPE
        result["latency"]["slo_tokens_per_j"] = None
        result["cost_proxy"] = None
        return result
    if profiles is not None:
        from noblewoods.serving_simulation import simulate_graph

        result["simulation"] = simulate_graph(stages, pools, edges, paths, options, profiles,
                                              schedule["simulation"], schedule.get("slo"), plans)
    elif isinstance(schedule.get("requests"), dict) and "mix" in schedule["requests"]:
        raise ValueError("schedule.requests.mix needs an explicit schedule.simulation")
    from noblewoods.design_cost import serving_cost_proxy

    inventory = {name: (p.hardware, p.replicas, p.package) for name, p in pools.items()}
    simulated = result.get("simulation")
    if simulated:
        best = simulated["best"]
        rate = best["slo_output_tokens_per_s"] if best else float()
        result["slo_cost_proxy"] = serving_cost_proxy(inventory, rate, options=data.get("cost"))
    result["cost_proxy"] = serving_cost_proxy(inventory, result["results"]["tokens_per_s"],
                                              options=data.get("cost"), token_kind=result["results"]["token_kind"])
    return result

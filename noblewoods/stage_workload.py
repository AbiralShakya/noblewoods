"""Select serving regions of a per-rank transformer workload."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Tuple

from noblewoods.ir import Op, Tensor, Workload
from noblewoods.mappers import EvaluationError


REGIONS = ("full", "embedding", "attention_only", "attention", "ffn", "head")
Boundary = Dict[Optional[int], Dict[str, Tensor]]


@dataclass(frozen=True)
class StageWorkload:
    """Shard workload and per-rank activation interfaces, indexed by producer application."""

    workload: Workload
    inputs: Boundary
    outputs: Boundary


def _local_dependencies(ops: Sequence[Op], selected: set[str]) -> Dict[str, Tuple[str, ...]]:
    """Connect explicit dependencies to the nearest selected predecessors."""
    frontier: Dict[str, Tuple[str, ...]] = {}
    local = {}
    previous: Tuple[str, ...] = ()
    for op in ops:
        upstream = tuple(dict.fromkeys(
            ancestor for dep in (op.deps or previous) for ancestor in frontier.get(dep, (dep,))
        ))
        if op.name in selected:
            # Unstated dependencies still use the evaluator's implicit order.
            local[op.name] = upstream if op.deps else ()
            frontier[op.name] = (op.name,)
        else:
            frontier[op.name] = upstream
        previous = (op.name,)
    return local


def partition_workload(workload: Workload, region: str, layer: Optional[int] = None) -> StageWorkload:
    """Select one region, optionally for one layer application in execution order.

    Build the source workload at the stage's own tensor/expert parallelism. The
    builder tags attention and FFN where they are emitted, so this function
    keeps their local collectives and residency without recalculating operators.
    ``attention`` includes embedding and the output head; ``attention_only`` selects
    the mixer regions so front and back can be modeled separately. For a layer
    selection, the embedding and head follow the first and last applications.
    """
    if region not in REGIONS:
        raise EvaluationError(f"unknown serving region {region!r}; choose from {', '.join(REGIONS)}")
    retained = workload.retained_activations()
    if region == "full" and layer is None:
        return StageWorkload(workload, {}, {})
    if workload.phase not in ("decode", "prefill"):
        raise EvaluationError("serving regions are defined for decode and prefill workloads")
    tags = workload.meta.get("serving_ops") or {}
    if not tags or any(op.name not in tags for op in workload.ops):
        raise EvaluationError("serving regions require a transformer workload with builder region metadata")
    layers = {tag["application"] for tag in tags.values() if tag["application"] is not None}
    if layer is not None and (type(layer) is not int or layer not in layers):
        raise EvaluationError(f"serving application {layer!r} is unavailable; choose from {sorted(layers)}")
    regions = ({"embedding", "attention", "ffn", "head"} if region == "full" else
               {"embedding", "attention", "head"} if region == "attention" else
               {"attention"} if region == "attention_only" else {region})

    def wanted(tag):
        part, app = tag["region"], tag["application"]
        if part not in regions or layer is None:
            return part in regions
        if part == "embedding":
            return layer == min(layers)
        if part == "head":
            return layer == max(layers)
        return layer == app

    selected = {name for name, tag in tags.items() if wanted(tag)}
    if not selected:
        raise EvaluationError(f"serving region {region!r} contains no operations")
    inputs: Boundary = {}
    outputs: Boundary = {}
    writers = {}
    boundary_names = set()

    def add_transfer(interface, tensor, source, size):
        app = tags[source]["application"]
        values = interface.setdefault(app, {})
        # Reused residual buffers share a name across layers. Distinguish the
        # producer when more than one write is sent from the same application.
        key = f"{tensor.name}@{source}"
        extent = max(size, values[key].bytes) if key in values else size
        values[key] = replace(tensor, bytes=extent, transient=False, scratch=False)
        boundary_names.add(tensor.name)

    for op in workload.ops:
        for access in op.accesses:
            writer = writers.get(access.tensor.name)
            if writer is None or access.tensor.cls != "activation" or not access.read_bytes:
                continue
            if (writer in selected) != (op.name in selected):
                destination = outputs if writer in selected else inputs
                add_transfer(destination, access.tensor, writer, access.read_bytes)
        # Each read observes the last completed write, including in-place residual updates.
        for access in op.accesses:
            if access.write_bytes:
                writers[access.tensor.name] = op.name

    deps = _local_dependencies(workload.ops, selected)
    ops = [
        replace(op, deps=deps[op.name],
                accesses=tuple(replace(a, tensor=replace(a.tensor, transient=False, scratch=False))
                               if a.tensor.name in boundary_names and (a.tensor.transient or a.tensor.scratch) else a
                               for a in op.accesses))
        for op in workload.ops if op.name in selected
    ]
    tensors = {access.tensor.name for op in ops for access in op.accesses}
    meta = dict(workload.meta)
    if retained:
        meta["retained_activations"] = sorted(retained.intersection(tensors))
    for field in ("weights", "expert_banks"):
        if field in meta:
            meta[field] = {name: info for name, info in meta[field].items() if name in tensors}
    for field in ("collectives", "serving_ops"):
        if field in meta:
            meta[field] = {name: info for name, info in meta[field].items() if name in selected}
    for field in ("moe_gemms", "unique_experts"):
        if field in meta:
            meta[field] = {name: info for name, info in meta[field].items()
                           if any(op.startswith(name + ".") and tags[op]["region"] == "ffn" for op in selected)}
    meta["serving_partition"] = {"region": region, "application": layer, "attached_roles": sorted(regions)}
    stage = replace(workload, name=f"{workload.name}:{region}", ops=ops, meta=meta)
    return StageWorkload(stage, inputs, outputs)

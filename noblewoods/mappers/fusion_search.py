"""Select independently legal producer/consumer joins at the design boundary."""

from collections import Counter, defaultdict
from dataclasses import replace

from noblewoods.mappers.base import CapacityError
from noblewoods.mappers.norm_projection import bind_norm_projection
from noblewoods.mappers.program_search import program_key, select_program
from noblewoods.mapping_control import MappingControlError


def _pointwise_value(ops, tensor):
    left, right = ops
    if (any(op.vector_schedule != "pointwise" for op in ops) or left.compute_fmt != right.compute_fmt
        or (left.m, left.n, left.count) != (right.m, right.n, right.count)):
        return None
    for op, direction in ((left, "write"), (right, "read")):
        matching = [binding for binding in op.vector_accesses if op.accesses[binding.index].tensor == tensor]
        if len(matching) != 1:
            return None
        binding, = matching
        if (binding.direction != direction or binding.projection != "mn" or binding.offset_bytes
            or binding.group_indices is not None or binding.wrap_bytes is not None
            or getattr(op.accesses[binding.index], f"{direction}_bytes") != tensor.bytes):
            return None
    return tensor


def _edges(workload):
    """Find private producer/consumer values and the schedule's dependencies."""
    uses = defaultdict(set)
    deps = {}
    prior = None
    for op in workload.ops:
        deps[op.name] = set(op.deps or ((prior,) if prior is not None else ()))
        for access in op.accesses:
            uses[access.tensor.name].add(op.name)
        prior = op.name
    return uses, deps


def _choices(hw, workload, options):
    patterns = {"norm_projection", "pointwise_chain"} & set(hw.fusion.patterns or ())
    if (not patterns or options.get("stack") is not None
        or workload.expert_program or hw.meta.get("fabric", {}).get("wafer_stitch")):
        return ()
    uses, _ = _edges(workload)
    retained = workload.retained_activations()
    groups = Counter(op.fusion_group for op in workload.ops if op.fusion_group)
    names = {op.name: op for op in workload.ops}
    positions = {op.name: i for i, op in enumerate(workload.ops)}
    pins = options.get("pin") or {}
    placed = ()
    if options.get("placement"):
        from noblewoods.placement import PlacementRule
        placed = tuple(PlacementRule.from_dict(rule) for rule in options["placement"])
    out = []
    for norm in workload.ops:
        if norm.vector_schedule not in ("rms", "pointwise"):
            continue
        kind = "norm_projection" if norm.vector_schedule == "rms" else "pointwise_chain"
        if kind not in patterns:
            continue
        for output in norm.accesses:
            if not output.write_bytes:
                continue
            other = uses[output.tensor.name] - {norm.name}
            if len(other) != 1:
                continue
            mat = names[next(iter(other))]
            members = (norm, mat)
            value = (bind_norm_projection(members) if kind == "norm_projection" else
                     _pointwise_value(members, output.tensor))
            if (value is None or value.cls != "activation" or value.name in retained or value.name in pins
                or any(rule.matches(value, norm.layer) for rule in placed)
                or mat.phase != norm.phase or positions[norm.name] >= positions[mat.name]
                or any(groups[op.fusion_group] > 1 for op in members)):
                continue
            group = f"{norm.name}/{mat.name}"
            if group not in groups:
                out.append((group, norm.name, mat.name, value.name, kind))
    return tuple(out)


def _join(workload, choice):
    _, producer, consumer, value, kind = choice
    positions = {op.name: i for i, op in enumerate(workload.ops)}
    first, last = positions[producer], positions[consumer]
    left, right = workload.ops[first], workload.ops[last]
    _, deps = _edges(workload)
    left_members, right_members = (left,), (right,)
    if kind == "pointwise_chain":
        if left.fusion_kind == kind:
            left_members = tuple(op for op in workload.ops if op.fusion_group == left.fusion_group)
            first -= len(left_members) - 1
            if first < 0 or tuple(workload.ops[first:first + len(left_members)]) != left_members:
                return None
        if right.fusion_kind == kind:
            right_members = tuple(op for op in workload.ops if op.fusion_group == right.fusion_group)
            if tuple(workload.ops[last:last + len(right_members)]) != right_members:
                return None
    if any(op.fusion_kind in ("norm_projection", "pointwise_chain") and op.fusion_kind != kind
           for op in (left, right)):
        return None
    if kind != "pointwise_chain" and any(op.fusion_kind == kind for op in (left, right)):
        return None
    if set(op.name for op in left_members) & set(op.name for op in right_members):
        return None
    members = (*left_members, *right_members)
    group = "/".join(op.name for op in members)
    between = workload.ops[first + len(left_members):last]
    between_groups = {op.fusion_group for op in between if op.fusion_group}
    if between_groups:
        names = {op.name for op in between}
        if any(op.fusion_group in between_groups and op.name not in names for op in workload.ops):
            return None
    # Move the complete producer group just before the consumer. An
    # intervening kernel keeps its place only if it is independent of all
    # moved values and none of the moved kernels controls its readiness.
    moving = {op.name for op in left_members}
    accesses = [access for op in left_members for access in op.accesses]
    left_reads = {a.tensor.name for a in accesses if a.read_bytes or a.operand_bytes}
    left_writes = {a.tensor.name for a in accesses if a.write_bytes}
    for op in between:
        if (moving & deps[op.name] or op.kind == "collective"
            or any((a.write_bytes and a.tensor.name in left_reads) or a.tensor.name in left_writes
                   for a in op.accesses)):
            return None

    def grouped(op):
        return replace(op, fusion_group=group, fusion_kind=kind, accesses=tuple(
            replace(access, tensor=replace(access.tensor, transient=True)) if access.tensor.name == value else access
            for access in op.accesses
        ))

    ops = workload.ops[:first] + between + [grouped(op) for op in members] + workload.ops[last + len(right_members):]
    if between:
        ops = [replace(op, deps=tuple(sorted(deps[op.name]))) for op in ops]
        # Empty deps mean implicit predecessor in the evaluator. The only
        # eligible movable root is first in the original call; join its
        # originally independent work only if its predecessor stays absent.
        if any(not deps[op.name] for op in ops[1:]):
            return None
    return replace(workload, ops=ops), group, tuple(op.name for op in members)


def materializable_epilogue(ops):
    """A declined join can still execute its explicitly materialized dependence chain."""
    from noblewoods.mappers.accelforge import _bound_operands

    matrix, *elements = ops
    if (not elements or matrix.kind != "matmul" or matrix.fusion_kind != "gemm_epilogue"
        or _bound_operands(matrix) is None):
        return False
    available = {access.tensor.name for access in matrix.accesses if access.write_bytes}
    for op in elements:
        if (op.kind != "vector" or op.phase != matrix.phase or op.projection_operand is not None
            or not any(a.read_bytes and a.tensor.name in available for a in op.accesses)):
            return False
        outputs = {access.tensor.name for access in op.accesses if access.write_bytes}
        if not outputs:
            return False
        available.update(outputs)
    return True


def evaluate_fusion(evaluate, hw, workload, options):
    choices = _choices(hw, workload, options)
    if not choices:
        return evaluate(hw, workload, **options)
    def timing(result):
        return result.feasible is not True, result.step_time_s

    def evidence(result):
        return {
            "feasible": result.feasible, "step_s": result.step_time_s, "step_j": result.system_energy_j,
            "occupancy_by_tier": {
                level.name: {"resident_bytes": level.used_bytes, "staging_bytes": level.reserved_staging_bytes,
                             "workspace_bytes": level.reserved_scratch_bytes}
                for level in result.levels
            },
        }

    def compare(probe_options):
        current = evaluate(hw, workload, **probe_options())
        selected = workload
        decisions = {}
        for edge in choices:
            kind = edge[-1]
            trial = _join(selected, edge)
            if trial is None:
                continue
            candidate, group, members = trial
            try:
                report = evaluate(hw, candidate, **probe_options())
            except (CapacityError, MappingControlError):
                continue
            native = next((op for op in report.ops if op.name == group and (
                group in op.tile_plans or kind == "pointwise_chain" and len(op.units) == 1
                and set(op.vector_search_members) == set(members)
            )), None)
            if native is None:
                continue
            earlier, candidate_timing = timing(current), timing(report)
            both_priced = current.system_energy_j is not None and report.system_energy_j is not None
            faster = candidate_timing < earlier
            saves_energy = candidate_timing == earlier and both_priced and report.system_energy_j < current.system_energy_j
            joined = faster or saves_energy
            if joined:
                for prior in tuple(decisions):
                    if decisions[prior]["fusion"] == "joined" and set(decisions[prior]["members"]) < set(members):
                        del decisions[prior]
            decisions[group] = {"decision": "searched", "units": native.units, "members": members,
                                "fusion": "joined" if joined else "materialized",
                                "materialized_step_s": current.step_time_s, "joined_step_s": report.step_time_s,
                                "materialized": evidence(current), "joined": evidence(report)}
            if joined:
                current, selected = report, candidate
        return selected, decisions, current

    key = program_key("dependency edge joins", hw, workload)
    selected, decisions = select_program(key, options, compare, lambda chosen: evaluate(hw, chosen, **options))
    if decisions:
        selected.provenance.setdefault("mapping_decisions", {}).update(decisions)
    return selected

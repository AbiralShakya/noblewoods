"""A whole-row RMS producer followed by a colocated dense projection."""

from dataclasses import replace
from math import ceil

from noblewoods.mappers.accelforge import _bound_operands, _local_sram
from noblewoods.mappers.base import (
    BufferLifetime, CapacityError, GroupMapping, MappingResult, Panel, VECTOR_KINDS, class_value,
)
from noblewoods.mappers.timeloop import may_hold


def bind_norm_projection(ops):
    if len(ops) != 2 or ops[0].vector_schedule != "rms" or ops[1].kind != "matmul":
        return None
    norm, mat = ops
    operands = _bound_operands(mat)
    if operands is None or (norm.count, norm.m, norm.n) != (mat.count, mat.m, mat.k):
        return None
    binding, names = operands
    normalized = [a for a in norm.accesses if a.write_bytes]
    if (len(normalized) != 1 or normalized[0].tensor.name != names["A"]
        or normalized[0].write_bytes != normalized[0].tensor.bytes
        or normalized[0].write_bytes != binding.roles["A"][0][1]
        or normalized[0].tensor.fmt != mat.compute_fmt
        or any(a.read_bytes and a.tensor == normalized[0].tensor for a in norm.accesses)):
        return None
    return normalized[0].tensor


def colocated(ops, units):
    vector, matrix = units
    norm, contraction = ops
    return (matrix.kind == "systolic" and matrix.count == vector.count == 1 and vector.kind in VECTOR_KINDS
            and all(class_value(vector.vector_rates, key, norm.compute_fmt) for key in norm.vector_ops)
            and contraction.compute_fmt in matrix.macs_per_pe_per_cycle)


def candidates(mapper, ops, units, hw, homes, local, budgets, constraints=None):
    vector, matrix = units
    norm_pin, matrix_pin = constraints if constraints is not None else (None, None)
    norm, mat = ops
    value = bind_norm_projection(ops)
    if not _local_sram(hw, local) or not may_hold(local, "A") or not may_hold(local, "Z"):
        return (), "RMS-to-projection fusion needs one compute-local SRAM for full rows and accumulators"
    if homes[value.name] != local:
        return (), "the normalized value must live in the colocated workspace"
    budget = budgets[local.name]
    reserved = ceil(value.bytes / budget.granule_bytes) * budget.granule_bytes
    if reserved >= budget.bytes_per_bank:
        return (), f"{local.name} cannot retain the {reserved:g} B normalized panel and row state"
    remaining = {**budgets, local.name: replace(budget, bytes_per_bank=budget.bytes_per_bank - reserved)}
    rms, reason = mapper.vector_candidates(norm, [(vector, norm)], hw, homes, {local.name: remaining[local.name]},
                                           norm_pin)
    if not rms:
        return (), reason
    # Keeping complete normalized rows live enables the projection to reuse
    # them across column folds. The inverse RMS state expires before the MACs.
    rms = min(rms, key=lambda item: (sum(item.cycles_by_unit.values()),
                                    sum(t.bytes for tensors in item.accesses.values() for t in tensors.values())))
    try:
        matrix_plans, reason = mapper.plan_candidates(mat, matrix, hw, homes, remaining, matrix_pin)
    except CapacityError as exc:
        return (), str(exc)
    if not matrix_plans:
        return (), reason
    joined = []
    for result in matrix_plans:
        matrix_plan = result.plan
        names = dict(matrix_plan.operands)
        roles = {}
        normalized_role = next(role for role, name in names.items() if name == value.name)
        for tier, tensors in rms.accesses.items():
            for name, traffic in tensors.items():
                role = normalized_role if name == value.name else f"R{len(names)}"
                names[role] = name
                roles.setdefault(tier, {})[role] = traffic
        entries = tuple(role for tensors in roles.values() for role, traffic in tensors.items() if traffic.read_bytes)
        start = Panel(norm.m, norm.n, 1, 0, 0, roles, boundary_by_member={0: roles}, entry_roles=entries)
        finish = tuple(replace(panel, boundary_by_member={1: panel.boundary_by_member[0]})
                       for panel in matrix_plan.panels)
        by_level = dict(matrix_plan.reserved_bytes)
        by_level[local.name] = reserved + max(by_level.get(local.name, 0), rms.reserved_bytes[local.name])
        plan = replace(matrix_plan, operands=names, native_actions=rms.actions + matrix_plan.native_actions,
                       lifetimes=(BufferLifetime(local.name, normalized_role, reserved, "RMS through final MAC fold"),
                                  BufferLifetime(local.name, "RMS", rms.reserved_bytes[local.name], "RMS row state"),
                                  *matrix_plan.lifetimes), reserved_bytes=by_level,
                       panels=(start, *finish), panel_phases=((start,), finish))
        member = MappingResult(0, 0, accesses=rms.accesses, compute_cycles=rms.cycles_by_unit[vector.name],
                               phase_vector_ops=(norm.vector_ops, {}), model="AccelForge whole-row RMS producer",
                               storage_casts={action.action: action.count for action in rms.actions
                                              if action.stage == "storage cast"},
                               bank_schedule=rms.bank_schedules.get(vector.name, ()))
        schedules = ()
        if constraints is not None:
            schedules = (
                {"tile": rms.tile, "loop_order": rms.loop_order},
                {"tile": plan.tile, "loop_order": plan.loop_order, "dataflow": plan.dataflow,
                 **({"array": f"array/{plan.array_slot}"} if plan.array_slot is not None else {})},
            )
        group = GroupMapping(plan, (member, replace(result, plan=None)), member_schedules=schedules)
        joined.append(group)
    return joined, None

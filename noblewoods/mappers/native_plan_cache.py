"""Cache native joined mapping problems independently of workload names."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import fields, replace

from noblewoods.ir import Op


# The native compiler receives the ordered members, not their schedule edges
# or display names. Tensor identities are represented by their use order.
_OPERATION_FIELDS = tuple(field.name for field in fields(Op)
                          if field.name not in {"name", "layer", "fusion_group", "deps", "accesses", "vector_ops"})
_MAX_PLANS = 128


def _key(ops, units, homes, local, budgets, kind):
    aliases = {}
    members = []
    for op in ops:
        operands = tuple(
            (aliases.setdefault(access.tensor.name, len(aliases)), access.tensor.cls, access.tensor.bytes,
             access.tensor.fmt, access.tensor.transient, access.tensor.shared_across_batch,
             access.read_bytes, access.write_bytes, access.operand_bytes, homes[access.tensor.name].name)
            for access in op.accesses
        )
        reduction = op.softmax_reduction
        if reduction is not None and reduction.key_ranges:
            reduction = replace(reduction, key_ranges=tuple(
                (str(aliases[name]), lo, hi) for name, lo, hi in reduction.key_ranges))
        members.append((tuple(reduction if name == "softmax_reduction" else getattr(op, name)
                              for name in _OPERATION_FIELDS), tuple(op.vector_ops.items()), operands))
    problem = kind, tuple(members), tuple(unit.name for unit in units), local.name, tuple(budgets.items())
    return problem, tuple(aliases)


def _attention_action_key(action):
    # Match the ordered action ledger assembled by both attention builders.
    return action.stage, action.component, action.storage, action.operand or "", action.action, action.unit


def _rebind(groups, old_ops, old_tensors, op_names, tensors, homes, kind):
    """Recreate the original compiler's bound names for the current group."""
    if old_ops == op_names and old_tensors == tensors:
        return deepcopy(groups)

    stages = dict(zip(old_ops, op_names))
    rebound = []
    for group in deepcopy(groups):
        names = dict(zip(old_tensors, tensors))
        used = set(homes)
        plan = group.plan
        for role, owner in group.generated_operands:
            name = f"{op_names[owner]}.{role}"
            while name in used:
                name += "."
            names[plan.operands[role]] = name
            used.add(name)
        native = tuple(replace(action, stage=stages.get(action.stage, action.stage))
                       for action in plan.native_actions)
        if kind == "attention":
            native = tuple(sorted(native, key=_attention_action_key))
        plan = replace(plan, operands={role: names[name] for role, name in plan.operands.items()},
                       native_actions=native,
                       derived_actions=tuple(replace(action, stage=stages.get(action.stage, action.stage))
                                             for action in plan.derived_actions))
        members = tuple(replace(member, accesses={
            level: {names[name]: traffic for name, traffic in by_tensor.items()}
            for level, by_tensor in member.accesses.items()
        }) for member in group.members)
        stream = group.cache_stream
        if stream:
            from noblewoods.cache_stream import rename_program

            stream = rename_program(stream, names)
        rebound.append(replace(group, plan=plan, members=members, cache_stream=stream))
    return tuple(rebound)


class NativePlanCache:
    """A bounded set of successful built-in plans for one design invocation."""

    def __init__(self):
        self._plans = OrderedDict()
        self._hardware = {}

    def candidates(self, mapper, ops, units, hw, homes, local, budgets, kind):
        hardware = id(hw)
        self._hardware[hardware] = hw
        problem, tensors = _key(ops, units, homes, local, budgets, kind)
        # Mapper options that change the candidate set are part of the problem.
        key = hardware, getattr(mapper, "attention_split", None), problem
        op_names = tuple(op.name for op in ops)
        hit = self._plans.get(key)
        if hit is not None:
            self._plans.move_to_end(key)
            old_ops, old_tensors, groups = hit
            try:
                return _rebind(groups, old_ops, old_tensors, op_names, tensors, homes, kind), None
            except KeyError:
                # A planner must describe every synthetic operand before its
                # bound result can be reused under different names.
                del self._plans[key]

        groups, reason = mapper.group_candidates(ops, units, hw, homes, local, budgets, kind)
        # A refusal can mention actual operations and required buffers. Run it
        # in the caller's context rather than caching an old diagnostic.
        if groups and reason is None:
            self._plans[key] = op_names, tensors, deepcopy(groups)
            if len(self._plans) > _MAX_PLANS:
                self._plans.popitem(last=False)
        return groups, reason


_NATIVE_PLANS = ContextVar("native_plans", default=None)


def native_plans():
    cache = _NATIVE_PLANS.get()
    return cache if cache is not None else NativePlanCache()


@contextmanager
def native_plan_scope():
    """Share native plans across the stages of one composed design."""
    if _NATIVE_PLANS.get() is not None:
        yield
        return
    token = _NATIVE_PLANS.set(NativePlanCache())
    try:
        yield
    finally:
        _NATIVE_PLANS.reset(token)

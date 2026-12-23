"""Cache native joined mapping problems independently of workload names."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import fields, replace

from vlsr.ir import Op
from vlsr.marginal_trace import exact_key
from vlsr.mappers.base import EvaluationError, level_capacity


# The native compiler receives the ordered members. Schedule edges, display
# names and software stack lookup qualifiers are used outside compilation.
# Tensor identities are represented by their use order.
_OPERATION_FIELDS = tuple(field.name for field in fields(Op)
                          if field.name not in {"name", "layer", "fusion_group", "deps", "accesses", "vector_ops",
                                                "vector_implementation", "vector_conversions", "vector_extra_accesses",
                                                "stack_kind", "stack_roles", "stack_group_roles"})
_MAX_PLANS = 128


def _key(ops, units, homes, local, budgets, kind):
    aliases = {}
    members = []
    for op in ops:
        operands = tuple(
            (aliases.setdefault(access.tensor.name, len(aliases)), access.tensor.cls, access.tensor.bytes,
             access.tensor.fmt, access.tensor.transient, access.tensor.shared_across_batch,
             access.tensor.address_index, access.read_bytes, access.write_bytes, access.operand_bytes,
             homes[access.tensor.name].name)
            for access in op.accesses
        )
        reduction = op.softmax_reduction
        if reduction is not None and reduction.key_ranges:
            reduction = replace(reduction, key_ranges=tuple(
                (str(aliases[name]), lo, hi) for name, lo, hi in reduction.key_ranges))
        implementations = tuple((kind, tuple(counts.items())) for kind, counts in op.vector_implementation.items())
        members.append((tuple(reduction if name == "softmax_reduction" else getattr(op, name)
                              for name in _OPERATION_FIELDS), tuple(op.vector_ops.items()), implementations,
                        tuple(op.vector_conversions), operands))
    problem = kind, tuple(members), tuple(unit.name for unit in units), local.name, tuple(budgets.items())
    return problem, tuple(aliases)


def _attention_action_key(action):
    # Match the ordered action ledger assembled by both attention builders.
    return action.stage, action.component, action.storage, action.operand or "", action.action, action.unit


def _multi_query_attention_hardware(ops, units, hw, homes, local):
    """Identify unpriced multi-query plans across thermal repricing."""
    if len(ops) < 3:
        return None
    qk, sm, pv = ops[-3:]
    if not sm.softmax_reduction or qk.m <= sm.softmax_reduction.query_heads_per_kv:
        return None
    installed = {level.name: level for level in hw.memory}
    if (len(installed) != len(hw.memory) or installed.get(local.name) is not local
            or any(installed.get(home.name) is not home for home in homes.values())):
        return None

    from vlsr.mappers.accelforge import _local_sram

    # Multi-query attention cannot use the split-KV exchange path. Its
    # compiler sees tier ordering and capacity, scratch permissions, array
    # folds, precision-dependent widths and vector conversion availability.
    matrix = units[-3]
    formats = (qk.compute_fmt, pv.compute_fmt)
    try:
        return exact_key((
            tuple((level.name, level.kind, level_capacity(hw, level)) for level in hw.memory),
            _local_sram(hw, local), local.holds, bool(hw.meta.get("fabric", {}).get("wafer_stitch")),
            any(unit.vector_instructions for unit in hw.compute), matrix.count, matrix.shape,
            matrix.fold_pipelining, matrix.weight_load_rows_per_cycle, matrix.array_edge_basis,
            tuple((matrix.macs_per_pe_per_cycle.get(fmt), matrix.accumulator_fmt.get(fmt),
                   matrix.physical_columns(fmt), matrix.systolic_fill_cycles_by_format.get(fmt))
                  for fmt in formats),
            matrix.pipeline_fill_drain_cycles,
            *((matrix.weight_arrival, tuple(sorted(matrix.wave_row_cycles_by_format.items())), matrix.fold_drain_basis)
              if matrix.weight_arrival or matrix.fold_drain_basis else ()),
        ))
    except (EvaluationError, IndexError, TypeError):
        # Let the actual builder handle unsupported geometry and input types.
        return None


def _rebind(groups, old_ops, old_tensors, op_names, tensors, homes, kind, *, share_panels=False):
    """Recreate the original compiler's bound names for the current group."""
    # The built-in attention comparison reads the role-based panel ledgers.
    # Its eventual selection is detached before it becomes a reported plan.
    memo = {id(panels): panels for group in groups
            for panels in (group.plan.panels, group.plan.panel_phases)} if share_panels else {}
    groups = deepcopy(groups, memo)
    if old_ops == op_names and old_tensors == tensors:
        return groups

    stages = dict(zip(old_ops, op_names))
    rebound = []
    for group in groups:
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
            if plan.attention_schedule.algorithm == "split_kv":
                # The producer ledger is ordered by stage and the coordinator
                # ledger is appended in scan order. Recompile if renaming
                # would change the producer order.
                if sorted(op_names) != [stages[name] for name in sorted(old_ops)]:
                    raise KeyError("split attention producer stage order")
            else:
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
            from vlsr.cache_stream import rename_program

            stream = rename_program(stream, names)
        rebound.append(replace(group, plan=plan, members=members, cache_stream=stream))
    return tuple(rebound)


class NativePlanCache:
    """A bounded set of successful built-in plans for one design invocation."""

    def __init__(self):
        self._plans = OrderedDict()
        self._hardware = {}
        self.problem = None

    def candidates(self, mapper, ops, units, hw, homes, local, budgets, kind, *, share_panels=False, picks=None):
        """Every plan of a kernel and the reason there is none. ``picks`` maps a problem to the place of the plan its first kernel took: a later layer's kernel is
        the same problem under other names and gets that plan alone. ``self.problem`` is the last problem asked about."""
        hardware = _multi_query_attention_hardware(ops, units, hw, homes, local) if kind == "attention" else None
        if hardware is None:
            hardware = id(hw)
            self._hardware[hardware] = hw
        problem, tensors = _key(ops, units, homes, local, budgets, kind)
        # Mapper options that change the candidate set are part of the problem.
        key = hardware, getattr(mapper, "attention_split", None), problem
        op_names = tuple(op.name for op in ops)
        self.problem = key
        hit = self._plans.get(key)
        if hit is not None:
            self._plans.move_to_end(key)
            old_ops, old_tensors, groups = hit
            if picks and key in picks:
                groups = (groups[picks[key]],)
            try:
                return _rebind(groups, old_ops, old_tensors, op_names, tensors, homes, kind,
                               share_panels=share_panels), None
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

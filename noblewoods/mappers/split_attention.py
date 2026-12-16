"""Parallel KV partitions and a routed log-sum-exp merge."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import math

from noblewoods.ir import FORMAT_BITS
from noblewoods.mappers.accelforge import (
    _NativeMappingRejected, _UNPRICED_ACTION, _UNPRICED_COMPONENT, _loop, _memory, _native_mapping_workers, _store,
)
from noblewoods.mappers.attention import PARTIAL_ATTENTION
from noblewoods.mappers.base import BufferLifetime, CapacityError, EvaluationError, GroupMapping, NativeAction, Panel, level_capacity
from noblewoods.mappers.online_attention import _add_native_traffic, build_online_attention
from noblewoods.mappers.projections import _exchange_tiers


MERGE_SCANS = (("PartialMax",), PARTIAL_ATTENTION)
COPY_STAGES = ("StageMax", "StageSum", "StageOutput")


@lru_cache
def _merge_tile(shards, heads, record_heads, width, work_bits, out_bits, workspace, mailbox, output):
    """Stage one shard record and accumulate its contribution in native Scratch."""
    from accelforge.frontend import arch, mapping
    from accelforge.frontend.spec import Spec
    from accelforge.frontend.workload import Workload
    from accelforge.model.main import InvalidMappingError

    projection = {
        "PartialMax": "sh", "PartialSum": "sh", "PartialOutput": "shv",
        "LocalMax": "sh", "LocalSum": "sh", "LocalOutput": "shv", "Scale": "sh",
        "Maximum": "h", "Denominator": "h", "Numerator": "hv", "O": "hv",
    }
    widths = {role: out_bits if role == "O" else work_bits for role in projection}
    einsums = []

    def stage(name, inputs, out):
        names = (*inputs, out)
        einsums.append(dict(name=name, tensor_accesses=[
            dict(name=role, projection=list(projection[role]), output=role == out) for role in names
        ]))
        ranks = dict.fromkeys("".join(projection[role] for role in names))
        return mapping.Nested(nodes=[*(_loop(rank, 1) for rank in ranks),
                                     mapping.Compute(einsum=name, component="Vector")])

    maximum = stage("ShardMaximum", ("PartialMax",), "Maximum")
    merge = mapping.Nested(nodes=[
        _loop("s", 1), _loop("h", record_heads), _store("Scratch", ("LocalMax", "LocalSum", "LocalOutput", "Scale")),
        mapping.Sequential(nodes=[
            stage("StageMax", ("PartialMax",), "LocalMax"),
            stage("StageSum", ("PartialSum",), "LocalSum"),
            stage("StageOutput", ("PartialOutput",), "LocalOutput"),
            stage("ShardScale", ("LocalMax", "Maximum"), "Scale"),
            stage("ReduceDenominator", ("LocalSum", "Scale"), "Denominator"),
            stage("ReduceOutput", ("LocalOutput", "Scale"), "Numerator"),
        ]),
    ])
    finish = stage("NormalizeOutput", ("Numerator", "Denominator"), "O")
    spec = Spec(
        arch=arch.Arch(nodes=[
            _memory("Mailbox", mailbox * 8), _memory("Output", output * 8), _memory("Scratch", workspace * 8),
            arch.Compute(name="Vector", actions=[dict(name="compute", **_UNPRICED_ACTION)], **_UNPRICED_COMPONENT),
        ]),
        mapping=mapping.Mapping(nodes=[
            _store("Mailbox", PARTIAL_ATTENTION), _store("Output", ("O",)),
            _store("Scratch", ("Maximum", "Denominator", "Numerator")),
            mapping.Sequential(nodes=[maximum, merge, finish]),
        ]),
        workload=Workload(bits_per_value=widths, einsums=einsums, iteration_space_shape={
            rank: f"0 <= {rank} < {extent}" for rank, extent in {"s": shards, "h": heads, "v": width}.items()
        }),
    )
    spec.config.component_models = []
    spec.config.use_installed_component_models = False
    with _native_mapping_workers():
        try:
            result = spec.evaluate_mapping()
        except InvalidMappingError as error:
            raise _NativeMappingRejected(f"AccelForge rejected the split-KV merge: {error}") from error
    if any(amount > 1 for amount in result.resource_usage().values()):
        raise CapacityError("split-KV merge exceeds its native storage capacity")
    return result.actions(per_einsum=True, per_tensor=True)


def _rounded(bits, granule_bytes):
    return math.ceil(bits / (8 * granule_bytes)) * granule_bytes


def _merge_lifetimes(local, budget, heads, record_heads, width, work_bits):
    counts = {"Maximum": heads, "Denominator": heads, "Numerator": heads * width,
              "LocalMax": record_heads, "LocalSum": record_heads,
              "LocalOutput": record_heads * width, "Scale": record_heads}
    return tuple(BufferLifetime(local.name, name, _rounded(elements * work_bits, budget.granule_bytes),
                                "coordinator reduction and current shard")
                 for name, elements in counts.items())


def _mailbox_writes(producer, exchange, exchange_budget, record, owner):
    plan, members = producer.plan, producer.members
    owner_index = len(members) - 2
    transaction = math.ceil(exchange.access_granularity_bytes or 1)
    wires = {role: _rounded(bits, transaction) for role, bits in record.items()}
    alignment = math.lcm(exchange_budget.granule_bytes, transaction)
    reserved = sum(_rounded(bits, alignment) for bits in record.values())
    padding = []
    for panel in plan.panels:
        for role, bits in record.items():
            useful = bits / 8
            part = panel.operand_traffic_by_level[exchange.name][role]
            if part.write_bytes != useful:
                raise EvaluationError(f"{owner}: incomplete {role} from split-KV producer")
            extra = wires[role] - useful
            if extra:
                part.write_bytes += extra
                panel.boundary_by_member[owner_index][exchange.name][role].write_bytes += extra
                total = extra * panel.repetitions
                members[owner_index].accesses[exchange.name][plan.operands[role]].write_bytes += total
                padding.append(NativeAction(exchange.name, "workspace", role, "write", total * 8, "bits", owner))
    return wires, reserved, padding


def build_split_attention(ops, unit, hw, homes, local, budgets, head_tile, key_tile, exchange):
    producer, reason = build_online_attention(ops, unit, hw, homes, local, budgets[local.name],
                                              head_tile, key_tile, exchange=exchange)
    if producer is None:
        return None, reason
    plan, members = producer.plan, list(producer.members)
    softmax, pv = ops[-2:]
    shards = len(plan.panels)
    if shards < 2:
        return None, "split-KV attention requires multiple nonempty key partitions"
    heads = plan.attention_schedule.heads
    work_fmt = softmax.softmax_reduction.working_fmt or softmax.compute_fmt
    out_fmt = next(a.tensor.fmt for a in pv.accesses if a.write_bytes)
    work_bits, out_bits = int(FORMAT_BITS[work_fmt]), int(FORMAT_BITS[out_fmt])
    out_home = homes[plan.operands["O"]]
    budget, exchange_budget = budgets[local.name], budgets[exchange.name]
    state = _merge_lifetimes(local, budget, heads, head_tile, pv.n, work_bits)
    merge_bytes = sum(buffer.bytes_per_bank for buffer in state)
    if merge_bytes > budget.bytes_per_bank:
        raise CapacityError(f"{softmax.name}: split-KV merge needs {merge_bytes:g} B per bank; "
                            f"{budget.bytes_per_bank:g} B free in {local.name}")

    record = dict(zip(PARTIAL_ATTENTION, (head_tile * work_bits, head_tile * work_bits,
                                          head_tile * pv.n * work_bits)))
    wires, slot_bytes, padding = _mailbox_writes(producer, exchange, exchange_budget, record, softmax.name)
    slots = sum(panel.repetitions for panel in plan.panels)
    mailbox_bytes = slots * slot_bytes
    available = exchange_budget.bytes_per_bank * exchange_budget.bank_slots
    if mailbox_bytes > available:
        raise CapacityError(f"{softmax.name}: split-KV mailbox needs {mailbox_bytes:g} B; {available:g} B free")
    stitch = hw.meta.get("fabric", {}).get("wafer_stitch")
    if stitch:
        peak = math.ceil(slots / stitch["regions"]) * slot_bytes
        if peak > available // stitch["regions"]:
            raise CapacityError(f"{softmax.name}: split-KV mailbox needs {peak:g} B at a producer reticle")

    native = _merge_tile(shards, heads, head_tile, pv.n, work_bits, out_bits, budget.bytes_per_bank,
                         level_capacity(hw, exchange), level_capacity(hw, out_home))
    vector_classes = {
        "ShardMaximum": ("compare",), "ShardScale": ("add", "exp"),
        "ReduceDenominator": ("fma",), "ReduceOutput": ("fma",),
        "NormalizeOutput": ("div", "convert") if out_fmt != work_fmt else ("div",),
    }
    if out_fmt != work_fmt and any(candidate.vector_instructions for candidate in hw.compute):
        from noblewoods.vector import conversion

        vector_classes["NormalizeOutput"] = ("div", *conversion(softmax, work_fmt, out_fmt))
    operations = (defaultdict(float), defaultdict(float))
    actions = []
    traffic, boundary = ({}, {}), ({}, {})
    levels = {"Scratch": local.name, "Mailbox": exchange.name, "Output": out_home.name}
    operands = dict(plan.operands)
    generated = list(producer.generated_operands)
    bytes_by_role = defaultdict(float)
    for (stage, component, role, action), amount in sorted(native.items()):
        if not amount:
            continue
        scan = int(stage != "ShardMaximum")
        if component == "Vector":
            if stage in COPY_STAGES:
                continue
            for cls in vector_classes[stage]:
                operations[scan][cls] += amount
            actions.append(NativeAction(component, "compute", None, stage, amount, "operations", softmax.name))
            continue
        if role not in operands:
            name = f"{softmax.name}.{role}"
            while name in operands.values() or name in homes:
                name += "."
            operands[role] = name
            generated.append((role, len(ops) - 2))
        tier = levels[component]
        storage = "resident" if component == "Output" else "workspace"
        actions.append(NativeAction(tier, storage, role, action, amount, "bits", softmax.name))
        if component == "Mailbox":
            bytes_by_role[role] += amount / 8
            padding_bits = amount * (wires[role] * 8 / record[role] - 1)
            if padding_bits:
                padding.append(NativeAction(tier, storage, role, action, padding_bits, "bits", softmax.name))
                amount += padding_bits
        _add_native_traffic(traffic[scan], tier, role, action, amount / 8)
        _add_native_traffic(members[-2].accesses, tier, operands[role], action, amount / 8)
        if component != "Scratch":
            _add_native_traffic(boundary[scan], tier, role, action, amount / 8)

    for role, bits in record.items():
        expected = sum(role in scan for scan in MERGE_SCANS) * slots * bits / 8
        if bytes_by_role[role] != expected:
            raise EvaluationError(f"{softmax.name}: merge {role} reads {bytes_by_role[role]:g} B, expected {expected:g} B")
    out_bytes = boundary[-1][out_home.name]["O"].write_bytes
    if out_bytes != heads * pv.n * out_bits / 8:
        raise EvaluationError(f"{softmax.name}: split-KV merge must commit one output per query head")

    for index, member in enumerate(members):
        if member.issued_vector_ops is None:
            continue
        busy = {cls: count * member.bank_work_by_class[cls] for cls, count in member.issued_vector_ops.items()}
        coordinator_work = tuple(map(dict, operations)) if index == len(members) - 2 else ({}, {})
        final = Counter(coordinator_work[0]) + Counter(coordinator_work[1])
        issued = Counter(member.issued_vector_ops) + final
        work = {cls: (busy.get(cls, float()) + final[cls]) / count for cls, count in issued.items()}
        logical = ops[index].vector_ops
        floor = {cls: min(amount, issued[cls]) for cls, amount in logical.items() if cls in issued}
        if any(candidate.vector_instructions for candidate in hw.compute):
            floor = dict(issued)
        members[index] = replace(member, issued_vector_ops=dict(issued), floor_vector_ops=floor,
                                 bank_work_by_class=work, phase_vector_ops=(busy, *coordinator_work))

    coordinator = tuple(
        Panel(heads, pv.n, 1, float(), float(), access, boundary_by_member={len(ops) - 2: external},
              entry_roles=roles, terminal_input_roles=roles)
        for access, external, roles in zip(traffic, boundary, MERGE_SCANS)
    )
    reserved = {local.name: max(plan.reserved_bytes[local.name], merge_bytes * budget.bank_slots),
                exchange.name: mailbox_bytes}
    live = (*plan.lifetimes, *state,
            BufferLifetime(exchange.name, "partial attention record", slot_bytes, f"{slots} producer records"))
    compulsory = {**plan.attention_schedule.compulsory_bytes_by_level}
    compulsory[out_home.name] = compulsory.get(out_home.name, float()) + out_bytes
    schedule = replace(plan.attention_schedule, compulsory_bytes_by_level=compulsory)
    combined = replace(plan, grid={**plan.grid, "query": schedule.queries, "key_shards": shards}, operands=operands,
                       native_actions=(*plan.native_actions, *actions), derived_actions=tuple(padding),
                       lifetimes=live, reserved_bytes=reserved, waves=plan.waves + len(coordinator),
                       panels=(*plan.panels, *coordinator), panel_phases=(plan.panels, *((panel,) for panel in coordinator)),
                       exchange_tier=exchange.name, exchange_operands=PARTIAL_ATTENTION, exchange_scans=MERGE_SCANS,
                       attention_schedule=schedule)
    return GroupMapping(combined, tuple(members), tuple(generated)), None


def split_attention_candidates(ops, unit, hw, homes, local, budgets):
    qk, softmax, _ = ops[-3:]
    mask = softmax.softmax_reduction
    heads_per_kv = mask.query_heads_per_kv
    if qk.m != heads_per_kv or qk.count * 2 > unit.count:
        return ()
    keys = mask.key_extent or softmax.n
    start, stop = mask.key_interval(0, keys)
    size = stop - start
    if size <= 0:
        return ()
    rows, physical_columns = unit.shape
    columns = int(physical_columns * unit.macs_per_pe_per_cycle[qk.compute_fmt])
    if rows < 1 or columns < 1:
        return ()
    aligned = math.lcm(rows, columns)
    participants = unit.count // qk.count
    key_tile = math.ceil(size / (participants * aligned)) * aligned
    candidates = []
    tiers = tuple(_exchange_tiers(hw, local, budgets, unit.count))
    if not tiers:
        return ()
    while key_tile < size:
        for exchange in tiers:
            try:
                candidate, _ = build_split_attention(ops, unit, hw, homes, local, budgets,
                                                     heads_per_kv, key_tile, exchange)
            except (CapacityError, _NativeMappingRejected):
                continue
            if candidate is not None:
                candidates.append(candidate)
        key_tile *= 2
    return tuple(candidates)

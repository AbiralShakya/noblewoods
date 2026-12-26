"""Attention plans over native systolic contraction tiles."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
import math

from vlsr.ir import Access, FORMAT_BITS, SoftmaxReduction
from vlsr.weight_arrival import load_cycles
from vlsr.mappers import score_buffers, sum_readback, tile_store
from vlsr.mappers.accelforge import (
    _NativeMappingRejected, _UNPRICED_ACTION, _UNPRICED_COMPONENT, _local_sram, _loop, _memory,
    _native_mapping_workers, _store,
)
from vlsr.mappers.base import (
    AttentionSchedule, BufferLifetime, CapacityError, EvaluationError, GroupMapping, LevelTraffic,
    MappingResult, NativeAction, Panel, QueryBlock, TilePlan, level_capacity, wave_peak_sum,
)
from vlsr.mappers.timeloop import may_hold, partial_sum_bits


PARTIAL_ATTENTION = ("PartialMax", "PartialSum", "PartialOutput")


def _wave_totals(panels, banks):
    return (
        wave_peak_sum(((cycles, repeats) for cycles, _, repeats in panels), banks),
        wave_peak_sum(((ingress, repeats) for _, ingress, repeats in panels), banks),
    )


def _split(op, reads, writes):
    inputs = [a for a in op.accesses if a.read_bytes > 0 and a.write_bytes == 0]
    outputs = [a for a in op.accesses if a.write_bytes > 0 and a.read_bytes == 0]
    if (len(inputs), len(outputs), len(op.accesses)) != (reads, writes, reads + writes):
        return None
    if any(a.operand_bytes is not None for a in op.accesses):
        return None
    return inputs, outputs


def bind_attention(ops):
    """Recognize an explicit producer -> key reduction -> consumer chain."""
    kinds = tuple(op.kind for op in ops)
    if kinds not in (("matmul", "vector", "matmul"), ("vector", "matmul", "vector", "matmul")):
        return None
    qk, sm, pv = ops[-3:]
    mask = sm.softmax_reduction
    if not isinstance(mask, SoftmaxReduction):
        return None
    if mask.key_ranges:
        page_names = {name for name, _, _ in mask.key_ranges}

        def logical_cache(op):
            reads = tuple(a for a in op.accesses if a.tensor.name in page_names and a.read_bytes)
            if not reads:
                return op
            tensor = replace(reads[0].tensor, bytes=sum(a.tensor.bytes for a in reads))
            first = next(i for i, a in enumerate(op.accesses) if a.tensor.name in page_names)
            other = [a for a in op.accesses if a.tensor.name not in page_names]
            other.insert(first, Access(tensor, read_bytes=sum(a.read_bytes for a in reads)))
            return replace(op, accesses=tuple(other))

        qk, pv = logical_cache(qk), logical_cache(pv)
    if len(sm.accesses) == 1:
        access, = sm.accesses
        if access.operand_bytes is not None:
            return None
        sm = replace(sm, accesses=(Access(access.tensor, read_bytes=access.read_bytes),
                                   Access(access.tensor, write_bytes=access.write_bytes)))
    first, middle, last = _split(qk, 2, 1), _split(sm, 1, 1), _split(pv, 2, 1)
    if first is None or middle is None or last is None:
        return None
    # Read order within a typed QK contraction is query, key. PV's
    # probability operand is unambiguous through its producer edge.
    (query, key), (score,) = first
    (score_read,), (prob,) = middle
    pv_inputs, (out,) = last
    if score.tensor != score_read.tensor or sum(a.tensor == prob.tensor for a in pv_inputs) != 1:
        return None
    prob_read = next(a for a in pv_inputs if a.tensor == prob.tensor)
    value = next(a for a in pv_inputs if a.tensor != prob.tensor)
    names = [a.tensor.name for a in (query, key, value, out, score, prob)]
    if set(names[:4]).intersection(names[4:]):
        return None
    external_names = names[:4]
    if mask.kv_layout == "packed":
        # Consecutive decode calls may share a cache sized for a later prefix.
        # Each call declares its own disjoint K/V views of that allocation.
        if key.tensor != value.tensor or key.tensor.bytes < key.read_bytes + value.read_bytes:
            return None
        external_names = [query.tensor.name, key.tensor.name, out.tensor.name]
    if len(set(external_names)) != len(external_names):
        return None
    if not score.tensor.transient or not prob.tensor.transient:
        return None
    groups = mask.query_heads_per_kv
    if qk.m % groups:
        return None
    queries, keys, heads = qk.m // groups, mask.key_extent or sm.n, qk.count * groups
    if any(type(n) is not int or n < 1 for n in (queries, keys, heads, qk.k, pv.n)):
        return None
    if ((pv.m, pv.count) != (qk.m, qk.count) or sm.m * sm.count != queries * heads
            or qk.phase != sm.phase or pv.phase != sm.phase):
        return None
    if mask.key_interval(queries - 1, keys)[0] == keys:
        return None
    pairs = heads * _pairs(mask, 0, queries, keys)
    widths_means = {keys, max(1, round(pairs / (queries * heads)))}
    if any(n not in widths_means for n in (qk.n, sm.n, pv.k)):
        return None
    if qk.compute_fmt != pv.compute_fmt or prob.tensor.fmt != pv.compute_fmt:
        return None
    convert = sum(access.read_bytes * 8 / FORMAT_BITS[access.tensor.fmt]
                  for access in (query, key, value) if access.tensor.fmt != qk.compute_fmt)
    if ops[0].kind == "vector":
        cast = ops[0]
        if (not convert or cast.accesses or cast.vector_ops != {"convert": convert}
                or cast.phase != qk.phase or cast.compute_fmt != qk.compute_fmt):
            return None
    elif convert:
        return None
    if qk.flops != 2 * pairs * qk.k or pv.flops != 2 * pairs * pv.n:
        return None
    widths = dict(zip(("Q", "K", "V", "O", "S", "P"),
                      (FORMAT_BITS[a.tensor.fmt] for a in (query, key, value, out, score, prob))))
    elems = (heads * queries * qk.k, qk.count * keys * qk.k, qk.count * keys * pv.n,
             heads * queries * pv.n, heads * queries * keys, heads * queries * keys)
    for access, size, bits in zip((query, key, value, out, score, prob), elems, widths.values()):
        if not float(bits).is_integer() or access.read_bytes + access.write_bytes != size * bits / 8:
            return None
        if access.tensor.bytes < access.read_bytes + access.write_bytes:
            return None
    if score_read.read_bytes != score.write_bytes or prob_read.read_bytes != prob.write_bytes:
        return None
    classes = sm.vector_ops
    # Normalization is a divide per score (div == pairs, mul == 0 or one score-scale multiply per score), or one
    # reciprocal per query row plus the score scale and normalization multiplies (div == rows, mul == 2 * pairs).
    # A per-row reciprocal with mul == pairs is rejected: one multiply per score cannot be both the scale and the
    # normalization, so that form is ambiguous with "scale but no normalization".
    divide_per_score = classes.get("div") == pairs and classes.get("mul", 0) in (0, pairs)
    reciprocal_per_row = classes.get("div") == queries * heads and classes.get("mul") == 2 * pairs
    if (set(classes) - {"compare", "reduce", "add", "exp", "div", "mul", "convert"}
            or any(classes.get(cls) != pairs for cls in ("compare", "reduce", "add", "exp"))
            or not (divide_per_score or reciprocal_per_row)):
        return None
    working_fmt = mask.working_fmt or sm.compute_fmt
    conversions = sum(tensor.fmt != working_fmt for tensor in (score.tensor, prob.tensor))
    if classes.get("convert", 0) != pairs * conversions or not FORMAT_BITS[working_fmt].is_integer():
        return None
    return dict(zip(widths, names)), {role: int(bits) for role, bits in widths.items()}


def _pairs(mask, start, stop, keys):
    return sum(max(0, hi - lo) for lo, hi in (mask.key_interval(q, keys) for q in range(start, stop)))


def _blocks(mask, queries, keys, query_tile, key_tile):
    for start in range(0, queries, query_tile):
        stop = min(start + query_tile, queries)
        left = mask.key_interval(start, keys)[0] // key_tile * key_tile
        right = min(keys, math.ceil(mask.key_interval(stop - 1, keys)[1] / key_tile) * key_tile)
        yield QueryBlock(start, stop, right, math.ceil((right - left) / key_tile), left)


def attention_backing_bytes(qk, sm, pv, homes, widths, operands, actions, *, hold_query=False, write_output=True):
    mask = sm.softmax_reduction
    queries, keys = qk.m // mask.query_heads_per_kv, mask.key_extent or sm.n
    start = mask.key_interval(0, keys)[0]
    stop = mask.key_interval(queries - 1, keys)[1]
    compulsory = defaultdict(float)
    for role, elements in {"Q": qk.m * qk.k, "K": (stop - start) * qk.k,
                           "V": (stop - start) * pv.n, "O": qk.m * pv.n}.items():
        if role == "O" and not write_output:
            continue
        if role in ("K", "V") and mask.key_ranges:
            locations = defaultdict(float)
            for name, lo, hi in mask.key_ranges:
                positions = max(0, min(hi, stop) - max(lo, start))
                locations[homes[name].name] += positions * (qk.k if role == "K" else pv.n)
        else:
            locations = {homes[operands[role]].name: elements}
        verb = "write" if role == "O" else "read"
        for tier, extent in locations.items():
            floor = qk.count * extent * widths[role] / 8
            billed = sum(a.count / 8 for a in actions if
                         (a.component, a.storage, a.operand, a.action) == (tier, "resident", role, verb))
            if billed < floor:
                raise EvaluationError(f"{sm.name}: native {role} traffic at {tier} is below its {floor:g} B minimum")
            if hold_query and role in ("Q", "O") and billed != floor:
                raise EvaluationError(f"{sm.name}: online {role} {verb} traffic is {billed:g} B for a {floor:g} B boundary")
            compulsory[tier] += floor
    return dict(compulsory)


@dataclass(frozen=True)
class OnlineTilePass:
    """State reads and output release needed by one native key fragment."""

    continues: bool
    finishes: bool
    cast_probability: bool
    export_partial: bool = False


# A long causal prefill can use several hundred signatures across its whole-row
# and online candidates. Retain their action ledgers across repeated layers and runs.
@tile_store.stored
def _joined_tile(m, keys, depth, value_width, rows, columns, home_roles, widths, convert, psums, capacity, masked,
                 online=None):
    """One bank's folded systolic and vector branches share one native mapping."""
    from accelforge.frontend import arch, mapping
    from accelforge.frontend.mapper.metrics import Metrics
    from accelforge.frontend.spec import Spec
    from accelforge.frontend.workload import Workload
    from accelforge.model.main import InvalidMappingError, evaluate_mapping

    bits = dict(widths)
    # m flattens query position and the query heads in this bank cohort.
    # Neither stationary operand projects m, so all these heads share one tile.
    projection = {"Q": "md", "K": "kd", "V": "kv", "O": "mv", "S": "mk",
                  "Scaled": "mk", "Max": "m", "E": "mk", "Sum": "m", "P": "mk"}
    extents = {"m": m, "k": keys, "d": depth, "v": value_width}
    einsums, branches = [], []
    converted = {}
    def stage(name, inputs, out, loops=None):
        tensors = (*inputs, out)
        ranks = dict.fromkeys("".join(projection[t] for t in tensors))
        einsums.append(dict(name=name, tensor_accesses=[
            dict(name=t, projection=list(projection[t]), output=t == out) for t in tensors
        ]))
        if loops is None:
            loops = [_loop(r, 1) for r in ranks]
        branches.append(mapping.Nested(nodes=[*loops, mapping.Compute(einsum=name, component="Engine")]))

    if online is not None:
        projection["QHeld"] = projection["Q"]
        for role in ("PreviousMax", "CurrentMax", "TileMax", "PreviousSum", "CurrentSum", "TileSum", "Alpha"):
            projection[role] = "m"
        for role in ("PreviousOutput", "CurrentOutput", "TileOutput"):
            projection[role] = "mv"
        if not online.continues:
            stage("CastQ" if "Q" in convert else "HoldQuery", ("Q",), "QHeld")
        converted["Q"] = "QHeld"
    for role in convert:
        if role in converted:
            continue
        target = role + "Wide"
        converted[role] = target
        projection[target] = projection[role]
        stage("Cast" + role, (role,), target)

    def matrix(name, a, b, z, n, k):
        a, b = converted.get(a, a), converted.get(b, b)
        loops = []
        if a == "Q" and keys > columns:
            loops.append(_store("Fold", [a]))
        loops.append(_loop(n, min(extents[n], columns)))
        if extents[k] > rows:
            loops.append(_store("Fold", [z]))
        loops.extend([_loop(k, min(extents[k], rows)),
                      mapping.Spatial(component="Array", name="Rows", rank_variable=k, tile_shape=1),
                      mapping.Spatial(component="Array", name="Cols", rank_variable=n, tile_shape=1),
                      _store("Register", [b]), _loop("m", 1)])
        stage(name, (a, b), z, loops)

    matrix("QK", "Q", "K", "S", "k", "d")
    stage("MaskAndScale" if masked else "ScoreScale", ("S",), "Scaled")
    if online is None:
        stage("Maximum", ("Scaled",), "Max")
        stage("Exponential", ("Scaled", "Max"), "E")
        stage("Summation", ("E",), "Sum")
        stage("Normalize", ("E", "Sum"), "P")
        matrix("PV", "P", "V", "O", "v", "k")
        work = ["S", "Scaled", "Max", "E", "Sum", "P", *converted.values()]
    else:
        maximum = "TileMax" if online.continues else "CurrentMax"
        summation = "TileSum" if online.continues else "CurrentSum"
        output = "TileOutput" if online.continues else "CurrentOutput"
        stage("Maximum", ("Scaled",), maximum)
        if online.continues:
            stage("MergeMax", ("PreviousMax", "TileMax"), "CurrentMax")
            stage("RescaleFactor", ("PreviousMax", "CurrentMax"), "Alpha")
        stage("Exponential", ("Scaled", "CurrentMax"), "E")
        stage("Summation", ("E",), summation)
        if online.continues:
            stage("MergeSum", ("PreviousSum", "Alpha", "TileSum"), "CurrentSum")
        if online.cast_probability:
            stage("CastProbability", ("E",), "P")
        matrix("PV", "P" if online.cast_probability else "E", "V", output, "v", "k")
        if online.continues:
            stage("MergeOutput", ("PreviousOutput", "Alpha", "TileOutput"), "CurrentOutput")
        if online.export_partial:
            for destination, state in zip(PARTIAL_ATTENTION, ("CurrentMax", "CurrentSum", "CurrentOutput")):
                projection[destination] = projection[state]
                stage("Export" + destination, (state,), destination)
        elif online.finishes:
            stage("NormalizeOutput", ("CurrentOutput", "CurrentSum"), "O")
        used = {access["name"] for einsum in einsums for access in einsum["tensor_accesses"]}
        home_roles = tuple((name, size, tuple(role for role in roles if role in used))
                           for name, size, roles in home_roles)
        home_roles = tuple(home for home in home_roles if home[-1])
        external = {role for _, _, roles in home_roles for role in roles}
        work = sorted(used - external)
        bits = {role: bits[role] for role in used}
        psums = tuple((role, precision) for role, precision in (*psums, (output, dict(psums)["O"])) if role in used)
    memories = [_memory(name, capacity_bits) for name, capacity_bits, _ in home_roles]
    loops = [_store(name, tensors) for name, _, tensors in home_roles]
    loops += [_store("Scratch", work), mapping.Sequential(nodes=branches)]
    nodes = [*memories, _memory("Scratch", capacity * 8), _memory("Fold", capacity * 8, dict(psums)),
             arch.Container(name="Array", spatial=[dict(name="Rows", fanout=rows), dict(name="Cols", fanout=columns)]),
             _memory("Register", max(bits[converted.get(role, role)] for role in ("K", "V"))),
             arch.Compute(name="Engine", actions=[dict(name="compute", **_UNPRICED_ACTION)], **_UNPRICED_COMPONENT)]
    spec = Spec(arch=arch.Arch(nodes=nodes), mapping=mapping.Mapping(nodes=loops),
                workload=Workload(bits_per_value=bits, einsums=einsums, iteration_space_shape={
                    rank: f"0 <= {rank} < {size}" for rank, size in extents.items()
                }))
    # VLSR prices the native action ledger against its own hardware.
    spec.model.metrics = Metrics.ACTIONS | Metrics.RESOURCE_USAGE
    spec.config.component_models = []
    spec.config.use_installed_component_models = False
    # Parse the shared workload once. Each stage still gets its own
    # architecture because AccelForge binds its tensor spaces to that stage.
    with _native_mapping_workers():
        try:
            shared = spec._spec_eval_expressions(eval_arch=False)
            evaluated = {
                (name, None): shared._spec_eval_expressions(einsum_name=name, eval_non_arch=False)
                .calculate_component_costs(area=False, energy=False, throughput=False, latency=False)
                for name in spec.workload.einsum_names
            }
            result = evaluate_mapping(
                spec,
                flattened_arches={(name, "Engine", None): stage._get_flattened_architecture(compute_node="Engine")
                                  for (name, _), stage in evaluated.items()},
                evaluated_specs=evaluated,
            )
        except InvalidMappingError as exc:
            raise _NativeMappingRejected(f"AccelForge rejected joined attention: {exc}") from exc
        if any(amount > 1 for amount in result.resource_usage().values()):
            raise CapacityError("joined attention exceeds native storage capacity or array fanout")
        return result.actions(per_einsum=True, per_tensor=True)


def _head_tiles(group):
    return tuple(size for size in range(group, 0, -1) if group % size == 0)


def _attention_cache_stream(ops, plan):
    """Bind query, shared KV and materialized output panels to their addresses."""
    from itertools import groupby

    from vlsr.cache_stream import Repeat, scan_bits

    qk, sm, pv = ops[-3:]
    schedule = plan.attention_schedule
    if schedule.algorithm == "split_kv" or sm.softmax_reduction.key_offset or any(op.ordered_spans for op in ops):
        return ()
    tensors = {a.tensor.name: a.tensor for op in ops for a in op.accesses}
    q, k, v, o = (plan.operands[role] for role in ("Q", "K", "V", "O"))
    q_row, k_row, v_row, o_row = (elements * int(FORMAT_BITS[tensors[name].fmt]) for name, elements in
                                 ((q, qk.k), (k, qk.k), (v, pv.n), (o, pv.n)))
    if k == v:
        slots, remainder = divmod(tensors[k].bytes * 8, qk.count * (k_row + v_row))
        if remainder or slots < schedule.keys:
            return ()
        k_slots = v_slots = int(slots)
        value_base = qk.count * k_slots * k_row
    else:
        k_slots, k_remainder = divmod(tensors[k].bytes * 8, qk.count * k_row)
        v_slots, v_remainder = divmod(tensors[v].bytes * 8, qk.count * v_row)
        if k_remainder or v_remainder or min(k_slots, v_slots) < schedule.keys:
            return ()
        k_slots, v_slots, value_base = int(k_slots), int(v_slots), 0
    query_heads = sm.softmax_reduction.query_heads_per_kv
    cohort = plan.tile["head"]
    blocks = []
    for block in schedule.blocks:
        queries = block.query_stop - block.query_start

        def head_span(name, row, *, write=False):
            query_stride = row * query_heads
            group_stride = query_stride * schedule.queries
            start = block.query_start * query_stride
            if cohort == query_heads:
                return scan_bits(name, start, (group_stride, 0), queries * query_stride, write=write)
            return Repeat(queries, (scan_bits(name, start, (group_stride, cohort * row, query_stride),
                                             cohort * row, write=write),))

        key_tiles = [(tile.key_start, tile.key_stop) for tile in block.online_tiles]
        if not key_tiles:
            key_tiles = [(block.key_start, block.key_stop)]
        kv = []
        for width, tiles in groupby(key_tiles, key=lambda pair: pair[1] - pair[0]):
            tiles = tuple(tiles)
            first = tiles[0][0]
            if any(start != first + index * width for index, (start, _) in enumerate(tiles)):
                return ()
            kv.append(Repeat(len(tiles), (
                scan_bits(k, first * k_row, (k_slots * k_row, 0, width * k_row), width * k_row),
                scan_bits(v, value_base + first * v_row, (v_slots * v_row, 0, width * v_row), width * v_row),
            )))
        blocks.append(Repeat(qk.count, (Repeat(query_heads // cohort, (head_span(q, q_row), *kv,
                                                                     head_span(o, o_row, write=True))),)))
    return tuple(blocks)


def attention_candidates(ops, unit, hw, homes, local, budget, *, budgets=None, split_kv=True):
    """Compare the supported schedules for this group's reduction."""
    from vlsr.mappers.online_attention import build_online_attention

    if bind_attention(ops) is None:
        return (), "attention operands, reduction, or declared conversion do not match"
    candidates, refusals = [], []
    capacity_error = None

    def attempt(builder, *args, **options):
        nonlocal capacity_error
        try:
            result, reason = builder(ops, unit, hw, homes, local, budget, *args, **options)
        except CapacityError as exc:
            capacity_error = exc
            return False
        except _NativeMappingRejected as exc:
            refusals.append(str(exc))
            return False
        if result is None:
            refusals.append(reason)
            return False
        if any(level.kind == "cache" for level in hw.memory) and not hw.meta.get("fabric", {}).get("wafer_stitch"):
            result = replace(result, cache_stream=_attention_cache_stream(ops, result.plan))
        candidates.append(result)
        return True

    qk, softmax, _ = ops[-3:]
    reduction = softmax.softmax_reduction
    keys = reduction.key_extent or softmax.n
    rows, physical_columns = unit.shape
    columns = physical_columns * unit.macs_per_pe_per_cycle[qk.compute_fmt]
    if rows < 1 or columns < 1 or not float(columns).is_integer():
        return (), "attention needs an integral active array width at its compute precision"
    aligned = math.lcm(rows, int(columns))
    widths = []
    width = aligned
    while width < keys:
        widths.append(width)
        width *= 2
    # The tiles of the attempts below, counted side by side. The widths between the widest and the narrowest are only tried when a wider one does not fit. The search
    # over separate sums asks for the same tiles each time, so only its first turn lists them.
    if sum_readback.stated() in ("best", 1):
        likely = sorted({min(aligned, keys), *(widths if reduction.key_ranges else widths[-2:])})
        tile_store.prepare(_joined_tile, [
            partial(builder, ops, unit, hw, homes, local, budget, *arguments)
            for heads in _head_tiles(reduction.query_heads_per_kv)
            for builder, arguments in ((build_attention, (heads,)), *((build_online_attention, (heads, width)) for width in likely))])
    # The stripes that hide the waits can push the widest key tile past half the SRAM, so the next one down is tried too.
    narrower = sum_readback.counted()
    for heads in _head_tiles(reduction.query_heads_per_kv):
        paged = bool(reduction.key_ranges)
        whole_row = not paged and attempt(build_attention, head_tile=heads)
        online_widths = sorted({min(aligned, keys), *widths}) if paged else widths
        for width in reversed(online_widths):
            if attempt(build_online_attention, heads, width):
                if narrower and width // 2 > aligned:
                    attempt(build_online_attention, heads, width // 2)
                if width != aligned and aligned < keys:
                    attempt(build_online_attention, heads, aligned)
                break
        else:
            # A partial array fold can still be legal with a narrow scratchpad.
            if not whole_row:
                width = min(aligned, keys) // 2
                while width and not attempt(build_online_attention, heads, width):
                    width //= 2
    if budgets is not None and split_kv and not reduction.key_ranges:
        from vlsr.mappers.split_attention import split_attention_candidates

        candidates.extend(split_attention_candidates(ops, unit, hw, homes, local, budgets))
    if candidates:
        return tuple(candidates), None
    if refusals:
        return (), "; ".join(dict.fromkeys(refusals))
    raise capacity_error


def _closing_additions(taken, panels, value_depth):
    """Vector additions that join the separate sums of each output, over the whole kernel."""
    return 0.0 if taken is None else float((taken.sums - 1) * value_depth * sum(p.rows * p.repetitions for p in panels))


def build_attention(ops, unit, hw, homes, local, budget, head_tile=None):
    bound = bind_attention(ops)
    if bound is None:
        return None, "attention operands, reduction, or declared conversion do not match"
    operands, bits = bound
    qk, sm, pv = ops[-3:]
    mask = sm.softmax_reduction
    if mask.key_ranges:
        return None, "static cache ranges require an online reduction across tiers"
    group = mask.query_heads_per_kv
    queries, keys = qk.m // group, mask.key_extent or sm.n
    rows, physical_cols = unit.shape
    columns = physical_cols * unit.macs_per_pe_per_cycle[qk.compute_fmt]
    if rows < 1 or columns < 1 or not float(columns).is_integer():
        return None, "attention needs an integral active array width at its compute precision"
    columns = int(columns)
    key_tile = math.lcm(columns, rows)
    if not _local_sram(hw, local) or not all(may_hold(local, role) for role in ("A", "Z")):
        raise CapacityError(f"{sm.name}: attention scratch needs compute-local SRAM with no routed or staged path "
                            "and support for inputs, outputs and accumulators")
    if any(homes[operands[role]] != local for role in ("S", "P")):
        return None, "attention intermediates must stay in the scratch tier"
    working = mask.working_fmt or sm.compute_fmt
    bits.update(dict.fromkeys(("Max", "Sum", "E", "Scaled"), int(FORMAT_BITS[working])))
    psums = tuple((role, int(max(bits[role], partial_sum_bits(unit, qk.compute_fmt, bits[role], None))))
                  for role in ("S", "O"))
    inputs = tuple(next(a for a in op.accesses if a.tensor.name == operands[role])
                   for op, role in ((qk, "Q"), (qk, "K"), (pv, "V")))
    convert = tuple(role for role, access in zip(("Q", "K", "V"), inputs) if access.tensor.fmt != qk.compute_fmt)
    for role in convert:
        bits[role + "Wide"] = int(FORMAT_BITS[qk.compute_fmt])
    used = set(homes)
    generated = []
    for role in sorted(bits.keys() - operands.keys()):
        name = f"{sm.name}.{role}"
        while name in used:
            name += "."
        operands[role] = name
        used.add(name)
        generated.append((role, ops.index(sm)))

    if head_tile is not None and (type(head_tile) is not int or head_tile not in _head_tiles(group)):
        return None, "attention head tile must be a positive divisor of query_heads_per_kv"
    choices = _head_tiles(group) if head_tile is None else (head_tile,)

    def lifetimes(tile):
        m = tile * head_tile
        # A window crossing key tile boundaries can touch partial tiles on each side.
        width = min(keys, mask.window + tile - 1 + 2 * (key_tile - 1)) if mask.window else keys
        def reserve(role, elements, width_bits, scope):
            size = math.ceil(elements * width_bits / (8 * budget.granule_bytes)) * budget.granule_bytes
            return BufferLifetime(local.name, role, size, scope)
        live = [
            reserve("S", m * width, bits["S"], "QK through score scale"),
            reserve("E", m * width, bits["E"], "exponential through normalization"),
            reserve("P", m * width, max(bits["Scaled"], bits["P"]), "scaled scores then probabilities"),
            reserve("row_max", m, bits["Max"], "maximum through exponential"),
            reserve("row_sum", m, bits["Sum"], "sum through normalization"),
        ]
        if width > columns and "Q" not in convert:
            live.append(reserve("Q", m * qk.k, bits["Q"], "QK column folds"))
        if qk.k > rows:
            live.append(reserve("score_accumulator", m * min(width, columns), psums[0][1], "QK reduction folds"))
        if width > rows:
            live.append(reserve("output_accumulator", m * min(pv.n, columns), psums[1][1], "PV reduction folds"))
        for role in convert:
            elements = {"Q": m * qk.k, "K": width * qk.k, "V": width * pv.n}[role]
            live.append(reserve(role + "Wide", elements, bits[role + "Wide"], "conversion through contraction"))
        return score_buffers.shared(tuple(live))

    def space(tile):
        return sum(b.bytes_per_bank for b in lifetimes(tile))

    # Share a stationary K/V tile across the widest equal-size head cohort
    # that fits. Smaller cohorts reread the same backing values in later panels.
    for head_tile in choices:
        if space(1) <= budget.bytes_per_bank:
            break
    if space(1) > budget.bytes_per_bank:
        raise CapacityError(f"{sm.name}: attention needs {space(1):g} B per bank alongside resident and staging "
                            f"storage; only {budget.bytes_per_bank:g} B free in {local.name}")
    lo, hi = 1, queries
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if space(mid) <= budget.bytes_per_bank:
            lo = mid
        else:
            hi = mid - 1
    tile = lo if lo == queries or lo < rows else lo // rows * rows
    blocks = tuple(_blocks(mask, queries, keys, tile, key_tile))
    live = list(lifetimes(tile))
    fill = unit.fill_drain_cycles(qk.compute_fmt, derived=rows + physical_cols - 2)
    load = load_cycles(unit, rows, qk.compute_fmt)
    # Consecutive output-column folds have independent partial sums. Keep a
    # rotated stripe for each still in-flight fold until its results retire.
    # With fewer stripes the bank drains the group before reusing a stripe.
    stripes = {}
    for op, psum, buffer in ((qk, psums[0][1], "score"), (pv, psums[1][1], "output")):
        if unit.fold_pipelining != "pipelined":
            continue

        def stripe_requirements(block):
            m = head_tile * (block.query_stop - block.query_start)
            width = block.key_stop - block.key_start
            cols, inner = (width, qk.k) if op is qk else (pv.n, width)
            col_folds, red_folds = math.ceil(cols / columns), math.ceil(inner / rows)
            if red_folds == 1 or col_folds == 1:
                return 0, 0
            stripe = math.ceil(m * min(cols, columns) * psum / (8 * budget.granule_bytes)) * budget.granule_bytes
            period = red_folds * max(m, load)
            return min(col_folds - 1, math.ceil(fill / period)), stripe

        room = budget.bytes_per_bank - sum(part.bytes_per_bank for part in live)
        requirements = [stripe_requirements(block) for block in blocks]
        extra = max(slots for slots, _ in requirements)
        while extra and max(min(extra, slots) * size for slots, size in requirements) > room:
            extra -= 1
        stripes[op.name] = 1 + extra
        if extra:
            size = max(min(extra, slots) * stripe for slots, stripe in requirements)
            live.append(BufferLifetime(local.name, buffer + "_accumulator_inflight", size,
                                       "concurrent output-column folds through retirement"))
    # accuracy.sum_readback: a block's next fold waits for its sums. Each product's blocks take turns, with the stripes that needs.
    waits, fills, waiting = {}, {}, sum_readback.counted() and unit.fold_pipelining == "pipelined"
    if waiting:
        wave_blocks = max(((head_tile * (b.query_stop - b.query_start), b.key_stop - b.key_start) for b in blocks), key=math.prod)
        waves = math.ceil(len(blocks) * qk.count * (group // head_tile) / unit.count)

        def turns_of(op, psum, filler, room):
            m, n = wave_blocks
            cols, inner = (n, qk.k) if op is qk else (pv.n, n)
            stripe = math.ceil(m * min(cols, columns) * psum / (8 * budget.granule_bytes)) * budget.granule_bytes
            taken, added = sum_readback.per_array(math.ceil(inner / rows), math.ceil(cols / columns), max(m, load), rows,
                                                  qk.compute_fmt, stripe, stripes[op.name], room, filler=filler)
            return taken, added * stripe

        def free():
            return budget.bytes_per_bank - sum(part.bytes_per_bank for part in live)

        for op, psum, buffer in ((qk, psums[0][1], "score"), (pv, psums[1][1], "output")):
            if math.ceil((qk.k if op is qk else wave_blocks[1]) / rows) <= 1:       # one fold: nothing to read back
                if op is qk:
                    clocks = math.ceil(wave_blocks[1] / columns) * max(wave_blocks[0], load)
                    waits[op.name], fills[op.name] = sum_readback.Turns(clocks, 0, 1), 0
                continue
            # The next wave's scores can run between the folds of this wave's values, if both waves are in SRAM.
            filler = waits[qk.name].cycles if op is pv and qk.name in waits else 0
            for fill_with in dict.fromkeys((filler, 0)):
                taken, size = turns_of(op, psum, fill_with, free())
                held = (budget.bytes_per_bank - free() + size) * budget.bank_slots
                if not fill_with or (waves > 1 and 2 * held <= level_capacity(hw, local)):
                    break
            waits[op.name], fills[op.name] = taken, fill_with
            if size:
                live.append(BufferLifetime(local.name, buffer + "_turns", size, "partial sums of blocks taking turns"))
    home_roles = []
    levels = {"Scratch": local.name, "Fold": local.name}
    for i, home in reversed(list(enumerate(hw.memory))):
        roles = tuple(role for role in ("Q", "K", "V", "O") if homes[operands[role]] == home)
        if roles:
            component = f"Home{i}"
            home_roles.append((component, int(8 * level_capacity(hw, home)), roles))
            levels[component] = home.name
    counts, issued = defaultdict(float), defaultdict(float)
    accesses = [{} for op in ops]
    panel_list = []
    edge_demands = {op.name: [] for op in (qk, pv)}
    demands = {op.name: [] for op in ops}
    stationary = loads = 0
    qk_slot, sm_slot, pv_slot = (ops.index(op) for op in (qk, sm, pv))
    groups = qk.count * (group // head_tile)
    # Test the upper/lower inequality per issued lane only if the bound can
    # exclude an element of this workload. Decode over a rebased cache can
    # therefore dispense with both comparisons.
    predicates = int(mask.key_interval(0, keys)[1] < keys) + int(mask.key_interval(queries - 1, keys)[0] > 0)
    for block in blocks:
        m = head_tile * (block.query_stop - block.query_start)
        n = block.key_stop - block.key_start
        if not n:
            return None, "a query has no valid keys in the declared attention extent"
        actions = _joined_tile(m, n, qk.k, pv.n, rows, columns, tuple(home_roles),
                               tuple(sorted(bits.items())), convert, psums, budget.bytes_per_bank, bool(predicates))
        traffic, boundary, ingress = {}, {}, defaultdict(float)
        entry_roles = []
        entry_branch = "Cast" + convert[0] if convert else "QK"
        resident_reads = defaultdict(float)
        work = defaultdict(float)
        panel_macs = float()
        for (branch, component, role, verb), count in actions.items():
            if not count:
                continue
            slot = qk_slot if branch == "QK" else pv_slot if branch == "PV" else sm_slot
            if branch.startswith("Cast"):
                slot = 0
            stage = ops[slot].name
            if component == "Engine":
                kind = "Mac" if branch in ("QK", "PV") else "Vector"
                if kind == "Mac":
                    panel_macs += count
                counts[stage, kind, "compute", "", branch if kind == "Vector" else verb, "operations"] += groups * count
                if branch in ("QK", "PV", "Normalize") or branch.startswith("Cast"):
                    work[stage] += count
                continue
            tier = levels.get(component)
            storage = ("resident" if component.startswith("Home") else
                       "register" if component == "Register" else "workspace")
            counts[stage, tier or component, storage, role, verb, "bits"] += groups * count
            if storage == "resident" and verb == "read":
                resident_reads[role] += count / 8
                if branch == entry_branch:
                    entry_roles.append(role)
            if component == "Register" and verb == "write":
                stationary += groups * count / bits[role]
            if branch in ("PV", "QK") and verb == "read" and component != "Register":
                a, b = ("Q", "K") if branch == "QK" else ("P", "V")
                a_src = "Fold" if a == "Q" and "Q" not in convert and n > columns else (
                    "Scratch" if a in convert or a == "P" else None)
                if ((role == a + ("Wide" if a in convert else "") and (component == a_src or a_src is None))
                        or role == b + ("Wide" if b in convert else "")):
                    ingress[stage] += count / 8
            if tier is None:
                continue
            ledgers = [(traffic, role, 1), (accesses[slot], operands[role], groups)]
            if storage == "resident":
                ledgers.append((boundary.setdefault(slot, {}), role, 1))
            for ledger, key, scale in ledgers:
                line = ledger.setdefault(tier, {}).setdefault(key, LevelTraffic())
                if verb == "read":
                    line.read_bytes += count * scale / 8
                else:
                    line.write_bytes += count * scale / 8

        cycles = {}
        for op, cols, inner in ((qk, n, qk.k), (pv, pv.n, n)):
            col_folds, red_folds = math.ceil(cols / columns), math.ceil(inner / rows)
            runs = col_folds * red_folds
            if unit.fold_pipelining == "none":
                time = col_folds * red_folds * (m + load + fill)
            elif unit.fold_pipelining == "double_buffered":
                time = col_folds * red_folds * max(m + fill, load)
            else:
                period = red_folds * max(m, load)
                needed = min(col_folds, 1 + math.ceil(fill / period))
                runs = 1 if red_folds == 1 or stripes[op.name] >= needed else math.ceil(col_folds / stripes[op.name])
                time = col_folds * period + runs * fill
            if op.name in waits:        # the larger of the time without waiting, drains included, and the chain of waits
                shared = fills[op.name]
                time = max(time, waits[op.name].cycles + shared - (cycles[qk.name] if shared else 0))
            edge_demands[op.name].append((runs, 0, groups))
            cycles[op.name] = time
            loads += groups * col_folds * red_folds
        for op in ops:
            demands[op.name].append((cycles.get(op.name, work[op.name]), ingress[op.name], groups))
            issued[op.name] += work[op.name] * groups
        panel_list.append(Panel(m, n, groups, sum(cycles.values()), sum(ingress.values()), traffic,
                                dict(resident_reads), boundary, tuple(dict.fromkeys(entry_roles)), panel_macs,
                                arithmetic_entry_roles=("Q", "K"), array_input_roles=("Q", "K", "V")))

    totals = {op.name: _wave_totals(demands[op.name], unit.count) for op in ops}
    actions = tuple(NativeAction(component, storage, role or None, verb, amount, measure, stage)
                    for (stage, component, storage, role, verb, measure), amount in sorted(counts.items()))
    compulsory = attention_backing_bytes(qk, sm, pv, homes, bits, operands, actions)
    schedule = AttentionSchedule(qk.count * group, queries, keys, mask.mask, mask.query_offset, blocks,
                                 compulsory, group, mask.key_offset, mask.window,
                                 cache_row_bytes={"K": qk.k * bits["K"] / 8, "V": pv.n * bits["V"] / 8})
    plan = TilePlan(tile={"query": tile, "key": key_tile, "head": head_tile},
                    grid={"query": len(blocks), "key": math.ceil(keys / key_tile), "head": groups},
                    operands=operands, native_actions=actions, lifetimes=tuple(live),
                    reserved_bytes={local.name: sum(part.bytes_per_bank for part in live) * budget.bank_slots},
                    active_banks=min(unit.count, len(blocks) * groups),
                    waves=math.ceil(len(blocks) * groups / unit.count), stationary_loads=loads,
                    native_stationary_values=stationary, panels=tuple(panel_list),
                    ingress_bytes=sum(p.ingress_bytes * groups for p in panel_list),
                    ingress_wave_bytes=sum(t[1] for t in totals.values()), attention_schedule=schedule)
    members = []
    useful = qk.count * group * _pairs(mask, 0, queries, keys)
    sum_adds = {qk.name: sum(p.repetitions * p.rows * p.columns for p in panel_list) * (math.ceil(qk.k / rows) - 1),
                pv.name: sum(p.repetitions * p.rows * pv.n * (math.ceil(p.columns / rows) - 1) for p in panel_list)}
    depths = {qk.name: math.ceil(qk.k / rows) - 1,
              pv.name: max((math.ceil(p.columns / rows) - 1 for p in panel_list), default=int())}
    for op, access in zip(ops, accesses):
        vector = op.kind == "vector"
        bank_time = totals[op.name][0]
        kwargs = {}
        if vector:
            # Folded array panels issue complete rectangles. The score pass
            # applies the logical mask, replacing inactive scores by -infinity.
            # Maximum, exponential, sum and normalization then traverse the panel.
            useful_count = useful if op is sm else op.vector_ops["convert"]
            kwargs["issued_vector_ops"] = {cls: count * issued[op.name] / useful_count
                                           for cls, count in op.vector_ops.items()}
            if op is sm:
                kwargs["issued_vector_ops"]["compare"] += predicates * issued[op.name]
                if added := _closing_additions(waits.get(pv.name), panel_list, pv.n):
                    kwargs["issued_vector_ops"]["add"] = kwargs["issued_vector_ops"].get("add", 0.0) + added
        edges = _wave_totals(edge_demands[op.name], unit.count)[0] if not vector else None
        members.append(MappingResult(0 if vector else bank_time, 0, accesses=access,
                                      pipeline_edges=(edges * fill, edges, unit.array_edge_basis) if edges is not None else None,
                                      model="AccelForge joined attention", issued_macs=None if vector else issued[op.name],
                                      partial_sum_adds=sum_adds.get(op.name),
                                      partial_sum_depth=depths.get(op.name),
                                      compute_fmt=working if op is sm else op.compute_fmt,
                                      bank_work=bank_time / issued[op.name] if vector else None, **kwargs))
    return GroupMapping(plan, tuple(members), tuple(generated)), None

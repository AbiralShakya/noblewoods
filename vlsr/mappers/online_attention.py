"""Online softmax and weighted-value accumulation within one compute bank."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from itertools import groupby
import math

from vlsr.ir import FORMAT_BITS
from vlsr.weight_arrival import load_cycles
from vlsr.mappers import online_stripes, score_buffers, sum_readback
from vlsr.mappers.accelforge import _local_sram
from vlsr.mappers.attention import (
    PARTIAL_ATTENTION, OnlineTilePass, _blocks, _joined_tile, attention_backing_bytes, bind_attention,
)
from vlsr.mappers.base import (
    ONLINE_STATE_SLOTS, AttentionSchedule, BufferLifetime, CapacityError, GroupMapping, LevelTraffic,
    MappingResult, NativeAction, OnlineKeyRun, OnlineKeyTile, OnlineStateBinding, Panel, QueryBlock, TilePlan, level_capacity,
    wave_peak_sum,
)
from vlsr.mappers.timeloop import may_hold, partial_sum_bits


def _key_fragments(block, mask, keys, tile):
    """Issue only rows with a nonempty intersection with this key tile."""
    if block.query_start >= block.query_stop:
        return
    left, right = zip(*(mask.key_interval(q, keys) for q in range(block.query_start, block.query_stop)))
    for start in range(block.key_start, block.key_stop, tile):
        stop = min(block.key_stop, start + tile)
        # Both interval ends are nondecreasing in query order. Among the
        # intersecting queries, only a new starting tile or a finishing
        # boundary can change the state transition.
        first = bisect_right(right, start)
        end = bisect_left(left, stop)
        terminal = bisect_right(right, stop, first)
        while first < end:
            initial = left[first] // tile
            ordinal = start // tile - initial
            finishes = first < terminal
            limit = terminal if finishes else end
            after = bisect_left(left, (initial + 1) * tile, first + 1, min(end, limit))
            previous = (ordinal - 1) % ONLINE_STATE_SLOTS if ordinal else None
            yield OnlineKeyTile(block.query_start + first, block.query_start + after, start, stop,
                                previous is not None, finishes, previous, ordinal % ONLINE_STATE_SLOTS)
            first = after


def _paged_fragments(block, mask, keys, tile):
    """Walk the same online state across contiguous, nonmigrating homes."""
    intervals = {q: mask.key_interval(q, keys) for q in range(block.query_start, block.query_stop)}
    steps = dict.fromkeys(intervals, 0)
    for name, lower, upper in mask.key_ranges:
        lo, hi = max(lower, block.key_start), min(upper, block.key_stop)
        for start in range(lo, hi, tile):
            stop = min(start + tile, hi)
            active = []
            for q, (left, right) in intervals.items():
                if max(start, left) < min(stop, right):
                    step = steps[q]
                    active.append((q, step, right <= stop))
                    steps[q] += 1
            for (step, terminal), rows in groupby(active, key=lambda row: row[1:]):
                queries = [q for q, _, _ in rows]
                previous = (step - 1) % ONLINE_STATE_SLOTS if step else None
                fragment = OnlineKeyTile(queries[0], queries[-1] + 1, start, stop, bool(step), terminal,
                                         previous, step % ONLINE_STATE_SLOTS)
                yield name, fragment


def _decode_runs(block, mask, tile):
    """Collapse consecutive full tiles with identical actions for a single causal query."""
    ranges = mask.key_ranges or ((None, block.key_start, block.key_stop),)
    ordinal = 0
    for name, lower, upper in ranges:
        lo, hi = max(lower, block.key_start), min(upper, block.key_stop)
        if lo >= hi:
            continue
        count = math.ceil((hi - lo) / tile)
        first = int(ordinal == 0)
        groups = [(0, 1)] if first else []
        middle = count - first - 1
        if middle > 0:
            groups.append((first, middle))
        if not first or count > 1:
            groups.append((count - 1, 1))
        for index, repeats in groups:
            start = lo + index * tile
            stop = min(start + tile, hi)
            step = ordinal + index
            previous = (step - 1) % ONLINE_STATE_SLOTS if step else None
            fragment = OnlineKeyTile(block.query_start, block.query_stop, start, stop,
                                     bool(step), stop == block.key_stop, previous, step % ONLINE_STATE_SLOTS)
            yield name, fragment, repeats
        ordinal += count


def _lifetimes(local, budget, widths, conversions, reduction_depth, value_depth,
               queries, key_columns, columns, rows, psums, continued, cast_probability):
    granule_bits = budget.granule_bytes * 8

    def buffer(role, elements, bits, scope):
        bytes_per_bank = math.ceil(elements * bits / granule_bits) * budget.granule_bytes
        return BufferLifetime(local.name, role, bytes_per_bank, scope)

    live = [
        buffer("QHeld", queries * reduction_depth, widths["QHeld"], "query through final key fragment"),
        buffer("S", queries * key_columns, widths["S"], "QK through mask and scale"),
        buffer("Scaled", queries * key_columns, widths["Scaled"], "masked score through exponential"),
        buffer("E", queries * key_columns, widths["E"], "local unnormalized weights through PV"),
    ]
    if cast_probability:
        live.append(buffer("P", queries * key_columns, widths["P"], "converted local weights through PV"))
    for role, depth in (("K", reduction_depth), ("V", value_depth)):
        if role in conversions:
            held = role + "Wide"
            live.append(buffer(held, key_columns * depth, widths[held], "converted operand through contraction"))
    state = {"CurrentMax": queries, "CurrentSum": queries, "CurrentOutput": queries * value_depth}
    if continued:
        state.update(PreviousMax=queries, TileMax=queries, PreviousSum=queries, TileSum=queries,
                     Alpha=queries, PreviousOutput=queries * value_depth, TileOutput=queries * value_depth)
    live.extend(buffer(role, count, widths[role], "online row state through update and output")
                for role, count in state.items())
    if reduction_depth > rows:
        live.append(buffer("score_accumulator", queries * min(key_columns, columns), psums["S"], "QK reduction folds"))
    if key_columns > rows:
        live.append(buffer("output_accumulator", queries * min(value_depth, columns), psums["O"], "PV reduction folds"))
    return score_buffers.shared(tuple(live))


def _fold_service(unit, queries, cols, inner, rows, columns, fmt):
    """Keep one partial-sum stripe and retire it before the next output fold."""
    col_folds, red_folds = math.ceil(cols / columns), math.ceil(inner / rows)
    fill = unit.fill_drain_cycles(fmt)
    load = load_cycles(unit, rows, fmt)
    drains = col_folds * red_folds
    if unit.fold_pipelining == "none":
        cycles = col_folds * red_folds * (queries + load + fill)
    elif unit.fold_pipelining == "double_buffered":
        cycles = col_folds * red_folds * max(queries + fill, load)
    else:
        drains = col_folds if red_folds > 1 else 1
        cycles = col_folds * red_folds * max(queries, load) + drains * fill
    return cycles, col_folds * red_folds, drains


def _vector_classes(predicates, scale_scores, convert_score, convert_output):
    operations_per_element = 1
    pointwise = {
        "compare": predicates,
        "mul": int(scale_scores),
        "convert": int(convert_score),
    }
    stages = {
        "Maximum": ("compare",), "MergeMax": ("compare",),
        "RescaleFactor": ("add", "exp"), "Exponential": ("add", "exp"),
        "Summation": ("reduce",), "MergeSum": ("fma",), "MergeOutput": ("fma",),
        "CastQ": ("convert",), "CastK": ("convert",), "CastV": ("convert",),
        "CastProbability": ("convert",), "NormalizeOutput": ("div",),
    }
    classes = {stage: dict.fromkeys(ops, operations_per_element) for stage, ops in stages.items()}
    classes.update(MaskAndScale=pointwise, ScoreScale=pointwise)
    classes["NormalizeOutput"]["convert"] = int(convert_output)
    return classes


def _add_native_traffic(ledger, name, role, verb, amount):
    slot = ledger.setdefault(name, {}).setdefault(role, LevelTraffic())
    if verb == "read":
        slot.read_bytes += amount
    elif verb == "write":
        slot.write_bytes += amount


def build_online_attention(ops, unit, hw, homes, local, budget, head_tile, key_tile, *, exchange=None):
    binding = bind_attention(ops)
    if binding is None:
        return None, "attention operands, reduction, or declared conversion do not match"
    operands, widths = binding
    qk, softmax, pv = ops[-3:]
    mask = softmax.softmax_reduction
    group = mask.query_heads_per_kv
    queries, keys = qk.m // group, mask.key_extent or softmax.n
    if exchange is not None and queries != 1:
        return None, "split-KV attention requires one query position per head"
    if not _local_sram(hw, local) or not all(may_hold(local, role) for role in ("A", "Z")):
        raise CapacityError(f"{softmax.name}: attention scratch needs compute-local SRAM with no routed or staged "
                            "path and support for inputs, outputs and accumulators")
    if any(homes[operands[role]] != local for role in ("S", "P")):
        return None, "attention intermediates must stay in the scratch tier"
    if any(not (left < right) for left, right in (mask.key_interval(q, keys) for q in range(queries))):
        return None, "a query has no valid keys in the declared attention extent"

    rows, physical_cols = unit.shape
    columns = physical_cols * unit.macs_per_pe_per_cycle[qk.compute_fmt]
    if rows < 1 or columns < 1 or not float(columns).is_integer():
        return None, "attention needs an integral active array width at its compute precision"
    columns = int(columns)
    if head_tile < 1 or group % head_tile or not 0 < key_tile <= keys:
        return None, "online attention requires a head cohort divisor and a key tile within the declared extent"
    working = mask.working_fmt or softmax.compute_fmt
    work_bits = int(FORMAT_BITS[working])
    psums = {role: int(max(widths[role], partial_sum_bits(unit, qk.compute_fmt, widths[role], None)))
             for role in ("S", "O")}
    home_formats = {access.tensor.name: access.tensor.fmt for op in ops for access in op.accesses}
    conversions = tuple(role for role in ("Q", "K", "V") if home_formats[operands[role]] != qk.compute_fmt)
    cast_probability = home_formats[operands["P"]] != working
    widths.update(dict.fromkeys(("Scaled", "E", "PreviousMax", "CurrentMax", "TileMax", "PreviousSum", "CurrentSum",
                                 "TileSum", "Alpha", "PreviousOutput", "CurrentOutput", "TileOutput"), work_bits))
    if exchange is not None:
        widths.update(dict.fromkeys(PARTIAL_ATTENTION, work_bits))
    widths["QHeld"] = int(FORMAT_BITS[qk.compute_fmt])
    for role in conversions:
        if role != "Q":
            widths[role + "Wide"] = int(FORMAT_BITS[qk.compute_fmt])
    names = set(homes)
    generated = []
    for role in sorted(widths.keys() - operands.keys()):
        name = f"{softmax.name}.{role}"
        while name in names:
            name += "."
        operands[role] = name
        names.add(name)
        generated.append((role, ops.index(softmax)))

    continued = exchange is None and (len(mask.key_ranges) > 1 or any(
        left // key_tile != (right - 1) // key_tile for left, right in
        (mask.key_interval(q, keys) for q in range(queries))))

    def live(query_tile):
        return _lifetimes(local, budget, widths, conversions, qk.k, pv.n, query_tile * head_tile, key_tile, columns,
                          rows, psums, continued, cast_probability)

    def size(buffers):
        return sum(buffer.bytes_per_bank for buffer in buffers)

    minimum = size(live(1))
    if minimum > budget.bytes_per_bank:
        raise CapacityError(f"{softmax.name}: online attention needs {minimum:g} B per bank alongside resident and "
                            f"staging storage; only {budget.bytes_per_bank:g} B free in {local.name}")
    lo = 1
    hi = queries
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if size(live(mid)) <= budget.bytes_per_bank:
            lo = mid
        else:
            hi = mid - 1
    query_tile = lo if lo == queries or lo < rows else lo // rows * rows
    reservations = live(query_tile)
    stripes = {}
    if online_stripes.enabled(unit):        # opt-in: see that module
        stripes, inflight = online_stripes.reserve(unit, local, budget, reservations, (
            (qk, psums["S"], key_tile, qk.k), (pv, psums["O"], pv.n, key_tile)), query_tile * head_tile, rows, columns)
        reservations += inflight

    waiting = sum_readback.counted() and unit.fold_pipelining == "pipelined"
    turn_stripes = {}
    if waiting:             # accuracy.sum_readback: stripes for the blocks of one key tile to take turns
        m, load_ = query_tile * head_tile, load_cycles(unit, rows, qk.compute_fmt)
        for op, psum, cols, inner in ((qk, psums["S"], key_tile, qk.k), (pv, psums["O"], pv.n, key_tile)):
            stripe = math.ceil(m * min(cols, columns) * psum / (8 * budget.granule_bytes)) * budget.granule_bytes
            held = stripes.get(op.name, 1)
            taken, added = sum_readback.per_array(math.ceil(inner / rows), math.ceil(cols / columns), max(m, load_), rows, op.compute_fmt,
                                                  stripe, held, budget.bytes_per_bank - size(reservations))
            turn_stripes[op.name] = held + added
            if added:
                reservations += (BufferLifetime(local.name, op.name + ".turns", added * stripe, "partial sums of blocks taking turns"),)
        # The next wave's scores fill this wave's gaps when both waves are in SRAM.
        two_waves = (qk.count * (group // head_tile) > unit.count
                     and 2 * size(reservations) * budget.bank_slots <= level_capacity(hw, local))

    def locate(cache):
        home_roles = []
        levels = {"Scratch": local.name, "Fold": local.name}
        for i, tier in enumerate(hw.memory):
            roles = tuple(role for role in ("Q", "K", "V", "O")
                          if homes[cache if cache and role in ("K", "V") else operands[role]] == tier)
            if tier == exchange:
                roles = (*roles, *PARTIAL_ATTENTION)
            if roles:
                name = f"Home{i}"
                levels[name] = tier.name
                home_roles.append((name, int(8 * level_capacity(hw, tier)), roles))
        return tuple(home_roles), levels

    locations = {cache: locate(cache) for cache in (name for name, _, _ in mask.key_ranges)} if mask.key_ranges else {
        None: locate(None)}

    groups = qk.count * (group // head_tile)
    accesses = {op.name: {} for op in ops}
    counts = defaultdict(float)
    durations = {op.name: [] for op in (qk, pv)}
    edge_demands = {op.name: [] for op in (qk, pv)}
    matrix_ops = defaultdict(float)
    partial_sums = defaultdict(float)
    partial_sum_depths = defaultdict(int)
    vector_ops = {op.name: defaultdict(float) for op in ops if op.kind == "vector"}
    vector_panels = {name: [] for name in vector_ops}
    ingress_panels = {op.name: [] for op in (qk, pv)}
    total_loads = stationary_values = 0
    panels, blocks = [], []
    qk_owner, pv_owner, softmax_owner = qk.name, pv.name, softmax.name
    cast_owner = ops[0].name
    probability = "P" if cast_probability else "E"
    score_scale = "mul" in softmax.vector_ops
    convert_score = home_formats[operands["S"]] != working
    convert_output = home_formats[operands["O"]] != working
    characterized_vector = any(candidate.vector_instructions for candidate in hw.compute)
    cast_recipe = {}
    if characterized_vector:
        from vlsr.vector import conversion, scaled_conversion

        casts = {f"Cast{role}": (home_formats[operands[role]], qk.compute_fmt) for role in conversions}
        casts.update(CastProbability=(working, home_formats[operands["P"]]),
                     NormalizeOutput=(working, home_formats[operands["O"]]),
                     ScoreScale=(home_formats[operands["S"]], working),
                     MaskAndScale=(home_formats[operands["S"]], working))
        for branch, (source, result) in casts.items():
            cast_recipe[branch] = (scaled_conversion(softmax, source, result)
                                   if source in ("int4", "int8") and source != result
                                   else conversion(softmax, source, result))
    owners = {"QK": qk_owner, "PV": pv_owner, "HoldQuery": qk_owner,
              **dict.fromkeys(("CastQ", "CastK", "CastV"), cast_owner)}
    member_indices = {op.name: index for index, op in enumerate(ops)}

    if exchange is None:
        query_blocks = _blocks(mask, queries, keys, query_tile, key_tile)
    else:
        left, right = mask.key_interval(0, keys)
        query_blocks = (QueryBlock(0, queries, min(start + key_tile, right), 1, start)
                        for start in range(left, right, key_tile))
    for block in query_blocks:
        def signature(cache, fragment):
            start, stop = fragment.key_start, fragment.key_stop
            left = mask.key_interval(fragment.query_stop - 1, keys)[0]
            right = mask.key_interval(fragment.query_start, keys)[1]
            predicates = int(left > start) + int(right < stop)
            return (cache, head_tile * (fragment.query_stop - fragment.query_start), stop - start, predicates,
                    OnlineTilePass(fragment.continues, fragment.finishes, cast_probability, exchange is not None))

        compress = (queries == 1 and mask.mask == "causal" and not mask.key_offset and exchange is None
                    and not hw.meta.get("fabric", {}).get("wafer_stitch") and block.key_tiles > 64)
        if compress:
            spans = tuple(_decode_runs(block, mask, key_tile))
            terminal = spans[-1][1]
            runs = ((signature(cache, fragment), repeats) for cache, fragment, repeats in spans)
            page_tiles = sum(repeats for _, _, repeats in spans)
            blocks.append(replace(block, key_tiles=page_tiles,
                                  online_key_runs=tuple(OnlineKeyRun(tile, repeats, cache)
                                                        for cache, tile, repeats in spans)))
        else:
            if mask.key_ranges:
                fragments = tuple(_paged_fragments(block, mask, keys, key_tile))
            elif exchange is None:
                fragments = tuple((None, f) for f in _key_fragments(block, mask, keys, key_tile))
            else:
                fragments = ((None, OnlineKeyTile(block.query_start, block.query_stop, block.key_start, block.key_stop,
                                                  False, True, None, 0)),)
            terminal = fragments[-1][1]
            key_tiles = len({(fragment.key_start, fragment.key_stop) for _, fragment in fragments})
            blocks.append(replace(block, key_tiles=key_tiles, online_tiles=tuple(f for _, f in fragments)))
            runs = ((sig, sum(1 for _ in run)) for sig, run in
                    groupby(fragments, key=lambda pair: signature(*pair)))
        block_traffic, boundary = {}, {}
        edges = dict.fromkeys((qk.name, pv.name), 0)
        resident_reads = defaultdict(float)
        cycles, ingress = defaultdict(float), defaultdict(float)
        panel_macs = float()
        block_vector = {name: defaultdict(float) for name in vector_ops}
        for (cache, m, n, predicates, phase), repeats in runs:
            home_roles, levels = locations[cache]
            actions = _joined_tile(m, n, qk.k, pv.n, rows, columns, home_roles,
                                   tuple(sorted(widths.items())), conversions, tuple(psums.items()),
                                   budget.bytes_per_bank, bool(predicates), phase)
            vector_classes = _vector_classes(predicates, score_scale, convert_score, convert_output)
            for (branch, component, role, verb), amount in actions.items():
                if not amount:
                    continue
                count = amount * repeats
                owner = owners.get(branch, softmax_owner)
                if component == "Engine":
                    if branch == "HoldQuery" or branch.startswith("Export"):
                        # Copies are priced as transfers.
                        continue
                    matrix = branch in ("QK", "PV")
                    if matrix:
                        matrix_ops[owner] += count * groups
                        panel_macs += count
                    else:
                        for cls, per_element in vector_classes[branch].items():
                            if not per_element:
                                continue
                            if characterized_vector and cls == "convert":
                                for instruction in cast_recipe[branch]:
                                    block_vector[owner][instruction] += count * per_element
                            elif characterized_vector and cls == "compare" and branch in ("MaskAndScale", "ScoreScale"):
                                block_vector[owner]["int_compare"] += count * per_element
                                block_vector[owner]["select"] += count
                            else:
                                block_vector[owner][cls] += count * per_element
                    kind = "Mac" if matrix else "Vector"
                    counts[owner, kind, "compute", "", verb if matrix else branch, "operations"] += count * groups
                    continue

                tier = levels.get(component)
                external = component.startswith("Home")
                storage = ("resident" if external and role not in PARTIAL_ATTENTION else
                           "register" if component == "Register" else "workspace")
                counts[owner, tier or component, storage, role, verb, "bits"] += count * groups
                if storage == "resident" and verb == "read":
                    resident_reads[role] += count / 8
                if external:
                    _add_native_traffic(boundary.setdefault(member_indices[owner], {}), tier, role, verb, count / 8)
                if component == "Register" and verb == "write":
                    stationary_values += count * groups / widths[role]
                if branch in ("QK", "PV") and verb == "read" and component != "Register":
                    a, b = ("QHeld", "K") if branch == "QK" else (probability, "V")
                    if role in (a, b + ("Wide" if b in conversions else "")):
                        ingress[owner] += count / 8
                if tier is not None:
                    _add_native_traffic(block_traffic, tier, role, verb, count / 8)
                    target = cache if cache and role in ("K", "V") else operands[role]
                    _add_native_traffic(accesses[owner], tier, target, verb, count * groups / 8)

            filler = 0
            for op, cols, inner in ((qk, n, qk.k), (pv, pv.n, n)):
                tile_cycles, loads, drains = (
                    online_stripes.service(unit, m, cols, inner, rows, columns, op.compute_fmt, stripes[op.name])
                    if stripes else _fold_service(unit, m, cols, inner, rows, columns, op.compute_fmt))
                if waiting:
                    taken = sum_readback.turns(math.ceil(inner / rows), math.ceil(cols / columns),
                                               max(m, load_cycles(unit, rows, op.compute_fmt)), rows, op.compute_fmt,
                                               turn_stripes[op.name], filler if op is pv and two_waves else 0)
                    shared = filler if op is pv and two_waves else 0
                    tile_cycles = max(tile_cycles, taken.cycles + shared - (scores_ if shared else 0))
                    filler, scores_ = taken.cycles, tile_cycles
                    if op is pv and taken.sums > 1:
                        block_vector[softmax_owner]["add"] += repeats * (taken.sums - 1) * m * pv.n
                cycles[op.name] += repeats * tile_cycles
                edges[op.name] += repeats * drains
                total_loads += repeats * groups * loads
                depth = math.ceil(inner / rows) - 1
                partial_sums[op.name] += repeats * groups * m * cols * depth
                partial_sum_depths[op.name] = max(partial_sum_depths[op.name], depth)

        for op in (qk, pv):
            durations[op.name].append((cycles[op.name], groups))
            edge_demands[op.name].append((edges[op.name], groups))
            ingress_panels[op.name].append((ingress[op.name], groups))
        for name, classes in block_vector.items():
            vector_panels[name].append(classes)
            for cls, amount in classes.items():
                vector_ops[name][cls] += amount * groups
        # The last key fragment releases output after its local vector suffix.
        final_elements = (terminal.query_stop - terminal.query_start) * head_tile * pv.n
        suffix = {"div": final_elements} if exchange is None else {}
        if terminal.continues:
            suffix["fma"] = final_elements
        if exchange is None and convert_output:
            for instruction in cast_recipe["NormalizeOutput"] if characterized_vector else ("convert",):
                suffix[instruction] = final_elements
        panels.append(Panel(head_tile * (block.query_stop - block.query_start), block.key_stop - block.key_start,
                            groups, sum(cycles.values()), sum(ingress.values()), block_traffic, dict(resident_reads),
                            boundary_by_member=boundary, entry_roles=("Q",), issued_macs=panel_macs,
                            arithmetic_entry_roles=("Q", "K"), array_input_roles=("Q", "K", "V"),
                            post_array_member=member_indices[softmax_owner], post_array_ops=suffix))

    actions = tuple(NativeAction(component, storage, role or None, verb, amount, measure, stage)
                    for (stage, component, storage, role, verb, measure), amount in sorted(counts.items()))
    compulsory = attention_backing_bytes(qk, softmax, pv, homes, widths, operands, actions,
                                         hold_query=exchange is None, write_output=exchange is None)

    state_bindings = tuple(OnlineStateBinding("Previous" + state, "Current" + state)
                           for state in ("Max", "Sum", "Output"))
    schedule = AttentionSchedule(qk.count * group, queries, keys, mask.mask, mask.query_offset, tuple(blocks),
                                 compulsory, group, mask.key_offset, mask.window,
                                 "online" if exchange is None else "split_kv", state_bindings,
                                 cache_row_bytes={"K": qk.k * widths["K"] / 8, "V": pv.n * widths["V"] / 8})
    total_panels = len(blocks) * groups
    key_grid = max(block.key_tiles for block in blocks) if mask.key_ranges else math.ceil(keys / key_tile)
    plan = TilePlan(tile={"query": query_tile, "key": key_tile, "head": head_tile},
                    grid={"query": len(blocks), "key": key_grid, "head": groups},
                    operands=operands, native_actions=actions, lifetimes=reservations,
                    reserved_bytes={local.name: size(reservations) * budget.bank_slots},
                    active_banks=min(unit.count, total_panels), waves=math.ceil(total_panels / unit.count),
                    ingress_bytes=sum(panel.ingress_bytes * panel.repetitions for panel in panels),
                    ingress_wave_bytes=sum(wave_peak_sum(demands, unit.count) for demands in ingress_panels.values()),
                    stationary_loads=total_loads, native_stationary_values=stationary_values, panels=tuple(panels),
                    attention_schedule=schedule, shared_input_roles=("Q",) if exchange is not None and groups == 1 else ())
    members = []
    for op in ops:
        if op.kind == "matmul":
            edge_count = wave_peak_sum(edge_demands[op.name], unit.count)
            members.append(MappingResult(wave_peak_sum(durations[op.name], unit.count), 0,
                                         accesses=accesses[op.name], model="AccelForge online attention",
                                         partial_sum_adds=partial_sums[op.name],
                                         partial_sum_depth=partial_sum_depths[op.name],
                                         issued_macs=matrix_ops[op.name],
                                         pipeline_edges=(unit.fill_drain_cycles(op.compute_fmt) * edge_count,
                                                         edge_count, unit.array_edge_basis)))
        else:
            classes = vector_ops[op.name]
            busiest = {cls: wave_peak_sum(((panel.get(cls, 0), groups) for panel in vector_panels[op.name]), unit.count)
                       / count for cls, count in classes.items()}
            # Final output normalization replaces per-score divisions. Keep
            # declared useful work only where the online schedule issues it.
            floor = {cls: min(amount, classes[cls]) for cls, amount in op.vector_ops.items() if cls in classes}
            if characterized_vector:
                floor = dict(classes)
            members.append(MappingResult(0, 0, accesses=accesses[op.name], model="AccelForge online attention",
                                         compute_fmt=working if op is softmax else op.compute_fmt,
                                         issued_vector_ops=dict(classes), floor_vector_ops=floor,
                                         bank_work_by_class=busiest))
    return GroupMapping(plan, tuple(members), tuple(generated)), None

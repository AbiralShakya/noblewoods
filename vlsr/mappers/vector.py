"""Compile bank-local vector panels and count their operand traffic."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import groupby, zip_longest
import math

from vlsr.ir import Access, FORMAT_BITS, Tensor, VectorAccess
from vlsr.marginal_trace import ceil_beat, maximum, minimum
from vlsr.mappers.accelforge import (
    _NativeMappingRejected, _UNPRICED_ACTION, _UNPRICED_COMPONENT, _local_sram, _loop, _memory, _store, _tile_sizes,
)
from vlsr.mappers.base import (
    CapacityError, LevelTraffic, NativeAction, Panel, VECTOR_KINDS, class_value, selected_mapper_name,
)
from vlsr.mappers.timeloop import may_hold


@dataclass(frozen=True)
class VectorPlan:
    tile: dict
    loop_order: tuple
    banks: int
    waves: int
    accesses: dict
    cycles_by_unit: dict
    actions: tuple
    reserved_bytes: dict
    panel_runs: tuple = ()
    bank_local_buffers: tuple = ()
    bank_schedules: dict = field(default_factory=dict)

    def ordered_panels(self):
        for _ in range(self.panel_runs[1]):
            for pattern, repeats in self.panel_runs[0]:
                if len(pattern) == 1:
                    panel, = pattern
                    yield replace(panel, repetitions=panel.repetitions * repeats)
                else:
                    for _ in range(repeats):
                        yield from pattern


def bind_rotary_tables(workload, hardware, mapper, mapper_options, stack, *, resident_inputs=None):
    """Materialize declared model coefficient tables for mapped rotary calls."""
    if (mapper_options or {}).get("coverage") != "all" or stack is not None:
        return workload
    if not any(unit.kind in VECTOR_KINDS and not unit.direct_rate and unit.freq_ghz
               and selected_mapper_name(mapper, hardware, unit, "vector") == "accelforge"
               for unit in hardware.compute):
        return workload
    if not any(op.rotary_table is not None and op.vector_schedule is None for op in workload.ops):
        return workload
    tensors = workload.tensors()
    tables = {}
    operations = []
    for op in workload.ops:
        table = op.rotary_table
        if table is None or op.vector_schedule is not None:
            operations.append(op)
            continue
        count = len(table.heads)
        rows, tail = divmod(op.m, sum(table.heads))
        # The bound per-position table replaces the generic coefficient read the builder attaches.
        operands = tuple(a for a in op.accesses if a.tensor.cls != "weight")
        if (tail or not rows or rows % table.queries_per_sequence or len(operands) != count * 2
            or any(a.tensor != z.tensor or a.read_bytes != z.write_bytes
                   for a, z in zip(operands, operands[count:]))):
            operations.append(op)
            continue
        packed = [a.read_bytes * 8 / (rows * FORMAT_BITS[a.tensor.fmt]) for a in op.accesses[:count]]
        row_bytes = op.n * FORMAT_BITS[op.compute_fmt] / 8
        if any(not float(width).is_integer() or width < heads * op.n
               for width, heads in zip(packed, table.heads)) or not float(row_bytes).is_integer():
            operations.append(op)
            continue
        original = workload.operation_origins.get(op.name)
        namespace = op.name[:-len(original)].rstrip(".").rsplit(".", 1)[0] + "." if original else ""
        position_count = table.queries_per_sequence
        end = table.first_position + position_count
        name = f"{namespace}{original or op.name}.coefficients[{table.first_position}:{end}]"
        if name not in tables:
            base = name
            while name in tensors:
                name = f"{name}.table"
            if resident_inputs is not None and name not in resident_inputs:
                operations.append(op)
                continue
            coefficient = tables[base] = Tensor(name, "weight", int(position_count * row_bytes), op.compute_fmt,
                                                rotary_position_range=(table.first_position, end))
            tensors[name] = coefficient
        else:
            coefficient = tables[name]
        per_sequence = ({"group_indices": table.queries_per_sequence, "group_stride_bytes": 0}
                        if rows > table.queries_per_sequence else {})
        bindings = [VectorAccess(i, "read", "m", int(width)) for i, width in enumerate(packed)]
        bindings.extend(VectorAccess(count + i, "write", "m", int(width)) for i, width in enumerate(packed))
        bindings.append(VectorAccess(count * 2, "read", "m", op.n, **per_sequence))
        conversions = sum(2 * heads * rows * op.n for a, heads in zip(op.accesses[:count], table.heads)
                          if a.tensor.fmt != op.compute_fmt)
        instructions = {**op.vector_ops, **({"convert": conversions} if conversions else {})}
        operations.append(replace(op, m=rows, accesses=(*operands, Access(coefficient, rows * row_bytes)),
                                  vector_ops=instructions, flops=op.flops + conversions, vector_schedule="rotary",
                                  vector_accesses=tuple(bindings), vector_extra_accesses=()))
    return replace(workload, ops=operations)


def _operands(op, homes):
    out = []
    bindings = {(a.index, a.direction): a for a in op.vector_accesses}
    for index, access in enumerate(op.accesses):
        if access.operand_bytes is not None:
            return None
        width = FORMAT_BITS[access.tensor.fmt]
        if not float(width).is_integer():
            return None
        for verb, size in (("read", access.read_bytes), ("write", access.write_bytes)):
            if not size:
                continue
            operand = bindings.pop((index, verb), None)
            if operand is None:
                return None
            projection = "" if operand.projection == "scalar" else operand.projection
            bits = width if operand.packed_fmt is None else FORMAT_BITS[operand.packed_fmt]
            packed_width = int(bits) * operand.values_per_index
            points = op.count * math.prod(getattr(op, axis) for axis in projection)
            if size * 8 != points * packed_width:
                return None
            home = homes[access.tensor.name]
            end = max(start + count for start, count in operand.byte_ranges(points, packed_width / 8))
            if end > access.tensor.bytes:
                from vlsr.mapping_control import MappingControlError

                raise MappingControlError(f"op {op.name!r}.vector_accesses {verb} {index} of {access.tensor.name!r} "
                                          f"ends at {end:g} B beyond its {access.tensor.bytes:g} B extent")
            # Row outputs are reductions. A write across independent tiles must
            # never duplicate or silently overwrite a broadcast destination.
            if verb == "write" and projection not in ("m", "mn"):
                return None
            out.append((access.tensor.name, home.name, packed_width, projection, verb, size))
    return None if bindings else out


@lru_cache
def _tile_actions(m, n, order, operands):
    from accelforge.frontend import arch, mapping
    from accelforge.frontend.spec import Spec
    from accelforge.frontend.workload import Workload
    from accelforge.model.main import InvalidMappingError
    from vlsr.mappers.accelforge import _native_mapping_workers

    shapes = {"m": m, "n": n}
    widths = {role: width for role, width, _, _ in operands}
    tensors = [dict(name=role, projection=list(projection), output=verb == "write")
               for role, _, projection, verb in operands]
    ranks = {axis for _, _, projection, _ in operands for axis in projection}
    compute = arch.Compute(name="Vector", actions=[dict(name="compute", **_UNPRICED_ACTION)],
                           **_UNPRICED_COMPONENT)
    spec = Spec(
        arch=arch.Arch(nodes=[_memory("Home", math.inf), compute]),
        mapping=mapping.Mapping(nodes=[_store("Home", widths), *(_loop(axis, 1) for axis in order if axis in ranks),
                                       mapping.Compute(einsum="Panel", component="Vector")]),
        workload=Workload(bits_per_value=widths, einsums=[dict(name="Panel", tensor_accesses=tensors)],
                          iteration_space_shape={axis: f"0 <= {axis} < {extent}" for axis, extent in shapes.items()
                                                 if axis in ranks}),
    )
    spec.config.component_models = []
    spec.config.use_installed_component_models = False
    with _native_mapping_workers():
        try:
            result = spec.evaluate_mapping()
        except InvalidMappingError as exc:
            raise _NativeMappingRejected(f"AccelForge declined the vector panel ({exc})") from exc
        if any(amount > 1 for amount in result.resource_usage().values()):
            raise CapacityError("AccelForge vector panel exceeds the declared storage or fanout")
        return result.actions(per_einsum=True, per_tensor=True)


def vector_candidates(op, routes, hw, homes, budgets, constraint=None, addressed=(), allocation_names=None):
    if not all(type(size) is int and size > 0 for size in (op.m, op.n, op.count)):
        return (), "the vector operation has no rectangular row and column domain"
    reduction = op.softmax_reduction
    if op.vector_schedule is None and reduction and (reduction.mask == "none" or reduction.queries_per_head is not None):
        if len(op.accesses) == 2 and op.accesses[0].read_bytes and op.accesses[1].write_bytes:
            op = replace(op, n=reduction.key_extent or op.n, vector_schedule="softmax",
                         vector_accesses=(VectorAccess(0, "read", "mn"), VectorAccess(1, "write", "mn")))
    if op.vector_schedule is None:
        return (), "the operation does not declare index projections and an instruction schedule"
    operands = _operands(op, homes)
    if operands is None:
        return (), "an indexed operand disagrees with the declared access or lacks supported packing"
    if not any(operand[4] == "write" for operand in operands):
        return (), "the operation does not declare where its vector result is written"
    if len(routes) != 1:
        return (), "the instruction classes need a declared transfer between different vector units"
    if routes[0][0].direct_rate or not routes[0][0].freq_ghz:
        return (), "the vector unit has no clocked per-bank issue schedule"
    if op.vector_schedule == "copy" and (op.vector_ops or len(operands) != 2
        or [(o[2], o[3], o[4]) for o in operands] != [(operands[0][2], "mn", "read"),
                                                    (operands[0][2], "mn", "write")]):
        return (), "copy needs one same-width input and output and no arithmetic"
    rms = op.vector_schedule == "rms"
    softmax = op.vector_schedule == "softmax"
    row_copy = op.vector_schedule == "row_copy"
    rotary = op.vector_schedule == "rotary"
    row_reduce = op.vector_schedule == "row_reduce"
    tree_reduce = op.vector_schedule == "tree_reduce"
    packed = op.vector_schedule == "packed_pointwise"
    if packed:
        # Widen in reverse physical address order, so each wider write can
        # only overwrite packed values that have already been read.
        reads = [operand for operand in op.vector_accesses if operand.packed_fmt is not None]
        direction = [(r[0], r[2], r[3], r[4]) for r in operands]
        if (op.count != 1 or len(reads) != 1 or op.vector_ops.get("convert") != op.m * op.n
            or tuple(item[2:] for item in direction) != (("m", "read"), ("mn", "read"), ("mn", "write"))
            or direction[1][0] != direction[2][0]
            or direction[1][1] >= direction[2][1]
            or any(binding.offset_bytes or binding.wrap_bytes for binding in op.vector_accesses)):
            return (), "packed_pointwise needs one complete contiguous widening tile with row inputs"
        source, = reads
        sink = next(binding for binding in op.vector_accesses if binding.direction == "write")
        read_width, write_width = direction[1][1] / 8, direction[2][1] / 8
        if source.group_indices != sink.group_indices:
            return (), "the widening write must preserve the source index order"
        before = source.byte_ranges(op.m * op.n, read_width)
        after = sink.byte_ranges(op.m * op.n, write_width)
        if (tuple((start / read_width, size / read_width) for start, size in before) !=
            tuple((start / write_width, size / write_width) for start, size in after)
            or any(start != prior for prior, (start, _) in zip(
                (0, *(base + size for base, size in sorted(before))), sorted(before)))):
            return (), "the widening operand must cover one contiguous allocation without a permutation"
    mask_widths = ()
    if rotary:
        reads = [o for o in op.vector_accesses if o.direction == "read"]
        writes = [o for o in op.vector_accesses if o.direction == "write"]
        heads = op.rotary_table.heads if op.rotary_table else (1,)
        result_count = len(heads)
        points = op.m * op.n * op.count
        converts = sum(points * h for h, read, write in zip(heads, reads, writes)
                       for binding in (read, write) if op.accesses[binding.index].tensor.fmt != op.compute_fmt)
        expected = {"rotate": points * sum(heads), **({"convert": converts} if converts else {})}
        if (len(reads) != result_count + 1 or len(writes) != result_count or op.n % 2
            or any(o.projection != "m" for o in op.vector_accesses)
            or any(r.values_per_index < op.n * h or r.values_per_index != w.values_per_index
                   for h, r, w in zip(heads, reads, writes))
            or reads[-1].values_per_index != op.n or op.accesses[reads[-1].index].tensor.fmt != op.compute_fmt
            or any(op.accesses[reads[-1].index].tensor == op.accesses[w.index].tensor for w in writes)
            or op.vector_ops != expected):
            return (), "rotary needs complete input and output heads and one packed cos/sin pair per rotated pair"
    if row_reduce:
        points = op.m * (op.n - 1) * op.count
        if ([(o[3], o[4]) for o in operands] != [("mn", "read"), ("m", "write")]
            or any(access.values_per_index != 1 for access in op.vector_accesses)
            or any(access.tensor.fmt != op.compute_fmt for access in op.accesses)
            or op.n < 2 or op.vector_ops not in ({"reduce": points}, {"compare": points})):
            return (), "row reduction needs one full-width input and one same-format sum or maximum per row"
    if tree_reduce:
        projections = [(o[3], o[4]) for o in operands]
        carry = ("m", "read") in projections
        points = op.m * (op.n - 1 + carry) * op.count
        if (projections not in ([("mn", "read"), ("m", "write")],
                                [("mn", "read"), ("m", "read"), ("m", "write")])
            or any(access.values_per_index != 1 for access in op.vector_accesses)
            or any(access.tensor.fmt != op.compute_fmt for access in op.accesses)
            or points <= 0 or op.vector_ops != {"compare": points}):
            return (), "tree maximum needs full same-format rows, an optional maximum carry and one result per row"
    if row_copy:
        reads = [operand for operand in op.vector_accesses if operand.direction == "read"]
        writes = [operand for operand in op.vector_accesses if operand.direction == "write"]
        if (len(reads) != 2 or len(writes) != 1 or any(o.projection != "m" for o in op.vector_accesses)
            or sum(o.values_per_index for o in reads) != op.n or writes[0].values_per_index != op.n):
            return (), "row copy needs two input views and one matching packed output"
        output = op.accesses[writes[0].index].tensor.fmt
        converted = sum(o.values_per_index for o in reads if op.accesses[o.index].tensor.fmt != output)
        expected = {"convert": op.m * converted * op.count} if converted else {}
        if op.vector_ops != expected:
            return (), "row copy instruction counts must match the destination format conversion"
    if rms:
        rows = op.m * op.count
        points = rows * op.n
        if (op.vector_ops != {"mul": 3 * points, "reduce": points, "rsqrt": rows}
            or [(o[3], o[4]) for o in operands] != [("mn", "read"), ("n", "read"), ("mn", "write")]):
            return (), "RMS normalization needs full rows, a column scale, a full-row result and typed arithmetic"
    elif softmax:
        points = op.m * op.n * op.count
        if reduction is not None and reduction.mask != "none":
            queries = reduction.queries_per_head or op.m
            if op.m % queries or reduction.key_extent not in (None, op.n):
                return (), "standalone masked softmax needs whole query groups and the full physical key extent"
            widths = [stop - start for start, stop in (reduction.key_interval(i, op.n) for i in range(queries))]
            if not all(widths):
                return (), "standalone masked softmax requires a visible key in every query row"
            mask_widths = widths * (op.m // queries)
            points = sum(mask_widths) * op.count
        expected = dict.fromkeys(("compare", "add", "exp", "reduce", "div"), points)
        if "mul" in op.vector_ops:
            expected["mul"] = points
        inputs = [op.accesses[a.index] for a in op.vector_accesses if a.direction == "read"]
        outputs = [op.accesses[a.index] for a in op.vector_accesses if a.direction == "write"]
        if (len(inputs) == len(outputs) == 1 and outputs[0].tensor.fmt != op.compute_fmt):
            expected["convert"] = points
        # Or normalize with one reciprocal per row plus a scale and a normalization multiply per point. One
        # multiply per point with a per-row reciprocal is ambiguous (scale without normalization) and rejected,
        # matching mappers.attention.bind_attention.
        reciprocal = {**expected, "div": op.m * op.count, "mul": 2 * points}
        if (reduction is None or reduction.working_fmt not in (None, op.compute_fmt)
            or op.vector_ops not in (expected, reciprocal)
            or [(o[3], o[4]) for o in operands] != [("mn", "read"), ("mn", "write")]
            or inputs[0].tensor.fmt != op.compute_fmt):
            return (), "standalone softmax needs complete declared rows with typed max, exp, sum, normalization and cast"
    elif not (row_copy or row_reduce or tree_reduce or rotary) and (
        op.softmax_reduction or "reduce" in op.vector_ops or any(
        proj != "mn" and verb == "write" for _, _, _, proj, verb, _ in operands
    )):
        return (), "a reduction needs a declared row schedule and live state"
    if op.vector_schedule in ("pointwise", "packed_pointwise"):
        counts = op.vector_ops.values()
        unit, sub = routes[0]
        if not op.vector_ops and op.flops and unit.vector_instructions:
            from vlsr.vector import instructions

            counts = tuple(op.flops * count for count in instructions(sub, unit, "flop").values())
        if any(not float(amount / (op.m * op.n * op.count)).is_integer() for amount in counts):
            return (), "the pointwise schedule needs a whole number of instructions per index"

    pins = dict(constraint.tile) if constraint else {}
    if "k" in pins or (constraint and (constraint.dataflow or constraint.array is not None)):
        return (), "vector panels use m/n tiling and a vector unit"
    if any(size > getattr(op, axis) for axis, size in pins.items()):
        return (), "the tile exceeds the operation's iteration domain"
    if packed and pins.get("m", op.m) != op.m:
        return (), "in-place widening needs a complete m extent in one panel"
    full_rows = rms or softmax or row_copy or rotary or row_reduce or tree_reduce or packed
    if full_rows and pins.get("n", op.n) != op.n:
        return (), "the row schedule needs a complete n extent in each panel"
    orders = [candidate for candidate in (("m", "n"), ("n", "m"))
              if constraint is None or constraint.accepts_order(candidate)]
    if not orders:
        return (), "vector panels need a compatible relative order of m and n"
    banks = routes[0][0].count
    sizes_m = {op.m} if packed else {pins["m"]} if "m" in pins else {1, math.ceil(op.m / banks), op.m}
    sizes_n = {op.n} if full_rows else {pins["n"]} if "n" in pins else {math.ceil(op.n / banks), op.n}
    levels = [(None, None)]
    if rms or softmax or row_reduce or tree_reduce:
        levels = [(level, budgets[level.name]) for level in hw.memory
                  if level.name in budgets and _local_sram(hw, level) and may_hold(level, "Z")]
        if not levels:
            return (), "row reduction needs reachable SRAM for its retained state"
    shapes = tuple((f"T{i}", width, proj, verb) for i, (_, _, width, proj, verb, _) in enumerate(operands))
    physical = bool(hw.meta.get("floorplan_branches") or hw.meta.get("fabric", {}).get("wafer_stitch"))
    if allocation_names is None:
        allocation_names = homes
    candidates = []
    reason = None
    for tile_m in sorted(sizes_m):
        for tile_n in sorted(sizes_n):
            for loop_order in orders:
                for workspace, budget in levels:
                    try:
                        candidates.append(_plan(op, routes, operands, shapes, tile_m, tile_n, loop_order, banks,
                                                workspace, budget, mask_widths, allocation_names, addressed,
                                                physical and not addressed))
                    except (CapacityError, _NativeMappingRejected) as exc:
                        reason = str(exc)
    return candidates, reason


def _row_panels(rows, tile, mask_widths):
    if not mask_widths:
        yield from ((extent, repeats, None) for extent, repeats in _tile_sizes(rows, tile))
        return
    panels = (mask_widths[start:start + tile] for start in range(0, rows, tile))
    for panel, repeats in groupby(panels):
        yield len(panel), sum(1 for _ in repeats), panel


def _pair_levels(width):
    """An unpaired value carries directly to the next level."""
    while width > 1:
        pairs, odd = divmod(width, 2)
        yield pairs
        width = pairs + odd


def _panel_blocks(op, tile_m, tile_n, order, mask_widths):
    rows = tuple(_row_panels(op.m, tile_m, mask_widths))
    columns = tuple((n, repeats) for n, repeats in _tile_sizes(op.n, tile_n) if repeats)
    if order == ("m", "n"):
        return tuple((tuple((m, n, visible, nr) for n, nr in columns), mr) for m, mr, visible in rows)
    return tuple((tuple((m, n, visible, mr) for m, mr, visible in rows), nr) for n, nr in columns)


def _panel_wave_cycles(blocks, instances, banks):
    """Accumulate successive bank waves, skipping periodic repeats."""
    total, occupied, peak = 0, 0, 0

    def issue(cycles, count):
        nonlocal total, occupied, peak
        if occupied:
            fill = min(banks - occupied, count)
            occupied += fill
            count -= fill
            peak = max(peak, cycles)
            if occupied == banks:
                total += peak
                occupied, peak = 0, 0
        whole, tail = divmod(count, banks)
        total += whole * cycles
        if tail:
            occupied, peak = tail, cycles

    def repeat(body, count):
        nonlocal total
        seen = {}
        while count:
            state = occupied, peak
            if state in seen:
                prior, cost = seen[state]
                copies, count = divmod(count, prior - count)
                total += copies * (total - cost)
                if not count:
                    break
            seen[state] = count, total
            body()
            count -= 1

    def instance():
        for demands, count in blocks:
            def panel_row():
                for cycles, length in demands:
                    issue(cycles, length)
            repeat(panel_row, count)

    repeat(instance, instances)
    return total + peak


def _workspace_traffic(schedule, rows, cols, state_bytes, scaled):
    row = rows * state_bytes
    if schedule == "tree_reduce":
        comparisons = cols - 1
        return {"tree": LevelTraffic(row * (comparisons + comparisons + 1), row * (cols + comparisons))}
    if schedule == "row_reduce":
        return {"accumulator": LevelTraffic(row * cols, row * cols)}
    if schedule == "softmax":
        traffic = {"row_max": LevelTraffic(row, row), "row_sum": LevelTraffic(row, row),
                   "shifted_exp": LevelTraffic(row * cols, row * cols)}
        if scaled:
            traffic["scaled_scores"] = LevelTraffic(row * cols, row * cols)
        return traffic
    return {"inverse_rms": LevelTraffic(row, row)}


def _lane_casts(op, unit):
    """Per-word cast instructions of each operand on an instruction bank, or None when its words need none."""
    if not getattr(unit, "vector_instructions", None):
        return None
    from vlsr.vector import stores_through_lane_casts, word_casts

    if not stores_through_lane_casts(op, unit):
        return None
    accesses = {access.tensor.name: access for access in op.accesses}
    return {(name, verb): (word_casts(op, accesses[name], verb), FORMAT_BITS[accesses[name].tensor.fmt])
            for name, verb in {(a.tensor.name, verb) for a in op.accesses
                               for verb, size in (("read", a.read_bytes), ("write", a.write_bytes)) if size}}


def _conversion_phases(op, split_boundary):
    """Per-conversion issue work and dependent recipes at each side of the arithmetic."""
    from vlsr.vector import conversion, conversion_mix, scaled_conversion

    mixes = conversion_mix(op)
    total = sum(amount for _, _, amount, _ in mixes)
    groups = defaultdict(list)
    for source, result, amount, scale in mixes:
        if not amount:
            continue
        direction = "arithmetic"
        if split_boundary:
            if source != op.compute_fmt == result:
                direction = "read"
            elif source == op.compute_fmt != result:
                direction = "write"
        recipe = (scaled_conversion if scale else conversion)(op, source, result)
        groups[direction].append((amount / total, recipe))
    phases = {}
    for direction, streams in groups.items():
        instructions = defaultdict(float)
        for share, recipe in streams:
            for opcode in recipe:
                instructions[opcode] += share
        phases[direction] = (sum(share for share, _ in streams), dict(instructions),
                             tuple(recipe for _, recipe in streams if recipe))
    return phases


def _bank_phase_terms(unit, work, fmt, direction):
    """Issue reservation, retirement tail, the dependent path and the batch span."""
    from vlsr.vector import instruction_latency, instruction_stream_cycles
    from vlsr.vector_recipes import steps_for

    issue, tail, span = 0, 0, 0
    paths = {}
    stores = []
    for opcode, amount in work.items():
        if not amount:
            continue
        recipe = steps_for(opcode, unit.vector_instructions) if opcode not in unit.vector_instructions else None
        steps = tuple(step[1] for step in recipe) if recipe else (opcode,)
        for step in steps:
            if step not in unit.vector_rates or step not in unit.vector_instructions:
                raise _NativeMappingRejected(f"{unit.name} has no characterized issue and retirement for {step}")
            occupied, completion = instruction_stream_cycles(unit, step, amount, 1, fmt)
            issue += occupied
            # Result retirement can precede the end of the final issue interval.
            tail = completion - occupied
            span = maximum(span, completion - unit.vector_instructions[step])
        paths[opcode] = instruction_latency(unit, opcode)
        if direction == "write" and opcode != "mul":
            stores.append(tail)
    # Scaling an integer word depends on its widening cast on read, and precedes narrowing on write.
    scaling = paths.pop("mul", 0) if direction != "arithmetic" else 0
    int_casts = {"int4_to_float", "int8_to_float", "float_to_int4", "float_to_int8"}
    dependent = max((cycles + (scaling if opcode in int_casts else 0) for opcode, cycles in paths.items()), default=0)
    return issue, minimum(stores, default=tail), dependent, span


def _rms_row_completion(unit, phases, fmt, rows):
    """Bound the completion of a row before and after its inverse RMS is available."""
    elapsed, issue, latency, span, completion = 0, 0, 0, 0, 0
    for direction, phase, repeats, logical in phases:
        per_row = phase if rows == 1 else {opcode: count / rows for opcode, count in phase.items()}
        busy, tail, dependent, spread = _bank_phase_terms(unit, per_row, fmt, direction)
        if logical:
            kind, count, _ = logical
            rate = class_value(unit.vector_rates, kind, fmt)
            if rate is not None:
                busy = maximum(busy, count / (rows * rate))
        issue += busy * repeats
        latency += dependent * repeats
        span = maximum(span, spread)
        # The last output still has to cross the storage boundary after its final multiply retires.
        output_completion = completion + dependent if direction == "write" else 0
        completion = maximum(issue + tail, latency + span, output_completion)
        if logical and logical[0] == "rsqrt":
            elapsed = completion
            issue, latency, span, completion = 0, 0, 0, 0
    return elapsed + completion


def bank_schedule_cycles(unit, schedule):
    """Reprice issue-port demand and dependent completion at the occupied banks."""
    from vlsr.vector import instruction_latency

    blocks, instances, banks, fmt, pointwise, dependency = schedule
    dependent_kinds = {kind for kind, _ in dependency}
    dependency_cycles = sum(math.ceil(amount) * instruction_latency(unit, opcode)
                            for _, stage in dependency for opcode, amount in stage if amount)
    terminal = next((opcode for _, stage in reversed(dependency) for opcode, amount in reversed(stage) if amount), None)
    terminal_tail = _bank_phase_terms(unit, {terminal: 1}, fmt, "arithmetic")[1] if terminal else 0
    single_panel = sum(outer * sum(inner for _, inner in panels) for panels, outer in blocks) == 1
    kernel_chain = 0
    priced = []
    for panels, outer_repeats in blocks:
        work = []
        for (phases, rms_rows), inner_repeats in panels:
            issue, tail, boundary = 0, 0, 0
            arithmetic = []
            arith_tails = []
            dependent_span, boundary_span = 0, 0
            for direction, phase, repeats, logical_work in phases:
                busy, drain, dependent, span = _bank_phase_terms(unit, phase, fmt, direction)
                if logical_work:
                    kind, amount, chains = logical_work
                    declared_rate = class_value(unit.vector_rates, kind, fmt)
                    if declared_rate is not None:
                        if not math.isfinite(declared_rate) or declared_rate <= 0:
                            raise _NativeMappingRejected(f"{unit.name} needs a finite positive {kind} rate at {fmt}")
                        busy = maximum(busy, amount / declared_rate)
                    if chains:
                        dependent = max(sum(instruction_latency(unit, opcode) for opcode in chain) for chain in chains)
                    if kind in dependent_kinds or not pointwise:
                        dependent_span = maximum(dependent_span, span)
                issue += busy * repeats
                tail = drain
                if direction == "arithmetic":
                    arithmetic.append((dependent * repeats, span))
                    arith_tails.append(drain)
                else:
                    boundary += dependent
                    boundary_span = maximum(boundary_span, span)
            # The final batch of a dependent stage can start only after its own issue spread.
            if pointwise:
                arith_chain = max((dependent for dependent, _ in arithmetic), default=0)
                completion = maximum((dependent + span for dependent, span in arithmetic), default=0)
                chain = boundary + maximum(completion, arith_chain + boundary_span)
            else:
                arith_chain = sum(dependent for dependent, _ in arithmetic)
                chain = boundary + arith_chain + maximum(boundary_span, dependent_span)
                if rms_rows:
                    chain = maximum(chain, _rms_row_completion(unit, phases, fmt, rms_rows))
            if dependency:
                # The IR declares one scalar chain per operation instance, even when split into many panels.
                declared = boundary + dependency_cycles + maximum(boundary_span, dependent_span)
                if single_panel:
                    chain = maximum(chain, declared)
                else:
                    kernel_chain = maximum(kernel_chain, declared)
            if pointwise and phases and phases[-1][0] != "write":
                tail = terminal_tail if terminal and single_panel else minimum(arith_tails, default=tail)
            cycles = ceil_beat(maximum(issue + maximum(0, tail), chain))
            work.append((cycles, inner_repeats))
        priced.append((work, outer_repeats))
    wave_service = _panel_wave_cycles(priced, instances, banks)
    return maximum(wave_service, math.ceil(instances / banks) * ceil_beat(kernel_chain))


def panel_cast_energy_j(plan, unit, op):
    """Energy of the storage casts a vector plan issues beyond one cast per stored operand word.

    Rereads issue their casts again; the operation-level service charges each stored word once.
    """
    issued = defaultdict(float)
    for action in plan.actions:
        if action.component == unit.name and action.stage == "storage cast":
            issued[action.action] += action.count
    if not issued:
        return 0.0
    from vlsr.vector import cast_energy_j, storage_conversions

    once = storage_conversions(op, unit)
    return cast_energy_j(op, unit, {instruction: max(0.0, count - once.get(instruction, 0.0))
                                    for instruction, count in issued.items()})


def _plan(op, routes, operands, shapes, tile_m, tile_n, order, banks, workspace, budget, mask_widths, allocation_names,
          addressed, route_panels):
    from vlsr.vector import instructions, vector_classes

    totals = defaultdict(float)
    wave_work = {unit.name: [] for unit, _ in routes}
    panels = 0
    panel_runs = []
    reservations = {}
    packed_rows = op.vector_schedule in ("row_copy", "rotary")
    tree = op.vector_schedule == "tree_reduce"
    row_result = tree or op.vector_schedule == "row_reduce"
    body, finish = shapes, ()
    lane_casts = {unit.name: _lane_casts(sub, unit) for unit, sub in routes}
    bank_phases = {unit.name for unit, _ in routes if unit.vector_instructions}
    panel_work = {unit.name: vector_classes(sub) if unit.name in bank_phases else sub.vector_ops
                  for unit, sub in routes}
    conversions = {}
    if (op.vector_ops.get("convert") and "convert" not in op.vector_implementation
            and any(unit.vector_instructions and "convert" not in unit.vector_instructions for unit, _ in routes)):
        split_boundary = workspace is None and "convert" not in op.vector_dependency and len(op.vector_ops) > 1
        conversions = _conversion_phases(op, split_boundary)
    state_fmt = "fp32" if any(casts is not None for casts in lane_casts.values()) else op.compute_fmt
    if row_result:
        # AccelForge requires an output on each Einsum. Retained state is
        # priced by the concrete accumulator/tree schedule below.
        width = int(FORMAT_BITS[state_fmt])
        body = tuple(shape for shape in shapes if shape[2] == "mn") + (("State", width, "mn", "write"),)
        finish = (("State", width, "m", "read"),) + tuple(shape for shape in shapes if shape[2] == "m")
    tree_carry = tree and any(projection == "m" and verb == "read" for _, _, _, projection, verb, _ in operands)
    scaled = op.vector_schedule == "softmax" and "mul" in op.vector_ops
    if op.vector_schedule == "softmax":
        # vector_candidates admits a divide per point, or one reciprocal per row with mul = 2 per point.
        softmax_points = (sum(mask_widths) if mask_widths else op.m * op.n) * op.count
        row_reciprocal = op.vector_ops.get("div") != softmax_points
        muls_per_point = op.vector_ops.get("mul", 0) / softmax_points
    reread_input = workspace is not None and not (scaled or row_result)
    scratch_names = {}
    if workspace is not None:
        state_bytes = FORMAT_BITS[state_fmt] / 8
        granule = budget.granule_bytes
        live = math.ceil(tile_m * state_bytes / granule) * granule
        if op.vector_schedule == "softmax":
            live += math.ceil(tile_m * tile_n * state_bytes / granule) * granule
        elif tree:
            live = math.ceil(tile_m * tile_n * state_bytes / granule) * granule
        if live > budget.bytes_per_bank:
            raise CapacityError(f"{workspace.name} needs {live:g} bytes per bank for reduction state; "
                                f"has {budget.bytes_per_bank:g} bytes free")
        reservations[workspace.name] = live * budget.bank_slots
        for role in _workspace_traffic(op.vector_schedule, tile_m, tile_n, state_bytes, scaled):
            name = f"{op.name}.{role}"
            while name in allocation_names or name in scratch_names.values():
                name = f"{name}.workspace"
            scratch_names[role] = name
    cast_totals = {unit.name: defaultdict(float) for unit, _ in routes}
    for block, outer_repeats in _panel_blocks(op, tile_m, tile_n, order, mask_widths):
        block_work = {unit.name: [] for unit, _ in routes}
        traffic_runs = []
        for m, n, visible, inner_repeats in block:
            repeats = op.count * outer_repeats * inner_repeats
            panels += repeats
            actions = _tile_actions(m, 1 if packed_rows else n, order, body)
            for (_, component, role, verb), count in actions.items():
                totals[component, role, verb] += float(count) * repeats
            final_actions = _tile_actions(m, 1, ("m",), finish) if finish else {}
            for (_, component, role, verb), count in final_actions.items():
                if component == "Home" and role != "State":
                    totals[component, role, verb] += float(count) * repeats
            if route_panels:
                per_tier = {}
                for (role, _, _, _), (name, tier, _, _, verb, _) in zip(shapes, operands):
                    key = ("Panel", "Home", role, verb)
                    size = (actions.get(key, 0) + final_actions.get(key, 0)) / 8
                    traffic = per_tier.setdefault(tier, {}).setdefault(name, LevelTraffic())
                    if verb == "read":
                        traffic.read_bytes += size
                        if reread_input and role == shapes[0][0]:
                            traffic.read_bytes += size
                    else:
                        traffic.write_bytes += size
                reads = {name: traffic.read_bytes for tensors in per_tier.values() for name, traffic in tensors.items()
                         if traffic.read_bytes}
                if workspace is not None:
                    scratch = per_tier.setdefault(workspace.name, {})
                    scratch.update({scratch_names[role]: traffic for role, traffic
                                    in _workspace_traffic(op.vector_schedule, m, n, state_bytes, scaled).items()})
                traffic_runs.append(Panel(m, n, inner_repeats, 0, sum(reads.values()), per_tier, reads))
            for unit, sub in routes:
                phases = []

                def class_cycles(kind, amount, extent=1, repetitions=1):
                    if unit.name not in bank_phases:
                        rate = class_value(unit.vector_rates, kind, op.compute_fmt)
                        return repetitions * math.ceil(amount / (extent * rate))
                    words = amount / extent
                    if kind == "convert" and conversions and kind not in unit.vector_instructions:
                        for direction, (share, counts, chains) in conversions.items():
                            phases.append((direction, {opcode: words * count for opcode, count in counts.items()},
                                           repetitions, (kind, words * share, chains)))
                    else:
                        phases.append(("arithmetic", {opcode: words * count
                                                      for opcode, count in instructions(op, unit, kind).items()},
                                       repetitions, (kind, words, ())))
                    return 0

                if op.vector_schedule == "softmax":
                    points = m * n if visible is None else sum(visible)
                    softmax_order = ("mul", "compare", "add", "exp", "reduce", "div", "convert")
                    cycles = 0
                    if unit.name in bank_phases:
                        levels = (tuple(m * pairs for pairs in _pair_levels(n)) if visible is None else
                                  tuple(map(sum, zip_longest(*map(_pair_levels, visible), fillvalue=0))))
                    for cls in softmax_order:
                        if cls not in sub.vector_ops:
                            continue
                        if unit.name in bank_phases and cls in ("compare", "reduce"):
                            # Each row combines its pairs at successive levels and updates its seeded state once.
                            cycles += sum(class_cycles(cls, pairs) for pairs in levels) + class_cycles(cls, m)
                        elif cls == "div" and row_reciprocal:
                            cycles += class_cycles(cls, m)        # one reciprocal per complete row in the panel
                        elif cls == "mul":
                            cycles += class_cycles(cls, points * muls_per_point)
                        else:
                            cycles += class_cycles(cls, points)
                elif op.vector_schedule == "row_reduce":
                    # Columns consume prior accumulator values; rows issue together.
                    operation, = sub.vector_ops
                    cycles = class_cycles(operation, m, repetitions=n - 1)
                elif tree:
                    cycles = sum(class_cycles("compare", m * pairs) for pairs in _pair_levels(n))
                    if tree_carry:
                        cycles += class_cycles("compare", m)
                elif workspace is None:
                    cycles = sum(class_cycles(cls, amount * m * n, op.m * op.n * op.count)
                                 for cls, amount in panel_work[unit.name].items() if amount)
                    # Boundary conversions enclose the arithmetic even when the IR lists classes in another order.
                    if conversions.keys() - {"arithmetic"}:
                        phases.sort(key=lambda phase: ("read", "arithmetic", "write").index(phase[0]))
                else:
                    # Square/reduce, then one inverse RMS per row, then two
                    # full-row multiply stages. No later stage can start early.
                    cycles = class_cycles("mul", m * n)
                    if unit.name in bank_phases:
                        for pairs in _pair_levels(n):
                            cycles += class_cycles("reduce", m * pairs)
                        # The declared RMS work has one additional accumulator update per row.
                        cycles += class_cycles("reduce", m)
                    else:
                        cycles += class_cycles("reduce", m * n)
                    cycles += class_cycles("rsqrt", m) + class_cycles("mul", m * n, repetitions=2)
                if lane_casts[unit.name] is not None:
                    # Inputs, normalization rereads and results cross the same issue port in separate phases.
                    casts = {verb: defaultdict(float) for verb in ("read", "reread", "write")}
                    for (role, _, _, _), (name, _, _, _, verb, _) in zip(shapes, operands):
                        key = ("Panel", "Home", role, verb)
                        bits = actions.get(key, 0) + final_actions.get(key, 0)
                        cast = lane_casts[unit.name].get((name, verb))
                        if cast is None:
                            raise _NativeMappingRejected(f"vector panel moves {name!r} without a declared {verb}")
                        per_word, word_bits = cast
                        for instruction, count in per_word.items():
                            amount = count * bits / word_bits
                            casts[verb][instruction] += amount
                            if reread_input and role == shapes[0][0] and verb == "read":
                                casts["reread"][instruction] += amount
                    for direction, phase in casts.items():
                        if phase:
                            entry = (direction, dict(phase), 1, None)
                            if direction == "read":
                                phases.insert(0, entry)
                            elif direction == "reread":
                                # Softmax rereads after the maximum pass. RMS rereads after the inverse RMS.
                                position = -1
                                if op.vector_schedule == "softmax":
                                    position = next(index for index, (_, _, _, logical) in enumerate(phases)
                                                    if logical and logical[0] == "add")
                                phases.insert(position, entry)
                            else:
                                phases.append(entry)
                        for instruction, count in phase.items():
                            cast_totals[unit.name][instruction] += count * repeats
                rms_rows = m if op.vector_schedule == "rms" else 0
                work = (tuple(phases), rms_rows) if unit.name in bank_phases else cycles
                block_work[unit.name].append((work, inner_repeats))
        for unit, work in block_work.items():
            wave_work[unit].append((work, outer_repeats))
        panel_runs.append((tuple(traffic_runs), outer_repeats))
    traffics = {}
    ledger = []
    indexed = sorted(op.vector_accesses, key=lambda access: (access.index, access.direction))
    for (role, _, _, _), (name, tier, width, _, verb, minimum), binding in zip(shapes, operands, indexed):
        size = totals["Home", role, verb] / 8
        # A panel with no retention declared at the unit boundary cannot drop
        # a compulsory transfer described by the IR.
        if size < minimum:
            raise _NativeMappingRejected(f"vector panel drops a declared {verb} of {name!r}")
        traffic = traffics.setdefault(tier, {}).setdefault(name, LevelTraffic())
        if name in addressed or binding.offset_bytes or binding.group_indices is not None or binding.wrap_bytes is not None:
            if size != minimum:
                raise _NativeMappingRejected(f"vector panel repeats a placed operand {name!r} without per-panel addresses")
            ranges = binding.byte_ranges(int(size * 8 / width), width / 8)
            if op.vector_schedule == "packed_pointwise" and binding.projection == "mn":
                ranges = sorted(ranges, reverse=True)
            traffic.address_ranges += tuple((verb, start, length) for start, length in ranges)
        if verb == "read":
            traffic.read_bytes += size
        else:
            traffic.write_bytes += size
        ledger.append(NativeAction(tier, "resident", role, verb, size * 8, "bits"))
    compute = totals["Vector", "None", "compute"]
    if compute != op.m * (1 if packed_rows else op.n) * op.count:
        raise _NativeMappingRejected("vector panel does not execute its complete iteration domain")
    for unit, _ in routes:
        ledger.extend(NativeAction(unit.name, "vector", None, cls, amount, "operations")
                      for cls, amount in panel_work[unit.name].items() if amount)
        ledger.extend(NativeAction(unit.name, "vector", None, instruction, amount, "operations", "storage cast")
                      for instruction, amount in cast_totals[unit.name].items() if amount)
    if workspace is not None:
        scratch = traffics.setdefault(workspace.name, {})

        name, tier, _, _, _, _ = operands[0]
        if reread_input:
            traffic = traffics[tier][name]
            reread = traffic.read_bytes
            traffic.read_bytes += reread
            traffic.address_ranges += tuple(span for span in traffic.address_ranges if span[0] == "read")
            ledger.append(NativeAction(tier, "resident", shapes[0][0], "read", reread * 8, "bits", "normalize"))
        for role, traffic in _workspace_traffic(op.vector_schedule, op.m * op.count, op.n,
                                                state_bytes, scaled).items():
            name = scratch_names[role]
            scratch[name] = traffic
            ledger.extend(NativeAction(workspace.name, "workspace", name, verb, amount * 8, "bits", stage)
                          for verb, amount, stage in (("write", traffic.write_bytes, "reduce"),
                                                       ("read", traffic.read_bytes, "normalize")))
    schedules = {unit.name: (tuple(wave_work[unit.name]), op.count, banks, op.compute_fmt, workspace is None,
                             tuple((kind, tuple(instructions(op, unit, kind).items())) for kind in op.vector_dependency))
                 for unit, _ in routes if unit.name in bank_phases}
    cycles = {unit.name: bank_schedule_cycles(unit, schedules[unit.name]) if unit.name in schedules
              else _panel_wave_cycles(wave_work[unit.name], op.count, banks) for unit, _ in routes}
    return VectorPlan({"m": tile_m, "n": tile_n}, order, min(panels, banks), math.ceil(panels / banks), traffics,
                      cycles, tuple(ledger), reservations, (tuple(panel_runs), op.count) if route_panels else (),
                      tuple(scratch_names.values()), schedules)

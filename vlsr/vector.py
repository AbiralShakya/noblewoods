"""Lower vector work to the operand and result types of a routed bank."""

from collections import defaultdict
import math

from vlsr.ir import FORMAT_BITS
from vlsr.marginal_trace import ceil_beat
from vlsr.mappers.base import FLOPS_PER_ELEMENT_OP, EvaluationError, class_value
from vlsr.vector_recipes import RECIPES, RECIPE_COUNTS, counts_for, recipe_latency, steps_for

_PJ = 1e-12
_ONE_INSTRUCTION = 1.0
_INT = {"int4", "int8", "int32"}
_FLOAT = {"fp32", "bf16"}
_DIRECT_CONVERSION = {
    ("bf16", "fp32"): "bf16_to_float", ("fp32", "bf16"): "float_to_bf16",
    ("int4", "fp32"): "int4_to_float", ("int8", "fp32"): "int8_to_float",
    ("int32", "fp32"): "int_to_float", ("fp32", "int32"): "float_to_int",
    ("fp32", "int4"): "float_to_int4", ("fp32", "int8"): "float_to_int8",
}
_INT_ARITHMETIC = {"add": "int_add", "mul": "int_mul", "compare": "int_max", "reduce": "int_add"}
_BF16_ARITHMETIC = {"bf16_add", "bf16_mul", "bf16_fma"}
_ROUTED_INT_ARITHMETIC = {
    "add": "int_add", "sub": "int_sub", "mul": "int_mul", "max": "int_max", "compare": "int_compare",
}
_ROUTED_INT_OPCODES = {*_ROUTED_INT_ARITHMETIC.values(), "int_min", "int_and", "int_shift_left"}
_ROUTED_FP32_OPCODES = {
    "fma", "fmsub", "add", "sub", "mul", "reduce", "max", "compare", "div", "sqrt",
    "predicate", "select", *RECIPES,
}
_ROUTED_CONVERSION_FORMATS = {
    opcode: formats for formats, opcode in _DIRECT_CONVERSION.items()
}
_ROUTED_CONVERSION_FORMATS["float_to_int_nearest_away"] = ("fp32", "int32")


def conversion(op, source, result):
    if source == result:
        return ()
    direct = _DIRECT_CONVERSION.get((source, result))
    if direct:
        return (direct,)
    if (source, result) in (("int4", "bf16"), ("int8", "bf16"), ("int32", "bf16"),
                            ("bf16", "int32"), ("bf16", "int8"), ("bf16", "int4")):
        return _DIRECT_CONVERSION[source, "fp32"], _DIRECT_CONVERSION["fp32", result]
    raise EvaluationError(f"op {op.name!r}: no characterized conversion from {source} to {result}; "
                          "choose supported workload.precision formats")


def scaled_conversion(op, source, result):
    """Use a supplied FP32 scale between unpacking or widening and rounding."""
    return (*conversion(op, source, "fp32"), "mul", *conversion(op, "fp32", result))


def has_scaled_cast(op):
    return (op.kind == "vector" and op.vector_ops.get("convert", 0) > 0
            and any(amount > 0 and scale for _, _, amount, scale in op.vector_conversions))


def conversion_mix(op):
    if op.vector_conversions:
        return op.vector_conversions
    reads = {a.tensor.fmt for a in op.accesses if a.read_bytes}
    writes = {a.tensor.fmt for a in op.accesses if a.write_bytes}
    if len(reads) == len(writes) == 1:
        return ((next(iter(reads)), next(iter(writes)), _ONE_INSTRUCTION, False),)
    if len(reads) == 1 and not writes and next(iter(reads)) != op.compute_fmt:
        return ((next(iter(reads)), op.compute_fmt, _ONE_INSTRUCTION, False),)
    if len(writes) == 1 and not reads and next(iter(writes)) != op.compute_fmt:
        return ((op.compute_fmt, next(iter(writes)), _ONE_INSTRUCTION, False),)
    # Several storage formats: each converts at the op's boundary to and from the FP32 lanes, per word moved.
    boundary = tuple((source, result, access_bytes * 8 / FORMAT_BITS[fmt], False)
                     for access in op.accesses for fmt in (access.tensor.fmt,)
                     if fmt != "fp32" and (fmt, "fp32") in _DIRECT_CONVERSION
                     for source, result, access_bytes in ((fmt, "fp32", access.read_bytes),
                                                          ("fp32", fmt, access.write_bytes)) if access_bytes)
    if boundary:
        return boundary
    raise EvaluationError(f"op {op.name!r}: convert requires explicit source and result formats in vector_conversions")


def _routed_opcode(fmt, kind):
    if fmt in _ROUTED_CONVERSION_FORMATS.get(kind, ()):
        return kind
    if fmt == "fp32" and kind in _ROUTED_FP32_OPCODES:
        return kind
    if fmt == "bf16":
        if kind in _BF16_ARITHMETIC:
            return kind
        if f"bf16_{kind}" in _BF16_ARITHMETIC:
            return f"bf16_{kind}"
    if fmt == "int32":
        if kind in _ROUTED_INT_OPCODES:
            return kind
        return _ROUTED_INT_ARITHMETIC.get(kind)
    return None


def instructions(op, unit, kind):
    """Per-unit expansion for each type of useful work in the IR."""
    override = op.vector_implementation.get(kind)
    if override is not None and not unit.exact_vector_instructions and not (kind == "convert" and has_scaled_cast(op)):
        return override
    lowered = _instruction_class(op, unit, kind)
    if override is not None and override != lowered:
        raise EvaluationError(f"op {op.name!r}: {kind!r} override differs from measured "
                              f"{op.compute_fmt} lowering on {unit.name!r}")
    return lowered


def _instruction_class(op, unit, kind):
    if (kind == "convert" and not unit.exact_vector_instructions
            and kind in unit.vector_instructions and not has_scaled_cast(op)):
        return {kind: _ONE_INSTRUCTION}
    if kind == "convert":
        mixes = conversion_mix(op)
        total = sum(amount for _, _, amount, _ in mixes)
        if not total:
            raise EvaluationError(f"op {op.name!r}: convert needs a positive count in vector_conversions")
        expanded = defaultdict(float)
        for source, result, amount, scale in mixes:
            if amount <= 0:
                continue
            recipe = scaled_conversion(op, source, result) if scale else conversion(op, source, result)
            for instruction in recipe:
                expanded[instruction] += amount / total
        return expanded
    if unit.exact_vector_instructions:
        opcode = _routed_opcode(op.compute_fmt, kind)
        if opcode in unit.vector_instructions or opcode in RECIPES:
            return {opcode: _ONE_INSTRUCTION}
        raise EvaluationError(f"op {op.name!r}: no measured {op.compute_fmt} {kind} instruction on {unit.name!r}")
    if (kind in unit.vector_instructions or kind == "float_to_int4") and kind not in {
            "fma", "add", "mul", "reduce", "max", "compare", "rotate", "exp", "expm1", "rsqrt", "div", "recip"}:
        return {kind: _ONE_INSTRUCTION}
    if op.compute_fmt in _INT and kind in _INT_ARITHMETIC:
        return {_INT_ARITHMETIC[kind]: _ONE_INSTRUCTION}
    if op.compute_fmt in _FLOAT:
        if kind == "flop":
            return {"fma": _ONE_INSTRUCTION / FLOPS_PER_ELEMENT_OP["fma"]}
        if kind == "compare":
            return {"max": _ONE_INSTRUCTION}
        if kind in unit.vector_instructions or kind in RECIPES:
            return {kind: _ONE_INSTRUCTION}
    raise EvaluationError(f"op {op.name!r}: no characterized {op.compute_fmt} {kind} instruction on {unit.name!r}; "
                          "choose supported workload.precision formats")


def vector_classes(op):
    if op.kind == "matmul":
        return {"fma": op.flops / 2}
    return op.vector_ops or ({"flop": op.flops} if op.flops else {})


def is_directional_cast(opcode):
    return opcode in _DIRECT_CONVERSION.values()


def has_directional_cast_rates(unit):
    rates = unit.vector_ops_per_s if unit.direct_rate else unit.vector_rates
    return any(is_directional_cast(key.partition(":")[0]) for key in rates)


def directional_cast_work(op, unit):
    """Lower casts for a class-rate bank with measured conversion opcodes."""
    return {"fp32_mul" if opcode == "mul" else opcode: count
            for opcode, count in instructions(op, unit, "convert").items()}


def _lowered_classes(op, unit, work):
    lowered = defaultdict(float)
    for kind, amount in work.items():
        if amount > 0:
            for instruction, multiplier in instructions(op, unit, kind).items():
                lowered[instruction] += multiplier * amount
    return lowered


def stores_through_lane_casts(op, unit, lowered=None):
    """Whether stored operand words cross the FP32 lane boundary through the measured casts.

    Explicit casts own their input/output boundary. Format-preserving vector
    arithmetic reads and writes BF16 and integer words through the measured
    converters, one per stored element in each direction.
    """
    work = vector_classes(op)
    if lowered is None:
        lowered = _lowered_classes(op, unit, work)
    native_bf16 = _BF16_ARITHMETIC.intersection(lowered)
    if native_bf16 and not op.vector_storage_lowered:
        storage = {access.tensor.fmt for access in op.accesses if access.read_bytes or access.write_bytes}
        if op.compute_fmt != "bf16" or storage - {"bf16"} or lowered.keys() - _BF16_ARITHMETIC:
            raise EvaluationError(f"op {op.name!r}: native BF16 arithmetic requires BF16 operands and results; "
                                  "give explicit conversions for mixed precision")
    return bool(work and not native_bf16 and "convert" not in work and op.compute_fmt in _FLOAT
                and not op.vector_storage_lowered)


def word_casts(op, access, verb):
    """Cast instructions for one stored word of an access moved in direction verb."""
    if access.tensor.address_index and not access.write_bytes:
        return {}
    fmt = access.tensor.fmt
    if fmt in ("bf16", "int8", "int4"):
        direction = (fmt, "fp32") if verb == "read" else ("fp32", fmt)
        opcode = _DIRECT_CONVERSION[direction]
        if fmt not in _INT:
            return {opcode: _ONE_INSTRUCTION}
        steps = (opcode, "mul") if verb == "read" else ("mul", opcode)
        return dict.fromkeys(steps, _ONE_INSTRUCTION)
    if fmt not in ("fp32", "int32"):
        raise EvaluationError(f"op {op.name!r}: no characterized FP32 lane boundary for {fmt}; "
                              "choose supported workload.precision formats")
    return {}


def cast_energy_j(op, unit, issued):
    """Above-idle energy of the given cast instruction counts on a routed bank, recipes expanded to their steps."""
    joules = []
    for instruction, count in issued.items():
        if count <= 0:
            continue
        recipe = counts_for(instruction, unit.vector_instructions) if instruction not in unit.vector_instructions else {}
        for opcode, amount in (recipe or {instruction: _ONE_INSTRUCTION}).items():
            if opcode not in unit.energy_pj_per_vector_op:
                raise EvaluationError(f"op {op.name!r}: characterized vector instruction {opcode!r} needs its "
                                      f"rate, result latency and energy on {unit.name!r}")
            joules.append(count * amount * unit.energy_pj_per_vector_op[opcode])
    return math.fsum(joules) * _PJ


def storage_conversions(op, unit, lowered=None):
    """Cast instructions for every stored word the operation reads and writes."""
    casts = defaultdict(float)
    if stores_through_lane_casts(op, unit, lowered):
        for access in op.accesses:
            for verb, size in (("read", access.read_bytes), ("write", access.write_bytes)):
                if size:
                    for instruction, count in word_casts(op, access, verb).items():
                        casts[instruction] += count * size * 8 / FORMAT_BITS[access.tensor.fmt]
    return dict(casts)


def expand(op, unit):
    lowered = _lowered_classes(op, unit, vector_classes(op))
    for instruction, count in storage_conversions(op, unit, lowered).items():
        lowered[instruction] += count
    issued = defaultdict(float)
    for instruction, count in lowered.items():
        if count <= 0:
            continue
        recipe = (counts_for(instruction, unit.vector_instructions) if instruction not in unit.vector_instructions else {})
        for opcode, amount in (recipe or {instruction: _ONE_INSTRUCTION}).items():
            if (opcode not in unit.vector_instructions or opcode not in unit.energy_pj_per_vector_op
                    or opcode not in unit.vector_rates):
                raise EvaluationError(f"op {op.name!r}: characterized vector instruction {opcode!r} needs its "
                                      f"rate, result latency and energy on {unit.name!r}")
            issued[opcode] += count * amount
    return dict(issued)


def instruction_latency(unit, opcode):
    latency = unit.vector_instructions
    if opcode in latency:
        return latency[opcode]
    steps = steps_for(opcode, latency) if opcode in RECIPES else None
    if steps and counts_for(opcode, latency).keys() <= latency.keys():
        return recipe_latency(steps, latency)
    return None


def dependency_cycles(op, unit, chain):
    def cycles(opcode):
        latency = instruction_latency(unit, opcode)
        if latency is None:
            raise EvaluationError(f"op {op.name!r}: missing characterized latency for {opcode!r} on {unit.name!r}")
        return latency

    return sum(sum(cycles(ins) * math.ceil(mult)
                   for ins, mult in instructions(op, unit, kind).items()) for kind in chain)


def instruction_stream_cycles(unit, opcode, amount, banks, fmt):
    """Full issue-port reservation and last result of an instruction stream."""
    rate = class_value(unit.vector_rates, opcode, fmt)
    if rate is None or not math.isfinite(rate) or rate <= 0:
        key = f"{opcode}:{fmt}" if f"{opcode}:{fmt}" in unit.vector_rates else opcode
        raise EvaluationError(f"compute.{unit.name}.vector_rates[{key!r}] needs a finite positive rate for {opcode!r}")
    latency = unit.vector_instructions[opcode]
    if opcode in unit.vector_resources:
        slots = unit.vector_resource_width[unit.vector_resources[opcode]]
        if rate > slots:
            key = f"{opcode}:{fmt}" if f"{opcode}:{fmt}" in unit.vector_rates else opcode
            raise EvaluationError(f"compute.{unit.name}.vector_rates[{key!r}] exceeds the installed "
                                  f"issue width of {slots:g} per cycle")
        batches = max(1, ceil_beat(amount / (slots * banks)))
        completion = (batches - 1) * slots / rate + latency
        return batches * slots / rate, completion
    issue = amount / (rate * banks)
    return issue, max(issue, latency)


def service(op, unit):
    issued = expand(op, unit)
    by_class = {}
    energy = 0.0
    reduction = op.n > 1 and (issued.get("reduce") or op.softmax_reduction)
    banks = min(unit.count, op.m * op.count) if reduction and op.m else unit.count
    for opcode, amount in issued.items():
        _, by_class[opcode] = instruction_stream_cycles(unit, opcode, amount, banks, op.compute_fmt)
        energy += amount * unit.energy_pj_per_vector_op[opcode] * _PJ
    untyped = vector_classes(op).get("flop", 0)
    if (untyped > 0 and op.compute_fmt in _FLOAT and "flop" not in op.vector_implementation
            and "flop" not in unit.vector_instructions and unit.energy_pj_per_flop is not None):
        # The issue estimate packs unspecified arithmetic into FMA slots. Use the
        # declared untyped energy for that work and keep typed instructions priced as issued.
        fma_pj_per_flop = unit.energy_pj_per_vector_op["fma"] / FLOPS_PER_ELEMENT_OP["fma"]
        energy += untyped * (unit.energy_pj_per_flop - fma_pj_per_flop) * _PJ
    # A phase serializes instruction classes. The dependency chain can extend
    # a phase even when unused slots remain in each issue group.
    dep = dependency_cycles(op, unit, op.vector_dependency)
    recipes = [kind for kind, amount in vector_classes(op).items()
               if amount and kind in RECIPES and kind not in unit.vector_instructions]
    dep = max(dep, *(dependency_cycles(op, unit, (recipe,)) for recipe in recipes)) if recipes else dep
    if reduction and issued.get("reduce"):
        dep = max(dep, (op.n - 1).bit_length() * unit.vector_instructions["reduce"])
    # Port circuits (vlsr.vector_circuits, opt-in) convert in the load/store path: their stream overlaps
    # the serialized lane phases.
    from vlsr.vector_circuits import overlapped
    port = [c for c in by_class if overlapped(unit, c)]
    if port:
        lanes = sum(v for c, v in by_class.items() if c not in port)
        return max(lanes, max(by_class[c] for c in port), dep), by_class, energy
    return max(sum(by_class.values()), dep), by_class, energy


def with_vector_accesses(workload):
    """Expose the bank operands to placement and traffic accounting."""
    from dataclasses import replace

    if not any(op.vector_extra_accesses for op in workload.ops):
        return workload
    return replace(workload, ops=[replace(op, accesses=op.accesses + op.vector_extra_accesses, vector_extra_accesses=())
                                  if op.vector_extra_accesses else op for op in workload.ops])


def _fresh_name(name, used):
    while name in used:
        name += "."
    used.add(name)
    return name


def lower_rms_norm(workload, hw, unit_for, fmt_fallback):
    """Shard the square/sum across bank ports and merge explicitly through scratch."""
    from dataclasses import replace

    from vlsr.evaluate import select_unit
    from vlsr.ir import Access, Op, Tensor

    tensor_names = {a.tensor.name for op in workload.ops for a in op.accesses}
    names = {op.name for op in workload.ops}

    operations = []
    for op in workload.ops:
        if not op.vector_rms_norm:
            operations.append(op)
            continue
        unit, _, _ = select_unit(hw, op, fmt_fallback, unit_for)
        if not unit.vector_instructions:
            operations.append(op)
            continue
        if op.kind != "vector" or not op.m or not op.n or not op.accesses or not op.accesses[0].read_bytes:
            raise EvaluationError(f"op {op.name!r}: vector_rms_norm requires a vector row shape and a readable input")
        rows = op.m * op.count
        points = rows * op.n
        parts = min(op.n, unit.count // min(unit.count, rows))
        width = math.ceil(op.n / parts)
        word_bytes = FORMAT_BITS["fp32"] / 8
        partial = Tensor(_fresh_name(op.name + ".square_sums", tensor_names), "activation", rows * parts * word_bytes,
                         "fp32", False, scratch=True)
        scale = Tensor(_fresh_name(op.name + ".inverse_rms", tensor_names), "activation", rows * word_bytes,
                       "fp32", False, scratch=True)
        square_work = {"mul": points, "reduce": points - rows * parts}
        square = Op(_fresh_name(op.name + ".square_sum", names), "vector", op.phase, sum(square_work.values()),
                    op.compute_fmt, (op.accesses[0], Access(partial, write_bytes=partial.bytes)),
                    m=rows * parts, n=width, layer=op.layer, deps=op.deps, vector_ops=square_work,
                    vector_dependency=("mul",) + ("reduce",) * (width - 1).bit_length())
        merge_work = {"reduce": rows * (parts - 1), "mul": rows, "add": rows, "rsqrt": rows}
        merge = Op(_fresh_name(op.name + ".merge_square_sums", names), "vector", op.phase, sum(merge_work.values()),
                   "fp32", (Access(partial, read_bytes=partial.bytes), Access(scale, write_bytes=scale.bytes)),
                   m=rows, n=parts, layer=op.layer, deps=(square.name,), vector_ops=merge_work,
                   vector_dependency=("reduce",) * (parts - 1).bit_length() + ("mul", "add", "rsqrt"))
        scales = 1 + sum(a.read_bytes > 0 for a in op.accesses[1:])
        multiplies = points * scales
        # Each participating bank reads the merged inverse for its own part of the row.
        applied = replace(op, flops=multiplies, vector_ops={"mul": multiplies}, fusion_group=None, fusion_kind=None,
                          deps=(merge.name,), accesses=(*op.accesses, Access(scale, read_bytes=scale.bytes * parts)),
                          vector_dependency=("mul",) * scales, vector_rms_norm=False)
        operations.extend((square, merge, applied))
    return replace(workload, ops=operations)


def lower_matrix_emulation(workload, hw, unit_for, fmt_fallback):
    """Materialize BF16 halves and FP32 partial sums on the ordinary placement path."""
    from dataclasses import replace

    # BuildOptions.fp32_matmul_lowering: "dtype" (default) splits only operands whose dtype needs it;
    # "legacy_resplit" widens and splits every operand, reproducing runs before Dec 20 2026
    legacy = (workload.meta.get("build_options") or {}).get("fp32_matmul_lowering") == "legacy_resplit"
    from vlsr.evaluate import select_unit
    from vlsr.ir import Access, Op, Tensor
    from vlsr.mappers.base import operand_bytes

    operations = []
    tensor_names = {a.tensor.name for op in workload.ops for a in op.accesses}
    names = {op.name for op in workload.ops}
    split_groups = set()

    for op in workload.ops:
        if op.kind != "matmul" or op.compute_fmt != "fp32":
            operations.append(op)
            continue
        matrix, effective, _ = select_unit(hw, op, fmt_fallback, unit_for)
        spec = matrix.emulates.get(op.compute_fmt)
        if effective.compute_fmt == op.compute_fmt or not spec or spec.get("operand_split") != "bf16_residual":
            operations.append(op)
            continue
        reads = [access for access in op.accesses if operand_bytes(access) > 0]
        outputs = [access for access in op.accesses if access.write_bytes > 0]
        if op.fusion_group is not None:
            split_groups.add(op.fusion_group)
        if (len(reads) != 2 or not outputs or len({a.tensor.fmt for a in outputs}) != 1
                or not (op.m and op.n and op.k)):
            raise EvaluationError(f"op {op.name!r}: FP32 residual emulation requires a GEMM shape, two readable "
                                  "operands, and outputs in one format")
        output_fmt = outputs[0].tensor.fmt
        output_recipe = conversion(op, "fp32", output_fmt)
        output_words = sum(a.write_bytes for a in outputs) * 8 / FORMAT_BITS[output_fmt]

        parts = []
        conversions = defaultdict(float)
        split_access = []
        for read in reads:
            if read.tensor.fmt == "bf16" and not legacy:
                # a bf16 operand is its own bf16 high part with an exact zero residual: used as stored (no widen, no
                # split), and the passes that would multiply by its residual are dropped
                parts.append(((read.tensor, read), None))
                continue
            words = operand_bytes(read) * 8 / FORMAT_BITS[read.tensor.fmt]
            halves = tuple(Tensor(_fresh_name(read.tensor.name + "." + suffix, tensor_names), "activation",
                                  words * FORMAT_BITS["bf16"] / 8, "bf16", False, scratch=True)
                           for suffix in ("bf16_high", "bf16_residual"))
            split_access.append(read)
            split_access.extend(Access(t, write_bytes=t.bytes) for t in halves)
            parts.append(halves)
            for instruction in conversion(op, read.tensor.fmt, "fp32"):
                conversions[instruction] += words
            if read.tensor.fmt in _INT:
                conversions["mul"] += words
            conversions["float_to_bf16"] += 2 * words
            conversions["bf16_to_float"] += words
            conversions["sub"] += words

        previous = None
        if conversions:
            prepare = Op(_fresh_name(op.name + ".split_bf16", names), "vector", op.phase, sum(conversions.values()),
                         "fp32", tuple(split_access), layer=op.layer, deps=op.deps, vector_ops=dict(conversions),
                         vector_dependency=("float_to_bf16", "bf16_to_float", "sub", "float_to_bf16"),
                         vector_storage_lowered=True)
            operations.append(prepare)
            previous = prepare.name
        partial = Tensor(_fresh_name(op.name + ".fp32_partial", tensor_names), "activation",
                         output_words * FORMAT_BITS["fp32"] / 8, "fp32", False, scratch=True)
        product = None
        if matrix.partial_sum_unit is not None:
            product = replace(partial, name=_fresh_name(op.name + ".fp32_product", tensor_names))
        passes = [(a, b_) for a, b_ in ((0, 0), (0, 1), (1, 0)) if parts[0][a] is not None and parts[1][b_] is not None]
        for index, (a_half, b_half) in enumerate(passes):
            final = index == len(passes) - 1
            commit_output = final and not output_recipe
            merge_product = bool(index and product is not None)
            name = op.name if commit_output and not merge_product else _fresh_name(op.name + f".bf16_product_{index}", names)
            def _read(half):
                # a split half is a scratch tensor read whole; an operand used as stored is (tensor, its access)
                return half[1] if isinstance(half, tuple) else Access(half, read_bytes=half.bytes)
            left, right = parts[0][a_half], parts[1][b_half]
            accumulator = tuple(outputs) if commit_output else (Access(partial, write_bytes=partial.bytes),)
            accesses = [_read(left), _read(right)]
            if index and not merge_product:
                accesses.append(Access(partial, read_bytes=partial.bytes, operand_bytes=0))
            accesses.extend((Access(product, write_bytes=product.bytes),) if merge_product else accumulator)
            operations.append(replace(op, name=name, compute_fmt="bf16", accesses=tuple(accesses),
                                      deps=(previous,) if previous else op.deps, fusion_group=None, fusion_kind=None,
                                      matrix_emulated_format="fp32"))
            previous = name
            if merge_product:
                merge = op.name if commit_output else _fresh_name(op.name + f".merge_product_{index}", names)
                merge_access = (Access(partial, read_bytes=partial.bytes), Access(product, read_bytes=product.bytes),
                                *accumulator)
                operations.append(Op(merge, "vector", op.phase, output_words, "fp32", merge_access, layer=op.layer,
                                     deps=(previous,), vector_ops={"add": output_words}, vector_storage_lowered=True))
                previous = merge
        if output_recipe:
            work = dict.fromkeys(output_recipe, output_words)
            operations.append(Op(op.name, "vector", op.phase, sum(work.values()), "fp32",
                                 (Access(partial, read_bytes=partial.bytes), *outputs), layer=op.layer,
                                 deps=(previous,), vector_ops=work, vector_dependency=output_recipe,
                                 vector_storage_lowered=True))
    # A lowered GEMM leaves its fused kernel, so the rest of that kernel runs as separate operations.
    operations = [replace(op, fusion_group=None, fusion_kind=None)
                  if op.fusion_group in split_groups else op for op in operations]
    return replace(workload, ops=operations)

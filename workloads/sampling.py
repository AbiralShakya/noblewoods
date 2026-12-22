"""Bounded vocabulary sampling on the per-rank score shards of a model head."""

import math
import struct

from vlsr.ir import Access, AddressSpan, FORMAT_BITS, VectorAccess


def _positive_fp32(value, name):
    if type(value) in (int, float):
        try:
            rounded = struct.unpack("f", struct.pack("f", value))[0]
            if math.isfinite(rounded) and rounded > 0:
                return rounded
        except (OverflowError, struct.error):
            pass
    raise ValueError(f"{name} must be positive and finite in fp32")


def validate_sampling(options, tp):
    if type(options.sampling_tile_columns) is not int or options.sampling_tile_columns <= 0:
        raise ValueError("sampling_tile_columns must be a positive integer per rank")
    if options.sampling_policy not in ("categorical", "greedy"):
        raise ValueError("sampling_policy must be categorical or greedy")
    if options.sampling_implementation not in ("streaming", "materialized", "row_epilogue", "gumbel_max"):
        raise ValueError("sampling_implementation must be streaming, materialized, row_epilogue or gumbel_max")
    _positive_fp32(options.sampling_temperature, "sampling_temperature")
    if options.sampling_implementation == "materialized" and (
            options.sampling_policy != "categorical" or options.sampling_temperature != 1):
        raise ValueError("materialized sampling requires categorical selection and unit temperature")
    if options.sampling_implementation == "row_epilogue" and (
            tp != 1 or options.sampling_temperature != 1 or options.sampling_policy != "categorical"):
        raise ValueError("row_epilogue requires one TP rank, categorical selection and unit temperature")
    if options.sampling_policy == "greedy" and options.sampling_temperature != 1:
        raise ValueError("greedy sampling uses unscaled logits; omit sampling_temperature")


def stream_logits(b, local, rows, vocab):
    """All participants execute the same draw with one supplied uniform per row.

    Each pass reads the local head output in slices. Each gather deposits contiguous
    rank-major blocks in a reusable tile. Row-wise operations index those blocks
    directly. Widening packed scores in reverse address order needs no second tile.
    """
    if not 1 <= vocab <= 1 << 31:
        raise ValueError("sampling requires valid token IDs representable as int32")
    opt, tp = b.c.opt, b.c.tp
    if local.fmt not in ("fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2", "int8"):
        raise ValueError("streaming sampling needs byte-aligned scores exactly convertible to fp32; "
                         "choose fp32, bf16, fp16, fp8_e4m3, fp8_e5m2 or int8 for workload.build.score_fmt")
    shard = math.ceil(vocab / tp)
    columns = min(shard, opt.sampling_tile_columns)
    word = FORMAT_BITS["fp32"] / 8
    element = FORMAT_BITS[local.fmt] / 8
    row_bytes = rows * word
    alloc = 1 << (columns * tp - 1).bit_length()
    tile = b.act("sample_tile", rows * alloc, fmt="fp32", scratch=True)
    greedy = opt.sampling_policy == "greedy"
    temp = _positive_fp32(opt.sampling_temperature, "sampling_temperature")
    transform = () if local.fmt == "fp32" else ("convert",)
    score_dependency = transform
    if b.cfg.logit_softcap:
        _positive_fp32(b.cfg.logit_softcap, "logit softcap")
        # Same small-argument predicate and expm1 form as the materialized sampler.
        cap_path = ("div", "compare", "mul", "exp", "add", "div", "compare", "mul", "compare")
        score_dependency += cap_path
        transform += cap_path + ("compare",)

    def state(name, fmt="fp32", *, external=False):
        return b.act("sample_" + name, rows, fmt=fmt, scratch=not external)

    maximum = state("max")
    block_max = state("block_max") if greedy else maximum
    chosen = b.act("sampled_token", rows, fmt="int32")
    total, error = state("sum"), state("compensation")
    threshold = state("threshold")
    uniform = state("uniform", external=True)
    prefix, prefix_error = state("prefix"), state("prefix_compensation")
    # An fp32 predicate and an int32 ID: valid vocabulary IDs need all 31 positive bits.
    greater, equal = state("greater", "int32"), state("equal", "int32")
    tile_id = state("tile_id", "int32")

    for phase in (("greedy",) if greedy else ("max", "sum", "select")):
        for offset in range(0, shard, columns):
            count = min(columns, shard - offset)
            lanes = tp * count
            valid = sum(min(count, max(0, vocab - rank * shard - offset)) for rank in range(tp))
            width = 1 << (lanes - 1).bit_length()
            depth = width.bit_length() - 1
            points = rows * valid
            size = rows * width * word
            received = rows * lanes * element
            label = f"sample.{phase}.{offset}"

            contiguous = rows == 1 or (tp == 1 and valid == alloc)
            indexed_tree = rows == 1 or tp == 1

            def vector(name, counts, chain=(), *, length=valid, fmt="fp32", scalar_rows=False,
                       tree_root=None, implementation=None, **accesses):
                if not counts:
                    # A copy or constant initialization uses the indexed memory
                    # path; there is no vector arithmetic to price.
                    inputs = accesses.get("ins", ())
                    b.gather(f"{label}.{name}", rows, sum(size for _, size in inputs) / rows,
                             src=inputs, outs=accesses.get("outs", ()))
                    return
                if scalar_rows:
                    ins, outs, rw = (len(accesses.get(role, ())) for role in ("ins", "outs", "rw"))
                    bindings = [VectorAccess(i, "read", "mn") for i in range(ins)]
                    bindings.extend(VectorAccess(i, "write", "mn") for i in range(ins, ins + outs))
                    for i in range(ins + outs, ins + outs + rw):
                        bindings.extend((VectorAccess(i, "read", "mn"), VectorAccess(i, "write", "mn")))
                    if tree_root is not None:
                        bindings = [
                            VectorAccess(binding.index, binding.direction, "mn",
                                         offset_bytes=int((width - 1) * word), group_indices=1,
                                         group_stride_bytes=int(width * word))
                            if binding.index == tree_root else binding for binding in bindings
                        ]
                    accesses.update(vector_schedule="pointwise", vector_accesses=tuple(bindings))
                conversions = ((local.fmt, "fp32", counts["convert"], False),) if counts.get("convert") else ()
                b.vector(f"{label}.{name}", counts, shape=(rows, length), cfmt=fmt,
                         dependency=tuple(chain), conversions=conversions,
                         implementation=implementation, **accesses)

            payload = rows * count * element
            # A slice of the row-major head: one segment per row, at a known offset and stride.
            segments = (AddressSpan(local.name, int(offset * element), int(count * element), "read",
                                    int(rows), int(shard * element)),)
            if tp > 1:
                # A partial shard-column slice of a row-major multirow head
                # is strided. Pack its row segments directly into the sending
                # rank's block of the receive tile (in-place all-gather).
                if rows > 1 and count < shard:
                    b.gather(f"{label}.pack", rows, count * element, src=[(local, payload)],
                             outs=[(tile, payload)], spans=segments)
                    endpoints = (Access(tile, read_bytes=payload, write_bytes=received - payload),)
                else:
                    endpoints = (Access(local, read_bytes=payload), Access(tile, write_bytes=received))
                b.collective(f"{label}.allgather", "all_gather", received, tp, "tp", accesses=endpoints)
            else:
                b.gather(f"{label}.load", rows, count * element, src=[(local, received)], outs=[(tile, received)],
                         spans=segments)

            def counts(steps, n):
                return {op: steps.count(op) * n for op in dict.fromkeys(steps)}

            def tree_views(pairs, write_both):
                if not indexed_tree:
                    return {}
                block = width // pairs
                group = {"group_indices": 1, "group_stride_bytes": int(block * word)}
                siblings = {**group, "values_per_index": 2, "offset_bytes": int((block // 2 - 1) * word),
                            "value_stride_bytes": int(block // 2 * word)}
                output = siblings if write_both else {**group, "offset_bytes": int((block - 1) * word)}
                return {"vector_schedule": "pointwise", "vector_accesses": (
                    VectorAccess(0, "read", "mn", **siblings), VectorAccess(0, "write", "mn", **output),
                )}

            # Compare only valid scores. A full FP32 tile is a physical backing
            # allocation; a last partial tile carries only its actual gathered payload.
            if phase in ("greedy", "max"):
                if transform:
                    vector("scores", counts(transform, points), score_dependency,
                           rw=[(tile, points * element, points * word)],
                           implementation={"exp": {"expm1": 1}} if b.cfg.logit_softcap else None)
                previous = bool(offset and not greedy)
                comps = max(0, valid - 1) + previous
                tree = {}
                if contiguous:
                    carry = (VectorAccess(1, "read", "m"),) if previous else ()
                    tree = {"vector_schedule": "tree_reduce", "vector_accesses": (
                        VectorAccess(0, "read", "mn"), *carry, VectorAccess(1 + len(carry), "write", "m"),
                    )}
                # A one-element copy has no arithmetic.
                vector("maximum", {"compare": rows * comps} if comps else {},
                       ("compare",) * ((valid - 1).bit_length() + previous),
                       ins=[(tile, points * word), *([(maximum, row_bytes)] if previous else [])],
                       outs=[(block_max, row_bytes)], **tree)
                if not greedy:
                    continue
                # FP equality emits a predicate in each tile slot, then int32
                # compare/select maps a valid lane to its global token ID or INT_MAX.
                equality = {"vector_schedule": "pointwise", "vector_accesses": (
                    VectorAccess(0, "read", "m"), VectorAccess(1, "read", "mn"), VectorAccess(1, "write", "mn"),
                )} if contiguous else {}
                vector("equal", {"compare": points}, ("compare",), ins=[(block_max, row_bytes)],
                       rw=[(tile, points * word, points * word)],
                       implementation={"compare": {"compare": 2, "predicate": 1}}, **equality)
                vector("min_id", {"compare": rows * (2 * valid - 1), "add": points}, ("add", "compare") +
                       ("compare",) * (valid - 1).bit_length(), fmt="int32", ins=[(tile, points * word)],
                       outs=[(tile_id, row_bytes)], implementation={"compare": {
                           "int_compare": (valid - 1) / (2 * valid - 1), "select": 1}})
                if offset:
                    # FP comparisons produce word predicates for the int32
                    # selections: greater ? new : equal ? min(old,new) : old.
                    vector("order", {"compare": 2 * rows}, ("compare",), length=1, scalar_rows=True,
                           ins=[(block_max, row_bytes), (maximum, row_bytes)],
                           outs=[(greater, row_bytes), (equal, row_bytes)],
                           implementation={"compare": {"compare": 1, "predicate": 0.5}})
                    vector("keep_max", {"compare": rows}, ("compare",), length=1, scalar_rows=True,
                           ins=[(block_max, row_bytes)], rw=[(maximum, row_bytes, row_bytes)],
                           implementation={"compare": {"select": 1}})
                    vector("keep_id", {"compare": 3 * rows}, ("compare",) * 3, length=1, scalar_rows=True, fmt="int32",
                           ins=[(greater, row_bytes), (equal, row_bytes), (tile_id, row_bytes)], rw=[(chosen, row_bytes, row_bytes)],
                           implementation={"compare": {"int_compare": 1 / 3, "select": 1}})
                else:
                    vector("start_max", {}, length=1, ins=[(block_max, row_bytes)], outs=[(maximum, row_bytes)])
                    vector("start_id", {}, length=1, fmt="int32", ins=[(tile_id, row_bytes)], outs=[(chosen, row_bytes)])
                continue

            # Shift before applying temperature. When T > 1, subtract half-
            # scores first so opposite-sign finite extremes do not overflow.
            # The actual maximum is retained unscaled across all passes.
            if temp > 1:
                shift = ("mul", "mul", "add", "div", "mul")
            else:
                shift = ("add",) if temp == 1 else ("add", "div")
            weight = transform + shift + ("exp",)
            shift_path = shift[1:] if temp > 1 else shift  # the two half-score multiplies are parallel
            weight_views = {}
            if local.fmt == "fp32" and valid == width and (tp == 1 or rows == 1):
                weight_views = {"vector_schedule": "pointwise", "vector_accesses": (
                    VectorAccess(0, "read", "m"), VectorAccess(1, "read", "mn"), VectorAccess(1, "write", "mn"),
                )}
            elif valid == width and local.fmt != "fp32":
                def rank_blocks(size):
                    if tp == 1 or rows == 1:
                        return {}
                    return {"group_indices": count, "group_stride_bytes": int(count * size),
                            "group_offsets_bytes": tuple(int(rank * rows * count * size) for rank in range(tp))}

                weight_views = {"vector_schedule": "packed_pointwise", "vector_accesses": (
                    VectorAccess(0, "read", "m"),
                    VectorAccess(1, "read", "mn", packed_fmt=local.fmt, **rank_blocks(element)),
                    VectorAccess(1, "write", "mn", **rank_blocks(word)),
                )}
            vector("weights", counts(weight, points), score_dependency + shift_path + ("exp",), ins=[(maximum, row_bytes)],
                   rw=[(tile, points * element, size)],
                   implementation={"exp": {"exp": 0.5, "expm1": 0.5}} if b.cfg.logit_softcap else None, **weight_views)
            # Each sibling pair stores its sum in the right slot. During the
            # selection pass preserve the left mass in its slot, replacing it
            # by +infinity if the right mass is zero. The same width slots now
            # contain every split for the descent plus the root sum.
            for layer in range(depth):
                pairs = width >> (layer + 1)
                n = rows * pairs
                select = phase == "select"
                vector(f"reduce.{layer}", {"add": n, **({"compare": 2 * n} if select else {})},
                       ("compare", "compare") if select else ("add",), length=pairs,
                       rw=[(tile, 2 * n * word, (2 if select else 1) * n * word)], **tree_views(pairs, select))
            acc, carry = (total, error) if phase == "sum" else (prefix, prefix_error)
            # Compensated nonnegative prefix. With tile mass w > 0, use
            # y = w - carry, s = max(old, old + y), carry = (s-old)-y.
            # For w == 0 retain both old values. This preserves monotonicity
            # and prevents an empty tile from acquiring a rounding interval.
            # Total and selection replay exactly the same recurrence.
            if not offset:
                previous_inputs = []
                accumulation = ()
            else:
                previous_inputs = [(acc, row_bytes), (carry, row_bytes)]
                accumulation = ("add", "add", "compare", "add", "add", "compare")
            # The zero-mass predicate runs in parallel with the arithmetic,
            # then predicates both the sum and carry writes.
            acc_counts = counts(accumulation, rows)
            if offset:
                acc_counts["compare"] += 2 * rows
            if phase == "select":
                # prefix_before <= t < prefix_after. Empty subtrees are never
                # selected. Clamp a rounded residual at zero; the sentinels
                # also cover rounding a residual up to the whole tile mass.
                selection = ("compare", "compare", "compare", "add", "compare", "compare")
                selection_counts = counts(selection, rows)
                for kind, amount in acc_counts.items():
                    selection_counts[kind] = selection_counts.get(kind, 0) + amount
                root_inputs = [(threshold, row_bytes), *previous_inputs]
                root_outputs = [(acc, row_bytes), (carry, row_bytes)]
                vector("root", selection_counts, accumulation + ("compare", "compare", "compare"), length=1,
                       scalar_rows=indexed_tree, tree_root=len(root_inputs) + len(root_outputs),
                       ins=root_inputs, rw=[(tile, row_bytes, row_bytes)], outs=root_outputs)
            else:
                vector("accumulate", acc_counts, accumulation, length=1, scalar_rows=indexed_tree, tree_root=0,
                       ins=[(tile, row_bytes), *previous_inputs], outs=[(acc, row_bytes), (carry, row_bytes)])
                continue
            # Replace (split, threshold) with two child thresholds. A
            # negative threshold marks an inactive node. All splits read both
            # old values before either destination in the pair is overwritten.
            for layer in reversed(range(depth)):
                pairs = width >> (layer + 1)
                n = rows * pairs
                vector(f"descend.{layer}", {"compare": 3 * n, "add": n}, ("compare", "add", "compare"),
                       length=pairs, rw=[(tile, 2 * n * word, 2 * n * word)],
                       implementation={"compare": {"compare": 1 / 3, "select": 2 / 3}}, **tree_views(pairs, True))
            active = {"vector_schedule": "pointwise", "vector_accesses": (
                VectorAccess(0, "read", "mn"), VectorAccess(0, "write", "mn"),
            )} if contiguous else {}
            vector("active", {"compare": points}, ("compare",), rw=[(tile, points * word, points * word)], **active)
            # Select global ID = rank*shard + offset + lane (base supplied by
            # the static layout), or -1. Max combines disjoint active lanes.
            extra = int(offset > 0)
            vector("id", {"add": points, "compare": rows * (2 * valid - 1 + extra)},
                   ("add", "compare") + ("compare",) * ((valid - 1).bit_length() + extra),
                   fmt="int32", ins=[(tile, points * word), *([(chosen, row_bytes)] if extra else [])],
                   outs=[(chosen, row_bytes)], implementation={"compare": {
                       "select": valid / (2 * valid - 1 + extra),
                       "int_max": (valid - 1 + extra) / (2 * valid - 1 + extra)}})
        if phase == "sum":
            b.vector("sample.draw", {"mul": rows}, shape=(rows, 1), dependency=("mul",), cfmt="fp32",
                     ins=[(total, row_bytes), (uniform, row_bytes)], outs=[(threshold, row_bytes)],
                     vector_schedule="pointwise", vector_accesses=(VectorAccess(0, "read", "mn"),
                         VectorAccess(1, "read", "mn"), VectorAccess(2, "write", "mn")))
    b.sampling = {"implementation": "streaming", "policy": opt.sampling_policy, "vocabulary": vocab,
                  "temperature": temp, "rows_per_rank": rows, "tile_columns_per_shard": columns,
                  "tile_bytes_per_rank": int(tile.bytes), "passes": 1 if greedy else 3,
                  "tiles_per_pass": math.ceil(shard / columns)}
    b.assumptions.append(
        f"Streaming {opt.sampling_policy} visits {columns} score columns per rank per tile in rank-block order. "
        + ("Greedy ties select the lowest global token ID." if greedy else
           f"Temperature {temp:g}. Three score passes use one shared supplied uniform in [0,1) per row. "
           "Balanced fp32 tile sums feed a compensated row sum. Uniform generation is outside the step.")
    )


# Philox4x32-10 (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC 2011; the round as
# coded in Random123 include/Random123/philox.h, github.com/DEShawResearch/random123): one call returns four 32-bit words after 10 rounds; each round does two 32x32->64-bit multiplies
# (hi and lo halves: 4 multiply results), four XORs, and the key bump adds two words. Per output word, amortised over
# the four words of a call: 10 x 4 / 4 = 10 multiplies and 10 x (4 + 2) / 4 = 15 add-class (XOR, add) operations.
# Word to uniform in (0, 1): one int-to-float conversion and one scaling multiply.
_PHILOX_MUL_PER_WORD = 10 + 1
_PHILOX_ADD_PER_WORD = 15
_PHILOX_CHAIN = ("mul", "add") * 10 + ("convert", "mul")


def gumbel_max_logits(b, local, rows, vocab):
    """Greedy (argmax) or categorical draw by the Gumbel-max trick: token = argmax_i (x_i / T + g_i), g_i = -log(-log u_i).

    Exactly the categorical distribution softmax(x / T) for independent uniform u_i (Gumbel 1954; the
    exponential-race form). One pass reads each local score once; noise comes from a counter-based generator
    keyed by (request, step, token ID), so no uniform is stored. Each rank reduces its shard to one (value,
    ID) pair per row; with tensor parallelism the ranks exchange those pairs and every rank takes the
    maximum, lowest ID on ties. Works on any chip: it needs a vector unit with log, compare and select.
    """
    if not 1 <= vocab <= 1 << 31:
        raise ValueError("sampling requires valid token IDs representable as int32")
    opt, tp = b.c.opt, b.c.tp
    if local.fmt not in FORMAT_BITS:
        raise ValueError(f"gumbel_max sampling: unknown score format {local.fmt!r}")
    temp = _positive_fp32(opt.sampling_temperature, "sampling_temperature")
    shard = math.ceil(vocab / tp)
    valid = min(shard, vocab)      # the last rank's padding columns are never scored
    points = rows * valid
    element = FORMAT_BITS[local.fmt] / 8
    word = FORMAT_BITS["fp32"] / 8
    row_bytes = rows * word
    widen = () if local.fmt == "fp32" else ("convert",)
    cap = ()
    if b.cfg.logit_softcap:
        _positive_fp32(b.cfg.logit_softcap, "logit softcap")
        cap = ("div", "compare", "mul", "exp", "add", "div", "compare", "mul", "compare")
    greedy = opt.sampling_policy == "greedy"
    scale = ("mul",) if temp != 1 and not greedy else ()
    # Per score: widen, cap, scale; noise -log(-log u) (two logs; the negations fold into the next operand's
    # sign); add the noise; running maximum and the select of its ID (compare + select). Greedy: no noise.
    noise = () if greedy else ("exp", "exp", "add")
    per_point = widen + cap + scale + noise + ("compare", "compare")
    counts = {}
    for cls in per_point:
        counts[cls] = counts.get(cls, 0) + points
    if not greedy:
        counts["mul"] = counts.get("mul", 0) + _PHILOX_MUL_PER_WORD * points
        counts["add"] = counts.get("add", 0) + _PHILOX_ADD_PER_WORD * points
        counts["convert"] = counts.get("convert", 0) + points
    exp_impl = None
    if counts.get("exp"):
        logs = 0 if greedy else 2 * points
        exp_impl = {"log_positive_sum": logs / counts["exp"]} if logs else {}
        if cap:
            exp_impl["expm1"] = 1 - exp_impl.get("log_positive_sum", 0)
    # Critical path of one score: generator, two logs, add, then the row's compare tree.
    chain = (() if greedy else _PHILOX_CHAIN) + widen + cap + scale + noise + \
        ("compare",) * max(1, (valid - 1).bit_length())
    chosen = b.act("sampled_token", rows, fmt="int32")
    conversions = ((local.fmt, "fp32", points, False),) if widen else ()
    if tp > 1:
        # Each rank's (value, ID) pair per row in one contiguous local buffer: the gather's single local shard.
        local_pair = b.act("sample_pair", rows * 2, fmt="fp32", scratch=True)
        outs = [(local_pair, 2 * row_bytes)]
    else:
        best = b.act("sample_best", rows, fmt="fp32", scratch=False)
        outs = [(best, row_bytes), (chosen, row_bytes)]
    b.vector("sample.gumbel", counts, shape=(rows, valid), cfmt="fp32", dependency=chain,
             conversions=conversions, implementation={"exp": exp_impl} if exp_impl else None,
             ins=[(local, points * element)], outs=outs)
    if tp > 1:
        pairs = b.act("sample_pairs", rows * tp * 2, fmt="fp32", scratch=True)
        b.collective("sample.pairs_allgather", "all_gather", rows * tp * 2 * word, tp, "tp",
                     accesses=(Access(local_pair, read_bytes=2 * row_bytes),
                               Access(pairs, write_bytes=rows * tp * 2 * word)))
        # Maximum over tp candidates: compare + select of the ID per candidate after the first.
        b.vector("sample.combine", {"compare": 2 * rows * (tp - 1)}, shape=(rows, tp), cfmt="fp32",
                 dependency=("compare",) * max(1, (tp - 1).bit_length()),
                 ins=[(pairs, rows * tp * 2 * word)], outs=[(chosen, row_bytes)])
    b.sampling = {"implementation": "gumbel_max", "policy": opt.sampling_policy, "vocabulary": vocab,
                  "temperature": temp, "rows_per_rank": rows, "passes": 1,
                  "noise": None if greedy else "Philox4x32-10 counter-based, keyed by request, step and token ID"}
    if greedy:
        b.assumptions.append(f"Greedy sampling: one pass over {valid} scores per row per rank, lowest ID on ties.")
        return
    if opt.log_by_recipe:
        b.assumptions.append(
            "Stochastic sampling takes two logs per score; this chip's vector units have no log instruction, so each "
            "runs the log_positive_sum recipe (one divide per log, on the vector unit's dividers). Greedy sampling "
            "(sampling_policy: greedy) takes none.")
    b.assumptions.append(
        f"Gumbel-max categorical sampling at temperature {temp:g}: one pass over {valid} scores per row per rank, "
        "noise -log(-log u) from Philox4x32-10 computed in the step (not stored)"
        + (f"; ranks exchange one (score, ID) pair per row and take the maximum" if tp > 1 else "") + ".")

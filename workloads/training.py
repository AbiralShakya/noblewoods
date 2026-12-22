"""Operation recipes for unsharded optimizer work and data-parallel gradient synchronization."""

from vlsr.ir import Access, Op, format_bytes

OPERAND_CAST_FORMATS = ("fp32", "bf16", "fp16")


def muon_polynomial(parameter, matrices, work, iterations, layer, tensor):
    """Yield Frobenius normalization and X <- aX + (bA + cA²)X, A = XXᵀ.

    Matrix operands that alias (XXᵀ and A²) have one logical read of their storage.
    The mapper prices two operand deliveries to the compute array. Each scratch
    allocation serves all independent matrices of that shape in one parameter.
    """
    fmt = work.fmt
    base = {"phase": "optimizer", "layer": layer, "compute_fmt": fmt}
    for index, (rows, cols, count) in enumerate(matrices):
        m, n = sorted((rows, cols))
        elements, gram_elements = m * n * count, m * m * count
        x_bytes, a_bytes = format_bytes(elements, fmt), format_bytes(gram_elements, fmt)
        scratch_key = f"{m}x{n}x{count}.{fmt}"
        a = tensor(f"opt.gram.{scratch_key}", "activation", a_bytes, fmt, transient=True)
        aa = tensor(f"opt.gram_squared.{scratch_key}", "activation", a_bytes, fmt, transient=True)
        bx = tensor(f"opt.polynomial_product.{scratch_key}", "activation", x_bytes, fmt, transient=True)
        prefix = f"opt.{parameter}"
        matrix_key = f"{m}x{n}.{index}"
        # Sum squares, apply rsqrt with a norm floor, and scale each entry.
        norm_work = {"mul": 2 * elements, "reduce": elements - count, "rsqrt": count, "compare": count}
        yield Op(f"{prefix}.normalize.{matrix_key}", "vector", flops=sum(norm_work.values()), vector_ops=norm_work,
                 accesses=(Access(work, x_bytes, x_bytes),), m=m, n=n, count=count, **base)
        for iteration in range(iterations):
            suffix = f"{matrix_key}.{iteration}"
            yield Op(f"{prefix}.ns_xxt.{suffix}", "matmul", flops=2 * m * m * n * count,
                     accesses=(Access(work, read_bytes=x_bytes), Access(a, write_bytes=a_bytes)),
                     m=m, n=m, k=n, count=count, **base)
            yield Op(f"{prefix}.ns_a2.{suffix}", "matmul", flops=2 * m**3 * count,
                     accesses=(Access(a, read_bytes=a_bytes), Access(aa, write_bytes=a_bytes)),
                     m=m, n=m, k=m, count=count, **base)
            yield Op(f"{prefix}.gram_polynomial.{suffix}", "vector", flops=3 * gram_elements,
                     vector_ops={"mul": gram_elements, "fma": gram_elements},
                     accesses=(Access(a, a_bytes, a_bytes), Access(aa, read_bytes=a_bytes)),
                     m=m, n=m, count=count, **base)
            yield Op(f"{prefix}.ns_bx.{suffix}", "matmul", flops=2 * m * m * n * count,
                     accesses=(Access(a, read_bytes=a_bytes), Access(work, read_bytes=x_bytes),
                               Access(bx, write_bytes=x_bytes)), m=m, n=n, k=m, count=count, **base)
            yield Op(f"{prefix}.iterate.{suffix}", "vector", flops=2 * elements, vector_ops={"fma": elements},
                     accesses=(Access(work, x_bytes, x_bytes), Access(bx, read_bytes=x_bytes)),
                     m=m, n=n, count=count, **base)


def gradient_bucket(name, gradients, group, tensor, *, local_group=None):
    """Construct per-rank chunk buffers and the dependencies of a one-way ring."""
    fmt = gradients[0].fmt
    count = int(sum(g.bytes for g in gradients) / format_bytes(1, fmt))
    elements = (count + (-count % group)) // group
    size = format_bytes(elements, fmt)
    chunks = [tensor(f"{name}.chunk.{index}", "gradient", size, fmt) for index in range(group)]
    base = {"phase": "train_bwd", "compute_fmt": fmt}
    ops = [Op(f"{name}.pack", "vector", flops=0, m=1, n=elements * group,
              accesses=tuple(Access(g, read_bytes=g.bytes) for g in gradients)
              + tuple(Access(c, write_bytes=size) for c in chunks), **base)]
    transfers = {}

    def ring(blocks, scope, *, reduce, stripes=1):
        peers = len(blocks)
        if peers == 1:
            return
        chunk_count = len(blocks[0])
        message = chunk_count * size
        scratch = tensor(f"{name}.receive", "gradient", size * width, fmt)
        phase = "reduce_scatter" if reduce else "all_gather"
        for step in range(peers - 1):
            # Rank r starts with r in reduce-scatter and owns r+1 after its final add.
            # Every rank has the same access pattern with its block indices rotated by r.
            sent = (int(not reduce) - step) % peers
            received = (sent - 1) % peers
            outgoing, incoming = blocks[sent], blocks[received]
            round_name = f"{name}.{scope}.{phase}.{step}"
            reads = tuple(Access(c, read_bytes=size) for c in outgoing)
            writes = ((Access(scratch, write_bytes=message),) if reduce else
                      tuple(Access(c, write_bytes=size) for c in incoming))
            ops.append(Op(round_name, "collective", flops=0, collective="p2p", collective_bytes=message,
                          accesses=reads + writes, deps=(ops[-1].name,), **base))
            transfers[round_name] = {"axis": "dp", "group_size": peers, "payload_bytes": message,
                                     "ring_scope": scope, "package_stripes": stripes, "sequence": name}
            if reduce:
                adds = chunk_count * elements
                ops.append(Op(f"{round_name}.add", "vector", flops=adds, m=1, n=adds, vector_ops={"add": adds},
                              accesses=(Access(scratch, read_bytes=message),)
                              + tuple(Access(c, size, size) for c in incoming), deps=(round_name,), **base))

    width = group // local_group if local_group else 1
    receive_blocks = [chunks[i:i + width] for i in range(0, group, width)]
    scope = "within" if local_group else "direct"
    ring(receive_blocks, scope, reduce=True)
    if width > 1:
        owned = [(c,) for c in receive_blocks[1 % len(receive_blocks)]]
        ring(owned, "between", reduce=True, stripes=local_group)
        ring(owned, "between", reduce=False, stripes=local_group)
    ring(receive_blocks, scope, reduce=False)
    remaining = count
    reads = []
    for chunk in chunks:
        used = min(remaining, elements)
        if used:
            reads.append(Access(chunk, read_bytes=format_bytes(used, fmt)))
        remaining -= used
    ops.append(Op(f"{name}.unpack", "vector", flops=0, m=1, n=count, deps=(ops[-1].name,),
                  accesses=tuple(reads) + tuple(Access(g, write_bytes=g.bytes) for g in gradients), **base))
    return ops, transfers


def materialize_matrix_inputs(ops, tensor):
    """Cast distinct tensor versions once before their first matrix consumer."""
    from dataclasses import replace

    result = []
    converted = {}
    for op in ops:
        floating_matrix = op.kind == "matmul" and op.compute_fmt in OPERAND_CAST_FORMATS
        accesses = []
        for access in op.accesses:
            source = access.tensor
            if (floating_matrix and access.read_bytes and not access.write_bytes
                    and source.fmt in OPERAND_CAST_FORMATS and source.fmt != op.compute_fmt):
                key = source.name, access.read_bytes, op.compute_fmt
                target = converted.get(key)
                if target is None:
                    elements = access.read_bytes / format_bytes(1, source.fmt)
                    # A value that never leaves a fused kernel is cast inside that kernel.
                    inside = {"fusion_group": op.fusion_group, "fusion_kind": op.fusion_kind} if source.transient else {}
                    target = tensor(f"{op.name}.operand.{len(accesses)}", "activation",
                                    format_bytes(elements, op.compute_fmt), op.compute_fmt, shared=False,
                                    transient=source.transient)
                    result.append(Op(f"{target.name}.cast", "vector", op.phase, elements, op.compute_fmt,
                                     (access, Access(target, write_bytes=target.bytes)),
                                     m=int(elements), n=1, vector_ops={"convert": elements}, layer=op.layer, **inside))
                    converted[key] = target
                access = Access(target, read_bytes=target.bytes)
            accesses.append(access)
        result.append(replace(op, accesses=tuple(accesses)) if tuple(accesses) != op.accesses else op)
        for access in op.accesses:
            if access.write_bytes:
                for key in tuple(converted):
                    if key[0] == access.tensor.name:
                        del converted[key]
    return result

"""The kernels eager PyTorch launches around the matrix products and attention of a training step (BuildOptions execution_style="eager").

The builder describes a compiled step: a norm, an activation or a residual add is one kernel, and values between products are bf16. Eager
PyTorch under bf16 autocast runs one kernel per tensor operation, forward and backward, and keeps that stream in fp32. ``expand`` keeps every
matrix product and attention kernel as built and replaces the rest with that list, one operation a kernel, with the bytes each reads and writes.

The list was read off PyTorch 2.14 and transformers 5.25.1 (repro/eager_trace.py; data/eager_trace holds the traces, which
tests/test_eager_kernels.py compares with this file). Scope: a dense decoder of RMSNorm, full attention and a gated SiLU MLP without biases, on
one chip, one microbatch. Anything else is refused. Not modelled: idle time between kernels, larger saved tensors, hits in the L2 cache.
Derivation and result: docs/predictions/eager_small_kernels.md, docs/results/eager_small_kernels.md."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

from vlsr.ir import Access, Op, Tensor, Workload, format_bytes

STYLES = ("compiled", "eager")
F32, B16 = "fp32", "bf16"
Buffers = Sequence[Tuple[float, str]]        # (elements, format) of each tensor a kernel reads or writes
# A row of log-softmax longer than shared memory is read three times: its maximum, its sum, the write. Its backward reads the gradient twice.
SOFTMAX_READS, SOFTMAX_GRADIENT_READS = 3, 2


class _Emit:
    """Appends kernels. Their tensors come from one heap a format, PyTorch's caching allocator, and not from a tensor each: the engine would
    keep small tensors of its own in on-die memory, and nothing holds PyTorch's there."""

    def __init__(self):
        self.ops: List[Op] = []
        self.classes: Dict[str, str] = {}
        self.prefix, self.phase, self.layer = "", "train_fwd", None

    def __call__(self, name: str, kind: str, reads: Buffers, writes: Buffers, ops: Dict[str, float] | None = None) -> None:
        base = name = f"{self.prefix}.{name}"
        repeat = 1
        while name in self.classes:
            repeat += 1
            name = f"{base}_{repeat}"
        self.classes[name] = kind
        n = max(e for e, _ in (*reads, *writes))
        ops = {k: v for k, v in (ops or {}).items() if v}
        moved = {}
        for way, buffers in enumerate((reads, writes)):
            for elements, fmt in buffers:
                moved.setdefault(fmt, [0.0, 0.0])[way] += float(format_bytes(elements, fmt))
        accesses = [Access(Tensor(f"eager.heap.{fmt}", "activation", 0.0, fmt, shared_across_batch=False), r, w) for fmt, (r, w) in moved.items()]
        self.ops.append(Op(name=name, kind="vector", phase=self.phase, flops=float(sum(v * (2 if k == "fma" else 1) for k, v in ops.items())),
                           compute_fmt=F32, accesses=tuple(accesses), m=1, n=int(n), vector_ops=ops, layer=self.layer))

    def sized(self, layers: int) -> List[Op]:
        """The kernels, with each heap as large as the outputs of one layer (values freed after use) and no smaller than its largest access."""
        written, largest = {}, {}
        ours = [op for op in self.ops if op.name in self.classes]
        for a in (a for op in ours for a in op.accesses):
            written[a.tensor.name] = written.get(a.tensor.name, 0.0) + a.write_bytes
            largest[a.tensor.name] = max(largest.get(a.tensor.name, 0.0), a.read_bytes, a.write_bytes)
        size = {name: max(written[name] / layers, largest[name]) for name in written}
        return [replace(op, accesses=tuple(replace(a, tensor=replace(a.tensor, bytes=size[a.tensor.name])) for a in op.accesses))
                if op.name in self.classes else op for op in self.ops]

    # Element-wise kernels. ``n`` elements; ``other`` is a second operand, (elements, format).
    def cast(self, name, n, frm, to):
        self(name, "casts and copies", [(n, frm)], [(n, to)], {"convert": n})

    def copy(self, name, n, fmt, read=None):
        self(name, "casts and copies", [(read or n, fmt)], [(n, fmt)])

    def mul(self, name, n, *reads, to=F32):
        self(name, "multiply, negate", reads, [(n, to)], {"mul": n})

    def add(self, name, n, *reads, to=F32):
        self(name, "add", reads, [(n, to)], {"add": n})

    def reduce(self, name, n, to, fmt=F32):
        self(name, "reductions", [(n, fmt)], [(to, fmt)], {"reduce": n})

    def fill(self, name, n, fmt):
        self(name, "other", [], [(n, fmt)])


def _rms(e: _Emit, n: float, rows: float, width: float, inner: str) -> None:
    """transformers' RMSNorm of ``n`` elements in ``rows`` rows. ``inner``: the format its input arrives in (it computes in fp32)."""
    if inner != F32:
        e.cast("to_fp32", n, inner, F32)
    e("square", "powers", [(n, F32)], [(n, F32)], {"mul": n})
    e.reduce("mean", n, rows)
    e.add("eps", rows, (rows, F32))
    e("rsqrt", "powers", [(rows, F32)], [(rows, F32)], {"rsqrt": rows})
    e.mul("normalize", n, (n, F32), (rows, F32))
    if inner != F32:
        e.cast("from_fp32", n, F32, inner)
    e.mul("scale", n, (width, F32), (n, inner))


def _rms_backward(e: _Emit, n: float, rows: float, width: float, inner: str, shared_input: bool = False) -> None:
    e.mul("scale_dx", n, (n, F32), (width, F32))
    e.mul("scale_dw", n, (n, F32), (n, inner))
    e.reduce("scale_dw_sum", n, width)
    if inner != F32:
        e.cast("from_fp32", n, F32, inner)
        e.cast("to_fp32", n, inner, F32)
    e.mul("normalize_dr", n, (n, F32), (n, F32))
    e.mul("normalize_dx", n, (n, F32), (rows, F32))
    e.reduce("normalize_dr_sum", n, rows)
    if shared_input:
        e.add("accumulate_residual", n, (n, F32), (n, F32))
    e("rsqrt_cube", "powers", [(rows, F32)], [(rows, F32)], {"mul": 2 * rows})
    e.mul("rsqrt_half", rows, (rows, F32))
    e.mul("rsqrt_dx", rows, (rows, F32), (rows, F32))
    e.mul("mean_dx", n, (rows, F32))                     # the row's gradient spread over the row and divided by its length
    e("square_x1", "powers", [(n, F32)], [(n, F32)])     # x ** (2 - 1): a copy
    e.mul("square_2x", n, (n, F32))
    e.mul("square_dx", n, (n, F32), (n, F32))
    e.add("accumulate", n, (n, F32), (n, F32))
    if inner != F32:
        e.cast("to_input", n, F32, inner)


def _rope(e: _Emit, name: str, n: float, table: float, fmt: str) -> None:
    e.mul(f"{name}_cos", n, (n, fmt), (table, F32))
    e.mul(f"{name}_neg", n / 2, (n / 2, fmt), to=fmt)
    e.copy(f"{name}_cat", n, fmt)
    e.mul(f"{name}_sin", n, (n, fmt), (table, F32))
    e.add(f"{name}_add", n, (n, F32), (n, F32))


def _rope_backward(e: _Emit, name: str, n: float, table: float, fmt: str) -> None:
    def product(part):
        e.mul(f"{name}_{part}", n, (n, F32), (table, F32))
        if fmt != F32:
            e.cast(f"{name}_{part}_cast", n, F32, fmt)
    product("sin_dx")
    e.mul(f"{name}_neg", n / 2, (n / 2, fmt), to=fmt)
    for half in ("high", "low"):                         # the backward of a slice: a tensor of zeros, then the half
        e(f"{name}_{half}_zero", "casts and copies", [], [(n, fmt)])
        e.copy(f"{name}_{half}", n / 2, fmt)
    e.add(f"{name}_halves", n, (n, fmt), (n, fmt), to=fmt)
    product("cos_dx")
    e.add(f"{name}_add", n, (n, fmt), (n, fmt), to=fmt)


def _tall(cfg, op: Op) -> bool:
    """Whether the parameter of this update has more rows (outputs) than columns, so Muon works on its transpose."""
    a, m, h = cfg.layers[op.layer].mixer, cfg.layers[op.layer].mlp, cfg.hidden_size
    outputs = {"q_proj": a.n_heads * a.head_dim, "k_proj": a.n_kv_heads * a.head_dim, "v_proj": a.n_kv_heads * a.head_dim, "gate_up": m.intermediate}
    return any(f".{name}." in op.name and rows > h for name, rows in outputs.items())


def _optimizer(e: _Emit, op: Op, matrices: Dict[str, List[Tuple[int, int]]], cfg) -> None:
    """torch.optim.Muon (torch/optim/_muon.py), one matrix at a time. AdamW, SGD and Lion are fused kernels already and stay."""
    parameter, _, rest = op.name.partition(".normalize.")
    if rest:
        for _ in range(op.count):
            matrices.setdefault(parameter, []).append((op.m, op.n))
            n = float(op.m * op.n)
            e("momentum_lerp", "Muon vectors", [(n, F32)] * 2, [(n, F32)], {"add": n, "fma": n})
            e("nesterov_lerp", "Muon vectors", [(n, F32)] * 2, [(n, F32)], {"add": n, "fma": n})
            e("to_bf16", "Muon vectors", [(n, F32)], [(n, B16)], {"convert": n})
            e("norm", "Muon vectors", [(n, B16)], [(1, B16)], {"mul": n, "reduce": n})
            e("clamp", "Muon vectors", [(1, B16)], [(1, B16)], {"compare": 1})
            e("divide", "Muon vectors", [(n, B16), (1, B16)], [(n, B16)], {"div": n})
    elif ".gram_polynomial." in op.name or ".iterate." in op.name:
        # Both sums are inside the products (addmm). In bf16 PyTorch 2.14 copies the tensor it adds only when that is not row-major: a tall
        # matrix's transpose, in the first iteration (Blas.cpp, canUseAddmmCudaLtWithDistinctCAndD).
        if ".iterate." in op.name and op.name.endswith(".0") and _tall(cfg, op):
            for _ in range(op.count):
                e("addmm_copy", "Muon vectors", [(float(op.m * op.n), B16)], [(float(op.m * op.n), B16)])
    elif op.name.endswith(".muon_update"):
        for m, n in matrices[op.name[:-len(".muon_update")]]:
            e("decay", "Muon vectors", [(m * n, F32)], [(m * n, F32)], {"mul": m * n})
            e("update", "Muon vectors", [(m * n, F32), (m * n, B16)], [(m * n, F32)], {"fma": m * n})
    elif op.kind == "matmul" and op.count > 1:                         # a product a call: each runs its own waves of tiles
        share = [replace(a, read_bytes=a.read_bytes / op.count, write_bytes=a.write_bytes / op.count) for a in op.accesses]
        e.ops.extend(replace(op, name=f"{op.name}.{i}", flops=op.flops / op.count, count=1, accesses=tuple(share)) for i in range(op.count))
    elif not op.name.endswith(".muon_momentum"):                       # that one is the two lerps and the cast above
        # A fused update (AdamW, SGD, Lion) writes no bf16 copy of the weights: the forward pass casts them.
        keep = [i for i, a in enumerate(op.accesses) if a.tensor.cls not in ("weight", "embedding_table") or a.read_bytes]
        work = {k: v for k, v in op.vector_ops.items() if k != "convert"}
        if len(keep) < len(op.accesses):
            op = replace(op, accesses=tuple(op.accesses[i] for i in keep), vector_ops=work, vector_conversions=(),
                         flops=op.flops - op.vector_ops.get("convert", 0.0),
                         vector_accesses=tuple(replace(b, index=keep.index(b.index)) for b in op.vector_accesses if b.index in keep))
        e.ops.append(op)


def check(cfg, chips: int, microbatches: int) -> None:
    why = None
    if chips > 1 or microbatches > 1:
        why = "it covers one chip and one microbatch"
    for layer in cfg.layers:
        a, m = layer.mixer, layer.mlp
        plain = (getattr(a, "kind", None) == "full" and not (a.q_bias or a.k_bias or a.v_bias or a.o_bias or a.output_gate or a.sinks or a.v_norm
                 or a.kv_short_conv or a.rel_bias_dim or a.shared_kv_proj or a.q_clip_scale) and a.rotary_dim == a.head_dim
                 and m is not None and m.kind == "dense" and m.gated and not m.bias and m.activation == "silu"
                 and not (layer.post_norms or layer.ngram or layer.residual_convs or layer.hyper_connection or layer.attn_res_queries))
        if not plain:
            why = f"layer {layer.index} is not RMSNorm, full attention and a gated SiLU MLP without biases"
            break
    if why:
        raise ValueError(f"execution_style='eager': {why}; use execution_style='compiled'")


def expand(wl: Workload, cfg, *, batch: int, tokens: int) -> Workload:
    """``wl`` with its small operations replaced. ``batch`` sequences of ``tokens`` new tokens."""
    check(cfg, int(wl.meta.get("chips", 1)), int(wl.meta.get("parallelism", {}).get("microbatches", 1)))
    n, h, vocab = float(batch * tokens), float(cfg.hidden_size), float(cfg.vocab_size)
    e = _Emit()

    def kept(op: Op) -> bool:
        return op.kind == "matmul" or (op.fusion_kind or "").startswith("attention")

    def at(op: Op) -> Tuple[str, object]:
        """Its name inside the layer, and the layer. Sets where the next kernels are recorded."""
        e.phase, e.layer = op.phase, op.layer
        inside = op.name.split(".", 1)[1] if op.layer is not None else op.name
        e.prefix = op.name
        return inside, None if op.layer is None else cfg.layers[op.layer]

    matrices: Dict[str, List[Tuple[int, int]]] = {}
    for op in wl.ops:
        inside, layer = at(op)
        backward = op.phase == "train_bwd"
        if op.phase == "optimizer":
            _optimizer(e, op, matrices, cfg)
            continue
        if layer is not None:
            a = layer.mixer
            d, q, kv = float(a.head_dim), float(a.n_heads), float(a.n_kv_heads)
            ff = float(layer.mlp.intermediate)
            fmt = F32 if a.qk_norm else B16
        weights = {"q_proj": lambda: [h * q * d], "k_proj": lambda: [h * kv * d], "v_proj": lambda: [h * kv * d], "o_proj": lambda: [h * q * d],
                   "mlp.gate_up": lambda: [h * ff, h * ff], "mlp.down": lambda: [h * ff], "lm_head": lambda: [h * vocab]}
        if op.kind == "matmul" and not backward and inside in weights:
            for size in weights[inside]():
                e.cast("weight_to_bf16", size, F32, B16)
                if inside not in ("o_proj", "mlp.down"):
                    e.cast("input_to_bf16", n * h, F32, B16)
        if op.kind == "matmul" and inside == "o_proj.bwd_dx":
            e.cast("gradient_to_bf16", n * h, F32, B16)          # the residual sum is fp32, the projection's output bf16
        if op.kind == "matmul" and inside == "mlp.down.bwd_dx":
            e.cast("gradient_to_bf16", n * h, F32, B16)
        if op.kind == "matmul" and backward and inside in ("q_proj.bwd_dx", "k_proj.bwd_dx", "v_proj.bwd_dx"):
            e.copy("gradient_contiguous", n * d * (q if inside[0] == "q" else kv), B16)
        if kept(op):
            e.ops.append(op)
        if kept(op) and op.kind == "matmul" and backward:
            target, _, way = inside.rpartition(".bwd_")
            if way == "dw" and target in weights:
                for size in weights[target]():
                    e.cast("gradient_to_fp32", size, B16, F32)
            if way == "dx" and target in weights and target not in ("o_proj", "mlp.down"):
                for i, _ in enumerate(weights[target]()):
                    e.cast("gradient_to_fp32", n * h, B16, F32)
                    if i or target in ("k_proj", "q_proj"):      # the second and third readers of one input: gradients add
                        e.add("accumulate", n * h, (n * h, F32), (n * h, F32))
        if kept(op):
            continue
        if inside in ("input_norm", "post_attn_norm", "final_norm"):
            _rms(e, n * h, n, h, F32)
        elif inside in ("input_norm.bwd", "post_attn_norm.bwd", "final_norm.bwd"):
            _rms_backward(e, n * h, n, h, F32, shared_input=layer is not None)
        elif inside == "qk_norm":
            for heads in (q, kv):
                _rms(e, n * heads * d, n * heads, d, B16)
        elif inside == "qk_norm.bwd":
            for heads in (kv, q):
                _rms_backward(e, n * heads * d, n * heads, d, B16)
        elif inside == "rope":
            for name, heads in (("q", q), ("k", kv)):
                _rope(e, name, n * heads * d, tokens * d, fmt)
            if q != kv:                                          # each key and value head is copied out to its query heads
                e.copy("repeat_k", n * q * d, F32, read=n * kv * d)
                e.copy("repeat_v", n * q * d, B16, read=n * kv * d)
            for name in ("q", "k"):
                e.cast(f"{name}_to_bf16", n * q * d, F32, B16)
        elif inside == "rope.bwd":
            for name in ("q", "k"):
                e.cast(f"{name}_to_fp32", n * q * d, B16, F32)
            if q != kv:
                e.reduce("repeat_v", n * q * d, n * kv * d, B16)
                e.reduce("repeat_k", n * q * d, n * kv * d, F32)
            for name, heads in (("k", kv), ("q", q)):
                _rope_backward(e, name, n * heads * d, tokens * d, fmt)
        elif inside == "mlp.act":
            e("silu", "SiLU", [(n * ff, B16)], [(n * ff, B16)], {"exp": n * ff, "mul": n * ff})
            e.mul("gate", n * ff, (n * ff, B16), (n * ff, B16), to=B16)
        elif inside == "mlp.act.bwd":
            e.mul("gate_du", n * ff, (n * ff, B16), (n * ff, B16), to=B16)
            e.mul("gate_dg", n * ff, (n * ff, B16), (n * ff, B16), to=B16)
            e("silu_dx", "SiLU", [(n * ff, B16)] * 2, [(n * ff, B16)], {"exp": n * ff, "mul": 2 * n * ff})
        elif inside in ("attn_residual_add", "mlp_residual_add"):
            e.add("sum", n * h, (n * h, F32), (n * h, B16))
        elif inside == "embed":
            e("lookup", "other", [(n * h, F32)], [(n * h, F32)])
        elif inside == "cross_entropy":
            rows = n * vocab
            e.cast("logits_to_fp32", rows, B16, F32)
            e("log_softmax", "log-softmax", [(SOFTMAX_READS * rows, F32)], [(rows, F32)], {"exp": rows, "reduce": 2 * rows, "add": 2 * rows})
            e("nll", "other", [(n, F32)], [(1, F32)])
        elif inside == "cross_entropy.bwd":
            rows = n * vocab
            e.fill("nll_zero", rows, F32)
            e("nll_dx", "other", [(n, "int32")], [(n, F32)])
            e("log_softmax_dx", "log-softmax", [(SOFTMAX_GRADIENT_READS * rows, F32), (rows, F32)], [(rows, F32)],
              {"exp": rows, "reduce": rows, "fma": rows})
            e.cast("logits_to_bf16", rows, F32, B16)
        elif inside == "embed.bwd_scatter_add":
            e.fill("zero", h * vocab, F32)
            e("scatter_add", "other", [(n * h, F32)], [(n * h, F32)], {"add": n * h})
            if cfg.tie_word_embeddings:
                e.add("tied", h * vocab, (h * vocab, F32), (h * vocab, F32))
        elif not (".accumulate." in inside or inside.endswith(".cast") or inside.endswith(".grad_zero")):     # emitted where they arise
            raise ValueError(f"execution_style='eager': no kernel list for {op.name!r}")
    e.ops = e.sized(len(cfg.layers))
    names = {op.name for op in e.ops}
    ops = [replace(op, deps=tuple(x for x in op.deps if x in names)) if op.deps else op for op in e.ops]
    return replace(wl, ops=ops, meta={**wl.meta, "eager_kernels": e.classes, "assumptions": [
        *wl.meta.get("assumptions", ()), "eager PyTorch under bf16 autocast: one kernel a tensor operation around the matrix products and attention, "
        "fp32 between products, no hits in the last-level cache (workloads/eager.py)"]})

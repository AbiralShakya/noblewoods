"""Graph and table frontends that produce a :class:`noblewoods.ir.Workload`.

``from_torch_export(exported_program, scenario)``
    Walks the ATen graph of a ``torch.export.ExportedProgram``. Weights are identified from the
    program's graph signature (parameters, buffers, lifted constants), never from node names. Shapes
    and dtypes come from each node's ``meta["val"]``. View-like ops (view, reshape, transpose,
    permute, expand, slice, ...) cost nothing and are traced through, so ``x @ W.t()`` still reads
    the parameter ``W``. Handled: ``mm``, ``addmm``, ``bmm``, ``baddbmm``, ``matmul``, ``linear``,
    ``scaled_dot_product_attention`` (all backends), ``embedding``, ``layer_norm`` / ``rms_norm``,
    softmax, and the common elementwise / reduction ops (counted per output element by class). Any
    other op with a tensor output is listed in ``Workload.meta["unsupported_ops"]`` with a warning
    (``strict=True`` raises instead).

``from_op_table(path_or_dict, scenario)``
    Reads a hand-written operator table in the JSON schema documented in :data:`OP_TABLE_SCHEMA_DOC`
    for one workload step.
    A table describes one specific step; it is validated strictly and is *not* rescaled to another
    batch or context: a Scenario that disagrees with the table's ``batch`` / ``seq_len`` /
    ``phase`` raises.
"""

from __future__ import annotations

import json
import math
import operator
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from noblewoods.ir import FORMAT_BITS, Access, Op, Scenario, Tensor, Workload, ordered_spans

__all__ = ["from_torch_export", "from_op_table", "OP_TABLE_SCHEMA_DOC"]


# --------------------------------------------------------------------------------------
# torch.export
# --------------------------------------------------------------------------------------

# torch dtype name -> IR format (bits per element in noblewoods.ir.FORMAT_BITS)
_DTYPE_FMT = {
    "float32": "fp32", "float": "fp32", "bfloat16": "bf16", "float16": "fp16", "half": "fp16",
    "float8_e4m3fn": "fp8_e4m3", "float8_e5m2": "fp8_e5m2", "int8": "int8", "uint8": "int8",
}
# Integer index tensors (token ids, positions) are counted at their byte width; IR formats are per byte.
_INT_DTYPE_BYTES = {"int64": 8, "long": 8, "int32": 4, "int": 4, "int16": 2, "bool": 1}

_VIEW_OPS = {
    "view", "_unsafe_view", "reshape", "transpose", "t", "permute", "expand", "unsqueeze", "squeeze",
    "slice", "select", "alias", "as_strided", "unflatten", "flatten", "view_as", "expand_as", "split",
    "split_with_sizes", "chunk", "unbind", "narrow", "detach", "lift_fresh_copy", "_reshape_alias",
}
_COPY_OPS = {"clone", "contiguous", "cat", "stack", "copy", "copy_", "_to_copy", "to", "repeat",
             "repeat_interleave", "pad", "constant_pad_nd", "zeros_like", "ones_like",
             "new_zeros", "new_ones", "full_like", "empty_like", "scatter", "index_put", "index_copy",
             "masked_fill", "triu", "tril", "flip", "roll"}
# Element operations per output element, written as the sequence of primitive steps (class names);
# the count of each class is how often it appears. E.g. silu(x) = x * 1 / (1 + exp(-x)).
_ELEMENTWISE_STEPS: Dict[str, Tuple[str, ...]] = {
    "add": ("add",), "sub": ("add",), "rsub": ("add",), "neg": ("add",), "mul": ("mul",), "div": ("div",),
    "reciprocal": ("div",), "exp": ("exp",), "log": ("exp",), "log1p": ("exp",), "sin": ("exp",), "cos": ("exp",),
    "rsqrt": ("rsqrt",), "sqrt": ("rsqrt",), "pow": ("mul",), "square": ("mul",), "abs": ("compare",),
    "relu": ("compare",), "clamp": ("compare", "compare"), "clamp_min": ("compare",), "clamp_max": ("compare",),
    "maximum": ("compare",), "minimum": ("compare",), "where": ("compare",), "eq": ("compare",), "ne": ("compare",),
    "lt": ("compare",), "le": ("compare",), "gt": ("compare",), "ge": ("compare",), "logical_not": ("compare",),
    "sign": ("compare",),
    "sigmoid": ("exp", "add", "div"),                                   # 1 / (1 + exp(-x))
    "silu": ("exp", "add", "div", "mul"),                               # x * sigmoid(x)
    "tanh": ("exp", "add", "add", "div"),                               # (e^2x - 1) / (e^2x + 1)
    # tanh-approximated GELU: 0.5 x (1 + tanh(c (x + a x^3))): x^3 (mul, mul), fma, scale (mul), tanh, add, 0.5 x (mul)
    "gelu": ("mul", "mul", "fma", "mul", "exp", "add", "add", "div", "add", "mul"),
    "softplus": ("exp", "add", "exp"),                                  # log(1 + exp(x))
    "addcmul": ("fma",), "lerp": ("fma",), "floor": ("convert",), "round": ("convert",), "bitwise_xor": ("add",),
    "bitwise_and": ("add",), "remainder": ("div",), "fmod": ("div",), "cumsum": ("add",), "cummax": ("compare",),
    "diff": ("add",), "__and__": ("compare",), "__or__": ("compare",), "__xor__": ("compare",),
    "logical_and": ("compare",), "logical_or": ("compare",), "bitwise_or": ("add",), "bitwise_not": ("add",),
    "erf": ("exp",),
}
# RMSNorm: square, sum-reduce, rsqrt per row, scale by rstd, scale by gamma.
_RMS_STEPS = ("mul", "reduce", "mul", "mul")
# LayerNorm: mean (reduce), subtract mean (add), square, variance (reduce), rsqrt per row, scale, gamma, beta (add).
_LN_STEPS = ("reduce", "add", "mul", "reduce", "mul", "mul", "add")
_SOFTMAX_STEPS = ("compare", "add", "exp", "reduce", "div")          # max, subtract, exp, sum, normalize


def _steps(steps: Sequence[str], n: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for c in steps:
        out[c] = out.get(c, 0.0) + n
    return out


def _vmerge(*ds: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out[k] + v if k in out else v
    return out


def _vflops(vo: Mapping[str, float]) -> float:
    """FLOPs of a vector op: an fma is a multiply and an add."""
    return float(sum(v + (v if k == "fma" else 0.0) for k, v in vo.items()))


_REDUCTIONS = {"sum": "reduce", "mean": "reduce", "amax": "compare", "amin": "compare", "max": "compare",
               "min": "compare", "argmax": "compare", "argmin": "compare", "var": "reduce", "std": "reduce",
               "linalg_vector_norm": "reduce", "norm": "reduce", "prod": "reduce", "topk": "compare",
               "sort": "compare", "any": "compare", "all": "compare"}
_SDPA = {"scaled_dot_product_attention", "_scaled_dot_product_flash_attention",
         "_scaled_dot_product_flash_attention_for_cpu", "_scaled_dot_product_efficient_attention",
         "_scaled_dot_product_cudnn_attention", "_scaled_dot_product_attention_math"}
_COLLECTIVES = {"all_reduce": "all_reduce", "all_gather_into_tensor": "all_gather",
                "reduce_scatter_tensor": "reduce_scatter", "all_to_all_single": "all_to_all"}
_IGNORED = {"sym_size", "sym_numel", "sym_stride", "_assert_tensor_metadata", "_assert_scalar", "arange",
            "full", "zeros", "ones", "empty", "scalar_tensor", "lift_fresh", "dropout", "_set_grad_enabled",
            "wait_tensor", "getitem", "item", "eye", "randn", "rand", "tensor", "_local_scalar_dense"}


def _op_base(target: Any) -> str:
    """'aten.mm.default' -> 'mm'; operator.getitem -> 'getitem'."""
    name = getattr(target, "__name__", None)
    s = str(target)
    if s.startswith(("aten.", "_c10d_functional.", "c10d_functional.")):
        op = s.split(".")[1]
        # in-place overloads (index_copy_, add_) share the functional op's cost; dunders (__and__) stay as named
        return op[:-1] if op.endswith("_") and not op.endswith("__") else op
    return (name or s).split(".")[-1]


def _inplace(target: Any) -> bool:
    """aten in-place overloads end with '_' (index_copy_, add_, copy_): their output aliases arg 0."""
    s = str(target)
    return s.startswith("aten.") and s.split(".")[1].endswith("_") and not s.split(".")[1].startswith("_")


_UPDATE_OPS = {"index_copy", "index_put", "slice_scatter", "scatter", "copy", "index_add"}
# Data-dependent reads: priced as gathers of the elements the indices select, not of the whole source.
_INDEX_OPS = {"index", "index_select", "gather"}


def _arg(node: Any, *names: str) -> Any:
    """Argument of an ATen call by schema name (positional or keyword), first name that is present."""
    schema = getattr(node.target, "_schema", None)
    for name in names:
        if name in node.kwargs:
            return node.kwargs[name]
        if schema is not None:
            for i, a in enumerate(schema.arguments):
                if a.name == name:
                    return node.args[i] if i < len(node.args) else None
    return None


def _reduced(node: Any, in_shape: Sequence[int]) -> int:
    """Length of the reduced dimension(s) of a softmax / reduction node (all dims when none is given)."""
    dims = _arg(node, "dim")
    if dims is None:
        return _numel(in_shape)
    dims = dims if isinstance(dims, (list, tuple)) else [dims]
    return _numel([in_shape[int(d)] for d in dims]) if in_shape else 1


def _collective_buffer(pattern: str, input_bytes: float, output_bytes: float) -> float:
    """Per-participant buffer in nccl-tests' convention: all_gather counts the gathered OUTPUT, the others
    their input (all_reduce: the buffer; reduce_scatter: the input; all_to_all: the send buffer)."""
    return output_bytes if pattern == "all_gather" else input_bytes


def _check_scenario(nodes: Sequence[Any], params: Mapping[str, str], buffers: Mapping[str, str],
                    consts: Mapping[str, str], scenario: Scenario, token_input: Optional[str], shape: Any,
                    by_name: Mapping[str, Any]) -> Dict[str, Any]:
    """The traced token-input and attention shapes must be the Scenario's step; returns what was checked."""
    users = [n for n in nodes if n.op == "placeholder" and n.name not in params and n.name not in buffers
             and n.name not in consts]
    if token_input is not None:
        if token_input not in by_name:
            raise ValueError(f"token_input {token_input!r} is not a graph input; inputs: {[n.name for n in users]}")
        cand = [by_name[token_input]]
    else:
        def dt(n: Any) -> str:
            v = _tensor_vals(_val(n))
            return _dtype_name(v[0].dtype) if v else ""
        cand = [n for n in users if len(shape(n)) == len(("batch", "tokens")) and dt(n) in _INT_DTYPE_BYTES]
        if not cand:
            cand = [n for n in users if len(shape(n)) == len(("batch", "tokens", "hidden")) and dt(n) in _DTYPE_FMT]
    if len(cand) != 1:
        raise ValueError(f"cannot tell the token input among {[n.name for n in users]}; pass token_input=<name>")
    tin = cand[0]
    B, T = shape(tin)[:len(("batch", "tokens"))]
    want_t = 1 if scenario.phase == "decode" else scenario.seq_len
    if (B, T) != (scenario.batch, want_t):
        raise ValueError(f"the graph was traced with {tin.name} = [batch {B}, tokens {T}], but the Scenario asks for "
                         f"phase={scenario.phase} batch={scenario.batch} seq_len={scenario.seq_len} "
                         f"(tokens {want_t}); re-export at the Scenario's shapes")
    keys = sorted({shape(_arg(n, "key"))[-2] for n in nodes if n.op == "call_function" and _op_base(n.target) in _SDPA})
    if scenario.phase == "decode" and keys and keys[-1] != scenario.seq_len:
        raise ValueError(f"decode attention spans {keys[-1]} keys in the graph but the Scenario's seq_len is "
                         f"{scenario.seq_len}")
    return {"token_input": tin.name, "batch": B, "tokens": T, "attention_keys": keys}


def _val(node: Any) -> Any:
    return getattr(node, "meta", {}).get("val")


def _numel(shape: Sequence[int]) -> int:
    return int(math.prod(int(d) for d in shape)) if len(shape) else 1


def _dtype_name(dt: Any) -> str:
    return str(dt).replace("torch.", "")


def _bytes_per_elem(dtype: str) -> float:
    if dtype in _DTYPE_FMT:
        return FORMAT_BITS[_DTYPE_FMT[dtype]] / 8.0
    if dtype in _INT_DTYPE_BYTES:
        return float(_INT_DTYPE_BYTES[dtype])
    raise NotImplementedError(f"dtype {dtype} has no IR format")


def _fmt(dtype: str) -> str:
    return _DTYPE_FMT.get(dtype, "int8")   # integer tensors: bytes are counted with _INT_DTYPE_BYTES


def _tensor_vals(x: Any) -> List[Any]:
    """FakeTensor values in a node output (tensor, or tuple/list of tensors)."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        out = []
        for e in x:
            out += _tensor_vals(e)
        return out
    return [x] if hasattr(x, "shape") and hasattr(x, "dtype") else []


def _forward_nodes(module):
    """Inline grad-mode wrappers, whose forward work is independent of grad mode."""
    nodes = list(module.graph.nodes)
    if not any(n.op == "call_function" and _op_base(n.target) == "wrap_with_set_grad_enabled" for n in nodes):
        return nodes

    graph = type(module.graph)()

    def remapped_args(node, values):
        """Use the caller's FX graph to preserve nested argument types and literals."""
        temporary = graph.node_copy(node, values.__getitem__)
        try:
            return temporary.args
        finally:
            graph.erase_node(temporary)

    def copy_nodes(owner, source, values):
        for node in source:
            if node in values:
                continue
            if node.op == "call_function" and _op_base(node.target) == "wrap_with_set_grad_enabled":
                body_ref = node.args[1]
                body = owner.get_submodule(body_ref.target)
                child_nodes = list(body.graph.nodes)
                inputs = (child for child in child_nodes if child.op == "placeholder")
                bindings = dict(zip(inputs, remapped_args(node, values)[2:], strict=True))
                values[node] = copy_nodes(body, child_nodes, bindings)
                continue
            if node.op == "call_function" and node.target is operator.getitem:
                container = values[node.args[0]]
                if isinstance(container, (tuple, list)):
                    values[node] = container[node.args[1]]
                    continue
            if node.op == "output" and owner is not module:
                return remapped_args(node, values)[0]
            values[node] = graph.node_copy(node, values.__getitem__)

    copy_nodes(module, nodes, {})
    return list(graph.nodes)


def from_torch_export(
    exported_program: Any,
    scenario: Scenario,
    *,
    name: Optional[str] = None,
    dtype_source: str = "graph",
    attention_impl: str = "skip_masked",
    score_fmt: str = "fp32",
    explicit_masks: str = "full",
    token_input: Optional[str] = None,
    collective_groups: Optional[Mapping[str, Tuple[str, int]]] = None,
    strict: bool = False,
) -> Workload:
    """Convert a ``torch.export.ExportedProgram`` into a Workload.

    ``dtype_source="graph"`` takes every tensor's format from the graph; ``"scenario"`` uses
    ``scenario.precision`` (weights / activations / compute) instead, e.g. to evaluate a graph exported
    in fp32 at bf16. ``attention_impl``: ``"skip_masked"`` counts causal SDPA as the causal triangle
    (what FlashAttention computes); ``"dense_masked"`` counts the full score matrix, which is what
    ``torch.utils.flop_counter`` reports. ``score_fmt`` is the format of the (transient) attention scores:
    fp32, as FlashAttention and the math backend accumulate them.

    Attention with a materialized mask tensor (what Hugging Face exports pass to SDPA) cannot be told causal
    from the graph's metadata: ``explicit_masks="full"`` (default) counts the whole score matrix, warns when
    ``attention_impl="skip_masked"`` and lists each such op in ``meta["attention_masks"]``;
    ``explicit_masks="causal"`` is the caller's statement that every such mask is causal. Mask reads are charged.

    The Scenario must describe the traced step: the token input (``token_input``, else the graph's only 2-D
    integer user input, else its only 3-D floating input) must be ``[batch, tokens]`` with tokens = 1 for
    decode and ``seq_len`` otherwise, and decode attention must span ``seq_len`` keys; a mismatch raises.

    Collectives are sized in nccl-tests' convention (all_reduce: the buffer, all_gather: the gathered output,
    reduce_scatter: the input, all_to_all: the send buffer). ``collective_groups`` maps a process-group name to
    ``(axis, size)``; the group size in the op's arguments is used when present, and a collective whose size is
    known neither way raises.
    """
    if dtype_source not in ("graph", "scenario"):
        raise ValueError("dtype_source must be 'graph' or 'scenario'")
    if attention_impl not in ("skip_masked", "dense_masked"):
        raise ValueError("attention_impl must be 'skip_masked' or 'dense_masked'")
    if explicit_masks not in ("full", "causal"):
        raise ValueError("explicit_masks must be 'full' or 'causal'")
    gm = getattr(exported_program, "graph_module", None)
    sig = getattr(exported_program, "graph_signature", None)
    if gm is None or sig is None:
        raise TypeError("expected a torch.export.ExportedProgram (with graph_module and graph_signature)")
    prec = scenario.precision
    phase = {"train": "train_fwd"}.get(scenario.phase, scenario.phase)

    params = dict(getattr(sig, "inputs_to_parameters", {}) or {})
    buffers = dict(getattr(sig, "inputs_to_buffers", {}) or {})
    consts = dict(getattr(sig, "inputs_to_lifted_tensor_constants", {}) or {})
    mutated = set((getattr(sig, "buffers_to_mutate", {}) or {}).values())
    user_mutated = set((getattr(sig, "user_inputs_to_mutate", {}) or {}).values())

    nodes = _forward_nodes(gm)
    by_name = {n.name: n for n in nodes}
    root: Dict[str, str] = {}          # view-like node -> the node whose storage it aliases
    mask_notes: List[Dict[str, Any]] = []
    collectives: Dict[str, Dict[str, Any]] = {}
    tensors: Dict[str, Tensor] = {}
    weight_numel: Dict[str, int] = {}     # parameters (and lifted constants)
    buffer_numel: Dict[str, int] = {}     # registered buffers (rotary tables, caches): read, not parameters
    unsupported: Dict[str, int] = {}
    ops: List[Op] = []

    def resolve(n: Any) -> Any:
        while getattr(n, "name", None) in root:
            n = by_name[root[n.name]]
        return n

    # --- classify placeholders
    emb_weights = set()
    sdpa_kv = set()
    for n in nodes:
        if n.op == "call_function":
            base = _op_base(n.target)
            if base == "embedding" and n.args:
                emb_weights.add(n.args[0].name)
    # resolve aliases first so the kv / embedding classification can look through views
    for n in nodes:
        if n.op == "call_function" and n.args and hasattr(n.args[0], "name") and \
                (_op_base(n.target) in _VIEW_OPS or _inplace(n.target)):
            root[n.name] = n.args[0].name
    for n in nodes:
        if n.op == "call_function" and _op_base(n.target) in _SDPA:
            for a in _arg(n, "key"), _arg(n, "value"):
                r = resolve(a)
                # walk through cat / index_copy / index_put used to append to a cache
                stack = [r]
                seen = set()
                while stack:
                    x = stack.pop()
                    if not hasattr(x, "name") or x.name in seen:
                        continue
                    seen.add(x.name)
                    if x.op == "placeholder":
                        sdpa_kv.add(x.name)
                    elif x.op == "call_function" and _op_base(x.target) in ("cat", "index_copy", "index_put", "copy",
                                                                           "slice_scatter", "_to_copy", "clone"):
                        for y in x.args:
                            ys = y if isinstance(y, (list, tuple)) else [y]
                            stack += [resolve(z) for z in ys if hasattr(z, "name")]

    def fmt_for(dtype: str, cls: str) -> str:
        if dtype_source == "scenario" and dtype in ("float32", "bfloat16", "float16"):
            chosen = {"weight": prec.weights, "embedding_table": prec.weights, "kv_cache": prec.kv_cache,
                      "recurrent_state": prec.state}.get(cls, prec.activations)
            if chosen not in (None, "checkpoint"):      # None: keep the graph's dtype
                return chosen
        return _fmt(dtype)

    def tensor_for(n: Any, idx: int = 0) -> Optional[Tensor]:
        n = resolve(n)
        key = n.name if idx == 0 else f"{n.name}#{idx}"
        if key in tensors:
            return tensors[key]
        vals = _tensor_vals(_val(n))
        if idx >= len(vals):
            return None
        v = vals[idx]
        dtype = _dtype_name(v.dtype)
        numel = _numel(v.shape)
        if n.op == "placeholder":
            if n.name in sdpa_kv and n.name not in params:
                # read as K or V by attention and appended to in the graph: a KV cache, wherever it is stored
                label = buffers.get(n.name) or consts.get(n.name) or n.name
                cls = "kv_cache"
            elif n.name in params or n.name in consts:
                cls = "embedding_table" if n.name in emb_weights else "weight"
                label = params.get(n.name) or consts.get(n.name)
            elif n.name in buffers:
                label = buffers[n.name]
                if n.name in sdpa_kv:
                    cls = "kv_cache"
                elif label in mutated:
                    cls = "recurrent_state"
                else:
                    cls = "weight"
            else:
                label = n.name
                cls = "kv_cache" if n.name in sdpa_kv else "activation"
            shared = cls in ("weight", "embedding_table")
        else:
            label, cls, shared = key, "activation", False
        fmt = fmt_for(dtype, cls)
        nbytes = numel * (FORMAT_BITS[fmt] / 8.0 if dtype in _DTYPE_FMT else _bytes_per_elem(dtype))
        t = Tensor(name=str(label), cls=cls, bytes=float(nbytes), fmt=fmt, shared_across_batch=shared)  # type: ignore[arg-type]
        tensors[key] = t
        if n.op == "placeholder" and (n.name in params or n.name in consts):
            weight_numel[str(label)] = numel
        elif n.op == "placeholder" and n.name in buffers:
            buffer_numel[str(label)] = numel
        return t

    def reads(args: Iterable[Any]) -> List[Access]:
        acc = []
        for a in args:
            for x in (a if isinstance(a, (list, tuple)) else [a]):
                if hasattr(x, "op") and x.op in ("placeholder", "call_function"):
                    t = tensor_for(x)
                    if t is not None:
                        acc.append(Access(t, read_bytes=t.bytes))
        return acc

    def writes(n: Any) -> List[Access]:
        out = []
        for i in range(len(_tensor_vals(_val(n)))):
            t = tensor_for(n, i)
            if t is not None:
                out.append(Access(t, write_bytes=t.bytes))
        return out

    def compute_fmt(n: Any) -> str:
        vals = _tensor_vals(_val(n))
        if dtype_source == "scenario" and prec.compute is not None:
            return prec.compute
        if not vals:
            return prec.compute or "fp32"
        dt = _dtype_name(vals[0].dtype)
        return _fmt(dt) if dt in _DTYPE_FMT else (prec.compute or _fmt("float32"))

    def shape(x: Any) -> Tuple[int, ...]:
        v = _tensor_vals(_val(resolve(x)) if not hasattr(x, "meta") else _val(x))
        return tuple(int(d) for d in v[0].shape) if v else ()

    for n in nodes:
        if n.op != "call_function":
            continue
        base = _op_base(n.target)
        if base in _VIEW_OPS or base in _IGNORED:
            continue
        outs = _tensor_vals(_val(n))
        nm = n.name
        if base in ("mm", "addmm", "bmm", "baddbmm", "matmul", "linear"):
            if base in ("addmm", "baddbmm"):
                a, b = _arg(n, "mat1", "batch1"), _arg(n, "mat2", "batch2")
            elif base == "linear":
                a, b = _arg(n, "input"), _arg(n, "weight")
            else:
                a, b = _arg(n, "self", "input"), _arg(n, "mat2", "other")
            sa, sb = shape(a), shape(b)
            if base == "linear":                       # x[..., k] @ W[n, k]^T: tokens are the rows
                *lead, k = sa
                nn_, m, batch = sb[0], _numel(lead), ()
            else:                                      # [batch..., m, k] @ [batch..., k, n] (vectors promoted)
                *ba, m, k = (1,) + tuple(sa) if len(sa) < len(("m", "k")) else sa
                *bb, _, nn_ = tuple(sb) + (1,) if len(sb) < len(("k", "n")) else sb
                batch = ba if len(ba) >= len(bb) else bb
            cnt = _numel(batch)
            acc = reads(n.args) + writes(n)
            ops.append(Op(name=nm, kind="matmul", phase=phase, flops=2.0 * m * nn_ * k * cnt,  # type: ignore[arg-type]
                          compute_fmt=compute_fmt(n), accesses=tuple(acc), m=int(m), n=int(nn_), k=int(k),
                          count=int(cnt)))
        elif base in _SDPA:
            q, k_, v = _arg(n, "query"), _arg(n, "key"), _arg(n, "value")
            *lead, H, L, E = shape(q)                  # [batch..., heads, queries, head_dim]
            *_, Hk, S, _ = shape(k_)
            Ev = shape(v)[-1]
            Bq = _numel(lead)
            causal = bool(_arg(n, "is_causal") or False)
            mask = _arg(n, "attn_mask", "attn_bias")
            mask_t = tensor_for(mask) if hasattr(mask, "op") else None
            if mask_t is not None:
                counted = "causal" if (explicit_masks == "causal" and attention_impl == "skip_masked") else "full"
                mask_notes.append({"op": nm, "mask_shape": list(shape(mask)), "mask_bytes": mask_t.bytes,
                                   "counted_as": counted})
                causal = causal or counted == "causal"
            if causal and attention_impl == "skip_masked":
                lo = S - L
                pairs = (S * (S + 1) - lo * (lo + 1)) / 2.0      # query i (absolute lo+i) sees lo+i keys
            else:
                pairs = float(L) * S
            g = max(1, H // max(1, Hk))
            grp = f"{nm}.attention"
            qt, kt, vt = tensor_for(q), tensor_for(k_), tensor_for(v)
            ot = tensor_for(n, 0)
            scores = Tensor(f"{nm}.scores", "activation", Bq * H * L * S * FORMAT_BITS[score_fmt] / 8.0, score_fmt,
                            shared_across_batch=False, transient=True)
            mean_keys = max(1, int(round(pairs / max(L, 1))))
            ops.append(Op(name=f"{nm}.qk", kind="matmul", phase=phase, flops=2.0 * Bq * H * E * pairs,  # type: ignore[arg-type]
                          compute_fmt=compute_fmt(n), m=g * L, n=mean_keys, k=E, count=Bq * max(1, Hk),
                          fusion_group=grp,
                          accesses=tuple(x for x in (Access(qt, read_bytes=qt.bytes) if qt else None,
                                                     Access(kt, read_bytes=kt.bytes) if kt else None,
                                                     Access(mask_t, read_bytes=mask_t.bytes) if mask_t else None,
                                                     Access(scores, write_bytes=scores.bytes)) if x)))
            sm = _steps(_SOFTMAX_STEPS, float(Bq * H) * pairs)
            ops.append(Op(name=f"{nm}.softmax", kind="vector", phase=phase, flops=_vflops(sm),  # type: ignore[arg-type]
                          compute_fmt=score_fmt, vector_ops=sm, fusion_group=grp, m=Bq * H * L,
                          n=int(round(pairs / max(L, 1))),
                          accesses=(Access(scores, read_bytes=scores.bytes, write_bytes=scores.bytes),)))
            ops.append(Op(name=f"{nm}.pv", kind="matmul", phase=phase, flops=2.0 * Bq * H * Ev * pairs,  # type: ignore[arg-type]
                          compute_fmt=compute_fmt(n), m=g * L, n=Ev, k=mean_keys, count=Bq * max(1, Hk),
                          fusion_group=grp,
                          accesses=tuple(x for x in (Access(scores, read_bytes=scores.bytes),
                                                     Access(vt, read_bytes=vt.bytes) if vt else None,
                                                     Access(ot, write_bytes=ot.bytes) if ot else None) if x)))
        elif base == "embedding":
            wt = tensor_for(n.args[0])
            idx_shape = shape(n.args[1])
            rows = _numel(idx_shape)
            if wt is None:
                continue
            row_b = wt.bytes / max(1, _numel(shape(n.args[0])[:-1]))
            acc = [Access(wt, read_bytes=rows * row_b)] + reads([n.args[1]]) + writes(n)
            ops.append(Op(name=nm, kind="gather", phase=phase, flops=0.0, compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          accesses=tuple(acc), gather_rows=float(rows), gather_row_bytes=float(row_b)))
        elif base in ("layer_norm", "native_layer_norm", "rms_norm", "_fused_rms_norm"):
            so = shape(n.args[0])
            N = _numel(so)
            rows = N // max(1, so[-1])
            vo = _vmerge(_steps(_RMS_STEPS if "rms" in base else _LN_STEPS, float(N)), _steps(("rsqrt",), float(rows)))
            ops.append(Op(name=nm, kind="vector", phase=phase, flops=_vflops(vo), compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          vector_ops=vo, accesses=tuple(reads(n.args) + writes(n)), fusion_group=f"{nm}.norm",
                          m=int(rows), n=int(so[-1]) if so else 1))
        elif base in ("softmax", "_softmax", "log_softmax", "_log_softmax", "_safe_softmax"):
            ss = shape(n.args[0])
            red = _reduced(n, ss)
            vo = _steps(_SOFTMAX_STEPS, float(_numel(ss)))
            ops.append(Op(name=nm, kind="vector", phase=phase, flops=_vflops(vo), compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          vector_ops=vo, accesses=tuple(reads(n.args) + writes(n)), m=_numel(ss) // max(red, 1), n=red))
        elif base in _ELEMENTWISE_STEPS or base in _REDUCTIONS:
            if base in _ELEMENTWISE_STEPS:
                N = float(sum(_numel(v.shape) for v in outs)) if outs else 0.0
                vo = _steps(_ELEMENTWISE_STEPS[base], N)
                row = int(outs[0].shape[-1]) if outs and len(outs[0].shape) else 1
                mm_, nn_ = int(N) // max(row, 1), row
            else:
                src = [a for a in n.args if hasattr(a, "op")]
                ss = shape(src[0]) if src else ()
                vo = _steps((_REDUCTIONS[base],), float(_numel(ss)))
                red = _reduced(n, ss)
                mm_, nn_ = _numel(ss) // max(red, 1), red
            ops.append(Op(name=nm, kind="vector", phase=phase, flops=_vflops(vo), compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          vector_ops=vo, accesses=tuple(reads(n.args) + writes(n)), m=mm_, n=nn_))
        elif base in _INDEX_OPS and n.args and hasattr(n.args[0], "op") and outs:
            # index_select(src, dim, idx) / src[..., idx, ...] (aten.index) / gather(src, dim, idx): the output holds
            # exactly the source elements fetched. A row is the contiguous run behind the last indexed dimension
            # (one element for gather, whose every output element is addressed on its own).
            src = n.args[0]
            src_t = tensor_for(src)
            sshape = shape(src)
            out_numel = _numel(outs[0].shape)
            if base == "index_select":
                dim = int(_arg(n, "dim")) % max(1, len(sshape))
                row = _numel(sshape[dim + 1:])
            elif base == "index":
                idx = list(_arg(n, "indices") or [])
                last = max((i for i, t in enumerate(idx) if t is not None), default=len(sshape) - 1)
                row = _numel(sshape[last + 1:])
            else:
                row = 1
            root_vals = _tensor_vals(_val(resolve(src)))
            elem_b = (src_t.bytes / max(1, _numel(root_vals[0].shape))) if (src_t is not None and root_vals) else \
                _bytes_per_elem(_dtype_name(outs[0].dtype))
            rows = out_numel / max(1, row)
            idx_nodes = [a for a in (list(n.args[1:]) + [x for a in n.args[1:] if isinstance(a, (list, tuple)) for x in a])
                         if hasattr(a, "op")]
            acc = ([Access(src_t, read_bytes=out_numel * elem_b)] if src_t is not None else []) + reads(idx_nodes) + writes(n)
            ops.append(Op(name=nm, kind="gather", phase=phase, flops=0.0, compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          accesses=tuple(acc), gather_rows=float(rows), gather_row_bytes=float(row * elem_b)))
        elif base in _UPDATE_OPS and n.args and hasattr(n.args[0], "op"):
            # in-place / functional update of a destination (cache append): write only the new values
            dst = tensor_for(n.args[0])
            srcs = [a for a in n.args[1:] if hasattr(a, "op")]
            acc = reads(srcs)
            val_bytes = 0.0
            if srcs:
                vt = tensor_for(srcs[-1])
                val_bytes = vt.bytes if vt is not None else val_bytes
            if dst is not None:
                acc.append(Access(dst, write_bytes=min(val_bytes, dst.bytes)))
            vs = shape(srcs[-1]) if srcs else ()
            ops.append(Op(name=nm, kind="vector", phase=phase, flops=0.0, compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          accesses=tuple(acc), m=_numel(vs[:-1]), n=int(vs[-1]) if vs else 1))
        elif base in _COPY_OPS:
            vo = {}
            if base in ("_to_copy", "to") and outs:
                src = [a for a in n.args if hasattr(a, "op")]
                if src and _tensor_vals(_val(resolve(src[0]))) and \
                        _dtype_name(_tensor_vals(_val(resolve(src[0])))[0].dtype) != _dtype_name(outs[0].dtype):
                    vo = {"convert": float(_numel(outs[0].shape))}
            os_ = tuple(outs[0].shape) if outs else ()
            ops.append(Op(name=nm, kind="vector", phase=phase, flops=_vflops(vo), compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          vector_ops=vo, accesses=tuple(reads(n.args) + writes(n)), m=_numel(os_[:-1]),
                          n=int(os_[-1]) if os_ else 1))
        elif base in _COLLECTIVES:
            src = tensor_for(n.args[0])
            outs_t = [tensor_for(n, i) for i in range(len(outs))]
            pattern = _COLLECTIVES[base]
            pay = _collective_buffer(pattern, src.bytes if src is not None else 0.0,
                                     sum(t.bytes for t in outs_t if t is not None))
            gname = _arg(n, "group_name")
            gsize = _arg(n, "group_size")
            axis = None
            if collective_groups and gname in collective_groups:
                axis, size = collective_groups[gname]
                gsize = gsize if gsize is not None else size
            if gsize is None:
                raise ValueError(f"{nm}: {pattern} on process group {gname!r} has no group size in the graph; pass "
                                 "collective_groups={group_name: (axis, size)}")
            ops.append(Op(name=nm, kind="collective", phase=phase, flops=0.0, compute_fmt=compute_fmt(n),  # type: ignore[arg-type]
                          collective=pattern, collective_bytes=float(pay)))  # type: ignore[arg-type]
            collectives[nm] = {"axis": axis or f"group {gname}", "group_size": int(gsize), "payload_bytes": float(pay),
                               "group_name": gname}
        else:
            if outs:
                unsupported[str(n.target)] = unsupported.get(str(n.target), 0) + 1

    if unsupported:
        msg = f"from_torch_export: ops not modelled (no FLOPs or bytes counted): {unsupported}"
        if strict:
            raise NotImplementedError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    if not any(o.kind == "matmul" for o in ops):
        raise ValueError("the exported graph has no matmul / attention ops")
    traced = _check_scenario(nodes, params, buffers, consts, scenario, token_input, shape, by_name)
    if mask_notes and explicit_masks == "full" and attention_impl == "skip_masked":
        msg = (f"from_torch_export: {len(mask_notes)} attention op(s) take a materialized mask tensor; counted as the "
               "full score matrix (pass explicit_masks='causal' if those masks are causal)")
        if strict:
            raise NotImplementedError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    meta = {
        "source": "torch.export",
        "dtype_source": dtype_source,
        "attention_impl": attention_impl,
        "unsupported_ops": unsupported,
        "weights": {k: {"numel": v, "numel_full": v, "stored_numel_full": v} for k, v in weight_numel.items()},
        "buffers": dict(buffer_numel),
        "graph_inputs": {n.name: list(shape(n)) for n in nodes if n.op == "placeholder" and n.name not in params
                         and n.name not in buffers and n.name not in consts},
        "mutated_buffers": sorted(mutated | user_mutated),
        "traced_shapes": traced,
        "attention_masks": mask_notes,
        "explicit_masks": explicit_masks,
        "collectives": collectives,
        "note": "tokens_per_step is this graph's step (one chip, no data parallelism); shapes are the traced ones",
    }
    tok = scenario.batch * (1 if scenario.phase == "decode" else scenario.seq_len)
    return Workload(name=name or "torch.export", phase=phase, batch=scenario.batch, seq_len=scenario.seq_len,  # type: ignore[arg-type]
                    tokens_per_step=tok, ops=ops, meta=meta)


# --------------------------------------------------------------------------------------
# operator tables
# --------------------------------------------------------------------------------------

OP_TABLE_SCHEMA_DOC = """
noblewoods operator table, schema "noblewoods.op_table/v1" (JSON object):

{
  "schema": "noblewoods.op_table/v1",          required
  "name": "my-model",                           required
  "phase": "decode",                            required: prefill | decode | train | train_fwd | train_bwd | optimizer
  "batch": 1, "seq_len": 4096,                  required: the step this table describes
  "tokens_per_step": 1,                         required
  "source": "how these numbers were obtained",  required (provenance)
  "tensors": {                                  required, at least one
    "<tensor name>": {
      "cls": "weight",                          required: weight | embedding_table | kv_cache | recurrent_state |
                                                          activation | gradient | optimizer_state | master_weight
      "bytes": 1.4e9,                           required, >= 0: resident size
      "fmt": "nvfp4",                           required: a key of noblewoods.ir.FORMAT_BITS
      "shared_across_batch": true,              optional (default: true for weight/embedding_table, else false)
      "transient": false                        optional (default false)
    }, ...
  },
  "ops": [                                      required, at least one
    {
      "name": "L0.qkv",                         required, unique
      "kind": "matmul",                         required: matmul | vector | gather | collective
      "flops": 2.5e9,                           required, >= 0 (a multiply-add is 2 FLOPs)
      "compute_fmt": "bf16",                    required: a key of FORMAT_BITS
      "phase": "decode",                        optional (default: the table's phase)
      "accesses": [{"tensor": "w_qkv", "read_bytes": 1.4e9, "write_bytes": 0}],   optional; tensors must exist;
                                                an access may add "operand_bytes": the operand bytes the op consumes
                                                when another op (a gather) moved them and holds that traffic
                                                (noblewoods.ir.Access.operand_bytes; default: read_bytes)
      "m": 1, "n": 4096, "k": 2048, "count": 1, matmul: m, n, k required (> 0); count optional (default 1)
      "layer": 0,                               optional
      "vector_ops": {"exp": 1e6},               vector ops: optional; classes of noblewoods.ir.VectorClass
      "gather_rows": 16, "gather_row_bytes": 256,  gather: required
      "fusion_group": "block",                  optional group identifier
      "fusion_kind": "attention",               matched against hardware fusion.patterns; all group members agree
                                                (omitted: use the last dot-separated part of fusion_group)
      "stack_kind": "softmax",                  optional software profile key when this op runs individually
      "stack_roles": ["pv"],                    optional member roles for profile qualifiers and cta_from
      "stack_group_roles": ["router"],          optional group qualifiers, tried before member roles
      "deps": ["L0.norm"],                      optional; names of earlier ops
      "collective": "all_reduce",               collective: required (all_reduce | all_gather | reduce_scatter |
      "collective_bytes": 8192                                          all_to_all | p2p) and the per-participant
                                                buffer in nccl-tests' convention (noblewoods.ir.Op.collective_bytes):
                                                all_reduce: the buffer; all_gather: the gathered OUTPUT;
                                                reduce_scatter: the INPUT; all_to_all: the send buffer; p2p: the message
    }, ...
  ]
}

Unknown keys anywhere are errors. The table is not rescaled: from_op_table raises when the Scenario's
phase, batch or seq_len differ from the table's.
"""

_TABLE_TOP = {"schema", "name", "phase", "batch", "seq_len", "tokens_per_step", "source", "tensors", "ops", "meta"}
_TENSOR_KEYS = {"cls", "bytes", "fmt", "shared_across_batch", "transient"}
_OP_KEYS = {"name", "kind", "flops", "compute_fmt", "phase", "accesses", "m", "n", "k", "count", "layer",
            "vector_ops", "gather_rows", "gather_row_bytes", "fusion_group", "fusion_kind", "stack_kind",
            "stack_roles", "stack_group_roles", "deps", "collective", "collective_bytes", "ordered_spans"}
_ACCESS_KEYS = {"tensor", "read_bytes", "write_bytes", "operand_bytes"}
_CLASSES = {"weight", "embedding_table", "kv_cache", "recurrent_state", "activation", "gradient", "optimizer_state",
            "master_weight"}
_KINDS = {"matmul", "vector", "gather", "collective"}
_PHASES = {"prefill", "decode", "train", "train_fwd", "train_bwd", "optimizer"}
_VCLASSES = {"fma", "add", "mul", "exp", "rsqrt", "div", "compare", "reduce", "convert", "rotate"}
_PATTERNS = {"all_reduce", "all_gather", "reduce_scatter", "all_to_all", "p2p"}


class OpTableError(ValueError):
    pass


def _num(x: Any, where: str, positive: bool = False) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise OpTableError(f"{where}: expected a finite number, got {x!r}")
    if float(x) < 0 or (positive and float(x) <= 0):
        raise OpTableError(f"{where}: must be {'> 0' if positive else '>= 0'}, got {x!r}")
    return float(x)


def _keys(d: Mapping[str, Any], allowed: set, where: str) -> None:
    bad = sorted(set(d) - allowed)
    if bad:
        raise OpTableError(f"{where}: unknown keys {bad} (allowed: {sorted(allowed)})")


def from_op_table(source: Union[str, Path, Mapping[str, Any]], scenario: Scenario) -> Workload:
    """Load a hand-written operator table (schema in :data:`OP_TABLE_SCHEMA_DOC`) as a Workload."""
    raw: Any = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else source
    if not isinstance(raw, Mapping):
        raise OpTableError("an op table is a JSON object")
    _keys(raw, _TABLE_TOP, "table")
    for k in ("schema", "name", "phase", "batch", "seq_len", "tokens_per_step", "source", "tensors", "ops"):
        if k not in raw:
            raise OpTableError(f"table: missing required key {k!r}")
    if raw["schema"] != "noblewoods.op_table/v1":
        raise OpTableError(f"table: unsupported schema {raw['schema']!r}")
    if raw["phase"] not in _PHASES:
        raise OpTableError(f"table: phase {raw['phase']!r} not in {sorted(_PHASES)}")
    batch = int(_num(raw["batch"], "table.batch", True))
    seq = int(_num(raw["seq_len"], "table.seq_len", True))
    if (scenario.phase, scenario.batch, scenario.seq_len) != (raw["phase"], batch, seq):
        raise OpTableError(
            f"the table describes phase={raw['phase']} batch={batch} seq_len={seq}; the Scenario asks for "
            f"phase={scenario.phase} batch={scenario.batch} seq_len={scenario.seq_len}. Op tables are not rescaled: "
            "write a table for this step or use a model frontend (workloads.builders / from_torch_export)")
    tens: Dict[str, Tensor] = {}
    if not isinstance(raw["tensors"], Mapping) or not raw["tensors"]:
        raise OpTableError("table.tensors must be a non-empty object")
    for tn, td in raw["tensors"].items():
        w = f"tensors[{tn!r}]"
        if not isinstance(td, Mapping):
            raise OpTableError(f"{w}: expected an object")
        _keys(td, _TENSOR_KEYS, w)
        for k in ("cls", "bytes", "fmt"):
            if k not in td:
                raise OpTableError(f"{w}: missing {k!r}")
        if td["cls"] not in _CLASSES:
            raise OpTableError(f"{w}: cls {td['cls']!r} not in {sorted(_CLASSES)}")
        if td["fmt"] not in FORMAT_BITS:
            raise OpTableError(f"{w}: fmt {td['fmt']!r} not in {sorted(FORMAT_BITS)}")
        shared = td.get("shared_across_batch", td["cls"] in ("weight", "embedding_table"))
        tens[tn] = Tensor(name=tn, cls=td["cls"], bytes=_num(td["bytes"], f"{w}.bytes"), fmt=td["fmt"],
                          shared_across_batch=bool(shared), transient=bool(td.get("transient", False)))
    ops: List[Op] = []
    names: set = set()
    if not isinstance(raw["ops"], list) or not raw["ops"]:
        raise OpTableError("table.ops must be a non-empty list")
    for i, od in enumerate(raw["ops"]):
        w = f"ops[{i}]"
        if not isinstance(od, Mapping):
            raise OpTableError(f"{w}: expected an object")
        _keys(od, _OP_KEYS, w)
        for k in ("name", "kind", "flops", "compute_fmt"):
            if k not in od:
                raise OpTableError(f"{w}: missing {k!r}")
        nm = str(od["name"])
        if nm in names:
            raise OpTableError(f"{w}: duplicate op name {nm!r}")
        kind = od["kind"]
        if kind not in _KINDS:
            raise OpTableError(f"{w}: kind {kind!r} not in {sorted(_KINDS)}")
        if od["compute_fmt"] not in FORMAT_BITS:
            raise OpTableError(f"{w}: compute_fmt {od['compute_fmt']!r} not in FORMAT_BITS")
        ph = od.get("phase", raw["phase"])
        if ph not in _PHASES:
            raise OpTableError(f"{w}: phase {ph!r}")
        acc = []
        for j, ad in enumerate(od.get("accesses", [])):
            wa = f"{w}.accesses[{j}]"
            _keys(ad, _ACCESS_KEYS, wa)
            if ad.get("tensor") not in tens:
                raise OpTableError(f"{wa}: tensor {ad.get('tensor')!r} is not declared in table.tensors")
            ob = ad.get("operand_bytes")
            acc.append(Access(tens[ad["tensor"]], read_bytes=_num(ad.get("read_bytes", 0), f"{wa}.read_bytes"),
                              write_bytes=_num(ad.get("write_bytes", 0), f"{wa}.write_bytes"),
                              operand_bytes=None if ob is None else _num(ob, f"{wa}.operand_bytes")))
        kw: Dict[str, Any] = {}
        if kind == "matmul":
            for k in ("m", "n", "k"):
                if k not in od:
                    raise OpTableError(f"{w}: matmul needs {k!r}")
                kw[k] = int(_num(od[k], f"{w}.{k}", True))
            kw["count"] = int(_num(od.get("count", 1), f"{w}.count", True))
        if "vector_ops" in od:
            vo = od["vector_ops"]
            bad = sorted(set(vo) - _VCLASSES)
            if bad:
                raise OpTableError(f"{w}.vector_ops: unknown classes {bad}")
            kw["vector_ops"] = {k: _num(v, f"{w}.vector_ops.{k}") for k, v in vo.items()}
        if kind == "gather":
            for k in ("gather_rows", "gather_row_bytes"):
                if k not in od:
                    raise OpTableError(f"{w}: gather needs {k!r}")
                kw[k] = _num(od[k], f"{w}.{k}")
        if kind == "collective":
            if od.get("collective") not in _PATTERNS:
                raise OpTableError(f"{w}: collective must be one of {sorted(_PATTERNS)}")
            kw["collective"] = od["collective"]
            kw["collective_bytes"] = _num(od.get("collective_bytes", -1), f"{w}.collective_bytes")
        deps = tuple(str(x) for x in od.get("deps", ()))
        for dname in deps:
            if dname not in names:
                raise OpTableError(f"{w}: dep {dname!r} is not an earlier op")
        try:
            if "ordered_spans" in od:
                kw["ordered_spans"] = ordered_spans(od["ordered_spans"])
            ops.append(Op(name=nm, kind=kind, phase=ph, flops=_num(od["flops"], f"{w}.flops"),
                          compute_fmt=od["compute_fmt"], accesses=tuple(acc), layer=od.get("layer"), deps=deps,
                          fusion_group=od.get("fusion_group"), fusion_kind=od.get("fusion_kind"),
                          stack_kind=od.get("stack_kind"), stack_roles=od.get("stack_roles"),
                          stack_group_roles=od.get("stack_group_roles"), **kw))
        except ValueError as error:
            raise OpTableError(f"{w}: {error}") from error
        names.add(nm)
    wl = Workload(name=str(raw["name"]), phase=raw["phase"], batch=batch, seq_len=seq,
                  tokens_per_step=int(_num(raw["tokens_per_step"], "table.tokens_per_step", True)), ops=ops,
                  meta={"source": str(raw["source"]), "frontend": "op_table/v1", **dict(raw.get("meta", {}))})
    try:
        wl.fusion_group_kinds()
    except ValueError as error:
        raise OpTableError(str(error)) from error
    return wl

"""What one PyTorch layer does, read by running it on tensors that have a shape and no contents: no weights, no GPU.

A dispatch mode below autograd sees the calls a GPU backend would get, forward and backward, as repro/eager_trace.py does for whole models. Each call becomes
a ``Kernel``: its operations by kind and the bytes it reads and writes of each tensor. Views cost nothing. A call this file has no count for is listed in
``Trace.unknown`` with its name; its bytes are still taken from its shapes, and nothing is dropped without being named.

Counting rules. A multiply-add is 2 operations. ``scaled_dot_product_attention`` is one kernel, as FlashAttention is, and a causal one skips the masked half.
Scores you compute and mask yourself are counted in full, because that is what the code does."""
from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from workloads.adapters import _DTYPE_FMT, _ELEMENTWISE_STEPS, _INT_DTYPE_BYTES, _REDUCTIONS, _RMS_STEPS, _LN_STEPS, _SOFTMAX_STEPS, _steps, _vmerge

FREE = {"detach", "alias", "lift_fresh", "empty", "empty_like", "new_empty", "empty_strided", "new_empty_strided", "_unsafe_view", "device", "_reshape_alias",
        "set_", "resize_", "_local_scalar_dense", "is_same_size", "result_type"}
FILL = {"zeros", "ones", "full", "arange", "zeros_like", "ones_like", "full_like", "new_zeros", "new_ones", "new_full", "zero", "fill", "eye", "linspace", "scalar_tensor",
        "tril_indices", "triu_indices"}
MOVE = {"clone", "contiguous", "cat", "stack", "copy", "_to_copy", "repeat", "repeat_interleave", "constant_pad_nd", "flip", "roll", "tril", "triu", "masked_fill", "slice_backward",
        "select_backward", "index", "index_select", "gather", "index_put", "_index_put_impl", "index_copy", "scatter", "slice_scatter", "embedding", "unfold_backward"}
ADD_INTO = {"index_add": 1, "scatter_add": 1, "embedding_dense_backward": 1}
PRODUCTS = {"mm", "bmm", "addmm", "baddbmm", "mv", "addmv", "dot"}
# Gradients of element-wise functions, as steps per output element. tanh: g (1 - y^2); sigmoid: g y (1 - y); silu: g s (1 + x (1 - s)).
GRADIENTS = {"silu_backward": ("exp", "add", "div", "add", "mul", "add", "mul", "mul"), "sigmoid_backward": ("add", "mul", "mul"), "tanh_backward": ("mul", "add", "mul"),
             "threshold_backward": ("compare",), "softplus_backward": ("exp", "add", "div", "mul"), "_softmax_backward_data": ("mul", "reduce", "add", "mul"),
             "gelu_backward": ("mul", "mul", "fma", "mul", "exp", "add", "add", "div", "add", "mul", "mul", "add", "mul", "mul")}
# The usual count of a fast Fourier transform, 5 n log2 n operations for n complex values and half for real ones (fftw.org/speed, "mflops").
FFT = {"_fft_c2c": 5.0, "_fft_r2c": 2.5, "_fft_c2r": 2.5}
NORMS = {"native_layer_norm": _LN_STEPS, "native_group_norm": _LN_STEPS}


class LayerError(ValueError):
    pass


@dataclass(frozen=True)
class View:
    """Which elements of a tensor a call touches."""

    offset: int
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]

    @property
    def elements(self) -> int:
        """An expanded dimension (stride 0) holds one element however long it says it is."""
        return math.prod(n if s else min(n, 1) for n, s in zip(self.shape, self.stride))


@dataclass
class Kernel:
    name: str                                   # the ATen call, or attention / attention_backward
    phase: str
    reads: List[Tuple[int, View]]               # (tensor, what of it)
    writes: List[Tuple[int, View]]
    ops: Dict[str, float] = field(default_factory=dict)      # element operations by kind
    products: List[Tuple[int, int, int, int, float]] = field(default_factory=list)      # (m, n, k, count, FLOP)
    fmt: str = "fp32"
    rows: Tuple[int, int] = (1, 1)              # rows, row length

    @property
    def operations(self) -> float:
        return sum(p[4] for p in self.products) + sum(v * (2 if k == "fma" else 1) for k, v in self.ops.items())


@dataclass
class Trace:
    kernels: List[Kernel]
    size: Dict[int, float]                      # bytes of each tensor
    element: Dict[int, int]                     # bytes of one element
    role: Dict[int, str]                        # weight, buffer, state, new state, weight gradient, input; the rest are intermediate values
    label: Dict[int, str]
    fmt: Dict[int, str]
    unknown: Counter                            # calls without a count, by name
    where: Dict[str, str]                       # the line of the layer's file that made each of them


def _fmt(t: Any) -> str:
    name = {"complex64": "float32", "complex32": "float16"}.get(str(t.dtype)[6:], str(t.dtype)[6:])
    return _DTYPE_FMT.get(name) or ("int64" if _INT_DTYPE_BYTES.get(name) == 8 else "int32" if _INT_DTYPE_BYTES.get(name) == 4 else "int8")


def line_of(file: Optional[str]) -> Optional[str]:
    """``file.py:12`` of the innermost frame that runs the layer's own file."""
    frame = sys._getframe(1)
    while frame is not None:
        if file and frame.f_code.co_filename == file:
            return f"{file.rpartition('/')[2]}:{frame.f_lineno}"
        frame = frame.f_back
    return None


def needs_torch():
    try:
        import torch
    except ImportError:
        raise LayerError("vlsr layer runs your layer in PyTorch, which is not installed: pip install torch --index-url https://download.pytorch.org/whl/cpu") from None
    return torch


def _modes():
    """The two modes, built on first use so that VLSR imports without PyTorch."""
    torch = needs_torch()
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    tensors = lambda x: [t for t in tree_flatten(x)[0] if isinstance(t, torch.Tensor)]

    class Record(TorchDispatchMode):
        def __init__(self, given, file):
            super().__init__()
            self.kernels, self.unknown, self.phase, self.quiet, self.alive, self.where = [], Counter(), "forward", False, [], {}
            self.size, self.element, self.role, self.label, self.fmt, self.ids, self.given, self.file = {}, {}, {}, {}, {}, {}, given, file

        def key(self, t: Any) -> int:
            """The tensor's storage, by the order it was first seen. Storages are held, so that an address is not used twice."""
            s = t.untyped_storage()
            if s._cdata not in self.ids:
                self.ids[s._cdata] = i = len(self.ids)
                self.alive.append(s)
                self.size[i], self.element[i], self.fmt[i] = float(s.nbytes()), t.element_size(), _fmt(t)
            return self.ids[s._cdata]

        def name(self, t: Any, role: str, label: str) -> None:
            i = self.key(t)
            self.role[i], self.label[i] = role, label

        def add(self, name: str, reads: Sequence[Any], writes: Sequence[Any], **what: Any) -> None:
            lead = max((*writes, *reads), key=lambda t: t.numel(), default=None)
            row = int(lead.shape[-1]) if lead is not None and lead.dim() else 1
            what.setdefault("rows", ((lead.numel() if lead is not None else 1) // max(row, 1), row))
            what.setdefault("fmt", next((_fmt(t) for t in (*writes, *reads) if t.is_floating_point()), "fp32"))
            pack = lambda ts: [x if isinstance(x, tuple) else (self.key(x), View(x.storage_offset(), tuple(x.shape), tuple(x.stride()))) for x in ts]
            self.kernels.append(Kernel(name, self.phase, pack(reads), pack(writes), **what))

        def attention(self, q: Any, k: Any, v: Any, like: Sequence[Any], causal: bool, gradient: Optional[Any] = None, mask: Optional[Any] = None):
            """One flash kernel. Backward: the scores again, then dO V^T, P^T dO, dS K and dS^T Q, five products of the forward's size where it had two."""
            *lead, T, d = q.shape
            S, dv, rows = k.shape[-2], v.shape[-1], math.prod(lead)
            pairs = (S * (S + 1) - (S - T) * (S - T + 1)) / 2.0 if causal else float(T) * S
            mean, n = max(1, round(pairs / T)), rows * pairs
            score, value = (T, mean, d, rows, 2.0 * rows * d * pairs), (T, dv, mean, rows, 2.0 * rows * dv * pairs)
            back = gradient is not None
            ops = _vmerge(_steps(_SOFTMAX_STEPS, n), _steps(("mul", "reduce", "add", "mul"), n)) if back else _steps(_SOFTMAX_STEPS, n)
            self.add("attention_backward" if back else "attention", [t for t in (gradient, q, k, v, mask) if t is not None], like, ops=ops, rows=(rows * T, mean),
                     products=[score, value] + ([(T, mean, dv, rows, value[4]), (T, d, mean, rows, score[4]), (mean, d, T, rows, score[4])] if back else []), fmt=_fmt(q))

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            space, _, name = func._schema.name.partition("::")
            result = func(*args, **kwargs)
            base = name[:-1] if name.endswith("_") and not name.endswith("__") else name
            if self.quiet or func.is_view or space == "prim" or base in FREE or name in FREE:
                return result
            into = [a for s, a in zip(func._schema.arguments, args) if s.alias_info is not None and s.alias_info.is_write and isinstance(a, torch.Tensor)]
            ins, outs = tensors((args, kwargs)), into or tensors(result)
            if not outs:
                return result
            n = float(sum(t.numel() for t in outs))
            overwrites = into and base in ("copy", "zero", "fill", "index_put", "_index_put_impl", "index_copy", "scatter", "slice_scatter", "index_add", "scatter_add")
            if overwrites:
                ins = [t for t in ins if all(t is not o for o in into)]
            if base in self.given or name in self.given:
                self.add(base, ins, outs, ops={"add": n * self.given.get(base, self.given.get(name))})
            elif base in PRODUCTS:
                self.product(base, args, ins, outs)
            elif base in ("convolution", "_convolution", "convolution_overrideable"):
                x, w = args[0], args[1]
                taps = math.prod(w.shape[1:])                    # inputs of its group times the kernel's length: multiply-adds for each output value
                self.add("convolution", ins, outs, ops={"fma": n * taps, **({"add": n} if args[2] is not None else {})})
            elif base == "convolution_backward":
                g, x, w = args[:3]
                work = float(g.numel()) * math.prod(w.shape[1:])
                self.add(base, ins, outs, ops={"fma": work * sum(bool(m) for m in args[-1][:2]), **({"reduce": float(g.numel())} if args[-1][2] else {})})
            elif base in FILL:
                self.add("fill", [], outs)
            elif base in MOVE:
                moved = {"convert": n} if base == "_to_copy" and ins and ins[0].dtype != outs[0].dtype and outs[0].is_floating_point() else {}
                if base in ("index", "index_select", "gather", "embedding"):       # what the indices choose is read, not the whole source
                    self.add(base, [(self.key(args[0]), View(0, (int(n),), (1,))), *ins[1:]], outs)
                elif base in ("index_put", "_index_put_impl", "index_copy", "scatter", "slice_scatter") and into:
                    values = max((t for t in ins if t.is_floating_point()), key=lambda t: t.numel(), default=outs[0])
                    self.add(base, ins, [(self.key(outs[0]), View(0, (values.numel(),), (1,)))])
                else:
                    self.add("copy" if base in ("clone", "contiguous", "copy", "_to_copy") else base, ins, outs, ops=moved)
            elif base in ADD_INTO:
                self.add(base, ins, outs, ops={"add": float(max(t.numel() for t in ins))})
            elif base in ("_softmax", "softmax", "_log_softmax", "_safe_softmax"):
                self.add("softmax", ins, outs, ops=_steps(_SOFTMAX_STEPS, n))
            elif base in GRADIENTS:
                self.add(base, ins, outs, ops=_steps(GRADIENTS[base], n))
            elif base in NORMS:
                self.add(base, ins, outs[:1], ops=_vmerge(_steps(NORMS[base], float(outs[0].numel())), {"rsqrt": float(max(outs[1].numel(), 1))}))
            elif base in _ELEMENTWISE_STEPS:
                many = 1 if not outs[0].is_complex() else 6 if base == "mul" else 2         # a complex product is 4 multiplies and 2 adds
                self.add(base, ins, outs, ops=_steps(_ELEMENTWISE_STEPS[base], n * many))
            elif base in FFT:
                dims = args[1]
                length = math.prod((outs[0] if base == "_fft_c2r" else ins[0]).shape[d] for d in dims)
                self.add("fft", ins, outs, ops={"add": FFT[base] * max(ins[0].numel(), outs[0].numel()) * math.log2(max(length, 2))})
            elif base in ("linalg_vector_norm", "norm"):            # squares, their sum, a root for each row
                self.add(base, ins, outs, ops={"mul": float(ins[0].numel()), "reduce": float(ins[0].numel()), "rsqrt": n})
            elif base in _REDUCTIONS:
                self.add(base, ins, outs, ops=_steps((_REDUCTIONS[base],), float(ins[0].numel())))
            else:
                self.unknown[base] += 1
                self.where.setdefault(base, line_of(self.file) or "the backward pass")
                self.add(base, ins, outs)
            return result

        def product(self, base: str, args: Sequence[Any], ins: Sequence[Any], outs: Sequence[Any]) -> None:
            a, b = args[1:3] if base.startswith(("add", "badd")) else args[:2]
            m, k = (a.shape[-2] if a.dim() > 1 else 1), a.shape[-1]
            n, count = (b.shape[-1] if b.dim() > 1 else 1), (a.shape[0] if a.dim() == 3 else 1)
            flop = 2.0 * m * n * k * count
            self.add("product", ins, outs, products=[(m, n, k, count, flop)], fmt=_fmt(a), ops={"add": float(outs[0].numel())} if base.startswith(("add", "badd")) else {})

    class Flash(torch.autograd.Function):
        """Stands for the attention kernel: one call each way, with outputs in the shapes the real one gives."""
        @staticmethod
        def forward(ctx, record, q, k, v, mask, causal, scale):
            ctx.saved = record, q, k, v, mask, causal
            out = record.blank(q.shape[:-1] + v.shape[-1:], q)
            record.attention(q, k, v, [out], causal, mask=mask)
            return out

        @staticmethod
        def backward(ctx, g):
            record, q, k, v, mask, causal = ctx.saved
            grads = [record.blank(t.shape, t) for t in (q, k, v)]
            record.attention(q, k, v, grads, causal, gradient=g, mask=mask)
            return None, *grads, None, None, None

    def blank(self, shape, like):
        self.quiet = True
        try:
            return torch.empty(shape, dtype=like.dtype)
        finally:
            self.quiet = False
    Record.blank = blank

    class Calls(TorchFunctionMode):
        """Keeps ``scaled_dot_product_attention`` whole: on a CPU PyTorch would take it apart into products over a full matrix of scores."""
        def __init__(self, record):
            super().__init__()
            self.record = record

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.nn.functional.scaled_dot_product_attention:
                def read(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
                    if enable_gqa and key.shape[-3] != query.shape[-3]:
                        raise LayerError("scaled_dot_product_attention(enable_gqa=True) is not followed: expand the key and value heads yourself")
                    return Flash.apply(self.record, query, key, value, attn_mask, is_causal, scale)
                return read(*args, **kwargs)
            return func(*args, **kwargs)

    return torch, Record, Calls, tensors


def build(make: Any, dtype: str = "bf16") -> Any:
    """``make()`` with parameters that have a shape and no contents. Floating-point parameters and buffers take ``dtype``."""
    torch, *_ = _modes()
    from torch._subclasses.fake_tensor import FakeTensorMode
    fake = FakeTensorMode(allow_non_fake_inputs=True)
    kind = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    with fake:
        layer = make()
        if not isinstance(layer, torch.nn.Module):
            raise LayerError(f"expected a torch.nn.Module, got {type(layer).__name__}")
        for module in layer.modules():
            for name, p in module._parameters.items():
                if p is not None and p.is_floating_point():
                    module._parameters[name] = torch.nn.Parameter(p.detach().to(kind), requires_grad=p.requires_grad)
            for name, b in module._buffers.items():
                if b is not None and b.is_floating_point():
                    module._buffers[name] = b.to(kind)
    return fake, layer, kind


def trace(built: Any, width: int, batch: int, tokens: int, context: Optional[int] = None, gradient: bool = False, given: Optional[Dict[str, float]] = None, file: Optional[str] = None) -> Trace:
    """``context=None``: ``layer(x)`` on ``tokens`` tokens, and its backward pass when ``gradient``. A ``context``: ``layer.step(x, state)`` on one new token,
    with ``state = layer.state(batch, context)``, which holds ``context`` tokens counting the new one; a step may return its output, or its output and a new state.
    ``given``: operations for each output element of calls this file has no count for. ``file``: the layer's own file, to say which line made such a call."""
    fake, layer, kind = built
    torch, Record, Calls, tensors = _modes()
    record = Record(given or {}, file)
    with fake:
        x = torch.empty(batch, 1 if context is not None else tokens, width, dtype=kind, requires_grad=gradient)
        state = layer.state(batch, context) if context is not None else None
        for name, p in layer.named_parameters():
            record.name(p, "weight", name)
        for name, b in layer.named_buffers():
            record.name(b, "buffer", name)
        for i, t in enumerate(tensors(state)):
            record.name(t, "state", f"state {i}")
        record.name(x, "input", "x")
        with record, Calls(record), torch.set_grad_enabled(gradient):
            out = layer.step(x, state) if context is not None else layer(x)
            y = out[0] if isinstance(out, (tuple, list)) else out
            want = (batch, x.shape[1], width)
            if not isinstance(y, torch.Tensor) or tuple(y.shape) != want:
                got = f"a tensor of {list(y.shape)}" if isinstance(y, torch.Tensor) else type(y).__name__
                raise LayerError(f"{'step' if context is not None else 'forward'} returns {got}, where x was {list(want)}: it has to return one of the same shape")
            if gradient:
                g = record.blank(y.shape, y)
                record.name(g, "input", "gradient")
                record.phase = "backward"
                y.backward(g)
        for name, p in layer.named_parameters():
            if p.grad is not None:
                record.name(p.grad, "weight gradient", f"{name} gradient")
        if context is not None and isinstance(out, (tuple, list)):
            for t in tensors(list(out[1:])):
                if record.role.get(record.key(t)) is None:
                    record.name(t, "new state", "new state")
        layer.zero_grad(set_to_none=True)
    return Trace(record.kernels, record.size, record.element, record.role, record.label, record.fmt, record.unknown, record.where)

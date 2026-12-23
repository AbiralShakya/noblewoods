"""A new token mixer in one function, priced by VLSR on any chip. Nothing in the engine is edited; ``install()`` patches three names at run time.

    @mixer
    def my_mixer(m, x, heads, width):               # x: the block's input, one row of m.d per token
        v = m.linear("v", x, heads * width)          # a product with stored weights
        s = m.state("s", heads * width * width)      # bytes every user keeps, read and written each step
        m.elements("update", (heads * width, width), reads=[v], state=[s], fma=2 * heads * width * width)
        m.product("mix", ...)                        # a product of two activations, on the matrix units
        m.out(v, heads * width)

All counts are per token of one user. The function never sees the batch, the phase's tensors or the chip. Use it from a config:

    "vlsr_swap": {"mixer": {"type": "my_mixer", "heads": 16, "width": 128}}

The verbs are the four things a mixer costs: products with weights, products of activations, element operations by kind, and bytes kept per user. Limits of this prototype:
decode only (m.context holds S), one chip, no backward pass, one fused kernel for everything between the projections.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict

from workloads import architecture_swap, builders, hf
from workloads.builders import _fb, _v
from workloads.hf import LinearAttentionSpec

REGISTRY: Dict[str, Callable] = {}


def mixer(fn):
    REGISTRY[fn.__name__] = fn
    return fn


class OpenMixer(LinearAttentionSpec):
    """A spec the engine carries as a recurrent layer; its cost is the registered function's."""

    def __init__(self, kind: str, state_fmt: str = "fp32", **args: Any):
        for k, v in dict(n_qk_heads=1, n_v_heads=1, k_head_dim=1, v_head_dim=1, conv_kernel=1, state_fmt=state_fmt, gate_act="silu",
                         output_gate=False, open_kind=kind, args=tuple(sorted(args.items()))).items():
            object.__setattr__(self, k, v)

    def __eq__(self, other):
        return isinstance(other, OpenMixer) and (self.open_kind, self.args, self.state_fmt) == (other.open_kind, other.args, other.state_fmt)

    def __hash__(self):
        return hash((self.open_kind, self.args, self.state_fmt))


class Count:
    """Runs a mixer function without a chip: parameters, FLOPs, element operations and bytes for one token of one user."""

    def __init__(self, d, context=4096, fmt=2, state_fmt=4):
        self.d, self.context, self._fmt, self._sfmt = d, context, fmt, state_fmt
        self.params: Dict[str, int] = {}
        self.flops = self.element_ops = self.private_bytes = 0.0
        self.by_kind: Dict[str, float] = {}

    def linear(self, name, x, cols, k=None):
        self.params[name] = int(cols * (k or self.d))
        self.flops += 2 * cols * (k or self.d)

    def out(self, x, k):
        self.linear("out", x, self.d, k)

    def state(self, name, elements, reads=1.0, writes=1.0, fmt=None):
        self.private_bytes += elements * (_fb(fmt) if fmt else self._sfmt) * (reads + writes)

    def cache(self, name, width, read=None, fmt=None):
        self.private_bytes += width * (_fb(fmt) if fmt else self._fmt) * (self.context if read is None else read)

    def product(self, name, m, n, k, count=1, **_):
        self.flops += 2 * m * n * k * count

    def elements(self, name, shape, reads=(), state=(), **ops):
        for kind, n in ops.items():
            self.by_kind[kind] = self.by_kind.get(kind, 0.0) + n
            self.element_ops += n * (2 if kind == "fma" else 1)


class Lower:
    """The same verbs, written into the engine's operation list."""

    def __init__(self, b, spec, x, out):
        c = b.c
        if c.phase != "decode" or c.tp > 1:
            raise NotImplementedError("open_mixer: decode on one chip only")
        self.b, self.spec, self.d, self.context = b, spec, b.cfg.hidden_size, c.S
        self._out, self._core, self._tensors = out, b.name("open_core"), {}

    def linear(self, name, x, cols, k=None, _to=None):
        b, k = self.b, k or self.d
        dst = _to or b.act(f"open_{name}", b.c.tok * cols)
        w = b.weight(f"gdn.{name}", "linear_attn", k * cols, k * cols, matrices=[(cols, k, 1)])
        b.matmul(f"{name}_proj", b.c.tok, cols, k, w=w, component="linear_attn", ins=[(x, x.bytes)], outs=[(dst, dst.bytes)],
                 fusion=b.name(f"{name}_proj.gemm_epilogue"))
        return dst

    def out(self, x, k):
        self.linear("out", x, self.d, k, _to=self._out)

    def _keep(self, name, cls, resident, read, write, fmt):
        t = self.b.tensor(f"{self.b.prefix}.open_{name}", cls, resident, fmt, shared=False)
        self._tensors[name] = (t, read, write)
        return name

    def state(self, name, elements, reads=1.0, writes=1.0, fmt=None):
        fmt = fmt or self.b.c.state or self.spec.state_fmt
        n = self.b.c.B * elements * _fb(fmt)
        return self._keep(name, "recurrent_state", n, n * reads, n * writes, fmt)

    def cache(self, name, width, read=None, fmt=None):
        """``width`` values kept for every token of context; ``read``: how many tokens' values a step reads (default all). One is appended."""
        fmt = fmt or self.b.c.kv
        row = self.b.c.B * width * _fb(fmt)
        return self._keep(name, "kv_cache", row * self.context, row * (self.context if read is None else read), row, fmt)

    def _touch(self, names):
        rows = []
        for name in names:       # the kernel holds a tile of state until it is done with it: each kept tensor moves once a step
            t, r, w = self._tensors[name]
            rows.append((t, r, w))
            self._tensors[name] = (t, 0.0, 0.0)
        return rows

    def product(self, name, m, n, k, count=1, reads=(), state=()):
        kept = self._touch(state)
        self.b.matmul(name, m, n, k, count * self.b.c.B, ins=[(t, t.bytes) for t in reads] + [(t, r) for t, r, _ in kept],
                      outs=[(t, w) for t, _, w in kept if w], fusion=self._core, token_dim=False)

    def elements(self, name, shape, reads=(), state=(), **ops):
        B = self.b.c.B
        cast = ((("fp32", self.b.c.vector_fmt, ops["convert"] * B, False),) if "convert" in ops else ())
        self.b.vector(name, _v(**{k: v * B for k, v in ops.items()}), shape=(shape[0] * B, shape[1]), ins=[(t, t.bytes) for t in reads],
                      rw=self._touch(state), fusion=self._core, conversions=cast)


def count(kind, d=2048, context=4096, **args) -> Count:
    c = Count(d, context)
    REGISTRY[kind](c, None, **args)
    return c


def install():
    make, params, lower = architecture_swap.make_mixer, hf.mixer_params, builders._gated_deltanet

    def make_mixer(stated):
        if stated.get("type") not in REGISTRY:
            return make(stated)
        args = {k: v for k, v in stated.items() if k != "type"}
        fmt = args.pop("state_fmt", "fp32")
        inspect.signature(REGISTRY[stated["type"]]).bind(None, None, **args)      # refuse an unknown or missing field here
        return OpenMixer(stated["type"], fmt, **args)

    def mixer_params(m, layer, d):
        return count(m.open_kind, d, **dict(m.args)).params if isinstance(m, OpenMixer) else params(m, layer, d)

    def dispatch(b, ls, spec, x, out):
        if not isinstance(spec, OpenMixer):
            return lower(b, ls, spec, x, out)
        REGISTRY[spec.open_kind](Lower(b, spec, x, out), x, **dict(spec.args))

    architecture_swap.make_mixer, builders._gated_deltanet = make_mixer, dispatch
    hf.mixer_params = architecture_swap.mixer_params = mixer_params

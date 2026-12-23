"""A token mixer as one function of four verbs: the way to add an architecture VLSR does not have (docs/OPEN_MIXERS.md).

    from workloads.open_mixer import mixer

    @mixer
    def my_mixer(m, x, heads, width):
        v = m.linear("v", x, heads * width)                       # a product with stored weights
        s = m.state("s", heads * width * width)                   # values kept for every user, read and written each step
        m.elements("update", (heads * width, width), reads=[v], state=[s], fma=2 * heads * width * width)
        m.out(v, heads * width)

and in a config.json: ``"vlsr_swap": {"mixer": {"type": "my_mixer", "heads": 16, "width": 128}}``. Every count is for one token of one user. The function never sees the batch
or the chip. Verbs: ``linear`` and ``out``, ``product`` (two activations), ``elements`` (element operations by kind), and what is kept per user, ``state`` and ``cache``.

Limits: decode (one token a user), one chip, no backward pass. What lies between the projections is one fused kernel, and what is kept moves once a step.
``count(name, ...)`` runs the function with no chip and returns its parameters, FLOPs, element operations and bytes. workloads/mixers.py holds Mamba-3 and RWKV-7."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REGISTRY: Dict[str, Callable] = {}
KINDS = ("fma", "add", "mul", "exp", "div", "rsqrt", "compare", "reduce", "convert", "rotate")
FUSION = "open_core"


def mixer(fn: Callable) -> Callable:
    """Register ``fn(m, x, **sizes)`` under its name. A name cannot be taken twice by different code."""
    from workloads.architecture_swap import MIXERS
    known = REGISTRY.get(fn.__name__)
    if fn.__name__ in MIXERS or (known is not None and inspect.getsourcefile(known) != inspect.getsourcefile(fn)):
        raise ValueError(f"mixer {fn.__name__!r}: the name is taken")
    REGISTRY[fn.__name__] = fn
    return fn


@dataclass(frozen=True)
class OpenMixerSpec:
    """A registered mixer with its sizes, as a layer of a ModelConfig holds it."""

    name: str
    args: Tuple[Tuple[str, Any], ...]
    state_fmt: str = "fp32"

    kind = "open"


def make(stated: Mapping[str, Any]) -> OpenMixerSpec:
    """The ``mixer`` block of a config: ``type``, ``state_fmt`` and the function's own arguments, each checked against its signature."""
    args = {k: v for k, v in stated.items() if k not in ("type", "state_fmt")}
    fn = REGISTRY[stated["type"]]
    try:
        inspect.signature(fn).bind(None, None, **args)
    except TypeError as error:
        raise ValueError(f"vlsr_swap.mixer {stated['type']}: {error}; it takes {', '.join(list(inspect.signature(fn).parameters)[2:])}") from None
    return OpenMixerSpec(stated["type"], tuple(sorted(args.items())), stated.get("state_fmt", "fp32"))


def load(path: str) -> None:
    """Run a Python file that registers mixers (``vlsr run --mixers FILE``). It is code: load only files you trust."""
    import runpy
    runpy.run_path(path, run_name="vlsr_mixers")


def _bytes(fmt: str) -> float:
    from vlsr.ir import FORMAT_BITS
    return FORMAT_BITS[fmt] / 8.0


def _kinds(name: str, ops: Mapping[str, float]) -> Dict[str, float]:
    if set(ops) - set(KINDS):
        raise ValueError(f"{name}: unknown operation {', '.join(sorted(set(ops) - set(KINDS)))}; known: {', '.join(KINDS)}")
    return {k: float(v) for k, v in ops.items() if v}


class Count:
    """The verbs with no chip behind them: totals for one token of one user."""

    def __init__(self, d: int, context: int, fmt: str = "bf16", state_fmt: str = "fp32"):
        self.d, self.context, self._fmt, self._state_fmt = d, context, fmt, state_fmt
        self.params: Dict[str, int] = {}
        self.flops = self.element_ops = self.kept_bytes_moved = 0.0
        self.by_kind: Dict[str, float] = {}

    def linear(self, name: str, x: Any, cols: int, k: Optional[int] = None) -> str:
        if name in self.params:
            raise ValueError(f"linear {name!r} is used twice")
        self.params[name] = int(cols) * int(k or self.d)
        self.flops += 2.0 * self.params[name]
        return name

    def out(self, x: Any, k: int) -> None:
        self.linear("out", x, self.d, k)

    def state(self, name: str, elements: float, reads: float = 1.0, writes: float = 1.0, fmt: Optional[str] = None) -> str:
        self.kept_bytes_moved += elements * _bytes(fmt or self._state_fmt) * (reads + writes)
        return name

    def cache(self, name: str, width: float, read: Optional[float] = None, fmt: Optional[str] = None) -> str:
        self.kept_bytes_moved += width * _bytes(fmt or self._fmt) * ((self.context if read is None else read) + 1)
        return name

    def product(self, name: str, m: int, n: int, k: int, count: float = 1, reads: Sequence = (), state: Sequence = ()) -> None:
        self.flops += 2.0 * m * n * k * count

    def elements(self, name: str, shape: Tuple[float, float], reads: Sequence = (), state: Sequence = (), **ops: float) -> None:
        for kind, n in _kinds(name, ops).items():
            self.by_kind[kind] = self.by_kind.get(kind, 0.0) + n
            self.element_ops += n * (2 if kind == "fma" else 1)


def count(name: str, d: int = 2048, context: int = 4096, **sizes: Any) -> Count:
    c = Count(d, context)
    REGISTRY[name](c, None, **sizes)
    return c


def params(spec: OpenMixerSpec, d: int) -> Dict[str, int]:
    return count(spec.name, d, **dict(spec.args)).params


class _Lower:
    """The verbs written into the builder's operation list."""

    def __init__(self, b, spec: OpenMixerSpec, x, out):
        c = b.c
        if c.phase != "decode" or c.T != 1 or c.tp > 1:
            raise NotImplementedError(f"mixer {spec.name}: an open mixer is priced for decode, one token a user, on one chip")
        self.b, self.spec, self.d, self.context, self._out = b, spec, b.cfg.hidden_size, c.S, out
        self._kept: Dict[str, List[Any]] = {}

    def linear(self, name, x, cols, k=None, _to=None):
        b, k = self.b, int(k or self.d)
        dst = _to if _to is not None else b.act(f"open_{name}", b.c.tok * cols)
        w = b.weight(f"open.{name}", "linear_attn", k * cols, k * cols, matrices=[(cols, k, 1)])
        b.matmul(f"open_{name}_proj", b.c.tok, cols, k, w=w, component="linear_attn", ins=[(x, x.bytes)], outs=[(dst, dst.bytes)],
                 fusion=b.name(f"open_{name}_proj.gemm_epilogue"))
        return dst

    def out(self, x, k):
        self.linear("out", x, self.d, k, _to=self._out)

    def _keep(self, name, cls, resident, read, write, fmt):
        t = self.b.tensor(f"{self.b.prefix}.open_{name}", cls, resident, fmt, shared=False)
        self._kept[name] = [t, read, write]
        return name

    def state(self, name, elements, reads=1.0, writes=1.0, fmt=None):
        fmt = fmt or self.b.c.state or self.spec.state_fmt
        n = self.b.c.B * elements * _bytes(fmt)
        return self._keep(name, "recurrent_state", n, n * reads, n * writes, fmt)

    def cache(self, name, width, read=None, fmt=None):
        """``width`` values kept for each token of context; ``read``: how many tokens' values a step reads (default all). One is appended."""
        fmt = fmt or self.b.c.kv
        row = self.b.c.B * width * _bytes(fmt)
        return self._keep(name, "kv_cache", row * self.context, row * (self.context if read is None else read), row, fmt)

    def _move(self, names):
        rows = []
        for name in names:              # a tile stays in the kernel until it is done with: each kept tensor moves once a step
            t, read, write = self._kept[name]
            rows.append((t, read, write))
            self._kept[name][1:] = 0.0, 0.0
        return rows

    def product(self, name, m, n, k, count=1, reads=(), state=()):
        B, kept = self.b.c.B, self._move(state)
        self.b.matmul(f"open_{name}", m, n, k, count * B, flops=2.0 * m * n * k * count * B, ins=[(t, t.bytes) for t in reads] + [(t, r) for t, r, _ in kept],
                      outs=[(t, w) for t, _, w in kept if w], fusion=self.b.name(FUSION), token_dim=False)

    def elements(self, name, shape, reads=(), state=(), **ops):
        B, ops = self.b.c.B, _kinds(name, ops)
        cast = (("fp32", self.b.c.vector_fmt, ops["convert"] * B, False),) if "convert" in ops else ()
        self.b.vector(f"open_{name}", {k: v * B for k, v in ops.items()}, shape=(shape[0] * B, shape[1]), ins=[(t, t.bytes) for t in reads],
                      rw=self._move(state), fusion=self.b.name(FUSION), conversions=cast)


def lower(b, ls, spec: OpenMixerSpec, x, out) -> None:
    REGISTRY[spec.name](_Lower(b, spec, x, out), x, **dict(spec.args))

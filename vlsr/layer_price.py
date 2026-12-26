"""What a traced layer (vlsr/layer_trace.py) does: exact counts, and its calls as operations the engine can time.

``counts`` depends on no kernel and no chip: operations, and the bytes of weights and of state that a step has to move if it moves each of them once.
``operations`` is PyTorch run as written: every call that is not a view is a kernel, which reads its operands from memory and writes its result there."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

from vlsr.ir import Access, Op, Tensor
from vlsr.layer_trace import Trace, View

CLASS = {"weight": "weight", "buffer": "weight", "state": "kv_cache", "new state": "kv_cache", "weight gradient": "gradient"}


def runs(view: View) -> Tuple[int, List[Tuple[int, int]]]:
    """A view as (elements in a contiguous run, [(count, stride)] of the runs), expanded dimensions left out."""
    dims = sorted(((n, s) for n, s in zip(view.shape, view.stride) if n > 1 and s), key=lambda d: d[1])
    run = 1
    while dims and dims[0][1] == run:
        run *= dims.pop(0)[0]
    return run, dims


def covered(views: Sequence[View]) -> int:
    """Elements of one tensor that at least one of these views touches: a slice read twice, or inside another, counts once."""
    views = list(dict.fromkeys(views))
    spans = []
    for v in views:
        if not math.prod(v.shape):
            continue
        run, dims = runs(v)
        starts = [v.offset]
        for n, stride in dims:
            starts = [s + i * stride for s in starts for i in range(n)]
        spans += [(s, s + run) for s in starts]
    total, end = 0, -1
    for a, b in sorted(spans):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def counts(t: Trace, phase: str = "forward") -> Dict[str, float]:
    """Operations of one phase, those of them in matrix products, and the bytes of weights and state it reads and writes, each byte once."""
    out: Dict[str, float] = Counter()
    seen = defaultdict(list)
    for k in t.kernels:
        if k.phase != phase:
            continue
        out["operations"] += k.operations
        out["in products"] += sum(p[4] for p in k.products)
        out["calls"] += 1
        for way, views in (("read", k.reads), ("written", k.writes)):
            for i, view in views:
                if t.role.get(i) in CLASS and (way, t.role[i]) != ("read", "new state"):        # what the step has just made is not read from memory
                    seen[i, way].append(view)
    for (i, way), views in seen.items():
        role = t.role[i]
        what = "gradients" if role == "weight gradient" else "state" if "state" in role else "weights"
        out[f"{what} {way}"] += covered(views) * t.element[i]
    out["weights kept"] = sum(t.size[i] for i, r in t.role.items() if r == "weight")
    out["state kept"] = sum(t.size[i] for i, r in t.role.items() if r == "state")
    return dict(out)


def operations(t: Trace, phase: str, step: str) -> List[Op]:
    """The calls of one phase as engine operations. ``step``: decode, train_fwd or train_bwd."""
    ops: List[Op] = []
    # Values come from one heap a format, PyTorch's caching allocator (workloads/eager.py): the engine would keep a small tensor of its own in the last-level cache, and nothing keeps it there.
    values = [i for k in t.kernels if k.phase == phase for i, _ in k.writes if t.role.get(i) not in CLASS]
    heap = {f: max(sum(t.size[i] for i in values if t.fmt[i] == f), max(t.size[i] for i in t.size if t.fmt[i] == f)) for f in set(t.fmt.values())}

    def tensor(i: int) -> Tensor:
        cls = CLASS.get(t.role.get(i), "activation")
        if cls == "activation":
            return Tensor(f"heap.{t.fmt[i]}", cls, heap[t.fmt[i]], t.fmt[i], shared_across_batch=False)
        return Tensor(f"{t.label.get(i, 'value')}#{i}", cls, t.size[i], t.fmt[i], shared_across_batch=cls in ("weight", "gradient"))
    for n, k in enumerate(k for k in t.kernels if k.phase == phase):
        read, wrote = Counter(), Counter()
        for i, view in k.reads:
            read[i] += view.elements * t.element[i]
        for i, view in k.writes:
            wrote[i] += view.elements * t.element[i]
        read = {i: min(b, t.size[i]) for i, b in read.items() if b}
        name = f"K{n}.{k.name}"

        def access(ins, outs=()):
            """The bytes of these tensors, charged to the first part of the call that asks for them."""
            rows: Dict[Tensor, List[float]] = {}
            for i in ins:
                rows.setdefault(tensor(i), [0.0, 0.0])[0] += read.pop(i, 0.0)
            for i in outs:
                rows.setdefault(tensor(i), [0.0, 0.0])[1] += wrote.pop(i, 0.0)
            return tuple(Access(x, r, w) for x, (r, w) in rows.items() if r or w)
        ins, outs = [i for i, _ in k.reads], [i for i, _ in k.writes]
        flash = k.name.startswith("attention")
        group = f"K{n}.{'attention_bwd' if phase == 'backward' else 'attention'}" if flash else None
        put = lambda part, kind, flops, fmt, acc, **what: ops.append(Op(name=name + part, kind=kind, phase=step, flops=flops, compute_fmt=fmt, accesses=acc, fusion_group=group, **what))
        shape = lambda p: dict(m=p[0], n=p[1], k=p[2], count=p[3])
        elements = k.operations - sum(p[4] for p in k.products)
        if flash:
            q, key, value = ins[1:4] if k.name.endswith("backward") else ins[:3]
            scores = Tensor(f"{name}.scores", "activation", max(k.ops.get("exp", 0.0), 1.0) * 4.0, "fp32", shared_across_batch=False, transient=True)
            put(".qk", "matmul", k.products[0][4], k.fmt, access([q, key]) + (Access(scores, 0.0, scores.bytes),), **shape(k.products[0]))
            put(".softmax", "vector", elements, "fp32", (Access(scores, scores.bytes, scores.bytes),), vector_ops=dict(k.ops), m=k.rows[0], n=k.rows[1])
            put(".pv", "matmul", k.products[1][4], k.fmt, (Access(scores, scores.bytes, 0.0),) + access([value, *ins], outs), **shape(k.products[1]))
            for r, p in enumerate(k.products[2:]):
                put(f".grad{r}", "matmul", p[4], k.fmt, (), **shape(p))
            continue
        for r, p in enumerate(k.products):
            put(f".p{r}" if r else "", "matmul", p[4], k.fmt, access(ins, outs), **shape(p))
        acc = access(ins, outs)
        if k.ops or acc:
            put(".v" if k.products else "", "vector", float(elements), "fp32", acc, vector_ops=dict(k.ops), m=k.rows[0], n=k.rows[1])
    return ops

"""A traced layer (vlsr/layer_trace.py) as operations the engine prices.

``fused``: products with stored weights are kernels of their own, and everything between two of them is one kernel, in which a tensor from outside moves once and
what is made and used inside never leaves the chip. That is the best a hand-written kernel does, and the convention of workloads/open_mixer.py.

``eager``: PyTorch run as written. Every call that is not a view is a kernel, which reads its operands from memory and writes its result there."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from vlsr.ir import FORMAT_BITS, Access, Op, Tensor
from vlsr.layer_trace import Kernel, Trace

COPIES = ("copy", "repeat", "repeat_interleave")
CLASS = {"weight": "weight", "buffer": "weight", "state": "kv_cache"}


def _aliases(t: Trace, eager: bool = False) -> Dict[int, int]:
    """A copy that changes no value stands for its source: a kernel written for the layer indexes the source. A copy into state is real."""
    alias: Dict[int, int] = {}
    root = lambda i: root(alias[i]) if i in alias else i
    if eager:
        return alias
    for k in t.kernels:
        if k.name in COPIES and not k.ops and len(k.reads) == 1 and k.writes[0][0] not in t.kept and k.writes[0][0] not in t.role:
            alias[k.writes[0][0]] = root(k.reads[0][0])
        elif k.name == "copy" and not k.ops and t.role.get(k.writes[0][0]) == "weight gradient":      # the product writes the gradient where it stays
            alias[k.reads[0][0]] = k.writes[0][0]
    return alias


def groups(t: Trace, phase: str, eager: bool = False) -> List[List[Kernel]]:
    """The kernels of one phase as they would be launched, in order. Two calls share a kernel when data ties them together and no product with weights lies between."""
    if eager:
        return [[k] for k in t.kernels if k.phase == phase]
    alias = _aliases(t)
    root = lambda i: alias.get(i, i)
    level: Dict[int, int] = defaultdict(int)
    parent: Dict[int, int] = {}

    def find(i: int) -> int:
        while parent.setdefault(i, i) != i:
            i = parent[i]
        return i
    alone, members, owner = {}, {}, {}
    for n, k in enumerate(t.kernels):
        if k.phase != phase or (k.name in COPIES and not k.ops and k.reads and root(k.reads[0][0]) == root(k.writes[0][0])):          # a copy that stands for its source
            continue
        reads, writes = [root(i) for i, _ in k.reads], [root(i) for i, _ in k.writes]
        stored = k.name in ("product", "convolution_backward") and any(t.role.get(i) == "weight" for i in reads) or any(t.role.get(i) == "weight gradient" for i in writes) and k.name == "product"
        at = max((level[i] for i in reads), default=0)
        for w in writes:
            level[w] = at + 1 if stored else max(at, level[w])
        (alone if stored else members)[n] = at
    for n in sorted(members, reverse=True):                    # a value made early for one later kernel is made in that kernel
        writes = {root(i) for i, _ in t.kernels[n].writes}
        uses = [at for m, at in (*members.items(), *alone.items()) if m > n and writes & {root(i) for i, _ in t.kernels[m].reads}]
        first = min(uses, default=members[n])
        if first > members[n] and set(uses) == {first} and not writes & t.kept and any(at == first for m, at in members.items() if m > n and writes & {root(i) for i, _ in t.kernels[m].reads}):
            members[n] = first
    for n, at in sorted(members.items()):
        k = t.kernels[n]
        find(n)
        for i in (*(root(i) for i, _ in k.reads), *(root(i) for i, _ in k.writes)):
            if (i, at) in owner:                               # tied by a value made or read in the same stretch
                parent[find(n)] = find(owner[i, at])
            elif t.role.get(i) not in ("weight", "buffer"):
                owner[i, at] = n
    out = defaultdict(list)
    for n, at in members.items():
        out[at, 0, find(n)].append(n)
    for n, at in alone.items():
        out[at, 1, n].append(n)
    return [[t.kernels[n] for n in sorted(ns)] for _, ns in sorted(out.items())]


def moved(t: Trace, phase: str, eager: bool = False) -> List[Tuple[List[Kernel], Dict[int, float], Dict[int, float]]]:
    """For each launched kernel: its calls, and the bytes it reads and writes of every tensor from outside it, each byte once."""
    alias, launched = _aliases(t, eager), groups(t, phase, eager)
    root = lambda i: alias.get(i, i)
    users = Counter()
    for g in launched:
        for i in {root(i) for k in g for i, _ in k.reads}:
            users[i] += 1
    later = {root(i) for k in t.kernels if k.phase != phase for i, _ in k.reads} if phase == "forward" else set()
    out = []
    for g in launched:
        read, wrote, made = Counter(), Counter(), Counter()
        for k in g:
            for i, b in k.reads:
                i = root(i)
                if made[i] < t.size[i] or t.role.get(i) == "state":
                    read[i] += b
            for i, b in k.writes:
                made[root(i)] += b
        inside = {root(i) for k in g for i, _ in k.reads}
        for i, b in made.items():
            if eager or i in t.kept or i in later or users[i] > (i in inside) or t.role.get(i) in ("state", "weight gradient"):
                wrote[i] = min(b, t.size[i])
        out.append((g, {i: min(b, t.size[i]) for i, b in read.items() if b}, dict(wrote)))
    return out


def counts(t: Trace, phase: str = "forward", eager: bool = False) -> Dict[str, float]:
    """Operations and bytes of one phase, by what holds the bytes."""
    out = Counter()
    for g, read, wrote in moved(t, phase, eager):
        for k in g:
            out["products"] += sum(p[4] for p in k.products)
            out["elements"] += k.operations - sum(p[4] for p in k.products)
        for way, bytes_ in (("read", read), ("written", wrote)):
            for i, b in bytes_.items():
                role = t.role.get(i)
                out[("weights" if role in ("weight", "buffer", "weight gradient") else "state" if role == "state" else "values") + " " + way] += b
    out["operations"] = out["products"] + out["elements"]
    out["bytes"] = sum(v for k, v in out.items() if k.endswith((" read", " written")))
    out["kernels"] = len(groups(t, phase, eager))
    out["weights kept"] = sum(t.size[i] for i, r in t.role.items() if r == "weight")
    out["state kept"] = sum(t.size[i] for i, r in t.role.items() if r == "state")
    return dict(out)


def operations(t: Trace, phase: str, step: str, eager: bool = False) -> List[Op]:
    """The launched kernels as engine operations. ``step``: decode, train_fwd or train_bwd."""
    ops: List[Op] = []

    def tensor(i: int) -> Tensor:
        role = t.role.get(i)
        cls = "gradient" if role == "weight gradient" else CLASS.get(role, "activation")
        return Tensor(f"{t.label.get(i, 'value')}#{i}", cls, t.size[i], t.fmt[i], shared_across_batch=cls in ("weight", "gradient"))
    for n, (g, read, wrote) in enumerate(moved(t, phase, eager)):
        read, wrote = dict(read), dict(wrote)
        alias = _aliases(t, eager)
        flash = any(k.name.startswith("attention") for k in g)
        group = None if len(g) == 1 and not flash else f"K{n}.{('attention_bwd' if phase == 'backward' else 'attention') if flash else 'open_core'}"

        def access(ins, outs=()):
            """The bytes of these tensors, charged to the first call that asks for them."""
            took = [(alias.get(i, i), read.pop(alias.get(i, i), 0.0), 0.0) for i in dict.fromkeys(ins)] + [(alias.get(i, i), 0.0, wrote.pop(alias.get(i, i), 0.0)) for i in dict.fromkeys(outs)]
            rows: Dict[int, List[float]] = {}
            for i, r, w in took:
                rows.setdefault(i, [0.0, 0.0])
                rows[i][0] += r
                rows[i][1] += w
            return tuple(Access(tensor(i), r, w) for i, (r, w) in rows.items() if r or w)
        for j, k in enumerate(g):
            name = f"K{n}.{k.name}" + (f".{j}" if len(g) > 1 else "")
            put = lambda part, kind, flops, fmt, acc, **what: ops.append(Op(name=f"{name}{part}", kind=kind, phase=step, flops=flops, compute_fmt=fmt, accesses=acc, fusion_group=group, **what))
            shape = lambda p: dict(m=p[0], n=p[1], k=p[2], count=p[3])
            if k.name.startswith("attention"):
                ins, back = [i for i, _ in k.reads], k.name.endswith("backward")
                q, key, value = ins[1:4] if back else ins[:3]
                pairs = max(k.ops.get("exp", 0.0), 1.0)
                scores = Tensor(f"{name}.scores", "activation", pairs * 4.0, "fp32", shared_across_batch=False, transient=True)
                put(".qk", "matmul", k.products[0][4], k.fmt, access([q, key]) + (Access(scores, 0.0, scores.bytes),), **shape(k.products[0]))
                put(".softmax", "vector", k.operations - sum(p[4] for p in k.products), "fp32", (Access(scores, scores.bytes, scores.bytes),), vector_ops=dict(k.ops), m=k.rows[0], n=k.rows[1])
                put(".pv", "matmul", k.products[1][4], k.fmt, (Access(scores, scores.bytes, 0.0),) + access([value, *ins], [i for i, _ in k.writes]), **shape(k.products[1]))
                for r, p in enumerate(k.products[2:]):
                    put(f".grad{r}", "matmul", p[4], k.fmt, (), **shape(p))
                continue
            work = dict(k.ops)
            for r, p in enumerate(k.products):
                if group and min(p[:3]) == 1:                  # a row or a column: as a kernel for it is written, on the units that do element operations
                    work["fma"] = work.get("fma", 0.0) + p[4] / 2
                else:
                    put(f".p{r}" if r else "", "matmul", p[4], k.fmt, access([i for i, _ in k.reads], [i for i, _ in k.writes]), **shape(p))
            acc = access([i for i, _ in k.reads], [i for i, _ in k.writes])
            if work or acc:
                put(".v" if k.products else "", "vector", float(sum(v * (2 if c == "fma" else 1) for c, v in work.items())), "fp32", acc, vector_ops=work, m=k.rows[0], n=k.rows[1])
    return ops

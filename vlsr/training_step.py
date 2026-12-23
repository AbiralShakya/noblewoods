"""What a training step keeps, and ways to change it: run layers again, shard the optimizer over data-parallel chips, store it in fewer bytes, or update a lookup table by rows.

These rewrite the workload builder's step (forward, backward, optimizer). ``vlsr.split_step.StepEdit`` applies them when asked; a default evaluation never comes here.

* **Lifetimes.** An activation lives from the operation that writes it to the last one that reads it. The builder rewrites some tensors in place (queries normalized,
  then rotated); a backward operation needs the value its own forward operation read, so each rewriting still wanted is a tensor of its own.
* **Recomputation** (Chen et al., arXiv:1604.06174; ``torch.utils.checkpoint``). Only what crosses from layer to layer is kept. Before a layer's backward pass its forward
  operations run again, those whose results that pass reads (PyTorch stops early in the same way: ``early_stop``).
* **ZeRO** (Rajbhandari et al., arXiv:1910.02054, stage 1). Each of g data-parallel chips holds and updates 1/g of the master weights and moments. The gradient sum ends after its
  reduce-scatter half, and an all-gather returns the new weights in the format the products use. Muon updates whole matrices, so there a chip owns whole parameters.
* **Recipes** (``RECIPES``): the formats in which training software keeps gradients, master weights and Adam's moments.
* **Lookup tables** (``table_rows``): a step touches a few rows of an n-gram table. The gradient of the others is zero, so it is neither stored nor applied, as fused sparse optimizers do
  (FBGEMM's table-batched embeddings, which TorchRec calls ``FUSED``; with the table in host memory, ``FUSED_UVM_CACHING``).
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vlsr.ir import Op, Workload, format_bytes

AGAIN = ".again"
FIXED = ("weight", "embedding_table", "gradient", "master_weight", "optimizer_state", "kv_cache", "recurrent_state")


def leaf(name: str) -> str:
    """An operation's name without its layer and pass: ``L12.p1.mlp.down`` -> ``mlp.down``."""
    return re.sub(r"^((?:opt\.|partial\.|mb\d+\.)?)L\d+\.(?:p\d+\.)?", r"\1", name)


def direction(name: str, phase: str) -> Tuple[str, Optional[str], Optional[str]]:
    """(forward | backward | optimizer, the forward operation it belongs to, which part of its backward pass it is)."""
    if phase == "optimizer":
        return "optimizer", None, name.rsplit(".", 1)[-1]
    if phase != "train_bwd":
        return "forward", None, None
    for pattern, part in ((r"^(.*)\.again$", "again"), (r"^(.*?)\.(?:bwd|bwd_\w+)\.accumulate\..*$", "accumulate"), (r"^(.*?)\.bwd\w*\.operand\..*$", "cast"),
                          (r"^(.*)\.bwd_d([xw01])$", None), (r"^(.*)\.bwd_scatter(?:_add)?$", "scatter"), (r"^(.*)\.recompute$", "recompute"), (r"^(.*)\.grad_zero$", "grad_zero"),
                          (r"^(.*)\.bwd$", "bwd")):
        found = re.match(pattern, name)
        if found:
            return "backward", found.group(1), part or "d" + found.group(2)
    return "backward", None, None


def values(ops: Sequence[Op]):
    """Every activation value of the step: ``{(tensor, version): (tensor object, index written, index last read, last reader)}``.

    Version 0 is a value a layer reads before writing it: the residual streams the layer before left there. It counts from that first read."""
    version: Dict[str, int] = {}
    at: Dict[Tuple[str, int], List[Any]] = {}
    seen: Dict[Tuple[str, str], int] = {}               # the version each forward operation read, or wrote where it only writes
    for i, op in enumerate(ops):
        live = [a for a in op.accesses if a.tensor.cls == "activation" and not a.tensor.transient and not a.tensor.address_index]
        again = op.name.endswith(AGAIN)
        parent = op.name[:-len(AGAIN)] if again else direction(op.name, op.phase)[1] if op.phase == "train_bwd" else None
        backward = op.phase == "train_bwd" and not again
        for a in live:
            name = a.tensor.name
            if not a.read_bytes:
                continue
            if name not in version:
                if op.phase != "train_fwd":
                    continue
                version[name], at[name, 0] = 0, [a.tensor, i, i, op.name]
            v = version[name]
            if parent and not name.startswith(("grad.", "partial.")):
                v = seen.get((parent, name), seen.get((parent + AGAIN, name), v))
            at[name, v][2:] = [i, op.name]
            if not backward:
                seen[op.name, name] = v
        for a in live:
            name = a.tensor.name
            if a.write_bytes:
                version[name] = version.get(name, 0) + 1
                at[name, version[name]] = [a.tensor, i, i, op.name]
                if not backward:
                    seen.setdefault((op.name, name), version[name])
    return at, version


def peak_activations(ops: Sequence[Op]) -> Dict[str, Any]:
    """The most activation bytes alive at once, gradients of activations among them, and the operation where that happens."""
    change = defaultdict(float)
    at, _ = values(ops)
    for tensor, start, end, _ in at.values():
        change[start] += tensor.bytes
        change[end + 1] -= tensor.bytes
    alive = most = 0.0
    where = None
    for i in range(len(ops)):
        alive += change[i]
        if alive > most:
            most, where = alive, ops[i].name
    return {"bytes": most, "at": where}


def held(ops: Sequence[Op]) -> Dict[str, float]:
    """Bytes a training step needs by class: what stays for the whole step, and the activations at their peak."""
    out: Dict[str, float] = defaultdict(float)
    seen = set()
    for op in ops:
        for a in op.accesses:
            t = a.tensor
            if t.cls in FIXED and t.name not in seen and not t.transient:
                seen.add(t.name)
                out[t.cls] += t.bytes
    out["activation"] = peak_activations(ops)["bytes"]
    return dict(out)


# ---------------------------------------------------------------- recomputation

def recompute_layers(wl: Workload, keep: Optional[Any] = None) -> Workload:
    """``wl`` with every layer's inner activations dropped after its forward pass and made again before its backward pass.

    ``keep``: a function of a tensor's name, true for inner activations that are saved instead, as selective checkpointing saves some operations'
    outputs (``torch.utils.checkpoint.create_selective_checkpoint_contexts``). The forward operations that only make kept values are not run again."""
    from vlsr.split_step import application
    writer: Dict[str, Any] = {}
    outside = set()                                     # activations another layer (or the head) reads going forward: these are kept
    forward: Dict[Any, List[Op]] = defaultdict(list)
    for op in wl.ops:
        if op.phase != "train_fwd":
            continue
        run = application(op.name)
        forward[run].append(op)
        for a in op.accesses:
            if a.read_bytes and a.tensor.cls == "activation" and writer.get(a.tensor.name, run) != run:
                outside.add(a.tensor.name)
        for a in op.accesses:
            if a.write_bytes and a.tensor.cls == "activation":
                writer[a.tensor.name] = run
    inner = {name for name, run in writer.items() if run is not None and name not in outside and not (keep and keep(name))}
    # Forward operations that read an inner tensor before their layer has written it read the layer's input, which is kept.
    given, written = set(), set()
    for run, steps in forward.items():
        for op in steps:
            given |= {(op.name, a.tensor.name) for a in op.accesses if a.read_bytes and a.tensor.name in inner and a.tensor.name not in written}
            written |= {a.tensor.name for a in op.accesses if a.write_bytes}

    def swap(op: Op, parent: Optional[str]) -> Op:
        """``op`` on the values made again. What ``parent``, its forward operation, read from the layer's input stays."""
        def one(a):
            name = a.tensor.name
            if name not in inner or a.tensor.transient:
                return a
            if (parent, name) in given and a.read_bytes and not a.write_bytes:
                return a
            return replace(a, tensor=replace(a.tensor, name=f"again.{name}"))
        split = []                                      # an update in place of the layer's input reads the kept value and writes a new one
        for a in op.accesses:
            if (parent, a.tensor.name) in given and a.read_bytes and a.write_bytes:
                split += [replace(a, write_bytes=0.0), one(replace(a, read_bytes=0.0))]
            else:
                split.append(one(a))
        return replace(op, accesses=tuple(split))

    out: List[Op] = []
    started = set()
    backward: Dict[Any, List[Op]] = defaultdict(list)
    for op in wl.ops:
        if op.phase == "train_bwd":
            backward[application(op.name)].append(op)
    for op in wl.ops:
        run = application(op.name)
        if op.phase != "train_bwd" or run is None:
            out.append(op)
            continue
        if run not in started:
            started.add(run)
            want = {a.tensor.name for b in backward[run] for a in b.accesses
                    if a.read_bytes and a.tensor.name in inner and (direction(b.name, b.phase)[1], a.tensor.name) not in given}
            replay: List[Op] = []
            for step in reversed(forward[run]):
                if any(a.write_bytes and a.tensor.name in want for a in step.accesses):
                    replay.append(step)
                    want |= {a.tensor.name for a in step.accesses if a.read_bytes and a.tensor.name in inner and (step.name, a.tensor.name) not in given}
            names = {step.name for step in replay}
            for step in reversed(replay):
                again = swap(step, step.name)
                bindings = again.vector_accesses if len(again.accesses) == len(step.accesses) else ()
                out.append(replace(again, name=step.name + AGAIN, phase="train_bwd", deps=tuple(d + AGAIN for d in step.deps if d in names),
                                   vector_accesses=bindings, vector_schedule=again.vector_schedule if bindings else None,
                                   fusion_group=f"{step.fusion_group}{AGAIN}" if step.fusion_group else None))
        out.append(swap(op, direction(op.name, op.phase)[1]))
    meta = dict(wl.meta)
    meta["recompute"] = "layers" if keep is None else "selective"
    return replace(wl, ops=out, meta=meta)


# ---------------------------------------------------------------- the optimizer over data-parallel chips

def _parameter(op: Op) -> Optional[str]:
    """The parameter an optimizer operation updates: ``opt.L3.attn.q_proj.adamw`` -> ``L3.attn.q_proj``."""
    found = re.match(r"^opt\.(.*?)\.(?:adamw|adamw_rows|muon_momentum|muon_update|normalize|ns_\w+|gram_polynomial|iterate|sgdm|lion)(?:_rows)?(?:\..*)?$", op.name)
    return found.group(1) if found else None


def shard_optimizer(wl: Workload, group: int) -> Workload:
    """Stage 1 of ZeRO over ``group`` data-parallel chips, for the chip with the most work."""
    if group < 2:
        return wl
    updates = [op for op in wl.ops if op.phase == "optimizer"]
    muon = any(op.name.endswith(".muon_update") for op in updates)
    keep: Dict[str, float] = {}
    if muon:
        # Whole parameters, largest work first, each to the chip with the least so far; the busiest chip is the one that sets the pace.
        work: Dict[str, float] = defaultdict(float)
        for op in updates:
            work[_parameter(op)] += op.flops
        loads, owns = [0.0] * group, defaultdict(set)
        for name in sorted(work, key=lambda n: -work[n]):
            chip = loads.index(min(loads))
            loads[chip] += work[name]
            owns[chip].add(name)
        keep = {name: 1.0 for name in owns[loads.index(max(loads))]}
    share = lambda a: replace(a, tensor=replace(a.tensor, bytes=a.tensor.bytes / group), read_bytes=a.read_bytes / group, write_bytes=a.write_bytes / group)
    out: List[Op] = []
    weights = 0.0
    seen = set()
    collectives = {k: v for k, v in wl.meta["collectives"].items()}
    for op in wl.ops:
        if op.phase == "train_bwd" and op.name.startswith("grad_sync.") and ".all_gather." in op.name:
            collectives.pop(op.name, None)              # the sum stops where each chip owns its share
            continue
        if op.phase != "optimizer" or op.kind == "collective":
            out.append(op)
            continue
        for a in op.accesses:
            if a.tensor.cls in ("weight", "embedding_table") and a.write_bytes and a.tensor.name not in seen:
                seen.add(a.tensor.name)
                weights += a.write_bytes
        if muon:
            if _parameter(op) in keep:
                out.append(op)
            continue
        rows = max(1, op.m // group) if op.m >= group else op.m
        cols = op.n if op.m >= group else max(1, op.n // group)
        out.append(replace(op, m=rows, n=cols, flops=op.flops / group, vector_ops={k: v / group for k, v in op.vector_ops.items()},
                           accesses=tuple(share(a) if a.tensor.cls in ("master_weight", "optimizer_state") else
                                          replace(a, read_bytes=a.read_bytes / group, write_bytes=a.write_bytes / group) for a in op.accesses),
                           vector_conversions=tuple((s, d, count / group, scaled) for s, d, count, scaled in op.vector_conversions)))
    gather = "zero.weights"
    out.append(Op(gather, "collective", "optimizer", 0.0, updates[0].compute_fmt if updates else "fp32", collective="all_gather", collective_bytes=weights))
    collectives[gather] = {"axis": "dp", "group_size": group, "payload_bytes": weights}
    names = {op.name for op in out}
    out = [replace(op, deps=tuple(d for d in op.deps if d in names)) if op.deps else op for op in out]
    return replace(wl, ops=out, meta={**wl.meta, "collectives": collectives, "zero": group})


# ---------------------------------------------------------------- formats of the optimizer's tensors

#: What each recipe stores, by class. Read on Dec 22, 2026. ``megatron`` is what the builder makes, so it changes nothing.
RECIPES: Dict[str, Dict[str, Any]] = {
    "megatron": {"source": "NVIDIA/Megatron-LM, --bf16: gradients are accumulated in FP32, FP32 main parameters and moments"},
    "precision-aware": {"gradient": "bf16", "master_weight": "remainder",
                        "source": "Megatron-LM megatron/core/optimizer/optimizer_config.py, use_precision_aware_optimizer with store_param_remainders (its default); "
                                  "TransformerEngine transformer_engine/pytorch/optimizers/fused_adam.py"},
    "precision-aware-bf16": {"gradient": "bf16", "master_weight": "remainder", "optimizer_state": "bf16",
                             "source": "the same, with exp_avg_dtype and exp_avg_sq_dtype set to bf16"},
    "adamw-8bit": {"optimizer_state": "int8", "source": "bitsandbytes/optim/optimizer.py, Optimizer2State: one byte an element, one FP32 scale each 256 (Dettmers et al., arXiv:2110.02861)"},
}
BLOCK = 256                                             # bitsandbytes: elements that share a scale


def _stored(numel: float, kind: str) -> Tuple[str, float]:
    """(format, bytes) of a tensor kept as ``kind``."""
    if kind == "int8":
        return "int8", numel + 4 * numel / BLOCK
    return "bf16", 2 * numel                            # BF16 itself, or the low 16 bits of an FP32 number whose high 16 are the BF16 weight


def store_as(wl: Workload, recipe: str) -> Workload:
    """``wl`` with gradients, master weights and moments in ``recipe``'s formats.

    Every read widens to FP32 and every write narrows, one conversion an element. For 8-bit moments that is too few: writing one searches a table of 256 values."""
    if recipe not in RECIPES:
        raise ValueError(f"train_format: {', '.join(RECIPES)} (got {recipe!r})")
    kinds = {k: v for k, v in RECIPES[recipe].items() if k != "source"}
    if not kinds:
        return wl
    if any(op.name.endswith((".muon_update", ".sgdm", ".lion")) for op in wl.ops):
        raise ValueError(f"train_format: {recipe} is defined for Adam only, as in its source")
    changed: Dict[str, Any] = {}

    def tensor(t):
        kind = kinds.get(t.cls)
        if kind is None or t.fmt != "fp32":
            return t
        if t.name not in changed:
            fmt, size = _stored(t.bytes / 4, kind)
            changed[t.name] = replace(t, fmt=fmt, bytes=size)
        return changed[t.name]

    out = []
    for op in wl.ops:
        if not any(a.tensor.cls in kinds and a.tensor.fmt == "fp32" for a in op.accesses):
            out.append(op)
            continue
        accesses, casts = [], defaultdict(float)
        rebuild = 0.0                                   # elements whose FP32 master is put together from the weight and its remainder
        for a in op.accesses:
            new = tensor(a.tensor)
            if new is a.tensor:
                accesses.append(a)
                continue
            scale = new.bytes / a.tensor.bytes
            accesses.append(replace(a, tensor=new, read_bytes=a.read_bytes * scale, write_bytes=a.write_bytes * scale))
            if op.phase == "optimizer":
                casts[new.fmt, "fp32"] += a.read_bytes / 4
                casts["fp32", new.fmt] += a.write_bytes / 4
            if a.tensor.cls == "master_weight" and kinds.get("master_weight") == "remainder":
                rebuild += a.read_bytes / 4
        bindings = op.vector_accesses
        if rebuild:                                     # the high half of the master is the weight itself: it is read as well as written
            from vlsr.ir import VectorAccess
            for i, a in enumerate(accesses):
                if a.tensor.cls in ("weight", "embedding_table") and a.write_bytes and not a.read_bytes:
                    accesses[i] = replace(a, read_bytes=a.write_bytes)
                    if bindings:
                        bindings = (*bindings, VectorAccess(i, "read", "mn"))
        casts = {k: v for k, v in casts.items() if v}
        extra = sum(casts.values())
        vops = {**op.vector_ops, "convert": op.vector_ops.get("convert", 0.0) + extra} if extra else op.vector_ops
        out.append(replace(op, accesses=tuple(accesses), vector_ops=vops, flops=op.flops + (extra if op.kind == "vector" and op.flops else 0.0), vector_accesses=bindings,
                           vector_conversions=(*op.vector_conversions, *((a, b, n, False) for (a, b), n in casts.items()))))
    return replace(wl, ops=out, meta={**wl.meta, "train_format": recipe})


# ---------------------------------------------------------------- lookup tables

def table_rows(wl: Workload, place: Optional[str] = None) -> Tuple[Workload, List[Dict[str, Any]]]:
    """``wl`` with every n-gram table's gradient and update confined to the rows the step reads, and, with ``place`` ``host``, the table, its master copy and moments off the chip.

    Rows are counted once a token and hash, so a row read twice is counted twice: an upper bound. The second value lists what crosses the host link: the FP32 weight and moments of the
    rows in, before the layer reads them, and out again after the update. The chip widens nothing: the BF16 copy is made as the rows arrive."""
    from vlsr.lookup_tables import is_table
    if place not in (None, "host"):
        raise ValueError(f"train_table: rows, or rows in host memory (got {place!r})")
    touched: Dict[str, Tuple[float, float]] = {}
    for op in wl.ops:
        for a in op.accesses:
            if op.phase == "train_fwd" and op.kind == "gather" and is_table(a.tensor.name) and a.read_bytes:
                touched[a.tensor.name] = (touched.get(a.tensor.name, (0.0,))[0] + op.gather_rows, op.gather_row_bytes / format_bytes(1.0, a.tensor.fmt))
    if not touched:
        raise ValueError("train_table: this model has no n-gram lookup table")
    out, moved = [], []
    for op in wl.ops:
        name = next((n for n in touched for a in op.accesses if a.tensor.name == n or a.tensor.name.startswith(n + ".")), None)
        if name is None:
            out.append(op)
            continue
        if op.name.endswith(".grad_zero"):
            continue                                    # there is no dense gradient to clear
        rows, width = touched[name]
        numel = rows * width

        def small(a, name=name, numel=numel):
            t = a.tensor
            if t.name != name and not t.name.startswith(name + "."):
                return a
            size = format_bytes(numel, t.fmt)
            if t.cls == "gradient":
                return replace(a, tensor=replace(t, bytes=size), read_bytes=min(a.read_bytes, size), write_bytes=min(a.write_bytes, size))
            if place == "host":                         # a buffer of the step's rows, which lives on the chip as an activation does
                t = replace(t, name=t.name.replace(".table", ".rows"), cls="activation", bytes=size)
            return replace(a, tensor=t, read_bytes=min(a.read_bytes, size), write_bytes=min(a.write_bytes, size))
        accesses = tuple(map(small, op.accesses))
        if op.phase != "optimizer":
            out.append(replace(op, accesses=accesses))
            continue
        full = next(a.tensor.bytes / format_bytes(1.0, a.tensor.fmt) for a in op.accesses if a.tensor.name == name)
        share = numel / full
        out.append(replace(op, name=op.name + "_rows", m=max(1, round(rows)), n=round(width), flops=op.flops * share, accesses=accesses,
                           vector_ops={k: v * share for k, v in op.vector_ops.items()},
                           vector_conversions=tuple((s, d, n * share, scaled) for s, d, n, scaled in op.vector_conversions)))
        state = [a.tensor for a in op.accesses if a.tensor.cls in ("master_weight", "optimizer_state")]
        each = sum(format_bytes(1.0, t.fmt) for t in state) * width
        moved.append({"table": name, "rows": rows, "row_bytes": each, "bytes": rows * each, "off_chip_bytes": sum(t.bytes for t in state)})
    names = {op.name for op in out}
    out = [replace(op, deps=tuple(d for d in op.deps if d in names)) if op.deps else op for op in out]
    return replace(wl, ops=out, meta={**wl.meta, "train_table": "rows" if place is None else "host"}), moved if place else []

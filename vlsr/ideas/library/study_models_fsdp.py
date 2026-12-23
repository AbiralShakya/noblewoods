"""What a GPU holds when FSDP trains a model, as three edits of a one-GPU training step: docs/studies/models.md, question 1.

    from vlsr.ideas.library.study_models_fsdp import fsdp, selective, eager_loss, halves, OP_POLICY
    step = fsdp(selective(eager_loss(halves(step, "mlp_up")), OP_POLICY), 8)
    vlsr.training_step.held(step.ops)                 # bytes by class, activations at their peak

``fsdp``       ZeRO stage 3 (arXiv:1910.02054; PyTorch FSDP2, ``torch.distributed.fsdp.fully_shard``). Every unit (a layer, and the root: embeddings, final norm,
               output) keeps an ``1/g`` shard of its FP32 parameters, gradients and moments. Before a unit runs, an all-gather makes its parameters whole, in the
               format the products use; after its last use in a pass they are freed. Gradients are reduce-scattered after a unit's backward pass. The root and the
               last layer stay whole from the forward pass to the end of the backward pass, as FSDP2 does for the root and TorchTitan asks for the last layer.
               ``prefetch`` units ahead are gathered while the current one runs.
``selective``  ``vlsr.training_step.recompute_layers`` with a set of inner activations kept: selective activation checkpointing.
``eager_loss`` the loss as PyTorch computes it from bf16 logits without a fused kernel: ``cross_entropy(logits.float(), labels)``, which keeps the FP32 log-softmax.
``halves``     a packed tensor (``mlp_up``, gate beside up) as two tensors, so that a policy can keep one of them.

Each moves bytes and does not create or lose any (tests/test_study_models.py counts them). Times come from the engine as for any other step."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from vlsr.ir import Access, Op, Tensor, Workload, format_bytes

#: TorchTitan's ``selective_ac_option = "op"`` at commit 9dec370 (torchtitan/parallelisms/parallelize_llama.py, ``_save_list`` and ``_custom_policy``):
#: the outputs of every second matrix product of a layer are saved, counting from the first (wq, wv, w1, w2 of wq wk wv wo w1 w3 w2), and those of
#: scaled-dot-product attention. Named as the engine names the tensors those products write.
PRECISION = {"weights": "bf16", "activations": "bf16", "kv_cache": "bf16", "compute": "bf16"}      # Llama 3.1 8B's checkpoint and TorchTitan's mixed precision, stated

OP_POLICY = (r"\.attn_q$", r"\.attn_v$", r"\.mlp_up\.gate$", r"\.mlp_out$", r"\.attn_out$")


def _layer(name: str) -> Optional[int]:
    found = re.match(r"^(?:opt\.|grad\.|again\.|partial\.)?L(\d+)\.", name)
    return int(found.group(1)) if found else None


# ---------------------------------------------------------------- a packed tensor as two

def halves(step: Workload, leaf: str = "mlp_up", names: Tuple[str, str] = ("gate", "up")) -> Workload:
    """Every layer's ``leaf`` tensor as two of half its bytes. An access to it becomes two accesses of half its bytes each: the first in its place, the second last,
    so that operations which bind their accesses by position (a gated pair read as one operand) still find the first where it was."""
    pattern = re.compile(rf"^(grad\.)?L\d+\.{re.escape(leaf)}$")
    hits = 0

    def split(op: Op) -> Op:
        nonlocal hits
        first, extra = [], []
        for a in op.accesses:
            if not pattern.match(a.tensor.name):
                first.append(a)
                continue
            hits += 1
            parts = [replace(a, tensor=replace(a.tensor, name=f"{a.tensor.name}.{n}", bytes=a.tensor.bytes / 2), read_bytes=a.read_bytes / 2, write_bytes=a.write_bytes / 2,
                             operand_bytes=None if a.operand_bytes is None else a.operand_bytes / 2) for n in names]
            first.append(parts[0])
            extra.append(parts[1])
        return op if not extra else replace(op, accesses=(*first, *extra))
    out = replace(step, ops=[split(op) for op in step.ops])
    if not hits:
        raise ValueError(f"halves: no layer has a tensor {leaf!r}")
    return out


def out_of_place(step: Workload, leaf: str = "rope", suffix: str = "rope") -> Workload:
    """The forward operation ``leaf`` of every layer writes new tensors instead of rewriting what it reads, as ``apply_rotary_emb`` does in PyTorch.
    Later readers of the rewritten value read the new tensor. Bytes and FLOPs are unchanged; the old value now ends at ``leaf``, the new one begins there."""
    renamed: Dict[str, str] = {}
    out: List[Op] = []
    hits = 0
    for op in step.ops:
        if op.phase == "train_fwd" and re.fullmatch(rf"L\d+\.{re.escape(leaf)}", op.name):
            hits += 1
            both = {a.tensor.name for a in op.accesses if a.read_bytes} & {a.tensor.name for a in op.accesses if a.write_bytes}
            if not both:
                raise ValueError(f"out_of_place: {op.name} rewrites nothing in place")
            accesses = []
            for a in op.accesses:
                if a.tensor.name in both and a.write_bytes:
                    renamed[a.tensor.name] = f"{a.tensor.name}.{suffix}"
                    a = replace(a, tensor=replace(a.tensor, name=renamed[a.tensor.name]))
                accesses.append(a)
            out.append(replace(op, accesses=tuple(accesses)))
            continue
        if renamed and any(a.tensor.name in renamed for a in op.accesses):
            op = replace(op, accesses=tuple(replace(a, tensor=replace(a.tensor, name=renamed[a.tensor.name])) if a.tensor.name in renamed else a for a in op.accesses))
        out.append(op)
    if not hits:
        raise ValueError(f"out_of_place: no layer has a forward operation {leaf!r}")
    return replace(step, ops=out)


# ---------------------------------------------------------------- selective recomputation

def selective(step: Workload, keep: Sequence[str] = OP_POLICY) -> Workload:
    """Every layer run again before its backward pass, except what writes the tensors that match one of ``keep`` (regular expressions), which are saved."""
    from vlsr.training_step import recompute_layers
    if step.phase != "train":
        raise ValueError(f"selective: a whole training step (phase train), not {step.phase}")
    patterns = [re.compile(k) for k in keep]
    names = {a.tensor.name for op in step.ops for a in op.accesses if op.phase == "train_fwd" and a.write_bytes and a.tensor.cls == "activation"}
    for p in patterns:
        if not any(p.search(n) for n in names):
            raise ValueError(f"selective: no activation written in the forward pass matches {p.pattern!r}")
    return recompute_layers(step, keep=lambda name: any(p.search(name) for p in patterns))


# ---------------------------------------------------------------- the loss as eager PyTorch computes it

def eager_loss(step: Workload) -> Workload:
    """The output layer writes bf16 logits; a cast makes an FP32 copy; log-softmax writes FP32 log-probabilities, kept for the backward pass; the backward pass
    makes a dense FP32 gradient of them, then of the FP32 logits, then casts it to bf16 for the output layer's products.

    In place of the engine's one fused loss, whose FP32 logits are read again by the backward pass. FLOPs of the loss are unchanged; the casts are new work."""
    ops = {op.name: op for op in step.ops}
    for need in ("lm_head", "cross_entropy", "cross_entropy.bwd"):
        if need not in ops:
            raise ValueError(f"eager_loss: needs the operation {need!r} of a training step")
    head, ce, back = ops["lm_head"], ops["cross_entropy"], ops["cross_entropy.bwd"]
    logits = next(a.tensor for a in head.accesses if a.tensor.name == "logits")
    if logits.fmt != "fp32":
        raise ValueError(f"eager_loss: the step's logits are {logits.fmt}, expected the fused loss's fp32")
    n = logits.bytes / 4
    bf16 = Tensor("logits.bf16", "activation", format_bytes(n, "bf16"), "bf16", shared_across_batch=False)
    copy = replace(logits, name="logits.float")
    lsm = Tensor("log_softmax", "activation", logits.bytes, "fp32", shared_across_batch=False)
    g_lsm, g_logits = Tensor("grad.log_softmax", "activation", logits.bytes, "fp32", shared_across_batch=False), next(a.tensor for a in back.accesses if a.tensor.name == "grad.logits")
    small = [a for a in ce.accesses if a.tensor.name != "logits"]
    out: List[Op] = []
    for op in step.ops:
        if op.name == "lm_head":
            out.append(replace(op, accesses=tuple(replace(a, tensor=bf16, write_bytes=bf16.bytes) if a.tensor.name == "logits" else a for a in op.accesses)))
            out.append(Op("logits.float", "vector", "train_fwd", n, "fp32", (Access(bf16, read_bytes=bf16.bytes), Access(copy, write_bytes=copy.bytes)), m=int(n), n=1,
                          vector_ops={"convert": n}, vector_conversions=(("bf16", "fp32", n, False),), deps=("lm_head",)))
        elif op.name == "cross_entropy":
            # log-softmax then the negative log-likelihood: the same FLOPs as the fused kernel, with its result written out and kept
            out.append(replace(op, accesses=(Access(copy, read_bytes=copy.bytes), Access(lsm, write_bytes=lsm.bytes), *small), deps=("logits.float",), fusion_group=None,
                               fusion_kind=None, stack_kind=None, vector_implementation={}))
        elif op.name == "cross_entropy.bwd":
            rest = [a for a in op.accesses if a.tensor.name not in ("logits", "grad.logits", "logsumexp")]
            out.append(Op("nll.bwd", "vector", "train_bwd", n, "fp32", (*rest, Access(g_lsm, write_bytes=g_lsm.bytes)), m=int(n), n=1, vector_ops={"mul": n}, deps=op.deps))
            out.append(replace(op, accesses=(Access(g_lsm, read_bytes=g_lsm.bytes), Access(lsm, read_bytes=lsm.bytes), Access(g_logits, write_bytes=g_logits.bytes)),
                               deps=("nll.bwd",), fusion_group=None, fusion_kind=None, stack_kind=None))
        else:
            out.append(op)
    return replace(step, ops=out, meta={**step.meta, "loss": "eager"})


# ---------------------------------------------------------------- ZeRO stage 3

PARAMETERS = ("weight", "embedding_table")
STATE = ("master_weight", "optimizer_state", "gradient")


def _unit(op: Op) -> str:
    """The FSDP unit an operation belongs to: its layer, or the root."""
    n = _layer(op.name)
    return "root" if n is None else f"L{n}"


def fsdp(step: Workload, chips: int, *, prefetch: int = 1, whole: Iterable[str] = ("root", "last"), reduce: str = "fp32") -> Workload:
    """The busiest of ``chips`` data-parallel GPUs when parameters, gradients and optimizer state are sharded over all of them.

    ``whole``: units that are not freed between the forward and the backward pass ("root", and "last" for the last layer). ``reduce``: the format gradients are summed in."""
    if step.phase != "train":
        raise ValueError(f"fsdp: a whole training step (phase train), not {step.phase}")
    if type(chips) is not int or chips < 2:
        raise ValueError(f"fsdp: two or more chips (got {chips!r})")
    if any(op.kind == "collective" for op in step.ops):
        raise ValueError("fsdp: the step already has collectives; give it the one-GPU step")
    if any(op.name.endswith(".muon_update") for op in step.ops):
        raise ValueError("fsdp: Muon needs whole matrices on one GPU; sharding each tensor over the GPUs, as FSDP does, does not describe it")
    g = chips
    passes = {"train_fwd": [], "train_bwd": []}
    for op in step.ops:
        if op.phase in passes and (not passes[op.phase] or passes[op.phase][-1] != _unit(op)):
            if _unit(op) not in passes[op.phase]:
                passes[op.phase].append(_unit(op))
    layers = [u for u in passes["train_fwd"] if u != "root"]
    keep_whole = {"root"} if "root" in whole else set()
    if "last" in whole and layers:
        keep_whole.add(layers[-1])
    params: Dict[str, Dict[str, Tensor]] = defaultdict(dict)        # unit -> parameter name -> its tensor
    for op in step.ops:
        if op.phase in passes:
            for a in op.accesses:
                if a.tensor.cls in PARAMETERS:
                    params[_unit(op)][a.tensor.name] = a.tensor
    masters = {a.tensor.name[:-len(".master")]: a.tensor for op in step.ops if op.phase == "optimizer" for a in op.accesses if a.tensor.cls == "master_weight"}
    if missing := [n for u in params for n in params[u] if n not in masters]:
        raise ValueError(f"fsdp: parameter {missing[0]!r} has no FP32 master in the optimizer step; FSDP keeps the FP32 shard as the parameter")
    owner = {name: unit for unit, names in params.items() for name in names}
    shard = lambda t: replace(t, bytes=t.bytes / g)
    gathered = {(u, p): {n: Tensor(f"fsdp.{u}.{'fwd' if p == 'train_fwd' or u in keep_whole else 'bwd'}.{n}", "activation", t.bytes, t.fmt, shared_across_batch=False)
                         for n, t in params[u].items()} for u in params for p in passes}
    grads: Dict[str, Tensor] = {}                                   # parameter -> its unsharded gradient, alive until the reduce-scatter
    sharded: Dict[str, Tensor] = {}

    def gather_op(u: str, p: str) -> Op:
        bufs = gathered[u, p]
        size = sum(t.bytes for t in bufs.values())
        reads = [Access(shard(masters[n]), read_bytes=masters[n].bytes / g) for n in bufs]
        return Op(f"fsdp.{u}.{'fwd' if p == 'train_fwd' else 'bwd'}.all_gather", "collective", p, 0.0, next(iter(bufs.values())).fmt,
                  (*reads, *(Access(t, write_bytes=t.bytes) for t in bufs.values())), collective="all_gather", collective_bytes=size)

    def scatter_op(u: str) -> Op:
        mine = {n: t for n, t in grads.items() if owner[n] == u}
        size = sum(format_bytes(t.bytes / format_bytes(1.0, t.fmt), reduce) for t in mine.values())
        return Op(f"fsdp.{u}.reduce_scatter", "collective", "train_bwd", 0.0, reduce,
                  (*(Access(t, read_bytes=t.bytes) for t in mine.values()), *(Access(sharded[n], write_bytes=sharded[n].bytes) for n in mine)),
                  collective="reduce_scatter", collective_bytes=size)

    # where each gather goes: before the first operation of the unit ``prefetch`` places earlier in its pass
    starts = {}
    for p, order in passes.items():
        for i, u in enumerate(order):
            if u in params and not (p == "train_bwd" and u in keep_whole):
                starts.setdefault((p, order[max(0, i - prefetch)]), []).append(u)
    last_bwd = {}
    for i, op in enumerate(step.ops):
        if op.phase == "train_bwd":
            last_bwd[_unit(op)] = i
    out: List[Op] = []
    seen = set()
    info = dict(step.meta.get("collectives") or {})
    for i, op in enumerate(step.ops):
        u = _unit(op)
        if op.phase in passes and (op.phase, u) not in seen:
            seen.add((op.phase, u))
            for unit in starts.get((op.phase, u), ()):
                out.append(gather_op(unit, op.phase))
                info[out[-1].name] = {"axis": "dp", "group_size": g, "payload_bytes": out[-1].collective_bytes}
        if op.phase in passes:
            accesses = []
            for a in op.accesses:
                t = a.tensor
                if t.cls in PARAMETERS:
                    accesses.append(replace(a, tensor=gathered[owner[t.name], op.phase][t.name]))
                elif t.cls == "gradient":
                    name = t.name[:-len(".grad")]
                    if name not in owner:
                        raise ValueError(f"fsdp: gradient {t.name!r} of no parameter the passes read")
                    grads.setdefault(name, replace(t, name=f"fsdp.{owner[name]}.grad.{name}", cls="activation", shared_across_batch=False))
                    sharded.setdefault(name, shard(t))
                    accesses.append(replace(a, tensor=grads[name]))
                else:
                    accesses.append(a)
            out.append(replace(op, accesses=tuple(accesses)))
            if op.phase == "train_bwd" and last_bwd.get(u) == i:
                out.append(scatter_op(u))
                info[out[-1].name] = {"axis": "dp", "group_size": g, "payload_bytes": out[-1].collective_bytes}
            continue
        if op.phase == "optimizer":
            rows = max(1, op.m // g) if op.m >= g else op.m
            cols = op.n if op.m >= g else max(1, op.n // g)
            accesses = []
            for a in op.accesses:
                t = a.tensor
                if t.cls in PARAMETERS:
                    continue                            # the bf16 copy is made by the next all-gather, from the FP32 shard
                if t.cls in STATE:
                    t = sharded[t.name[:-len(".grad")]] if t.cls == "gradient" else shard(t)
                accesses.append(replace(a, tensor=t, read_bytes=a.read_bytes / g, write_bytes=a.write_bytes / g))
            out.append(replace(op, m=rows, n=cols, flops=op.flops / g, accesses=tuple(accesses), vector_ops={k: v / g for k, v in op.vector_ops.items()},
                               vector_accesses=(), vector_conversions=tuple((s, d, c / g, x) for s, d, c, x in op.vector_conversions if d != "bf16")))
            continue
        out.append(op)
    names = {op.name for op in out}
    out = [replace(op, deps=tuple(d for d in op.deps if d in names)) if op.deps else op for op in out]
    meta = {**step.meta, "collectives": info, "chips": g, "fsdp": g}
    return replace(step, ops=out, meta=meta)


def peak(step: Workload) -> Dict[str, float]:
    """``vlsr.training_step.held`` with the total: bytes by class, activations (gathered parameters and unsharded gradients among them) at their peak."""
    from vlsr.training_step import held, peak_activations
    out = held(step.ops)
    out["total"] = sum(out.values())
    out["at"] = peak_activations(step.ops)["at"]
    return out


# ---------------------------------------------------------------- question 1

def torchtitan(gpus: int):
    """TorchTitan's Llama 3.1 8B run at commit 9dec370 (arXiv:2410.06511, Tables 1 and 2) as an edit of the one-GPU step: FSDP over ``gpus``, the ``op`` policy,
    the eager loss. 16 nodes of 8 on 400 Gb/s cards (50 GB/s) above 8 GPUs; 20 us a message is a guess."""
    from vlsr.ideas import Idea
    from vlsr.ideas.parallel import networked
    nodes = max(1, gpus // 8)
    return Idea(f"FSDP over {gpus}, selective policy op, eager loss", step=lambda s: fsdp(selective(eager_loss(out_of_place(halves(s, "mlp_up"))), OP_POLICY), gpus),
                chip=None if nodes == 1 else (lambda c: networked(c, nodes, 50e9, 20.0)), source="arXiv:2410.06511; github.com/pytorch/torchtitan at 9dec370")


def _time(gpus: int):
    from vlsr.ideas import compare
    from vlsr.roofline import _enlarged_memory
    with _enlarged_memory():                      # the one-GPU step before the edit holds 219 GiB
        found = compare(torchtitan(gpus), "llama3_1_8b", "nvidia_h100_sxm", phase="train", batch=2, context=8192, optimizer="adamw", precision=PRECISION)
    return gpus, found.after.report["summary"]["tokens_per_s"]


if __name__ == "__main__":
    import sys
    from vlsr import bundled
    from vlsr.ir import Parallelism, Precision, Scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config
    one = build_workload(load_config(bundled.model("llama3_1_8b")), Scenario("train", 2, 8192, Precision(**PRECISION), Parallelism(), optimizer="adamw"), BuildOptions())
    for gpus in (8, 128):
        p = peak(torchtitan(gpus).step(one))
        print(f"{gpus:4d} GPUs: {p['total'] / 2**30:6.2f} GiB at {p['at']}  (" + ", ".join(f"{k} {v / 2**30:.2f}" for k, v in p.items() if k not in ("total", "at")) + ")")
    if "--time" in sys.argv:                      # about 25 s a point
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(2) as pool:
            for gpus, rate in pool.map(_time, (8, 128)):
                print(f"{gpus:4d} GPUs: {rate:,.0f} tokens/s a GPU, nvidia_h100_sxm, collectives in series with the passes")

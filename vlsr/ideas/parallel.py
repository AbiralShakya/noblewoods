"""One step on many chips: ``split`` returns the step of the busiest rank, ``communicate`` adds one transfer. The engine prices both like any other step.

    from vlsr.ideas import Idea, compare
    from vlsr.ideas.parallel import split
    from vlsr.ideas.library.parallel_context import ring

    tensor = Idea("4 chips, tensor", step=lambda s: split(s, tensor=4))
    context = Idea("4 chips, ring", step=lambda s: split(s, context=4, how=ring))
    compare(context, "qwen3_0p6b", "examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml", phase="train_fwd", context=32768)

Tensor, expert and pipeline splits are the model builder's own graph of one rank. A context split takes that graph at S / P tokens and gives every attention layer the queries, keys and
visible pairs that a ``Schedule`` (vlsr/ideas/schedule.py) assigns to the busiest rank; what the schedule sends becomes collectives. ``split`` rebuilds the step, so it comes before other edits."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from vlsr.ideas.schedule import SUMS, Attend, Attention, Cluster, Phase, Schedule, Wire, _count, _touch, _within
from vlsr.ir import FORMAT_BITS, Access, CallShape, Op, Parallelism, Precision, Scenario, SoftmaxReduction, Tensor, Workload

KEYS = re.compile(r"(attn_[kv]|\.kv)$")                     # the builder's names for what grows with the keys an attention call reads
SCORES = re.compile(r"attn_(scores|probs)|\.qk\.bwd_d\d\.operand\.0$")      # and with queries times keys; the last is the scores' gradient, cast for the backward product
GRADS = ("dq", "dkv", "dout")
BESIDE = {"comm_overlap": True, "network_shares_memory": True}      # transfers run beside kernels that do not read what they bring, and share the memory port with them


# ---------------------------------------------------------------- one transfer

def communicate(step: Workload, after: str, kind: str, size: float, chips: int, *, sends: Sequence[str] = (), into: Optional[str] = None, name: Optional[str] = None, beside: bool = False) -> Workload:
    """A collective after every operation whose name matches ``after`` (a regular expression for the whole name), over ``chips`` chips and the links the machine has.

    ``size``: bytes of one chip's buffer as nccl-tests counts it: the buffer of an all_reduce, the output of an all_gather, the input of a reduce_scatter, the send buffer of an all_to_all,
    the message of a p2p. ``sends``: tensors it reads, already in the step. ``into``: the tensor it writes, which later operations wait for: one of the step's, or a new one of ``size`` bytes.
    With neither it works in place on what the operation before wrote. ``beside``: operations that do not read ``into`` go on meanwhile."""
    if kind not in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "p2p"):
        raise ValueError(f"communicate: all_reduce, all_gather, reduce_scatter, all_to_all or p2p, not {kind!r}")
    if not size > 0 or type(chips) is not int or chips < 2:
        raise ValueError(f"communicate: a positive buffer over at least 2 chips (got {size} bytes, {chips} chips)")
    have, ops, info, hits = step.tensors(), [], dict(step.meta.get("collectives") or {}), 0
    if missing := [t for t in sends if t not in have]:
        raise ValueError(f"communicate: no tensor {missing[0]!r} in the step")
    if beside and into is None:
        raise ValueError("communicate: beside needs into, or nothing would wait for the data")
    for op in step.ops:
        ops.append(op)
        if re.fullmatch(after, op.name):
            hits += 1
            fmt = next((have[t].fmt for t in sends), op.compute_fmt)
            moved = _one_way(kind, size, chips)
            accesses = [Access(have[t], read_bytes=moved * have[t].bytes / sum(have[s].bytes for s in sends)) for t in sends]
            if into is not None:
                accesses.append(Access(have.get(into) or Tensor(into, "activation", size, fmt, shared_across_batch=False), write_bytes=moved))
            ops.append(_wire(f"{op.name}.{name or kind}", kind, size, op.phase, op.compute_fmt, op.layer, accesses))
            info[ops[-1].name] = {"axis": "idea", "group_size": chips, "payload_bytes": float(size)}
    if not hits:
        raise ValueError(f"communicate: no operation matches {after!r}")
    meta = {**step.meta, "collectives": info, "chips": max(chips, int(step.meta.get("chips", 1)))}
    return replace(step, ops=ops, meta={**meta, **BESIDE} if beside else meta)


def _one_way(kind: str, size: float, chips: int) -> float:
    """Bytes a chip sends: all of a message, twice (P - 1)/P of a reduced buffer, (P - 1)/P of the others."""
    return size if kind == "p2p" else size * (chips - 1) / chips * (2 if kind == "all_reduce" else 1)


def _wire(name, kind, size, phase, fmt, layer, accesses, deps=()) -> Op:
    return Op(name, "collective", phase, 0.0, fmt, tuple(a for a in accesses if a.read_bytes or a.write_bytes), collective=kind, collective_bytes=float(size), layer=layer, deps=tuple(deps))


def networked(spec: Dict[str, Any], nodes: int, nic_bytes_per_s: float, start_us: float, *, per_node: Optional[int] = None, pj_per_bit: Optional[float] = None) -> Dict[str, Any]:
    """A chip file with ``nodes`` of its boards joined by one network card a chip: an edit for ``Idea(chip=...)``. The board's own links stay as they are.

    ``start_us``: a message's time before its first byte, card to card. ``pj_per_bit``: energy of a bit over the whole way, or None, and then the step reports no energy."""
    from vlsr.fabric_collectives import register
    from vlsr.run import load_hw
    if type(nodes) is not int or nodes < 1 or not nic_bytes_per_s > 0 or not start_us >= 0:
        raise ValueError(f"networked: a whole number of nodes, a positive rate and a start time (got {nodes}, {nic_bytes_per_s}, {start_us})")
    register()                                              # the engine's two-level collectives, otherwise loaded by fabric designs only
    hardware = dict(spec["hardware"] if "hardware" in spec else spec)
    board = load_hw(hardware).system
    ic, size = board.interconnect, per_node or board.chips
    if ic.collective_terms or ic.topology is None:
        raise ValueError("networked: needs a board whose links state a topology, a rate and a latency; measured terms of one board do not carry over to several")
    within = {"topology": ic.topology, "link_bandwidth_bytes_per_s": ic.link_bandwidth_bytes_per_s, "links_per_chip": ic.links_per_chip, "latency_us": ic.latency_us, "energy_pj_per_bit": ic.energy_pj_per_bit}
    hardware["system"] = {"chips": nodes * size, "source": "vlsr.ideas.parallel.networked", "collective_hierarchy": {"ranks_per_package": size, "within": within},
                          "interconnect": {"topology": "switch", "link_bandwidth": f"{nic_bytes_per_s / 1e9:g}GB/s", "links_per_chip": 1, "latency_us": start_us / 2,
                                           "energy_pj_per_bit": None if pj_per_bit is None else pj_per_bit / 2, "source": "vlsr.ideas.parallel.networked"}}
    hardware["meta"] = {**(hardware.get("meta") or {}), "backends": {**((hardware.get("meta") or {}).get("backends") or {}), "collective": "fabric_hierarchy"}}
    return {**spec, "hardware": hardware} if "hardware" in spec else hardware


# ---------------------------------------------------------------- the split

def split(step: Workload, *, tensor: int = 1, expert: int = 1, pipeline: int = 1, stage: Optional[int] = None, context: int = 1, how: Optional[Callable[[Attention, Cluster], Schedule]] = None,
          machine: Optional[Cluster] = None, rank: Optional[int] = None, keep: bool = True) -> Workload:
    """The same step on ``tensor * pipeline * context`` chips, or on ``expert`` chips if that is more: what the busiest rank computes, holds, sends and receives.

    ``tensor``    heads and widths over that many chips. ``expert``: experts dealt over that many of the chips; past ``tensor`` each chip also takes a share of the sequences.
    ``pipeline``  layers in stages. The step is one microbatch through the stage with the most FLOPs, or ``stage``: the time between two results, not the latency of one.
    ``context``   one sequence over that many ranks. ``how``: the schedule, a function of (attention, cluster), such as those of ``library/parallel_context.py`` or your own.
    ``machine``   how the ranks are wired, for schedules that cross nodes. Its rates only decide which wire of a phase is the busiest; time and energy come from the chip file.
    ``rank``      a context rank to look at instead of the busiest. ``keep``: a training step's backward pass reuses the keys the forward pass fetched, and holds them till then."""
    for name, n in (("tensor", tensor), ("expert", expert), ("pipeline", pipeline), ("context", context)):
        if type(n) is not int or n < 1:
            raise ValueError(f"split: {name} is a whole number of chips, 1 or more (got {n!r})")
    if context == 1 and (how is not None or machine is not None or rank is not None):
        raise ValueError("split: how, machine and rank describe a context split; give context")
    cfg, scenario, options = _origin(step)
    from workloads.builders import build_workload
    if tensor == expert == pipeline == context == 1:
        return step
    shares = max(1, expert // tensor)                       # sequences go over the chips an expert group has beyond a tensor group
    if expert > 1 and (max(expert, tensor) % min(expert, tensor)):
        raise ValueError(f"split: expert={expert} and tensor={tensor}: one must divide the other")
    if scenario.batch % shares:
        raise ValueError(f"split: {scenario.batch} sequences do not divide over the {shares} tensor groups that share the experts; raise the batch")
    mesh = Parallelism(tp=tensor, pp=pipeline, ep=expert, dp=shares)
    if context == 1:
        built = build_workload(cfg, replace(scenario, parallelism=mesh), options, pp_stage=stage)
        if pipeline > 1:                                    # one stage's own step: the engine prices it as a chip among others, with the send to the next stage
            count = math.prod((tensor, pipeline, shares))
            mesh_meta = {**built.meta["parallelism"], "pp": 1, "dp": count // tensor}
            built = replace(built, meta={**built.meta, "parallelism": mesh_meta, "scenario": {**built.meta["scenario"], "parallelism": mesh_meta}, "pipeline_of": pipeline})
        return _kept_meta(step, built)
    if how is None:
        raise ValueError("split: context needs how, a function (attention, cluster) -> Schedule; see vlsr/ideas/library/parallel_context.py")
    if pipeline > 1 or scenario.phase in ("decode", "optimizer") or scenario.call is not None:
        raise ValueError("split: context covers a whole prompt or a training step without a pipeline")
    if scenario.seq_len % context:
        raise ValueError(f"split: {scenario.seq_len} tokens do not divide over {context} ranks")
    _only_attention(cfg)
    machine = machine or Cluster(1, context, link=Wire(1e9))
    if machine.chips != context:
        raise ValueError(f"split: the machine wires {machine.chips} chips and context asks for {context}")
    n = scenario.seq_len // context
    # A context rank does a data-parallel rank's work on n tokens, gradients to sum included, except in attention.
    local = replace(scenario, batch=scenario.batch * context, seq_len=n, parallelism=replace(mesh, dp=shares * context))
    whole = build_workload(cfg, replace(scenario, parallelism=mesh), options)
    mixers = {layer.index: layer.mixer for layer in cfg.layers}
    plans: Dict[Any, Tuple[Schedule, Schedule, int]] = {}

    def plan(mixer):
        if mixer not in plans:
            window = mixer.window - 1 if mixer.kind == "sliding" and mixer.window and mixer.window < scenario.seq_len else None      # the builder's window counts the query's own key
            heads, kv = mixer.n_heads // tensor, max(1, mixer.n_kv_heads // tensor)
            layer = Attention(scenario.seq_len, heads, kv, mixer.head_dim, window, FORMAT_BITS[_fmt(whole, "activations")] / 8, scenario.batch // shares)
            forward = how(layer, machine)
            if not isinstance(forward, Schedule):
                raise TypeError("split: how returns a Schedule")
            if sorted(map(_count, forward.owners)) != [n] * context:
                raise ValueError(f"{forward.name}: every rank owns {n} tokens, since the rest of the step is split evenly")
            forward.check()
            back = forward.backward(keep)
            if scenario.phase in ("train", "train_bwd"):
                back.check()
            loads = [_rank_load(forward, r) for r in range(context)]
            plans[mixer] = forward, back, max(range(context), key=lambda r: (loads[r], r)) if rank is None else range(context)[rank]
        return plans[mixer]

    chosen = {plan(m)[2] for m in mixers.values()}
    last = any(_within(range(scenario.seq_len - 1, scenario.seq_len), plan(m)[0].owners[r]) for m in mixers.values() for r in chosen)
    if scenario.phase == "prefill" and not last:
        local = replace(local, call=CallShape(0, n, False))         # only the rank that owns the last token picks the next one
    built = build_workload(cfg, local, options)
    return _kept_meta(step, _with_context(built, whole, mixers, plan, machine, n, keep))


# ---------------------------------------------------------------- the step it came from

def _origin(step: Workload):
    """The config, scenario and options that built the step, and proof that they do."""
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config
    meta = step.meta
    source = (meta.get("provenance") or {}).get("source")
    if not source or "scenario" not in meta or "build_options" not in meta:
        raise ValueError("split: needs a step built from a model config, not an operation table")
    said, options = meta["scenario"], dict(meta["build_options"])
    if options.get("expert_probs") or options.get("expert_routing"):
        raise ValueError("split: measured expert routing is not carried in the step; split the uniform one")
    if any(v != 1 for v in said["parallelism"].values()):
        raise ValueError(f"split: the step is already split ({said['parallelism']})")
    precision = Precision(**{k: v["value"] for k, v in meta["precision"].items() if v["source"] == "scenario" and k in Precision.__dataclass_fields__})
    call = meta.get("call")
    scenario = Scenario(said["phase"], said["batch"], said["seq_len"], precision, optimizer=said["optimizer"],
                        call=CallShape(call["cached_prefix"], call["query_tokens"], call["emit_logits"]) if call else None)
    cfg, options = load_config(source), BuildOptions(**options)
    if [_plain(op) for op in build_workload(cfg, scenario, options).ops] != [_plain(op) for op in step.ops]:
        raise ValueError("split: rebuilds the step from its config, and this step is not what the config gives: put split before other edits")
    return cfg, scenario, options


def _plain(op: Op) -> tuple:
    return op.name, op.kind, op.flops, op.accesses, op.m, op.n, op.k, op.count, op.fusion_group


def _kept_meta(step: Workload, built: Workload) -> Workload:
    return replace(built, meta={**{k: v for k, v in step.meta.items() if k not in built.meta and k != "call"}, **built.meta})


def _fmt(step: Workload, role: str) -> str:
    return step.meta["precision"][role]["value"]


def _only_attention(cfg) -> None:
    from workloads.hf import AttentionSpec
    for layer in cfg.layers:
        m = layer.mixer
        plain = isinstance(m, AttentionSpec) and m.kind in ("full", "sliding") and not (m.indexer or m.kv_short_conv or m.sinks or m.rel_bias_dim)
        if not plain or layer.beside is not None or layer.residual_convs or layer.ngram or cfg.attn_residual is not None:
            raise ValueError(f"split: layer {layer.index} passes state between tokens in a way a context split does not describe ({type(m).__name__}{'' if plain else ', ' + str(getattr(m, 'kind', ''))})")


# ---------------------------------------------------------------- attention as the schedule has it

def _rank_load(plan: Schedule, r: int) -> float:
    return sum(plan.layer.flops(plan.layer.pairs(w.queries, w.keys), None if w.heads is None else len(w.heads)) for p in plan.phases for w in p.work if w.rank == r)


class _Resize:
    """An attention operation of the builder, for other numbers of queries, keys and visible pairs.

    Its work is ``a x pairs + b x rows``: both are solved from two graphs the builder made, of the whole sequence and of one shard. Its bytes go with the queries, the keys, or their product."""

    def __init__(self, layer: Attention, n: int):
        self.layer, self.S, self.n = layer, layer.tokens, n
        self.h, self.kv, self.B = layer.heads, layer.kv_heads, layer.batch
        self.pairs = {s: layer.pairs(range(s), range(s)) for s in (self.S, n)}

    def work(self, whole: float, local: float, pairs: float, rows: float, heads: float) -> float:
        P, p, S, n = self.pairs[self.S], self.pairs[self.n], self.S, self.n
        det = P * n - p * S
        a, b = (whole * n - local * S) / det, (P * local - p * whole) / det
        value = (a * pairs + b * rows) * heads
        return 0.0 if abs(value) < 1e-9 * max(abs(whole), 1.0) else value

    def size(self, whole: int, local: int, q: int, pairs: int, heads: int, kv: int, keys: int) -> int:
        g, new_g = self.h // self.kv, max(1, heads // kv)
        mean, long = self.pairs[self.n] / self.n, self.pairs[self.S] / self.S
        near = lambda x: (math.ceil(x), max(1, round(x)))
        if whole == local:
            return local
        for up, m, l in zip((True, False), near(mean), near(long)):
            if (local, whole) == (m, l):
                return near(pairs / q)[0 if up else 1]
        if (local, whole) == (g * self.n, g * self.S):
            return new_g * q
        if (local, whole) == (self.B * self.h * self.n, self.B * self.h * self.S):
            return self.B * heads * q
        if (local, whole) == (self.B * self.h * self.n ** 2, self.B * self.h * self.S ** 2):          # one element a score
            return self.B * heads * q * keys
        raise ValueError(f"split: an attention operation has a size {local} at {self.n} tokens and {whole} at {self.S} that is neither its queries nor its keys")

    def op(self, whole: Op, local: Op, name: str, group: str, w: Attend, where: "_Memory", deps=()) -> Op:
        q, keys, layer = _count(w.queries), _count(w.keys), self.layer
        pairs, heads = layer.pairs(w.queries, w.keys), self.h if w.heads is None else len(w.heads)
        kv = len(where.plan.kv_heads(w.heads))
        share, accesses = heads / self.h, []
        for a in local.accesses:
            t, grad = a.tensor, a.tensor.name.startswith("grad.")
            if SCORES.search(t.name):
                grow = q / self.n * keys / self.n * share
                new = t if grow == 1 else replace(t, name=f"{t.name}.{q}x{keys}", bytes=t.bytes * grow)
                accesses.append(replace(a, tensor=new, read_bytes=a.read_bytes * grow, write_bytes=a.write_bytes * grow))
                continue
            tensor = ("d" if grad else "") + ("kv" if KEYS.search(t.name) else "q" if t.name.endswith("attn_q") else "out")
            grow = keys / self.n * kv / self.kv if tensor in ("kv", "dkv") else q / self.n * share
            names = [x.name for x in where.home[tensor]]
            if t.name not in names:
                raise ValueError(f"split: {local.name} reads or writes {t.name} ({t.fmt}), which is none of the queries, keys, values, outputs or scores a context split knows ({', '.join(names)})")
            at = names.index(t.name)
            new = where.buffers(tensor, w)[at]
            if tensor == "dkv" and new != t and w.heads is None and _within(where.own, w.keys):
                accesses.append(replace(a, tensor=where.sum(t)))        # its own keys' gradient goes home, the rest to the buffer
                grow -= 1
                if grow <= 0:
                    continue
            new = where.sum(new) if a.write_bytes and tensor in SUMS else new
            accesses.append(replace(a, tensor=new, read_bytes=a.read_bytes * grow, write_bytes=a.write_bytes * grow))
        reduction = local.softmax_reduction and _reduction(local.softmax_reduction, w)
        size = lambda field: self.size(getattr(whole, field), getattr(local, field), q, pairs, heads, kv, keys)
        return replace(local, name=name, fusion_group=group, flops=self.work(whole.flops, local.flops, pairs, q, share),
                       vector_ops={c: self.work(whole.vector_ops.get(c, 0.0), v, pairs, q, share) for c, v in local.vector_ops.items()},
                       vector_conversions=tuple((a, b, self.work(x[2], c, pairs, q, share), s) for (a, b, c, s), x in zip(local.vector_conversions, whole.vector_conversions)),
                       m=size("m"), n=size("n"), k=size("k"), count=self.B * kv if local.kind == "matmul" else local.count, accesses=tuple(accesses), softmax_reduction=reduction, deps=tuple(deps))


def _reduction(old: SoftmaxReduction, w: Attend) -> Optional[SoftmaxReduction]:
    """Which keys each query reduces over, where the engine's descriptor can say it: contiguous queries and keys. Otherwise none, and the mean extent stands."""
    q, k = w.queries, w.keys
    if not (isinstance(q, range) and isinstance(k, range) and q.step == k.step == 1):
        return None
    if k.stop <= q.start and old.window is None:
        return replace(old, mask="none", query_offset=0, key_offset=0, key_extent=len(k), queries_per_head=len(q), window=None)
    return replace(old, query_offset=q.start, key_offset=k.start, key_extent=len(k), queries_per_head=len(q))


def _with_context(built: Workload, whole: Workload, mixers, plan, machine: Cluster, n: int, keep: bool) -> Workload:
    """``built`` with every attention kernel replaced by the schedule's phases for one rank."""
    reference = {op.name: op for op in whole.ops}
    groups: Dict[str, List[Op]] = defaultdict(list)
    for op in built.ops:
        if op.fusion_kind in ("attention", "attention_bwd") and op.fusion_group:
            groups[op.fusion_group].append(op)
    ops, info, notes, done, overlap = [], dict(built.meta["collectives"]), {}, set(), False
    training = built.meta["scenario"]["phase"] in ("train", "train_fwd", "train_bwd")
    for op in built.ops:
        group = op.fusion_group if op.fusion_group in groups else None
        if group is None:
            ops.append(op)
            continue
        if group in done:
            continue
        done.add(group)
        forward, back, r = plan(mixers[op.layer])
        which = back if group.endswith(".bwd") else forward
        calls = sum(w.rank == r for p in forward.phases for w in p.work)
        shared = not (training and keep) if calls == 1 else not (training and keep and built.phase != "train_fwd")
        for new, collective in _phases(which, r, machine, groups[group], reference, group, n, shared, int(built.meta["chips"])):
            ops.append(new)
            if collective is not None:
                info[new.name] = collective
        overlap |= any(p.sends and p.work for p in which.phases)
        notes = {"schedule": forward.name, "rank": r, "ranks": forward.ranks, "attention_share": _rank_load(forward, r) / sum(_rank_load(forward, i) for i in range(forward.ranks))}
    meta = {**built.meta, "collectives": info, "context_split": notes}
    return replace(built, ops=ops, meta={**meta, **BESIDE} if overlap else meta)


class _Memory:
    """Where rank ``r`` keeps what: its own tokens in the builder's tensors, everything else in buffers of the split. Sends and work use the same names, so what arrives is what is read."""

    def __init__(self, plan: Schedule, r: int, members: List[Op], prefix: str, n: int, shared: bool):
        self.plan, self.r, self.n, self.own, self.prefix = plan, r, n, plan.owners[r], prefix
        self.work = [(j, w) for j, p in enumerate(plan.phases) for w in p.work if w.rank == r]
        self.shared = shared                    # buffers that serve every layer, two in turn; otherwise one a layer and block, kept for the backward pass
        found = {a.tensor.name: a.tensor for op in members for a in op.accesses if not SCORES.search(a.tensor.name)}
        grads = {t: x for t, x in found.items() if t.startswith("grad.")}
        plain = {t: x for t, x in found.items() if t not in grads}
        pick = lambda table, end: [x for t, x in table.items() if re.search(end, t)]
        self.home = {"q": pick(plain, r"attn_q$"), "kv": pick(plain, KEYS.pattern), "out": pick(plain, r"attn_out$"),
                     "dq": pick(grads, r"attn_q$"), "dkv": pick(grads, KEYS.pattern), "dout": pick(grads, r"attn_out$")}
        self.begun: set = set()
        self.parts: List[Tensor] = []
        self.relay = Tensor(f"{'buf' if shared else prefix}.context.relay", "activation", max(1.0, plan.memory()[r]), self.fmt, shared_across_batch=False)

    @property
    def fmt(self) -> str:
        return (self.home["q"] or self.home["dq"])[0].fmt

    def label(self, tensor: str, w: Attend) -> str:
        """One buffer for each set of tokens a rank works on. Copies that serve every layer take turns in two; sums are kept until they are sent."""
        of = (lambda x: x.keys) if tensor in ("kv", "dkv") else (lambda x: x.queries)
        kinds = list(dict.fromkeys(of(x) for _, x in self.work))
        if len(kinds) == 1:
            return ""
        if self.shared and tensor in ("q", "kv"):
            return f".{kinds.index(of(w)) % 2}"
        return f".{sorted(kinds, key=lambda t: [(p.start, p.step) for p in ((t,) if isinstance(t, range) else t)]).index(of(w))}"      # the same name in the forward and the backward pass

    def sum(self, target: Tensor) -> Tensor:
        """Where a call writes its part of a sum: the target itself the first time, then a part of its own, to be merged when the call is done."""
        if target.name not in self.begun:
            self.begun.add(target.name)
            return target
        self.parts.append(target)
        return replace(target, name=f"{target.name}.part")

    def buffers(self, tensor: str, w: Attend) -> List[Tensor]:
        """The tensors in which ``w`` finds, or leaves, one of its operands."""
        tokens, whole = (w.keys if tensor in ("kv", "dkv") else w.queries), w.heads is None
        if tokens == self.own and whole:
            return self.home[tensor]
        heads = len(self.plan.kv_heads(w.heads)) if tensor in ("kv", "dkv") else self.plan.layer.heads if whole else len(w.heads)
        count = _count(tokens)
        if tensor == "dkv" and whole:                               # gradients of its own keys go home at once, the others wait here to be sent
            count -= _count(self.own) if _within(self.own, tokens) else 0
        size, base = self.plan.layer.size(tensor, count, heads), "buf" if self.shared else self.prefix
        return [Tensor(f"{base}.context.{t.name.split('.')[-1]}{'.grad' if tensor in GRADS else ''}{self.label(tensor, w)}", "activation", size / len(self.home[tensor]), t.fmt, shared_across_batch=False)
                for t in self.home[tensor]]

    def place(self, tensor: str, tokens, j: int, arriving: bool) -> List[Tensor]:
        """Where tokens that phase ``j`` sends or receives live."""
        ours = _within(tokens, self.own)
        for i, w in (self.work if arriving != (tensor in SUMS) else reversed(self.work)):
            span = w.keys if tensor in ("kv", "dkv") else w.queries
            in_time = i > j if arriving and tensor not in SUMS else i <= j if not arriving and tensor in SUMS else True
            if in_time and not (ours and (span == self.own or tensor == "dkv")) and _touch(span, tokens) and (tensor not in SUMS or not arriving or not ours):
                if not (not arriving and ours and tensor not in SUMS):
                    return self.buffers(tensor, w)
        return self.home[tensor] if ours else [self.relay]


def _phases(plan: Schedule, r: int, machine: Cluster, members: List[Op], reference: Dict[str, Op], group: str, n: int, shared: bool, total: int):
    """The operations of rank ``r`` in place of one attention kernel: (operation, metadata of a collective or None)."""
    layer, first, back, prefix = plan.layer, members[0], plan.way == "backward", group.split(".")[0]
    resize, where = _Resize(layer, n), _Memory(plan, r, members, prefix, n, shared)
    fmt, each = where.fmt, FORMAT_BITS[where.fmt] / 8
    call, before, joined = 0, [], set()
    for j, p in enumerate(plan.phases):
        now: List[str] = []
        wire = _busiest(plan, p, machine)
        if wire is not None:
            kind, size, chips = wire
            reads: Dict[Tensor, float] = defaultdict(float)
            writes: Dict[Tensor, float] = defaultdict(float)
            sums: Dict[str, float] = defaultdict(float)
            for s in p.sends:
                amount = plan.bytes_of(s)
                if s.src == r:
                    spots = where.place(s.tensor, s.tokens, j, False)
                    for t in spots:
                        reads[t] += amount / len(spots)
                if s.dst == r:
                    if s.tensor in SUMS:
                        sums[s.tensor] += amount
                    spots = where.place(s.tensor, s.tokens, j, True)
                    for t in spots:
                        writes[t] += amount / len(spots)
            adds = {}
            for tensor, amount in sums.items():
                # What the rank computed itself for the tokens that arrive. Parts beyond the first of each number are additions.
                mine = _own_part(where, tensor, p, r, j)
                room = _room(plan, tensor, p, r)
                if amount + mine > room * (1 + 1e-9):
                    adds[tensor] = amount + mine - room
            for i, w in where.work:                                # a rank's own keys and queries go beside the ones it fetches, so that one call reads them together
                for tensor in ("kv", "q"):
                    tokens = w.keys if tensor == "kv" else w.queries
                    spots = where.buffers(tensor, w)
                    if i > j and spots[0] in writes and spots[0].name not in joined and tokens != where.own and _within(where.own, tokens):
                        joined.add(spots[0].name)
                        heads = None if w.heads is None else len(plan.kv_heads(w.heads)) if tensor == "kv" else len(w.heads)
                        copy = layer.size(tensor, n, heads)
                        for a, t in zip(where.home[tensor], spots):
                            reads[a] += copy / len(spots)
                            writes[t] += copy / len(spots)
            if any(s.dst == r and s.tensor == "out" for s in p.sends) and "out" not in adds:       # and its own share of the outputs goes home
                for i, w in where.work:
                    if w.heads is not None and _within(where.own, w.queries):
                        copy = layer.size("out", n, len(w.heads))
                        reads[where.buffers("out", w)[0]] += copy
                        writes[where.home["out"][0]] += copy
            if any(s.dst == r and s.tensor in ("dq", "dkv") for s in p.sends):
                for i, w in where.work:
                    if w.heads is not None and _within(where.own, w.queries):
                        for tensor, heads in (("dq", len(w.heads)), ("dkv", len(plan.kv_heads(w.heads)))):
                            copy = layer.size(tensor, n, heads)
                            spots = where.buffers(tensor, w)
                            for a, t in zip(where.home[tensor], spots):
                                reads[t] += copy / len(spots)
                                writes[a] += copy / len(spots)
            inbox = {}
            for tensor in adds:                                    # sums land in a buffer first
                for t in list(writes):
                    if any(t in spots for s in p.sends if s.dst == r and s.tensor == tensor for spots in [where.place(s.tensor, s.tokens, j, True)]):
                        box = Tensor(f"{t.name}.arrived", "activation", max(writes[t], 1.0), t.fmt, shared_across_batch=False)
                        inbox[box] = (t, tensor)
                        writes[box] += writes.pop(t)
            name = f"{group}.phase{j}"
            where.begun.update(t.name for s in p.sends if s.dst == r and s.tensor in SUMS for t in where.place(s.tensor, s.tokens, j, True) if t in writes)
            accesses = [Access(t, read_bytes=b) for t, b in reads.items()] + [Access(t, write_bytes=b) for t, b in writes.items()]
            yield _wire(name, kind, size, first.phase, first.compute_fmt, first.layer, accesses, before), {"axis": "context", "group_size": chips or total, "payload_bytes": float(size)}
            now.append(name)
        for w in (w for w in p.work if w.rank == r):
            suffix = f".{call}" if call else ""
            for i, op in enumerate(members):
                yield resize.op(reference[op.name], op, f"{op.name}{suffix}", group if not call else f"{prefix}.r{call}.{group.split('.', 1)[1]}", w, where, before if i == 0 else ()), None
            now.append(f"{members[-1].name}{suffix}")
            for i, target in enumerate(where.parts):
                now.append(f"{prefix}.r{call}.merge{i or ''}{'.bwd' if back else ''}")
                yield _merge(layer, target, now[-1], back, first), None
            where.parts.clear()
            call += 1
        if wire is not None and adds:
            for at, (box, (t, tensor)) in enumerate(inbox.items()):
                total = sum(b for x, b in ((x, x.bytes) for x in inbox) if inbox[x][1] == tensor)
                count = adds[tensor] * box.bytes / total / each
                target = min(t.bytes, box.bytes)
                if tensor == "out":
                    rows = count / layer.head_dim
                    work = {"mul": count, "fma": count, "exp": 2 * rows, "add": rows, "div": rows}
                else:
                    work = {"add": count}
                now.append(f"{group}.phase{j}.add{at}")
                yield Op(now[-1], "vector", first.phase, sum(v * (2 if c == "fma" else 1) for c, v in work.items()), fmt,
                         (Access(box, read_bytes=box.bytes), Access(t, read_bytes=target, write_bytes=target)), m=1, n=max(1, int(count)), vector_ops=work, layer=first.layer, deps=tuple(now[:-1])), None
        before = now or before


def _room(plan: Schedule, tensor: str, p: Phase, r: int) -> float:
    """Bytes of the distinct numbers among the sums that reach rank ``r`` in a phase."""
    return sum(plan.layer.size(tensor, _count(tokens), len(heads)) for tokens, heads in {(s.tokens, plan._heads(tensor, s.heads)) for s in p.sends if s.dst == r and s.tensor == tensor})


def _own_part(where: _Memory, tensor: str, p: Phase, r: int, j: int) -> float:
    """Bytes of those numbers that rank ``r`` has a part of already: computed, or added in an earlier phase."""
    plan, out = where.plan, 0.0
    for tokens, heads in {(s.tokens, plan._heads(tensor, s.heads)) for s in p.sends if s.dst == r and s.tensor == tensor}:
        has = any(i <= j and _touch(w.keys if tensor == "dkv" else w.queries, tokens) and _touch(plan.kv_heads(w.heads) if tensor == "dkv" else (w.heads or range(plan.layer.heads)), heads) for i, w in where.work)
        had = any(s.dst == r and s.tensor == tensor and _touch(s.tokens, tokens) and _touch(plan._heads(tensor, s.heads), heads) for q in plan.phases[:j] for s in q.sends)
        out += plan.layer.size(tensor, _count(tokens), len(heads)) if has or had else 0.0
    return out


def _merge(layer: Attention, target: Tensor, name: str, back: bool, first: Op) -> Op:
    """Forward, partial outputs combine with their softmax sums: two products and an addition for a number, two exponentials, an addition and a division for a query and head.
    Backward, gradients add."""
    numbers = target.bytes / (FORMAT_BITS[target.fmt] / 8)
    rows = numbers / layer.head_dim
    work = {"add": numbers} if back else {"mul": numbers, "fma": numbers, "exp": 2 * rows, "add": rows, "div": rows}
    return Op(name, "vector", first.phase, sum(v * (2 if c == "fma" else 1) for c, v in work.items()), target.fmt,
              (Access(replace(target, name=f"{target.name}.part"), read_bytes=target.bytes), Access(target, target.bytes, target.bytes)), m=int(rows), n=layer.head_dim, vector_ops=work, layer=first.layer)


def _busiest(plan: Schedule, p: Phase, machine: Cluster) -> Optional[Tuple[str, float, int]]:
    """(kind, buffer, chips) of the transfer that sets the phase's time. 0 chips: it crosses nodes, and the engine finds that wire by a group larger than a node."""
    if not p.sends:
        return None
    if p.collective and machine.nodes == 1:                 # one library call, for which a machine may state measured terms
        sent = [sum(plan.bytes_of(s) for s in p.sends if s.src == r) for r in range(plan.ranks)]
        got = [sum(plan.bytes_of(s) for s in p.sends if s.dst == r) for r in range(plan.ranks)]
        if max(sent) - min(sent) > 1e-6 * max(sent) or max(got) - min(got) > 1e-6 * max(got):
            raise ValueError(f"{plan.name}, phase {p.name!r}: calls itself an {p.collective}, and its ranks do not all send and receive the same amount")
        return p.collective, (got if p.collective == "all_gather" else sent)[0] * plan.ranks / (plan.ranks - 1), plan.ranks
    loads = plan.loads(machine, p)
    port = max(loads, key=lambda x: machine.port(x[0]).start_s + loads[x] / machine.port(x[0]).bytes_per_s)
    return "p2p", loads[port], 2 if machine.nodes == 1 or port[0] == "link" else 0


__all__ = ["communicate", "networked", "split"]

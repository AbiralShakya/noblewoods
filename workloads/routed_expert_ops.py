"""Rank-local MoE kernels and their fixed buffer extents."""

from dataclasses import dataclass, replace
from collections import Counter

from noblewoods.ir import Access, Tensor, VectorAccess
from workloads.expert_routing import FIELD, Law
from workloads.builders import _Builder, _Ctx, _WInfo, _act, _fb, _tanh, _v, _vadd
from workloads.hf import MLPSpec


@dataclass(frozen=True)
class ExpertSite:
    marker: str
    context: _Ctx
    spec: MLPSpec
    law: Law
    layer: int
    application: str
    source_tokens: int
    experts_per_rank: int
    expert_tp: int
    span: int
    x: Tensor
    out: Tensor
    indices: Tensor
    gates: Tensor
    send: Tensor
    send_slots: Tensor
    receive: Tensor
    receive_slots: Tensor
    input: Tensor
    mid: Tensor
    act: Tensor
    output: Tensor
    response: Tensor
    returned: Tensor
    up_weights: Tensor
    down_weights: Tensor
    weight_info: tuple[_WInfo, _WInfo]
    layout: tuple | None = None
    individual: bool = False

    @property
    def row_bytes(self):
        return self.context.cfg.hidden_size * _fb(self.context.act)

    @property
    def dispatch_row_bytes(self):
        return self.row_bytes + self.context.expert_identifier_bytes

    @property
    def banks(self):
        return (self.up_weights, self.down_weights)

    def owned_experts(self, lane):
        start = lane * self.experts_per_rank
        return self.layout[lane] if self.layout is not None else range(start, start + self.experts_per_rank)

    def expert_name(self, expert, kind):
        return f"{self.application}.experts.{expert}.{kind}"

    def bank_data(self, rank, probabilities, fetches):
        entries = {str(e): {"probability": p, "expected_reads": fetches[e]}
                   for e, p in enumerate(probabilities)}
        return {bank.name: {"layer": self.layer, "ep_rank": rank,
                            "experts": {str(e): entries[str(e)]
                                        for e in self.owned_experts(rank)},
                            "layer_experts": entries} for bank in self.banks}

    @property
    def buffers(self):
        return (self.indices, self.gates, self.send, self.send_slots, self.receive, self.receive_slots,
                self.input, self.mid, self.act, self.output, self.response, self.returned)

    def operations(self, phase, rows, local, *, lane=0, identities=None):
        """Use integer expert rows, including the explicit copies at communication endpoints."""
        b = _Builder(self.context)
        b.prefix, b.layer = self.application, self.layer
        b.w.update((bank.name, info) for bank, info in zip(self.banks, self.weight_info))
        d = b.cfg.hidden_size
        owned = self.source_tokens * self.spec.top_k
        copies = owned * self.expert_tp
        row, dispatch = self.row_bytes, self.dispatch_row_bytes
        id_bytes = self.context.expert_identifier_bytes
        assigned = sum(rows)
        if phase == "pack":
            b.gather("moe.pack", copies, row,
                     src=[(self.x, copies * row), (self.indices, copies * id_bytes)],
                     outs=[(self.send, copies * dispatch), (self.send_slots, copies * id_bytes)])
        elif phase in ("dispatch_send", "dispatch_receive", "return_send", "return_receive"):
            remote = (copies if phase in ("dispatch_send", "return_receive") else assigned) - local
            tensor, size = {
                "dispatch_send": (self.send, dispatch),
                "dispatch_receive": (self.receive, dispatch),
                "return_send": (self.response, row),
                "return_receive": (self.returned, row),
            }[phase]
            if remote:
                operand = [(tensor, remote * size)]
                reads = phase.endswith("_send")
                b.gather(f"moe.{phase}", remote, size, src=operand if reads else [],
                         outs=[] if reads else operand)
        elif phase == "experts" and assigned:
            if local:
                b.gather("moe.dispatch_local", local, dispatch, src=[(self.send, local * dispatch)],
                         outs=[(self.receive, local * dispatch)])
            b.gather("moe.group_expert_rows", assigned, dispatch, src=[(self.receive, assigned * dispatch)],
                     outs=[(self.input, assigned * row), (self.receive_slots, assigned * id_bytes)])
            if self.individual:
                for expert, count in zip(self.owned_experts(lane), rows):
                    if count:
                        start = len(b.ops)
                        self.expert_gemms(b, expert, count, d)
                        if identities is not None:
                            identities.update((op.name, expert) for op in b.ops[start:])
            else:
                self.gemms(b, rows, assigned)
            b.gather("moe.restore_peer_order", assigned, row + id_bytes,
                     src=[(self.output, assigned * row), (self.receive_slots, assigned * id_bytes)],
                     outs=[(self.response, assigned * row)])
        elif phase == "unpack":
            if local:
                b.gather("moe.return_local", local, row, src=[(self.response, local * row)],
                         outs=[(self.returned, local * row)])
            # Sum expert TP partials and apply the router gates at the token owner.
            b.vector("moe.unpack", _v(mul=owned * d, add=(copies - self.source_tokens) * d),
                     shape=(self.source_tokens, d),
                     ins=[(self.returned, copies * row), (self.send_slots, copies * id_bytes),
                          (self.gates, owned * _fb(self.gates.fmt))],
                     outs=[(self.out, self.source_tokens * row)])
        return b.ops

    def expert_gemms(self, b, expert, rows, d):
        """Use the same global-ID shard names as the rank residency envelope."""
        f = self.spec.intermediate // self.expert_tp
        halves = 2 if self.spec.gated else 1
        up = f * halves
        weights = []
        for bank, info in zip(self.banks, self.weight_info):
            shard = replace(bank, name=f"{bank.name}#expert={expert}", bytes=bank.bytes / self.experts_per_rank)
            b.w[shard.name] = info
            weights.append(shard)
        first, second = weights
        width = _fb(b.c.act)
        prefix = f"experts.{expert}"
        # Dispatch has already collected the rows. Each expert visits its own
        # contiguous resident weight shard directly from the selected tier.
        b.matmul(f"{prefix}.gate_up", rows, up, d, w=first, component="experts", token_dim=False,
                 ins=[(self.input, rows * self.row_bytes)], outs=[(self.mid, rows * up * width)])
        elements = rows * f
        vops = _act(self.spec.activation, elements)
        if self.spec.gated:
            vops = _vadd(vops, _v(mul=elements))
        if self.spec.act_softcap:
            vops = _vadd(vops, _tanh(2 * elements), _v(mul=4 * elements))
        b.vector(f"{prefix}.act", vops, shape=(rows, f), ins=[(self.mid, rows * up * width)],
                 outs=[(self.act, elements * width)], vector_schedule="pointwise",
                 vector_accesses=(VectorAccess(0, "read", "mn", halves), VectorAccess(1, "write", "mn")))
        b.matmul(f"{prefix}.down", rows, d, f, w=second, component="experts", token_dim=False,
                 ins=[(self.act, elements * width)], outs=[(self.output, rows * self.row_bytes)])

    def gemms(self, b, rows, assigned):
        d, f = b.cfg.hidden_size, self.spec.intermediate // self.expert_tp
        up = 2 * f if self.spec.gated else f
        shapes = sorted(Counter(n for n in rows if n).items())
        fetched = sum(count for _, count in shapes)
        up_bytes = self.up_weights.bytes / self.experts_per_rank
        down_bytes = self.down_weights.bytes / self.experts_per_rank
        activation_bytes = _fb(b.c.act)
        fusion = b.name("experts")
        b.gather("experts.select", fetched, up_bytes + down_bytes,
                 src=[(self.up_weights, fetched * up_bytes), (self.down_weights, fetched * down_bytes)],
                 fusion=fusion)
        for n, count in shapes:
            b.matmul(f"experts.gate_up.{n}", n, up, d, count, w=self.up_weights, w_operand=count * up_bytes,
                     component="experts", ins=[(self.input, n * count * self.row_bytes)],
                     outs=[(self.mid, n * count * up * activation_bytes)], fusion=fusion, token_dim=False)
        elements = assigned * f
        vops = _act(self.spec.activation, elements)
        if self.spec.gated:
            vops = _vadd(vops, _v(mul=elements))
        if self.spec.act_softcap:
            vops = _vadd(vops, _tanh(2 * elements), _v(mul=4 * elements))
        b.vector("experts.act", vops, shape=(assigned, f), ins=[(self.mid, assigned * up * activation_bytes)],
                 outs=[(self.act, elements * activation_bytes)], fusion=fusion, vector_schedule="pointwise",
                 vector_accesses=(VectorAccess(0, "read", "mn", up // f), VectorAccess(1, "write", "mn")))
        for n, count in shapes:
            b.matmul(f"experts.down.{n}", n, d, f, count, w=self.down_weights, w_operand=count * down_bytes,
                     component="experts", ins=[(self.act, n * count * f * activation_bytes)],
                     outs=[(self.output, n * count * self.row_bytes)], fusion=fusion, token_dim=False)


def router_outputs(b, m):
    if b.c.opt.expert_routing is None:
        return ()
    owned = b.c.tok // b.c.tp * m.top_k
    ids = b.tensor("buf.moe_expert_ids", "activation", owned * b.c.expert_identifier_bytes, "int8", shared=False)
    gates = b.act("moe_gate_values", owned, fmt=b.c.opt.score_fmt)
    return ((ids, ids.bytes), (gates, gates.bytes))


def pair_collective(b, name, pattern, payload, operand, accesses, wire):
    """Materialize both endpoints of a direct two-rank tensor exchange."""
    chunk = payload / 2
    if pattern == "all_reduce" and operand is not None and operand.bytes == payload:
        elements = chunk / _fb(operand.fmt)
        if not elements.is_integer() or not chunk.is_integer():
            raise ValueError(f"{FIELD}: {name} needs whole-byte, whole-element TP chunks")
        received = b.act("tp_reduce_receive", elements, fmt=operand.fmt, scratch=True)
        b.gather(f"{name}.reduce_scatter.send", 1, chunk, src=[(operand, chunk)])
        wire(f"{name}.reduce_scatter", "reduce_scatter")
        b.gather(f"{name}.reduce_scatter.receive", 1, chunk, src=[], outs=[(received, chunk)])
        arithmetic = _v(add=elements, convert=3 * elements if b.c.vector_fmt != operand.fmt else 0)
        b.vector(f"{name}.reduce_scatter.sum", arithmetic, shape=(1, elements),
                 ins=[(operand, chunk), (received, chunk)], outs=[(operand, chunk)])
    elif pattern == "all_gather" and accesses:
        source, target = accesses
        if source.read_bytes != chunk or target.write_bytes != payload:
            raise ValueError(f"{FIELD}: {name} needs one local shard and one complete gathered result")
        b.gather(f"{name}.local_copy", 1, chunk, src=[(source.tensor, chunk)], outs=[(target.tensor, chunk)])
        return _pair_gather(b, name, chunk, source.tensor, target.tensor, wire)
    elif pattern != "all_gather" or operand is None or operand.bytes != payload:
        raise ValueError(f"{FIELD}: {name} needs an explicit tensor layout for its {pattern} collective")
    gather_name = f"{name}.all_gather" if pattern == "all_reduce" else name
    return _pair_gather(b, gather_name, chunk, operand, operand, wire)


def _pair_gather(b, name, chunk, source, target, wire):
    if not chunk.is_integer():
        raise ValueError(f"{FIELD}: {name} needs whole-byte TP chunks")
    b.gather(f"{name}.send", 1, chunk, src=[(source, chunk)])
    call = wire(name, "all_gather")
    b.gather(f"{name}.receive", 1, chunk, src=[], outs=[(target, chunk)])
    return call


def build_site(b, ls, m, x, out, router, expert_tp, span):
    c, d, f = b.c, b.cfg.hidden_size, m.intermediate // expert_tp
    parts, top_k = m.n_experts // c.ep, m.top_k
    source_tokens = c.tok // (c.mb * c.tp)
    sends = source_tokens * top_k * expert_tp
    # Any legal token can address at most min(k, experts on rank) distinct slots.
    receives = source_tokens * c.ep * expert_tp * min(top_k, parts)
    up = 2 * f if m.gated else f
    projections = 2 if m.gated else 1
    w_up = b.weight("moe.experts.gate_up", "experts", parts * up * d,
                    m.n_experts * m.intermediate * projections * d,
                    matrices=[(m.intermediate, d, parts * projections)], expert=True,
                    tp_sharded=expert_tp > 1, shard=expert_tp)
    w_down = b.weight("moe.experts.down", "experts", parts * f * d, m.n_experts * m.intermediate * d,
                      matrices=[(d, m.intermediate, parts)], expert=True, tp_sharded=expert_tp > 1, shard=expert_tp)
    id_bytes = c.expert_identifier_bytes
    packed_bytes = d * _fb(c.act) + id_bytes
    if not packed_bytes.is_integer():
        raise ValueError(f"{FIELD}: expert dispatch rows need a whole-byte activation layout")
    # Mixed-format packet buffers have byte extents. The bounded intermediate is materialized as needed.
    def packet(name, size):
        return b.tensor(f"buf.{name}.{size:g}", "activation", size, "int8", shared=False)

    indices, gates = (tensor for tensor, _ in router)
    law = c.expert_laws[ls.index]
    site = ExpertSite(b.name("moe.reserve"), c, m, law, ls.index, b.prefix, source_tokens, parts, expert_tp, span, x, out,
                      indices, gates, packet("moe_send", sends * packed_bytes),
                      packet("moe_send_slots", sends * id_bytes),
                      packet("moe_receive", receives * packed_bytes),
                      packet("moe_receive_slots", receives * id_bytes),
                      b.act("moe_routed_input", receives * d),
                      b.act("moe_routed_up", receives * up),
                      b.act("moe_routed_act", receives * f),
                      b.act("moe_routed_output", receives * d), b.act("moe_response", receives * d),
                      b.act("moe_returned", sends * d), w_up, w_down, (b.w[w_up.name], b.w[w_down.name]))
    b.expert_sites.append(site)
    b._emit(kind="gather", name=site.marker, flops=0.0,
            accesses=tuple(Access(t) for t in (x, out, *site.buffers, *site.banks)))

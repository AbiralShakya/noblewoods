"""Who computes what, who sends what to whom, over which wire, in which order. Written by the user, checked, then priced by the busiest wire.

    from vlsr.ideas.schedule import Attention, Attend, Cluster, Phase, Schedule, Send, Wire

    layer = Attention(tokens=8 * 1024, heads=16, kv_heads=8, head_dim=128)            # causal; window=W for a sliding window
    own = lambda r: range(r * 1024, (r + 1) * 1024)
    everyone = [Send(a, b, "kv", own(a)) for a in range(8) for b in range(8) if a != b]
    work = [Attend(r, own(r), range(0, (r + 1) * 1024)) for r in range(8)]
    plan = Schedule("all-gather", layer, [own(r) for r in range(8)], [Phase("gather", everyone), Phase("attend", work=work)])
    plan.check()                                       # raises if a pair is missing or repeated, or a key has not arrived
    plan.cost(Cluster(1, 8, link=Wire(367e9)), rate=616e12)

Phases run one after another. What stands in one phase runs at the same time: that is how overlap is said. Tensors of a forward pass: ``q``, ``kv`` (keys with values), ``out``.
``Schedule.backward`` is the adjoint: every copy becomes a sum that travels the other way.
Times come from bytes, wire rates and an achieved attention rate that the caller gives with its source. Nothing here is fitted."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

Tokens = Union[range, Tuple[range, ...]]
FORWARD, GRADIENTS = ("q", "kv", "out"), {"q": "dq", "kv": "dkv", "out": "dout"}
SUMS = ("out", "dq", "dkv")               # produced in parts by attention work: moving one moves the part and adds it to what the receiver has


# ---------------------------------------------------------------- the machine's wires

@dataclass(frozen=True)
class Wire:
    """One port, one direction. ``start_s`` is paid once by every phase that uses it."""
    bytes_per_s: float
    start_s: float = 0.0


@dataclass(frozen=True)
class Cluster:
    """``nodes`` of ``per_node`` chips. Every chip has a port into its node's switch (``link``) and one network card (``nic``). Cards of the same position share a rail."""
    nodes: int = 1
    per_node: int = 8
    link: Wire = Wire(math.inf)
    nic: Optional[Wire] = None
    source: str = ""

    @property
    def chips(self) -> int:
        return self.nodes * self.per_node

    def node(self, chip: int) -> int:
        return chip // self.per_node

    def rail(self, chip: int) -> int:
        return chip % self.per_node

    def route(self, send: "Send") -> List[Tuple[str, int, str]]:
        """The directed ports a send occupies. Between nodes at different positions it first hops to the chip on the receiver's rail (NCCL's PXN), unless ``over="nic"``."""
        a, b = send.src, send.dst
        if self.node(a) == self.node(b):
            if send.over not in (None, "link"):
                raise ValueError(f"{send}: chips {a} and {b} are in one node, their wire is the link")
            return [("link", a, "out"), ("link", b, "in")]
        if send.over == "link":
            raise ValueError(f"{send}: chips {a} and {b} are in different nodes, no link joins them")
        if self.nic is None:
            raise ValueError(f"{send}: crosses nodes, and the cluster has no nic")
        if send.over == "rail" and self.rail(a) != self.rail(b):
            raise ValueError(f"{send}: positions {self.rail(a)} and {self.rail(b)} are on different rails")
        if send.over == "nic" or self.rail(a) == self.rail(b):
            return [("nic", a, "out"), ("nic", b, "in")]
        helper = self.node(a) * self.per_node + self.rail(b)
        return [("link", a, "out"), ("link", helper, "in"), ("nic", helper, "out"), ("nic", b, "in")]

    def port(self, kind: str) -> Wire:
        return self.link if kind == "link" else self.nic


# ---------------------------------------------------------------- what is computed

@dataclass(frozen=True)
class Attention:
    """One causal attention layer over the whole sequence, for ``batch`` sequences. A query sees itself and, with a ``window``, that many tokens before it."""
    tokens: int
    heads: int
    kv_heads: int
    head_dim: int
    window: Optional[int] = None
    bytes_per_number: float = 2.0
    batch: int = 1

    def __post_init__(self):
        if min(self.tokens, self.heads, self.kv_heads, self.head_dim, self.batch) < 1 or self.heads % self.kv_heads or (self.window is not None and self.window < 1):
            raise ValueError(f"attention: positive sizes, and heads a multiple of kv_heads (got {self})")

    @property
    def reach(self) -> int:
        return self.tokens if self.window is None else self.window

    def head_count(self, tensor: str) -> int:
        return self.kv_heads if tensor in ("kv", "dkv") else self.heads

    def size(self, tensor: str, tokens: int, heads: Optional[int] = None) -> float:
        """Bytes of ``tokens`` positions of a tensor in ``heads`` of its heads."""
        return self.batch * tokens * (self.head_count(tensor) if heads is None else heads) * self.head_dim * (2 if tensor in ("kv", "dkv") else 1) * self.bytes_per_number

    def pairs(self, queries: Tokens, keys: Tokens) -> int:
        """Query-key pairs the mask lets through, counted."""
        return _pairs(queries, keys, self.reach)

    def flops(self, pairs: float, heads: Optional[int] = None) -> float:
        """Forward: a product for the scores and one for the output, 2 FLOPs for each multiply-add."""
        return 4.0 * self.batch * (self.heads if heads is None else heads) * self.head_dim * pairs


@dataclass(frozen=True)
class Send:
    """``src`` gives ``dst`` some tokens of a tensor. ``heads``: which of its heads, all by default. ``over``: None (the machine's route), or link, rail or nic, which is then checked."""
    src: int
    dst: int
    tensor: str
    tokens: Tokens
    heads: Optional[range] = None
    over: Optional[str] = None

    def __str__(self):
        return f"send of {self.tensor} from {self.src} to {self.dst}"


@dataclass(frozen=True)
class Attend:
    """``rank`` computes the visible pairs of ``queries`` with ``keys`` in ``heads`` (query heads, all by default), as one attention call."""
    rank: int
    queries: Tokens
    keys: Tokens
    heads: Optional[range] = None


@dataclass(frozen=True)
class Phase:
    """Sends and work that run at the same time. Both start from what the ranks held before the phase. ``stream``: a rank may pass on what reaches it during the phase, piece by piece.
    ``collective``: the library call that does all the sends (all_gather, reduce_scatter, all_to_all), so that a machine's measured terms for it apply where there are any."""
    name: str
    sends: Sequence[Send] = ()
    work: Sequence[Attend] = ()
    stream: bool = False
    collective: Optional[str] = None


def positions(tokens: Tokens) -> np.ndarray:
    parts = (tokens,) if isinstance(tokens, range) else tuple(tokens)
    out = np.concatenate([np.arange(p.start, p.stop, p.step) for p in parts]) if parts else np.arange(0)
    if len(parts) > 1:
        out = np.sort(out)
        if len(out) > 1 and (np.diff(out) == 0).any():
            raise ValueError(f"the same token twice in {tokens}")
    return out


@dataclass(frozen=True)
class Rates:
    """Achieved attention FLOP/s against the mean number of keys a query sees, straight lines between points, flat outside them. An input: say where it was measured."""
    keys: Tuple[float, ...]
    flops_per_s: Tuple[float, ...]
    source: str

    def __call__(self, keys: float) -> float:
        return float(np.interp(keys, self.keys, self.flops_per_s))


@dataclass
class PhaseCost:
    name: str
    seconds: float
    wire_s: float
    work_s: float
    port: Optional[Tuple[str, int, str]]       # the busiest one
    port_bytes: float
    flops: float                               # of the busiest rank
    loads: Dict[Tuple[str, int, str], float] = field(repr=False, default_factory=dict)


@dataclass
class Cost:
    schedule: str
    phases: List[PhaseCost]
    flops: float                               # of the busiest rank, the useful work of a call

    @property
    def seconds(self) -> float:
        return sum(p.seconds for p in self.phases)

    @property
    def wire_s(self) -> float:
        return sum(p.wire_s for p in self.phases)

    @property
    def flops_per_s(self) -> float:
        """FLOP/s of a chip over the whole call: what a benchmark of attention with its communication reports."""
        return self.flops / self.seconds

    def rows(self) -> List[Dict[str, Any]]:
        return [{"phase": p.name, "seconds": p.seconds, "wire_s": p.wire_s, "attention_s": p.work_s, "busiest_port": None if p.port is None else f"{p.port[0]} {p.port[2]} of chip {p.port[1]}",
                 "port_bytes": p.port_bytes} for p in self.phases]


# ---------------------------------------------------------------- the schedule

@dataclass
class Schedule:
    """``owners[r]``: the tokens whose queries, keys, values and outputs live on rank ``r``. ``kept``: what a rank still holds from an earlier pass, as sends that cost nothing."""
    name: str
    layer: Attention
    owners: Sequence[Tokens]
    phases: Sequence[Phase]
    way: str = "forward"
    kept: Sequence[Send] = ()

    @property
    def ranks(self) -> int:
        return len(self.owners)

    def _heads(self, tensor: str, heads: Optional[range]) -> range:
        n = self.layer.head_count(tensor)
        if heads is None:
            return range(n)
        if not len(heads) or min(heads) < 0 or max(heads) >= n:
            raise ValueError(f"{self.name}: {tensor} has heads 0 to {n - 1}, not {heads}")
        return heads

    def kv_heads(self, heads: Optional[range]) -> range:
        """The key-value heads that serve some query heads."""
        if heads is None:
            return range(self.layer.kv_heads)
        g = self.layer.heads // self.layer.kv_heads
        return range(min(heads) // g, max(heads) // g + 1)

    def bytes_of(self, send: Send) -> float:
        return self.layer.size(send.tensor, _count(send.tokens), len(self._heads(send.tensor, send.heads)))

    # ---- the rules

    def check(self) -> "Schedule":
        """Every query meets every key it may see exactly once. What a rank sends or reads is there. Nothing arrives twice. Every part of a sum reaches its owner once."""
        grid = _Grid(self)
        self._cover(grid)
        backward = self.way == "backward"
        held = {t: grid.empty(t) for t in (("q", "kv", "dout") if backward else ("q", "kv"))}
        parts = {t: grid.empty_parts(t) for t in (("dq", "dkv") if backward else ("out",))}
        for r in range(self.ranks):
            for t in held:
                held[t][r][:, grid.own[r]] = True
        for send in self.kept:
            held[send.tensor][send.dst][grid.box(send)] = True
        wanted = {t: grid.empty_parts(t) for t in parts}
        for phase in self.phases:
            before = {t: h.copy() for t, h in held.items()} if phase.sends and phase.work else held
            self._deliver(phase, grid, held, parts, before)
            for w in phase.work:
                q, k = grid.at(w.queries), grid.at(w.keys)
                hq, hk = grid.rows("q", w.heads), grid.rows("kv", self.kv_heads(w.heads))
                need = [("q", hq, q), ("kv", hk, k), *([("dout", hq, q)] if backward else [])]
                for tensor, heads, where in need:
                    if tensor == "kv":
                        where = where[grid.seen(where, q, self.layer.reach)]
                    lack = ~before[tensor][w.rank][np.ix_(heads, where)]
                    if lack.any():
                        raise ValueError(f"{self.name}, phase {phase.name!r}: rank {w.rank} reads {tensor} of token {grid.token(where[int(lack.any(0).argmax())])}, which has not arrived")
                for tensor, heads, where in ([("dq", hq, q), ("dkv", hk, k[grid.seen(k, q, self.layer.reach)])] if backward else [("out", hq, q)]):
                    parts[tensor][w.rank][w.rank][np.ix_(heads, where)] = True
                    for owner in range(self.ranks):
                        mine = where[grid.mine[owner][where]]
                        wanted[tensor][owner][w.rank][np.ix_(heads, mine)] = True
        for tensor, need in wanted.items():
            for r in range(self.ranks):
                lost = need[r] & ~parts[tensor][r]
                if lost.any():
                    maker, _, where = (int(x[0]) for x in np.nonzero(lost))
                    raise ValueError(f"{self.name}: rank {r} owns {tensor} of token {grid.token(where)} and never receives the part rank {maker} computed")
        return self

    def _deliver(self, phase, grid, held, parts, before) -> None:
        waiting = [s for s in phase.sends]
        source = held if phase.stream else before
        start = {t: p.copy() for t, p in parts.items()} if any(s.tensor in SUMS for s in waiting) and not phase.stream else parts
        while waiting:
            late, coming = [], defaultdict(list)
            if phase.stream:
                for s in waiting:
                    if s.tensor in parts:
                        coming[s.dst, s.tensor].append(s)
            for s in waiting:
                box = grid.box(s)
                if s.tensor in parts:
                    moving = start[s.tensor][s.src][(slice(None), *box)]
                    copy = {"dq": "q", "dkv": "kv"}.get(s.tensor)
                    zeros = copy in held and held[copy][s.src][box].all()      # it held a copy that no query read: its gradient is zero, and travels all the same
                    if not (moving.any() or zeros) or any(_touch(o.tokens, s.tokens) and _touch(self._heads(o.tensor, o.heads), self._heads(s.tensor, s.heads)) for o in coming[s.src, s.tensor]):
                        late.append(s)                      # a sum moves on once every part on its way here has been added
                        continue
                    there = parts[s.tensor][s.dst][(slice(None), *box)]
                    if (moving & there).any():
                        raise ValueError(f"{self.name}, phase {phase.name!r}: {s} adds a part that is already in the sum")
                    parts[s.tensor][s.dst][(slice(None), *box)] = there | moving
                    parts[s.tensor][s.src][(slice(None), *box)] &= ~moving
                    continue
                if s.tensor not in held:
                    raise ValueError(f"{self.name}: a {self.way} pass has {', '.join([*held, *parts])}, not {s.tensor!r}")
                if not source[s.tensor][s.src][box].all():
                    late.append(s)
                    continue
                if held[s.tensor][s.dst][box].any():
                    raise ValueError(f"{self.name}, phase {phase.name!r}: {s} brings tokens the receiver already holds")
                held[s.tensor][s.dst][box] = True
            if len(late) == len(waiting) or (late and not phase.stream):
                raise ValueError(f"{self.name}, phase {phase.name!r}: {late[0]}: the sender does not hold it")
            waiting = late

    def _cover(self, grid) -> None:
        owned = np.zeros(self.layer.tokens, int)
        for tokens in self.owners:
            np.add.at(owned, _inside(positions(tokens), self.layer.tokens, self.name), 1)
        if (owned != 1).any():
            raise ValueError(f"{self.name}: token {int((owned != 1).argmax())} has {int(owned[(owned != 1).argmax()])} owners, not one")
        groups: Dict[Any, List[Attend]] = defaultdict(list)
        for phase in self.phases:
            for w in phase.work:
                groups[(w.queries if isinstance(w.queries, range) else tuple(w.queries)), (w.heads or range(self.layer.heads))].append(w)
        asked = np.zeros((grid.head_units("q"), grid.size), int)
        for (queries, heads), work in groups.items():
            q = grid.at(queries)
            asked[np.ix_(grid.rows("q", heads), q)] += 1
            met = np.zeros(grid.size, int)
            for w in work:
                met[grid.at(w.keys)] += 1
            see = np.nonzero(grid.seen(np.arange(grid.size), q, self.layer.reach))[0]
            wrong = see[met[see] != 1]
            if len(wrong):
                raise ValueError(f"{self.name}: queries from token {grid.token(q[0])} meet key {grid.token(wrong[0])} {met[wrong[0]]} times, not once")
        if (asked != 1).any():
            h, t = (int(x[0]) for x in np.nonzero(asked != 1))
            raise ValueError(f"{self.name}: head {h * grid.step['q']} of query {grid.token(t)} is computed by {asked[h, t]} groups of work, not one")

    # ---- the backward pass

    def backward(self, reuse: bool = True) -> "Schedule":
        """The adjoint. Phases run in reverse, a copy becomes a sum going back, attention work computes gradients. ``reuse``: the keys and queries a rank received are kept
        from the forward pass; otherwise they are fetched again first."""
        if self.way != "forward":
            raise ValueError("backward: of a forward schedule")
        fetched = [s for p in self.phases for s in p.sends if s.tensor in ("q", "kv")]
        again = [] if reuse else [replace(p, name=f"{p.name} again", work=(), sends=[s for s in p.sends if s.tensor in ("q", "kv")]) for p in self.phases]
        turned = lambda s: replace(s, src=s.dst, dst=s.src, tensor=GRADIENTS[s.tensor])
        call = {"all_gather": "reduce_scatter", "reduce_scatter": "all_gather"}
        back = [Phase(f"{p.name} back", [turned(s) for s in p.sends], p.work, p.stream, call.get(p.collective, p.collective)) for p in reversed(self.phases)]
        return Schedule(f"{self.name}, backward", self.layer, self.owners, [*(p for p in again if p.sends), *back], "backward", fetched if reuse else ())

    def apart(self) -> "Schedule":
        """The same schedule with nothing overlapped: a phase that sends beside its work becomes the work, then the sends."""
        phases = [q for p in self.phases for q in ((replace(p, name=f"{p.name}, work", sends=()), replace(p, name=f"{p.name}, sends", work=())) if p.sends and p.work else (p,))]
        return replace(self, name=f"{self.name}, no overlap", phases=phases)

    # ---- time and memory

    def loads(self, cluster: Cluster, phase: Phase) -> Dict[Tuple[str, int, str], float]:
        """Bytes on every directed port in one phase."""
        out: Dict[Tuple[str, int, str], float] = defaultdict(float)
        for s in phase.sends:
            size = self.bytes_of(s)
            for port in cluster.route(s):
                out[port] += size
        return dict(out)

    def cost(self, cluster: Cluster, rate: Union[float, Rates, Callable[[float], float]], flops_factor: Optional[float] = None) -> Cost:
        """Seconds of one call. ``rate``: achieved attention FLOP/s, a number or a function of the mean keys a query sees. ``flops_factor``: a backward pass runs 2.5 times the
        forward FLOPs, five products for two, since it computes the scores again (arXiv:2407.08608, section 4.1)."""
        if self.ranks != cluster.chips:
            raise ValueError(f"{self.name}: {self.ranks} ranks on {cluster.chips} chips")
        times = 2.5 if self.way == "backward" else 1.0
        times = times if flops_factor is None else flops_factor
        out, by_rank = [], defaultdict(float)
        for phase in self.phases:
            loads = self.loads(cluster, phase)
            worst = max(loads, key=lambda p: cluster.port(p[0]).start_s + loads[p] / cluster.port(p[0]).bytes_per_s, default=None)
            wire_s = 0.0 if worst is None else cluster.port(worst[0]).start_s + loads[worst] / cluster.port(worst[0]).bytes_per_s
            busy, flops = defaultdict(float), defaultdict(float)
            for w in phase.work:
                pairs = self.layer.pairs(w.queries, w.keys)
                f = times * self.layer.flops(pairs, None if w.heads is None else len(w.heads))
                busy[w.rank] += f / (rate(pairs / _count(w.queries)) if callable(rate) else rate) if f else 0.0
                flops[w.rank] += f
                by_rank[w.rank] += f
            work_s = max(busy.values(), default=0.0)
            out.append(PhaseCost(phase.name, max(wire_s, work_s), wire_s, work_s, worst, 0.0 if worst is None else loads[worst], max(flops.values(), default=0.0), loads))
        return Cost(self.name, out, max(by_rank.values(), default=0.0))

    def intensity(self, cluster: Cluster) -> float:
        """FLOPs of the busiest rank for each effective byte: the communication time, every phase by its busiest wire, times the slowest wire's rate."""
        cost = self.cost(cluster, math.inf)
        slow = min((w.bytes_per_s for w in (cluster.link, cluster.nic) if w is not None))
        return cost.flops / (sum(p.wire_s for p in cost.phases) * slow)

    def received(self, tensor: str = "kv") -> List[float]:
        """Bytes of a tensor that reach each rank."""
        out = [0.0] * self.ranks
        for p in self.phases:
            for s in p.sends:
                if s.tensor == tensor:
                    out[s.dst] += self.bytes_of(s)
        return out

    def unread(self) -> List[float]:
        """Bytes of keys and values that reach each rank and that none of its queries sees."""
        grid, out = _Grid(self), []
        got, seen = grid.empty("kv"), grid.empty("kv")
        for s in (s for p in self.phases for s in p.sends if s.tensor == "kv"):
            got[s.dst][grid.box(s)] = True
        for w in (w for p in self.phases for w in p.work):
            k = grid.at(w.keys)
            seen[w.rank][np.ix_(grid.rows("kv", self.kv_heads(w.heads)), k[grid.seen(k, grid.at(w.queries), self.layer.reach)])] = True
        each = self.layer.size("kv", grid.unit, grid.step["kv"])
        return [float((got[r] & ~seen[r]).sum() * each) for r in range(self.ranks)]

    def crossings(self, cluster: Cluster) -> Dict[str, float]:
        """Bytes sent between nodes, and how many of them had already been sent to that node."""
        seen, total, again = set(), 0.0, 0.0
        for p in self.phases:
            for s in p.sends:
                if cluster.node(s.src) != cluster.node(s.dst):
                    size, key = self.bytes_of(s), (s.tensor, repr(s.tokens), repr(s.heads), cluster.node(s.dst) if s.tensor not in SUMS else (s.src, s.dst))
                    total, again = total + size, again + (size if key in seen else 0.0)
                    seen.add(key)
        return {"bytes": total, "sent_again_to_the_same_node": again}

    def memory(self, keep: bool = False) -> List[float]:
        """The most bytes each rank holds at once for tokens it does not own: copies it received, from arrival to last use, and outputs or gradients it computed for others, until sent.
        ``keep``: received copies stay to the end, as when the backward pass reuses them. The rank's own tokens and a library's buffers are not counted."""
        end = len(self.phases)
        items: Dict[Tuple[int, str], Dict[Any, List[float]]] = defaultdict(dict)      # (tokens, heads) -> [born, last use, bytes]
        for s in self.kept:
            items[s.dst, s.tensor][s.tokens, s.heads] = [0, end - 1, self.bytes_of(s)]
        made = {"q": "dq", "kv": "dkv"} if self.way == "backward" else {"q": "out"}

        def used(rank, tensor, tokens, heads, i):
            hit = [(k, v) for k, v in items[rank, tensor].items() if _touch(k[0], tokens) and (k[1] is None or heads is None or _touch(k[1], heads))]
            for _, v in hit:
                v[1] = max(v[1], i)
            return hit
        for i, p in enumerate(self.phases):
            for s in p.sends:
                used(s.src, s.tensor, s.tokens, s.heads, i)
            for w in p.work:
                for tensor, tokens, heads in (("q", w.queries, w.heads), ("kv", w.keys, self.kv_heads(w.heads))):
                    for (t, h), v in used(w.rank, tensor, tokens, heads, i):
                        if tensor in made:
                            items[w.rank, made[tensor]].setdefault((t, h), [i, i, v[2]])
            for s in p.sends:
                items[s.dst, s.tensor].setdefault((s.tokens, s.heads), [i, i, self.bytes_of(s)])
        out = np.zeros((self.ranks, end))
        for (rank, tensor), rows in items.items():
            for (tokens, _), (born, last, size) in rows.items():
                if tensor in SUMS and _within(tokens, self.owners[rank]):
                    continue                                        # added into the owner's own sum
                out[rank, int(born):(end if keep and tensor in FORWARD[:2] else int(last) + 1)] += size
        return [float(x) for x in out.max(1)]


@lru_cache(maxsize=4096)
def _pairs(queries: Tokens, keys: Tokens, reach: int) -> int:
    q, k = positions(queries), positions(keys)
    return int((np.searchsorted(k, q, "right") - np.searchsorted(k, q - reach, "left")).sum())


def _count(tokens: Tokens) -> int:
    return len(tokens) if isinstance(tokens, range) else sum(map(len, tokens))


def _touch(a: Tokens, b: Tokens) -> bool:
    """Whether two sets of tokens share one."""
    return any(_meet(x, y) for x in ((a,) if isinstance(a, range) else a) for y in ((b,) if isinstance(b, range) else b))


@lru_cache(maxsize=65536)
def _meet(x: range, y: range) -> bool:
    if not len(x) or not len(y):
        return False
    low, high = max(x[0], y[0]), min(x[-1], y[-1])
    if low > high:
        return False
    if x.step == y.step == 1:
        return True
    common = math.gcd(x.step, y.step)
    if (x[0] - y[0]) % common:
        return False
    at = next(v for v in range(x[0], x[0] + x.step * (y.step // common), x.step) if (v - y[0]) % y.step == 0)      # one shared residue, then steps of the least common multiple
    every = x.step * y.step // common
    return at + -(-(low - at) // every) * every <= high


def _within(a: Tokens, b: Tokens) -> bool:
    if isinstance(a, range) and isinstance(b, range) and a.step == b.step == 1:
        return b.start <= a.start and a.stop <= b.stop
    return bool(np.isin(positions(a), positions(b)).all())


def _inside(where: np.ndarray, size: int, name: str) -> np.ndarray:
    if len(where) and (where[0] < 0 or where[-1] >= size):
        raise ValueError(f"{name}: tokens run from 0 to {size - 1}, not to {int(where[-1]) if where[-1] >= size else int(where[0])}")
    return where


class _Grid:
    """Token positions in units of the greatest step that every boundary of the schedule shares, so that a check of a million tokens looks at a thousand."""

    def __init__(self, plan: Schedule):
        layer, sets = plan.layer, list(plan.owners)
        for p in plan.phases:
            sets += [s.tokens for s in p.sends] + [t for w in p.work for t in (w.queries, w.keys)]
        sets += [s.tokens for s in plan.kept]
        unit = layer.tokens if layer.window is None else math.gcd(layer.tokens, layer.window)
        for part in {p for t in sets for p in ((t,) if isinstance(t, range) else t)}:
            unit = 1 if part.step != 1 else math.gcd(unit, part.start, part.stop)
            if unit == 1:
                break
        self.plan, self.unit, self.size = plan, unit, layer.tokens // unit
        self.step = {"q": layer.heads, "kv": layer.kv_heads}
        sends, work = [s for p in plan.phases for s in p.sends] + list(plan.kept), [w for p in plan.phases for w in p.work]
        for kind, spans in (("q", [s.heads for s in sends if s.tensor not in ("kv", "dkv")] + [w.heads for w in work]),
                            ("kv", [s.heads for s in sends if s.tensor in ("kv", "dkv")] + [plan.kv_heads(w.heads) for w in work])):
            for h in {h for h in spans if h is not None}:
                self.step[kind] = math.gcd(self.step[kind], h.start, h.stop) if h.step == 1 else 1
        self.own = [self.at(t) for t in plan.owners]
        self.mine = np.zeros((plan.ranks, self.size), bool)
        for r, where in enumerate(self.own):
            self.mine[r][where] = True

    def at(self, tokens: Tokens) -> np.ndarray:
        parts = (tokens,) if isinstance(tokens, range) else tuple(tokens)
        if self.unit > 1:
            parts = tuple(range(p.start // self.unit, p.stop // self.unit) for p in parts)
        return _inside(positions(parts if len(parts) != 1 else parts[0]), self.size, self.plan.name)

    def token(self, where: int) -> int:
        return int(where) * self.unit

    def seen(self, keys: np.ndarray, queries: np.ndarray, reach: int) -> np.ndarray:
        """Which keys at least one of the queries may see."""
        # The unit that starts exactly ``reach`` before a query's unit is seen by that unit's first query.
        u = self.unit
        i = np.searchsorted(queries, keys, "left")                     # the first query at or after the key
        after = queries[np.minimum(i, len(queries) - 1)]
        # The farthest key a query q in unit Q sees is q - reach, and q runs from Q u; a key unit K ends at K u + u - 1.
        return (i < len(queries)) & (after * u - reach <= keys * u + u - 1)

    def head_units(self, tensor: str) -> int:
        return self.plan.layer.head_count(tensor) // self.step["kv" if tensor in ("kv", "dkv") else "q"]

    def rows(self, tensor: str, heads: Optional[range]) -> np.ndarray:
        heads, step = self.plan._heads(tensor, heads), self.step["kv" if tensor in ("kv", "dkv") else "q"]
        return np.array(heads) if step == 1 else np.arange(heads.start // step, heads.stop // step)

    def empty(self, tensor: str) -> np.ndarray:
        return np.zeros((self.plan.ranks, self.head_units(tensor), self.size), bool)

    def empty_parts(self, tensor: str) -> np.ndarray:
        return np.zeros((self.plan.ranks, self.plan.ranks, self.head_units(tensor), self.size), bool)

    def box(self, send: Send):
        """An index of the send's heads and tokens."""
        heads, where = self.rows(send.tensor, send.heads), self.at(send.tokens)
        solid = lambda a: slice(int(a[0]), int(a[-1]) + 1) if len(a) and int(a[-1]) - int(a[0]) + 1 == len(a) else None
        h, w = solid(heads), solid(where)
        return (h, w) if h is not None and w is not None else (h, where) if h is not None else (heads, w) if w is not None else np.ix_(heads, where)


__all__ = ["Attend", "Attention", "Cluster", "Cost", "Phase", "Rates", "Schedule", "Send", "Wire", "positions"]

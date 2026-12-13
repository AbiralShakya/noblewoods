"""Decode fetch stream of a compressed-key sparse attention indexer.

The selection rule follows the Hugging Face reference implementation of Qwen4
sparse attention, ``transformers/models/qwen4_moe/modeling_qwen4_moe.py`` at
commit 2b15259ebc1d85032c9b0e8b80a18e71e7199dcc: ``Qwen4MoeTextQSAIndexer.forward``,
``prepare_compression_groups``, ``select_compression_indices`` and
``select_topk_indices``. For one decode query at context ``S`` the layer

1. writes the new token's K and V rows to the cache (``cache.update`` runs before
   the indexer); every ``compress_ratio``-th token completes a group whose
   mean-pooled key is written once to the compressed-key cache,
2. scores all ``S // compress_ratio`` complete groups. Each compressed key has
   ``indexer_kv_heads x indexer_head_dim`` elements, and the scores are the ReLU
   scores summed over the indexer heads,
3. keeps the ``indexer_budget // compress_ratio`` highest-scoring complete groups
   (``torch.topk``; incomplete groups are masked to ``-inf``), expands each to its
   ``compress_ratio`` token positions and appends the ``S % compress_ratio``
   unfinished tail tokens outside the budget.

Attention then reads K and V at exactly those positions for every KV head.

The scores depend on the model's hidden states. Without a recorded trace this
module takes a selection model, an assumption that supplies stand-in scores to
the same top-k rule. ``local_fraction = 0`` draws independent uniform scores at
every step. ``local_fraction = 1`` ranks complete groups by recency, which
selects a sliding window. Intermediate values give that share of the group
budget to the most recent groups and draw the rest uniformly.

The stream uses the reference cache layout, ``[kv_heads, positions, head_dim]``
per K and V tensor (``DynamicCache`` stores ``[batch, heads, seq, dim]``), and
``[positions // compress_ratio, indexer_kv_heads * indexer_head_dim]`` for the
compressed keys. The ``compress_ratio - 1`` uncompressed indexer keys of the
unfinished group and their rotary phases are a fixed per-layer state that is
not in the stream.
"""
from dataclasses import dataclass
from math import ceil

from noblewoods.cache_stream import Affine, Repeat, Scan
from noblewoods.dram_timing import BITS_PER_BYTE
from noblewoods.ir import FORMAT_BITS

REFERENCE = ("transformers models/qwen4_moe/modeling_qwen4_moe.py at 2b15259ebc1d85032c9b0e8b80a18e71e7199dcc: "
             "Qwen4MoeTextQSAIndexer.forward, select_compression_indices, select_topk_indices")


@dataclass(frozen=True)
class SparseKVGeometry:
    """Per-layer cache shapes of the sparse attention layers of one sequence."""
    layers: int
    kv_heads: int
    head_dim: int
    kv_bytes: int
    index_kv_heads: int
    index_head_dim: int
    index_bytes: int
    compress_ratio: int
    budget_tokens: int

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"sparse_kv.{name}: expected a positive integer")
        if self.budget_tokens < self.compress_ratio:
            raise ValueError("sparse_kv.budget_tokens: must hold at least one compressed group")

    @classmethod
    def from_model(cls, model, kv_fmt=None):
        """Read the geometry from a parsed model config's sparse-indexed attention layers."""
        specs = [layer.mixer for layer in model.layers
                 if getattr(layer.mixer, "kind", None) == "sparse_indexed" and layer.mixer.indexer is not None]
        if not specs:
            raise ValueError("model: no sparse-indexed attention layer")
        if len({(spec.n_kv_heads, spec.head_dim, spec.indexer) for spec in specs}) != 1:
            raise ValueError("model: sparse attention layers differ in shape")
        spec, fmt = specs[0], kv_fmt or model.weight_dtype
        bits = FORMAT_BITS.get(fmt)
        if bits is None or bits % BITS_PER_BYTE:
            raise ValueError(f"sparse_kv.kv_fmt: {fmt!r} is not a whole-byte format")
        index = spec.indexer
        return cls(len(specs), spec.n_kv_heads, spec.head_dim, int(bits) // BITS_PER_BYTE, index.n_kv_heads, index.head_dim,
                   int(bits) // BITS_PER_BYTE, index.compress_ratio, index.budget_tokens)

    @property
    def row_bytes(self):
        """One position of one KV head in the K or the V tensor."""
        return self.head_dim * self.kv_bytes

    @property
    def token_bytes(self):
        """K and V of one position over all KV heads."""
        return 2 * self.kv_heads * self.row_bytes

    @property
    def group_key_bytes(self):
        return self.index_kv_heads * self.index_head_dim * self.index_bytes

    @property
    def group_budget(self):
        return self.budget_tokens // self.compress_ratio

    def footprint_bytes(self, context):
        """Resident K, V and compressed keys of all sparse layers at ``context`` positions."""
        return self.layers * (context * self.token_bytes + context // self.compress_ratio * self.group_key_bytes)


def select_groups(scores, budget_tokens, compress_ratio):
    """Complete groups kept by the reference top-k rule, in ascending order.

    ``scores`` holds one value per complete group. Ties keep the lower group
    index first, as the reference's deterministic stable descending sort does.
    """
    k = min(budget_tokens // compress_ratio, len(scores))
    ranked = sorted(range(len(scores)), key=lambda group: -scores[group])
    return tuple(sorted(ranked[:k]))


def selected_positions(groups, context, compress_ratio):
    """Token positions attention reads: the selected groups and the unfinished tail."""
    complete = context // compress_ratio
    tokens = [group * compress_ratio + offset for group in groups for offset in range(compress_ratio)]
    return tuple(tokens + list(range(complete * compress_ratio, context)))


@dataclass(frozen=True)
class SelectionModel:
    """Stand-in indexer scores for the reference top-k rule (an assumption, not a measurement)."""
    local_fraction: float

    def __post_init__(self):
        if type(self.local_fraction) not in (int, float) or not 0 <= self.local_fraction <= 1:
            raise ValueError("sparse_kv.local_fraction: expected a number from 0 to 1")

    @property
    def label(self):
        if self.local_fraction == 0:
            return "uniform"
        if self.local_fraction == 1:
            return "recent window"
        return f"{self.local_fraction:g} recent"

    def scores(self, complete, group_budget, rng):
        """Uniform scores in [0, 1), with the most recent local share raised above all of them."""
        values = list(rng.random(complete)) if complete else []
        local = min(complete, round(self.local_fraction * group_budget))
        for group in range(complete - local, complete):
            values[group] = 2.0 + group
        return values


@dataclass(frozen=True)
class RecordedSelection:
    """Selections recorded from the reference indexer: ``windows[context][layer][step]`` group ids.

    Step ``s`` of a window ending at ``context`` is the query at context ``context - steps + 1 + s``.
    """
    label: str
    windows: dict
    local_fraction: None = None

    def groups(self, layer, context):
        for end, window in self.windows.items():
            steps = len(window[layer])
            if end - steps < context <= end:
                return tuple(int(g) for g in window[layer][context - end + steps - 1] if g >= 0)
        raise ValueError(f"sparse_kv: no recorded selection for context {context}")


def tensor_names(layer):
    return f"sparse{layer}.k", f"sparse{layer}.v", f"sparse{layer}.index_k"


def extents(geometry, positions):
    """Allocation of each layer's K, V and compressed keys for ``positions`` cached tokens."""
    sizes = {}
    for layer in range(geometry.layers):
        k, v, index = tensor_names(layer)
        sizes[k] = sizes[v] = geometry.kv_heads * positions * geometry.row_bytes
        sizes[index] = ceil(positions / geometry.compress_ratio) * geometry.group_key_bytes
    return sizes


def _runs(positions):
    """Maximal runs of consecutive positions as (first, count)."""
    runs = []
    for position in positions:
        if runs and runs[-1][0] + runs[-1][1] == position:
            runs[-1][1] += 1
        else:
            runs.append([position, 1])
    return [tuple(run) for run in runs]


def decode_step(geometry, context, selections, positions):
    """Ordered scans of one decode query at ``context`` tokens (the new token included).

    ``selections`` gives the selected complete groups of each layer and
    ``positions`` the allocated cache length. Each layer appends the new K and V
    rows, writes a compressed key when the group completes, scans all complete
    compressed keys and then reads K and V of every selected position for all
    KV heads, coalescing consecutive positions.
    """
    if not 0 < context <= positions:
        raise ValueError("sparse_kv: context must lie within the allocated positions")
    if len(selections) != geometry.layers:
        raise ValueError("sparse_kv: one selection per sparse layer is required")
    g, r = geometry, geometry.compress_ratio
    head_stride = positions * g.row_bytes
    complete = context // r
    program = []
    for layer, groups in enumerate(selections):
        k, v, index = tensor_names(layer)
        new = (context - 1) * g.row_bytes
        for tensor in (k, v):
            program.append(Repeat(g.kv_heads, (Scan(tensor, Affine(new, (head_stride,)), g.row_bytes, write=True),)))
        if context % r == 0:
            program.append(Scan(index, Affine((complete - 1) * g.group_key_bytes), g.group_key_bytes, write=True))
        if complete:
            program.append(Scan(index, Affine(0), complete * g.group_key_bytes))
        if any(not 0 <= group < complete for group in groups) or len(set(groups)) != len(groups):
            raise ValueError("sparse_kv: selections must name distinct complete groups")
        for first, count in _runs(selected_positions(groups, context, r)):
            for tensor in (k, v):
                program.append(Repeat(g.kv_heads, (
                    Scan(tensor, Affine(first * g.row_bytes, (head_stride,)), count * g.row_bytes),)))
    return tuple(program)


def decode_stream(geometry, model, context, steps, rng):
    """``steps`` consecutive decode queries ending at ``context``; returns (programs, positions)."""
    if type(steps) is not int or steps < 1 or context - steps + 1 < 1:
        raise ValueError("sparse_kv: steps must be a positive count within the context")
    positions = ceil(context / geometry.compress_ratio) * geometry.compress_ratio
    programs = []
    for current in range(context - steps + 1, context + 1):
        complete = current // geometry.compress_ratio
        if isinstance(model, RecordedSelection):
            selections = [model.groups(layer, current) for layer in range(geometry.layers)]
        else:
            selections = [select_groups(model.scores(complete, geometry.group_budget, rng),
                                        geometry.budget_tokens, geometry.compress_ratio)
                          for _ in range(geometry.layers)]
        programs.append(decode_step(geometry, current, selections, positions))
    return programs, positions


def expand(program):
    """Byte spans of a program in issue order: (tensor, offset, bytes, write)."""
    def visit(nodes, indices):
        for node in nodes:
            if isinstance(node, Repeat):
                for index in range(node.count):
                    yield from visit(node.body, (*indices, index))
                continue
            if node.bits:
                raise ValueError("sparse_kv: packed bit spans are not part of this stream")
            offset = node.start.constant + sum(c * i for c, i in zip(node.start.coefficients, indices))
            yield node.tensor, offset, node.nbytes, node.write
    return visit(program, ())


def span_bytes(program):
    """Read and write bytes of each tensor in a program."""
    totals = {}
    for tensor, _, size, write in expand(program):
        read, written = totals.get(tensor, (0, 0))
        totals[tensor] = (read, written + size) if write else (read + size, written)
    return totals

"""Workload IR: the one contract between workload builders and the evaluator.

A ``Workload`` is one *step* (a decode step for ``batch`` sequences, a prefill
of ``batch x seq_len`` tokens, or one training step) expressed as a list of
``Op`` records. Every byte an op moves is attributed to a named ``Tensor`` with
an explicit class, format and size, so the evaluator never infers meaning from
op names, and the residency planner can decide which memory level each tensor
lives in.

Rules
-----
* Byte counts are per step, already multiplied by batch / tokens / layers as
  appropriate. Builders own the model math; the evaluator owns the hardware.
* ``Tensor.bytes`` is the tensor's *resident* size (what must be stored
  somewhere). ``Access.read_bytes`` / ``write_bytes`` is the traffic this op
  causes. A weight read once per step has ``read_bytes == bytes``; a KV cache
  scanned by an indexer may read only part of it.
* Tensors are identified by ``Tensor.name``. The same tensor may be accessed by
  several ops (e.g. a looped layer re-reading its weights); the planner sums
  residency once and traffic per access.
* FLOPs count multiply-adds as 2 FLOPs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
import math
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Tuple

TensorClass = Literal[
    "weight",
    "embedding_table",   # gathered rows only (embeddings, n-gram/engram tables)
    "kv_cache",
    "recurrent_state",   # DeltaNet / SSM state
    "activation",
    "gradient",
    "optimizer_state",
    "master_weight",
]

NumberFormat = Literal[
    "fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2", "mxfp8", "nvfp4", "mxfp4", "int32", "int8", "int4",
    "int64",
]

# Storage bits per element, including block-scale overhead where the format has one.
FORMAT_BITS: Dict[str, float] = {
    "fp64": 64.0,
    "fp32": 32.0,
    "bf16": 16.0,
    "fp16": 16.0,
    "fp8_e4m3": 8.0,
    "fp8_e5m2": 8.0,
    "mxfp8": 8.0 + 8.0 / 32.0,   # E8M0 scale per 32 elements
    "nvfp4": 4.0 + 8.0 / 16.0,   # FP8 E4M3 scale per 16 elements (+ negligible per-tensor FP32)
    "mxfp4": 4.0 + 8.0 / 32.0,
    "int32": 32.0,   # integer accumulators (int8 MACs accumulate in int32)
    "int24": 24.0,   # narrower accumulators, as many edge and research chips have
    "int8": 8.0,
    "int4": 4.0,
    "int64": 64.0,   # token IDs and labels
}

OpKind = Literal["matmul", "vector", "gather", "collective"]

# What a vector op actually does, so each unit can be charged its own rate per class
# (CUDA cores, a TPU VPU, a special-function unit for exp, a reduction tree...).
# "recip" is a reciprocal 1/x (the 1/(1 + exp(-x)) of sigmoid and SiLU); a unit without a reciprocal rate or energy
# runs it as a divide (CLASS_FALLBACK), so it costs exactly what "div" cost before it existed.
VectorClass = Literal["fma", "add", "mul", "exp", "rsqrt", "div", "recip", "compare", "reduce", "convert", "rotate"]
CLASS_FALLBACK = {"recip": "div"}
Phase = Literal["prefill", "decode", "train", "train_fwd", "train_bwd", "optimizer"]  # "train" = a full step


def format_bytes(numel: float, fmt: str) -> float:
    """Bytes to store ``numel`` elements in ``fmt`` (block scales included)."""
    return numel * FORMAT_BITS[fmt] / 8.0


@dataclass(frozen=True)
class Tensor:
    name: str
    cls: TensorClass
    bytes: float
    fmt: str
    # True when one copy serves every sequence in the batch (weights); False when
    # each sequence has its own (KV cache, recurrent state, activations).
    shared_across_batch: bool = True
    # Transient tensors (attention scores, MLP intermediates) only exist inside a
    # fusion group: when their producer and consumers share ``Op.fusion_group`` and
    # the hardware fuses that pattern, they never leave the nearest level.
    transient: bool = False
    # Private inference workspace. A complete overwrite starts a new value;
    # callers retain any externally consumed output in a separate allocation.
    scratch: bool = False
    kv_page_range: tuple[int, int] | None = None
    expert_shard: tuple[str, int] | None = None
    address_index: bool = False
    rotary_position_range: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if type(self.address_index) is not bool or (self.address_index and self.fmt not in ("int32", "int64")):
            raise ValueError("tensor address_index requires a boolean and integer index storage")
        if type(self.scratch) is not bool or (self.scratch and self.cls != "activation"):
            raise ValueError("tensor scratch must be a boolean and applies only to activations")
        if self.kv_page_range is not None:
            interval = self.kv_page_range
            if (self.cls != "kv_cache" or not isinstance(interval, (tuple, list)) or len(interval) != 2
                    or any(type(index) is not int for index in interval) or not 0 <= interval[0] < interval[1]):
                raise ValueError("tensor kv_page_range must give a nonempty half-open KV interval")
            object.__setattr__(self, "kv_page_range", tuple(interval))
        if self.expert_shard is not None:
            shard = self.expert_shard
            if (not isinstance(shard, (tuple, list)) or len(shard) != 2 or not isinstance(shard[0], str)
                    or not shard[0] or type(shard[1]) is not int or shard[1] < 0):
                raise ValueError("tensor expert_shard must give a layer and a nonnegative expert index")
            object.__setattr__(self, "expert_shard", tuple(shard))
        if self.rotary_position_range is not None:
            span = self.rotary_position_range
            if (self.cls != "weight" or not isinstance(span, (list, tuple)) or len(span) != 2
                or any(type(index) is not int for index in span) or not 0 <= span[0] < span[1]):
                raise ValueError("tensor rotary_position_range must give a nonempty coefficient interval")
            object.__setattr__(self, "rotary_position_range", tuple(span))


@dataclass(frozen=True)
class Access:
    tensor: Tensor
    read_bytes: float = 0.0
    write_bytes: float = 0.0
    # Bytes of this operand the op's compute consumes when another op (a gather) moved them; that op holds the
    # traffic, counted once. None = read_bytes. Mappers use it for operand roles and re-streaming;
    # residency and traffic totals use read_bytes / write_bytes only.
    operand_bytes: Optional[float] = None


@dataclass(frozen=True)
class AddressSpan:
    """Ordered accesses to a named allocation at the mapped memory boundary."""
    tensor: str
    offset_bytes: int
    size_bytes: int
    direction: Literal["read", "write"]
    count: int = 1
    stride_bytes: int = 0

    def __post_init__(self):
        if not isinstance(self.tensor, str) or not self.tensor or self.direction not in ("read", "write"):
            raise ValueError("ordered_spans needs a tensor name and read or write direction")
        for name, minimum in (("offset_bytes", 0), ("size_bytes", 1), ("count", 1), ("stride_bytes", None)):
            value = getattr(self, name)
            if type(value) is not int or (minimum is not None and value < minimum):
                raise ValueError(f"ordered_spans.{name}: invalid integer byte offset, size, stride or repeat count")


def ordered_spans(raw):
    if not isinstance(raw, list) or any(not isinstance(row, dict) for row in raw):
        raise ValueError("ordered_spans: expected a list of span mappings")
    try:
        return tuple(AddressSpan(**row) for row in raw)
    except TypeError as error:
        raise ValueError(f"ordered_spans: {error}") from error


def renamed_spans(op, names):
    """The op's declared addresses after its tensors take the ``names`` they map to."""
    return tuple(replace(span, tensor=names.get(span.tensor, span.tensor)) for span in op.ordered_spans)


@dataclass(frozen=True)
class SoftmaxReduction:
    """Stable max and sum reductions over the key index of each query and head.

    Causal keys satisfy key <= query + query_offset, with zero-based indices.
    key_extent can preserve the full key domain when an op table reports the
    average visible width. key_offset is the absolute position of the first
    stored key, including a window rebased to its oldest retained slot. A
    packed cache stores disjoint key and value views. Each KV head serves
    query_heads_per_kv query heads.
    """
    mask: Literal["none", "causal", "sliding"] = "none"
    query_offset: int = 0
    key_extent: Optional[int] = None
    kv_layout: Literal["separate", "packed"] = "separate"
    working_fmt: Optional[NumberFormat] = None
    query_heads_per_kv: int = 1
    window: Optional[int] = None
    key_offset: int = 0
    key_ranges: Tuple[Tuple[str, int, int], ...] = ()
    queries_per_head: Optional[int] = None

    def key_interval(self, query: int, keys: int) -> Tuple[int, int]:
        """Half-open range of local key indices visible to the query."""
        if self.mask == "none":
            return 0, keys
        stop = query + self.query_offset - self.key_offset + 1
        start = max(0, stop - self.window) if self.window else 0
        return min(keys, start), min(keys, stop)

    def __post_init__(self):
        if self.mask not in ("none", "causal", "sliding") or type(self.query_offset) is not int or self.query_offset < 0:
            raise ValueError("softmax_reduction needs mask 'none', 'causal', or 'sliding' and a nonnegative integer query_offset")
        if type(self.query_heads_per_kv) is not int or self.query_heads_per_kv < 1:
            raise ValueError("softmax_reduction.query_heads_per_kv must be a positive integer")
        if type(self.key_offset) is not int or self.key_offset < 0 or self.key_offset > self.query_offset:
            raise ValueError("softmax_reduction.key_offset must be between zero and query_offset")
        if self.mask == "sliding":
            if type(self.window) is not int or self.window < 1:
                raise ValueError("sliding softmax_reduction needs a positive integer window")
        elif self.window is not None:
            raise ValueError("softmax_reduction.window applies only to sliding masks")
        if self.mask == "none" and self.query_offset:
            raise ValueError("softmax_reduction.query_offset applies only to a causal mask")
        if self.key_extent is not None and (type(self.key_extent) is not int or self.key_extent < 1):
            raise ValueError("softmax_reduction.key_extent must be a positive integer")
        if self.queries_per_head is not None and (type(self.queries_per_head) is not int or self.queries_per_head < 1):
            raise ValueError("softmax_reduction.queries_per_head must be a positive integer")
        if self.kv_layout not in ("separate", "packed"):
            raise ValueError("softmax_reduction.kv_layout must be 'separate' or 'packed'")
        if not isinstance(self.key_ranges, (tuple, list)):
            raise ValueError("softmax_reduction.key_ranges must be a sequence of named key ranges")
        end = 0
        ranges = []
        for span in self.key_ranges:
            if not isinstance(span, (tuple, list)) or len(span) != 3:
                raise ValueError("softmax_reduction.key_ranges needs [name, start, stop] entries")
            name, start, stop = span
            if (not isinstance(name, str) or not name or type(start) is not int or type(stop) is not int
                    or start != end or stop <= start):
                raise ValueError("softmax_reduction.key_ranges must cover contiguous nonempty extents from zero")
            ranges.append((name, start, stop))
            end = stop
        if ranges and (self.kv_layout != "packed" or self.key_extent != end):
            raise ValueError("softmax_reduction.key_ranges must cover the whole packed key extent")
        object.__setattr__(self, "key_ranges", tuple(ranges))
        if self.working_fmt is not None and (not isinstance(self.working_fmt, str) or self.working_fmt not in FORMAT_BITS):
            raise ValueError("softmax_reduction.working_fmt must name a number format")


@dataclass(frozen=True)
class VectorAccess:
    """A directional vector operand with explicit indexing over rows and columns."""

    index: int
    direction: Literal["read", "write"]
    projection: Literal["m", "n", "mn", "scalar"]
    values_per_index: int = 1
    offset_bytes: int = 0
    group_indices: Optional[int] = None
    group_stride_bytes: Optional[int] = None
    wrap_bytes: Optional[int] = None
    value_stride_bytes: Optional[int] = None
    packed_fmt: Optional[str] = None
    group_offsets_bytes: Optional[tuple[int, ...]] = None

    def __post_init__(self):
        if type(self.index) is not int or self.index < 0:
            raise ValueError("vector_accesses.index must be a nonnegative access index")
        if self.direction not in ("read", "write") or self.projection not in ("m", "n", "mn", "scalar"):
            raise ValueError("vector_accesses needs a read or write direction and a projection of m, n, mn or scalar")
        if self.packed_fmt is not None and (
            self.direction != "read" or not isinstance(self.packed_fmt, str) or self.packed_fmt not in FORMAT_BITS
        ):
            raise ValueError("vector_accesses.packed_fmt needs a supported read view format")
        if type(self.values_per_index) is not int or self.values_per_index < 1:
            raise ValueError("vector_accesses.values_per_index must be a positive integer")
        if type(self.offset_bytes) is not int or self.offset_bytes < 0:
            raise ValueError("vector_accesses.offset_bytes must be a nonnegative integer")
        if (self.group_indices is None) != (self.group_stride_bytes is None):
            raise ValueError("vector_accesses needs both group_indices and group_stride_bytes for a grouped view")
        if self.group_indices is not None and (type(self.group_indices) is not int or self.group_indices < 1
            or type(self.group_stride_bytes) is not int or self.group_stride_bytes < 0):
            raise ValueError("vector_accesses needs positive group_indices and nonnegative group_stride_bytes")
        if self.group_offsets_bytes is not None:
            offsets = self.group_offsets_bytes
            if (self.group_indices is None or not isinstance(offsets, (tuple, list)) or not offsets
                or any(type(value) is not int or value < 0 for value in offsets)
                or self.wrap_bytes is not None or self.value_stride_bytes is not None):
                raise ValueError("vector_accesses.group_offsets_bytes needs grouped nonnegative offsets without a wrap or lane stride")
            object.__setattr__(self, "group_offsets_bytes", tuple(offsets))
        if self.wrap_bytes is not None and (type(self.wrap_bytes) is not int or self.wrap_bytes <= self.offset_bytes):
            raise ValueError("vector_accesses.wrap_bytes must be an integer greater than offset_bytes")
        if self.value_stride_bytes is not None and (
            type(self.value_stride_bytes) is not int or self.value_stride_bytes < 1
            or self.values_per_index < 2 or self.group_indices != 1 or self.wrap_bytes is not None
        ):
            raise ValueError("vector_accesses.value_stride_bytes needs a fixed group per index, multiple values and no wrap")

    def byte_ranges(self, points, packed_bytes):
        """Contiguous physical ranges visited in projected index order."""
        if self.value_stride_bytes is not None:
            item = packed_bytes / self.values_per_index
            if not item.is_integer() or self.value_stride_bytes < item:
                raise ValueError("vector_accesses.value_stride_bytes overlaps or splits packed values")
            span = (self.values_per_index - 1) * self.value_stride_bytes + item
            if self.direction == "write" and points > 1 and self.group_stride_bytes < span:
                raise ValueError("vector_accesses write groups overlap in their backing allocation")
            if self.value_stride_bytes != item:
                return tuple((self.offset_bytes + index * self.group_stride_bytes + lane * self.value_stride_bytes, item)
                             for index in range(points) for lane in range(self.values_per_index))
            if self.group_stride_bytes == packed_bytes:
                return ((self.offset_bytes, points * packed_bytes),)
        if self.group_indices is None and self.wrap_bytes is None:
            return ((self.offset_bytes, points * packed_bytes),)
        if not float(packed_bytes).is_integer():
            raise ValueError("grouped and wrapped vector accesses need whole-byte packed indexes")
        group = self.group_indices or points
        full, tail = divmod(points, group)
        if self.wrap_bytes is not None and (self.wrap_bytes % packed_bytes or self.offset_bytes % packed_bytes
            or min(group, points) * packed_bytes > self.wrap_bytes):
            raise ValueError("vector_accesses.wrap_bytes must cover a whole group of packed indexes")
        ranges = []
        for index in range(full + bool(tail)):
            length = (tail if index == full else group) * packed_bytes
            if self.group_offsets_bytes is None:
                base = index * (self.group_stride_bytes or 0)
            else:
                row, block = divmod(index, len(self.group_offsets_bytes))
                base = row * self.group_stride_bytes + self.group_offsets_bytes[block]
            first = min(length, self.wrap_bytes - self.offset_bytes) if self.wrap_bytes is not None else length
            ranges.append((base + self.offset_bytes, first))
            if first < length:
                ranges.append((base, length - first))
        if self.direction == "write":
            ordered = sorted(ranges)
            if any(start + size > end for (start, size), (end, _) in zip(ordered, ordered[1:])):
                raise ValueError("vector_accesses write groups overlap in their backing allocation")
        return tuple(ranges)


@dataclass(frozen=True)
class RankExchange:
    """Directed payload bytes for a collective, including local copies on the diagonal."""

    bytes_by_pair: Mapping[Tuple[int, int], float]


@dataclass(frozen=True)
class RotaryTable:
    """A model input containing one cosine/sine pair per rotated pair and position."""

    heads: Tuple[int, ...]
    positions: int
    first_position: int
    queries_per_sequence: int

    def __post_init__(self):
        if (not self.heads or any(type(count) is not int or count < 1 for count in self.heads)
            or type(self.positions) is not int or self.positions < 1
            or type(self.first_position) is not int or self.first_position < 0
            or type(self.queries_per_sequence) is not int or self.queries_per_sequence < 1
            or self.first_position + self.queries_per_sequence > self.positions):
            raise ValueError("rotary_table needs positive head counts and a query interval within its positions")


@dataclass(frozen=True)
class Op:
    name: str
    kind: OpKind
    phase: Phase
    flops: float
    compute_fmt: str
    accesses: Tuple[Access, ...] = ()
    # GEMM shape for the mapper (C[m,n] += A[m,k] B[k,n]); m is the token/batch dim.
    # ``count`` identical GEMMs of this shape (e.g. heads, experts) make up the op.
    # For kind == "vector": m = rows, n = row length (the reduced dimension for
    # softmax/norms), count = independent instances; k unused.
    m: int = 0
    n: int = 0
    k: int = 0
    count: int = 1
    layer: Optional[int] = None
    # For kind == "vector": element-operations by class, as TOTALS for the whole op
    # (all rows x all instances), e.g. softmax over R rows of S scores =
    # {"compare": R*S, "add": R*S, "exp": R*S, "reduce": R*S, "div": R*S}, or with the normalization as one
    # reciprocal per row and a multiply per score (the model builder's attention softmax): "div": R, "mul": R*S.
    # Use m = R (rows) and n = S (row length) so backends can model the reduction.
    vector_ops: Dict[str, float] = field(default_factory=dict)
    # For kind == "gather": rows fetched and bytes per row (data-dependent addressing:
    # embeddings, MoE expert weights, n-gram tables, sparse-attention top-k KV).
    gather_rows: float = 0.0
    gather_row_bytes: float = 0.0
    # Opaque identity shared by the members of one candidate kernel.
    fusion_group: Optional[str] = None
    # Names of ops this one must wait for (empty = previous op in list order).
    deps: Tuple[str, ...] = ()
    # For kind == "collective": bytes each participant sends, and the pattern.
    collective: Optional[Literal["all_reduce", "all_gather", "reduce_scatter", "all_to_all", "p2p"]] = None
    # Per-participant buffer size in bytes, using nccl-tests' convention for "size":
    # all_reduce = the buffer; all_gather = the OUTPUT (gathered) buffer; reduce_scatter =
    # the INPUT buffer; all_to_all = the send buffer; p2p = the message.
    collective_bytes: float = 0.0

    softmax_reduction: Optional[SoftmaxReduction] = None
    # A vector conversion can feed a projection operand without a resident
    # intermediate. An epilogue declares how it consumes the projection.
    projection_operand: Optional[Literal["A", "B"]] = None
    projection_epilogue: Optional[Literal["gated_pair", "pointwise", "row_sample"]] = None
    # One dependent chain of scalar operations within a vector kernel. Each
    # stage needs at least one clock of the unit that executes its class.
    vector_dependency: Tuple[str, ...] = ()
    # Optional lowering for a characterized vector target. Each conversion
    # gives (source format, result format, count, applies a scale).
    vector_conversions: Tuple[Tuple[str, str, float, bool], ...] = ()
    vector_implementation: Dict[str, Dict[str, float]] = field(default_factory=dict)
    vector_extra_accesses: Tuple[Access, ...] = ()
    vector_storage_lowered: bool = False
    vector_rms_norm: bool = False
    matrix_emulated_format: Optional[str] = None

    # Matched against FusionSpec.patterns. An omitted kind uses the legacy group suffix.
    fusion_kind: Optional[str] = None
    # Optional software implementation key for an individual (unfused) operation,
    # and ordered qualifiers for phase/role-specific stack entries.
    stack_kind: Optional[str] = None
    stack_roles: Optional[Tuple[str, ...]] = None
    # Group qualifiers affect profile lookup but cannot select an individual member.
    stack_group_roles: Optional[Tuple[str, ...]] = None
    ordered_spans: Tuple[AddressSpan, ...] = ()

    vector_accesses: Tuple[VectorAccess, ...] = ()
    vector_schedule: Optional[Literal[
        "pointwise", "copy", "row_copy", "rms", "softmax", "row_reduce", "tree_reduce", "rotary", "packed_pointwise"
    ]] = None
    rotary_table: Optional[RotaryTable] = None

    def __post_init__(self) -> None:
        if self.rotary_table is not None and (self.kind != "vector" or not isinstance(self.rotary_table, RotaryTable)):
            raise ValueError(f"op {self.name!r}.rotary_table needs a typed vector table")
        if not isinstance(self.vector_ops, Mapping):
            raise ValueError(f"op {self.name!r}.vector_ops must map instruction classes to counts")
        for cls, count in self.vector_ops.items():
            try:
                valid = type(count) in (int, float) and count >= 0 and math.isfinite(count)
            except OverflowError:
                valid = False
            if not isinstance(cls, str) or not cls or not valid:
                raise ValueError(f"op {self.name!r}.vector_ops[{cls!r}] needs a finite nonnegative count")
        if self.vector_schedule is not None or self.vector_accesses:
            field_name = f"op {self.name!r}.vector_schedule"
            if self.kind != "vector" or self.vector_schedule not in (
                "pointwise", "copy", "row_copy", "rms", "softmax", "row_reduce", "tree_reduce", "rotary", "packed_pointwise"
            ):
                raise ValueError(f"{field_name} must name a supported vector operation schedule")
            if not isinstance(self.vector_accesses, tuple) or not all(isinstance(a, VectorAccess)
                                                                      for a in self.vector_accesses):
                raise ValueError(f"op {self.name!r}.vector_accesses must contain typed access records")
            roles = tuple((a.index, a.direction) for a in self.vector_accesses)
            if len(set(roles)) != len(roles):
                raise ValueError(f"op {self.name!r}.vector_accesses must index each directional access at most once")
            if any(a.packed_fmt is not None for a in self.vector_accesses) and self.vector_schedule != "packed_pointwise":
                raise ValueError(f"op {self.name!r}.vector_accesses.packed_fmt needs packed_pointwise")
            if any(a.index >= len(self.accesses) for a in self.vector_accesses):
                raise ValueError(f"op {self.name!r}.vector_accesses refers to an absent operand")
        if self.ordered_spans:
            tensors = {access.tensor.name: access.tensor for access in self.accesses}
            amounts: dict[tuple[str, str], int] = {}
            for span in self.ordered_spans:
                if not isinstance(span, AddressSpan) or span.tensor not in tensors:
                    raise ValueError(f"op {self.name!r}: ordered_spans must name a bound tensor")
                last = span.offset_bytes + (span.count - 1) * span.stride_bytes
                if min(last, span.offset_bytes) < 0 or max(last, span.offset_bytes) + span.size_bytes > tensors[span.tensor].bytes:
                    raise ValueError(f"op {self.name!r}: ordered_spans for {span.tensor!r} exceeds its allocation")
                key = span.tensor, span.direction
                amounts[key] = amounts.get(key, 0) + span.size_bytes * span.count
            for tensor in {name for name, _ in amounts}:
                access = [item for item in self.accesses if item.tensor.name == tensor]
                for direction in ("read", "write"):
                    declared = sum(getattr(item, f"{direction}_bytes") for item in access)
                    if amounts.get((tensor, direction), 0) != declared:
                        raise ValueError(f"op {self.name!r}: ordered_spans {direction} total differs for {tensor!r}")
        for field_name in ("fusion_group", "fusion_kind", "stack_kind"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"op {self.name!r}: {field_name} must be a nonempty string")
        legacy = self.fusion_kind is None
        group_roles = ()
        if self.fusion_group and legacy:
            *prefix, kind = self.fusion_group.split(".")
            if not kind:
                raise ValueError(f"op {self.name!r}: specify fusion_kind for group {self.fusion_group!r}")
            object.__setattr__(self, "fusion_kind", kind)
            if self.stack_kind is None:
                object.__setattr__(self, "stack_kind", kind)
            group_roles = tuple(role for role in reversed(prefix) if role)
        elif self.fusion_kind and self.fusion_group is None:
            raise ValueError(f"op {self.name!r}: fusion_kind requires a fusion_group")

        # Legacy stack profiles qualified entries by group and member name components.
        # Only member roles identify which operation supplies a fused kernel's shape.
        member_roles = tuple(role for role in reversed(self.name.split(".")) if role) if legacy else ()
        for key, default in (("stack_roles", member_roles), ("stack_group_roles", group_roles)):
            roles = getattr(self, key)
            if roles is None:
                roles = default
            if not isinstance(roles, (list, tuple)) or not all(isinstance(r, str) and r.strip() for r in roles):
                raise ValueError(f"op {self.name!r}: {key} must be a sequence of nonempty strings")
            object.__setattr__(self, key, tuple(roles))
        if self.vector_dependency and (self.kind != "vector" or not isinstance(self.vector_dependency, tuple)
                                       or not all(isinstance(cls, str) for cls in self.vector_dependency)):
            raise ValueError("vector_dependency must be a tuple of instruction classes on a vector operation")

        if not isinstance(self.vector_conversions, (tuple, list)) or any(
                not isinstance(item, (tuple, list)) or len(item) != 4
                or not all(isinstance(fmt, str) and fmt in FORMAT_BITS for fmt in item[:2])
                or type(item[2]) not in (int, float) or not 0 <= item[2] < math.inf
                or type(item[3]) is not bool for item in self.vector_conversions):
            raise ValueError(f"op {self.name!r}: vector_conversions requires source, destination, nonnegative count and scale flag")
        object.__setattr__(self, "vector_conversions", tuple(tuple(item) for item in self.vector_conversions))
        if not isinstance(self.vector_implementation, dict) or any(
                not isinstance(key, str) or not key or not isinstance(steps, dict) or not steps
                or any(not isinstance(name, str) or not name or type(count) not in (int, float)
                       or not 0 <= count < math.inf for name, count in steps.items())
                for key, steps in self.vector_implementation.items()):
            raise ValueError(f"op {self.name!r}: vector_implementation requires vector classes and opcode counts")
        if not isinstance(self.vector_extra_accesses, (tuple, list)) or any(
                not isinstance(access, Access) for access in self.vector_extra_accesses):
            raise ValueError(f"op {self.name!r}: vector_extra_accesses must contain tensor accesses")
        object.__setattr__(self, "vector_extra_accesses", tuple(self.vector_extra_accesses))
        if type(self.vector_storage_lowered) is not bool:
            raise ValueError(f"op {self.name!r}: vector_storage_lowered must be a Boolean")
        if type(self.vector_rms_norm) is not bool:
            raise ValueError(f"op {self.name!r}: vector_rms_norm must be a Boolean")

    @property
    def read_bytes(self) -> float:
        return sum(a.read_bytes for a in self.accesses)

    @property
    def write_bytes(self) -> float:
        return sum(a.write_bytes for a in self.accesses)


@dataclass
class Workload:
    name: str
    phase: Phase
    batch: int
    seq_len: int
    # SYSTEM-wide tokens produced (decode) or processed (prefill/train) per step, summed over
    # all data-parallel replicas; the ops are one chip's share. tokens/s = this / step time.
    tokens_per_step: int
    ops: List[Op] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)   # config provenance (HF repo, revision, ...)

    expert_program: tuple = field(default=(), repr=False, compare=False)
    operation_origins: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)

    def fusion_group_kinds(self) -> Dict[str, str]:
        kinds = {}
        for op in self.ops:
            if op.fusion_group is None:
                continue
            kind = kinds.setdefault(op.fusion_group, op.fusion_kind)
            if kind != op.fusion_kind:
                raise ValueError(f"op {op.name!r}: fusion_group {op.fusion_group!r} has conflicting "
                                 f"fusion_kind declarations {kind!r} and {op.fusion_kind!r}")
        return kinds

    def tensors(self) -> Dict[str, Tensor]:
        out: Dict[str, Tensor] = {}
        for op in self.ops:
            for a in op.accesses:
                prev = out.get(a.tensor.name)
                if prev is not None and prev != a.tensor:
                    raise ValueError(f"tensor {a.tensor.name!r} declared twice with different specs")
                out[a.tensor.name] = a.tensor
        return out

    def retained_activations(self) -> frozenset[str]:
        """Materialized activation values that remain live after the last operation."""
        names = self.meta.get("retained_activations", ())
        if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("retained_activations must be a list of activation tensor names")
        if names:
            tensors = self.tensors()
            for name in names:
                if name not in tensors or tensors[name].cls != "activation":
                    raise ValueError(f"retained_activations names {name!r}, which is not an activation in the workload")
        return frozenset(names)

    def resident_bytes(self, cls: Optional[Iterable[str]] = None) -> float:
        keep = set(cls) if cls is not None else None
        return sum(t.bytes for t in self.tensors().values() if keep is None or t.cls in keep)

    def traffic_bytes(self) -> Dict[str, float]:
        """Read+write bytes per tensor class over the step."""
        out: Dict[str, float] = {}
        for op in self.ops:
            for a in op.accesses:
                out[a.tensor.cls] = out.get(a.tensor.cls, 0.0) + a.read_bytes + a.write_bytes
        return out

    def total_flops(self) -> float:
        return sum(op.flops for op in self.ops)

    def summary(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "phase": self.phase,
            "batch": self.batch,
            "seq_len": self.seq_len,
            "tokens_per_step": self.tokens_per_step,
            "flops": self.total_flops(),
            "resident_bytes": self.resident_bytes(),
            "traffic_bytes": self.traffic_bytes(),
            "n_ops": len(self.ops),
        }


@dataclass(frozen=True)
class Parallelism:
    """Device mesh = pp x dp x tp chips. Expert parallelism is NOT an extra mesh axis:
    expert layers shard their experts over `ep` devices drawn from the same tp x dp
    devices (ep must divide tp * dp), as in common MoE serving (e.g. TP=8 attention with
    EP=8 experts on the same 8 GPUs)."""
    tp: int = 1     # tensor parallel
    pp: int = 1     # pipeline stages
    ep: int = 1     # expert parallel (within tp x dp)
    dp: int = 1     # data parallel
    microbatches: int = 1

    def __post_init__(self) -> None:
        if (self.tp * self.dp) % self.ep:
            raise ValueError(f"ep={self.ep} must divide tp*dp={self.tp * self.dp}")

    @property
    def chips(self) -> int:
        return self.tp * self.pp * self.dp


@dataclass(frozen=True)
class Precision:
    """None = take it from the model (config.json torch_dtype / quantization_config,
    the recurrent-state dtype the config declares); builders record what they chose."""
    weights: Optional[str] = None
    activations: Optional[str] = None
    kv_cache: Optional[str] = None
    compute: Optional[str] = None
    state: Optional[str] = None          # recurrent state (DeltaNet/SSM)
    optimizer: Optional[str] = None


@dataclass(frozen=True)
class CallShape:
    """Contiguous causal query positions following a cached prefix."""

    cached_prefix: int
    query_tokens: int
    emit_logits: bool

    def __post_init__(self):
        if type(self.cached_prefix) is not int or self.cached_prefix < 0:
            raise ValueError("workload.call.cached_prefix must be a non-negative integer")
        if type(self.query_tokens) is not int or self.query_tokens < 1:
            raise ValueError("workload.call.query_tokens must be a positive integer")
        if type(self.emit_logits) is not bool:
            raise ValueError("workload.call.emit_logits must be a boolean")

    @property
    def position_stop(self) -> int:
        return self.cached_prefix + self.query_tokens

    def to_dict(self):
        return {"cached_prefix": self.cached_prefix, "query_tokens": self.query_tokens,
                "emit_logits": self.emit_logits, "position_start": self.cached_prefix,
                "position_stop": self.position_stop}


@dataclass(frozen=True)
class Scenario:
    """What to run: the workload builders turn (model, Scenario) into a Workload."""
    phase: Phase                 # required: no default scenario
    batch: int
    seq_len: int                 # context length (decode) or prompt length (prefill)
    precision: Precision = Precision()
    parallelism: Parallelism = Parallelism()
    optimizer: Optional[str] = None   # "adamw" | "muon" | ... for training steps
    call: Optional[CallShape] = None

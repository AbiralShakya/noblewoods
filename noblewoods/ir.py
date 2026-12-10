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

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Literal, Optional, Tuple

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
]

# Storage bits per element, including block-scale overhead where the format has one.
FORMAT_BITS: Dict[str, float] = {
    "fp32": 32.0,
    "bf16": 16.0,
    "fp16": 16.0,
    "fp8_e4m3": 8.0,
    "fp8_e5m2": 8.0,
    "mxfp8": 8.0 + 8.0 / 32.0,   # E8M0 scale per 32 elements
    "nvfp4": 4.0 + 8.0 / 16.0,   # FP8 E4M3 scale per 16 elements (+ negligible per-tensor FP32)
    "mxfp4": 4.0 + 8.0 / 32.0,
    "int32": 32.0,   # integer accumulators (int8 MACs accumulate in int32)
    "int8": 8.0,
    "int4": 4.0,
}

OpKind = Literal["matmul", "vector", "gather", "collective"]

# What a vector op actually does, so each unit can be charged its own rate per class
# (CUDA cores, a TPU VPU, a special-function unit for exp, a reduction tree...).
VectorClass = Literal["fma", "add", "mul", "exp", "rsqrt", "div", "compare", "reduce", "convert", "rotate"]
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

    def __post_init__(self) -> None:
        if type(self.scratch) is not bool or (self.scratch and self.cls != "activation"):
            raise ValueError("tensor scratch must be a boolean and applies only to activations")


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
        if self.kv_layout not in ("separate", "packed"):
            raise ValueError("softmax_reduction.kv_layout must be 'separate' or 'packed'")
        if self.working_fmt is not None and (not isinstance(self.working_fmt, str) or self.working_fmt not in FORMAT_BITS):
            raise ValueError("softmax_reduction.working_fmt must name a number format")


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
    # {"compare": R*S, "add": R*S, "exp": R*S, "reduce": R*S, "div": R*S}.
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

    # Matched against FusionSpec.patterns. An omitted kind uses the legacy group suffix.
    fusion_kind: Optional[str] = None
    # Optional software implementation key for an individual (unfused) operation,
    # and ordered qualifiers for phase/role-specific stack entries.
    stack_kind: Optional[str] = None
    stack_roles: Optional[Tuple[str, ...]] = None
    # Group qualifiers affect profile lookup but cannot select an individual member.
    stack_group_roles: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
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
class Scenario:
    """What to run: the workload builders turn (model, Scenario) into a Workload."""
    phase: Phase                 # required: no default scenario
    batch: int
    seq_len: int                 # context length (decode) or prompt length (prefill)
    precision: Precision = Precision()
    parallelism: Parallelism = Parallelism()
    optimizer: Optional[str] = None   # "adamw" | "muon" | ... for training steps

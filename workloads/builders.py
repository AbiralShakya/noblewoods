"""ModelConfig + Scenario -> per-chip :class:`noblewoods.ir.Workload`.

``build_workload(cfg, scenario)`` emits one step on one chip after parallelism:

* ``phase="decode"``: every sequence on the chip generates ``1`` token at context ``seq_len``
  (the KV cache holds ``seq_len`` tokens after the step; the step reads them all, or the
  window / the sparse selection, and appends one).
* ``phase="prefill"``: ``batch x seq_len`` prompt tokens from an empty cache; logits for the
  last token of each sequence only.
* ``phase="train"``: forward + backward + one optimizer step (``scenario.optimizer`` =
  ``"adamw"`` or ``"muon"``). ``scenario.batch x seq_len`` tokens per step, split into
  ``parallelism.microbatches`` (weights are re-read per microbatch, gradients accumulate in
  ``precision.optimizer``; the optimizer runs once). ``"train_fwd"``, ``"train_bwd"`` and
  ``"optimizer"`` return the ops of that phase of the same step.

Parallelism semantics (``chips = pp * dp * tp``; experts use ``ep`` of the tp x dp devices)
---------------------------------------------------------------------------------------
* ``tp`` shards attention heads, GDN heads, dense FFN widths and the vocab (embedding, LM head, n-gram
  table rows). KV heads are replicated when ``tp > n_kv``. Row-parallel outputs are all-reduced over tp
  (after attention, after the MLP / MoE). Qwen4's QSA indexer follows the reference's TP plan: its projection is
  column-split and all-gathered (``colwise_gather_output``), then every chip scores with all indexer heads.
* ``ep`` shards experts (``n_experts / ep`` per device) over devices of the same tp x dp mesh. With
  ``ep <= tp`` each EP rank's experts are further split over ``tp / ep`` devices (expert TP) and an EP group
  routes one dp replica's tokens; with ``ep > tp`` an EP group spans ``ep / tp`` dp replicas and routes all
  their tokens. Tokens reach their experts with an all-to-all (dispatch) and come back with another
  (combine); the group's tokens are split evenly over its members before dispatch. With whole experts per device
  (``ep >= tp``) and no shared expert, each device then holds the complete outputs of its token slice and one
  all-gather over tp restores them (the reference's all-to-all EP); expert TP or a TP-sharded shared expert leaves
  partial sums, all-reduced over tp.
* ``pp`` splits the layer-application schedule into contiguous stages; the returned workload is the most
  expensive stage unless ``pp_stage`` is given. Stage boundaries send p2p.
* ``dp`` replicates; ``batch`` is the global batch and must divide by ``dp``. Training all-reduces
  dense gradients over dp and expert gradients over the dp replicas outside an EP group.
* ``Op.collective_bytes`` is the per-participant buffer in nccl-tests' convention (all_reduce: the
  buffer; all_gather: the gathered output; reduce_scatter: the input; all_to_all: the send buffer;
  p2p: the message). Axis and group size are in ``Workload.meta["collectives"][op.name]``.

Formats
-------
``precision.weights`` is a format name applied to every weight *matrix* (linear layers,
experts, routers, embeddings, LM head), or ``"checkpoint"`` to use the per-tensor formats of
the checkpoint (e.g. Inkling's NVFP4 / MXFP8 experts with BF16 attention). 1-D parameters
(norms, biases, conv taps, residual queries) keep their checkpoint dtype. Recurrent (Gated DeltaNet)
state uses ``precision.state`` when the Scenario sets it, else the dtype the config declares
(``mamba_ssm_dtype``, or the reference config class's default for it). Causal-conv states use the
reference's conv dtype when the model has one (Inkling: fp32), else the activation format;
``precision.state`` does not change them.

Compute formats
---------------
A GEMM computes in the format the reference runs it in, which follows its operands:

* GEMMs with a weight-matrix operand: ``precision.compute`` (default: the config dtype), or with
  ``weights="checkpoint"`` the checkpoint's compute format (hf_quant_config) -- for transformers
  fine-grained FP8 checkpoints the FP8 format itself (FP8 x FP8 with on-the-fly activation
  quantization and block-scale rescaling, as ``fp8_linear`` runs). A quantized weight read into a
  wider compute format is dequantized (``.dequant``); a quantized compute format quantizes the
  activation operand (``.quant_act``).
* GEMMs whose operands are both activations (attention QK^T and PV, relative-position logits, Gated
  DeltaNet chunk products): the float format the reference holds Q, K and V in, i.e. the activation
  format, or ``BuildOptions.low_precision_vector_fmt`` (bf16) when activations are stored below 16 bits
  (``BuildOptions.attention_compute_fmt`` overrides it). A weight or compute format never changes them:
  an int8 weight scenario does not make attention int8. Operands stored in another format are
  converted first (``attn_operand_convert``: a quantized KV cache, int8 activations), and softmax casts
  its fp32 probabilities to this format before PV (eager: ``softmax(.., dtype=float32).to(q.dtype)``;
  FlashAttention converts P in registers).
* Where the reference casts operands to fp32, so do the GEMMs: Qwen4's QSA indexer scores
  (``q.float() @ k.float()``) and Inkling's block attention residuals.

Op conventions
--------------
Matmuls carry ``m, n, k, count`` (decode attention: ``m`` = query heads per KV head x new
tokens, ``n``/``k`` = keys). Vector ops carry ``vector_ops`` by class; ``flops`` counts an fma
as 2. Data-dependent fetches (embedding rows, n-gram rows, selected experts, sparse-attention
KV rows, MoE token permutes) are ``kind="gather"`` with ``gather_rows`` / ``gather_row_bytes``;
the gather holds the traffic of the gathered weights, and the expert GEMMs declare the same bank as their
weight operand with a zero-byte access whose ``operand_bytes`` are the slices they consume (each byte is
counted once). Scores, probabilities and MLP/expert intermediates are ``transient``. Fusion groups:
``<app>.attention`` (QK^T, softmax, PV), ``<app>.<gemm>.gemm_epilogue`` (GEMM + bias /
activation / gate / dequant), ``<app>.<norm>.norm``; ``<app>`` is ``L{i}`` or ``L{i}.p{pass}``.
Activation buffers are reused across layers in inference (``buf.*``) and saved per layer in
training (``L{i}...``).
"""

from __future__ import annotations

import math
import struct
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

from noblewoods.ir import FORMAT_BITS, Access, Op, Scenario, SoftmaxReduction, Tensor, Workload
from workloads.hf import _QKV, AttentionSpec, LayerSpec, LinearAttentionSpec, MLPSpec, ModelConfig

__all__ = [
    "BuildOptions",
    "build_workload",
    "expected_unique_experts",
    "workload_param_count",
    "traffic_by_class",
]

_QUANTIZED = {"nvfp4", "mxfp4", "mxfp8", "fp8_e4m3", "fp8_e5m2", "int8", "int4"}
# Elements sharing one scale in block-scaled formats (format definitions, not tunables):
# NVFP4: 16 (NVIDIA NVFP4, FP8-E4M3 scale per 16); MXFP8/MXFP4: 32 (OCP Microscaling v1.0, E8M0 per 32).
_BLOCK_ELEMS = {"nvfp4": 16, "mxfp8": 32, "mxfp4": 32}
_INT64_BYTES = 8                         # token ids are int64
# _CONV_STATE: causal short-conv states hold conv_kernel_size columns per channel, as transformers' cache stores
# them (the newest input is appended before convolving); K-1 columns would suffice. Dilated convs (Qwen4 PLE) keep
# (K-1) * dilation columns, again as the reference does.
# Backward of an elementwise / normalization op: the input gradient needs the forward op's element operations
# once for the local derivative and once to apply the chain rule (e.g. d silu = sigma (1 + x (1 - sigma)) * dy).
_BWD_VECTOR_FACTOR = 2
# Standard optimizer-state format (master weights, accumulated gradients, moments) under mixed precision, used
# when Scenario.precision.optimizer is None.
_OPTIMIZER_STATE_FMT = {
    "adamw": ("fp32", "mixed-precision AdamW keeps fp32 master weights, gradients and both moments "
                      "(Micikevicius et al., ICLR 2018; Megatron-LM and DeepSpeed defaults)"),
    "muon": ("fp32", "Muon keeps an fp32 momentum buffer and fp32 master weights (Moonlight, Liu et al. 2025; "
                     "Megatron/torch Muon implementations)"),
}
# Megatron vocab-parallel cross entropy all-reduces three values per token (max logit,
# sum of exp, target logit) instead of gathering the logits.
_VOCAB_PARALLEL_CE_VALUES = 3


@dataclass(frozen=True)
class BuildOptions:
    """Implementation choices that are neither in ``config.json`` nor in the Scenario.

    Every default names its source; override any of them per call.
    """

    # Chunk length of the chunked gated-delta-rule kernel (prefill / training of Gated DeltaNet layers). Required
    # for those: it sets the intra-chunk C x C work. The transformers reference ``torch_chunk_gated_delta_rule`` and
    # flash-linear-attention's ``chunk_gated_delta_rule`` both use chunk_size=64.
    gdn_chunk_size: Optional[int] = None
    # Muon Newton-Schulz iterations. Required for optimizer="muon"; the Muon reference (K. Jordan, 2024) and
    # Moonlight use ns_steps=5.
    muon_ns_iterations: Optional[int] = None
    # Format of attention scores, logits, router logits and residual-mixing weights: FlashAttention and the HF
    # reference softmax accumulate in fp32.
    score_fmt: str = "fp32"
    # Prefill logits: "last" = one row per sequence (HF ``generate`` uses logits_to_keep=1); "all".
    prefill_logits: str = "last"
    # Measured routing: P(expert e is selected by a token) per MoE layer index (each list sums to top_k).
    # None = uniform routing (k/E for every expert). Supply real router statistics to model skew.
    expert_probs: Optional[Mapping[int, Sequence[float]]] = None
    # PP stage to return (None = the stage with the most FLOPs).
    pp_stage: Optional[int] = None
    # Attention kernel: "skip_masked" = causal / window / sparse-selected keys only (FlashAttention skips masked
    # tiles; QSA reads only the selected tokens); "dense_masked" = the full score matrix with a mask, as the HF
    # eager/sdpa-math reference computes it (prefill: S x S; QSA decode: all S cached keys).
    attention_impl: str = "skip_masked"
    # Elementwise math format when activations are stored in a sub-16-bit format (fp8/fp4 activations are
    # widened for vector ops on GPUs and TPUs); with fp32/bf16/fp16 activations vector ops use that format.
    low_precision_vector_fmt: str = "bf16"
    # Compute format of activation x activation GEMMs (attention QK^T / PV, relative-position logits, Gated DeltaNet
    # chunk products). None = the reference's: Q, K, V are held in the float format activations are computed in (the
    # activation format, or low_precision_vector_fmt when activations are stored below 16 bits), whatever the weight
    # or GEMM compute format; see "Compute formats" in the module docstring. Set it to model e.g. FP8 attention.
    attention_compute_fmt: Optional[str] = None
    # Cached decoding evaluates this many consecutive queries in one pass. Values above one are used for
    # speculative verification and require full attention without recurrent or short-convolution state.
    decode_tokens: int = 1
    # A software blocking choice: one 4 KiB row slice of fp32 scores per TP participant.
    sampling_tile_columns: int = 1024
    sampling_implementation: str = "streaming"
    sampling_policy: str = "categorical"
    sampling_temperature: float = 1.0


def _dim(x: float) -> int:
    """Integer GEMM / vector dimension from a (possibly averaged) count."""
    return int(round(float(x)))


def _fb(fmt: str) -> float:
    if fmt not in FORMAT_BITS:
        raise ValueError(f"unknown number format {fmt!r}; known: {sorted(FORMAT_BITS)}")
    return FORMAT_BITS[fmt] / 8.0


def expected_unique_experts(n_experts: int, top_k: int, n_tokens: float,
                            expert_probs: Optional[Sequence[float]] = None) -> float:
    """Expected distinct experts hit when ``n_tokens`` tokens each pick ``top_k`` of ``n_experts``.

    With per-expert selection probabilities ``q_e`` (``sum q_e = top_k``) and independent tokens,
    ``E[unique] = sum_e 1 - (1 - q_e)^N``. Uniform routing (``expert_probs=None``) is ``q_e = k/E``,
    i.e. ``E (1 - (1 - k/E)^N)``. ``N`` is the number of *tokens* routed in the step
    (sequences x tokens per sequence), not sequences.
    """
    if n_tokens <= 0 or n_experts <= 0:
        return 0.0
    if expert_probs is None:
        return float(n_experts) * (1.0 - (1.0 - top_k / float(n_experts)) ** float(n_tokens))
    q = [float(x) for x in expert_probs]
    _check_probs(q, n_experts, top_k)
    return float(sum(1.0 - (1.0 - qe) ** float(n_tokens) for qe in q))


def _check_probs(q: Sequence[float], n_experts: int, top_k: int) -> None:
    if len(q) != n_experts:
        raise ValueError(f"expert_probs has {len(q)} entries for {n_experts} experts")
    if any(x < 0.0 or x > 1.0 for x in q):
        raise ValueError("expert_probs entries are probabilities in [0, 1]")
    if abs(sum(q) - top_k) > 1e-6 * max(1, top_k):
        raise ValueError(f"expert_probs must sum to top_k={top_k} (got {sum(q)})")


# --------------------------------------------------------------------------------------
# vector-op recipes (element-operation counts by class)
# --------------------------------------------------------------------------------------


# Optimizer element operations per parameter, as the sequence of primitive steps (class names):
# AdamW: m = b1 m + (1-b1) g; v = b2 v + (1-b2) g^2; bias corrections; p -= lr (m^ / (sqrt(v^) + eps) + wd p);
# cast the fp32 master to the weight format.
_ADAMW_STEPS = ("fma", "mul", "fma", "mul", "mul", "rsqrt", "div", "fma", "fma", "convert")
# Muon: momentum M = mu M + G and the Nesterov input G + mu M; update p -= lr (scale O + wd p); cast.
_MUON_MOMENTUM_STEPS = ("fma", "fma")
_MUON_UPDATE_STEPS = ("mul", "fma", "fma", "convert")


def _steps(steps: Sequence[str], n: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for c in steps:
        out[c] = out.get(c, 0.0) + n
    return out


def _v(**kw: float) -> Dict[str, float]:
    return {k: float(v) for k, v in kw.items() if v}


def _vadd(*ds: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out.get(k, 0.0) + v
    return out


def _vscale(d: Dict[str, float], s: float) -> Dict[str, float]:
    return {k: v * s for k, v in d.items()}


def _vflops(d: Dict[str, float]) -> float:
    return sum(v * (2.0 if k == "fma" else 1.0) for k, v in d.items())


def _rms(rows: float, width: float) -> Dict[str, float]:
    n = rows * width          # square, sum-reduce, rsqrt per row, scale by rstd and by gamma
    return _v(mul=3 * n, reduce=n, rsqrt=rows)


def _l2clip(rows: float, width: float) -> Dict[str, float]:
    n = rows * width          # scale, norm, clamp, rescale
    return _v(mul=3 * n, reduce=n, rsqrt=rows, compare=rows)


def _softmax(rows: float, width: float) -> Dict[str, float]:
    n = rows * width
    return _v(compare=n, add=n, exp=n, reduce=n, div=n)


def _sigmoid(n: float) -> Dict[str, float]:
    return _v(exp=n, add=n, div=n)


def _silu(n: float) -> Dict[str, float]:
    return _vadd(_sigmoid(n), _v(mul=n))


def _tanh(n: float) -> Dict[str, float]:
    return _v(exp=n, add=2 * n, div=n)          # tanh(x) = (e^2x - 1) / (e^2x + 1)


def _act(name: str, n: float) -> Dict[str, float]:
    """Activation function on n elements (hidden_act)."""
    if name in ("silu", "swish"):
        return _silu(n)
    if name == "sigmoid":
        return _sigmoid(n)
    if name in ("gelu", "gelu_new", "gelu_pytorch_tanh"):
        # tanh approximation: 0.5 x (1 + tanh(c (x + 0.044715 x^3))): x^3 (2 mul), fma, tanh, add, 2 mul
        return _vadd(_tanh(n), _v(mul=4 * n, fma=n, add=n))
    raise NotImplementedError(f"activation {name!r}")


def _quantize_ops(n: float, fmt: str) -> Dict[str, float]:
    """Quantize n elements into a block-scaled format: amax per block, scale, round/convert."""
    blk = _BLOCK_ELEMS.get(fmt)
    if blk is None:          # per-tensor formats (fp8 / int8): scale and convert
        return _v(mul=n, convert=n)
    blocks = n / blk
    return _v(compare=n, mul=n, convert=n + blocks, div=blocks)


def _fp8_act_quant_ops(rows: float, k: float, spec: Mapping[str, Any]) -> Dict[str, float]:
    """transformers' fine-grained FP8 linear quantizes its input on the fly. Dynamic scheme: one fp32 scale per token
    and block_k inputs (amax over the group, scale = amax / fp8_max, x * (1 / scale), cast); static: one per-tensor
    scale from the checkpoint (scale and cast only)."""
    n = rows * k
    if spec["activation_scheme"] == "static":
        return _v(mul=n, convert=n)
    groups = rows * math.ceil(k / (spec["block_k"] or k))
    return _v(compare=n, div=groups, mul=n, convert=n)


# --------------------------------------------------------------------------------------
# builder state
# --------------------------------------------------------------------------------------


@dataclass
class _WInfo:
    name: str
    component: str
    layer: Optional[int]
    numel: float                     # on this chip
    numel_full: float                # unsharded (param counting)
    fmt: str
    matrices: Tuple[Tuple[int, int, int], ...]   # (rows, cols, count) on this chip, for Muon
    is_matrix: bool
    tp_sharded: bool
    expert: bool
    stored_numel_full: float         # as stored in the checkpoint (e.g. padded vocab rows)
    shard: int                       # devices sharing one copy of each matrix (TP, or expert-TP)


@dataclass
class _Ctx:
    cfg: ModelConfig
    sc: Scenario
    phase: str                       # op phase for forward ops: prefill | decode | train_fwd
    B: int                           # sequences on this chip (TP group)
    T: int                           # new tokens per sequence in the step
    S: int                           # context length after the step
    mb: int                          # microbatches
    tp: int
    ep: int
    act: str
    kv: str
    compute: str
    weight_mode: str                 # "checkpoint" or a format name
    training: bool
    opt: BuildOptions = field(default_factory=BuildOptions)
    state: Optional[str] = None      # explicit Scenario override of recurrent-state formats
    optimizer_fmt: Optional[str] = None

    @property
    def vector_fmt(self) -> str:
        return self.act if self.act in ("fp32", "bf16", "fp16") else self.opt.low_precision_vector_fmt

    @property
    def act_gemm_fmt(self) -> str:
        """Compute format of GEMMs whose operands are both activations (see "Compute formats")."""
        return self.opt.attention_compute_fmt or self.vector_fmt

    @property
    def tok(self) -> int:
        return self.B * self.T


class _Builder:
    def __init__(self, ctx: _Ctx):
        self.c = ctx
        self.cfg = ctx.cfg
        self.ops: List[Op] = []
        self.t: Dict[str, Tensor] = {}
        self.w: Dict[str, _WInfo] = {}
        self.collectives: Dict[str, Dict[str, Any]] = {}
        self.recompute: set = set()        # matmuls re-run in backward (flash-style score GEMMs)
        self.weight_operand: Dict[str, float] = {}   # GEMM -> weight-operand bytes moved by a gather (experts)
        self.moe_shapes: Dict[str, Dict[str, Any]] = {}
        self.expert_banks: Dict[str, Dict[str, Any]] = {}
        self.prefix = ""
        self.layer: Optional[int] = None
        self.serving_region: Optional[str] = None
        self.serving_application: Optional[int] = None
        self.serving_ops: Dict[str, Dict[str, Any]] = {}
        self.unique_experts: Dict[str, float] = {}
        self.assumptions: List[str] = []
        self.sampling: Dict[str, Any] = {}
        self.stage_send_width = 0          # activation vectors per token crossing a PP boundary

    # ---- tensors ------------------------------------------------------------------------
    def tensor(self, name: str, cls: str, nbytes: float, fmt: str, shared: bool = True,
               transient: bool = False, scratch: bool = False) -> Tensor:
        t = Tensor(name=name, cls=cls, bytes=float(nbytes), fmt=fmt, shared_across_batch=shared,  # type: ignore[arg-type]
                   transient=transient, scratch=scratch)
        prev = self.t.get(name)
        if prev is not None and prev != t:
            raise ValueError(f"tensor {name!r} redeclared: {prev} vs {t}")
        self.t[name] = t
        return t

    def act(self, key: str, numel: float, fmt: Optional[str] = None, transient: bool = False,
            per_token_buffer: bool = True, *, scratch: bool = False) -> Tensor:
        """Activation tensor: a reused buffer in inference, saved per application in training."""
        fmt = fmt or self.c.act
        nbytes = numel * _fb(fmt)
        if self.c.training and not transient:
            name = f"{self.prefix}.{key}" if self.prefix else key
        else:
            name = f"buf.{key}"
            prev = self.t.get(name)
            if prev is not None and (prev.bytes != nbytes or prev.fmt != fmt or prev.transient != transient):
                name = f"buf.{key}#{int(numel)}{fmt}{'t' if transient else ''}"
        return self.tensor(name, "activation", nbytes, fmt, shared=False, transient=transient, scratch=scratch)

    def weight(self, key: str, component: str, numel: float, numel_full: float, *,
               matrices: Sequence[Tuple[int, int, int]] = (), is_matrix: bool = True,
               vec_fmt: Optional[str] = None, tp_sharded: bool = False, expert: bool = False,
               layer: Optional[int] = -1, stored_numel_full: Optional[float] = None,
               shard: Optional[int] = None) -> Tensor:
        layer = self.layer if layer == -1 else layer
        name = f"L{layer}.{key}" if layer is not None else key
        if is_matrix:
            fmt = (self.cfg.weight_format(component, layer, key) if self.c.weight_mode == "checkpoint"
                   else self.c.weight_mode)
        else:
            fmt = vec_fmt or self.cfg.weight_dtype or self.c.act    # 1-D parameters stay in the model dtype
        t = self.tensor(name, "embedding_table" if component in ("embed_tokens", "ngram_table") else "weight",
                        numel * _fb(fmt), fmt)
        if name not in self.w:
            self.w[name] = _WInfo(name, component, layer, float(numel), float(numel_full), fmt,
                                  tuple(matrices), is_matrix, tp_sharded, expert,
                                  float(stored_numel_full if stored_numel_full is not None else numel_full),
                                  int(shard if shard is not None else (self.c.tp if tp_sharded else 1)))
        return t

    def compute_fmt(self, component: Optional[str]) -> str:
        if self.c.weight_mode == "checkpoint" and component is not None:
            f = self.cfg.compute_format(component, self.layer)
            if f is not None:
                return f
        return self.c.compute

    # ---- ops ----------------------------------------------------------------------------
    def _emit(self, **kw: Any) -> Op:
        kw.setdefault("phase", self.c.phase)
        kw.setdefault("layer", self.layer)
        kw.setdefault("compute_fmt", self.c.compute)
        op = Op(**kw)
        self.ops.append(op)
        if self.serving_region is not None:
            self.serving_ops[op.name] = {"region": self.serving_region, "application": self.serving_application}
        return op

    def name(self, s: str) -> str:
        return f"{self.prefix}.{s}" if self.prefix else s

    def fp8_linear(self, w: Optional[Tensor]) -> Optional[Mapping[str, Any]]:
        """The checkpoint's fine-grained FP8 linear scheme when ``w`` is one of its FP8 weights, else None."""
        spec = self.cfg.fp8_linear
        if (spec is None or w is None or self.c.weight_mode != "checkpoint" or w.fmt != spec["fmt"]
                or not (self.w.get(w.name) is not None and self.w[w.name].is_matrix)):
            return None
        return spec

    def matmul(self, nm: str, m: float, n: float, k: float, count: float = 1, *,
               w: Optional[Tensor] = None, w_reads: Optional[float] = None, w_operand: Optional[float] = None,
               component: Optional[str] = None,
               ins: Iterable[Tuple[Tensor, float]] = (), outs: Iterable[Tuple[Tensor, float]] = (),
               fusion: Optional[str] = None, flops: Optional[float] = None, token_dim: bool = True,
               recompute: bool = False, cfmt: Optional[str] = None) -> Op:
        """GEMM C[m,n] += A[m,k] B[k,n], ``count`` times. Weight reads are per microbatch.

        ``w_reads``: weight bytes this op moves (default: the whole tensor). ``w_operand``: bytes of the weight
        operand when another op (a gather) moved them and holds that traffic; the GEMM then keeps a zero-byte
        access that declares its weight operand, with ``operand_bytes`` = those bytes. ``cfmt`` overrides the
        compute format (default: see "Compute formats" in the module docstring).
        """
        mb = self.c.mb if token_dim else 1
        weight_gemm = w is not None and w.name in self.w and self.w[w.name].is_matrix
        fp8 = self.fp8_linear(w)
        if cfmt is None:
            if not weight_gemm:
                cfmt = self.c.act_gemm_fmt
            else:
                cfmt = w.fmt if fp8 is not None else self.compute_fmt(component)     # type: ignore[union-attr]
        full_flops = 2.0 * m * n * k * count if flops is None else float(flops)
        accesses: List[Access] = []
        if w is not None:
            # a weight operand moved by a gather (w_operand) costs no traffic here: the gather holds it
            wr = ((w.bytes if w_reads is None else w_reads) if w_operand is None else 0.0) * mb
            op_bytes = wr if w_operand is None else w_operand * mb
            # the gathered operand's bytes ride on the access as operand_bytes (ir.Access): mappers see the weight
            # operand, residency and traffic totals count only the gather's read
            accesses.append(Access(w, read_bytes=wr, operand_bytes=op_bytes if w_operand is not None else None))
            if w_operand is not None:
                self.weight_operand[self.name(nm)] = w_operand
            if w.fmt in _QUANTIZED and w.fmt != cfmt:
                # dequantize the weight tile into the compute format (per element, per read)
                elems = op_bytes / _fb(w.fmt)
                self._emit(kind="vector", name=self.name(f"{nm}.dequant"), flops=elems,
                           vector_ops=_v(convert=elems), fusion_group=fusion, compute_fmt=cfmt,
                           m=_dim(elems / max(k, 1)), n=_dim(k), projection_operand="B")
        if weight_gemm and cfmt in _QUANTIZED and cfmt != self.c.act:
            # on-the-fly activation quantization of the A operand (e.g. NVFP4 per-token; fine-grained FP8: dynamic
            # per-token scales over groups of block_k inputs, or one static per-tensor scale)
            qv = (_fp8_act_quant_ops(m * count, k, fp8) if fp8 is not None else _quantize_ops(m * k * count, cfmt))
            self._emit(kind="vector", name=self.name(f"{nm}.quant_act"), flops=_vflops(qv), vector_ops=qv,
                       fusion_group=fusion, compute_fmt=cfmt, m=_dim(m * count), n=_dim(k),
                       projection_operand="A")
        if fp8 is not None:
            # block-scaled FP8 GEMM: every block_k slice of the dot product is rescaled by the activation scale and
            # the weight-block scale before it is accumulated (acc += dot * a_s * b_s, fp32)
            kb = math.ceil(k / (fp8["block_k"] or k))
            e = m * count * n * kb
            sv = _v(mul=2 * e, add=e)
            self._emit(kind="vector", name=self.name(f"{nm}.block_scale"), flops=_vflops(sv), vector_ops=sv,
                       fusion_group=fusion, compute_fmt="fp32", m=_dim(m * count), n=_dim(n * kb))
        accesses += [Access(t, read_bytes=b) for t, b in ins]
        accesses += [Access(t, write_bytes=b) for t, b in outs]
        mm = int(m)
        cnt = int(round(count))
        if token_dim and mb > 1:
            mm = max(1, int(math.ceil(m / mb)))
            cnt = cnt * mb
        op = self._emit(kind="matmul", name=self.name(nm), flops=full_flops, compute_fmt=cfmt,
                        accesses=tuple(accesses), m=max(1, mm), n=max(1, int(n)), k=max(1, int(k)),
                        count=max(1, cnt), fusion_group=fusion)
        if recompute:
            self.recompute.add(op.name)
        return op

    def vector(self, nm: str, vops: Dict[str, float], *, shape: Tuple[float, float], count: int = 1,
               ins: Iterable[Tuple[Tensor, float]] = (), outs: Iterable[Tuple[Tensor, float]] = (),
               fusion: Optional[str] = None, rw: Iterable[Tuple[Tensor, float, float]] = (),
               cfmt: Optional[str] = None,
               dependency: Tuple[str, ...] = (),
               softmax_reduction: Optional[SoftmaxReduction] = None,
               projection_epilogue: Optional[Literal["gated_pair", "pointwise", "row_sample"]] = None) -> Op:
        """Vector op; ``shape = (rows, row length)``: the reduced dimension for softmax / norms, the elements per
        row for elementwise ops (IR convention: m = rows, n = row length, count = instances)."""
        accesses = [Access(t, read_bytes=b) for t, b in ins]
        accesses += [Access(t, write_bytes=b) for t, b in outs]
        accesses += [Access(t, read_bytes=r, write_bytes=wb) for t, r, wb in rw]
        return self._emit(kind="vector", name=self.name(nm), flops=_vflops(vops), vector_ops=dict(vops),
                          accesses=tuple(accesses), fusion_group=fusion, compute_fmt=cfmt or self.c.vector_fmt,
                          vector_dependency=dependency,
                          m=_dim(shape[0]), n=_dim(shape[1]), count=max(1, int(count)),
                          softmax_reduction=softmax_reduction, projection_epilogue=projection_epilogue)

    def gather(self, nm: str, rows: float, row_bytes: float, *, src: Sequence[Tuple[Tensor, float]],
               outs: Iterable[Tuple[Tensor, float]] = (), fusion: Optional[str] = None,
               vops: Optional[Dict[str, float]] = None) -> Op:
        accesses = [Access(t, read_bytes=b) for t, b in src] + [Access(t, write_bytes=b) for t, b in outs]
        vops = vops or {}
        return self._emit(kind="gather", name=self.name(nm), flops=_vflops(vops), vector_ops=dict(vops),
                          gather_rows=float(rows), gather_row_bytes=float(row_bytes), accesses=tuple(accesses),
                          fusion_group=fusion, compute_fmt=self.c.vector_fmt)

    def collective(self, nm: str, pattern: str, payload: float, group: int, axis: str,
                   phase: Optional[str] = None, *, accesses: Sequence[Access] = ()) -> Optional[Op]:
        """``payload`` is the per-participant buffer in nccl-tests' convention (all_reduce: the buffer;
        all_gather: the gathered output; reduce_scatter: the input; all_to_all: the send buffer; p2p: the
        message); the evaluator applies the algorithm."""
        if group <= 1 or payload <= 0:
            return None
        op = self._emit(kind="collective", name=self.name(nm), flops=0.0, collective=pattern,  # type: ignore[arg-type]
                        collective_bytes=float(payload), phase=phase or self.c.phase, accesses=tuple(accesses))
        self.collectives[op.name] = {"axis": axis, "group_size": group, "payload_bytes": float(payload)}
        return op


# --------------------------------------------------------------------------------------
# sharding helpers
# --------------------------------------------------------------------------------------


def _floor_sum(n: int, r: int) -> float:
    """sum_{i=1..n} floor(i / r)."""
    if n <= 0:
        return 0.0
    q, rem = divmod(n, r)
    return float(r * q * (q - 1) // 2 + q * (rem + 1))


def _ep_layout(tp: int, ep: int) -> Tuple[int, int]:
    """Expert layers on the tp x dp devices: ``(expert_tp, dp_span)``.

    ep <= tp: each EP rank's experts are split over tp/ep devices of the TP group (expert TP); the group's
    tokens are one dp replica's. ep > tp: an EP group spans ep/tp dp replicas, experts are whole per device.
    """
    if tp % ep and ep % tp:
        raise NotImplementedError(f"ep={ep} must divide tp={tp} or be a multiple of it")
    g = math.gcd(tp, ep)             # = ep when ep | tp, = tp when tp | ep
    return tp // g, ep // g


def _ep_replica_span(tp: int, ep: int) -> int:
    return _ep_layout(tp, ep)[1]


def _expert_rows(assignments: float, experts: float) -> List[Tuple[int, int]]:
    """Integer GEMM shapes for ``assignments`` (token, expert) rows over ``experts`` grouped GEMMs.

    Returns up to two ``(rows, count)`` pairs with sum(rows * count) == round(assignments): every touched expert
    gets floor or ceil of the mean. Fewer than half an assignment rounds to one 1-row GEMM.
    """
    total = int(round(assignments))
    groups = int(round(experts))
    if total < 1:
        return [(1, 1)] if assignments > 0 else []
    groups = min(max(groups, 1), total)
    base, extra = divmod(total, groups)
    out = [(base + 1, extra)] if extra else []
    if groups - extra:
        out.append((base, groups - extra))
    return out


def _heads_per_chip(n: int, tp: int, what: str) -> int:
    if n % tp == 0:
        return n // tp
    if tp % n == 0:
        return 1          # replicated: tp/n chips hold the same head
    raise ValueError(f"{what}={n} cannot be split over tp={tp}")


def _div(n: int, tp: int, what: str) -> int:
    if n % tp:
        raise ValueError(f"{what}={n} is not divisible by tp={tp}")
    return n // tp


# --------------------------------------------------------------------------------------
# blocks
# --------------------------------------------------------------------------------------


def _norm(b: _Builder, key: str, rows: float, width: float, x: Tensor, out: Tensor,
          weight: Optional[Tensor]) -> None:
    ins = [(x, x.bytes)] + ([(weight, weight.bytes * b.c.mb)] if weight is not None else [])
    b.vector(f"{key}", _rms(rows, width), shape=(rows, width), ins=ins, outs=[(out, out.bytes)], fusion=b.name(f"{key}.norm"))


def _attention(b: _Builder, ls: LayerSpec, a: AttentionSpec, x: Tensor, xk: Tensor, xv: Tensor,
               out: Tensor, pass_idx: int) -> None:
    c, cfg, d = b.c, b.cfg, b.cfg.hidden_size
    tp, tok, B, T, S = c.tp, c.tok, c.B, c.T, c.S
    h = _heads_per_chip(a.n_heads, tp, "num_attention_heads")
    kv = _heads_per_chip(a.n_kv_heads, tp, "num_key_value_heads")
    g = max(1, h // kv)
    hd = a.head_dim
    full_q = a.n_heads * hd
    full_kv = a.n_kv_heads * hd
    qmul = 2 if a.output_gate == "fused_q" else 1
    shard_q = a.n_heads % tp == 0 and tp > 1
    ep = b.name

    # ---- projections
    wq = b.weight("attn.q_proj", "attn", d * h * hd * qmul + (h * hd if a.q_bias else 0),
                  d * full_q * qmul + (full_q if a.q_bias else 0), matrices=[(full_q * qmul, d, 1)], tp_sharded=shard_q)
    q = b.act("attn_q", tok * h * hd * qmul)
    b.matmul("q_proj", tok, h * hd * qmul, d, w=wq, component="attn", ins=[(x, x.bytes)], outs=[(q, q.bytes)],
             fusion=ep("q_proj.gemm_epilogue"))
    if a.q_bias:
        b.vector("q_proj.bias", _v(add=tok * h * hd), shape=(tok, h * hd), fusion=ep("q_proj.gemm_epilogue"),
                 projection_epilogue="pointwise")
    kvp = []
    for nm, xin, bias in (("k_proj", xk, a.k_bias), ("v_proj", xv, a.v_bias)):
        wk = b.weight(f"attn.{nm}", "attn", d * kv * hd + (kv * hd if bias else 0), d * full_kv + (full_kv if bias else 0),
                      matrices=[(full_kv, d, 1)], tp_sharded=a.n_kv_heads % tp == 0 and tp > 1)
        o = b.act(f"attn_{nm[0]}", tok * kv * hd)
        b.matmul(nm, tok, kv * hd, d, w=wk, component="attn", ins=[(xin, xin.bytes)], outs=[(o, o.bytes)],
                 fusion=ep(f"{nm}.gemm_epilogue"))
        if bias:
            b.vector(f"{nm}.bias", _v(add=tok * kv * hd), shape=(tok, kv * hd), fusion=ep(f"{nm}.gemm_epilogue"),
                     projection_epilogue="pointwise")
        kvp.append(o)
    k_new, v_new = kvp

    # ---- short convolutions on K and V (Inkling)
    if a.kv_short_conv:
        kern = a.kv_short_conv
        cs_fmt = cfg.conv_state_fmt or c.act
        cs = b.tensor(f"{b.prefix}.kv_conv_state", "recurrent_state" if not c.training else "activation",
                      B * 2 * kern * kv * hd * _fb(cs_fmt), cs_fmt, shared=False)      # K columns, see _CONV_STATE
        if a.kv_short_conv_dynamic:
            for nm, xin in (("k_conv_proj", xk), ("v_conv_proj", xv)):
                wcp = b.weight(f"attn.{nm}", "attn", d * kv * kern, d * a.n_kv_heads * kern,
                               matrices=[(a.n_kv_heads * kern, d, 1)], tp_sharded=shard_q)
                taps = b.act(f"attn_{nm}", tok * kv * kern, transient=True)
                b.matmul(nm, tok, kv * kern, d, w=wcp, component="attn", ins=[(xin, xin.bytes)],
                         outs=[(taps, taps.bytes)], fusion=ep("kv_conv"))
        wconv = b.weight("attn.kv_conv_taps", "vector", 2 * kern * kv * hd, 2 * kern * full_kv, is_matrix=False)
        st_rw = (cs.bytes, cs.bytes) if c.phase == "decode" else (0.0, cs.bytes)
        b.vector("kv_short_conv", shape=(2 * tok, kv * hd), vops=_vadd(_v(fma=2 * tok * kv * hd * kern, add=2 * tok * kv * hd, mul=2 * tok * kv * hd)),
                 ins=[(k_new, k_new.bytes), (v_new, v_new.bytes), (wconv, wconv.bytes)],
                 outs=[(k_new, k_new.bytes), (v_new, v_new.bytes)], rw=[(cs, *st_rw)], fusion=ep("kv_conv"))

    # ---- q/k normalization, clipping, rotary
    if a.qk_norm:
        wn = b.weight("attn.qk_norm", "vector", 2 * hd, 2 * hd, is_matrix=False)
        b.vector("qk_norm", _rms(tok * (h + kv), hd), shape=(tok * (h + kv), hd), ins=[(q, q.bytes), (k_new, k_new.bytes), (wn, wn.bytes)],
                 outs=[(q, q.bytes), (k_new, k_new.bytes)], fusion=ep("qk_norm.norm"))
    if a.q_clip_scale:
        wsc = b.weight("attn.q_clip_scale", "vector", h * hd, a.n_heads * hd, is_matrix=False)
        b.vector("qk_clip", shape=(tok * (h + kv + kv), hd), vops=_vadd(_l2clip(tok * (h + kv), hd), _rms(tok * kv, hd)),
                 ins=[(q, q.bytes), (k_new, k_new.bytes), (v_new, v_new.bytes), (wsc, wsc.bytes)],
                 outs=[(q, q.bytes), (k_new, k_new.bytes), (v_new, v_new.bytes)], fusion=ep("qk_clip.norm"))
    if a.rotary_dim:
        b.vector("rope", _v(rotate=tok * (h + kv) * a.rotary_dim), shape=(tok * (h + kv), a.rotary_dim), ins=[(q, q.bytes), (k_new, k_new.bytes)],
                 outs=[(q, q.bytes), (k_new, k_new.bytes)], fusion=ep("rope"))

    # ---- KV cache (or saved K/V in training)
    if a.kind == "sliding" and a.window and not c.training:
        resident_tokens = min(S, a.window)     # ring buffer of the window
    else:
        resident_tokens = S                    # full cache; training keeps every K/V for the backward pass
    kv_cls = "activation" if c.training else "kv_cache"
    kv_bytes_tok = 2 * kv * hd * _fb(c.kv)
    cache = b.tensor(f"{b.prefix}.kv", kv_cls, B * resident_tokens * kv_bytes_tok, c.kv, shared=False)
    # each sequence stores its newest min(T, slots) tokens: a prefill longer than the window keeps only the last W
    # (the reference's sliding cache layer slices the last W - 1 before storing); older ones are never written
    stored = B * min(T, resident_tokens)
    b.vector("kv_append", shape=(stored, 2 * kv * hd), vops=_v(convert=2 * stored * kv * hd) if c.kv != c.act else {},
             ins=[(k_new, k_new.bytes * stored / tok), (v_new, v_new.bytes * stored / tok)],
             outs=[(cache, stored * kv_bytes_tok)], fusion=ep("kv_append"))

    # ---- which keys each query sees
    def keys_decode() -> float:
        if a.kind == "sliding" and a.window:
            return float(min(S, a.window))
        if a.kind == "sparse_indexed" and a.indexer is not None:
            r, bud = a.indexer.compress_ratio, a.indexer.budget_tokens
            complete = S // r
            return float(min(complete, bud // r) * r + (S - complete * r))
        return float(S)

    def keys_causal_sum() -> float:
        """Sum over the T new queries (positions S-T+1..S) of keys each one sees."""
        lo = S - T  # tokens before the first new query
        if a.kind == "sliding" and a.window:
            W = a.window

            def f(n: int) -> float:  # sum_{i=1..n} min(i, W)
                return n * (n + 1) / 2.0 if n <= W else W * (W + 1) / 2.0 + (n - W) * W
            return f(S) - f(lo)
        if a.kind == "sparse_indexed" and a.indexer is not None:
            r, bud = a.indexer.compress_ratio, a.indexer.budget_tokens

            def f(n: int) -> float:  # sum_{i=1..n} [min(i - i%r, bud) + i%r]
                if n <= bud:
                    return n * (n + 1) / 2.0
                tail = n - bud
                cycles, rem = divmod(tail, r)
                start = (bud + 1) % r
                mods = cycles * r * (r - 1) / 2.0 + sum((start + j) % r for j in range(rem))
                return bud * (bud + 1) / 2.0 + tail * bud + mods
            return f(S) - f(lo)
        return S * (S + 1) / 2.0 - lo * (lo + 1) / 2.0

    dense = c.opt.attention_impl == "dense_masked"
    if c.phase == "decode" and T == 1:
        n_keys = float(resident_tokens) if dense else keys_decode()
        key_sum = n_keys * T
    else:
        n_keys = float(S)
        key_sum = n_keys * T if dense else keys_causal_sum()

    # ---- where K and V are read from: the cache (decode: the keys the query sees; prefill: all S), or, for a
    # windowed prefill longer than the window, the fresh projections (the W-slot cache never holds all S tokens)
    k_src: Tensor = cache
    v_src: Tensor = cache
    if c.phase == "decode":
        k_bytes = v_bytes = B * n_keys * kv_bytes_tok / 2.0
    elif resident_tokens < S:
        k_src, v_src, k_bytes, v_bytes = k_new, v_new, k_new.bytes, v_new.bytes
    else:
        k_bytes = v_bytes = B * S * kv_bytes_tok / 2.0

    # ---- sparse indexer (Qwen4 QSA)
    if a.indexer is not None:
        ix = a.indexer
        # The reference sums the ReLU scores of ALL indexer heads before its top-k, and its TP plan runs index_qk_proj
        # "colwise_gather_output": each chip computes 1/tp of the projection's output columns and all-gathers them, so
        # every chip then scores with every head (the same work per chip at any tp).
        ixh = ix.n_heads
        ix_out = (ix.n_heads + ix.n_kv_heads) * ix.head_dim
        ix_out_chip = _div(ix_out, tp, "indexer (n_heads + kv_heads) * head_dim (colwise over tp)")
        wix = b.weight("attn.indexer_proj", "attn", d * ix_out_chip, d * ix_out, matrices=[(ix_out, d, 1)],
                       tp_sharded=tp > 1)
        iq = b.act("index_qk", tok * ix_out)
        b.matmul("indexer_proj", tok, ix_out_chip, d, w=wix, component="attn",
                 ins=[(x, x.bytes)], outs=[(iq, iq.bytes * ix_out_chip / ix_out)],
                 fusion=ep("indexer_proj.gemm_epilogue"))
        b.collective("indexer_proj.tp_allgather", "all_gather", iq.bytes, tp, "tp")
        wixn = b.weight("attn.indexer_norms", "vector", 2 * ix.head_dim, 2 * ix.head_dim, is_matrix=False)
        groups_total = math.ceil(S / ix.compress_ratio)
        ik_fmt = c.kv
        icache = b.tensor(f"{b.prefix}.index_k", kv_cls, B * groups_total * ix.n_kv_heads * ix.head_dim * _fb(ik_fmt),
                          ik_fmt, shared=False)
        # keys of the unfinished group wait (uncompressed) until the group completes: r - 1 slots per sequence
        tail = b.tensor(f"{b.prefix}.index_tail", "recurrent_state" if not c.training else "activation",
                        B * (ix.compress_ratio - 1) * ix.n_kv_heads * ix.head_dim * _fb(ik_fmt), ik_fmt, shared=False)
        new_groups = (math.floor(S / ix.compress_ratio) - math.floor((S - T) / ix.compress_ratio)) * B
        if c.phase == "decode":
            new_groups = B * T / ix.compress_ratio       # amortized: one compressed key every r tokens
        b.vector("indexer_compress", shape=(tok * ixh, ix.head_dim), vops=_vadd(_rms(tok * ixh, ix.head_dim), _v(rotate=tok * ixh * ix.head_dim),
                                           _v(add=tok * ix.head_dim), _rms(new_groups, ix.head_dim),
                                           _v(rotate=new_groups * ix.head_dim)),
                 ins=[(iq, iq.bytes), (wixn, wixn.bytes)], outs=[(icache, new_groups * ix.head_dim * _fb(ik_fmt))],
                 rw=[(tail, tail.bytes if c.phase == "decode" else 0.0, tail.bytes)], fusion=ep("indexer"))
        # scores: every query scans all complete compressed groups visible to it
        r = ix.compress_ratio
        if c.phase == "decode" and not dense:
            g_vis = float(S // r)                # only complete groups are candidates; the tail is appended
            g_sum = g_vis * T
        elif dense:
            g_vis = float(math.ceil(S / r))     # every query scores every candidate group (masked)
            g_sum = g_vis * T
        else:
            g_sum = _floor_sum(S, r) - _floor_sum(S - T, r)
            g_vis = float(S // r)
        sc_t = b.act("index_scores", B * T * ixh * max(1.0, g_vis), fmt=c.opt.score_fmt, transient=True)
        # the reference scores in fp32 (q.float() @ k.float()): both operands are widened first
        ik_read = B * g_vis * ix.n_kv_heads * ix.head_dim
        widen = (tok * ixh * ix.head_dim if iq.fmt != "fp32" else 0.0) + (ik_read if ik_fmt != "fp32" else 0.0)
        if widen:
            b.vector("indexer_operand_convert", _v(convert=widen), shape=(widen / ix.head_dim, ix.head_dim),
                     fusion=ep("indexer"))
        b.matmul("indexer_scores", ixh * T, max(1, _dim(g_sum / max(T, 1))), ix.head_dim, B * ix.n_kv_heads,
                 flops=2.0 * B * ixh * ix.head_dim * g_sum,
                 ins=[(iq, iq.bytes * ixh * ix.head_dim / ix_out), (icache, ik_read * _fb(ik_fmt))],
                 outs=[(sc_t, sc_t.bytes)], fusion=ep("indexer"), token_dim=False, cfmt="fp32")
        b.vector("indexer_topk", shape=(B * T, g_sum / max(T, 1)), vops=_v(compare=B * g_sum * (ixh + 1), add=B * g_sum * ixh),
                 ins=[(sc_t, sc_t.bytes)], fusion=ep("indexer"))
        if a.kind == "sparse_indexed" and not dense:
            sel = b.act("attn_selected_kv", B * T * n_keys * kv_bytes_tok / _fb(c.kv), fmt=c.kv, transient=True) \
                if c.phase == "decode" else None
            if sel is not None:
                rows = B * n_keys
                b.gather("kv_select", rows, kv_bytes_tok, src=[(cache, rows * kv_bytes_tok)],
                         outs=[(sel, sel.bytes)], fusion=ep("attention"))
                k_src = v_src = sel
                k_bytes = v_bytes = sel.bytes / 2.0

    # ---- Inkling relative position bias and sinks
    extra_vops: Dict[str, float] = {}
    if a.rel_bias_dim:
        wr = b.weight("attn.rel_proj", "attn", d * h * a.rel_bias_dim, d * a.n_heads * a.rel_bias_dim,
                      matrices=[(a.n_heads * a.rel_bias_dim, d, 1)], tp_sharded=shard_q)
        rs = b.act("attn_rel_states", tok * h * a.rel_bias_dim)
        b.matmul("rel_proj", tok, h * a.rel_bias_dim, d, w=wr, component="attn", ins=[(x, x.bytes)],
                 outs=[(rs, rs.bytes)], fusion=ep("rel_proj.gemm_epilogue"))
        wbank = b.weight("attn.rel_bank", "vector", a.rel_bias_dim * a.rel_extent + h * a.rel_bias_dim,
                         a.rel_bias_dim * a.rel_extent + a.n_heads * a.rel_bias_dim, is_matrix=False)
        b.vector("rel_clip", _l2clip(tok * h, a.rel_bias_dim), shape=(tok * h, a.rel_bias_dim), ins=[(rs, rs.bytes)], outs=[(rs, rs.bytes)],
                 fusion=ep("rel_clip.norm"))
        rl = b.act("attn_rel_logits", tok * h * a.rel_extent, fmt=c.opt.score_fmt, transient=True)
        b.matmul("rel_logits", tok * h, a.rel_extent, a.rel_bias_dim, w=wbank, ins=[(rs, rs.bytes)],
                 outs=[(rl, rl.bytes)], fusion=ep("attention"))
        within = min(n_keys, a.rel_extent) if c.phase == "decode" else min(float(S), float(a.rel_extent))
        extra_vops = _vadd(extra_vops, _v(add=B * h * T * within))
    if a.sinks:
        wsk = b.weight("attn.sink_proj", "attn", d * h, d * a.n_heads, matrices=[(a.n_heads, d, 1)], tp_sharded=shard_q)
        sk = b.act("attn_sinks", tok * h, fmt=c.opt.score_fmt, transient=True)
        b.matmul("sink_proj", tok, h, d, w=wsk, component="attn", ins=[(x, x.bytes)], outs=[(sk, sk.bytes)],
                 fusion=ep("attention"))

    # ---- scores, softmax, PV (one fusion group). Compute format: the reference's (see "Compute formats"); operands
    # held in another format (a quantized KV cache, sub-16-bit activations) are widened first, and the fp32
    # probabilities are cast to it before PV, as the eager reference (softmax in fp32, .to(query.dtype)) and
    # FlashAttention both do
    af = c.act_gemm_fmt
    rows = B * h * T
    widen = (tok * h * hd if q.fmt != af else 0.0) + sum(nb / _fb(t.fmt) for t, nb in ((k_src, k_bytes), (v_src, v_bytes))
                                                          if t.fmt != af)
    if widen:
        b.vector("attn_operand_convert", _v(convert=widen), shape=(widen / hd, hd), fusion=ep("attention"))
    scores = b.act("attn_scores", rows * n_keys, fmt=c.opt.score_fmt, transient=True)
    probs = scores if scores.fmt == af else b.act("attn_probs", rows * n_keys, fmt=af, transient=True)
    mean_keys = _dim(key_sum / max(T, 1))       # keys per query; causal / windowed prefill: the mean over queries
    b.matmul("qk", g * T, mean_keys, hd, B * kv, flops=2.0 * B * h * hd * key_sum, ins=[(q, q.bytes / qmul), (k_src, k_bytes)],
             outs=[(scores, scores.bytes)], fusion=ep("attention"), token_dim=False, recompute=True, cfmt=af)
    width_sum = key_sum + (T * 1.0 if a.sinks else 0.0)
    cast = _v(convert=B * h * key_sum) if probs is not scores else {}
    reduction = None
    if (a.kind in ("full", "sliding") and not c.training and not dense and S >= T
            and not a.sinks and not a.rel_bias_dim and (k_src is cache or T == S)):
        packed = k_src is cache and v_src is cache
        reduction = SoftmaxReduction(mask="sliding" if a.kind == "sliding" else "causal",
                                     query_offset=S - T, key_extent=int(n_keys), query_heads_per_kv=g,
                                     key_offset=S - int(n_keys), window=a.window if a.kind == "sliding" else None,
                                     kv_layout="packed" if packed else "separate", working_fmt=scores.fmt)
    b.vector("softmax", shape=(rows, width_sum / max(T, 1)),
             vops=_vadd(_softmax(B * h, width_sum), _v(mul=B * h * key_sum), extra_vops, cast),
             ins=[(scores, scores.bytes)], outs=[(probs, probs.bytes)], fusion=ep("attention"),
             softmax_reduction=reduction)
    ao = b.act("attn_out", tok * h * hd)
    b.matmul("pv", g * T, hd, mean_keys, B * kv, flops=2.0 * B * h * hd * key_sum,
             ins=[(probs, probs.bytes), (v_src, v_bytes)], outs=[(ao, ao.bytes)], fusion=ep("attention"),
             token_dim=False, cfmt=af)

    # ---- output gate and o_proj
    if a.output_gate == "fused_q":
        b.vector("out_gate", shape=(tok, h * hd), vops=_vadd(_sigmoid(tok * h * hd), _v(mul=tok * h * hd)),
                 ins=[(ao, ao.bytes), (q, q.bytes / 2)], outs=[(ao, ao.bytes)], fusion=ep("o_proj.gemm_epilogue"))
    elif a.output_gate == "separate":
        wg = b.weight("attn.gate_proj", "attn", d * h * hd, d * full_q, matrices=[(full_q, d, 1)], tp_sharded=shard_q)
        gt = b.act("attn_gate", tok * h * hd, transient=True)
        b.matmul("gate_proj", tok, h * hd, d, w=wg, component="attn", ins=[(x, x.bytes)], outs=[(gt, gt.bytes)],
                 fusion=ep("gate_proj.gemm_epilogue"))
        b.vector("out_gate", shape=(tok, h * hd), vops=_vadd(_sigmoid(tok * h * hd), _v(mul=tok * h * hd)),
                 ins=[(ao, ao.bytes), (gt, gt.bytes)], outs=[(ao, ao.bytes)], fusion=ep("gate_proj.gemm_epilogue"))
    wo = b.weight("attn.o_proj", "attn", h * hd * d + (d if a.o_bias else 0), full_q * d + (d if a.o_bias else 0),
                  matrices=[(d, full_q, 1)], tp_sharded=shard_q)
    b.matmul("o_proj", tok, d, h * hd, w=wo, component="attn", ins=[(ao, ao.bytes)], outs=[(out, out.bytes)],
             fusion=ep("o_proj.gemm_epilogue"))
    if a.o_bias:
        b.vector("o_proj.bias", _v(add=tok * d), shape=(tok, d), fusion=ep("o_proj.gemm_epilogue"))
    if shard_q:
        b.collective("attn.tp_allreduce", "all_reduce", out.bytes, tp, "tp")


def _gated_deltanet(b: _Builder, ls: LayerSpec, gsp: LinearAttentionSpec, x: Tensor, out: Tensor) -> None:
    c, d = b.c, b.cfg.hidden_size
    tp, tok, B, T = c.tp, c.tok, c.B, c.T
    hk = _div(gsp.n_qk_heads, tp, "linear_num_key_heads")
    hv = _div(gsp.n_v_heads, tp, "linear_num_value_heads")
    dk, dv = gsp.k_head_dim, gsp.v_head_dim
    conv_dim = 2 * hk * dk + hv * dv
    sh = tp > 1
    ep = b.name
    wqkv = b.weight("gdn.in_proj_qkv", "linear_attn", d * conv_dim, d * gsp.conv_dim, matrices=[(gsp.conv_dim, d, 1)], tp_sharded=sh)
    qkv = b.act("gdn_qkv", tok * conv_dim)
    b.matmul("in_proj_qkv", tok, conv_dim, d, w=wqkv, component="linear_attn", ins=[(x, x.bytes)],
             outs=[(qkv, qkv.bytes)], fusion=ep("in_proj_qkv.gemm_epilogue"))
    z = None
    if gsp.output_gate:
        wz = b.weight("gdn.in_proj_z", "linear_attn", d * hv * dv, d * gsp.n_v_heads * dv, matrices=[(gsp.n_v_heads * dv, d, 1)], tp_sharded=sh)
        z = b.act("gdn_z", tok * hv * dv)
        b.matmul("in_proj_z", tok, hv * dv, d, w=wz, component="linear_attn", ins=[(x, x.bytes)],
                 outs=[(z, z.bytes)], fusion=ep("in_proj_z.gemm_epilogue"))
    wab = b.weight("gdn.in_proj_ab", "linear_attn", 2 * d * hv, 2 * d * gsp.n_v_heads, matrices=[(gsp.n_v_heads, d, 2)], tp_sharded=sh)
    ab = b.act("gdn_ab", tok * 2 * hv)
    b.matmul("in_proj_ab", tok, 2 * hv, d, w=wab, component="linear_attn", ins=[(x, x.bytes)],
             outs=[(ab, ab.bytes)], fusion=ep("in_proj_ab.gemm_epilogue"))
    wvec = b.weight("gdn.vectors", "vector", conv_dim * gsp.conv_kernel + 2 * hv + dv,
                    gsp.conv_dim * gsp.conv_kernel + 2 * gsp.n_v_heads + dv, is_matrix=False)
    # causal depthwise conv over q|k|v (+ silu), conv state of kernel-1 columns per sequence
    cs_fmt = b.cfg.conv_state_fmt or c.act
    cs = b.tensor(f"L{ls.index}.gdn_conv_state", "recurrent_state" if not c.training else "activation",
                  B * gsp.conv_kernel * conv_dim * _fb(cs_fmt), cs_fmt, shared=False)    # K columns, see _CONV_STATE
    st_rw = (cs.bytes, cs.bytes) if c.phase == "decode" else (0.0, cs.bytes)
    b.vector("conv1d", shape=(tok, conv_dim), vops=_vadd(_v(fma=tok * conv_dim * gsp.conv_kernel), _silu(tok * conv_dim)),
             ins=[(qkv, qkv.bytes), (wvec, wvec.bytes)], outs=[(qkv, qkv.bytes)], rw=[(cs, *st_rw)],
             fusion=ep("conv1d"))
    # l2norm(q, k) (k-heads repeated to v-heads in the kernel), beta = sigmoid(b), g = -exp(A) softplus(a + dt)
    b.vector("qk_l2norm_gates", shape=(tok * 2 * hv, dk), vops=_vadd(_l2clip(tok * 2 * hv, dk), _sigmoid(tok * hv),
                                       _v(exp=2 * tok * hv, add=2 * tok * hv, mul=tok * hv)),
             ins=[(qkv, qkv.bytes), (ab, ab.bytes)], outs=[(qkv, qkv.bytes)], fusion=ep("gdn"))
    st_fmt = c.state or gsp.state_fmt
    state = b.tensor(f"L{ls.index}.gdn_state", "recurrent_state" if not c.training else "activation",
                     B * hv * dk * dv * _fb(st_fmt), st_fmt, shared=False)
    core = b.act("gdn_core_out", tok * hv * dv)
    sbytes = state.bytes
    st_t = b.act("gdn_state_work", B * hv * dk * dv, fmt=st_fmt, transient=True)
    if c.phase == "decode":
        # Recurrent update per (sequence, value head, token), as the reference and fused-recurrent kernels run it:
        # an elementwise / GEMV memory-bound update of the dk x dv state (vector units, not the MAC array).
        grp = ep("gdn_recurrent")
        n = B * hv * T
        # S <- exp(g) * S
        b.vector("state_decay", _v(exp=n, mul=n * dk * dv), shape=(n, dk * dv), rw=[(state, sbytes, 0.0)],
                 outs=[(st_t, sbytes)], fusion=grp)
        # kv_mem[v] = sum_k S[k, v] k[k]: dk-long dot products, one per value column
        b.vector("kv_mem", _v(fma=n * dk * dv), shape=(n * dv, dk), ins=[(st_t, sbytes), (qkv, qkv.bytes)], fusion=grp)
        # delta = beta * (v - kv_mem)
        b.vector("delta", _v(add=n * dv, mul=n * dv), shape=(n, dv), fusion=grp)
        # S[k, v] += k[k] delta[v]: rank-1 update, one fma per state element
        b.vector("state_update", _v(fma=n * dk * dv), shape=(n, dk * dv), rw=[(st_t, sbytes, sbytes)], fusion=grp)
        # o[v] = sum_k S[k, v] q[k]
        b.vector("readout", _v(fma=n * dk * dv), shape=(n * dv, dk), ins=[(st_t, sbytes)], outs=[(core, core.bytes)],
                 fusion=grp)
        b.vector("state_store", {}, shape=(B * hv, dk * dv), ins=[(st_t, sbytes)], rw=[(state, 0.0, sbytes)], fusion=grp)
    else:
        if c.opt.gdn_chunk_size is None:
            raise ValueError("prefill/training of Gated DeltaNet layers needs BuildOptions.gdn_chunk_size (the chunk "
                             "length of the chunked gated-delta-rule kernel; the HF reference and FLA use 64)")
        C = int(c.opt.gdn_chunk_size)
        nck = B * hv * math.ceil(T / C)
        grp = ep("gdn_chunk")
        tmp = b.act("gdn_chunk_tmp", nck * C * C, fmt=c.opt.score_fmt, transient=True)
        b.matmul("chunk_kk", C, C, dk, nck, ins=[(qkv, qkv.bytes)], outs=[(tmp, tmp.bytes)], fusion=grp,
                 token_dim=False, recompute=True)
        b.matmul("chunk_qk", C, C, dk, nck, ins=[(qkv, qkv.bytes)], outs=[(tmp, tmp.bytes)], fusion=grp,
                 token_dim=False, recompute=True)
        # pairwise decays exp(cum_i - cum_j) and their application to the C x C products
        b.vector("chunk_decay", shape=(nck * C, C), vops=_v(exp=nck * C * C, mul=2 * nck * C * C),
                 ins=[(tmp, tmp.bytes)], outs=[(tmp, tmp.bytes)], fusion=grp)
        # UT transform: unit-lower-triangular solves (TRSM) for beta*V and the decayed beta*K right-hand sides;
        # forward substitution does n(n-1)/2 multiply-adds per right-hand-side column
        b.matmul("chunk_solve", C, dk + dv, C, nck, flops=2.0 * nck * (dk + dv) * C * (C - 1) / 2.0,
                 ins=[(tmp, tmp.bytes)], outs=[(tmp, tmp.bytes)], fusion=grp, token_dim=False)
        b.matmul("chunk_state_k", C, dv, dk, nck, ins=[(st_t, sbytes)], fusion=grp, token_dim=False, recompute=True)
        b.matmul("chunk_state_q", C, dv, dk, nck, ins=[(st_t, sbytes)], fusion=grp, token_dim=False, recompute=True)
        b.matmul("chunk_intra_av", C, dv, C, nck, ins=[(tmp, tmp.bytes)], outs=[(core, core.bytes)], fusion=grp,
                 token_dim=False)
        b.matmul("chunk_state_update", dk, dv, C, nck, outs=[(st_t, sbytes)], fusion=grp, token_dim=False,
                 recompute=True)
        if not c.training:
            b.vector("state_store", {}, shape=(B * hv, dk * dv), ins=[(st_t, sbytes)], rw=[(state, 0.0, sbytes)], fusion=grp)
    # gated RMSNorm with sigmoid(z) (output_gate_type), then out_proj
    ins = [(core, core.bytes), (wvec, 0.0)] + ([(z, z.bytes)] if z is not None else [])
    b.vector("gated_norm", shape=(tok * hv, dv), vops=_vadd(_rms(tok * hv, dv), _act(gsp.gate_act, tok * hv * dv),
                                                         _v(mul=tok * hv * dv)),
             ins=ins, outs=[(core, core.bytes)], fusion=ep("gated_norm.norm"))
    wout = b.weight("gdn.out_proj", "linear_attn", hv * dv * d, gsp.n_v_heads * dv * d, matrices=[(d, gsp.n_v_heads * dv, 1)], tp_sharded=sh)
    b.matmul("out_proj", tok, d, hv * dv, w=wout, component="linear_attn", ins=[(core, core.bytes)],
             outs=[(out, out.bytes)], fusion=ep("out_proj.gemm_epilogue"))
    if sh:
        b.collective("gdn.tp_allreduce", "all_reduce", out.bytes, tp, "tp")


def _dense_mlp(b: _Builder, m: MLPSpec, x: Tensor, out: Tensor, key: str = "mlp", component: str = "mlp",
               tokens: Optional[float] = None, intermediate: Optional[int] = None, allreduce: bool = True) -> None:
    c, d = b.c, b.cfg.hidden_size
    tok = c.tok if tokens is None else tokens
    f_full = m.intermediate if intermediate is None else intermediate
    f = _div(f_full, c.tp, f"{key}.intermediate_size")
    ep = b.name
    up_cols = 2 * f if m.gated else f
    wup = b.weight(f"{key}.gate_up", component, d * up_cols + (up_cols if m.bias else 0),
                   d * (2 if m.gated else 1) * f_full + ((2 if m.gated else 1) * f_full if m.bias else 0),
                   matrices=[(f_full, d, 2 if m.gated else 1)], tp_sharded=c.tp > 1)
    hmid = b.act(f"{key}_up", tok * up_cols, transient=True)
    b.matmul(f"{key}.gate_up", tok, up_cols, d, w=wup, component=component, ins=[(x, x.bytes)],
             outs=[(hmid, hmid.bytes)], fusion=ep(f"{key}.gate_up.gemm_epilogue"))
    act = b.act(f"{key}_act", tok * f, transient=True)
    vops = _vadd(_act(m.activation, tok * f), _v(mul=tok * f)) if m.gated else _act(m.activation, tok * f)
    if m.bias:
        vops = _vadd(vops, _v(add=tok * up_cols))
    b.vector(f"{key}.act", shape=(tok, f), vops=vops, ins=[(hmid, hmid.bytes)], outs=[(act, act.bytes)],
             fusion=ep(f"{key}.gate_up.gemm_epilogue"), projection_epilogue="gated_pair" if m.gated else "pointwise")
    wdn = b.weight(f"{key}.down", component, f * d + (d if m.bias else 0), f_full * d + (d if m.bias else 0),
                   matrices=[(d, f_full, 1)], tp_sharded=c.tp > 1)
    b.matmul(f"{key}.down", tok, d, f, w=wdn, component=component, ins=[(act, act.bytes)], outs=[(out, out.bytes)],
             fusion=ep(f"{key}.down.gemm_epilogue"))
    if allreduce and c.tp > 1:
        b.collective(f"{key}.tp_allreduce", "all_reduce", out.bytes, c.tp, "tp")


def _moe(b: _Builder, ls: LayerSpec, m: MLPSpec, x: Tensor, out: Tensor) -> None:
    c, d = b.c, b.cfg.hidden_size
    tp, ep_deg, tok = c.tp, c.ep, c.tok
    E, k = m.n_experts, m.top_k
    if E % ep_deg:
        raise ValueError(f"num_experts={E} is not divisible by ep={ep_deg}")
    e_chip = E // ep_deg
    etp, span = _ep_layout(tp, ep_deg)                 # expert-TP inside an EP rank; dp replicas per EP group
    f = _div(m.intermediate, etp, "moe_intermediate_size (expert TP)")
    nm = b.name
    # router (replicated)
    wr = b.weight("moe.router", "router", E * d + (E if m.router_bias else 0), E * d + (E if m.router_bias else 0),
                  matrices=[(E, d, 1)])
    logits = b.act("router_logits", tok * E, fmt=c.opt.score_fmt, transient=True)
    b.matmul("router", tok, E, d, w=wr, component="router", ins=[(x, x.bytes)], outs=[(logits, logits.bytes)],
             fusion=nm("router.gemm_epilogue"))
    score = _sigmoid(tok * E) if m.router_score == "sigmoid" else _softmax(tok, E)
    b.vector("router_topk", shape=(tok, E), vops=_vadd(score, _v(compare=tok * E, add=tok * k, div=tok * k, mul=tok * k)),
             ins=[(logits, logits.bytes)], fusion=nm("router.gemm_epilogue"))
    # The EP group holds the tokens of `span` dp replicas; they are routed to this chip's experts
    # [r*E/ep, (r+1)*E/ep) of the most loaded rank r. Uniform routing: q_e = k/E; measured routing:
    # BuildOptions.expert_probs[layer].
    group_tokens = tok * span
    probs = None
    if c.opt.expert_probs is not None and ls.index in c.opt.expert_probs:
        probs = [float(v) for v in c.opt.expert_probs[ls.index]]
        _check_probs(probs, E, k)
    rank = 0
    if probs is None:
        q_chip = [k / float(E)] * e_chip
    else:
        ranks = [probs[r * e_chip:(r + 1) * e_chip] for r in range(ep_deg)]
        rank, q_chip = max(enumerate(ranks), key=lambda item: sum(item[1]))
    assign = group_tokens * sum(q_chip)                # (token, expert) pairs landing on this chip's experts
    # Each microbatch routes its own tokens and fetches the experts they touch: unique experts per microbatch
    # come from tokens / microbatches, and the fetch repeats once per microbatch.
    mbs = c.mb
    tok_mb = group_tokens / mbs
    uniq_mb = float(sum(1.0 - (1.0 - qe) ** tok_mb for qe in q_chip))
    b.unique_experts[b.prefix] = uniq_mb
    perm = b.act("moe_permuted", assign * d)
    b.gather("moe_permute", assign, d * _fb(c.act), src=[(x, x.bytes)], outs=[(perm, perm.bytes)],
             fusion=nm("moe_dispatch"))
    # dispatch: the group's tokens are split evenly over its ep members (sequence-parallel inside a TP group),
    # each sends top_k copies of its tokens: send buffer = group_tokens / ep * k * d
    a2a = group_tokens / ep_deg * k * d * _fb(c.act)
    b.collective("moe.ep_dispatch", "all_to_all", a2a, ep_deg, "ep")
    # expert weights: banks of e_chip experts; the touched ones are gathered
    n_up = 2 if m.gated else 1
    w13 = b.weight("moe.experts.gate_up", "experts", e_chip * n_up * f * d, E * n_up * m.intermediate * d,
                   matrices=[(m.intermediate, d, e_chip * n_up)], tp_sharded=etp > 1, expert=True, shard=etp)
    w2 = b.weight("moe.experts.down", "experts", e_chip * f * d, E * m.intermediate * d,
                  matrices=[(d, m.intermediate, e_chip)], tp_sharded=etp > 1, expert=True, shard=etp)
    if not c.training:
        experts = {str(rank * e_chip + i): {"probability": q, "expected_reads": mbs * (1.0 - (1.0 - q) ** tok_mb)}
                   for i, q in enumerate(q_chip)}
        b.expert_banks[w13.name] = b.expert_banks[w2.name] = {"layer": ls.index, "ep_rank": rank, "experts": experts}
    per_exp = (w13.bytes + w2.bytes) / e_chip
    fetched = uniq_mb * mbs                             # expert slices fetched over the step
    sel13, sel2 = fetched * w13.bytes / e_chip, fetched * w2.bytes / e_chip
    # the selected experts' weights are fetched by data-dependent addressing: the gather holds that traffic and
    # the grouped GEMMs below declare the same banks as their weight operand (zero-byte accesses)
    b.gather("experts.select", fetched, per_exp, src=[(w13, sel13), (w2, sel2)], fusion=nm("experts"))
    # Grouped GEMMs per microbatch: the expected assignments spread over the expected touched experts as integer
    # token counts (some experts get one row more), so m * n * k * count is the FLOP count and mappers see the
    # real per-expert row counts.
    shapes = _expert_rows(assign / mbs, uniq_mb)
    b.moe_shapes[b.prefix] = {"assignments_per_microbatch": assign / mbs, "unique_experts_per_microbatch": uniq_mb,
                              "microbatches": mbs, "gemms_per_microbatch": [list(t) for t in shapes]}
    hmid = b.act("moe_up", assign * n_up * f, transient=True)
    # each grouped GEMM reads the weights of its `cnt` experts (share of the gathered slices by GEMM count) and the
    # activations of its rows * cnt assignments (share of the permuted rows by row count)
    inst = sum(cnt for _, cnt in shapes) or 1
    n_rows = sum(rows * cnt for rows, cnt in shapes) or 1
    for suffix, (rows, cnt) in zip(("", ".rest"), shapes):
        share, rshare = cnt / inst, rows * cnt / n_rows
        b.matmul(f"experts.gate_up{suffix}", rows, n_up * f, d, cnt * mbs, w=w13, w_operand=sel13 * share,
                 component="experts", ins=[(perm, perm.bytes * rshare)], outs=[(hmid, hmid.bytes * rshare)],
                 fusion=nm("experts"), token_dim=False)
    act = b.act("moe_act", assign * f, transient=True)
    vops = _vadd(_silu(assign * f), _v(mul=assign * f))
    if m.act_softcap:
        vops = _vadd(vops, _tanh(2 * assign * f), _v(mul=4 * assign * f))
    b.vector("experts.act", vops, shape=(assign, f), ins=[(hmid, hmid.bytes)], outs=[(act, act.bytes)], fusion=nm("experts"))
    eo = b.act("moe_expert_out", assign * d)
    for suffix, (rows, cnt) in zip(("", ".rest"), shapes):
        share, rshare = cnt / inst, rows * cnt / n_rows
        b.matmul(f"experts.down{suffix}", rows, d, f, cnt * mbs, w=w2, w_operand=sel2 * share, component="experts",
                 ins=[(act, act.bytes * rshare)], outs=[(eo, eo.bytes * rshare)], fusion=nm("experts"), token_dim=False)
    b.collective("moe.ep_combine", "all_to_all", a2a, ep_deg, "ep")
    b.vector("moe_combine", _v(mul=assign * d, add=assign * d), shape=(assign, d), ins=[(eo, eo.bytes)], outs=[(out, out.bytes)],
             fusion=nm("moe_combine"))
    if m.n_shared_experts:
        sh_out = b.act("moe_shared_out", tok * d)
        for s in range(m.n_shared_experts):
            _dense_mlp(b, MLPSpec("dense", m.shared_intermediate, gated=m.gated), x, sh_out,
                       key=f"moe.shared{s}" if m.n_shared_experts > 1 else "moe.shared", component="shared_expert",
                       allreduce=False)
        if m.shared_gate:
            wsg = b.weight("moe.shared_gate", "shared_expert", d, d, matrices=[(1, d, 1)])
            sg = b.act("moe_shared_gate", tok, transient=True)
            b.matmul("shared_gate", tok, 1, d, w=wsg, component="shared_expert", ins=[(x, x.bytes)],
                     outs=[(sg, sg.bytes)], fusion=nm("shared_gate.gemm_epilogue"))
            b.vector("shared_gate_apply", shape=(tok, d), vops=_vadd(_sigmoid(tok), _v(mul=tok * d, add=tok * d)),
                     ins=[(sg, sg.bytes), (sh_out, sh_out.bytes)], rw=[(out, out.bytes, out.bytes)],
                     fusion=nm("shared_gate.gemm_epilogue"))
        else:
            b.vector("shared_add", _v(add=tok * d), shape=(tok, d), ins=[(sh_out, sh_out.bytes)], rw=[(out, out.bytes, out.bytes)])
    if tp > 1:
        if etp == 1 and not m.n_shared_experts:
            # whole experts per device (ep >= tp): the combine returns each member its own complete slice of the
            # tokens (tok / tp of its replica), so one all-gather over tp restores the replicated layout -- what the
            # reference's all-to-all EP does (Shard(0) -> Replicate after its combine)
            b.collective("moe.tp_allgather", "all_gather", out.bytes, tp, "tp")
        else:
            # expert TP (partial sums over tp / ep devices) or a TP-sharded shared expert (partial sums over tp):
            # the summed output is reduced over tp
            b.collective("moe.tp_allreduce", "all_reduce", out.bytes, tp, "tp")


def _hc_pre(b: _Builder, key: str, hyper: Tensor, mixed: Tensor, with_inject: bool, layer: Optional[int]) -> None:
    """Gated residual: mix n streams into one block input (+ per-stream injection weights)."""
    c, cfg, d = b.c, b.cfg, b.cfg.hidden_size
    hc = cfg.hyper_connections
    assert hc is not None
    n, r, tok = hc.n_streams, hc.lowrank, c.tok
    w = n * d
    grp = b.name(f"{key}")
    wn = b.weight(f"{key}.hc_norm", "vector", w, w, is_matrix=False, layer=layer)
    normed = b.act("hc_normed", tok * w, transient=True)
    b.vector(f"{key}.hc_norm", _rms(tok * n, d), shape=(tok * n, d), ins=[(hyper, hyper.bytes), (wn, wn.bytes)], outs=[(normed, normed.bytes)],
             fusion=grp)
    wd = b.weight(f"{key}.mix_down", "hc", w * r, w * r, matrices=[(r, w, 1)], layer=layer)
    lo = b.act("hc_lowrank", tok * r, transient=True)
    b.matmul(f"{key}.mix_down", tok, r, w, w=wd, component="hc", ins=[(normed, normed.bytes)], outs=[(lo, lo.bytes)],
             fusion=grp)
    b.vector(f"{key}.mix_act", _vadd(_silu(tok * r), _v(div=tok * r)), shape=(tok, r), ins=[(lo, lo.bytes)], outs=[(lo, lo.bytes)],
             fusion=grp)
    wu = b.weight(f"{key}.mix_up", "hc", r * w, r * w, matrices=[(w, r, 1)], layer=layer)
    gate = b.act("hc_gate", tok * w, transient=True)
    b.matmul(f"{key}.mix_up", tok, w, r, w=wu, component="hc", ins=[(lo, lo.bytes)], outs=[(gate, gate.bytes)],
             fusion=grp)
    b.vector(f"{key}.mix", shape=(tok * d, n), vops=_vadd(_sigmoid(tok * w), _v(mul=tok * w, reduce=tok * w, div=tok * d)),
             ins=[(gate, gate.bytes), (normed, normed.bytes)], outs=[(mixed, mixed.bytes)], fusion=grp)
    if with_inject:
        wi = b.weight(f"{key}.inject", "hc", n * w, n * w, matrices=[(n, w, 1)], layer=layer)
        iw = b.act("hc_inject_w", tok * n, transient=True)
        b.matmul(f"{key}.inject_w", tok, n, w, w=wi, component="hc", ins=[(normed, normed.bytes)],
                 outs=[(iw, iw.bytes)], fusion=grp)
        b.vector(f"{key}.inject_act", shape=(tok, n), vops=_vadd(_sigmoid(tok * n), _v(mul=2 * tok * n)), ins=[(iw, iw.bytes)],
                 outs=[(iw, iw.bytes)], fusion=grp)


def _hc_post(b: _Builder, key: str, hyper: Tensor, block_out: Tensor) -> None:
    c, hc, d = b.c, b.cfg.hyper_connections, b.cfg.hidden_size
    assert hc is not None
    n = hc.n_streams
    b.vector(f"{key}.inject", _v(fma=c.tok * n * d), shape=(c.tok, n * d), ins=[(block_out, block_out.bytes)],
             rw=[(hyper, hyper.bytes, hyper.bytes)], fusion=b.name(f"{key}.inject"))


def _ple(b: _Builder, ls: LayerSpec, hyper: Tensor) -> None:
    ng = ls.ngram
    assert ng is not None
    c, tok, B = b.c, b.c.tok, b.c.B
    tp = c.tp
    grp = b.name("ple")
    # hashed ids (integer mul/xor/mod), token-context state (ngram_size-1 ids per sequence)
    ctx = b.tensor(f"L{ls.index}.ple_token_context", "recurrent_state" if not c.training else "activation",
                   B * ng.context_tokens * _INT64_BYTES, "int8", shared=False)   # int64 ids, as bytes
    # hash: for each n-gram order n = 2..N, n multiplies and n-1 xors; then a modulo and an offset per head
    orders = range(2, ng.ngram_size + 1)
    b.vector("ple.hash", shape=(tok, ng.rows_per_token), vops=_v(mul=tok * sum(orders), add=tok * (sum(n - 1 for n in orders) + ng.rows_per_token),
                            div=tok * ng.rows_per_token),
             rw=[(ctx, ctx.bytes if c.phase == "decode" else 0.0, ctx.bytes)], fusion=grp)
    rows_chip = math.ceil(ng.n_rows / tp)
    tbl = b.weight("ple.table", "ngram_table", rows_chip * ng.row_dim, ng.n_rows * ng.row_dim,
                   matrices=[(ng.n_rows, ng.row_dim, 1)], tp_sharded=tp > 1)
    row_b = ng.row_dim * _fb(tbl.fmt)
    rows = tok * ng.rows_per_token / tp        # vocab-parallel: each chip fetches the rows it owns
    emb = b.act("ple_embed", tok * ng.embed_dim)
    b.gather("ple.gather", rows, row_b, src=[(tbl, rows * row_b)], outs=[(emb, emb.bytes)], fusion=grp,
             vops=_v(convert=rows * ng.row_dim) if tbl.fmt in _QUANTIZED else None)
    b.collective("ple.tp_allreduce", "all_reduce", emb.bytes, tp, "tp")
    wk = b.weight("ple.key_proj", "ple_proj", ng.embed_dim * ng.key_out, ng.embed_dim * ng.key_out,
                  matrices=[(ng.key_out, ng.embed_dim, 1)])
    key = b.act("ple_key", tok * ng.key_out, transient=True)
    b.matmul("ple.key_proj", tok, ng.key_out, ng.embed_dim, w=wk, component="ple_proj", ins=[(emb, emb.bytes)],
             outs=[(key, key.bytes)], fusion=grp)
    wv = b.weight("ple.value_proj", "ple_proj", ng.embed_dim * ng.value_out, ng.embed_dim * ng.value_out,
                  matrices=[(ng.value_out, ng.embed_dim, 1)])
    val = b.act("ple_value", tok * ng.value_out, transient=True)
    b.matmul("ple.value_proj", tok, ng.value_out, ng.embed_dim, w=wv, component="ple_proj", ins=[(emb, emb.bytes)],
             outs=[(val, val.bytes)], fusion=grp)
    wvec = b.weight("ple.vectors", "vector", ng.n_norms * ng.key_out + ng.key_out * ng.conv_kernel,
                    ng.n_norms * ng.key_out + ng.key_out * ng.conv_kernel, is_matrix=False)
    n = ng.key_out // ng.value_out
    wide = tok * ng.key_out
    cs_fmt = b.cfg.conv_state_fmt or c.act
    cst = b.tensor(f"L{ls.index}.ple_conv_state", "recurrent_state" if not c.training else "activation",
                   B * (ng.conv_kernel - 1) * ng.conv_dilation * ng.key_out * _fb(cs_fmt), cs_fmt, shared=False)
    vops = _vadd(_rms(tok * n, ng.value_out), _rms(tok * n, ng.value_out),      # norm_key, norm_query
                 _v(mul=wide, reduce=wide, rsqrt=tok * n, compare=tok * n),       # dot -> signed sqrt
                 _sigmoid(tok * n), _v(mul=wide),                                 # gated value
                 _rms(tok * n, ng.value_out),                                     # norm_conv
                 _v(fma=wide * ng.conv_kernel), _silu(wide), _v(add=2 * wide))    # dilated conv, residual adds
    b.vector("ple.gate_conv", shape=(tok * n, ng.value_out), vops=vops, ins=[(key, key.bytes), (val, val.bytes), (wvec, wvec.bytes)],
             rw=[(hyper, hyper.bytes, hyper.bytes), (cst, cst.bytes if c.phase == "decode" else 0.0, cst.bytes)],
             fusion=grp)


def _block_attn_res(b: _Builder, key: str, n_queries: int, n_src: int, src: Tensor, outs: Sequence[Tensor],
                    query: Optional[Tensor]) -> None:
    """Learned-query softmax over ``n_src`` block states per token (Inkling attention residuals)."""
    c, d, tok = b.c, b.cfg.hidden_size, b.c.tok
    grp = b.name(f"{key}.attention")
    sbytes = tok * n_src * d * _fb(c.act)
    normed = b.act("attn_res_normed", tok * n_src * d, fmt=c.opt.score_fmt, transient=True)
    b.vector(f"{key}.norm", _rms(tok * n_src, d), shape=(tok * n_src, d), ins=[(src, sbytes)],
             outs=[(normed, normed.bytes)], fusion=grp)
    sc = b.act("attn_res_scores", tok * n_queries * n_src, fmt=c.opt.score_fmt, transient=True)
    # the learned queries are parameters: this is a weight-operand GEMM [n_queries, d] x [d, n_src] per token
    # the reference runs the block attention in fp32 (stacked_states.float(), query.float()): the operands' format
    b.matmul(f"{key}.scores", n_queries, n_src, d, tok, w=query, ins=[(normed, normed.bytes)], outs=[(sc, sc.bytes)],
             fusion=grp, token_dim=False, cfmt=normed.fmt)
    b.vector(f"{key}.softmax", _softmax(tok * n_queries, n_src), shape=(tok * n_queries, n_src), ins=[(sc, sc.bytes)], outs=[(sc, sc.bytes)], fusion=grp)
    b.matmul(f"{key}.mix", n_queries, d, n_src, tok, ins=[(sc, sc.bytes), (normed, normed.bytes)],
             outs=[(o, o.bytes) for o in outs], fusion=grp, token_dim=False, cfmt=normed.fmt)


def _message_gate(b: _Builder, key: str, x: Tensor, msg: Tensor, out: Optional[Tensor] = None) -> None:
    """(1 - forget) * x + gate * msg, written to ``out`` (default: ``x`` in place)."""
    c, d, tok = b.c, b.cfg.hidden_size, b.c.tok
    out = x if out is None else out
    lp = b.cfg.loop
    assert lp is not None
    r = lp.gate_rank
    grp = b.name(f"{key}")
    cat = b.act("msg_gate_in", tok * 2 * d, transient=True)
    b.vector(f"{key}.norm", _rms(2 * tok, d), shape=(2 * tok, d), ins=[(x, x.bytes), (msg, msg.bytes)], outs=[(cat, cat.bytes)], fusion=grp)
    wd = b.weight(f"{key}.down", "loop_ctrl", r * 2 * d, r * 2 * d, matrices=[(r, 2 * d, 1)])
    lo = b.act("msg_gate_lowrank", tok * r, fmt=c.opt.score_fmt, transient=True)
    b.matmul(f"{key}.down", tok, r, 2 * d, w=wd, component="loop_ctrl", ins=[(cat, cat.bytes)], outs=[(lo, lo.bytes)],
             fusion=grp)
    wfg = b.weight(f"{key}.forget_gain", "loop_ctrl", 2 * d * r, 2 * d * r, matrices=[(d, r, 2)])
    gates = b.act("msg_gates", tok * 2 * d, fmt=c.opt.score_fmt, transient=True)
    b.matmul(f"{key}.forget_gain", tok, 2 * d, r, w=wfg, component="loop_ctrl", ins=[(lo, lo.bytes)],
             outs=[(gates, gates.bytes)], fusion=grp)
    upd = [(x, x.bytes, x.bytes)] if out is x else [(x, x.bytes, 0.0), (out, 0.0, out.bytes)]
    b.vector(f"{key}.apply", shape=(tok, 2 * d), vops=_vadd(_tanh(2 * tok * d), _v(fma=2 * tok * d, add=tok * d)),
             ins=[(gates, gates.bytes), (msg, msg.bytes)], rw=upd, fusion=grp)


def _residual_conv(b: _Builder, key: str, ls: LayerSpec, x: Tensor) -> None:
    c, d, tok, B = b.c, b.cfg.hidden_size, b.c.tok, b.c.B
    kern = ls.residual_conv_kernel
    w = b.weight(f"{key}.taps", "vector", d * kern, d * kern, is_matrix=False)
    cs_fmt = b.cfg.conv_state_fmt or c.act
    cs = b.tensor(f"{b.prefix}.{key}.conv_state", "recurrent_state" if not c.training else "activation",
                  B * kern * d * _fb(cs_fmt), cs_fmt, shared=False)                      # K columns, see _CONV_STATE
    b.vector(f"{key}", shape=(tok, d), vops=_v(fma=tok * d * kern, add=tok * d, mul=tok * d),
             ins=[(x, x.bytes), (w, w.bytes)], outs=[(x, x.bytes)],
             rw=[(cs, cs.bytes if c.phase == "decode" else 0.0, cs.bytes)], fusion=b.name(f"{key}"))


# --------------------------------------------------------------------------------------
# Inkling attention-residual bookkeeping (follows the reference forward exactly)
# --------------------------------------------------------------------------------------


def _attn_res_plan(cfg: ModelConfig) -> List[Dict[str, int]]:
    """Per schedule entry: sources seen by attention_input / mlp_input / message_input."""
    ar, lp = cfg.attn_residual, cfg.loop
    assert ar is not None
    blk = ar.block_size
    plan: List[Dict[str, int]] = []
    bs = 0
    pre_bs = None
    prev_pass_bs = 0
    for (li, p) in cfg.schedule:
        if lp is not None and li == lp.start:
            if p == 0:
                pre_bs = bs
            else:
                if li == lp.start:
                    prev_pass_bs = bs
                    bs = pre_bs if pre_bs is not None else bs
        boundary = li % blk == 0
        entry = {"attn": (bs + 1) if li > 0 else 0, "mlp": bs + (1 if boundary else 0) + 1, "msg": 0}
        if lp is not None and p > 0 and pre_bs is not None:
            entry["msg"] = max(0, prev_pass_bs - (pre_bs + 1)) + 1
        plan.append(entry)
        if boundary:
            bs += 1
    plan.append({"final": bs + 1})
    return plan


# --------------------------------------------------------------------------------------
# step assembly
# --------------------------------------------------------------------------------------


def _sample_gathered_logits(b: _Builder, local: Tensor, rows: int, vocab: int) -> None:
    """Replicate equal-width shards, then draw one categorical token per row on every rank."""
    max_vocabulary = 1 << (int(FORMAT_BITS["int32"]) - 1)
    if not 1 <= vocab <= max_vocabulary:
        raise ValueError("distributed sampling requires valid token IDs representable as int32")
    tp = b.c.tp
    gathered = local
    if tp > 1:
        gathered = b.tensor("buf.gathered_logits", "activation", local.bytes * tp, local.fmt,
                            shared=False, scratch=True)
        b.collective("logits.tp_allgather", "all_gather", gathered.bytes, tp, "tp", accesses=(
            Access(local, read_bytes=local.bytes), Access(gathered, write_bytes=gathered.bytes),
        ))

    # Only valid token IDs in each query's rank blocks enter the distribution.
    points = rows * vocab
    scores = (gathered, points * _fb(local.fmt))
    widen = ("convert",) if local.fmt != "fp32" else ()
    reduction = ("compare",) * max(1, (vocab - 1).bit_length())
    maxima = b.act("sample_max", rows, fmt="fp32", scratch=True)
    # Use x itself when abs(x/c) <= sqrt(fp32 unit roundoff). Outside this
    # interval use z = expm1(-2*abs(x/c)), then c*copysign(z/(2+z), x).
    if b.cfg.logit_softcap:
        try:
            magnitude = struct.unpack("f", struct.pack("f", b.cfg.logit_softcap))[0]
        except (OverflowError, struct.error):
            magnitude = math.nan
        if not math.isfinite(magnitude) or magnitude <= 0:
            raise ValueError("logit softcap must be positive and finite in fp32, or zero to disable it")
        cap = ("div", "compare", "mul", "exp", "add", "div", "compare", "mul", "compare")
        capped = b.act("sample_capped", points, fmt="fp32", scratch=True)
        # Form the rounded scores once. Their actual maximum is the shift, including
        # when a finite-precision approximation gives adjacent inputs a different order.
        # The small-argument predicate runs concurrently with the exponential path.
        b.vector("sample.cap", _steps(widen + cap + ("compare",), points), shape=(rows, vocab),
                 dependency=widen + cap, cfmt="fp32", ins=[scores], outs=[(capped, capped.bytes)])
        scores, widen = (capped, capped.bytes), ()
    b.vector("sample.max", _vadd(_steps(widen, points), _v(compare=points)),
             shape=(rows, vocab), dependency=widen + reduction,
             cfmt="fp32", ins=[scores], outs=[(maxima, maxima.bytes)])

    # Every stored row has complete sibling pairs. A missing right child has zero
    # mass, including for a one-token vocabulary. Keep all levels for the descent.
    width = vocab
    leaves = b.act("sample_mass.0", rows * (width + width % 2), fmt="fp32", scratch=True)
    weight_steps = widen + ("add", "exp")
    b.vector("sample.weights", _steps(weight_steps, points), shape=(rows, width), dependency=weight_steps,
             cfmt="fp32", ins=[scores, (maxima, maxima.bytes)], outs=[(leaves, leaves.bytes)])
    levels = [leaves]
    while width > 2:
        width = (width + 1) // 2
        child = levels[-1]
        mass = b.act(f"sample_mass.{len(levels)}", rows * (width + width % 2), fmt="fp32", scratch=True)
        b.vector(f"sample.sum.{len(levels)}", _v(add=rows * width), shape=(rows, width), cfmt="fp32", dependency=("add",),
                 ins=[(child, child.bytes)], outs=[(mass, mass.bytes)])
        levels.append(mass)

    uniforms = b.act("sample_uniform", rows, fmt="fp32")
    # Split the threshold down the tree in parallel at each level. A negative
    # threshold marks an inactive subtree. Read both child masses before replacing
    # them with thresholds in the same slots; levels have disjoint storage.
    parent = uniforms
    selected = b.act("sample_selected", rows * vocab, fmt="int32", scratch=True)
    pair_predicates = 2 + 1 + 2  # threshold and mass tests, conjunction, two predicated selections
    for depth in reversed(range(len(levels))):
        children = levels[depth]
        pairs = int(children.bytes / (2 * _fb("fp32")))
        root = depth == len(levels) - 1
        # Root threshold t = u * (left + right). The right child wins iff
        # t >= left and right > 0. Inactive parents therefore never turn right.
        ops = _v(add=rows if root else 0, mul=rows if root else 0)
        branch = (("add", "mul") if root else ()) + ("compare", "compare")
        inputs = [(parent, pairs * _fb("fp32"))]
        if depth:
            # Two comparisons, a conjunction and two predicated selects per pair.
            # Predicate the subtraction on right_wins, then select the residual or
            # -1 for the right lane. Select -1 or the unchanged t for the left.
            ops = _vadd(ops, _v(compare=pair_predicates * pairs, add=pairs))
            b.vector(f"sample.split.{depth}", ops, shape=(rows, pairs // rows), cfmt="fp32", ins=inputs,
                     dependency=branch + ("add", "compare"),
                     rw=[(children, children.bytes, children.bytes)])
        else:
            # Write a one-hot int32 mask for valid leaves. Left wins iff the
            # parent is active and the right child did not win.
            ops = _vadd(ops, _v(compare=pair_predicates * pairs))
            b.vector("sample.select", ops, shape=(rows, pairs // rows), cfmt="fp32", dependency=branch + ("compare",),
                     ins=[*inputs, (children, children.bytes)], outs=[(selected, selected.bytes)])
        parent = children
    tokens = b.act("sampled_token", rows, fmt="int32")
    # The maximum of token-ID times the one-hot flag gives the selected int32 ID.
    b.vector("sample", _v(mul=points, compare=points), shape=(rows, vocab), cfmt="int32", dependency=("mul",) + reduction,
             ins=[(selected, selected.bytes)], outs=[(tokens, tokens.bytes)])
    b.assumptions.append(
        "Each TP rank builds the same fp32 pairwise mass tree over finite logits and uses the same supplied "
        "uniform in [0, 1) per query. Each rank returns the same int32 token ID. Uniform generation is "
        "outside the step."
    )


def _forward(b: _Builder, schedule: Sequence[Tuple[int, int]], first: bool, last: bool, logits_tokens: int,
             plan: Optional[List[Dict[str, int]]], sched_offset: int) -> None:
    c, cfg, d = b.c, b.cfg, b.cfg.hidden_size
    v_out = cfg.score_vocab_size
    tok, tp = c.tok, c.tp
    n_streams = cfg.n_streams
    if plan is not None:
        max_src = max(max(e.get("attn", 0), e.get("mlp", 0), e.get("msg", 0), e.get("final", 0)) for e in plan)
    else:
        max_src = 0

    def stream_tensors() -> Tuple[Tensor, Optional[Tensor]]:
        # residual stream (n streams for hyper-connection models) and attention-residual block states
        hy = b.act("residual", tok * n_streams * d)
        bs = b.act("block_states", tok * max_src * d) if cfg.attn_residual is not None else None
        return hy, bs

    hyper, block_states = stream_tensors()
    if first:
        b.prefix, b.layer = "", None
        b.serving_region, b.serving_application = "embedding", None
        v_chip = math.ceil(cfg.vocab_size / tp)
        emb = b.weight("embed_tokens", "embed_tokens", v_chip * d, cfg.vocab_size * d,
                       matrices=[(cfg.vocab_size, d, 1)], tp_sharded=tp > 1, layer=None)
        rb = d * _fb(emb.fmt)
        rows = tok / tp if tp > 1 else tok
        b.gather("embed", rows, rb, src=[(emb, rows * rb)], outs=[(hyper, hyper.bytes)],
                 vops=_v(convert=rows * d) if emb.fmt in _QUANTIZED else None)
        b.collective("embed.tp_allreduce", "all_reduce", tok * d * _fb(c.act), tp, "tp")
        if cfg.embedding_norm:
            wn = b.weight("embed_norm", "vector", d, d, is_matrix=False, layer=None)
            _norm(b, "embed_norm", tok, d, hyper, hyper, wn)

    for j, (li, p) in enumerate(schedule):
        ls = cfg.layers[li]
        b.layer = li
        b.prefix = f"L{li}" if not ls.looped else f"L{li}.p{p}"
        b.serving_region, b.serving_application = "attention", sched_offset + j
        pl = plan[sched_offset + j] if plan is not None else None
        # per-application tensors in training (saved for backward); reused buffers otherwise
        a = ls.mixer
        # q, k and v read distinct inputs when the layer has its own q/k/v residual inputs (Inkling global layers),
        # or when a looped pass gates them with separate messages (every Inkling loop layer after pass 0)
        sep = isinstance(a, AttentionSpec) and a.separate_qkv_inputs
        gated_qkv = pl is not None and p > 0 and bool(pl["msg"])
        x = b.act("block_in", tok * d)
        xk = b.act("block_in_k", tok * d) if (sep or gated_qkv) else x
        xv = b.act("block_in_v", tok * d) if (sep or gated_qkv) else x
        mo = b.act("block_out", tok * d)
        if c.training:
            hyper, block_states = stream_tensors()
        if ls.ngram is not None:
            _ple(b, ls, hyper)

        # ---- attention input
        if cfg.hyper_connections is not None and ls.hyper_connection:
            _hc_pre(b, "attn_hc", hyper, x, True, li)
        elif cfg.attn_residual is not None and pl is not None:
            if pl["attn"]:
                nq = len(_QKV) if isinstance(a, AttentionSpec) and a.separate_qkv_inputs else 1
                q = b.weight("attn_res.attn_query", "vector", nq * d, nq * d, is_matrix=False,
                             vec_fmt=cfg.attn_residual.query_fmt)
                _block_attn_res(b, "attn_res_in", nq, pl["attn"], block_states, [x, xk, xv][:nq], q)  # type: ignore[arg-type]
            if p > 0 and pl["msg"]:
                lp = cfg.loop
                assert lp is not None
                msgq = b.weight("loop.message_queries", "vector", lp.message_queries_per_layer * d,
                                lp.message_queries_per_layer * d, is_matrix=False, vec_fmt=lp.query_fmt)
                msgs = b.act("loop_messages", tok * lp.n_message_gates * d)
                _block_attn_res(b, "message_in", lp.message_queries_per_layer, pl["msg"], block_states, [msgs], msgq)  # type: ignore[arg-type]
                if sep:     # each gate updates its own input in place
                    gates = (("q_gate", x, x), ("k_gate", xk, xk), ("v_gate", xv, xv))
                else:       # all three gate the one block input; k and v read it before q's gate overwrites it
                    gates = (("k_gate", x, xk), ("v_gate", x, xv), ("q_gate", x, x))
                for gname, src, dst in gates:
                    _message_gate(b, f"loop.{gname}", src, msgs, dst)
        if isinstance(a, AttentionSpec) and a.separate_qkv_inputs:
            for nm, t in (("q_in_norm", x), ("k_in_norm", xk), ("v_in_norm", xv)):
                wn = b.weight(f"{nm}", "vector", d, d, is_matrix=False)
                _norm(b, nm, tok, d, t, t, wn)
        elif ls.n_hidden_norms:
            wn = b.weight("input_norm", "vector", d, d, is_matrix=False)
            src = hyper if (cfg.attn_residual is None and cfg.hyper_connections is None) else x
            if gated_qkv:   # the message-gated q, k and v inputs are normed separately (three tensors)
                ins = [(t, t.bytes) for t in (x, xk, xv)] + [(wn, wn.bytes * c.mb)]
                b.vector("input_norm", _rms(tok * len(_QKV), d), shape=(tok * len(_QKV), d), ins=ins,
                         outs=[(t, t.bytes) for t in (x, xk, xv)], fusion=b.name("input_norm.norm"))
            else:
                _norm(b, "input_norm", tok, d, src, x, wn)

        # ---- mixer
        if isinstance(a, LinearAttentionSpec):
            _gated_deltanet(b, ls, a, x, mo)
        else:
            _attention(b, ls, a, x, xk, xv, mo, p)
        if ls.residual_convs:
            _residual_conv(b, "post_attn_conv", ls, mo)
        if cfg.hyper_connections is not None and ls.hyper_connection:
            _hc_post(b, "attn_hc", hyper, mo)
        else:
            b.vector("attn_residual_add", _v(add=tok * d), shape=(tok, d), ins=[(mo, mo.bytes)], rw=[(hyper, hyper.bytes, hyper.bytes)],
                     fusion=b.name("attn_residual_add"))

        # ---- MLP input
        b.serving_region = "ffn"
        if cfg.hyper_connections is not None and ls.hyper_connection:
            _hc_pre(b, "mlp_hc", hyper, x, True, li)
        elif cfg.attn_residual is not None and pl is not None:
            q = b.weight("attn_res.mlp_query", "vector", d, d, is_matrix=False, vec_fmt=cfg.attn_residual.query_fmt)
            _block_attn_res(b, "attn_res_mlp", 1, pl["mlp"], block_states, [x], q)  # type: ignore[arg-type]
            if p > 0 and pl["msg"]:
                _message_gate(b, "loop.mlp_gate", x, b.act("loop_messages", tok * cfg.loop.n_message_gates * d))  # type: ignore[union-attr]
        n_norms_mlp = 1 if ls.n_hidden_norms else 0
        if n_norms_mlp:
            wn = b.weight("post_attn_norm", "vector", d, d, is_matrix=False)
            src = hyper if (cfg.attn_residual is None and cfg.hyper_connections is None) else x
            _norm(b, "post_attn_norm", tok, d, src, x, wn)
        m = ls.mlp
        if m.kind == "moe":
            _moe(b, ls, m, x, mo)
        else:
            _dense_mlp(b, m, x, mo)
        if ls.residual_convs:
            _residual_conv(b, "post_mlp_conv", ls, mo)
        if cfg.hyper_connections is not None and ls.hyper_connection:
            _hc_post(b, "mlp_hc", hyper, mo)
        else:
            b.vector("mlp_residual_add", _v(add=tok * d), shape=(tok, d), ins=[(mo, mo.bytes)], rw=[(hyper, hyper.bytes, hyper.bytes)],
                     fusion=b.name("mlp_residual_add"))
        if block_states is not None and ls.index % cfg.attn_residual.block_size == 0:  # type: ignore[union-attr]
            b.vector("block_state_push", {}, shape=(tok, d), ins=[(hyper, tok * d * _fb(c.act))],
                     outs=[(block_states, tok * d * _fb(c.act))])

    # ---- head
    b.prefix, b.layer = "", None
    b.serving_region, b.serving_application = "head", None
    if last:
        xf = b.act("final_hidden", tok * d)
        if cfg.hyper_connections is not None:
            _hc_pre(b, "final_hc", hyper, xf, False, None)
        elif cfg.attn_residual is not None and plan is not None:
            q = b.weight("attn_res.output_query", "vector", d, d, is_matrix=False, vec_fmt=cfg.attn_residual.query_fmt,
                         layer=None)
            _block_attn_res(b, "attn_res_final", 1, plan[-1]["final"], block_states, [xf], q)  # type: ignore[arg-type]
        if cfg.final_norm:
            wn = b.weight("final_norm", "vector", d, d, is_matrix=False, layer=None)
            src = hyper if (cfg.attn_residual is None and cfg.hyper_connections is None) else xf
            _norm(b, "final_norm", tok, d, src, xf, wn)
        v_chip = math.ceil(cfg.vocab_size / tp)
        v_rows = math.ceil(v_out / tp)
        if cfg.tie_word_embeddings:
            head = b.weight("embed_tokens", "embed_tokens", v_chip * d, cfg.vocab_size * d,
                            matrices=[(cfg.vocab_size, d, 1)], tp_sharded=tp > 1, layer=None)
            head_reads = head.bytes * v_rows / v_chip
        else:
            head = b.weight("lm_head", "lm_head", v_rows * d, v_out * d, matrices=[(v_out, d, 1)],
                            tp_sharded=tp > 1, layer=None, stored_numel_full=cfg.vocab_size * d)
            head_reads = head.bytes
        lt = logits_tokens
        single_epilogue = c.opt.sampling_implementation == "row_epilogue"
        logits = b.act("logits", lt * v_rows, fmt=c.opt.score_fmt, transient=c.training or single_epilogue,
                       scratch=not c.training and not single_epilogue)
        b.matmul("lm_head", lt, v_rows, d, w=head, w_reads=head_reads, component="lm_head",
                 ins=[(xf, xf.bytes * lt / max(tok, 1))], outs=[(logits, logits.bytes)], fusion="lm_head.gemm_epilogue")
        cap = _vadd(_tanh(lt * v_rows), _v(mul=2 * lt * v_rows)) if cfg.logit_softcap else {}
        if c.training:
            b.vector("cross_entropy", shape=(lt, v_rows), vops=_vadd(cap, _softmax(lt, v_rows), _v(add=lt, exp=lt)), ins=[(logits, logits.bytes)],
                     fusion="lm_head.gemm_epilogue")
            b.collective("ce.tp_allreduce", "all_reduce", _VOCAB_PARALLEL_CE_VALUES * lt * _fb(c.opt.score_fmt), tp, "tp")
        elif single_epilogue:
            b.sampling = {"implementation": "row epilogue", "policy": "categorical", "rows_per_rank": lt}
            b.vector("sample", shape=(lt, v_rows), vops=_vadd(cap, _softmax(lt, v_rows), _v(compare=lt * v_rows)),
                     ins=[(logits, logits.bytes)], fusion="lm_head.gemm_epilogue", projection_epilogue="row_sample")
        elif c.opt.sampling_implementation == "materialized":
            b.sampling = {"implementation": "materialized", "policy": "categorical", "rows_per_rank": lt,
                          "vocabulary": v_out, "temperature": BuildOptions.sampling_temperature}
            _sample_gathered_logits(b, logits, lt, v_out)
        else:
            from workloads.sampling import stream_logits

            stream_logits(b, logits, lt, v_out)
    else:
        width = n_streams + (int(plan[sched_offset + len(schedule) - 1]["mlp"]) if plan is not None else 0)
        b.stage_send_width = width
        b.collective("pp.send", "p2p", tok * width * d * _fb(c.act), 2, "pp")


# ---- backward ------------------------------------------------------------------------


def _strip_prefix(name: str) -> str:
    parts = name.split(".")
    i = 0
    if parts and parts[0].startswith("L") and parts[0][1:].isdigit():
        i = 1
        if len(parts) > 1 and parts[1].startswith("p") and parts[1][1:].isdigit():
            i = 2
    return ".".join(parts[i:])


def _backward(b: _Builder, fwd: List[Op]) -> List[Op]:
    c = b.c
    gfmt = c.optimizer_fmt or ""
    out: List[Op] = []
    grad_t: Dict[str, Tensor] = {}

    def gtensor(t: Tensor) -> Tensor:
        """Gradient of an activation: a reused buffer of the same size."""
        key = f"gbuf.{_strip_prefix(t.name)}"
        prev = b.t.get(key)
        if prev is not None and (prev.bytes != t.bytes or prev.fmt != t.fmt):
            key = f"{key}#{int(t.bytes)}"
        return b.tensor(key, "activation", t.bytes, t.fmt, shared=False, transient=t.transient)

    def wgrad(t: Tensor) -> Tensor:
        if t.name in grad_t:
            return grad_t[t.name]
        info = b.w.get(t.name)
        numel = info.numel if info is not None else t.bytes / _fb(t.fmt)
        g = b.tensor(f"{t.name}.grad", "gradient", numel * _fb(gfmt), gfmt)
        grad_t[t.name] = g
        return g

    mb = c.mb
    for op in reversed(fwd):
        base = dict(phase="train_bwd", layer=op.layer, compute_fmt=op.compute_fmt)
        grp = f"{op.fusion_group}.bwd" if op.fusion_group else None
        reads = [a for a in op.accesses if a.read_bytes > 0]
        writes = [a for a in op.accesses if a.write_bytes > 0]
        if op.kind == "matmul":
            wacc = [a for a in op.accesses if a.tensor.cls in ("weight", "embedding_table")]
            aacc = [a for a in reads if a not in wacc]
            dY = [(gtensor(a.tensor), a.write_bytes) for a in writes]
            if wacc:
                wa = wacc[0]
                gw = wgrad(wa.tensor)
                gathered = b.weight_operand.get(op.name)            # expert slices moved by a gather (step total)
                w_bytes = wa.read_bytes if gathered is None else gathered
                # gradient bytes written over the step: the whole tensor once per microbatch, or the touched expert
                # slices; every microbatch after the first also reads the accumulated gradient back
                gw_step = gw.bytes * mb if gathered is None else gw.bytes * gathered / max(wa.tensor.bytes, 1e-30)
                acc_rw = gw_step * (mb - 1) / mb
                dX = [(gtensor(a.tensor), a.read_bytes) for a in aacc]
                out.append(Op(name=f"{op.name}.bwd_dx", kind="matmul", flops=op.flops, m=op.m, n=op.k, k=op.n,
                              count=op.count, accesses=tuple([Access(t, read_bytes=rb) for t, rb in dY] +
                                                             [Access(wa.tensor, read_bytes=w_bytes)] +
                                                             [Access(t, write_bytes=wb) for t, wb in dX]),
                              fusion_group=grp, **base))
                out.append(Op(name=f"{op.name}.bwd_dw", kind="matmul", flops=op.flops, m=op.k, n=op.n,
                              k=op.m, count=op.count,
                              accesses=tuple([Access(a.tensor, read_bytes=a.read_bytes) for a in aacc] +
                                             [Access(t, read_bytes=rb) for t, rb in dY] +
                                             [Access(gw, read_bytes=acc_rw, write_bytes=gw_step)]),
                              fusion_group=grp, **base))
                if op.name == "lm_head" and c.tp > 1:
                    # the vocab-parallel LM head's input gradient is a partial sum over the vocab shards
                    pay = sum(wb for _, wb in dX)
                    nop = Op(name="lm_head.tp_allreduce.bwd", kind="collective", flops=0.0, collective="all_reduce",
                             collective_bytes=pay, **base)
                    out.append(nop)
                    b.collectives[nop.name] = {"axis": "tp", "group_size": c.tp, "payload_bytes": pay}
            else:
                if op.name in b.recompute:
                    out.append(Op(name=f"{op.name}.recompute", kind="matmul", flops=op.flops, m=op.m, n=op.n,
                                  k=op.k, count=op.count, accesses=tuple(reads), fusion_group=grp, **base))
                for i, a in enumerate(aacc[:2] or [None]):  # type: ignore[list-item]
                    acc = [Access(t, read_bytes=rb) for t, rb in dY]
                    acc += [Access(x.tensor, read_bytes=x.read_bytes) for x in aacc if x is not a]
                    if a is not None:
                        acc.append(Access(gtensor(a.tensor), write_bytes=a.read_bytes))
                    out.append(Op(name=f"{op.name}.bwd_d{i}", kind="matmul", flops=op.flops,
                                  m=op.m if i == 0 else op.k, n=op.k if i == 0 else op.n, k=op.n if i == 0 else op.m,
                                  count=op.count, accesses=tuple(acc), fusion_group=grp, **base))
        elif op.kind == "vector":
            acc = [Access(gtensor(a.tensor), read_bytes=a.write_bytes) for a in writes if a.tensor.cls == "activation"]
            acc += [Access(a.tensor, read_bytes=a.read_bytes) for a in reads if a.tensor.cls == "activation"]
            acc += [Access(gtensor(a.tensor), write_bytes=a.read_bytes) for a in reads if a.tensor.cls == "activation"]
            for a in reads:   # 1-D parameters read by the op get gradients
                if a.tensor.cls == "weight" and a.tensor.name in b.w and not b.w[a.tensor.name].is_matrix:
                    g = wgrad(a.tensor)
                    acc.append(Access(g, read_bytes=g.bytes * (mb - 1), write_bytes=g.bytes * mb))
            vops = _vscale(op.vector_ops, _BWD_VECTOR_FACTOR)
            out.append(Op(name=f"{op.name}.bwd", kind="vector", flops=_vflops(vops), vector_ops=vops,
                          accesses=tuple(acc), fusion_group=grp, m=op.m, n=op.n, count=op.count, **base))
        elif op.kind == "gather":
            tables = [a for a in reads if a.tensor.cls == "embedding_table"]
            if not tables:
                if op.name.endswith("experts.select"):
                    continue
                # permutes / sparse KV selects: scatter the gradient back
                acc = [Access(gtensor(a.tensor), read_bytes=a.write_bytes) for a in writes]
                acc += [Access(gtensor(a.tensor), read_bytes=a.read_bytes, write_bytes=a.read_bytes) for a in reads
                        if a.tensor.cls == "activation"]
                out.append(Op(name=f"{op.name}.bwd_scatter", kind="gather", flops=op.gather_rows,
                              vector_ops=_v(add=op.gather_rows), gather_rows=op.gather_rows,
                              gather_row_bytes=op.gather_row_bytes, accesses=tuple(acc), fusion_group=grp, **base))
                continue
            tb = tables[0].tensor
            g = wgrad(tb)
            row_g = op.gather_row_bytes / _fb(tb.fmt) * _fb(gfmt)
            acc = [Access(gtensor(a.tensor), read_bytes=a.write_bytes) for a in writes]
            acc.append(Access(g, read_bytes=op.gather_rows * row_g, write_bytes=op.gather_rows * row_g))
            out.append(Op(name=f"{op.name}.bwd_scatter_add", kind="gather", flops=op.gather_rows * row_g / _fb(gfmt),
                          vector_ops=_v(add=op.gather_rows * row_g / _fb(gfmt)), gather_rows=op.gather_rows,
                          gather_row_bytes=row_g, accesses=tuple(acc), fusion_group=grp, **base))
        elif op.kind == "collective":
            info = b.collectives.get(op.name, {})
            pat = {"all_gather": "reduce_scatter", "reduce_scatter": "all_gather"}.get(op.collective or "", op.collective)
            # Megatron conventions: the vocab-parallel lookups' forward all-reduce (embedding, n-gram table) has an
            # identity backward; the cross-entropy statistics need no backward communication. The row-parallel
            # outputs' forward all-reduces map one-to-one onto the backward all-reduce at the column-parallel inputs.
            if op.name.endswith(("ce.tp_allreduce", "embed.tp_allreduce", "ple.tp_allreduce")):
                continue
            nop = Op(name=f"{op.name}.bwd", kind="collective", flops=0.0, collective=pat,  # type: ignore[arg-type]
                     collective_bytes=op.collective_bytes, **base)
            out.append(nop)
            b.collectives[nop.name] = dict(info)
    return out


# ---- optimizer -----------------------------------------------------------------------


def _optimizer(b: _Builder, optimizer: str, par_dp: int, par_ep: int) -> List[Op]:
    c = b.c
    ofmt = c.optimizer_fmt or ""
    ob = _fb(ofmt)
    ops: List[Op] = []
    groups = {"adamw": 0.0, "muon": 0.0}
    grad_bytes = {"dense": 0.0, "expert": 0.0}
    base = dict(phase="optimizer", compute_fmt=ofmt)
    for name, info in b.w.items():
        wt = b.t[name]
        g = b.t.get(f"{name}.grad")
        if g is None:
            g = b.tensor(f"{name}.grad", "gradient", info.numel * ob, ofmt)
        grad_bytes["expert" if info.expert else "dense"] += g.bytes
        n = info.numel
        cols = info.matrices[0][1] if info.matrices else n          # row length of the parameter
        shp = dict(m=_dim(n / max(cols, 1)), n=_dim(cols))
        master = b.tensor(f"{name}.master", "master_weight", n * ob, ofmt)
        mom = b.tensor(f"{name}.exp_avg", "optimizer_state", n * ob, ofmt)
        use_muon = optimizer == "muon" and info.is_matrix and info.component not in ("embed_tokens", "lm_head",
                                                                                     "ngram_table")
        if not use_muon:
            var = b.tensor(f"{name}.exp_avg_sq", "optimizer_state", n * ob, ofmt)
            vops = _steps(_ADAMW_STEPS, n)
            ops.append(Op(name=f"opt.{name}.adamw", kind="vector", flops=_vflops(vops), vector_ops=vops, **shp,
                          accesses=(Access(master, master.bytes, master.bytes), Access(mom, mom.bytes, mom.bytes),
                                    Access(var, var.bytes, var.bytes), Access(g, read_bytes=g.bytes),
                                    Access(wt, write_bytes=wt.bytes)), layer=info.layer, **base))
            groups["adamw"] += info.numel_full
            continue
        groups["muon"] += info.numel_full
        if c.opt.muon_ns_iterations is None:
            raise ValueError("optimizer='muon' needs BuildOptions.muon_ns_iterations (Newton-Schulz steps; the Muon "
                             "reference and Moonlight use 5)")
        ns_iters = int(c.opt.muon_ns_iterations)
        vops = _steps(_MUON_MOMENTUM_STEPS, n)
        ws = b.tensor(f"opt.ns_work#{int(n)}{c.compute}", "activation", n * _fb(c.compute), c.compute, shared=True,
                      transient=True)
        ops.append(Op(name=f"opt.{name}.muon_momentum", kind="vector", flops=_vflops(vops), vector_ops=vops, **shp,
                      accesses=(Access(mom, mom.bytes, mom.bytes), Access(g, read_bytes=g.bytes),
                                Access(ws, write_bytes=ws.bytes)), layer=info.layer, fusion_group=f"opt.{name}.muon",
                      **base))
        shard = info.shard if info.tp_sharded else 1
        if shard > 1:
            pay = ws.bytes
            ops.append(Op(name=f"opt.{name}.muon_gather", kind="collective", flops=0.0, collective="all_to_all",
                          collective_bytes=pay, phase="optimizer", compute_fmt=c.compute, layer=info.layer))
            b.collectives[f"opt.{name}.muon_gather"] = {"axis": "tp", "group_size": shard, "payload_bytes": pay,
                                                         "pattern_note": "momentum shards to their owner (round robin)"}
        # Newton-Schulz (5 iterations of X <- aX + (bA + cA^2) X, A = X X^T) on each *full* matrix
        # (m <= n after transposing). Sharded matrices are gathered to an owner; owners round-robin
        # over the TP group, so this chip orthogonalizes count/shard matrices.
        for (rows, cols, cnt) in info.matrices:
            mm_, nn_ = min(rows, cols), max(rows, cols)
            per = cnt * ns_iters / shard
            cnt_i = max(1, int(round(per)))
            el = _fb(c.compute)          # Newton-Schulz runs in the compute format (bf16 in the reference)
            for nm2, (m2, n2, k2), fl, rd, wr in (
                    ("xxt", (mm_, mm_, nn_), 2.0 * mm_ * mm_ * nn_, 2 * mm_ * nn_, mm_ * mm_),
                    ("a2", (mm_, mm_, mm_), 2.0 * mm_ ** 3, 3 * mm_ * mm_, mm_ * mm_),
                    ("bx", (mm_, nn_, mm_), 2.0 * mm_ * mm_ * nn_, mm_ * mm_ + 2 * mm_ * nn_, mm_ * nn_)):
                ops.append(Op(name=f"opt.{name}.ns_{nm2}_{mm_}x{nn_}", kind="matmul", flops=fl * per, m=m2, n=n2,
                              k=k2, count=cnt_i, compute_fmt=c.compute, phase="optimizer", layer=info.layer,
                              accesses=(Access(ws, read_bytes=per * rd * el, write_bytes=per * wr * el),),
                              fusion_group=f"opt.{name}.muon"))
        if shard > 1:
            ops.append(Op(name=f"opt.{name}.muon_scatter", kind="collective", flops=0.0, collective="all_to_all",
                          collective_bytes=ws.bytes, phase="optimizer", compute_fmt=c.compute, layer=info.layer))
            b.collectives[f"opt.{name}.muon_scatter"] = {"axis": "tp", "group_size": shard, "payload_bytes": ws.bytes,
                                                          "pattern_note": "orthogonalized update back to shards"}
        vops = _steps(_MUON_UPDATE_STEPS, n)
        ops.append(Op(name=f"opt.{name}.muon_update", kind="vector", flops=_vflops(vops), vector_ops=vops, **shp,
                      accesses=(Access(master, master.bytes, master.bytes), Access(ws, read_bytes=ws.bytes),
                                Access(wt, write_bytes=wt.bytes)), layer=info.layer, fusion_group=f"opt.{name}.muon",
                      **base))
    # data-parallel gradient synchronisation (once per step, after the last microbatch)
    # dense parameters are replicated over dp; experts over the dp replicas outside their EP group
    for kind, group, axis in (("dense", par_dp, "dp"), ("expert", par_dp // _ep_replica_span(c.tp, par_ep), "dp")):
        if group > 1 and grad_bytes[kind] > 0:
            nm = f"grad_sync.{kind}"
            ops.insert(0, Op(name=nm, kind="collective", flops=0.0, collective="all_reduce",
                             collective_bytes=grad_bytes[kind], phase="train_bwd", compute_fmt=ofmt))
            b.collectives[nm] = {"axis": axis, "group_size": group, "payload_bytes": grad_bytes[kind]}
    b.assumptions.append(f"optimizer param groups (unsharded params): {groups}")
    return ops


# ---- public --------------------------------------------------------------------------


def build_workload(cfg: ModelConfig, scenario: Scenario, options: Optional[BuildOptions] = None, *,
                   pp_stage: Optional[int] = None) -> Workload:
    """Per-chip :class:`Workload` for ``scenario`` (see module docstring for conventions).

    ``options`` holds implementation choices that are not in the config or the Scenario
    (:class:`BuildOptions`, every default cited); ``pp_stage`` overrides ``options.pp_stage``.
    """
    opt = options or BuildOptions()
    from workloads.sampling import validate_sampling
    validate_sampling(opt, scenario.parallelism.tp)
    if pp_stage is None:
        pp_stage = opt.pp_stage
    if opt.attention_impl not in ("skip_masked", "dense_masked"):
        raise ValueError(f"attention_impl must be 'skip_masked' or 'dense_masked', got {opt.attention_impl!r}")
    if opt.prefill_logits not in ("last", "all"):
        raise ValueError(f"prefill_logits must be 'last' or 'all', got {opt.prefill_logits!r}")
    par = scenario.parallelism
    prec = scenario.precision
    phase_req = scenario.phase
    if phase_req not in ("prefill", "decode", "train", "train_fwd", "train_bwd", "optimizer"):
        raise ValueError(f"unknown phase {phase_req!r}")
    training = phase_req in ("train", "train_fwd", "train_bwd", "optimizer")
    if training and scenario.optimizer not in ("adamw", "muon"):
        raise ValueError(f"training needs scenario.optimizer in ('adamw', 'muon'), got {scenario.optimizer!r}")
    replicas = par.dp
    if scenario.batch % replicas:
        raise ValueError(f"batch={scenario.batch} must be divisible by dp={replicas} (sequences per TP group)")
    _ep_layout(par.tp, par.ep)
    B = scenario.batch // replicas
    mb = max(1, par.microbatches)
    if B % mb:
        raise ValueError(f"sequences per chip group ({B}) must be divisible by microbatches={mb}")
    if par.ep > 1 and not cfg.is_moe:
        raise ValueError("ep > 1 needs an MoE model")
    S = int(scenario.seq_len)
    if S < 1:
        raise ValueError("seq_len must be >= 1")
    # Precision fields left as None come from the model (config torch_dtype, checkpoint quantization,
    # declared recurrent-state dtype); the resolved choice and its source go into meta["precision"].
    resolved: Dict[str, Tuple[Optional[str], str]] = {}

    def pick(field_name: str, value: Optional[str], model_value: Optional[str], model_src: str) -> Optional[str]:
        if value is not None:
            resolved[field_name] = (value, "scenario")
            return value
        resolved[field_name] = (model_value, model_src)
        return model_value

    weight_mode = pick("weights", prec.weights, "checkpoint",
                       "checkpoint formats (config torch_dtype + quantization config, per tensor)")
    act = pick("activations", prec.activations, cfg.weight_dtype, "config torch_dtype")
    if act is None:
        raise ValueError(f"{cfg.name}: config declares no torch_dtype; set Scenario.precision.activations and "
                         "Scenario.precision.compute")
    kv_fmt = pick("kv_cache", prec.kv_cache, act, "activation format (reference cache dtype)")
    compute = pick("compute", prec.compute, cfg.weight_dtype or act, "config torch_dtype (quantized components: "
                                                                     "quantization config compute dtype)")
    declared = sorted({l.mixer.state_fmt for l in cfg.layers if isinstance(l.mixer, LinearAttentionSpec)})
    has_conv_state = any(l.residual_convs or l.ngram is not None or isinstance(l.mixer, LinearAttentionSpec)
                         or getattr(l.mixer, "kv_short_conv", 0) for l in cfg.layers)
    conv_src = (f"causal-conv states in {cfg.conv_state_fmt or act} "
                + ("(the reference's short convolutions run in float32)" if cfg.conv_state_fmt else "(activation format)"))
    if declared:
        state_src = "recurrent state: the config's declared dtype (mamba_ssm_dtype; defaults in provenance)" + \
            (f"; {conv_src}" if has_conv_state else "")
    elif has_conv_state:
        state_src = conv_src
    else:
        state_src = "model has no recurrent or convolution state"
    state_default = declared[0] if len(declared) == 1 else (cfg.conv_state_fmt or act if has_conv_state else None)
    state_fmt = pick("state", prec.state, state_default, state_src)
    if prec.state is None:
        state_fmt = None          # per layer from the spec (identical to the resolved value when declared once)
    std = _OPTIMIZER_STATE_FMT.get(scenario.optimizer or "")
    opt_fmt = pick("optimizer", prec.optimizer, std[0] if (training and std) else None,
                   std[1] if (training and std) else "not used (no optimizer step)")
    if weight_mode != "checkpoint":
        _fb(weight_mode)
    for f in (act, kv_fmt, compute):
        _fb(f)  # type: ignore[arg-type]
    if state_fmt is not None:
        _fb(state_fmt)
    if training:
        if opt_fmt is None:
            raise ValueError(f"no standard state format known for optimizer {scenario.optimizer!r}; set "
                             "scenario.precision.optimizer")
        _fb(opt_fmt)
    warn: List[str] = []
    if cfg.max_position_embeddings and S > int(cfg.max_position_embeddings):
        warn.append(f"seq_len={S} exceeds max_position_embeddings={cfg.max_position_embeddings}")
    phase_op = {"prefill": "prefill", "decode": "decode"}.get(phase_req, "train_fwd")
    if type(opt.decode_tokens) is not int or opt.decode_tokens < 1:
        raise ValueError("BuildOptions.decode_tokens must be a positive integer")
    if opt.decode_tokens > 1:
        if phase_req != "decode" or opt.decode_tokens > S:
            raise ValueError("BuildOptions.decode_tokens requires decode and cannot exceed seq_len")
        if any(not isinstance(layer.mixer, AttentionSpec) or layer.mixer.kind != "full"
               or layer.mixer.kv_short_conv or layer.residual_convs or layer.ngram for layer in cfg.layers):
            raise ValueError("BuildOptions.decode_tokens > 1 requires full attention without recurrent state")
    T = opt.decode_tokens if phase_req == "decode" else S
    ctx = _Ctx(cfg=cfg, sc=scenario, phase=phase_op, B=B, T=T, S=S, mb=mb, tp=par.tp, ep=par.ep,
               act=act, kv=kv_fmt, compute=compute, weight_mode=weight_mode,  # type: ignore[arg-type]
               training=training, opt=opt, state=state_fmt, optimizer_fmt=opt_fmt)

    sched = list(cfg.schedule)
    pp = max(1, par.pp)
    if pp > len(sched):
        raise ValueError(f"pp={pp} > number of layer applications {len(sched)}")
    bounds = [round(i * len(sched) / pp) for i in range(pp + 1)]
    plan = _attn_res_plan(cfg) if cfg.attn_residual is not None else None
    logits_tokens = B * T if (training or phase_req == "decode" or opt.prefill_logits == "all") else B

    def build_stage(s: int) -> _Builder:
        b = _Builder(ctx)
        lo, hi = bounds[s], bounds[s + 1]
        _forward(b, sched[lo:hi], first=(s == 0), last=(s == pp - 1), logits_tokens=logits_tokens, plan=plan,
                 sched_offset=lo)
        return b

    stages = [build_stage(s) for s in range(pp)]
    if pp_stage is None:
        chosen = max(range(pp), key=lambda s: sum(o.flops for o in stages[s].ops))
    else:
        if not 0 <= pp_stage < pp:
            raise ValueError(f"pp_stage={pp_stage} out of range for pp={pp}")
        chosen = pp_stage
    b = stages[chosen]
    fwd = list(b.ops)
    ops = fwd
    if training:
        bwd = _backward(b, fwd)
        opt_ops = _optimizer(b, scenario.optimizer or "adamw", par.dp, par.ep)
        ops = fwd + bwd + opt_ops
        if phase_req != "train":
            keep = {"train_fwd": "train_fwd", "train_bwd": "train_bwd", "optimizer": "optimizer"}[phase_req]
            ops = [o for o in ops if o.phase == keep]

    for w in warn:
        warnings.warn(w, RuntimeWarning, stacklevel=2)
    weights_meta = {n: {"numel": i.numel, "numel_full": i.numel_full, "stored_numel_full": i.stored_numel_full,
                        "component": i.component, "layer": i.layer,
                        "fmt": i.fmt, "is_matrix": i.is_matrix, "expert": i.expert, "tp_sharded": i.tp_sharded}
                    for n, i in b.w.items()}
    assumptions = [
        "attention K/V (and indexer keys) are read once per op: the algorithmic minimum; tiling re-reads are the "
        "evaluator's",
        "MoE routing is uniform and independent per token (expected unique experts = E(1-(1-k/E)^N), N = tokens)",
        "loop passes keep separate KV caches (reference implementation: cache_offset per pass)",
        "causal-conv states hold kernel columns (transformers cache layout); recurrent state in the config's "
        "mamba_ssm_dtype",
        "Gated DeltaNet decode: the recurrent update (decay, rank-1 update, readout) is vector work; prefill and "
        "training use the chunked form (intra-chunk GEMMs and the UT-transform triangular solve as matmuls)",
        "prefill computes logits for the last token of each sequence; training for every token",
        "training: no activation recomputation except attention scores / GDN chunk products (flash-style)",
        "training: gradients accumulate in precision.optimizer; AdamW and Muon both keep fp32 master weights",
        "Muon applies to 2-D hidden matrices (each expert matrix separately; gate and up separately); embeddings, "
        "LM head, n-gram tables and 1-D parameters use AdamW",
        f"training: the backward of every vector op is charged {_BWD_VECTOR_FACTOR}x its forward element operations "
        "(the local derivative plus applying it to the incoming gradient); not derived op by op",
        "MoE expert GEMMs: expected assignments spread over the expected touched experts as integer row counts "
        "(meta['moe_gemms']); with fractional expectations the FLOPs are those of the rounded assignment count",
        "causal attention ops carry n (or k) = the mean keys per query, so 2*m*n*k*count matches their FLOPs; the "
        "UT-transform triangular solve keeps its C x C shape with the triangle's FLOPs",
        f"build options: {', '.join(f'{k}={v!r}' for k, v in vars(opt).items() if k != 'expert_probs')}"
        + (", expert_probs=measured" if opt.expert_probs is not None else ", expert_probs=uniform routing"),
    ] + b.assumptions
    stage_meta = [{"stage": s, "layer_applications": bounds[s + 1] - bounds[s],
                   "flops": sum(o.flops for o in st.ops)} for s, st in enumerate(stages)]
    meta: Dict[str, Any] = {
        "model": cfg.name,
        "model_type": cfg.model_type,
        "provenance": dict(cfg.provenance),
        "scenario": {"phase": phase_req, "batch": scenario.batch, "seq_len": S, "optimizer": scenario.optimizer,
                     "parallelism": {"tp": par.tp, "pp": par.pp, "ep": par.ep, "dp": par.dp, "microbatches": mb}},
        "per_chip": {"sequences": B, "new_tokens_per_sequence": T, "context": S, "pp_stage": chosen},
        "precision": {k: {"value": v, "source": src} for k, (v, src) in resolved.items()},
        "chips": par.chips,
        "parallelism": {"tp": par.tp, "pp": par.pp, "ep": par.ep, "dp": par.dp, "microbatches": mb},
        "replicas": replicas,
        "tokens_per_step_system": scenario.batch * T,
        "tokens_per_step_replica": B * T,
        "moe_gemms": dict(b.moe_shapes),
        "pp_stages": stage_meta,
        "collectives": dict(b.collectives),
        "serving_ops": dict(b.serving_ops),
        "unique_experts": dict(b.unique_experts),
        "weights": weights_meta,
        **({"sampling": b.sampling} if b.sampling else {}),
        "build_options": {k: (v if k != "expert_probs" or v is None else "measured") for k, v in vars(opt).items()},
        "assumptions": assumptions,
        "warnings": warn,
        "not_modelled": [f"MTP drafter ({cfg.mtp_params} params, {cfg.mtp_layers} layers) - counted, not executed"]
        if cfg.mtp_params else [],
    }
    if b.expert_banks:
        meta["expert_banks"] = dict(b.expert_banks)
    # a full training step is phase "train" (its ops carry train_fwd / train_bwd / optimizer); the phase-filtered
    # variants report their phase. tokens_per_step is system-wide (all dp replicas); the ops are this chip's share.
    wl_phase = {"train": "train", "train_bwd": "train_bwd", "optimizer": "optimizer"}.get(phase_req, phase_op)
    return Workload(name=f"{cfg.name}:{phase_req}", phase=wl_phase,  # type: ignore[arg-type]
                    batch=B, seq_len=S, tokens_per_step=scenario.batch * T, ops=ops, meta=meta)


# --------------------------------------------------------------------------------------
# helpers for reports / tests
# --------------------------------------------------------------------------------------


def workload_param_count(wl: Workload, full: bool = True, stored: bool = True) -> float:
    """Parameters behind the workload's weight + embedding tensors.

    ``full``: unsharded (whole model) rather than this chip; ``stored``: as stored in the checkpoint
    (padded vocab rows included) rather than as loaded for compute.
    """
    key = ("stored_numel_full" if stored else "numel_full") if full else "numel"
    return float(sum(v[key] for v in wl.meta["weights"].values()))


def traffic_by_class(wl: Workload) -> Dict[str, float]:
    """Read+write bytes per tensor class, with transient tensors reported separately."""
    out: Dict[str, float] = {}
    for op in wl.ops:
        for a in op.accesses:
            k = a.tensor.cls + (" (transient)" if a.tensor.transient else "")
            out[k] = out.get(k, 0.0) + a.read_bytes + a.write_bytes
    return out

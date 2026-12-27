"""ModelConfig + Scenario -> per-chip :class:`vlsr.ir.Workload`.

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
import dataclasses
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

from vlsr.ir import FORMAT_BITS, Access, AddressSpan, Op, RotaryTable, Scenario, SoftmaxReduction, Tensor, VectorAccess, Workload
from workloads import format_recipes
from workloads.expert_routing import (Law, PROBS, FIELD as ROUTING_FIELD, TOKENS, TOKENS_FIELD, busiest_rank, inclusion, layer_map, peak_bounds,
                                      routing_options, token_histogram, whole_experts, whole_rank)
from workloads.hf import (_QKV, AttentionSpec, CompressedAttentionSpec, KimiDeltaAttentionSpec, LatentAttentionSpec,
                          LayerSpec, LinearAttentionSpec, Mamba2Spec, ManifoldHyperConnectionSpec, MLPSpec, ModelConfig,
                          kda_decay_params)
from workloads.ngram_hash import hash_work
from workloads.training import OPERAND_CAST_FORMATS, gradient_bucket, materialize_matrix_inputs, muon_polynomial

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
LIBRARY_TILE_ROWS = 128     # rows of activations in one tile of a GPU matrix kernel (cuBLAS and CUTLASS use 64 to 256); a weight is read and widened again for the next tile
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
GDN_CHUNK = 64      # tokens a chunk of a recurrent prefill or training step where BuildOptions.gdn_chunk_size is left out


@dataclass(frozen=True)
class BuildOptions:
    """Implementation choices that are neither in ``config.json`` nor in the Scenario.

    Every default names its source; override any of them per call.
    """

    # Chunk length of the chunked gated-delta-rule kernel (prefill / training of Gated DeltaNet layers): it sets the
    # intra-chunk C x C work. None: GDN_CHUNK, which the transformers reference ``torch_chunk_gated_delta_rule`` and
    # flash-linear-attention's ``chunk_gated_delta_rule`` both use (chunk_size=64); the workload's assumptions say so.
    gdn_chunk_size: Optional[int] = None
    # Gated DeltaNet decode lowering. False (default): the reference / fused-recurrent kernel's five passes over a
    # transient copy of the state (decay, kv_mem, update, readout, store). True: one row-local pass (opt-in kernel
    # lowering; no example chip or workload turns it on): each state row is read once, decayed, dotted with k, updated,
    # dotted with q and written back once, so the state moves state.bytes in and state.bytes out per token with no
    # transient copy.
    gdn_fused_decode: bool = False
    # Local SRAM per compute engine (bytes) that one tile of the fused recurrent update must fit in, set by the design
    # layer from the innermost memory level when it requests gdn_fused_decode. A tile is one value column of a head's
    # state (dk numbers: the update takes no other column) with the head's q and k and the column's v and output. If it
    # does not fit, decode falls back to the separate passes and says why. None = not checked (a workload that sets gdn_fused_decode itself).
    recurrent_tile_capacity_bytes: Optional[float] = None
    # Sequence parallelism (local opt-in, nw_train_par; Korthikanti et al., "Reducing Activation Recomputation in
    # Large Transformer Models", MLSys 2023, Sec. 4.2.2). False (default): each tensor-parallel block ends in an
    # all-reduce and the hyper-connection mixing, norms and injection between blocks run on every token on every TP
    # rank. True (needs tp > 1 and tokens divisible by tp): each block-output all-reduce becomes a reduce-scatter
    # (tokens sharded over the TP group) plus an all-gather of the next block's input, the same bytes in total, and
    # the between-block hc ops (norm, mix_down/mix_up/inject_w, mix, inject) run on tokens / tp.
    sequence_parallel: bool = False
    # Pipeline parallelism with n-gram (PLE) layers (local opt-in, nw_train_par). The n-gram hash reads the step's
    # token IDs; a stage after the first does not have them. True: every pipeline boundary before the last stage
    # that holds an n-gram layer also sends the step's int32 token IDs (one p2p "pp.send_ids", tokens x 4 B; the
    # stage keeps its own (ngram_size - 1)-token history per sequence for decode). False: such models are refused
    # for pp > 1, as before.
    pipeline_token_ids: bool = False
    # Row-sparse updates of lookup tables in training (local opt-in, nw_train_par). False (default): PyTorch's dense
    # nn.Embedding semantics: the table gradient is a dense tensor (zeroed every step) and AdamW updates every row.
    # True: the embedding and n-gram table gradients are sparse (only the gathered rows are written, no dense zero)
    # and the optimizer updates only those rows ("lazy" row-wise AdamW, as torch.optim.SparseAdam: untouched rows'
    # moments do not decay that step). The resident optimizer state is unchanged (full table).
    sparse_table_updates: bool = False
    # Training of models outside the serial dense schedule (local opt-in, nw_train_par): hybrid blocks (Gated
    # DeltaNet, sparse attention, MoE, hyper-connections, n-gram tables) take the builder's general backward pass
    # (_backward) instead of the explicit serial schedule. The builder ignores the flag; it lets
    # vlsr.training_design accept such a graph. False (default): those models are refused for training.
    hybrid_training: bool = False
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
    # Storage format of learned one-dimensional parameters that have no explicit model dtype of their own.
    # By default they are stored in the checkpoint dtype independently of matrix quantization.
    vector_weight_fmt: Optional[str] = None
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
    # streaming (default): the three-pass inverse-CDF tile tree; gumbel_max: one pass, argmax of score + Gumbel noise,
    # as production serving stacks sample (workloads/sampling.py gumbel_max_logits).
    sampling_implementation: str = "streaming"
    sampling_policy: str = "categorical"
    # Set by the design layer when the chip's vector units have no log instruction (their log runs the
    # log_positive_sum recipe, vlsr/vector_recipes.py, one divide per log): stochastic Gumbel-max sampling
    # says so in its assumptions. Greedy (temperature 0) sampling takes no logs.
    log_by_recipe: bool = False
    # How an fp32 matmul is lowered on an array without fp32 (vlsr/vector.py lower_matrix_emulation):
    # "dtype": only operands whose stored dtype needs it are split into bf16 high + residual; a bf16 operand is used as
    # is (its split is itself and an exact zero residual), and is not widened first. "legacy_resplit": every operand
    # is widened to fp32 and split on the vector units every time, as the engine priced it before Dec 20 2026; it
    # reproduces runs made before this fix (e.g. Qwen4's indexer re-splitting every cached bf16 key each decode step).
    fp32_matmul_lowering: str = "dtype"
    # Gated DeltaNet decode with the recurrent update fused: "in_kernel" normalises q and k inside that kernel (FLA's
    # use_qk_l2norm_in_kernel); "separate_pass" is the old lowering, a standalone pass that writes q and k back in bf16
    # and the recurrent kernel re-reads them (reproduces runs before Dec 20 2026).
    gdn_qk_l2norm: str = "in_kernel"
    # Every role's number format at once, as a serving library combines them: a name in workloads/format_recipes.py. None (default): the scenario's roles, or the checkpoint's own.
    format_recipe: Optional[str] = None
    # ReplaySSM (arXiv 2610.13778) for Mamba-2, Gated DeltaNet and Kimi Delta decode: keep a buffer of the last inputs, read the state each step and write it back once
    # every this many steps. None (default): written every step. Gated DeltaNet needs gdn_fused_decode. docs/OPEN_MIXERS.md.
    recurrent_replay_window: Optional[int] = None
    # Where its outer products run: "vector", as the released kernels, or "matrix", as one product of the buffer's depth.
    recurrent_replay_products: str = "vector"
    # How a training step's small operations run: None or "compiled" = one kernel per norm, activation and residual add; "eager" = the kernels
    # eager PyTorch launches for them under bf16 autocast (workloads/eager.py; dense RMSNorm decoders on one chip).
    execution_style: Optional[str] = None
    sampling_temperature: float = 1.0
    expert_routing: Optional[Mapping[str, Any]] = None
    # Tokens an expert gets where ``expert_routing`` is left out. "mean" (the default): every touched expert the rounded average.
    # "distribution": the binomial number that independent tokens give, as whole experts. "busiest_rank": under expert parallelism the
    # rank with the most tokens, which the others wait for. A chip file asks with accuracy: {expert_tokens: ...}.
    expert_tokens: Optional[str] = None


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
    if any(not math.isfinite(x) or x < 0.0 or x > 1.0 for x in q):
        raise ValueError("expert_probs entries are probabilities in [0, 1]")
    if abs(sum(q) - top_k) > 1e-6 * max(1, top_k):
        raise ValueError(f"expert_probs must sum to top_k={top_k} (got {sum(q)})")


# --------------------------------------------------------------------------------------
# vector-op recipes (element-operation counts by class)
# --------------------------------------------------------------------------------------


# Optimizer element operations per parameter, as the sequence of primitive steps (class names):
# AdamW uses a precomputed step size, variance correction and decoupled decay multiplier.
# sqrt(v^) is represented by reciprocal of rsqrt(v^) on the vector instruction model.
_ADAMW_STEPS = ("add", "fma", "mul", "mul", "fma", "mul", "rsqrt", "div", "add", "div", "mul", "fma")
# Muon uses m = lerp(m, g, 1-mu) and x = lerp(g, m, mu).
_MUON_MOMENTUM_STEPS = ("add", "fma", "add", "fma")
_MUON_UPDATE_STEPS = ("mul", "fma")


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
    return _v(exp=n, add=n, recip=n)          # 1 / (1 + exp(-x)): a reciprocal, not a general division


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
    if name == "relu2":
        return _v(compare=n, mul=n)
    if name == "situ":
        # Kimi K3's SiLU with smooth (tanh) bounds on the gate's sigmoid argument and on its linear factor
        return _vadd(_sigmoid(n), _tanh(2 * n), _v(mul=5 * n))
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
    serial_training: bool
    layer_pipeline: bool
    expert_identifier_bytes: int
    opt: BuildOptions = field(default_factory=BuildOptions)
    state: Optional[str] = None      # explicit Scenario override of recurrent-state formats
    optimizer_fmt: Optional[str] = None
    expert_laws: Dict[int, Law] = field(default_factory=dict)

    @property
    def dense_training_accounting(self) -> bool:
        return self.training and not self.layer_pipeline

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
        self.gradient_sync_ops: Tuple[str, ...] = ()
        self.recipe = format_recipes.get(ctx.opt.format_recipe) if ctx.opt.format_recipe else None
        self.quantized_inputs: Dict[Tuple[str, str], Tuple[Tensor, str, int]] = {}
        self.recompute: set = set()        # matmuls re-run in backward (flash-style score GEMMs)
        self.attention_replay: Dict[str, Tuple[Op, Op]] = {}
        self.attention_gradients: Dict[str, Tuple[Tensor, float, int]] = {}
        self.linear_vectors: set[str] = set()
        self.residual_adds: set[str] = set()
        # Products of two values held in one tensor (or in none that the operation lists): the gradient of the second
        # factor, as (rows, columns, depth, FLOPs). Its operands are the first gradient's, and both sum before one write.
        self.second_gradients: Dict[str, Tuple[int, int, int, float]] = {}
        self.rotary_factors: Dict[str, Tensor] = {}
        self.rms_backward: Dict[str, Tensor] = {}
        self.gated_silu: set[str] = set()
        self.projection_biases: set[str] = set()
        self.weight_operand: Dict[str, float] = {}   # GEMM -> weight-operand bytes moved by a gather (experts)
        self.moe_shapes: Dict[str, Dict[str, Any]] = {}
        self.expert_banks: Dict[str, Dict[str, Any]] = {}
        self.expert_sites = []
        self.expert_bounds = {}
        self.prefix = ""
        self.layer: Optional[int] = None
        self.serving_region: Optional[str] = None
        self.serving_application: Optional[int] = None
        self.serving_ops: Dict[str, Dict[str, Any]] = {}
        self.unique_experts: Dict[str, float] = {}
        self.assumptions: List[str] = []
        self.sampling: Dict[str, Any] = {}
        self.kv_growth: Dict[str, Any] = {}
        self.stage_send_width = 0          # activation vectors per token crossing a PP boundary
        self.stage_input: Optional[Tensor] = None
        self.stage_output: Optional[Tensor] = None

    # ---- tensors ------------------------------------------------------------------------
    def tensor(self, name: str, cls: str, nbytes: float, fmt: str, shared: bool = True,
               transient: bool = False, scratch: bool = False, address_index: bool = False) -> Tensor:
        t = Tensor(name=name, cls=cls, bytes=float(nbytes), fmt=fmt, shared_across_batch=shared,  # type: ignore[arg-type]
                   transient=transient, scratch=scratch, address_index=address_index)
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
            fmt = vec_fmt or self.c.opt.vector_weight_fmt or self.cfg.weight_dtype or self.c.act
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
               recompute: bool = False, cfmt: Optional[str] = None,
               held: Iterable[Tuple[Tensor, float]] = ()) -> Op:
        """GEMM C[m,n] += A[m,k] B[k,n], ``count`` times. Weight reads are per microbatch.

        ``w_reads``: weight bytes this op moves (default: the whole tensor). ``w_operand``: bytes of the weight
        operand when another op (a gather) moved them and holds that traffic; the GEMM then keeps a zero-byte
        access that declares its weight operand, with ``operand_bytes`` = those bytes. ``cfmt`` overrides the
        compute format (default: see "Compute formats" in the module docstring). ``held``: activation operands an
        earlier op of the same fused kernel read and still holds; declared with zero traffic of their own.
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
            if self.recipe is not None and self.recipe.widen and weight_gemm and w.fmt in _QUANTIZED and w.fmt != cfmt:
                # one library kernel that widens the weights in registers, once for each 128 rows of activations it is multiplied with
                fusion = self.name(f"{nm}.library_gemm")
                elems = op_bytes / _fb(w.fmt) * max(1, math.ceil(m / mb / LIBRARY_TILE_ROWS))
                work = {kind: per * elems for kind, per in self.recipe.widen.items()}
                self._emit(kind="vector", name=self.name(f"{nm}.widen"), flops=_vflops(work), vector_ops=work, fusion_group=fusion, compute_fmt=cfmt,
                           m=_dim(elems / max(k, 1)), n=_dim(k))
            elif w.fmt in _QUANTIZED and w.fmt != cfmt:
                # dequantize the weight tile into the compute format (per element, per read)
                elems = op_bytes / _fb(w.fmt)
                self._emit(kind="vector", name=self.name(f"{nm}.dequant"), flops=elems,
                           vector_ops=_v(convert=elems), fusion_group=fusion, compute_fmt=cfmt,
                           m=_dim(elems / max(k, 1)), n=_dim(k), projection_operand="B",
                           vector_conversions=((w.fmt, cfmt, elems, w.fmt in ("int4", "int8")),))
        if self.recipe is not None and weight_gemm and cfmt in _QUANTIZED and cfmt != self.c.act and w_operand is None:
            ins = self._quantized_input(nm, ins, m * count, k, cfmt, fusion)
        elif weight_gemm and cfmt in _QUANTIZED and cfmt != self.c.act:
            # on-the-fly activation quantization of the A operand (e.g. NVFP4 per-token; fine-grained FP8: dynamic
            # per-token scales over groups of block_k inputs, or one static per-tensor scale)
            qv = (_fp8_act_quant_ops(m * count, k, fp8) if fp8 is not None else _quantize_ops(m * k * count, cfmt))
            self._emit(kind="vector", name=self.name(f"{nm}.quant_act"), flops=_vflops(qv), vector_ops=qv,
                       fusion_group=fusion, compute_fmt=cfmt, m=_dim(m * count), n=_dim(k),
                       projection_operand="A", vector_conversions=((self.c.act, cfmt, qv["convert"], False),))
        if fp8 is not None:
            # block-scaled FP8 GEMM: every block_k slice of the dot product is rescaled by the activation scale and
            # the weight-block scale before it is accumulated (acc += dot * a_s * b_s, fp32)
            kb = math.ceil(k / (fp8["block_k"] or k))
            e = m * count * n * kb
            sv = _v(mul=2 * e, add=e)
            self._emit(kind="vector", name=self.name(f"{nm}.block_scale"), flops=_vflops(sv), vector_ops=sv,
                       fusion_group=fusion, compute_fmt="fp32", m=_dim(m * count), n=_dim(n * kb))
        accesses += [Access(t, read_bytes=b) for t, b in ins]
        accesses += [Access(t, operand_bytes=b) for t, b in held]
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

    def _quantized_input(self, nm: str, ins, rows: float, k: float, fmt: str, group: Optional[str] = None):
        """The activations of a product, quantized by a kernel of its own (recipes). Products that read the same values share one such kernel: buffers are
        reused, so a name counts only until something writes it again."""
        rest = [(t, b) for t, b in ins]
        x, nbytes = rest[0]
        key = self.prefix, x.name
        made = self.quantized_inputs.get(key)
        if made is None or made[1] != fmt or any(a.tensor.name == x.name and a.write_bytes for op in self.ops[made[2]:] for a in op.accesses):
            # An operation fused ahead of the product (the gate on attention's output) now ends before the quantize kernel starts: it is a kernel of its own.
            for i, op in enumerate(self.ops):
                if group is not None and op.fusion_group == group:
                    self.ops[i] = replace(op, fusion_group=None, fusion_kind=None)
            narrow = self.act(f"{nm}_input_{fmt}", rows * k, fmt)
            work = _quantize_ops(rows * k, fmt) if fmt in _BLOCK_ELEMS else _v(compare=rows * k, mul=rows * k, convert=rows * k, div=rows)
            self._emit(kind="vector", name=self.name(f"{nm}.quantize_input"), flops=_vflops(work), vector_ops=work, fusion_group=self.name(f"{nm}.quantize_input"), compute_fmt="fp32",
                       m=_dim(rows), n=_dim(k), accesses=(Access(x, read_bytes=nbytes), Access(narrow, write_bytes=narrow.bytes)))
            made = self.quantized_inputs[key] = (narrow, fmt, len(self.ops))
        return [(made[0], made[0].bytes), *rest[1:]]

    def vector(self, nm: str, vops: Dict[str, float], *, shape: Tuple[float, float], count: int = 1,
               ins: Iterable[Tuple[Tensor, float]] = (), outs: Iterable[Tuple[Tensor, float]] = (),
               fusion: Optional[str] = None, rw: Iterable[Tuple[Tensor, float, float]] = (),
               cfmt: Optional[str] = None,
               dependency: Tuple[str, ...] = (),
               softmax_reduction: Optional[SoftmaxReduction] = None,
               projection_epilogue: Optional[Literal["gated_pair", "pointwise", "row_sample"]] = None,
               conversions: Tuple[Tuple[str, str, float, bool], ...] = (),
               implementation: Optional[Dict[str, Dict[str, float]]] = None,
               vector_extra_accesses: Tuple[Access, ...] = (), rms_norm: bool = False,
               vector_schedule: Optional[str] = None,
               vector_accesses: Tuple[VectorAccess, ...] = (), rotary_table: Optional[RotaryTable] = None) -> Op:
        """Vector op; ``shape = (rows, row length)``: the reduced dimension for softmax / norms, the elements per
        row for elementwise ops (IR convention: m = rows, n = row length, count = instances)."""
        accesses = [Access(t, read_bytes=b) for t, b in ins]
        accesses += [Access(t, write_bytes=b) for t, b in outs]
        accesses += [Access(t, read_bytes=r, write_bytes=wb) for t, r, wb in rw]
        return self._emit(kind="vector", name=self.name(nm), flops=_vflops(vops), vector_ops=dict(vops),
                          accesses=tuple(accesses), fusion_group=fusion, compute_fmt=cfmt or self.c.vector_fmt,
                          vector_dependency=dependency,
                          m=_dim(shape[0]), n=_dim(shape[1]), count=max(1, int(count)),
                          softmax_reduction=softmax_reduction, projection_epilogue=projection_epilogue,
                          vector_conversions=conversions, vector_implementation=implementation or {},
                          vector_extra_accesses=vector_extra_accesses, vector_rms_norm=rms_norm,
                          vector_schedule=vector_schedule, vector_accesses=vector_accesses, rotary_table=rotary_table)


    def gather(self, nm: str, rows: float, row_bytes: float, *, src: Sequence[Tuple[Tensor, float]],
               outs: Iterable[Tuple[Tensor, float]] = (), fusion: Optional[str] = None,
               spans: Tuple[AddressSpan, ...] = ()) -> Op:
        """``spans`` states the row addresses of a gather whose rows are not data-dependent."""
        accesses = [Access(t, read_bytes=b) for t, b in src] + [Access(t, write_bytes=b) for t, b in outs]
        return self._emit(kind="gather", ordered_spans=spans, name=self.name(nm), flops=0.0,
                          gather_rows=float(rows), gather_row_bytes=float(row_bytes), accesses=tuple(accesses),
                          fusion_group=fusion, compute_fmt=self.c.vector_fmt)

    def gather_rows_into(self, nm: str, rows: float, width: int, table: Tensor, output: Tensor,
                         raw_key: str, *, indices: Optional[Tensor] = None) -> None:
        row_bytes = width * _fb(table.fmt)
        src = [(table, rows * row_bytes)]
        if indices is not None:
            src.append((indices, indices.bytes))
        if table.fmt not in _QUANTIZED or table.fmt == output.fmt:
            self.gather(nm, rows, row_bytes, src=src, outs=[(output, output.bytes)])
            return
        elements = rows * width
        scaled = table.fmt in ("int4", "int8")
        gathered = self.act(raw_key, elements, fmt=table.fmt, transient=True)
        self.gather(nm, rows, row_bytes, src=src, outs=[(gathered, gathered.bytes)])
        self.vector(f"{nm}.convert", _v(convert=elements), shape=(rows, width), cfmt="fp32" if scaled else output.fmt,
                    ins=[(gathered, gathered.bytes)], outs=[(output, elements * _fb(output.fmt))],
                    conversions=((table.fmt, output.fmt, elements, scaled),))

    def collective(self, nm: str, pattern: str, payload: float, group: int, axis: str,
                   phase: Optional[str] = None, *, accesses: Sequence[Access] = (),
                   operand: Optional[Tensor] = None) -> Optional[Op]:
        """``payload`` is the per-participant buffer in nccl-tests' convention (all_reduce: the buffer;
        all_gather: the gathered output; reduce_scatter: the input; all_to_all: the send buffer; p2p: the
        message); the evaluator applies the algorithm."""
        if group <= 1 or payload <= 0:
            return None

        def wire(name, operation, buffers=()):
            op = self._emit(kind="collective", name=self.name(name), flops=float(), collective=operation,
                            collective_bytes=float(payload), phase=phase or self.c.phase, accesses=buffers)
            self.collectives[op.name] = {"axis": axis, "group_size": group, "payload_bytes": float(payload)}
            return op

        if (self.c.opt.sequence_parallel and pattern == "all_reduce" and axis == "tp"
                and nm.split(".")[0] in _SP_BLOCKS and nm.endswith("tp_allreduce")):
            # Sequence parallelism: reduce-scatter the block output, all-gather the next block's input (same buffer).
            stem = nm[: -len("tp_allreduce")]
            first = wire(stem + "tp_reduce_scatter", "reduce_scatter", tuple(accesses))
            wire(stem + "tp_all_gather", "all_gather")
            return first
        if self.c.opt.expert_routing is not None:
            from workloads.routed_expert_ops import pair_collective

            return pair_collective(self, nm, pattern, payload, operand, accesses, wire)
        return wire(nm, pattern, tuple(accesses))


# --------------------------------------------------------------------------------------
# sharding helpers
# --------------------------------------------------------------------------------------


def _floor_sum(n: int, r: int) -> float:
    """sum_{i=1..n} floor(i / r)."""
    if n <= 0:
        return 0.0
    q, rem = divmod(n, r)
    return float(r * q * (q - 1) // 2 + q * (rem + 1))


def _causal_rows(n: int, budget: int, ratio: int = 1, tail: bool = True) -> float:
    """sum_{i=1..n} of the tokens query i reads when it keeps ``budget`` of the tokens in complete groups of ``ratio``
    (plus, with ``tail``, its unfinished group)."""
    if n <= 0:
        return 0.0
    groups = budget // ratio
    full = groups * ratio
    kept = ratio * (_floor_sum(n, ratio) if n <= full else _floor_sum(full, ratio) + float(n - full) * groups)
    if not tail or ratio == 1:
        return kept
    cycles, rem = divmod(n, ratio)
    return kept + cycles * ratio * (ratio - 1) / 2.0 + rem * (rem + 1) / 2.0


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
    if b.c.dense_training_accounting and x != out and weight is not None:
        inverse = b.act(f"{key}_inverse_rms", rows, fmt="fp32")
        elements = rows * width
        work = _v(mul=3 * elements + rows, reduce=elements - rows, add=rows, rsqrt=rows)
        op = b.vector(key, work, shape=(rows, width), ins=ins, outs=[(out, out.bytes), (inverse, inverse.bytes)],
                      fusion=b.name(f"{key}.norm"))
        b.rms_backward[op.name] = inverse
        return
    typed = {}
    typed_rows = weight is not None and rows % b.c.mb == 0
    instances = b.c.mb if typed_rows else 1
    if typed_rows:
        scale = (VectorAccess(1, "read", "n", group_indices=int(width), group_stride_bytes=0)
                 if instances > 1 else VectorAccess(1, "read", "n"))
        typed = {"count": instances, "vector_schedule": "rms", "vector_accesses": (
            VectorAccess(0, "read", "mn"), scale, VectorAccess(2, "write", "mn"),
        )}
    b.vector(f"{key}", _rms(rows, width), shape=(rows / instances, width), ins=ins, outs=[(out, out.bytes)],
             fusion=b.name(f"{key}.norm"), rms_norm=True, **typed)


def _projection_bias(b: _Builder, key: str, rows: int, width: int, full_width: int, output: Tensor) -> None:
    bias = b.weight(key, "vector", width, full_width, is_matrix=False, tp_sharded=width != full_width)
    op = b.vector(key, _v(add=rows * width), shape=(rows, width), ins=[(bias, bias.bytes * b.c.mb)],
                  rw=[(output, output.bytes, output.bytes)])
    b.projection_biases.add(op.name)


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
    packed_q_bias = a.q_bias and not c.dense_training_accounting
    wq = b.weight("attn.q_proj", "attn", d * h * hd * qmul + (h * hd if packed_q_bias else 0),
                  d * full_q * qmul + (full_q if packed_q_bias else 0), matrices=[(full_q * qmul, d, 1)], tp_sharded=shard_q)
    q = b.act("attn_q", tok * h * hd * qmul)
    b.matmul("q_proj", tok, h * hd * qmul, d, w=wq, component="attn", ins=[(x, x.bytes)], outs=[(q, q.bytes)],
             fusion=ep("q_proj.gemm_epilogue"))
    if packed_q_bias:
        b.vector("q_proj.bias", _v(add=tok * h * hd), shape=(tok, h * hd), fusion=ep("q_proj.gemm_epilogue"),
                 projection_epilogue="pointwise")
    elif a.q_bias:
        _projection_bias(b, "q_proj.bias", tok, h * hd, full_q, q)
    kvp = []
    for nm, xin, bias in (("k_proj", xk, a.k_bias), ("v_proj", xv, a.v_bias))[:1 if a.shared_kv_proj else 2]:
        packed_bias = bias and not c.dense_training_accounting
        wk = b.weight(f"attn.{nm}", "attn", d * kv * hd + (kv * hd if packed_bias else 0),
                      d * full_kv + (full_kv if packed_bias else 0),
                      matrices=[(full_kv, d, 1)], tp_sharded=a.n_kv_heads % tp == 0 and tp > 1)
        o = b.act(f"attn_{nm[0]}", tok * kv * hd)
        b.matmul(nm, tok, kv * hd, d, w=wk, component="attn", ins=[(xin, xin.bytes)], outs=[(o, o.bytes)],
                 fusion=ep(f"{nm}.gemm_epilogue"))
        if packed_bias:
            b.vector(f"{nm}.bias", _v(add=tok * kv * hd), shape=(tok, kv * hd), fusion=ep(f"{nm}.gemm_epilogue"),
                     projection_epilogue="pointwise")
        elif bias:
            _projection_bias(b, f"{nm}.bias", tok, kv * hd, full_kv, o)
        kvp.append(o)
    if a.shared_kv_proj:         # v is a copy of the key projection's output (its norm and rotation differ)
        kvp.append(b.act("attn_v", tok * kv * hd))
        b.vector("v_copy", {}, shape=(tok, kv * hd), ins=[(kvp[0], kvp[0].bytes)], outs=[(kvp[1], kvp[1].bytes)],
                 fusion=ep("k_proj.gemm_epilogue"))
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
        scales = []
        if a.qk_norm_weights:
            wn = (b.weight("attn.qk_norm", "vector", (h + kv) * hd, full_q + full_kv, is_matrix=False, tp_sharded=shard_q) if a.qk_norm_full else
                  b.weight("attn.qk_norm", "vector", 2 * hd, 2 * hd, is_matrix=False))
            scales = [(wn, wn.bytes)]
        b.vector("qk_norm", _vadd(_rms(tok, h * hd), _rms(tok, kv * hd)) if a.qk_norm_full else _rms(tok * (h + kv), hd), shape=(tok * (h + kv), hd),
                 ins=[(q, q.bytes), (k_new, k_new.bytes), *scales],
                 outs=[(q, q.bytes), (k_new, k_new.bytes)], fusion=ep("qk_norm.norm"))
    if a.v_norm:
        b.vector("v_norm", _rms(tok * kv, hd), shape=(tok * kv, hd), ins=[(v_new, v_new.bytes)],
                 outs=[(v_new, v_new.bytes)], fusion=ep("v_norm.norm"))
    if a.q_clip_scale:
        wsc = b.weight("attn.q_clip_scale", "vector", h * hd, a.n_heads * hd, is_matrix=False)
        b.vector("qk_clip", shape=(tok * (h + kv + kv), hd), vops=_vadd(_l2clip(tok * (h + kv), hd), _rms(tok * kv, hd)),
                 ins=[(q, q.bytes), (k_new, k_new.bytes), (v_new, v_new.bytes), (wsc, wsc.bytes)],
                 outs=[(q, q.bytes), (k_new, k_new.bytes), (v_new, v_new.bytes)], fusion=ep("qk_clip.norm"))
    if a.rotary_dim:
        table = (RotaryTable((h, kv), cfg.max_position_embeddings, S - T, T)
                 if not c.training and qmul == 1 and cfg.max_position_embeddings and S <= cfg.max_position_embeddings
                 and a.rotary_dim % 2 == 0 and S >= T else None)
        elements = tok * (h + kv) * a.rotary_dim
        rope_inputs = [(q, q.bytes), (k_new, k_new.bytes)]
        factors = None
        extra = ()
        if c.dense_training_accounting:
            factors = b.tensor(f"rotary_factors.{S}x{a.rotary_dim}", "activation", S * a.rotary_dim * _fb(c.act), c.act)
            rope_inputs.append((factors, factors.bytes))
        else:
            # Each output reads the sine and cosine words for its pair.
            coeff = Tensor(f"rope_coefficients.{a.rotary_dim}", "weight", S * a.rotary_dim * _fb("fp32"),
                           "fp32", shared_across_batch=True)
            extra = (Access(coeff, read_bytes=2 * elements * _fb("fp32")),)
        work = _v(mul=2 * elements, add=elements) if c.dense_training_accounting else _v(rotate=elements)
        rope = b.vector("rope", work, shape=(tok * (h + kv), a.rotary_dim),
                        ins=rope_inputs, outs=[(q, q.bytes), (k_new, k_new.bytes)],
                        fusion=ep("rope"), vector_extra_accesses=extra, rotary_table=table)
        b.linear_vectors.add(rope.name)
        if factors is not None:
            b.rotary_factors[rope.name] = factors

    # ---- KV cache (or saved K/V in training)
    if a.kind == "sliding" and a.window and not c.training:
        resident_tokens = min(S, a.window)     # ring buffer of the window
    else:
        resident_tokens = S                    # full cache; training keeps every K/V for the backward pass
    kv_cls = "activation" if c.training else "kv_cache"
    kv_bytes_tok = 2 * kv * hd * _fb(c.kv)
    plain_training = c.dense_training_accounting and a.kind in ("full", "sliding") and not a.sinks and not a.rel_bias_dim
    cache = None
    if not plain_training or c.kv != c.act:
        cache = b.tensor(f"{b.prefix}.kv", kv_cls, B * resident_tokens * kv_bytes_tok, c.kv, shared=False)
        if not c.training:
            b.kv_growth[cache.name] = {"bytes_per_group": B * kv_bytes_tok, "positions_per_group": 1,
                                       "window": a.window if a.kind == "sliding" else None}
        # each sequence stores its newest min(T, slots) tokens: a prefill longer than the window keeps only the last W
        # (the reference's sliding cache layer slices the last W - 1 before storing); older ones are never written
        copied = min(T, resident_tokens)
        stored = B * copied
        kv_views = {}
        start = (S - copied) % resident_tokens if resident_tokens else 0
        offset = start * kv_bytes_tok
        input_row = kv * hd * _fb(c.act)
        if copied and float(input_row).is_integer() and float(kv_bytes_tok).is_integer():
            compact = copied == T
            source = ({} if compact else {"group_indices": copied, "group_stride_bytes": int(T * input_row),
                                          "offset_bytes": int((T - copied) * input_row)})
            row_extent = int(resident_tokens * kv_bytes_tok)
            destination = {"offset_bytes": int(offset)}
            if B > 1 and (copied != resident_tokens or start):
                destination.update(group_indices=copied, group_stride_bytes=row_extent)
            if start + copied > resident_tokens:
                destination.update(wrap_bytes=row_extent)
            kv_views = {"vector_schedule": "row_copy", "vector_accesses": (
                VectorAccess(0, "read", "m", kv * hd, **source), VectorAccess(1, "read", "m", kv * hd, **source),
                VectorAccess(2, "write", "m", 2 * kv * hd, **destination),
            )}
        b.vector("kv_append", shape=(stored, 2 * kv * hd), vops=_v(convert=2 * stored * kv * hd) if c.kv != c.act else {},
                 ins=[(k_new, k_new.bytes * stored / tok), (v_new, v_new.bytes * stored / tok)],
                 outs=[(cache, stored * kv_bytes_tok)], fusion=ep("kv_append"), **kv_views)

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
    k_src = cache if cache is not None else k_new
    v_src = cache if cache is not None else v_new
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
        b.collective("indexer_proj.tp_allgather", "all_gather", iq.bytes, tp, "tp", operand=iq)
        wixn = b.weight("attn.indexer_norms", "vector", 2 * ix.head_dim, 2 * ix.head_dim, is_matrix=False)
        groups_total = math.ceil(S / ix.compress_ratio)
        ik_fmt = c.kv
        icache = b.tensor(f"{b.prefix}.index_k", kv_cls, B * groups_total * ix.n_kv_heads * ix.head_dim * _fb(ik_fmt),
                          ik_fmt, shared=False)
        if not c.training:
            b.kv_growth[icache.name] = {"bytes_per_group": B * ix.n_kv_heads * ix.head_dim * _fb(ik_fmt),
                                        "positions_per_group": ix.compress_ratio, "window": None}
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
        # the reference widens both bf16 operands (q.float() @ k.float()); a bf16 x bf16 product with fp32 accumulation
        # is that same computation, so only the legacy lowering widens them first
        legacy = c.opt.fp32_matmul_lowering == "legacy_resplit"
        widen = ((tok * ixh * ix.head_dim if iq.fmt != "fp32" else 0.0) +
                 (ik_read if ik_fmt != "fp32" else 0.0)) if legacy else 0.0
        if widen:
            b.vector("indexer_operand_convert", _v(convert=widen), shape=(widen / ix.head_dim, ix.head_dim),
                     fusion=ep("indexer"), conversions=tuple(
                         (fmt, "fp32", points, False) for fmt, points in
                         ((iq.fmt, tok * ixh * ix.head_dim), (ik_fmt, ik_read)) if fmt != "fp32"))
        if g_sum > 0:      # fewer tokens than one compressed group: no key to score yet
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
    if widen and not (c.serial_training and af in OPERAND_CAST_FORMATS
                      and all(t.fmt in OPERAND_CAST_FORMATS for t in (q, k_src, v_src))):
        conversions = tuple((tensor.fmt, af, points, tensor.fmt in ("int4", "int8"))
                            for tensor, points in ((q, tok * h * hd), (k_src, k_bytes / _fb(k_src.fmt)),
                                                   (v_src, v_bytes / _fb(v_src.fmt))) if tensor.fmt != af)
        b.vector("attn_operand_convert", _v(convert=widen), shape=(widen / hd, hd),
                 fusion=ep("attention"), conversions=conversions)
    scores = b.act("attn_scores", rows * n_keys, fmt=c.opt.score_fmt, transient=True)
    save_probs = plain_training and dense
    probs = (scores if scores.fmt == af and not save_probs
             else b.act("attn_probs", rows * n_keys, fmt=af, transient=not save_probs))
    mean_keys = (max(1, math.ceil(key_sum / T)) if plain_training else _dim(key_sum / max(T, 1)))
    qk = b.matmul("qk", g * T, mean_keys, hd, B * kv, flops=2.0 * B * h * hd * key_sum,
                  ins=[(q, q.bytes / qmul), (k_src, k_bytes)], outs=[(scores, scores.bytes)],
                  fusion=ep("attention"), token_dim=False, recompute=not plain_training, cfmt=af)
    width_sum = key_sum + (T * 1.0 if a.sinks else 0.0)
    cast = _v(convert=B * h * key_sum) if probs.fmt != scores.fmt else {}
    reduction = None
    if (a.kind in ("full", "sliding") and not c.training and not dense and S >= T
            and not a.sinks and not a.rel_bias_dim and (k_src is cache or T == S)):
        packed = k_src is cache and v_src is cache
        reduction = SoftmaxReduction(mask="sliding" if a.kind == "sliding" else "causal",
                                     query_offset=S - T, key_extent=int(n_keys), query_heads_per_kv=g,
                                     queries_per_head=T,
                                     key_offset=S - int(n_keys), window=a.window if a.kind == "sliding" else None,
                                     kv_layout="packed" if packed else "separate", working_fmt=scores.fmt)
    if plain_training:
        elements = B * h * key_sum
        softmax_work = _v(compare=elements - rows + (elements if dense else 0), add=elements,
                          exp=elements, reduce=elements - rows, div=elements, mul=elements)
    else:
        # Max, shift, exp and sum on every score (sink logits enter the sum only); normalization is one reciprocal
        # per query row and one multiply per probability, p_i = e_i * (1 / sum), as softmax kernels and
        # FlashAttention's final rescale do, not a divide per score. mul also counts the score scale (one per score).
        n_scores = B * h * width_sum
        softmax_work = _vadd(_v(compare=n_scores, add=n_scores, exp=n_scores, reduce=n_scores, div=rows,
                                mul=2 * B * h * key_sum), extra_vops)
    softmax = b.vector("softmax", shape=(rows, width_sum / max(T, 1)), vops=_vadd(softmax_work, cast),
                       ins=[(scores, scores.bytes)], outs=[(probs, probs.bytes)], fusion=ep("attention"),
                       softmax_reduction=reduction,
                       conversions=((scores.fmt, probs.fmt, B * h * key_sum, False),) if cast else ())
    ao = b.act("attn_out", tok * h * hd)
    pv = b.matmul("pv", g * T, hd, mean_keys, B * kv, flops=2.0 * B * h * hd * key_sum,
                  ins=[(probs, probs.bytes), (v_src, v_bytes)], outs=[(ao, ao.bytes)], fusion=ep("attention"),
                  token_dim=False, cfmt=af)
    if plain_training:
        b.attention_gradients[softmax.name] = (probs, B * h * key_sum, rows)
        if not save_probs:
            b.attention_replay[pv.name] = (qk, softmax)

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
                 ins=[(ao, ao.bytes), (gt, gt.bytes)], outs=[(ao, ao.bytes)], fusion=ep("gate_proj.gemm_epilogue"),
                 vector_schedule="pointwise", vector_accesses=(VectorAccess(0, "read", "mn"),
                     VectorAccess(1, "read", "mn"), VectorAccess(2, "write", "mn")))
    packed_o_bias = a.o_bias and not c.dense_training_accounting
    wo = b.weight("attn.o_proj", "attn", h * hd * d + (d if packed_o_bias else 0), full_q * d + (d if packed_o_bias else 0),
                  matrices=[(d, full_q, 1)], tp_sharded=shard_q)
    b.matmul("o_proj", tok, d, h * hd, w=wo, component="attn", ins=[(ao, ao.bytes)], outs=[(out, out.bytes)],
             fusion=ep("o_proj.gemm_epilogue"))
    if packed_o_bias:
        b.vector("o_proj.bias", _v(add=tok * d), shape=(tok, d), fusion=ep("o_proj.gemm_epilogue"))
    elif a.o_bias:
        _projection_bias(b, "o_proj.bias", tok, d, d, out)
    if a.sink_logits:       # one more term in each softmax's sum
        ws = b.weight("attn.sinks", "vector", h, a.n_heads, is_matrix=False, tp_sharded=shard_q)
        b.vector("sinks", _v(exp=tok * h, add=tok * h), shape=(tok, h), ins=[(ws, ws.bytes)], fusion=ep("o_proj.gemm_epilogue"))
    if shard_q:
        b.collective("attn.tp_allreduce", "all_reduce", out.bytes, tp, "tp", operand=out)


def _gated_deltanet(b: _Builder, ls: LayerSpec, gsp: LinearAttentionSpec, x: Tensor, out: Tensor) -> None:
    c, d = b.c, b.cfg.hidden_size
    tp, tok, B, T = c.tp, c.tok, c.B, c.T
    hk = _div(gsp.n_qk_heads, tp, "linear_num_key_heads")
    hv = _div(gsp.n_v_heads, tp, "linear_num_value_heads")
    dk, dv = gsp.k_head_dim, gsp.v_head_dim
    conv_dim = 2 * hk * dk + hv * dv
    sh = tp > 1
    ep = b.name
    kda = gsp if isinstance(gsp, KimiDeltaAttentionSpec) else None
    decays = dk if kda is not None else 1          # independent decay rates per head: one per state row in KDA

    def low_rank(key: str, rank: int, cols: int, full_cols: int, dst: Tensor, nbytes: float) -> None:
        """W_b W_a x with a replicated W_a and a sharded W_b."""
        wa = b.weight(f"gdn.{key}_a", "linear_attn", d * rank, d * rank, matrices=[(rank, d, 1)])
        lo = b.act(f"gdn_{key}_low", tok * rank)
        b.matmul(f"{key}_a", tok, rank, d, w=wa, component="linear_attn", ins=[(x, x.bytes)], outs=[(lo, lo.bytes)],
                 fusion=ep(f"{key}_a.gemm_epilogue"))
        wb = b.weight(f"gdn.{key}_b", "linear_attn", rank * cols, rank * full_cols, matrices=[(full_cols, rank, 1)],
                      tp_sharded=sh)
        b.matmul(f"{key}_b", tok, cols, rank, w=wb, component="linear_attn", ins=[(lo, lo.bytes)], outs=[(dst, nbytes)],
                 fusion=ep(f"{key}_b.gemm_epilogue"))

    wqkv = b.weight("gdn.in_proj_qkv", "linear_attn", d * conv_dim, d * gsp.conv_dim, matrices=[(gsp.conv_dim, d, 1)], tp_sharded=sh)
    qkv = b.act("gdn_qkv", tok * conv_dim)
    b.matmul("in_proj_qkv", tok, conv_dim, d, w=wqkv, component="linear_attn", ins=[(x, x.bytes)],
             outs=[(qkv, qkv.bytes)], fusion=ep("in_proj_qkv.gemm_epilogue"))
    z = None
    if kda is not None and kda.gate_rank:
        z = b.act("gdn_z", tok * hv * dv)
        low_rank("gate", kda.gate_rank, hv * dv, gsp.n_v_heads * dv, z, z.bytes)
    elif gsp.output_gate:
        wz = b.weight("gdn.in_proj_z", "linear_attn", d * hv * dv, d * gsp.n_v_heads * dv, matrices=[(gsp.n_v_heads * dv, d, 1)], tp_sharded=sh)
        z = b.act("gdn_z", tok * hv * dv)
        b.matmul("in_proj_z", tok, hv * dv, d, w=wz, component="linear_attn", ins=[(x, x.bytes)],
                 outs=[(z, z.bytes)], fusion=ep("in_proj_z.gemm_epilogue"))
    if kda is not None:
        ab = b.act("gdn_ab", tok * hv * (1 + dk))
        low_rank("forget", kda.forget_rank, hv * dk, gsp.n_v_heads * dk, ab, ab.bytes * dk / (1 + dk))
        wbeta = b.weight("gdn.beta_proj", "linear_attn", d * hv, d * gsp.n_v_heads, matrices=[(gsp.n_v_heads, d, 1)],
                         tp_sharded=sh)
        b.matmul("beta_proj", tok, hv, d, w=wbeta, component="linear_attn", ins=[(x, x.bytes)],
                 outs=[(ab, ab.bytes / (1 + dk))], fusion=ep("beta_proj.gemm_epilogue"))
        full_vec = kda_decay_params(kda)
        vec = hv * dk + (hv if kda.decay_scales == gsp.n_v_heads else kda.decay_scales)
    else:
        wab = b.weight("gdn.in_proj_ab", "linear_attn", 2 * d * hv, 2 * d * gsp.n_v_heads, matrices=[(gsp.n_v_heads, d, 2)], tp_sharded=sh)
        ab = b.act("gdn_ab", tok * 2 * hv)
        b.matmul("in_proj_ab", tok, 2 * hv, d, w=wab, component="linear_attn", ins=[(x, x.bytes)],
                 outs=[(ab, ab.bytes)], fusion=ep("in_proj_ab.gemm_epilogue"))
        full_vec, vec = 2 * gsp.n_v_heads, 2 * hv
    wvec = b.weight("gdn.vectors", "vector", conv_dim * gsp.conv_kernel + vec + dv,
                    gsp.conv_dim * gsp.conv_kernel + full_vec + dv, is_matrix=False)
    # causal depthwise conv over q|k|v (+ silu), conv state of kernel-1 columns per sequence
    cs_fmt = b.cfg.conv_state_fmt or c.act
    cs = b.tensor(f"L{ls.index}.gdn_conv_state", "recurrent_state" if not c.training else "activation",
                  B * gsp.conv_kernel * conv_dim * _fb(cs_fmt), cs_fmt, shared=False)    # K columns, see _CONV_STATE
    st_rw = (cs.bytes, cs.bytes) if c.phase == "decode" else (0.0, cs.bytes)
    b.vector("conv1d", shape=(tok, conv_dim), vops=_vadd(_v(fma=tok * conv_dim * gsp.conv_kernel), _silu(tok * conv_dim)),
             ins=[(qkv, qkv.bytes), (wvec, wvec.bytes)], outs=[(qkv, qkv.bytes)], rw=[(cs, *st_rw)],
             fusion=ep("conv1d"))
    # l2norm(q, k) (k-heads repeated to v-heads in the kernel), beta = sigmoid(b), g = -exp(A) softplus(a + dt):
    # emitted below, once it is known whether the recurrent update is one fused kernel
    l2_vops = _l2clip(tok * 2 * hv, dk)
    rates = tok * hv * decays
    gate_vops = _vadd(_sigmoid(tok * hv), _v(exp=2 * rates, add=2 * rates, mul=rates))
    st_fmt = c.state or gsp.state_fmt
    state = b.tensor(f"L{ls.index}.gdn_state", "recurrent_state" if not c.training else "activation",
                     B * hv * dk * dv * _fb(st_fmt), st_fmt, shared=False)
    core = b.act("gdn_core_out", tok * hv * dv)
    sbytes = state.bytes
    st_t = b.act("gdn_state_work", B * hv * dk * dv, fmt=st_fmt, transient=True)
    fuse_recurrent = c.phase == "decode" and c.opt.gdn_fused_decode
    if fuse_recurrent and c.opt.recurrent_tile_capacity_bytes is not None:
        tile = dk * _fb(st_fmt) + (2 * dk + 2) * _fb(c.act)
        if tile > c.opt.recurrent_tile_capacity_bytes:
            fuse_recurrent = False
            b.assumptions.append(
                f"Recurrent-state decode update not fused: one value column ({dk} numbers of the {dk} x {dv} {st_fmt} state, with q, k, v and "
                f"output) is {tile:.0f} B, more than the {c.opt.recurrent_tile_capacity_bytes:.0f} B of local SRAM per "
                "compute engine; built as separate passes over the state.")
        else:
            b.assumptions.append(
                f"Recurrent-state decode update fused, a value column at a time: one ({tile:.0f} B) fits the "
                f"{c.opt.recurrent_tile_capacity_bytes:.0f} B of local SRAM per compute engine; state read once and "
                "written once per token.")
    # With the recurrent update fused, q and k are normalised inside that kernel, as FLA's
    # fused_recurrent_gated_delta_rule(use_qk_l2norm_in_kernel=True) does: no bf16 write-back of q, k and no re-read.
    # BuildOptions.gdn_qk_l2norm = "separate_pass" keeps the old lowering (a standalone pass that writes q, k back),
    # which reproduces runs before Dec 20 2026.
    l2_in_kernel = fuse_recurrent and c.opt.gdn_qk_l2norm == "in_kernel"
    if l2_in_kernel:
        b.vector("qk_gates", shape=(tok * hv, 2), vops=gate_vops, ins=[(ab, ab.bytes)], fusion=ep("gdn"))
    else:
        b.vector("qk_l2norm_gates", shape=(tok * 2 * hv, dk), vops=_vadd(l2_vops, gate_vops),
                 ins=[(qkv, qkv.bytes), (ab, ab.bytes)], outs=[(qkv, qkv.bytes)], fusion=ep("gdn"))
    if c.phase == "decode" and c.opt.recurrent_replay_window:
        if not l2_in_kernel or T != 1:
            raise ValueError("recurrent_replay_window for Gated DeltaNet needs gdn_fused_decode, gdn_qk_l2norm in_kernel and one token a step")
        from workloads.arch_blocks import replay_gated_deltanet

        replay_gated_deltanet(b, B * hv, B * hk, dk, dv, decays, state, qkv, core, l2_vops)
    elif fuse_recurrent:
        # One row-local pass (see BuildOptions.gdn_fused_decode): same arithmetic as the five-pass lowering below
        # (decay exp per head and mul per element, three dk-long fmas per element, the delta per value column),
        # but the state is read once and written once.
        grp = ep("gdn_recurrent")
        n = B * hv * T
        b.vector("state_fused", _vadd(_v(exp=n * decays, mul=n * dk * dv + n * dv, add=n * dv, fma=3 * n * dk * dv),
                                      l2_vops if l2_in_kernel else {}),
                 shape=(n * dv, dk), ins=[(qkv, qkv.bytes)], rw=[(state, sbytes, sbytes)], outs=[(core, core.bytes)],
                 fusion=grp)
    elif c.phase == "decode":
        # Recurrent update per (sequence, value head, token), as the reference and fused-recurrent kernels run it:
        # an elementwise / GEMV memory-bound update of the dk x dv state (vector units, not the MAC array).
        grp = ep("gdn_recurrent")
        n = B * hv * T
        # S <- exp(g) * S
        b.vector("state_decay", _v(exp=n * decays, mul=n * dk * dv), shape=(n, dk * dv), rw=[(state, sbytes, 0.0)],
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
        C = GDN_CHUNK if c.opt.gdn_chunk_size is None else int(c.opt.gdn_chunk_size)
        chunk_note = f"Gated DeltaNet chunk length {C}, the reference kernels' own (transformers, flash-linear-attention)"
        if c.opt.gdn_chunk_size is None and chunk_note not in b.assumptions:
            b.assumptions.append(chunk_note)
        nck = B * hv * math.ceil(T / C)
        grp = ep("gdn_chunk")
        tmp = b.act("gdn_chunk_tmp", nck * C * C, fmt=c.opt.score_fmt, transient=True)
        if kda is not None:
            # per-channel decays factor out of the products: sum_c k_i k_j exp(g_i - g_j) = (k_i exp(g_i)) (k_j exp(-g_j)),
            # so q and k rows are scaled once and the C x C products stay GEMMs (the chunk-relative form kernels use)
            scaled = tok * hv * dk
            b.vector("chunk_channel_decay", _v(add=scaled, exp=2 * scaled, mul=3 * scaled), shape=(tok * hv, dk),
                     ins=[(ab, ab.bytes * dk / (1 + dk))], rw=[(qkv, qkv.bytes * 2 * hk * dk / conv_dim,
                                                               qkv.bytes * 2 * hk * dk / conv_dim)], fusion=grp)
        b.matmul("chunk_kk", C, C, dk, nck, ins=[(qkv, qkv.bytes)], outs=[(tmp, tmp.bytes)], fusion=grp,
                 token_dim=False, recompute=True)
        b.matmul("chunk_qk", C, C, dk, nck, ins=[(qkv, qkv.bytes)], outs=[(tmp, tmp.bytes)], fusion=grp,
                 token_dim=False, recompute=True)
        # pairwise decays exp(cum_i - cum_j) and their application to the C x C products
        b.vector("chunk_decay", shape=(nck * C, C), vops=_v(exp=nck * C * C if kda is None else 0, mul=2 * nck * C * C),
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
        if c.training:
            # Q K^T, K K^T, the reads and the update of the state and the read of the solved values: two factors each,
            # each with its own gradient of the same size. The solve A X = B gives dB by one more solve (its first
            # gradient) and dA = -dB X^T, a full C x C product (autograd's solve_triangular does the same).
            for leaf in ("chunk_kk", "chunk_qk", "chunk_state_k", "chunk_state_q", "chunk_intra_av", "chunk_state_update"):
                op = next(o for o in reversed(b.ops) if o.name == ep(leaf))
                b.second_gradients[op.name] = (op.k, op.n, op.m, op.flops)
            b.second_gradients[ep("chunk_solve")] = (C, C, dk + dv, 2.0 * nck * C * C * (dk + dv))
        else:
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
        b.collective("gdn.tp_allreduce", "all_reduce", out.bytes, tp, "tp", operand=out)


_CLAMP_COMPARES = 3     # swiglu_limit: the up branch is clamped on both sides, the gate from above only


def _dense_mlp(b: _Builder, m: MLPSpec, x: Tensor, out: Tensor, key: str = "mlp", component: str = "mlp",
               tokens: Optional[float] = None, intermediate: Optional[int] = None, allreduce: bool = True) -> None:
    c, d = b.c, b.cfg.hidden_size
    tok = c.tok if tokens is None else tokens
    f_full = m.intermediate if intermediate is None else intermediate
    f = _div(f_full, c.tp, f"{key}.intermediate_size")
    ep = b.name
    up_cols = 2 * f if m.gated else f
    full_up_cols = 2 * f_full if m.gated else f_full
    packed_bias = m.bias and not c.dense_training_accounting
    wup = b.weight(f"{key}.gate_up", component, d * up_cols + (up_cols if packed_bias else 0),
                   d * full_up_cols + (full_up_cols if packed_bias else 0),
                   matrices=[(f_full, d, 2 if m.gated else 1)], tp_sharded=c.tp > 1)
    hmid = b.act(f"{key}_up", tok * up_cols, transient=not c.dense_training_accounting)
    b.matmul(f"{key}.gate_up", tok, up_cols, d, w=wup, component=component, ins=[(x, x.bytes)],
             outs=[(hmid, hmid.bytes)], fusion=ep(f"{key}.gate_up.gemm_epilogue"))
    if m.bias and c.dense_training_accounting:
        _projection_bias(b, f"{key}.gate_up.bias", tok, up_cols, full_up_cols, hmid)
    act = b.act(f"{key}_act", tok * f, transient=not c.dense_training_accounting)
    vops = _vadd(_act(m.activation, tok * f), _v(mul=tok * f)) if m.gated else _act(m.activation, tok * f)
    if packed_bias:
        vops = _vadd(vops, _v(add=tok * up_cols))
    if m.act_clamp:
        vops = _vadd(vops, _v(compare=_CLAMP_COMPARES * tok * f))
    gate = b.vector(f"{key}.act", shape=(tok, f), vops=vops, ins=[(hmid, hmid.bytes)], outs=[(act, act.bytes)],
             fusion=ep(f"{key}.gate_up.gemm_epilogue"), projection_epilogue="gated_pair" if m.gated else "pointwise",
             vector_schedule="pointwise", vector_accesses=(
                 VectorAccess(0, "read", "mn", 2 if m.gated else 1), VectorAccess(1, "write", "mn"),
             ))
    if c.training and m.gated and m.activation == "silu":
        b.gated_silu.add(gate.name)
    wdn = b.weight(f"{key}.down", component, f * d + (d if packed_bias else 0), f_full * d + (d if packed_bias else 0),
                   matrices=[(d, f_full, 1)], tp_sharded=c.tp > 1)
    b.matmul(f"{key}.down", tok, d, f, w=wdn, component=component, ins=[(act, act.bytes)], outs=[(out, out.bytes)],
             fusion=ep(f"{key}.down.gemm_epilogue"))
    if m.bias and c.dense_training_accounting:
        _projection_bias(b, f"{key}.down.bias", tok, d, d, out)
    if allreduce and c.tp > 1:
        b.collective(f"{key}.tp_allreduce", "all_reduce", out.bytes, c.tp, "tp", operand=out)


def _moe(b: _Builder, ls: LayerSpec, m: MLPSpec, x: Tensor, out: Tensor) -> None:
    c, d = b.c, b.cfg.hidden_size
    tp, ep_deg, tok = c.tp, c.ep, c.tok
    E, k = m.n_experts, m.top_k
    if E % ep_deg:
        raise ValueError(f"workload.parallelism.ep: {ep_deg} must divide the {E} experts in physical layer {ls.index}")
    e_chip = E // ep_deg
    etp, span = _ep_layout(tp, ep_deg)                 # expert-TP inside an EP rank; dp replicas per EP group
    f = _div(m.intermediate, etp, "workload.model.moe_intermediate_size (expert TP)")
    nm = b.name
    D = m.expert_dim or d              # width the experts read and write
    if c.opt.expert_routing is not None and (m.expert_dim or not m.gated):
        raise ValueError(f"{ROUTING_FIELD}: joint routing models gated experts on the hidden width only")
    # The joint path routes only the tokens owned by this physical rank.
    router_tokens = tok // tp if c.opt.expert_routing is not None else tok
    # router weights are replicated
    wr = b.weight("moe.router", "router", E * d + (E if m.router_bias else 0), E * d + (E if m.router_bias else 0),
                  matrices=[(E, d, 1)])
    logits = b.act("router_logits", router_tokens * E, fmt=c.opt.score_fmt, transient=True)
    router_input_bytes = x.bytes if c.opt.expert_routing is None else router_tokens * d * _fb(c.act)
    b.matmul("router", router_tokens, E, d, w=wr, component="router", ins=[(x, router_input_bytes)],
             outs=[(logits, logits.bytes)], fusion=nm("router.gemm_epilogue"))
    score = (_sigmoid(router_tokens * E) if m.router_score == "sigmoid" else
             _v(exp=2 * router_tokens * E, add=router_tokens * E, rsqrt=router_tokens * E, mul=router_tokens * E)
             if m.router_score == "sqrtsoftplus" else _softmax(router_tokens, E))      # sqrt(log(1 + e^x))
    router_reads = []
    if m.router_vectors:
        wrv = b.weight("moe.router_vectors", "vector", m.router_vectors, m.router_vectors, is_matrix=False)
        router_reads.append((wrv, wrv.bytes * c.mb))
    if m.hash_rows:    # expert ids come from a table indexed by the token id (an int64 buffer, not a parameter)
        table = b.tensor(f"L{ls.index}.moe.hash_table", "weight", m.hash_rows * k * _INT64_BYTES, "int64")
        router_reads.append((table, router_tokens * k * _INT64_BYTES))
    routed_outputs = ()
    if c.opt.expert_routing is not None:
        from workloads.routed_expert_ops import build_site, router_outputs
        routed_outputs = router_outputs(b, m)
    b.vector("router_topk", shape=(router_tokens, E), vops=_vadd(
        score, _v(compare=0 if m.hash_rows else router_tokens * E, add=router_tokens * k, div=router_tokens * k,
                  mul=router_tokens * k)),
        ins=[(logits, logits.bytes), *router_reads], outs=routed_outputs, fusion=nm("router.gemm_epilogue"))
    if c.opt.expert_routing is not None:
        build_site(b, ls, m, x, out, routed_outputs, etp, span)
        if tp > 1:
            b.collective("moe.tp_allgather", "all_gather", out.bytes, tp, "tp", operand=out)
        _moe_shared(b, m, x, out)
        return
    # The EP group holds the tokens of `span` dp replicas; they are routed to this chip's experts
    # [r*E/ep, (r+1)*E/ep) of the most loaded rank r. Uniform routing: q_e = k/E; measured routing:
    # BuildOptions.expert_probs[layer].
    group_tokens = tok * span
    probs = None
    if c.opt.expert_probs is not None and ls.index in c.opt.expert_probs:
        probs = c.opt.expert_probs[ls.index]
    rank = 0
    if probs is None:
        q_chip = [k / float(E)] * e_chip
    else:
        ranks = [probs[r * e_chip:(r + 1) * e_chip] for r in range(ep_deg)]
        rank, q_chip = max(enumerate(ranks), key=lambda item: sum(item[1]))
    full = probs if probs is not None else [k / E] * E
    means = [group_tokens / c.mb * sum(full[i:i + e_chip]) for i in range(0, E, e_chip)]
    rounded_mass = probs is not None and math.fsum(probs) != k
    b.expert_bounds[b.prefix] = {
        "physical_layer": ls.index, "law": "inclusion_marginals",
        "mapping": "representative rank at rounded expected load",
        "token_assumption": "independent tokens for occupancy; joint subsets unspecified",
        "expected_assignments_by_ep_rank": means,
        "expected_distinct_experts_by_ep_rank": [
            sum(1 - (1 - p) ** (group_tokens / c.mb) for p in full[i:i + e_chip])
            for i in range(0, E, e_chip)],
        "expected_peak_assignments_bounds": peak_bounds(group_tokens // c.mb, k, ep_deg, e_chip,
                                                        mean_by_rank=() if rounded_mass else means),
        **({"peak_bounds_basis": "top-k and rank geometry; supplied marginals have rounded mass"}
           if rounded_mass else {}),
    }
    assign = group_tokens * sum(q_chip)                # (token, expert) pairs landing on this chip's experts
    # Each microbatch routes its own tokens and fetches the experts they touch: unique experts per microbatch
    # come from tokens / microbatches, and the fetch repeats once per microbatch.
    mbs = c.mb
    tok_mb = group_tokens / mbs
    uniq_mb = float(sum(1.0 - (1.0 - qe) ** tok_mb for qe in q_chip))
    # Tokens each expert gets: today's rounded average, the binomial number, or the busiest rank's own.
    from vlsr.accuracy import choice
    counted = c.opt.expert_tokens or choice("expert_tokens") or "mean"
    shapes, peak = None, None
    if counted == "busiest_rank" and ep_deg > 1:
        peak = busiest_rank(tuple(full), k, tok_mb, ep_deg)
        shapes = whole_rank(peak["tokens_by_expert"])
        uniq_mb = float(sum(count for _, count in shapes))
    elif counted != "mean":
        shapes = whole_experts(token_histogram(q_chip, tok_mb), uniq_mb, assign / mbs)
    # The pairs the experts here compute. The dispatch and combine kernels work on the tokens this chip owns, which stay the average.
    served = assign if peak is None else mbs * sum(rows * count for rows, count in shapes)
    b.unique_experts[b.prefix] = uniq_mb
    routed = x
    if m.expert_dim:
        routed = b.act("moe_latent_in", tok * D)
        wld = b.weight("moe.latent_down", "moe_latent", D * d, D * d, matrices=[(D, d, 1)])
        b.matmul("latent_down", tok, D, d, w=wld, component="moe_latent", ins=[(x, x.bytes)],
                 outs=[(routed, routed.bytes)], fusion=nm("latent_down.gemm_epilogue"))
    perm = b.act("moe_permuted", served * D)
    b.gather("moe_permute", assign, D * _fb(c.act), src=[(routed, routed.bytes)], outs=[(perm, perm.bytes * (assign / served))],
             fusion=nm("moe_dispatch"))
    # dispatch: the group's tokens are split evenly over its ep members (sequence-parallel inside a TP group),
    # each sends top_k copies of its tokens: send buffer = group_tokens / ep * k * d
    a2a = group_tokens / ep_deg * k * D * _fb(c.act)
    b.collective("moe.ep_dispatch", "all_to_all", a2a, ep_deg, "ep")
    # expert weights: banks of e_chip experts; the touched ones are gathered
    n_up = 2 if m.gated else 1
    w13 = b.weight("moe.experts.gate_up", "experts", e_chip * n_up * f * D, E * n_up * m.intermediate * D,
                   matrices=[(m.intermediate, D, e_chip * n_up)], tp_sharded=etp > 1, expert=True, shard=etp)
    w2 = b.weight("moe.experts.down", "experts", e_chip * f * D, E * m.intermediate * D,
                  matrices=[(D, m.intermediate, e_chip)], tp_sharded=etp > 1, expert=True, shard=etp)
    if not c.training:
        experts = {str(rank * e_chip + i): {"probability": q, "expected_reads": mbs * (1.0 - (1.0 - q) ** tok_mb)}
                   for i, q in enumerate(q_chip)}
        b.expert_banks[w13.name] = b.expert_banks[w2.name] = {"layer": ls.index, "ep_rank": rank, "experts": experts}
    per_exp = (w13.bytes + w2.bytes) / e_chip
    fetched = uniq_mb * mbs                             # expert slices fetched over the step
    sel13, sel2 = fetched * w13.bytes / e_chip, fetched * w2.bytes / e_chip
    # the selected experts' weights are fetched by data-dependent addressing: the gather holds that traffic and
    # the grouped GEMMs below declare the same banks as their weight operand (zero-byte accesses)
    streamed = choice("expert_weights") == "streamed" and not c.training
    if not streamed:
        b.gather("experts.select", fetched, per_exp, src=[(w13, sel13), (w2, sel2)], fusion=nm("experts"))
    # Streamed, each GEMM reads its own experts' weights as it runs, like any other weight; no kernel holds them all.
    weights = (lambda size: {"w_reads": size}) if streamed else (lambda size: {"w_operand": size})
    # Grouped GEMMs per microbatch: the expected assignments spread over the expected touched experts as integer
    # token counts (some experts get one row more), so m * n * k * count is the FLOP count and mappers see the
    # real per-expert row counts.
    if shapes is None:
        shapes = _expert_rows(assign / mbs, uniq_mb)
    b.moe_shapes[b.prefix] = {"assignments_per_microbatch": served / mbs, "unique_experts_per_microbatch": uniq_mb,
                              "microbatches": mbs, "gemms_per_microbatch": [list(t) for t in shapes],
                              **({"expert_tokens": counted} if counted != "mean" else {}), **({"busiest_rank": {**peak, "average": assign / mbs}} if peak else {})}
    suffixes = ("", ".rest") if counted == "mean" else ("", *(f".tokens_{rows}" for rows, _ in shapes[1:]))
    hmid = b.act("moe_up", served * n_up * f, transient=True)
    # each grouped GEMM reads the weights of its `cnt` experts (share of the gathered slices by GEMM count) and the
    # activations of its rows * cnt assignments (share of the permuted rows by row count)
    inst = sum(cnt for _, cnt in shapes) or 1
    n_rows = sum(rows * cnt for rows, cnt in shapes) or 1
    for suffix, (rows, cnt) in zip(suffixes, shapes):
        share, rshare = cnt / inst, rows * cnt / n_rows
        b.matmul(f"experts.gate_up{suffix}", rows, n_up * f, D, cnt * mbs, w=w13, **weights(sel13 * share),
                 component="experts", ins=[(perm, perm.bytes * rshare)], outs=[(hmid, hmid.bytes * rshare)],
                 fusion=nm("experts"), token_dim=False)
    act = b.act("moe_act", served * f, transient=True)
    vops = _vadd(_act(m.activation, served * f), _v(mul=served * f if m.gated else 0))
    if m.act_clamp:
        vops = _vadd(vops, _v(compare=_CLAMP_COMPARES * served * f))
    if m.act_softcap:
        vops = _vadd(vops, _tanh(2 * served * f), _v(mul=4 * served * f))
    biases = []
    if m.bias:                  # on the gate, the up and the down projection of each expert; those of the touched experts are read
        wb = b.weight("moe.expert_biases", "vector", e_chip * (n_up * f + D), E * (n_up * m.intermediate + D), is_matrix=False)
        vops = _vadd(vops, _v(add=served * (n_up * f + D)))
        biases = [(wb, wb.bytes * fetched / e_chip)]
    b.vector("experts.act", vops, shape=(served, f), ins=[(hmid, hmid.bytes), *biases], outs=[(act, act.bytes)], fusion=nm("experts"))
    eo = b.act("moe_expert_out", served * D)
    for suffix, (rows, cnt) in zip(suffixes, shapes):
        share, rshare = cnt / inst, rows * cnt / n_rows
        b.matmul(f"experts.down{suffix}", rows, D, f, cnt * mbs, w=w2, **weights(sel2 * share), component="experts",
                 ins=[(act, act.bytes * rshare)], outs=[(eo, eo.bytes * rshare)], fusion=nm("experts"), token_dim=False)
    b.collective("moe.ep_combine", "all_to_all", a2a, ep_deg, "ep")
    combined = b.act("moe_latent_out", tok * D) if m.expert_dim else out
    b.vector("moe_combine", _v(mul=assign * D, add=assign * D), shape=(assign, D), ins=[(eo, eo.bytes * (assign / served))],
             outs=[(combined, combined.bytes)], fusion=nm("moe_combine"))
    if m.expert_dim:
        # the combined latent is completed over tp before its (replicated) norm and up-projection, so the TP-sharded
        # shared expert reduces its own output
        if tp > 1:
            whole = etp == 1
            b.collective(f"moe.latent.tp_{'allgather' if whole else 'allreduce'}", "all_gather" if whole else "all_reduce",
                         combined.bytes, tp, "tp")
        if m.latent_norm:
            _norm(b, "latent_norm", tok, D, combined, combined, b.weight("moe.latent_norm", "vector", D, D, is_matrix=False))
        wlu = b.weight("moe.latent_up", "moe_latent", d * D, d * D, matrices=[(d, D, 1)])
        b.matmul("latent_up", tok, d, D, w=wlu, component="moe_latent", ins=[(combined, combined.bytes)],
                 outs=[(out, out.bytes)], fusion=nm("latent_up.gemm_epilogue"))
        _moe_shared(b, m, x, out, allreduce=True)
        return
    _moe_shared(b, m, x, out)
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


def _moe_shared(b: _Builder, m: MLPSpec, x: Tensor, out: Tensor, allreduce: bool = False) -> None:
    c, d, tok = b.c, b.cfg.hidden_size, b.c.tok
    nm = b.name
    if m.n_shared_experts:
        sh_out = b.act("moe_shared_out", tok * d)
        for s in range(m.n_shared_experts):
            _dense_mlp(b, MLPSpec("dense", m.shared_intermediate, gated=m.gated, activation=m.activation,
                                  act_clamp=m.act_clamp), x, sh_out,
                       key=f"moe.shared{s}" if m.n_shared_experts > 1 else "moe.shared", component="shared_expert",
                       allreduce=allreduce)
        if m.shared_gate:
            wsg = b.weight("moe.shared_gate", "shared_expert", d, d, matrices=[(1, d, 1)])
            sg = b.act("moe_shared_gate", tok, transient=True)
            b.matmul("shared_gate", tok, 1, d, w=wsg, component="shared_expert", ins=[(x, x.bytes)],
                     outs=[(sg, sg.bytes)], fusion=nm("shared_gate.gemm_epilogue"))
            b.vector("shared_gate_apply", shape=(tok, d), vops=_vadd(_sigmoid(tok), _v(mul=tok * d, add=tok * d)),
                     ins=[(sg, sg.bytes), (sh_out, sh_out.bytes)], rw=[(out, out.bytes, out.bytes)],
                     fusion=nm("shared_gate.gemm_epilogue"))
        else:
            b.vector("shared_add", _v(add=tok * d), shape=(tok, d), ins=[(sh_out, sh_out.bytes)],
                     rw=[(out, out.bytes, out.bytes)], vector_schedule="pointwise",
                     vector_accesses=(VectorAccess(0, "read", "mn"), VectorAccess(1, "read", "mn"),
                                      VectorAccess(1, "write", "mn")))


_SP_BLOCKS = ("attn", "gdn", "moe", "mlp")


def _sp_tokens(c) -> float:
    """Tokens this TP rank holds between blocks: all of them, or tokens / tp under sequence parallelism."""
    if not c.opt.sequence_parallel or c.tp <= 1:
        return c.tok
    if c.tok % c.tp:
        raise ValueError(f"build.sequence_parallel: tokens per step ({c.tok:g}) must be divisible by tp={c.tp}")
    return c.tok / c.tp


def _hc_pre(b: _Builder, key: str, hyper: Tensor, mixed: Tensor, with_inject: bool, layer: Optional[int]) -> None:
    """Gated residual: mix n streams into one block input (+ per-stream injection weights)."""
    c, cfg, d = b.c, b.cfg, b.cfg.hidden_size
    hc = cfg.hyper_connections
    assert hc is not None
    if isinstance(hc, ManifoldHyperConnectionSpec):
        from workloads.arch_blocks import mhc_pre

        return mhc_pre(b, key, hyper, mixed, layer)
    n, r, tok = hc.n_streams, hc.lowrank, _sp_tokens(c)
    w = n * d
    grp = b.name(f"{key}")
    wn = b.weight(f"{key}.hc_norm", "vector", w, w, is_matrix=False, layer=layer)
    normed = b.act("hc_normed", tok * w, transient=True)
    b.vector(f"{key}.hc_norm", _rms(tok * n, d), shape=(tok * n, d), ins=[(hyper, hyper.bytes * tok / c.tok), (wn, wn.bytes)], outs=[(normed, normed.bytes)],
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
    if isinstance(hc, ManifoldHyperConnectionSpec):
        from workloads.arch_blocks import mhc_post

        return mhc_post(b, key, hyper, block_out)
    n = hc.n_streams
    tok = _sp_tokens(c)
    b.vector(f"{key}.inject", _v(fma=tok * n * d), shape=(tok, n * d), ins=[(block_out, block_out.bytes)],
             rw=[(hyper, hyper.bytes * tok / c.tok, hyper.bytes * tok / c.tok)], fusion=b.name(f"{key}.inject"))


def _ple(b: _Builder, ls: LayerSpec, hyper: Tensor) -> None:
    ng = ls.ngram
    assert ng is not None
    c, tok, B = b.c, b.c.tok, b.c.B
    tp = c.tp
    grp = b.name("ple")
    if ng.n_rows > 1 << 31:
        raise ValueError("n-gram hash requires head moduli and table indices representable by signed INT32")
    token_ids = b.tensor("input_ids", "activation", _fb("int32") * tok, "int32",
                         shared=False, address_index=True)
    indices = b.tensor(f"{b.prefix}.ple_indices", "activation", _fb("int32") * tok * ng.rows_per_token,
                       "int32", shared=False, transient=not c.training, address_index=True)
    work, dependency, words = hash_work(b.cfg.vocab_size, ng.ngram_size, ng.heads_per_ngram)
    constants = b.tensor(f"L{ls.index}.ple_hash_operands", "weight", _fb("int32") * words, "int32")
    state = []
    if not c.training:
        ctx = b.tensor(f"L{ls.index}.ple_token_context", "recurrent_state",
                       _fb("int32") * B * ng.context_tokens, "int32", shared=False)
        state.append((ctx, ctx.bytes if c.phase == "decode" else 0.0, ctx.bytes))
    b.vector("ple.hash", shape=(tok, ng.rows_per_token), vops=_vscale(work, tok),
             cfmt="int32", dependency=dependency, ins=[(token_ids, token_ids.bytes), (constants, constants.bytes)],
             rw=state, outs=[(indices, indices.bytes)])
    rows_chip = math.ceil(ng.n_rows / tp)
    tbl = b.weight("ple.table", "ngram_table", rows_chip * ng.row_dim, ng.n_rows * ng.row_dim,
                   matrices=[(ng.n_rows, ng.row_dim, 1)], tp_sharded=tp > 1)
    rows = tok * ng.rows_per_token / tp        # vocab-parallel: each chip fetches the rows it owns
    emb = b.act("ple_embed", tok * ng.embed_dim)
    b.gather_rows_into("ple.gather", rows, ng.row_dim, tbl, emb, "ple_embed_rows", indices=indices)
    b.collective("ple.tp_allreduce", "all_reduce", emb.bytes, tp, "tp", operand=emb)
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
    if not ng.conv_kernel:
        # Engram: stream and key norms (their learned scales are one product), a dot product per stream, sigmoid of its
        # signed square root, and the gated value added to every stream
        b.vector("ple.gate", _vadd(_v(mul=6 * wide, reduce=3 * wide, rsqrt=3 * tok * n, compare=tok * n), _sigmoid(tok * n),
                                   _v(fma=wide)), shape=(tok * n, ng.value_out),
                 ins=[(key, key.bytes), (val, val.bytes), (wvec, wvec.bytes)], rw=[(hyper, hyper.bytes, hyper.bytes)],
                 fusion=grp)
        return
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
    if b.cfg.attn_residual is not None and b.cfg.attn_residual.norm_weights:
        # Kimi K3: one learned query scores every state of every token, so the scores are one GEMM over all rows and the
        # mix is an elementwise weighted sum. The same operations as the batched per-token form below.
        b.matmul(f"{key}.scores", tok * n_src, n_queries, d, w=query, ins=[(normed, normed.bytes)],
                 outs=[(sc, sc.bytes)], fusion=grp, token_dim=False, cfmt=normed.fmt)
        b.vector(f"{key}.softmax", _softmax(tok * n_queries, n_src), shape=(tok * n_queries, n_src), ins=[(sc, sc.bytes)],
                 outs=[(sc, sc.bytes)], fusion=grp)
        b.vector(f"{key}.mix", _v(fma=tok * n_queries * n_src * d), shape=(tok * n_src, d),
                 ins=[(sc, sc.bytes), (normed, normed.bytes)], outs=[(o, o.bytes) for o in outs], fusion=grp)
        return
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
    bs = 0                     # finished block states; with norm_weights (Kimi K3) layer 0 also reads through a query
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
        entry = {"attn": (bs + 1) if li > 0 or ar.norm_weights else 0, "mlp": bs + (1 if boundary else 0) + 1, "msg": 0}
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
                 dependency=widen + cap, cfmt="fp32", ins=[scores], outs=[(capped, capped.bytes)],
                 implementation={"exp": {"expm1": 1.0}},
                 conversions=((local.fmt, "fp32", points, False),) if widen else ())
        scores, widen = (capped, capped.bytes), ()
    b.vector("sample.max", _vadd(_steps(widen, points), _v(compare=points)),
             shape=(rows, vocab), dependency=widen + reduction,
             cfmt="fp32", ins=[scores], outs=[(maxima, maxima.bytes)],
             conversions=((local.fmt, "fp32", points, False),) if widen else ())

    # Every stored row has complete sibling pairs. A missing right child has zero
    # mass, including for a one-token vocabulary. Keep all levels for the descent.
    width = vocab
    leaves = b.act("sample_mass.0", rows * (width + width % 2), fmt="fp32", scratch=True)
    weight_steps = widen + ("add", "exp")
    b.vector("sample.weights", _steps(weight_steps, points), shape=(rows, width), dependency=weight_steps,
             cfmt="fp32", ins=[scores, (maxima, maxima.bytes)], outs=[(leaves, leaves.bytes)],
             conversions=((local.fmt, "fp32", points, False),) if widen else ())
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
                     rw=[(children, children.bytes, children.bytes)],
                     implementation={"compare": {"compare": 2 / pair_predicates, "predicate": 1 / pair_predicates,
                                                  "select": 2 / pair_predicates}})
        else:
            # Write a one-hot int32 mask for valid leaves. Left wins iff the
            # parent is active and the right child did not win.
            ops = _vadd(ops, _v(compare=pair_predicates * pairs))
            b.vector("sample.select", ops, shape=(rows, pairs // rows), cfmt="fp32", dependency=branch + ("compare",),
                     ins=[*inputs, (children, children.bytes)], outs=[(selected, selected.bytes)],
                     implementation={"compare": {"compare": 2 / pair_predicates, "predicate": 1 / pair_predicates,
                                                  "select": 2 / pair_predicates}})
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


def _residual_query_rows(cfg: ModelConfig) -> int:
    """Learned vectors per block-residual query: the query, and its norm scale where the model has one (Kimi K3)."""
    return 2 if cfg.attn_residual is not None and cfg.attn_residual.norm_weights else 1


def _ffn_sublayer(b: _Builder, ls: LayerSpec, x: Tensor, mo: Tensor, hyper: Tensor, block_states: Optional[Tensor],
                  pl: Optional[Dict[str, int]], p: int, saved_residuals: bool, residual_add) -> Tensor:
    """MLP or MoE sublayer of one layer application, from its input mix to its residual add; returns the residual."""
    c, cfg, d, li, tok = b.c, b.cfg, b.cfg.hidden_size, ls.index, b.c.tok
    m, res_rows = ls.mlp, _residual_query_rows(cfg)
    assert m is not None
    b.serving_region = "ffn"
    if cfg.hyper_connections is not None and ls.hyper_connection:
        _hc_pre(b, "mlp_hc", hyper, x, True, li)
    elif cfg.attn_residual is not None and pl is not None:
        q = b.weight("attn_res.mlp_query", "vector", d * res_rows, d * res_rows, is_matrix=False, vec_fmt=cfg.attn_residual.query_fmt)
        _block_attn_res(b, "attn_res_mlp", 1, pl["mlp"], block_states, [x], q)  # type: ignore[arg-type]
        if p > 0 and pl["msg"]:
            _message_gate(b, "loop.mlp_gate", x, b.act("loop_messages", tok * cfg.loop.n_message_gates * d))  # type: ignore[union-attr]
    n_norms_mlp = 1 if ls.n_hidden_norms and ls.input_norms else 0
    if not ls.input_norms and not saved_residuals:
        x = hyper
    if saved_residuals:
        x = b.act("mlp_in", tok * d) if n_norms_mlp else hyper
        mo = b.act("mlp_out", tok * d)
    if n_norms_mlp:
        wn = b.weight("post_attn_norm", "vector", d, d, is_matrix=False)
        src = hyper if (cfg.attn_residual is None and cfg.hyper_connections is None) else x
        _norm(b, "post_attn_norm", tok, d, src, x, wn)
    if m.kind == "moe":
        _moe(b, ls, m, x, mo)
    else:
        _dense_mlp(b, m, x, mo)
    if ls.residual_convs:
        _residual_conv(b, "post_mlp_conv", ls, mo)
    if ls.branch_norms:         # Gemma 4: norms on the experts' input and on both branches' outputs
        wb = b.weight("branch_norms", "vector", ls.branch_norms * d, ls.branch_norms * d, is_matrix=False)
        b.vector("branch_norms", _rms(ls.branch_norms * tok, d), shape=(ls.branch_norms * tok, d),
                 ins=[(mo, mo.bytes), (wb, wb.bytes)], outs=[(mo, mo.bytes)], fusion=b.name("branch_norms.norm"))
    if ls.post_norms:
        _norm(b, "mlp_out_norm", tok, d, mo, mo, b.weight("mlp_out_norm", "vector", d, d, is_matrix=False))
    if cfg.hyper_connections is not None and ls.hyper_connection:
        _hc_post(b, "mlp_hc", hyper, mo)
    else:
        hyper = residual_add("mlp_residual_add", hyper, mo)
    if ls.scale_params:
        ws = b.weight("layer_scale", "vector", ls.scale_params, ls.scale_params, is_matrix=False)
        b.vector("layer_scale", _v(mul=tok * d), shape=(tok, d), ins=[(ws, ws.bytes)], rw=[(hyper, hyper.bytes, hyper.bytes)],
                 fusion=b.name("layer_scale"))
    if block_states is not None and ls.index % cfg.attn_residual.block_size == 0:  # type: ignore[union-attr]
        b.vector("block_state_push", {}, shape=(tok, d), ins=[(hyper, tok * d * _fb(c.act))],
                 outs=[(block_states, tok * d * _fb(c.act))])
    return hyper


def _forward(b: _Builder, schedule: Sequence[Tuple[int, int]], first: bool, last: bool, logits_tokens: int,
             plan: Optional[List[Dict[str, int]]], sched_offset: int, *, materialize_pipeline=False) -> None:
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

    res_rows = _residual_query_rows(cfg)

    hyper, block_states = stream_tensors()
    saved_residuals = c.dense_training_accounting and cfg.hyper_connections is None and cfg.attn_residual is None

    def residual_add(key: str, value: Tensor, update: Tensor) -> Tensor:
        if not saved_residuals:
            b.vector(key, _v(add=tok * d), shape=(tok, d), ins=[(update, update.bytes)],
                     rw=[(value, value.bytes, value.bytes)], fusion=b.name(key),
                     vector_schedule="pointwise", vector_accesses=(
                         VectorAccess(0, "read", "mn"), VectorAccess(1, "read", "mn"), VectorAccess(1, "write", "mn"),
                     ))
            return value
        out = b.act(key, tok * d)
        op = b.vector(key, _v(add=tok * d), shape=(tok, d), ins=[(value, value.bytes), (update, update.bytes)],
                      outs=[(out, out.bytes)], fusion=b.name(key),
                      vector_schedule="pointwise", vector_accesses=(
                          VectorAccess(0, "read", "mn"), VectorAccess(1, "read", "mn"), VectorAccess(2, "write", "mn"),
                      ))
        b.linear_vectors.add(op.name)
        b.residual_adds.add(op.name)
        return out

    if materialize_pipeline and not first:
        b.stage_input = hyper
        b._emit(name="pp.receive", kind="vector", flops=float(), compute_fmt=hyper.fmt,
                accesses=(Access(hyper, write_bytes=hyper.bytes),))
    if first:
        b.prefix, b.layer = "", None
        b.serving_region, b.serving_application = "embedding", None
        v_chip = math.ceil(cfg.vocab_size / tp)
        emb = b.weight("embed_tokens", "embed_tokens", v_chip * d, cfg.vocab_size * d,
                       matrices=[(cfg.vocab_size, d, 1)], tp_sharded=tp > 1, layer=None)
        rows = tok / tp if tp > 1 else tok
        token_fmt = "int32" if any(layer.ngram is not None for layer in cfg.layers) else "int64"
        token_ids = (b.tensor("input_ids", "activation", tok * _fb(token_fmt), token_fmt,
                              shared=False, address_index=True)
                     if token_fmt == "int32" or c.dense_training_accounting else None)
        b.gather_rows_into("embed", rows, d, emb, hyper, "embed_rows", indices=token_ids)
        b.collective("embed.tp_allreduce", "all_reduce", tok * d * _fb(c.act), tp, "tp", operand=hyper)
        if cfg.embedding_norm:
            wn = b.weight("embed_norm", "vector", d, d, is_matrix=False, layer=None) if cfg.embedding_norm_weights else None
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
        if c.training and not saved_residuals:
            previous = hyper
            hyper, block_states = stream_tensors()
            if materialize_pipeline:
                b.vector("residual_save", {}, shape=(tok, n_streams * d),
                         ins=[(previous, previous.bytes)], outs=[(hyper, hyper.bytes)])
        if ls.ngram is not None:
            _ple(b, ls, hyper)

        if a is None:       # a feed-forward-only block (Nemotron-H)
            hyper = _ffn_sublayer(b, ls, x, mo, hyper, block_states, pl, p, saved_residuals, residual_add)
            continue
        # ---- attention input
        if cfg.hyper_connections is not None and ls.hyper_connection:
            _hc_pre(b, "attn_hc", hyper, x, True, li)
        elif cfg.attn_residual is not None and pl is not None:
            if pl["attn"]:
                nq = len(_QKV) if isinstance(a, AttentionSpec) and a.separate_qkv_inputs else 1
                q = b.weight("attn_res.attn_query", "vector", nq * d * res_rows, nq * d * res_rows, is_matrix=False,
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
        elif ls.n_hidden_norms and ls.input_norms:
            wn = b.weight("input_norm", "vector", d, d, is_matrix=False)
            src = hyper if (cfg.attn_residual is None and cfg.hyper_connections is None) else x
            if gated_qkv:   # the message-gated q, k and v inputs are normed separately (three tensors)
                ins = [(t, t.bytes) for t in (x, xk, xv)] + [(wn, wn.bytes * c.mb)]
                b.vector("input_norm", _rms(tok * len(_QKV), d), shape=(tok * len(_QKV), d), ins=ins,
                         outs=[(t, t.bytes) for t in (x, xk, xv)], fusion=b.name("input_norm.norm"))
            else:
                _norm(b, "input_norm", tok, d, src, x, wn)
        elif saved_residuals or not ls.input_norms:
            x = xk = xv = hyper

        # ---- mixer
        def mix(a, mo: Tensor) -> None:
            if isinstance(a, LinearAttentionSpec):
                _gated_deltanet(b, ls, a, x, mo)
            elif isinstance(a, AttentionSpec):
                _attention(b, ls, a, x, xk, xv, mo, p)
            else:
                from workloads import arch_blocks, open_mixer

                lower = {LatentAttentionSpec: arch_blocks.latent_attention, Mamba2Spec: arch_blocks.mamba2,
                         CompressedAttentionSpec: arch_blocks.compressed_attention, open_mixer.OpenMixerSpec: open_mixer.lower}[type(a)]
                lower(b, ls, a, x, mo)

        mix(a, mo)
        if ls.beside is not None:       # Falcon-H1: both mixers read the one normed input
            second = b.act("block_out_beside", tok * d)
            mix(ls.beside, second)
            b.vector("beside_residual_add", _v(add=tok * d), shape=(tok, d), ins=[(second, second.bytes)], rw=[(mo, mo.bytes, mo.bytes)], fusion=b.name("beside_residual_add"),
                     vector_schedule="pointwise", vector_accesses=(VectorAccess(0, "read", "mn"), VectorAccess(1, "read", "mn"), VectorAccess(1, "write", "mn")))
        if ls.residual_convs:
            _residual_conv(b, "post_attn_conv", ls, mo)
        if ls.post_norms:
            _norm(b, "attn_out_norm", tok, d, mo, mo, b.weight("attn_out_norm", "vector", d, d, is_matrix=False))
        if cfg.hyper_connections is not None and ls.hyper_connection:
            _hc_post(b, "attn_hc", hyper, mo)
        else:
            hyper = residual_add("attn_residual_add", hyper, mo)
        if ls.mlp is not None:
            hyper = _ffn_sublayer(b, ls, x, mo, hyper, block_states, pl, p, saved_residuals, residual_add)

    # ---- head
    b.prefix, b.layer = "", None
    b.serving_region, b.serving_application = "head", None
    if last and not logits_tokens:
        resident = []
        if cfg.final_norm:
            resident.append(b.weight("final_norm", "vector", d, d, is_matrix=False, layer=None))
        if not cfg.tie_word_embeddings:
            v_rows = math.ceil(v_out / tp)
            resident.append(b.weight("lm_head", "lm_head", v_rows * d, v_out * d,
                                     matrices=[(v_out, d, 1)], tp_sharded=tp > 1, layer=None,
                                     stored_numel_full=cfg.vocab_size * d))
        b.ops[-1] = replace(b.ops[-1], accesses=(*b.ops[-1].accesses, *(Access(t) for t in resident)))
        return
    if last:
        xf = b.act("final_hidden", tok * d)
        if cfg.hyper_connections is not None:
            _hc_pre(b, "final_hc", hyper, xf, False, None)
        elif cfg.attn_residual is not None and plan is not None:
            q = b.weight("attn_res.output_query", "vector", d * res_rows, d * res_rows, is_matrix=False, vec_fmt=cfg.attn_residual.query_fmt,
                         layer=None)
            _block_attn_res(b, "attn_res_final", 1, plan[-1]["final"], block_states, [xf], q)  # type: ignore[arg-type]
        if cfg.final_norm:
            wn = b.weight("final_norm", "vector", d, d, is_matrix=False, layer=None)
            src = hyper if (cfg.attn_residual is None and cfg.hyper_connections is None) else xf
            _norm(b, "final_norm", tok, d, src, xf, wn)
        elif saved_residuals:
            xf = hyper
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
        logits = b.act("logits", lt * v_rows, fmt=c.opt.score_fmt, transient=(c.training and c.layer_pipeline) or (not c.training and single_epilogue),
                       scratch=not c.training and not single_epilogue)
        b.matmul("lm_head", lt, v_rows, d, w=head, w_reads=head_reads, component="lm_head",
                 ins=[(xf, xf.bytes * lt / max(tok, 1))], outs=[(logits, logits.bytes)], fusion="lm_head.gemm_epilogue")
        cap = _vadd(_tanh(lt * v_rows), _v(mul=2 * lt * v_rows)) if cfg.logit_softcap else {}
        if c.dense_training_accounting and tp == 1:
            targets = b.tensor("labels", "activation", lt * _INT64_BYTES, "int64", shared=False, address_index=True)
            logsumexp = b.act("logsumexp", lt, fmt=c.opt.score_fmt)
            loss = b.act("mean_loss", 1, fmt=c.opt.score_fmt)
            # The row maximum gives a shifted exponential sum of at least one.
            # Keep the legacy transcendental class and specify the exact work for routed instruction banks.
            terms = _v(compare=lt * (v_rows - 1), add=lt * (v_rows + 2), exp=lt * (v_rows + 1),
                       reduce=lt * v_rows - 1, mul=1)
            work = _vadd(cap, terms)
            logs = lt / work["exp"]
            b.vector("cross_entropy", shape=(lt, v_rows), vops=work,
                     ins=[(logits, logits.bytes), (targets, targets.bytes)],
                     outs=[(logsumexp, logsumexp.bytes), (loss, loss.bytes)],
                     fusion="lm_head.gemm_epilogue",
                     implementation={"exp": {"exp": 1 - logs, "log_positive_sum": logs}})
        elif c.training:
            b.vector("cross_entropy", shape=(lt, v_rows), vops=_vadd(cap, _softmax(lt, v_rows), _v(add=lt, exp=lt)),
                     ins=[(logits, logits.bytes)], fusion="lm_head.gemm_epilogue")
            b.collective("ce.tp_allreduce", "all_reduce", _VOCAB_PARALLEL_CE_VALUES * lt * _fb(c.opt.score_fmt), tp, "tp")
        elif single_epilogue:
            b.sampling = {"implementation": "row epilogue", "policy": "categorical", "rows_per_rank": lt}
            b.vector("sample", shape=(lt, v_rows), vops=_vadd(cap, _softmax(lt, v_rows), _v(compare=lt * v_rows)),
                     ins=[(logits, logits.bytes)], fusion="lm_head.gemm_epilogue", projection_epilogue="row_sample")
        elif c.opt.sampling_implementation == "gumbel_max":
            from workloads.sampling import gumbel_max_logits

            gumbel_max_logits(b, logits, lt, v_out)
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
        if materialize_pipeline:
            b.stage_output = hyper
            b._emit(name="pp.send.read", kind="vector", flops=float(), compute_fmt=hyper.fmt,
                    accesses=(Access(hyper, read_bytes=hyper.bytes),))
        b.collective("pp.send", "p2p", tok * width * d * _fb(c.act), 2, "pp")
        later = cfg.schedule[sched_offset + len(schedule):]
        if c.opt.pipeline_token_ids and any(cfg.layers[li].ngram is not None for li, _ in later):
            # token IDs for an n-gram layer in a later stage (BuildOptions.pipeline_token_ids)
            b.collective("pp.send_ids", "p2p", tok * _fb("int32"), 2, "pp")


# ---- backward ------------------------------------------------------------------------


def _strip_prefix(name: str) -> str:
    parts = name.split(".")
    i = 0
    if parts and parts[0].startswith("L") and parts[0][1:].isdigit():
        i = 1
        if len(parts) > 1 and parts[1].startswith("p") and parts[1][1:].isdigit():
            i = 2
    return ".".join(parts[i:])


def _attention_replays(b: _Builder, fwd: List[Op]) -> Tuple[Dict[str, Tuple[Op, ...]], set]:
    """Forward operations an attention layer's backward runs again first, keyed by the layer's last forward operation.

    The scores and probabilities are not saved, so the backward kernel rebuilds them before it uses them. The dense
    schedule names its own replays (``attention_replay``); every other attention layer replays the operations of its
    kernel that write a transient. Also returns the names replayed here, which must not be replayed a second time."""
    groups: Dict[str, List[Op]] = {}
    for op in fwd:
        if op.fusion_kind == "attention":
            groups.setdefault(op.fusion_group, []).append(op)
    replays, replayed = {}, set()
    for members in groups.values():
        if members[-1].name in b.attention_replay or not any(op.name in b.recompute for op in members):
            continue
        again = tuple(op for op in members[:-1] if op.kind in ("matmul", "vector")
                      and any(a.write_bytes and a.tensor.transient for a in op.accesses))
        replays[members[-1].name] = again
        replayed.update(op.name for op in again)
    return replays, replayed


def _sum_after_kernel(ops: List[Op]) -> List[Op]:
    """Move each gradient sum that splits a fused kernel to after that kernel.

    A tensor two operations read gets two gradients, and their sum is an operation of its own (``.accumulate.``). When one
    of them comes from the middle of a fused kernel, the kernel returns it whole and the sum runs next, as autograd adds the
    gradients of a finished node. Left in place, the rest of the kernel would wait for a sum that waits for the kernel."""
    last = {op.fusion_group: i for i, op in enumerate(ops) if op.fusion_group}
    out: List[Op] = []
    held: Dict[str, List[Op]] = {}
    current = None                                  # the fused kernel the previous operations opened
    for i, op in enumerate(ops):
        if op.fusion_group:
            current = op.fusion_group
        elif current and i < last[current] and ".accumulate." in op.name:
            total = {a.tensor.name for a in op.accesses if a.write_bytes}
            if any(a.read_bytes and a.tensor.name in total for rest in ops[i + 1:last[current] + 1] for a in rest.accesses):
                op = replace(op, fusion_group=current)          # the kernel itself reads the sum: part of the kernel
            else:
                held.setdefault(current, []).append(op)
                continue
        out.append(op)
        if op.fusion_group and i == last[op.fusion_group]:
            out.extend(held.pop(op.fusion_group, ()))
    return out


def _fuse_backward_attention(fwd: List[Op], out: List[Op]) -> List[Op]:
    """The backward of a fused attention kernel is one kernel too: FlashAttention's backward recomputes the scores tile
    by tile from q, k and the saved log-sum-exp. Its own kind, because a kernel library can fuse one and not the other."""
    attention = {f"{op.fusion_group}.bwd" for op in fwd if op.fusion_kind == "attention"}
    out = _sum_after_kernel(out)
    return [replace(op, fusion_kind="attention_bwd") if op.fusion_group in attention else op for op in out]


def _pipeline_backward(b: _Builder, fwd: List[Op]) -> List[Op]:
    """Keep the scheduled pipeline’s existing per-wave gradient and buffer model."""
    c = b.c
    gfmt = c.optimizer_fmt or ""
    out: List[Op] = []
    grad_t: Dict[str, Tensor] = {}

    def gtensor(t: Tensor) -> Tensor:
        """Gradient of an activation: a reused buffer of the same size."""
        key = f"gbuf.{t.name if t.name.rpartition('.')[-1] == 'residual' else _strip_prefix(t.name)}"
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
    if b.stage_output is not None:
        grad = gtensor(b.stage_output)
        out.append(Op("pp.gradient.receive", "vector", "train_bwd", 0.0, grad.fmt,
                      accesses=(Access(grad, write_bytes=grad.bytes),)))
    replays, replayed = _attention_replays(b, fwd)
    for op in reversed(fwd):
        if op.name in {"pp.send", "pp.send.read", "pp.receive"}:
            continue
        base = dict(phase="train_bwd", layer=op.layer, compute_fmt=op.compute_fmt)
        grp = f"{op.fusion_group}.bwd" if op.fusion_group else None
        reads = [a for a in op.accesses if a.read_bytes > 0]
        writes = [a for a in op.accesses if a.write_bytes > 0]
        for replay in replays.get(op.name, ()):
            out.append(replace(replay, name=f"{replay.name}.recompute", phase="train_bwd", fusion_group=grp,
                               fusion_kind=None))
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
                if op.name in b.recompute and op.name not in replayed:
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
                if op.name in b.second_gradients:
                    m2, n2, k2, flops = b.second_gradients[op.name]
                    out.append(Op(name=f"{op.name}.bwd_d1", kind="matmul", flops=flops, m=m2, n=n2, k=k2, count=op.count,
                                  accesses=tuple(Access(t, read_bytes=rb) for t, rb in dY), fusion_group=grp, **base))
        elif op.kind == "vector":
            acc = [Access(gtensor(a.tensor), read_bytes=a.write_bytes) for a in writes if a.tensor.cls == "activation"]
            acc += [Access(a.tensor, read_bytes=a.read_bytes) for a in reads if a.tensor.cls == "activation"]
            acc += [Access(gtensor(a.tensor), write_bytes=a.read_bytes) for a in reads if a.tensor.cls == "activation"]
            for a in reads:   # 1-D parameters read by the op get gradients
                if a.tensor.cls == "weight" and a.tensor.name in b.w and not b.w[a.tensor.name].is_matrix:
                    g = wgrad(a.tensor)
                    acc.append(Access(g, read_bytes=g.bytes * (mb - 1), write_bytes=g.bytes * mb))
            vops = _vscale(op.vector_ops, _BWD_VECTOR_FACTOR)
            conversions = ()
            if op.vector_conversions and "convert" in vops:
                if len(vops) > 1:
                    # The arithmetic reads and writes the derivative's own storage formats.
                    # Vector lowering prices the casts at those boundaries.
                    del vops["convert"]
                else:
                    conversions = tuple((target, source, amount, scale)
                                        for source, target, amount, scale in op.vector_conversions)
                    vops["convert"] = sum(amount for _, _, amount, _ in conversions)
            out.append(Op(name=f"{op.name}.bwd", kind="vector", flops=_vflops(vops), vector_ops=vops,
                          vector_conversions=conversions, accesses=tuple(acc), fusion_group=grp,
                          m=op.m, n=op.n, count=op.count, **base))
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
    if b.stage_input is not None:
        grad = gtensor(b.stage_input)
        out.append(Op("pp.gradient.send.read", "vector", "train_bwd", 0.0, grad.fmt,
                      accesses=(Access(grad, read_bytes=grad.bytes),)))
        name = "pp.gradient.send"
        out.append(Op(name, "collective", "train_bwd", 0.0, grad.fmt, collective="p2p",
                      collective_bytes=grad.bytes))
        b.collectives[name] = {"axis": "pp", "group_size": len(("send", "receive")), "payload_bytes": grad.bytes}
    return _fuse_backward_attention(fwd, out)


def _backward(b: _Builder, fwd: List[Op]) -> List[Op]:
    c = b.c
    gfmt = c.optimizer_fmt or ""
    out: List[Op] = []
    grad_t: Dict[str, Tensor] = {}
    written_weights: set[str] = set()
    written_activations: set[str] = set()

    shared_gradient: Dict[str, str] = {}      # an add's inputs -> the value whose gradient they share
    running_sum: Dict[str, Tensor] = {}       # that gradient -> the add's first input, which later consumers add to
    consumers: Dict[str, int] = {}
    for op in fwd:
        # an operation that rewrites its input in place (a bias) is a step of producing it, not a consumer
        rewritten = {a.tensor.name for a in op.accesses if a.write_bytes > 0}
        for name in {a.tensor.name for a in op.accesses if a.read_bytes > 0} - rewritten:
            consumers[name] = consumers.get(name, 0) + 1

    def gtensor(t: Tensor) -> Tensor:
        """Gradient of an activation. Distinct live forward values have distinct gradients, except an add's inputs."""
        return b.tensor(f"grad.{shared_gradient.get(t.name, t.name)}", "activation", t.bytes, t.fmt, shared=False,
                        transient=t.transient)

    def wgrad(t: Tensor) -> Tensor:
        if t.name in grad_t:
            return grad_t[t.name]
        info = b.w.get(t.name)
        numel = info.numel if info is not None else t.bytes / _fb(t.fmt)
        g = b.tensor(f"{t.name}.grad", "gradient", numel * _fb(gfmt), gfmt)
        grad_t[t.name] = g
        return g

    def contribute_gradient(op: Op) -> None:
        # Multiple consumer edges contribute to one activation gradient. If one was already
        # produced, write this contribution separately and add it to the existing result.
        accesses = []
        adds = []
        for a in op.accesses:
            t = a.tensor
            if a.write_bytes and t.name.startswith("grad."):
                if t.name in written_activations:
                    partial = b.tensor(f"partial.{op.name}.{t.name}", "activation", t.bytes, t.fmt, shared=False)
                    accesses.append(Access(partial, write_bytes=a.write_bytes))
                    count = a.write_bytes / _fb(t.fmt)
                    total = (Access(t, a.write_bytes, a.write_bytes),)
                    if t.name in running_sum:
                        # The gradient also belongs to the add's other input, so the sum is a new tensor.
                        value = running_sum.pop(t.name)
                        del shared_gradient[value.name]
                        new = gtensor(value)
                        written_activations.add(new.name)
                        total = (Access(t, read_bytes=a.write_bytes), Access(new, write_bytes=a.write_bytes))
                        t = new
                    adds.append(Op(f"{op.name}.accumulate.{t.name}", "vector", "train_bwd", count, t.fmt,
                                   (Access(partial, read_bytes=a.write_bytes), *total),
                                   m=1, n=_dim(count), vector_ops=_v(add=count), layer=op.layer))
                    continue
                written_activations.add(t.name)
            accesses.append(a)
        out.append(replace(op, accesses=tuple(accesses)) if adds else op)
        out.extend(adds)

    mb = c.mb
    replays, replayed = _attention_replays(b, fwd)
    for op in reversed(fwd):
        if op.name.endswith(".ple.hash"):
            continue
        base = dict(phase="train_bwd", layer=op.layer, compute_fmt=op.compute_fmt)
        grp = f"{op.fusion_group}.bwd" if op.fusion_group else None
        reads = [a for a in op.accesses if a.read_bytes > 0]
        writes = [a for a in op.accesses if a.write_bytes > 0]
        for replay in b.attention_replay.get(op.name, replays.get(op.name, ())):
            out.append(replace(replay, name=f"{replay.name}.recompute", phase="train_bwd", fusion_group=grp,
                               fusion_kind=None))
        for a in writes:
            written_activations.discard(f"grad.{a.tensor.name}")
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
                acc_rw = gw_step if gw.name in written_weights else gw_step * (mb - 1) / mb
                written_weights.add(gw.name)
                dX = [(gtensor(a.tensor), a.read_bytes) for a in aacc]
                contribute_gradient(Op(name=f"{op.name}.bwd_dx", kind="matmul", flops=op.flops,
                                       m=op.m, n=op.k, k=op.n, count=op.count,
                                       accesses=tuple([Access(t, read_bytes=rb) for t, rb in dY] +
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
                if op.name in b.recompute and op.name not in replayed:
                    out.append(Op(name=f"{op.name}.recompute", kind="matmul", flops=op.flops, m=op.m, n=op.n,
                                  k=op.k, count=op.count, accesses=op.accesses, fusion_group=grp, **base))
                for i, a in enumerate(aacc[:2] or [None]):  # type: ignore[list-item]
                    acc = [Access(t, read_bytes=rb) for t, rb in dY]
                    acc += [Access(x.tensor, read_bytes=x.read_bytes) for x in aacc if x is not a]
                    if a is not None:
                        acc.append(Access(gtensor(a.tensor), write_bytes=a.read_bytes))
                    contribute_gradient(Op(name=f"{op.name}.bwd_d{i}", kind="matmul", flops=op.flops,
                                           m=op.m if i == 0 else op.k, n=op.k if i == 0 else op.n,
                                           k=op.n if i == 0 else op.m, count=op.count, accesses=tuple(acc),
                                           fusion_group=grp, **base))
                if op.name in b.second_gradients:
                    m2, n2, k2, flops = b.second_gradients[op.name]
                    out.append(Op(name=f"{op.name}.bwd_d1", kind="matmul", flops=flops, m=m2, n=n2, k=k2, count=op.count,
                                  accesses=tuple(Access(t, read_bytes=rb) for t, rb in dY), fusion_group=grp, **base))
        elif op.kind == "vector":
            if op.name in b.projection_biases:
                bias, signal = reads
                g = wgrad(bias.tensor)
                # Bias broadcasts over token rows. Its input gradient aliases the unchanged output gradient.
                read = g.bytes * (mb if g.name in written_weights else mb - 1)
                written_weights.add(g.name)
                written_activations.add(gtensor(signal.tensor).name)
                work = (op.m - 1) * op.n
                out.append(Op(name=f"{op.name}.bwd", kind="vector", flops=work, vector_ops=_v(reduce=work),
                              accesses=(Access(gtensor(signal.tensor), read_bytes=signal.read_bytes),
                                        Access(g, read, g.bytes * mb)), m=op.m, n=op.n, **base))
                continue
            if op.name in b.attention_gradients:
                probs, elements, rows = b.attention_gradients[op.name]
                scores = reads[0].tensor
                # dS = scale * P * (dP - sum(P * dP)). Each row reduction has width-1 additions.
                vops = _v(mul=3 * elements, add=elements, reduce=elements - rows)
                acc = (Access(probs, read_bytes=probs.bytes), Access(gtensor(probs), read_bytes=probs.bytes),
                       Access(gtensor(scores), write_bytes=scores.bytes))
                contribute_gradient(Op(name=f"{op.name}.bwd", kind="vector", flops=_vflops(vops), vector_ops=vops,
                                       accesses=acc, fusion_group=grp, m=op.m, n=op.n, count=op.count, **base))
                continue
            if op.name == "cross_entropy" and c.tp == 1 and not b.cfg.logit_softcap:
                logits = reads[0].tensor
                elements = logits.bytes / _fb(logits.fmt)
                # Each token derivative uses the reciprocal of the system-wide token count.
                # Summing the gradients over microbatches and ranks gives the global mean.
                vops = _v(add=elements + op.m, exp=elements, mul=elements)
                acc = tuple(reads + [Access(writes[0].tensor, read_bytes=writes[0].write_bytes)]
                            + [Access(gtensor(logits), write_bytes=logits.bytes)])
                contribute_gradient(Op(name=f"{op.name}.bwd", kind="vector", flops=_vflops(vops), vector_ops=vops,
                                       accesses=acc, fusion_group=grp, m=op.m, n=op.n, count=op.count, **base))
                continue
            if op.name in b.rms_backward:
                inverse = b.rms_backward[op.name]
                x, gamma = reads
                y = writes[0].tensor
                gs = wgrad(gamma.tensor)
                grad_read = gs.bytes * (mb if gs.name in written_weights else mb - 1)
                written_weights.add(gs.name)
                elements = op.m * op.n
                # q = dy * gamma; dx = r*q - x*(r^3/width)*sum(q*x); dgamma = sum(dy*x*r).
                norms = _v(mul=5 * elements + 4 * op.m, fma=elements,
                           reduce=2 * elements - op.m - op.n)
                acc = (x, gamma, Access(inverse, read_bytes=inverse.bytes), Access(gtensor(y), read_bytes=y.bytes),
                       Access(gtensor(x.tensor), write_bytes=x.read_bytes), Access(gs, grad_read, gs.bytes * mb))
                contribute_gradient(Op(name=f"{op.name}.bwd", kind="vector", flops=_vflops(norms), vector_ops=norms,
                                       accesses=acc, fusion_group=grp, m=op.m, n=op.n, count=op.count, **base))
                continue
            acc = [Access(gtensor(a.tensor), read_bytes=a.write_bytes) for a in writes if a.tensor.cls == "activation"]
            linear = op.name in b.linear_vectors
            if (op.name in b.residual_adds and len(writes) == 1 and len(reads) == 2
                    and consumers[reads[1].tensor.name] == 1
                    and all(a.tensor.bytes == writes[0].tensor.bytes and a.tensor.fmt == writes[0].tensor.fmt for a in reads)):
                # d(x + y) hands the same gradient to x and to y: autograd passes the tensor on and runs no kernel.
                gradient = gtensor(writes[0].tensor)
                for a in reads:
                    shared_gradient[a.tensor.name] = gradient.name.removeprefix("grad.")
                running_sum[gradient.name] = reads[0].tensor
                written_activations.add(gradient.name)
                continue
            factors = b.rotary_factors.get(op.name)
            if not linear:
                acc += [Access(a.tensor, read_bytes=a.read_bytes) for a in reads if a.tensor.cls == "activation"]
            if factors is not None:
                acc.append(Access(factors, read_bytes=factors.bytes))
            acc += [Access(gtensor(a.tensor), write_bytes=a.read_bytes) for a in reads
                    if a.tensor.cls == "activation" and a.tensor.fmt != "int64" and a.tensor != factors]
            for a in reads:   # 1-D parameters read by the op get gradients
                if a.tensor.cls == "weight" and a.tensor.name in b.w and not b.w[a.tensor.name].is_matrix:
                    g = wgrad(a.tensor)
                    acc.append(Access(g, read_bytes=g.bytes * (mb if g.name in written_weights else mb - 1),
                                      write_bytes=g.bytes * mb))
                    written_weights.add(g.name)
            vops = ((op.vector_ops if factors is not None else {}) if linear
                    else _vscale(op.vector_ops, _BWD_VECTOR_FACTOR))
            if op.name in b.gated_silu:
                elements = op.m * op.n
                # dgate = dy * up * sigmoid(g) * (1 + g * (1 - sigmoid(g))).
                # dup = dy * (g * sigmoid(g)). Recompute sigmoid, then share it between the branches.
                vops = _v(exp=elements, add=2 * elements, div=elements, fma=elements, mul=5 * elements)
            contribute_gradient(Op(name=f"{op.name}.bwd", kind="vector", flops=_vflops(vops), vector_ops=vops,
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
            if g.name not in written_weights and not b.c.opt.sparse_table_updates:
                out.append(Op(f"{op.name}.grad_zero", "vector", "train_bwd", 0, gfmt,
                              (Access(g, write_bytes=g.bytes),), m=1, n=_dim(g.bytes / _fb(gfmt)), layer=op.layer))
            written_weights.add(g.name)
            acc = [Access(gtensor(a.tensor), read_bytes=a.write_bytes) for a in writes]
            acc += [a for a in reads if a.tensor.address_index]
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
    return _fuse_backward_attention(fwd, out)


# ---- optimizer -----------------------------------------------------------------------


def _optimizer(b: _Builder, optimizer: str, par_dp: int, par_ep: int, local_group, *, pipeline=False) -> List[Op]:
    c = b.c
    ofmt = c.optimizer_fmt or ""
    ob = _fb(ofmt)
    ops: List[Op] = []
    groups = {"adamw": 0.0, "muon": 0.0}
    gradients: Dict[str, List[Tensor]] = {"dense": [], "expert": []}
    base = dict(phase="optimizer", compute_fmt=ofmt)
    touched_rows: Dict[str, float] = {}
    if c.opt.sparse_table_updates:
        for fop in b.ops:
            if fop.kind == "gather" and fop.gather_rows:
                for a in fop.accesses:
                    if a.tensor.cls == "embedding_table" and a.read_bytes:
                        touched_rows[a.tensor.name] = touched_rows.get(a.tensor.name, 0.0) + fop.gather_rows
    for name, info in b.w.items():
        wt = b.t[name]
        g = b.t.get(f"{name}.grad")
        if g is None:
            g = b.tensor(f"{name}.grad", "gradient", info.numel * ob, ofmt)
        gradients["expert" if info.expert else "dense"].append(g)
        n = info.numel
        if wt.name in touched_rows and info.component in ("embed_tokens", "ngram_table"):
            row = info.matrices[0][1] if info.matrices else 1
            n = min(n, touched_rows[wt.name] * row)      # lazy row-wise update (BuildOptions.sparse_table_updates)
            frac = n / info.numel
            shp_sparse = dict(m=_dim(n / max(row, 1)), n=_dim(row))
            master = wt if wt.fmt == ofmt else b.tensor(f"{name}.master", "master_weight", info.numel * ob, ofmt)
            mom = b.tensor(f"{name}.exp_avg", "optimizer_state", info.numel * ob, ofmt)
            var = b.tensor(f"{name}.exp_avg_sq", "optimizer_state", info.numel * ob, ofmt)
            refresh = (Access(wt, write_bytes=wt.bytes * frac),) if master is not wt else ()
            vops = _vadd(_steps(_ADAMW_STEPS, n), _v(convert=n) if refresh else {})
            accesses = (Access(master, master.bytes * frac, master.bytes * frac), Access(mom, mom.bytes * frac, mom.bytes * frac),
                        Access(var, var.bytes * frac, var.bytes * frac), Access(g, read_bytes=n * ob)) + refresh
            bindings = tuple(VectorAccess(i, verb, "mn") for i, access in enumerate(accesses)
                             for verb in ("read", "write") if getattr(access, f"{verb}_bytes"))
            ops.append(Op(name=f"opt.{name}.adamw_rows", kind="vector", flops=_vflops(vops), vector_ops=vops, **shp_sparse,
                          accesses=accesses, vector_schedule="pointwise", vector_accesses=bindings, layer=info.layer,
                          vector_conversions=((ofmt, wt.fmt, n, False),) if refresh else (), **base))
            groups["adamw"] += info.numel_full
            continue
        cols = info.matrices[0][1] if info.matrices else n          # row length of the parameter
        shp = dict(m=_dim(n / max(cols, 1)), n=_dim(cols))
        master = wt if wt.fmt == ofmt else b.tensor(f"{name}.master", "master_weight", n * ob, ofmt)
        refresh = (Access(wt, write_bytes=wt.bytes),) if master is not wt else ()
        master_write = _v(convert=n) if refresh else {}
        refresh_cast = ((ofmt, wt.fmt, n, False),) if refresh else ()
        mom = b.tensor(f"{name}.exp_avg", "optimizer_state", n * ob, ofmt)
        use_muon = optimizer == "muon" and info.is_matrix and info.component not in ("embed_tokens", "lm_head",
                                                                                     "ngram_table")
        if not use_muon:
            var = b.tensor(f"{name}.exp_avg_sq", "optimizer_state", n * ob, ofmt)
            vops = _vadd(_steps(_ADAMW_STEPS, n), master_write)
            accesses = (Access(master, master.bytes, master.bytes), Access(mom, mom.bytes, mom.bytes),
                        Access(var, var.bytes, var.bytes), Access(g, read_bytes=g.bytes)) + refresh
            bindings = tuple(VectorAccess(i, verb, "mn") for i, access in enumerate(accesses)
                             for verb in ("read", "write") if getattr(access, f"{verb}_bytes"))
            ops.append(Op(name=f"opt.{name}.adamw", kind="vector", flops=_vflops(vops), vector_ops=vops, **shp,
                          accesses=accesses, vector_schedule="pointwise", vector_accesses=bindings,
                          layer=info.layer, vector_conversions=refresh_cast, **base))
            groups["adamw"] += info.numel_full
            continue
        groups["muon"] += info.numel_full
        ns_iters = c.opt.muon_ns_iterations
        vops = _steps(_MUON_MOMENTUM_STEPS, n)
        if ofmt != c.compute:
            vops["convert"] = n
        momentum_cast = ((ofmt, c.compute, n, False),) if ofmt != c.compute else ()
        ws = b.tensor(f"opt.ns_work#{int(n)}{c.compute}", "activation", n * _fb(c.compute), c.compute, shared=True,
                      transient=True)
        ops.append(Op(name=f"opt.{name}.muon_momentum", kind="vector", flops=_vflops(vops), vector_ops=vops, **shp,
                      accesses=(Access(mom, mom.bytes, mom.bytes), Access(g, read_bytes=g.bytes),
                                Access(ws, write_bytes=ws.bytes)), layer=info.layer, fusion_group=f"opt.{name}.muon",
                      vector_conversions=momentum_cast, **base))
        shard = info.shard if info.tp_sharded else 1
        if shard == 1:
            ops.extend(muon_polynomial(name, info.matrices, ws, ns_iters, info.layer, b.tensor))
        if shard > 1:
            pay = ws.bytes
            ops.append(Op(name=f"opt.{name}.muon_gather", kind="collective", flops=0.0, collective="all_to_all",
                          collective_bytes=pay, phase="optimizer", compute_fmt=c.compute, layer=info.layer))
            b.collectives[f"opt.{name}.muon_gather"] = {"axis": "tp", "group_size": shard, "payload_bytes": pay,
                                                         "pattern_note": "momentum shards to their owner (round robin)"}
        # Newton-Schulz (5 iterations of X <- aX + (bA + cA^2) X, A = X X^T) on each *full* matrix
        # (m <= n after transposing). Sharded matrices are gathered to an owner; owners round-robin
        # over the TP group, so this chip orthogonalizes count/shard matrices.
        for (rows, cols, cnt) in info.matrices if shard > 1 else ():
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
        vops = _vadd(_steps(_MUON_UPDATE_STEPS, n), master_write)
        update_casts = refresh_cast
        if ofmt != c.compute:
            vops = _vadd(vops, _v(convert=n))
            update_casts += ((c.compute, ofmt, n, False),)
        ops.append(Op(name=f"opt.{name}.muon_update", kind="vector", flops=_vflops(vops), vector_ops=vops, **shp,
                          accesses=(Access(master, master.bytes, master.bytes), Access(ws, read_bytes=ws.bytes)) + refresh,
                          layer=info.layer, fusion_group=f"opt.{name}.muon", vector_conversions=update_casts,
                      **base))
    # data-parallel gradient synchronisation (once per step, after the last microbatch)
    # dense parameters are replicated over dp; experts over the dp replicas outside their EP group
    sync = []
    for kind, group in (("dense", par_dp), ("expert", par_dp // _ep_replica_span(c.tp, par_ep))):
        if group > 1 and gradients[kind]:
            nm = f"grad_sync.{kind}"
            if pipeline:
                buffers = gradients[kind]
                amount = sum(gradient.bytes for gradient in buffers)
                sync.append(Op(name=nm, kind="collective", flops=0.0, collective="all_reduce",
                               collective_bytes=amount, phase="train_bwd", compute_fmt=ofmt,
                               accesses=tuple(Access(g, read_bytes=g.bytes, write_bytes=g.bytes) for g in buffers)))
                b.collectives[nm] = {"axis": "dp", "group_size": group, "payload_bytes": amount}
                continue
            bucket_ops, transfers = gradient_bucket(nm, gradients[kind], group, b.tensor, local_group=local_group)
            sync.extend(bucket_ops)
            b.collectives.update(transfers)
    b.gradient_sync_ops = tuple(op.name for op in sync)
    b.assumptions.append(f"optimizer param groups (unsharded params): {groups}")
    return sync + ops


# ---- public --------------------------------------------------------------------------


def supports_serial_training(cfg: ModelConfig) -> bool:
    """Structural scope of the explicit dense training schedule."""
    return (not (cfg.loop or cfg.hyper_connections or cfg.attn_residual or cfg.embedding_norm or cfg.logit_softcap)
            and all(isinstance(layer.mixer, AttentionSpec) and layer.mixer.kind in ("full", "sliding")
                    and layer.mlp is not None and not layer.post_norms and layer.beside is None and not layer.mixer.v_norm
                    and not (layer.mixer.sinks or layer.mixer.sink_logits or layer.mixer.rel_bias_dim or layer.mixer.kv_short_conv
                             or layer.mixer.separate_qkv_inputs or layer.mixer.output_gate or layer.mixer.qk_norm
                             or layer.mixer.q_clip_scale or layer.residual_convs or layer.ngram)
                    and layer.mlp.kind == "dense" and layer.mlp.gated and layer.mlp.activation == "silu"
                    for layer in cfg.layers))


def _repeat_training_ops(ops: List[Op], microbatches: int) -> List[Op]:
    """Reuse activations across serial forward/backward pairs and sum parameter gradients."""
    repeated = list(ops)
    for mb in range(1, microbatches):
        for op in ops:
            if op.kind == "vector" and op.name.endswith(".grad_zero"):
                continue
            acc = tuple(replace(a, read_bytes=a.write_bytes)
                        if a.tensor.cls == "gradient" and a.write_bytes and not a.read_bytes else a for a in op.accesses)
            extra_adds = sum(a.write_bytes / _fb(a.tensor.fmt) for a in acc if a.read_bytes and a.tensor.cls == "gradient")
            # GEMM accumulation is in its MAC count. A vector reduction needs one
            # extra addition per output entry to incorporate the preceding microbatch.
            extra_adds = extra_adds if op.kind == "vector" else 0
            prefix = f"mb{mb + 1}."
            repeated.append(replace(op, name=f"{prefix}{op.name}", accesses=acc,
                                    fusion_group=f"{prefix}{op.fusion_group}" if op.fusion_group else None,
                                    flops=op.flops + extra_adds,
                                    vector_ops=_vadd(op.vector_ops, _v(add=extra_adds)) if extra_adds else op.vector_ops))
    return repeated


def build_workload(cfg: ModelConfig, scenario: Scenario, options: Optional[BuildOptions] = None, *,
                   pp_stage: Optional[int] = None, layer_counts: Optional[Sequence[int]] = None, _expert_identifier_bytes: Optional[int] = None,
                   _training_local_group: Optional[int] = None) -> Workload:
    """Per-chip :class:`Workload` for ``scenario`` (see module docstring for conventions).

    ``options`` holds implementation choices that are not in the config or the Scenario
    (:class:`BuildOptions`, every default cited); ``pp_stage`` overrides ``options.pp_stage``.
    """
    opt = options or BuildOptions()
    undeclared = cfg.weight_dtype is None and scenario.precision.activations is None      # nobody states a format, and neither does the config, which has no torch_dtype: 16-bit brain floats, as released checkpoints are, and the report's precision says so
    if undeclared:
        cfg = dataclasses.replace(cfg, weight_dtype="bf16")
    dtype_source = "assumed: the config declares no torch_dtype" if undeclared else "config torch_dtype"
    from workloads.sampling import validate_sampling
    validate_sampling(opt, scenario.parallelism.tp)
    if pp_stage is None:
        pp_stage = opt.pp_stage
    if opt.gdn_qk_l2norm not in ("in_kernel", "separate_pass"):
        raise ValueError("BuildOptions.gdn_qk_l2norm must be in_kernel or separate_pass")
    if opt.fp32_matmul_lowering not in ("dtype", "legacy_resplit"):
        raise ValueError("BuildOptions.fp32_matmul_lowering must be dtype or legacy_resplit")
    if opt.attention_impl not in ("skip_masked", "dense_masked"):
        raise ValueError(f"attention_impl must be 'skip_masked' or 'dense_masked', got {opt.attention_impl!r}")
    if opt.prefill_logits not in ("last", "all"):
        raise ValueError(f"BuildOptions.prefill_logits must be 'last' or 'all', got {opt.prefill_logits!r}")
    if opt.vector_weight_fmt is not None and (
            not isinstance(opt.vector_weight_fmt, str) or opt.vector_weight_fmt not in FORMAT_BITS):
        raise ValueError("workload.build.vector_weight_fmt must name a supported storage format")
    if opt.format_recipe == format_recipes.CHECKPOINT:
        opt = replace(opt, format_recipe=None)
    if opt.format_recipe is not None:
        if scenario.phase not in ("prefill", "decode"):
            raise ValueError("format recipes cover prefill and decode; state precision roles for training")
        cfg, opt, stated = format_recipes.apply(cfg, opt, scenario.precision)
        scenario = replace(scenario, precision=stated)
    par = scenario.parallelism
    prec = scenario.precision
    phase_req = scenario.phase
    if phase_req not in ("prefill", "decode", "train", "train_fwd", "train_bwd", "optimizer"):
        raise ValueError(f"unknown phase {phase_req!r}")
    training = phase_req in ("train", "train_fwd", "train_bwd", "optimizer")
    from workloads import eager, optimizers
    if training and scenario.optimizer not in optimizers.ALL:
        raise ValueError(f"training needs scenario.optimizer in {optimizers.ALL}, got {scenario.optimizer!r}")
    if opt.execution_style not in (None, *eager.STYLES) or (opt.execution_style == "eager" and not training):
        raise ValueError(f"BuildOptions.execution_style must be one of {eager.STYLES}, eager for training only")
    iterations = opt.muon_ns_iterations
    if training and scenario.optimizer == "muon" and (type(iterations) is not int or iterations < 1):
        raise ValueError("optimizer='muon' needs BuildOptions.muon_ns_iterations as a positive integer")
    replicas = par.dp
    if scenario.batch % replicas:
        raise ValueError(f"batch={scenario.batch} must be divisible by dp={replicas} (sequences per TP group)")
    moe_layers = {layer.index: layer.mlp for layer in cfg.layers
                  if layer.mlp is not None and layer.mlp.kind == "moe"}
    for layer, spec in moe_layers.items():
        if type(spec.n_experts) is not int or spec.n_experts < 1:
            raise ValueError(f"workload.model.num_local_experts: physical layer {layer} needs a positive integer")
        if type(spec.top_k) is not int or not 1 <= spec.top_k <= spec.n_experts:
            raise ValueError(f"workload.model.num_experts_per_tok: physical layer {layer} needs an integer "
                             f"from 1 to {spec.n_experts} (got {spec.top_k})")
    laws = routing_options(opt.expert_routing)
    if opt.expert_tokens is not None:
        if opt.expert_tokens not in TOKENS:
            raise ValueError(f"{TOKENS_FIELD}: choose {', '.join(TOKENS)}")
        if laws is not None:
            raise ValueError(f"{TOKENS_FIELD}: expert_routing already draws every rank's token counts; leave one of the two out")
    try:
        _, span = _ep_layout(par.tp, par.ep)
    except NotImplementedError as exc:
        raise ValueError(f"workload.parallelism.ep: {exc}") from None
    marginals = layer_map(opt.expert_probs, PROBS, legacy=True) if opt.expert_probs is not None else None
    if laws is not None and marginals is not None:
        raise ValueError(f"{ROUTING_FIELD}: choose a joint law or {PROBS}")
    for field, layers in ((PROBS, marginals), (f"{ROUTING_FIELD}.layers", laws.layers if laws else None)):
        if layers is not None and set(layers) - moe_layers.keys():
            raise ValueError(f"{field}: layer IDs {sorted(set(layers) - moe_layers.keys())} are not physical MoE layers")
    if marginals is not None:
        for layer, values in marginals.items():
            spec = moe_layers[layer]
            marginals[layer] = inclusion(values, spec.n_experts, spec.top_k, f"{PROBS}.{layer}")
    expert_laws = {}
    identifier_bytes = 0
    if laws is not None:
        from vlsr.expert_study import study_budget

        identifier_bytes = (study_budget("identifier_bytes")["value"] if _expert_identifier_bytes is None
                            else _expert_identifier_bytes)
        if type(identifier_bytes) is not int or identifier_bytes < 1:
            raise ValueError("expert_study.identifier_bytes: expected a positive whole-byte width")
        if not moe_layers:
            raise ValueError(f"{ROUTING_FIELD}: requires a model with MoE layers")
        if training or par.pp != 1 or par.dp % span:
            raise ValueError(f"{ROUTING_FIELD}: requires inference, pp=1 and dp divisible by the EP replica span {span}")
        if par.tp > 2:
            raise ValueError(f"{ROUTING_FIELD}: workload.parallelism.tp must be 1 or 2 for priced tensor collectives")
        if par.tp > 1 and any(spec.n_shared_experts for spec in moe_layers.values()):
            raise ValueError(f"{ROUTING_FIELD}: use tp=1 for a routed model with shared experts")
        if any(spec.bias for spec in moe_layers.values()):
            raise ValueError(f"{ROUTING_FIELD}: routed expert projection bias is unsupported")
        expert_laws = {layer: laws.for_layer(layer, spec.n_experts, spec.top_k) for layer, spec in moe_layers.items()}
    opt = replace(opt, expert_probs=marginals or None, expert_routing=laws)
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
    if opt.vector_weight_fmt is not None:
        resolved["vector_weights"] = opt.vector_weight_fmt, "vector parameter storage policy"
    act = pick("activations", prec.activations, cfg.weight_dtype, dtype_source)
    kv_fmt = pick("kv_cache", prec.kv_cache, act, "activation format (reference cache dtype)")
    compute = pick("compute", prec.compute, cfg.weight_dtype or act, dtype_source if undeclared else "config torch_dtype (quantized components: quantization config compute dtype)")
    from workloads.open_mixer import OpenMixerSpec
    recurrent = (LinearAttentionSpec, Mamba2Spec, OpenMixerSpec)
    declared = sorted({m.state_fmt for l in cfg.layers for m in l.mixers if isinstance(m, recurrent)})
    has_conv_state = any(l.residual_convs or (l.ngram is not None and l.ngram.conv_kernel) or any(isinstance(m, recurrent) for m in l.mixers)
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
    std = _OPTIMIZER_STATE_FMT.get(scenario.optimizer or "") or (optimizers.STATE_FMT if scenario.optimizer in optimizers.STEPS else None)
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
        if laws is not None:
            raise ValueError(f"workload.context: {S} exceeds the configured model limit {cfg.max_position_embeddings}")
        warn.append(f"seq_len={S} exceeds max_position_embeddings={cfg.max_position_embeddings}")
    phase_op = {"prefill": "prefill", "decode": "decode"}.get(phase_req, "train_fwd")
    if type(opt.decode_tokens) is not int or opt.decode_tokens < 1:
        raise ValueError("BuildOptions.decode_tokens must be a positive integer")
    if laws is not None and opt.decode_tokens != 1:
        raise ValueError(f"workload.build.decode_tokens: {ROUTING_FIELD} requires one output per decode call")
    call = scenario.call
    if call is not None:
        if training or call.position_stop != S or opt.decode_tokens != 1:
            raise ValueError("workload.call requires an inference phase and a context equal to cached_prefix + query_tokens")
        if cfg.max_position_embeddings and S > cfg.max_position_embeddings:
            raise ValueError(f"workload.call reaches position {S}, beyond the model limit {cfg.max_position_embeddings}")
        for layer in cfg.layers:
            mixer = layer.mixer
            if (phase_req == "prefill" and call.cached_prefix) or call.query_tokens > 1 and phase_req == "decode":
                if (not isinstance(mixer, AttentionSpec) or layer.beside is not None or mixer.indexer is not None
                        or mixer.kv_short_conv or layer.residual_convs or layer.ngram):
                    raise ValueError("workload.call cached chunks need attention without recurrent, convolution or index state")
                if mixer.kind == "sliding" and S > mixer.window:
                    raise ValueError("workload.call cached chunks crossing a sliding window need a ring-address layout")
    elif opt.decode_tokens > 1:
        if phase_req != "decode" or opt.decode_tokens > S:
            raise ValueError("BuildOptions.decode_tokens requires decode and cannot exceed seq_len")
        if any(not isinstance(layer.mixer, AttentionSpec) or layer.beside is not None or layer.mixer.kind != "full"
               or layer.mixer.kv_short_conv or layer.residual_convs or layer.ngram for layer in cfg.layers):
            raise ValueError("BuildOptions.decode_tokens > 1 requires full attention without recurrent state")
    T = call.query_tokens if call is not None else opt.decode_tokens if phase_req == "decode" else S
    if laws and (B // mb * T) % par.tp:
        raise ValueError(f"{ROUTING_FIELD}: tokens per dense replica and microbatch must be divisible by tp "
                         "for equal token-owner slices")
    serial = training and par.tp == par.ep == par.pp == 1 and supports_serial_training(cfg) and kv_fmt == act
    step_batch, shape_count = (B // mb, 1) if serial else (B, mb)
    ctx = _Ctx(cfg=cfg, sc=scenario, phase=phase_op, B=step_batch, T=T, S=S, mb=shape_count, tp=par.tp, ep=par.ep,
               act=act, kv=kv_fmt, compute=compute, weight_mode=weight_mode,  # type: ignore[arg-type]
               training=training, serial_training=serial, layer_pipeline=layer_counts is not None, opt=opt, state=state_fmt, optimizer_fmt=opt_fmt,
               expert_laws=expert_laws,
               expert_identifier_bytes=identifier_bytes)

    sched = list(cfg.schedule)
    pp = max(1, par.pp)
    if pp > len(sched):
        raise ValueError(f"pp={pp} > number of layer applications {len(sched)}")
    bounds = [round(i * len(sched) / pp) for i in range(pp + 1)]
    if layer_counts is not None:
        from itertools import accumulate

        if len(layer_counts) != pp or min(layer_counts) <= 0 or sum(layer_counts) != len(sched):
            raise ValueError(f"workload.pipeline.layers must give {pp} positive counts summing to {len(sched)}")
        bounds = [0, *accumulate(layer_counts)]
    plan = _attn_res_plan(cfg) if cfg.attn_residual is not None else None
    logits_tokens = step_batch * T if (training or phase_req == "decode" or opt.prefill_logits == "all") else B
    if call is not None and not call.emit_logits:
        logits_tokens = 0

    def build_stage(s: int) -> _Builder:
        b = _Builder(ctx)
        lo, hi = bounds[s], bounds[s + 1]
        _forward(b, sched[lo:hi], first=(s == 0), last=(s == pp - 1), logits_tokens=logits_tokens, plan=plan,
                 sched_offset=lo, materialize_pipeline=layer_counts is not None)
        return b

    if layer_counts is not None and pp_stage is None:
        raise ValueError("workload.pipeline.layers requires a stage index in the workload builder")
    stages = [build_stage(s) if layer_counts is None or s == pp_stage else None for s in range(pp)]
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
        bwd = _pipeline_backward(b, fwd) if layer_counts is not None else _backward(b, fwd)
        opt_ops = _optimizer(b, scenario.optimizer or "adamw", par.dp, par.ep, _training_local_group, pipeline=layer_counts is not None)
        if scenario.optimizer in optimizers.STEPS:
            opt_ops = optimizers.retarget(opt_ops, scenario.optimizer)
        if serial:
            fwd = materialize_matrix_inputs(fwd, b.tensor)
            bwd = materialize_matrix_inputs(bwd, b.tensor)
        per_batch_ops = fwd + bwd
        ops = (_repeat_training_ops(per_batch_ops, mb) if serial and mb > 1 else per_batch_ops) + opt_ops
        if phase_req != "train":
            keep = {"train_fwd": "train_fwd", "train_bwd": "train_bwd", "optimizer": "optimizer"}[phase_req]
            ops = [o for o in ops if o.phase == keep]

    for w in warn:
        warnings.warn(w, RuntimeWarning, stacklevel=2)
    weights_meta = {n: {"numel": i.numel, "numel_full": i.numel_full, "stored_numel_full": i.stored_numel_full,
                        "component": i.component, "layer": i.layer,
                        "fmt": i.fmt, "is_matrix": i.is_matrix, "expert": i.expert, "tp_sharded": i.tp_sharded}
                    for n, i in b.w.items()}
    reported_options = vars(opt).copy()
    if opt.vector_weight_fmt is None:
        reported_options.pop("vector_weight_fmt")
    if opt.execution_style != "eager":
        reported_options.pop("execution_style")
    assumptions = [
        "attention K/V (and indexer keys) are read once per op: the algorithmic minimum; tiling re-reads are the "
        "evaluator's",
        ("MoE routing follows the declared per-layer joint law." if laws else
         "MoE uses supplied inclusion marginals, with uniform marginals on omitted layers. "
         "Occupancy assumes independent tokens." if opt.expert_probs is not None else
         "MoE routing is uniform and independent per token (expected unique experts = E(1-(1-k/E)^N), N = tokens)"),
        "loop passes keep separate KV caches (reference implementation: cache_offset per pass)",
        "causal-conv states hold kernel columns (transformers cache layout); recurrent state in the config's "
        "mamba_ssm_dtype",
        "Gated DeltaNet decode: the recurrent update (decay, rank-1 update, readout) is vector work; prefill and "
        "training use the chunked form (intra-chunk GEMMs and the UT-transform triangular solve as matmuls)",
        ("prefill computes logits for the last token of each sequence; training for every token"
         if opt.prefill_logits == "last" else "prefill computes logits for every query position"),
    ] + ([
        ("training: serial forward/backward microbatches, gradient synchronization and one update"
         if serial else "training: aggregated per-rank workload when a serial microbatch schedule is unavailable"),
        "training: dense attention saves probabilities or replays scores and softmax; no layer checkpointing",
        "training: precision.optimizer sets accumulated gradients, moments, and the master weight format; "
        "the compute weight aliases the master when their formats match",
        "Muon applies to 2-D hidden matrices (each expert matrix separately; gate and up separately); embeddings, "
        "LM head, n-gram tables and 1-D parameters use AdamW",
        f"training: vector operations without an explicit derivative use {_BWD_VECTOR_FACTOR}x the forward element operations",
    ] if training else [
        "training: no activation recomputation except attention scores / GDN chunk products (flash-style)",
        "training: gradients accumulate in precision.optimizer; AdamW and Muon both keep fp32 master weights",
        "Muon applies to 2-D hidden matrices (each expert matrix separately; gate and up separately); embeddings, "
        "LM head, n-gram tables and 1-D parameters use AdamW",
        f"training: the backward of every vector op is charged {_BWD_VECTOR_FACTOR}x its forward element operations "
        "(the local derivative plus applying it to the incoming gradient); not derived op by op",
    ]) + [
        ("MoE expert GEMMs operate on realized integer rows in each routing outcome. "
         "Detailed evaluation reports outcome-weighted rows and FLOPs by rank." if laws else
         "MoE expert GEMMs: expected assignments spread over the expected touched experts as integer row counts "
         "(meta['moe_gemms']); with fractional expectations the FLOPs are those of the rounded assignment count"),
        ("causal training attention counts visible pairs and maps using a rounded-up mean extent; "
         "issued work and reserved storage follow the selected mapping" if training else
         "causal attention ops carry n (or k) = the mean keys per query, so 2*m*n*k*count matches their FLOPs; the "
         "UT-transform triangular solve keeps its C x C shape with the triangle's FLOPs"),
        f"build options: {', '.join(f'{k}={v!r}' for k, v in reported_options.items() if k not in ('expert_probs', 'expert_routing'))}"
        + (f", expert_routing={laws.law}" if laws else
           ", expert_probs=measured" if opt.expert_probs is not None else ", expert_probs=uniform routing"),
    ] + b.assumptions
    stage_meta = [{"stage": s, "layer_applications": bounds[s + 1] - bounds[s],
                   **({"flops": sum(o.flops for o in st.ops)} if st is not None else {})}
                  for s, st in enumerate(stages)]
    meta: Dict[str, Any] = {
        "model": cfg.name,
        "model_type": cfg.model_type,
        "provenance": dict(cfg.provenance),
        "scenario": {"phase": phase_req, "batch": scenario.batch, "seq_len": S, "optimizer": scenario.optimizer,
                     "parallelism": {"tp": par.tp, "pp": par.pp, "ep": par.ep, "dp": par.dp, "microbatches": mb}},
        "per_chip": {"sequences": B, "new_tokens_per_sequence": T, "context": S, "pp_stage": chosen},
        "precision": {k: {"value": v, "source": src} for k, (v, src) in resolved.items()},
        **({"format_recipe": opt.format_recipe} if opt.format_recipe else {}),
        "chips": par.chips,
        "parallelism": {"tp": par.tp, "pp": par.pp, "ep": par.ep, "dp": par.dp, "microbatches": mb},
        "replicas": replicas,
        "tokens_per_step_system": scenario.batch * T,
        "tokens_per_step_replica": B * T,
        **({} if laws else {"moe_gemms": dict(b.moe_shapes)}),
        "pp_stages": stage_meta,
        "collectives": dict(b.collectives),
        **({"gradient_sync_ops": b.gradient_sync_ops} if b.gradient_sync_ops else {}),
        "serving_ops": dict(b.serving_ops),
        "unique_experts": dict(b.unique_experts),
        "weights": weights_meta,
        **({"sampling": b.sampling} if b.sampling else {}),
        **({"kv_growth": b.kv_growth} if b.kv_growth else {}),
        **({"call": {**call.to_dict(), "scored_positions_per_sequence": logits_tokens // B if chosen == pp - 1 else 0}}
           if call is not None else {}),
        **({"scored_positions_per_sequence": logits_tokens // B if chosen == pp - 1 else 0}
           if call is None and phase_req == "prefill" and opt.prefill_logits == "all" else {}),
        "build_options": {k: (v if k != "expert_probs" or v is None else "measured")
                          for k, v in reported_options.items() if k != "expert_routing"},
        "assumptions": assumptions,
        "warnings": warn,
        "not_modelled": [f"MTP drafter ({cfg.mtp_params} params, {cfg.mtp_layers} layers) - counted, not executed"]
        if cfg.mtp_params else [],
    }
    if b.expert_bounds:
        meta["expert_routing_layers"] = b.expert_bounds
    if laws:
        meta["build_options"]["expert_routing"] = laws.law
    if b.expert_banks:
        meta["expert_banks"] = dict(b.expert_banks)
    # a full training step is phase "train" (its ops carry train_fwd / train_bwd / optimizer); the phase-filtered
    # variants report their phase. tokens_per_step is system-wide (all dp replicas); the ops are this chip's share.
    wl_phase = {"train": "train", "train_bwd": "train_bwd", "optimizer": "optimizer"}.get(phase_req, phase_op)
    wl = Workload(name=f"{cfg.name}:{phase_req}", phase=wl_phase,  # type: ignore[arg-type]
                  batch=B, seq_len=S, tokens_per_step=scenario.batch * T, ops=ops, meta=meta, expert_program=tuple(b.expert_sites))
    return eager.expand(wl, cfg, batch=B, tokens=T) if opt.execution_style == "eager" else wl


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

"""Exact operator-graph workload profilers for modern inference models.

Models implemented:
1. Dense_3B_Baseline: Standard 28-layer dense GQA Transformer (BF16 / INT8 reference).
2. Inkling_2_Mini (Thinking Machines Lab):
   - 24 physical layers -> 48 logical passes (layers 0-5 once, 6-17 looped 3x, 18-23 once)
   - hidden_size = 2304, 24 Q / 8 KV heads (head_dim=96), 20 sliding-window (1024) + 4 global
   - 128 routed experts, top-8 active (~26.4B physical params, ~3.4B unique active, ~5.4B weight visits)
   - Native NVFP4 (layers 0-19) + MXFP8 (layers 20-23)
3. Qwen4_35B_A3B (Alibaba Qwen):
   - 40 layers = 10 x [3 Gated DeltaNet + 1 Qwen Sparse Attention (QSA)]
   - hidden_size = 2048, 256 routed experts + 1 shared expert, top-8 routed, expert_intermediate = 512
   - DeltaNet: 32 V heads, 16 QK heads, head_dim=128 (fixed recurrent state independent of seq_len)
   - QSA: 16 Q / 2 KV heads, head_dim=256, sparse indexer budget 2048 tokens
   - Auxiliary ~20.5B Engram N-gram embedding lookup table (0 MACs, pure gather bytes)
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union

from workloads.weight_stats import PrecisionKind

OpCategory = Literal[
    "attn_proj",
    "attn_kv_or_state",
    "moe_router",
    "moe_ffn",
    "dense_ffn",
    "ngram_lookup",
    "optimizer_update",
]
OptimizerKind = Literal["adamw", "muon"]
ArchKind = Literal["dense_3b", "inkling_2_mini", "qwen4_35b_a3b"]


@dataclass(frozen=True)
class OperatorWorkload:
    """Compute and data-movement requirements for one logical operator/group per decode/prefill step."""

    name: str
    category: OpCategory
    macs: float                  # Total multiply-accumulates across the batch
    weight_bytes: float          # Unique weight bytes fetched from SRAM/memory across the batch
    state_bytes: float           # KV-cache or recurrent state bytes read+written
    act_bytes: float             # Activation / residual bytes moved
    precision: PrecisionKind     # Primary weight/compute precision
    is_loop_revisit: bool = False  # True on passes 2 & 3 of Inkling 2 Mini's looped core
    raw_weight_bytes: Optional[float] = None  # Un-discounted logical weight bytes (before loop cache factor)
    state_footprint_bytes: float = 0.0        # Resident memory footprint for SRAM capacity spill accounting

    @property
    def full_weight_bytes(self) -> float:
        return self.raw_weight_bytes if self.raw_weight_bytes is not None else self.weight_bytes

    @property
    def total_bytes(self) -> float:
        return self.weight_bytes + self.state_bytes + self.act_bytes

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte (2 * MACs / total_bytes)."""
        return (2.0 * self.macs) / max(self.total_bytes, 1.0)


@dataclass(frozen=True)
class ModelSummary:
    """Static architectural summary for verification and reporting."""

    name: str
    physical_params_b: float
    active_params_per_visit_b: float
    logical_passes: int
    operators: List[OperatorWorkload]
    d_model: int = 0
    top_k: int = 0
    batch_size: int = 1
    seq_len: int = 4096
    tokens_per_step: int = 0  # 0 => inference uses evaluator batch_size; >0 => explicit training tokens
    is_training: bool = False
    optimizer: Optional[str] = None
    num_experts: int = 0  # routed experts per MoE layer (0 = dense); lets batch rescaling recount unique experts

    @property
    def total_macs(self) -> float:
        return sum(op.macs for op in self.operators)

    @property
    def total_bytes(self) -> float:
        return sum(op.total_bytes for op in self.operators)

    @property
    def overall_ai(self) -> float:
        return (2.0 * self.total_macs) / max(self.total_bytes, 1.0)


def _bytes_per_param(precision: PrecisionKind) -> float:
    if precision == "nvfp4":
        # 4-bit payload + 1-byte FP8 scale per 16 weights = 4.5 bits/weight = 0.5625 B
        return 0.5625
    if precision in ("mxfp8", "int8"):
        return 1.03125 if precision == "mxfp8" else 1.0
    return 2.0  # bf16


def _expected_unique_experts(num_experts: int, top_k: int, batch_size: int, skew: float = 0.15) -> float:
    """Coupon-collector expected unique experts loaded in a batch of size B.

    Real MoE routing has mild token-to-token expert locality/skew, reducing unique
    expert loads slightly below pure uniform at medium B.
    """
    if batch_size <= 1:
        return float(top_k)
    p_miss = 1.0 - (top_k / float(num_experts))
    # Effective batch with mild locality skew
    eff_b = 1.0 + (batch_size - 1.0) * (1.0 - skew)
    return float(num_experts) * (1.0 - (p_miss ** eff_b))


# Qwen4-35B-A3B shapes shared by the inference and training builders
_QWEN4_D = 2048
_QWEN4_VOCAB = 248320
# Gated DeltaNet: Q,K (16 heads x 128) + V and output gate (32 x 128 each) in; O (32 x 128 -> d) out
_QWEN4_DN_PROJ = _QWEN4_D * (16 * 128 * 2 + 32 * 128 * 2 + 32 * 128)  # = 33,554,432
# QSA: Q,O (16 x 256), K,V (2 x 256) + sparse indexer (4 Q heads x 128 + 1 K head x 128)
_QWEN4_QSA_PROJ = _QWEN4_D * (16 * 256 * 2 + 2 * 256 * 2) + _QWEN4_D * (4 * 128 + 128)
_QWEN4_ATTN_PARAMS = 30 * _QWEN4_DN_PROJ + 10 * _QWEN4_QSA_PROJ


def _qwen4_param_counts(n_experts: int, top_k: int, one_exp_params: float) -> Tuple[float, float]:
    """(physical, active-per-token) params in billions: attention + MoE (+1 shared expert) + embedding."""
    emb = _QWEN4_D * _QWEN4_VOCAB
    phys = _QWEN4_ATTN_PARAMS + 40 * (n_experts + 1) * one_exp_params + emb
    active = _QWEN4_ATTN_PARAMS + 40 * (top_k + 1) * one_exp_params + emb
    return phys / 1e9, active / 1e9


def build_dense_baseline(
    batch_size: int = 1,
    seq_len: int = 4096,
    precision: PrecisionKind = "int8",
) -> ModelSummary:
    """Standard 28-layer dense 3B-class GQA Transformer (reference baseline)."""
    n_layers = 28
    d = 2560
    d_ff = 6912
    n_q, n_kv, head_dim = 20, 4, 128
    bpp = _bytes_per_param(precision)
    kv_bpp = 2.0  # BF16 KV cache

    ops: List[OperatorWorkload] = []
    # Attention projections: Q, K, V, O
    qkv_params_per_layer = d * (n_q * head_dim + 2 * n_kv * head_dim + n_q * head_dim)
    ffn_params_per_layer = 3 * d * d_ff  # SwiGLU

    for _ in range(n_layers):
        ops.append(
            OperatorWorkload(
                name="dense_attn_proj",
                category="attn_proj",
                macs=batch_size * qkv_params_per_layer,
                weight_bytes=qkv_params_per_layer * bpp,
                state_bytes=0.0,
                act_bytes=batch_size * d * 4 * 2.0,
                precision=precision,
            )
        )
        # GQA KV cache read across seq_len
        kv_bytes = batch_size * 2 * n_kv * head_dim * seq_len * kv_bpp
        attn_macs = batch_size * 2 * n_q * head_dim * seq_len
        ops.append(
            OperatorWorkload(
                name="dense_gqa_kv",
                category="attn_kv_or_state",
                macs=attn_macs,
                weight_bytes=0.0,
                state_bytes=kv_bytes,
                act_bytes=batch_size * d * 2.0,
                precision="bf16",
                state_footprint_bytes=kv_bytes,
            )
        )
        ops.append(
            OperatorWorkload(
                name="dense_ffn",
                category="dense_ffn",
                macs=batch_size * ffn_params_per_layer,
                weight_bytes=ffn_params_per_layer * bpp,
                state_bytes=0.0,
                act_bytes=batch_size * (d + d_ff) * 2.0,
                precision=precision,
            )
        )

    phys_b = n_layers * (qkv_params_per_layer + ffn_params_per_layer) / 1e9
    return ModelSummary(
        name="Dense-3B-GQA",
        physical_params_b=phys_b,
        active_params_per_visit_b=phys_b,
        logical_passes=n_layers,
        operators=ops,
        d_model=d,
        top_k=0,
        batch_size=batch_size,
        seq_len=seq_len,
    )


def build_inkling_2_mini(
    batch_size: int = 1,
    seq_len: int = 4096,
    loop_sram_cache_hit: float = 0.55,
    weight_precision: Optional[PrecisionKind] = None,
) -> ModelSummary:
    """Thinking Machines Lab Inkling 2 Mini (Looped MoE, NVFP4/MXFP8).

    Specs:
    - 24 physical layers: 0-5 (1x), 6-17 (3x loop -> 36 passes), 18-23 (1x) = 48 logical passes
    - d_model = 2304, 24 Q / 8 KV heads (head_dim=96), 20 sliding window (1024) + 4 global
    - 128 routed experts, top-8 active, d_ff_expert = 1200 (~26.4B physical, ~3.4B unique / ~5.4B visits)
    - Layers 0-19 in NVFP4, Layers 20-23 in MXFP8
    """
    d = 2304
    n_q, n_kv, head_dim = 24, 8, 96
    n_experts, top_k = 128, 8
    d_ff_exp = 1200  # 24 * 128 * 3 * 2304 * 1200 ~ 25.48B + attn/embed ~ 26.4B
    kv_bpp = 2.0

    qkv_params = d * (n_q * head_dim + 2 * n_kv * head_dim + n_q * head_dim)  # ~21.2M/layer
    router_params = d * n_experts
    one_exp_params = 3 * d * d_ff_exp  # ~8.29M/expert

    # Layer schedule: (physical_idx, loop_pass_idx)
    schedule = [(i, 0) for i in range(6)]
    for loop_iter in range(3):
        for i in range(6, 18):
            schedule.append((i, loop_iter))
    schedule.extend([(i, 0) for i in range(18, 24)])

    # Global layers at indices 5, 11, 17, 23 (4 physical global out of 24, 20 sliding window=1024)
    global_layers = {5, 11, 17, 23}
    unique_exp = _expected_unique_experts(n_experts, top_k, batch_size)

    ops: List[OperatorWorkload] = []
    for phys_idx, loop_iter in schedule:
        prec: PrecisionKind = weight_precision if weight_precision is not None else ("nvfp4" if phys_idx < 20 else "mxfp8")
        bpp = _bytes_per_param(prec)
        revisit = loop_iter > 0
        # If local SRAM holds part of the looped core (layers 6-17), passes 2 & 3 avoid re-fetching
        # cached attention & hot-expert weights over the main bus!
        fetch_factor = (1.0 - loop_sram_cache_hit) if revisit else 1.0

        ops.append(
            OperatorWorkload(
                name=f"inkling_L{phys_idx}_p{loop_iter}_attn_proj",
                category="attn_proj",
                macs=batch_size * qkv_params,
                weight_bytes=qkv_params * bpp * (0.0 if revisit and loop_sram_cache_hit >= 0.5 else fetch_factor),
                state_bytes=0.0,
                act_bytes=batch_size * d * 4 * 2.0,
                precision=prec,
                is_loop_revisit=revisit,
                raw_weight_bytes=qkv_params * bpp,
            )
        )

        eff_s = seq_len if phys_idx in global_layers else min(seq_len, 1024)
        kv_bytes = batch_size * 2 * n_kv * head_dim * eff_s * kv_bpp
        attn_macs = batch_size * 2 * n_q * head_dim * eff_s
        ops.append(
            OperatorWorkload(
                name=f"inkling_L{phys_idx}_p{loop_iter}_{'global' if phys_idx in global_layers else 'swa'}_kv",
                category="attn_kv_or_state",
                macs=attn_macs,
                weight_bytes=0.0,
                state_bytes=kv_bytes,
                act_bytes=batch_size * d * 2.0,
                precision="bf16",
                is_loop_revisit=revisit,
                state_footprint_bytes=kv_bytes if not revisit else 0.0,
            )
        )

        ops.append(
            OperatorWorkload(
                name=f"inkling_L{phys_idx}_p{loop_iter}_router",
                category="moe_router",
                macs=batch_size * router_params,
                weight_bytes=router_params * 2.0 * fetch_factor,
                state_bytes=0.0,
                act_bytes=batch_size * n_experts * 2.0,
                precision="bf16",
                is_loop_revisit=revisit,
                raw_weight_bytes=router_params * 2.0,
            )
        )

        # MACs scale with top_k * batch_size; wire weight bytes scale with unique experts * fetch_factor
        ops.append(
            OperatorWorkload(
                name=f"inkling_L{phys_idx}_p{loop_iter}_moe_ffn",
                category="moe_ffn",
                macs=batch_size * top_k * one_exp_params,
                weight_bytes=unique_exp * one_exp_params * bpp * fetch_factor,
                state_bytes=0.0,
                act_bytes=batch_size * top_k * (d + d_ff_exp) * 2.0,
                precision=prec,
                is_loop_revisit=revisit,
                raw_weight_bytes=unique_exp * one_exp_params * bpp,
            )
        )

    phys_b = (24 * (qkv_params + router_params + n_experts * one_exp_params) + 0.5e9) / 1e9
    active_visits_b = (48 * (qkv_params + top_k * one_exp_params)) / 1e9
    return ModelSummary(
        name="Inkling-2-Mini",
        physical_params_b=phys_b,
        active_params_per_visit_b=active_visits_b,
        logical_passes=len(schedule),
        operators=ops,
        d_model=d,
        top_k=top_k,
        num_experts=n_experts,
        batch_size=batch_size,
        seq_len=seq_len,
    )


def build_qwen4_35b_a3b(
    batch_size: int = 1,
    seq_len: int = 4096,
    weight_precision: PrecisionKind = "nvfp4",
    include_ngram_lookup: bool = True,
) -> ModelSummary:
    """Alibaba Qwen4-35B-A3B (3:1 Gated DeltaNet + QSA + 256-Expert MoE + N-gram Engram).

    Specs from Qwen4 config:
    - 40 layers = 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention)
    - hidden_size = 2048, 256 routed experts + 1 shared expert, top-8 routed, expert_intermediate = 512
    - Gated DeltaNet (30 layers): 32 V heads, 16 QK heads, head_dim=128 (fixed recurrent state)
    - QSA (10 layers): 16 Q / 2 KV heads, head_dim=256, sparse indexer budget 2048 tokens
    - Auxiliary ~20.5B Engram N-gram lookup table (zero MACs, pure gather bytes)
    """
    d = 2048
    n_layers = 40
    n_experts, top_k = 256, 8
    d_ff_exp = 512
    bpp = _bytes_per_param(weight_precision)

    # MoE parameters per layer (256 routed + 1 shared)
    one_exp_params = 3 * d * d_ff_exp
    router_params = d * n_experts
    unique_exp = _expected_unique_experts(n_experts, top_k, batch_size)

    ops: List[OperatorWorkload] = []
    for l_idx in range(n_layers):
        is_qsa = (l_idx % 4 == 3)
        if not is_qsa:
            # Gated DeltaNet: 16 QK heads + 32 V heads, head_dim=128
            # Q,K: 2048 -> 2048 each; V,O: 2048 -> 4096 and 4096 -> 2048 + gate/beta
            proj_params = _QWEN4_DN_PROJ  # 33.55M
            ops.append(
                OperatorWorkload(
                    name=f"qwen4_L{l_idx}_deltanet_proj",
                    category="attn_proj",
                    macs=batch_size * proj_params,
                    weight_bytes=proj_params * bpp,
                    state_bytes=0.0,
                    act_bytes=batch_size * d * 4 * 2.0,
                    precision=weight_precision,
                )
            )
            # Fixed-size recurrent state: 32 V heads * (128 x 128) BF16 read + write per token
            state_elems = batch_size * 32 * 128 * 128
            ops.append(
                OperatorWorkload(
                    name=f"qwen4_L{l_idx}_deltanet_state",
                    category="attn_kv_or_state",
                    macs=state_elems * 2.0,  # state decay + delta update MACs
                    weight_bytes=0.0,
                    state_bytes=state_elems * 2.0 * 2.0,  # read + write in BF16
                    act_bytes=batch_size * 32 * 128 * 2.0,
                    precision="bf16",
                    state_footprint_bytes=state_elems * 2.0,
                )
            )
        else:
            # QSA: 16 Q / 2 KV heads, head_dim=256 + MQA sparse indexer (4Q/1K, d=128)
            proj_params = d * (16 * 256 * 2 + 2 * 256 * 2) + d * (4 * 128 + 128)
            ops.append(
                OperatorWorkload(
                    name=f"qwen4_L{l_idx}_qsa_proj",
                    category="attn_proj",
                    macs=batch_size * proj_params,
                    weight_bytes=proj_params * bpp,
                    state_bytes=0.0,
                    act_bytes=batch_size * d * 4 * 2.0,
                    precision=weight_precision,
                )
            )
            # Sparse indexer: 4 query heads score ALL seq_len cached index keys (1 head x 128, BF16)
            # to pick the top-2048 tokens; only the selected tokens' KV is then read.
            idx_bytes = batch_size * 128 * seq_len * 2.0
            ops.append(
                OperatorWorkload(
                    name=f"qwen4_L{l_idx}_qsa_indexer",
                    category="attn_kv_or_state",
                    macs=batch_size * 4 * 128 * seq_len,
                    weight_bytes=0.0,
                    state_bytes=idx_bytes,
                    act_bytes=batch_size * 4 * 128 * 2.0,
                    precision="bf16",
                    state_footprint_bytes=idx_bytes,
                )
            )
            eff_s = min(seq_len, 2048)
            kv_bytes = batch_size * 2 * 2 * 256 * eff_s * 2.0
            qsa_macs = batch_size * 2 * 16 * 256 * eff_s
            ops.append(
                OperatorWorkload(
                    name=f"qwen4_L{l_idx}_qsa_kv",
                    category="attn_kv_or_state",
                    macs=qsa_macs,
                    weight_bytes=0.0,
                    state_bytes=kv_bytes,
                    act_bytes=batch_size * d * 2.0,
                    precision="bf16",
                    state_footprint_bytes=kv_bytes,
                )
            )

        ops.append(
            OperatorWorkload(
                name=f"qwen4_L{l_idx}_router",
                category="moe_router",
                macs=batch_size * router_params,
                weight_bytes=router_params * 2.0,
                state_bytes=0.0,
                act_bytes=batch_size * n_experts * 2.0,
                precision="bf16",
            )
        )
        # 8 routed experts + 1 shared expert
        ops.append(
            OperatorWorkload(
                name=f"qwen4_L{l_idx}_moe_ffn",
                category="moe_ffn",
                macs=batch_size * (top_k + 1) * one_exp_params,
                weight_bytes=(unique_exp + 1.0) * one_exp_params * bpp,
                state_bytes=0.0,
                act_bytes=batch_size * (top_k + 1) * (d + d_ff_exp) * 2.0,
                precision=weight_precision,
            )
        )

    if include_ngram_lookup:
        # Engram N-gram lookup: gathers embedding vectors across layers (~20.5B table -> ~64 KB/token active gather)
        ops.append(
            OperatorWorkload(
                name="qwen4_engram_ngram_lookup",
                category="ngram_lookup",
                macs=0.0,
                weight_bytes=0.0,
                state_bytes=batch_size * 64.0 * 1024.0,  # ~64 KB scattered embedding vectors per token
                act_bytes=batch_size * d * 2.0,
                precision="bf16",
                state_footprint_bytes=20.5e9,
            )
        )

    # Output projection to the 248,320-token vocabulary (tied with the input embedding)
    ops.append(
        OperatorWorkload(
            name="qwen4_lm_head",
            category="dense_ffn",
            macs=batch_size * d * _QWEN4_VOCAB,
            weight_bytes=d * _QWEN4_VOCAB * bpp,
            state_bytes=0.0,
            act_bytes=batch_size * (d + _QWEN4_VOCAB) * 2.0,
            precision=weight_precision,
        )
    )

    phys_b, active_b = _qwen4_param_counts(n_experts, top_k, one_exp_params)
    return ModelSummary(
        name="Qwen4-35B-A3B",
        physical_params_b=phys_b,
        active_params_per_visit_b=active_b,
        logical_passes=n_layers,
        operators=ops,
        d_model=d,
        top_k=top_k,
        num_experts=n_experts,
        batch_size=batch_size,
        seq_len=seq_len,
    )


def _newton_schulz_5_macs(weight_matrices: List[Tuple[int, int]]) -> float:
    """5 Newton-Schulz orthogonalization iterations (~15 * m * n * min(m, n) MACs across 2D matrices)."""
    return sum(15.0 * float(m) * float(n) * float(min(m, n)) for m, n in weight_matrices)


def build_training_step_workload(
    arch: ArchKind,
    batch_size: int = 32,
    seq_len: int = 4096,
    optimizer: OptimizerKind = "adamw",
    weight_precision: PrecisionKind = "bf16",
    sparse_active_muon: bool = False,
    adamw_bytes_per_param: float = 16.0,
) -> ModelSummary:
    """Build a full training-step workload (FWD + BWD + Optimizer Update Pass).

    Args:
        arch: Model architecture ("dense_3b", "inkling_2_mini", or "qwen4_35b_a3b").
        batch_size: Sequences in the training step batch (total tokens = batch_size * seq_len).
        seq_len: Sequence length per training sequence.
        optimizer: "adamw" (~16 B/param state traffic, ~6 FLOPs/param) or
            "muon" (~6 B/param momentum traffic on 2D matrices + 5 Newton-Schulz iterations).
        weight_precision: Primary compute/weight storage precision during FWD/BWD.
        sparse_active_muon: When True with optimizer="muon", applies Newton-Schulz 5-step
            orthogonalization and momentum state traffic only to active touched MoE experts
            (_expected_unique_experts(num_experts, top_k, batch_size)) plus dense/shared layers,
            while keeping state_footprint_bytes equal to full physical optimizer state capacity.
    """
    tokens = max(1, batch_size * seq_len)
    bpp = _bytes_per_param(weight_precision)
    ops: List[OperatorWorkload] = []
    weight_matrices: List[Tuple[int, int]] = []
    dense_weight_matrices: List[Tuple[int, int]] = []
    routed_expert_matrices: List[Tuple[int, int]] = []
    non_matrix_params = 0.0
    n_routed_experts = 0
    moe_top_k = 0

    if arch == "dense_3b":
        n_layers = 28
        d = 2560
        d_ff = 6912
        n_q, n_kv, head_dim = 20, 4, 128
        top_k = 0
        n_experts = 0
        q_dim = n_q * head_dim
        kv_dim = n_kv * head_dim
        qkv_params = d * (q_dim + 2 * kv_dim + q_dim)
        ffn_params = 3 * d * d_ff

        for l_idx in range(n_layers):
            layer_mats = [
                (d, q_dim),
                (d, kv_dim),
                (d, kv_dim),
                (q_dim, d),
                (d, d_ff),
                (d, d_ff),
                (d_ff, d),
            ]
            weight_matrices.extend(layer_mats)
            dense_weight_matrices.extend(layer_mats)
            ckpt_fp = tokens * d * 2.0
            ops.append(
                OperatorWorkload(
                    name=f"train_dense_L{l_idx}_attn_proj",
                    category="attn_proj",
                    macs=3.0 * tokens * qkv_params,
                    weight_bytes=3.0 * qkv_params * bpp,
                    state_bytes=2.0 * ckpt_fp,
                    act_bytes=3.0 * tokens * d * 4 * 2.0,
                    precision=weight_precision,
                    state_footprint_bytes=ckpt_fp,
                )
            )
            attn_fwd = batch_size * 2.0 * n_q * head_dim * (seq_len * (seq_len + 1.0) / 2.0)
            softmax_stat_bytes = tokens * n_q * 4.0
            ops.append(
                OperatorWorkload(
                    name=f"train_dense_L{l_idx}_attn_core",
                    category="attn_kv_or_state",
                    macs=3.0 * attn_fwd,
                    weight_bytes=0.0,
                    state_bytes=2.0 * softmax_stat_bytes,
                    act_bytes=3.0 * tokens * d * 2.0,
                    precision="bf16",
                    state_footprint_bytes=softmax_stat_bytes,
                )
            )
            ops.append(
                OperatorWorkload(
                    name=f"train_dense_L{l_idx}_ffn",
                    category="dense_ffn",
                    macs=3.0 * tokens * ffn_params,
                    weight_bytes=3.0 * ffn_params * bpp,
                    state_bytes=2.0 * ckpt_fp,
                    act_bytes=3.0 * tokens * (d + d_ff) * 2.0,
                    precision=weight_precision,
                    state_footprint_bytes=ckpt_fp,
                )
            )

        base_name = "Dense-3B-GQA"
        phys_b = n_layers * (qkv_params + ffn_params) / 1e9
        active_b = phys_b
        logical_passes = n_layers

    elif arch == "inkling_2_mini":
        d = 2304
        n_q, n_kv, head_dim = 24, 8, 96
        n_experts, top_k = 128, 8
        d_ff_exp = 1200
        q_dim = n_q * head_dim
        kv_dim = n_kv * head_dim
        qkv_params = d * (q_dim + 2 * kv_dim + q_dim)
        router_params = d * n_experts
        one_exp_params = 3 * d * d_ff_exp
        unique_exp = _expected_unique_experts(n_experts, top_k, min(tokens, 4096))

        n_routed_experts = n_experts
        moe_top_k = top_k

        for _ in range(24):
            attn_mats = [
                (d, q_dim),
                (d, kv_dim),
                (d, kv_dim),
                (q_dim, d),
            ]
            weight_matrices.extend(attn_mats)
            dense_weight_matrices.extend(attn_mats)
            for _exp in range(n_experts):
                exp_mats = [
                    (d, d_ff_exp),
                    (d, d_ff_exp),
                    (d_ff_exp, d),
                ]
                weight_matrices.extend(exp_mats)
                routed_expert_matrices.extend(exp_mats)
            non_matrix_params += router_params
        non_matrix_params += 0.5e9  # Embedding / LM head

        schedule = [(i, 0) for i in range(6)]
        for loop_iter in range(3):
            for i in range(6, 18):
                schedule.append((i, loop_iter))
        schedule.extend([(i, 0) for i in range(18, 24)])
        global_layers = {5, 11, 17, 23}

        for phys_idx, loop_iter in schedule:
            revisit = loop_iter > 0
            ckpt_fp = tokens * d * 2.0
            ops.append(
                OperatorWorkload(
                    name=f"train_inkling_L{phys_idx}_p{loop_iter}_attn_proj",
                    category="attn_proj",
                    macs=3.0 * tokens * qkv_params,
                    weight_bytes=3.0 * qkv_params * bpp,
                    state_bytes=2.0 * ckpt_fp,
                    act_bytes=3.0 * tokens * d * 4 * 2.0,
                    precision=weight_precision,
                    is_loop_revisit=revisit,
                    raw_weight_bytes=3.0 * qkv_params * bpp,
                    state_footprint_bytes=ckpt_fp,
                )
            )
            eff_s = seq_len if phys_idx in global_layers else min(seq_len, 1024)
            attn_fwd = batch_size * 2.0 * n_q * head_dim * (eff_s * (seq_len - 0.5 * (eff_s - 1.0)))
            softmax_stat_bytes = tokens * n_q * 4.0
            ops.append(
                OperatorWorkload(
                    name=f"train_inkling_L{phys_idx}_p{loop_iter}_attn_core",
                    category="attn_kv_or_state",
                    macs=3.0 * attn_fwd,
                    weight_bytes=0.0,
                    state_bytes=2.0 * softmax_stat_bytes,
                    act_bytes=3.0 * tokens * d * 2.0,
                    precision="bf16",
                    is_loop_revisit=revisit,
                    state_footprint_bytes=softmax_stat_bytes,
                )
            )
            ops.append(
                OperatorWorkload(
                    name=f"train_inkling_L{phys_idx}_p{loop_iter}_router",
                    category="moe_router",
                    macs=3.0 * tokens * router_params,
                    weight_bytes=3.0 * router_params * 2.0,
                    state_bytes=0.0,
                    act_bytes=3.0 * tokens * n_experts * 2.0,
                    precision="bf16",
                    is_loop_revisit=revisit,
                    raw_weight_bytes=3.0 * router_params * 2.0,
                )
            )
            ops.append(
                OperatorWorkload(
                    name=f"train_inkling_L{phys_idx}_p{loop_iter}_moe_ffn",
                    category="moe_ffn",
                    macs=3.0 * tokens * top_k * one_exp_params,
                    weight_bytes=3.0 * unique_exp * one_exp_params * bpp,
                    state_bytes=2.0 * ckpt_fp,
                    act_bytes=3.0 * tokens * top_k * (d + d_ff_exp) * 2.0,
                    precision=weight_precision,
                    is_loop_revisit=revisit,
                    raw_weight_bytes=3.0 * unique_exp * one_exp_params * bpp,
                    state_footprint_bytes=ckpt_fp,
                )
            )

        base_name = "Inkling-2-Mini"
        phys_b = (24 * (qkv_params + router_params + n_experts * one_exp_params) + 0.5e9) / 1e9
        active_b = (48 * (qkv_params + top_k * one_exp_params)) / 1e9
        logical_passes = len(schedule)

    elif arch == "qwen4_35b_a3b":
        d = 2048
        n_layers = 40
        n_experts, top_k = 256, 8
        d_ff_exp = 512
        one_exp_params = 3 * d * d_ff_exp
        router_params = d * n_experts
        unique_exp = _expected_unique_experts(n_experts, top_k, min(tokens, 4096))

        n_routed_experts = n_experts
        moe_top_k = top_k

        for l_idx in range(n_layers):
            is_qsa = (l_idx % 4 == 3)
            ckpt_fp = tokens * d * 2.0
            if not is_qsa:
                proj_params = d * (16 * 128 * 2 + 32 * 128 * 2 + 32 * 128)
                dn_mats = [
                    (d, 2048),  # Q
                    (d, 2048),  # K
                    (d, 4096),  # V
                    (4096, d),  # O
                    (d, 4096),  # gate/beta
                ]
                weight_matrices.extend(dn_mats)
                dense_weight_matrices.extend(dn_mats)
                ops.append(
                    OperatorWorkload(
                        name=f"train_qwen4_L{l_idx}_deltanet_proj",
                        category="attn_proj",
                        macs=3.0 * tokens * proj_params,
                        weight_bytes=3.0 * proj_params * bpp,
                        state_bytes=2.0 * ckpt_fp,
                        act_bytes=3.0 * tokens * d * 4 * 2.0,
                        precision=weight_precision,
                        state_footprint_bytes=ckpt_fp,
                    )
                )
                # Chunkwise parallel DeltaNet training: recurrent state (32 * 128 * 128) per chunk of 64 tokens
                n_chunks = max(1.0, seq_len / 64.0)
                state_per_seq_bytes = 32 * 128 * 128 * 2.0
                ops.append(
                    OperatorWorkload(
                        name=f"train_qwen4_L{l_idx}_deltanet_state",
                        category="attn_kv_or_state",
                        macs=3.0 * tokens * 32 * 128 * 128 * 2.0,
                        weight_bytes=0.0,
                        state_bytes=3.0 * batch_size * n_chunks * state_per_seq_bytes * 2.0,
                        act_bytes=3.0 * tokens * 32 * 128 * 2.0,
                        precision="bf16",
                        state_footprint_bytes=batch_size * state_per_seq_bytes,
                    )
                )
            else:
                proj_params = d * (16 * 256 * 2 + 2 * 256 * 2) + d * (4 * 128 + 128)
                qsa_mats = [
                    (d, 4096),  # Q
                    (4096, d),  # O
                    (d, 512),   # K
                    (d, 512),   # V
                    (d, 512),   # sparse indexer Q
                    (d, 128),   # sparse indexer K
                ]
                weight_matrices.extend(qsa_mats)
                dense_weight_matrices.extend(qsa_mats)
                ops.append(
                    OperatorWorkload(
                        name=f"train_qwen4_L{l_idx}_qsa_proj",
                        category="attn_proj",
                        macs=3.0 * tokens * proj_params,
                        weight_bytes=3.0 * proj_params * bpp,
                        state_bytes=2.0 * ckpt_fp,
                        act_bytes=3.0 * tokens * d * 4 * 2.0,
                        precision=weight_precision,
                        state_footprint_bytes=ckpt_fp,
                    )
                )
                eff_s = min(seq_len, 2048)
                qsa_fwd = batch_size * 2.0 * 16 * 256 * (eff_s * (seq_len - 0.5 * (eff_s - 1.0)))
                softmax_stat_bytes = tokens * 16 * 4.0
                ops.append(
                    OperatorWorkload(
                        name=f"train_qwen4_L{l_idx}_qsa_core",
                        category="attn_kv_or_state",
                        macs=3.0 * qsa_fwd,
                        weight_bytes=0.0,
                        state_bytes=2.0 * softmax_stat_bytes,
                        act_bytes=3.0 * tokens * d * 2.0,
                        precision="bf16",
                        state_footprint_bytes=softmax_stat_bytes,
                    )
                )

            non_matrix_params += router_params
            ops.append(
                OperatorWorkload(
                    name=f"train_qwen4_L{l_idx}_router",
                    category="moe_router",
                    macs=3.0 * tokens * router_params,
                    weight_bytes=3.0 * router_params * 2.0,
                    state_bytes=0.0,
                    act_bytes=3.0 * tokens * n_experts * 2.0,
                    precision="bf16",
                )
            )
            for exp_idx in range(n_experts + 1):
                exp_mats = [
                    (d, d_ff_exp),
                    (d, d_ff_exp),
                    (d_ff_exp, d),
                ]
                weight_matrices.extend(exp_mats)
                # First `n_experts` are routed experts; the last (+1) is the shared dense expert.
                if exp_idx < n_experts:
                    routed_expert_matrices.extend(exp_mats)
                else:
                    dense_weight_matrices.extend(exp_mats)
            ops.append(
                OperatorWorkload(
                    name=f"train_qwen4_L{l_idx}_moe_ffn",
                    category="moe_ffn",
                    macs=3.0 * tokens * (top_k + 1) * one_exp_params,
                    weight_bytes=3.0 * (unique_exp + 1.0) * one_exp_params * bpp,
                    state_bytes=2.0 * ckpt_fp,
                    act_bytes=3.0 * tokens * (top_k + 1) * (d + d_ff_exp) * 2.0,
                    precision=weight_precision,
                    state_footprint_bytes=ckpt_fp,
                )
            )

        # Engram N-gram lookup: forward gather + backward sparse gradient scatter
        ops.append(
            OperatorWorkload(
                name="train_qwen4_engram_ngram_lookup",
                category="ngram_lookup",
                macs=0.0,
                weight_bytes=0.0,
                state_bytes=2.0 * tokens * 64.0 * 1024.0,
                act_bytes=2.0 * tokens * d * 2.0,
                precision="bf16",
                state_footprint_bytes=20.5e9,
            )
        )
        non_matrix_params += 2048.0 * 248320.0
        base_name = "Qwen4-35B-A3B"
        phys_b, active_b = _qwen4_param_counts(n_experts, top_k, one_exp_params)
        logical_passes = n_layers
    else:
        raise ValueError(f"Unknown arch for training workload: {arch}")

    # Optimizer Update Pass across trainable physical parameters
    matrix_params = sum(float(m) * float(n) for m, n in weight_matrices)
    total_opt_params = matrix_params + non_matrix_params
    if optimizer == "adamw":
        # Configurable AdamW state traffic: ~16 B/param mixed-precision (or ~28-32 B/param w/ FP32 master+m+v+grad)
        opt_macs = 3.0 * total_opt_params
        opt_bytes = float(adamw_bytes_per_param) * total_opt_params
        opt_footprint_bytes = opt_bytes
    elif optimizer == "muon":
        # 2D matrices: ~6 B/param (weight+grad+momentum, zero v variance buffer) + 5 Newton-Schulz iters
        # Small 1D/router/embedding params fall back to AdamW state bytes
        opt_footprint_bytes = 6.0 * matrix_params + float(adamw_bytes_per_param) * non_matrix_params
        if sparse_active_muon and n_routed_experts > 0:
            active_routed = _expected_unique_experts(n_routed_experts, moe_top_k, batch_size)
            active_frac = min(1.0, max(0.0, active_routed / float(n_routed_experts)))
            dense_params = sum(float(m) * float(n) for m, n in dense_weight_matrices)
            routed_params = sum(float(m) * float(n) for m, n in routed_expert_matrices)
            active_matrix_params = dense_params + active_frac * routed_params
            opt_macs = (
                _newton_schulz_5_macs(dense_weight_matrices)
                + active_frac * _newton_schulz_5_macs(routed_expert_matrices)
                + 3.0 * non_matrix_params
            )
            opt_bytes = 6.0 * active_matrix_params + float(adamw_bytes_per_param) * non_matrix_params
        else:
            opt_macs = _newton_schulz_5_macs(weight_matrices) + 3.0 * non_matrix_params
            opt_bytes = opt_footprint_bytes
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    ops.append(
        OperatorWorkload(
            name=f"train_optimizer_{optimizer}",
            category="optimizer_update",
            macs=opt_macs,
            weight_bytes=0.0,
            state_bytes=opt_bytes,
            act_bytes=0.0,
            precision="bf16",
            state_footprint_bytes=opt_footprint_bytes,
        )
    )

    opt_label = f"{optimizer.upper()}-SPARSE" if (optimizer == "muon" and sparse_active_muon) else optimizer.upper()
    return ModelSummary(
        name=f"{base_name}-Train-{opt_label}",
        physical_params_b=phys_b,
        active_params_per_visit_b=active_b,
        logical_passes=logical_passes,
        operators=ops,
        d_model=d,
        top_k=top_k,
        num_experts=n_experts,
        batch_size=batch_size,
        seq_len=seq_len,
        tokens_per_step=tokens,
        is_training=True,
        optimizer=optimizer,
    )


_VALID_OP_CATEGORIES = {
    "attn_proj",
    "attn_kv_or_state",
    "moe_router",
    "moe_ffn",
    "dense_ffn",
    "ngram_lookup",
    "optimizer_update",
}
_VALID_PRECISIONS = {"nvfp4", "mxfp8", "int8", "bf16"}


def _infer_op_category(op_name: str, explicit_cat: Optional[str]) -> OpCategory:
    """Resolve an OpCategory from an explicit category string or operator name."""
    if explicit_cat in _VALID_OP_CATEGORIES:
        return explicit_cat  # type: ignore[return-value]
    low = op_name.lower()
    if "router" in low:
        return "moe_router"
    if "moe" in low or "expert" in low:
        return "moe_ffn"
    if "proj" in low or "qkv" in low:
        return "attn_proj"
    if "kv" in low or "state" in low or "deltanet" in low or "sdpa" in low or "attention" in low:
        return "attn_kv_or_state"
    if "ngram" in low or "engram" in low or "embed" in low:
        return "ngram_lookup"
    if "opt" in low or "muon" in low or "adam" in low:
        return "optimizer_update"
    return "dense_ffn"


def from_cuda_graph_json(
    source: Union[str, Path, Mapping[str, Any], List[Mapping[str, Any]]],
) -> ModelSummary:
    """Load a custom CUDA-Graph / kernel operator list JSON into a ModelSummary.

    Accepts a JSON file path, a dict with ``operators`` metadata, or a raw list of
    operator dicts containing ``(op_name, macs, weight_bytes, state_bytes, act_bytes, precision)``.
    """
    if isinstance(source, (str, Path)):
        raw: Any = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source

    if isinstance(raw, list):
        meta: Mapping[str, Any] = {}
        raw_ops = raw
    elif isinstance(raw, Mapping):
        meta = raw
        raw_ops = raw.get("operators", [])
    else:
        raise TypeError(f"Unsupported CUDA graph JSON payload type: {type(raw).__name__}")

    if not raw_ops:
        raise ValueError("CUDA graph JSON contains no operators")

    ops: List[OperatorWorkload] = []
    total_weight_params = 0.0
    for idx, item in enumerate(raw_ops):
        op_name = str(item.get("op_name", item.get("name", f"kernel_{idx}")))
        prec_raw = str(item.get("precision", meta.get("precision", "bf16"))).lower()
        if prec_raw not in _VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision {prec_raw!r} on operator {op_name!r}")
        precision: PrecisionKind = prec_raw  # type: ignore[assignment]
        w_bytes = float(item.get("weight_bytes", 0.0))
        s_bytes = float(item.get("state_bytes", 0.0))
        a_bytes = float(item.get("act_bytes", 0.0))
        macs = float(item.get("macs", 0.0))
        state_fp = float(item.get("state_footprint_bytes", s_bytes))
        total_weight_params += w_bytes / _bytes_per_param(precision)
        ops.append(
            OperatorWorkload(
                name=op_name,
                category=_infer_op_category(op_name, item.get("category")),
                macs=macs,
                weight_bytes=w_bytes,
                state_bytes=s_bytes,
                act_bytes=a_bytes,
                precision=precision,
                is_loop_revisit=bool(item.get("is_loop_revisit", False)),
                state_footprint_bytes=state_fp,
            )
        )

    est_params_b = max(total_weight_params / 1e9, 1e-6)
    return ModelSummary(
        name=str(meta.get("name", "Custom-CUDA-Graph")),
        physical_params_b=float(meta.get("physical_params_b", est_params_b)),
        active_params_per_visit_b=float(meta.get("active_params_per_visit_b", est_params_b)),
        logical_passes=int(meta.get("logical_passes", len(ops))),
        operators=ops,
        d_model=int(meta.get("d_model", 2048)),
        top_k=int(meta.get("top_k", 1)),
        num_experts=int(meta.get("num_experts", 0)),
        batch_size=int(meta.get("batch_size", 1)),
        seq_len=int(meta.get("seq_len", 4096)),
        tokens_per_step=int(meta.get("tokens_per_step", 0)),
        is_training=bool(meta.get("is_training", False)),
        optimizer=meta.get("optimizer"),
    )


def _fx_node_shape(node: Any) -> Optional[Tuple[int, ...]]:
    """Best-effort shape extraction from torch.fx node metadata without hard-importing torch."""
    meta = getattr(node, "meta", None) or {}
    for key in ("tensor_meta", "val"):
        val = meta.get(key)
        shape = getattr(val, "shape", None)
        if shape is not None:
            return tuple(int(d) for d in shape)
    if "shape" in meta:
        return tuple(int(d) for d in meta["shape"])
    return None


def _prod(shape: Tuple[int, ...]) -> int:
    out = 1
    for d in shape:
        out *= max(1, int(d))
    return out


def _fx_second_operand_is_weight(node: Any, fx_op: str, target_str: str) -> bool:
    """True when a matmul's second operand is a parameter (weights), not an activation.

    Weights: nn.Linear modules (call_module), F.linear, a get_attr parameter, a torch.export lifted
    parameter placeholder (named ``p_*``), or a single traced operand (the other is an untraced
    parameter). Two traced activations (e.g. Q @ K^T) are not weights.
    """
    if fx_op == "call_module" or "linear" in target_str:
        return True
    args = getattr(node, "args", ())
    if len(args) < 2 or not hasattr(args[1], "op"):
        return True
    second = args[1]
    if second.op == "get_attr":
        return True
    return second.op == "placeholder" and str(getattr(second, "name", "")).startswith(("p_", "param"))


def from_torch_fx(
    graph_or_module: Any,
    *,
    name: str = "TorchFX-Graph",
    batch_size: int = 1,
    seq_len: int = 4096,
    precision: PrecisionKind = "bf16",
    op_overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> ModelSummary:
    """Convert a ``torch.fx.GraphModule`` / ``Graph`` (or duck-typed FX graph) into a ModelSummary."""
    graph = getattr(graph_or_module, "graph", graph_or_module)
    nodes = getattr(graph, "nodes", None)
    if nodes is None:
        raise TypeError("Expected an FX GraphModule or Graph with a `.nodes` iterable")

    bpp = _bytes_per_param(precision)
    overrides = op_overrides or {}
    ops: List[OperatorWorkload] = []
    total_weight_params = 0.0

    for node in nodes:
        fx_op = getattr(node, "op", "")
        if fx_op not in ("call_function", "call_module", "call_method"):
            continue
        op_name = str(getattr(node, "name", "fx_op"))
        meta = getattr(node, "meta", None) or {}
        spec: Dict[str, Any] = dict(meta.get("noblewoods_op", {}))
        if op_name in overrides:
            spec.update(overrides[op_name])

        target_str = str(getattr(node, "target", "")).lower()
        out_shape = _fx_node_shape(node)
        in_shapes = [
            s for s in (_fx_node_shape(arg) for arg in getattr(node, "args", ())) if s is not None
        ]

        if "macs" in spec:
            macs = float(spec["macs"])
            w_bytes = float(spec.get("weight_bytes", 0.0))
            s_bytes = float(spec.get("state_bytes", 0.0))
            a_bytes = float(spec.get("act_bytes", 0.0))
        elif out_shape and in_shapes and any(k in target_str for k in ("mm", "linear", "matmul")):
            # Estimate GEMM MACs from input & output tensor shapes
            in_s = in_shapes[0]
            k_dim = int(in_s[-1])
            m_elems = 1
            for d in out_shape[:-1]:
                m_elems *= max(1, d)
            n_dim = max(1, out_shape[-1])
            macs = float(m_elems * k_dim * n_dim)
            s_bytes = 0.0
            if _fx_second_operand_is_weight(node, fx_op, target_str):
                w_bytes = float(k_dim * n_dim) * bpp
                a_bytes = float(m_elems * (k_dim + n_dim)) * 2.0
            else:
                # Activation x activation (e.g. Q @ K^T, P @ V): no weights; both operands + output move
                w_bytes = 0.0
                other = _prod(in_shapes[1]) if len(in_shapes) > 1 else k_dim * n_dim
                a_bytes = float(_prod(in_s) + other + _prod(out_shape)) * 2.0
        elif out_shape:
            # Elementwise / normalization / softmax: vector-unit work, not multiply-accumulates
            elems = _prod(out_shape)
            macs = 0.0
            w_bytes = 0.0
            s_bytes = float(elems) * 2.0 if ("attention" in target_str or "sdpa" in target_str) else 0.0
            a_bytes = float(elems) * 2.0
        else:
            continue

        op_prec_str = str(spec.get("precision", precision)).lower()
        op_prec: PrecisionKind = op_prec_str if op_prec_str in _VALID_PRECISIONS else precision  # type: ignore[assignment]
        total_weight_params += w_bytes / _bytes_per_param(op_prec)
        ops.append(
            OperatorWorkload(
                name=op_name,
                category=_infer_op_category(op_name, spec.get("category")),
                macs=macs,
                weight_bytes=w_bytes,
                state_bytes=s_bytes,
                act_bytes=a_bytes,
                precision=op_prec,
                state_footprint_bytes=float(spec.get("state_footprint_bytes", s_bytes)),
            )
        )

    if not ops:
        raise ValueError("No supported compute operators found in FX graph")

    est_params_b = max(total_weight_params / 1e9, 1e-6)
    return ModelSummary(
        name=name,
        physical_params_b=est_params_b,
        active_params_per_visit_b=est_params_b,
        logical_passes=len(ops),
        operators=ops,
        batch_size=batch_size,
        seq_len=seq_len,
    )


_HF_DENSE_TYPES = {"llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "phi3", "olmo", "olmo2"}
_HF_MOE_TYPES = {"qwen2_moe", "qwen3_moe", "mixtral", "olmoe"}


def from_hf_config(
    source: Union[str, Path, Mapping[str, Any]],
    *,
    batch_size: int = 1,
    seq_len: int = 4096,
    weight_precision: PrecisionKind = "bf16",
    include_lm_head: bool = True,
) -> ModelSummary:
    """Lower a HuggingFace ``config.json`` (decoder-only GQA dense or MoE) into one decode step.

    Supports Llama/Mistral/Qwen2/Qwen3-style dense models and Qwen2-MoE/Qwen3-MoE/Mixtral/OLMoE
    MoE models. Per layer it emits ``attn_proj`` (Q,K,V,O), ``attn_kv`` (KV-cache read + attention
    MACs), and either ``dense_ffn`` or ``moe_router`` + ``moe_ffn``; then one ``lm_head``.
    Categories are set explicitly (no name-based inference). Exotic layers (linear attention,
    sliding-window mixes beyond ``sliding_window``, MLA) are not lowered: use a hand-written builder.
    """
    if isinstance(source, Mapping):
        cfg: Mapping[str, Any] = source
    else:
        cfg = json.loads(Path(source).read_text(encoding="utf-8"))
    # Multimodal / nested configs keep the LM under text_config
    if "text_config" in cfg and "hidden_size" not in cfg:
        cfg = cfg["text_config"]

    model_type = str(cfg.get("model_type", "")).lower()
    is_moe = model_type in _HF_MOE_TYPES or "num_experts" in cfg or "num_local_experts" in cfg
    if model_type not in _HF_DENSE_TYPES | _HF_MOE_TYPES:
        raise ValueError(
            f"Unsupported HF model_type {model_type!r}; supported: "
            f"{sorted(_HF_DENSE_TYPES | _HF_MOE_TYPES)} (write a build_* function for others)"
        )

    d = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_q))
    head_dim = int(cfg.get("head_dim") or d // n_q)
    vocab = int(cfg["vocab_size"])
    bpp = _bytes_per_param(weight_precision)
    B = batch_size

    win = cfg.get("sliding_window") if cfg.get("use_sliding_window", True) else None
    eff_s = min(seq_len, int(win)) if win else seq_len

    n_experts = int(cfg.get("num_experts", cfg.get("num_local_experts", 0)) or 0)
    top_k = int(cfg.get("num_experts_per_tok", 0) or 0)
    d_ff_exp = int(cfg.get("moe_intermediate_size", cfg.get("intermediate_size", 0)))
    shared_ff = int(cfg.get("shared_expert_intermediate_size", 0) or 0)
    d_ff_dense = int(cfg.get("intermediate_size", 0))
    sparse_step = int(cfg.get("decoder_sparse_step", 1) or 1)
    mlp_only = set(cfg.get("mlp_only_layers", []) or [])

    attn_params = d * head_dim * (n_q + 2 * n_kv) + n_q * head_dim * d  # Q,K,V + O
    ops: List[OperatorWorkload] = []
    moe_layers = 0
    for l_idx in range(n_layers):
        ops.append(OperatorWorkload(
            name=f"L{l_idx}_attn_proj", category="attn_proj",
            macs=B * attn_params, weight_bytes=attn_params * bpp, state_bytes=0.0,
            act_bytes=B * (2 * d + (n_q + 2 * n_kv) * head_dim) * 2.0, precision=weight_precision,
        ))
        kv_bytes = B * 2 * n_kv * head_dim * eff_s * 2.0  # K and V, BF16 cache
        ops.append(OperatorWorkload(
            name=f"L{l_idx}_attn_kv", category="attn_kv_or_state",
            macs=B * 2 * n_q * head_dim * eff_s,  # QK^T + PV
            weight_bytes=0.0, state_bytes=kv_bytes, act_bytes=B * n_q * head_dim * 2.0 * 2,
            precision="bf16", state_footprint_bytes=kv_bytes,
        ))
        layer_is_moe = is_moe and n_experts > 0 and l_idx not in mlp_only and (l_idx + 1) % sparse_step == 0
        if layer_is_moe:
            moe_layers += 1
            one_exp = 3 * d * d_ff_exp
            shared = 3 * d * shared_ff
            uniq = _expected_unique_experts(n_experts, top_k, B)
            ops.append(OperatorWorkload(
                name=f"L{l_idx}_router", category="moe_router",
                macs=B * d * n_experts, weight_bytes=d * n_experts * 2.0, state_bytes=0.0,
                act_bytes=B * n_experts * 2.0, precision="bf16",
            ))
            ops.append(OperatorWorkload(
                name=f"L{l_idx}_moe_ffn", category="moe_ffn",
                macs=B * (top_k * one_exp + shared),
                weight_bytes=(uniq * one_exp + shared) * bpp, state_bytes=0.0,
                act_bytes=B * top_k * (d + d_ff_exp) * 2.0, precision=weight_precision,
            ))
        else:
            ffn = 3 * d * d_ff_dense
            ops.append(OperatorWorkload(
                name=f"L{l_idx}_dense_ffn", category="dense_ffn",
                macs=B * ffn, weight_bytes=ffn * bpp, state_bytes=0.0,
                act_bytes=B * (d + d_ff_dense) * 2.0, precision=weight_precision,
            ))
    if include_lm_head:
        ops.append(OperatorWorkload(
            name="lm_head", category="dense_ffn",
            macs=B * d * vocab, weight_bytes=d * vocab * bpp, state_bytes=0.0,
            act_bytes=B * (d + vocab) * 2.0, precision=weight_precision,
        ))

    n_dense = n_layers - moe_layers
    emb = vocab * d * (1 if cfg.get("tie_word_embeddings", False) else 2)
    moe_total = moe_layers * (n_experts * 3 * d * d_ff_exp + 3 * d * shared_ff + d * n_experts)
    moe_active = moe_layers * (top_k * 3 * d * d_ff_exp + 3 * d * shared_ff + d * n_experts)
    body = n_layers * attn_params + n_dense * 3 * d * d_ff_dense
    arch_name = (cfg.get("architectures") or [model_type])[0]
    return ModelSummary(
        name=str(cfg.get("_name_or_path") or arch_name),
        physical_params_b=(body + moe_total + emb) / 1e9,
        active_params_per_visit_b=(body + moe_active + vocab * d) / 1e9,
        logical_passes=n_layers,
        operators=ops,
        d_model=d,
        top_k=top_k,
        num_experts=n_experts,
        batch_size=batch_size,
        seq_len=seq_len,
    )

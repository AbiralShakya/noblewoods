"""Number formats as serving software really combines them: ``format: nvfp4``, not five separate roles.

A quantized model is not one format. The weights of its linear layers are narrow, the output head usually is not, the values between layers stay bf16, a kernel quantizes them before each
product, the product accumulates in fp32 or int32, and the cache has a format of its own. A recipe states every role, with the library that runs it that way. docs/NUMBER_FORMATS.md.

A recipe rewrites the model as its quantized checkpoint would declare it (``apply``), so the builder treats it as it treats a checkpoint that ships quantized."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Tuple

VLLM = "https://github.com/vllm-project/vllm/blob/main/"


@dataclass(frozen=True)
class Recipe:
    name: str
    what: str
    linear: str                              # stored format of the linear layers' weights
    compute: str                             # operand format of their products
    rest: str                                # output head, values between layers, cache and vector work unless stated
    kv_cache: Optional[str] = None
    attention: Optional[str] = None          # operand format of the attention products
    head: Optional[str] = None               # stored format of the output head, if not ``rest``
    widen: Mapping[str, float] = field(default_factory=dict)     # element operations a weight, inside the matrix kernel, when it is stored narrower than it is multiplied
    source: str = ""


# dequantize.cuh turns 8 packed weights into fp16 pairs with 1 shift, 4 three-input logic operations and 4 fp16x2 operations; gemm_kernels.cu then subtracts the zero point and applies
# the scale, 4 fp16x2 each. An fp16x2 instruction is two results.
AWQ = {"int_shift_left": 1 / 8, "int_and": 4 / 8, "fma": 2 * 12 / 8}
CHECKPOINT = "checkpoint"                    # every role as the model's own config declares it: the meaning of an unstated format on the command line
_LM = "The output head stays in 16 bits (`ignore: lm_head` in the published checkpoints)."
_RECIPES = (
    Recipe("fp32", "every role fp32; products on the scalar units (PyTorch's default, TF32 off)", "fp32", "fp32", "fp32",
           source="torch.backends.cuda.matmul.allow_tf32 is False by default, https://pytorch.org/docs/stable/backends.html"),
    Recipe("fp16", "every role fp16, fp32 sums", "fp16", "fp16", "fp16", source="NVIDIA A100 whitepaper, Tensor Core FP16 with FP32 accumulation"),
    Recipe("bf16", "every role bf16, fp32 sums", "bf16", "bf16", "bf16", source="the dtype of the released checkpoints"),
    Recipe("fp8", "FP8 E4M3 weights and activations; a kernel scales and casts the activations of each token before each product; bf16 cache", "fp8_e4m3", "fp8_e4m3", "bf16",
           source=f"{VLLM}csrc/quantization/w8a8/fp8/common.cu (dynamic_per_token_scaled_fp8_quant), {VLLM}vllm/model_executor/kernels/linear/fp8/cutlass.py. {_LM}"),
    Recipe("fp8-kv8", "fp8, with an FP8 cache; attention then multiplies in FP8", "fp8_e4m3", "fp8_e4m3", "bf16", "fp8_e4m3", "fp8_e4m3",
           source=f"{VLLM}docs/features/quantization/quantized_kvcache.md: with the FlashAttention-3 backend, attention operations are also performed in FP8. {_LM}"),
    Recipe("int8", "INT8 weights and activations, INT32 sums; dynamic scale for each token; bf16 cache", "int8", "int8", "bf16",
           source=f"compressed-tensors W8A8, {VLLM}vllm/model_executor/kernels/linear (cutlass_scaled_mm). {_LM}"),
    Recipe("nvfp4", "NVFP4 weights and activations: 4-bit values with an FP8 scale for every 16; a kernel finds the scales of the activations before each product; bf16 cache", "nvfp4", "nvfp4", "bf16",
           source=f"{VLLM}csrc/quantization/fp4/nvfp4_quant_kernels.cu, {VLLM}vllm/model_executor/kernels/linear/nvfp4/flashinfer.py. {_LM}"),
    Recipe("nvfp4-kv8", "nvfp4, with the FP8 cache NVIDIA's published checkpoints ask for", "nvfp4", "nvfp4", "bf16", "fp8_e4m3", "fp8_e4m3",
           source=f"kv_cache_quant_algo FP8 in the hf_quant_config.json of NVIDIA's NVFP4 checkpoints; {VLLM}docs/features/quantization/quantized_kvcache.md. {_LM}"),
    Recipe("mxfp4", "MXFP4 weights and activations: 4-bit values with a power-of-two scale for every 32; bf16 cache", "mxfp4", "mxfp4", "bf16",
           source=f"OCP Microscaling Formats v1.0; {VLLM}vllm/model_executor/kernels/linear/mxfp4. {_LM}"),
    Recipe("mxfp8", "MXFP8 weights and activations: E4M3 values with a power-of-two scale for every 32; bf16 cache", "mxfp8", "mxfp8", "bf16",
           source=f"OCP Microscaling Formats v1.0; {VLLM}vllm/model_executor/kernels/linear/mxfp8. {_LM}"),
    Recipe("int4-awq", "INT4 weights in groups of 128 with a zero point, fp16 activations; the matrix kernel widens each weight in registers", "int4", "fp16", "fp16", widen=AWQ,
           source=f"17 instructions for 8 weights: {VLLM}csrc/quantization/awq/dequantize.cuh (1 shift, 4 lop3, 4 fp16x2) and gemm_kernels.cu (4 subtracts for the zero point, 4 for the scale). {_LM}"),
    Recipe("int4-gptq", "INT4 weights in groups of 128, symmetric, fp16 activations; widened in the matrix kernel", "int4", "fp16", "fp16", widen={**AWQ, "fma": 2.0},
           source=f"As int4-awq without the zero point: {VLLM}csrc/quantization/awq/dequantize.cuh. {_LM}"),
    Recipe("int8-weights", "INT8 weights with a scale for each output channel, bf16 activations and products; widened in the matrix kernel", "int8", "bf16", "bf16", widen={"fma": 2.0},
           source=f"Weight-only INT8, as GPTQ Int8 checkpoints and PyTorch's gpt-fast run it. Counted by hand, no kernel was read: a conversion and a scale for each weight, two results an "
                  f"instruction, as int4-gptq without its bit unpacking. {_LM}"),
    Recipe("nvfp4-weights", "NVFP4 weights, bf16 activations; widened in the matrix kernel", "nvfp4", "bf16", "bf16", widen=AWQ,
           source=f"flashinfer_mm_bf16_fp4 in {VLLM}vllm/model_executor/kernels/linear/nvfp4/flashinfer.py. Its widening loop was not read: the AWQ count is used. {_LM}"),
)
RECIPES: Dict[str, Recipe] = {r.name: r for r in _RECIPES}


def get(name: Any) -> Recipe:
    if name not in RECIPES:
        raise ValueError(f"unknown number format recipe {name!r}; one of {', '.join(RECIPES)}, or {CHECKPOINT}")
    return RECIPES[name]


def apply(cfg, options, precision) -> Tuple[Any, Any, Any]:
    """(cfg, options, precision) with the recipe ``options.format_recipe`` in place of any stored quantization. Roles a run states beside it are refused."""
    recipe = get(options.format_recipe)
    stated = [role for role in ("weights", "activations", "kv_cache", "compute") if getattr(precision, role) not in (None, "checkpoint")]
    if stated:
        raise ValueError(f"format {recipe.name} sets every role; do not state {', '.join(stated)} beside it")
    if cfg.checkpoint_formats:
        raise ValueError(f"format {recipe.name}: {cfg.name} is stored quantized already; price it as it is, or name the unquantized checkpoint")
    formats = {"__linear__": recipe.linear, "lm_head": recipe.head or recipe.rest}
    cfg = replace(cfg, weight_dtype=recipe.rest, checkpoint_formats=formats, checkpoint_compute_formats={"lm_head": recipe.rest},
                  provenance={**cfg.provenance, "notes": [*cfg.provenance.get("notes", ()), f"number formats: recipe {recipe.name}: {recipe.what}"]})
    if recipe.attention and options.attention_compute_fmt is None:
        options = replace(options, attention_compute_fmt=recipe.attention)
    return cfg, options, replace(precision, activations=recipe.rest, kv_cache=recipe.kv_cache or recipe.rest, compute=recipe.compute)


def missing(recipe: Recipe, macs: Mapping[str, float]) -> Optional[str]:
    """Why a GPU cannot run the recipe: a format its matrix units do not multiply. ``macs``: the formats they do."""
    lacking = sorted({f for f in (recipe.compute, recipe.attention) if f and f != "fp32" and f not in macs})
    return f"this chip's matrix units do not multiply {', '.join(lacking)}; they run {', '.join(sorted(macs))}" if lacking else None

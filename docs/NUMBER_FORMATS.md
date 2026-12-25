# Number formats

A quantized model is not one format. Its linear layers' weights are narrow. Its output head usually is not. The values that travel between layers stay in 16 bits, a kernel quantizes them just before each matrix product, the
product adds up in fp32 or int32, and the cache has a format of its own. So name the combination:

```bash
vlsr run --hw nvidia_b200 --model qwen3_8b --phase decode --batch 16 --seq 4096 --format nvfp4 --build sampling_implementation=gumbel_max
```

```python
vlsr.run("qwen3_8b", "nvidia_b200", batch=16, context=4096, format="nvfp4", build={"sampling_implementation": "gumbel_max"})
```

In a design file: `workload: {format: nvfp4}`. Without a format, a run prices the checkpoint as it is stored: BF16 for most, FP8 or NVFP4 where that is what was released. The command line, Python, `vlsr roofline`, `rack`, `compare`, the tables,
`vlsr.ideas` and the workbench all do, and each prints the formats it used. A chip that does not multiply a released format widens it to 16 bits before each product, and says so.

## The recipes

| Name | Weights of linear layers | Values between layers | What runs before a product | Product, sum | Cache |
|---|---|---|---|---|---|
| `fp32` | fp32 | fp32 | | fp32 on the scalar units (PyTorch leaves TF32 off) | fp32 |
| `fp16`, `bf16` | 16 bits | same | | same, fp32 | same |
| `fp8` | FP8 E4M3 | bf16 | a kernel finds one scale for each token, scales and casts | FP8, fp32 | bf16 |
| `int8` | INT8 | bf16 | the same, to INT8 | INT8, int32 | bf16 |
| `mxfp8` | E4M3, a power-of-two scale for every 32 | bf16 | a scale for every 32 values | MXFP8, fp32 | bf16 |
| `nvfp4` | 4 bits, an FP8 scale for every 16 | bf16 | a scale for every 16 values, itself cast to FP8 | NVFP4, fp32 | bf16 |
| `mxfp4` | 4 bits, a power-of-two scale for every 32 | bf16 | a scale for every 32 values | MXFP4, fp32 | bf16 |
| `int4-awq` | INT4 in groups of 128, zero point | fp16 | nothing: the matrix kernel widens each weight in registers, 17 instructions for 8 weights | fp16, fp32 | fp16 |
| `int4-gptq` | the same, no zero point | fp16 | the same, 13 for 8 | fp16, fp32 | fp16 |
| `nvfp4-weights` | NVFP4 | bf16 | widened in the matrix kernel (AWQ's count, assumed) | bf16, fp32 | bf16 |
| `int8-weights` | INT8, a scale for each output channel | bf16 | widened in the matrix kernel (counted by hand: a conversion and a scale for each weight) | bf16, fp32 | bf16 |
| `fp8-kv8`, `nvfp4-kv8` | as `fp8`, `nvfp4` | | | | FP8, and attention multiplies in FP8 |

The output head stays in 16 bits in every recipe but `fp32`, as in the published checkpoints. Each recipe's source, mostly vLLM's own kernels, is in `workloads/format_recipes.py`.

**How often it converts.** Weights: never, except INT4, `int8-weights` and `nvfp4-weights`, which widen every weight once a step for each 128 rows of activations. Activations: four small kernels a layer (before q, k and v together, the
attention output, the gate and up product, and the down product). That is about 3 us each, mostly start cost, so it matters at small batches and in small models.

**Which chips.** The A100 multiplies fp16, bf16 and INT8. Hopper adds FP8. Blackwell adds NVFP4, MXFP4 and MXFP8. A recipe a GPU cannot multiply is refused.

`tf32` is not a recipe: VLSR has the format as a rate of the matrix units, not as a stored type.

## Single roles

`--precision weights=nvfp4` still states one role and leaves the others as they are, so the products run in bf16. VLSR then widens the weights in kernels of their own, every step. On the B200 that is 217 kernels and 40% of the step, and
NVFP4 comes out slower than bf16 (3,716 tokens/s against 4,290). No serving library runs it that way. `vlsr run` now prints a NOTE that names the recipe to use.

## What changed

- **Python now agrees with the command line.** `vlsr.run(model, preset)` filled unstated roles with INT8 weights, activations and products; the command line used the checkpoint's own. Python now does too, and
  since 23 December 2026 so does every other entry point. **This moves results:** Qwen3-8B on an A100 preset, 16 users, 4,096 tokens, was 1,592 tokens/s in INT8 and is 1,114 in bf16. The other GPUs, models and steps, before and after:
  [headline_numbers.md](results/headline_numbers.md). The example designs and the chip files built on them state INT8 weights and products and a BF16 cache in their own YAML, so their numbers did not move.
- Everything else is new and off unless named.

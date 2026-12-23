# What a number format costs on a GPU: predictions (Dec 22 2026)

Written before any recipe ran. The published numbers below had been read. The wrong order of the current engine had been seen too: Qwen3-8B on a B200 gives 4,290 tokens/s in bf16 and 3,716 when only `weights=nvfp4` is stated.

**By hand.** A decode step of a dense model reads its weights once. A matrix kernel takes its bytes at the measured stream rate plus a fixed start, about 2.8 us on the A100 and 2.77 on the B300. So for one Llama-3.1-8B layer on a B200
(four kernels, 436 MB in bf16, 218 in FP8, 122 in NVFP4; 6.7 TB/s measured):

| | bf16 | FP8 | NVFP4 |
|---|---:|---:|---:|
| Predicted, us a layer | 76 | 44 | 29 |
| Speedup over bf16 | | 1.74 | 2.6 |
| Published replay of the step's 128 matrix kernels, 32 users | 80.3 | 49.4 (1.63) | 34.9 (2.30) |

| | Prediction |
|---|---|
| Matrix kernels, 32 and 128 users | speedups within 15%, too high |
| With the kernels that quantize activations (published 1.38 and 1.76) | within 15%, too high |
| Qwen3-8B, one user, B200, NVFP4 over bf16 (published 1.52) | 1.8 to 2.2: serving software between kernels is not in the model |
| Llama-3.1-70B on one A100, INT4 over INT8 (published 1.55) | 1.6 to 1.9 |
| Llama-3.1-70B on one H100, INT4 over FP8 (published 1.15) | 1.6 to 1.9, a clear miss |
| INT4 with 16-bit activations against FP8 on a B200, many users (published 0.75 to 0.84) | above 1 in decode: a miss unless widening binds |
| Order on a B200, Qwen3-8B, 16 users, all roles stated | nvfp4 > int4 > fp8, int8 > bf16, fp16 > fp32 |

## Our own chips, Qwen3-8B, 16 users, 4,096 tokens (written before these runs)

The study in docs/results/number_formats.md used Qwen4-35B-A3B, where most bytes are experts and bf16 did not fit. Here a step reads 8.2 GB of INT8 weights and 9.7 GB of bf16 cache. By bytes alone:

| Choice | Bytes a step | nw45_vlsr, tokens/s against INT8 | mJ a token against INT8 |
|---|---:|---|---|
| INT4 weights by wiring | 13.8 GB | +15 to +25% | -12 to -20% |
| NVFP4, FP4 cells | 14.3 | +8 to +20% | -15 to -25% |
| MXFP4, FP4 cells | 14.0 | +10 to +22% | -16 to -26% |
| MXFP8, FP8 cells | 18.1 | -5 to 0% | 0 to +6% |
| BF16 weights | 26.1 | -25 to -35% | +25 to +45% |

nw7_vlsr: the same signs. I expect smaller gains there if its arrays, not its HBM, bind.

FP8 cache, one user, decode time for each token of context, Llama-3.1-8B (vLLM blog, Apr 22 2026: FP8 is 54% of bf16 on an H100 and on a B200; 4.37e-5 and 1.80e-5 ms in bf16). By bytes: 50%, 4.4e-5 and 2.0e-5.

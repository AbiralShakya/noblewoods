# The small kernels of an eager PyTorch training step: prediction (Dec 22 2026)

Written before the engine's new option existed or any score was computed. Calculated by `repro/eager_hand.py` from the traces in `data/eager_trace/`.

**What I had seen.** The totals in `docs/results/a100_training_run.md` (small kernels and loss at batch 1, 4,096 tokens: 47.8 ms forward, 91.2 ms
backward) and the whole-phase errors in the three result files. I had not opened any per-kernel time of a training run. No constant below comes
from them, but this is a check, not a blind test.

## The rule

Time of a small kernel = bytes it reads and writes / 1.601 TB/s + 2.84 us.

| Part | Value | Source |
|---|---|---|
| Which kernels, their bytes | traced | PyTorch 2.14.0 and transformers 5.25.1 run on a CPU, every call below autograd and autocast recorded (`repro/eager_trace.py`) |
| Rate | 1.601 TB/s | LLMCompass's A100 sweep of PyTorch's GELU, one element-wise kernel, slope between 2^26 and 2^28 elements, the half its fit uses (github.com/PrincetonUniversity/LLMCompass, ae/figure5/g/real_hardware/gelu_A100.csv). The other half gives 1.606 and 1.601 |
| Fixed time a kernel | 2.84 us | already in the A100 file, from vLLM serving (`a100_graph_small_kernels.md`) |

Corrections the trace cannot see, from the CUDA source at v2.14.0: `log_softmax` over a vocabulary wider than shared memory reads its input three times
(largest value, sum, write), and its backward reads the gradient twice (`SoftMax.cu`, `cunn_SoftMaxForward`, `cunn_SoftMaxBackward`). The backward of a
slice, of `nll_loss` and of the embedding each fill a zero tensor first, one more kernel.

## What the trace shows

- Between matrix products the stream is fp32, not bf16: the norm's scale is an fp32 parameter, so its output is fp32, and so is every residual sum.
- One RMSNorm is 6 kernels forward and 14 backward. PyTorch computes the gradient of x^2 as x^1 (a copy), times 2, times the gradient.
- Every weight is cast to bf16 once a step and its gradient cast back.
- Counts: 58 small kernels a layer forward and 109 backward for Qwen3, 42 and 79 for SmolLM2.

## Predicted, ms

| Model, batch:tokens | Pass | Kernels | GB | All small | Casts, copies | Multiply | Add | Powers | Reductions | SiLU | Log-softmax | Other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B 1:1024 | forward | 1652 | 19.2 | 16.7 | 7.0 | 4.0 | 1.7 | 1.4 | 0.7 | 0.3 | 1.6 | 0.0 |
| Qwen3-0.6B 1:1024 | backward | 3076 | 36.8 | 31.7 | 8.8 | 11.1 | 5.7 | 1.4 | 1.9 | 0.4 | 1.6 | 0.8 |
| Qwen3-0.6B 1:2048 | forward | 1652 | 34.9 | 26.5 | 10.0 | 6.9 | 2.7 | 2.1 | 1.1 | 0.5 | 3.1 | 0.0 |
| Qwen3-0.6B 1:2048 | backward | 3076 | 67.5 | 50.9 | 12.8 | 18.7 | 9.3 | 2.1 | 2.9 | 0.7 | 3.1 | 1.2 |
| Qwen3-0.6B 1:4096 | forward | 1652 | 66.2 | 46.0 | 16.0 | 12.6 | 4.8 | 3.6 | 1.8 | 1.0 | 6.2 | 0.1 |
| Qwen3-0.6B 1:4096 | backward | 3076 | 129.0 | 89.3 | 20.7 | 34.0 | 16.3 | 3.6 | 5.1 | 1.4 | 6.2 | 2.0 |
| Qwen3-0.6B 4:2048 | forward | 1652 | 128.4 | 84.9 | 28.1 | 23.7 | 8.9 | 6.6 | 3.3 | 1.8 | 12.4 | 0.1 |
| Qwen3-0.6B 4:2048 | backward | 3076 | 251.5 | 165.8 | 36.6 | 64.2 | 30.4 | 6.6 | 9.4 | 2.7 | 12.4 | 3.6 |
| Qwen3-0.6B 1:1536 | forward | 1652 | 27.0 | 21.6 | 8.5 | 5.5 | 2.2 | 1.8 | 0.9 | 0.4 | 2.3 | 0.0 |
| Qwen3-0.6B 1:1536 | backward | 3076 | 52.2 | 41.3 | 10.8 | 14.9 | 7.5 | 1.8 | 2.4 | 0.6 | 2.3 | 1.0 |
| Qwen3-0.6B 1:3072 | forward | 1652 | 50.5 | 36.2 | 13.0 | 9.7 | 3.7 | 2.9 | 1.4 | 0.7 | 4.7 | 0.1 |
| Qwen3-0.6B 1:3072 | backward | 3076 | 98.2 | 70.1 | 16.7 | 26.4 | 12.8 | 2.9 | 4.0 | 1.1 | 4.7 | 1.6 |
| Qwen3-0.6B 1:6144 | forward | 1652 | 97.4 | 65.6 | 22.0 | 18.2 | 6.8 | 5.1 | 2.5 | 1.4 | 9.3 | 0.1 |
| Qwen3-0.6B 1:6144 | backward | 3076 | 190.4 | 127.7 | 28.6 | 49.2 | 23.4 | 5.1 | 7.2 | 2.1 | 9.3 | 2.8 |
| Qwen3-0.6B 8:1024 | forward | 1652 | 128.3 | 84.8 | 28.1 | 23.6 | 8.9 | 6.6 | 3.3 | 1.8 | 12.4 | 0.1 |
| Qwen3-0.6B 8:1024 | backward | 3076 | 251.5 | 165.8 | 36.6 | 64.1 | 30.4 | 6.6 | 9.4 | 2.7 | 12.4 | 3.6 |
| SmolLM2-135M 1:2048 | forward | 1288 | 10.0 | 9.9 | 3.7 | 2.5 | 1.3 | 0.7 | 0.4 | 0.3 | 1.0 | 0.0 |
| SmolLM2-135M 1:2048 | backward | 2394 | 19.2 | 18.8 | 5.5 | 6.4 | 3.4 | 0.7 | 1.1 | 0.4 | 1.0 | 0.3 |
| SmolLM2-135M 1:4096 | forward | 1288 | 19.1 | 15.6 | 5.3 | 4.0 | 2.1 | 1.1 | 0.5 | 0.6 | 2.0 | 0.0 |
| SmolLM2-135M 1:4096 | backward | 2394 | 37.1 | 30.0 | 7.8 | 10.6 | 5.6 | 1.1 | 1.6 | 0.8 | 2.0 | 0.6 |
| SmolLM2-135M 1:8192 | forward | 1288 | 37.4 | 27.0 | 8.5 | 7.1 | 3.7 | 1.8 | 0.9 | 1.0 | 4.0 | 0.1 |
| SmolLM2-135M 1:8192 | backward | 2394 | 73.0 | 52.4 | 12.4 | 18.9 | 10.0 | 1.8 | 2.7 | 1.5 | 4.0 | 1.1 |
| SmolLM2-135M 4:2048 | forward | 1288 | 37.2 | 26.9 | 8.5 | 6.9 | 3.7 | 1.8 | 0.9 | 1.0 | 4.0 | 0.1 |
| SmolLM2-135M 4:2048 | backward | 2394 | 72.8 | 52.3 | 12.4 | 18.7 | 10.0 | 1.8 | 2.7 | 1.5 | 4.0 | 1.1 |
| SmolLM2-360M 1:1024 | forward | 1372 | 9.4 | 9.8 | 4.3 | 2.4 | 1.3 | 0.7 | 0.3 | 0.3 | 0.5 | 0.0 |
| SmolLM2-360M 1:1024 | backward | 2552 | 17.8 | 18.4 | 6.1 | 6.1 | 3.3 | 0.7 | 1.0 | 0.4 | 0.5 | 0.3 |
| SmolLM2-360M 1:3072 | forward | 1372 | 23.9 | 18.8 | 6.8 | 5.0 | 2.7 | 1.3 | 0.7 | 0.7 | 1.5 | 0.0 |
| SmolLM2-360M 1:3072 | backward | 2552 | 47.6 | 37.0 | 9.9 | 13.4 | 7.3 | 1.3 | 2.0 | 1.0 | 1.5 | 0.5 |
| SmolLM2-360M 1:6144 | forward | 1372 | 45.7 | 32.4 | 10.7 | 9.1 | 4.8 | 2.3 | 1.1 | 1.3 | 3.0 | 0.1 |
| SmolLM2-360M 1:6144 | backward | 2552 | 92.3 | 64.9 | 15.6 | 24.4 | 13.2 | 2.3 | 3.4 | 2.0 | 3.0 | 0.9 |
| SmolLM2-360M 6:1536 | forward | 1372 | 67.1 | 45.8 | 14.5 | 12.9 | 6.9 | 3.2 | 1.6 | 2.0 | 4.5 | 0.1 |
| SmolLM2-360M 6:1536 | backward | 2552 | 136.7 | 92.6 | 21.4 | 35.3 | 19.1 | 3.2 | 4.8 | 2.9 | 4.5 | 1.3 |

## Expected misses

- Tensors at 1,024 tokens are 2 to 4 MB and the L2 cache holds 40 MB, so a kernel can find what the last one wrote. This rule charges HBM for all of it:
  the shortest points should come out slow, by up to a third.
- The 2.84 us was fitted on vLLM's kernels, which hold more work each. A plain element-wise kernel may cost less.
- Whole phases should move from 39-63% fast to within about 15%.

## Muon, five iterations (`torch.optim.Muon`)

Per matrix and iteration: X X^T, A^2 and B X, and two copies, because `addmm` copies the tensor it adds to. The products are priced by the file's cuBLAS tiles.
Around them: two `lerp`, a cast, a norm, a clamp, a division, a `mul_` and an `add_`.

| | Products, ms | Small kernels, ms | AdamW on the embedding, ms | Total |
|---|---|---|---|---|
| Qwen3-0.6B | 73 | 31 | 2.5 | 106 |
| SmolLM2-360M | 62 | 27 | 0.8 | 89 |

AdamW measured 9.9 and 6.0 ms. So Muon should cost ten times or more, whatever the batch. By-hand check of `muon_polynomial`: 2m^2n + 2m^3 + 2m^2n
operations an iteration, the same polynomial and order as `torch/optim/_muon.py`.

# 64-wide attention heads, forward attention and AdamW's launches (Dec 21 2026, engine behaviour 10)

Prediction: `docs/predictions/gpu_kernels_2.md`, committed before the engine ran. Constants: `python validation/gpu_model/kernel_loops.py` (published speeds) and
PyTorch's source. Scores: `tools/gpu_scoreboard.py`. **Not blind:** both training runs had been seen. No time of ours set a constant.

Error against the measured kernels, before -> after:

| SmolLM2-135M (64-wide heads) | 1 x 2,048 | 1 x 4,096 | 1 x 8,192 | 4 x 2,048 |
|---|---|---|---|---|
| **Backward attention** | -42% -> **-1%** | -19% -> **-2%** | +1% -> **-1%** | -18% -> **-2%** |
| **Forward attention** | -37% -> **-6%** | +1% -> **-7%** | +22% -> **-11%** | +11% -> **+6%** |
| **AdamW** | +33% -> **+2%** | +32% -> **+2%** | +32% -> **+1%** | +33% -> **+3%** |
| Matrix products | unchanged | | | |

| Qwen3-0.6B (128-wide) | 1 x 1,024 | 1 x 1,536 | 1 x 2,048 | 1 x 3,072 | 1 x 4,096 | 1 x 6,144 | 4 x 2,048 | 8 x 1,024 |
|---|---|---|---|---|---|---|---|---|
| **Forward attention** | -54% -> -16% | -46% -> -13% | -28% -> -6% | -26% -> -12% | -12% -> -13% | -3% -> -9% | -7% -> -13% | -18% -> -12% |
| **AdamW** | +10% -> +3% | the same | the same | the same | the same | the same | the same | the same |
| Backward attention, matrix products | unchanged | | | | | | | |

A100 decode, prefill and their watts, and every B300 row, are identical. So are the 45 and 7 nm chips (six points, by hash) and the 20 stored first-answer anchors.

## What got worse

- Forward attention at four points that had been close by accident: SmolLM2 at 4,096 (+1% to -7%), Qwen3 at 4,096 (-12% to -13%), 6,144 (-3% to -9%) and 4 x 2,048 (-7%
  to -13%). The engine added the softmax to the products, which the published speeds already hold. That extra time hid a miss: PyTorch's
  forward kernel runs 6-16% slower than the paper's curve in 11 of 12 points. Nothing published explains it.
- AdamW's watts, +26 to +32% before, are +33 to +39%: the same energy over a shorter time. The energy was too high already.

## Attention

FlashAttention-2 compiles a kernel for each head width and direction. Backward 64 uses 128 x 128 blocks, one to an SM. Forward gives each block of rows a thread
block, three to an SM at 64 and two at 128, which share it. Fitted to the paper's speeds without a mask; the causal curves are the check, within 3.2% (backward 64),
1.1% (forward 64) and 6.3% (forward 128). Forward also needed cycles per thread block for the mask, fitted to three causal lengths and checked on the
other three.

## AdamW

The 0.7 ms was one kernel start (2.84 us) for each of 242 parameter tensors. PyTorch packs them: at most 252 tensors and 2,240 chunks of 65,536 elements a launch, so 5
launches for Qwen3 and 1 for SmolLM2. (Two ran: the engine joins each layer's gate and up matrices into one tensor. 3 us.)

## Small matrix products: not fixed

No change is supported by the published sweeps. They keep one side of every product at 8,192 or more, the engine's rule already has the smallest error on their held-out
rows (median 2.0%, worst 5.5%), and SmolLM2's products are 20-28% fast all the same. Another rule, the largest tile that gives at least 160 tiles, fits the sweeps
nearly as well (2.5%, 5.8%) and gives 3.73 ms for SmolLM2's forward pass at 2,048 (3.80 measured, 3.13 the engine). It was not taken: only our own run prefers it. The next blind run
carries both (`validation/a100_train_blind2`), 4-19% apart on a new model.

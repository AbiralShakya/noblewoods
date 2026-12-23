# A blind test of the training kernels, Dec 21 2026

The raw runs and the scripts under `validation/` that this page names are not in the public repository.

one A100-SXM4-80GB, eager PyTorch 2.14, FlashAttention-2. 24 predictions were hashed and pushed before the job was submitted
(`validation/a100_train_blind/PREREG_blind.txt`, commit 4140a9b). The engine had seen one earlier run (Qwen3-0.6B at other lengths). Raw results:
`validation/a100_train_blind/results`. Milliseconds of GPU kernels; error is predicted against measured. A pass is a factor of 1.15.

## The model it knew, at lengths it had not seen: 12 of 12 backward and AdamW predictions pass

| Qwen3-0.6B, batch x tokens | 1 x 1,536 | 1 x 3,072 | 1 x 6,144 | 8 x 1,024 |
|---|---|---|---|---|
| **Backward attention**, measured | 7.48 | 21.35 | 68.57 | 21.38 |
| predicted | 7.63 (**+2%**) | 21.08 (**-1%**) | 67.62 (**-1%**) | 21.32 (**0%**) |
| Backward matrix products | -10% | -7% | -3% | -6% |
| AdamW | +10% | +10% | +10% | +10% |
| Forward matrix products | -17% | -10% | -8% | -13% |
| Forward attention | -46% | -26% | -3% | -18% |

Backward attention's constants come from the speeds in the FlashAttention-2 paper, not from any run of ours.

## A model it had never seen: 1 of 12

| SmolLM2-135M, batch x tokens | 1 x 2,048 | 1 x 4,096 | 1 x 8,192 | 4 x 2,048 |
|---|---|---|---|---|
| Backward attention | -42% | -19% | +1% | -18% |
| Backward matrix products | -28% | -25% | -22% | -22% |
| AdamW | +32% | +32% | +31% | +33% |
| Forward matrix products | -20% | -20% | -24% | -24% |
| Forward attention | -37% | +1% | +22% | +11% |

- **Attention.** Its heads are 64 wide, not 128. PyTorch runs a different kernel shape (64 x 128 blocks, not 128 x 64), and the loop was written for the other. The
  registration said this might happen.
- **Matrix products** are small here: a hidden size of 576 is few tiles wide, where waves and tile choice matter most.
- **AdamW** is predicted 0.7 ms too slow on a model a quarter the size. A fixed cost the engine adds does not exist, or shrinks.

Whole phases are 39-63% too fast on both models, as registered: eager PyTorch's small kernels are not modelled.

## What this supports

The method works: a kernel modelled from its own loop, with constants from published speeds, predicted new lengths blind to 2%. It does not carry to a kernel
nobody has written the loop for. The next step is the 64-wide attention kernel and small matrix products, then another blind run.

# A100 training: backward attention and matrix products by their own loops (Dec 21 2026, engine behaviour 9)

Constants: `python validation/gpu_model/kernel_loops.py` (published throughput only). Scores: `tools/gpu_scoreboard.py`. Prediction and its
correction: `docs/predictions/gpu_training_kernels.md`. **Not blind:** I had seen the training times, and took the kernels' names from the profile. No time of
ours set a constant.

| Qwen3-0.6B, ms (measured) | Batch 1, 1,024 | 1, 2,048 | 1, 4,096 | 4, 2,048 |
|---|---|---|---|---|
| **Backward attention** | 3.99 | 11.36 | 33.93 | 35.07 |
| before / after | -62% / **+4%** | -50% / **-1%** | -34% / **-1%** | -36% / **-1%** |
| **Backward matrix products** | 13.65 | 24.69 | 45.37 | 78.52 |
| before / after | -23% / -10% | -20% / -14% | -16% / -12% | -5% / -3% |
| **Forward matrix products** | 7.03 | 12.95 | 25.25 | 42.56 |
| before / after | -28% / -16% | -26% / -19% | -27% / -23% | -15% / -13% |
| Forward attention, unchanged | 1.84, -54% | 4.24, -28% | 13.51, -12% | 12.83, -7% |
| Watts, backward (measured with forward) | 235 | 295 | 342 | 372 |
| before / after | 377 / 308 | 383 / 325 | 391 / 341 | 383 / 350 |

| Other A100 rows | Before | After |
|---|---|---|
| Decode, held out | 2.3% median, 3.0% worst | 1.9%, 2.4% |
| Prefill 8k, 16k | -10%, -10% | -10%, -10% |
| Prefill matrix products | -3%, -2% | -4%, -5% |
| Decode watts, held out | 5.8%, 6.4% | 5.8%, 7.3% |

The B300 and our chips do not state either loop and do not move.

## Backward attention

PyTorch's kernel gives each head's 128-key column to one thread block, and an SM holds one (about 144 of its 164 KB). The block walks the rows under the
diagonal 64 at a time, doing five products a step because it recomputes the scores, then writes its gradients. Fitted to the six non-causal
speeds of the FlashAttention-2 paper (Figure 6b): 8,064 cycles a step, against 5,120 for the products at peak, and 30,000 cycles a block. **The outside check is
the paper's causal curve, which the fit never sees: within 3.2% at all six lengths, 512 to 16k.** Peak rates missed the step's overhead (36%), the block's fixed cost
and the SMs that wait for the last column.

## Forward matrix products: what 197 kernels cost

Seven products a layer and the word scores. A product runs in waves of 108 tiles, one an SM, and the last wave is rarely full. At batch 1 most products are 1 to 7
waves; at batch 4 twice that, so less is wasted. That, and not a cost per kernel, is the difference between -27% and -15%: the gap was 10 us a kernel at 1,024
tokens and 34 at 4,096. Two published constants (0.93 of peak in a tile, 1,500 cycles a wave) reproduce LLMCompass's held-out rows within 5.5%, median 1.5%.

**What is left, 13-23%, looks like cuBLAS's choice of tile.** The model takes the tile that finishes first. The profile shows cuBLAS keeps 128 x 256 tiles at 4,096 tokens
even for 1,024 outputs, which costs two long waves where 128 x 64 needs five short ones. With the tiles it names, a hand count gives about -9% to -13% at all four points. Not used: the
rule would come from the run being scored.

## Also found

- **Forward attention is a real disagreement.** The same method on the paper's forward curve gives 11.0 ms at 4,096 tokens; PyTorch's kernel took 13.5. The
  engine's 11.9 comes from peak rates and is 17% below the paper's speed at batch 4. Its -12% should not be quoted as agreement.
- **Our LLMCompass comparison misread its data.** The matmul file has two sweeps; read by M alone, the last row (K = N = 32,768) overwrote M = 8,192. The "anomaly"
  of 61 ms against 9 is that. The real value is 8.62 ms, 5% from the engine's 9.03. The 0.879 fit did not use the row.
- **The tile floor stops at 64 rows.** Below that cuBLAS splits K or calls a GEMV. My first version did not know this and slowed small-batch decode by 3 to 8 points.

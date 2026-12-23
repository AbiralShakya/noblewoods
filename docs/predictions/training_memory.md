# Predictions: training memory as published recipes keep it (Dec 22, 2026)

Written before the options ran. Seen already: today's step for Qwen4-35B-A3B, one sequence of 2,048 tokens: 55.52 billion parameters, 20.48 of them one n-gram table; BF16 weights
111.0 GB, FP32 gradients 222.1, FP32 master weights 222.1, FP32 Adam moments 444.1, activations 20.1 at their peak, 1,019.5 GB in all.

Bytes a parameter, read from the projects' source on this date (`vlsr/training_step.py` names files):

| Recipe | Weight | Gradient | Master | Moments | Sum |
|---|---|---|---|---|---|
| `megatron` (today's count) | 2 | 4 | 4 | 8 | 18 |
| `precision-aware` | 2 | 2 | 2 (the low half of FP32) | 8 | 14 |
| `precision-aware-bf16` | 2 | 2 | 2 | 4 | 10 |
| `adamw-8bit` | 2 | 4 | 4 | 2 + 8/256 | 12.03 |

By hand, for the 35.04 billion parameters outside the table, plus 20.1 GB of activations:

1. Table updated by rows (gradient of the touched rows only): 1,019.5 - 81.9 = **937.6 GB**.
2. And the table, its master copy and moments in host memory: 18 x 35.04 + 20.1 = **650.8 GB**.
3. And `precision-aware`: **510.6 GB**. `precision-aware-bf16`: **370.5 GB**. `adamw-8bit`: **441.6 GB**.
4. Optimizer traffic falls from 30 to 26 bytes a parameter with `precision-aware` and to 18 with BF16 moments. The dense table alone moves 614 GB a step, 0.30 s of an A100's HBM; by rows it
   moves about 0.13 GB. So the row update should save more time on one GPU than any format.
5. In host memory the touched rows, with weight and both moments in FP32, are 50 MB a step each way at most: about 2 to 3 ms on an A100's link, hidden behind the layers before it or the next
   step unless the step is very short.
6. Llama-3.1-8B (8.03 billion parameters) needs 144.5 GB before activations with `megatron` and 80.3 GB with `precision-aware-bf16`. On an 85.9 GB A100 the first cannot fit and the second only
   with little activation memory (short sequences or recomputation).

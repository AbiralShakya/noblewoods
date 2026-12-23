# The small kernels of eager PyTorch training on an A100 (Dec 22 2026)

The engine priced a training step as if it were compiled: one kernel for each norm, activation and residual add. Eager PyTorch under bf16
autocast runs about 58 kernels per layer forward and 109 backward around the matrix products, so whole steps came out 39 to 63% fast. The new
opt-in `execution_style: eager` lists those kernels as PyTorch launches them, with their bytes. Nothing was fitted to our runs: the kernel
list comes from PyTorch's own dispatcher, the memory rate from a published GELU sweep, and the 2.84 us per kernel from vLLM serving. The
prediction was committed first (`docs/predictions/eager_small_kernels.md`). This is a check, not a blind test: the totals of these runs had been seen.

Whole training step (forward, backward, AdamW), milliseconds of GPU kernels, all 16 measured points of three runs:

| Model | Batch x tokens | Measured, ms | Before | After |
|---|---|---|---|---|
| Qwen3-0.6B | 1 x 1,024 | 81.7 | 40.0 (-51%) | 83.9 (+3%) |
| Qwen3-0.6B | 1 x 2,048 | 137.3 | 67.8 (-51%) | 137.0 (-0%) |
| Qwen3-0.6B | 1 x 4,096 | 266.9 | 134.9 (-49%) | 254.5 (-5%) |
| Qwen3-0.6B | 4 x 2,048 | 449.5 | 207.4 (-54%) | 427.4 (-5%) |
| Qwen3-0.6B | 1 x 1,536 | 106.1 | 52.2 (-51%) | 108.8 (+3%) |
| Qwen3-0.6B | 1 x 3,072 | 194.3 | 97.3 (-50%) | 191.7 (-1%) |
| Qwen3-0.6B | 1 x 6,144 | 400.8 | 213.5 (-47%) | 383.5 (-4%) |
| Qwen3-0.6B | 8 x 1,024 | 430.6 | 189.2 (-56%) | 409.1 (-5%) |
| SmolLM2-135M | 1 x 2,048 | 47.0 | 24.2 (-48%) | 49.2 (+5%) |
| SmolLM2-135M | 1 x 4,096 | 82.9 | 46.1 (-44%) | 84.8 (+2%) |
| SmolLM2-135M | 1 x 8,192 | 179.0 | 106.3 (-41%) | 172.2 (-4%) |
| SmolLM2-135M | 4 x 2,048 | 137.7 | 67.5 (-51%) | 133.2 (-3%) |
| SmolLM2-360M | 1 x 1,024 | 51.8 | 28.4 (-45%) | 53.4 (+3%) |
| SmolLM2-360M | 1 x 3,072 | 112.1 | 65.9 (-41%) | 113.5 (+1%) |
| SmolLM2-360M | 1 x 6,144 | 228.7 | 140.5 (-39%) | 222.0 (-3%) |
| SmolLM2-360M | 6 x 1,536 | 274.9 | 143.4 (-48%) | 258.6 (-6%) |

**Whole step: 49% median error before, 3.2% after; worst -56% before, -5.9% after. All 16 points are within 6%.**

## What would surprise an ML systems researcher

1. **At these sizes, half of an eager training step is not matrix products or attention.** Qwen3-0.6B at 4,096 tokens spends 46 of its
   79 ms forward and 90 of 166 ms backward in about 5,300 small kernels, across all 16 points 44 to 68% of the time. Two habits of eager
   autocast cause most of it. The residual stream stays in fp32, because the RMSNorm weight is an fp32 parameter. Every weight is cast
   to bf16 once a step, and its gradient is cast back. One RMSNorm is 6 kernels forward and 14 backward; PyTorch computes the gradient of
   x^2 as x^1 (a copy) times 2 times the gradient.
2. **The fixed cost per kernel measured on vLLM's CUDA graphs carries over to eager training unchanged.** One rule, kernel bytes at
   1.60 TB/s plus 2.84 us each, fits 1,500 to 3,800 kernels per pass at every length from 1,024 to 8,192 tokens. The L2 cache did not
   make the short points faster, though I expected it to.
3. **Muon with 5 Newton-Schulz iterations costs about 10 times AdamW, whatever the batch:** 96 ms against 9.5 ms on Qwen3-0.6B, 239
   against 20 on Llama-3.2-1B (modelled, not measured). At batch 1 and 2,048 tokens that is more than the whole forward and backward
   pass (127 ms). In bf16 the A100 runs the three products per iteration on whole waves of tiles: 73 of the 96 ms. SGD with momentum and
   Lion move 20 bytes per parameter against AdamW's 28: 6.8 ms.

## Per pass

| Model | Batch x tokens | Pass | Measured, ms | Before | After | Kernels, ours / measured |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1 x 1,024 | forward | 24.6 | 9.8 (-60%) | 25.0 (+2%) | 1833 / 1880 |
| Qwen3-0.6B | 1 x 1,024 | backward | 47.2 | 20.0 (-58%) | 49.4 (+5%) | 3441 / 3668 |
| Qwen3-0.6B | 1 x 1,024 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| Qwen3-0.6B | 1 x 2,048 | forward | 42.7 | 18.6 (-57%) | 42.1 (-1%) | 1833 / 1908 |
| Qwen3-0.6B | 1 x 2,048 | backward | 84.6 | 39.0 (-54%) | 85.4 (+1%) | 3441 / 3668 |
| Qwen3-0.6B | 1 x 2,048 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| Qwen3-0.6B | 1 x 4,096 | forward | 86.5 | 39.0 (-55%) | 79.2 (-8%) | 1833 / 1881 |
| Qwen3-0.6B | 1 x 4,096 | backward | 170.5 | 85.8 (-50%) | 165.8 (-3%) | 3441 / 3801 |
| Qwen3-0.6B | 1 x 4,096 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| Qwen3-0.6B | 4 x 2,048 | forward | 147.5 | 62.5 (-58%) | 135.9 (-8%) | 1833 / 1882 |
| Qwen3-0.6B | 4 x 2,048 | backward | 292.1 | 134.7 (-54%) | 281.9 (-3%) | 3441 / 3805 |
| Qwen3-0.6B | 4 x 2,048 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| Qwen3-0.6B | 1 x 1,536 | forward | 33.0 | 13.5 (-59%) | 32.9 (-0%) | 1833 / 1880 |
| Qwen3-0.6B | 1 x 1,536 | backward | 63.3 | 28.5 (-55%) | 66.4 (+5%) | 3441 / 3668 |
| Qwen3-0.6B | 1 x 1,536 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| Qwen3-0.6B | 1 x 3,072 | forward | 61.6 | 27.8 (-55%) | 59.7 (-3%) | 1833 / 1880 |
| Qwen3-0.6B | 1 x 3,072 | backward | 122.8 | 59.2 (-52%) | 122.4 (-0%) | 3441 / 3668 |
| Qwen3-0.6B | 1 x 3,072 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| Qwen3-0.6B | 1 x 6,144 | forward | 128.3 | 62.6 (-51%) | 119.5 (-7%) | 1833 / 1881 |
| Qwen3-0.6B | 1 x 6,144 | backward | 262.6 | 140.7 (-46%) | 254.4 (-3%) | 3441 / 3801 |
| Qwen3-0.6B | 1 x 6,144 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| Qwen3-0.6B | 8 x 1,024 | forward | 142.1 | 57.7 (-59%) | 131.2 (-8%) | 1833 / 1882 |
| Qwen3-0.6B | 8 x 1,024 | backward | 278.6 | 121.2 (-56%) | 268.4 (-4%) | 3441 / 3805 |
| Qwen3-0.6B | 8 x 1,024 | adamw | 9.9 | 10.2 (+3%) | 9.5 (-4%) | 5 / 7 |
| SmolLM2-135M | 1 x 2,048 | forward | 15.6 | 7.2 (-54%) | 15.7 (+1%) | 1483 / 1532 |
| SmolLM2-135M | 1 x 2,048 | backward | 29.2 | 14.8 (-49%) | 31.3 (+7%) | 2785 / 3028 |
| SmolLM2-135M | 1 x 2,048 | adamw | 2.3 | 2.3 (+2%) | 2.1 (-5%) | 1 / 4 |
| SmolLM2-135M | 1 x 4,096 | forward | 26.7 | 13.6 (-49%) | 26.8 (+0%) | 1483 / 1532 |
| SmolLM2-135M | 1 x 4,096 | backward | 53.9 | 30.2 (-44%) | 55.8 (+4%) | 2785 / 3195 |
| SmolLM2-135M | 1 x 4,096 | adamw | 2.3 | 2.3 (+1%) | 2.1 (-5%) | 1 / 4 |
| SmolLM2-135M | 1 x 8,192 | forward | 58.6 | 31.1 (-47%) | 53.6 (-9%) | 1483 / 1532 |
| SmolLM2-135M | 1 x 8,192 | backward | 118.1 | 72.9 (-38%) | 116.4 (-1%) | 2785 / 3195 |
| SmolLM2-135M | 1 x 8,192 | adamw | 2.3 | 2.3 (+1%) | 2.1 (-6%) | 1 / 4 |
| SmolLM2-135M | 4 x 2,048 | forward | 46.3 | 20.9 (-55%) | 43.3 (-7%) | 1483 / 1531 |
| SmolLM2-135M | 4 x 2,048 | backward | 89.2 | 44.3 (-50%) | 87.8 (-2%) | 2785 / 3195 |
| SmolLM2-135M | 4 x 2,048 | adamw | 2.2 | 2.3 (+2%) | 2.1 (-5%) | 1 / 4 |
| SmolLM2-360M | 1 x 1,024 | forward | 15.9 | 7.2 (-55%) | 15.9 (-0%) | 1581 / 1632 |
| SmolLM2-360M | 1 x 1,024 | backward | 29.8 | 15.0 (-50%) | 31.7 (+6%) | 2969 / 3164 |
| SmolLM2-360M | 1 x 1,024 | adamw | 6.0 | 6.2 (+3%) | 5.8 (-4%) | 3 / 5 |
| SmolLM2-360M | 1 x 3,072 | forward | 35.6 | 18.5 (-48%) | 34.5 (-3%) | 1581 / 1632 |
| SmolLM2-360M | 1 x 3,072 | backward | 70.5 | 41.1 (-42%) | 73.2 (+4%) | 2969 / 3164 |
| SmolLM2-360M | 1 x 3,072 | adamw | 6.0 | 6.2 (+3%) | 5.8 (-4%) | 3 / 5 |
| SmolLM2-360M | 1 x 6,144 | forward | 72.2 | 40.6 (-44%) | 67.6 (-6%) | 1581 / 1632 |
| SmolLM2-360M | 1 x 6,144 | backward | 150.4 | 93.7 (-38%) | 148.7 (-1%) | 2969 / 3309 |
| SmolLM2-360M | 1 x 6,144 | adamw | 6.0 | 6.2 (+2%) | 5.8 (-4%) | 3 / 5 |
| SmolLM2-360M | 6 x 1,536 | forward | 88.6 | 42.0 (-53%) | 79.8 (-10%) | 1581 / 1631 |
| SmolLM2-360M | 6 x 1,536 | backward | 180.3 | 95.2 (-47%) | 173.1 (-4%) | 2969 / 3405 |
| SmolLM2-360M | 6 x 1,536 | adamw | 6.0 | 6.2 (+3%) | 5.8 (-4%) | 3 / 5 |

## Per kernel class: where the 3% comes from

| Pass | Kernel class | Measured, ms, all points | Predicted | Median error | Worst |
|---|---|---|---|---|---|
| forward | matrix products | 290.7 | 262.4 | -9% | -16% |
| forward | casts, copies, fills | 219.8 | 196.8 | -9% | -16% |
| forward | multiply, negate | 171.1 | 155.1 | -8% | -20% |
| forward | attention | 139.4 | 126.8 | -10% | -16% |
| forward | log-softmax | 68.2 | 72.8 | +7% | +9% |
| forward | add | 66.0 | 67.0 | +4% | +14% |
| forward | powers | 31.2 | 43.8 | +65% | +90% |
| forward | reductions | 24.4 | 22.0 | -4% | +31% |
| forward | SiLU | 14.1 | 15.4 | +10% | +27% |
| forward | other | 1.1 | 0.4 | -61% | -78% |
| backward | matrix products | 562.5 | 541.9 | -6% | -15% |
| backward | multiply, negate | 397.5 | 420.4 | +9% | +46% |
| backward | attention | 354.3 | 350.7 | -1% | +4% |
| backward | casts, copies, fills | 311.6 | 288.3 | -2% | -16% |
| backward | add | 171.7 | 208.9 | +31% | +76% |
| backward | reductions | 111.3 | 62.9 | -40% | -48% |
| backward | log-softmax | 69.7 | 72.8 | +4% | +5% |
| backward | powers | 40.3 | 43.8 | +9% | +65% |
| backward | SiLU | 21.3 | 22.4 | +4% | +11% |
| backward | other | 2.9 | 0.0 | -98% | -99% |
| adamw | AdamW | 112.6 | 108.0 | -4% | -6% |

The whole-step accuracy is partly classes cancelling. Backward reductions are 40% fast and backward adds 31% slow. Forward powers are 65% slow,
because the squaring kernel costs more than the published rate gives. "Other" is 2 to 3 ms of sorting and index kernels for the embedding
gradient, not modelled. Matrix products (-6 to -9%) and attention are the engine's existing kernels, unchanged here.

```
('step', 'before') median 49.0%, worst -56.1%, within 15%: 0 of 16
('step', 'after') median 3.2%, worst -5.9%, within 15%: 16 of 16
('forward', 'before') median 54.7%, worst -60.1%, within 15%: 0 of 16
('forward', 'after') median 4.8%, worst -10.0%, within 15%: 16 of 16
('backward', 'before') median 49.7%, worst -57.7%, within 15%: 0 of 16
('backward', 'after') median 3.5%, worst +7.3%, within 15%: 16 of 16
('adamw', 'before') median 2.9%, worst +3.1%, within 15%: 16 of 16
('adamw', 'after') median 4.0%, worst -5.9%, within 15%: 16 of 16
('forward', 'small') median 6.0%, worst -10.9%, within 15%: 16 of 16
('backward', 'small') median 6.5%, worst +21.7%, within 15%: 13 of 16
```

## Against the prediction

The hand calculation (`repro/eager_hand.py`, committed before scoring) and the engine agree within 5%. Two of its expected misses did not happen: the
short points were not slow from L2 hits (Qwen3-0.6B 1 x 1,024 forward: +2%), and the per-kernel time did not overcharge. Where it said whole
phases would land within about 15%, they landed within 10%. The Muon figure in it (106 ms) was revised to 96 ms before any measurement. Reading
`aten/src/ATen/native/cuda/Blas.cpp` at v2.14.0 showed that a bf16 `addmm` copies its added tensor only when that tensor is not row-major, which
happens once per tall matrix. No Muon step has been measured: `validation/a100_train_muon` registers one (predictions hashed, job not run).

## Optimizers (modelled, `--optimizer`)

| ms per step, A100 | AdamW | SGD with momentum | Lion | Muon, 5 iterations, eager | Muon, compiled |
|---|---|---|---|---|---|
| Qwen3-0.6B | 9.5 | 6.8 | 6.8 | 95.8 (products 72.7) | 80.9 |
| SmolLM2-360M | 5.8 | 4.1 | 4.1 | 79.7 (products 62.1) | 63.3 |

`muon_polynomial` checks by hand against `torch/optim/_muon.py`: X X^T, then b A + c A^2, then a X + B X, in bf16 on the wider orientation,
4m^2 n + 2m^3 operations per iteration (`tests/test_eager_kernels.py`). Eager adds two `lerp`s, a cast, a norm, a clamp, a divide and the
decoupled decay per matrix, and splits the engine's grouped products into one cuBLAS call each, so each pays its own partly empty last wave. Lion
running as one fused kernel is an assumption, since PyTorch ships no Lion.

## What it is and is not

- Opt-in: `workload.build.execution_style: eager`, for a dense decoder of RMSNorm, full attention and a gated SiLU MLP without biases, on one
  chip and one microbatch. Anything else is refused. Off, every result is identical to `additions` (checked on the A100 training file and our chips).
- Not modelled: idle time between kernels (the scores are GPU kernel time), activation memory beyond what the compiled step keeps, and L2 hits.
  Energy is charged per byte as before, not scored here.
- Weak: the class errors above; one GPU and one PyTorch version; and the rate is one published element-wise kernel applied to all of them.

## Run it

```bash
python repro/eager_step.py data/models/qwen3_0p6b --batch 1 --context 1024 --optimizer muon      # about 30 s
vlsr roofline data/models/qwen3_0p6b examples/chips/nw45_final_fast.yaml --phase train --context 1024 --optimizer lion   # any chip; a minute or two
```

Scores: `python repro/eager_score.py RUNS out.json; python repro/eager_table.py RUNS out.json`, where RUNS is the private validation folder.
Kernel list check against PyTorch's traces of four models: `pytest tests/test_eager_kernels.py`.

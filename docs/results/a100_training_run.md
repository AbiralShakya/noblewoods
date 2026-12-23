# The A100 training run of Dec 21 2026

The raw runs and the scripts under `validation/` that this page names are not in the public repository.

one A100-SXM4-80GB (500 W limit), Qwen3-0.6B, eager PyTorch 2.14, bf16 autocast, FlashAttention-2, fused AdamW.
Twelve predictions were registered beforehand, twice, with identical numbers (`validation/a100_train/PREREG_train.txt`). Raw results:
`validation/a100_train/results/run_20342467`. This is the first measured backward pass we have.

## Is the backward pass right?

**The heavy work is.** Milliseconds of GPU kernels, measured / registered:

| | Batch 1, 4,096 tokens | Batch 4, 2,048 tokens |
|---|---|---|
| Backward: matrix products | 45.4 / 50.7 (+12%) | 78.5 / 85.4 (+9%) |
| Backward: attention | 33.9 / 35.2 (+4%) | 35.1 / 30.1 (-14%) |
| Forward: matrix products | 25.3 / 22.6 (-11%) | 42.6 / 39.3 (-8%) |
| Forward: attention | 13.5 / 16.7 (+24%) | 12.8 / 14.7 (+15%) |
| AdamW | 9.9 / 10.9 (+10%) | 9.9 / 10.9 (+10%) |

**The totals are not,** because eager PyTorch adds small kernels a fused stack does not run:

| | Forward | Backward |
|---|---|---|
| Small kernels and loss, batch 1, 4,096 | 47.8 / 6.1 | 91.2 / 11.0 |
| Whole phase, batch 1: 1,024, 2,048, 4,096 | -70%, -61%, -48% | -69%, -58%, -43% |
| Whole phase, batch 4, 2,048 | -55% | -53% |

This was expected in writing before the run (`NOTE_before_run.md`, 6:43 PM). That note's own estimate, the registered time plus eager
PyTorch's extra bytes at full HBM speed, came out 14-38% low: right cause, too small, because small kernels do not reach full HBM speed.

## Two errors that hid each other: fixed the same evening

1. The measured 0.879 matrix efficiency was loaded and never used when a design named its mapper.
2. The compute energy was too high, so the engine throttled training at 500 W where the chip drew 329-375 W at a steady 1,410 MHz. The
   on-die constant, fitted on decode, was also charged to shared memory, which is most of training's on-die traffic.

With both fixed, prefill goes from -20% to -10% and the clock is right. **Some training rows got worse,** because the errors no longer
cancelled. The registered table above stands as the blind result; part of its accuracy was luck.

**Then the kernels themselves were modelled,** each from its own loop, with constants from published throughput only
(`docs/results/gpu_training_kernels.md`). Not blind, because the training times had been seen:

| Error against measured, batch x tokens | 1 x 1,024 | 1 x 2,048 | 1 x 4,096 | 4 x 2,048 |
|---|---|---|---|---|
| Backward attention | +4% | -1% | -1% | -1% |
| Backward matrix products | -10% | -14% | -12% | -3% |
| Forward matrix products | -16% | -19% | -23% | -13% |
| Forward attention | -54% | -28% | -12% | -7% |

The backward-attention constants were fitted to the non-causal speeds in the FlashAttention-2 paper and checked on its causal curve, which they had not
seen (within 3.2%). A new run on another model or length would test all of this blind.

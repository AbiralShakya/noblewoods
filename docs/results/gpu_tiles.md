# The tile rule a blind run chose (Dec 21 2026, engine behaviour 11)

A cuBLAS product is now cut into the largest tile that gives at least 160 tiles, at 3,000 cycles a wave and 0.96 of peak: `rule_b.yaml` of the third blind run, unchanged,
in both A100 files that state `gemm_tiles`. The engine returns the registered second prediction to the digit (`tests/test_gpu_kernel_loops.py`). Why it was adopted:
`docs/results/a100_training_blind2.md`. Scores: `tools/gpu_scoreboard.py`, which now holds all three training runs. **None of this is blind**: every run had been seen.

| Matrix products, error before -> after | Forward | Backward |
|---|---|---|
| SmolLM2-360M, 4 points | -22 to -12% -> -13 to -9% | -16 to -8% -> -2 to +3% |
| SmolLM2-135M, 4 points | -24 to -20% -> -14 to -7% | -20 to -13% -> -7 to -3% |
| Qwen3-0.6B, 8 points | -23 to -8% -> -16 to -7% | -14 to 0% -> -7 to +5% |

Backward includes the casts and gradient sums the engine names with a product, so it reads 4-6 points higher than the blind run's own score.

| Other A100 rows | Before | After |
|---|---|---|
| Decode, held out: median, worst | 1.9%, 2.4% | 1.8%, 2.4% |
| Prefill 8k, 16k | -10.0%, -10.4% | -11.2%, -11.3% |
| Prefill matrix products | -4%, -5% | -4%, -5% |
| Prefill recurrence | -48%, -48% | -56%, -57% |
| Decode watts, held out | 5.8%, 7.3% | 5.8%, 7.6% |

B300 rows, the 45 and 7 nm chips and the 20 first-answer anchors do not move.

## One change beyond the rule

The floor no longer applies to batched products. The only ones here are the recurrence's 64-token chunks in prefill, 2,048 small products at a time. They run
flash-linear-attention's own kernels (`chunk_gated_delta_rule_fwd_kernel_h`, `chunk_fwd_kernel_o`, `merge_16x16_to_64x64_inverse_kernel`), not cuBLAS, and neither the
published sweeps nor any blind run holds a batched product. Applied to them the new rule takes the smallest tile and would have put the recurrence at +2% and prefill at
-4%: a better score from the wrong kernel's cost. Without it both are a little worse than before.

## What got worse

- A100 prefill, by one point, and its recurrence, by nine. The recurrence needs loops of its own.
- Qwen3 backward products at three points: batch 4 x 2,048 (-3% to +5%), 8 x 1,024 (-3% to +4%), 1 x 6,144 (0% to +2%).
- Decode at batch 64, 4k: +2.6% to +3.6%. Watts at a few training and decode points, by up to 5 points: the same energy over a longer time.

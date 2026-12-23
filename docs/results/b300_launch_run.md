# The B300 run of Dec 21 2026

One B300 SXM6 on the B300 node, GPU 5, 8:08 PM ET, run_20261221_200754. Predictions were hashed before it started
(`validation/b300_launch/PREREG_b300_launch.txt`; the Dec 20 sheet is in `validation/b300_prod`). Raw results:
`validation/b300_launch/results`. Error is predicted / measured - 1. The pass mark is a factor of 1.15.

## Decode, Qwen3.5-2B, vLLM

| Context, batch | Measured (ms) | Dec 20 sheet | Tonight's sheet |
|---|---|---|---|
| 8k: 1, 8, 32, 128 | 2.09, 2.24, 2.85, 5.81 | -22%, -25%, -23%, -26% | -22%, -25%, -24%, -28% |
| 32k: 1, 8, 32, 128 | 1.90, 2.16, 3.61, 9.88 | -13%, -5%, +2%, +4% | -15%, -6%, 0%, +1% |

Against the measured step: median 19%, worst 28%, 3 of 8 pass. Repeats at 8k spread by 8-16%.

The registration says it predicts GPU kernel time with launch excluded. Against the profiled kernel time of the same steps:

| Context, batch | Step (ms) | Kernels (ms) | Predicted (ms) | Against kernels |
|---|---|---|---|---|
| 8k: 1, 8, 32, 128 | 2.09, 2.24, 2.85, 5.81 | 1.48, 1.84, 2.54, 4.67 | 1.62, 1.68, 2.16, 4.20 | +10%, -9%, -15%, -10% |
| 32k: 1, 8, 32, 128 | 1.90, 2.16, 3.61, 9.88 | 1.67, 2.40, 4.19, 10.23 | 1.62, 2.04, 3.60, 9.95 | -3%, -15%, -14%, -3% |

Median 10%, worst 15%, 5 of 8 pass. Quote both rows: a user waits for the step. The profile is 8 steps in a separate process, so it carries
profiler overhead; at 32k it is longer than the timed step.

**What is right and what is not, by kernel type (measured / predicted, ms). Every kernel is in one row and the rows add up:**

| Kernel type | 8k, 1 | 8k, 32 | 8k, 128 | 32k, 32 | 32k, 128 |
|---|---|---|---|---|---|
| Attention | 0.07 / 0.07 | 0.53 / 0.48 | 1.93 / 1.92 | 1.91 / 1.92 | 7.38 / 7.67 |
| Gated DeltaNet state | 0.07 / 0.05 | 0.25 / 0.17 | 0.83 / 0.72 | 0.29 / 0.17 | 0.86 / 0.72 |
| Short convolution | 0.07 / 0.05 | 0.06 / 0.05 | 0.11 / 0.05 | 0.08 / 0.05 | 0.12 / 0.05 |
| Norms and activations | 0.20 / 0.31 | 0.25 / 0.31 | 0.28 / 0.31 | 0.31 / 0.31 | 0.31 / 0.31 |
| Matrix products | 0.94 / 0.87 | 1.27 / 0.88 | 1.31 / 0.90 | 1.42 / 0.88 | 1.35 / 0.90 |
| Server bookkeeping, sampling, copies | 0.12 / 0.26 | 0.17 / 0.27 | 0.20 / 0.30 | 0.18 / 0.27 | 0.21 / 0.30 |
| **All kernels** | 1.48 / 1.62 | 2.54 / 2.16 | 4.67 / 4.20 | 4.19 / 3.60 | 10.23 / 9.95 |

1. **Matrix products grow with batch and the engine's do not.** There are 115 of them per step. Each takes its weight-streaming time plus
   2.6-3.0 us at batch 1, rising to 6 us at batch 128. The B300 file treats a kernel's fixed cost as a minimum (5.7 us), not as an addition; the
   A100 file adds 2.84 us per kernel, which matches the B300 at batch 1. Adding it on top of the minimum gives 4% median against kernels but
   overcounts batch 1 by 34%, so it is **not adopted**: the two have to be reconciled first.
2. **Bookkeeping is over-predicted,** 0.26 ms against 0.12 at batch 1: the prediction carries 79 server kernels counted on the A100. This hides part of the
   matrix-product miss. At batch 1 the +10% is errors cancelling: without bookkeeping the engine is slightly low, not high.
3. **The GPU sits idle 0.3 to 1.1 ms per step at 8k,** waiting for the server between steps. Excluded from the prediction by declaration.

(Corrected the same evening: the first version of this table left the 79 assumed kernels out of the predicted column.)

## Prefill, batch 1

| Context | Measured wall (ms) | Kernels only | Registered | Engine now, idle 190 W | Engine now, idle 255 W |
|---|---|---|---|---|---|
| 8k | 26.6 | 21.5 | 17.6 (-18% of kernels) | -3% | 20.0 (-7%) |
| 32k | 106.2 | 106.0 | 80.5 (-24%) | -16% | 92.1 (-13%) |

**At 32k the power limit matters, and the engine still gets it wrong.** At sustained load above 1,000 W the chip ran at a median of 1,417 MHz
(2,032 below that), with the driver reporting the software power cap. The engine does not throttle at 190 W idle (it sits 1% under the
limit) and drops only to 1,753 MHz with the measured 255 W.

**Withdrawn, same evening:** an earlier version of this page said a corrected energy file made the engine slow itself to 1,407 MHz and land
within 4%. That file paired a scaling factor from memory with a matrix energy that was too high. With both sourced and refitted
(`docs/results/gpu_timing_power.md`) the match is gone. It was two errors cancelling.

At 8k, 5 ms of the wall time is the GPU waiting. The power log has no samples inside the timed prompts; the clock figures are from the
batch prefills earlier in the run.

## Training, Qwen3-0.6B, eager PyTorch 2.14, batch 1, 4,096 tokens

| Kernels | Forward: measured / predicted (ms) | Backward: measured / predicted |
|---|---|---|
| Matrix products | 3.28 / 2.29 (-30%) | 7.09 / 5.29 (-25%) |
| Attention | 7.41 / 3.69 (-50%) | 19.85 / 6.03 (-70%) |
| Loss | 1.55 / 0.37 | 1.57 / 0.74 |
| Small kernels: norms, activations, casts, adds, rotary | 18.29 / 1.11 (1,654 kernels) | 34.67 / 1.68 (3,208 kernels) |
| **All** | **30.5 / 7.5 (-76%)** | **63.2 / 13.7 (-78%)** |

AdamW: 2.57 / 2.91 ms (+13%), a pass.

Three causes, in order of size:
1. **Eager PyTorch runs norms, casts and rotary embeddings as thousands of small fp32 kernels** and rereads each tensor. The engine
   predicts a fused stack. The registration said this miss would happen; the A100 note put a number on it before any result.
2. **PyTorch ships FlashAttention-2 kernels, which run at 245-263 TFLOP/s here,** about a tenth of the chip's peak. The B300 file
   describes FlashAttention-4 class kernels. This is a mismatch between the benchmark and the prediction.
3. **Matrix products reach about 1,400-1,500 TFLOP/s,** 25-30% slower than predicted. This one is the engine's.

So this run does not test the backward pass of a well-tuned stack. A compiled run with FlashAttention-4 would.

## Energy

The registered file (constants borrowed from the B200) gave about half the measured power at every point: 42% median error, 53%
worst. Measured power is close to a straight line in HBM traffic: 261 W plus 15.5 pJ per bit, within 8% at all eight points. The
registered file had 182 W and 5.5 pJ per bit.

**Cause: moving data across the die was undercharged by about 10 pJ per bit, and idle power is 255 W once a model is loaded, not 182.**

The engine now carries the on-die energy over from the A100, refitted on Run 3 (Dec 19) and scaled to the newer process with TSMC's published
figures. No constant uses this run, but the form was chosen after reading it, so these are **not predictions**:

| Watts against measured, eight decode points | Median | Worst |
|---|---|---|
| Registered file | 42% | 53% |
| Now, idle 190 W measured on Dec 17 | 9.5%, all low | 17% |
| Now, idle 255 W measured in this run | 5.8% | 13% |

What would prove it: predict another run's power first.

## Method notes

- The harness counts the profiler's `Optimizer.step` range as a kernel; it is left out above.
- vLLM's prefill profile includes event waits; prefill is scored on wall time.
- Other jobs were running on other GPUs of the same machine.

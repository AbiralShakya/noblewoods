# The GPU timing and power model (Dec 21 2026, engine behaviour 8)

Reproduce: `python validation/gpu_model/calibrate.py` (constants), `python tools/gpu_scoreboard.py run OUT.json` (every measured case, 30 s) and
`... table BEFORE.json AFTER.json`. Prediction, written before each run: `docs/predictions/gpu_timing_power.md`.

**These scores are not blind.** Every constant comes from data older than Dec 21 or a published source, and none was moved to fit. But the
form of the changes was chosen after reading the Dec 21 runs. Only a new run tests them.

## Before and after

Error is engine / measured - 1. "Before" is `launch` at 6dbf3b0 with the B300's first revised energy file.

| Time | Before | After |
|---|---|---|
| A100 decode, held out, 6 points | 2.3% median, 3.0% worst | the same |
| A100 prefill 8k, 16k | -20%, -20% | **-10%, -10%** |
| B300 decode against kernels, 8 points | 9.8% median, 15% worst | **6.1%, 13%** |
| B300 decode against the step | 18.5%, 28% | 17.6%, 25% |
| B300 prefill 8k, 32k, against kernels | -5%, **-2%** | -3%, **-16%** (worse) |
| B300 prefill 8k, 32k, against wall time | -26%, -4% | -25%, -18% |

| Kernel type | Before | After |
|---|---|---|
| A100 prefill, matrix, 8k and 16k | -14%, -14% | **-3%, -2%** |
| A100 prefill, attention | -43%, -38% | **-28%, -22%** |
| A100 prefill, Gated DeltaNet and convolution | -56%, -57% | -56%, -56% |
| A100 training, forward matrix, 4,096 / 4 x 2,048 | -10%, -8% | -27%, -15% (worse) |
| A100 training, backward matrix | +14%, +11% | -16%, -5% |
| A100 training, forward attention | +23%, +15% | -12%, -7% |
| A100 training, backward attention | +4%, -14% | -34%, -36% (worse) |
| AdamW | +10% | +10% |
| B300 decode, matrix, 8k: batch 1, 8, 32, 128 | -8%, -19%, -31%, -31% | -7%, -18%, -28%, -19% |
| B300 prefill, matrix, 8k and 32k | -4%, -12% | -4%, -25% (see the clock, below) |

| Watts | Before | After |
|---|---|---|
| A100 decode, held out | 4.4% median, 6.6% worst | 5.8%, 6.4% |
| A100 training, forward, 4,096 / 4 x 2,048 | 500 / 500 against 329 / 375 | 383 / 381 |
| AdamW, 4 points | +25% to +32% | +26% to +32% |
| B300 decode, idle as read on Dec 17 (190 W) | (used 255 W) 6.0%, 10% | 9.5%, 17%, all low |
| The same with the 255 W read in the scored run: not a test | 6.0%, 10% | 5.8%, 13% |

B300 since 23 December 2026, with random data in HBM: 2.9% median and 4.2% worst with 255 W idle, 12.4% and 17.3% with 190. It was 8.1%, 9.0% and 18.1%, 20.3% by the same count, which takes the measured
power from the line of [b300_launch_run.md](b300_launch_run.md) and not from the points ([circuits.md](../studies/circuits.md)). The A100 does not move.

A100 training clock: 893-1,142 MHz before, 1,410 after; the chip ran at 1,410.

## The two errors, separated

Qwen3-0.6B on the A100, batch 1, 4,096 tokens, matrix products, ms:

| | Forward | Backward |
|---|---:|---:|
| Measured | 25.3 | 45.4 |
| Before (false throttle, no efficiency) | 22.6 | 51.8 |
| Efficiency alone | 23.8 | 54.4 |
| Energy alone | 16.3 | 33.6 |
| Both | 18.5 | 37.9 |

The registered training result (within 12% on matrix products, 4% on backward attention) was these errors cancelling. The clock, power and
prefill are now right; what is left in training is real missing time, 16-27% of matrix products and a third of backward attention.

## What changed

1. **Library efficiency, 0.879**, divides the tensor time of matrix products under any mapper. Bytes and energy do not change. Attention is another
   library and is left out. A decode product on the `gemm_stream` floor is not charged twice (tested). B300: the A100's value, transferred; the
   Dec 17 kernels hold no compute-bound product. The chunked Gated DeltaNet products get it too, though they are not cuBLAS; they are memory-bound.
2. **Shared memory was the larger energy error, not the 2.06.** 9.126 pJ/bit was fitted to L2 and shared memory together, on decode, where shared
   memory is 2% of on-die bytes. In training at 4,096 tokens it is 70-75%, and it was 29-35% of the energy. Now 1.59 (12.72 pJ/B). Tensor 1.40 pJ/MAC and vector
   12.97 pJ/FLOP are from the same published table (Yao, Table 5.1; its source for them is a microbenchmark, not a fit). L2 refitted on Run 3: 9.49.
3. **B300 cost per kernel: 2.77 us, added.** The 5.7 us minimum was two kernels. cuBLAS runs a small product as a product and a reduce; per launched kernel
   the twelve near-empty Dec 17 rows give 2.77 +- 0.23 us, and the A100, fitted separately, has 2.84. The rows with 2-34 MB replay the same
   weights and may sit in the L2, so they were not used. That is why the earlier fit preferred a floor. Fused rules already charge 115 kernels.
4. **B300 streams at 0.858 of the pins and hides 16% of its tensor time,** both from `lm_head` at batch 1 and 16 (two rows, no spread).
5. **Prefill attention** runs at the loop rate its decode kernel already had, 3,440 cycles per block. 35.6 and 8.9 ms, predicted 35.7 and 9.0.
6. **B300 energy** is the A100's x 0.546: TSMC's 30% less power for N5 over N7 and 22% better efficiency for N4P over N5. It is 0.574 if the 22%
   is work per joule.
7. **Integer operations have an energy**, the FP32 one, so Qwen4 on the B300 reports J/token (1.78 J at batch 1, 4,096 tokens, 190 W idle).
   Measured per instruction on four GPU generations: integer add, logic and shift cost what an FP32 add does (Arafa et al., CF 2020). No other
   result moved. The 79 serving-software kernels are their own line in the roofline report.

## Where it is still wrong

- **B300 prefill at 32k is a power problem.** The chip ran at about 1,417 MHz. Its matrix products, 56.6 ms, are 42.0 ms at full clock; the engine now
  says 42.6. But it puts the chip at 1,087 W, 1% under the limit, so it does not slow. With 0.574 it slows to 1,819 MHz (89.5 ms), with the 255 W
  idle to 1,753 (92.1). The earlier -2% came from the 255 W idle and from higher vector and shared-memory energies that this file no longer has.
- **A100 AdamW watts, +26-32%, point at the L2 constant.** 9.49 pJ/bit is twice the published 4.71. In decode it also carries SM power that
  AdamW does not draw. With Yao's published memory values instead, a hand estimate gives AdamW 339 W against 306-321 measured (not run in the engine).
- **B300 matrix products still miss 0.2-0.5 ms a step at batch 8 to 128.** The growth appears by batch 8 and flattens after 32, so it does not follow
  the tensor work.
- **Gated DeltaNet prefill on the A100 is a serial loop the engine does not have.** Its state kernel takes 1.87 us per 64-token chunk at 8k and 1.85
  at 16k: chunks run one after another. Not modelled: the only data for it is from Dec 21.
- **Backward attention on the A100** is a third too fast at the right clock.

## The chips did not move

nw45_final (batch 1), nw45_vlsr (1, 16), nw7 (1) and nw7_vlsr (1, 16): every operation, time and energy is identical to `launch` 6dbf3b0 (hash of the full
per-operation report). No 45, 7, 5 or 3 nm file states an efficiency (tested).
